# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""KServe inference service management via KFP (no direct cluster access).

Mirrors the Go K8sService (internal/service/k8s.go) semantics but performs NO
cluster operations from the NereidForge container. Deploying/undeploying an
InferenceService (+ Traefik ingress) is executed by a KFP cluster-op pipeline
(see kfp-pipelines/pipelines/cluster_deploy_pipeline.py); listing and
status come from the local DB, not kubectl.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote

from app.clients import cluster_ops
from app.core.config import PVC_NAME_PATTERN, config, require_s3_credentials
from app.core.images import nf_image, serving_image, vllm_serving_image
from app.services.model_format import (
    FORMAT_GGUF,
    FORMAT_HUGGINGFACE,
    FORMAT_OPENVINO_IR,
    ir_companion_bin,
    normalize_artifact_relative_path,
    serving_format,
)
from app.services.serving import (
    RUNTIME_LLAMA_CPP_RPC,
    RUNTIME_VLLM,
    is_llama_cpp_runtime,
    is_llm_runtime,
    is_vllm_runtime,
    normalize_llama_cpp_options,
    normalize_node_name,
    normalize_rpc_endpoints,
    normalize_vllm_options,
    runtime_object_name,
)

log = logging.getLogger(__name__)

# Python standard-library SigV4 downloader for LLM predictor images. Neither
# vLLM nor the minimal llama.cpp image is guaranteed to contain boto3 or curl
# with AWS signing support. Credentials come from the existing namespace-scoped
# SeaweedFS Secret referenced by NF config; unlike presigned URLs, they remain
# valid across predictor restarts and multi-hour model downloads.
_S3_DOWNLOADER = r"""python3 - <<'PY'
import datetime
import hashlib
import hmac
import json
import os
import pathlib
import shutil
import urllib.parse
import urllib.request

def sign_request(url, access_key, secret_key):
    parts = urllib.parse.urlsplit(url)
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime('%Y%m%dT%H%M%SZ')
    date = now.strftime('%Y%m%d')
    region = 'us-east-1'
    service = 's3'
    payload_hash = hashlib.sha256(b'').hexdigest()
    canonical_uri = urllib.parse.quote(
        urllib.parse.unquote(parts.path), safe='/-._~'
    ) or '/'
    canonical_headers = (
        f'host:{parts.netloc}\n'
        f'x-amz-content-sha256:{payload_hash}\n'
        f'x-amz-date:{amz_date}\n'
    )
    signed_headers = 'host;x-amz-content-sha256;x-amz-date'
    canonical_request = '\n'.join([
        'GET', canonical_uri, parts.query, canonical_headers,
        signed_headers, payload_hash,
    ])
    scope = f'{date}/{region}/{service}/aws4_request'
    string_to_sign = '\n'.join([
        'AWS4-HMAC-SHA256', amz_date, scope,
        hashlib.sha256(canonical_request.encode('utf-8')).hexdigest(),
    ])
    def sign(key, value):
        return hmac.new(key, value.encode('utf-8'), hashlib.sha256).digest()
    date_key = sign(('AWS4' + secret_key).encode('utf-8'), date)
    region_key = sign(date_key, region)
    service_key = sign(region_key, service)
    signing_key = sign(service_key, 'aws4_request')
    signature = hmac.new(
        signing_key, string_to_sign.encode('utf-8'), hashlib.sha256
    ).hexdigest()
    authorization = (
        f'AWS4-HMAC-SHA256 Credential={access_key}/{scope}, '
        f'SignedHeaders={signed_headers}, Signature={signature}'
    )
    return urllib.request.Request(url, headers={
        'Authorization': authorization,
        'Host': parts.netloc,
        'X-Amz-Content-Sha256': payload_hash,
        'X-Amz-Date': amz_date,
    })

root = pathlib.Path('/mnt/models')
access_key = os.environ['NF_S3_ACCESS_KEY']
secret_key = os.environ['NF_S3_SECRET_KEY']
for relative, artifact in json.loads(os.environ['NF_MODEL_FILES']).items():
    target = root / relative
    expected = int(artifact.get('size') or 0)
    size_known = bool(artifact.get('size_known'))
    if target.is_file() and size_known and target.stat().st_size == expected:
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.part')
    request = sign_request(artifact['url'], access_key, secret_key)
    with urllib.request.urlopen(request) as response, temporary.open('wb') as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    actual = temporary.stat().st_size
    if size_known and actual != expected:
        raise RuntimeError(
            f'{relative}: downloaded {actual} bytes, expected {expected}'
        )
    temporary.replace(target)
PY
"""

# stdlib-only TCP preflight for llama.cpp RPC predictors. Upstream
# llama-server merely logs "Failed to connect" when a --rpc endpoint is
# unreachable and then keeps serving on the CPU, which lets KServe mark the
# InferenceService Ready while no RPC Worker is attached (silent CPU
# execution). NF already waits for the bound Worker Deployment to report a
# ready replica before creating the ISVC; this in-container retry additionally
# covers Endpoint propagation lag and a Worker restart between that wait and
# predictor start, and turns a persistently unreachable endpoint into a loud
# container exit instead of silent fallback. It is a TCP check only: an open
# port does not prove the Worker's GPU or rocBLAS kernels are healthy. The
# program is embedded as text because the predictor image executes it through
# /bin/sh -c before exec'ing llama-server; tests execute the same text
# directly. NF_RPC_PREFLIGHT_TIMEOUT/INTERVAL are test/operator overrides.
_RPC_PREFLIGHT_PY = r"""
import os
import socket
import sys
import time

raw = os.environ.get("NF_RPC_SERVERS", "")
endpoints = [item.strip() for item in raw.split(",") if item.strip()]
if not endpoints:
    sys.exit(0)
try:
    timeout = max(1.0, float(os.environ.get("NF_RPC_PREFLIGHT_TIMEOUT", "180")))
    interval = max(0.0, float(os.environ.get("NF_RPC_PREFLIGHT_INTERVAL", "3")))
except ValueError:
    timeout, interval = 180.0, 3.0
deadline = time.monotonic() + timeout
attempt = 0
while True:
    attempt += 1
    failures = []
    for endpoint in endpoints:
        host, _, port_text = endpoint.rpartition(":")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        try:
            port = int(port_text)
        except ValueError:
            print(f"rpc preflight: invalid RPC endpoint {endpoint!r}", file=sys.stderr)
            sys.exit(2)
        try:
            with socket.create_connection((host, port), timeout=5.0):
                pass
        except OSError as exc:
            failures.append(f"{endpoint}: {exc}")
    if not failures:
        print(
            f"rpc preflight: connected to {len(endpoints)} RPC endpoint(s) "
            f"after {attempt} attempt(s)",
            flush=True,
        )
        sys.exit(0)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        print(
            f"rpc preflight: RPC endpoint(s) unreachable after {timeout:.0f}s; "
            "refusing to start llama-server and silently fall back to CPU:",
            file=sys.stderr,
            flush=True,
        )
        for failure in failures:
            print(f"  {failure}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(
        "rpc preflight: waiting for RPC endpoint(s): " + "; ".join(failures),
        file=sys.stderr,
        flush=True,
    )
    time.sleep(min(interval, remaining))
"""

# Shell fragment that runs the embedded preflight with the predictor image's
# python3 (the same interpreter the S3 downloader uses). The quoted heredoc
# delimiter prevents shell expansion inside the Python source.
_RPC_PREFLIGHT = "python3 - <<'PY'\n" + _RPC_PREFLIGHT_PY.strip("\n") + "\nPY\n"


def validate_resource_quantity(value: str, field_name: str) -> str:
    """Validate one positive Kubernetes CPU/memory/storage quantity.

    The Kubernetes API rejects malformed resource declarations only after NF
    has submitted a KFP run. Validating with the client's canonical quantity
    parser turns operator input errors into immediate API/worker failures and
    rejects zero or negative requests that could produce unschedulable pods.
    """
    from kubernetes.utils.quantity import parse_quantity

    raw = str(value or "").strip()
    if not raw:
        raise ValueError(f"{field_name} must be a positive Kubernetes quantity")
    try:
        parsed = parse_quantity(raw)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid Kubernetes quantity: {raw}") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return raw


# DIRECT_NFS_KSERVE_UNSUPPORTED explains why an NFS root without a serving PVC
# fails before KFP: Knative rejects direct NFS predictor volumes, so waiting for
# rollout cannot succeed. A configured claim uses the supported PVC branch.
DIRECT_NFS_KSERVE_UNSUPPORTED = (
    "direct NFS model volumes are not supported by the KServe/Knative runtime; "
    "configure a serving PVC for this NFS root or import the artifact to S3"
)


def llm_rollout_timeout_minutes() -> int:
    """Return the validated shared vLLM/Knative/KFP rollout allowance in minutes.

    The same value bounds startupProbe retries and the Knative revision progress
    deadline. Keeping those below or equal to the KFP wait prevents the platform
    default ten-minute revision deadline from killing a large model download.
    """
    minutes = int(config.serving.llm_rollout_timeout_minutes or 120)
    if minutes < 1:
        raise ValueError("serving.llm_rollout_timeout_minutes must be at least 1")
    return minutes


def validate_serving_domain(value: str) -> str:
    """Validate and normalize one customer-supplied ingress hostname.

    Only a bare DNS hostname is accepted; schemes, paths, ports, whitespace,
    and wildcard labels would otherwise produce invalid or ambiguous Traefik
    match rules. The returned lowercase value is safe to persist in metadata
    and use to construct the external OpenAI base URL.
    """
    domain = str(value or "").strip().lower()
    if domain.endswith("."):
        domain = domain[:-1]
    if (
        not domain
        or len(domain) > 253
        or any(
            len(label) > 63
            or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
            for label in domain.split(".")
        )
    ):
        raise ValueError(
            "domain must be a valid DNS hostname without scheme, path, port, or wildcard"
        )
    return domain


def sanitize_k8s_name(s: str) -> str:
    """Sanitize a string into a valid Kubernetes DNS subdomain name."""
    return re.sub(r"[^a-zA-Z0-9.-]", "-", s).lower()


def sanitize_k8s_label(s: str) -> str:
    """Normalize text for one DNS-1035 label component.

    KServe metadata.name and the first IngressRoute hostname label forbid dots.
    Callers compose the returned component after an alphabetic service prefix;
    leading/trailing dashes are removed so the complete label can end cleanly.
    """
    return re.sub(r"[^a-z0-9-]+", "-", str(s or "").lower()).strip("-")


# Knative derives the Configuration "<isvc>-predictor" from the
# InferenceService name; DNS-1035 caps both at 63 chars, so the ISVC name
# itself must stay <= 53. Optimized versions like
# "model-<20-char-id>-job-c25c5ab16221-32035-ir-fp32" easily exceed that
# (the predictor Configuration then fails admission: "not a DNS 1035 label").
ISVC_NAME_MAX = 53


def serving_isvc_name(model_id: str, version: str) -> str:
    """Build the deterministic, length-bounded KServe InferenceService name.

    Short pairs keep the natural ``model-<id>-<version>`` form. Long pairs are
    truncated with a stable 8-char hash of (id, version); the version TAIL is
    preserved (e.g. ``...-32035-ir-fp32``) so the deployed service still reads
    sensibly, and the hash keeps deploy/undeploy/serving-status derivations
    identical and collision-free.
    """
    import hashlib

    mid = sanitize_k8s_label(model_id) or "model"
    ver = sanitize_k8s_label(version) or "version"
    name = f"model-{mid}-{ver}"
    if len(name) <= ISVC_NAME_MAX:
        return name
    digest = hashlib.sha1(f"{mid}/{ver}".encode()).hexdigest()[:8]
    # Fixed pieces: "model-" 6, two separators 2, hash 8 -> 16 chars.
    ver_tail = ver[-12:].strip("-") or "v"
    mid_max = ISVC_NAME_MAX - 16 - len(ver_tail)
    mid_part = mid[:max(1, mid_max)].rstrip("-") or "m"
    return f"model-{mid_part}-{ver_tail}-{digest}"


def _load_onnx_model(model_path: str):
    """Load an ONNX model and return the model proto."""
    try:
        import onnx
        return onnx.load(model_path)
    except Exception:
        return None


def inspect_onnx_model(model_path: str) -> dict:
    """Inspect an ONNX model and extract input/output tensor info.

    Returns a dict with:
    - inputs: list of {name, shape, dtype}
    - outputs: list of {name, shape, dtype}
    - opset_version: int
    - ir_version: int
    """
    model = _load_onnx_model(model_path)
    if not model:
        return {"inputs": [], "outputs": [], "opset_version": 0, "ir_version": 0}

    def _shape_to_list(shape_proto) -> list:
        dims = []
        for d in shape_proto.dim:
            if d.dim_param:
                dims.append(d.dim_param)  # dynamic dimension
            elif d.dim_value:
                dims.append(d.dim_value)
            else:
                dims.append(None)
        return dims

    def _dtype_to_str(dtype_int: int) -> str:
        # ONNX TensorProto.DataType enum
        dtype_map = {
            1: "FLOAT", 2: "UINT8", 3: "INT8", 4: "UINT16",
            5: "INT16", 6: "INT32", 7: "INT64", 8: "STRING",
            9: "BOOL", 10: "FLOAT16", 11: "DOUBLE",
            12: "UINT32", 13: "UINT64", 14: "COMPLEX64", 15: "COMPLEX128",
            16: "BFLOAT16", 17: "INT4", 18: "UINT4", 19: "FLOAT8E4M3FN",
            20: "FLOAT8E4M3FNUZ", 21: "FLOAT8E5M2", 22: "FLOAT8E5M2FNUZ",
        }
        return dtype_map.get(dtype_int, f"TYPE_{dtype_int}")

    inputs = []
    for inp in model.graph.input:
        shape = _shape_to_list(inp.type.tensor_type.shape)
        dtype = _dtype_to_str(inp.type.tensor_type.elem_type)
        inputs.append({"name": inp.name, "shape": shape, "dtype": dtype})

    outputs = []
    for out in model.graph.output:
        shape = _shape_to_list(out.type.tensor_type.shape)
        dtype = _dtype_to_str(out.type.tensor_type.elem_type)
        outputs.append({"name": out.name, "shape": shape, "dtype": dtype})

    opset_version = 0
    for opset in model.opset_import:
        if opset.domain == "" or opset.domain == "ai.onnx":
            opset_version = opset.version
            break

    return {
        "inputs": inputs,
        "outputs": outputs,
        "opset_version": opset_version,
        "ir_version": model.ir_version,
    }


def generate_triton_pbtxt(model_info: dict, model_name: str = "model") -> str:
    """Generate Triton config.pbtxt from ONNX model info.

    Args:
        model_info: dict from inspect_onnx_model()
        model_name: name of the model in Triton model repository

    Returns:
        config.pbtxt content as string
    """
    inputs = model_info.get("inputs", [])
    outputs = model_info.get("outputs", [])

    def _fmt_shape(shape) -> str:
        if not shape:
            return "[-1]"
        dims = []
        for d in shape:
            if d is None or (isinstance(d, str) and not d.isdigit()):
                dims.append("-1")
            else:
                dims.append(str(d))
        return "[" + ",".join(dims) + "]"

    def _triton_dtype(dtype: str) -> str:
        # Map ONNX dtype to Triton dtype
        dtype_map = {
            "FLOAT": "TYPE_FP32",
            "FLOAT16": "TYPE_FP16",
            "BFLOAT16": "TYPE_BF16",
            "INT8": "TYPE_INT8",
            "UINT8": "TYPE_UINT8",
            "INT16": "TYPE_INT16",
            "UINT16": "TYPE_UINT16",
            "INT32": "TYPE_INT32",
            "UINT32": "TYPE_UINT32",
            "INT64": "TYPE_INT64",
            "UINT64": "TYPE_UINT64",
            "BOOL": "TYPE_BOOL",
            "DOUBLE": "TYPE_FP64",
        }
        return dtype_map.get(dtype, "TYPE_FP32")

    lines = [
        f'name: "{model_name}"',
        'backend: "onnxruntime"',
        "max_batch_size: 0",
        "",
        "input [",
    ]

    for inp in inputs:
        lines.append("  {")
        lines.append(f'    name: "{inp["name"]}"')
        lines.append(f'    data_type: {_triton_dtype(inp["dtype"])}')
        lines.append(f'    dims: {_fmt_shape(inp["shape"])}')
        lines.append("  }")

    lines.append("]")
    lines.append("")
    lines.append("output [")
    for out in outputs:
        lines.append("  {")
        lines.append(f'    name: "{out["name"]}"')
        lines.append(f'    data_type: {_triton_dtype(out["dtype"])}')
        lines.append(f'    dims: {_fmt_shape(out["shape"])}')
        lines.append("  }")
    lines.append("]")

    return "\n".join(lines)


def download_model_from_s3(model_uri: str, dest_path: str) -> bool:
    """Download a model from S3, rejecting incomplete credentials before boto3."""
    if not model_uri.startswith("s3://"):
        return False
    access_key, secret_key = require_s3_credentials(
        config.storage.s3_access_key,
        config.storage.s3_secret_key,
        scope="storage.s3",
    )
    try:
        import boto3

        rest = model_uri[len("s3://"):]
        bucket, key = rest.split("/", 1)
        s3 = boto3.client(
            "s3",
            endpoint_url=config.serving.download_url_base.rstrip("/"),
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1",
        )
        s3.download_file(bucket, key, dest_path)
        return True
    except Exception:
        return False


def generate_runtime_config(runtime_type: str, model_uri: str, model_name: str = "model") -> dict:
    """Generate runtime-specific configuration for the given model.

    Returns a dict with:
    - serve_cmd: the command to run in the container
    - config_files: dict of {filename: content} for any config files
    - env: dict of environment variables
    - metadata: dict of metadata to store in model version
    """
    # Download model for inspection if needed
    import tempfile
    import os
    model_info = {"inputs": [], "outputs": []}

    # For Triton, we need model info
    is_triton = "triton" in runtime_type.lower()

    if is_triton and model_uri:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            if download_model_from_s3(model_uri, tmp_path):
                model_info = inspect_onnx_model(tmp_path)
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    runtime_lower = runtime_type.lower()

    if "triton" in runtime_lower:
        # Generate Triton config.pbtxt
        pbtxt = generate_triton_pbtxt(model_info, "model")
        return {
            "serve_cmd": (
                "mkdir -p /models/model/1 && "
                f'curl -sf -o /models/model/1/model.onnx "{{download_url}}" && '
                f"printf \'{pbtxt.replace(chr(92), chr(92)*2).replace(chr(39), chr(39)+chr(34)+chr(39)+chr(34)+chr(39)).replace(chr(10), chr(92)+chr(110))}\' > /models/model/config.pbtxt && "
                f"ls -la /models/model/1/ && "
                f"exec tritonserver --model-repository=/models --model-control-mode=explicit "
                f"--load-model=model --http-port=8000 --grpc-port=8001"
            ),
            "config_files": {"config.pbtxt": pbtxt},
            "metadata": {
                "runtime": "triton",
                "model_info": model_info,
                "generated_pbtxt": pbtxt,
            },
        }
    elif "openvino" in runtime_lower:
        return {
            "serve_cmd": (
                "mkdir -p /tmp/models/model/1 && "
                'curl -sf -o /tmp/models/model/1/model.onnx "{download_url}" && '
                "ls -la /tmp/models/model/1/ && "
                "exec /ovms/bin/ovms --model_path=/tmp/models/model --model_name=model "
                "--port=9001 --rest_port=8080"
            ),
            "config_files": {},
            "metadata": {
                "runtime": "openvino",
                "model_info": model_info,
            },
        }
    else:
        # Default fallback
        return {
            "serve_cmd": (
                "mkdir -p /models/model/1 && "
                'curl -sf -o /models/model/1/model.onnx "{download_url}" && '
                "ls -la /models/model/1/ && "
                "exec python -m http.server 8080"
            ),
            "config_files": {},
            "metadata": {"runtime": runtime_type},
        }


@dataclass
class InferenceServiceSpec:
    """Spec for creating an inference service."""
    name: str
    namespace: str
    model_uri: str
    runtime_image: str = ""
    runtime_type: str = "openvino"
    # Authoritative registered format avoids losing GGUF/HF detection when the
    # worker normalizes a direct artifact URI into its download-prefix root.
    artifact_format: str = ""
    # Externally managed ggml-rpc Worker endpoints for llama.cpp only.
    rpc_servers: list[str] = field(default_factory=list)
    gpu: str = "0"
    # Optional Kubernetes hostname pin; empty preserves scheduler placement.
    node: str = ""
    # Optional candidate hostnames for restricted scheduler placement; mutually
    # exclusive with ``node`` and rendered as a required nodeAffinity In term.
    nodes: list[str] = field(default_factory=list)
    gpu_count: int = 1
    tensor_parallel_size: Optional[int] = None
    max_model_len: Optional[int] = None
    # Structured llama.cpp performance flags, already validated at the API and
    # normalized again here for legacy queued tasks and direct manifest callers.
    llama_cpp_options: dict[str, Any] = field(default_factory=dict)
    # Structured vLLM engine flags for HuggingFace serving; validated at the API
    # and normalized again here for legacy queued tasks.
    vllm_options: dict[str, Any] = field(default_factory=dict)
    cpu_request: str = "1"
    memory_request: str = "2Gi"
    replicas: int = 1
    env: dict = field(default_factory=dict)
    # Relative paths of every object in a HuggingFace model directory. The
    # worker lists the S3 prefix because predictors do not receive List permission.
    model_files: list[str] = field(default_factory=list)
    # Exact object sizes keyed by normalized relative path, used to verify
    # completed downloads and skip intact files after a container restart.
    model_file_sizes: dict[str, int] = field(default_factory=dict)
    # Total LIST size in bytes; scheduler ephemeral-storage requests use it so
    # a large S3 bundle cannot land on a node without enough writable disk.
    model_size_bytes: int = 0
    # Primary relative artifact for non-LLM NFS bundles and GGUF selection.
    model_primary_file: str = ""
    # Administrator-approved NFS source. nfs_path is the absolute export directory
    # containing this version. Serving uses nfs_pvc_claim at the approved root and
    # nfs_sub_path as the model directory inside that PVC; no S3 copy is made.
    nfs_server: str = ""
    nfs_path: str = ""
    nfs_pvc_claim: str = ""
    nfs_sub_path: str = ""
    domain: str = ""
    ingress_class: str = "traefik"
    convert_to_onnx: bool = False  # True when the model is a .pt needing ONNX export


class K8sService:
    """KServe deploy/undeploy facade backed by KFP cluster-op pipelines.

    No kubectl / kubernetes calls happen here: NF containers have no cluster
    access (by design). All mutations go through KFP, lists via the DB.
    """

    def __init__(
        self,
        namespace: str = "nereidforge",
        cancel_check: Optional[Callable[[str], None]] = None,
        on_creation_run: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Bind a namespace and optional task-owned KFP run hooks.

        The cancellation hook receives only the run id created by this service
        invocation. Worker deployments use it to interrupt long waits and
        terminate that exact conversion/rollout run. ``on_creation_run`` is
        called right after the InferenceService apply run is accepted so the
        Worker can persist its id as a durable lease fence. API-side services
        leave both unset.
        """
        self.namespace = namespace
        self._cancel_check = cancel_check
        self._on_creation_run = on_creation_run

    # -- manifest builders ---------------------------------------------------

    def _isvc_manifest(self, spec: InferenceServiceSpec) -> dict:
        """Build the KServe InferenceService manifest."""
        ns = spec.namespace or self.namespace
        if not spec.name:
            raise ValueError("name is required")
        if len(spec.name) > ISVC_NAME_MAX or not re.fullmatch(
            r"[a-z]([-a-z0-9]*[a-z0-9])?", spec.name
        ):
            raise ValueError(
                "InferenceService name must be a DNS-1035 label of at most "
                f"{ISVC_NAME_MAX} characters; use serving_isvc_name()"
            )
        cpu_req = validate_resource_quantity(spec.cpu_request or "1", "cpu_request")
        mem_req = validate_resource_quantity(spec.memory_request or "2Gi", "memory_request")
        gpu = spec.gpu or "0"
        node = normalize_node_name(spec.node)
        if node and spec.nodes:
            raise ValueError("node and nodes are mutually exclusive")
        nodes: list[str] = []
        seen_nodes: set[str] = set()
        for raw_node in spec.nodes or []:
            candidate = normalize_node_name(raw_node)
            if not candidate:
                raise ValueError("nodes entries must be non-empty Kubernetes node names")
            if candidate not in seen_nodes:
                seen_nodes.add(candidate)
                nodes.append(candidate)
        nodes.sort()
        runtime_type = spec.runtime_type or "openvino"
        rt_lower = runtime_type.lower()
        is_triton = "triton" in rt_lower
        is_openvino = "openvino" in rt_lower
        artifact_fmt = spec.artifact_format or serving_format(spec.model_uri)
        is_llama = is_llama_cpp_runtime(runtime_type)
        is_vllm = is_vllm_runtime(runtime_type) or artifact_fmt == FORMAT_HUGGINGFACE
        is_llm = is_vllm or is_llama
        rpc_servers = normalize_rpc_endpoints(spec.rpc_servers, required=is_llama)
        if is_llama and artifact_fmt and artifact_fmt != FORMAT_GGUF:
            raise ValueError("llama.cpp RPC supports only GGUF model artifacts")
        if artifact_fmt == FORMAT_GGUF and not is_llama:
            raise ValueError("GGUF artifacts require the llama.cpp RPC runtime")
        if is_vllm and artifact_fmt == FORMAT_GGUF:
            raise ValueError("vLLM deployment requires a HuggingFace model directory, not GGUF")
        gpu_count = int(spec.gpu_count or 1)
        if gpu_count < 1:
            raise ValueError("gpu_count must be at least 1")
        tensor_parallel_size = int(spec.tensor_parallel_size or gpu_count)
        if tensor_parallel_size > gpu_count:
            raise ValueError("tensor_parallel_size cannot exceed gpu_count")
        if is_llama and gpu_count != 1:
            raise ValueError(
                "the llama.cpp RPC main predictor does not request local GPUs; "
                "configure accelerators on the external RPC Workers"
            )
        if not is_vllm and spec.tensor_parallel_size is not None:
            raise ValueError("tensor_parallel_size applies only to single-node vLLM")
        if spec.max_model_len is not None and int(spec.max_model_len) < 1:
            raise ValueError("max_model_len must be at least 1")
        if spec.max_model_len is not None and not is_llm:
            raise ValueError("max_model_len applies only to LLM runtimes")
        llama_cpp_options = (
            normalize_llama_cpp_options(spec.llama_cpp_options)
            if is_llama else {}
        )
        if spec.llama_cpp_options and not is_llama:
            raise ValueError("llama_cpp_options apply only to llama.cpp RPC")
        vllm_options = (
            normalize_vllm_options(spec.vllm_options)
            if is_vllm else {}
        )
        if spec.vllm_options and not is_vllm:
            raise ValueError("vllm_options apply only to the HuggingFace/vLLM runtime")
        model_size_bytes = int(spec.model_size_bytes or 0)
        if model_size_bytes < 0:
            raise ValueError("model_size_bytes cannot be negative")
        nfs_server = str(spec.nfs_server or "").strip()
        nfs_path = str(spec.nfs_path or "").strip()
        direct_nfs = bool(nfs_server or nfs_path)
        nfs_pvc_claim = str(spec.nfs_pvc_claim or "").strip()
        nfs_sub_path = (
            normalize_artifact_relative_path(spec.nfs_sub_path)
            if str(spec.nfs_sub_path or "").strip()
            else ""
        )
        if direct_nfs and not nfs_pvc_claim:
            raise ValueError(DIRECT_NFS_KSERVE_UNSUPPORTED)
        if nfs_pvc_claim and not direct_nfs:
            raise ValueError("an NFS PVC claim requires the matching NFS source")
        if nfs_pvc_claim and (
            len(nfs_pvc_claim) > 63
            or not re.fullmatch(PVC_NAME_PATTERN, nfs_pvc_claim)
        ):
            raise ValueError("NFS PVC claim name is not a valid Kubernetes name")
        if direct_nfs:
            if (
                not nfs_server
                or any(char.isspace() for char in nfs_server)
                or "/" in nfs_server
                or not nfs_path.startswith("/")
                or "\x00" in nfs_path
                or ".." in nfs_path.split("/")
            ):
                raise ValueError("direct NFS source has an invalid server or export path")
            nfs_path = re.sub(r"/+", "/", nfs_path).rstrip("/") or "/"
        # Resolve the requested accelerator once for the whole manifest:
        # extended resource (scheduling + /dev injection), OVMS target device
        # and the NEO-enabled XPU image all derive from the same selection.
        from app.services.accelerators import ACCELERATOR_PROFILES, normalize_vendor

        vendor = normalize_vendor(gpu) or "cpu"
        if is_llama and vendor != "cpu":
            raise ValueError(
                "llama.cpp RPC's main predictor is CPU-only; select accelerator "
                "resources on the external RPC Workers instead"
            )
        accel = ACCELERATOR_PROFILES.get(vendor, ACCELERATOR_PROFILES["cpu"])
        gpu_resource = accel["resource"]
        if (node or nodes) and not gpu_resource and not is_llama:
            raise ValueError(
                "node selection requires an accelerator vendor; only the "
                "llama.cpp RPC main predictor supports CPU-only node placement"
            )
        node_selector = dict(accel.get("node_selector") or {})
        if node:
            # This is a hard scheduling constraint. The API validates that the
            # node currently advertises the requested resource, while Kubernetes
            # remains responsible for free-device and all other Pod scheduling.
            node_selector["kubernetes.io/hostname"] = node
        predictor_affinity: dict[str, Any] = {}
        if nodes:
            # Multiple candidate nodes need nodeAffinity because nodeSelector
            # cannot express an In-list; Kubernetes still chooses the final node.
            predictor_affinity = {
                "nodeAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": {
                        "nodeSelectorTerms": [{
                            "matchExpressions": [{
                                "key": "kubernetes.io/hostname",
                                "operator": "In",
                                "values": nodes,
                            }],
                        }],
                    },
                },
            }
        is_intel_gpu = vendor == "intel" and is_openvino and gpu_resource
        image = spec.runtime_image or ""
        if not image:
            if is_llama:
                img_key = "llama_cpp_rpc"
            elif is_vllm:
                # vLLM ships independent CUDA/ROCm/XPU images; pick the one
                # matching the selected accelerator vendor (no shared CUDA-only
                # tag that cannot load on non-NVIDIA silicon).
                image = vllm_serving_image(vendor)
                img_key = "vllm"
            else:
                img_key = "triton" if is_triton else ("openvino" if is_openvino else rt_lower)
            if not image:
                image = config.serving.runtime_images.get(img_key) or list(config.serving.runtime_images.values())[0]
        if is_intel_gpu:
            image = config.serving.runtime_images.get("openvino_xpu") or image

        # Convert s3:// model URI to a SeaweedFS HTTP URL the container can curl.
        def _to_http(uri: str) -> str:
            if not uri.startswith("s3://"):
                return uri
            rest = uri[len("s3://"):]
            bucket, separator, key = rest.partition("/")
            # Model/version names are user-controlled, so encode spaces, '#',
            # '?' and similar characters before the URL is signed. Preserve '/'
            # in object keys; each HF member is appended and encoded separately.
            encoded = quote(bucket, safe="")
            if separator:
                encoded += "/" + quote(key, safe="/")
            return config.serving.download_url_base.rstrip("/") + "/" + encoded

        download_url = _to_http(spec.model_uri)
        if artifact_fmt == FORMAT_OPENVINO_IR and is_triton:
            raise ValueError(
                "OpenVINO IR (.xml/.bin) artifacts require the openvino runtime, "
                "not Triton"
            )

        # OVMS device selection: the OpenVINO GPU plugin requires an explicit
        # --target_device; CPU is the OVMS default.
        ov_device = " --target_device GPU" if is_intel_gpu else ""
        serving_port = int(config.serving.serving_port or 8080)
        rollout_minutes = llm_rollout_timeout_minutes() if is_llm else 0
        predictor_annotations: dict[str, str] = {}
        if is_llm:
            # KServe copies spec.predictor.annotations onto its Knative Service
            # (verified in KServe's predictor controller); setting this on the
            # top-level ISVC metadata would not override the 600s global default.
            predictor_annotations["serving.knative.dev/progress-deadline"] = (
                f"{rollout_minutes}m"
            )
        container_env = {str(key): str(value) for key, value in spec.env.items()}
        secret_env: list[dict] = []
        probes: dict = {}
        volume_mounts: list[dict] = []
        volumes: list[dict] = []
        if is_llm:
            if not spec.model_files:
                raise ValueError(
                    "LLM deployment requires the exact S3 model file list"
                )
            relative_files = [
                normalize_artifact_relative_path(raw_path)
                for raw_path in spec.model_files
            ]
            model_root_uri = spec.model_uri
            if is_llama:
                if len(relative_files) != 1 or not relative_files[0].lower().endswith(".gguf"):
                    raise ValueError("llama.cpp RPC requires exactly one primary .gguf object")
                # The worker passes the parent prefix after listing the object;
                # accepting a direct .gguf URI here also keeps the manifest
                # builder safe for focused callers and older task payloads.
                if model_root_uri.split("?", 1)[0].rstrip("/").lower().endswith(".gguf"):
                    model_root_uri = model_root_uri.rstrip("/").rsplit("/", 1)[0] + "/"
            if is_llama:
                container_env["NF_MODEL_RELATIVE_PATH"] = relative_files[0]
            if not direct_nfs:
                model_root = _to_http(model_root_uri).rstrip("/")
                files = {}
                for relative in relative_files:
                    files[relative] = {
                        "url": f"{model_root}/{quote(relative, safe='/')}",
                        "size": int(spec.model_file_sizes.get(relative, 0) or 0),
                        # A zero-byte object is valid and must be reusable too; an
                        # absent size means unknown, not a known empty object.
                        "size_known": relative in spec.model_file_sizes,
                    }
                secret_name = config.serving.model_s3_secret_name
                secret_env = [
                    {
                        "name": "NF_S3_ACCESS_KEY",
                        "valueFrom": {"secretKeyRef": {
                            "name": secret_name,
                            "key": config.serving.model_s3_access_key_key,
                        }},
                    },
                    {
                        "name": "NF_S3_SECRET_KEY",
                        "valueFrom": {"secretKeyRef": {
                            "name": secret_name,
                            "key": config.serving.model_s3_secret_key_key,
                        }},
                    },
                ]
                container_env["NF_MODEL_FILES"] = json.dumps(files, sort_keys=True)
            # S3 bundles authenticate every GET through SigV4 before starting
            # the server. Existing full-size files survive process restarts.
            # Direct NFS starts immediately against the read-only mount.
            download_prefix = "" if direct_nfs else _S3_DOWNLOADER
            if is_vllm:
                container_env.update({
                    "HF_HOME": "/tmp",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "VLLM_CONFIG_ROOT": "/tmp",
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                })
                # Map validated vLLM options to fixed flags. Booleans emit the
                # correct --flag/--no-flag pair; every other value is a whitelisted
                # token or a range-checked number, so interpolation cannot
                # introduce additional arguments. Topology controls (model path,
                # served name, host, port, tensor-parallel width) stay owned by NF.
                vllm_option_args = ""
                for key in (
                    "gpu_memory_utilization", "max_num_seqs",
                    "max_num_batched_tokens", "swap_space", "dtype",
                    "distributed_executor_backend", "kv_cache_dtype",
                    "quantization",
                ):
                    if key in vllm_options:
                        vllm_option_args += (
                            f" --{key.replace('_', '-')} {vllm_options[key]}"
                        )
                for key in ("enable_prefix_caching", "enforce_eager"):
                    if key in vllm_options:
                        flag = (
                            f"--{key.replace('_', '-')}"
                            if vllm_options[key]
                            else f"--no-{key.replace('_', '-')}"
                        )
                        vllm_option_args += f" {flag}"
                # The official vLLM image provides python3 but no python alias.
                serve_cmd = (
                    download_prefix
                    + "exec python3 -m vllm.entrypoints.openai.api_server"
                    " --model /mnt/models --served-model-name model"
                    f" --host 0.0.0.0 --port {serving_port}"
                    f" --tensor-parallel-size {tensor_parallel_size}"
                    + (f" --max-model-len {int(spec.max_model_len)}" if spec.max_model_len else "")
                    + vllm_option_args
                )
            else:
                container_env.update({
                    "NF_RPC_SERVERS": ",".join(rpc_servers),
                    "NF_MAX_MODEL_LEN": str(int(spec.max_model_len or 0)),
                })
                # Values come from the strict whitelist above, so direct shell
                # interpolation cannot introduce additional arguments. Keep
                # topology controls such as --rpc, -ngl and split-mode owned by
                # NF rather than exposing a free-form args override. The
                # drafter filename is user-selected text and therefore joins
                # RPC and the model path in the environment instead of shell
                # interpolation (NF_SPEC_DRAFT_MODEL_FILE below).
                option_flags = (
                    ("parallel", "--parallel"),
                    ("threads", "--threads"),
                    ("ubatch_size", "--ubatch-size"),
                    ("cache_type_k", "--cache-type-k"),
                    ("cache_type_v", "--cache-type-v"),
                    ("flash_attn", "--flash-attn"),
                    ("spec_type", "--spec-type"),
                    ("spec_draft_n_max", "--spec-draft-n-max"),
                    ("spec_draft_ngl", "--spec-draft-ngl"),
                    ("spec_draft_threads", "--spec-draft-threads"),
                    ("spec_draft_threads_batch", "--spec-draft-threads-batch"),
                    ("spec_draft_cache_type_k", "--spec-draft-type-k"),
                    ("spec_draft_cache_type_v", "--spec-draft-type-v"),
                    ("spec_ngram_mod_n_min", "--spec-ngram-mod-n-min"),
                    ("spec_ngram_mod_n_max", "--spec-ngram-mod-n-max"),
                    ("spec_ngram_mod_n_match", "--spec-ngram-mod-n-match"),
                    ("spec_ngram_simple_size_n", "--spec-ngram-simple-size-n"),
                )
                llama_option_args = "".join(
                    f" {flag} {llama_cpp_options[key]}"
                    for key, flag in option_flags
                    if key in llama_cpp_options
                )
                # RPC endpoints, the relative filename, and the drafter GGUF
                # are passed through the environment after strict validation,
                # never interpolated into shell syntax. llama.cpp distributes
                # layers across the external devices according to its upstream
                # memory policy.
                if llama_cpp_options.get("spec_draft_model_file"):
                    container_env["NF_SPEC_DRAFT_MODEL_FILE"] = str(
                        llama_cpp_options["spec_draft_model_file"]
                    )
                    llama_option_args += (
                        ' --spec-draft-model "/mnt/models/$NF_SPEC_DRAFT_MODEL_FILE"'
                    )
                if llama_cpp_options.get("api_key"):
                    container_env["NF_LLAMA_API_KEY"] = str(
                        llama_cpp_options["api_key"]
                    )
                    llama_option_args += ' --api-key "$NF_LLAMA_API_KEY"'
                serve_cmd = (
                    # Fail the container if the preflight or model downloader
                    # fails; without shell errexit the following exec could
                    # still start llama-server in a degraded mode.
                    "set -eu\n"
                    # Gate on RPC reachability before the long model download
                    # and llama-server startup so a missing Worker fails the
                    # container loudly instead of degrading to silent CPU use.
                    + _RPC_PREFLIGHT
                    + download_prefix
                    + "set -- /app/llama-server"
                    ' --model "/mnt/models/$NF_MODEL_RELATIVE_PATH"'
                    " --alias model"
                    f" --host 0.0.0.0 --port {serving_port}"
                    ' --rpc "$NF_RPC_SERVERS" --n-gpu-layers 99'
                    + llama_option_args
                    + "\n"
                    'if [ "$NF_MAX_MODEL_LEN" -gt 0 ]; then'
                    ' set -- "$@" --ctx-size "$NF_MAX_MODEL_LEN"; fi\n'
                    'exec "$@"'
                )
            # With --api-key set, llama.cpp v1.2 enforces auth on /v1/models
            # (only /health and /v1/health stay public), so the unauthenticated
            # probe would receive 401 and the revision would never become Ready.
            # /health reports 503 while the model is loading and 200 once ready,
            # which is exactly the startup/readiness signal these probes need.
            # Unauthenticated deployments keep the historical /v1/models probe.
            probe_path = (
                "/health"
                if is_llama and llama_cpp_options.get("api_key")
                else "/v1/models"
            )
            http_probe = {
                "httpGet": {"path": probe_path, "port": serving_port},
                "timeoutSeconds": 10,
            }
            startup_initial_delay = 30
            startup_period = 30
            probes = {
                "startupProbe": {
                    **http_probe,
                    "initialDelaySeconds": startup_initial_delay,
                    "periodSeconds": startup_period,
                    # Keep the probe allowance within the Knative progress
                    # deadline instead of letting a fixed threshold race it.
                    "failureThreshold": max(1, (
                        rollout_minutes * 60 - startup_initial_delay
                    ) // startup_period),
                    "successThreshold": 1,
                },
                "readinessProbe": {
                    **http_probe,
                    "periodSeconds": 10,
                    "failureThreshold": 3,
                    "successThreshold": 1,
                    "timeoutSeconds": 5,
                },
            }
            volume_mounts = [
                {"name": "devshm", "mountPath": "/dev/shm"},
                {
                    "name": "model-bundle",
                    "mountPath": "/mnt/models",
                    **({"readOnly": True} if direct_nfs else {}),
                    **(
                        {"subPath": nfs_sub_path}
                        if direct_nfs and nfs_sub_path
                        else {}
                    ),
                },
            ]
            volumes = [
                {"name": "devshm", "emptyDir": {"medium": "Memory"}},
                (
                    {
                        "name": "model-bundle",
                        "persistentVolumeClaim": {
                            "claimName": nfs_pvc_claim,
                            "readOnly": True,
                        },
                    }
                    if direct_nfs
                    else {"name": "model-bundle", "emptyDir": {}}
                ),
            ]
        elif is_triton:
            pbtxt = config.serving.triton_config_pbtxt
            esc = pbtxt.replace("\\", "\\\\").replace("'", "'\"'\"'")
            esc = "\\n".join(line for line in esc.split("\n"))
            if direct_nfs:
                primary = normalize_artifact_relative_path(spec.model_primary_file)
                container_env["NF_MODEL_PRIMARY_PATH"] = primary
                model_fetch = (
                    'ln -s "/mnt/models/$NF_MODEL_PRIMARY_PATH" '
                    "/models/model/1/model.onnx"
                )
            else:
                model_fetch = f'curl -sf -o /models/model/1/model.onnx "{download_url}"'
            serve_cmd = (
                "mkdir -p /models/model/1 && "
                f"{model_fetch} && "
                f'printf \'{esc}\' > /models/model/config.pbtxt && '
                f"ls -la /models/model/1/ && "
                f"exec tritonserver --model-repository=/models --model-control-mode=explicit"
                f" --load-model=model --http-port={config.serving.serving_port} --grpc-port=9001"
            )
        elif artifact_fmt == FORMAT_OPENVINO_IR:
            # IR is a (model.xml graph, model.bin weights) pair -- OVMS loads
            # an IR directory when both files share a basename. S3 fetches both;
            # direct NFS links the registered pair into OVMS's local directory.
            if direct_nfs:
                primary = normalize_artifact_relative_path(spec.model_primary_file)
                bin_relative = ir_companion_bin(primary)
                if not bin_relative:
                    raise ValueError("OpenVINO IR deployment requires one primary .xml file")
                container_env["NF_MODEL_PRIMARY_PATH"] = primary
                container_env["NF_MODEL_BIN_PATH"] = bin_relative
                model_fetch = (
                    'ln -s "/mnt/models/$NF_MODEL_PRIMARY_PATH" '
                    "/tmp/models/model/1/model.xml && "
                    'ln -s "/mnt/models/$NF_MODEL_BIN_PATH" '
                    "/tmp/models/model/1/model.bin"
                )
            else:
                bin_url = _to_http(ir_companion_bin(spec.model_uri) or spec.model_uri)
                model_fetch = (
                    f'curl -sf -o /tmp/models/model/1/model.xml "{download_url}" && '
                    f'curl -sf -o /tmp/models/model/1/model.bin "{bin_url}"'
                )
            serve_cmd = (
                "mkdir -p /tmp/models/model/1 && "
                f"{model_fetch} && "
                "ls -la /tmp/models/model/1/ && "
                f"exec /ovms/bin/ovms --model_path=/tmp/models/model --model_name=model"
                f" --port=9001 --rest_port={config.serving.serving_port}{ov_device}"
            )
        else:
            if direct_nfs:
                primary = normalize_artifact_relative_path(spec.model_primary_file)
                container_env["NF_MODEL_PRIMARY_PATH"] = primary
                model_fetch = (
                    'ln -s "/mnt/models/$NF_MODEL_PRIMARY_PATH" '
                    "/tmp/models/model/1/model.onnx"
                )
            else:
                model_fetch = (
                    f'curl -sf -o /tmp/models/model/1/model.onnx "{download_url}"'
                )
            serve_cmd = (
                "mkdir -p /tmp/models/model/1 && "
                f"{model_fetch} && "
                "ls -la /tmp/models/model/1/ && "
                f"exec /ovms/bin/ovms --model_path=/tmp/models/model --model_name=model"
                f" --port=9001 --rest_port={config.serving.serving_port}{ov_device}"
            )
        if direct_nfs and not is_llm:
            # Non-LLM runtimes keep their small local config/model directory;
            # only the registered artifact remains on the read-only NFS mount.
            volume_mounts = [{
                "name": "model-bundle",
                "mountPath": "/mnt/models",
                "readOnly": True,
                **({"subPath": nfs_sub_path} if nfs_sub_path else {}),
            }]
            volumes = [{
                "name": "model-bundle",
                "persistentVolumeClaim": {
                    "claimName": nfs_pvc_claim,
                    "readOnly": True,
                },
            }]
        limits: dict = {"cpu": cpu_req, "memory": mem_req}
        requests: dict = {"cpu": cpu_req, "memory": mem_req}
        if gpu_resource:
            # Kubernetes defaults an omitted extended-resource request to its
            # limit; set both explicitly so the submitted manifest itself is
            # unambiguous. The Intel device plugin injects /dev/dri once
            # gpu.intel.com/xe is granted.
            limits[gpu_resource] = str(gpu_count)
            requests[gpu_resource] = str(gpu_count)
        if is_llm and not direct_nfs and model_size_bytes > 0:
            # Request the actual LISTed S3 bundle bytes. This is a scheduling
            # floor, not a model-size ceiling; no limit is imposed on cache/temp use.
            requests["ephemeral-storage"] = str(model_size_bytes)
        container = {
            "image": image,
            "command": ["/bin/sh", "-c", serve_cmd],
            "ports": [{"containerPort": serving_port, "protocol": "TCP"}],
            "resources": {
                "requests": requests,
                "limits": limits,
            },
            **({"env": [
                {"name": key, "value": value}
                for key, value in container_env.items()
            ] + secret_env} if container_env or secret_env else {}),
            **probes,
            **({"volumeMounts": volume_mounts} if volume_mounts else {}),
            # See _gpu_security_context: OVMS as uid 5000 makes NEO enumerate
            # zero GPUs; Intel GPU deploys run root.
            **self._gpu_security_context(is_intel_gpu),
        }
        predictor: dict[str, Any] = {
            **({"annotations": predictor_annotations} if predictor_annotations else {}),
            "serviceAccountName": "kserve",
            **({"nodeSelector": node_selector} if node_selector else {}),
            **({"affinity": predictor_affinity} if predictor_affinity else {}),
            **({"volumes": volumes} if volumes else {}),
        }
        if is_llama:
            # KServe treats a non-HuggingFace ModelSpec without storageUri or
            # storageSpec as a multi-model predictor and injects an agent plus
            # an emptyDir mount at /mnt/models. That collides with our direct
            # NFS/S3 model bundle mount, so llama.cpp uses an explicit custom
            # predictor container to bypass ModelSpec detection.
            predictor["containers"] = [{
                "name": "kserve-container",
                **container,
            }]
        elif is_vllm:
            # ModelSpec deliberately has no container name: KServe reserves the
            # runtime's "kserve-container" name and rejects it on model itself.
            # HuggingFace ModelSpecs are exempt from MMS agent injection.
            predictor["model"] = {
                "modelFormat": {
                    "name": "huggingface",
                },
                "runtime": runtime_object_name(RUNTIME_VLLM),
                "protocolVersion": "v1",
                **container,
            }
        else:
            predictor["containers"] = [{
                "name": "kserve-container",
                **container,
            }]
        return {
            "apiVersion": "serving.kserve.io/v1beta1",
            "kind": "InferenceService",
            "metadata": {
                "name": spec.name,
                "namespace": ns,
                "labels": {"nereidforge/runtime": runtime_type},
            },
            "spec": {"predictor": predictor},
        }

    def _llm_runtime_manifest(self, spec: InferenceServiceSpec) -> dict | None:
        """Build the namespace-scoped runtime referenced by an LLM ISVC.

        These runtimes contain only stable format selection and the default
        image. All deployment-specific settings stay in the ISVC model spec so
        changing resources, context, or RPC endpoints changes the ISVC
        generation and produces a new Knative revision. Shared runtimes are
        intentionally retained after an ISVC is deleted.
        """
        is_llama = is_llama_cpp_runtime(spec.runtime_type)
        is_vllm = is_vllm_runtime(spec.runtime_type) or (
            (spec.artifact_format or "") == FORMAT_HUGGINGFACE
        )
        if not (is_llama or is_vllm):
            return None
        runtime_name = runtime_object_name(
            RUNTIME_LLAMA_CPP_RPC if is_llama else RUNTIME_VLLM
        )
        model_format = FORMAT_GGUF if is_llama else FORMAT_HUGGINGFACE
        image_key = "llama_cpp_rpc" if is_llama else "vllm"
        image = (
            config.serving.runtime_images.get(image_key)
            or (
                nf_image("inference/model-server-llama-cpp")
                if is_llama
                else serving_image("vllm")
            )
        )
        return {
            "apiVersion": "serving.kserve.io/v1alpha1",
            "kind": "ServingRuntime",
            "metadata": {
                "name": runtime_name,
                "namespace": spec.namespace or self.namespace,
                "labels": {"app.kubernetes.io/managed-by": "nereidforge"},
            },
            "spec": {
                "supportedModelFormats": [{
                    "name": model_format,
                    # NF always sets model.runtime explicitly; disabling
                    # autoSelect prevents ambiguous runtime choice for clients.
                    "autoSelect": False,
                }],
                "protocolVersions": ["v1"],
                "containers": [{
                    "name": "kserve-container",
                    "image": image,
                }],
            },
        }

    @staticmethod
    def _gpu_security_context(intel_gpu: bool) -> dict:
        """Container securityContext for an Intel GPU deploy.

        OVMS runs as uid 5000 in the upstream image; with that uid the NEO
        OpenCL runtime (26.x) silently enumerates ZERO platforms even though
        the device plugin hands it a chowned /dev/dri node — the same failure
        reproduces in the trainer image forced to uid 5000, while uid 1000
        and root both enumerate the Arc. Root is the upstream-supported OVMS
        run mode; CPU deploys and the CPU image stay untouched (B580-verified).
        """
        if intel_gpu:
            return {"securityContext": {"runAsUser": 0, "runAsGroup": 0}}
        return {}

    @staticmethod
    def _ingress_manifest(name: str, ns: str, domain: str) -> dict:
        """Traefik IngressRoute manifest routing the domain to the predictor."""
        # Initial target is a deterministic placeholder; the actual service
        # does not exist yet at apply time. The cluster_deploy_pipeline
        # repoints this IngressRoute to the active revision's private Knative
        # ServerlessService (found by serving.knative.dev/revision label, not
        # by name) once the InferenceService is Ready
        # (apply_manifests_step.reconcile_ingress_targets), so redeploys
        # (which create revision 00002, ...) never keep serving the stale one.
        return {
            "apiVersion": "traefik.io/v1alpha1",
            "kind": "IngressRoute",
            "metadata": {"name": name, "namespace": ns},
            "spec": {
                "entryPoints": ["web"],
                "routes": [
                    {
                        "match": f"Host(`{domain}`)",
                        "kind": "Rule",
                        "services": [
                            {"name": f"{name}-predictor-00001-private", "port": 80}
                        ],
                    }
                ],
            },
        }

    @staticmethod
    def _isvc_delete_manifest(name: str, ns: str) -> dict:
        return {
            "apiVersion": "serving.kserve.io/v1beta1",
            "kind": "InferenceService",
            "metadata": {"name": name, "namespace": ns},
        }

    @staticmethod
    def _ingress_delete_manifest(name: str, ns: str) -> dict:
        return {
            "apiVersion": "traefik.io/v1alpha1",
            "kind": "IngressRoute",
            "metadata": {"name": name, "namespace": ns},
        }

    # -- cluster mutations (delegated to KFP) -------------------------------

    def create_inference_service(self, spec: InferenceServiceSpec) -> str:
        """Deploy an InferenceService (+ optional Traefik ingress) via KFP."""
        ns = spec.namespace or self.namespace
        isvc_manifest = self._isvc_manifest(spec)
        is_llm = (
            is_llm_runtime(spec.runtime_type)
            or spec.artifact_format == FORMAT_HUGGINGFACE
        )
        # Apply the namespace runtime before the ISVC. KServe reconciles a
        # missing runtime by requeuing, but ordering avoids a needless initial
        # InvalidSpec transition and makes the KFP apply log deterministic.
        runtime_manifest = self._llm_runtime_manifest(spec)
        manifests = [runtime_manifest] if runtime_manifest else []
        manifests.append(isvc_manifest)
        if spec.domain:
            manifests.append(self._ingress_manifest(spec.name, ns, spec.domain))
        log.info("deploy via KFP: name=%s ns=%s manifests=%d", spec.name, ns, len(manifests))
        timeout_minutes = llm_rollout_timeout_minutes() if is_llm else 30
        run_id = cluster_ops.submit_pipeline(
            "cluster_deploy_pipeline",
            params={
                "manifests_json": json.dumps(manifests),
                "wait_isvc_name": spec.name,
                "wait_isvc_namespace": ns,
                "timeout_minutes": timeout_minutes,
            },
            run_name=f"deploy-{spec.name}",
            namespace=ns,
            wait=True,
            # Leave time for the terminal KFP state and one 20-second poll after
            # the in-pipeline KServe wait reaches its own deadline.
            timeout=timeout_minutes * 60 + 180,
            poll_interval=20,
            cancel_check=self._cancel_check,
            on_submitted=self._on_creation_run,
        )
        return f"deployed via kfp run {run_id}"

    def delete_inference_service(self, name: str, namespace: str, wait: bool = False) -> str:
        """Delete the InferenceService + ingress via KFP (idempotent).

        Defaults to wait=False: it only submits the KFP run (~1-3s) and returns
        the run id immediately; the cluster deletion proceeds asynchronously in
        KFP. Pass wait=True to block until the run finishes.
        """
        ns = namespace or self.namespace
        manifests = [
            self._isvc_delete_manifest(name, ns),
            self._ingress_delete_manifest(name, ns),
        ]
        log.info("undeploy via KFP: name=%s ns=%s wait=%s", name, ns, wait)
        return cluster_ops.submit_pipeline(
            "cluster_undeploy_pipeline",
            params={"manifests_json": json.dumps(manifests)},
            run_name=f"undeploy-{name}",
            namespace=ns,
            wait=wait,
            timeout=600,
            poll_interval=15,
        )

    def convert_to_onnx(
        self,
        src_uri: str,
        dest_uri: str,
        ns: str = "nereidforge",
        family: str = "torch",
        source: str = "auto",
        architecture: str = "",
    ) -> str:
        """Convert any supported model artifact to ONNX via the KFP onnx-conversion pipeline.

        `family` selects the converter image/branch (torch/tensorflow/paddle;
        detected from the artifact bytes by services.model_format) and
        `source` selects the torch exporter family
        (auto/paddlex/torchvision/torch) -- see convert_step.py.
        `architecture` names the network for torchvision state_dicts.
        """
        import uuid

        access_key, secret_key = require_s3_credentials(
            config.storage.s3_access_key,
            config.storage.s3_secret_key,
            scope="storage.s3",
        )
        s3_endpoint = config.serving.download_url_base.rstrip("/")
        params = {
            "src_uri": src_uri,
            "dest_uri": dest_uri,
            "s3_endpoint": s3_endpoint,
            "s3_access_key": access_key,
            "s3_secret_key": secret_key,
            "artifact_id": f"onnx-{uuid.uuid4().hex[:8]}",
            "family": family,
            "source": source,
            "architecture": architecture,
            "imgsz": 640,
            "opset_version": 17,
        }
        log.info(
            "onnx convert via KFP: src=%s dest=%s family=%s source=%s architecture=%s",
            src_uri, dest_uri, family, source, architecture,
        )
        cluster_ops.submit_pipeline(
            "onnx_conversion_pipeline",
            params=params,
            run_name=f"onnx-convert-{uuid.uuid4().hex[:8]}",
            namespace=ns,
            wait=True,
            timeout=1800,
            poll_interval=30,
            cancel_check=self._cancel_check,
        )
        return dest_uri

    def convert_pt_to_onnx(
        self,
        src_uri: str,
        dest_uri: str,
        ns: str = "nereidforge",
        source: str = "auto",
        architecture: str = "",
    ) -> str:
        """Backward-compatible alias for torch-family ONNX conversion."""
        return self.convert_to_onnx(
            src_uri, dest_uri, ns, family="torch",
            source=source, architecture=architecture,
        )

    def list_serving_runtimes(self) -> list[dict]:
        """List serving runtimes from static config (no cluster reads)."""
        items = []
        for name, image in config.serving.runtime_images.items():
            model_type = "onnx" if name in ("openvino", "triton") else (
                "pytorch" if name in ("torch",) else
                "huggingface" if name == "vllm" else
                "gguf" if name == "llama_cpp_rpc" else ""
            )
            if name == "llama_cpp_rpc":
                ui_name = RUNTIME_LLAMA_CPP_RPC
            elif name == "vllm":
                ui_name = RUNTIME_VLLM
            else:
                ui_name = f"kserve-{name}"
            item = {
                "name": ui_name,
                "model_type": model_type,
                "image": image,
                "disabled": False,
            }
            if name in ("vllm", "llama_cpp_rpc"):
                item["serving_runtime"] = runtime_object_name(ui_name)
            items.append(item)
        if items:
            return items
        return [
            {"name": "kserve-tritonserver", "model_type": "tensorrt"},
            {"name": "kserve-torchserve", "model_type": "pytorch"},
            {"name": "kserve-vllm", "model_type": "huggingface"},
        ]

# ---------------------------------------------------------------------------
# Interactive notebook workbench: restricted direct cluster access.
#
# Unlike the KServe helpers above (executed through a KFP cluster-op pipeline),
# the notebook workbench manages Kubeflow Notebook CRs + workspace PVCs via the
# kubernetes python SDK using the pod's own ServiceAccount, which is bound to a
# namespaced Role limited to exactly these resources (see the consolidated
# nereidforge chart notebook-rbac template). Config resolution: in-cluster SA
# token first
# (prod), then $KUBECONFIG or /etc/rancher/k3s/k3s.yaml (dev on the host).
# ---------------------------------------------------------------------------

import os  # noqa: E402

from kubernetes import client as _k8s_client  # noqa: E402
from kubernetes import config as _k8s_config  # noqa: E402
from kubernetes.client.rest import ApiException  # noqa: E402

# Notebook CRD coordinates (kubeflow notebook-controller).
NOTEBOOK_GROUP = "kubeflow.org"
NOTEBOOK_VERSION = "v1"
NOTEBOOK_PLURAL = "notebooks"


def _load_kube_config_once(client: Any) -> bool:
    """Load in-cluster/kubeconfig credentials into an SDK-holder object.

    Shared by the restricted SDK clients below. The holder stores `_loaded`,
    `_available`, `_custom` and `_core` attributes. Returns True when the
    kubernetes API is usable. Mirrors the original notebook-client loading
    order: in-cluster SA token first (prod), then $KUBECONFIG or the k3s
    kubeconfig (dev on the host). Any failure downgrades to "unavailable"
    instead of crashing API startup on non-cluster boxes.
    """
    if client._loaded:
        return client._available
    client._loaded = True
    try:
        token_file = "/var/run/secrets/kubernetes.io/serviceaccount/token"
        if os.path.exists(token_file):
            _k8s_config.load_incluster_config()
        else:
            kubeconfig = os.environ.get("KUBECONFIG") or "/etc/rancher/k3s/k3s.yaml"
            _k8s_config.load_kube_config(config_file=kubeconfig)
        client._custom = _k8s_client.CustomObjectsApi()
        client._core = _k8s_client.CoreV1Api()
        client._available = True
        log.info("kubernetes client ready (kube config loaded)")
    except Exception as e:  # noqa: BLE001 - any config failure => disabled
        log.warning("kubernetes client unavailable: %s", e)
        client._available = False
    return client._available


class K8sServingVerifyError(RuntimeError):
    """Post-mutation cluster verification failed (object missing/not ready)."""


class K8sServingUnavailable(RuntimeError):
    """Verification could not run because the kubernetes API is unreachable."""


def _predictor_container_command(isvc: dict[str, Any]) -> list[str]:
    """Return the live predictor container's command vector, empty if unreadable.

    The InferenceService is read as a plain custom object, so the spec is nested
    dicts rather than typed models; every lookup is defensive because a
    partially provisioned or hand-edited object must degrade to an empty list
    instead of raising inside a status fan-out.
    """
    try:
        containers = (
            (isvc.get("spec") or {})
            .get("predictor", {})
            .get("containers") or []
        )
    except AttributeError:
        return []
    if not containers:
        return []
    # The KServe runtime injects its own container; NF's settings land on the
    # one named kserve-container, with the first container as the fallback
    # used everywhere else in this module.
    chosen = next(
        (c for c in containers if c.get("name") == "kserve-container"),
        containers[0],
    )
    return [str(part) for part in (chosen.get("command") or [])]


class K8sServingReader:
    """Read-only KServe InferenceService + predictor pod status.

    Enriches the Deployed Model Services list with live readiness, the
    scheduler node and predictor image, and the latest rollout error. All
    calls are best effort: every cluster failure degrades to None/empty so
    the API can still answer from DB-only metadata. Results are cached for
    a few seconds because the list endpoint fans out one call per service.
    """

    # KServe condition types that explain why a predictor is not ready.
    _FAILURE_CONDITIONS = ("Ready", "PredictorReady", "LatestDeploymentReady", "IngressReady")

    def __init__(self, ttl_seconds: float = 10.0) -> None:
        self._loaded = False
        self._available = False
        self._custom: Optional[_k8s_client.CustomObjectsApi] = None
        self._core: Optional[_k8s_client.CoreV1Api] = None
        self._ttl = ttl_seconds
        self._cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

    @property
    def available(self) -> bool:
        return _load_kube_config_once(self)

    def _read_isvc(self, name: str, ns: str) -> tuple[Optional[dict[str, Any]], str]:
        """Fetch one InferenceService and retain the reason for a missing CR.

        Returns ``(object, "")`` on success, ``(None, "")`` for a confirmed
        404, and ``(None, error)`` when the API could not answer. Callers that
        reconcile deletion must distinguish the latter from absence; the
        legacy :meth:`_isvc` wrapper intentionally exposes only the object.
        """
        if not self.available:
            return None, "kubernetes API unavailable"
        try:
            return self._custom.get_namespaced_custom_object(
                "serving.kserve.io", "v1beta1", ns, "inferenceservices", name
            ), ""
        except ApiException as e:
            if e.status == 404:
                return None, ""
            message = str(e)
            log.warning("read inferenceservice %s/%s failed: %s", ns, name, e)
            return None, message
        except Exception as e:  # noqa: BLE001 - reader must never raise
            log.warning("read inferenceservice %s/%s failed: %s", ns, name, e)
            return None, str(e)

    def _isvc(self, name: str, ns: str) -> Optional[dict[str, Any]]:
        """Fetch one InferenceService CR; None when missing/unreachable."""
        return self._read_isvc(name, ns)[0]

    def isvc_presence(self, name: str, ns: str) -> Optional[bool]:
        """Answer whether an InferenceService exists right now.

        Returns True (present), False (confirmed 404) or None (cluster API
        unreachable / reader not configured) — callers must not treat a
        transient API error as a successful deletion.
        """
        if not self.available:
            return None
        try:
            self._custom.get_namespaced_custom_object(
                "serving.kserve.io", "v1beta1", ns, "inferenceservices", name
            )
            return True
        except ApiException as e:
            if e.status == 404:
                return False
            log.warning("probe inferenceservice %s/%s failed: %s", ns, name, e)
        except Exception as e:  # noqa: BLE001 - reader must never raise
            log.warning("probe inferenceservice %s/%s failed: %s", ns, name, e)
        return None

    def predictor_pods_present(self, name: str, ns: str) -> Optional[bool]:
        """Return whether nonterminal predictor Pods still exist for an ISVC.

        Succeeded and Failed Pods have no live RPC connection and do not block
        release. Pending, Running, Unknown, and terminating Pods do block it:
        in particular, a deleted ISVC can leave terminating Knative Pods whose
        old predictor still owns a sequential RPC Worker. API failure returns
        None, never False, so callers cannot release on uncertain absence.
        """
        if not self.available or self._core is None:
            return None
        try:
            pods = self._core.list_namespaced_pod(
                ns,
                label_selector=(
                    f"serving.kserve.io/inferenceservice={name},component=predictor"
                ),
                _request_timeout=30,
            )
        except Exception as e:  # noqa: BLE001 - tri-state read must degrade safely
            log.warning("list predictor pods %s/%s failed: %s", ns, name, e)
            return None
        return any(
            str(getattr(pod.status, "phase", "") or "") not in {"Succeeded", "Failed"}
            for pod in (pods.items or [])
        )

    def predictor_consumer_presence(self, name: str, ns: str) -> Optional[bool]:
        """Report whether an ISVC or any of its nonterminal Pods remains.

        True means a consumer may still exist, False requires both a confirmed
        ISVC 404 and a successful empty/terminal Pod list, and None means either
        read was inconclusive. A scaled-to-zero ISVC still returns True because
        Knative can create another predictor Pod on the next request.
        """
        presence = self.isvc_presence(name, ns)
        if presence is not False:
            return presence
        return self.predictor_pods_present(name, ns)

    def namespace_exists(self, ns: str) -> Optional[bool]:
        """True/False for a namespace, None when the cluster API is unreachable."""
        if not self.available or self._core is None:
            return None
        try:
            self._core.read_namespace(ns)
            return True
        except ApiException as e:
            if e.status == 404:
                return False
            log.warning("read namespace %s failed: %s", ns, e)
        except Exception as e:  # noqa: BLE001 - reader must never raise
            log.warning("read namespace %s failed: %s", ns, e)
        return None

    def _predictor_pod(self, name: str, ns: str) -> Optional[dict[str, str]]:
        """Return {node, image} of a running predictor pod, if any."""
        if not self.available:
            return None
        try:
            pods = self._core.list_namespaced_pod(
                ns,
                label_selector=(
                    f"serving.kserve.io/inferenceservice={name},component=predictor"
                ),
            )
        except Exception as e:  # noqa: BLE001 - reader must never raise
            log.warning("list predictor pods %s/%s failed: %s", ns, name, e)
            return None
        # Prefer a running pod, otherwise take the newest pod so pending/image
        # errors still surface through its node assignment.
        candidates = sorted(
            pods.items,
            key=lambda p: p.status.start_time or p.metadata.creation_timestamp,
            reverse=True,
        )
        for pod in candidates:
            if pod.status.phase in ("Running", "Pending"):
                container = next(
                    (c for c in (pod.spec.containers or []) if c.name == "kserve-container"),
                    (pod.spec.containers or [None])[0],
                )
                return {
                    "node": pod.spec.node_name or "",
                    "image": getattr(container, "image", "") if container else "",
                }
        return None

    def describe(self, name: str, ns: str, *, force: bool = False) -> dict[str, Any]:
        """Live status bundle for one InferenceService (short-TTL cached).

        `force=True` bypasses the TTL cache — verification loops polling a
        mutating rollout must read the live object instead of a stale entry.

        ``command`` is the live predictor container's command vector, the
        ground truth for "what is actually running right now". It complements
        the persisted ``deploy_request`` snapshot, which records what the
        operator asked for: the two diverge when someone edits the InferenceService
        out-of-band, and that divergence is exactly what an operator debugging a
        slow or OOMing predictor needs to see. The command is secret-free by
        construction — every credential NF passes is an environment variable
        reference (``$NF_LLAMA_API_KEY``, ``$NF_SPEC_DRAFT_MODEL_FILE``), never
        an inlined value, and the remaining inlined options are validated numeric
        and enum tokens.
        """
        import time as _time

        key = (name, ns)
        now = _time.time()
        cached = self._cache.get(key)
        if not force and cached and now - cached[0] < self._ttl:
            return cached[1]
        result: dict[str, Any] = {
            "presence": None,
            "ready": False, "error": "", "node": "", "image": "", "created_at": "",
            "command": [],
        }
        cr, read_error = self._read_isvc(name, ns)
        if read_error:
            result["error"] = read_error
        elif cr is None:
            result["presence"] = False
        else:
            result["presence"] = True
            result["created_at"] = str((cr.get("metadata") or {}).get("creationTimestamp") or "")
            result["command"] = _predictor_container_command(cr)
            for cond in (cr.get("status") or {}).get("conditions") or []:
                if cond.get("type") == "Ready" and str(cond.get("status")) == "True":
                    result["ready"] = True
                if (
                    str(cond.get("status")) == "False"
                    and cond.get("type") in self._FAILURE_CONDITIONS
                    and not result["error"]
                ):
                    result["error"] = str(cond.get("message") or cond.get("reason") or "")
        pod = self._predictor_pod(name, ns)
        if pod:
            result["node"] = pod["node"]
            result["image"] = pod["image"]
        self._cache[key] = (now, result)
        return result

    def observe(self, name: str, ns: str) -> dict[str, Any]:
        """Read presence and readiness for terminal rollout reconciliation.

        The returned ``state`` distinguishes ``absent``, ``present_ready``,
        ``present_not_ready`` and ``unknown``. ``presence`` is a tri-state so
        an unreachable Kubernetes API is never reported as a deleted object.
        Unlike :meth:`describe`, this method first performs a presence probe
        and therefore can explicitly confirm 404/absent.
        """
        result: dict[str, Any] = {
            "presence": None,
            "state": "unknown",
            "ready": False,
            "error": "",
            "node": "",
            "image": "",
            "created_at": "",
        }
        if not self.available:
            result["error"] = "kubernetes API unavailable"
            return result
        presence = self.isvc_presence(name, ns)
        if presence is False:
            result.update({"presence": False, "state": "absent"})
            self._cache.pop((name, ns), None)
            return result
        if presence is None:
            result["error"] = "InferenceService presence could not be determined"
            return result
        live = self.describe(name, ns, force=True)
        result.update(live)
        if live.get("presence") is None:
            result["presence"] = None
            result["state"] = "unknown"
            result["error"] = str(live.get("error", "") or "InferenceService read failed")
            return result
        if live.get("presence") is False:
            # A confirmed 404 between the probe and full read is still absence.
            result.update({"presence": False, "state": "absent", "ready": False})
            self._cache.pop((name, ns), None)
            return result
        result.update({
            "presence": True,
            "state": "present_ready" if live.get("ready") else "present_not_ready",
        })
        return result

    # -- Post-mutation verification gates -----------------------------------

    def wait_until_ready(
        self,
        name: str,
        ns: str,
        timeout: float = 120.0,
        interval: float = 5.0,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> dict[str, Any]:
        """Verify an InferenceService really exists and is Ready.

        Independent post-deploy gate: trusting the KFP run result alone is not
        enough — a cached/skipped apply reports success while the object was
        never created, and a flaky pipeline failure may hide a good rollout.
        Polls with cache-bypassing reads until Ready=True or `timeout`.

        ``cancel_check`` is called before every live read and before the final
        deadline classification; it raises to abandon verification without
        changing or deleting the InferenceService.

        Raises K8sServingUnavailable when the cluster never answers, and
        K8sServingVerifyError when the object is missing or still not Ready at
        the deadline (message carries the KServe condition reason).
        """
        import time as _time

        if not self.available:
            raise K8sServingUnavailable(f"kubernetes API unavailable; cannot verify {ns}/{name}")
        deadline = _time.time() + timeout
        last = {}
        unknown_polls = 0
        while _time.time() < deadline:
            if cancel_check is not None:
                cancel_check()
            presence = self.isvc_presence(name, ns)
            if presence is None:
                unknown_polls += 1
            else:
                unknown_polls = 0
                if presence:
                    last = self.describe(name, ns, force=True)
                    if last.get("ready"):
                        return last
            remaining = max(0.0, float(interval))
            while remaining > 0:
                if cancel_check is not None:
                    cancel_check()
                delay = min(2.0, remaining)
                _time.sleep(delay)
                remaining -= delay
        if cancel_check is not None:
            cancel_check()
        if unknown_polls and not last:
            raise K8sServingUnavailable(
                f"kubernetes API did not answer while verifying {ns}/{name}"
            )
        presence = self.isvc_presence(name, ns)
        if presence is False:
            raise K8sServingVerifyError(
                f"InferenceService {ns}/{name} does not exist after deployment "
                "(apply failed or was skipped, or the object was deleted)"
            )
        reason = str(last.get("error", "") or "") or "KServe Ready condition is not True"
        raise K8sServingVerifyError(
            f"InferenceService {ns}/{name} is not Ready after {timeout:.0f}s: {reason}"
        )

    def wait_until_absent(
        self, name: str, ns: str, timeout: float = 300.0, interval: float = 5.0
    ) -> None:
        """Verify an InferenceService is really gone after an undeploy.

        Only a confirmed 404 counts as absent; transient API errors (None)
        keep polling so a deletion failure can never be mistaken for success.
        Raises K8sServingUnavailable / K8sServingVerifyError on deadline.
        """
        import time as _time

        if not self.available:
            raise K8sServingUnavailable(f"kubernetes API unavailable; cannot verify {ns}/{name}")
        deadline = _time.time() + timeout
        last_presence: Optional[bool] = None
        unknown = 0
        while _time.time() < deadline:
            last_presence = self.isvc_presence(name, ns)
            if last_presence is False:
                self._cache.pop((name, ns), None)
                return
            if last_presence is None:
                unknown += 1
            else:
                unknown = 0
            _time.sleep(interval)
        if last_presence is None and unknown:
            raise K8sServingUnavailable(
                f"kubernetes API did not answer while verifying deletion of {ns}/{name}"
            )
        raise K8sServingVerifyError(
            f"undeploy pipeline reported success but InferenceService "
            f"{ns}/{name} still exists after {timeout:.0f}s"
        )


# Shared read-only client instance for the API/worker processes.
serving_reader = K8sServingReader()


class K8sNotebookError(RuntimeError):
    """Raised when a notebook-related kubernetes API call fails."""


class K8sNotebookClient:
    """Restricted kubernetes SDK wrapper for Notebook CR + PVC lifecycle."""

    def __init__(self) -> None:
        # Lazy, one-time config load; failures downgrade to "unavailable"
        # instead of crashing API startup on non-cluster dev boxes.
        self._loaded = False
        self._available = False
        self._custom: Optional[_k8s_client.CustomObjectsApi] = None
        self._core: Optional[_k8s_client.CoreV1Api] = None

    def _ensure(self) -> None:
        """Load kube config and build the SDK APIs exactly once."""
        if self._loaded:
            return
        self._loaded = True
        try:
            token_file = "/var/run/secrets/kubernetes.io/serviceaccount/token"
            if os.path.exists(token_file):
                _k8s_config.load_incluster_config()
            else:
                kubeconfig = os.environ.get("KUBECONFIG") or "/etc/rancher/k3s/k3s.yaml"
                _k8s_config.load_kube_config(config_file=kubeconfig)
            self._custom = _k8s_client.CustomObjectsApi()
            self._core = _k8s_client.CoreV1Api()
            self._available = True
            log.info("notebook k8s client ready (kube config loaded)")
        except Exception as e:  # noqa: BLE001 - any config failure => disabled
            log.warning("notebook k8s client unavailable: %s", e)
            self._available = False

    @property
    def available(self) -> bool:
        """Return True when the kubernetes API is reachable/configured."""
        self._ensure()
        return self._available

    def _apis(self) -> tuple[_k8s_client.CustomObjectsApi, _k8s_client.CoreV1Api]:
        """Return the SDK APIs, raising when cluster access is unavailable."""
        self._ensure()
        if not self._available or self._custom is None or self._core is None:
            raise K8sNotebookError(
                "interactive notebook workbench is unavailable: "
                "kubernetes access is not configured for this deployment"
            )
        return self._custom, self._core

    @staticmethod
    def _notfound(exc: ApiException) -> bool:
        """True for the SDK's 404 response."""
        return exc.status == 404

    # -- Notebook CRs --------------------------------------------------------

    def get_notebook(self, namespace: str, name: str) -> Optional[dict[str, Any]]:
        """Fetch one Notebook CR as a dict; None when it does not exist."""
        custom, _ = self._apis()
        try:
            return custom.get_namespaced_custom_object(
                NOTEBOOK_GROUP, NOTEBOOK_VERSION, namespace, NOTEBOOK_PLURAL, name
            )
        except ApiException as e:
            if self._notfound(e):
                return None
            raise K8sNotebookError(f"get notebook failed: {e.reason}") from e

    def list_notebooks(self, namespace: str) -> list[dict[str, Any]]:
        """List all Notebook CRs in one namespace."""
        custom, _ = self._apis()
        try:
            resp = custom.list_namespaced_custom_object(
                NOTEBOOK_GROUP, NOTEBOOK_VERSION, namespace, NOTEBOOK_PLURAL
            )
            return list(resp.get("items", []) or [])
        except ApiException as e:
            raise K8sNotebookError(f"list notebooks failed: {e.reason}") from e

    def create_notebook(self, namespace: str, body: dict[str, Any]) -> dict[str, Any]:
        """Create a Notebook CR from a full manifest dict."""
        custom, _ = self._apis()
        try:
            return custom.create_namespaced_custom_object(
                NOTEBOOK_GROUP, NOTEBOOK_VERSION, namespace, NOTEBOOK_PLURAL, body
            )
        except ApiException as e:
            raise K8sNotebookError(f"create notebook failed: {e.reason}") from e

    def replace_notebook(self, namespace: str, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """PUT (replace) a Notebook CR; used for stop/start command swaps.

        A merge patch cannot safely replace one entry of the `containers`
        array, so callers GET the raw object, mutate it, and PUT it back
        (resourceVersion gives optimistic concurrency).
        """
        custom, _ = self._apis()
        try:
            return custom.replace_namespaced_custom_object(
                NOTEBOOK_GROUP, NOTEBOOK_VERSION, namespace, NOTEBOOK_PLURAL, name, body
            )
        except ApiException as e:
            raise K8sNotebookError(f"replace notebook failed: {e.reason}") from e

    def patch_notebook_annotations(
        self, namespace: str, name: str, annotations: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge-patch metadata.annotations (null value removes a key)."""
        custom, _ = self._apis()
        body = {"metadata": {"annotations": annotations}}
        try:
            return custom.patch_namespaced_custom_object(
                NOTEBOOK_GROUP,
                NOTEBOOK_VERSION,
                namespace,
                NOTEBOOK_PLURAL,
                name,
                body,
                _request_timeout=15,
            )
        except ApiException as e:
            raise K8sNotebookError(f"patch notebook failed: {e.reason}") from e

    def delete_notebook(self, namespace: str, name: str) -> bool:
        """Delete a Notebook CR; returns False when it was already gone."""
        custom, _ = self._apis()
        try:
            custom.delete_namespaced_custom_object(
                NOTEBOOK_GROUP, NOTEBOOK_VERSION, namespace, NOTEBOOK_PLURAL, name
            )
            return True
        except ApiException as e:
            if self._notfound(e):
                return False
            raise K8sNotebookError(f"delete notebook failed: {e.reason}") from e

    # -- PVCs ----------------------------------------------------------------

    def create_pvc(self, namespace: str, body: dict[str, Any]) -> dict[str, Any]:
        """Create a workspace PersistentVolumeClaim (409 = already exists)."""
        _, core = self._apis()
        try:
            return core.create_namespaced_persistent_volume_claim(namespace, body)
        except ApiException as e:
            # Already-exists is fine: notebook workspaces survive CR delete.
            if e.status == 409:
                return {}
            raise K8sNotebookError(f"create pvc failed: {e.reason}") from e

    def delete_pvc(self, namespace: str, name: str) -> bool:
        """Delete a PVC; returns False when it did not exist."""
        _, core = self._apis()
        try:
            core.delete_namespaced_persistent_volume_claim(name, namespace)
            return True
        except ApiException as e:
            if self._notfound(e):
                return False
            raise K8sNotebookError(f"delete pvc failed: {e.reason}") from e


# -- Training pod logs ------------------------------------------------------

# Kubeflow Trainer (JobSet-backed) CRD coordinates.
TRAINJOB_GROUP = "trainer.kubeflow.org"
TRAINJOB_VERSION = "v1alpha1"
TRAINJOB_PLURAL = "trainjobs"

# Label train_step.py stamps on every TrainJob it creates; its value is the
# NereidForge job id, which makes pod discovery independent of naming schemes.
ARTIFACT_LABEL = "nereidforge/artifact-id"
# JobSet propagates this label onto every trainer pod (value = TrainJob name).
JOBSET_NAME_LABEL = "jobset.sigs.k8s.io/jobset-name"


class K8sTrainLogError(RuntimeError):
    """Raised when reading trainer pod logs fails."""


class K8sTrainLogClient:
    """Read-only access to TrainJob pods and their logs in a training namespace.

    Training runs are created by KFP with the tenant's `default-editor` SA in
    the shared system namespace; the NF backend SA only needs list/get on
    trainjobs+pods and get on pods/log (see training-logs-rbac.yaml).
    """

    def __init__(self, namespace: str = "nereidforge") -> None:
        # Mirror K8sNotebookClient's lazy config load so a non-cluster dev box
        # downgrades to unavailable instead of failing at construction.
        self.namespace = namespace
        self._loaded = False
        self._available = False
        self._custom: Optional[_k8s_client.CustomObjectsApi] = None
        self._core: Optional[_k8s_client.CoreV1Api] = None

    def _ensure(self) -> None:
        """Load kube config and build the SDK APIs exactly once."""
        if self._loaded:
            return
        self._loaded = True
        try:
            token_file = "/var/run/secrets/kubernetes.io/serviceaccount/token"
            if os.path.exists(token_file):
                _k8s_config.load_incluster_config()
            else:
                kubeconfig = os.environ.get("KUBECONFIG") or "/etc/rancher/k3s/k3s.yaml"
                _k8s_config.load_kube_config(config_file=kubeconfig)
            self._custom = _k8s_client.CustomObjectsApi()
            self._core = _k8s_client.CoreV1Api()
            self._available = True
            log.info("training-log k8s client ready")
        except Exception as e:  # noqa: BLE001 - config failure => disabled
            log.warning("training-log k8s client unavailable: %s", e)
            self._available = False

    @property
    def available(self) -> bool:
        """Return True when the kubernetes API is reachable/configured."""
        self._ensure()
        return self._available

    def _apis(self) -> tuple[_k8s_client.CustomObjectsApi, _k8s_client.CoreV1Api]:
        """Return the SDK APIs, raising when cluster access is unavailable."""
        self._ensure()
        if not self._available or self._custom is None or self._core is None:
            raise K8sTrainLogError("kubernetes access unavailable")
        return self._custom, self._core

    def find_trainjobs(self, artifact_id: str) -> list[dict[str, Any]]:
        """Return TrainJob CRs labeled for one NF job id.

        Each item carries name/state (Succeeded/Failed/Running/"")/created.
        Discovery is label-driven (nereidforge/artifact-id=<job id>).
        """
        custom, _ = self._apis()
        try:
            resp = custom.list_namespaced_custom_object(
                TRAINJOB_GROUP,
                TRAINJOB_VERSION,
                self.namespace,
                TRAINJOB_PLURAL,
                label_selector=f"{ARTIFACT_LABEL}={artifact_id}",
            )
        except ApiException as e:
            raise K8sTrainLogError(f"list trainjobs failed: {e.reason}") from e
        out: list[dict[str, Any]] = []
        for item in resp.get("items", []):
            meta = item.get("metadata", {}) or {}
            state = ""
            for cond in (item.get("status", {}) or {}).get("conditions", []) or []:
                if cond.get("status") != "True":
                    continue
                ctype = cond.get("type", "")
                if ctype in ("Succeeded", "Complete"):
                    state = "Succeeded"
                elif ctype == "Failed":
                    state = "Failed"
                elif ctype in ("Running",) and not state:
                    state = "Running"
            out.append(
                {
                    "name": meta.get("name", ""),
                    "state": state,
                    "created": meta.get("creationTimestamp", ""),
                }
            )
        out.sort(key=lambda x: (x["created"], x["name"]))
        return out

    def delete_trainjobs(self, artifact_id: str) -> list[str]:
        """Delete every TrainJob CR labeled for one NF job id.

        Deletion cascades (background GC) to the JobSet, per-node Jobs and
        trainer pods. Returns the deleted TrainJob names. Raises on API error
        so the caller can keep its DB row and allow a retry.
        """
        custom, _ = self._apis()
        deleted: list[str] = []
        for tj in self.find_trainjobs(artifact_id):
            name = tj.get("name", "")
            if not name:
                continue
            try:
                custom.delete_namespaced_custom_object(
                    TRAINJOB_GROUP,
                    TRAINJOB_VERSION,
                    self.namespace,
                    TRAINJOB_PLURAL,
                    name,
                    body=_k8s_client.V1DeleteOptions(propagation_policy="Background"),
                )
                deleted.append(name)
            except ApiException as e:
                if e.status == 404:
                    continue
                raise K8sTrainLogError(f"delete trainjob {name} failed: {e.reason}") from e
        return deleted

    def find_trainer_pods(self, artifact_id: str) -> list[dict[str, Any]]:
        """Return trainer pods created for one NF job id.

        Discovery is label-driven: train_step labels the TrainJob with
        nereidforge/artifact-id=<job id>, JobSet labels the pods with
        jobset-name=<TrainJob name>. Returns dicts with identity, phase, and
        trainer-container start/finish timestamps.
        """
        custom, core = self._apis()
        try:
            resp = custom.list_namespaced_custom_object(
                TRAINJOB_GROUP,
                TRAINJOB_VERSION,
                self.namespace,
                TRAINJOB_PLURAL,
                label_selector=f"{ARTIFACT_LABEL}={artifact_id}",
            )
        except ApiException as e:
            raise K8sTrainLogError(f"list trainjobs failed: {e.reason}") from e
        job_names = [
            (item.get("metadata", {}) or {}).get("name", "")
            for item in resp.get("items", [])
        ]
        job_names = [n for n in job_names if n]
        if not job_names:
            return []
        out: list[dict[str, Any]] = []
        for job_name in job_names:
            try:
                pods = core.list_namespaced_pod(
                    self.namespace,
                    label_selector=f"{JOBSET_NAME_LABEL}={job_name}",
                )
            except ApiException as e:
                raise K8sTrainLogError(f"list pods failed: {e.reason}") from e
            for p in pods.items:
                ctrs = (p.spec.containers or [])
                container = ctrs[0].name if ctrs else ""
                statuses = p.status.container_statuses or []
                status = next((s for s in statuses if s.name == container), None)
                terminated = status.state.terminated if status else None
                running = status.state.running if status else None
                # Container bounds exclude queueing and image scheduling delay.
                # They remain available after completion and cover BYOT images
                # whose metrics.json omits the optional train_time_s field.
                started_at = (
                    (terminated and terminated.started_at)
                    or (running and running.started_at)
                    or p.status.start_time
                )
                finished_at = terminated.finished_at if terminated else None
                out.append(
                    {
                        "name": p.metadata.name,
                        "phase": p.status.phase or "",
                        "container": container,
                        "job": job_name,
                        "node": p.spec.node_name or "",
                        "started": started_at.isoformat() if started_at else "",
                        "finished": finished_at.isoformat() if finished_at else "",
                    }
                )
        # Oldest pod first so multi-attempt logs read in chronological order.
        out.sort(key=lambda x: (x["started"], x["name"]))
        return out

    def read_pod_logs(
        self,
        pod_name: str,
        container: str = "",
        tail_lines: int = 400,
        since_seconds: Optional[int] = None,
    ) -> str:
        """Return the last tail_lines of stdout/stderr for one trainer pod."""
        _, core = self._apis()
        try:
            return core.read_namespaced_pod_log(
                name=pod_name,
                namespace=self.namespace,
                container=container or None,
                tail_lines=tail_lines,
                since_seconds=since_seconds,
                timestamps=False,
                _request_timeout=20,
            )
        except ApiException as e:
            if e.status == 404:
                return ""
            raise K8sTrainLogError(f"read pod logs failed: {e.reason}") from e
