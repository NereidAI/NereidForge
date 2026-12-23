# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""LLM deployment identities, node placement, and RPC Worker validation.

The API, worker, manifest builder, and deployment-status serializer share this
contract so a runtime label cannot acquire different behavior at each layer.
RPC endpoints are limited to literal ``host:port`` values. An optional directory
entry may bind an endpoint to an existing Deployment; NF then scales that object
under an exclusive lease but never creates or modifies its Pod template.
Unbound entries retain the legacy external-Worker behavior. Directory data is
administrator configuration, not live health evidence.
"""
from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from typing import Any, Literal, get_args

from app.core.util import normalize_k8s_label

# API/UI selection labels are stable product values. They are deliberately not
# the names of the namespace-scoped ServingRuntime objects submitted by NF.
RUNTIME_VLLM = "kserve-vllm"
RUNTIME_LLAMA_CPP_RPC = "kserve-llama-cpp-rpc"
RUNTIME_OBJECT_VLLM = "nereidforge-vllm"
RUNTIME_OBJECT_LLAMA_CPP_RPC = "nereidforge-llama-cpp-rpc"

_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", re.IGNORECASE)
_NODE_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
RPC_WORKER_DIRECTORY_LIMIT = 64
_HOST_PORT = re.compile(
    r"(?P<host>[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?):(?P<port>[0-9]{1,5})"
)
_BRACKET_IPV6_PORT = re.compile(r"\[(?P<host>[0-9A-Fa-f:.]+)]:(?P<port>[0-9]{1,5})")

# LlamaCppCacheType is the supported K/V-cache quantization whitelist.
LlamaCppCacheType = Literal["f16", "q8_0", "q4_0"]
# LlamaCppFlashAttn is the upstream tri-state Flash Attention policy.
LlamaCppFlashAttn = Literal["auto", "on", "off"]
# LlamaCppSpecType covers the validated MTP and built-in ngram candidates.
LlamaCppSpecType = Literal[
    "none",
    "draft-mtp",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
]

_LLAMA_CPP_CACHE_TYPES = frozenset(get_args(LlamaCppCacheType))
_LLAMA_CPP_FLASH_ATTN = frozenset(get_args(LlamaCppFlashAttn))
_LLAMA_CPP_SPEC_TYPES = frozenset(get_args(LlamaCppSpecType))
_LLAMA_CPP_INT_OPTIONS: dict[str, tuple[int, int]] = {
    "parallel": (1, 16),
    "threads": (1, 64),
    "ubatch_size": (1, 2048),
    "spec_draft_n_max": (1, 16),
}


def normalize_llama_cpp_options(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and canonicalize customer-selected llama.cpp performance flags.

    Only the structured whitelist accepted by the deploy API may reach the
    predictor command. Numbers and enum tokens are returned unchanged in their
    canonical form so manifest construction never interpolates free-form text.
    An empty mapping means upstream/runtime defaults. ``spec_draft_n_max`` is
    valid only with ``draft-mtp``; ngram selectors use their built-in sizing.
    """
    if not values:
        return {}
    allowed = set(_LLAMA_CPP_INT_OPTIONS) | {
        "cache_type_k", "cache_type_v", "flash_attn", "spec_type",
    }
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError("unsupported llama.cpp options: " + ", ".join(unknown))

    normalized: dict[str, Any] = {}
    for key, (minimum, maximum) in _LLAMA_CPP_INT_OPTIONS.items():
        if key not in values or values[key] is None:
            continue
        raw = values[key]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"llama.cpp option {key} must be an integer")
        if not minimum <= raw <= maximum:
            raise ValueError(
                f"llama.cpp option {key} must be between {minimum} and {maximum}"
            )
        normalized[key] = raw

    enum_options = {
        "cache_type_k": _LLAMA_CPP_CACHE_TYPES,
        "cache_type_v": _LLAMA_CPP_CACHE_TYPES,
        "flash_attn": _LLAMA_CPP_FLASH_ATTN,
        "spec_type": _LLAMA_CPP_SPEC_TYPES,
    }
    for key, choices in enum_options.items():
        if key not in values or values[key] is None:
            continue
        value = str(values[key]).strip().lower()
        if value not in choices:
            raise ValueError(
                f"llama.cpp option {key} must be one of: "
                + ", ".join(sorted(choices))
            )
        normalized[key] = value

    if "spec_draft_n_max" in normalized and normalized.get("spec_type") != "draft-mtp":
        raise ValueError(
            "spec_draft_n_max applies only when spec_type=draft-mtp"
        )
    return normalized


def is_vllm_runtime(runtime: str) -> bool:
    """Return whether ``runtime`` selects the HuggingFace/vLLM launch contract."""
    lowered = str(runtime or "").lower()
    return "vllm" in lowered or "huggingface" in lowered


def is_llama_cpp_runtime(runtime: str) -> bool:
    """Return whether ``runtime`` selects llama.cpp with external RPC Workers."""
    return "llama" in str(runtime or "").lower()


def is_llm_runtime(runtime: str) -> bool:
    """Return whether ``runtime`` exposes the OpenAI-compatible LLM contract."""
    return is_vllm_runtime(runtime) or is_llama_cpp_runtime(runtime)


def runtime_object_name(runtime: str) -> str:
    """Resolve the NF-owned ServingRuntime name for an API runtime label.

    Keeping this mapping explicit prevents a UI label or legacy TGI/HuggingFace
    alias from being submitted as an object that NF never created.
    """
    if is_llama_cpp_runtime(runtime):
        return RUNTIME_OBJECT_LLAMA_CPP_RPC
    if is_vllm_runtime(runtime):
        return RUNTIME_OBJECT_VLLM
    raise ValueError(f"runtime is not an NF-managed LLM runtime: {runtime}")


def normalize_rpc_endpoints(values: Iterable[str] | None, *, required: bool = False) -> list[str]:
    """Validate, deduplicate, and normalize remote llama.cpp RPC endpoints.

    Hosts may be DNS names, IPv4 literals, or bracketed IPv6 literals. Schemes,
    paths, whitespace, commas, and other shell/argument syntax are rejected.
    ``required`` makes an empty list an error for the RPC runtime. The function
    never performs network probes: endpoint reachability is verified only when
    the predictor starts and attempts to register its RPC devices.
    """
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in values or []:
        endpoint = str(raw or "").strip()
        match = _BRACKET_IPV6_PORT.fullmatch(endpoint)
        bracketed = match is not None
        if match is None:
            match = _HOST_PORT.fullmatch(endpoint)
        if match is None:
            raise ValueError(
                f"invalid RPC endpoint {endpoint!r}; expected host:port or [IPv6]:port"
            )
        host = match.group("host")
        port = int(match.group("port"))
        if not 1 <= port <= 65535:
            raise ValueError(f"RPC endpoint port must be between 1 and 65535: {endpoint}")
        if bracketed:
            try:
                ipaddress.IPv6Address(host)
            except ValueError as exc:
                raise ValueError(f"invalid IPv6 RPC endpoint: {endpoint}") from exc
            canonical_host = str(ipaddress.IPv6Address(host))
            canonical = f"[{canonical_host}]:{port}"
        else:
            if len(host) > 253 or any(
                not _DNS_LABEL.fullmatch(label) for label in host.split(".")
            ):
                raise ValueError(f"invalid RPC endpoint host: {host}")
            canonical = f"{host.lower()}:{port}"
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    if required and not normalized:
        raise ValueError("llama.cpp RPC deployment requires at least one rpc_servers endpoint")
    return normalized


def normalize_node_name(value: object, *, field_name: str = "node") -> str:
    """Validate a Kubernetes DNS subdomain used for a node or object binding.

    Empty input means that the optional selector or binding is absent. The
    ``field_name`` only makes validation errors identify the offending field.
    Validation proves only syntax, not that the object exists or has capacity.
    """
    node = str(value or "").strip()
    if not node:
        return ""
    labels = node.split(".")
    if (
        len(node) > 253
        or any(len(label) > 63 or not _NODE_LABEL.fullmatch(label) for label in labels)
    ):
        if field_name == "node":
            raise ValueError(
                "node must be a valid Kubernetes node name (lowercase DNS subdomain) "
                "or empty for automatic scheduling"
            )
        raise ValueError(
            f"{field_name} must be a valid Kubernetes name (lowercase DNS subdomain) "
            "or empty"
        )
    return node


def normalize_rpc_worker_directory(values: object) -> list[dict[str, str]]:
    """Validate RPC suggestions and optional existing-Deployment bindings.

    Each entry contains an RPC endpoint, optional descriptive label/node, and
    either no Kubernetes binding or both ``deployment_namespace`` and
    ``deployment_name``. ``service`` defaults to the Deployment name and names
    the pre-existing Service used for ready-endpoint verification. Endpoints
    and Deployment bindings are unique. No network probe or topology discovery
    is performed here.
    """
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("model_rpc_workers must be a list")
    if len(values) > RPC_WORKER_DIRECTORY_LIMIT:
        raise ValueError(
            f"model_rpc_workers cannot contain more than {RPC_WORKER_DIRECTORY_LIMIT} entries"
        )

    workers: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_deployments: set[tuple[str, str]] = set()
    for index, raw in enumerate(values):
        if not isinstance(raw, dict):
            raise ValueError(f"RPC Worker entry {index + 1} must be an object")
        endpoint = normalize_rpc_endpoints(
            [raw.get("endpoint") or ""], required=True,
        )[0]
        if endpoint in seen:
            raise ValueError(f"duplicate RPC Worker endpoint: {endpoint}")
        seen.add(endpoint)

        label = str(raw.get("label") or "").strip()
        if len(label) > 120 or any(ord(char) < 32 for char in label):
            raise ValueError(
                f"RPC Worker label for {endpoint} must be at most 120 printable characters"
            )
        node = normalize_node_name(raw.get("node") or "")
        deployment_namespace = normalize_k8s_label(
            raw.get("deployment_namespace"), field_name="deployment_namespace",
        )
        deployment_name = normalize_node_name(
            raw.get("deployment_name") or "", field_name="deployment_name",
        )
        if bool(deployment_namespace) != bool(deployment_name):
            raise ValueError(
                f"RPC Worker {endpoint} must set both deployment_namespace and "
                "deployment_name, or neither"
            )
        service = normalize_k8s_label(
            raw.get("service"), field_name="service",
        ) or deployment_name
        if service:
            # The default Service inherits the Deployment name, so validate it
            # again even when the administrator left ``service`` empty.
            service = normalize_k8s_label(service, field_name="service")
        if service and not deployment_name:
            raise ValueError(
                f"RPC Worker {endpoint} cannot set service without a Deployment binding"
            )
        if deployment_name:
            deployment_key = (deployment_namespace, deployment_name)
            if deployment_key in seen_deployments:
                raise ValueError(
                    f"duplicate RPC Worker Deployment: "
                    f"{deployment_namespace}/{deployment_name}"
                )
            seen_deployments.add(deployment_key)
        entry = {"endpoint": endpoint, "label": label, "node": node}
        if deployment_name:
            entry.update({
                "deployment_namespace": deployment_namespace,
                "deployment_name": deployment_name,
                "service": service,
            })
        workers.append(entry)
    return workers


def managed_rpc_workers(values: object) -> dict[str, dict[str, str]]:
    """Return normalized directory entries that NF may scale, keyed by endpoint."""
    return {
        entry["endpoint"]: entry
        for entry in normalize_rpc_worker_directory(values)
        if entry.get("deployment_name")
    }
