# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""LLM deployment identities, node placement, and external RPC validation.

The API, worker, manifest builder, and deployment-status serializer share this
contract so a runtime label cannot acquire different behavior at each layer.
RPC endpoints are deliberately limited to literal ``host:port`` values: they
are user-provided remote Workers, never Kubernetes objects created by NF.
The optional RPC directory is descriptive administrator configuration, not
service discovery or evidence that an endpoint is reachable.
"""
from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable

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


def normalize_node_name(value: object) -> str:
    """Validate an optional Kubernetes node name used as a hostname selector.

    Node names are DNS subdomains consisting of lowercase DNS labels. Empty
    input means automatic scheduler placement. Rejecting malformed values here
    prevents arbitrary selector text from reaching the KServe manifest; it does
    not claim that the node exists or has free capacity.
    """
    node = str(value or "").strip()
    if not node:
        return ""
    labels = node.split(".")
    if (
        len(node) > 253
        or any(len(label) > 63 or not _NODE_LABEL.fullmatch(label) for label in labels)
    ):
        raise ValueError(
            "node must be a valid Kubernetes node name (lowercase DNS subdomain) "
            "or empty for automatic scheduling"
        )
    return node


def normalize_rpc_worker_directory(values: object) -> list[dict[str, str]]:
    """Validate the administrator-maintained RPC Worker suggestion directory.

    Each entry contains an RPC endpoint plus optional human label and node
    name. Endpoints are unique and normalized with the same strict parser used
    at deployment. This function performs no network probe and does not infer
    an endpoint-to-node relationship; the node is only the administrator's
    descriptive metadata for choosing a Worker.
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
        workers.append({"endpoint": endpoint, "label": label, "node": node})
    return workers
