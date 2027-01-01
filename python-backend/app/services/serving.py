# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""LLM deployment identities, node placement, and RPC Worker validation.

The API, worker, manifest builder, and deployment-status serializer share this
contract so a runtime label cannot acquire different behavior at each layer.
RPC endpoints are limited to literal ``host:port`` values. An optional directory
entry may bind an endpoint to an existing Deployment; NF then scales that object
under an exclusive lease. NF does not create Deployments, but it does set the
bound Deployment's container resource limit to the entry's gpu_count (one by
default) before the zero-to-one scale, so the scaled Worker allocates the
configured number of GPU devices.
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
# RpcWorkerVendor identifies the silicon family behind an administrator profile.
# There is deliberately no 'unknown' member: the vendor is what decides which
# userspace backends a Worker may run at all, so a directory entry that does
# not name one carries no usable information.
RpcWorkerVendor = Literal["nvidia", "amd", "intel", "cpu"]
# RpcWorkerBackend identifies the ggml RPC userspace backend baked into a Worker.
RpcWorkerBackend = Literal["vulkan", "cuda", "hip", "sycl", "cpu"]
RPC_WORKER_VENDORS = frozenset(get_args(RpcWorkerVendor))
RPC_WORKER_BACKENDS = frozenset(get_args(RpcWorkerBackend))
# RPC_BACKEND_BY_VENDOR is the single source of truth for legal vendor/backend
# pairings. Vulkan runs on every vendor (Mesa RADV on AMD, ANV on Intel, the
# generic path on NVIDIA); cuda/hip/sycl are vendor-private stacks that must
# never be mixed across silicon families. A CPU Worker runs on the CPU backend.
RPC_BACKEND_BY_VENDOR: dict[RpcWorkerVendor, frozenset[RpcWorkerBackend]] = {
    "amd": frozenset({"vulkan", "hip"}),
    "nvidia": frozenset({"vulkan", "cuda"}),
    "intel": frozenset({"vulkan", "sycl"}),
    "cpu": frozenset({"cpu"}),
}
_RPC_DEVICE_GROUP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_HOST_PORT = re.compile(
    r"(?P<host>[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?):(?P<port>[0-9]{1,5})"
)
_BRACKET_IPV6_PORT = re.compile(r"\[(?P<host>[0-9A-Fa-f:.]+)]:(?P<port>[0-9]{1,5})")

# LlamaCppCacheType is the supported K/V-cache quantization whitelist.
LlamaCppCacheType = Literal["f16", "q8_0", "q4_0"]
# LlamaCppFlashAttn is the upstream tri-state Flash Attention policy.
LlamaCppFlashAttn = Literal["auto", "on", "off"]
# LlamaCppSpecType covers every speculative-decoding strategy exposed by the
# pinned llama.cpp build (see docs/components/nf-backend.md pit 457).
# draft-mtp self-speculates from the target model's own MTP/nextn heads; the
# draft-* types load a separate drafter GGUF selected via spec_draft_model_file;
# the ngram-* modes draft from matching prompt text; ngram-cache extends the
# cached ngram lookup.
LlamaCppSpecType = Literal[
    "none",
    "draft-simple",
    "draft-eagle3",
    "draft-mtp",
    "draft-dflash",
    "draft-dspark",
    "draft-dflash2",
    "draft-lilicorr",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
    "ngram-cache",
]

_LLAMA_CPP_CACHE_TYPES = frozenset(get_args(LlamaCppCacheType))
_LLAMA_CPP_FLASH_ATTN = frozenset(get_args(LlamaCppFlashAttn))
_LLAMA_CPP_SPEC_TYPES = frozenset(get_args(LlamaCppSpecType))

# _DRAFT_MODEL_SPEC_TYPES selects the strategies whose drafter is a separate
# GGUF passed to --spec-draft-model. draft-mtp reuses the target model's own
# MTP/nextn heads (no companion file) and the ngram modes draft from prompt
# text, so neither accepts a draft model, draft KV quantization, draft layers,
# or draft threads. Assumption: the runtime help states no per-type
# requiredness, but every mode listed here is defined by an external drafter,
# so NF treats the file as required rather than letting the predictor fail late.
_DRAFT_MODEL_SPEC_TYPES = frozenset({
    "draft-simple",
    "draft-eagle3",
    "draft-dflash",
    "draft-dspark",
    "draft-dflash2",
    "draft-lilicorr",
})
# The DFlash-family implementations share one draft context in llama.cpp, so
# the runtime rejects a request that enables more than one of them.
_DFLASH_FAMILY_SPEC_TYPES = frozenset({
    "draft-dflash",
    "draft-dflash2",
    "draft-dspark",
    "draft-lilicorr",
})
# Draft length maps to --spec-draft-n-max for every strategy that actually
# drafts tokens: MTP heads and all external drafters. ngram modes size their
# drafts with their own --spec-ngram-* knobs instead.
_DRAFT_N_MAX_SPEC_TYPES = frozenset({"draft-mtp", *_DRAFT_MODEL_SPEC_TYPES})
# Drafter GGUF filenames are resolved inside the model directory, so they may
# never carry a separator, a parent reference, or an absolute path. Spaces are
# allowed because the container command passes the value through an environment
# variable, never through unquoted shell text (see app/clients/k8s.py).
_DRAFT_MODEL_FILE_MAX_LENGTH = 255
_DRAFT_MODEL_FILE_FORBIDDEN = ("/", "\\", "..")
_DRAFT_MODEL_FILE_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
# API key is opt-in: when set, the UI generates it and llama.cpp enforces it on
# every request. The value is passed via an environment variable, never shell
# interpolation, so the character set is still restricted to keep manifests and
# logs predictable.
_LLAMA_CPP_API_KEY_MAX_LENGTH = 128
_LLAMA_CPP_API_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LLAMA_CPP_INT_OPTIONS: dict[str, tuple[int, int]] = {
    "parallel": (1, 16),
    "threads": (1, 64),
    "ubatch_size": (1, 2048),
    "spec_draft_n_max": (1, 16),
    # -1 selects every draft layer, mirroring the runtime's 'all' policy; the
    # runtime also accepts the strings 'auto'/'all' but NF deliberately exposes
    # integers only so command generation stays typed.
    "spec_draft_ngl": (-1, 999),
    # The runtime help states no explicit bounds for draft threads; NF mirrors
    # the main --threads window because draft and target run on the same host.
    "spec_draft_threads": (1, 64),
    "spec_draft_threads_batch": (1, 64),
    # ngram-mod sizing defaults are 48/64/24 in the runtime; the bounds leave
    # room above the defaults without allowing runaway lookup tables.
    "spec_ngram_mod_n_min": (1, 256),
    "spec_ngram_mod_n_max": (1, 256),
    "spec_ngram_mod_n_match": (1, 256),
    # ngram-simple lookup length defaults to 12 in the runtime.
    "spec_ngram_simple_size_n": (1, 256),
}


def normalize_spec_draft_model_file(value: Any) -> str:
    """Validate a drafter GGUF filename for ``--spec-draft-model``.

    Returns the trimmed filename. Raises ``ValueError`` for non-strings, empty
    values, names longer than ``_DRAFT_MODEL_FILE_MAX_LENGTH``, anything
    containing ``/``, ``\\``, or ``..``, control characters, or names not ending
    in ``.gguf`` (case-insensitive). Callers must additionally enforce that the
    option is only valid for ``_DRAFT_MODEL_SPEC_TYPES``; this function alone
    cannot know the selected spec type.
    """
    if not isinstance(value, str):
        raise ValueError("spec_draft_model_file must be a string")
    name = value.strip()
    if not name:
        raise ValueError("spec_draft_model_file must not be empty")
    if len(name) > _DRAFT_MODEL_FILE_MAX_LENGTH:
        raise ValueError(
            f"spec_draft_model_file must be at most {_DRAFT_MODEL_FILE_MAX_LENGTH} characters"
        )
    if any(token in name for token in _DRAFT_MODEL_FILE_FORBIDDEN):
        raise ValueError(
            "spec_draft_model_file must be a plain filename without '/', '\\', or '..'"
        )
    if _DRAFT_MODEL_FILE_CONTROL_RE.search(name):
        raise ValueError("spec_draft_model_file must not contain control characters")
    if not name.lower().endswith(".gguf"):
        raise ValueError("spec_draft_model_file must end with .gguf")
    return name


def normalize_spec_types(value: Any) -> str | None:
    """Validate and canonicalize one or more llama.cpp speculative types.

    The deploy API accepts a single enum token, a comma-separated string, or an
    array of tokens. The manifest/metadata contract stores the canonical
    comma-separated form consumed by one ``--spec-type`` command argument.
    Empty input means that the operator did not select a type and returns
    ``None``. ``none`` follows upstream parser semantics: it is exclusive and
    canonicalizes any containing list to ``none``. The DFlash family shares a
    runtime draft context, so selecting two family members raises
    ``ValueError``. Other ngram/draft combinations are allowed; their option
    applicability is checked by the caller against the returned type set.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw_values: list[Any] = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw_values = []
        for item in value:
            if isinstance(item, str):
                raw_values.extend(item.split(","))
            else:
                raise ValueError("spec_type list entries must be strings")
    else:
        raise ValueError("spec_type must be a string or a list of strings")

    spec_types: list[str] = []
    for raw_value in raw_values:
        token = raw_value.strip().lower()
        if not token:
            raise ValueError("spec_type values must not be empty")
        if token not in _LLAMA_CPP_SPEC_TYPES:
            raise ValueError(
                "llama.cpp option spec_type must contain only: "
                + ", ".join(sorted(_LLAMA_CPP_SPEC_TYPES))
            )
        if token not in spec_types:
            spec_types.append(token)

    if not spec_types:
        return None
    # Upstream common_speculative_types_from_names() returns immediately when
    # it encounters none, so later entries in the same comma list are ignored.
    if "none" in spec_types:
        return "none"
    selected_dflash_family = _DFLASH_FAMILY_SPEC_TYPES.intersection(spec_types)
    if len(selected_dflash_family) > 1:
        raise ValueError(
            "draft-dflash, draft-dflash2, draft-dspark, and draft-lilicorr "
            "cannot be combined"
        )
    return ",".join(spec_types)


def normalize_llama_cpp_options(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and canonicalize customer-selected llama.cpp predictor flags.

    Only the structured whitelist accepted by the deploy API may reach the
    predictor command. Numbers and enum tokens are returned unchanged in their
    canonical form so manifest construction never interpolates free-form text.
    An empty mapping means upstream/runtime defaults. Draft-option applicability
    follows the union of all selected ``spec_type`` values:
    ``spec_draft_n_max`` covers draft-mtp and every external-draft-model type,
    ``spec_draft_model_file`` is required by exactly those external-draft-model
    types, the draft KV/layer/thread options belong to those types alone, and
    each ngram sizing knob belongs to its matching ngram mode.

    ``api_key`` is an opt-in access credential. When present it is validated
    against a strict character whitelist and passed to llama.cpp via an
    environment variable so the command line never interpolates free-form text.
    """
    if not values:
        return {}
    allowed = set(_LLAMA_CPP_INT_OPTIONS) | {
        "cache_type_k", "cache_type_v", "flash_attn", "spec_type",
        "spec_draft_model_file", "spec_draft_cache_type_k", "spec_draft_cache_type_v",
        "api_key",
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
        "spec_draft_cache_type_k": _LLAMA_CPP_CACHE_TYPES,
        "spec_draft_cache_type_v": _LLAMA_CPP_CACHE_TYPES,
        "flash_attn": _LLAMA_CPP_FLASH_ATTN,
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

    spec_type = normalize_spec_types(values.get("spec_type"))
    if spec_type is not None:
        normalized["spec_type"] = spec_type
    selected_spec_types = (
        frozenset(spec_type.split(",")) if spec_type is not None else frozenset()
    )
    draft_model_selected = bool(
        selected_spec_types.intersection(_DRAFT_MODEL_SPEC_TYPES)
    )
    draft_n_max_selected = bool(
        selected_spec_types.intersection(_DRAFT_N_MAX_SPEC_TYPES)
    )

    if values.get("spec_draft_model_file") is not None:
        normalized["spec_draft_model_file"] = normalize_spec_draft_model_file(
            values["spec_draft_model_file"]
        )

    draft_types_label = ", ".join(sorted(_DRAFT_MODEL_SPEC_TYPES))
    if "spec_draft_model_file" in normalized:
        if not draft_model_selected:
            raise ValueError(
                "spec_draft_model_file applies only when spec_type includes one of: "
                + draft_types_label
            )
    elif draft_model_selected:
        # Every external drafter needs its companion GGUF; failing here keeps
        # the rollout from reaching a predictor that cannot start.
        raise ValueError(
            "spec_draft_model_file is required when spec_type includes one of: "
            + draft_types_label
        )

    # Draft-model options apply only when at least one selected type loads a
    # separate drafter model. A mixed draft/ngram list therefore enables the
    # union of both families' options.
    for key in (
        "spec_draft_ngl", "spec_draft_threads", "spec_draft_threads_batch",
        "spec_draft_cache_type_k", "spec_draft_cache_type_v",
    ):
        if key in normalized and not draft_model_selected:
            raise ValueError(
                f"{key} applies only when spec_type includes one of: "
                + draft_types_label
            )

    if "spec_draft_n_max" in normalized and not draft_n_max_selected:
        raise ValueError(
            "spec_draft_n_max applies only when spec_type includes draft-mtp or "
            "an external-draft-model type"
        )

    if (
        "ngram-mod" in selected_spec_types
        and "spec_ngram_mod_n_min" in normalized
        and "spec_ngram_mod_n_max" in normalized
        and normalized["spec_ngram_mod_n_min"] > normalized["spec_ngram_mod_n_max"]
    ):
        raise ValueError(
            "spec_ngram_mod_n_min must not exceed spec_ngram_mod_n_max"
        )
    for key in (
        "spec_ngram_mod_n_min", "spec_ngram_mod_n_max", "spec_ngram_mod_n_match",
    ):
        if key in normalized and "ngram-mod" not in selected_spec_types:
            raise ValueError(f"{key} applies only when spec_type includes ngram-mod")
    if (
        "spec_ngram_simple_size_n" in normalized
        and "ngram-simple" not in selected_spec_types
    ):
        raise ValueError(
            "spec_ngram_simple_size_n applies only when spec_type includes ngram-simple"
        )

    if "api_key" in values and values["api_key"] is not None:
        raw_key = values["api_key"]
        if not isinstance(raw_key, str):
            raise ValueError("llama.cpp option api_key must be a string")
        key = raw_key.strip()
        if not key:
            raise ValueError("llama.cpp option api_key must not be empty")
        if len(key) > _LLAMA_CPP_API_KEY_MAX_LENGTH:
            raise ValueError(
                f"llama.cpp option api_key must be at most {_LLAMA_CPP_API_KEY_MAX_LENGTH} characters"
            )
        if not _LLAMA_CPP_API_KEY_RE.fullmatch(key):
            raise ValueError(
                "llama.cpp option api_key may contain only letters, digits, '.', '_', and '-'"
            )
        normalized["api_key"] = key
    return normalized


def redact_llama_cpp_options_for_metadata(
    options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Copy validated llama.cpp options without the write-only API key.

    The deploy worker still receives the full mapping (including ``api_key``)
    in its queued task parameters, but version metadata is readable through the
    version/list GET endpoints and prefills the deploy dialog, so the raw
    credential must never be persisted there. The key's presence is
    intentionally not recorded: the deploy form always starts with the
    access-key switch off and a freshly generated value.
    """
    redacted = dict(options or {})
    redacted.pop("api_key", None)
    return redacted


# vLLM --dtype choices (docs.vllm.ai). "auto" derives BF16/FP16 from the
# checkpoint; the explicit tokens let an operator pin precision.
VllmDtype = Literal[
    "auto", "bfloat16", "float", "float16", "float32", "half",
]
# vLLM --kv-cache-dtype choices. fp8 requires CUDA 11.8+/ROCm/Intel Gaudi;
# bfloat16/float16 are only valid when they match the model's dtype.
VllmKvCacheDtype = Literal[
    "auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_e5m2",
]
# vLLM --quantization whitelist. The value is interpolated into the predictor
# command, so only a fixed set of recognized formats is accepted; vLLM still
# auto-detects quantization from the checkpoint when this is unset.
VllmQuantization = Literal[
    "awq", "awq_marlin", "gptq", "gptq_marlin", "gptqmodel", "marlin",
    "bnb", "fp8", "int8", "compressed-tensors",
]
# vLLM --distributed-executor-backend choices. "mp" is the single-node default;
# "ray" is the only multi-process backend NF exposes (cross-node Ray is out of
# scope for this release).
VllmDistributedBackend = Literal["mp", "ray"]

_VLLM_DTYPE = frozenset(get_args(VllmDtype))
_VLLM_KV_CACHE_DTYPE = frozenset(get_args(VllmKvCacheDtype))
_VLLM_QUANTIZATION = frozenset(get_args(VllmQuantization))
_VLLM_DISTRIBUTED_BACKEND = frozenset(get_args(VllmDistributedBackend))
# Per-key integer windows for the numeric vLLM knobs. gpu_memory_utilization is
# a float in (0, 1]; the rest are positive integers.
_VLLM_INT_OPTIONS: dict[str, tuple[int, int]] = {
    "max_num_seqs": (1, 1024),
    "max_num_batched_tokens": (1, 1_048_576),
    "swap_space": (0, 1024),
}
_VLLM_ENUM_OPTIONS: dict[str, frozenset[str]] = {
    "dtype": _VLLM_DTYPE,
    "kv_cache_dtype": _VLLM_KV_CACHE_DTYPE,
    "quantization": _VLLM_QUANTIZATION,
    "distributed_executor_backend": _VLLM_DISTRIBUTED_BACKEND,
}


def normalize_vllm_options(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and canonicalize customer-selected vLLM engine settings.

    Only the structured whitelist accepted by the deploy API may reach the
    predictor command: integers are range-checked, the four enum tokens are
    matched case-insensitively against fixed vocabularies, ``gpu_memory_utilization``
    is a float in (0, 1], and the two booleans are normalized to ``bool``. An
    empty mapping means upstream/runtime defaults. Booleans are returned as real
    booleans so manifest construction can emit the correct ``--flag``/``--no-flag``
    pair instead of trusting truthiness of arbitrary text.
    """
    if not values:
        return {}
    allowed = set(_VLLM_INT_OPTIONS) | set(_VLLM_ENUM_OPTIONS) | {
        "gpu_memory_utilization", "enable_prefix_caching", "enforce_eager",
    }
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError("unsupported vllm options: " + ", ".join(unknown))

    normalized: dict[str, Any] = {}
    for key, (minimum, maximum) in _VLLM_INT_OPTIONS.items():
        if key not in values or values[key] is None:
            continue
        raw = values[key]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"vllm option {key} must be an integer")
        if not minimum <= raw <= maximum:
            raise ValueError(
                f"vllm option {key} must be between {minimum} and {maximum}"
            )
        normalized[key] = raw

    for key in ("gpu_memory_utilization",):
        if key not in values or values[key] is None:
            continue
        raw = values[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"vllm option {key} must be a number")
        value = float(raw)
        if not 0.0 < value <= 1.0:
            raise ValueError("vllm option gpu_memory_utilization must be in (0, 1]")
        normalized[key] = value

    for key, choices in _VLLM_ENUM_OPTIONS.items():
        if key not in values or values[key] is None:
            continue
        value = str(values[key]).strip().lower()
        if value not in choices:
            raise ValueError(
                f"vllm option {key} must be one of: " + ", ".join(sorted(choices))
            )
        normalized[key] = value

    for key in ("enable_prefix_caching", "enforce_eager"):
        if key not in values or values[key] is None:
            continue
        raw = values[key]
        if not isinstance(raw, bool):
            raise ValueError(f"vllm option {key} must be a boolean")
        normalized[key] = raw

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


def normalize_rpc_worker_vendor(value: object) -> RpcWorkerVendor:
    """Normalize an administrator-declared RPC Worker silicon vendor.

    The vendor is mandatory: an absent or unrecognized token is a hard error
    rather than a silent placeholder, because every later decision (which
    backends are legal, which device group owns the silicon) depends on it.
    """
    vendor = str(value or "").strip().lower()
    if not vendor:
        raise ValueError("vendor is required: choose nvidia, amd, intel, or cpu")
    if vendor not in RPC_WORKER_VENDORS:
        raise ValueError(
            "vendor must be one of: " + ", ".join(sorted(RPC_WORKER_VENDORS))
        )
    return vendor  # type: ignore[return-value]


def normalize_rpc_worker_backend(value: object) -> RpcWorkerBackend:
    """Normalize an administrator-declared ggml RPC userspace backend.

    The backend is mandatory and must belong to ``RPC_WORKER_BACKENDS``.
    ``validate_rpc_vendor_backend`` is what additionally restricts it to the
    backends the declared vendor can actually drive.
    """
    backend = str(value or "").strip().lower()
    if not backend:
        raise ValueError(
            "backend is required: choose vulkan, cuda, hip, sycl, or cpu"
        )
    if backend not in RPC_WORKER_BACKENDS:
        raise ValueError(
            "backend must be one of: " + ", ".join(sorted(RPC_WORKER_BACKENDS))
        )
    return backend  # type: ignore[return-value]


def validate_rpc_vendor_backend(
    vendor: RpcWorkerVendor, backend: RpcWorkerBackend,
) -> None:
    """Reject a backend the declared silicon family cannot drive.

    Raises ``ValueError`` naming both tokens so the administrator sees exactly
    which pairing is impossible instead of a generic enum complaint. Vulkan is
    legal for every vendor; cuda/hip/sycl are vendor-private.
    """
    allowed = RPC_BACKEND_BY_VENDOR.get(vendor, frozenset())
    if backend not in allowed:
        raise ValueError(
            f"vendor {vendor!r} cannot use backend {backend!r}; "
            f"allowed backends: {', '.join(sorted(allowed)) or 'none'}"
        )


def normalize_rpc_device_group(value: object, endpoint: str) -> str:
    """Normalize the physical-device identity shared by alternative profiles.

    An absent group falls back to the endpoint, preserving the historical
    one-endpoint/one-device exclusion for legacy directory entries. Paired
    Vulkan/native profiles for the same physical GPU must supply the same
    explicit stable group so leases can exclude both alternatives together.
    """
    group = str(value or "").strip()
    if not group:
        return endpoint
    if len(group) > 128 or any(ord(char) < 32 for char in group):
        raise ValueError("device_group must be at most 128 printable characters")
    if not _RPC_DEVICE_GROUP.fullmatch(group):
        raise ValueError(
            "device_group must start with a letter or digit and contain only "
            "letters, digits, '.', '_', ':', '/', or '-'"
        )
    return group


def _normalize_gpu_count(value: object, endpoint: str, vendor: RpcWorkerVendor) -> int:
    """Normalize the administrator-declared GPU device count for one Worker.

    An absent value defaults to one so legacy directory entries keep their
    historical behavior. A present value must be an integer of at least one,
    and only a GPU vendor may request more than one because only a GPU
    vendor has a container extended resource to allocate.
    """
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"RPC Worker {endpoint} gpu_count must be an integer")
    if value < 1:
        raise ValueError(f"RPC Worker {endpoint} gpu_count must be at least 1")
    if vendor == "cpu" and value != 1:
        raise ValueError(
            f"RPC Worker {endpoint} gpu_count is only valid for GPU vendors"
        )
    return value


def normalize_rpc_worker_directory(values: object) -> list[dict[str, Any]]:
    """Validate RPC suggestions and optional existing-Deployment bindings.

    Each entry contains an RPC endpoint, optional descriptive label/node,
    gpu_count (default one), and either no Kubernetes binding or both
    ``deployment_namespace`` and ``deployment_name``. ``service`` defaults to
    the Deployment name and names the pre-existing Service used for
    ready-endpoint verification. Every entry must also declare a ``vendor``
    and a ``backend`` that form a legal pairing (see ``RPC_BACKEND_BY_VENDOR``);
    both are required, never defaulted. Endpoints and Deployment bindings are
    unique. No network probe or topology discovery is performed here.
    """
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("model_rpc_workers must be a list")
    if len(values) > RPC_WORKER_DIRECTORY_LIMIT:
        raise ValueError(
            f"model_rpc_workers cannot contain more than {RPC_WORKER_DIRECTORY_LIMIT} entries"
        )

    workers: list[dict[str, Any]] = []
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
        vendor = normalize_rpc_worker_vendor(raw.get("vendor"))
        backend = normalize_rpc_worker_backend(raw.get("backend"))
        # Silicon and userspace stack are one decision, not two: the pairing is
        # validated here so an impossible combination can never reach the
        # directory, drift checks, or the deploy selector.
        validate_rpc_vendor_backend(vendor, backend)
        gpu_count = _normalize_gpu_count(raw.get("gpu_count"), endpoint, vendor)
        device_group = normalize_rpc_device_group(raw.get("device_group"), endpoint)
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
        entry = {
            "endpoint": endpoint,
            "label": label,
            "node": node,
            "vendor": vendor,
            "backend": backend,
            "device_group": device_group,
            "gpu_count": gpu_count,
        }
        if deployment_name:
            entry.update({
                "deployment_namespace": deployment_namespace,
                "deployment_name": deployment_name,
                "service": service,
            })
        workers.append(entry)
    return workers


def managed_rpc_workers(values: object) -> dict[str, dict[str, Any]]:
    """Return normalized directory entries that NF may scale, keyed by endpoint."""
    return {
        entry["endpoint"]: entry
        for entry in normalize_rpc_worker_directory(values)
        if entry.get("deployment_name")
    }
