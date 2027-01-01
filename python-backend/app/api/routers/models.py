# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Model routes: model/version management."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional, Union, get_args

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.helpers import (
    error,
    get_svc,
    not_found,
    require_platform_super_admin,
    tenant_id,
    username,
)
from app.api.routers.base_models import (
    BaseModelPoolDeleteResponse,
    BaseModelPoolEntryResponse,
    BaseModelPoolErrorResponse,
)
from app.core.config import config
from app.core.images import nf_image, serving_image, vllm_serving_image
from app.core.util import new_id, paginate
from app.services import Services
from app.services.model_format import (
    FORMAT_GGUF,
    FORMAT_HUGGINGFACE,
    FORMAT_OPENVINO_IR,
    FORMAT_TENSORRT_PLAN,
    artifact_capability_permitted,
    artifact_format_catalog,
    artifact_format_definition,
    artifact_format_for_primary,
    normalize_artifact_relative_path,
    serving_format,
)
from app.services.model_upload import (
    AmbiguousPrimaryArtifactError,
    ArtifactUploadError,
    prepare_artifact_upload,
)
from app.services.base_models import (
    BaseModelConflict,
    BaseModelError,
    BasePublicationNotFound,
)
from app.services.models import (
    ModelDeleteConflict,
    ModelPublicationConflict,
    ModelTrialError,
    _json_safe_int64,
    deploy_request_snapshot,
)
from app.services.serving import (
    LlamaCppCacheType,
    LlamaCppFlashAttn,
    LlamaCppSpecType,
    RUNTIME_LLAMA_CPP_RPC,
    RUNTIME_VLLM,
    VllmDistributedBackend,
    VllmDtype,
    VllmKvCacheDtype,
    VllmQuantization,
    is_llama_cpp_runtime,
    is_vllm_runtime,
    normalize_llama_cpp_options,
    normalize_node_name,
    normalize_rpc_endpoints,
    normalize_vllm_options,
    redact_llama_cpp_options_for_metadata,
)

router = APIRouter()

log = logging.getLogger("app.routers.models")


def _tenant_namespace(tenant: str, explicit: str = "") -> str:
    """Resolve the target cluster namespace for a tenant (default -> admin ns)."""
    if explicit:
        return explicit
    if tenant and tenant != "default":
        return f"nereidforge-{tenant}"
    return config.serving.namespace or "nereidforge"


class ModelCreate(BaseModel):
    """Create model request body."""
    name: str
    description: Optional[str] = ""
    framework: Optional[str] = "pytorch"
    task_type: Optional[str] = "detection"


class ModelUpdate(BaseModel):
    """Update model request body."""
    name: Optional[str] = None
    description: Optional[str] = None
    framework: Optional[str] = None
    task_type: Optional[str] = None


class VersionCreate(BaseModel):
    """Create model version request body (uploaded file path)."""
    version: str
    description: Optional[str] = ""
    file_path: Optional[str] = ""
    size_bytes: Optional[int] = 0
    metadata: Optional[dict] = None


class ModelImportPreviewRequest(BaseModel):
    """Select a Hub repository, NF S3 object/prefix, or approved NFS directory."""

    source: str = Field(
        description="huggingface, modelscope, s3, or nfs",
        json_schema_extra={"enum": ["huggingface", "modelscope", "s3", "nfs"]},
    )
    repo_id: str = Field(default="", description="Required for Hub: owner/name")
    revision: str = Field(
        default="",
        description="Branch, tag, or commit SHA; empty resolves the default branch",
    )
    source_uri: str = Field(
        default="",
        description=(
            "Required for S3: s3://configured-bucket/object-or-prefix; for NFS: "
            "nfs://configured-root-id/relative-model-directory"
        ),
    )
    token: str = Field(
        default="",
        json_schema_extra={"writeOnly": True},
        description="Optional private Hub token; encrypted in task storage and never returned",
    )
    primary_file: str = Field(
        default="",
        description="Relative primary path when a repository has multiple candidates",
    )
    artifact_format: str = Field(
        default="",
        description="Optional declared format; otherwise auto-detect the primary artifact",
    )


class ModelImportCreateRequest(ModelImportPreviewRequest):
    """Create an asynchronous, revision-pinned model-version import."""

    version: str = Field(min_length=1, max_length=128)
    description: Optional[str] = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    selected_files: Optional[list[str]] = Field(
        default=None,
        description=(
            "Optional explicit subset of preview file paths to download and "
            "register. Omit or pass null to import every listed file. An "
            "empty list is rejected, and every path must exactly match a "
            "preview file in the resolved revision."
        ),
    )


class ModelImportFileResponse(BaseModel):
    """Describe one validated repository file in an import preview."""

    path: str
    size: int | str
    sha256: str


class ModelImportPreviewResponse(BaseModel):
    """Return the resolved revision and complete artifact manifest before import."""

    source: str
    repo_id: str
    requested_revision: str
    resolved_revision: str
    files: list[ModelImportFileResponse]
    file_count: int
    total_bytes: int | str
    primary_file: str
    artifact_format: str
    capabilities: list[str]


class ModelImportTaskResponse(BaseModel):
    """Confirm that a model import task was enqueued after manifest validation."""

    task_id: str
    status: str
    model_name: str
    version: str
    source: str
    resolved_revision: str
    file_count: int
    total_bytes: int | str


class ModelNfsRootResponse(BaseModel):
    """Describe one administrator-approved NFS root available to the tenant."""

    id: str
    label: str


class ModelNfsRootCatalogResponse(BaseModel):
    """Return the selectable NFS roots without revealing server or local paths."""

    roots: list[ModelNfsRootResponse] = Field(default_factory=list)


class ArtifactFormatDescriptor(BaseModel):
    """ArtifactFormatDescriptor exposes accepted suffixes and implemented workflows."""

    id: str
    label: str
    extensions: list[str]
    primary_extensions: list[str]
    primary_names: list[str] = Field(default_factory=list)
    capabilities: list[str]
    compiled: bool


class ArtifactFormatCatalogResponse(BaseModel):
    """ArtifactFormatCatalogResponse is the frontend's upload allowlist and capability source."""

    formats: list[ArtifactFormatDescriptor]
    archive_suffixes: list[str]


class EdgePackageDeviceResponse(BaseModel):
    """EdgePackageDeviceResponse summarizes one executed or unavailable device check."""

    device: str
    status: str


class EdgePackageSummaryResponse(BaseModel):
    """EdgePackageSummaryResponse exposes one ready package without requiring tar inspection."""

    precision: str
    status: str
    revision: Optional[str] = None
    package_uri: Optional[str] = None
    package_sha256: Optional[str] = None
    package_bytes: Optional[int] = None
    detection_count: Optional[int] = None
    devices: list[EdgePackageDeviceResponse] = Field(default_factory=list)
    quality_gate_passed: Optional[bool] = None
    map50_baseline: Optional[float] = None
    map50_candidate: Optional[float] = None


class EdgePackageListResponse(BaseModel):
    """EdgePackageListResponse identifies a model version and all downloadable packages."""

    model_id: str
    version: str
    packages: list[EdgePackageSummaryResponse] = Field(default_factory=list)


class ModelVersionResponse(BaseModel):
    """ModelVersionResponse describes a registered version and its artifact metadata."""

    model_config = ConfigDict(extra="allow")

    id: str
    model_id: str
    version: str
    description: str = ""
    file_path: str = ""
    size_bytes: int | str = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: str
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    artifacts_count: int = 0
    created_by: str = ""
    created_at: str = ""
    base_model_pool_id: Optional[str] = None
    base_model_name: Optional[str] = None
    base_model_status: Optional[str] = None
    base_model_description: Optional[str] = None


class BasePublicationRequest(BaseModel):
    """Optional training-pool lifecycle metadata for a version publication."""

    status: Optional[str] = Field(
        default=None,
        description="original, develop, or production; omitted preserves the current value",
    )
    description: Optional[str] = Field(
        default=None,
        description="Training-pool description; omitted preserves the current value",
    )


class TrainableVersionItem(BaseModel):
    """Describe one registry version with its resolved continued-training checkpoint."""

    model_id: str
    model_name: str
    version: str
    task_type: str
    trainable: bool
    checkpoint_uri: str
    arch: str = ""
    size_bytes: int | str = 0
    created_at: Optional[str] = None


class TrainableVersionListResponse(BaseModel):
    """Return the tenant's trainable registry versions for the training form."""

    items: list[TrainableVersionItem] = Field(default_factory=list)
    total: int


class ModelUploadErrorResponse(BaseModel):
    """ModelUploadErrorResponse reports validation failures before version registration."""

    detail: str


class ModelImportErrorResponse(ModelUploadErrorResponse):
    """ModelImportErrorResponse optionally lists safe paths for ambiguous primary selection."""

    primary_candidates: list[str] = Field(default_factory=list)


class ModelDeleteResponse(BaseModel):
    """ModelDeleteResponse confirms that registry records were removed or archived."""

    deleted: bool


class ModelDeleteErrorResponse(BaseModel):
    """ModelDeleteErrorResponse describes authorization, lookup, or liveness failures."""

    detail: str


_MODEL_DELETE_RESPONSES = {
    401: {"model": ModelDeleteErrorResponse, "description": "Authentication required"},
    403: {"model": ModelDeleteErrorResponse, "description": "Platform super administrator required"},
    404: {"model": ModelDeleteErrorResponse, "description": "Model or version not found"},
    409: {
        "model": ModelDeleteErrorResponse,
        "description": "A live service or published base-model reference blocks deletion",
    },
}

_PUBLICATION_RESPONSES = {
    401: {"model": BaseModelPoolErrorResponse, "description": "Authentication required"},
    403: {
        "model": BaseModelPoolErrorResponse,
        "description": "Tenant header does not match the authenticated tenant",
    },
    400: {
        "model": BaseModelPoolErrorResponse,
        "description": "Unsupported task/artifact, non-S3 or missing artifact, or invalid status",
    },
    404: {
        "model": BaseModelPoolErrorResponse,
        "description": "Stable version ID or tenant-scoped parent model not found",
    },
    409: {
        "model": BaseModelPoolErrorResponse,
        "description": "A manual row or another version owns the deterministic pool name",
    },
}


def _llama_cpp_spec_type_json_schema(schema: dict[str, Any]) -> None:
    """Render the spec_type field as the documented string-or-array oneOf."""
    enum_values = list(get_args(LlamaCppSpecType))
    schema.pop("anyOf", None)
    schema["oneOf"] = [
        {
            "type": "string",
            "enum": enum_values,
            "description": "A single strategy token or comma-separated token list.",
        },
        {
            "type": "array",
            "items": {"type": "string", "enum": enum_values},
        },
    ]


class LlamaCppDeployOptions(BaseModel):
    """Validated optional llama.cpp predictor performance and access settings.

    These fields map only to fixed upstream flags. RPC endpoints, model path,
    layer count, split mode, and other topology settings remain owned by NF and
    cannot be overridden by request text. Draft-model options follow the
    speculative-decoding contract: external-draft-model spec types require
    ``spec_draft_model_file`` and accept draft length, draft layers, draft
    threads, and draft KV quantization; ngram modes use their own sizing knobs.

    ``api_key`` is opt-in: when supplied (the UI can auto-generate one), the
    predictor requires it on every request via ``--api-key``.
    """

    model_config = ConfigDict(extra="forbid")

    api_key: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Optional access key for the llama.cpp OpenAI-compatible endpoint. "
            "When set, the predictor requires this value on every request "
            "(maps to --api-key). Leave empty to keep the endpoint unauthenticated. "
            "Allowed characters: letters, digits, '.', '_', '-'."
        ),
    )

    parallel: Optional[int] = Field(
        default=None,
        ge=1,
        le=16,
        description="Number of server slots; maps to llama.cpp --parallel.",
    )
    threads: Optional[int] = Field(
        default=None,
        ge=1,
        le=64,
        description="CPU generation threads; maps to llama.cpp --threads.",
    )
    ubatch_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=2048,
        description=(
            "Physical prompt/checkpoint batch size; maps to --ubatch-size. "
            "Larger values can improve prompt throughput but use more memory."
        ),
    )
    cache_type_k: Optional[LlamaCppCacheType] = Field(
        default=None,
        description="K-cache quantization; maps to --cache-type-k.",
    )
    cache_type_v: Optional[LlamaCppCacheType] = Field(
        default=None,
        description=(
            "V-cache quantization; maps to --cache-type-v. Lower precision "
            "can reduce KV memory but may degrade quality or backend support."
        ),
    )
    flash_attn: Optional[LlamaCppFlashAttn] = Field(
        default=None,
        description="Flash Attention mode; maps to --flash-attn auto|on|off.",
    )
    spec_type: Optional[Union[LlamaCppSpecType, list[LlamaCppSpecType]]] = Field(
        default=None,
        description=(
            "One speculative decoding strategy, an array of strategies, or a "
            "comma-separated strategy list. The backend canonicalizes multiple "
            "values into one comma-separated --spec-type argument. none is "
            "exclusive; the DFlash-family types cannot be combined with each "
            "other; ngram modes may mix with each other and with draft-model "
            "types. "
            "draft-mtp reuses this GGUF's own MTP/nextn heads; draft-simple, "
            "draft-eagle3, draft-dflash, draft-dspark, draft-dflash2, and "
            "draft-lilicorr load a separate drafter GGUF named by "
            "spec_draft_model_file; ngram modes draft from matching prompt text."
        ),
        json_schema_extra=_llama_cpp_spec_type_json_schema,
    )

    @field_validator("spec_type", mode="before")
    @classmethod
    def split_comma_separated_spec_type(cls, value: Any) -> Any:
        """Accept the upstream CLI's comma-separated string representation.

        Pydantic validates arrays against the literal enum. A scalar string is
        split before validation so both ``"ngram-mod"`` and
        ``"ngram-mod,ngram-map-k4v"`` reach the same enum checks as arrays. The
        service layer remains the owner of cross-value combination rules.
        """
        if isinstance(value, str):
            return [item.strip() for item in value.split(",")]
        return value

    spec_draft_n_max: Optional[int] = Field(
        default=None,
        ge=1,
        le=16,
        description=(
            "Maximum drafted tokens; maps to --spec-draft-n-max and is valid "
            "only with draft-mtp or an external-draft-model spec type."
        ),
    )
    spec_draft_model_file: Optional[str] = Field(
        default=None,
        max_length=255,
        description=(
            "Drafter GGUF filename inside the model directory; required by "
            "every external-draft-model spec type (draft-simple, "
            "draft-eagle3, draft-dflash, draft-dspark, draft-dflash2, "
            "draft-lilicorr) and rejected for draft-mtp/ngram modes. Maps to "
            "--spec-draft-model. Filename only: no '/', '\\', '..', or "
            "absolute paths."
        ),
    )
    spec_draft_ngl: Optional[int] = Field(
        default=None,
        ge=-1,
        le=999,
        description=(
            "Maximum draft-model layers kept in VRAM; -1 means every layer. "
            "Maps to --spec-draft-ngl and is valid only with "
            "external-draft-model spec types."
        ),
    )
    spec_draft_threads: Optional[int] = Field(
        default=None,
        ge=1,
        le=64,
        description=(
            "CPU threads for draft-model generation; maps to "
            "--spec-draft-threads (runtime default: the main --threads value). "
            "Valid only with external-draft-model spec types."
        ),
    )
    spec_draft_threads_batch: Optional[int] = Field(
        default=None,
        ge=1,
        le=64,
        description=(
            "CPU threads for draft-model batch/prompt processing; maps to "
            "--spec-draft-threads-batch (runtime default: --spec-draft-threads). "
            "Valid only with external-draft-model spec types."
        ),
    )
    spec_draft_cache_type_k: Optional[LlamaCppCacheType] = Field(
        default=None,
        description=(
            "K-cache quantization for the draft model; maps to "
            "--spec-draft-type-k. Valid only with external-draft-model spec "
            "types. NF exposes the same conservative whitelist as the main "
            "KV cache; the runtime additionally accepts f32, bf16, f8_e4m3, "
            "q4_1, iq4_nl, q5_0, and q5_1."
        ),
    )
    spec_draft_cache_type_v: Optional[LlamaCppCacheType] = Field(
        default=None,
        description=(
            "V-cache quantization for the draft model; maps to "
            "--spec-draft-type-v. Valid only with external-draft-model spec "
            "types; runtime value set as for the K variant."
        ),
    )
    spec_ngram_mod_n_min: Optional[int] = Field(
        default=None,
        ge=1,
        le=256,
        description=(
            "Minimum number of ngram tokens for ngram-mod; maps to "
            "--spec-ngram-mod-n-min (runtime default 48). Rejected for every "
            "other spec type."
        ),
    )
    spec_ngram_mod_n_max: Optional[int] = Field(
        default=None,
        ge=1,
        le=256,
        description=(
            "Maximum number of ngram tokens for ngram-mod; maps to "
            "--spec-ngram-mod-n-max (runtime default 64). Rejected for every "
            "other spec type."
        ),
    )
    spec_ngram_mod_n_match: Optional[int] = Field(
        default=None,
        ge=1,
        le=256,
        description=(
            "Lookup length for ngram-mod matching; maps to "
            "--spec-ngram-mod-n-match (runtime default 24). Rejected for "
            "every other spec type."
        ),
    )
    spec_ngram_simple_size_n: Optional[int] = Field(
        default=None,
        ge=1,
        le=256,
        description=(
            "Lookup n-gram length for ngram-simple; maps to "
            "--spec-ngram-simple-size-n (runtime default 12). Rejected for "
            "every other spec type."
        ),
    )


class VllmDeployOptions(BaseModel):
    """Validated optional vLLM engine settings for HuggingFace serving.

    These fields map only to fixed ``vllm serve`` flags. Model path, served
    name, host, port, and tensor-parallel width stay owned by NF. Booleans emit
    the correct ``--flag``/``--no-flag`` pair; enums and numbers are whitelisted
    so no free-form text reaches the predictor command.
    """

    model_config = ConfigDict(extra="forbid")

    gpu_memory_utilization: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Fraction of GPU memory the engine may use; maps to "
            "--gpu-memory-utilization (runtime default 0.9)."
        ),
    )
    max_num_seqs: Optional[int] = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "Maximum concurrent sequences the engine will schedule; maps to "
            "--max-num-seqs. Raise it for high-concurrency serving at the cost "
            "of KV-cache memory."
        ),
    )
    max_num_batched_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=1_048_576,
        description=(
            "Maximum tokens processed per scheduler step; maps to "
            "--max-num-batched-tokens (runtime default 2048). Larger values "
            "improve prompt throughput but raise activation memory."
        ),
    )
    enable_prefix_caching: Optional[bool] = Field(
        default=None,
        description=(
            "Reuse KV blocks across requests with a shared prefix; maps to "
            "--enable-prefix-caching / --no-enable-prefix-caching (runtime "
            "default on)."
        ),
    )
    enforce_eager: Optional[bool] = Field(
        default=None,
        description=(
            "Disable CUDA graphs and torch.compile for maximal compatibility; "
            "maps to --enforce-eager / --no-enforce-eager (runtime default off). "
            "Sacrifices throughput for stability."
        ),
    )
    dtype: Optional[VllmDtype] = Field(
        default=None,
        description=(
            "Model weight/activation dtype; maps to --dtype. 'auto' derives "
            "BF16/FP16 from the checkpoint."
        ),
    )
    swap_space: Optional[int] = Field(
        default=None,
        ge=0,
        le=1024,
        description=(
            "CPU swap space per GPU in GiB; maps to --swap-space (runtime "
            "default 4). 0 disables swapping."
        ),
    )
    distributed_executor_backend: Optional[VllmDistributedBackend] = Field(
        default=None,
        description=(
            "Executor backend; maps to --distributed-executor-backend. 'mp' is "
            "the single-node default; 'ray' is the only multi-process backend "
            "exposed (cross-node Ray is not in scope)."
        ),
    )
    kv_cache_dtype: Optional[VllmKvCacheDtype] = Field(
        default=None,
        description=(
            "KV-cache storage dtype; maps to --kv-cache-dtype. fp8 requires "
            "CUDA 11.8+/ROCm/Intel Gaudi; bfloat16/float16 must match the "
            "model dtype."
        ),
    )
    quantization: Optional[VllmQuantization] = Field(
        default=None,
        description=(
            "Override the checkpoint's quantization method; maps to "
            "--quantization. Leave unset to let vLLM auto-detect it."
        ),
    )


class DeployRequest(BaseModel):
    """Deploy model version request body."""
    target: Optional[str] = "cpu"
    runtime: Optional[str] = None
    runtime_type: Optional[str] = None  # frontend sends runtime_type (openvino/triton)
    runtime_image: Optional[str] = None
    gpu: Optional[str] = None
    node: Optional[str] = Field(
        default=None,
        max_length=253,
        description=(
            "Optional single Kubernetes node hostname that hard-pins the "
            "predictor; empty leaves placement to Kubernetes unless nodes or "
            "colocate_predictor is supplied. GPU runtimes require a non-CPU "
            "accelerator selection; the CPU-only llama.cpp RPC predictor accepts "
            "any ready/schedulable node."
        ),
    )
    nodes: list[str] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "Optional candidate Kubernetes node hostnames restricting predictor "
            "placement to this set (Kubernetes still chooses one). Mutually "
            "exclusive with node. Empty means no restriction."
        ),
    )
    colocate_predictor: bool = Field(
        default=False,
        description=(
            "Explicit llama.cpp RPC placement policy: when true, place the CPU-only "
            "main predictor on the same node as the selected managed RPC Worker(s) "
            "using their directory node metadata. Requires all selected managed "
            "Workers to share one node; mutually exclusive with node and nodes."
        ),
    )
    gpu_count: int = Field(
        default=1, ge=1,
        description="Accelerator count requested by one predictor pod; values above one require vLLM.",
    )
    cpu_request: Optional[str] = Field(
        default=None,
        description=(
            "Positive Kubernetes CPU quantity; defaults to 8 for vLLM and "
            "llama.cpp RPC, and 1 for other runtimes."
        ),
    )
    memory_request: Optional[str] = Field(
        default=None,
        description=(
            "Positive Kubernetes memory quantity; defaults to 32Gi for vLLM, "
            "16Gi for the CPU-only llama.cpp RPC predictor, and 2Gi for other runtimes."
        ),
    )
    tensor_parallel_size: Optional[int] = Field(
        default=None, ge=1,
        description="Single-node vLLM tensor-parallel width; defaults to gpu_count and cannot exceed it.",
    )
    max_model_len: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional maximum context length: vLLM --max-model-len or llama.cpp --ctx-size.",
    )
    llama_cpp_options: Optional[LlamaCppDeployOptions] = Field(
        default=None,
        description=(
            "Optional structured llama.cpp performance flags and the opt-in "
            "api_key access credential; accepted only for GGUF/llama.cpp RPC "
            "and rejected for every other runtime."
        ),
    )
    vllm_options: Optional[VllmDeployOptions] = Field(
        default=None,
        description=(
            "Optional structured vLLM engine settings; accepted only for "
            "HuggingFace/vLLM and rejected for every other runtime."
        ),
    )
    rpc_servers: list[str] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "ggml-rpc Worker host:port endpoints for llama.cpp. Directory entries "
            "bound to an existing Deployment are exclusively leased and scaled by "
            "NF; unbound endpoints remain externally managed. NF never creates "
            "Worker Deployments; for a bound Worker it may set the bound Deployment's container resource limit to the entry's gpu_count (one by default)."
        ),
    )
    rpc_selection: Optional[str] = Field(
        default="manual",
        description=(
            "llama.cpp RPC Worker selection mode. 'manual' accepts arbitrary "
            "host:port endpoints (managed directory endpoints are leased, "
            "unbound endpoints stay external). 'selected' requires rpc_servers "
            "to list one or more currently unleased enabled NF-managed Workers "
            "with node metadata and at most one Worker per node. 'auto' selects "
            "one currently unleased enabled NF-managed Worker and requires "
            "rpc_servers to be empty. The accelerator stack is an attribute of "
            "the chosen Worker, so callers never declare it: each managed "
            "Worker directory entry declares the vendor and userspace backend "
            "its Deployment actually runs, and NF verifies that pairing against "
            "the live Deployment before scaling."
        ),
    )
    rpc_worker_nodes: list[str] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "Optional node filter for rpc_selection=auto: only enabled managed "
            "RPC Workers whose directory node is listed are eligible. Requires "
            "auto mode; empty considers every enabled managed Worker."
        ),
    )
    domain: Optional[str] = Field(
        default=None,
        description="Optional bare DNS hostname for the ingress; when omitted, NF may generate one from platform_domain.",
    )
    # Optional: override the model URI (e.g., for deploying a specific artifact URI directly)
    model_uri: Optional[str] = None
    primary_file: Optional[str] = Field(
        default=None,
        max_length=4096,
        description=(
            "Which primary artifact of this version the deployment serves. One "
            "version may list several primaries — a single model directory "
            "commonly holds every GGUF quantization — while the version row "
            "records only the one chosen at import, so omitting this field "
            "keeps that recorded primary. A supplied value must already appear "
            "in the version's own file listing and must be a primary for the "
            "version's artifact format, which keeps a request from pointing "
            "serving at an object the operator never registered (a "
            "tokenizer's config.json, a stray .txt, or a path outside the "
            "bundle)."
        ),
    )


class VersionUndeployResponse(BaseModel):
    """Accepted undeployment verification task for a model version."""

    undeployed: bool
    service: str
    run_id: str
    task_id: str


class DeployResponse(BaseModel):
    """DeployResponse confirms asynchronous task creation and reports non-fatal fit warnings."""

    task_id: str
    state: str
    service: str
    namespace: str
    runtime: str
    image: str
    domain: str
    url: str
    warnings: list[str]
    message: str


class OpenAIEndpointFields(BaseModel):
    """OpenAI-compatible endpoint fields for vLLM and llama.cpp RPC services."""

    openai_base_url: Optional[str] = None
    openai_cluster_url: Optional[str] = None
    openai_model: Optional[str] = None


class ServingStatusResponse(OpenAIEndpointFields):
    """ServingStatusResponse combines registry lifecycle state with live KServe readiness."""

    deployed: bool
    service: str
    url: str
    domain: str
    state: Optional[str] = None
    ready: Optional[bool] = None
    live_state: Optional[str] = Field(
        default=None,
        description="Confirmed InferenceService presence/readiness after cancellation or failure",
    )
    error: Optional[str] = None


class DeployRequestSnapshot(BaseModel):
    """The deployment choices an operator made, persisted on the version row.

    Every field is optional because a snapshot is written once at deploy time
    and older deployments have none, but a recorded snapshot always carries the
    full set the deploy dialog offered. This is the answer to "what did I
    actually deploy?" that does not depend on the queued task still existing.
    """

    model_config = ConfigDict(extra="ignore")

    runtime_type: Optional[str] = Field(
        default=None,
        description="Serving runtime label chosen in the dialog, e.g. kserve-llama-cpp-rpc.",
    )
    runtime_image: Optional[str] = Field(
        default=None,
        description="Runtime container image resolved for this deployment.",
    )
    artifact_format: Optional[str] = Field(
        default=None,
        description="Artifact format of the deployed version (gguf, huggingface, …).",
    )
    primary_file: Optional[str] = Field(
        default=None,
        description="Primary artifact file inside the resolved bundle.",
    )
    model_uri: Optional[str] = Field(
        default=None,
        description="Resolved bundle or object-store URI the predictor loads from.",
    )
    gpu: Optional[str] = Field(
        default=None,
        description="Device resource requested, with 'cpu' meaning no accelerator.",
    )
    gpu_count: Optional[int] = Field(
        default=None,
        description="Number of accelerator devices requested.",
    )
    cpu_request: Optional[str] = Field(
        default=None,
        description="CPU request for the predictor container.",
    )
    memory_request: Optional[str] = Field(
        default=None,
        description="Memory request for the predictor container.",
    )
    tensor_parallel_size: Optional[int] = Field(
        default=None,
        description="Tensor-parallel width for vLLM deployments.",
    )
    max_model_len: Optional[int] = Field(
        default=None,
        description="Maximum context length passed to the runtime.",
    )
    node: Optional[str] = Field(
        default=None,
        description="Single node the deployment was pinned to, empty when unpinned.",
    )
    nodes: list[str] = Field(
        default_factory=list,
        description="Node pool the deployment may schedule onto.",
    )
    colocate_predictor: bool = Field(
        default=False,
        description="Whether the predictor shares a node with other workloads.",
    )
    rpc_selection: Optional[str] = Field(
        default=None,
        description="RPC Worker selection mode: manual, selected, or auto.",
    )
    rpc_servers: list[str] = Field(
        default_factory=list,
        description="RPC Worker endpoints the deployment is bound to.",
    )
    rpc_worker_nodes: list[str] = Field(
        default_factory=list,
        description="Node filter applied when an RPC Worker was chosen automatically.",
    )
    llama_cpp_options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Validated llama.cpp advanced options. The write-only api_key is "
            "never persisted here; its presence is not recorded either."
        ),
    )
    vllm_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Validated vLLM advanced options, empty for non-vLLM runtimes.",
    )


class DeployedServiceResponse(OpenAIEndpointFields):
    """DeployedServiceResponse describes one DB-registered service and its optional live status."""

    model_config = ConfigDict(extra="allow")

    name: str
    namespace: str
    ready: Optional[bool] = None
    url: str = ""
    domain: str = ""
    state: Optional[str] = None
    live_state: Optional[str] = Field(
        default=None,
        description="Observed rollout presence: absent, present_ready, present_not_ready, or unknown",
    )
    runtime: Optional[str] = None
    image: Optional[str] = None
    model_uri: Optional[str] = None
    node: Optional[str] = None
    age: Optional[str] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    model_id: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    model_type: Optional[str] = None
    model_framework: Optional[str] = None
    model_task_type: Optional[str] = None
    deploy_request: Optional[DeployRequestSnapshot] = Field(
        default=None,
        description=(
            "Deployment-time parameters persisted on the version row, so the "
            "detail view survives task cancellation, supersession and pruning. "
            "Absent for deployments made before snapshots existed."
        ),
    )
    live_command: list[str] = Field(
        default_factory=list,
        description=(
            "The live predictor container's command vector, i.e. what is "
            "actually running rather than what was requested. Credentials are "
            "passed as environment variables and never appear inline. Empty "
            "when the InferenceService cannot be read."
        ),
    )


class DeployedServiceListResponse(BaseModel):
    """DeployedServiceListResponse contains every visible lifecycle row for the tenant."""

    services: list[DeployedServiceResponse] = Field(default_factory=list)


class ServingRuntimeResponse(BaseModel):
    """ServingRuntimeResponse describes one configured KServe runtime option."""

    name: str
    model_type: str
    image: str = ""
    disabled: bool = False
    serving_runtime: str = Field(
        default="",
        description="Namespaced KServe ServingRuntime object name for LLM runtimes",
    )


class ServingRuntimeListResponse(BaseModel):
    """ServingRuntimeListResponse contains the configured deployable runtime catalog."""

    items: list[ServingRuntimeResponse] = Field(default_factory=list)


class TrialDecoderSelection(BaseModel):
    """TrialDecoderSelection stores declarative decoder choices without executable code."""

    model_config = ConfigDict(extra="allow")

    mode: str
    decoder_id: Optional[str] = None
    task: Optional[str] = None
    input: Optional[dict[str, Any]] = None
    output: Optional[dict[str, Any]] = None
    labels: Optional[list[str]] = None


class TrialTensor(BaseModel):
    """TrialTensor describes one named model tensor and its static or symbolic shape."""

    model_config = ConfigDict(extra="allow")

    name: str
    shape: list[int | str | None]
    dtype: str


class TrialDecoderDescriptor(BaseModel):
    """TrialDecoderDescriptor describes one decoder and its graph-match state."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    task: str
    matched: bool


class TrialAutoDecoder(BaseModel):
    """TrialAutoDecoder identifies the decoder selected by ML Backend auto-discovery."""

    model_config = ConfigDict(extra="allow")

    id: str
    task: str


class TrialSchemaResponse(BaseModel):
    """TrialSchemaResponse combines ML inspection with NF's per-artifact saved selection."""

    model_config = ConfigDict(extra="allow")

    artifact: str
    inputs: list[TrialTensor]
    outputs: list[TrialTensor]
    decoders: list[TrialDecoderDescriptor]
    auto_decoder: Optional[TrialAutoDecoder]
    mapping_required: bool
    names: dict[str, str]
    saved_decoder: Optional[TrialDecoderSelection]
    input_shape: Optional[list[int]] = None


class ModelTrialResponse(BaseModel):
    """ModelTrialResponse normalizes common fields while retaining task-specific extras."""

    model_config = ConfigDict(extra="allow")

    task: str
    kind: str
    width: int
    height: int
    names: dict[str, str]
    boxes: list[dict[str, Any]] = Field(default_factory=list)
    polygons: list[dict[str, Any]] = Field(default_factory=list)
    mask_overlay: Optional[str] = None
    mask_legend: list[dict[str, Any]] = Field(default_factory=list)
    probs: Optional[dict[str, Any]] = None
    decoder: dict[str, Any]
    heatmap: Optional[str] = None
    time_ms: float


class TrialErrorResponse(BaseModel):
    """TrialErrorResponse keeps readable detail alongside the structured ML error code."""

    detail: str
    error: Optional[str] = None
    code: Optional[str] = None


_TRIAL_ERROR_RESPONSES = {
    400: {"model": TrialErrorResponse, "description": "Invalid trial request or artifact"},
    422: {"model": TrialErrorResponse, "description": "Decoder validation or mapping required"},
    500: {"model": TrialErrorResponse, "description": "ML Backend inference failed"},
}


def _trial_error_response(exc: ModelTrialError) -> JSONResponse:
    """_trial_error_response preserves the service error code alongside readable detail."""
    content: dict[str, str] = {"detail": exc.detail, "error": exc.detail}
    if exc.code:
        content["code"] = exc.code
    return JSONResponse(status_code=exc.status_code, content=content)


@router.put(
    "/model-versions/{version_id}/base-publication",
    response_model=BaseModelPoolEntryResponse,
    responses=_PUBLICATION_RESPONSES,
    summary="Publish a registered version into the training base-model pool",
    operation_id="publishModelVersionToBasePool",
)
async def publish_model_version_base(
    version_id: str,
    req: Optional[BasePublicationRequest] = None,
    tenant: str = Depends(tenant_id),
    user: str = Depends(username),
    svc: Services = Depends(get_svc),
):
    """Create or update the idempotent reference for a stable model-version ID.

    Ordinary authenticated users may publish versions only in the tenant bound
    to their token. The artifact URI is resolved only from the database-backed
    version and its parent model; no artifact bytes are copied.
    """
    status = req.status if req is not None else None
    description = req.description if req is not None else None
    try:
        return await asyncio.to_thread(
            svc.base_model.publish_version,
            tenant, version_id, user, status, description,
        )
    except BasePublicationNotFound as exc:
        raise error(404, str(exc)) from exc
    except BaseModelConflict as exc:
        raise error(409, str(exc)) from exc
    except BaseModelError as exc:
        raise error(400, str(exc)) from exc


@router.delete(
    "/model-versions/{version_id}/base-publication",
    response_model=BaseModelPoolDeleteResponse,
    responses=_PUBLICATION_RESPONSES,
    summary="Unpublish a registered version from the training base-model pool",
    operation_id="unpublishModelVersionFromBasePool",
)
async def unpublish_model_version_base(
    version_id: str,
    tenant: str = Depends(tenant_id),
    svc: Services = Depends(get_svc),
):
    """Remove only the tenant-scoped pool reference, never registry or S3 bytes.

    The source version and parent model must belong to the authenticated
    tenant. Repeating DELETE for an already-unpublished valid version returns 200.
    """
    try:
        await asyncio.to_thread(svc.base_model.unpublish_version, tenant, version_id)
    except BasePublicationNotFound as exc:
        raise error(404, str(exc)) from exc
    return {"deleted": True}


@router.get("/models")
async def list_models(
    request: Request, page: int = 1, page_size: int = 20,
    framework: str = "", task_type: str = "", search: str = "", svc: Services = Depends(get_svc),
):
    """List models with filters/search and pagination."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    items, total = svc.model.list_models(tenant, page, page_size, framework, task_type, search)
    return paginate(items, total, page, page_size)


@router.post("/models")
async def create_model(req: ModelCreate, request: Request, svc: Services = Depends(get_svc)):
    """Create a model."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    user = request.headers.get("X-Username", "anonymous")
    return svc.model.create_model(tenant, req.name, req.description or "", req.framework, req.task_type, user)


@router.get(
    "/models/trainable-versions",
    response_model=TrainableVersionListResponse,
    responses={
        403: {"model": ModelDeleteErrorResponse, "description": "Tenant header mismatch"},
    },
    summary="List registry versions usable as continued-training bases",
    operation_id="listTrainableModelVersions",
)
async def list_trainable_versions(
    task_type: str = "",
    tenant: str = Depends(tenant_id),
    svc: Services = Depends(get_svc),
):
    """List trainable checkpoints only in the authenticated tenant."""
    items = svc.model.list_trainable_versions(tenant, task_type)
    return {"items": items, "total": len(items)}


@router.get(
    "/models/serving-runtimes",
    response_model=ServingRuntimeListResponse,
    summary="List configured inference runtimes",
    operation_id="listModelServingRuntimes",
)
async def list_serving_runtimes(request: Request, svc: Services = Depends(get_svc)):
    """List configured runtime names, artifact model types, and public images."""
    items = await asyncio.to_thread(svc.k8s.list_serving_runtimes)
    return {"items": items}


@router.get(
    "/models/deployments",
    response_model=DeployedServiceListResponse,
    response_model_exclude_none=True,
    summary="List deployed and transitioning model services",
    operation_id="listModelDeployments",
)
async def list_deployments(request: Request, svc: Services = Depends(get_svc)):
    """List DB-registered services enriched with best-effort live KServe status."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    services = await asyncio.to_thread(svc.model.list_deployed, tenant)
    return {"services": services}


@router.post("/models/deployments/{name}/undeploy")
async def undeploy_service(name: str, request: Request, svc: Services = Depends(get_svc)):
    """Undeploy an inference service by name (deletes ISVC + ingress via KFP).

    Async: submits the KFP undeploy run (wait=False, ~1-3s), marks the version
    "terminating" and enqueues a model_undeploy verification task. The worker
    only clears the DB row after confirming the live InferenceService is gone,
    so a failed/skipped deletion can never leave DB and cluster divergent.
    """
    from app.core.util import new_id
    from app.models.orm import AsyncTask

    tenant = request.headers.get("X-Tenant-Id", "default")
    ns = _tenant_namespace(tenant, request.query_params.get("namespace", ""))
    row = next(
        (s for s in svc.model.list_deployed(tenant) if s.get("name") == name), None
    )
    if not row:
        raise not_found()
    if str(row.get("state", "")) == "terminating":
        raise error(409, "undeploy already in progress for this service")
    svc.model.cancel_deploy_task(tenant, row["model_id"], row["model_version"])
    try:
        run_id = await asyncio.to_thread(svc.k8s.delete_inference_service, name, ns, False)
    except Exception as e:
        log.error("undeploy submit failed for %s: %s", name, e)
        raise error(500, f"undeploy failed: {e}")
    task_id = _enqueue_undeploy_verification(
        svc, AsyncTask, new_id, tenant, row["model_id"], row["model_version"],
        name, ns, run_id,
    )
    log.info("undeploy submitted: name=%s ns=%s run=%s task=%s", name, ns, run_id, task_id)
    return {"undeployed": True, "name": name, "run_id": run_id, "task_id": task_id}


def _enqueue_undeploy_verification(
    svc: Services, async_task_cls, new_id_fn,
    tenant: str, model_id: str, version: str, service: str, ns: str, run_id: str,
) -> str:
    """Mark a version terminating and enqueue its live-deletion verification."""
    task_id = new_id_fn("task")
    svc.model.mark_terminating(tenant, model_id, version, task_id)
    task = async_task_cls(
        id=task_id,
        tenant_id=tenant,
        type="model_undeploy",
        status="pending",
        progress=0,
        params={
            "tenant": tenant,
            "model_id": model_id,
            "version": version,
            "service": service,
            "namespace": ns,
            "run_id": run_id,
        },
        created_by="",
    )
    svc.db.add(task)
    svc.db.commit()
    return task_id


@router.get(
    "/models/artifact-formats",
    response_model=ArtifactFormatCatalogResponse,
    summary="List supported model artifact formats and capabilities",
)
async def list_artifact_formats() -> ArtifactFormatCatalogResponse:
    """Return the authoritative upload registry without requiring cluster access."""
    return ArtifactFormatCatalogResponse.model_validate(artifact_format_catalog())


@router.get(
    "/models/import-nfs-roots",
    response_model=ModelNfsRootCatalogResponse,
    summary="List administrator-approved NFS model import roots for this tenant",
    operation_id="listModelImportNfsRoots",
)
async def list_model_import_nfs_roots(
    request: Request, svc: Services = Depends(get_svc),
) -> ModelNfsRootCatalogResponse:
    """Return public root aliases; unavailable roots remain visible for diagnosis."""
    from app.services.model_import import configured_nfs_roots, list_public_nfs_roots

    tenant = request.headers.get("X-Tenant-Id", "default")
    roots = configured_nfs_roots(svc.admin.get_system_config())
    return ModelNfsRootCatalogResponse.model_validate({
        "roots": list_public_nfs_roots(tenant, roots),
    })


@router.get("/models/{model_name}")
async def get_model(model_name: str, request: Request, svc: Services = Depends(get_svc)):
    """Get a model by id or name."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    return m


@router.patch("/models/{model_name}")
async def update_model(model_name: str, req: ModelUpdate, request: Request, svc: Services = Depends(get_svc)):
    """Update a model."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    patch = {k: v for k, v in req.model_dump().items() if v is not None}
    m = svc.model.update_model(tenant, model_name, patch)
    if not m:
        raise not_found()
    return m


@router.delete(
    "/models/{model_name}",
    response_model=ModelDeleteResponse,
    responses=_MODEL_DELETE_RESPONSES,
    summary="Delete a model and all of its registry versions",
    dependencies=[Depends(require_platform_super_admin)],
)
async def delete_model(model_name: str, request: Request, svc: Services = Depends(get_svc)):
    """Archive the Hub model and delete local records while retaining artifact bytes."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    try:
        svc.model.delete_model(tenant, m["id"])
    except (ModelDeleteConflict, ModelPublicationConflict) as exc:
        raise error(409, str(exc)) from exc
    return {"deleted": True}


# -- versions ---------------------------------------------------------------


@router.post(
    "/models/{model_name}/versions",
    response_model=ModelVersionResponse,
    responses={
        400: {"model": ModelUploadErrorResponse, "description": "Invalid or incomplete artifact"},
        404: {"model": ModelUploadErrorResponse, "description": "Model not found"},
    },
    summary="Upload and register a model version artifact",
    operation_id="createModelVersion",
)
async def create_model_version(model_name: str, request: Request, svc: Services = Depends(get_svc)):
    """Validate and stream one file, a file group, or a safe archive into S3.

    Direct checkpoints retain Starlette's spooled streaming behavior. Archives
    are completely extracted and validated before the first S3 write. Blocking
    storage, database, and hub calls run in the worker threadpool so long
    uploads do not stall readiness probes or other requests.
    """
    from fastapi.concurrency import run_in_threadpool

    tenant = request.headers.get("X-Tenant-Id", "default")
    user = request.headers.get("X-Username", "anonymous")
    m = await run_in_threadpool(svc.model.get_model, tenant, model_name)
    if not m:
        raise not_found()
    form = await request.form()
    version = str(form.get("version") or "")
    description = str(form.get("description") or "")
    if not version:
        raise error(400, "version is required")
    metadata: dict[str, Any] = {}
    meta_raw = form.get("metadata")
    if meta_raw:
        try:
            parsed = json.loads(str(meta_raw))
        except (TypeError, ValueError) as exc:
            raise error(400, "metadata must be a valid JSON object") from exc
        if not isinstance(parsed, dict):
            raise error(400, "metadata must be a valid JSON object")
        metadata = parsed
    metadata.setdefault("framework", m["framework"])
    metadata.setdefault("uploaded_by", user)
    uploads = [
        item for item in form.getlist("file")
        if getattr(item, "filename", None) is not None
    ]

    def _persist():
        """Commit only a fully validated artifact set and its canonical metadata."""
        if not uploads:
            # Preserve the legacy metadata-only registration path, but discard
            # reserved fields whose values are proved only by artifact validation.
            for reserved in (
                "artifact_format", "artifact_layout", "artifact_capabilities",
                "bundle_uri", "primary_file",
            ):
                metadata.pop(reserved, None)
            return svc.model.create_version(
                tenant, m["id"], version, description, "", 0, metadata, user,
            )

        with prepare_artifact_upload(
            uploads,
            metadata,
            max_files=int(config.storage.model_upload_max_files),
        ) as prepared:
            bucket = config.storage.bucket or "nereidforge"
            bundle_key = f"models/{m['name']}/{version}"
            bundle_uri = f"s3://{bucket}/{bundle_key}/"
            for artifact in prepared.files:
                filer = f"/buckets/{bucket}/{bundle_key}/{artifact.relative_path}"
                with artifact.open() as stream:
                    svc.s3.upload_fileobj(filer, stream)
            file_path = bundle_uri + prepared.primary_path
            metadata.update({
                "artifact_format": prepared.format_id,
                "artifact_layout": prepared.layout,
                "artifact_capabilities": prepared.capabilities,
                "bundle_uri": bundle_uri,
                "primary_file": prepared.primary_path,
            })
            if prepared.runtime_requirements:
                metadata["runtime_requirements"] = prepared.runtime_requirements
            v = svc.model.create_version(
                tenant, m["id"], version, description, file_path,
                prepared.size_bytes, metadata, user,
            )
            # Hub registration is best-effort: the local version remains the
            # source of truth and capabilities still come from validation.
            try:
                svc.model.register_to_hub(
                    m["name"], file_path, version,
                    str(metadata.get("model_format_version", "1")), metadata,
                )
            except Exception as e:  # noqa: BLE001
                log.warning("hub register failed for %s/%s: %s", m["name"], version, e)
            return v

    try:
        return await run_in_threadpool(_persist)
    except ArtifactUploadError as exc:
        raise error(400, str(exc)) from exc


def _import_request_metadata(
    req: ModelImportPreviewRequest,
) -> dict[str, Any]:
    """Merge explicit primary/format selectors into artifact-validation metadata."""
    metadata = dict(getattr(req, "metadata", None) or {})
    if req.primary_file.strip():
        metadata["primary_file"] = req.primary_file.strip()
    if req.artifact_format.strip():
        metadata["artifact_format"] = req.artifact_format.strip()
    return metadata


def _ambiguous_primary_response(exc: AmbiguousPrimaryArtifactError) -> JSONResponse:
    """Return selectable relative paths while retaining the human-readable error envelope."""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc), "primary_candidates": exc.primary_candidates},
    )


@router.post(
    "/models/{model_name}/version-imports/preview",
    response_model=ModelImportPreviewResponse,
    summary="Preview a HuggingFace, ModelScope, NF S3, or direct NFS model import",
    operation_id="previewModelVersionImport",
    responses={
        400: {"model": ModelImportErrorResponse, "description": "Invalid source, revision, credentials, paths, or artifact manifest; ambiguous primary selection includes candidate paths"},
        404: {"model": ModelUploadErrorResponse, "description": "Model not found"},
        502: {"model": ModelUploadErrorResponse, "description": "Remote repository or provider transport failed"},
    },
)
async def preview_model_version_import(
    model_name: str,
    req: ModelImportPreviewRequest,
    request: Request,
    svc: Services = Depends(get_svc),
):
    """Resolve a revision and validate the complete file manifest without copying bytes."""
    from fastapi.concurrency import run_in_threadpool

    from app.services.model_import import (
        SOURCE_NFS,
        ModelImportError,
        ModelImportUpstreamError,
        configured_nfs_roots,
        import_artifact_layout,
        list_import_snapshot,
    )
    from app.services.model_upload import prepare_artifact_manifest

    tenant = request.headers.get("X-Tenant-Id", "default")
    model = await run_in_threadpool(svc.model.get_model, tenant, model_name)
    if not model:
        raise not_found()
    metadata = _import_request_metadata(req)

    def _inspect():
        """Perform blocking provider/S3/NFS listing in the API threadpool."""
        nfs_roots = (
            configured_nfs_roots(svc.admin.get_system_config())
            if req.source == SOURCE_NFS else None
        )
        # Preview inventories the whole repository even when its total size
        # exceeds storage.model_import_max_bytes: the UI lets the operator
        # choose a subset, and the create call enforces the byte budget on
        # that subset. File-count and artifact validation still apply here.
        snapshot = list_import_snapshot(
            source=req.source,
            repo_id=req.repo_id,
            revision=req.revision,
            source_uri=req.source_uri,
            token=req.token,
            s3=svc.s3,
            tenant=tenant,
            nfs_roots=nfs_roots,
            max_files=int(config.storage.model_upload_max_files),
            enforce_byte_limit=False,
        )
        prepared = prepare_artifact_manifest(
            ((item.path, item.size) for item in snapshot.files),
            metadata,
            layout=import_artifact_layout(req.source),
            max_files=int(config.storage.model_upload_max_files),
        )
        return snapshot, prepared

    try:
        snapshot, prepared = await run_in_threadpool(_inspect)
    except AmbiguousPrimaryArtifactError as exc:
        return _ambiguous_primary_response(exc)
    except (ModelImportError, ArtifactUploadError) as exc:
        raise error(400, str(exc)) from exc
    except ModelImportUpstreamError as exc:
        raise error(502, str(exc)) from exc
    hashes = {item.path: item.sha256 for item in snapshot.files}
    return {
        "source": req.source,
        "repo_id": snapshot.repo_id,
        "requested_revision": snapshot.requested_revision,
        "resolved_revision": snapshot.resolved_revision,
        "files": [
            {
                "path": item.relative_path,
                "size": _json_safe_int64(item.size),
                "sha256": hashes.get(item.relative_path, ""),
            }
            for item in prepared.files
        ],
        "file_count": len(prepared.files),
        "total_bytes": _json_safe_int64(prepared.size_bytes),
        "primary_file": prepared.primary_path,
        "artifact_format": prepared.format_id,
        "capabilities": prepared.capabilities,
    }


@router.post(
    "/models/{model_name}/version-imports",
    response_model=ModelImportTaskResponse,
    status_code=202,
    summary="Import a HuggingFace, ModelScope, NF S3, or direct NFS model version asynchronously",
    operation_id="createModelVersionImport",
    responses={
        400: {"model": ModelImportErrorResponse, "description": "Invalid source, revision, token handoff, paths, or artifact manifest; ambiguous primary selection includes candidate paths"},
        404: {"model": ModelUploadErrorResponse, "description": "Model not found"},
        502: {"model": ModelUploadErrorResponse, "description": "Remote repository or provider transport failed"},
    },
)
async def create_model_version_import(
    model_name: str,
    req: ModelImportCreateRequest,
    request: Request,
    svc: Services = Depends(get_svc),
):
    """Validate the source now, then copy Hub/S3 files or register NFS in place.

    Hub/S3 imports register only after every object and available digest has
    been verified; a failed or replacement import never deletes the previous
    prefix. NFS imports never copy bytes to S3. The optional Hub token is
    encrypted in task params.
    """
    from fastapi.concurrency import run_in_threadpool

    from app.models.orm import AsyncTask
    from app.services.model_import import (
        SOURCE_NFS,
        ModelImportError,
        ModelImportUpstreamError,
        encrypt_source_token,
        configured_nfs_roots,
        import_artifact_layout,
        list_import_snapshot,
        parse_nfs_uri,
    )
    from app.services.model_upload import prepare_artifact_manifest

    tenant = request.headers.get("X-Tenant-Id", "default")
    user = request.headers.get("X-Username", "anonymous")
    model = await run_in_threadpool(svc.model.get_model, tenant, model_name)
    if not model:
        raise not_found()
    version = req.version.strip()
    if not version:
        raise error(400, "version is required")
    metadata = dict(req.metadata or {})
    metadata.update(_import_request_metadata(req))
    metadata.setdefault("framework", model["framework"])
    metadata.setdefault("uploaded_by", user)
    maximum = int(config.storage.model_upload_max_files)

    def _inspect():
        """Resolve and validate the exact import manifest before enqueueing."""
        nfs_roots = (
            configured_nfs_roots(svc.admin.get_system_config())
            if req.source == SOURCE_NFS else None
        )
        # When the operator selected a subset in the preview UI, list the full
        # revision here (to re-resolve and authorize it) and then restrict to
        # the exact chosen paths. The byte budget is enforced on that subset
        # inside list_import_snapshot, so an oversized whole repository is
        # importable as long as the selected files fit the storage budget.
        snapshot = list_import_snapshot(
            source=req.source,
            repo_id=req.repo_id,
            revision=req.revision,
            source_uri=req.source_uri,
            token=req.token,
            s3=svc.s3,
            tenant=tenant,
            nfs_roots=nfs_roots,
            max_files=maximum,
            selected_files=req.selected_files,
        )
        prepared = prepare_artifact_manifest(
            ((item.path, item.size) for item in snapshot.files),
            metadata,
            layout=import_artifact_layout(req.source),
            max_files=maximum,
        )
        nfs_source = (
            parse_nfs_uri(req.source_uri, tenant, nfs_roots)
            if req.source == SOURCE_NFS else None
        )
        return snapshot, prepared, nfs_source

    encrypted_token = ""
    canonical_source_uri = req.source_uri
    try:
        snapshot, prepared, nfs_source = await run_in_threadpool(_inspect)
        if nfs_source is not None:
            canonical_source_uri = nfs_source.uri()
        else:
            encrypted_token = await run_in_threadpool(encrypt_source_token, req.token)
    except AmbiguousPrimaryArtifactError as exc:
        return _ambiguous_primary_response(exc)
    except (ModelImportError, ArtifactUploadError) as exc:
        raise error(400, str(exc)) from exc
    except ModelImportUpstreamError as exc:
        raise error(502, str(exc)) from exc

    task_id = new_id("task")
    if req.source == SOURCE_NFS:
        # The NFS directory itself is authoritative; task ids never own or
        # delete its contents and no S3 prefix is allocated for this import.
        bundle_uri = canonical_source_uri.rstrip("/") + "/"
    else:
        bucket = config.storage.bucket or "nereidforge"
        # The task id makes every retry/replacement a separate S3 bundle.
        # Existing objects are never merged into a new revision's directory.
        bundle_key = f"models/{model['id']}/imports/{task_id}"
        bundle_uri = f"s3://{bucket}/{bundle_key}/"
    for reserved in (
        "artifact_format", "artifact_layout", "artifact_capabilities",
        "bundle_uri", "primary_file", "import_source",
    ):
        metadata.pop(reserved, None)
    task_params = {
        "tenant": tenant,
        "model_id": model["id"],
        "model_name": model["name"],
        "version": version,
        "description": req.description or "",
        "created_by": user,
        "source": req.source,
        "repo_id": snapshot.repo_id,
        "requested_revision": snapshot.requested_revision,
        "resolved_revision": snapshot.resolved_revision,
        "source_uri": canonical_source_uri,
        "source_token_encrypted": encrypted_token,
        "bundle_uri": bundle_uri,
        "primary_file": prepared.primary_path,
        "artifact_format": prepared.format_id,
        "capabilities": prepared.capabilities,
        "layout": prepared.layout,
        "file_count": len(prepared.files),
        "total_bytes": prepared.size_bytes,
        # None means "import the whole revision" for older callers; an explicit
        # list is the normalized, re-validated subset the Worker must restrict to.
        "selected_files": (
            [item.path for item in snapshot.files]
            if req.selected_files is not None else None
        ),
        "metadata": metadata,
    }
    task = AsyncTask(
        id=task_id,
        tenant_id=tenant,
        type="model_import",
        status="pending",
        progress=0,
        params=task_params,
        created_by=user,
    )
    svc.db.add(task)
    svc.db.commit()
    log.info(
        "model import enqueued: task=%s model=%s version=%s source=%s revision=%s",
        task_id, model["name"], version, req.source, snapshot.resolved_revision,
    )
    return {
        "task_id": task_id,
        "status": "pending",
        "model_name": model["name"],
        "version": version,
        "source": req.source,
        "resolved_revision": snapshot.resolved_revision,
        "file_count": len(prepared.files),
        "total_bytes": _json_safe_int64(prepared.size_bytes),
    }


@router.get("/models/{model_name}/versions")
async def list_model_versions(
    model_name: str, request: Request,
    page: int = 1, page_size: int = 20,
    svc: Services = Depends(get_svc),
):
    """List a model's versions (paginated, newest first)."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    items, total = svc.model.list_versions_paged(tenant, m["id"], page, page_size)
    return paginate(items, total, page, page_size)


@router.get(
    "/models/{model_name}/versions/{version}",
    response_model=ModelVersionResponse,
    summary="Get a registered model version",
)
async def get_model_version(model_name: str, version: str, request: Request, svc: Services = Depends(get_svc)):
    """Get a model version."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    v = svc.model.get_version(tenant, m["id"], version)
    if not v:
        raise not_found()
    return v


@router.delete(
    "/models/{model_name}/versions/{version}",
    response_model=ModelDeleteResponse,
    responses=_MODEL_DELETE_RESPONSES,
    summary="Delete one model registry version",
    dependencies=[Depends(require_platform_super_admin)],
)
async def delete_model_version(model_name: str, version: str, request: Request, svc: Services = Depends(get_svc)):
    """Archive the Hub version and delete its local record while retaining artifacts."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    try:
        deleted = svc.model.delete_version(tenant, m["id"], version)
    except (ModelDeleteConflict, ModelPublicationConflict) as exc:
        raise error(409, str(exc)) from exc
    if not deleted:
        raise not_found()
    return {"deleted": True}


@router.get("/models/{model_name}/versions/{version}/files")
async def list_model_version_files(model_name: str, version: str, request: Request, svc: Services = Depends(get_svc)):
    """List every file in a version's S3 prefix or direct NFS directory.

    The versions table only shows the single primary file_path; this endpoint
    exposes companions such as weight shards, tokenizer files, and IR binaries.
    """
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    files = svc.model.list_version_files(tenant, m["id"], version)
    if files is None:
        raise not_found()
    return {"model_name": m["name"], "version": version, "files": files, "total": len(files)}


@router.get("/models/{model_name}/versions/{version}/download")
async def download_model_version(
    model_name: str, version: str, request: Request,
    path: Optional[str] = None,
    svc: Services = Depends(get_svc),
):
    """Stream a model version's artifact bytes from S3 or direct NFS.

    Without ``path`` this returns the registered primary artifact; with
    ``path`` it returns one named sibling from the version bundle (see
    GET .../files). NFS files use FileResponse and support range requests
    without loading multi-gigabyte weights into API-process memory.
    """
    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    v = svc.model.get_version(tenant, m["id"], version)
    if not v or not v.get("file_path"):
        raise not_found()
    metadata = v.get("metadata") or {}
    if (
        str(v.get("file_path") or "").startswith("nfs://")
        or str(metadata.get("bundle_uri") or "").startswith("nfs://")
    ):
        resolved = svc.model.resolve_nfs_download(tenant, m["id"], v, path or "")
        if resolved is None:
            raise not_found()
        local_path, _source_uri = resolved
        return FileResponse(
            local_path,
            media_type="application/octet-stream",
            filename=local_path.name,
        )

    import io

    buf = io.BytesIO()
    if path:
        uri = svc.model.stream_version_file(tenant, m["id"], version, path, buf)
        if uri is None:
            raise not_found()
        fname = uri.rstrip("/").rsplit("/", 1)[-1]
    else:
        svc.model.stream_artifact(tenant, m["id"], version, buf)
        # Preserve the artifact's real extension (onnx/pt/gguf/...) instead of .bin
        file_path = v.get("file_path") or ""
        fname = (file_path.rstrip("/").rsplit("/", 1)[-1] or f"{m['name']}-{version}")
        # IR weights companions are fetched individually via ?path=.bin; the
        # primary IR download is the .xml graph (the files API also lists bin).
        if not fname.lower().endswith((
            ".onnx", ".pt", ".gguf", ".tflite", ".ir", ".plan",
            ".xml", ".bin", ".engine", ".trt",
        )):
            fname = f"{fname}.bin"
    return StreamingResponse(iter([buf.getvalue()]), media_type="application/octet-stream",
                             headers={"Content-Disposition": f"attachment; filename={fname}"})


@router.get(
    "/models/{model_name}/versions/{version}/packages",
    response_model=EdgePackageListResponse,
    summary="List ready edge model packages",
)
async def list_model_packages(
    model_name: str, version: str, request: Request,
    svc: Services = Depends(get_svc),
):
    """List the version's precision packages available for OH passthrough.

    Returns one entry per ready ``nereid-model`` package (FP32/FP16/INT8) with
    its revision, package digest, quality gate, and device-verification summary.
    This read-only endpoint feeds NH/NL discovery and operator inspection; it
    never triggers a build or invents a numerical-verification result.
    """
    from app.services.model_packages import ModelPackageService

    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    v = svc.model.get_version(tenant, m["id"], version)
    if not v:
        raise not_found()
    records = ModelPackageService.available_packages(v.get("metadata") or {})
    return {
        "model_id": m["id"],
        "version": version,
        "packages": [
            {
                "precision": str(r.get("precision") or "").upper(),
                "status": r.get("status"),
                "revision": r.get("revision"),
                "package_uri": r.get("package_uri"),
                "package_sha256": r.get("package_sha256"),
                "package_bytes": r.get("package_bytes"),
                "detection_count": r.get("detection_count"),
                "devices": r.get("devices") or [],
                "quality_gate_passed": r.get("quality_gate_passed"),
                "map50_baseline": r.get("map50_baseline"),
                "map50_candidate": r.get("map50_candidate"),
            }
            for r in records
        ],
    }


@router.get(
    "/models/{model_name}/versions/{version}/package",
    summary="Download a ready edge model package",
)
async def download_model_package(
    model_name: str, version: str, request: Request, precision: str = "fp16",
    svc: Services = Depends(get_svc),
):
    """Download a ready precision package (``.tar.gz``) as byte passthrough.

    NH/NL streams these bytes unchanged; ``precision`` is ``fp32``, ``fp16``
    (default), or ``int8``. Device selection never appears here. Direct ONNX
    FP32 packages and verified IR precision packages share this byte contract.
    """
    import io

    from app.services.model_packages import PRECISIONS, ModelPackageService

    tenant = request.headers.get("X-Tenant-Id", "default")
    precision = precision.strip().lower()
    if precision not in PRECISIONS:
        raise error(400, f"precision must be one of: {', '.join(sorted(PRECISIONS))}")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    v = svc.model.get_version(tenant, m["id"], version)
    if not v:
        raise not_found()
    records = ModelPackageService.list_package_records(v.get("metadata") or {})
    rec = next((r for r in records if r.get("precision") == precision), None)
    if not rec:
        raise error(404, f"no {precision} package has been built for this version")
    if rec.get("status") != "ready":
        raise error(409, f"{precision} package is {rec.get('status', 'unknown')}")
    uri = str(rec.get("package_uri") or "")
    if not uri.startswith("s3://"):
        raise error(404, "package URI is missing")
    try:
        data = svc.s3.read_object(svc.s3.s3_uri_to_filer_path(uri))
    except Exception as e:  # noqa: BLE001
        raise error(404, f"package object is missing in object storage: {e}")
    fname = uri.rstrip("/").rsplit("/", 1)[-1] or f"{m['name']}-{version}-{precision}.tar.gz"
    return StreamingResponse(
        io.BytesIO(data),
        media_type="application/gzip",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@router.get(
    "/models/{model_name}/versions/{version}/try/schema",
    response_model=TrialSchemaResponse,
    response_model_exclude_unset=True,
    summary="Inspect a model trial artifact and its decoder options",
    responses=_TRIAL_ERROR_RESPONSES,
)
async def inspect_model_trial_schema(
    model_name: str,
    version: str,
    request: Request,
    path: Optional[str] = None,
    svc: Services = Depends(get_svc),
) -> dict[str, Any] | JSONResponse:
    """inspect_model_trial_schema inspects the artifact resolved by the trial endpoint."""
    from fastapi.concurrency import run_in_threadpool

    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    try:
        return await run_in_threadpool(
            svc.model.inspect_trial, tenant, m["id"], version, artifact_path=path
        )
    except ModelTrialError as exc:
        return _trial_error_response(exc)
    except ValueError as exc:
        raise error(400, str(exc)) from exc


@router.post(
    "/models/{model_name}/versions/{version}/try",
    response_model=ModelTrialResponse,
    response_model_exclude_unset=True,
    summary="Run an image trial with an optional decoder selection",
    responses=_TRIAL_ERROR_RESPONSES,
)
async def try_model_version(
    model_name: str,
    version: str,
    request: Request,
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.7),
    cam: bool = Form(False),
    class_index: Optional[int] = Form(None),
    decoder_config: Optional[str] = Form(None),
    top_k: int = Form(5, ge=1, le=100),
    path: Optional[str] = None,
    svc: Services = Depends(get_svc),
) -> dict[str, Any] | JSONResponse:
    """try_model_version runs one uploaded image without creating a deployment.

    The optional ``path`` query selects one specific file from the version's
    artifact prefix. ``decoder_config`` is a JSON object; when omitted, the
    service reuses the artifact's saved selection or requests automatic decoding.
    """
    import base64
    from fastapi.concurrency import run_in_threadpool

    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    raw = await image.read()
    if not raw:
        raise error(400, "empty image")

    parsed_decoder: Optional[dict[str, Any]] = None
    if decoder_config is not None:
        try:
            candidate = json.loads(decoder_config)
        except (json.JSONDecodeError, TypeError) as exc:
            raise error(400, "decoder_config must be a JSON object") from exc
        if not isinstance(candidate, dict):
            raise error(400, "decoder_config must be a JSON object")
        parsed_decoder = candidate

    try:
        result = await run_in_threadpool(
            svc.model.try_predict,
            tenant, m["id"], version,
            base64.b64encode(raw).decode("ascii"),
            conf=conf, iou=iou, cam=cam, class_index=class_index,
            artifact_path=path, decoder_config=parsed_decoder, top_k=top_k,
        )
    except ModelTrialError as exc:
        return _trial_error_response(exc)
    except ValueError as exc:
        # User-fixable trial errors (no weights, non-.pt Grad-CAM, unknown
        # artifact path) surface as 400 with the real message, not a 500.
        raise error(400, str(exc)) from exc
    return result


# Bound on the GGUF header probe: header + metadata + tensor-name table fits
# well within this prefix for realistic models; weights are never read. A model
# whose tensor table exceeds the cap reports complete=false and the UI falls
# back to the manual "model has an MTP head" checkbox.
_GGUF_PROBE_MAX_BYTES = 8 * 1024 * 1024


@router.get(
    "/models/{model_name}/versions/{version}/gguf-spec-hint",
    summary="Best-effort GGUF probe for the model's own MTP/nextn heads",
    operation_id="ggufSpecHint",
    responses={
        404: {"model": ModelUploadErrorResponse, "description": "Model or version not found"},
    },
)
async def gguf_spec_hint(
    model_name: str, version: str, request: Request,
    svc: Services = Depends(get_svc),
    tenant_scope: str = Depends(tenant_id),
) -> dict[str, Any]:
    """Probe a GGUF artifact's tensor names for MTP/nextn multi-token heads.

    The deploy dialog calls this when opening for a GGUF version so the
    speculative-decoding presets can auto-select ``draft-mtp`` (which reuses the
    target's own heads, no companion drafter) when they are present. Only the
    GGUF header/metadata/tensor-info prefix is read over S3 (weights are not
    downloaded), and any probe failure degrades to ``available=false`` rather
    than failing the request, so the UI always has a manual fallback.
    """
    from fastapi.concurrency import run_in_threadpool

    from app.services.gguf_meta import has_mtp_heads, probe_gguf

    tenant = tenant_scope
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    v = svc.model.get_version(tenant, m["id"], version)
    if not v:
        raise not_found()
    md = v.get("metadata") or {}
    if str(md.get("artifact_format", "") or "").lower() != FORMAT_GGUF:
        return {"available": False, "reason": "not a GGUF artifact"}
    primary_file = str(md.get("primary_file", "") or "")
    if not primary_file:
        return {"available": False, "reason": "no primary GGUF recorded"}
    model_uri = str(md.get("bundle_uri", "") or v.get("file_path", "") or "")
    if not model_uri:
        return {"available": False, "reason": "no artifact URI recorded"}
    object_uri = model_uri.rstrip("/") + "/" + primary_file
    try:
        filer = svc.s3.s3_uri_to_filer_path(object_uri)
        if not filer:
            return {"available": False, "reason": "artifact URI is not an s3:// bundle"}
        data = await run_in_threadpool(
            svc.s3.read_range,
            filer,
            0,
            _GGUF_PROBE_MAX_BYTES - 1,
        )
    except Exception:
        # Storage unavailability is not a deploy error: report "no hint" and
        # let the UI fall back to the manual MTP checkbox.
        return {"available": False, "reason": "artifact probe unavailable"}
    probe = probe_gguf(data)
    return {
        "available": True,
        "has_mtp": has_mtp_heads(probe),
        "tensor_count": probe.tensor_count,
        "tensor_names_parsed": len(probe.tensor_names),
        "mtp_tensor_names": probe.mtp_tensor_names[:32],
        "complete": probe.complete,
        "error": probe.error,
    }


def _primary_artifact_acceptance(definition: Optional[dict]) -> str:
    """_primary_artifact_acceptance renders one format's primary-artifact contract.

    A rejected choice must say what *is* accepted instead of merely that it was
    wrong. ``primary_names`` are exact bundle-relative paths, ``primary_extensions``
    are suffixes, and a format with neither has no single-file primary contract.
    """
    if definition is None:
        return "no recognized model artifact"
    accepted = [
        f"*{extension}"
        for extension in definition.get("primary_extensions", ())
    ] + list(definition.get("primary_names", ()))
    return ", ".join(accepted) if accepted else "a model directory"


def _resolve_deploy_primary_file(
    requested: Optional[str],
    recorded: str,
    declared_format: str,
    svc: Services,
    tenant: str,
    model_id: str,
    version: str,
) -> str:
    """_resolve_deploy_primary_file picks the primary artifact one deployment serves.

    A version can hold several primary artifacts — one model directory commonly
    carries every GGUF quantization — while the version row records only the one
    chosen at import, so switching quantization used to mean re-importing the
    whole model. An explicit request therefore overrides that record, bounded so
    it stays an operator's choice rather than a path injection: the candidate must
    already appear in the version's own live listing, and it must still be a
    primary for the version's artifact format, so a tokenizer's ``config.json``
    or a stray ``.txt`` can never become the served model.

    Args:
        requested: the request's ``primary_file``; None or empty keeps ``recorded``.
        recorded: the primary the version row already records (may be empty).
        declared_format: the version's ``artifact_format``. Empty means a legacy
            row without format metadata, where any recognized primary is accepted
            instead of a specific one.
        svc: resolved services; only ``svc.model`` is touched.
        tenant: tenant id owning the model.
        model_id: stable PostgreSQL model id.
        version: version label being deployed.

    Returns:
        The bundle-relative path serving loads, or ``""`` when the version records
        no primary at all — the worker then resolves the bundle root or the URI's
        own file name, exactly as before.

    Raises:
        HTTPException: 404 when the version disappeared mid-request; 400 when the
            requested path is unsafe, absent from the version's listing, or not a
            primary for ``declared_format``.
    """
    if requested is None or not str(requested).strip():
        # No choice was made, so the version row remains the single source and
        # this request behaves exactly as it did before the field existed.
        return recorded

    try:
        wanted = normalize_artifact_relative_path(requested)
    except ValueError:
        raise error(
            400,
            "primary_file must be a relative artifact path inside the version "
            "(no absolute path, parent traversal, or backslashes)",
        ) from None

    listed = svc.model.list_version_files(tenant, model_id, version)
    if listed is None:
        # get_version succeeded above, so a missing listing means the version was
        # deleted concurrently; report it as gone rather than as a bad path.
        raise not_found()
    if wanted not in {str(item.get("name", "")) for item in listed}:
        raise error(
            400,
            f"primary_file '{wanted}' is not part of version '{version}'",
        )

    definition = artifact_format_for_primary(wanted)
    expected = artifact_format_definition(declared_format)
    if expected is None:
        # Legacy rows carry no format metadata, so the only defensible rule left
        # is "recognized as a model artifact at all".
        if definition is None:
            raise error(
                400,
                f"primary_file '{wanted}' is not a primary artifact of version "
                f"'{version}'; no artifact format recognizes it as a model",
            )
    elif definition is None or definition["id"] != expected["id"]:
        raise error(
            400,
            f"primary_file '{wanted}' is not a primary artifact of version "
            f"'{version}'; {expected['label']} accepts "
            f"{_primary_artifact_acceptance(expected)}",
        )
    return wanted


@router.post(
    "/models/{model_name}/versions/{version}/deploy",
    response_model=DeployResponse,
    summary="Deploy a model version with explicit compute and runtime settings",
    operation_id="deployModelVersion",
    responses={
        400: {"model": ModelUploadErrorResponse, "description": "Version has no deployable artifact, the NFS root has no serving PVC mapping, or artifact/runtime/resources are invalid"},
        403: {"model": ModelUploadErrorResponse, "description": "Tenant header conflicts with verified tenant claims"},
        404: {"model": ModelUploadErrorResponse, "description": "Model not found"},
        409: {"model": ModelUploadErrorResponse, "description": "A lifecycle transition is in progress, a managed RPC Worker is busy, or its previous predictor still exists"},
        503: {"model": ModelUploadErrorResponse, "description": "Kubernetes could not confirm previous predictor absence before managed RPC reservation"},
    },
)
async def deploy_model_version(
    model_name: str, version: str, req: DeployRequest, request: Request,
    svc: Services = Depends(get_svc),
    tenant_scope: str = Depends(tenant_id),
):
    """Deploy a model version to KServe (async: enqueues a model_deploy task).

    The response returns immediately (milliseconds) with the predicted
    endpoint. The worker performs the long ONNX conversion (5-10 minutes for
    big artifacts) and the KServe rollout; the UI follows progress through
    GET .../serving. IngressRoute + InferenceService are created together by
    the deploy pipeline once conversion finishes. Managed RPC endpoints are
    reserved before commit and rejected while busy or while an old predictor
    may still consume them; their scale-down is reconciled after the consumer
    is confirmed absent.

    A version may list several primary artifacts, and ``primary_file`` selects
    which one is served. Omitting it keeps the primary the version recorded at
    import; a supplied value must be one of the files that version already lists
    and must be a primary for its artifact format, so it can only narrow the
    choice within the version rather than redirect serving anywhere.
    """
    import logging
    from app.clients.k8s import (
        DIRECT_NFS_KSERVE_UNSUPPORTED,
        sanitize_k8s_label,
        serving_isvc_name,
        validate_resource_quantity,
        validate_serving_domain,
    )
    from app.core.util import new_id
    from app.models.orm import AsyncTask

    log = logging.getLogger("app.deploy")

    tenant = tenant_scope
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    log.info("deploy enqueue: model=%s version=%s runtime=%s", m["name"], version, req.runtime_type)
    v = svc.model.get_version(tenant, m["id"], version)
    if not v:
        # The model may exist only in the hub without a PG artifact record;
        # deployment needs a physical artifact (S3 file), so surface a clear error.
        raise error(400, "model version has no deployable artifact in NereidForge storage")
    md = v.get("metadata") or {}
    deploy_status = str(md.get("deploy_status") or "")
    if (v.get("status") or "") == "deploying" or deploy_status == "deploying":
        raise error(409, "a deployment is already in progress for this model version")
    if deploy_status == "terminating":
        # mark_terminating deliberately keeps the row status "deployed" so the
        # Deployments page remains visible; checking only status would therefore
        # allow a new rollout to race deletion and its verification task.
        raise error(409, "an undeployment is already in progress for this model version")
    if not artifact_capability_permitted(md, "deploy"):
        artifact_kind = str(md.get("artifact_format") or "this artifact")
        raise error(
            400,
            f"{artifact_kind} is registration/download only in this release; "
            "no compatible deployment workflow is available",
        )

    declared_format = str(md.get("artifact_format", "") or "")
    # Resolve the served primary before anything else reads it: runtime binding,
    # the queued task params, the persisted deploy snapshot, and (for NFS) the
    # worker's file resolution all key off this one value.
    primary_file = _resolve_deploy_primary_file(
        req.primary_file,
        str(md.get("primary_file", "") or ""),
        declared_format,
        svc,
        tenant,
        m["id"],
        version,
    )
    nfs_bundle_uri = str(md.get("bundle_uri", "") or "")
    if nfs_bundle_uri.startswith("nfs://"):
        # Direct NFS versions always deploy from their registered model root;
        # primary_file selects the GGUF/ONNX/IR entry inside that read-only mount.
        model_uri = nfs_bundle_uri
    elif declared_format in (FORMAT_HUGGINGFACE, FORMAT_GGUF):
        # LLM versions are versioned bundles. Never let a request redirect a
        # deployment to a different prefix or turn config.json into a single
        # file download. GGUF still records its selected primary object because
        # a repository may contain several quantizations.
        model_uri = str(md.get("bundle_uri", "") or v.get("file_path", ""))
    else:
        # Use model_uri from request if provided, otherwise fall back to version metadata.
        model_uri = req.model_uri or str(
            md.get("onnx_uri", "") or md.get("weights_uri", "") or v.get("file_path", "")
        )
    if not model_uri:
        log.error("deploy failed: no artifact found for model=%s version=%s metadata=%s", m["name"], version, md)
        raise error(400, "model has no deployable artifact (onnx/pt/HuggingFace/GGUF)")
    log.info("deploy: model_uri=%s", model_uri)

    explicit_runtime = (req.runtime_type or req.runtime or "").strip()
    runtime_type = explicit_runtime or "kserve-tritonserver"

    # Vendor-native artifacts are bound to their matching serving runtime:
    # OpenVINO IR (.xml/.bin) only works on OVMS. When the caller leaves the
    # choice to the backend we auto-select; an explicitly different runtime is
    # a user error worth surfacing (silent rewrite would hide a UI mismatch).
    artifact_fmt = (
        declared_format
        if declared_format in (FORMAT_HUGGINGFACE, FORMAT_GGUF)
        else serving_format(primary_file if nfs_bundle_uri.startswith("nfs://") else model_uri)
    )
    if artifact_fmt == FORMAT_HUGGINGFACE:
        if explicit_runtime and not is_vllm_runtime(explicit_runtime):
            raise error(400, "a HuggingFace model directory requires the vLLM runtime")
        runtime_type = explicit_runtime or RUNTIME_VLLM
        if "vllm" not in runtime_type.lower():
            # The old HuggingFace label selected TGI, but NF's bundle contract
            # and OpenAI-compatible launch command are implemented by vLLM.
            runtime_type = RUNTIME_VLLM
    elif artifact_fmt == FORMAT_GGUF:
        if explicit_runtime and not is_llama_cpp_runtime(explicit_runtime):
            raise error(400, "GGUF artifacts require the llama.cpp RPC runtime")
        runtime_type = explicit_runtime or RUNTIME_LLAMA_CPP_RPC
    elif is_llama_cpp_runtime(runtime_type):
        raise error(400, "llama.cpp RPC supports only GGUF model artifacts")
    elif is_vllm_runtime(runtime_type):
        raise error(400, "vLLM requires a validated HuggingFace model directory")
    elif artifact_fmt == FORMAT_OPENVINO_IR:
        if explicit_runtime and "openvino" not in explicit_runtime.lower():
            raise error(
                400,
                "this version is an OpenVINO IR artifact (.xml/.bin, produced by "
                "an Intel/OpenVINO optimization job); deploy it with the OpenVINO "
                "runtime instead",
            )
        runtime_type = "kserve-openvino"
    elif artifact_fmt == FORMAT_TENSORRT_PLAN:
        # TensorRT engines will be served by Triton's tensorrt_plan backend;
        # the Triton IR layout for plans lands with the NVIDIA optimization work.
        raise error(
            400,
            "TensorRT engine (.plan) serving is not available in this release; "
            "deploy the ONNX version or run an NVIDIA optimization after the "
            "TensorRT serving path ships",
        )

    warnings: list[str] = []
    rpc_servers: list[str] = []
    llama_cpp_options: dict[str, Any] = {}
    vllm_options: dict[str, Any] = {}
    node = ""
    nodes: list[str] = []
    requested_domain = (req.domain or "").strip()
    nfs_uri = ""
    syscfg = svc.admin.get_system_config()
    try:
        node = normalize_node_name(req.node)
        seen_nodes: set[str] = set()
        for raw_node in req.nodes or []:
            candidate = normalize_node_name(raw_node, field_name="nodes")
            if not candidate:
                raise ValueError("nodes entries must be non-empty Kubernetes node names")
            if candidate not in seen_nodes:
                seen_nodes.add(candidate)
                nodes.append(candidate)
        nodes.sort()
        if node and nodes:
            raise ValueError("node and nodes are mutually exclusive")
        if req.colocate_predictor and (node or nodes):
            raise ValueError(
                "colocate_predictor cannot be combined with node or nodes"
            )
        rpc_worker_nodes: list[str] = []
        seen_worker_nodes: set[str] = set()
        for raw_node in req.rpc_worker_nodes or []:
            candidate = normalize_node_name(raw_node, field_name="rpc_worker_nodes")
            if not candidate:
                raise ValueError(
                    "rpc_worker_nodes entries must be non-empty Kubernetes node names"
                )
            if candidate not in seen_worker_nodes:
                seen_worker_nodes.add(candidate)
                rpc_worker_nodes.append(candidate)
        rpc_worker_nodes.sort()
        if model_uri.startswith("nfs://"):
            from app.services.model_import import configured_nfs_roots, parse_nfs_uri

            nfs_source = parse_nfs_uri(
                model_uri,
                tenant,
                configured_nfs_roots(svc.admin.get_system_config()),
            )
            # Canonicalize quoting and recheck the tenant allowlist. Serving is
            # allowed only through an operator-provisioned PVC; Knative rejects
            # direct NFS predictor volumes and an unconfigured root must fail
            # before a task is queued.
            model_uri = nfs_source.uri()
            nfs_uri = model_uri
            if not config.storage.nfs_pvc_claims.get(nfs_source.root_id):
                raise ValueError(DIRECT_NFS_KSERVE_UNSUPPORTED)
        if req.cpu_request and req.cpu_request.strip():
            validate_resource_quantity(req.cpu_request, "cpu_request")
        if req.memory_request and req.memory_request.strip():
            validate_resource_quantity(req.memory_request, "memory_request")
        if requested_domain:
            requested_domain = validate_serving_domain(requested_domain)
        if req.tensor_parallel_size and req.tensor_parallel_size > req.gpu_count:
            raise ValueError("tensor_parallel_size cannot exceed gpu_count")
        if artifact_fmt != FORMAT_GGUF and req.llama_cpp_options is not None:
            raise ValueError(
                "llama_cpp_options apply only to the llama.cpp RPC runtime"
            )
        if artifact_fmt != FORMAT_HUGGINGFACE and req.vllm_options is not None:
            raise ValueError(
                "vllm_options apply only to the HuggingFace/vLLM runtime"
            )
        if artifact_fmt == FORMAT_HUGGINGFACE:
            from app.services.accelerators import normalize_vendor

            vendor = normalize_vendor(req.gpu or "cpu")
            # vLLM ships independent CUDA/ROCm/XPU images (see vllm_serving_image
            # in app/core/images.py); CPU is not offered because no vLLM CPU image
            # is pinned in this release.
            if vendor not in ("nvidia", "amd", "intel"):
                raise ValueError(
                    "HuggingFace/vLLM serving requires an NVIDIA, AMD, or Intel "
                    "GPU; CPU is not offered for the vLLM runtime"
                )
            if vendor == "intel" and (req.gpu_count or 1) > 1:
                raise ValueError(
                    "stock torch/vLLM XPU has no usable multi-card collective "
                    "communication; Intel XPU serving is single-card only"
                )
            if req.vllm_options is not None:
                vllm_options = normalize_vllm_options(
                    req.vllm_options.model_dump(exclude_none=True)
                )
            warnings.append("vllm_vram_fit_not_verified")
        elif artifact_fmt == FORMAT_GGUF:
            from app.services.accelerators import normalize_vendor

            if normalize_vendor(req.gpu or "cpu") != "cpu":
                raise ValueError(
                    "the llama.cpp RPC main predictor is CPU-only; configure "
                    "accelerator resources on the external RPC Workers"
                )
            if req.gpu_count != 1:
                raise ValueError("the llama.cpp RPC main predictor does not request GPUs")
            if req.tensor_parallel_size is not None:
                raise ValueError("tensor_parallel_size applies only to single-node vLLM")
            raw_llama_options = (
                req.llama_cpp_options.model_dump(exclude_none=True)
                if req.llama_cpp_options is not None else None
            )
            llama_cpp_options = normalize_llama_cpp_options(raw_llama_options)
            rpc_selection = (req.rpc_selection or "manual").strip().lower()
            if rpc_selection not in {"manual", "selected", "auto"}:
                raise ValueError(
                    "rpc_selection must be 'manual', 'selected', or 'auto'"
                )
            if rpc_worker_nodes and rpc_selection != "auto":
                raise ValueError(
                    "rpc_worker_nodes applies only when rpc_selection is auto"
                )
            from app.services.rpc_workers import managed_bindings

            bindings = managed_bindings(syscfg)
            allowed_worker_namespaces = set(config.serving.rpc_worker_namespaces)
            if rpc_selection == "auto":
                if req.rpc_servers:
                    raise ValueError(
                        "rpc_servers must be empty when rpc_selection is auto"
                    )
                from app.services.rpc_workers import (
                    RpcWorkerBusy,
                    RpcWorkerLeaseService,
                )

                enabled = {
                    endpoint: binding
                    for endpoint, binding in bindings.items()
                    if binding["deployment_namespace"] in allowed_worker_namespaces
                    and (
                        not rpc_worker_nodes
                        or binding.get("node") in set(rpc_worker_nodes)
                    )
                }
                if not enabled:
                    if rpc_worker_nodes:
                        raise ValueError(
                            "automatic RPC selection found no enabled NF-managed "
                            "RPC Worker on the requested rpc_worker_nodes"
                        )
                    raise ValueError(
                        "automatic RPC selection requires at least one enabled "
                        "NF-managed RPC Worker with an existing Deployment binding"
                    )
                chosen = RpcWorkerLeaseService(svc.db).choose_free_endpoint(
                    list(enabled), enabled,
                )
                if not chosen:
                    raise RpcWorkerBusy(
                        "",
                        message=(
                            "all enabled NF-managed RPC Workers are already in use; "
                            "no deployment task was enqueued"
                        ),
                    )
                rpc_servers = [chosen]
            elif rpc_selection == "selected":
                # Explicit multi-Worker selection: every endpoint must be an
                # enabled managed directory entry, and node metadata is required
                # so at most one Worker can be chosen per host. Availability is
                # enforced atomically by the exclusive lease reservation below.
                rpc_servers = normalize_rpc_endpoints(req.rpc_servers, required=True)
                unmanaged = [endpoint for endpoint in rpc_servers if endpoint not in bindings]
                if unmanaged:
                    raise ValueError(
                        "rpc_selection=selected requires every endpoint to be an "
                        "enabled NF-managed RPC Worker; unmanaged: "
                        + ", ".join(unmanaged)
                    )
                disabled = sorted({
                    bindings[endpoint]["deployment_namespace"]
                    for endpoint in rpc_servers
                    if bindings[endpoint]["deployment_namespace"]
                    not in allowed_worker_namespaces
                })
                if disabled:
                    raise ValueError(
                        "rpc_selection=selected requires Worker Deployment namespaces "
                        "enabled by serving.rpc_worker_namespaces: "
                        + ", ".join(disabled)
                    )
                missing_node = [
                    endpoint for endpoint in rpc_servers
                    if not bindings[endpoint].get("node")
                ]
                if missing_node:
                    raise ValueError(
                        "rpc_selection=selected requires managed RPC Worker "
                        "directory node metadata for every selected endpoint; "
                        "missing: " + ", ".join(sorted(missing_node))
                    )
                selected_by_node: dict[str, str] = {}
                for endpoint in rpc_servers:
                    endpoint_node = bindings[endpoint]["node"]
                    previous = selected_by_node.get(endpoint_node)
                    if previous is not None:
                        raise ValueError(
                            "rpc_selection=selected allows at most one RPC Worker "
                            f"per node; node {endpoint_node} has both "
                            f"{previous} and {endpoint}"
                        )
                    selected_by_node[endpoint_node] = endpoint
            else:
                rpc_servers = normalize_rpc_endpoints(req.rpc_servers, required=True)
            # No deploy-time backend cross-check: the selected Worker's own
            # directory entry is the single source of truth for its userspace
            # stack, and rpc_worker_client verifies that declaration against the
            # live Deployment before NF scales anything.
            selected_device_groups: dict[str, str] = {}
            for endpoint in rpc_servers:
                binding = bindings.get(endpoint)
                if not binding:
                    continue
                device_group = binding.get("device_group") or endpoint
                previous = selected_device_groups.get(device_group)
                if previous is not None and previous != endpoint:
                    raise ValueError(
                        "one deployment cannot select two RPC Worker Profiles "
                        f"for the same physical device group {device_group!r}: "
                        f"{previous} and {endpoint}"
                    )
                selected_device_groups[device_group] = endpoint
            if req.colocate_predictor:
                # Explicit opt-in policy: place the CPU-only main predictor on the
                # selected managed Worker's node so per-layer RPC stays local.
                # Without this flag, placement remains automatic unless the
                # caller supplied node/nodes.
                selected_nodes: set[str] = set()
                missing_node: list[str] = []
                for endpoint in rpc_servers:
                    binding = bindings.get(endpoint)
                    endpoint_node = (binding or {}).get("node", "")
                    if not endpoint_node:
                        missing_node.append(endpoint)
                    else:
                        selected_nodes.add(endpoint_node)
                if missing_node:
                    raise ValueError(
                        "colocate_predictor requires managed RPC Worker directory "
                        "node metadata for every selected endpoint; missing: "
                        + ", ".join(sorted(missing_node))
                    )
                if len(selected_nodes) != 1:
                    raise ValueError(
                        "colocate_predictor requires all selected RPC Workers on "
                        "one node; found: " + ", ".join(sorted(selected_nodes))
                    )
                node = next(iter(selected_nodes))
        else:
            if req.colocate_predictor:
                raise ValueError(
                    "colocate_predictor applies only to the llama.cpp RPC runtime"
                )
            if req.rpc_worker_nodes:
                raise ValueError(
                    "rpc_worker_nodes applies only to the llama.cpp RPC runtime"
                )
            if req.rpc_servers:
                raise ValueError("rpc_servers apply only to the llama.cpp RPC runtime")
            if (req.rpc_selection or "manual").strip().lower() != "manual":
                raise ValueError("rpc_selection applies only to the llama.cpp RPC runtime")
            if req.tensor_parallel_size is not None or req.max_model_len is not None:
                raise ValueError(
                    "tensor_parallel_size applies only to vLLM and max_model_len "
                    "applies only to vLLM/llama.cpp"
                )
            if req.gpu_count > 1:
                raise ValueError("gpu_count greater than one is supported only for vLLM")
        placement_nodes = [node] if node else list(nodes)
        if artifact_fmt == FORMAT_GGUF:
            from app.clients.gpu_capacity import validate_cpu_node_placement

            for placement_node in placement_nodes:
                await asyncio.to_thread(validate_cpu_node_placement, placement_node)
        elif placement_nodes:
            from app.clients.gpu_capacity import validate_node_placement
            from app.services.accelerators import normalize_vendor

            vendor = normalize_vendor(req.gpu or "cpu") or "cpu"
            for placement_node in placement_nodes:
                await asyncio.to_thread(
                    validate_node_placement, placement_node, vendor, req.gpu_count,
                )
    except ValueError as exc:
        raise error(400, str(exc)) from exc
    except Exception as exc:
        from app.services.rpc_workers import RpcWorkerBusy

        if isinstance(exc, RpcWorkerBusy):
            raise error(409, str(exc)) from exc
        raise

    runtime_image = req.runtime_image or ""
    if not runtime_image:
        rt_lower = runtime_type.lower()
        if artifact_fmt == FORMAT_HUGGINGFACE:
            # HuggingFace is served by vLLM. The official image is vendor-specific
            # (CUDA/ROCm/XPU), so pick the image matching the selected accelerator.
            from app.services.accelerators import normalize_vendor

            img_url = vllm_serving_image(
                normalize_vendor(req.gpu or "cpu") or "cpu",
            )
        elif artifact_fmt == FORMAT_GGUF:
            img_url = config.serving.runtime_images.get("llama_cpp_rpc", "")
        else:
            # Infer the image from the configured serving.runtime_images mapping
            # (customer-tunable; falls back to triton).
            img_url = config.serving.runtime_images.get(
                "triton" if "triton" in rt_lower else
                ("openvino" if "openvino" in rt_lower else
                 ("torch" if ("torch" in rt_lower or "pytorch" in rt_lower) else ""))
            )
        if artifact_fmt == FORMAT_GGUF:
            runtime_image = img_url or nf_image("inference/model-server-llama-cpp")
        else:
            fallback = "vllm" if artifact_fmt == FORMAT_HUGGINGFACE else "triton"
            runtime_image = img_url or serving_image(fallback)

    is_name = serving_isvc_name(m["id"], version)
    ns = config.serving.namespace or "nereidforge"
    if tenant and tenant != "default":
        ns = f"nereidforge-{tenant}"

    # Managed RPC endpoints are exclusively leased and may have only one
    # predictor consumer. Require a confirmed absent previous ISVC and no
    # terminating predictor Pods before queueing a replacement revision.
    managed_rpc: dict[str, dict[str, str]] = {}
    if artifact_fmt == FORMAT_GGUF:
        from app.clients.k8s import serving_reader
        from app.services.rpc_workers import managed_bindings

        all_bindings = managed_bindings(syscfg)
        managed_rpc = {
            endpoint: all_bindings[endpoint]
            for endpoint in rpc_servers if endpoint in all_bindings
        }
        allowed_namespaces = set(config.serving.rpc_worker_namespaces)
        disallowed = sorted({
            binding["deployment_namespace"]
            for binding in managed_rpc.values()
            if binding["deployment_namespace"] not in allowed_namespaces
        })
        if disallowed:
            raise error(
                400,
                "RPC Worker Deployment namespace is not enabled by "
                "serving.rpc_worker_namespaces: " + ", ".join(disallowed),
            )
        if managed_rpc:
            presence = await asyncio.to_thread(
                serving_reader.predictor_consumer_presence, is_name, ns,
            )
            if presence is None:
                raise error(
                    503,
                    "cannot verify that the previous predictor and its Pods are "
                    "gone; managed RPC deployment was not enqueued",
                )
            if presence:
                raise error(
                    409,
                    "an existing InferenceService or predictor Pod still uses "
                    "this service name; undeploy it and wait for removal before "
                    "starting a managed RPC deployment",
                )

    # Build inference domain from platform_domain + serving.domain_suffix when
    # configured. system_config (Admin settings) wins; fall back to the
    # serving.platform_domain from the config file. Without either, no
    # IngressRoute is created and the predictor stays cluster-internal.
    domain = requested_domain
    platform_domain = str(syscfg.get("platform_domain", "") or config.serving.platform_domain or "")
    if not domain and platform_domain:
        model_type = sanitize_k8s_label(m["id"])[:24].rstrip("-") or "model"
        short_ver = sanitize_k8s_label(version)
        if len(short_ver) > 12:
            short_ver = short_ver[-12:].strip("-")
        short_ver = short_ver or "version"
        suffix = config.serving.domain_suffix or "inference"
        domain = f"{model_type}-{short_ver}.{suffix}.{platform_domain}"

    # Conversion details ride along in the task params; the worker runs the
    # (potentially 5-10 minute) ONNX export before submitting the deploy KFP
    # run. The HTTP request never waits for either stage.
    source = str(md.get("source", "") or "auto").strip().lower()
    architecture = str(md.get("architecture", "") or "").strip()
    task_id = new_id("task")
    task_params = {
        "tenant": tenant,
        "model_id": m["id"],
        "model_name": m["name"],
        "version": version,
        "model_uri": model_uri,
        "nfs_uri": nfs_uri,
        "artifact_format": artifact_fmt,
        "runtime_type": runtime_type,
        "runtime_image": runtime_image,
        # Device selection: req.gpu carries the vendor/resource chosen in the
        # deploy dialog ("0" = CPU). req.target is the deploy flavor ("kserve")
        # and must NOT be used as the device (it made every deploy land on CPU).
        "gpu": (req.gpu if req.gpu and req.gpu != "0" else "cpu"),
        "node": node,
        "nodes": nodes,
        "colocate_predictor": bool(req.colocate_predictor),
        "rpc_worker_nodes": rpc_worker_nodes,
        "gpu_count": req.gpu_count,
        "cpu_request": (req.cpu_request or "").strip(),
        "memory_request": (req.memory_request or "").strip(),
        "tensor_parallel_size": req.tensor_parallel_size,
        "max_model_len": req.max_model_len,
        "llama_cpp_options": llama_cpp_options,
        "vllm_options": vllm_options,
        "rpc_servers": rpc_servers,
        "rpc_selection": (
            (req.rpc_selection or "manual").strip().lower()
            if artifact_fmt == FORMAT_GGUF else ""
        ),
        "primary_file": primary_file,
        "is_name": is_name,
        "ns": ns,
        "domain": domain,
        "ingress_class": config.serving.ingress_class or "traefik",
        "source": source,
        "architecture": architecture,
    }

    # Reserve every selected managed Deployment before the version/task
    # transaction commits. A busy endpoint therefore cannot leave a queued
    # deployment behind; mark_deploying's commit persists the pending task and
    # all new lease rows atomically in the same database transaction.
    if managed_rpc:
        from sqlalchemy.exc import IntegrityError

        from app.services.rpc_workers import RpcWorkerBusy, RpcWorkerLeaseService

        try:
            RpcWorkerLeaseService(svc.db).reserve(
                task_id=task_id,
                tenant_id=tenant,
                model_id=m["id"],
                model_version=version,
                isvc_namespace=ns,
                isvc_name=is_name,
                endpoints=rpc_servers,
                bindings=managed_rpc,
            )
        except RpcWorkerBusy as exc:
            svc.db.rollback()
            raise error(409, str(exc)) from exc

    task = AsyncTask(
        id=task_id,
        tenant_id=tenant,
        type="model_deploy",
        status="pending",
        progress=0,
        params=task_params,
        created_by="",
    )
    svc.db.add(task)
    try:
        # Version metadata is readable through the version/list GET endpoints
        # and prefills the deploy dialog, so persist a redacted copy without
        # the opt-in api_key; the queued task params above keep the full
        # mapping for the worker's manifest generation.
        metadata_llama_cpp_options = redact_llama_cpp_options_for_metadata(
            llama_cpp_options,
        )
        # Persist the operator's deployment choices on the version row itself,
        # not only in the queued task: a task can be cancelled, superseded or
        # pruned, but the deployment detail view must still answer "what did I
        # deploy?" for the lifetime of the object. The queued task keeps the
        # full llama.cpp mapping (including the opt-in api_key) for the worker's
        # manifest generation, so the snapshot below must carry the redacted
        # copy and nothing else.
        deploy_snapshot = deploy_request_snapshot(task_params)
        deploy_snapshot["llama_cpp_options"] = metadata_llama_cpp_options
        svc.model.mark_deploying(
            tenant, m["id"], version, is_name, runtime_type, domain, task_id,
            llama_cpp_options=metadata_llama_cpp_options,
            vllm_options=vllm_options,
            deploy_request=deploy_snapshot,
        )
        svc.db.commit()
    except IntegrityError as exc:
        svc.db.rollback()
        if managed_rpc and "rpc_worker_lease" in str(getattr(exc, "orig", exc)).lower():
            raise error(
                409,
                "a selected RPC Worker was reserved by another deployment; "
                "no deployment task was enqueued",
            ) from exc
        raise
    log.info("deploy task enqueued: task=%s service=%s ns=%s", task_id, is_name, ns)
    return {
        "task_id": task_id,
        "state": "deploying",
        "service": is_name,
        "namespace": ns,
        "runtime": runtime_type,
        "image": runtime_image,
        "domain": domain,
        "url": f"http://{domain}" if domain else "",
        "warnings": warnings,
        "message": "deployment started",
    }


@router.post(
    "/models/{model_name}/versions/{version}/undeploy",
    response_model=VersionUndeployResponse,
    summary="Undeploy a model version and verify live InferenceService removal",
    operation_id="undeployModelVersion",
    responses={
        403: {"model": ModelUploadErrorResponse, "description": "Tenant header conflicts with verified tenant claims"},
        404: {"model": ModelUploadErrorResponse, "description": "Model not found"},
        409: {"model": ModelUploadErrorResponse, "description": "An undeployment is already in progress for this model version"},
        500: {"model": ModelUploadErrorResponse, "description": "The KFP undeploy pipeline could not be submitted"},
    },
)
async def undeploy_model_version(
    model_name: str, version: str, request: Request,
    svc: Services = Depends(get_svc),
    tenant_scope: str = Depends(tenant_id),
):
    """Undeploy a model version (submits KFP deletion, verifies removal async)."""
    from app.clients.k8s import serving_isvc_name
    from app.core.util import new_id
    from app.models.orm import AsyncTask

    tenant = tenant_scope
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    is_name = serving_isvc_name(m["id"], version)
    ns = _tenant_namespace(tenant)
    # Block a duplicate submit while the previous undeploy is being verified.
    existing = svc.model.get_version(tenant, m["id"], version) or {}
    if str(((existing.get("metadata") or {}).get("deploy_status")) or "") == "terminating":
        raise error(409, "undeploy already in progress for this model version")
    # Cancel a still-running conversion/deploy task first so a late worker
    # stage cannot recreate the InferenceService we are about to delete.
    svc.model.cancel_deploy_task(tenant, m["id"], version)
    try:
        run_id = await asyncio.to_thread(svc.k8s.delete_inference_service, is_name, ns, False)
    except Exception as e:
        log.error("undeploy submit failed for %s: %s", is_name, e)
        raise error(500, f"undeploy failed: {e}")
    task_id = _enqueue_undeploy_verification(
        svc, AsyncTask, new_id, tenant, m["id"], version, is_name, ns, run_id,
    )
    log.info("undeploy submitted: service=%s ns=%s run=%s task=%s", is_name, ns, run_id, task_id)
    return {"undeployed": True, "service": is_name, "run_id": run_id, "task_id": task_id}


@router.get(
    "/models/{model_name}/versions/{version}/serving",
    response_model=ServingStatusResponse,
    response_model_exclude_none=True,
    summary="Get model version lifecycle, readiness, and OpenAI endpoint discovery",
    operation_id="getModelVersionServingStatus",
)
async def serving_status(model_name: str, version: str, request: Request, svc: Services = Depends(get_svc)):
    """Return lifecycle state, live readiness, and LLM endpoint discovery fields.

    States (version.status + metadata.deploy_status):
      deploying       -> {deployed:false, state:"deploying"} (UI shows spinner)
      deployed        -> {deployed:true, ready:<live KServe readiness>}
      deploy_failed   -> {state:"failed", error, live_state}
      deploy_cancelled-> {state:"cancelled", error, live_state}
      anything else   -> {deployed:false}

    For failed/cancelled attempts ``deployed`` means the object was confirmed
    present during the latest reconciliation; ``live_state`` distinguishes a
    confirmed 404, a ready/not-ready object, and an unknown Kubernetes read.
    Unknown presence must not be interpreted as proof of deletion.
    """
    from app.clients.k8s import serving_isvc_name, serving_reader
    from app.services.models import is_llm_deployment, openai_endpoint_info

    tenant = request.headers.get("X-Tenant-Id", "default")
    m = svc.model.get_model(tenant, model_name)
    if not m:
        raise not_found()
    is_name = serving_isvc_name(m["id"], version)
    v = svc.model.get_version(tenant, m["id"], version)
    status = (v or {}).get("status") or ""
    meta = (v or {}).get("metadata") or {}
    domain = str(meta.get("domain", "") or "").strip()
    url = f"http://{domain}" if domain else ""
    ns = _tenant_namespace(tenant)
    llm = is_llm_deployment(meta, str(meta.get("runtime", "") or ""))
    base = {
        "service": is_name,
        "url": url,
        "domain": domain,
        **openai_endpoint_info(is_name, ns, domain, llm),
    }

    if status == "deploying" or meta.get("deploy_status") == "deploying":
        return {**base, "deployed": False, "state": "deploying"}
    if meta.get("deploy_status") == "terminating":
        return {**base, "deployed": True, "state": "terminating"}
    terminal_state = ""
    if status == "deploy_cancelled" or meta.get("deploy_status") == "cancelled":
        terminal_state = "cancelled"
    elif status == "deploy_failed" or meta.get("deploy_status") == "failed":
        terminal_state = "failed"
    if terminal_state:
        # Report the current read on every refresh. An unavailable API yields
        # live_state=unknown and omits readiness rather than presenting a stale
        # Ready observation as if it were current.
        deployed = meta.get("deployed") is True
        ready = None
        live_error = ""
        if serving_reader.available:
            live = await asyncio.to_thread(serving_reader.observe, is_name, ns)
            observed_state = str(live.get("state", "") or "unknown")
            live_state = observed_state or "unknown"
            if observed_state in {"absent", "present_ready", "present_not_ready"}:
                deployed = live.get("presence") is True
                ready = bool(live.get("ready"))
            else:
                live_error = str(live.get("error", "") or "")
        else:
            live_state = "unknown"
        result = {
            **base,
            "deployed": deployed,
            "state": terminal_state,
            "live_state": live_state,
            "error": str(meta.get("deploy_error", "") or "") or live_error,
        }
        if ready is not None:
            result["ready"] = bool(ready)
        return result
    # undeploy_failed: the service was never actually removed, so it stays
    # "deployed" with the verification error visible for a retry.
    if meta.get("deploy_status") == "undeploy_failed":
        return {
            **base, "deployed": True, "state": "undeploy_failed",
            "error": str(meta.get("deploy_error", "") or ""),
        }
    if status != "deployed":
        return {**base, "deployed": False}

    # Deployed: report live readiness so the UI can show rollout degradation.
    ready = True
    err = ""
    if serving_reader.available:
        live = await asyncio.to_thread(serving_reader.describe, is_name, ns)
        ready = bool(live.get("ready"))
        err = str(live.get("error", "") or "")
    return {**base, "deployed": True, "state": "ready", "ready": ready, "error": err}
