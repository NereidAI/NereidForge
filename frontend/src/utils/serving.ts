// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Pure artifact-to-serving selection, placement, and RPC endpoint rules.
 *
 * The API runtime labels in this module are not Kubernetes ServingRuntime
 * object names. llama.cpp RPC Workers may be administrator-bound existing
 * Deployments (NF leases and scales them) or externally managed endpoints;
 * NF validates host:port coordinates; it never creates Worker Pod templates,
 * but for a bound Worker it may set the bound Deployment's container resource
 * limit to the entry's gpu_count (one by default) when it scales up.
 */

/** ServingMode selects the resource controls required by each artifact family. */
export type ServingMode = 'vllm' | 'llama-rpc' | 'vision';

/** RPC_SERVER_LIMIT is the maximum endpoint count accepted by DeployRequest. */
export const RPC_SERVER_LIMIT = 16;

/** VLLM_RUNTIME_LABEL is the API runtime label for HuggingFace/vLLM artifacts. */
export const VLLM_RUNTIME_LABEL = 'kserve-vllm';

/** LLAMA_RPC_RUNTIME_LABEL is the API label for GGUF llama.cpp RPC serving. */
export const LLAMA_RPC_RUNTIME_LABEL = 'kserve-llama-cpp-rpc';

/** LlamaCppCacheType lists the K/V cache choices exposed by the deploy form. */
export type LlamaCppCacheType = 'f16' | 'q8_0' | 'q4_0';

/** LlamaCppFlashAttn is the upstream tri-state Flash Attention policy. */
export type LlamaCppFlashAttn = 'auto' | 'on' | 'off';

/** LlamaCppSpecType lists every speculative-decoding strategy exposed by NF. */
export type LlamaCppSpecType =
  | 'none'
  | 'draft-simple'
  | 'draft-eagle3'
  | 'draft-mtp'
  | 'draft-dflash'
  | 'draft-dspark'
  | 'draft-dflash2'
  | 'draft-lilicorr'
  | 'ngram-simple'
  | 'ngram-map-k'
  | 'ngram-map-k4v'
  | 'ngram-mod'
  | 'ngram-cache';

/**
 * DRAFT_MODEL_SPEC_TYPES selects the strategies whose drafter is a separate
 * GGUF named by spec_draft_model_file. draft-mtp reuses the target model's own
 * MTP/nextn heads and the ngram modes draft from prompt text, so neither
 * accepts a draft model, draft layers, draft KV quantization, or draft threads.
 * The backend enforces the same applicability rules and rejects violations.
 */
export const DRAFT_MODEL_SPEC_TYPES: readonly LlamaCppSpecType[] = [
  'draft-simple', 'draft-eagle3', 'draft-dflash', 'draft-dspark',
  'draft-dflash2', 'draft-lilicorr',
];

/** DRAFT_N_MAX_SPEC_TYPES accepts spec_draft_n_max: MTP heads and all drafters. */
export const DRAFT_N_MAX_SPEC_TYPES: readonly LlamaCppSpecType[] = [
  'draft-mtp', ...DRAFT_MODEL_SPEC_TYPES,
];

/**
 * DFLASH_FAMILY_SPEC_TYPES share one llama.cpp draft context. Upstream rejects
 * a comma-separated selection containing more than one member of this family.
 */
export const DFLASH_FAMILY_SPEC_TYPES: readonly LlamaCppSpecType[] = [
  'draft-dflash', 'draft-dflash2', 'draft-dspark', 'draft-lilicorr',
];

/** LLAMA_CPP_DRAFT_FILE_MAX_LENGTH mirrors the backend filename cap. */
export const LLAMA_CPP_DRAFT_FILE_MAX_LENGTH = 255;

/** LlamaCppDeployValues contains optional structured llama.cpp launch flags. */
export interface LlamaCppDeployValues {
  parallel?: number;
  threads?: number;
  ubatch_size?: number;
  cache_type_k?: LlamaCppCacheType;
  cache_type_v?: LlamaCppCacheType;
  flash_attn?: LlamaCppFlashAttn;
  /** Selected strategies. The API also accepts a legacy/comma string. */
  spec_type?: LlamaCppSpecType[];
  spec_draft_model_file?: string;
  spec_draft_n_max?: number;
  spec_draft_ngl?: number;
  spec_draft_threads?: number;
  spec_draft_threads_batch?: number;
  spec_draft_cache_type_k?: LlamaCppCacheType;
  spec_draft_cache_type_v?: LlamaCppCacheType;
  spec_ngram_mod_n_min?: number;
  spec_ngram_mod_n_max?: number;
  spec_ngram_mod_n_match?: number;
  spec_ngram_simple_size_n?: number;
  /**
   * Optional access key. When set, llama.cpp requires it on every request.
   * The UI can auto-generate this value; it is never rendered back from
   * deployment status.
   */
  api_key?: string;
}

/** VllmDtype mirrors the backend --dtype whitelist (docs.vllm.ai). */
export type VllmDtype =
  | 'auto' | 'bfloat16' | 'float' | 'float16' | 'float32' | 'half';

/** VllmKvCacheDtype mirrors the backend --kv-cache-dtype whitelist. */
export type VllmKvCacheDtype =
  | 'auto' | 'bfloat16' | 'float16' | 'fp8' | 'fp8_e4m3' | 'fp8_e5m2';

/** VllmQuantization mirrors the backend --quantization whitelist. */
export type VllmQuantization =
  | 'awq' | 'awq_marlin' | 'gptq' | 'gptq_marlin' | 'gptqmodel' | 'marlin'
  | 'bnb' | 'fp8' | 'int8' | 'compressed-tensors';

/**
 * VllmDistributedBackend mirrors the backend --distributed-executor-backend
 * whitelist. 'mp' is the single-node default; 'ray' is the only multi-process
 * backend NF exposes this release (cross-node Ray is out of scope).
 */
export type VllmDistributedBackend = 'mp' | 'ray';

/**
 * VLLM_GPU_VENDORS lists the accelerator vendors the vLLM runtime can serve.
 * Each maps to its own official image (CUDA/ROCm/XPU) via the backend; CPU is
 * deliberately absent because no vLLM CPU image is pinned in this release. The
 * deploy form builds its GPU selector from this list and buildServingDeployOptions
 * falls back to NVIDIA when no supported vendor was chosen.
 */
export const VLLM_GPU_VENDORS: readonly string[] = ['nvidia', 'amd', 'intel'];

/**
 * VllmDeployValues contains the optional structured vLLM engine settings the
 * deploy form exposes for HuggingFace serving. Every field maps to a fixed
 * ``vllm serve`` flag; model path, served name, host, port, and tensor-parallel
 * width stay owned by the backend. Booleans are real booleans so the manifest
 * builder can emit --flag/--no-flag instead of trusting truthiness.
 */
export interface VllmDeployValues {
  gpu_memory_utilization?: number;
  max_num_seqs?: number;
  max_num_batched_tokens?: number;
  enable_prefix_caching?: boolean;
  enforce_eager?: boolean;
  dtype?: VllmDtype;
  swap_space?: number;
  distributed_executor_backend?: VllmDistributedBackend;
  kv_cache_dtype?: VllmKvCacheDtype;
  quantization?: VllmQuantization;
}

/**
 * isValidDraftModelFile checks the drafter GGUF filename shape shared with the
 * backend: a trimmed, non-empty, control-character-free plain filename within
 * the length cap, without '/', '\', or '..', ending in .gguf (case-insensitive).
 * Values are resolved inside the model directory, so any separator would be
 * rejected by the server.
 */
export const isValidDraftModelFile = (value: unknown): boolean => {
  if (typeof value !== 'string') return false;
  const name = value.trim();
  if (!name || name.length > LLAMA_CPP_DRAFT_FILE_MAX_LENGTH) return false;
  if (name.includes('/') || name.includes('\\') || name.includes('..')) return false;
  // Reject C0 controls and DEL explicitly instead of a control-character
  // regex (ESLint no-control-regex); the backend enforces the same rule.
  if (Array.from(name).some(char => {
    const code = char.charCodeAt(0);
    return code < 32 || code === 127;
  })) return false;
  return name.toLowerCase().endsWith('.gguf');
};

/**
 * servingModeForArtifact classifies a version from its validated metadata.
 * Extension fallbacks support older registry rows that predate artifact
 * capability metadata; an explicit format remains authoritative.
 */
export const servingModeForArtifact = (
  artifactFormat?: string,
  primaryPath?: string,
): ServingMode => {
  const format = String(artifactFormat || '').trim().toLowerCase();
  if (format === 'gguf') return 'llama-rpc';
  if (format === 'huggingface') return 'vllm';
  if (format) return 'vision';

  const path = String(primaryPath || '').toLowerCase();
  if (path.endsWith('.gguf')) return 'llama-rpc';
  if (path.endsWith('/config.json') || path === 'config.json') return 'vllm';
  return 'vision';
};

/** runtimeLabelForMode returns the locked API runtime for an LLM mode. */
export const runtimeLabelForMode = (mode: ServingMode): string | undefined => {
  if (mode === 'vllm') return VLLM_RUNTIME_LABEL;
  if (mode === 'llama-rpc') return LLAMA_RPC_RUNTIME_LABEL;
  return undefined;
};

/** rpcServerEntries flattens tag-array or pasted text input without trimming values twice. */
const rpcServerEntries = (value: unknown): string[] => {
  const raw = Array.isArray(value)
    ? value
    : String(value ?? '').split(/[\n,]/);
  return raw.map(item => String(item ?? '').trim()).filter(Boolean);
};

/** normalizeRpcServers removes empty tags and exact duplicates before submission. */
export const normalizeRpcServers = (value: unknown): string[] => (
  Array.from(new Set(rpcServerEntries(value)))
);

/**
 * normalizeNodeNames trims, deduplicates, and sorts Kubernetes node names.
 * The backend remains authoritative for node existence and schedulability;
 * keeping the wire shape canonical prevents accidental duplicate candidates.
 */
export const normalizeNodeNames = (value: unknown): string[] => {
  const raw = Array.isArray(value)
    ? value
    : String(value ?? '').split(/[\n,]/);
  return Array.from(new Set(
    raw.map(item => String(item ?? '').trim()).filter(Boolean),
  )).sort();
};

/** ServingDeployValues contains the resource fields read from either deploy form. */
export interface ServingDeployValues {
  gpu?: string;
  node?: string;
  nodes?: unknown;
  colocate_predictor?: boolean;
  gpu_count?: number;
  cpu_request?: string;
  memory_request?: string;
  tensor_parallel_size?: number;
  max_model_len?: number;
  llama_cpp_options?: LlamaCppDeployValues;
  vllm_options?: VllmDeployValues;
  rpc_servers?: unknown;
  rpc_selection?: unknown;
  rpc_worker_nodes?: unknown;
}

/** ServingDeployOptions is the mode-correct subset of the deploy API request. */
export interface ServingDeployOptions {
  gpu: string;
  gpu_count: number;
  node?: string;
  nodes?: string[];
  colocate_predictor?: boolean;
  cpu_request?: string;
  memory_request?: string;
  tensor_parallel_size?: number;
  max_model_len?: number;
  llama_cpp_options?: LlamaCppDeployValues;
  vllm_options?: VllmDeployValues;
  rpc_servers: string[];
  rpc_selection?: 'auto' | 'manual' | 'selected';
  rpc_worker_nodes?: string[];
}

/**
 * RpcWorkerBackend is the administrator-declared llama.cpp RPC backend profile
 * of one directory endpoint. There is no 'unknown' member: a directory entry
 * must name a concrete userspace stack, and the vendor decides which stacks are
 * even possible (see RPC_BACKEND_BY_VENDOR).
 */
export type RpcWorkerBackend =
  | 'vulkan' | 'cuda' | 'hip' | 'sycl' | 'cpu';

/** RpcWorkerVendor identifies the accelerator vendor declared for an endpoint. */
export type RpcWorkerVendor = 'nvidia' | 'amd' | 'intel' | 'cpu';

/**
 * RpcWorkerBackendState is the best-effort live Deployment verification state
 * returned by GET /system/compute-resources. Drift visibility is advisory in
 * the UI; the authoritative fail-closed check runs immediately before scaling.
 * 'legacy' is gone because the directory can no longer produce it: every entry
 * declares a backend, so verification always runs.
 */
export type RpcWorkerBackendState =
  | 'unmanaged'
  | 'not_checked'
  | 'matched'
  | 'drifted'
  | 'unknown';

/** RPC_WORKER_BACKENDS lists every legal backend token. */
export const RPC_WORKER_BACKENDS: readonly RpcWorkerBackend[] = [
  'vulkan', 'cuda', 'hip', 'sycl', 'cpu',
];

/** RPC_WORKER_VENDORS lists every legal vendor token. */
export const RPC_WORKER_VENDORS: readonly RpcWorkerVendor[] = [
  'nvidia', 'amd', 'intel', 'cpu',
];

/**
 * RPC_BACKEND_BY_VENDOR is the single source of truth for legal vendor/backend
 * pairings, mirroring the backend contract. Vulkan runs on every vendor (Mesa
 * RADV on AMD, ANV on Intel, the generic path on NVIDIA); cuda/hip/sycl are
 * vendor-private stacks; a CPU Worker runs on the CPU backend only.
 */
export const RPC_BACKEND_BY_VENDOR: Record<RpcWorkerVendor, readonly RpcWorkerBackend[]> = {
  amd: ['vulkan', 'hip'],
  nvidia: ['vulkan', 'cuda'],
  intel: ['vulkan', 'sycl'],
  cpu: ['cpu'],
};

/**
 * RPC_BACKEND_LABELS renders a backend token as its product name. Product names
 * are deliberately not translated so an operator reads the same stack name in
 * every language.
 */
export const RPC_BACKEND_LABELS: Record<RpcWorkerBackend, string> = {
  vulkan: 'Vulkan',
  cuda: 'CUDA',
  hip: 'HIP',
  sycl: 'SYCL',
  cpu: 'CPU',
};

/**
 * RPC_VENDOR_LABELS renders a vendor token as its product name, matching
 * RPC_BACKEND_LABELS.
 */
export const RPC_VENDOR_LABELS: Record<RpcWorkerVendor, string> = {
  nvidia: 'NVIDIA',
  amd: 'AMD',
  intel: 'Intel',
  cpu: 'CPU',
};

/**
 * rpcBackendOptionsForVendor returns the backend tokens a vendor may drive,
 * Vulkan first (the cross-vendor default an operator may keep) followed by that
 * vendor's private stack. A vendor that is not set yields an empty list, which
 * the Settings form renders as a select waiting for a vendor choice.
 */
export const rpcBackendOptionsForVendor = (
  vendor: RpcWorkerVendor | '' | undefined,
): RpcWorkerBackend[] => {
  const token = String(vendor ?? '').trim().toLowerCase();
  // An unrecognized vendor yields no options: the form then shows a select
  // waiting for a vendor choice instead of an empty but enabled backend list.
  // hasOwnProperty keeps prototype keys ('toString', 'constructor') out.
  if (!token || !Object.prototype.hasOwnProperty.call(RPC_BACKEND_BY_VENDOR, token)) {
    return [];
  }
  return [...RPC_BACKEND_BY_VENDOR[token as RpcWorkerVendor]];
};

/**
 * normalizeRpcWorkerBackend canonicalizes persisted directory metadata to a
 * legal backend token, or '' when the stored value is missing, blank, or out of
 * vocabulary. '' means "not declared yet" and renders as an empty select rather
 * than inventing a profile the vendor may not be able to run.
 */
export const normalizeRpcWorkerBackend = (
  value: unknown,
): RpcWorkerBackend | '' => {
  if (typeof value !== 'string') return '';
  const token = value.trim().toLowerCase();
  return (RPC_WORKER_BACKENDS as readonly string[]).includes(token)
    ? token as RpcWorkerBackend
    : '';
};

/**
 * normalizeRpcWorkerVendor canonicalizes persisted vendor metadata to a legal
 * vendor token, or '' when the stored value is missing, blank, or out of
 * vocabulary. An empty vendor is the only state in which the backend list
 * cannot be derived, so the form asks for a vendor first.
 */
export const normalizeRpcWorkerVendor = (
  value: unknown,
): RpcWorkerVendor | '' => {
  if (typeof value !== 'string') return '';
  const token = value.trim().toLowerCase();
  return (RPC_WORKER_VENDORS as readonly string[]).includes(token)
    ? token as RpcWorkerVendor
    : '';
};

/** RpcWorkerLike is the directory subset needed by pure selection helpers. */
export interface RpcWorkerLike {
  endpoint: string;
  label?: string;
  node?: string;
  deployment_namespace?: string;
  deployment_name?: string;
  managed?: boolean;
  enabled?: boolean;
  in_use?: boolean;
  available?: boolean;
  /** Administrator-declared accelerator vendor profile (optional metadata). */
  vendor?: RpcWorkerVendor | string;
  /** Administrator-declared RPC backend profile (optional metadata). */
  backend?: RpcWorkerBackend | string;
  /** Stable group linking alternative profiles on the same physical GPU. */
  device_group?: string;
  /** Administrator-declared GPU device count; the bound Worker container is scaled to it on scale-up. */
  gpu_count?: number;
  /** True when any active lease shares this entry's physical device group. */
  device_group_in_use?: boolean;
  /** Endpoint owning a conflicting device-group lease; empty for self/group-free. */
  device_group_leased_by?: string;
  /** Best-effort live Deployment label/image verification state. */
  backend_state?: RpcWorkerBackendState | string;
  /** Effective live backend inferred from the label or image marker. */
  live_backend?: string;
  /** Live template `backend` label value. */
  live_backend_label?: string;
  /** Backend inferred from the live Worker image coordinate. */
  live_backend_image?: string;
  /** True when the live Deployment contradicts the declared profile backend. */
  backend_drift?: boolean;
  /** Human-readable English drift/probe explanation from the backend. */
  drift_message?: string;
}

/**
 * rpcWorkerHasBackendDrift reports the compute API's explicit drift result or
 * the drifted state token, tolerating older responses that omit the boolean.
 */
export const rpcWorkerHasBackendDrift = (worker: RpcWorkerLike): boolean => (
  worker.backend_drift === true || worker.backend_state === 'drifted'
);

/**
 * rpcWorkerDeviceGroup returns the effective exclusivity key, matching the
 * backend fallback from an explicit/normalized group to the endpoint itself.
 */
export const rpcWorkerDeviceGroup = (worker: RpcWorkerLike): string => (
  String(worker.device_group || '').trim() || worker.endpoint
);

/**
 * rpcWorkerSearchHaystack builds the lowercase text an operator types to narrow
 * a Worker option list.
 *
 * It deliberately does not reuse the rendered option label: that label carries
 * transient status wording ("in use", "node taken", backend drift, missing
 * node) which would otherwise become part of the searchable text and vary with
 * live cluster state. Only stable identifying tokens are indexed — endpoint,
 * label, node, Deployment binding, vendor, backend and device group — so a
 * query for a node, a vendor, a backend profile or an address still matches
 * while status suffixes stay out of the way.
 *
 * Tokens are de-duplicated in encounter order because the device group falls
 * back to the endpoint for groupless entries, which would otherwise index the
 * same address twice.
 */
export const rpcWorkerSearchHaystack = (worker: RpcWorkerLike): string => Array.from(
  new Set([
    worker.endpoint,
    worker.label,
    worker.node,
    worker.deployment_namespace,
    worker.deployment_name,
    String(worker.vendor || '').trim(),
    String(worker.backend || '').trim(),
    rpcWorkerDeviceGroup(worker),
  ]
    .map(value => String(value ?? '').trim())
    .filter(Boolean)),
).join(' ').toLowerCase();

/** isManagedRpcWorker reports whether the directory entry has a scale binding. */
export const isManagedRpcWorker = (worker: RpcWorkerLike): boolean => (
  worker.managed ?? Boolean(worker.deployment_name)
);

/** isEnabledManagedRpcWorker reports whether NF may lease and scale this Worker. */
export const isEnabledManagedRpcWorker = (worker: RpcWorkerLike): boolean => (
  isManagedRpcWorker(worker) && worker.enabled !== false
);

/** isSelectableManagedRpcWorker requires node metadata to enforce one per node. */
export const isSelectableManagedRpcWorker = (worker: RpcWorkerLike): boolean => (
  isEnabledManagedRpcWorker(worker) && Boolean(String(worker.node || '').trim())
);

/** isAvailableManagedRpcWorker reports whether a managed Worker is free to lease. */
export const isAvailableManagedRpcWorker = (worker: RpcWorkerLike): boolean => (
  isSelectableManagedRpcWorker(worker)
  && !worker.in_use
  && worker.available !== false
);

/** defaultRpcSelectionForWorkers picks managed multi-select only when usable. */
export const defaultRpcSelectionForWorkers = (
  workers: RpcWorkerLike[] | undefined,
): 'selected' | 'manual' => (
  (workers || []).some(isSelectableManagedRpcWorker) ? 'selected' : 'manual'
);

/** RpcSelectionValidationCode identifies a translated managed-selection error. */
export type RpcSelectionValidationCode =
  | 'required'
  | 'too_many'
  | 'not_managed'
  | 'backend_drift'
  | 'missing_node'
  | 'unavailable'
  | 'device_group_in_use'
  | 'duplicate_device_group'
  | 'duplicate_node';

/** RpcSelectionValidationResult reports the first invalid managed selection. */
export interface RpcSelectionValidationResult {
  code: RpcSelectionValidationCode;
  endpoint?: string;
  node?: string;
  /** Declared backend token of the offending worker. */
  backend?: string;
  /** Effective physical device group involved in a group conflict. */
  deviceGroup?: string;
  /** Endpoint owning the conflicting lease or earlier selection. */
  owner?: string;
  /** Backend-provided live drift explanation, retained in English. */
  driftMessage?: string;
}

/**
 * validateSelectedRpcWorkers validates explicit managed Worker selection.
 * Endpoints must exist in the enabled directory, carry node metadata, agree
 * with best-effort live drift status, be currently available at both endpoint
 * and device-group scope, and resolve to distinct physical groups/nodes so one
 * GPU/host cannot run two selected RPC Workers for the same predictor. The
 * accelerator stack is never validated here: it is an attribute of the chosen
 * Worker, declared once by the administrator in the directory and checked
 * against the live Deployment before NF scales anything.
 */
export const validateSelectedRpcWorkers = (
  value: unknown,
  workers: RpcWorkerLike[] | undefined,
): RpcSelectionValidationResult | null => {
  const entries = normalizeRpcServers(value);
  if (!entries.length) return { code: 'required' };
  if (entries.length > RPC_SERVER_LIMIT) return { code: 'too_many' };
  const byEndpoint = new Map(
    (workers || []).map(worker => [worker.endpoint, worker]),
  );
  const selectedNodes = new Map<string, string>();
  const selectedGroups = new Map<string, string>();
  for (const endpoint of entries) {
    const worker = byEndpoint.get(endpoint);
    if (!worker || !isEnabledManagedRpcWorker(worker)) {
      return { code: 'not_managed', endpoint };
    }
    const actualBackend = normalizeRpcWorkerBackend(worker.backend);
    const node = String(worker.node || '').trim();
    if (!node) return { code: 'missing_node', endpoint };
    const deviceGroup = rpcWorkerDeviceGroup(worker);
    if (rpcWorkerHasBackendDrift(worker)) {
      return {
        code: 'backend_drift',
        endpoint,
        backend: actualBackend,
        deviceGroup,
        driftMessage: String(worker.drift_message || '').trim(),
      };
    }
    const groupOwner = String(worker.device_group_leased_by || '').trim();
    if (worker.device_group_in_use === true && groupOwner && groupOwner !== endpoint) {
      return {
        code: 'device_group_in_use',
        endpoint,
        deviceGroup,
        owner: groupOwner,
      };
    }
    if (!isAvailableManagedRpcWorker(worker)) {
      return { code: 'unavailable', endpoint };
    }
    const previousGroup = selectedGroups.get(deviceGroup);
    if (previousGroup) {
      return {
        code: 'duplicate_device_group',
        endpoint,
        deviceGroup,
        owner: previousGroup,
      };
    }
    selectedGroups.set(deviceGroup, endpoint);
    const previous = selectedNodes.get(node);
    if (previous) {
      return { code: 'duplicate_node', endpoint, node };
    }
    selectedNodes.set(node, endpoint);
  }
  return null;
};

/** EndpointLinkKind identifies which localized label an endpoint row receives. */
export type EndpointLinkKind = 'external' | 'cluster' | 'service';

/** EndpointLink is one non-empty URL eligible for table display and copying. */
export interface EndpointLink {
  kind: EndpointLinkKind;
  url: string;
}

/**
 * buildEndpointLinks returns both OpenAI URLs when the backend supplies them.
 * The generic KServe URL is only a fallback for non-LLM services or older
 * backends; it must not hide a newly available cluster URL behind an external
 * ingress URL.
 */
export const buildEndpointLinks = (
  openaiBaseUrl?: string | null,
  openaiClusterUrl?: string | null,
  serviceUrl?: string | null,
): EndpointLink[] => {
  const openai: EndpointLink[] = [];
  if (openaiBaseUrl?.trim()) {
    openai.push({ kind: 'external', url: openaiBaseUrl.trim() });
  }
  if (openaiClusterUrl?.trim() && openaiClusterUrl.trim() !== openaiBaseUrl?.trim()) {
    openai.push({ kind: 'cluster', url: openaiClusterUrl.trim() });
  }
  if (openai.length) return openai;
  return serviceUrl?.trim() ? [{ kind: 'service', url: serviceUrl.trim() }] : [];
};

/** LLAMA_CPP_CACHE_TYPES is the K/V cache whitelist shared by form validation. */
export const LLAMA_CPP_CACHE_TYPES: readonly LlamaCppCacheType[] = ['f16', 'q8_0', 'q4_0'];

/** LLAMA_CPP_FLASH_ATTN_MODES is the Flash Attention whitelist. */
export const LLAMA_CPP_FLASH_ATTN_MODES: readonly LlamaCppFlashAttn[] = ['auto', 'on', 'off'];

/** LLAMA_CPP_SPEC_TYPES is the speculative-decoding whitelist. */
export const LLAMA_CPP_SPEC_TYPES: readonly LlamaCppSpecType[] = [
  'none',
  'draft-simple', 'draft-eagle3', 'draft-mtp', 'draft-dflash', 'draft-dspark',
  'draft-dflash2', 'draft-lilicorr',
  'ngram-simple', 'ngram-map-k', 'ngram-map-k4v', 'ngram-mod', 'ngram-cache',
];

/**
 * LLAMA_CPP_INT_RANGES mirrors the backend's per-key integer windows so form
 * state and metadata round-trips never carry values the API would reject.
 * spec_draft_ngl's -1 selects every draft layer, matching the runtime's 'all'
 * policy; the runtime also accepts 'auto'/'all' strings that NF deliberately
 * does not expose.
 */
const LLAMA_CPP_INT_RANGES: Record<string, readonly [number, number]> = {
  parallel: [1, 16],
  threads: [1, 64],
  ubatch_size: [1, 2048],
  spec_draft_n_max: [1, 16],
  spec_draft_ngl: [-1, 999],
  spec_draft_threads: [1, 64],
  spec_draft_threads_batch: [1, 64],
  spec_ngram_mod_n_min: [1, 256],
  spec_ngram_mod_n_max: [1, 256],
  spec_ngram_mod_n_match: [1, 256],
  spec_ngram_simple_size_n: [1, 256],
};

/** LLAMA_CPP_ENUM_KEYS lists the scalar token-valued whitelist keys. */
const LLAMA_CPP_ENUM_KEYS = [
  'cache_type_k', 'cache_type_v', 'flash_attn',
  'spec_draft_cache_type_k', 'spec_draft_cache_type_v',
] as const;

/**
 * normalizeLlamaCppSpecTypes parses the multi-select array and legacy metadata
 * representations. It lower-cases and de-duplicates known tokens, splits a
 * comma-separated string, and mirrors upstream's exclusive handling of none.
 * Unknown entries are dropped; combination validation is separate so the UI
 * can show a targeted error while defensive normalization stays total.
 */
export const normalizeLlamaCppSpecTypes = (
  value: unknown,
): LlamaCppSpecType[] => {
  const rawValues = Array.isArray(value)
    ? value
    : typeof value === 'string'
      ? value.split(',')
      : [];
  const types: LlamaCppSpecType[] = [];
  for (const raw of rawValues) {
    if (typeof raw !== 'string') continue;
    const token = raw.trim().toLowerCase();
    if (!LLAMA_CPP_SPEC_TYPES.includes(token as LlamaCppSpecType)) continue;
    const specType = token as LlamaCppSpecType;
    if (!types.includes(specType)) types.push(specType);
  }
  return types.includes('none') ? ['none'] : types;
};

/**
 * llamaCppSpecTypesError returns the user-facing combination rule violated by
 * a parsed selection, or null when upstream would accept the combination.
 */
export const llamaCppSpecTypesError = (
  types: readonly LlamaCppSpecType[],
): string | null => {
  const dflashCount = DFLASH_FAMILY_SPEC_TYPES.filter(type => types.includes(type)).length;
  if (dflashCount > 1) {
    return 'DFlash, DFlash2, DSpark, and LiliCorr cannot be combined.';
  }
  return null;
};

/**
 * normalizeLlamaCppOptions extracts only known structured values from form
 * state or version metadata. Unknown keys, out-of-range numbers, malformed
 * filenames, and draft options attached to an inapplicable spec_type are
 * dropped silently (the backend rejects the same requests with HTTP 400), so
 * metadata round-trips and submissions always stay within the API contract.
 * spec_draft_model_file is only kept for external-draft-model types; the
 * backend enforces requiredness for those types, which the UI form also does.
 */
export const normalizeLlamaCppOptions = (value: unknown): LlamaCppDeployValues => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  const raw = value as Record<string, unknown>;
  const normalized: LlamaCppDeployValues = {};
  for (const [key, [min, max]] of Object.entries(LLAMA_CPP_INT_RANGES)) {
    const candidate = raw[key];
    if (typeof candidate === 'number' && Number.isInteger(candidate)
        && candidate >= min && candidate <= max) {
      (normalized as Record<string, number>)[key] = candidate;
    }
  }
  for (const key of LLAMA_CPP_ENUM_KEYS) {
    const candidate = raw[key];
    if (typeof candidate !== 'string') continue;
    if (key === 'cache_type_k'
        && LLAMA_CPP_CACHE_TYPES.includes(candidate as LlamaCppCacheType)) {
      normalized.cache_type_k = candidate as LlamaCppCacheType;
    } else if (key === 'cache_type_v'
        && LLAMA_CPP_CACHE_TYPES.includes(candidate as LlamaCppCacheType)) {
      normalized.cache_type_v = candidate as LlamaCppCacheType;
    } else if (key === 'flash_attn'
        && LLAMA_CPP_FLASH_ATTN_MODES.includes(candidate as LlamaCppFlashAttn)) {
      normalized.flash_attn = candidate as LlamaCppFlashAttn;
    } else if (key === 'spec_draft_cache_type_k'
        && LLAMA_CPP_CACHE_TYPES.includes(candidate as LlamaCppCacheType)) {
      normalized.spec_draft_cache_type_k = candidate as LlamaCppCacheType;
    } else if (key === 'spec_draft_cache_type_v'
        && LLAMA_CPP_CACHE_TYPES.includes(candidate as LlamaCppCacheType)) {
      normalized.spec_draft_cache_type_v = candidate as LlamaCppCacheType;
    }
  }
  const parsedSpecTypes = normalizeLlamaCppSpecTypes(raw.spec_type);
  if (parsedSpecTypes.length > 0
      && llamaCppSpecTypesError(parsedSpecTypes) === null) {
    normalized.spec_type = parsedSpecTypes;
  }
  const file = raw.spec_draft_model_file;
  if (isValidDraftModelFile(file)) {
    normalized.spec_draft_model_file = String(file).trim();
  }
  const apiKey = raw.api_key;
  if (typeof apiKey === 'string') {
    const trimmed = apiKey.trim();
    if (trimmed.length > 0 && trimmed.length <= 128 && /^[A-Za-z0-9._-]+$/.test(trimmed)) {
      normalized.api_key = trimmed;
    }
  }

  // Applicability is the union of every selected type. Draft options belong to
  // selections containing an external drafter, draft length additionally
  // covers MTP, and each ngram knob belongs to its matching mode. Without a
  // valid spec_type nothing spec-specific remains applicable.
  const specTypes = normalized.spec_type ?? [];
  const drop = (key: keyof LlamaCppDeployValues) => {
    delete (normalized as Record<string, unknown>)[key];
  };
  const draftApplicable = specTypes.some(
    type => DRAFT_MODEL_SPEC_TYPES.includes(type),
  );
  if (!draftApplicable) {
    for (const key of [
      'spec_draft_model_file', 'spec_draft_ngl', 'spec_draft_threads',
      'spec_draft_threads_batch', 'spec_draft_cache_type_k',
      'spec_draft_cache_type_v',
    ] as const) {
      if (key in normalized) drop(key);
    }
  }
  const nMaxApplicable = specTypes.some(
    type => DRAFT_N_MAX_SPEC_TYPES.includes(type),
  );
  if (!nMaxApplicable && 'spec_draft_n_max' in normalized) {
    drop('spec_draft_n_max');
  }
  if (!specTypes.includes('ngram-mod')) {
    for (const key of [
      'spec_ngram_mod_n_min', 'spec_ngram_mod_n_max', 'spec_ngram_mod_n_match',
    ] as const) {
      if (key in normalized) drop(key);
    }
  } else if ('spec_ngram_mod_n_min' in normalized
      && 'spec_ngram_mod_n_max' in normalized
      && (normalized.spec_ngram_mod_n_min as number)
        > (normalized.spec_ngram_mod_n_max as number)) {
    drop('spec_ngram_mod_n_min');
    drop('spec_ngram_mod_n_max');
  }
  if (!specTypes.includes('ngram-simple')
      && 'spec_ngram_simple_size_n' in normalized) {
    drop('spec_ngram_simple_size_n');
  }
  return normalized;
};

/**
 * LLAMA_API_KEY_PATTERN mirrors the backend validator
 * (`^[A-Za-z0-9._-]+$`, max 128) so generated keys always pass normalization.
 */
export const LLAMA_API_KEY_PATTERN = /^[A-Za-z0-9._-]+$/;

/**
 * Generate a strong opt-in access key for llama.cpp.
 *
 * Prefers `crypto.randomUUID()` (32 hex chars after removing dashes) and falls
 * back to 16 cryptographically random bytes formatted as hex via
 * `crypto.getRandomValues()`. `Math.random` is only a last-resort fallback for
 * ancient runtimes without WebCrypto; supported browsers and the Node test
 * runtime always take a WebCrypto path. The `nf-` prefix keeps generated keys
 * recognizable while staying inside the backend character whitelist.
 */
export const generateLlamaApiKey = (): string => {
  const cryptoApi: Crypto | undefined = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === 'function') {
    return `nf-${cryptoApi.randomUUID().replace(/-/g, '')}`;
  }
  const bytes = new Uint8Array(16);
  if (cryptoApi && typeof cryptoApi.getRandomValues === 'function') {
    cryptoApi.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
  return `nf-${hex}`;
};

/**
 * VLLM_INT_RANGES mirrors the backend's per-key integer windows so form state
 * and metadata round-trips never carry values the API would reject.
 * gpu_memory_utilization is handled separately because it is a float in (0, 1].
 */
const VLLM_INT_RANGES: Record<string, readonly [number, number]> = {
  max_num_seqs: [1, 1024],
  max_num_batched_tokens: [1, 1_048_576],
  swap_space: [0, 1024],
};

/** VLLM_ENUM_KEYS lists the token-valued whitelist keys. */
const VLLM_ENUM_KEYS = [
  'dtype', 'kv_cache_dtype', 'quantization', 'distributed_executor_backend',
] as const;

/** VLLM_DTYPE_VALUES is the --dtype whitelist. */
export const VLLM_DTYPE_VALUES: readonly VllmDtype[] = [
  'auto', 'bfloat16', 'float', 'float16', 'float32', 'half',
];

/** VLLM_KV_CACHE_DTYPE_VALUES is the --kv-cache-dtype whitelist. */
export const VLLM_KV_CACHE_DTYPE_VALUES: readonly VllmKvCacheDtype[] = [
  'auto', 'bfloat16', 'float16', 'fp8', 'fp8_e4m3', 'fp8_e5m2',
];

/** VLLM_QUANTIZATION_VALUES is the --quantization whitelist. */
export const VLLM_QUANTIZATION_VALUES: readonly VllmQuantization[] = [
  'awq', 'awq_marlin', 'gptq', 'gptq_marlin', 'gptqmodel', 'marlin',
  'bnb', 'fp8', 'int8', 'compressed-tensors',
];

/** VLLM_DISTRIBUTED_BACKEND_VALUES is the --distributed-executor-backend whitelist. */
export const VLLM_DISTRIBUTED_BACKEND_VALUES: readonly VllmDistributedBackend[] = ['mp', 'ray'];

/**
 * normalizeVllmOptions extracts only known structured values from form state or
 * version metadata. Unknown keys, out-of-range numbers, non-boolean flags, and
 * tokens outside a fixed vocabulary are dropped silently (the backend rejects
 * the same requests with HTTP 400), so metadata round-trips and submissions
 * always stay within the API contract. gpu_memory_utilization is kept only when
 * it is a real number in (0, 1]; the two booleans are kept only when they are
 * real booleans, never coerced from truthy text.
 */
export const normalizeVllmOptions = (value: unknown): VllmDeployValues => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  const raw = value as Record<string, unknown>;
  const normalized: VllmDeployValues = {};

  for (const [key, [min, max]] of Object.entries(VLLM_INT_RANGES)) {
    const candidate = raw[key];
    if (typeof candidate === 'number' && Number.isInteger(candidate)
        && !Number.isNaN(candidate) && candidate >= min && candidate <= max) {
      (normalized as Record<string, number>)[key] = candidate;
    }
  }

  // gpu_memory_utilization is a float in (0, 1]. typeof excludes booleans (the
  // backend rejects them), so a real number in range is all that is kept.
  const util = raw.gpu_memory_utilization;
  if (typeof util === 'number' && !Number.isNaN(util) && util > 0 && util <= 1) {
    normalized.gpu_memory_utilization = util;
  }

  for (const key of VLLM_ENUM_KEYS) {
    const candidate = raw[key];
    if (typeof candidate !== 'string') continue;
    const lowered = candidate.trim().toLowerCase();
    if (key === 'dtype' && VLLM_DTYPE_VALUES.includes(lowered as VllmDtype)) {
      normalized.dtype = lowered as VllmDtype;
    } else if (key === 'kv_cache_dtype'
        && VLLM_KV_CACHE_DTYPE_VALUES.includes(lowered as VllmKvCacheDtype)) {
      normalized.kv_cache_dtype = lowered as VllmKvCacheDtype;
    } else if (key === 'quantization'
        && VLLM_QUANTIZATION_VALUES.includes(lowered as VllmQuantization)) {
      normalized.quantization = lowered as VllmQuantization;
    } else if (key === 'distributed_executor_backend'
        && VLLM_DISTRIBUTED_BACKEND_VALUES.includes(lowered as VllmDistributedBackend)) {
      normalized.distributed_executor_backend = lowered as VllmDistributedBackend;
    }
  }

  for (const key of ['enable_prefix_caching', 'enforce_eager'] as const) {
    const candidate = raw[key];
    if (typeof candidate === 'boolean') normalized[key] = candidate;
  }

  return normalized;
};

/**
 * buildServingDeployOptions enforces artifact-family invariants at the single
 * UI-to-API boundary: vLLM accepts NVIDIA/AMD/Intel (each resolves to its own
 * image and the backend rejects CPU), llama.cpp's predictor is CPU-only with one
 * GPU slot and no TP, and legacy vision runtimes receive no LLM fields.
 */
export const buildServingDeployOptions = (
  values: ServingDeployValues,
  mode: ServingMode,
): ServingDeployOptions => {
  const cpuRequest = values.cpu_request?.trim();
  const memoryRequest = values.memory_request?.trim();
  const maxModelLen = mode !== 'vision' ? values.max_model_len : undefined;
  const llamaCppOptions = mode === 'llama-rpc'
    ? normalizeLlamaCppOptions(values.llama_cpp_options)
    : {};
  const vllmOptions = mode === 'vllm'
    ? normalizeVllmOptions(values.vllm_options)
    : {};
  const requestedRpcSelection = String(values.rpc_selection ?? 'manual');
  const rpcSelection: 'auto' | 'manual' | 'selected' = (
    requestedRpcSelection === 'auto'
      ? 'auto'
      : requestedRpcSelection === 'selected' ? 'selected' : 'manual'
  );
  // vLLM is vendor-selectable among NVIDIA/AMD/Intel; each maps to its own
  // image and the backend rejects CPU, so a non-vendor value (e.g. 'cpu') falls
  // back to NVIDIA rather than sending an invalid request.
  const vllmGpu = String(values.gpu ?? '');
  const gpu = mode === 'vllm'
    ? (VLLM_GPU_VENDORS.includes(vllmGpu) ? vllmGpu : 'nvidia')
    : mode === 'llama-rpc' ? 'cpu' : (values.gpu || '0');
  // GPU predictors and the CPU-only llama.cpp RPC predictor accept node
  // placement; a plain CPU vision predictor does not. Colocation is an
  // explicit llama.cpp RPC policy and always supersedes node/nodes.
  const placementAllowed = mode === 'llama-rpc' || gpu !== 'cpu';
  const colocate = mode === 'llama-rpc' && Boolean(values.colocate_predictor);
  const node = !colocate && placementAllowed ? (values.node || '').trim() : '';
  const nodes = !colocate && placementAllowed && !node
    ? normalizeNodeNames(values.nodes)
    : [];
  const rpcWorkerNodes = mode === 'llama-rpc' && rpcSelection === 'auto'
    ? normalizeNodeNames(values.rpc_worker_nodes)
    : [];
  return {
    gpu,
    gpu_count: mode === 'vllm' ? (values.gpu_count || 1) : 1,
    ...(node ? { node } : {}),
    ...(nodes.length ? { nodes } : {}),
    ...(colocate ? { colocate_predictor: true } : {}),
    ...(cpuRequest ? { cpu_request: cpuRequest } : {}),
    ...(memoryRequest ? { memory_request: memoryRequest } : {}),
    ...(mode === 'vllm' && values.tensor_parallel_size !== undefined
      ? { tensor_parallel_size: values.tensor_parallel_size }
      : {}),
    ...(maxModelLen !== undefined ? { max_model_len: maxModelLen } : {}),
    ...(mode === 'llama-rpc' && Object.keys(llamaCppOptions).length
      ? { llama_cpp_options: llamaCppOptions }
      : {}),
    ...(mode === 'vllm' && Object.keys(vllmOptions).length
      ? { vllm_options: vllmOptions }
      : {}),
    ...(mode === 'llama-rpc' ? { rpc_selection: rpcSelection } : {}),
    ...(rpcWorkerNodes.length ? { rpc_worker_nodes: rpcWorkerNodes } : {}),
    rpc_servers: mode === 'llama-rpc' && rpcSelection !== 'auto'
      ? normalizeRpcServers(values.rpc_servers)
      : [],
  };
};

/**
 * isValidRpcEndpoint checks the wire shape shared with the backend:
 * DNS/IPv4 host:port or [IPv6]:port, with no scheme, path, or whitespace.
 * The backend remains authoritative for canonicalizing and validating IPv6.
 */
export const isValidRpcEndpoint = (value: string): boolean => {
  const endpoint = value.trim();
  const bracketed = endpoint.match(/^\[([0-9A-Fa-f:.]+)]:([0-9]{1,5})$/);
  const plain = endpoint.match(
    /^([A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?):([0-9]{1,5})$/,
  );
  const match = bracketed || plain;
  if (!match) return false;

  const port = Number(match[2]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return false;

  if (bracketed) return match[1].includes(':');

  const host = match[1];
  if (host.length > 253) return false;
  return host.split('.').every(label => (
    /^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$/.test(label)
  ));
};

/** RpcValidationCode identifies a translated validation message in the form. */
export type RpcValidationCode = 'required' | 'too_many' | 'invalid';

/** RpcValidationResult reports the first invalid rule and endpoint, if any. */
export interface RpcValidationResult {
  code: RpcValidationCode;
  endpoint?: string;
}

/** validateRpcServers enforces requiredness, the 16-endpoint cap, and shape. */
export const validateRpcServers = (
  value: unknown,
  required: boolean,
): RpcValidationResult | null => {
  const entries = rpcServerEntries(value);
  if (!entries.length) return required ? { code: 'required' } : null;
  if (entries.length > RPC_SERVER_LIMIT) return { code: 'too_many' };
  const invalid = entries.find(endpoint => !isValidRpcEndpoint(endpoint));
  return invalid ? { code: 'invalid', endpoint: invalid } : null;
};
