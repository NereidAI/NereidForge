// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Pure artifact-to-serving selection, placement, and RPC endpoint rules.
 *
 * The API runtime labels in this module are not Kubernetes ServingRuntime
 * object names. llama.cpp RPC Workers may be administrator-bound existing
 * Deployments (NF leases and scales them) or externally managed endpoints;
 * NF validates host:port coordinates and never creates Worker Pod templates.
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

/** LlamaCppSpecType lists the supported MTP and ngram decode strategies. */
export type LlamaCppSpecType =
  | 'none'
  | 'draft-mtp'
  | 'ngram-simple'
  | 'ngram-map-k'
  | 'ngram-map-k4v'
  | 'ngram-mod';

/** LlamaCppDeployValues contains optional structured llama.cpp launch flags. */
export interface LlamaCppDeployValues {
  parallel?: number;
  threads?: number;
  ubatch_size?: number;
  cache_type_k?: LlamaCppCacheType;
  cache_type_v?: LlamaCppCacheType;
  flash_attn?: LlamaCppFlashAttn;
  spec_type?: LlamaCppSpecType;
  spec_draft_n_max?: number;
}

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
  rpc_servers: string[];
  rpc_selection?: 'auto' | 'manual' | 'selected';
  rpc_worker_nodes?: string[];
}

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
}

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
  | 'missing_node'
  | 'unavailable'
  | 'duplicate_node';

/** RpcSelectionValidationResult reports the first invalid managed selection. */
export interface RpcSelectionValidationResult {
  code: RpcSelectionValidationCode;
  endpoint?: string;
  node?: string;
}

/**
 * validateSelectedRpcWorkers validates explicit managed Worker selection.
 * Endpoints must exist in the enabled directory, carry node metadata, be
 * currently available, and resolve to distinct nodes so one host cannot run
 * two selected RPC Workers for the same predictor.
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
  for (const endpoint of entries) {
    const worker = byEndpoint.get(endpoint);
    if (!worker || !isEnabledManagedRpcWorker(worker)) {
      return { code: 'not_managed', endpoint };
    }
    const node = String(worker.node || '').trim();
    if (!node) return { code: 'missing_node', endpoint };
    if (!isAvailableManagedRpcWorker(worker)) {
      return { code: 'unavailable', endpoint };
    }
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
  'none', 'draft-mtp', 'ngram-simple', 'ngram-map-k', 'ngram-map-k4v', 'ngram-mod',
];

const LLAMA_CPP_INT_KEYS = [
  'parallel', 'threads', 'ubatch_size', 'spec_draft_n_max',
] as const;
const LLAMA_CPP_ENUM_KEYS = [
  'cache_type_k', 'cache_type_v', 'flash_attn', 'spec_type',
] as const;

/**
 * normalizeLlamaCppOptions extracts only known structured values from form
 * state or version metadata. Unknown keys cannot become launch arguments, and
 * the MTP draft length is omitted unless MTP drafting is selected.
 */
export const normalizeLlamaCppOptions = (value: unknown): LlamaCppDeployValues => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  const raw = value as Record<string, unknown>;
  const normalized: LlamaCppDeployValues = {};
  for (const key of LLAMA_CPP_INT_KEYS) {
    const candidate = raw[key];
    if (typeof candidate === 'number' && Number.isFinite(candidate)) {
      normalized[key] = candidate;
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
    } else if (key === 'spec_type'
        && LLAMA_CPP_SPEC_TYPES.includes(candidate as LlamaCppSpecType)) {
      normalized.spec_type = candidate as LlamaCppSpecType;
    }
  }
  if (normalized.spec_type !== 'draft-mtp') {
    delete normalized.spec_draft_n_max;
  }
  return normalized;
};

/**
 * buildServingDeployOptions enforces artifact-family invariants at the single
 * UI-to-API boundary: vLLM is NVIDIA-only, llama.cpp's predictor is CPU-only
 * with one GPU slot and no TP, and legacy vision runtimes receive no LLM fields.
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
  const requestedRpcSelection = String(values.rpc_selection ?? 'manual');
  const rpcSelection: 'auto' | 'manual' | 'selected' = (
    requestedRpcSelection === 'auto'
      ? 'auto'
      : requestedRpcSelection === 'selected' ? 'selected' : 'manual'
  );
  const gpu = mode === 'vllm'
    ? 'nvidia'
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
