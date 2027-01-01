// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

// Verify artifact-mode selection and external RPC validation without React.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const entryPoint = fileURLToPath(new URL('../src/utils/serving.ts', import.meta.url));

/** loadServingUtils transpiles the pure deployment helpers for Node. */
const loadServingUtils = () => {
  const { outputText } = ts.transpileModule(readFileSync(entryPoint, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  });
  const module = { exports: {} };
  const evaluate = new Function('module', 'exports', 'require', outputText);
  evaluate(module, module.exports, (id) => {
    throw new Error(`unexpected runtime import: ${id}`);
  });
  return module.exports;
};

test('artifact metadata selects vLLM, llama.cpp RPC, or legacy vision controls', () => {
  const { servingModeForArtifact, runtimeLabelForMode } = loadServingUtils();

  assert.equal(servingModeForArtifact('gguf', 'model.gguf'), 'llama-rpc');
  assert.equal(servingModeForArtifact('huggingface', 'config.json'), 'vllm');
  assert.equal(servingModeForArtifact('onnx', 'model.onnx'), 'vision');
  assert.equal(servingModeForArtifact('', 'nested/model.gguf'), 'llama-rpc');
  assert.equal(servingModeForArtifact('', 'config.json'), 'vllm');
  assert.equal(servingModeForArtifact('pytorch', 'weights.pt'), 'vision');
  assert.equal(runtimeLabelForMode('llama-rpc'), 'kserve-llama-cpp-rpc');
  assert.equal(runtimeLabelForMode('vllm'), 'kserve-vllm');
  assert.equal(runtimeLabelForMode('vision'), undefined);
});

test('RPC normalization trims tags and removes exact duplicates', () => {
  const { normalizeRpcServers } = loadServingUtils();

  assert.deepEqual(
    normalizeRpcServers([' worker:50052 ', '', 'worker:50052', '[::1]:50052']),
    ['worker:50052', '[::1]:50052'],
  );
  assert.deepEqual(normalizeRpcServers('a:1, b:2\nc:3'), ['a:1', 'b:2', 'c:3']);
});

test('deploy payload options enforce vLLM, llama.cpp, and vision invariants', () => {
  const { buildServingDeployOptions } = loadServingUtils();

  const gguf = buildServingDeployOptions({
    gpu: 'nvidia',
    node: 'amd-9060xt',
    gpu_count: 4,
    cpu_request: ' 8 ',
    memory_request: '32Gi',
    tensor_parallel_size: 4,
    max_model_len: 8192,
    rpc_servers: ['worker:50052'],
  }, 'llama-rpc');
  // The GGUF main predictor is CPU-only but accepts explicit node placement.
  // There is no rpc_backend key: the Worker the operator picks carries its own
  // stack, so the deploy request never names one.
  assert.deepEqual(gguf, {
    gpu: 'cpu',
    gpu_count: 1,
    node: 'amd-9060xt',
    cpu_request: '8',
    memory_request: '32Gi',
    max_model_len: 8192,
    rpc_selection: 'manual',
    rpc_servers: ['worker:50052'],
  });
  assert.equal(Object.hasOwn(gguf, 'tensor_parallel_size'), false);

  // A stale or hand-written rpc_backend on the form values is dropped rather
  // than forwarded, so an old persisted draft cannot resurrect the selector.
  const staleBackend = buildServingDeployOptions({
    gpu: 'nvidia',
    rpc_backend: 'cuda',
    rpc_servers: ['worker:50052'],
  }, 'llama-rpc');
  assert.equal(Object.hasOwn(staleBackend, 'rpc_backend'), false);

  const ggufAuto = buildServingDeployOptions({
    rpc_selection: 'auto',
    rpc_servers: ['stale:50052'],
    rpc_worker_nodes: [' nuc ', 'amd-9060xt', 'nuc', ''],
  }, 'llama-rpc');
  assert.deepEqual(ggufAuto.rpc_servers, []);
  assert.equal(ggufAuto.rpc_selection, 'auto');
  assert.deepEqual(ggufAuto.rpc_worker_nodes, ['amd-9060xt', 'nuc']);

  const ggufSelected = buildServingDeployOptions({
    rpc_selection: 'selected',
    rpc_servers: [' worker:50052 ', 'worker:50052', 'other:50052'],
    rpc_worker_nodes: ['ignored-node'],
  }, 'llama-rpc');
  assert.equal(ggufSelected.rpc_selection, 'selected');
  assert.deepEqual(ggufSelected.rpc_servers, ['worker:50052', 'other:50052']);
  assert.equal(Object.hasOwn(ggufSelected, 'rpc_worker_nodes'), false);

  const ggufCandidates = buildServingDeployOptions({
    nodes: [' nuc ', 'amd-9060xt', 'nuc'],
    rpc_selection: 'manual',
    rpc_servers: ['worker:50052'],
  }, 'llama-rpc');
  assert.equal(Object.hasOwn(ggufCandidates, 'node'), false);
  assert.deepEqual(ggufCandidates.nodes, ['amd-9060xt', 'nuc']);

  const ggufColocate = buildServingDeployOptions({
    node: 'ignored-node',
    nodes: ['ignored-node'],
    colocate_predictor: true,
    rpc_selection: 'auto',
    rpc_worker_nodes: ['ignored-node'],
  }, 'llama-rpc');
  assert.equal(ggufColocate.colocate_predictor, true);
  assert.equal(Object.hasOwn(ggufColocate, 'node'), false);
  assert.equal(Object.hasOwn(ggufColocate, 'nodes'), false);
  assert.deepEqual(ggufColocate.rpc_worker_nodes, ['ignored-node']);

  const ggufNodeWins = buildServingDeployOptions({
    node: 'nuc', nodes: ['amd-9060xt'], colocate_predictor: false,
  }, 'llama-rpc');
  assert.equal(ggufNodeWins.node, 'nuc');
  assert.equal(Object.hasOwn(ggufNodeWins, 'nodes'), false);

  // No mode ever carries a deploy-time backend selector, whether or not a
  // caller tried to provide one.
  for (const mode of ['llama-rpc', 'vllm', 'vision']) {
    assert.equal(
      Object.hasOwn(buildServingDeployOptions({ rpc_backend: 'sycl' }, mode), 'rpc_backend'),
      false,
      `${mode} deploy must not carry rpc_backend`,
    );
  }

  const vllm = buildServingDeployOptions({
    gpu: 'cpu', node: 'gpu-a', gpu_count: 2, tensor_parallel_size: 2,
  }, 'vllm');
  assert.equal(vllm.gpu, 'nvidia');
  assert.equal(vllm.node, 'gpu-a');
  assert.equal(vllm.gpu_count, 2);
  assert.equal(vllm.tensor_parallel_size, 2);
  assert.deepEqual(vllm.rpc_servers, []);
  assert.equal(Object.hasOwn(vllm, 'rpc_selection'), false);
  assert.equal(Object.hasOwn(vllm, 'colocate_predictor'), false);
  assert.equal(Object.hasOwn(vllm, 'rpc_worker_nodes'), false);

  const vllmCandidates = buildServingDeployOptions({
    nodes: ['gpu-b', ' gpu-a ', 'gpu-b'],
  }, 'vllm');
  assert.deepEqual(vllmCandidates.nodes, ['gpu-a', 'gpu-b']);
  assert.equal(Object.hasOwn(vllmCandidates, 'node'), false);

  const vision = buildServingDeployOptions({
    gpu: 'intel', gpu_count: 4, max_model_len: 1024,
    tensor_parallel_size: 2, rpc_servers: ['worker:50052'],
  }, 'vision');
  assert.equal(vision.gpu, 'intel');
  assert.equal(vision.gpu_count, 1);
  assert.deepEqual(vision.rpc_servers, []);
  assert.equal(Object.hasOwn(vision, 'max_model_len'), false);
  assert.equal(Object.hasOwn(vision, 'tensor_parallel_size'), false);

  const visionCandidates = buildServingDeployOptions({
    gpu: 'intel', nodes: ['ultra9', ' intel-3060 '], colocate_predictor: true,
  }, 'vision');
  assert.deepEqual(visionCandidates.nodes, ['intel-3060', 'ultra9']);
  assert.equal(Object.hasOwn(visionCandidates, 'colocate_predictor'), false);

  const cpuVision = buildServingDeployOptions({
    gpu: 'cpu', node: 'nuc', nodes: ['nuc'], colocate_predictor: true,
  }, 'vision');
  assert.equal(Object.hasOwn(cpuVision, 'node'), false);
  assert.equal(Object.hasOwn(cpuVision, 'nodes'), false);
  assert.equal(Object.hasOwn(cpuVision, 'colocate_predictor'), false);
});

test('vLLM options are whitelisted, range-checked, and vendor-aware', () => {
  const { normalizeVllmOptions, buildServingDeployOptions } = loadServingUtils();

  // A fully specified set canonicalizes enums to lowercase and keeps real booleans.
  assert.deepEqual(normalizeVllmOptions({
    gpu_memory_utilization: 0.9,
    max_num_seqs: 256,
    max_num_batched_tokens: 8192,
    enable_prefix_caching: true,
    enforce_eager: false,
    dtype: 'Auto',
    swap_space: 8,
    distributed_executor_backend: 'MP',
    kv_cache_dtype: 'FP8_E4M3',
    quantization: 'awq_marlin',
  }), {
    gpu_memory_utilization: 0.9,
    max_num_seqs: 256,
    max_num_batched_tokens: 8192,
    enable_prefix_caching: true,
    enforce_eager: false,
    dtype: 'auto',
    swap_space: 8,
    distributed_executor_backend: 'mp',
    kv_cache_dtype: 'fp8_e4m3',
    quantization: 'awq_marlin',
  });
  assert.deepEqual(normalizeVllmOptions(null), {});
  assert.deepEqual(normalizeVllmOptions({}), {});

  // Out-of-range, wrong-typed, unknown, and smuggled values are all dropped.
  assert.deepEqual(normalizeVllmOptions({
    gpu_memory_utilization: 1.5,
    max_num_seqs: 0,
    max_num_batched_tokens: true,
    swap_space: -1,
    dtype: 'fp16x',
    kv_cache_dtype: 'int4',
    quantization: 'awq --evil',
    distributed_executor_backend: 'slurm',
    enable_prefix_caching: 'yes',
    unknown: 'value',
  }), {});

  // gpu_memory_utilization rejects booleans but keeps a valid float.
  assert.deepEqual(normalizeVllmOptions({ gpu_memory_utilization: true }), {});
  assert.deepEqual(normalizeVllmOptions({ gpu_memory_utilization: 0.5 }), { gpu_memory_utilization: 0.5 });

  // vLLM GPU is vendor-selectable; a non-vendor value falls back to NVIDIA.
  assert.equal(buildServingDeployOptions({ gpu: 'amd' }, 'vllm').gpu, 'amd');
  assert.equal(buildServingDeployOptions({ gpu: 'intel' }, 'vllm').gpu, 'intel');
  assert.equal(buildServingDeployOptions({ gpu: 'cpu' }, 'vllm').gpu, 'nvidia');
  assert.equal(buildServingDeployOptions({}, 'vllm').gpu, 'nvidia');

  // vllm_options ride along only for the vLLM mode.
  const vllmWithOpts = buildServingDeployOptions({
    gpu: 'nvidia',
    vllm_options: { max_num_seqs: 64 },
  }, 'vllm');
  assert.deepEqual(vllmWithOpts.vllm_options, { max_num_seqs: 64 });
  const llama = buildServingDeployOptions({
    gpu: 'cpu',
    rpc_backend: 'vulkan',
    vllm_options: { max_num_seqs: 64 },
  }, 'llama-rpc');
  assert.equal(Object.hasOwn(llama, 'vllm_options'), false);
});

test('llama.cpp advanced options are whitelisted and only sent for GGUF', () => {
  const { normalizeLlamaCppOptions, buildServingDeployOptions } = loadServingUtils();

  assert.deepEqual(normalizeLlamaCppOptions(null), {});
  assert.deepEqual(normalizeLlamaCppOptions({
    parallel: 8,
    threads: 12,
    ubatch_size: 256,
    cache_type_k: 'q8_0',
    cache_type_v: 'q4_0',
    flash_attn: 'off',
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
    unknown: '--rpc evil:50052',
  }), {
    parallel: 8,
    threads: 12,
    ubatch_size: 256,
    cache_type_k: 'q8_0',
    cache_type_v: 'q4_0',
    flash_attn: 'off',
    spec_type: ['draft-mtp'],
    spec_draft_n_max: 2,
  });
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'ngram-simple',
    spec_draft_n_max: 2,
  }), { spec_type: ['ngram-simple'] });
  assert.deepEqual(normalizeLlamaCppOptions({
    cache_type_k: 'q4_0 --evil',
    flash_attn: 'sometimes',
  }), {});

  const gguf = buildServingDeployOptions({
    rpc_backend: 'vulkan',
    rpc_servers: ['worker:50052'],
    llama_cpp_options: { parallel: 8, spec_type: 'draft-mtp', spec_draft_n_max: 2 },
  }, 'llama-rpc');
  assert.deepEqual(gguf.llama_cpp_options, {
    parallel: 8,
    spec_type: ['draft-mtp'],
    spec_draft_n_max: 2,
  });
  const vllm = buildServingDeployOptions({
    gpu: 'nvidia',
    llama_cpp_options: { parallel: 8 },
  }, 'vllm');
  assert.equal(Object.hasOwn(vllm, 'llama_cpp_options'), false);
});

test('llama.cpp api_key is defensively normalized and generated strongly', () => {
  const {
    normalizeLlamaCppOptions,
    generateLlamaApiKey,
    LLAMA_API_KEY_PATTERN,
  } = loadServingUtils();

  // A valid generated-style key survives normalization with trimming.
  assert.deepEqual(
    normalizeLlamaCppOptions({ api_key: '  nf-abcDEF012._-xyz  ' }),
    { api_key: 'nf-abcDEF012._-xyz' },
  );
  // The 128-character boundary is accepted.
  assert.deepEqual(
    normalizeLlamaCppOptions({ api_key: 'a'.repeat(128) }),
    { api_key: 'a'.repeat(128) },
  );
  // Empty, over-long, bad-charset, and non-string values are dropped instead
  // of being submitted (the backend rejects the same request with HTTP 400).
  for (const bad of [
    '', '   ', 'a'.repeat(129), 'has space', 'semi;drop', 'slash/a',
    'dollar$', 'new\nline', 42, true, null, ['nf-x'],
  ]) {
    assert.deepEqual(
      normalizeLlamaCppOptions({ api_key: bad }),
      {},
      `expected key to be dropped: ${JSON.stringify(bad)}`,
    );
  }

  // The browser generator emits nf-<32 hex chars>, passes the whitelist, and
  // never repeats within a small sample.
  const keys = Array.from({ length: 5 }, () => generateLlamaApiKey());
  for (const key of keys) {
    assert.match(key, /^nf-[0-9a-f]{32}$/);
    assert.equal(LLAMA_API_KEY_PATTERN.test(key), true);
  }
  assert.equal(new Set(keys).size, keys.length);
});

test('speculative-decoding options follow the 13-type contract', () => {
  const {
    normalizeLlamaCppOptions,
    isValidDraftModelFile,
    DRAFT_MODEL_SPEC_TYPES,
    DRAFT_N_MAX_SPEC_TYPES,
    LLAMA_CPP_SPEC_TYPES,
  } = loadServingUtils();

  assert.equal(LLAMA_CPP_SPEC_TYPES.length, 13);
  assert.equal(DRAFT_MODEL_SPEC_TYPES.length, 6);
  assert.equal(DRAFT_N_MAX_SPEC_TYPES.length, 7);

  // A complete external-drafter configuration survives normalization.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'draft-dflash2',
    spec_draft_model_file: 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
    spec_draft_n_max: 15,
    spec_draft_ngl: 999,
    spec_draft_threads: 4,
    spec_draft_threads_batch: 2,
    spec_draft_cache_type_k: 'q8_0',
    spec_draft_cache_type_v: 'q4_0',
  }), {
    spec_type: ['draft-dflash2'],
    spec_draft_model_file: 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
    spec_draft_n_max: 15,
    spec_draft_ngl: 999,
    spec_draft_threads: 4,
    spec_draft_threads_batch: 2,
    spec_draft_cache_type_k: 'q8_0',
    spec_draft_cache_type_v: 'q4_0',
  });

  // Draft options attached to an inapplicable spec type are dropped silently.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'draft-mtp',
    spec_draft_model_file: 'x.gguf',
    spec_draft_ngl: 10,
    spec_draft_cache_type_k: 'q8_0',
  }), { spec_type: ['draft-mtp'] });
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'ngram-mod',
    spec_draft_n_max: 4,
    spec_ngram_simple_size_n: 8,
    spec_ngram_mod_n_min: 48,
    spec_ngram_mod_n_max: 64,
    spec_ngram_mod_n_match: 24,
  }), {
    spec_type: ['ngram-mod'],
    spec_ngram_mod_n_min: 48,
    spec_ngram_mod_n_max: 64,
    spec_ngram_mod_n_match: 24,
  });

  // draft-mtp keeps the draft length but never a companion drafter file.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
  }), { spec_type: ['draft-mtp'], spec_draft_n_max: 2 });

  // ngram-mod requires min <= max.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'ngram-mod',
    spec_ngram_mod_n_min: 64,
    spec_ngram_mod_n_max: 32,
  }), { spec_type: ['ngram-mod'] });

  // Out-of-range integers are dropped, keeping submissions within API bounds.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'draft-dflash2',
    spec_draft_model_file: 'a.gguf',
    spec_draft_n_max: 17,
    spec_draft_ngl: 1000,
    spec_draft_threads: 0,
  }), {
    spec_type: ['draft-dflash2'],
    spec_draft_model_file: 'a.gguf',
  });

  // Draft options without a spec type are inapplicable.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_draft_n_max: 2,
    spec_draft_ngl: 10,
  }), {});

  // Filename validation mirrors the backend whitelist.
  assert.equal(isValidDraftModelFile('drafter.gguf'), true);
  assert.equal(isValidDraftModelFile('Drafter.GGUF'), true);
  assert.equal(isValidDraftModelFile(' a.gguf '), true);
  assert.equal(isValidDraftModelFile('a/b.gguf'), false);
  assert.equal(isValidDraftModelFile('a\\b.gguf'), false);
  assert.equal(isValidDraftModelFile('/etc/passwd.gguf'), false);
  assert.equal(isValidDraftModelFile('../evil.gguf'), false);
  assert.equal(isValidDraftModelFile('a.gguf\u0000'), false);
  assert.equal(isValidDraftModelFile('model.bin'), false);
  assert.equal(isValidDraftModelFile(''), false);
  assert.equal(isValidDraftModelFile(42), false);
  assert.equal(isValidDraftModelFile('a'.repeat(256) + '.gguf'), false);
  assert.equal(isValidDraftModelFile('a'.repeat(250) + '.gguf'), true);
});

test('speculative type lists parse legacy strings and use union applicability', () => {
  const {
    normalizeLlamaCppOptions,
    normalizeLlamaCppSpecTypes,
    llamaCppSpecTypesError,
  } = loadServingUtils();

  assert.deepEqual(
    normalizeLlamaCppSpecTypes('ngram-mod,ngram-map-k4v'),
    ['ngram-mod', 'ngram-map-k4v'],
  );
  assert.deepEqual(
    normalizeLlamaCppSpecTypes(['Ngram-Mod', 'ngram-mod', 'none', 'draft-mtp']),
    ['none'],
  );
  assert.equal(
    llamaCppSpecTypesError(['draft-dflash', 'draft-dflash2']),
    'DFlash, DFlash2, DSpark, and LiliCorr cannot be combined.',
  );
  assert.equal(
    llamaCppSpecTypesError(['ngram-mod', 'ngram-map-k4v', 'draft-mtp']),
    null,
  );

  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: ['ngram-mod', 'ngram-simple'],
    spec_ngram_mod_n_match: 24,
    spec_ngram_simple_size_n: 12,
    spec_draft_n_max: 3,
  }), {
    spec_type: ['ngram-mod', 'ngram-simple'],
    spec_ngram_mod_n_match: 24,
    spec_ngram_simple_size_n: 12,
  });

  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'draft-simple,ngram-mod',
    spec_draft_model_file: 'drafter.gguf',
    spec_draft_threads: 4,
    spec_ngram_mod_n_match: 24,
    spec_ngram_simple_size_n: 8,
  }), {
    spec_type: ['draft-simple', 'ngram-mod'],
    spec_draft_model_file: 'drafter.gguf',
    spec_draft_threads: 4,
    spec_ngram_mod_n_match: 24,
  });

  // A forbidden DFlash-family combination is not emitted as a safe payload.
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: ['draft-dflash', 'draft-dflash2'],
    spec_draft_model_file: 'drafter.gguf',
  }), {});
});

test('managed Worker selection defaults and enforces availability and one per node', () => {
  const {
    defaultRpcSelectionForWorkers,
    validateSelectedRpcWorkers,
  } = loadServingUtils();
  const workers = [
    {
      endpoint: 'a:50052', node: 'node-a', deployment_name: 'rpc-a',
      enabled: true, in_use: false, available: true,
    },
    {
      endpoint: 'b:50052', node: 'node-b', deployment_name: 'rpc-b',
      enabled: true, in_use: false, available: true,
    },
    {
      endpoint: 'c:50052', node: 'node-a', deployment_name: 'rpc-c',
      enabled: true, in_use: false, available: true,
    },
    {
      endpoint: 'busy:50052', node: 'node-c', deployment_name: 'rpc-d',
      enabled: true, in_use: true, available: false,
    },
    {
      endpoint: 'nonode:50052', node: '', deployment_name: 'rpc-e',
      enabled: true, in_use: false, available: true,
    },
    { endpoint: 'external:50052', node: 'node-x' },
  ];

  assert.equal(defaultRpcSelectionForWorkers([]), 'manual');
  assert.equal(defaultRpcSelectionForWorkers([workers[5]]), 'manual');
  assert.equal(defaultRpcSelectionForWorkers(workers), 'selected');
  assert.deepEqual(validateSelectedRpcWorkers([], workers), { code: 'required' });
  assert.equal(validateSelectedRpcWorkers(['a:50052', 'b:50052'], workers), null);
  assert.deepEqual(
    validateSelectedRpcWorkers(['a:50052', 'c:50052'], workers),
    { code: 'duplicate_node', endpoint: 'c:50052', node: 'node-a' },
  );
  assert.deepEqual(
    validateSelectedRpcWorkers(['busy:50052'], workers),
    { code: 'unavailable', endpoint: 'busy:50052' },
  );
  assert.deepEqual(
    validateSelectedRpcWorkers(['nonode:50052'], workers),
    { code: 'missing_node', endpoint: 'nonode:50052' },
  );
  assert.deepEqual(
    validateSelectedRpcWorkers(['external:50052'], workers),
    { code: 'not_managed', endpoint: 'external:50052' },
  );
});

test('vendor decides the backend list and selection ignores backend filters', () => {
  const {
    RPC_BACKEND_BY_VENDOR,
    RPC_VENDOR_LABELS,
    RPC_BACKEND_LABELS,
    rpcBackendOptionsForVendor,
    normalizeRpcWorkerVendor,
    normalizeRpcWorkerBackend,
    validateSelectedRpcWorkers,
  } = loadServingUtils();

  // The pairing table is the contract: Vulkan runs everywhere, the native stack
  // is vendor-private, and a CPU Worker runs on the CPU backend only.
  assert.deepEqual(Object.keys(RPC_BACKEND_BY_VENDOR).sort(), Object.keys(RPC_VENDOR_LABELS).sort());
  assert.deepEqual(RPC_BACKEND_BY_VENDOR.amd, ['vulkan', 'hip']);
  assert.deepEqual(RPC_BACKEND_BY_VENDOR.nvidia, ['vulkan', 'cuda']);
  assert.deepEqual(RPC_BACKEND_BY_VENDOR.intel, ['vulkan', 'sycl']);
  assert.deepEqual(RPC_BACKEND_BY_VENDOR.cpu, ['cpu']);
  for (const vendor of Object.keys(RPC_BACKEND_BY_VENDOR)) {
    assert.equal(
      RPC_BACKEND_BY_VENDOR[vendor].includes('vulkan') || vendor === 'cpu',
      true,
      `${vendor} must be able to run Vulkan (or be CPU-only)`,
    );
  }

  // The Settings form derives its backend select from the chosen vendor: no
  // vendor yields no options, and Vulkan is always the first entry so it is
  // the default an operator keeps.
  assert.deepEqual(rpcBackendOptionsForVendor(undefined), []);
  assert.deepEqual(rpcBackendOptionsForVendor(''), []);
  assert.equal(rpcBackendOptionsForVendor('amd')[0], 'vulkan');
  assert.deepEqual(rpcBackendOptionsForVendor('AMD'), ['vulkan', 'hip']);
  assert.deepEqual(rpcBackendOptionsForVendor('intel'), ['vulkan', 'sycl']);
  assert.deepEqual(rpcBackendOptionsForVendor('nvidia'), ['vulkan', 'cuda']);

  // Product names are shared with the deploy dialog through one label map.
  assert.equal(RPC_BACKEND_LABELS.hip, 'HIP');
  assert.equal(RPC_VENDOR_LABELS.intel, 'Intel');

  // Persisted metadata canonicalizes to a legal token or '' (not yet chosen);
  // the old 'unknown' token collapses instead of being re-introduced.
  assert.equal(normalizeRpcWorkerVendor(' AMD '), 'amd');
  assert.equal(normalizeRpcWorkerVendor('unknown'), '');
  assert.equal(normalizeRpcWorkerVendor(undefined), '');
  assert.equal(normalizeRpcWorkerBackend('CUDA'), 'cuda');
  assert.equal(normalizeRpcWorkerBackend('unknown'), '');
  assert.equal(normalizeRpcWorkerBackend(42), '');

  const workers = [
    {
      endpoint: 'nv:50052', node: 'node-n', deployment_name: 'rpc-nv',
      enabled: true, available: true, vendor: 'nvidia', backend: 'cuda',
    },
    {
      endpoint: 'amd:50052', node: 'node-a', deployment_name: 'rpc-amd',
      enabled: true, available: true, vendor: 'amd', backend: 'hip',
    },
    {
      endpoint: 'intel-vk:50052', node: 'node-i', deployment_name: 'rpc-vk',
      enabled: true, available: true, vendor: 'intel', backend: 'vulkan',
      device_group: 'igpu0',
    },
    {
      endpoint: 'intel-sycl:50052', node: 'node-i2', deployment_name: 'rpc-sycl',
      enabled: true, available: true, vendor: 'intel', backend: 'sycl',
      device_group: 'igpu0',
    },
  ];

  // Every declared Worker is selectable regardless of its stack, and the
  // validator no longer takes a backend argument: a deploy-time filter would
  // be a second source of truth next to the Worker's own declaration.
  assert.equal(validateSelectedRpcWorkers(['amd:50052'], workers), null);
  assert.equal(validateSelectedRpcWorkers(['nv:50052'], workers), null);
  assert.equal(validateSelectedRpcWorkers(['intel-sycl:50052'], workers), null);
  assert.equal(validateSelectedRpcWorkers(['intel-vk:50052'], workers), null);
  // The shared device group across two stacks on one card is still exclusive.
  assert.deepEqual(
    validateSelectedRpcWorkers(['intel-vk:50052', 'intel-sycl:50052'], workers),
    {
      code: 'duplicate_device_group',
      endpoint: 'intel-sycl:50052',
      deviceGroup: 'igpu0',
      owner: 'intel-vk:50052',
    },
  );
  // The managed/enabled check is unchanged and still first.
  assert.deepEqual(
    validateSelectedRpcWorkers(['external:50052'], workers),
    { code: 'not_managed', endpoint: 'external:50052' },
  );
});

test('rpcWorkerSearchHaystack indexes directory tokens and stays lowercase', () => {
  const { rpcWorkerSearchHaystack } = loadServingUtils();

  const profile = {
    endpoint: 'Intel-SYCL.LLM-SERVING.SVC.CLUSTER.LOCAL:50052',
    label: 'intel sycl worker',
    node: 'ultra9',
    deployment_namespace: 'llm-serving',
    deployment_name: 'rpc-xpu-sycl',
    vendor: 'Intel',
    backend: 'SYCL',
    device_group: 'igpu0',
  };
  const haystack = rpcWorkerSearchHaystack(profile);

  // Everything is lowercased so an operator query needs no case handling.
  assert.equal(haystack, haystack.toLowerCase());
  // A node, a vendor, a backend profile and the address all remain reachable.
  assert.match(haystack, /ultra9/);
  assert.match(haystack, /intel/);
  assert.match(haystack, /sycl/);
  assert.match(haystack, /rpc-xpu-sycl/);
  assert.match(haystack, /llm-serving/);
  assert.match(haystack, /50052/);
  // A device group shared by sibling profiles is searchable, so typing the
  // group finds both the Vulkan and the SYCL entry on the same physical GPU.
  assert.match(haystack, /igpu0/);

  // Missing metadata contributes nothing instead of empty segments, and a
  // groupless entry falls back to its endpoint.
  const bare = rpcWorkerSearchHaystack({ endpoint: 'Worker:50052' });
  assert.equal(bare, 'worker:50052');

  // Blanks are dropped, so no stray double spaces survive.
  const sparse = rpcWorkerSearchHaystack({
    endpoint: 'w:50052', label: '   ', node: '', vendor: null, backend: undefined,
  });
  assert.equal(sparse.includes('  '), false);
  assert.equal(sparse, 'w:50052');
});

test('RPC selection enforces device-group occupancy and live backend drift', () => {
  const {
    rpcWorkerDeviceGroup,
    rpcWorkerHasBackendDrift,
    validateSelectedRpcWorkers,
  } = loadServingUtils();
  const workers = [
    {
      endpoint: 'vk-a:50052', node: 'node-a', deployment_name: 'rpc-vk-a',
      enabled: true, available: true, backend: 'vulkan', device_group: 'gpu-a',
    },
    {
      endpoint: 'sycl-a:50052', node: 'node-a-alt', deployment_name: 'rpc-sycl-a',
      enabled: true, available: true, backend: 'sycl', device_group: 'gpu-a',
    },
    {
      endpoint: 'hip-b:50052', node: 'node-b', deployment_name: 'rpc-hip-b',
      enabled: true, available: false, backend: 'hip', device_group: 'gpu-b',
      device_group_in_use: true, device_group_leased_by: 'vk-b:50052',
    },
    {
      endpoint: 'cuda-c:50052', node: 'node-c', deployment_name: 'rpc-cuda-c',
      enabled: true, available: true, backend: 'cuda', device_group: 'gpu-c',
      backend_drift: true,
      drift_message: "lease declares 'cuda', live label='vulkan'",
    },
    {
      endpoint: 'legacy:50052', node: 'node-l', deployment_name: 'rpc-legacy',
      enabled: true, available: true,
    },
  ];

  // Missing groups fall back to the endpoint, preserving legacy isolation.
  assert.equal(rpcWorkerDeviceGroup(workers[4]), 'legacy:50052');
  assert.equal(rpcWorkerHasBackendDrift({ backend_state: 'drifted' }), true);
  assert.equal(rpcWorkerHasBackendDrift({ backend_state: 'matched' }), false);

  // Two alternatives for one physical GPU cannot be selected together.
  assert.deepEqual(
    validateSelectedRpcWorkers(['vk-a:50052', 'sycl-a:50052'], workers),
    {
      code: 'duplicate_device_group',
      endpoint: 'sycl-a:50052',
      deviceGroup: 'gpu-a',
      owner: 'vk-a:50052',
    },
  );

  // A compute-API group lease by another Profile gives a specific conflict.
  assert.deepEqual(
    validateSelectedRpcWorkers(['hip-b:50052'], workers),
    {
      code: 'device_group_in_use',
      endpoint: 'hip-b:50052',
      deviceGroup: 'gpu-b',
      owner: 'vk-b:50052',
    },
  );

  // Explicit live drift blocks selection with the backend's English evidence.
  assert.deepEqual(
    validateSelectedRpcWorkers(['cuda-c:50052'], workers),
    {
      code: 'backend_drift',
      endpoint: 'cuda-c:50052',
      backend: 'cuda',
      deviceGroup: 'gpu-c',
      driftMessage: "lease declares 'cuda', live label='vulkan'",
    },
  );

  // Legacy entries without computed occupancy/drift remain valid.
  assert.equal(validateSelectedRpcWorkers(['legacy:50052'], workers), null);
});

test('RPC validation enforces presence, the 16-endpoint cap, and URL-free host:port', () => {
  const { validateRpcServers, isValidRpcEndpoint } = loadServingUtils();

  assert.deepEqual(validateRpcServers([], true), { code: 'required' });
  assert.equal(validateRpcServers([], false), null);
  const tooMany = Array.from({ length: 17 }, (_, i) => `worker${i}:50052`);
  assert.deepEqual(validateRpcServers(tooMany, true), { code: 'too_many' });
  assert.deepEqual(
    validateRpcServers(['https://worker:50052'], true),
    { code: 'invalid', endpoint: 'https://worker:50052' },
  );
  assert.equal(isValidRpcEndpoint('worker.local:50052'), true);
  assert.equal(isValidRpcEndpoint('192.0.2.10:50052'), true);
  assert.equal(isValidRpcEndpoint('[2001:db8::10]:50052'), true);
  assert.equal(isValidRpcEndpoint('worker:0'), false);
  assert.equal(isValidRpcEndpoint('worker:70000'), false);
  assert.equal(isValidRpcEndpoint('worker:50052/path'), false);
});

test('endpoint links retain both OpenAI URLs and use the legacy URL only as fallback', () => {
  const { buildEndpointLinks } = loadServingUtils();

  assert.deepEqual(
    buildEndpointLinks('http://forge.example/v1', 'http://isvc.default.svc/v1', 'http://legacy'),
    [
      { kind: 'external', url: 'http://forge.example/v1' },
      { kind: 'cluster', url: 'http://isvc.default.svc/v1' },
    ],
  );
  assert.deepEqual(
    buildEndpointLinks('', 'http://isvc.default.svc/v1', 'http://legacy'),
    [{ kind: 'cluster', url: 'http://isvc.default.svc/v1' }],
  );
  assert.deepEqual(
    buildEndpointLinks('', '', 'http://forge.example'),
    [{ kind: 'service', url: 'http://forge.example' }],
  );
  assert.deepEqual(buildEndpointLinks('', '', ''), []);
});
