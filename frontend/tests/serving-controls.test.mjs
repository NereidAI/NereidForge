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
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
  });
  assert.deepEqual(normalizeLlamaCppOptions({
    spec_type: 'ngram-simple',
    spec_draft_n_max: 2,
  }), { spec_type: 'ngram-simple' });
  assert.deepEqual(normalizeLlamaCppOptions({
    cache_type_k: 'q4_0 --evil',
    flash_attn: 'sometimes',
  }), {});

  const gguf = buildServingDeployOptions({
    rpc_servers: ['worker:50052'],
    llama_cpp_options: { parallel: 8, spec_type: 'draft-mtp', spec_draft_n_max: 2 },
  }, 'llama-rpc');
  assert.deepEqual(gguf.llama_cpp_options, {
    parallel: 8,
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
  });
  const vllm = buildServingDeployOptions({
    gpu: 'nvidia',
    llama_cpp_options: { parallel: 8 },
  }, 'vllm');
  assert.equal(Object.hasOwn(vllm, 'llama_cpp_options'), false);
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
