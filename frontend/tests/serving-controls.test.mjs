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
  // The GGUF main predictor is CPU-only: stale node pins must not be submitted.
  assert.equal(Object.hasOwn(gguf, 'node'), false);
  assert.deepEqual(gguf, {
    gpu: 'cpu',
    gpu_count: 1,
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
  }, 'llama-rpc');
  assert.deepEqual(ggufAuto.rpc_servers, []);
  assert.equal(ggufAuto.rpc_selection, 'auto');

  const vllm = buildServingDeployOptions({
    gpu: 'cpu', node: 'gpu-a', gpu_count: 2, tensor_parallel_size: 2,
  }, 'vllm');
  assert.equal(vllm.gpu, 'nvidia');
  assert.equal(vllm.node, 'gpu-a');
  assert.equal(vllm.gpu_count, 2);
  assert.equal(vllm.tensor_parallel_size, 2);
  assert.deepEqual(vllm.rpc_servers, []);
  assert.equal(Object.hasOwn(vllm, 'rpc_selection'), false);

  const vision = buildServingDeployOptions({
    gpu: 'intel', gpu_count: 4, max_model_len: 1024,
    tensor_parallel_size: 2, rpc_servers: ['worker:50052'],
  }, 'vision');
  assert.equal(vision.gpu, 'intel');
  assert.equal(vision.gpu_count, 1);
  assert.deepEqual(vision.rpc_servers, []);
  assert.equal(Object.hasOwn(vision, 'max_model_len'), false);
  assert.equal(Object.hasOwn(vision, 'tensor_parallel_size'), false);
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
