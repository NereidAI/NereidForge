// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

// Verify browser API routes and the write-only import token handling contract.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const entryPoint = fileURLToPath(new URL('../src/api/endpoints.ts', import.meta.url));

/** loadEndpoints compiles endpoint definitions with a recording client. */
const loadEndpoints = (calls) => {
  const record = (method) => (url, ...args) => {
    calls.push({ method, url, args });
    return Promise.resolve({ data: {} });
  };
  const apiClient = {
    get: record('get'), post: record('post'), put: record('put'),
    patch: record('patch'), delete: record('delete'),
  };
  const { outputText } = ts.transpileModule(readFileSync(entryPoint, 'utf8'), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  });
  const module = { exports: {} };
  const require = (id) => {
    if (id === './client') return { __esModule: true, default: apiClient };
    throw new Error(`unexpected runtime import: ${id}`);
  };
  const evaluate = new Function('module', 'exports', 'require', outputText);
  evaluate(module, module.exports, require);
  return module.exports;
};

test('optimization detail uses the registered live-logs route', async () => {
  const calls = [];
  const { optimizationApi } = loadEndpoints(calls);

  await optimizationApi.getLogs('job-opt', { tail: 2000 });

  assert.deepEqual(calls, [{
    method: 'get',
    url: '/optimization/jobs/job-opt/logs',
    args: [{ params: { tail: 2000 } }],
  }]);
});

test('NFS settings tests unsaved mounts and saves the complete root list', async () => {
  const calls = [];
  const { settingsApi } = loadEndpoints(calls);
  const root = {
    id: 'models',
    label: '',
    tenants: ['*'],
    server: 'nfs.example.com',
    export: '/exports/models',
    mount_path: '/mnt/nfs/models',
  };

  await settingsApi.testNfs({
    endpoint: 'nfs.example.com:/exports/models',
    mount_path: '/mnt/nfs/models',
  });
  await settingsApi.updateSystemConfig({ model_nfs_roots: [root] });

  assert.deepEqual(calls[0], {
    method: 'post',
    url: '/system/nfs/test',
    args: [{
      endpoint: 'nfs.example.com:/exports/models',
      mount_path: '/mnt/nfs/models',
    }],
  });
  assert.equal(calls[1].method, 'put');
  assert.equal(calls[1].url, '/system/config');
  assert.deepEqual(calls[1].args[0], { data: { model_nfs_roots: [root] } });
});

test('model trial carries artifact inspection and decoder configuration', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);

  await modelApi.getTrySchema('face', 'v1', 'nested/yunet.onnx');
  const decoderConfig = {
    mode: 'builtin',
    decoder_id: 'yunet',
  };
  const image = new File(['image'], 'lena.jpg', { type: 'image/jpeg' });
  await modelApi.tryVersion('face', 'v1', {
    image,
    conf: 0.4,
    artifactPath: 'nested/yunet.onnx',
    decoderConfig,
    topK: 3,
  });

  assert.equal(calls[0].method, 'get');
  assert.equal(calls[0].url, '/models/face/versions/v1/try/schema?path=nested%2Fyunet.onnx');
  assert.equal(calls[0].args[0].timeout, 200000);
  assert.equal(calls[1].method, 'post');
  assert.equal(calls[1].url, '/models/face/versions/v1/try?path=nested%2Fyunet.onnx');
  const [body, config] = calls[1].args;
  assert.equal(body.get('image'), image);
  assert.equal(body.get('conf'), '0.4');
  assert.equal(body.get('decoder_config'), JSON.stringify(decoderConfig));
  assert.equal(body.get('top_k'), '3');
  assert.equal(config.timeout, 200000);
});

test('model version upload preserves every artifact file and discovers formats', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);
  const xml = new File(['graph'], 'model.xml');
  const bin = new File(['weights'], 'model.bin');
  const metadata = {
    primary_file: 'model.xml',
    runtime_requirements: { openvino: '2026.1' },
  };

  await modelApi.getArtifactFormats();
  await modelApi.createVersion('face', {
    version: 'v2', description: 'IR', files: [xml, bin], metadata,
  });

  assert.deepEqual(
    calls.map(({ method, url }) => ({ method, url })),
    [
      { method: 'get', url: '/models/artifact-formats' },
      { method: 'post', url: '/models/face/versions' },
    ],
  );
  const [body, config] = calls[1].args;
  assert.deepEqual(body.getAll('file'), [xml, bin]);
  assert.equal(body.get('version'), 'v2');
  assert.equal(body.get('description'), 'IR');
  assert.equal(body.get('metadata'), JSON.stringify(metadata));
  assert.equal(config.timeout, 1800000);
});

test('folder upload sends each relative model path as its multipart filename', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);
  const blob = new File(['weights'], ['pytorch_model.bin']);

  await modelApi.createVersion('demo', {
    version: 'hf-v1',
    files: [
      { blob, relativePath: 'weights/pytorch_model.bin' },
      { blob: new File(['{}'], ['config.json']), relativePath: 'config.json' },
    ],
    metadata: { artifact_format: 'huggingface' },
  });

  const [body] = calls[0].args;
  const files = body.getAll('file');
  assert.equal(files[0].name, 'weights/pytorch_model.bin');
  assert.equal(files[1].name, 'config.json');
});

test('publication uses the stable version ID and pool queries carry provenance filters', async () => {
  const calls = [];
  const { modelApi, baseModelPoolApi } = loadEndpoints(calls);

  await modelApi.publishVersionToBasePool('mv / 1', {
    status: 'production', description: 'validated',
  });
  await modelApi.publishVersionToBasePool('mv-2');
  await modelApi.unpublishVersionFromBasePool('mv / 1');
  await baseModelPoolApi.list({
    kind: 'llm', source: 'model-version', page: 2, page_size: 10,
  });

  assert.equal(calls[0].method, 'put');
  assert.equal(calls[0].url, '/model-versions/mv%20%2F%201/base-publication');
  assert.deepEqual(calls[0].args[0], {
    status: 'production', description: 'validated',
  });
  assert.equal(calls[1].url, '/model-versions/mv-2/base-publication');
  assert.deepEqual(calls[1].args[0], {});
  assert.equal(calls[2].method, 'delete');
  assert.equal(calls[2].url, '/model-versions/mv%20%2F%201/base-publication');
  assert.deepEqual(calls[3], {
    method: 'get',
    url: '/base-model-pool',
    args: [{ params: {
      kind: 'llm', source: 'model-version', page: 2, page_size: 10,
    } }],
  });
});

test('remote model import previews first and creates with the resolved revision', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);
  const previewRequest = {
    source: 'huggingface',
    repo_id: 'owner/model',
    revision: 'main',
    token: 'write-only-token',
    artifact_format: 'gguf',
  };

  await modelApi.previewVersionImport('demo', previewRequest);
  await modelApi.createVersionImport('demo', {
    ...previewRequest,
    revision: '0123456789abcdef0123456789abcdef01234567',
    version: 'gguf-v1',
    description: 'imported',
    metadata: { framework: 'transformers', task_type: 'text-generation' },
  });

  assert.equal(calls[0].method, 'post');
  assert.equal(calls[0].url, '/models/demo/version-imports/preview');
  assert.deepEqual(calls[0].args[0], previewRequest);
  assert.equal(calls[0].args[1].timeout, 300000);
  assert.equal(calls[1].method, 'post');
  assert.equal(calls[1].url, '/models/demo/version-imports');
  assert.equal(calls[1].args[0].revision, '0123456789abcdef0123456789abcdef01234567');
  assert.equal(calls[1].args[0].version, 'gguf-v1');
  assert.equal(calls[1].args[0].token, 'write-only-token');
  assert.equal(Object.hasOwn(calls[1].args[0].metadata, 'token'), false);
});

test('remote import submission does not log or persist the Hub token outside the request', () => {
  const pageSource = readFileSync(
    fileURLToPath(new URL('../src/pages/Models.tsx', import.meta.url)),
    'utf8',
  );
  const start = pageSource.indexOf('const handleRemoteImport');
  const end = pageSource.indexOf('// Manually upload one file', start);
  assert.notEqual(start, -1);
  assert.notEqual(end, -1);
  const handler = pageSource.slice(start, end);

  assert.doesNotMatch(handler, /console\.(?:log|error|warn|info|debug)/);
  assert.doesNotMatch(handler, /localStorage|sessionStorage/);
  assert.doesNotMatch(handler, /metadata\s*:\s*\{[^}]*token/s);

  const createCall = handler.indexOf('await modelApi.createVersionImport');
  const staleGuard = handler.indexOf('if (!isCurrentSession()) return;', createCall);
  assert.notEqual(createCall, -1);
  assert.notEqual(staleGuard, -1);
  assert.ok(staleGuard < handler.indexOf('closeUploadModal()', createCall));
  assert.ok(staleGuard < handler.indexOf('pollImportTask(', createCall));
});

test('switching any import source clears the previous provider token', () => {
  const pageSource = readFileSync(
    fileURLToPath(new URL('../src/pages/Models.tsx', import.meta.url)),
    'utf8',
  );
  const start = pageSource.indexOf('name="import_source"');
  const end = pageSource.indexOf('name="version"', start);
  const sourceSelect = pageSource.slice(start, end);

  assert.notEqual(start, -1);
  assert.notEqual(end, -1);
  assert.match(sourceSelect, /onChange=\{\(\) => \{/);
  assert.match(sourceSelect, /uploadForm\.setFieldValue\('import_token', ''\)/);
  assert.doesNotMatch(sourceSelect, /if \(source ===/);
});

test('GGUF deploy payload carries RPC endpoints and omits tensor parallelism', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);

  await modelApi.deploy('demo', 'gguf-v1', 'kserve', {
    runtime_type: 'kserve-llama-cpp-rpc',
    gpu: 'cpu',
    gpu_count: 1,
    cpu_request: '8',
    memory_request: '32Gi',
    max_model_len: 8192,
    llama_cpp_options: {
      parallel: 8,
      threads: 12,
      ubatch_size: 256,
      cache_type_k: 'q8_0',
      cache_type_v: 'q4_0',
      flash_attn: 'off',
      spec_type: 'draft-mtp',
      spec_draft_n_max: 2,
    },
    rpc_selection: 'manual',
    rpc_servers: ['worker.local:50052', '[2001:db8::10]:50052'],
  });

  const [body] = calls[0].args;
  assert.equal(body.runtime_type, 'kserve-llama-cpp-rpc');
  assert.equal(body.gpu, 'cpu');
  assert.equal(body.gpu_count, 1);
  assert.equal(body.cpu_request, '8');
  assert.equal(body.memory_request, '32Gi');
  assert.equal(body.max_model_len, 8192);
  assert.deepEqual(body.llama_cpp_options, {
    parallel: 8,
    threads: 12,
    ubatch_size: 256,
    cache_type_k: 'q8_0',
    cache_type_v: 'q4_0',
    flash_attn: 'off',
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
  });
  assert.equal(body.rpc_selection, 'manual');
  assert.deepEqual(body.rpc_servers, [
    'worker.local:50052',
    '[2001:db8::10]:50052',
  ]);
  // The accelerator stack is an attribute of the selected Worker, so the
  // deploy request must never carry a deploy-time backend selector — even one
  // a caller tried to smuggle in through the options bag.
  assert.equal(Object.hasOwn(body, 'rpc_backend'), false);
  assert.equal(Object.hasOwn(body, 'tensor_parallel_size'), false);
});

test('vLLM deploy payload keeps TP and sends an empty RPC array', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);

  await modelApi.deploy('demo', 'hf-v1', 'kserve', {
    runtime_type: 'kserve-vllm',
    gpu: 'nvidia',
    gpu_count: 2,
    tensor_parallel_size: 2,
    max_model_len: 32768,
  });

  const [body] = calls[0].args;
  assert.equal(body.tensor_parallel_size, 2);
  assert.equal(body.max_model_len, 32768);
  assert.deepEqual(body.rpc_servers, []);
  // No backend filter was supplied, so the key stays absent from the wire.
  assert.equal(Object.hasOwn(body, 'rpc_backend'), false);
});

test('model and version deletion use the super-admin-protected registry routes', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);

  await modelApi.deleteVersion('face', '2021dec');
  await modelApi.delete('face');

  assert.deepEqual(calls, [
    { method: 'delete', url: '/models/face/versions/2021dec', args: [] },
    { method: 'delete', url: '/models/face', args: [] },
  ]);
});

test('FP32 edge packages use the read-only list and byte-download routes', async () => {
  const calls = [];
  const { modelApi } = loadEndpoints(calls);

  await modelApi.listPackages('face', '2021dec');
  await modelApi.downloadPackage('face', '2021dec', 'fp32');

  assert.deepEqual(calls, [
    { method: 'get', url: '/models/face/versions/2021dec/packages', args: [] },
    {
      method: 'get',
      url: '/models/face/versions/2021dec/package',
      args: [{ params: { precision: 'fp32' }, responseType: 'blob' }],
    },
  ]);
});

test('model-scoped UI calls never put display names into the model path', () => {
  const files = ['Models.tsx', 'Deployments.tsx'].map((name) => ({
    name,
    path: fileURLToPath(new URL(`../src/pages/${name}`, import.meta.url)),
  }));
  files.push({
    name: 'TryModelModal.tsx',
    path: fileURLToPath(new URL('../src/components/TryModelModal.tsx', import.meta.url)),
  }, {
    name: 'EdgePackageModal.tsx',
    path: fileURLToPath(new URL('../src/components/EdgePackageModal.tsx', import.meta.url)),
  });
  const modelMethods = new Set([
    'get', 'update', 'delete', 'deleteVersion', 'getVersions', 'getVersion',
    'getVersionFiles', 'getTrySchema', 'tryVersion', 'createVersion',
    'previewVersionImport', 'createVersionImport', 'deploy', 'undeploy',
    'servingStatus', 'listPackages', 'downloadPackage',
  ]);
  const violations = [];

  for (const file of files) {
    const sourceText = readFileSync(file.path, 'utf8');
    const source = ts.createSourceFile(
      file.name, sourceText, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX,
    );
    const visit = (node) => {
      if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)
        && ts.isIdentifier(node.expression.expression)
        && node.expression.expression.text === 'modelApi'
        && modelMethods.has(node.expression.name.text) && node.arguments.length > 0) {
        const firstArgument = node.arguments[0].getText(source);
        if (/\.name\b|\bmodelName\b|\bmodel_name\b/.test(firstArgument)) {
          violations.push(`${file.name}:${node.getStart(source)} ${node.expression.name.text}(${firstArgument})`);
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(source);
    if (file.name === 'Models.tsx'
      && /\/api\/v1\/models\/\$\{modelName\}/.test(sourceText)) {
      violations.push('Models.tsx artifact download uses modelName in the URL');
    }
  }

  assert.deepEqual(violations, []);
});

test('training data routes use the registered backend paths', async () => {
  const calls = [];
  const { imageApi, settingsApi } = loadEndpoints(calls);

  await imageApi.capabilities();
  await settingsApi.getGpuCapacity();

  assert.deepEqual(
    calls.map(({ method, url }) => ({ method, url })),
    [
      { method: 'get', url: '/capabilities' },
      { method: 'get', url: '/gpu-capacity' },
    ],
  );
});
