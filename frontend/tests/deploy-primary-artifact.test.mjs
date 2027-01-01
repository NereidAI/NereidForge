// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Interaction regression for the deploy dialog's primary-artifact choice.
 *
 * The pure helper tests cannot catch an antd Form wiring mistake, and this
 * decision is entirely about form state: is the single candidate preselected
 * and submitted, is the multiple-candidate case actually required, and does an
 * unchosen deploy leave the field out of the request so the backend keeps the
 * primary recorded at import? This suite renders the real field in jsdom and
 * drives the same submit path the deployment dialog uses.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import Module from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { test } from 'node:test';
import ts from 'typescript';
import { JSDOM } from 'jsdom';

const testFile = fileURLToPath(import.meta.url);
const frontendRoot = path.resolve(path.dirname(testFile), '..');

const dom = new JSDOM('<!doctype html><html><body></body></html>', {
  url: 'http://localhost/',
  pretendToBeVisual: true,
});
const { window } = dom;

globalThis.IS_REACT_ACT_ENVIRONMENT = true;
globalThis.window = window;
globalThis.document = window.document;
Object.defineProperty(globalThis, 'navigator', {
  value: window.navigator,
  configurable: true,
});
for (const key of [
  'DOMRect',
  'Element',
  'Event',
  'HTMLElement',
  'KeyboardEvent',
  'MouseEvent',
  'Node',
  'ShadowRoot',
  'SVGElement',
]) {
  if (!(key in globalThis)) globalThis[key] = window[key];
}
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.requestAnimationFrame = (callback) => setTimeout(callback, 0);
globalThis.cancelAnimationFrame = (handle) => clearTimeout(handle);

window.matchMedia = window.matchMedia || (() => ({
  matches: false,
  media: '',
  onchange: null,
  addListener() {},
  removeListener() {},
  addEventListener() {},
  removeEventListener() {},
  dispatchEvent() {
    return false;
  },
}));
globalThis.matchMedia = window.matchMedia;

class ResizeObserver {
  observe() {}

  unobserve() {}

  disconnect() {}
}
globalThis.ResizeObserver = ResizeObserver;
window.ResizeObserver = ResizeObserver;

const require = Module.createRequire(testFile);
const tsCompilerOptions = {
  module: ts.ModuleKind.CommonJS,
  target: ts.ScriptTarget.ES2020,
  jsx: ts.JsxEmit.ReactJSX,
  esModuleInterop: true,
  allowSyntheticDefaultImports: true,
  skipLibCheck: true,
};

/**
 * compileTypeScript loads the repository's TS/TSX component tree through the
 * same TypeScript transpilation seam used by the other interaction tests.
 * @param module Node module receiving the compiled CommonJS source.
 * @param filename Absolute source filename.
 */
function compileTypeScript(module, filename) {
  const source = readFileSync(filename, 'utf8')
    .replace(/\bimport\.meta\.env\b/g, '({});');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: tsCompilerOptions,
    fileName: filename,
  });
  module._compile(outputText, filename);
}

require.extensions['.ts'] = compileTypeScript;
require.extensions['.tsx'] = compileTypeScript;

/**
 * Primary-artifact rules as the backend catalog publishes them. The GGUF entry
 * mirrors the real registry: every quantization suffix is a primary, while a
 * HuggingFace bundle's only primary is its root config.json.
 */
const GGUF_FORMAT = {
  id: 'gguf',
  label: 'GGUF model',
  extensions: ['.gguf'],
  primary_extensions: ['.gguf'],
  capabilities: ['download', 'deploy'],
  compiled: false,
};

const HUGGINGFACE_FORMAT = {
  id: 'huggingface',
  label: 'HuggingFace model directory',
  extensions: ['.json', '.safetensors', '.bin'],
  primary_extensions: [],
  primary_names: ['config.json'],
  capabilities: ['download', 'deploy'],
  compiled: false,
};

const ORIGINAL_MODULE_LOAD = Module._load;

// The component is required once, so its API boundary is stubbed for the whole
// file: each test swaps the listing (and clears the call log) instead of
// reinstalling the module hook.
let versionFiles = [];
const listingCalls = [];

Module._load = function loadWithApiStub(request, parent, isMain) {
  if (request === '@api/endpoints') {
    return {
      modelApi: {
        getVersionFiles: async (modelId, version) => {
          listingCalls.push({ modelId, version });
          return { data: { files: versionFiles } };
        },
      },
    };
  }
  return ORIGINAL_MODULE_LOAD.call(this, request, parent, isMain);
};

/**
 * setVersionFiles installs the listing the next render will fetch and clears
 * the call log, so a test only states the files it cares about.
 * @param files Listing entries returned by the API boundary.
 */
function setVersionFiles(files) {
  versionFiles = files;
  listingCalls.length = 0;
}

const React = require('react');
const { createRoot } = require('react-dom/client');
const { Form } = require('antd');
const DeployPrimaryFileField = require(
  path.join(frontendRoot, 'src/components/DeployPrimaryFileField.tsx'),
).default;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test.after(() => {
  window.close();
  // React's scheduler owns a MessageChannel whose port can remain referenced
  // after the jsdom tree is unmounted, which would make the Node test runner
  // wait forever despite a completed test. Release that test-only handle.
  for (const handle of process._getActiveHandles()) {
    if (handle.constructor?.name === 'MessagePort') {
      handle.unref?.();
      handle.close?.();
    }
  }
});

/**
 * renderField mounts DeployPrimaryFileField inside the same preserve={false}
 * Form configuration the model deploy dialog uses, and waits for its listing
 * call to settle so the assertion sees the settled state.
 * @param options formatDescriptor and the version identifiers.
 * @returns The container, form reference, submissions, failures, and root.
 */
async function renderField(options) {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const formRef = { current: null };
  const submissions = [];
  const failures = [];
  const root = createRoot(container);

  function Harness() {
    const [form] = Form.useForm();
    React.useEffect(() => {
      formRef.current = form;
    }, [form]);

    return React.createElement(
      Form,
      {
        form,
        preserve: false,
        onFinish: (values) => submissions.push(values),
        onFinishFailed: (submitInfo) => failures.push(submitInfo),
      },
      React.createElement(DeployPrimaryFileField, options),
    );
  }

  await React.act(async () => {
    root.render(React.createElement(Harness));
    await sleep(50);
  });

  return { container, formRef, submissions, failures, root };
}

/**
 * unmount tears down a rendered harness and releases its container.
 * @param rendered Result of renderField.
 */
async function unmount(rendered) {
  await React.act(async () => {
    rendered.root.unmount();
    await sleep(20);
  });
  rendered.container.remove();
}

const QUANTIZATIONS = [
  { name: 'flint-IQ3_XXS.gguf', size: 1024, uri: 'nfs://models/flint-IQ3_XXS.gguf' },
  { name: 'flint-Q4_K_M.gguf', size: 2048, uri: 'nfs://models/flint-Q4_K_M.gguf' },
  { name: 'flint-Q8_0.gguf', size: 4096, uri: 'nfs://models/flint-Q8_0.gguf' },
];

test('a single primary candidate is preselected and submitted without a click', async () => {
  setVersionFiles([{ name: 'config.json', size: 128, uri: 's3://bundle/config.json' }]);

  const rendered = await renderField({
    modelId: 'model-id',
    version: 'llm-v1',
    formatDescriptor: HUGGINGFACE_FORMAT,
  });

  try {
    // HuggingFace bundles carry many files, but config.json is the only entry
    // its format recognizes as a primary, so the choice collapses to one.
    const selects = rendered.container.querySelectorAll('.ant-select');
    assert.equal(selects.length, 1, 'exactly one control is rendered');
    assert.ok(
      selects[0].classList.contains('ant-select-disabled'),
      'a single candidate must not invite the operator to choose',
    );
    assert.equal(
      selects[0].querySelector('input')?.disabled,
      true,
      'the preselected control is not editable',
    );
    assert.match(
      rendered.container.textContent || '',
      /config\.json/,
      'the preselected candidate is visible',
    );

    await React.act(async () => {
      rendered.formRef.current.submit();
      await sleep(120);
    });

    assert.deepEqual(
      rendered.failures,
      [],
      `the form has no validation failures: ${JSON.stringify(rendered.failures, null, 2)}`,
    );
    assert.equal(rendered.submissions.length, 1, 'the form finishes successfully');
    assert.equal(
      rendered.submissions[0]?.primary_file,
      'config.json',
      'the preselected candidate reaches the deploy request',
    );
  } finally {
    await unmount(rendered);
  }
});

test('several quantizations render a required select and submit the chosen one', async () => {
  setVersionFiles(QUANTIZATIONS);

  const rendered = await renderField({
    modelId: 'model-id',
    version: 'gguf-v1',
    formatDescriptor: GGUF_FORMAT,
  });

  try {
    const select = rendered.container.querySelector('.ant-select');
    assert.ok(select, 'the primary-artifact selector is rendered');
    assert.ok(
      !select.classList.contains('ant-select-disabled'),
      'a real choice must stay operable',
    );
    assert.ok(
      rendered.container.querySelector('.ant-form-item-required'),
      'the field is marked required',
    );

    // Submitting without a choice must fail rather than silently deploy the
    // recorded primary.
    await React.act(async () => {
      rendered.formRef.current.submit();
      await sleep(120);
    });

    assert.equal(rendered.submissions.length, 0, 'an unchosen deploy is not submitted');
    assert.equal(rendered.failures.length, 1, 'validation rejects the empty choice');
    const rejected = rendered.failures[0].errorFields ?? [];
    assert.equal(rejected.length, 1, 'only the primary field fails validation');
    assert.equal(rejected[0].name[0], 'primary_file', 'the failing field is the primary');
    assert.ok(rejected[0].errors?.length, 'the failure carries a message');
    assert.equal(
      rendered.formRef.current.getFieldValue('primary_file'),
      undefined,
      'no value is invented for an unchosen field',
    );

    // Choose a quantization the way an operator does: open the dropdown, then
    // click the option. The listing portal is attached to document.body.
    await React.act(async () => {
      select.querySelector('.ant-select-selector').dispatchEvent(
        new window.MouseEvent('mousedown', { bubbles: true, cancelable: true }),
      );
      await sleep(80);
    });

    const option = Array.from(
      document.querySelectorAll('.ant-select-item-option'),
    ).find(item => item.textContent?.includes('flint-Q8_0.gguf'));
    assert.ok(option, 'the quantization option is offered');

    await React.act(async () => {
      option.dispatchEvent(new window.MouseEvent('click', { bubbles: true, cancelable: true }));
      await sleep(80);
    });

    assert.equal(
      rendered.formRef.current.getFieldValue('primary_file'),
      'flint-Q8_0.gguf',
      'the chosen quantization lands in the form',
    );

    await React.act(async () => {
      rendered.formRef.current.submit();
      await sleep(120);
    });

    // The failure recorded above is the only one: choosing satisfies validation.
    assert.equal(rendered.failures.length, 1, 'no second validation failure appears');
    assert.equal(rendered.submissions.length, 1, 'the chosen deploy is submitted');
    assert.equal(
      rendered.submissions[0]?.primary_file,
      'flint-Q8_0.gguf',
      'the operator\'s choice is what the request carries',
    );
  } finally {
    await unmount(rendered);
  }
});

test('a version without a recognized primary offers no field and submits nothing', async () => {
  // The listing carries companions the format cannot serve as a model: a
  // stray quantization-looking name and a converter config.
  setVersionFiles([
    { name: 'README.md', size: 64, uri: 's3://bundle/README.md' },
    { name: 'notes.txt', size: 32, uri: 's3://bundle/notes.txt' },
  ]);

  const rendered = await renderField({
    modelId: 'model-id',
    version: 'legacy-v1',
    formatDescriptor: HUGGINGFACE_FORMAT,
  });

  try {
    assert.equal(
      rendered.container.querySelector('.ant-select'),
      null,
      'no selector is rendered when nothing can be chosen',
    );
    assert.equal(
      rendered.formRef.current.getFieldValue('primary_file'),
      undefined,
      'no form field is registered',
    );

    await React.act(async () => {
      rendered.formRef.current.submit();
      await sleep(120);
    });

    assert.equal(rendered.submissions.length, 1, 'deployment is still possible');
    assert.ok(
      !('primary_file' in rendered.submissions[0]),
      'primary_file stays out of the request so the backend keeps its recorded value',
    );
  } finally {
    await unmount(rendered);
  }
});

test('the listing is scoped to the dialog\'s model and version', async () => {
  setVersionFiles(QUANTIZATIONS);

  const rendered = await renderField({
    modelId: 'model-id',
    version: 'gguf-v1',
    formatDescriptor: GGUF_FORMAT,
  });

  try {
    assert.deepEqual(
      listingCalls,
      [{ modelId: 'model-id', version: 'gguf-v1' }],
      'exactly one listing call, for the version being deployed',
    );
  } finally {
    await unmount(rendered);
  }
});