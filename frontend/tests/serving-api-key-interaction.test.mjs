// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Component interaction regression for the opt-in llama.cpp API-key switch.
 *
 * The pure helper tests cover key generation and payload normalization, but
 * they cannot catch an antd Form watch/conditional-field mount deadlock. This
 * suite renders the real shared fields component in jsdom and drives the same
 * click-to-enable/submit path used by the deployment dialogs.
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
 * same TypeScript transpilation seam used by the pure helper tests.
 * @param module Node module receiving the compiled CommonJS source.
 * @param filename Absolute source filename.
 */
function compileTypeScript(module, filename) {
  const source = readFileSync(filename, 'utf8')
    // The component tree only reads Vite environment metadata in the API
    // client; Node's CommonJS loader cannot parse import.meta there.
    .replace(/\bimport\.meta\.env\b/g, '({})');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: tsCompilerOptions,
    fileName: filename,
  });
  module._compile(outputText, filename);
}

require.extensions['.ts'] = compileTypeScript;
require.extensions['.tsx'] = compileTypeScript;

const originalModuleLoad = Module._load;
Module._load = function loadWithApiStub(request, parent, isMain) {
  // ServingCapacityFields only calls the version-file API from an effect that
  // is inactive for this GGUF switch test. Replace the network boundary with
  // an in-memory module so the test stays hermetic and has no axios/store side
  // effects.
  if (request === '@api/endpoints') {
    return {
      modelApi: {
        getVersionFiles: async () => ({ data: { files: [] } }),
      },
    };
  }
  return originalModuleLoad.call(this, request, parent, isMain);
};

const React = require('react');
const { createRoot } = require('react-dom/client');
const { Form } = require('antd');
const ServingCapacityFields = require(
  path.join(frontendRoot, 'src/components/ServingCapacityFields.tsx'),
).default;

const apiKeyPattern = /^nf-[0-9a-f]{32}$/;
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
 * renderFields mounts ServingCapacityFields inside the same preserve={false}
 * Form configuration used by the model and deployment pages.
 * @returns the container, form reference, submitted values, failures, and root.
 */
async function renderFields() {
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
        initialValues: {
          rpc_servers: ['rpc-worker.example:50052'],
        },
        onFinish: (values) => submissions.push(values),
        onFinishFailed: (submitInfo) => failures.push(submitInfo),
      },
      React.createElement(ServingCapacityFields, {
        mode: 'llama-rpc',
        modelId: '',
        version: '',
      }),
    );
  }

  await React.act(async () => {
    root.render(React.createElement(Harness));
    await sleep(50);
  });

  return { container, formRef, submissions, failures, root };
}

test('clicking the API-key switch mounts the generated secret and submits it', async () => {
  const { container, formRef, submissions, failures, root } = await renderFields();

  try {
    const collapseHeader = container.querySelector('.ant-collapse-header');
    assert.ok(collapseHeader, 'the llama.cpp advanced panel is rendered');

    await React.act(async () => {
      collapseHeader.dispatchEvent(new window.MouseEvent('click', {
        bubbles: true,
        cancelable: true,
      }));
      await sleep(80);
    });

    const initialSwitch = container.querySelector('button[role="switch"]');
    assert.ok(initialSwitch, 'the API-key switch is rendered');
    assert.equal(initialSwitch.getAttribute('aria-checked'), 'false');

    await React.act(async () => {
      initialSwitch.dispatchEvent(new window.MouseEvent('click', {
        bubbles: true,
        cancelable: true,
      }));
      await sleep(120);
    });

    const enabledSwitch = container.querySelector('button[role="switch"]');
    assert.ok(enabledSwitch, 'the switch remains mounted after the click');
    assert.equal(
      enabledSwitch.getAttribute('aria-checked'),
      'true',
      'the switch must reflect the generated key instead of snapping back off',
    );

    const secretInput = container.querySelector('input[type="password"]');
    assert.ok(secretInput, 'the generated API-key field is mounted');
    assert.match(secretInput.value, apiKeyPattern);

    await React.act(async () => {
      formRef.current.submit();
      await sleep(120);
    });

    assert.deepEqual(
      failures,
      [],
      `the form has no validation failures: ${JSON.stringify(failures, null, 2)}`,
    );
    assert.equal(submissions.length, 1, 'the form finishes successfully');
    assert.match(
      submissions[0]?.llama_cpp_options?.api_key || '',
      apiKeyPattern,
      'the generated key is registered with the form and submitted',
    );
  } finally {
    await React.act(async () => {
      root.unmount();
      await sleep(20);
    });
    container.remove();
  }
});
