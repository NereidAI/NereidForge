// Copyright (C) 2026 YIQISOFT
// SPDX-License-Identifier: Apache-2.0

// Verify API validation errors are reduced to render-safe, secret-free text.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import ts from 'typescript';

const entryPoint = new URL('../src/utils/apiErrors.ts', import.meta.url);
const { outputText } = ts.transpileModule(readFileSync(entryPoint, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
});
const module = { exports: {} };
new Function('module', 'exports', outputText)(module, module.exports);
const { apiErrorMessage, primaryCandidatesFromError } = module.exports;

test('FastAPI validation detail becomes text without echoing submitted input', () => {
  const error = {
    response: {
      data: {
        detail: [
          {
            type: 'too_short',
            loc: ['body', 'version'],
            msg: 'String should have at least 1 character',
            input: '',
          },
          {
            type: 'literal_error',
            loc: ['body', 'source'],
            msg: 'Input should be a valid source',
            input: 'hf_private_token',
          },
        ],
      },
    },
  };

  const message = apiErrorMessage(error, 'fallback');
  assert.equal(
    message,
    'String should have at least 1 character; Input should be a valid source',
  );
  assert.equal(message.includes('hf_private_token'), false);
});

test('string detail and message remain supported with a localized fallback', () => {
  assert.equal(apiErrorMessage({ response: { data: { detail: 'Bad model' } } }, 'x'), 'Bad model');
  assert.equal(apiErrorMessage({ response: { data: { message: 'Bad service' } } }, 'x'), 'Bad service');
  assert.equal(apiErrorMessage({ response: { data: { detail: { input: 'secret' } } } }, 'Fallback'), 'Fallback');
  assert.equal(apiErrorMessage(null, 'Fallback'), 'Fallback');
});

test('ambiguous-primary candidates accept only non-empty relative path strings', () => {
  const error = {
    response: {
      data: {
        detail: 'multiple primary artifacts found',
        primary_candidates: ['q4/model.gguf', '', null, 42, 'q8/model.gguf'],
      },
    },
  };
  assert.deepEqual(primaryCandidatesFromError(error), ['q4/model.gguf', 'q8/model.gguf']);
  assert.deepEqual(primaryCandidatesFromError({ response: { data: {} } }), []);
});
