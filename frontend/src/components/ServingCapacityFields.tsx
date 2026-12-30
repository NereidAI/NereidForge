// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Customer-selected compute controls shared by the model and deployment pages.
 *
 * Values are optional for legacy CV runtimes and explicit for LLM serving.
 * They describe one predictor pod. Predictor placement is always explicit:
 * automatic scheduling, one hard-pinned node, a candidate-node list, or (for
 * llama.cpp RPC only) colocation with the selected managed Worker node. vLLM
 * GPU count and tensor parallelism must fit on a single node. llama.cpp RPC
 * keeps the main predictor on CPU while accelerators belong to existing RPC
 * Workers. Directory entries may opt into scale-only lifecycle bindings;
 * otherwise they remain user-managed external endpoints.
 */

import React, { useEffect, useState } from 'react';
import { Alert, AutoComplete, Button, Col, Collapse, Form, Input, InputNumber, message, Modal, Radio, Row, Select, Space, Switch, Typography } from 'antd';
import { CopyOutlined, ReloadOutlined } from '@ant-design/icons';
import { useTranslation } from 'react-i18next';
import type { ComputeResource, GgufSpecHint, RpcWorkerDirectoryEntry } from '@api/endpoints';
import type { ModelVersionFile } from '../types/api';
import { modelApi } from '@api/endpoints';
import { formatBytes } from '../utils/format';
import {
  DRAFT_MODEL_SPEC_TYPES,
  DRAFT_N_MAX_SPEC_TYPES,
  LLAMA_CPP_CACHE_TYPES,
  LLAMA_CPP_FLASH_ATTN_MODES,
  LLAMA_CPP_SPEC_TYPES,
  VLLM_DISTRIBUTED_BACKEND_VALUES,
  VLLM_DTYPE_VALUES,
  VLLM_KV_CACHE_DTYPE_VALUES,
  VLLM_QUANTIZATION_VALUES,
  ServingMode,
  defaultRpcSelectionForWorkers,
  generateLlamaApiKey,
  isEnabledManagedRpcWorker,
  isSelectableManagedRpcWorker,
  validateRpcServers,
  validateSelectedRpcWorkers,
} from '../utils/serving';
import type { LlamaCppSpecType } from '../utils/serving';

/**
 * showDeployWarnings keeps non-fatal backend capacity warnings visible after
 * the deployment dialog closes instead of discarding them with the form.
 */
export const showDeployWarnings = (
  warnings: string[] | undefined,
  title: string,
  translate: (key: string) => string,
): void => {
  if (!warnings?.length) return;
  const warningText = (warning: string): string => {
    if (warning === 'vllm_vram_fit_not_verified') {
      return translate('pages.models.deployWarningVllmFit');
    }
    // Preserve forward-compatible warnings emitted by a newer backend.
    return warning;
  };
  Modal.warning({
    title,
    width: 640,
    content: (
      <ul style={{ paddingLeft: 20, marginBottom: 0 }}>
        {warnings.map(warning => <li key={warning}>{warningText(warning)}</li>)}
      </ul>
    ),
  });
};

interface ServingCapacityFieldsProps {
  /** Artifact family that determines GPU, TP, context, and RPC controls. */
  mode?: ServingMode;
  /** Complete registered bundle size used in the vLLM fit warning. */
  modelSizeBytes?: number | string;
  /** Ready nodes and allocatable capacity returned by compute discovery. */
  computeResources?: ComputeResource[];
  /** Administrator-maintained external RPC endpoint suggestions. */
  rpcWorkers?: RpcWorkerDirectoryEntry[];
  /** Registry model id used to list this version's files for the drafter picker. */
  modelId?: string;
  /** Version whose file listing feeds the drafter GGUF dropdown. */
  version?: string;
}

/** ServingCapacityFields renders shared node, CPU, memory, context, TP, and RPC controls. */
const ServingCapacityFields: React.FC<ServingCapacityFieldsProps> = ({
  mode = 'vision',
  modelSizeBytes = 0,
  computeResources = [],
  rpcWorkers = [],
  modelId = '',
  version = '',
}) => {
  const { t } = useTranslation();
  const form = Form.useFormInstance();
  const gpuCount = Form.useWatch('gpu_count', form) || 1;
  const selectedGpu = Form.useWatch('gpu', form) || 'cpu';
  // Version changes reset resource fields in the parent. Watch the version so
  // the defaults are refilled even when two consecutive versions share a mode.
  const selectedVersion = Form.useWatch('version', form);
  const enabledManagedRpcWorkers = rpcWorkers.filter(isEnabledManagedRpcWorker);
  const selectableManagedRpcWorkers = rpcWorkers.filter(isSelectableManagedRpcWorker);
  const hasManagedRpcWorker = selectableManagedRpcWorkers.length > 0;
  const defaultRpcSelection = defaultRpcSelectionForWorkers(rpcWorkers);
  const rpcSelection = Form.useWatch('rpc_selection', form) || defaultRpcSelection;
  const llamaSpecType = Form.useWatch(
    ['llama_cpp_options', 'spec_type'], form,
  ) as LlamaCppSpecType | undefined;
  // Opt-in llama.cpp API-key switch. Checked state is derived from the nested
  // form value so reset/prefill keeps the form as the single source of truth:
  // a non-empty generated key means enabled. Enabling always mints a fresh
  // strong key in the browser; disabling clears the nested field so a stale
  // secret can never be submitted with an otherwise unauthenticated deploy.
  const llamaApiKey = Form.useWatch(
    ['llama_cpp_options', 'api_key'], form,
  ) as string | undefined;
  const llamaApiKeyEnabled = typeof llamaApiKey === 'string' && llamaApiKey.length > 0;
  const setLlamaApiKeyEnabled = (enabled: boolean) => {
    form.setFieldValue(
      ['llama_cpp_options', 'api_key'],
      enabled ? generateLlamaApiKey() : undefined,
    );
  };
  const regenerateLlamaApiKey = () => {
    form.setFieldValue(['llama_cpp_options', 'api_key'], generateLlamaApiKey());
  };
  const copyLlamaApiKey = async () => {
    const value = String(form.getFieldValue(['llama_cpp_options', 'api_key']) || '');
    if (!value) return;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(value);
      } else {
        // Plain-HTTP contexts may not expose navigator.clipboard; fall back to
        // a hidden textarea + execCommand, matching the ML Backend copy control.
        const textarea = document.createElement('textarea');
        textarea.value = value;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
      }
      message.success(t('common.copied'));
    } catch {
      message.error(t('common.copyFailed'));
    }
  };
  // Drafter GGUF candidates for external-draft spec types come from the
  // version's own file listing. Only top-level .gguf names are offered: the
  // backend rejects any value containing '/', '\' or '..', so nested files
  // would be unusable even if listed.
  const [draftFiles, setDraftFiles] = useState<ModelVersionFile[] | null>(null);
  const [draftFilesFailed, setDraftFilesFailed] = useState(false);
  useEffect(() => {
    if (mode !== 'llama-rpc' || !modelId || !version) {
      setDraftFiles(null);
      setDraftFilesFailed(false);
      return;
    }
    let alive = true;
    setDraftFiles(null);
    setDraftFilesFailed(false);
    modelApi.getVersionFiles(modelId, version)
      .then((res) => { if (alive) setDraftFiles(res.data.files || []); })
      .catch(() => { if (alive) setDraftFilesFailed(true); });
    return () => { alive = false; };
  }, [mode, modelId, version]);
  // GGUF MTP auto-detection: the backend probe reads only the artifact's header
  // and tensor names. A positive result pre-selects draft-mtp (which reuses the
  // target's own heads and needs no drafter file) unless the operator already
  // chose a spec type; any probe failure keeps the manual choice intact.
  const [specHint, setSpecHint] = useState<GgufSpecHint | null>(null);
  useEffect(() => {
    if (mode !== 'llama-rpc' || !modelId || !version) {
      setSpecHint(null);
      return;
    }
    let alive = true;
    setSpecHint(null);
    modelApi.getGgufSpecHint(modelId, version)
      .then((res) => {
        if (!alive) return;
        setSpecHint(res.data);
        const current = form.getFieldValue(['llama_cpp_options', 'spec_type']);
        if (res.data.available && res.data.has_mtp && !current) {
          form.setFieldValue(['llama_cpp_options', 'spec_type'], 'draft-mtp');
        }
      })
      .catch(() => { if (alive) setSpecHint(null); });
    return () => { alive = false; };
  }, [mode, modelId, version, form]);
  // Preset guidance shown under the spec selector: MTP heads win outright,
  // then DFlash2 for code/math with a matching drafter, then ngram-mod as the
  // universal fallback.
  const specHintAlert = specHint && specHint.available
    ? specHint.has_mtp
      ? t('pages.models.llamaSpecHintMtpFound')
      : t('pages.models.llamaSpecHintNoMtp')
    : null;
  const draftFileOptions = (draftFiles || [])
    .map(file => file.name)
    .filter(name => /\.gguf$/i.test(name) && !name.includes('/'))
    .sort()
    .map(name => ({ value: name, label: name }));
  const rpcServerValues = Form.useWatch('rpc_servers', form);
  const selectedRpcServers = Array.isArray(rpcServerValues)
    ? rpcServerValues.map(item => String(item ?? '').trim()).filter(Boolean)
    : [];
  const placementMode = Form.useWatch('placement_mode', form) || 'auto';
  const isVllm = mode === 'vllm';
  const isLlamaRpc = mode === 'llama-rpc';
  const isLlm = isVllm || isLlamaRpc;
  // Only GPU predictors and the CPU-only llama.cpp RPC predictor accept an
  // explicit placement constraint; plain CPU vision deployments stay automatic.
  const supportsPlacement = isLlamaRpc || (!isLlamaRpc && selectedGpu !== 'cpu');
  const gpuNodeOptions = (computeResources.find(r => r.device === selectedGpu)?.nodes || [])
    .map(n => ({
      value: n.node,
      label: `${n.node} · ${n.count} ${t('pages.models.allocatableDevices')}${n.gpu_model ? ` (${n.gpu_model})` : ''}`,
    }));
  const knownNodeNames = Array.from(new Set([
    ...computeResources.flatMap(r => (r.nodes || []).map(n => n.node)),
    ...rpcWorkers.map(worker => worker.node || ''),
  ].filter(Boolean))).sort();
  const knownNodeOptions = knownNodeNames.map(name => ({ value: name, label: name }));
  const workerNodeByEndpoint = new Map(
    selectableManagedRpcWorkers.map(worker => [
      worker.endpoint,
      String(worker.node || '').trim(),
    ]),
  );
  const selectedWorkerNodes = new Set(
    selectedRpcServers
      .map(endpoint => workerNodeByEndpoint.get(endpoint))
      .filter((node): node is string => Boolean(node)),
  );
  const managedWorkerOptions = enabledManagedRpcWorkers.map(worker => {
    const node = String(worker.node || '').trim();
    const inUse = Boolean(worker.in_use) || worker.available === false;
    const selected = selectedRpcServers.includes(worker.endpoint);
    const nodeTaken = Boolean(node) && selectedWorkerNodes.has(node) && !selected;
    const details = [
      node
        ? `${t('pages.models.rpcWorkerNode')}: ${node}`
        : t('pages.models.rpcWorkerMissingNode'),
      worker.label || worker.endpoint,
      worker.label ? worker.endpoint : '',
    ].filter(Boolean).join(' · ');
    const suffix = inUse
      ? ` (${t('pages.models.rpcWorkerInUse')})`
      : (!node
        ? ` (${t('pages.models.rpcWorkerMissingNode')})`
        : (nodeTaken ? ` (${t('pages.models.rpcWorkerNodeTaken')})` : ''));
    return {
      value: worker.endpoint,
      label: `${details}${suffix}`,
      disabled: !selected && (!node || inUse || nodeTaken),
    };
  });
  const nodeOptions = isLlamaRpc ? knownNodeOptions : gpuNodeOptions;
  const placementOptions = [
    { value: 'auto', label: t('pages.models.placementAuto') },
    { value: 'node', label: t('pages.models.placementNode') },
    { value: 'nodes', label: t('pages.models.placementNodes') },
    ...(isLlamaRpc
      ? [{ value: 'colocate', label: t('pages.models.placementColocate') }]
      : []),
  ];
  const placementHint = placementMode === 'node'
    ? t('pages.models.placementNodeHint')
    : placementMode === 'nodes'
      ? t('pages.models.placementNodesHint')
      : placementMode === 'colocate'
        ? t('pages.models.placementColocateHint')
        : t('pages.models.predictorPlacementHint');
  const llamaIntegerRules = (minimum: number, maximum: number) => [{
    type: 'integer' as const,
    min: minimum,
    max: maximum,
    message: t('pages.models.llamaOptionIntegerError', { minimum, maximum }),
  }];
  // vLLM knobs share the same integer-shape rules but report their own message
  // so an operator never sees a llama.cpp label on a vLLM field.
  const vllmIntegerRules = (minimum: number, maximum: number) => [{
    type: 'integer' as const,
    min: minimum,
    max: maximum,
    message: t('pages.models.vllmOptionIntegerError', { minimum, maximum }),
  }];
  const enumOptions = (values: readonly string[], labels: Record<string, string>) => (
    values.map(value => ({ value, label: labels[value] || value }))
  );

  useEffect(() => {
    if (!isLlm) {
      form.setFieldValue('max_model_len', undefined);
    }
    if (!isVllm) {
      form.setFieldValue('tensor_parallel_size', undefined);
      // vLLM engine settings belong to the vLLM runtime only; leaving stale
      // values behind would submit vllm_options for a different runtime, which
      // the backend rejects with HTTP 400.
      form.setFieldValue('vllm_options', undefined);
    }
    if (!isLlamaRpc) {
      form.setFieldValue('rpc_servers', undefined);
      form.setFieldValue('rpc_selection', undefined);
      form.setFieldValue('rpc_worker_nodes', undefined);
      form.setFieldValue('llama_cpp_options', undefined);
      form.setFieldValue('colocate_predictor', false);
    }
    if (!supportsPlacement) {
      form.setFieldValue('placement_mode', undefined);
      form.setFieldValue('node', undefined);
      form.setFieldValue('nodes', undefined);
      form.setFieldValue('colocate_predictor', false);
    } else {
      const currentPlacement = form.getFieldValue('placement_mode');
      if (!currentPlacement || (currentPlacement === 'colocate' && !isLlamaRpc)) {
        form.setFieldValue('placement_mode', 'auto');
      }
    }
    if (!isLlm) return;

    if (isLlamaRpc) {
      const currentRpcSelection = form.getFieldValue('rpc_selection');
      if (!currentRpcSelection || currentRpcSelection === 'auto') {
        form.setFieldValue('rpc_selection', defaultRpcSelection);
      }
      if (!hasManagedRpcWorker
          && form.getFieldValue('rpc_selection') === 'selected') {
        form.setFieldValue('rpc_selection', 'manual');
      }
    }
    // These are visible defaults, not merely placeholders. Only fill an empty
    // field so an operator's explicit quantity survives unrelated rerenders.
    if (!form.getFieldValue('cpu_request')) form.setFieldValue('cpu_request', '8');
    if (!form.getFieldValue('memory_request')) {
      form.setFieldValue('memory_request', isLlamaRpc ? '16Gi' : '32Gi');
    }
    if (isVllm && !form.getFieldValue('gpu_count')) form.setFieldValue('gpu_count', 1);
  }, [
    defaultRpcSelection,
    form,
    hasManagedRpcWorker,
    isLlamaRpc,
    isLlm,
    isVllm,
    selectedGpu,
    selectedVersion,
    supportsPlacement,
  ]);

  return (
    <>
      {isVllm && (
        <Alert
          type="warning"
          showIcon
          style={{ marginBottom: 16 }}
          message={t('pages.models.llmResourceFitWarning', {
            size: formatBytes(modelSizeBytes),
            count: gpuCount,
          })}
        />
      )}
      {isLlamaRpc && (
        <Alert
          type="warning"
          showIcon
          style={{ marginBottom: 16 }}
          message={t('pages.models.llamaRpcHint')}
        />
      )}
      {supportsPlacement && (
        <>
          <Form.Item name="colocate_predictor" hidden valuePropName="checked">
            <input type="checkbox" />
          </Form.Item>
          <Form.Item
            name="placement_mode"
            label={t('pages.models.predictorPlacement')}
            extra={placementHint}
            initialValue="auto"
          >
            <Radio.Group
              optionType="button"
              buttonStyle="solid"
              onChange={(event) => {
                const next = String(event.target.value || 'auto');
                if (next !== 'node') form.setFieldValue('node', undefined);
                if (next !== 'nodes') form.setFieldValue('nodes', undefined);
                form.setFieldValue('colocate_predictor', next === 'colocate');
              }}
            >
              {placementOptions.map(option => (
                <Radio.Button key={option.value} value={option.value}>
                  {option.label}
                </Radio.Button>
              ))}
            </Radio.Group>
          </Form.Item>
          {placementMode === 'node' && (
            isLlamaRpc ? (
              <Form.Item
                name="node"
                label={t('pages.models.nodePlacement')}
                extra={t('pages.models.placementNodeHint')}
                rules={[{ required: true, message: t('pages.models.singleNodeRequired') }]}
              >
                <AutoComplete
                  options={nodeOptions}
                  placeholder={t('pages.models.nodePlaceholder')}
                  filterOption={(input, option) => (
                    String(option?.value || '').toLowerCase().includes(input.toLowerCase())
                  )}
                />
              </Form.Item>
            ) : (
              <Form.Item
                name="node"
                label={t('pages.models.nodePlacement')}
                extra={t('pages.models.placementNodeHint')}
                rules={[{ required: true, message: t('pages.models.singleNodeRequired') }]}
              >
                <Select
                  showSearch
                  optionFilterProp="label"
                  options={nodeOptions}
                  placeholder={t('pages.models.nodePlaceholder')}
                />
              </Form.Item>
            )
          )}
          {placementMode === 'nodes' && (
            <Form.Item
              name="nodes"
              label={t('pages.models.placementNodes')}
              extra={t('pages.models.placementNodesHint')}
              rules={[
                {
                  validator(_rule, value) {
                    const entries = Array.isArray(value)
                      ? value.map(item => String(item ?? '').trim()).filter(Boolean)
                      : [];
                    if (!entries.length) {
                      return Promise.reject(new Error(t('pages.models.candidateNodesRequired')));
                    }
                    if (entries.length > 16) {
                      return Promise.reject(new Error(t('pages.models.candidateNodesTooMany')));
                    }
                    return Promise.resolve();
                  },
                },
              ]}
            >
              <Select
                mode="tags"
                options={nodeOptions}
                tokenSeparators={[',', ' ']}
                placeholder={t('pages.models.candidateNodesPlaceholder')}
                style={{ width: '100%' }}
              />
            </Form.Item>
          )}
        </>
      )}
      <Row gutter={16}>
        {isVllm && (
          <Col xs={24} sm={12}>
            <Form.Item
              name="gpu_count"
              label={t('pages.models.gpuCount')}
              extra={t('pages.models.gpuCountHint')}
            >
              <InputNumber min={1} precision={0} style={{ width: '100%' }} />
            </Form.Item>
          </Col>
        )}
        {isVllm && (
          <Col xs={24} sm={12}>
            <Form.Item
              name="tensor_parallel_size"
              label={t('pages.models.tensorParallelSize')}
              dependencies={['gpu_count']}
              extra={t('pages.models.tensorParallelHint')}
              rules={[
                ({ getFieldValue }) => ({
                  validator(_rule, value) {
                    const count = Number(getFieldValue('gpu_count') || 1);
                    if (!value || Number(value) <= count) return Promise.resolve();
                    return Promise.reject(new Error(t('pages.models.tensorParallelError')));
                  },
                }),
              ]}
            >
              <InputNumber min={1} precision={0} style={{ width: '100%' }} placeholder={String(gpuCount)} />
            </Form.Item>
          </Col>
        )}
        <Col xs={24} sm={12}>
          <Form.Item
            name="cpu_request"
            label={t('pages.models.cpuRequest')}
            extra={t('pages.models.resourceQuantityHint')}
          >
            <Input placeholder={isLlm ? '8' : '1'} />
          </Form.Item>
        </Col>
        <Col xs={24} sm={12}>
          <Form.Item
            name="memory_request"
            label={t('pages.models.memoryRequest')}
            extra={t('pages.models.resourceQuantityHint')}
          >
            <Input placeholder={isLlamaRpc ? '16Gi' : isLlm ? '32Gi' : '2Gi'} />
          </Form.Item>
        </Col>
      </Row>
      {isLlm && (
        <Form.Item
          name="max_model_len"
          label={t('pages.models.maxModelLen')}
          extra={t(isLlamaRpc
            ? 'pages.models.maxModelLenLlamaHint'
            : 'pages.models.maxModelLenHint')}
        >
          <InputNumber min={1} precision={0} style={{ width: '100%' }} />
        </Form.Item>
      )}
      {isVllm && (
        <Collapse
          ghost
          style={{ marginBottom: 16 }}
          items={[{
            key: 'vllm-engine',
            label: t('pages.models.vllmAdvancedPerformance'),
            children: (
              <>
                <Alert
                  type="info"
                  showIcon
                  style={{ marginBottom: 16 }}
                  message={t('pages.models.vllmAdvancedHint')}
                />
                <Row gutter={16}>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'gpu_memory_utilization']}
                      label={t('pages.models.vllmGpuMemUtil')}
                      extra={t('pages.models.vllmGpuMemUtilHint')}
                      rules={[{
                        type: 'number' as const,
                        min: 0,
                        max: 1,
                        message: t('pages.models.vllmGpuMemUtilRangeError'),
                      }]}
                    >
                      <InputNumber min={0} max={1} step={0.05} precision={2} style={{ width: '100%' }} placeholder="0.9" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'max_num_seqs']}
                      label={t('pages.models.vllmMaxNumSeqs')}
                      extra={t('pages.models.vllmMaxNumSeqsHint')}
                      rules={vllmIntegerRules(1, 1024)}
                    >
                      <InputNumber min={1} max={1024} precision={0} style={{ width: '100%' }} placeholder={t('pages.models.vllmRuntimeDefault')} />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'max_num_batched_tokens']}
                      label={t('pages.models.vllmMaxNumBatchedTokens')}
                      extra={t('pages.models.vllmMaxNumBatchedTokensHint')}
                      rules={vllmIntegerRules(1, 1048576)}
                    >
                      <InputNumber min={1} max={1048576} precision={0} style={{ width: '100%' }} placeholder="2048" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'swap_space']}
                      label={t('pages.models.vllmSwapSpace')}
                      extra={t('pages.models.vllmSwapSpaceHint')}
                      rules={vllmIntegerRules(0, 1024)}
                    >
                      <InputNumber min={0} max={1024} precision={0} style={{ width: '100%' }} placeholder="4" />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'enable_prefix_caching']}
                      label={t('pages.models.vllmPrefixCaching')}
                      extra={t('pages.models.vllmPrefixCachingHint')}
                      valuePropName="checked"
                    >
                      <Switch />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'enforce_eager']}
                      label={t('pages.models.vllmEnforceEager')}
                      extra={t('pages.models.vllmEnforceEagerHint')}
                      valuePropName="checked"
                    >
                      <Switch />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'dtype']}
                      label={t('pages.models.vllmDtype')}
                      extra={t('pages.models.vllmDtypeHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.vllmRuntimeDefault')}
                        options={enumOptions(VLLM_DTYPE_VALUES, {})}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'kv_cache_dtype']}
                      label={t('pages.models.vllmKvCacheDtype')}
                      extra={t('pages.models.vllmKvCacheDtypeHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.vllmRuntimeDefault')}
                        options={enumOptions(VLLM_KV_CACHE_DTYPE_VALUES, {})}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'quantization']}
                      label={t('pages.models.vllmQuantization')}
                      extra={t('pages.models.vllmQuantizationHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.vllmRuntimeDefault')}
                        options={enumOptions(VLLM_QUANTIZATION_VALUES, {})}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['vllm_options', 'distributed_executor_backend']}
                      label={t('pages.models.vllmExecutorBackend')}
                      extra={t('pages.models.vllmExecutorBackendHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.vllmRuntimeDefault')}
                        options={enumOptions(VLLM_DISTRIBUTED_BACKEND_VALUES, {
                          mp: 'mp (single-node)',
                          ray: 'ray (multi-process, single node)',
                        })}
                      />
                    </Form.Item>
                  </Col>
                </Row>
              </>
            ),
          }]}
        />
      )}
      {isLlamaRpc && (
        <Collapse
          ghost
          style={{ marginBottom: 16 }}
          items={[{
            key: 'llama-performance',
            label: t('pages.models.llamaAdvancedPerformance'),
            children: (
              <>
                <Alert
                  type="info"
                  showIcon
                  style={{ marginBottom: 16 }}
                  message={t('pages.models.llamaAdvancedHint')}
                />
                <Row gutter={16}>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'parallel']}
                      label={t('pages.models.llamaParallel')}
                      extra={t('pages.models.llamaParallelHint')}
                      rules={llamaIntegerRules(1, 16)}
                    >
                      <InputNumber
                        min={1}
                        max={16}
                        precision={0}
                        style={{ width: '100%' }}
                        placeholder={t('pages.models.llamaRuntimeDefault')}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'threads']}
                      label={t('pages.models.llamaThreads')}
                      extra={t('pages.models.llamaThreadsHint')}
                      rules={llamaIntegerRules(1, 64)}
                    >
                      <InputNumber
                        min={1}
                        max={64}
                        precision={0}
                        style={{ width: '100%' }}
                        placeholder={t('pages.models.llamaRuntimeDefault')}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'ubatch_size']}
                      label={t('pages.models.llamaUbatch')}
                      extra={t('pages.models.llamaUbatchHint')}
                      rules={llamaIntegerRules(1, 2048)}
                    >
                      <InputNumber
                        min={1}
                        max={2048}
                        precision={0}
                        style={{ width: '100%' }}
                        placeholder="512"
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      label={t('pages.models.llamaApiKey')}
                      extra={llamaApiKeyEnabled
                        ? t('pages.models.llamaApiKeyOnHint')
                        : t('pages.models.llamaApiKeyHint')}
                    >
                      <Space>
                        <Switch
                          checked={llamaApiKeyEnabled}
                          onChange={setLlamaApiKeyEnabled}
                          checkedChildren={t('common.enabled')}
                          unCheckedChildren={t('common.disabled')}
                        />
                        <Typography.Text type="secondary">
                          {llamaApiKeyEnabled
                            ? t('pages.models.llamaApiKeySwitchOn')
                            : t('pages.models.llamaApiKeySwitchOff')}
                        </Typography.Text>
                      </Space>
                    </Form.Item>
                    {llamaApiKeyEnabled ? (
                      <Form.Item
                        label={t('pages.models.llamaApiKeyValueLabel')}
                        extra={t('pages.models.llamaApiKeyValueHint')}
                      >
                        <Space.Compact style={{ width: '100%' }}>
                          <Form.Item name={['llama_cpp_options', 'api_key']} noStyle>
                            <Input.Password
                              readOnly
                              autoComplete="off"
                              visibilityToggle
                            />
                          </Form.Item>
                          <Button
                            icon={<ReloadOutlined />}
                            onClick={regenerateLlamaApiKey}
                          >
                            {t('pages.models.llamaApiKeyRegenerate')}
                          </Button>
                          <Button
                            type="primary"
                            icon={<CopyOutlined />}
                            onClick={copyLlamaApiKey}
                          >
                            {t('common.copy')}
                          </Button>
                        </Space.Compact>
                      </Form.Item>
                    ) : null}
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'flash_attn']}
                      label={t('pages.models.llamaFlashAttn')}
                      extra={t('pages.models.llamaFlashAttnHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.llamaRuntimeDefault')}
                        options={enumOptions(LLAMA_CPP_FLASH_ATTN_MODES, {
                          auto: t('pages.models.llamaFlashAuto'),
                          on: t('pages.models.llamaFlashOn'),
                          off: t('pages.models.llamaFlashOff'),
                        })}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'cache_type_k']}
                      label={t('pages.models.llamaCacheK')}
                      extra={t('pages.models.llamaCacheKHint')}
                    >
                      <Select
                        allowClear
                        placeholder="F16"
                        options={LLAMA_CPP_CACHE_TYPES.map(value => ({
                          value, label: value.toUpperCase(),
                        }))}
                      />
                    </Form.Item>
                  </Col>
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'cache_type_v']}
                      label={t('pages.models.llamaCacheV')}
                      extra={t('pages.models.llamaCacheVHint')}
                    >
                      <Select
                        allowClear
                        placeholder="F16"
                        options={LLAMA_CPP_CACHE_TYPES.map(value => ({
                          value, label: value.toUpperCase(),
                        }))}
                      />
                    </Form.Item>
                  </Col>
                  {specHintAlert && (
                    <Col xs={24}>
                      <Alert
                        type="info"
                        showIcon
                        style={{ marginBottom: 8 }}
                        message={specHintAlert}
                      />
                    </Col>
                  )}
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'spec_type']}
                      label={t('pages.models.llamaSpecType')}
                      extra={t('pages.models.llamaSpecTypeHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.llamaSpecDisabled')}
                        onChange={() => {
                          // Draft and ngram knobs only apply to specific spec
                          // types; drop stale values when switching so a
                          // submission never carries an inapplicable option.
                          for (const key of [
                            'spec_draft_model_file', 'spec_draft_n_max',
                            'spec_draft_ngl', 'spec_draft_threads',
                            'spec_draft_threads_batch', 'spec_draft_cache_type_k',
                            'spec_draft_cache_type_v', 'spec_ngram_mod_n_min',
                            'spec_ngram_mod_n_max', 'spec_ngram_mod_n_match',
                            'spec_ngram_simple_size_n',
                          ]) {
                            form.setFieldValue(
                              ['llama_cpp_options', key], undefined,
                            );
                          }
                        }}
                        options={enumOptions(LLAMA_CPP_SPEC_TYPES, {
                          none: t('pages.models.llamaSpecNone'),
                          'draft-simple': t('pages.models.llamaSpecDraftSimple'),
                          'draft-eagle3': t('pages.models.llamaSpecDraftEagle3'),
                          'draft-mtp': t('pages.models.llamaSpecMtp'),
                          'draft-dflash': t('pages.models.llamaSpecDraftDflash'),
                          'draft-dspark': t('pages.models.llamaSpecDraftDspark'),
                          'draft-dflash2': t('pages.models.llamaSpecDraftDflash2'),
                          'draft-lilicorr': t('pages.models.llamaSpecDraftLilicorr'),
                          'ngram-simple': t('pages.models.llamaSpecNgramSimple'),
                          'ngram-map-k': t('pages.models.llamaSpecNgramMapK'),
                          'ngram-map-k4v': t('pages.models.llamaSpecNgramMapK4v'),
                          'ngram-mod': t('pages.models.llamaSpecNgramMod'),
                          'ngram-cache': t('pages.models.llamaSpecNgramCache'),
                        })}
                      />
                    </Form.Item>
                  </Col>
                  {llamaSpecType !== undefined
                    && DRAFT_MODEL_SPEC_TYPES.includes(llamaSpecType) && (
                    <>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_model_file']}
                          label={t('pages.models.llamaSpecDraftFile')}
                          extra={t('pages.models.llamaSpecDraftFileHint')}
                          rules={[{ required: true, message: t('pages.models.llamaSpecDraftFileRequired') }]}
                        >
                          <Select
                            showSearch
                            allowClear
                            placeholder={t('pages.models.llamaSpecDraftFilePlaceholder')}
                            options={draftFileOptions}
                            optionFilterProp="label"
                            notFoundContent={draftFilesFailed
                              ? t('pages.models.versionFilesFailed')
                              : draftFiles === null
                                ? t('common.loading')
                                : t('pages.models.llamaSpecDraftFileNone')}
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_ngl']}
                          label={t('pages.models.llamaSpecDraftNgl')}
                          extra={t('pages.models.llamaSpecDraftNglHint')}
                          rules={llamaIntegerRules(-1, 999)}
                        >
                          <InputNumber
                            min={-1}
                            max={999}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder={t('pages.models.llamaRuntimeDefault')}
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_threads']}
                          label={t('pages.models.llamaSpecDraftThreads')}
                          extra={t('pages.models.llamaSpecDraftThreadsHint')}
                          rules={llamaIntegerRules(1, 64)}
                        >
                          <InputNumber
                            min={1}
                            max={64}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder={t('pages.models.llamaRuntimeDefault')}
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_threads_batch']}
                          label={t('pages.models.llamaSpecDraftThreadsBatch')}
                          extra={t('pages.models.llamaSpecDraftThreadsBatchHint')}
                          rules={llamaIntegerRules(1, 64)}
                        >
                          <InputNumber
                            min={1}
                            max={64}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder={t('pages.models.llamaRuntimeDefault')}
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_cache_type_k']}
                          label={t('pages.models.llamaSpecDraftCacheK')}
                          extra={t('pages.models.llamaSpecDraftCacheKHint')}
                        >
                          <Select
                            allowClear
                            placeholder="F16"
                            options={LLAMA_CPP_CACHE_TYPES.map(value => ({
                              value, label: value.toUpperCase(),
                            }))}
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_draft_cache_type_v']}
                          label={t('pages.models.llamaSpecDraftCacheV')}
                          extra={t('pages.models.llamaSpecDraftCacheVHint')}
                        >
                          <Select
                            allowClear
                            placeholder="F16"
                            options={LLAMA_CPP_CACHE_TYPES.map(value => ({
                              value, label: value.toUpperCase(),
                            }))}
                          />
                        </Form.Item>
                      </Col>
                    </>
                  )}
                  {llamaSpecType !== undefined
                    && DRAFT_N_MAX_SPEC_TYPES.includes(llamaSpecType) && (
                    <Col xs={24} sm={12}>
                      <Form.Item
                        name={['llama_cpp_options', 'spec_draft_n_max']}
                        label={t('pages.models.llamaSpecDraftNMax')}
                        extra={t('pages.models.llamaSpecDraftNMaxHint')}
                        rules={llamaIntegerRules(1, 16)}
                      >
                        <InputNumber
                          min={1}
                          max={16}
                          precision={0}
                          style={{ width: '100%' }}
                          placeholder="3"
                        />
                      </Form.Item>
                    </Col>
                  )}
                  {llamaSpecType === 'ngram-mod' && (
                    <>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_ngram_mod_n_min']}
                          label={t('pages.models.llamaSpecNgramModNMin')}
                          extra={t('pages.models.llamaSpecNgramModNMinHint')}
                          rules={llamaIntegerRules(1, 256)}
                        >
                          <InputNumber
                            min={1}
                            max={256}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder="48"
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_ngram_mod_n_max']}
                          label={t('pages.models.llamaSpecNgramModNMax')}
                          extra={t('pages.models.llamaSpecNgramModNMaxHint')}
                          dependencies={['llama_cpp_options', 'spec_ngram_mod_n_min']}
                          rules={[
                            ...llamaIntegerRules(1, 256),
                            {
                              validator(_rule, value) {
                                const min = form.getFieldValue(
                                  ['llama_cpp_options', 'spec_ngram_mod_n_min'],
                                );
                                if (min !== undefined && min !== null
                                    && Number(value) < Number(min)) {
                                  return Promise.reject(new Error(
                                    t('pages.models.llamaSpecNgramModRangeError'),
                                  ));
                                }
                                return Promise.resolve();
                              },
                            },
                          ]}
                        >
                          <InputNumber
                            min={1}
                            max={256}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder="64"
                          />
                        </Form.Item>
                      </Col>
                      <Col xs={24} sm={12}>
                        <Form.Item
                          name={['llama_cpp_options', 'spec_ngram_mod_n_match']}
                          label={t('pages.models.llamaSpecNgramModNMatch')}
                          extra={t('pages.models.llamaSpecNgramModNMatchHint')}
                          rules={llamaIntegerRules(1, 256)}
                        >
                          <InputNumber
                            min={1}
                            max={256}
                            precision={0}
                            style={{ width: '100%' }}
                            placeholder="24"
                          />
                        </Form.Item>
                      </Col>
                    </>
                  )}
                  {llamaSpecType === 'ngram-simple' && (
                    <Col xs={24} sm={12}>
                      <Form.Item
                        name={['llama_cpp_options', 'spec_ngram_simple_size_n']}
                        label={t('pages.models.llamaSpecNgramSimpleSizeN')}
                        extra={t('pages.models.llamaSpecNgramSimpleSizeNHint')}
                        rules={llamaIntegerRules(1, 256)}
                      >
                        <InputNumber
                          min={1}
                          max={256}
                          precision={0}
                          style={{ width: '100%' }}
                          placeholder="12"
                        />
                      </Form.Item>
                    </Col>
                  )}
                </Row>
              </>
            ),
          }]}
        />
      )}
      {isLlamaRpc && (
        <Form.Item
          name="rpc_selection"
          label={t('pages.models.rpcSelection')}
          initialValue={defaultRpcSelection}
          extra={rpcSelection === 'selected'
            ? t('pages.models.rpcSelectionSelectedHint')
            : !hasManagedRpcWorker
              ? t('pages.models.rpcSelectionNoManaged')
              : t('pages.models.rpcSelectionManualHint')}
        >
          <Radio.Group
            optionType="button"
            buttonStyle="solid"
            onChange={() => {
              form.setFieldValue('rpc_servers', []);
              form.setFieldValue('rpc_worker_nodes', undefined);
            }}
          >
            <Radio.Button value="selected" disabled={!hasManagedRpcWorker}>
              {t('pages.models.rpcSelectionSelected')}
            </Radio.Button>
            <Radio.Button value="manual">{t('pages.models.rpcSelectionManual')}</Radio.Button>
          </Radio.Group>
        </Form.Item>
      )}
      {isLlamaRpc && rpcSelection === 'selected' && (
        <Form.Item
          name="rpc_servers"
          label={t('pages.models.rpcSelectionManagedWorkers')}
          extra={t('pages.models.rpcSelectionManagedWorkersHint')}
          rules={[
            {
              validator(_rule, value) {
                const result = validateSelectedRpcWorkers(value, rpcWorkers);
                if (!result) return Promise.resolve();
                if (result.code === 'too_many') {
                  return Promise.reject(new Error(t('pages.models.rpcServersTooMany')));
                }
                if (result.code === 'not_managed') {
                  return Promise.reject(new Error(t('pages.models.rpcSelectionNotManaged', {
                    endpoint: result.endpoint || '',
                  })));
                }
                if (result.code === 'missing_node') {
                  return Promise.reject(new Error(t('pages.models.rpcSelectionMissingNode', {
                    endpoint: result.endpoint || '',
                  })));
                }
                if (result.code === 'unavailable') {
                  return Promise.reject(new Error(t('pages.models.rpcSelectionUnavailable', {
                    endpoint: result.endpoint || '',
                  })));
                }
                if (result.code === 'duplicate_node') {
                  return Promise.reject(new Error(t('pages.models.rpcSelectionDuplicateNode', {
                    node: result.node || '',
                  })));
                }
                return Promise.reject(new Error(t('pages.models.rpcSelectionRequired')));
              },
            },
          ]}
        >
          <Select
            mode="multiple"
            options={managedWorkerOptions}
            optionFilterProp="label"
            placeholder={t('pages.models.rpcSelectionManagedWorkersPlaceholder')}
            style={{ width: '100%' }}
          />
        </Form.Item>
      )}
      {isLlamaRpc && rpcSelection === 'manual' && (
        <Form.Item
          name="rpc_servers"
          label={t('pages.models.rpcServers')}
          extra={t('pages.models.rpcServersHint')}
          rules={[
            {
              validator(_rule, value) {
                const result = validateRpcServers(value, true);
                if (!result) return Promise.resolve();
                if (result.code === 'too_many') {
                  return Promise.reject(new Error(t('pages.models.rpcServersTooMany')));
                }
                if (result.code === 'invalid') {
                  return Promise.reject(new Error(t('pages.models.rpcServerInvalid', {
                    endpoint: result.endpoint || '',
                  })));
                }
                return Promise.reject(new Error(t('pages.models.rpcServersRequired')));
              },
            },
          ]}
        >
          <Select
            mode="tags"
            options={rpcWorkers.map(worker => ({
              value: worker.endpoint,
              label: [
                worker.node ? `${t('pages.models.rpcWorkerNode')}: ${worker.node}` : '',
                worker.label || worker.endpoint,
                worker.label ? worker.endpoint : '',
              ].filter(Boolean).join(' · '),
            }))}
            optionFilterProp="label"
            tokenSeparators={[',', ' ']}
            placeholder={t('pages.models.rpcServersPlaceholder')}
            style={{ width: '100%' }}
          />
        </Form.Item>
      )}
    </>
  );
};

export default ServingCapacityFields;
