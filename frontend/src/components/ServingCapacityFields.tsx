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

import React, { useEffect } from 'react';
import { Alert, AutoComplete, Col, Collapse, Form, Input, InputNumber, Modal, Radio, Row, Select } from 'antd';
import { useTranslation } from 'react-i18next';
import type { ComputeResource, RpcWorkerDirectoryEntry } from '@api/endpoints';
import { formatBytes } from '../utils/format';
import {
  LLAMA_CPP_CACHE_TYPES,
  LLAMA_CPP_FLASH_ATTN_MODES,
  LLAMA_CPP_SPEC_TYPES,
  ServingMode,
  defaultRpcSelectionForWorkers,
  isEnabledManagedRpcWorker,
  isSelectableManagedRpcWorker,
  validateRpcServers,
  validateSelectedRpcWorkers,
} from '../utils/serving';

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
}

/** ServingCapacityFields renders shared node, CPU, memory, context, TP, and RPC controls. */
const ServingCapacityFields: React.FC<ServingCapacityFieldsProps> = ({
  mode = 'vision',
  modelSizeBytes = 0,
  computeResources = [],
  rpcWorkers = [],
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
  );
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
  const enumOptions = (values: readonly string[], labels: Record<string, string>) => (
    values.map(value => ({ value, label: labels[value] || value }))
  );

  useEffect(() => {
    if (!isLlm) {
      form.setFieldValue('max_model_len', undefined);
    }
    if (!isVllm) {
      form.setFieldValue('tensor_parallel_size', undefined);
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
                  <Col xs={24} sm={12}>
                    <Form.Item
                      name={['llama_cpp_options', 'spec_type']}
                      label={t('pages.models.llamaSpecType')}
                      extra={t('pages.models.llamaSpecTypeHint')}
                    >
                      <Select
                        allowClear
                        placeholder={t('pages.models.llamaSpecDisabled')}
                        onChange={(value) => {
                          if (value !== 'draft-mtp') {
                            form.setFieldValue(
                              ['llama_cpp_options', 'spec_draft_n_max'], undefined,
                            );
                          }
                        }}
                        options={enumOptions(LLAMA_CPP_SPEC_TYPES, {
                          none: t('pages.models.llamaSpecNone'),
                          'draft-mtp': t('pages.models.llamaSpecMtp'),
                          'ngram-simple': t('pages.models.llamaSpecNgramSimple'),
                          'ngram-map-k': t('pages.models.llamaSpecNgramMapK'),
                          'ngram-map-k4v': t('pages.models.llamaSpecNgramMapK4v'),
                          'ngram-mod': t('pages.models.llamaSpecNgramMod'),
                        })}
                      />
                    </Form.Item>
                  </Col>
                  {llamaSpecType === 'draft-mtp' && (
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
