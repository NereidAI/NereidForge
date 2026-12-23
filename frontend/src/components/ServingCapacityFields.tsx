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
import { Alert, AutoComplete, Col, Form, Input, InputNumber, Modal, Radio, Row, Select } from 'antd';
import { useTranslation } from 'react-i18next';
import type { ComputeResource, RpcWorkerDirectoryEntry } from '@api/endpoints';
import { formatBytes } from '../utils/format';
import {
  ServingMode,
  validateRpcServers,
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
  const hasManagedRpcWorker = rpcWorkers.some(worker => !!worker.deployment_name);
  const defaultRpcSelection = hasManagedRpcWorker ? 'auto' : 'manual';
  const rpcSelection = Form.useWatch('rpc_selection', form) || defaultRpcSelection;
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
  const managedWorkerNodeOptions = Array.from(new Set(
    rpcWorkers
      .filter(worker => worker.deployment_name && worker.node)
      .map(worker => worker.node as string),
  )).sort().map(name => ({ value: name, label: name }));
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

    if (isLlamaRpc && !form.getFieldValue('rpc_selection')) {
      form.setFieldValue('rpc_selection', defaultRpcSelection);
    }
    if (isLlamaRpc && !hasManagedRpcWorker
        && form.getFieldValue('rpc_selection') === 'auto') {
      form.setFieldValue('rpc_selection', 'manual');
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
        <Form.Item
          name="rpc_selection"
          label={t('pages.models.rpcSelection')}
          initialValue={defaultRpcSelection}
          extra={!hasManagedRpcWorker
            ? t('pages.models.rpcSelectionNoManaged')
            : rpcSelection === 'auto'
              ? t('pages.models.rpcSelectionAutoHint')
              : t('pages.models.rpcSelectionManualHint')}
        >
          <Radio.Group
            optionType="button"
            buttonStyle="solid"
            onChange={(event) => {
              if (event.target.value !== 'auto') {
                form.setFieldValue('rpc_worker_nodes', undefined);
              }
            }}
          >
            <Radio.Button value="auto" disabled={!hasManagedRpcWorker}>
              {t('pages.models.rpcSelectionAuto')}
            </Radio.Button>
            <Radio.Button value="manual">{t('pages.models.rpcSelectionManual')}</Radio.Button>
          </Radio.Group>
        </Form.Item>
      )}
      {isLlamaRpc && rpcSelection === 'auto' && (
        <Form.Item
          name="rpc_worker_nodes"
          label={t('pages.models.rpcWorkerNodes')}
          extra={t('pages.models.rpcWorkerNodesHint')}
          rules={[
            {
              validator(_rule, value) {
                const entries = Array.isArray(value)
                  ? value.map(item => String(item ?? '').trim()).filter(Boolean)
                  : [];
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
            options={managedWorkerNodeOptions}
            tokenSeparators={[',', ' ']}
            placeholder={t('pages.models.rpcWorkerNodesPlaceholder')}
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
