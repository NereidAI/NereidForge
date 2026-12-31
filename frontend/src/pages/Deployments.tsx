// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

import React, { useEffect, useState } from 'react';
import { Card, Table, Tag, Button, Space, message, Popconfirm, Modal, Form, Select, Input, Alert } from 'antd';
import { ReloadOutlined, StopOutlined, PlusOutlined, CloudServerOutlined, InfoCircleOutlined } from '@ant-design/icons';
import { useTranslation } from 'react-i18next';
import { modelApi, settingsApi } from '@api/endpoints';
import type { ComputeResource, RpcWorkerDirectoryEntry } from '@api/endpoints';
import { HelpButton } from '@components/HelpDrawer';
import PageHeader from '@components/PageHeader';
import FilterSearchBar from '@components/FilterSearchBar';
import ServingCapacityFields, { showDeployWarnings } from '@components/ServingCapacityFields';
import EndpointLinks from '@components/EndpointLinks';
import DeploymentDetailDrawer from '@components/DeploymentDetailDrawer';
import type { DeployedService, Model, ModelVersion, ServingRuntime } from '@nftypes/api';
import { apiErrorMessage } from '../utils/apiErrors';
import { formatDateTime } from '../utils/format';
import {
  VLLM_GPU_VENDORS,
  buildServingDeployOptions,
  defaultRpcSelectionForWorkers,
  normalizeLlamaCppOptions,
  normalizeVllmOptions,
  runtimeLabelForMode,
  servingModeForArtifact,
} from '../utils/serving';

// Manage all deployed model services (KServe): view + deploy/undeploy from here
const Deployments: React.FC = () => {
  const { t } = useTranslation();
  const [services, setServices] = useState<DeployedService[]>([]);
  const [loading, setLoading] = useState(false);
  const [models, setModels] = useState<Model[]>([]);
  const [deployOpen, setDeployOpen] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [undeployingName, setUndeployingName] = useState<string | null>(null);
  const [computeResources, setComputeResources] = useState<ComputeResource[]>([]);
  const [rpcWorkers, setRpcWorkers] = useState<RpcWorkerDirectoryEntry[]>([]);
  const [errorDetail, setErrorDetail] = useState<DeployedService | null>(null);
  // Keep only the name so the drawer always describes the freshest row: the
  // list refreshes every 10s while any service is busy, and a captured row
  // object would silently go stale underneath an open drawer.
  const [detailName, setDetailName] = useState<string | null>(null);
  const detailService = detailName
    ? services.find((s) => s.name === detailName) ?? null
    : null;
  const [runtimes, setRuntimes] = useState<ServingRuntime[]>([]);
  const [form] = Form.useForm();
  // Client-side filters: status dropdown + name search (all services are
  // already loaded in one list call).
  const [statusFilter, setStatusFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  // Derive a stable status key per row for filtering.
  const rowStatus = (r: DeployedService): 'ready' | 'error' | 'deploying' | 'cancelled' =>
    r.state === 'cancelled'
      ? 'cancelled'
      : r.ready ? 'ready' : r.error ? 'error' : 'deploying';
  const filteredServices = React.useMemo(() => {
    const needle = searchInput.trim().toLowerCase();
    return services.filter((r) =>
      (!statusFilter || rowStatus(r) === statusFilter)
      && (!needle || r.name.toLowerCase().includes(needle)),
    );
  }, [services, statusFilter, searchInput]);
  const selectedModelId = Form.useWatch('model_id', form);
  const selectedVersion = Form.useWatch('version', form);
  // Versions are fetched on demand when a model is selected. Do not rely on the
  // versions embedded in the models list: the hub detail call fills them with
  // a per-model request that silently yields [] on a transient hub error,
  // which showed up as an empty Version dropdown after picking a model.
  const [deployVersions, setDeployVersions] = useState<string[]>([]);
  const [deployVersionRows, setDeployVersionRows] = useState<ModelVersion[]>([]);
  const [loadingVersions, setLoadingVersions] = useState(false);
  const selectedDeployVersion = deployVersionRows.find(v => v.version === selectedVersion);
  const deployMode = servingModeForArtifact(
    selectedDeployVersion?.metadata?.artifact_format,
    selectedDeployVersion?.file_path,
  );
  const deployIsLlm = deployMode !== 'vision';
  const deployIsIr = selectedDeployVersion?.metadata?.artifact_format === 'openvino-ir'
    || /\.xml$/i.test(selectedDeployVersion?.file_path || '');
  useEffect(() => {
    let cancelled = false;
    setDeployVersions([]);
    setDeployVersionRows([]);
    if (!selectedModelId) return;
    setLoadingVersions(true);
    const embeddedRows = models.find((m) => m.id === selectedModelId)?.versions || [];
    const embedded = embeddedRows.map((v) => v.version);
    modelApi.getVersions(selectedModelId, { page: 1, page_size: 100 })
      .then((res) => {
        if (!cancelled) {
          const rows = res.data.items || [];
          const fromApi = rows.map((v) => v.version);
          // Fallback to the embedded snapshot only when the paged call is empty.
          setDeployVersionRows(fromApi.length ? rows : embeddedRows);
          setDeployVersions(fromApi.length ? fromApi : embedded);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setDeployVersionRows(embeddedRows);
          setDeployVersions(embedded);
        }
      })
      .finally(() => { if (!cancelled) setLoadingVersions(false); });
    return () => { cancelled = true; };
  }, [selectedModelId, models]);

  const handleVersionChange = (version: string) => {
    const row = deployVersionRows.find(v => v.version === version);
    const mode = servingModeForArtifact(row?.metadata?.artifact_format, row?.file_path);
    const isIr = row?.metadata?.artifact_format === 'openvino-ir'
      || /\.xml$/i.test(row?.file_path || '');
    form.setFieldsValue({
      runtime_type: runtimeLabelForMode(mode) || (isIr ? 'kserve-openvino' : undefined),
      gpu: mode === 'vllm' ? 'nvidia' : 'cpu',
      placement_mode: 'auto',
      node: undefined,
      nodes: [],
      colocate_predictor: false,
      gpu_count: mode === 'vllm' ? 1 : undefined,
      cpu_request: undefined,
      memory_request: undefined,
      tensor_parallel_size: undefined,
      max_model_len: undefined,
      llama_cpp_options: normalizeLlamaCppOptions(row?.metadata?.llama_cpp_options),
      vllm_options: normalizeVllmOptions(row?.metadata?.vllm_options),
      rpc_servers: [],
      rpc_selection: defaultRpcSelectionForWorkers(rpcWorkers),
      rpc_worker_nodes: [],
    });
  };

  const load = async () => {
    setLoading(true);
    try {
      const res = await settingsApi.getDeployments();
      setServices(res.data.services ?? []);
    } catch {
      setServices([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    modelApi.getServingRuntimes().then((res) => setRuntimes(res.data.items ?? [])).catch(() => {});
  }, []);

  // Auto-refresh only while at least one service is deploying or not yet
  // ready; stops once every row is steady (ready/failed).
  const hasBusyService = services.some((s) => (
    s.state === 'deploying'
    || (!s.ready && !s.error && s.state !== 'cancelled' && s.state !== 'failed')
  ));
  useEffect(() => {
    if (!hasBusyService) return;
    const timer = setInterval(load, 10000);
    return () => clearInterval(timer);
  }, [hasBusyService, services.length]);

  // Open deploy modal: load model list + cluster resources
  const openDeploy = async () => {
    form.resetFields();
    setDeployOpen(true);
    try {
      const [mRes, rRes] = await Promise.all([
        modelApi.list({ page_size: 100 }),
        settingsApi.getComputeResources().catch(() => ({
          data: { resources: [] as ComputeResource[], rpc_workers: [] },
        })),
      ]);
      setModels(mRes.data.items ?? []);
      setComputeResources(rRes.data.resources ?? []);
      const workers = rRes.data.rpc_workers ?? [];
      setRpcWorkers(workers);
      form.setFieldValue('rpc_selection', defaultRpcSelectionForWorkers(workers));
    } catch {
      setModels([]);
    }
  };

  const handleDeploy = async (values: any) => {
    setDeploying(true);
    try {
      const response = await modelApi.deploy(values.model_id, values.version, 'kserve', {
        runtime_type: values.runtime_type,
        ...buildServingDeployOptions(values, deployMode),
        domain: values.domain || undefined,
      });
      // Async: only the conversion + rollout task was enqueued.
      message.success(t('pages.models.deployStarted'));
      showDeployWarnings(response.data.warnings, t('pages.models.deployWarningsTitle'), t);
      setDeployOpen(false);
      form.resetFields();
      load();
    } catch (e: unknown) {
      console.error(e);
      message.error(apiErrorMessage(e, t('pages.models.deployFailed')));
    } finally {
      setDeploying(false);
    }
  };

  const handleUndeploy = async (name: string, namespace: string) => {
    // undeploy runs a KFP pipeline server-side and can take ~1-3 minutes; keep
    // the row button spinning so the user knows it is in progress (not stuck).
    setUndeployingName(name);
    const hide = message.loading(t('pages.models.undeploying') + ' ...', 0);
    try {
      await modelApi.undeployByName(name, namespace);
      hide();
      message.success(t('pages.models.undeployed'));
      load();
    } catch (e: unknown) {
      hide();
      message.error(apiErrorMessage(e, t('pages.models.deployFailed')));
    } finally {
      setUndeployingName(null);
    }
  };

  const columns = [
    {
      title: t('pages.deployments.status'),
      key: 'status',
      width: 100,
      render: (_: unknown, r: DeployedService) => (
        r.state === 'cancelled'
          ? <Tag title={r.error}>{t('pages.models.deployCancelled')}</Tag>
          : r.ready
            ? <Tag color="green">{t('pages.models.deployedReady')}</Tag>
            : r.state === 'terminating'
              ? <Tag color="blue">{t('pages.models.undeploying')}</Tag>
              : r.error
                ? <Tag color="red" title={r.error}>{t('pages.deployments.error')}</Tag>
                : <Tag color="orange">{t('pages.models.deploying')}</Tag>
      ),
    },
    { title: t('pages.deployments.service'), dataIndex: 'name', key: 'name', ellipsis: true },
    { title: t('pages.deployments.namespace'), dataIndex: 'namespace', key: 'namespace', width: 180 },
    {
      title: t('pages.models.endpoint'),
      key: 'endpoint',
      render: (_: unknown, r: DeployedService) => (
        <EndpointLinks
          openaiBaseUrl={r.openai_base_url}
          openaiClusterUrl={r.openai_cluster_url}
          serviceUrl={r.domain ? `http://${r.domain}` : r.url}
        />
      ),
    },
    {
      title: t('pages.deployments.runtime'),
      dataIndex: 'runtime',
      key: 'runtime',
      width: 110,
      render: (v: string) => v || '-',
    },
    {
      title: t('pages.deployments.node'),
      dataIndex: 'node',
      key: 'node',
      width: 140,
      render: (v: string) => v || '-',
    },
    {
      title: t('pages.deployments.detail'),
      key: 'detail',
      width: 100,
      render: (_: unknown, r: DeployedService) => (
        <Button size="small" type="link" icon={<InfoCircleOutlined />} onClick={() => setDetailName(r.name)}>{t('common.view')}</Button>
      ),
    },
    {
      title: t('pages.deployments.error'),
      key: 'error',
      width: 120,
      render: (_: unknown, r: DeployedService) => (
        r.error
          ? <Button size="small" danger type="link" icon={<CloudServerOutlined />} onClick={() => setErrorDetail(r)}>{t('pages.deployments.viewError')}</Button>
          : <span style={{ color: '#ccc' }}>-</span>
      ),
    },
    {
      title: t('pages.deployments.createdAt'),
      dataIndex: 'age',
      key: 'age',
      width: 170,
      render: (v: string) => (v ? formatDateTime(v) : '-'),
    },
    {
      title: t('common.actions'),
      key: 'actions',
      width: 120,
      render: (_: unknown, r: DeployedService) => (
        <Space>
          <Popconfirm title={t('pages.models.undeploy')} onConfirm={() => handleUndeploy(r.name, r.namespace)}>
            <Button size="small" danger icon={<StopOutlined />} loading={undeployingName === r.name} disabled={!!undeployingName || r.state === 'terminating'}>{r.state === 'terminating' ? t('pages.models.undeploying') : t('pages.models.undeploy')}</Button>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  return (
    <Card>
      <PageHeader
        title={t('pages.deployments.title')}
        subtitle={t('pages.deployments.subtitle')}
        actions={[
          <HelpButton module="models" />,
          <Button type="primary" icon={<PlusOutlined />} onClick={openDeploy}>{t('pages.deployments.newDeploy')}</Button>,
          <Button icon={<ReloadOutlined />} onClick={load}>{t('common.refresh')}</Button>,
        ]}
      />
      <FilterSearchBar
        filterPlaceholder={t('pages.deployments.filterStatus')}
        filterValue={statusFilter}
        onFilterChange={setStatusFilter}
        filterOptions={[
          { value: 'ready', label: t('pages.models.deployedReady') },
          { value: 'deploying', label: t('pages.models.deploying') },
          { value: 'cancelled', label: t('pages.models.deployCancelled') },
          { value: 'error', label: t('pages.deployments.error') },
        ]}
        searchPlaceholder={t('pages.deployments.searchByName')}
        searchValue={searchInput}
        onSearchChange={setSearchInput}
      />
      <Table
        columns={columns}
        dataSource={filteredServices}
        rowKey="name"
        loading={loading}
        pagination={{ pageSize: 10, showSizeChanger: true, pageSizeOptions: [10, 20, 50, 100] }}
        scroll={{ x: 'max-content' }}
      />

      <Modal
        title={`${t('pages.deployments.viewError')} - ${errorDetail?.name || ''}`}
        open={!!errorDetail}
        onCancel={() => setErrorDetail(null)}
        footer={<Button onClick={() => setErrorDetail(null)}>{t('common.close')}</Button>}
      >
        {errorDetail && (
          <div>
            <p><strong>Namespace:</strong> {errorDetail.namespace}</p>
            <p><strong>Runtime:</strong> {errorDetail.runtime || '-'}</p>
            <p><strong>Node:</strong> {errorDetail.node || '-'}</p>
            <p><strong>Model URI:</strong> <span style={{ wordBreak: 'break-all', fontSize: 12 }}>{errorDetail.model_uri || '-'}</span></p>
            <p><strong>Image:</strong> <span style={{ wordBreak: 'break-all', fontSize: 12 }}>{errorDetail.image || '-'}</span></p>
            <Alert
              type="error"
              showIcon
              message={t('pages.deployments.error')}
              description={<pre style={{ whiteSpace: 'pre-wrap', fontSize: 12, margin: 0 }}>{errorDetail.error || 'Unknown error'}</pre>}
            />
          </div>
        )}
      </Modal>

      <DeploymentDetailDrawer service={detailService} onClose={() => setDetailName(null)} />

      <Modal title={t('pages.deployments.newDeploy')} open={deployOpen} onCancel={() => setDeployOpen(false)} footer={null} destroyOnHidden>
        <Form
          form={form}
          key={deployOpen ? 'open' : 'closed'}
          onFinish={handleDeploy}
          layout="vertical"
          preserve={false}
        >
          <Form.Item name="model_id" label={t('pages.models.name')} rules={[{ required: true }]}>
            <Select
              showSearch
              optionFilterProp="label"
              placeholder={t('pages.models.name')}
              options={models.map((m) => ({ value: m.id, label: `${m.name} (${m.task_type || '-'})` }))}
              onChange={() => form.setFieldsValue({
                version: undefined,
                runtime_type: undefined,
                gpu: 'cpu',
                placement_mode: 'auto',
                node: undefined,
                nodes: [],
                colocate_predictor: false,
                gpu_count: undefined,
                cpu_request: undefined,
                memory_request: undefined,
                tensor_parallel_size: undefined,
                max_model_len: undefined,
                llama_cpp_options: undefined,
                rpc_servers: [],
                rpc_selection: defaultRpcSelectionForWorkers(rpcWorkers),
                rpc_worker_nodes: [],
              })}
            />
          </Form.Item>
          <Form.Item name="version" label={t('pages.models.version')} rules={[{ required: true }]}>
            <Select
              placeholder={t('pages.models.version')}
              loading={loadingVersions}
              onChange={handleVersionChange}
              notFoundContent={loadingVersions ? t('common.loading') : t('pages.models.version')}
              options={deployVersions.map((v) => ({ value: v, label: v }))}
            />
          </Form.Item>
          <Form.Item name="runtime_type" label={t('pages.models.runtime')} rules={[{ required: true }]}>
            <Select
              placeholder={t('pages.models.runtime')}
              disabled={deployIsLlm || deployIsIr}
              options={runtimes.map((r) => ({
                value: r.name,
                disabled: r.disabled,
                label: `${r.name.replace(/^kserve-/, '')}${r.model_type ? ` (${r.model_type})` : ''}`,
              }))}
            />
          </Form.Item>
          {deployIsLlm && (
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
              message={deployMode === 'llama-rpc'
                ? t('pages.models.ggufRuntimeHint')
                : t('pages.models.llmRuntimeHint')}
            />
          )}
          {deployMode !== 'llama-rpc' && (
            <Form.Item name="gpu" label={t('pages.models.gpu')} initialValue="cpu">
              <Select
                onChange={() => {
                  form.setFieldValue('placement_mode', 'auto');
                  form.setFieldValue('node', undefined);
                  form.setFieldValue('nodes', []);
                  form.setFieldValue('colocate_predictor', false);
                }}
                // vLLM is vendor-selectable: each vendor resolves to its own
                // official image (CUDA/ROCm/XPU) server-side. CPU is absent
                // because no vLLM CPU image is pinned in this release.
                options={deployMode === 'vllm' ? VLLM_GPU_VENDORS.map(value => ({
                  value,
                  label: value === 'nvidia' ? 'NVIDIA CUDA'
                    : value === 'amd' ? 'AMD ROCm' : 'Intel XPU',
                })) : [
                  { value: 'cpu', label: 'CPU' },
                  ...computeResources.filter(r => r.device !== 'cpu').map(r => ({
                    value: r.device,
                    label: `${r.name} · ${r.count} ${r.unit}${r.gpu_model ? ` (${r.gpu_model})` : ''}`,
                  })),
                ]}
              />
            </Form.Item>
          )}
          <ServingCapacityFields
            mode={deployMode}
            modelSizeBytes={selectedDeployVersion?.size_bytes}
            computeResources={computeResources}
            rpcWorkers={rpcWorkers}
            modelId={selectedModelId || ''}
            version={selectedVersion || ''}
          />
          <Form.Item name="domain" label={`${t('pages.models.domain')} (${t('pages.training.recommended')})`} extra={t('pages.models.domainHint')}>
            <Input placeholder={t('pages.deployments.namePlaceholder')} />
          </Form.Item>
          <Form.Item>
            <Space>
              <Button type="primary" htmlType="submit" icon={<CloudServerOutlined />} loading={deploying}>{t('pages.models.deployToKfp')}</Button>
              <Button onClick={() => setDeployOpen(false)}>{t('common.cancel')}</Button>
            </Space>
          </Form.Item>
        </Form>
      </Modal>
    </Card>
  );
};

export default Deployments;
