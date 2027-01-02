// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

import React, { useEffect, useState } from 'react';
import { Card, Tabs, Form, Input, InputNumber, Button, Alert, Radio, Select, Space, Switch, Divider, Row, Col, message } from 'antd';
import { useTranslation } from 'react-i18next';
import { useAuth } from '../hooks/useAuth';
import { settingsApi, tenantApi } from '../api/endpoints';
import PageHeader from '../components/PageHeader';
import { TenantsManagement, UsersManagement } from './admin/TenantUsers';
import { AuditLogs } from './admin/AuditLogs';
import SystemHealth from './admin/SystemHealth';
import {
  RPC_BACKEND_LABELS,
  RPC_VENDOR_LABELS,
  normalizeRpcWorkerBackend,
  normalizeRpcWorkerVendor,
  rpcBackendOptionsForVendor,
} from '../utils/serving';
import type { RpcWorkerBackend, RpcWorkerVendor } from '../utils/serving';
import type { Tenant } from '@nftypes/api';

const { TabPane } = Tabs;

/** NFS root fields edited by the administrator; id, label, and tenants stay stable. */
interface NfsRootFormValues {
  id: string;
  label?: string;
  tenants?: string[];
  endpoint: string;
  mount_path: string;
}

/** RPC endpoint suggestion and optional existing Deployment scale binding. */
interface RpcWorkerFormValues {
  endpoint: string;
  label?: string;
  node?: string;
  /** Administrator-declared GPU device count for a bound Worker; one by default. */
  gpu_count?: number;
  /** '' means the administrator has not chosen a silicon vendor yet. */
  vendor?: RpcWorkerVendor | '';
  /** '' means no userspace stack is chosen yet; it is derived from the vendor. */
  backend?: RpcWorkerBackend | '';
  device_group?: string;
  deployment_namespace?: string;
  deployment_name?: string;
  service?: string;
}

const Settings: React.FC = () => {
  const { t } = useTranslation();
  const { roles } = useAuth();
  const isAdmin = roles.includes('admin');

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [storageMode, setStorageMode] = useState<'cluster' | 'custom'>('cluster');
  const [tenants, setTenants] = useState<Tenant[]>([]);
  const [nfsTestingIndex, setNfsTestingIndex] = useState<number | null>(null);
  const [nfsTestResults, setNfsTestResults] = useState<Record<number, { ok?: boolean; message?: string }>>({});

  const [generalForm] = Form.useForm();
  const [storageForm] = Form.useForm();
  const [nfsForm] = Form.useForm();
  const [rpcForm] = Form.useForm();
  const [registryForm] = Form.useForm();
  const [trainingForm] = Form.useForm();

  useEffect(() => {
    if (!isAdmin) return;
    (async () => {
      try {
        const res = await settingsApi.getSystemConfig();
        const cfg = res.data;
        generalForm.setFieldsValue({
          platformName: cfg.name,
          maxGpusPerJob: cfg.max_gpus_per_job,
        });
        rpcForm.setFieldsValue({
          // Persisted entries always carry a vendor/backend pair, so this
          // mapping only canonicalizes casing and whitespace. An out-of-
          // vocabulary stored value collapses to '' and the form asks the
          // administrator to pick again instead of saving an invalid token.
          workers: Array.isArray(cfg.model_rpc_workers)
            ? (cfg.model_rpc_workers as Array<Record<string, unknown>>).map(worker => ({
              endpoint: String(worker.endpoint || ''),
              label: typeof worker.label === 'string' ? worker.label : '',
              node: typeof worker.node === 'string' ? worker.node : '',
              gpu_count: typeof worker.gpu_count === 'number'
                ? worker.gpu_count
                : 1,
              vendor: normalizeRpcWorkerVendor(worker.vendor),
              backend: normalizeRpcWorkerBackend(worker.backend),
              // The backend normalizes an omitted group to the endpoint as an
              // exclusivity fallback; keep that implementation detail out of
              // the admin form so a standalone card still reads as blank.
              device_group: typeof worker.device_group === 'string'
                && worker.device_group !== String(worker.endpoint || '')
                ? worker.device_group
                : '',
              deployment_namespace: typeof worker.deployment_namespace === 'string'
                ? worker.deployment_namespace
                : '',
              deployment_name: typeof worker.deployment_name === 'string'
                ? worker.deployment_name
                : '',
              service: typeof worker.service === 'string' ? worker.service : '',
            }))
            : [],
        });
        storageForm.setFieldsValue({
          backend: cfg.storage_backend || 'seaweedfs',
          bucket: cfg.storage_bucket,
        });
        const endpoint = typeof cfg.storage_endpoint === 'string' ? cfg.storage_endpoint : '';
        setStorageMode(endpoint ? 'custom' : 'cluster');
        storageForm.setFieldsValue({ endpoint });
        const configuredRoots = Array.isArray(cfg.model_nfs_roots)
          ? cfg.model_nfs_roots as Record<string, unknown>[]
          : [];
        const nfsRoots: NfsRootFormValues[] = configuredRoots.map((root) => ({
          id: String(root.id || ''),
          label: String(root.label || ''),
          tenants: Array.isArray(root.tenants) ? root.tenants.map(String) : ['*'],
          endpoint: `${String(root.server || '')}:${String(root.export || '')}`,
          mount_path: String(root.mount_path || '/mnt/nfs/models'),
        }));
        nfsForm.setFieldsValue({
          roots: nfsRoots.length ? nfsRoots : [{
            id: 'models', label: '', tenants: ['*'], endpoint: '', mount_path: '/mnt/nfs/models',
          }],
        });
        registryForm.setFieldsValue({
          host: cfg.container_registry_host,
          project: cfg.container_registry_project,
          username: cfg.container_registry_username,
          insecure: cfg.container_registry_insecure,
        });
        trainingForm.setFieldsValue({
          trainerCpuRequest: cfg.trainer_cpu_request,
          trainerCpuLimit: cfg.trainer_cpu_limit,
          trainerMemoryRequest: cfg.trainer_memory_request,
          trainerMemoryLimit: cfg.trainer_memory_limit,
          trainerGpuRequest: cfg.trainer_gpu_request,
        });
        const tRes = await tenantApi.list({ page_size: 200 });
        setTenants(tRes.data.items ?? []);
      } catch {
        message.error(t('pages.settings.loadFailed'));
      } finally {
        setLoading(false);
      }
    })();
  }, [isAdmin, generalForm, storageForm, nfsForm, rpcForm, registryForm, trainingForm, t]);

  const saveSection = async (payload: Record<string, unknown>): Promise<boolean> => {
    setSaving(true);
    try {
      await settingsApi.updateSystemConfig(payload);
      message.success(t('pages.settings.saved'));
      return true;
    } catch (e: unknown) {
      const detail = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
      message.error(typeof detail === 'string' && detail
        ? detail
        : t('pages.settings.saveFailed'));
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleGeneral = (values: { platformName?: string; maxGpusPerJob?: number }) => {
    saveSection({
      name: values.platformName,
      max_gpus_per_job: values.maxGpusPerJob,
    });
  };

  const handleRpcWorkers = (values: { workers?: RpcWorkerFormValues[] }) => {
    const workers = (values.workers || []).map(worker => ({
      endpoint: worker.endpoint.trim(),
      label: worker.label?.trim() || '',
      node: worker.node?.trim() || '',
      gpu_count: typeof worker.gpu_count === 'number'
        ? worker.gpu_count
        : 1,
      // The vendor selects the backend list, so both tokens are always concrete.
      vendor: normalizeRpcWorkerVendor(worker.vendor),
      backend: normalizeRpcWorkerBackend(worker.backend),
      device_group: worker.device_group?.trim() || '',
      deployment_namespace: worker.deployment_namespace?.trim() || '',
      deployment_name: worker.deployment_name?.trim() || '',
      service: worker.service?.trim() || '',
    }));
    // The selects already require both tokens; this guard keeps stale or
    // hand-edited form state from submitting an empty pairing, which the API
    // rejects because the vendor decides which backends are legal.
    if (workers.some(worker => !worker.vendor || !worker.backend)) {
      message.error(t('pages.settings.rpcWorkers.vendorBackendRequired'));
      return;
    }
    saveSection({ model_rpc_workers: workers });
  };

  const handleStorage = (values: { backend?: string; bucket?: string; endpoint?: string }) => {
    const payload: Record<string, unknown> = {
      storage_backend: values.backend,
      storage_bucket: values.bucket,
      storage_endpoint: storageMode === 'custom' ? values.endpoint : '',
    };
    saveSection(payload);
  };

  const handleNfs = async (values: { roots?: NfsRootFormValues[] }) => {
    const entries = values.roots || [];
    if (entries.some((item) => {
      const separator = item.endpoint.trim().indexOf(':');
      return separator < 1 || !item.endpoint.trim().slice(separator + 1).startsWith('/');
    })) {
      message.error(t('pages.settings.nfs.endpointInvalid'));
      return;
    }
    const roots = entries.map((item) => {
      const endpoint = item.endpoint.trim();
      const separator = endpoint.indexOf(':');
      return {
        id: item.id,
        label: item.label || '',
        tenants: item.tenants?.length ? item.tenants : [],
        server: endpoint.slice(0, separator),
        export: endpoint.slice(separator + 1),
        mount_path: item.mount_path.trim(),
      };
    });
    await saveSection({ model_nfs_roots: roots });
  };

  const handleNfsTest = async (index: number) => {
    try {
      await nfsForm.validateFields([
        ['roots', index, 'endpoint'],
        ['roots', index, 'mount_path'],
      ]);
    } catch {
      return;
    }
    const root = (nfsForm.getFieldValue('roots') as NfsRootFormValues[])[index];
    setNfsTestingIndex(index);
    setNfsTestResults((current) => ({ ...current, [index]: {} }));
    try {
      const res = await settingsApi.testNfs({
        endpoint: root.endpoint.trim(),
        mount_path: root.mount_path.trim(),
      });
      setNfsTestResults((current) => ({ ...current, [index]: res.data }));
    } catch (e: unknown) {
      const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      setNfsTestResults((current) => ({
        ...current,
        [index]: { ok: false, message: detail || t('pages.settings.nfs.testFailed') },
      }));
    } finally {
      setNfsTestingIndex(null);
    }
  };

  const handleRegistry = (values: {
    host?: string; project?: string; username?: string; password?: string; insecure?: boolean;
  }) => {
    // password left empty = keep the stored one (never echoed back)
    const patch: Record<string, unknown> = {
      container_registry_host: values.host,
      container_registry_project: values.project,
      container_registry_username: values.username,
      container_registry_insecure: values.insecure,
    };
    if (values.password) patch.container_registry_password = values.password;
    saveSection(patch);
  };

  // Test uses the CURRENT form values (unsaved edits included); an empty
  // password field makes the backend fall back to the stored one.
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; message?: string; project?: string; repo_count?: number } | null>(null);
  const handleRegistryTest = async () => {
    const values = await registryForm.validateFields();
    setTesting(true);
    setTestResult(null);
    try {
      const res = await settingsApi.testRegistry({
        host: values.host,
        project: values.project,
        username: values.username,
        password: values.password,
        insecure: values.insecure,
      });
      setTestResult(res.data);
    } catch (e: unknown) {
      const msg = (e as { response?: { data?: { detail?: string; message?: string } } })?.response?.data;
      setTestResult({ ok: false, message: msg?.detail || msg?.message || 'request failed' });
    } finally {
      setTesting(false);
    }
  };

  const handleTraining = (values: {
    trainerCpuRequest?: string;
    trainerCpuLimit?: string;
    trainerMemoryRequest?: string;
    trainerMemoryLimit?: string;
    trainerGpuRequest?: string;
  }) => {
    saveSection({
      trainer_cpu_request: values.trainerCpuRequest,
      trainer_cpu_limit: values.trainerCpuLimit,
      trainer_memory_request: values.trainerMemoryRequest,
      trainer_memory_limit: values.trainerMemoryLimit,
      trainer_gpu_request: values.trainerGpuRequest,
    });
  };

  // Silicon and userspace stack are one decision: the vendor is chosen first
  // and it decides which backends the entry may declare (Vulkan runs everywhere,
  // cuda/hip/sycl are vendor-private). Product names stay untranslated.
  const rpcVendorOptions = (Object.keys(RPC_VENDOR_LABELS) as RpcWorkerVendor[])
    .map(value => ({ value, label: RPC_VENDOR_LABELS[value] }));

  if (!isAdmin) {
    return (
      <Card>
        <PageHeader title={t('pages.settings.title')} subtitle={t('pages.settings.noPermission')} />
        <Alert message={t('pages.settings.noPermission')} type="warning" />
      </Card>
    );
  }

  return (
    <Card>
      <PageHeader title={t('pages.settings.title')} subtitle={t('pages.settings.subtitle')} />
      {loading ? (
        <div style={{ textAlign: 'center', padding: 64 }}>...</div>
      ) : (
        <Tabs defaultActiveKey="health">
          <TabPane tab={t('pages.settings.tabHealth')} key="health">
            <SystemHealth />
          </TabPane>

          <TabPane tab={t('pages.settings.tabGeneral')} key="general">
            <Form form={generalForm} layout="vertical" onFinish={handleGeneral} style={{ marginTop: 16 }}>
              <Form.Item name="platformName" label={t('pages.settings.general.platformName')} rules={[{ required: true }]}>
                <Input placeholder="NereidForge" />
              </Form.Item>
              <Form.Item name="maxGpusPerJob" label={t('pages.settings.general.maxGpusPerJob')}>
                <InputNumber min={1} max={64} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item>
                <Button type="primary" htmlType="submit" loading={saving}>{t('pages.settings.general.save')}</Button>
              </Form.Item>
            </Form>
            <Divider orientation="left">{t('pages.settings.rpcWorkers.title')}</Divider>
            <Alert
              type="info"
              showIcon
              message={t('pages.settings.rpcWorkers.hint')}
              style={{ marginBottom: 16 }}
            />
            <Form form={rpcForm} layout="vertical" onFinish={handleRpcWorkers}>
              <Form.List name="workers">
                {(fields, { add, remove }) => (
                  <>
                    {fields.map(field => (
                      <Card key={field.key} size="small" style={{ marginBottom: 12 }}>
                        <Form.Item
                          name={[field.name, 'endpoint']}
                          label={t('pages.settings.rpcWorkers.endpoint')}
                          rules={[{ required: true, message: t('pages.settings.rpcWorkers.endpointRequired') }]}
                        >
                          <Input placeholder="rpc-worker.lan:50052" autoComplete="off" />
                        </Form.Item>
                        <Form.Item name={[field.name, 'label']} label={t('pages.settings.rpcWorkers.label')}>
                          <Input placeholder="AMD RX 9060 XT" autoComplete="off" />
                        </Form.Item>
                        <Form.Item name={[field.name, 'node']} label={t('pages.settings.rpcWorkers.node')}>
                          <Input placeholder="amd-9060xt" autoComplete="off" />
                        </Form.Item>
                        <Form.Item
                          name={[field.name, 'gpu_count']}
                          label={t('pages.settings.rpcWorkers.gpuCount')}
                          extra={t('pages.settings.rpcWorkers.gpuCountHint')}
                        >
                          <InputNumber min={1} max={64} style={{ width: '100%' }} />
                        </Form.Item>
                        <Row gutter={16}>
                          <Col xs={24} sm={12}>
                            <Form.Item
                              name={[field.name, 'vendor']}
                              label={t('pages.settings.rpcWorkers.vendor')}
                              extra={t('pages.settings.rpcWorkers.vendorHint')}
                              rules={[{
                                required: true,
                                message: t('pages.settings.rpcWorkers.vendorRequired'),
                              }]}
                            >
                              <Select
                                options={rpcVendorOptions}
                                onChange={(raw) => {
                                  // The option list is built from the vendor
                                  // union, so the runtime value is always a
                                  // member; the cast keeps antd's loose Select
                                  // typing out of the label lookups below.
                                  const next = raw as RpcWorkerVendor;
                                  // Switching silicon invalidates a backend the
                                  // new vendor cannot drive. The value is reset
                                  // to Vulkan (legal everywhere, so it is the
                                  // default an operator keeps) and announced,
                                  // rather than left as a validation error the
                                  // operator has to discover by submitting.
                                  const allowed = rpcBackendOptionsForVendor(next);
                                  const current = rpcForm.getFieldValue(
                                    ['workers', field.name, 'backend'],
                                  );
                                  if (current && !allowed.includes(current as RpcWorkerBackend)) {
                                    rpcForm.setFieldValue(
                                      ['workers', field.name, 'backend'],
                                      allowed[0] ?? undefined,
                                    );
                                    message.info(
                                      t('pages.settings.rpcWorkers.backendResetOnVendorChange', {
                                        vendor: RPC_VENDOR_LABELS[next],
                                        backend: RPC_BACKEND_LABELS[current as RpcWorkerBackend],
                                      }),
                                    );
                                  }
                                }}
                              />
                            </Form.Item>
                          </Col>
                          <Col xs={24} sm={12}>
                            {/* The option list is derived from the vendor above,
                                so an impossible pairing can never be picked. */}
                            <Form.Item
                              noStyle
                              shouldUpdate={(previous, current) => (
                                previous.workers?.[field.name]?.vendor
                                !== current.workers?.[field.name]?.vendor
                              )}
                            >
                              {({ getFieldValue }) => {
                                const vendor = getFieldValue([
                                  'workers', field.name, 'vendor',
                                ]) as RpcWorkerVendor | '' | undefined;
                                const options = rpcBackendOptionsForVendor(vendor);
                                return (
                                  <Form.Item
                                    name={[field.name, 'backend']}
                                    label={t('pages.settings.rpcWorkers.backend')}
                                    extra={t('pages.settings.rpcWorkers.backendHint')}
                                    rules={[{
                                      required: true,
                                      message: t('pages.settings.rpcWorkers.backendRequired'),
                                    }]}
                                  >
                                    <Select
                                      options={options.map(value => ({
                                        value,
                                        label: RPC_BACKEND_LABELS[value],
                                      }))}
                                      disabled={!vendor}
                                      placeholder={
                                        vendor
                                          ? undefined
                                          : t('pages.settings.rpcWorkers.backendVendorFirst')
                                      }
                                    />
                                  </Form.Item>
                                );
                              }}
                            </Form.Item>
                          </Col>
                        </Row>
                        <Form.Item
                          name={[field.name, 'device_group']}
                          label={t('pages.settings.rpcWorkers.deviceGroup')}
                          extra={t('pages.settings.rpcWorkers.deviceGroupHelp')}
                          rules={[{
                            // Mirror the backend device_group contract so an
                            // invalid group is rejected before the save call.
                            pattern: /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/,
                            message: t('pages.settings.rpcWorkers.deviceGroupInvalid'),
                          }]}
                        >
                          <Input maxLength={128} placeholder="gpu-node-a-card-0" autoComplete="off" />
                        </Form.Item>
                        <Form.Item
                          name={[field.name, 'deployment_namespace']}
                          label={t('pages.settings.rpcWorkers.deploymentNamespace')}
                          extra={t('pages.settings.rpcWorkers.bindingHint')}
                        >
                          <Input placeholder="llm-serving" autoComplete="off" />
                        </Form.Item>
                        <Form.Item name={[field.name, 'deployment_name']} label={t('pages.settings.rpcWorkers.deploymentName')}>
                          <Input placeholder="rpc-rx9060xt" autoComplete="off" />
                        </Form.Item>
                        <Form.Item name={[field.name, 'service']} label={t('pages.settings.rpcWorkers.service')}>
                          <Input placeholder="rpc-rx9060xt" autoComplete="off" />
                        </Form.Item>
                        <Button danger onClick={() => remove(field.name)}>
                          {t('pages.settings.rpcWorkers.remove')}
                        </Button>
                      </Card>
                    ))}
                    <Button onClick={() => add({
                      endpoint: '', label: '', node: '', gpu_count: 1,
                      vendor: '', backend: '', device_group: '',
                      deployment_namespace: '', deployment_name: '', service: '',
                    })}>
                      {t('pages.settings.rpcWorkers.add')}
                    </Button>
                  </>
                )}
              </Form.List>
              <Form.Item style={{ marginTop: 16 }}>
                <Button type="primary" htmlType="submit" loading={saving}>
                  {t('pages.settings.rpcWorkers.save')}
                </Button>
              </Form.Item>
            </Form>
          </TabPane>

          <TabPane tab={t('pages.settings.tabStorage')} key="storage">
            <Form form={storageForm} layout="vertical" onFinish={handleStorage} style={{ marginTop: 16 }}>
              <Form.Item name="backend" label={t('pages.settings.storage.backend')}>
                <Select
                  options={[
                    { value: 'seaweedfs', label: 'SeaweedFS (S3)' },
                    { value: 'minio', label: 'MinIO (S3)' },
                  ]}
                />
              </Form.Item>
              <Form.Item name="bucket" label={t('pages.settings.storage.bucket')}>
                <Input placeholder="nereidforge" />
              </Form.Item>
              <Form.Item label={t('pages.settings.storage.endpointMode')}>
                <Radio.Group value={storageMode} onChange={(e) => setStorageMode(e.target.value)}>
                  <Radio value="cluster">{t('pages.settings.storage.endpointCluster')}</Radio>
                  <Radio value="custom">{t('pages.settings.storage.endpointCustom')}</Radio>
                </Radio.Group>
              </Form.Item>
              {storageMode === 'custom' ? (
                <Form.Item
                  name="endpoint"
                  label={t('pages.settings.storage.endpoint')}
                  rules={[{ required: true, message: t('pages.settings.storage.endpointRequired') }]}
                >
                  <Input placeholder={t('pages.settings.storage.endpointPlaceholder')} />
                </Form.Item>
              ) : (
                <Alert type="info" showIcon message={t('pages.settings.storage.endpointClusterDesc')} />
              )}
              <Form.Item>
                <Button type="primary" htmlType="submit" loading={saving}>{t('pages.settings.storage.save')}</Button>
              </Form.Item>
            </Form>
            <Divider orientation="left">{t('pages.settings.nfs.title')}</Divider>
            <Form
              form={nfsForm}
              layout="vertical"
              onFinish={handleNfs}
              onValuesChange={() => setNfsTestResults({})}
              style={{ marginTop: 16 }}
            >
              <Alert
                type="info"
                showIcon
                message={t('pages.settings.nfs.hint')}
                style={{ marginBottom: 16 }}
              />
              <Form.List name="roots">
                {(fields, { add, remove }) => (
                  <>
                    {fields.map((field) => {
                      const result = nfsTestResults[field.name];
                      return (
                        <Card
                          key={field.key}
                          size="small"
                          title={t('pages.settings.nfs.libraryTitle', { number: field.name + 1 })}
                          extra={(
                            <Button type="link" danger onClick={() => remove(field.name)}>
                              {t('pages.settings.nfs.remove')}
                            </Button>
                          )}
                          style={{ marginBottom: 16 }}
                        >
                          <Form.Item name={[field.name, 'id']} hidden><Input /></Form.Item>
                          <Form.Item name={[field.name, 'label']} hidden><Input /></Form.Item>
                          <Form.Item name={[field.name, 'tenants']} hidden><Select mode="multiple" /></Form.Item>
                          <Form.Item
                            name={[field.name, 'endpoint']}
                            label={t('pages.settings.nfs.endpoint')}
                            extra={t('pages.settings.nfs.endpointHint')}
                            rules={[{ required: true, message: t('pages.settings.nfs.endpointRequired') }]}
                          >
                            <Input placeholder="nfs.example.com:/exports/models" autoComplete="off" />
                          </Form.Item>
                          <Form.Item
                            name={[field.name, 'mount_path']}
                            label={t('pages.settings.nfs.mountPath')}
                            extra={t('pages.settings.nfs.mountPathHint')}
                            rules={[{ required: true, message: t('pages.settings.nfs.mountPathRequired') }]}
                          >
                            <Input placeholder="/mnt/nfs/models" autoComplete="off" />
                          </Form.Item>
                          <Space direction="vertical" style={{ width: '100%' }}>
                            <Button
                              loading={nfsTestingIndex === field.name}
                              onClick={() => handleNfsTest(field.name)}
                            >
                              {t('pages.settings.nfs.test')}
                            </Button>
                            {result?.message && (
                              <Alert
                                type={result.ok ? 'success' : 'error'}
                                showIcon
                                message={result.ok
                                  ? t('pages.settings.nfs.testOk')
                                  : `${t('pages.settings.nfs.testFail')}: ${result.message}`}
                              />
                            )}
                          </Space>
                        </Card>
                      );
                    })}
                    <Button
                      onClick={() => {
                        const current = (nfsForm.getFieldValue('roots') || []) as NfsRootFormValues[];
                        const used = new Set(current.map((root) => root.id));
                        let id = 'models';
                        let suffix = 1;
                        while (used.has(id)) {
                          suffix += 1;
                          id = `models-${suffix}`;
                        }
                        add({
                          id,
                          label: '',
                          tenants: ['*'],
                          endpoint: '',
                          mount_path: `/mnt/nfs/${id}`,
                        });
                      }}
                    >
                      {t('pages.settings.nfs.add')}
                    </Button>
                  </>
                )}
              </Form.List>
              <Form.Item style={{ marginTop: 16 }}>
                <Button type="primary" htmlType="submit" loading={saving}>
                  {t('pages.settings.nfs.save')}
                </Button>
              </Form.Item>
            </Form>
          </TabPane>

          {/* KFP connection is deployment config (configs/config.{dev,prod}.yaml
              kfp.host — cluster svc in prod, port-forward in dev), same policy
              as the Model Registry: not user-editable at runtime. Pipeline
              submission health surfaces on the Training page / API logs. */}

          {/* Model Registry (Kubeflow hub) intentionally has NO settings tab:
              its address is deployment config (configs/config.{dev,prod}.yaml
              hub.host — cluster-internal svc in prod, port-forward in dev),
              not a user-facing runtime setting. Health shows on the Models
              page and in API startup logs. */}

          <TabPane tab={t('pages.settings.tabRegistry')} key="registry">
            <Form form={registryForm} layout="vertical" onFinish={handleRegistry} style={{ marginTop: 16 }}>
              <Alert type="info" showIcon message={t('pages.settings.registry.hint')} style={{ marginBottom: 16 }} />
              <Form.Item name="host" label={t('pages.settings.registry.host')} rules={[{ required: true }]}>
                <Input placeholder="ghcr.io" />
              </Form.Item>
              <Form.Item name="project" label={t('pages.settings.registry.project')} rules={[{ required: true }]}>
                <Input placeholder="nereidai" />
              </Form.Item>
              <Form.Item name="username" label={t('pages.settings.registry.username')}>
                <Input placeholder="admin" autoComplete="off" />
              </Form.Item>
              <Form.Item
                name="password"
                label={t('pages.settings.registry.password')}
                extra={t('pages.settings.registry.passwordHint')}
              >
                <Input.Password placeholder="••••••••" autoComplete="new-password" />
              </Form.Item>
              <Form.Item name="insecure" label={t('pages.settings.registry.insecure')} valuePropName="checked">
                <Switch />
              </Form.Item>
              <Form.Item>
                <Space>
                  <Button type="primary" htmlType="submit" loading={saving}>{t('pages.settings.registry.save')}</Button>
                  <Button loading={testing} onClick={handleRegistryTest}>
                    {t('pages.settings.registry.test')}
                  </Button>
                </Space>
                {testResult && (
                  <Alert
                    type={testResult.ok ? 'success' : 'error'}
                    showIcon
                    style={{ marginTop: 12 }}
                    message={
                      testResult.ok
                        ? `${t('pages.settings.registry.testOk')} — ${testResult.project}${typeof testResult.repo_count === 'number' ? ` · ${testResult.repo_count} ${t('pages.settings.registry.reposUnit')}` : ''}`
                        : `${t('pages.settings.registry.testFail')}${testResult.message ? `：${testResult.message}` : ''}`
                    }
                  />
                )}
              </Form.Item>
            </Form>
          </TabPane>

          <TabPane tab={t('pages.settings.tabTraining')} key="training">
            <Form form={trainingForm} layout="vertical" onFinish={handleTraining} style={{ marginTop: 16 }}>
              <Alert type="info" showIcon message={t('pages.settings.training.hint')} style={{ marginBottom: 16 }} />
              <Form.Item name="trainerCpuRequest" label={t('pages.settings.training.trainerCpuRequest')}>
                <Input placeholder="4" />
              </Form.Item>
              <Form.Item name="trainerCpuLimit" label={t('pages.settings.training.trainerCpuLimit')}>
                <Input placeholder="8" />
              </Form.Item>
              <Form.Item name="trainerMemoryRequest" label={t('pages.settings.training.trainerMemoryRequest')}>
                <Input placeholder="8Gi" />
              </Form.Item>
              <Form.Item name="trainerMemoryLimit" label={t('pages.settings.training.trainerMemoryLimit')}>
                <Input placeholder="16Gi" />
              </Form.Item>
              <Form.Item name="trainerGpuRequest" label={t('pages.settings.training.trainerGpuRequest')}>
                <InputNumber min={0} max={8} style={{ width: '100%' }} />
              </Form.Item>
              <Form.Item>
                <Button type="primary" htmlType="submit" loading={saving}>{t('pages.settings.training.save')}</Button>
              </Form.Item>
            </Form>
          </TabPane>

          <TabPane tab={t('pages.settings.tabTenants')} key="tenants">
            <Tabs defaultActiveKey="tenants" size="small">
              <TabPane tab={t('pages.settings.tenants.title')} key="tenants">
                <TenantsManagement />
              </TabPane>
              <TabPane tab={t('pages.settings.users.title')} key="users">
                <UsersManagement tenants={tenants} />
              </TabPane>
            </Tabs>
          </TabPane>

          <TabPane tab={t('pages.settings.tabAudit')} key="audit">
            <AuditLogs />
          </TabPane>

          <TabPane tab={t('pages.settings.tabPlugins')} key="plugins">
            <Alert message={t('pages.settings.plugins.hint')} type="info" />
          </TabPane>
        </Tabs>
      )}
    </Card>
  );
};

export default Settings;
