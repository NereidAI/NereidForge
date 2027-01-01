// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * Show one deployment's parameters: what the operator asked for and what is
 * actually running.
 *
 * A deployed service row used to expose only identity plus live status, so an
 * operator debugging a slow or OOMing predictor had no way to see the request
 * that produced it — the choices lived in a queued task that can be cancelled,
 * superseded or pruned, and the real values were buried in the predictor's
 * shell command. This drawer groups the persisted `deploy_request` snapshot by
 * concern and puts the live command beside it, because the two diverge when the
 * InferenceService is edited out-of-band and that divergence is the thing worth
 * seeing.
 *
 * Invariants:
 * - `deploy_request` may be absent entirely (deployments made before snapshots
 *   existed). That renders an explicit "not recorded" notice rather than a panel
 *   of blanks, which would be indistinguishable from a deployment with no
 *   choices.
 * - Never render a value the backend did not send. Every field is optional, so
 *   an omitted key renders a dash and never an invented default.
 */

import React from 'react';
import { Alert, Descriptions, Drawer, Tag, Typography } from 'antd';
import { useTranslation } from 'react-i18next';
import type { DeployedService } from '@nftypes/api';

interface DeploymentDetailDrawerProps {
  /** The deployment row to describe, or null to keep the drawer closed. */
  service: DeployedService | null;
  /** Close the drawer. */
  onClose: () => void;
}

/** Render an optional scalar as text, with a dash when the key was never sent. */
const value = (text?: string | number | null): React.ReactNode =>
  text === undefined || text === null || text === '' ? '-' : String(text);

/** Render an optional list as comma-separated text, or a dash when empty. */
const listValue = (items?: string[] | null): React.ReactNode =>
  items && items.length ? items.join(', ') : '-';

/** Render an optional boolean as a Chinese/English-friendly yes/no tag. */
const boolValue = (flag: boolean | undefined, yes: string, no: string): React.ReactNode =>
  flag ? <Tag color="green">{yes}</Tag> : <Tag>{no}</Tag>;

/**
 * Render one option mapping as a key/value grid, or a dash when empty.
 *
 * Nested objects are flattened to JSON so an unexpected option shape is still
 * readable instead of rendering [object Object].
 */
const optionsBlock = (options: Record<string, unknown> | undefined): React.ReactNode => {
  const entries = Object.entries(options || {});
  if (!entries.length) return '-';
  return (
    <Descriptions
      size="small"
      column={2}
      items={entries.map(([key, optionValue]) => ({
        key,
        label: <Typography.Text code>{key}</Typography.Text>,
        children: typeof optionValue === 'object' && optionValue !== null
          ? JSON.stringify(optionValue)
          : String(optionValue),
      }))}
    />
  );
};

/**
 * DeploymentDetailDrawer opens the parameter detail for one service row.
 *
 * `service === null` keeps the drawer closed; the caller passes the row it is
 * showing. The drawer is unmounted between opens so a stale snapshot from a
 * previous row never lingers.
 */
const DeploymentDetailDrawer: React.FC<DeploymentDetailDrawerProps> = ({ service, onClose }) => {
  const { t } = useTranslation();
  const snapshot = service?.deploy_request;

  return (
    <Drawer
      width={720}
      title={service ? `${t('pages.deployments.detail')} · ${service.name}` : t('pages.deployments.detail')}
      open={!!service}
      onClose={onClose}
      destroyOnHidden
    >
      {service && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
          {/* Rollout failure first: this is the reason someone opened the
              drawer, and the list's status column only carries it as a tooltip
              since the dedicated error column was folded into here. */}
          {service.error && (
            <Alert
              type="error"
              showIcon
              message={t('pages.deployments.error')}
              description={
                <Typography.Paragraph style={{ whiteSpace: 'pre-wrap', fontSize: 12, margin: 0 }}>
                  {service.error}
                </Typography.Paragraph>
              }
            />
          )}

          {/* Identity: which object this deployment is and where it landed. */}
          <section>
            <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailIdentity')}</Typography.Title>
            <Descriptions
              size="small"
              bordered
              column={1}
              items={[
                { key: 'service', label: t('pages.deployments.service'), children: service.name },
                { key: 'namespace', label: t('pages.deployments.namespace'), children: service.namespace },
                { key: 'runtime', label: t('pages.deployments.runtime'), children: value(snapshot?.runtime_type || service.runtime) },
                { key: 'domain', label: t('pages.models.domain'), children: value(service.domain) },
                { key: 'created', label: t('pages.deployments.createdAt'), children: service.age || '-' },
              ]}
            />
          </section>

          {/* Placement and capacity: the numbers that decide scheduling. */}
          <section>
            <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailResources')}</Typography.Title>
            <Descriptions
              size="small"
              bordered
              column={2}
              items={[
                { key: 'gpu', label: t('pages.models.gpu'), children: value(snapshot?.gpu) },
                { key: 'gpu_count', label: t('pages.models.gpuCount'), children: value(snapshot?.gpu_count) },
                { key: 'cpu_request', label: t('pages.models.cpuRequest'), children: value(snapshot?.cpu_request) },
                { key: 'memory_request', label: t('pages.models.memoryRequest'), children: value(snapshot?.memory_request) },
                { key: 'node', label: t('pages.deployments.node'), children: value(snapshot?.node) },
                { key: 'nodes', label: t('pages.deployments.nodePool'), children: listValue(snapshot?.nodes) },
                {
                  key: 'colocate',
                  label: t('pages.deployments.colocate'),
                  children: boolValue(snapshot?.colocate_predictor, t('common.yes'), t('common.no')),
                },
              ]}
            />
          </section>

          {/* Artifact: what the predictor actually loads. */}
          <section>
            <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailArtifact')}</Typography.Title>
            <Descriptions
              size="small"
              bordered
              column={1}
              items={[
                { key: 'format', label: t('pages.models.artifactFormat'), children: value(snapshot?.artifact_format) },
                { key: 'primary', label: t('pages.models.primaryFile'), children: value(snapshot?.primary_file) },
                {
                  key: 'image',
                  label: t('pages.deployments.image'),
                  children: (
                    <Typography.Text style={{ wordBreak: 'break-all', fontSize: 12 }}>
                      {value(snapshot?.runtime_image || service.image)}
                    </Typography.Text>
                  ),
                },
                {
                  key: 'uri',
                  label: t('pages.deployments.modelUri'),
                  children: (
                    <Typography.Text style={{ wordBreak: 'break-all', fontSize: 12 }}>
                      {value(snapshot?.model_uri || service.model_uri)}
                    </Typography.Text>
                  ),
                },
              ]}
            />
          </section>

          {/* Runtime tuning: context length and the per-runtime option maps. */}
          <section>
            <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailRuntime')}</Typography.Title>
            <Descriptions
              size="small"
              bordered
              column={1}
              items={[
                { key: 'max_model_len', label: t('pages.models.maxModelLen'), children: value(snapshot?.max_model_len) },
                { key: 'tensor_parallel', label: t('pages.models.tensorParallelSize'), children: value(snapshot?.tensor_parallel_size) },
              ]}
            />
            <Descriptions
              size="small"
              bordered
              column={1}
              style={{ marginTop: 12 }}
              items={[
                {
                  key: 'llama_cpp',
                  label: 'llama.cpp',
                  children: optionsBlock(snapshot?.llama_cpp_options),
                },
                {
                  key: 'vllm',
                  label: 'vLLM',
                  children: optionsBlock(snapshot?.vllm_options),
                },
              ]}
            />
          </section>

          {/* RPC topology: which Workers this deployment is bound to. */}
          {snapshot && (
            <section>
              <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailRpc')}</Typography.Title>
              <Descriptions
                size="small"
                bordered
                column={1}
                items={[
                  { key: 'selection', label: t('pages.deployments.rpcSelection'), children: value(snapshot.rpc_selection) },
                  { key: 'servers', label: t('pages.deployments.rpcServers'), children: listValue(snapshot.rpc_servers) },
                  { key: 'worker_nodes', label: t('pages.models.rpcWorkerNodes'), children: listValue(snapshot.rpc_worker_nodes) },
                ]}
              />
            </section>
          )}

          {/* Ground truth: the command the container is really running. */}
          <section>
            <Typography.Title level={5} style={{ marginBottom: 8 }}>{t('pages.deployments.detailLiveCommand')}</Typography.Title>
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 12 }}
              message={t('pages.deployments.detailLiveCommandHint')}
            />
            {service.live_command && service.live_command.length ? (
              <Typography.Paragraph>
                <pre style={{ whiteSpace: 'pre-wrap', fontSize: 12, margin: 0 }}>
                  {service.live_command.join('\n')}
                </pre>
              </Typography.Paragraph>
            ) : (
              <Typography.Text type="secondary">{t('pages.deployments.detailLiveCommandUnavailable')}</Typography.Text>
            )}
          </section>

          {/* Pre-snapshot deployments have no choices to show; say so plainly. */}
          {!snapshot && (
            <Alert
              type="warning"
              showIcon
              message={t('pages.deployments.detailNoSnapshot')}
            />
          )}
        </div>
      )}
    </Drawer>
  );
};

export default DeploymentDetailDrawer;