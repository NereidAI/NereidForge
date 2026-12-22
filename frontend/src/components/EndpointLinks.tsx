// Copyright (C) 2026 YIQISOFT
// SPDX-License-Identifier: Apache-2.0

/**
 * Render external and in-cluster inference endpoints as separate copyable rows.
 *
 * OpenAI-compatible deployments can have both a trusted-LAN external base URL
 * and a cluster-local URL. Choosing one with an external-first expression hid
 * the cluster address, so this component preserves every supplied OpenAI URL
 * and uses the legacy service URL only when neither OpenAI field is present.
 */

import React from 'react';
import { Space, Typography } from 'antd';
import { useTranslation } from 'react-i18next';
import { buildEndpointLinks } from '../utils/serving';

interface EndpointLinksProps {
  /** External OpenAI-compatible base URL, when an ingress domain exists. */
  openaiBaseUrl?: string | null;
  /** Cluster-local OpenAI-compatible base URL for in-cluster clients. */
  openaiClusterUrl?: string | null;
  /** Legacy KServe/ingress URL used by non-LLM services and older responses. */
  serviceUrl?: string | null;
}

/** EndpointLinks displays all distinct available URLs and an empty-cell dash. */
const EndpointLinks: React.FC<EndpointLinksProps> = ({
  openaiBaseUrl,
  openaiClusterUrl,
  serviceUrl,
}) => {
  const { t } = useTranslation();
  const links = buildEndpointLinks(openaiBaseUrl, openaiClusterUrl, serviceUrl);
  if (!links.length) return <Typography.Text type="secondary">-</Typography.Text>;

  return (
    <Space direction="vertical" size={2} style={{ width: '100%' }}>
      {links.map(link => {
        const label = link.kind === 'external'
          ? t('pages.models.openaiExternal')
          : link.kind === 'cluster' ? t('pages.models.openaiCluster') : '';
        return (
          <div
            key={link.kind}
            style={{ display: 'flex', alignItems: 'center', gap: 4, minWidth: 0 }}
          >
            {label && (
              <Typography.Text type="secondary" style={{ fontSize: 11, whiteSpace: 'nowrap' }}>
                {label}:
              </Typography.Text>
            )}
            <Typography.Text
              copyable={{ text: link.url }}
              ellipsis={{ tooltip: link.url }}
              style={{ maxWidth: 220, fontSize: 12 }}
            >
              {link.url}
            </Typography.Text>
          </div>
        );
      })}
    </Space>
  );
};

export default EndpointLinks;
