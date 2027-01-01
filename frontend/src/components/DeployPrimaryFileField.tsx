// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

/**
 * DeployPrimaryFileField chooses which primary artifact a deployment serves.
 *
 * One model version can hold several primary artifacts — a single model
 * directory commonly carries every GGUF quantization — while the registry row
 * records only the one chosen at import. This field lists the version's own
 * files, keeps the entries its artifact format recognizes as a primary, and
 * asks for a choice only when one is real: a single candidate is preselected
 * and shown read-only, and a version with no recognized primary renders
 * nothing so the request omits `primary_file` and the backend keeps the
 * recorded one.
 *
 * The candidate set is deliberately the version's listing and never a
 * free-form path. That keeps the dialog honest about what can be served, and
 * the backend re-validates the same rule (bundle-relative, listed, and a
 * primary for the declared format) before it enqueues a task, so a stale or
 * forged value fails there instead of redirecting serving somewhere else.
 */

import React, { useEffect, useMemo, useState } from 'react';
import { Form, Select } from 'antd';
import { useTranslation } from 'react-i18next';
import { modelApi } from '@api/endpoints';
import type { ArtifactFormatDescriptor, ModelVersionFile } from '../types/api';

interface DeployPrimaryFileFieldProps {
  /** Registry model id whose version files are listed. */
  modelId: string;
  /** Version label whose primary artifacts are offered. */
  version: string;
  /**
   * Catalog entry matching the version's `artifact_format`. Without it the
   * primary rule is unknown, so no choice is offered rather than guessing from
   * a filename.
   */
  formatDescriptor?: ArtifactFormatDescriptor | null;
}

/**
 * primaryArtifactCandidates filters a file listing down to the entries its
 * format recognizes as a primary.
 *
 * The rule mirrors the backend's `artifact_format_for_primary`: exact root
 * primary names and primary suffixes only. A HuggingFace bundle therefore
 * yields its single `config.json` (not every weight shard), and a directory of
 * quantizations yields one entry per `.gguf`. Comparisons are case-insensitive
 * because storage keys are, while the returned names keep their original case
 * so the submitted value matches the listing byte for byte.
 *
 * @param files Listing entries; an empty or null listing yields no candidates.
 * @param descriptor Format rule to apply; null yields no candidates.
 * @returns Sorted, de-duplicated relative artifact names.
 */
const primaryArtifactCandidates = (
  files: ModelVersionFile[] | null,
  descriptor: ArtifactFormatDescriptor | null | undefined,
): string[] => {
  if (!files || !descriptor) return [];
  const names = descriptor.primary_names ?? [];
  const suffixes = descriptor.primary_extensions ?? [];
  const isPrimary = (name: string): boolean => {
    const lowered = name.toLowerCase();
    return names.some(candidate => lowered === candidate.toLowerCase())
      || suffixes.some(suffix => lowered.endsWith(suffix.toLowerCase()));
  };
  return Array.from(new Set(files.map(file => file.name)))
    .filter(isPrimary)
    .sort();
};

/** DeployPrimaryFileField renders the primary-artifact choice inside the deploy form. */
const DeployPrimaryFileField: React.FC<DeployPrimaryFileFieldProps> = ({
  modelId, version, formatDescriptor,
}) => {
  const { t } = useTranslation();
  const form = Form.useFormInstance();
  // null means "not loaded yet": rendering the choice from a stale or empty
  // listing would either hide a real choice or invent one.
  const [files, setFiles] = useState<ModelVersionFile[] | null>(null);

  useEffect(() => {
    if (!modelId || !version) {
      setFiles(null);
      return undefined;
    }
    let alive = true;
    setFiles(null);
    modelApi.getVersionFiles(modelId, version)
      .then(response => {
        if (alive) setFiles(response.data.files ?? []);
      })
      .catch(() => {
        // A listing failure must not block deployment: fall back to the
        // recorded primary instead of failing the dialog.
        if (alive) setFiles([]);
      });
    return () => {
      alive = false;
    };
  }, [modelId, version]);

  const candidates = useMemo(
    () => primaryArtifactCandidates(files, formatDescriptor),
    [files, formatDescriptor],
  );

  useEffect(() => {
    // Exactly one candidate is an answer, not a question, so the operator does
    // not have to open a dropdown to confirm what the registry already knows.
    if (candidates.length !== 1) return;
    if (form.getFieldValue('primary_file') !== candidates[0]) {
      form.setFieldValue('primary_file', candidates[0]);
    }
  }, [candidates, form]);

  if (candidates.length === 0) {
    // Still loading, or this version has no recognized primary. The version
    // card above already names the recorded file and no form field means the
    // request omits `primary_file` for the backend to fall back on.
    return null;
  }

  const single = candidates.length === 1;
  return (
    <Form.Item
      name="primary_file"
      label={t('pages.models.primaryArtifact')}
      extra={t('pages.models.primaryArtifactHint')}
      rules={single ? undefined : [{ required: true, message: t('pages.models.primaryArtifactRequired') }]}
    >
      <Select
        disabled={single}
        options={candidates.map(name => ({ value: name, label: name }))}
        placeholder={t('pages.models.primaryArtifact')}
        showSearch
      />
    </Form.Item>
  );
};

export default DeployPrimaryFileField;