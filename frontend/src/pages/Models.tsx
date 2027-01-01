// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

import React, { useState, useEffect, useRef, useMemo } from 'react';
import { Table, Button, Space, Modal, Form, Input, Select, AutoComplete, Card, Upload, Tag, Tooltip, Typography, Progress, Spin, Empty, Alert, Popconfirm } from 'antd';
import { DownOutlined, CloudServerOutlined, CloudUploadOutlined, UploadOutlined, StopOutlined, EyeOutlined, ExperimentOutlined, InboxOutlined, DeleteOutlined } from '@ant-design/icons';
import { useTranslation } from 'react-i18next';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { message } from 'antd';
import { useAuth } from '../hooks/useAuth';
import { asyncTaskApi, modelApi, settingsApi } from '../api/endpoints';
import type { ComputeResource, RpcWorkerDirectoryEntry } from '../api/endpoints';
import { useAuthStore } from '../store/authStore';
import {
  ArtifactFormatCatalog,
  Model,
  ModelArtifactUpload,
  ModelImportFile,
  ModelImportPreview,
  ModelImportRequest,
  ModelImportSource,
  ModelNfsRoot,
  ModelVersion,
  ModelVersionFile,
  ServingRuntime,
  ServingStatus,
} from '../types/api';
import PageHeader from '@components/PageHeader';
import FilterSearchBar from '@components/FilterSearchBar';
import { HelpButton } from '@components/HelpDrawer';
import StatusBadge from '../components/StatusBadge';
import { useServerTable } from '@hooks/useServerTable';
import { useDebounce } from '@hooks/useDebounce';
import TryModelModal from '../components/TryModelModal';
import EdgePackageModal from '../components/EdgePackageModal';
import DeployPrimaryFileField from '../components/DeployPrimaryFileField';
import ServingCapacityFields, { showDeployWarnings } from '@components/ServingCapacityFields';
import EndpointLinks from '@components/EndpointLinks';
import { apiErrorMessage, primaryCandidatesFromError } from '../utils/apiErrors';
import { formatBytes, formatDateTime } from '../utils/format';
import {
  VLLM_GPU_VENDORS,
  buildServingDeployOptions,
  defaultRpcSelectionForWorkers,
  normalizeLlamaCppOptions,
  normalizeVllmOptions,
  runtimeLabelForMode,
  servingModeForArtifact,
} from '../utils/serving';

// Single source of truth for selectable model task types in the upload forms.
// `sam` = interactive segmentation (Segment Anything) chosen in the video
// annotator; distinct from `segmentation` (YOLOv8 instance-seg weights).
const TASK_TYPE_OPTIONS = ['detection', 'classification', 'segmentation', 'sam', 'text-generation', 'vlm'];

// Sources accepted by model_format.py before conversion dispatch. Removed YOLO
// repository exporters stay unavailable; explicit torch and torchvision remain
// distinct so deployment never guesses a checkpoint's framework semantics.
const SOURCE_OPTIONS = ['auto', 'torchvision', 'torch', 'custom'];

// Any edit to these fields invalidates a resolved revision/manifest preview.
const IMPORT_PREVIEW_FIELDS = new Set([
  'import_source', 'repo_id', 'revision', 'source_uri', 'nfs_root', 'nfs_path',
  'import_token', 'primary_file', 'artifact_format',
]);

const Models: React.FC = () => {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const { tenantId, isSuperAdmin } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const linkedModelRef = searchParams.get('model');
  const linkedVersion = searchParams.get('version');
  // Server-side filters: task-type dropdown plus debounced name search.
  const [taskTypeFilter, setTaskTypeFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const search = useDebounce(searchInput.trim(), 300);
  // Server-side paginated registry list.
  const modelsTable = useServerTable<Model, { task_type?: string; search?: string }>({
    list: (params) => modelApi.list(params),
    defaultPageSize: 10,
    filters: { task_type: taskTypeFilter || undefined, search: search || undefined },
  });
  const { reload: loadModels } = modelsTable;
  const [selectedModel, setSelectedModel] = useState<Model | null>(null);
  // Deployment status lookup (per version)
  const [servingMap, setServingMap] = useState<Record<string, ServingStatus>>({});

  // Fetch the serving state (not-deployed / deploying / ready / failed) for
  // every displayed version. Deploy is async: conversion can take 5-10 min,
  // so statuses are re-polled while any version is still deploying.
  const fetchServingStatuses = React.useCallback(
    async (modelId: string, vers: ModelVersion[]) => {
      const results = await Promise.allSettled(
        vers.map((v) => modelApi.servingStatus(modelId, v.version)),
      );
      const map: Record<string, ServingStatus> = {};
      vers.forEach((v, i) => {
        const r = results[i];
        map[v.version] = r.status === 'fulfilled' ? r.value.data : { deployed: false };
      });
      setServingMap((prev) => ({ ...prev, ...map }));
    },
    [],
  );

  // Server-side paginated version table for the opened model (fetch gated on
  // the modal being open; the stable PG model ID triggers reloads).
  const versionsTable = useServerTable<ModelVersion, { modelId: string }>({
    enabled: !!selectedModel,
    filters: { modelId: selectedModel?.id ?? '' },
    defaultPageSize: 10,
    list: async (params) => {
      const res = await modelApi.getVersions(params.modelId, { page: params.page, page_size: params.page_size });
      await fetchServingStatuses(params.modelId, res.data.items || []);
      return res;
    },
  });
  const { items: versions, reload: reloadVersions } = versionsTable;
  // Keep re-polling only while a displayed version is still deploying or the
  // created predictor is not yet ready; stops as soon as every row is steady.
  const hasBusyServing = Object.values(servingMap).some(
    (s) => s?.state === 'deploying' || (
      s?.state !== 'failed'
      && s?.state !== 'cancelled'
      && s?.state !== 'undeploy_failed'
      && s?.deployed
      && s.ready === false
    ),
  );
  useEffect(() => {
    if (!selectedModel || !hasBusyServing) return;
    const timer = setInterval(() => {
      void fetchServingStatuses(selectedModel.id, versions);
    }, 8000);
    return () => clearInterval(timer);
  }, [selectedModel, hasBusyServing, versions, fetchServingStatuses]);
  const [modalVisible, setModalVisible] = useState(false);
  const [uploadVisible, setUploadVisible] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [previewingImport, setPreviewingImport] = useState(false);
  const [importPreview, setImportPreview] = useState<ModelImportPreview | null>(null);
  const [importPreviewError, setImportPreviewError] = useState<string | null>(null);
  const [importPrimaryCandidates, setImportPrimaryCandidates] = useState<string[]>([]);
  // Checked subset of preview file paths. Empty means "none chosen" while a
  // preview is shown; a fresh successful preview defaults to every file.
  const [selectedImportFiles, setSelectedImportFiles] = useState<string[]>([]);
  const [deployTarget, setDeployTarget] = useState<{ modelId: string; version: string } | null>(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [artifactCatalog, setArtifactCatalog] = useState<ArtifactFormatCatalog | null>(null);
  const [nfsRoots, setNfsRoots] = useState<ModelNfsRoot[]>([]);
  const [runtimes, setRuntimes] = useState<ServingRuntime[]>([]);
  const [deploying, setDeploying] = useState(false);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [unpublishingKey, setUnpublishingKey] = useState<string | null>(null);
  const [publicationTarget, setPublicationTarget] = useState<ModelVersion | null>(null);
  const [publicationSaving, setPublicationSaving] = useState(false);
  const [computeResources, setComputeResources] = useState<ComputeResource[]>([]);
  const [rpcWorkers, setRpcWorkers] = useState<RpcWorkerDirectoryEntry[]>([]);
  // URL loaded into the embedded Netron viewer modal (null = closed).
  const [netronUrl, setNetronUrl] = useState<string | null>(null);
  // Registry version selected for the ad-hoc single-image trial modal.
  // filePath is set when the trial is launched on one specific file of the
  // version's artifact bundle; absent = service-default ONNX/.pt resolution.
  const [tryTarget, setTryTarget] = useState<{ version: ModelVersion; filePath?: string } | null>(null);
  // Version selected for production edge package generation/download.
  const [packageTarget, setPackageTarget] = useState<ModelVersion | null>(null);
  // Controlled expansion of version rows (artifact bundles). Controlled (not
  // the table's internal state) so expansion survives the 8s serving-status
  // polling, which replaces the dataSource array.
  const [expandedVersionKeys, setExpandedVersionKeys] = useState<string[]>([]);
  const [deployForm] = Form.useForm();
  const deployRuntimeValue = Form.useWatch('runtime_type', deployForm);
  const deployVersion = deployTarget
    ? versions.find(item => item.version === deployTarget.version)
    : undefined;
  const deployMode = servingModeForArtifact(
    deployVersion?.metadata?.artifact_format,
    deployVersion?.file_path,
  );
  const [registerForm] = Form.useForm();
  const [publicationForm] = Form.useForm();
  const [uploadForm] = Form.useForm();
  const uploadArtifactFormat = Form.useWatch('artifact_format', uploadForm);
  const uploadImportSource = Form.useWatch('import_source', uploadForm) || 'local';
  const isRemoteImport = uploadImportSource !== 'local';
  // Each import task gets an independent canceller so closing the page stops
  // polling and destroys its persistent progress message.
  const importPollers = useRef(new Map<string, () => void>());
  const importPreviewSequence = useRef(0);
  // A submission belongs to one dialog generation. Closing, reopening, or
  // unmounting invalidates its late response so it cannot mutate the new form.
  const uploadSession = useRef(0);
  const uploadMounted = useRef(true);
  const selectedModelId = selectedModel?.id || '';
  const selectedModelIdRef = useRef(selectedModelId);
  selectedModelIdRef.current = selectedModelId;
  const acceptedArtifactSuffixes = artifactCatalog ? Array.from(new Set([
    ...artifactCatalog.formats.flatMap(format => format.extensions),
    ...artifactCatalog.archive_suffixes,
  ])).join(',') : undefined;
  const selectedArtifactDescriptor = artifactCatalog?.formats.find(
    format => format.id === uploadArtifactFormat,
  );
  // Primary-artifact rule for the version being deployed. The catalog is the
  // single source of the backend's primary contract, so the dialog offers the
  // same candidates the deploy route will accept instead of re-deriving them.
  const deployFormatDescriptor = artifactCatalog?.formats.find(
    format => format.id === deployVersion?.metadata?.artifact_format,
  ) ?? null;
  // Offer only exact root primary names and primary suffixes recognized by the
  // backend; free-form entry remains available when an ambiguous preview fails.
  const selectedPrimaryFormats = uploadArtifactFormat && uploadArtifactFormat !== 'auto'
    ? (selectedArtifactDescriptor ? [selectedArtifactDescriptor] : [])
    : (artifactCatalog?.formats || []);
  const primarySuffixes = selectedPrimaryFormats.flatMap(format => format.primary_extensions);
  const primaryNames = selectedPrimaryFormats.flatMap(format => format.primary_names || []);
  const importPrimaryOptions = Array.from(new Set(
    (importPreview?.files || [])
      .filter((file) => {
        const lowered = file.path.toLowerCase();
        return primaryNames.some(name => lowered === name.toLowerCase())
          || primarySuffixes.some(suffix => lowered.endsWith(suffix.toLowerCase()));
      })
      .map(file => file.path)
      .concat(importPreview?.primary_file ? [importPreview.primary_file] : [])
      .concat(importPrimaryCandidates),
  )).map(path => ({ value: path }));

  // Sum the checked subset so the operator sees the exact download footprint
  // before submitting; the backend re-enforces storage.model_import_max_bytes.
  const selectedImportSize = useMemo(() => {
    if (!importPreview) return 0;
    const chosen = new Set(selectedImportFiles);
    return importPreview.files.reduce(
      (sum, file) => (chosen.has(file.path) ? sum + Number(file.size || 0) : sum),
      0,
    );
  }, [importPreview, selectedImportFiles]);

  useEffect(() => {
    modelApi.getServingRuntimes().then((res) => setRuntimes(res.data.items ?? [])).catch(() => {});
    modelApi.getArtifactFormats().then((res) => setArtifactCatalog(res.data)).catch(() => {});
    modelApi.getImportNfsRoots().then((res) => setNfsRoots(res.data.roots ?? [])).catch(() => {
      setNfsRoots([]);
    });
  }, [tenantId]);

  useEffect(() => {
    const pollers = importPollers.current;
    uploadMounted.current = true;
    return () => {
      uploadMounted.current = false;
      uploadSession.current += 1;
      importPreviewSequence.current += 1;
      // Navigation unmounts the page without going through closeUploadModal.
      uploadForm.setFieldValue('import_token', '');
      pollers.forEach(stop => stop());
      pollers.clear();
    };
  }, [uploadForm]);

  // Base Models provenance links open the source registry model directly and
  // expand the linked version when that version is on the loaded page.
  useEffect(() => {
    if (!linkedModelRef) return;
    let cancelled = false;
    modelApi.get(linkedModelRef)
      .then((res) => {
        if (!cancelled) setSelectedModel(res.data);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        message.error(apiErrorMessage(e, t('pages.models.loadFailed')));
        setSearchParams({}, { replace: true });
      });
    return () => { cancelled = true; };
  }, [linkedModelRef, setSearchParams, t]);

  useEffect(() => {
    if (!linkedModelRef || !linkedVersion) return;
    setExpandedVersionKeys((current) => (
      current.includes(linkedVersion) ? current : [...current, linkedVersion]
    ));
  }, [linkedModelRef, linkedVersion]);

  const closeVersions = () => {
    setSelectedModel(null);
    if (searchParams.has('model')) setSearchParams({}, { replace: true });
  };

  const handleRowClick = (record: Model) => {
    // Reset the per-version deployment status lookup before the new model's
    // versions load (keys are version strings, not namespaced per model).
    setServingMap({});
    setExpandedVersionKeys([]);
    setSelectedModel(record);
    if (searchParams.has('model')) setSearchParams({}, { replace: true });
  };

  const handleRegister = async (values: any) => {
    // Model registration mirrors Kubeflow Model Registry while keeping the
    // task type + framework dimensions the NF list/pre-annotation rely on.
    try {
      await modelApi.create({
        name: values.name,
        description: values.description,
        framework: values.framework || 'pytorch',
        task_type: values.task_type,
      });
      setModalVisible(false);
      registerForm.resetFields();
      loadModels();
    } catch (e) {
      console.error(e);
    }
  };

  // clearUploadForm removes the write-only Hub token from the form store as
  // soon as the dialog closes; it is never copied to localStorage or metadata.
  const clearUploadForm = () => {
    uploadSession.current += 1;
    importPreviewSequence.current += 1;
    uploadForm.resetFields();
    uploadForm.setFieldsValue({
      import_source: 'local',
      source: 'auto',
      artifact_format: 'auto',
      repo_id: '',
      revision: '',
      source_uri: '',
      nfs_root: undefined,
      nfs_path: '',
      import_token: '',
      primary_file: '',
    });
    setImportPreview(null);
    setImportPreviewError(null);
    setImportPrimaryCandidates([]);
    setSelectedImportFiles([]);
    setPreviewingImport(false);
    setUploading(false);
    setUploadProgress(0);
  };

  /** openUploadModal resets stale source/token state before showing the dialog. */
  const openUploadModal = () => {
    clearUploadForm();
    setUploadVisible(true);
  };

  /** closeUploadModal clears the token/preview; accepted task polling continues. */
  const closeUploadModal = () => {
    clearUploadForm();
    setUploadVisible(false);
  };

  /** handleUploadValuesChange invalidates a manifest preview after any source edit. */
  const handleUploadValuesChange = (changedValues: Record<string, unknown>) => {
    const changedKeys = Object.keys(changedValues).filter(key => IMPORT_PREVIEW_FIELDS.has(key));
    if (!changedKeys.length) return;
    // A primary selection only resolves the ambiguity. Source, revision, or
    // format edits invalidate the candidate list itself.
    if (changedKeys.some(key => key !== 'primary_file')) {
      setImportPrimaryCandidates([]);
    }
    // Invalidate both the visible summary and an in-flight preview response.
    importPreviewSequence.current += 1;
    setImportPreview(null);
    setImportPreviewError(null);
    setSelectedImportFiles([]);
    setPreviewingImport(false);
  };

  // buildImportRequest keeps source-specific empty fields explicit and never
  // puts the Hub token into registry metadata.
  const buildImportRequest = (values: any, revision?: string): ModelImportRequest => {
    const source = values.import_source as ModelImportSource;
    const isHub = source === 'huggingface' || source === 'modelscope';
    const nfsPath = String(values.nfs_path || '').trim();
    const nfsUri = nfsPath
      ? `nfs://${String(values.nfs_root || '').trim()}/${nfsPath
        .split('/').map(segment => encodeURIComponent(segment)).join('/')}`
      : '';
    return {
      source,
      repo_id: isHub ? String(values.repo_id || '').trim() : '',
      revision: isHub
        ? (revision !== undefined ? revision : String(values.revision || '').trim())
        : '',
      source_uri: source === 's3'
        ? String(values.source_uri || '').trim()
        : source === 'nfs' ? nfsUri : '',
      token: isHub ? String(values.import_token || '').trim() : '',
      primary_file: String(values.primary_file || '').trim(),
      artifact_format: values.artifact_format && values.artifact_format !== 'auto'
        ? String(values.artifact_format)
        : '',
    };
  };

  /** handleImportPreview validates only the active source and races edits safely. */
  const handleImportPreview = async () => {
    if (!selectedModel) return;
    const source = uploadForm.getFieldValue('import_source');
    const sourceFields = source === 's3'
      ? ['source_uri']
      : source === 'nfs' ? ['nfs_root', 'nfs_path'] : ['repo_id'];
    try {
      await uploadForm.validateFields(sourceFields);
    } catch {
      return;
    }
    const values = uploadForm.getFieldsValue(true);
    const sequence = importPreviewSequence.current + 1;
    importPreviewSequence.current = sequence;
    setPreviewingImport(true);
    setImportPreview(null);
    setImportPreviewError(null);
    setSelectedImportFiles([]);
    try {
      const response = await modelApi.previewVersionImport(
        selectedModel.id,
        buildImportRequest(values),
      );
      if (sequence !== importPreviewSequence.current) return;
      setImportPreview(response.data);
      // Default to the full manifest so a normal import keeps existing
      // behavior; the operator can uncheck large unwanted quantizations.
      setSelectedImportFiles(response.data.files.map(file => file.path));
      setImportPrimaryCandidates([]);
    } catch (e: unknown) {
      if (sequence !== importPreviewSequence.current) return;
      setImportPreviewError(apiErrorMessage(e, t('pages.models.uploadFailed')));
      const candidates = primaryCandidatesFromError(e);
      if (candidates.length) setImportPrimaryCandidates(candidates);
    } finally {
      if (sequence === importPreviewSequence.current) setPreviewingImport(false);
    }
  };

  // pollImportTask follows the existing async-task endpoint. Completion is the
  // only point at which the new registry version is guaranteed to exist.
  const pollImportTask = (taskId: string, modelId: string) => {
    const messageKey = `model-import-${taskId}`;
    let cancelled = false;
    let timer: number | undefined;
    let failures = 0;

    const stop = () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
      message.destroy(messageKey);
    };
    importPollers.current.set(taskId, stop);
    message.loading({
      key: messageKey,
      content: t('pages.models.importTaskRunning'),
      duration: 0,
    });

    const finish = (type: 'success' | 'error', content: string) => {
      stop();
      importPollers.current.delete(taskId);
      if (type === 'success') {
        message.success({ key: messageKey, content, duration: 5 });
      } else {
        message.error({ key: messageKey, content, duration: 12 });
      }
    };

    const poll = async () => {
      if (cancelled) return;
      try {
        const response = await asyncTaskApi.get(taskId);
        if (cancelled) return;
        failures = 0;
        const task = response.data;
        if (task.status === 'completed') {
          finish('success', t('pages.models.importTaskCompleted'));
          if (selectedModelIdRef.current === modelId) reloadVersions();
          loadModels();
          return;
        }
        if (task.status === 'failed' || task.status === 'cancelled') {
          finish('error', task.error_message
            || t('pages.models.importTaskStatusFailed', { status: task.status }));
          return;
        }
        message.loading({
          key: messageKey,
          content: t('pages.models.importTaskProgress', { progress: task.progress ?? 0 }),
          duration: 0,
        });
      } catch {
        failures += 1;
        if (failures >= 5) {
          finish('error', t('pages.models.importTaskPollFailed'));
          return;
        }
      }
      if (!cancelled) timer = window.setTimeout(poll, 3000);
    };

    void poll();
  };

  /** handleRemoteImport submits the reviewed revision and starts task polling. */
  const handleRemoteImport = async (values: any) => {
    if (!selectedModel) return;
    if (!importPreview) {
      message.warning(t('pages.models.importPreviewRequired'));
      return;
    }
    // NFS registers the whole approved directory in place and has no copy
    // subset, so selection applies only to HuggingFace/ModelScope/S3 imports.
    const supportsFileSelection = values.import_source !== 'nfs';
    if (supportsFileSelection && selectedImportFiles.length === 0) {
      message.warning(t('pages.models.importSelectAtLeastOne'));
      return;
    }
    const modelId = selectedModel.id;
    const session = uploadSession.current;
    const isCurrentSession = () => (
      uploadMounted.current && session === uploadSession.current
    );
    setUploading(true);
    try {
      const response = await modelApi.createVersionImport(modelId, {
        ...buildImportRequest(values, importPreview.resolved_revision),
        // Send the explicit checked subset for copy-based sources; omit for
        // NFS, whose approved directory is registered as a whole. The backend
        // normalizes and re-validates every path against the fresh listing.
        selected_files: supportsFileSelection ? selectedImportFiles : undefined,
        version: String(values.version || '').trim(),
        description: values.description || '',
        metadata: {
          framework: selectedModel.framework || 'pytorch',
          task_type: selectedModel.task_type || 'detection',
          description: values.description || '',
        },
      });
      if (!isCurrentSession()) return;
      closeUploadModal();
      message.success(t('pages.models.importTaskAccepted'));
      pollImportTask(response.data.task_id, modelId);
    } catch (e: unknown) {
      if (!isCurrentSession()) return;
      // Never log the Axios error: its config.data contains the Hub token.
      message.error(apiErrorMessage(e, t('pages.models.uploadFailed')));
      const candidates = primaryCandidatesFromError(e);
      if (candidates.length) setImportPrimaryCandidates(candidates);
    } finally {
      if (isCurrentSession()) setUploading(false);
    }
  };

  // Manually upload one file, an IR-style file group, or one safe archive.
  const handleUpload = async (values: any) => {
    if (!selectedModel) return;
    if (values.import_source && values.import_source !== 'local') {
      await handleRemoteImport(values);
      return;
    }
    const looseEntries = (values.files?.fileList || []) as any[];
    const directoryEntries = (values.directoryFiles?.fileList || []) as any[];
    if (!looseEntries.length && !directoryEntries.length) {
      message.error(t('pages.models.uploadFilesRequired'));
      return;
    }
    if (looseEntries.length && directoryEntries.length) {
      message.error(t('pages.models.uploadChooseOneSource'));
      return;
    }
    const files = (looseEntries.length ? looseEntries : directoryEntries)
      .map((entry: any): ModelArtifactUpload | null => {
        const blob = entry.originFileObj as File | undefined;
        if (!blob) return null;
        if (!directoryEntries.length) {
          return { blob, relativePath: blob.name };
        }
        // Chromium/Firefox expose the selected folder as the first segment.
        // Remove that picker wrapper only; all remaining directories are
        // meaningful model paths and must arrive at the backend unchanged.
        const selectedPath = String(entry.webkitRelativePath || blob.webkitRelativePath || blob.name);
        const pathParts = selectedPath.split('/').filter(Boolean);
        if (pathParts.length > 1) pathParts.shift();
        return { blob, relativePath: pathParts.join('/') };
      })
      .filter((file): file is ModelArtifactUpload => file !== null && !!file.relativePath);
    let runtimeRequirements: Record<string, unknown> | undefined;
    const rawRequirements = String(values.runtime_requirements || '').trim();
    if (rawRequirements) {
      try {
        const parsed = JSON.parse(rawRequirements);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('object required');
        runtimeRequirements = parsed;
      } catch {
        message.error(t('pages.models.invalidRuntimeRequirements'));
        return;
      }
    }
    const session = uploadSession.current;
    const isCurrentSession = () => (
      uploadMounted.current && session === uploadSession.current
    );
    setUploading(true);
    setUploadProgress(0);
    try {
      const metadata = {
        // framework/task_type are model-level attributes (all versions of a
        // model share them); inherit from the model instead of re-asking.
        framework: selectedModel.framework || 'pytorch',
        task_type: selectedModel.task_type || 'detection',
        description: values.description,
        input_shape: values.input_shape ? String(values.input_shape).split(',').map(Number) : [],
        // Source hints help conversion/decoder matching but never override the
        // backend's validated artifact format or capability registry.
        ...(values.source ? { source: values.source } : {}),
        ...(values.architecture ? { architecture: String(values.architecture).trim() } : {}),
        ...(values.artifact_format && values.artifact_format !== 'auto' ? { artifact_format: values.artifact_format } : {}),
        ...(values.primary_file?.trim() ? { primary_file: values.primary_file.trim() } : {}),
        ...(runtimeRequirements ? { runtime_requirements: runtimeRequirements } : {}),
      };
      await modelApi.createVersion(selectedModel.id, {
        version: values.version,
        description: values.description,
        files,
        metadata,
      }, (progress: number) => {
        if (isCurrentSession()) setUploadProgress(progress);
      });
      if (!isCurrentSession()) return;
      message.success(t('pages.models.versionUploaded'));
      closeUploadModal();
      reloadVersions();
    } catch (e: unknown) {
      if (!isCurrentSession()) return;
      console.error(e);
      message.error(apiErrorMessage(e, t('pages.models.uploadFailed')));
    } finally {
      if (isCurrentSession()) {
        setUploading(false);
        setUploadProgress(0);
      }
    }
  };

  // Download model version artifact (authenticated streaming download).
  // With no filePath this streams the registered primary artifact; with one
  // it streams that specific sibling from the version's S3 artifact bundle.
  const handleDownloadArtifact = async (
    modelId: string, modelName: string, version: string, filePath?: string,
  ) => {
    try {
      const token = useAuthStore.getState().accessToken;
      const tenant = useAuthStore.getState().tenantId;
      const qs = filePath ? `?path=${encodeURIComponent(filePath)}` : '';
      const resp = await fetch(`/api/v1/models/${modelId}/versions/${version}/download${qs}`, {
        headers: { Authorization: token ? `Bearer ${token}` : '', 'X-Tenant-Id': tenant || 'default' },
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      // Use the server-provided Content-Disposition filename (real extension).
      let fname = `${modelName}-${version}.bin`;
      const cd = resp.headers.get('Content-Disposition');
      if (cd) {
        const m = cd.match(/filename="?([^";]+)"?/);
        if (m) fname = m[1];
      }
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (e) {
      console.error(e);
      message.error(t('pages.models.downloadFailed'));
    }
  };

  const hasArtifactCapability = (v: ModelVersion, capability: string): boolean => {
    const capabilities = v.metadata?.artifact_capabilities;
    // Versions created before capability recording retain their legacy actions.
    return !Array.isArray(capabilities) || capabilities.includes(capability);
  };

  const isOpenVinoIRVersion = (v: ModelVersion) => {
    const primary = v.file_path || '';
    const optimized = String(v.metadata?.optimized_uri || '');
    return primary.endsWith('.xml') || optimized.endsWith('.xml');
  };

  // Open a SeaweedFS (s3://) artifact in the embedded Netron viewer through
  // the same-origin auth-exempt /s3-object proxy so the iframe can fetch it.
  const openNetron = (uri: string) => {
    if (!uri.startsWith('s3://')) {
      message.warning(t('pages.models.netronUnsupported'));
      return;
    }
    const fname = (uri.split('/').pop() || '').toLowerCase();
    const supported = /\.(onnx|pt|pth|tflite|pb|keras|h5|gguf|caffemodel|mlmodel)$/.test(fname);
    if (!supported) {
      message.info(t('pages.models.netronUnsupported'));
      return;
    }
    const proxyUrl = `/api/v1/s3-object?uri=${encodeURIComponent(uri)}`;
    setNetronUrl(`/netron/index.html?url=${encodeURIComponent(proxyUrl)}`);
  };

  const handleDeploy = async (modelId: string, version: string) => {
    deployForm.resetFields();
    const previousOptions = versions.find(item => item.version === version)
      ?.metadata?.llama_cpp_options;
    deployForm.setFieldValue(
      'llama_cpp_options', normalizeLlamaCppOptions(previousOptions),
    );
    // Carry the last deployment's vLLM engine settings into the dialog so
    // re-deploys keep tuning without retyping every knob.
    const previousVllmOptions = versions.find(item => item.version === version)
      ?.metadata?.vllm_options;
    deployForm.setFieldValue(
      'vllm_options', normalizeVllmOptions(previousVllmOptions),
    );
    setDeployTarget({ modelId, version });
    // Load cluster compute resources (select based on available hardware)
    try {
      const res = await settingsApi.getComputeResources();
      const workers = res.data.rpc_workers ?? [];
      setComputeResources(res.data.resources ?? []);
      setRpcWorkers(workers);
      deployForm.setFieldValue('rpc_selection', defaultRpcSelectionForWorkers(workers));
    } catch {
      setComputeResources([]);
      setRpcWorkers([]);
    }
  };

  const handleDeploySubmit = async (values: any) => {
    if (!deployTarget) return;
    setDeploying(true);
    try {
      const response = await modelApi.deploy(deployTarget.modelId, deployTarget.version, 'kserve', {
        runtime_type: values.runtime_type,
        ...buildServingDeployOptions(values, deployMode),
        domain: values.domain || undefined,
        // Absent when the version offered no choice: the backend then keeps the
        // primary recorded at import, which is the pre-existing behavior.
        ...(values.primary_file ? { primary_file: String(values.primary_file).trim() } : {}),
      });
      // Async: the request only enqueues the conversion + rollout task.
      message.success(t('pages.models.deployStarted'));
      showDeployWarnings(response.data.warnings, t('pages.models.deployWarningsTitle'), t);
      setDeployTarget(null);
      reloadVersions();
    } catch (e: unknown) {
      console.error(e);
      message.error(apiErrorMessage(e, t('pages.models.deployFailed')));
    } finally {
      setDeploying(false);
    }
  };

  const reportDeleteError = (e: any, fallback: string) => {
    const status = e?.response?.status;
    if (status === 403) {
      message.error(t('pages.models.deleteForbidden'));
      return;
    }
    if (status === 409) {
      // The backend detail distinguishes live-service and publication guards.
      message.error(apiErrorMessage(e, t('pages.models.deleteLiveConflict')));
      return;
    }
    message.error(apiErrorMessage(e, fallback));
  };

  const handleDeleteModel = async (record: Model) => {
    const key = `model:${record.id}`;
    setDeletingKey(key);
    try {
      await modelApi.delete(record.id);
      message.success(t('pages.models.modelDeleted'));
      if (selectedModel?.id === record.id) setSelectedModel(null);
      loadModels();
    } catch (e: any) {
      reportDeleteError(e, t('pages.models.modelDeleteFailed'));
    } finally {
      setDeletingKey((current) => current === key ? null : current);
    }
  };

  const handleDeleteVersion = async (record: ModelVersion) => {
    if (!selectedModel) return;
    const key = `version:${selectedModel.id}:${record.version}`;
    setDeletingKey(key);
    try {
      await modelApi.deleteVersion(selectedModel.id, record.version);
      message.success(t('pages.models.versionDeleted'));
      setExpandedVersionKeys((current) => current.filter((item) => item !== record.version));
      reloadVersions();
    } catch (e: any) {
      reportDeleteError(e, t('pages.models.versionDeleteFailed'));
    } finally {
      setDeletingKey((current) => current === key ? null : current);
    }
  };

  const openPublication = (record: ModelVersion) => {
    if (!record.id) return;
    publicationForm.setFieldsValue({
      status: record.base_model_status || 'develop',
      description: record.base_model_description || '',
    });
    setPublicationTarget(record);
  };

  const handlePublish = async () => {
    if (!publicationTarget?.id) return;
    let values: { status?: 'original' | 'develop' | 'production'; description?: string };
    try {
      values = await publicationForm.validateFields();
    } catch {
      return;
    }
    const wasPublished = !!publicationTarget.base_model_pool_id;
    setPublicationSaving(true);
    try {
      await modelApi.publishVersionToBasePool(publicationTarget.id, values);
      message.success(t(wasPublished
        ? 'pages.models.publicationUpdated'
        : 'pages.models.published'));
      setPublicationTarget(null);
      reloadVersions();
      loadModels();
    } catch (e: unknown) {
      message.error(apiErrorMessage(e, t('pages.models.publishFailed')));
    } finally {
      setPublicationSaving(false);
    }
  };

  const handleUnpublish = async (record: ModelVersion) => {
    if (!record.id) return;
    const key = `publication:${record.id}`;
    setUnpublishingKey(key);
    try {
      await modelApi.unpublishVersionFromBasePool(record.id);
      message.success(t('pages.models.unpublished'));
      reloadVersions();
      loadModels();
    } catch (e: unknown) {
      message.error(apiErrorMessage(e, t('pages.models.unpublishFailed')));
    } finally {
      setUnpublishingKey((current) => current === key ? null : current);
    }
  };

  const columns = [
    { title: t('pages.models.name'), dataIndex: 'name', key: 'name', ellipsis: true },
    { title: t('pages.models.taskType'), dataIndex: 'task_type', key: 'task_type', ellipsis: true },
    { title: t('pages.models.framework'), dataIndex: 'framework', key: 'framework' },
    { title: t('pages.models.description'), dataIndex: 'description', key: 'description', ellipsis: true, render: (v: string) => v || '-' },
    {
      title: t('pages.models.latestVersion'),
      key: 'latest_version',
      render: (_: unknown, r: Model) => (r.versions?.[0]?.version) || '-',
    },
    {
      title: t('pages.models.versionCount'),
      key: 'version_count',
      render: (_: unknown, r: Model) => r.versions?.length || 0,
    },
    {
      title: t('pages.models.stage'),
      key: 'stage',
      render: (_: unknown, r: Model) => {
        const s = r.versions?.[0]?.status;
        return s ? <StatusBadge status={s} /> : '-';
      },
    },
    {
      title: t('pages.models.artifacts'),
      key: 'artifacts_count',
      render: (_: unknown, r: Model) => r.versions?.[0]?.artifacts_count ?? 0,
    },
    { title: t('pages.models.createdBy'), dataIndex: 'created_by', key: 'created_by', render: (v: string) => v || '-' },
    { title: t('pages.models.updatedAt'), dataIndex: 'updated_at', key: 'updated_at', render: (d: string) => formatDateTime(d) },
    ...(isSuperAdmin ? [{
      title: t('common.actions'),
      key: 'actions',
      render: (_: unknown, record: Model) => {
        const key = `model:${record.id}`;
        return (
          <Popconfirm
            title={t('pages.models.deleteModelConfirm', { name: record.name })}
            description={t('pages.models.deleteModelHint')}
            okText={t('common.delete')}
            cancelText={t('common.cancel')}
            okButtonProps={{ danger: true, loading: deletingKey === key }}
            onConfirm={() => handleDeleteModel(record)}
          >
            <Button
              type="link"
              size="small"
              danger
              icon={<DeleteOutlined />}
              loading={deletingKey === key}
              onClick={(e) => e.stopPropagation()}
            >
              {t('common.delete')}
            </Button>
          </Popconfirm>
        );
      },
    }] : []),
  ];

  return (
    <Card>
      <PageHeader title={t('pages.models.title')} subtitle={t('pages.models.subtitle')} actions={[
        <HelpButton module="models" />,
        <Button type="primary" onClick={() => { setModalVisible(true); }}>
          {t('pages.models.register')}
        </Button>
      ]} />
      <FilterSearchBar
        filterPlaceholder={t('pages.models.filterTaskType')}
        filterValue={taskTypeFilter}
        onFilterChange={setTaskTypeFilter}
        filterOptions={TASK_TYPE_OPTIONS.map((tt) => ({
          value: tt,
          label: t(`pages.models.tt_${tt.replace(/-/g, '_')}`),
        }))}
        searchPlaceholder={t('pages.models.searchByName')}
        searchValue={searchInput}
        onSearchChange={setSearchInput}
      />
      <Table
        {...modelsTable.tableProps}
        columns={columns}
        onRow={(record) => ({ onClick: () => handleRowClick(record) })}
        scroll={{ x: 'max-content' }}
      />
      <Modal
        title={<span>{selectedModel?.name || ''} - {t('pages.models.versions')} <Button type="primary" size="small" icon={<UploadOutlined />} onClick={openUploadModal}>{t('pages.models.uploadVersion')}</Button></span>}
        open={!!selectedModel}
        onCancel={closeVersions}
        footer={null}
        width={1200}
        style={{ maxWidth: 'calc(100vw - 32px)' }}
        destroyOnHidden
      >
        <Table
          {...versionsTable.tableProps}
          rowKey={(record) => record.id || `hub:${record.version}`}
          columns={[
            { title: t('pages.models.version'), dataIndex: 'version', key: 'version' },
            {
              // Source training job: links to the job that produced this
              // version, so timestamp-less job-id labels stay traceable.
              title: t('pages.models.sourceJob'),
              key: 'source_job',
              ellipsis: true,
              render: (_: unknown, r: ModelVersion) => {
                const jid = r.metadata?.job_id;
                if (!jid) return '-';
                const jname = r.metadata?.job_name || r.description || jid;
                return (
                  <Button type="link" size="small" style={{ padding: 0 }} onClick={() => navigate(`/training/${jid}`)}>
                    {jname}
                  </Button>
                );
              },
            },
            {
              title: t('pages.models.targetDevice'),
              key: 'target_device',
              render: (_: unknown, r: ModelVersion) => {
                const td = r.metadata?.target_device;
                const opt = r.metadata?.optimizer;
                if (td || opt) return td || opt;
                return r.metadata?.uploaded_by ? t('pages.models.manualUpload') : '-';
              },
            },
            { title: t('pages.models.artifacts'), key: 'artifacts_count', render: (_: unknown, r: ModelVersion) => r.artifacts_count ?? 0 },
            {
              title: t('pages.models.deployStatus'),
              key: 'deploy_status',
              render: (_: unknown, r: ModelVersion) => {
                const st = servingMap[r.version];
                if (!st) return <Tag>...</Tag>;
                if (st.state === 'failed') {
                  return (
                    <Tooltip title={st.error || t('pages.models.deployFailed')}>
                      <Tag color="red">{t('pages.models.deployFailed')}</Tag>
                    </Tooltip>
                  );
                }
                if (st.state === 'cancelled') {
                  return (
                    <Tooltip title={st.error || t('pages.models.deployCancelled')}>
                      <Tag>{t('pages.models.deployCancelled')}</Tag>
                    </Tooltip>
                  );
                }
                if (st.state === 'deploying') {
                  return <Tag color="orange">{t('pages.models.deploying')}</Tag>;
                }
                if (st.state === 'terminating') {
                  return <Tag color="blue">{t('pages.models.undeploying')}</Tag>;
                }
                if (st.state === 'undeploy_failed') {
                  return (
                    <Tooltip title={st.error || t('pages.models.deployFailed')}>
                      <Tag color="red">{t('pages.deployments.error')}</Tag>
                    </Tooltip>
                  );
                }
                return st.deployed ? (
                  <Tag color={st.ready === false ? 'orange' : 'green'}>{st.ready === false ? t('pages.models.deploying') : t('pages.models.deployedReady')}</Tag>
                ) : (
                  <Tag>{t('pages.models.notDeployed')}</Tag>
                );
              },
            },
            {
              title: t('pages.models.endpoint'),
              key: 'endpoint',
              render: (_: unknown, r: ModelVersion) => {
                const st = servingMap[r.version];
                if (!st || !(st.deployed || st.state === 'deploying')) return '-';
                return (
                  <EndpointLinks
                    openaiBaseUrl={st.openai_base_url}
                    openaiClusterUrl={st.openai_cluster_url}
                    serviceUrl={st.url}
                  />
                );
              },
            },
            {
              title: t('common.actions'),
              key: 'actions',
              // Exactly one lifecycle action per row (Deploy or Undeploy), so a
              // dropdown would add a click for nothing — render a link button.
              // Per-artifact actions live in the expanded bundle.
              render: (_: unknown, record: ModelVersion) => {
                const stRow = servingMap[record.version];
                // A version already deployed or still being deployed gets the
                // undeploy (cancel) action instead of a duplicate deploy.
                const isLive = !!(
                  stRow?.deployed
                  || stRow?.state === 'deploying'
                  || stRow?.state === 'undeploy_failed'
                  || (
                    (stRow?.state === 'cancelled' || stRow?.state === 'failed')
                    && stRow.live_state !== 'absent'
                  )
                  || (!stRow && record.status === 'deploy_cancelled')
                  || record.status === 'deployed'
                  || record.status === 'deploying'
                );
                const lifecycleButton = stRow?.state === 'terminating' ? (
                  <Button type="link" size="small" danger icon={<StopOutlined />} disabled>
                    {t('pages.models.undeploying')}
                  </Button>
                ) : isLive ? (
                  <Button
                    type="link"
                    size="small"
                    danger
                    icon={<StopOutlined />}
                    onClick={(e) => {
                      e.stopPropagation();
                      void (async () => {
                        try {
                          await modelApi.undeploy(selectedModel?.id || '', record.version);
                          message.success(t('pages.models.undeployed'));
                          reloadVersions();
                        } catch {
                          message.error(t('pages.models.deployFailed'));
                        }
                      })();
                    }}
                  >
                    {t('pages.models.undeploy')}
                  </Button>
                ) : !hasArtifactCapability(record, 'deploy') ? (
                  <Tooltip title={t('pages.models.registrationOnly')}>
                    <span>
                      <Button type="link" size="small" icon={<CloudServerOutlined />} disabled>
                        {t('pages.models.deployToKfp')}
                      </Button>
                    </span>
                  </Tooltip>
                ) : (
                  <Button
                    type="link"
                    size="small"
                    icon={<CloudServerOutlined />}
                    onClick={(e) => { e.stopPropagation(); handleDeploy(selectedModel?.id || '', record.version); }}
                  >
                    {t('pages.models.deployToKfp')}
                  </Button>
                );
                const publicationKey = `publication:${record.id || record.version}`;
                const publicationDisabledReason = !record.id
                  ? t('pages.models.publicationStableIdRequired')
                  : !record.base_model_pool_id
                    && !['ready', 'deployed'].includes(record.status)
                    ? t('pages.models.publicationStatusRequired')
                    : '';
                const publicationButton = record.base_model_pool_id && record.id ? (
                  <Space size={0}>
                    <Button
                      type="link"
                      size="small"
                      icon={<CloudUploadOutlined />}
                      onClick={(e) => { e.stopPropagation(); openPublication(record); }}
                    >
                      {t('pages.models.publicationSettings')}
                    </Button>
                    <Popconfirm
                      title={t('pages.models.unpublishConfirm')}
                      description={t('pages.models.unpublishHint')}
                      okText={t('pages.models.unpublish')}
                      cancelText={t('common.cancel')}
                      okButtonProps={{ danger: true, loading: unpublishingKey === publicationKey }}
                      onConfirm={() => handleUnpublish(record)}
                    >
                      <Button
                        type="link"
                        size="small"
                        danger
                        loading={unpublishingKey === publicationKey}
                      >
                        {t('pages.models.unpublish')}
                      </Button>
                    </Popconfirm>
                  </Space>
                ) : (
                  <Tooltip title={publicationDisabledReason || undefined}>
                    <span>
                      <Button
                        type="link"
                        size="small"
                        icon={<CloudUploadOutlined />}
                        disabled={!!publicationDisabledReason}
                        onClick={(e) => { e.stopPropagation(); openPublication(record); }}
                      >
                        {t('pages.models.publishToBase')}
                      </Button>
                    </span>
                  </Tooltip>
                );
                const deleteKey = `version:${selectedModel?.id || ''}:${record.version}`;
                const deleteButton = isSuperAdmin ? (
                  <Tooltip title={isLive ? t('pages.models.deleteUndeployFirst') : undefined}>
                    <span>
                      <Popconfirm
                        title={t('pages.models.deleteVersionConfirm', { version: record.version })}
                        description={t('pages.models.deleteVersionHint')}
                        okText={t('common.delete')}
                        cancelText={t('common.cancel')}
                        okButtonProps={{ danger: true, loading: deletingKey === deleteKey }}
                        disabled={isLive}
                        onConfirm={() => handleDeleteVersion(record)}
                      >
                        <Button
                          type="link"
                          size="small"
                          danger
                          icon={<DeleteOutlined />}
                          disabled={isLive}
                          loading={deletingKey === deleteKey}
                        >
                          {t('common.delete')}
                        </Button>
                      </Popconfirm>
                    </span>
                  </Tooltip>
                ) : null;
                return (
                  <Space size={0} onClick={(e) => e.stopPropagation()}>
                    {lifecycleButton}
                    {publicationButton}
                    {deleteButton}
                    {isOpenVinoIRVersion(record) && hasArtifactCapability(record, 'package') && (
                      <Button
                        type="link"
                        size="small"
                        icon={<InboxOutlined />}
                        onClick={(e) => {
                          e.stopPropagation();
                          setPackageTarget(record);
                        }}
                      >
                        {t('pages.models.edgePackage')}
                      </Button>
                    )}
                  </Space>
                );
              },
            },
          ]}
          scroll={{ x: 'max-content' }}
          // Expanding a row lists every file in the version's S3 prefix —
          // the row itself only shows the primary artifact (ONNX after deploy).
          // Expansion is controlled so it survives dataSource refreshes, and
          // clicking anywhere on the row toggles it (the tiny chevron alone is
          // easy to miss inside the modal).
          onRow={(r) => ({
            onClick: (e) => {
              const target = e.target as HTMLElement;
              // The antd expand chevron already toggles via
              // onExpandedRowsChange; don't double-toggle from the row click.
              if (target.closest('button, a, .ant-dropdown-trigger, input, .ant-table-row-expand-icon')) return;
              const key = r.version;
              setExpandedVersionKeys((prev) =>
                prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
              );
            },
            style: { cursor: 'pointer' },
          })}
          expandable={{
            expandedRowKeys: expandedVersionKeys,
            onExpandedRowsChange: (keys) => setExpandedVersionKeys(keys as string[]),
            expandedRowRender: (r: ModelVersion) => (
              <VersionFilesRow
                modelId={selectedModel?.id || ''}
                modelName={selectedModel?.name || ''}
                version={r.version}
                artifactCapabilities={r.metadata?.artifact_capabilities}
                onDownload={handleDownloadArtifact}
                onTry={(fileName) => setTryTarget({ version: r, filePath: fileName })}
                onVisualize={openNetron}
              />
            ),
            rowExpandable: () => true,
          }}
        />
      </Modal>
      <Modal
        title={publicationTarget?.base_model_pool_id
          ? t('pages.models.editPublicationTitle')
          : t('pages.models.publishTitle')}
        open={!!publicationTarget}
        onOk={handlePublish}
        confirmLoading={publicationSaving}
        okText={t('common.save')}
        cancelText={t('common.cancel')}
        onCancel={() => { if (!publicationSaving) setPublicationTarget(null); }}
        destroyOnHidden
      >
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 16 }}
          message={t('pages.models.publishHint')}
        />
        <Form form={publicationForm} layout="vertical" preserve={false}>
          <Form.Item name="status" label={t('pages.baseModels.status')}>
            <Select
              options={['original', 'develop', 'production'].map((value) => ({
                value,
                label: t(`pages.baseModels.status_${value}`),
              }))}
            />
          </Form.Item>
          <Form.Item name="description" label={t('pages.baseModels.description')}>
            <Input.TextArea
              rows={3}
              maxLength={1000}
              placeholder={t('pages.baseModels.descriptionPlaceholder')}
            />
          </Form.Item>
        </Form>
      </Modal>
      <Modal title={t('pages.models.register')} open={modalVisible} onCancel={() => setModalVisible(false)} footer={null}>
        <Form form={registerForm} onFinish={handleRegister} layout="vertical">
          <Form.Item name="name" label={t('pages.models.name')} rules={[{ required: true }]}>
            <Input placeholder="e.g. yolov8-custom" />
          </Form.Item>
          <Form.Item name="task_type" label={t('pages.models.taskType')} initialValue="detection">
            <Select options={TASK_TYPE_OPTIONS.map(tt => ({ label: tt, value: tt }))} placeholder={t('pages.models.selectTaskType')} />
          </Form.Item>
          <Form.Item name="framework" label={t('pages.models.framework')}>
            <Select options={['pytorch', 'tensorflow', 'onnx', 'transformers'].map(t => ({ label: t, value: t }))} placeholder={t('pages.models.selectFramework')} />
          </Form.Item>
          <Form.Item name="description" label={t('pages.models.description')}>
            <Input.TextArea rows={3} placeholder={t('pages.models.descriptionPlaceholder')} />
          </Form.Item>
          <Form.Item>
            <Space>
              <Button type="primary" htmlType="submit">{t('common.confirm')}</Button>
              <Button onClick={() => setModalVisible(false)}>{t('common.cancel')}</Button>
            </Space>
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={t('pages.models.uploadVersion')}
        open={uploadVisible}
        onCancel={() => { if (!uploading) closeUploadModal(); }}
        closable={!uploading}
        maskClosable={!uploading}
        keyboard={!uploading}
        footer={null}
        destroyOnHidden
        width={720}
        zIndex={1200}
      >
        <Form
          form={uploadForm}
          onFinish={handleUpload}
          onValuesChange={handleUploadValuesChange}
          layout="vertical"
          preserve={false}
          disabled={uploading}
        >
          <Alert
            type="info"
            showIcon
            style={{ marginBottom: 16 }}
            message={isRemoteImport
              ? (uploadImportSource === 'nfs'
                ? t('pages.models.importNfsHint')
                : t('pages.models.importRemoteHint'))
              : t('pages.models.uploadBundleHint')}
          />
          <Form.Item
            name="import_source"
            label={t('pages.models.importSource')}
            initialValue="local"
          >
            <Select
              options={[
                { value: 'local', label: t('pages.models.importSourceLocal') },
                { value: 'huggingface', label: t('pages.models.importSourceHuggingface') },
                { value: 'modelscope', label: t('pages.models.importSourceModelscope') },
                { value: 's3', label: t('pages.models.importSourceS3') },
                { value: 'nfs', label: t('pages.models.importSourceNfs') },
              ]}
              onChange={() => {
                // Never carry a credential between providers: a Hugging Face
                // token must not be sent to ModelScope (or an S3 request).
                uploadForm.setFieldValue('import_token', '');
              }}
            />
          </Form.Item>
          <Form.Item name="version" label={t('pages.models.version')} rules={[{ required: true }]}>
            <Input placeholder="v1.0.0" />
          </Form.Item>
          <Form.Item name="description" label={t('pages.models.description')}>
            <Input.TextArea rows={2} />
          </Form.Item>

          {!isRemoteImport && (
            <>
              <Form.Item
                name="input_shape"
                label={t('pages.models.inputShape')}
                tooltip={t('pages.models.inputShapeHint')}
              >
                <Input placeholder="1,3,640,640" />
              </Form.Item>
              <Form.Item
                name="source"
                label={t('pages.models.source')}
                initialValue="auto"
                tooltip={t('pages.models.sourceHint')}
              >
                <Select
                  options={(SOURCE_OPTIONS || []).map(s => ({ label: s, value: s }))}
                  placeholder={t('pages.models.selectSource')}
                />
              </Form.Item>
              <Form.Item
                noStyle
                shouldUpdate={(prev, cur) => prev.source !== cur.source}
              >
                {({ getFieldValue }) => (
                  getFieldValue('source') === 'torchvision' ? (
                    <Form.Item name="architecture" label={t('pages.models.architecture')}>
                      <Input placeholder="resnet18, efficientnet_b0, ..." />
                    </Form.Item>
                  ) : null
                )}
              </Form.Item>
            </>
          )}

          {isRemoteImport && (uploadImportSource === 'huggingface' || uploadImportSource === 'modelscope') && (
            <>
              <Form.Item
                name="repo_id"
                label={t('pages.models.repoId')}
                extra={t('pages.models.repoIdHint')}
                rules={[
                  { required: true, message: t('pages.models.repoIdRequired') },
                  {
                    pattern: /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/,
                    message: t('pages.models.repoIdInvalid'),
                  },
                ]}
              >
                <Input placeholder={t('pages.models.repoIdPlaceholder')} autoComplete="off" />
              </Form.Item>
              <Form.Item
                name="revision"
                label={`${t('pages.models.revision')} (${t('pages.models.optional')})`}
                extra={t('pages.models.revisionHint')}
              >
                <Input placeholder="main" autoComplete="off" />
              </Form.Item>
              <Form.Item
                name="import_token"
                label={`${t('pages.models.importToken')} (${t('pages.models.optional')})`}
                extra={t('pages.models.importTokenHint')}
              >
                <Input.Password autoComplete="new-password" spellCheck={false} />
              </Form.Item>
            </>
          )}
          {isRemoteImport && uploadImportSource === 'nfs' && (
            <>
              <Form.Item
                name="nfs_root"
                label={t('pages.models.nfsRoot')}
                extra={t('pages.models.nfsRootHint')}
                rules={[{ required: true, message: t('pages.models.nfsRootRequired') }]}
              >
                <Select
                  showSearch
                  options={nfsRoots.map(root => ({ value: root.id, label: root.label }))}
                  placeholder={t('pages.models.nfsRootPlaceholder')}
                  notFoundContent={t('pages.models.nfsRootEmpty')}
                />
              </Form.Item>
              <Form.Item
                name="nfs_path"
                label={t('pages.models.nfsPath')}
                extra={t('pages.models.nfsPathHint')}
                rules={[
                  {
                    required: true,
                    whitespace: true,
                    message: t('pages.models.nfsPathRequired'),
                  },
                  {
                    validator: (_, value) => {
                      const path = String(value ?? '').trim();
                      if (!path) return Promise.resolve();
                      const valid = !path.startsWith('/')
                        && !path.includes('\\')
                        && !path.includes('\0')
                        && path !== '.'
                        && !path.split('/').includes('..');
                      return valid
                        ? Promise.resolve()
                        : Promise.reject(new Error(t('pages.models.nfsPathInvalid')));
                    },
                  },
                ]}
              >
                <Input placeholder="models/Qwen3.5-0.8B" autoComplete="off" />
              </Form.Item>
            </>
          )}
          {isRemoteImport && uploadImportSource === 's3' && (
            <Form.Item
              name="source_uri"
              label={t('pages.models.sourceUri')}
              extra={t('pages.models.sourceUriHint')}
              rules={[
                { required: true, message: t('pages.models.sourceUriRequired') },
                {
                  pattern: /^s3:\/\/[^/]+\/.+$/,
                  message: t('pages.models.sourceUriInvalid'),
                },
              ]}
            >
              <Input placeholder="s3://bucket/models/example" autoComplete="off" />
            </Form.Item>
          )}

          <Form.Item
            name="artifact_format"
            label={t('pages.models.artifactFormat')}
            initialValue="auto"
          >
            <Select
              options={[
                { value: 'auto', label: t('pages.models.artifactFormatAuto') },
                ...(artifactCatalog?.formats || []).map(format => ({
                  value: format.id,
                  label: `${format.label} — ${format.capabilities.map(
                    capability => t(`pages.models.capability.${capability}`),
                  ).join(', ')}`,
                })),
              ]}
            />
          </Form.Item>
          {selectedArtifactDescriptor?.compiled && (
            <Alert
              type="warning"
              showIcon
              style={{ marginBottom: 16 }}
              message={t('pages.models.compiledArtifactHint')}
            />
          )}
          <Form.Item
            name="primary_file"
            label={`${t('pages.models.primaryFile')} (${t('pages.models.optional')})`}
            tooltip={isRemoteImport
              ? t('pages.models.importPrimaryFileHint')
              : t('pages.models.primaryFileHint')}
          >
            {isRemoteImport ? (
              <AutoComplete
                options={importPrimaryOptions}
                filterOption={(input, option) => String(option?.value || '')
                  .toLowerCase()
                  .includes(input.toLowerCase())}
                placeholder="repository/demo/1/model.gguf"
              />
            ) : (
              <Input placeholder="repository/demo/1/model.xml" />
            )}
          </Form.Item>

          {!isRemoteImport && (
            <>
              <Form.Item
                name="runtime_requirements"
                label={`${t('pages.models.runtimeRequirements')} (${t('pages.models.optional')})`}
                tooltip={t('pages.models.runtimeRequirementsHint')}
              >
                <Input.TextArea rows={2} placeholder='{"tensorrt":"8.6","gpu_compute_cap":"8.6"}' />
              </Form.Item>
              <Form.Item
                name="files"
                label={t('pages.models.files')}
                extra={`${acceptedArtifactSuffixes}. ${t('pages.models.modelFolderHint')}`}
                dependencies={['directoryFiles']}
                rules={[
                  ({ getFieldValue }) => ({
                    validator(_rule, value) {
                      const looseCount = value?.fileList?.length || 0;
                      const directoryCount = getFieldValue('directoryFiles')?.fileList?.length || 0;
                      if (looseCount && directoryCount) {
                        return Promise.reject(new Error(t('pages.models.uploadChooseOneSource')));
                      }
                      if (!looseCount && !directoryCount) {
                        return Promise.reject(new Error(t('pages.models.uploadFilesRequired')));
                      }
                      return Promise.resolve();
                    },
                  }),
                ]}
              >
                <Upload beforeUpload={() => false} multiple accept={acceptedArtifactSuffixes}>
                  <Button icon={<UploadOutlined />}>{t('pages.models.chooseFiles')}</Button>
                </Upload>
              </Form.Item>
              <Form.Item
                name="directoryFiles"
                label={t('pages.models.chooseModelFolder')}
                extra={t('pages.models.modelFolderPathHint')}
              >
                <Upload beforeUpload={() => false} directory multiple>
                  <Button icon={<UploadOutlined />}>{t('pages.models.chooseModelFolder')}</Button>
                </Upload>
              </Form.Item>
            </>
          )}

          {isRemoteImport && (
            <Form.Item>
              <Button
                htmlType="button"
                onClick={handleImportPreview}
                loading={previewingImport}
              >
                {previewingImport
                  ? t('pages.models.previewingImport')
                  : t('pages.models.previewImport')}
              </Button>
            </Form.Item>
          )}
          {isRemoteImport && importPreviewError && (
            <Alert
              type="error"
              showIcon
              style={{ marginBottom: 16 }}
              message={importPreviewError}
            />
          )}
          {isRemoteImport && importPreview && (
            <Card
              size="small"
              style={{ marginBottom: 16 }}
              title={(
                <Space wrap>
                  <span>{t('pages.models.importPreviewReady')}</span>
                  <Tag color="green">{importPreview.artifact_format}</Tag>
                </Space>
              )}
            >
              <Space direction="vertical" size={6} style={{ width: '100%' }}>
                <Typography.Text>
                  {t('pages.models.importPreviewSummary', {
                    fileCount: importPreview.file_count,
                    size: formatBytes(importPreview.total_bytes),
                    format: importPreview.artifact_format,
                  })}
                </Typography.Text>
                {uploadImportSource !== 'nfs' && (
                  <>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      {t('pages.models.importFileSelectionHint')}
                    </Typography.Text>
                    <Space
                      size={8}
                      wrap
                      style={{ width: '100%', justifyContent: 'space-between' }}
                    >
                      <Typography.Text strong>
                        {t('pages.models.importSelectedSummary', {
                          count: selectedImportFiles.length,
                          total: importPreview.files.length,
                          size: formatBytes(selectedImportSize),
                        })}
                      </Typography.Text>
                      <Space size={0}>
                        <Button
                          size="small"
                          type="link"
                          onClick={() => setSelectedImportFiles(
                            importPreview.files.map(file => file.path),
                          )}
                        >
                          {t('pages.models.importSelectAll')}
                        </Button>
                        <Button
                          size="small"
                          type="link"
                          disabled={selectedImportFiles.length === 0}
                          onClick={() => setSelectedImportFiles([])}
                        >
                          {t('pages.models.importClearSelection')}
                        </Button>
                      </Space>
                    </Space>
                  </>
                )}
                {importPreview.resolved_revision && (
                  <Typography.Text
                    copyable={{ text: importPreview.resolved_revision }}
                    style={{ fontSize: 12, wordBreak: 'break-all' }}
                  >
                    {t('pages.models.resolvedRevision')}: {importPreview.resolved_revision}
                  </Typography.Text>
                )}
                {importPreview.primary_file && (
                  <Typography.Text style={{ fontSize: 12, wordBreak: 'break-all' }}>
                    {t('pages.models.primaryFile')}: {importPreview.primary_file}
                  </Typography.Text>
                )}
                <Table<ModelImportFile>
                  rowKey="path"
                  size="small"
                  dataSource={importPreview.files}
                  rowSelection={uploadImportSource === 'nfs' ? undefined : {
                    selectedRowKeys: selectedImportFiles,
                    onChange: keys => setSelectedImportFiles(keys.map(String)),
                  }}
                  pagination={{ pageSize: 5, showSizeChanger: false, size: 'small' }}
                  scroll={{ x: 'max-content' }}
                  columns={[
                    {
                      title: t('pages.models.artifactFile'),
                      dataIndex: 'path',
                      key: 'path',
                      ellipsis: true,
                      render: (path: string) => (
                        <span style={{ wordBreak: 'break-all' }}>{path}</span>
                      ),
                    },
                    {
                      title: t('pages.models.artifactSize'),
                      dataIndex: 'size',
                      key: 'size',
                      width: 110,
                      render: (size: number | string) => formatBytes(size),
                    },
                  ]}
                />
              </Space>
            </Card>
          )}

          {uploadProgress > 0 && (
            <Form.Item>
              <Progress percent={uploadProgress} status={uploadProgress >= 100 ? 'success' : 'active'} />
            </Form.Item>
          )}
          <Form.Item>
            <Space>
              <Button
                type="primary"
                htmlType="submit"
                loading={uploading}
                disabled={
                  (isRemoteImport && previewingImport)
                  || (
                    isRemoteImport
                    && uploadImportSource !== 'nfs'
                    && !!importPreview
                    && selectedImportFiles.length === 0
                  )
                }
              >
                {isRemoteImport
                  ? t('pages.models.startImport')
                  : t('common.confirm')}
              </Button>
              <Button
                onClick={closeUploadModal}
                disabled={uploading || (uploadProgress > 0 && uploadProgress < 100)}
              >
                {t('common.cancel')}
              </Button>
            </Space>
          </Form.Item>
        </Form>
      </Modal>

      {/* Wide dialog: the embedded ServingCapacityFields grid pairs fields in
          two columns, so the default 520px width would cram them; maxWidth
          keeps it inside small viewports (same pattern as the versions modal). */}
      <Modal title={t('pages.models.deployToKfp')} open={!!deployTarget} onCancel={() => setDeployTarget(null)} footer={null} destroyOnHidden zIndex={1200} width={960} style={{ maxWidth: 'calc(100vw - 32px)' }}>
        {deployTarget && (() => {
          const v = versions.find(x => x.version === deployTarget.version);
          const fp = v?.file_path || '';
          const fname = fp.split('/').pop() || '-';
          const ext = fname.includes('.') ? fname.split('.').pop()?.toUpperCase() : '-';
          const sizeStr = formatBytes(v?.size_bytes ?? 0);
          return (
            <Card size="small" style={{ marginBottom: 16 }}>
              <Space direction="vertical" size={2}>
                <span><strong>{t('pages.models.version')}:</strong> {deployTarget.version}</span>
                <span><strong>{t('pages.models.artifactFile')}:</strong> {fname}</span>
                <span><strong>{t('pages.models.artifactFormat')}:</strong> {v?.metadata?.artifact_format || ext}</span>
                <span><strong>{t('pages.models.artifactSize')}:</strong> {sizeStr}</span>
              </Space>
            </Card>
          );
        })()}
        <Form
          form={deployForm}
          key={deployTarget ? deployTarget.version : 'closed'}
          onFinish={handleDeploySubmit}
          layout="vertical"
          preserve={false}
        >
          {/* One version may hold several primary artifacts (several quantizations
              of one model directory); this renders the choice only when there is
              one to make, and the backend keeps the recorded primary otherwise. */}
          {deployTarget && (
            <DeployPrimaryFileField
              modelId={deployTarget.modelId}
              version={deployTarget.version}
              formatDescriptor={deployFormatDescriptor}
            />
          )}
          {(() => {
            const dv = deployTarget ? versions.find(x => x.version === deployTarget.version) : undefined;
            const isIR = dv?.metadata?.artifact_format === 'openvino-ir'
              || /\.xml$/i.test(dv?.file_path || '');
            const isLLM = deployMode !== 'vision';
            const lockedRuntime = runtimeLabelForMode(deployMode)
              || (isIR ? 'kserve-openvino' : undefined);
            return (
              <>
          <Form.Item
            name="runtime_type"
            label={t('pages.models.runtime')}
            rules={[{ required: true }]}
            initialValue={lockedRuntime}
          >
            <Select
              placeholder={t('pages.models.runtime')}
              disabled={isIR || isLLM}
              options={runtimes.map((r) => ({
                value: r.name,
                disabled: r.disabled,
                label: `${r.name.replace(/^kserve-/, '')}${r.model_type ? ` (${r.model_type})` : ''}`,
              }))}
            />
          </Form.Item>
          {isIR && (
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
              message={t('pages.models.irRuntimeLocked')}
            />
          )}
          {isLLM && (
            <Alert
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
              message={deployMode === 'llama-rpc'
                ? t('pages.models.ggufRuntimeHint')
                : t('pages.models.llmRuntimeHint')}
            />
          )}
          {!isIR && deployRuntimeValue === 'kserve-openvino' && (
            <Alert
              type="warning"
              showIcon
              style={{ marginBottom: 16 }}
              message={t('pages.models.openvinoOnnxHint')}
            />
          )}
              </>
            );
          })()}
          {deployMode !== 'llama-rpc' && (
            <Form.Item
              name="gpu"
              label={t('pages.models.gpu')}
              extra={computeResources.length ? t('pages.models.computeResources') : undefined}
              initialValue={deployMode === 'vllm' ? 'nvidia' : 'cpu'}
            >
              <Select
                onChange={() => {
                  deployForm.setFieldValue('placement_mode', 'auto');
                  deployForm.setFieldValue('node', undefined);
                  deployForm.setFieldValue('nodes', []);
                  deployForm.setFieldValue('colocate_predictor', false);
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
            modelSizeBytes={deployVersion?.size_bytes}
            computeResources={computeResources}
            rpcWorkers={rpcWorkers}
            modelId={selectedModel?.id || ''}
            version={deployTarget?.version || ''}
          />
          <Form.Item name="domain" label={`${t('pages.models.domain')} (${t('pages.training.recommended')})`} extra={t('pages.models.domainHint')}>
            <Input placeholder="model-detect.example.com" />
          </Form.Item>
          <Form.Item>
            <Space>
              <Button type="primary" htmlType="submit" loading={deploying}>{t('common.confirm')}</Button>
              <Button onClick={() => setDeployTarget(null)}>{t('common.cancel')}</Button>
            </Space>
          </Form.Item>
        </Form>
      </Modal>

      {/* Embedded Netron model viewer (self-hosted under /netron/). */}
      <Modal
        title={t('pages.models.netronViewer')}
        open={!!netronUrl}
        onCancel={() => setNetronUrl(null)}
        footer={null}
        destroyOnClose
        width="90%"
        zIndex={1200}
        styles={{ body: { height: '80vh', padding: 0 } }}
      >
        {netronUrl && (
          <iframe
            src={netronUrl}
            title="Netron"
            style={{ width: '100%', height: '100%', border: 0 }}
          />
        )}
      </Modal>

      <EdgePackageModal
        open={!!packageTarget}
        modelId={selectedModel?.id || ''}
        version={packageTarget}
        onClose={() => setPackageTarget(null)}
      />

      {/* Ad-hoc single-image trial with optional Grad-CAM (no deployment). */}
      <TryModelModal
        model={selectedModel}
        version={tryTarget?.version || null}
        filePath={tryTarget?.filePath || null}
        onClose={() => setTryTarget(null)}
      />
    </Card>
  );
};

// Expanded row content for the Versions table: lazily lists EVERY file in the
// version's S3 prefix (the table row itself only shows the primary file_path,
// which is the ONNX after deploy — the original .pt is a sibling). Per-file
// artifact actions (Test with image / Visualize / Download) live here.
const VersionFilesRow: React.FC<{
  modelId: string;
  modelName: string;
  version: string;
  artifactCapabilities?: string[];
  onDownload: (modelId: string, modelName: string, version: string, filePath: string) => void;
  onTry: (fileName: string) => void;
  onVisualize: (uri: string) => void;
}> = ({ modelId, modelName, version, artifactCapabilities, onDownload, onTry, onVisualize }) => {
  const { t } = useTranslation();
  const [files, setFiles] = useState<ModelVersionFile[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    modelApi.getVersionFiles(modelId, version)
      .then((res) => { if (alive) setFiles(res.data.files || []); })
      .catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; };
  }, [modelId, version]);

  if (failed) return <span style={{ color: '#999' }}>{t('pages.models.versionFilesFailed')}</span>;
  if (!files) return <Spin size="small" />;
  if (files.length === 0) return <Empty description={t('pages.models.versionFilesEmpty')} image={Empty.PRESENTED_IMAGE_SIMPLE} />;

  return (
    <Space direction="vertical" style={{ width: '100%', padding: '4px 0' }} size={4}>
      {files.map((f) => {
        const name = f.name;
        const lower = name.toLowerCase();
        const canTry = /\.(pt|onnx)$/i.test(lower) && (
          !Array.isArray(artifactCapabilities) || artifactCapabilities.includes('trial')
        );
        const canView = /\.(onnx|pt|pth|tflite|pb|keras|h5|gguf|caffemodel|mlmodel)$/i.test(lower);
        return (
          <Space key={name} size={12} style={{ fontSize: 13 }}>
            <Typography.Text style={{ minWidth: 220 }}>{name}</Typography.Text>
            <Tag>{formatBytes(f.size)}</Tag>
            {f.modified_at && <Typography.Text type="secondary" style={{ fontSize: 12 }}>{f.modified_at}</Typography.Text>}
            {canTry && (
              <Button size="small" type="link" icon={<ExperimentOutlined />} onClick={(e) => { e.stopPropagation(); onTry(name); }}>
                {t('pages.models.tryModel')}
              </Button>
            )}
            {canView && (
              <Button size="small" type="link" icon={<EyeOutlined />} onClick={(e) => { e.stopPropagation(); onVisualize(f.uri); }}>
                {t('pages.models.visualize')}
              </Button>
            )}
            <Button size="small" type="link" icon={<DownOutlined />} onClick={(e) => { e.stopPropagation(); onDownload(modelId, modelName, version, name); }}>
              {t('pages.models.downloadArtifact')}
            </Button>
          </Space>
        );
      })}
    </Space>
  );
};

export const ModelVersions: React.FC = () => {
  const { t } = useTranslation();
  return (
    <Card title={t('pages.models.versions')}>
      <p>{t('pages.models.todo')}</p>
    </Card>
  );
};

export default Models;
