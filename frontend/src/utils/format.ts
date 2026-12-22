// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

import i18n from '../i18n';

// Format dates and times according to the active UI language:
// Chinese: YYYY/MM/DD HH:mm.
// English and other languages: MM/DD/YYYY, h:mm AM/PM.
export const formatDateTime = (d: string | number | Date): string => {
  const date = new Date(d);
  if (isNaN(date.getTime())) return '-';
  const lang = i18n.language || 'en';
  if (lang.startsWith('zh')) {
    const pad = (n: number) => String(n).padStart(2, '0');
    return `${date.getFullYear()}/${pad(date.getMonth() + 1)}/${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }
  // Use the US locale for English and other languages.
  return date.toLocaleString('en-US', {
    month: 'numeric', day: 'numeric', year: 'numeric',
    hour: 'numeric', minute: '2-digit', hour12: true,
  });
};

// formatBytes renders the decimal units used by artifact upload metadata.
// Model bundle sizes can exceed 32-bit values, so callers must preserve the
// backend value as a number/string without truncating it in the API layer.
export const formatBytes = (bytes: number | string): string => {
  const value = Number(bytes || 0);
  if (!Number.isFinite(value) || value <= 0) return '0 B';
  if (value >= 1e12) return `${(value / 1e12).toFixed(2)} TB`;
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)} GB`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)} MB`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)} KB`;
  return `${value} B`;
};

export const formatDate = (d: string | number | Date): string => {
  const date = new Date(d);
  if (isNaN(date.getTime())) return '-';
  const lang = i18n.language || 'en';
  if (lang.startsWith('zh')) {
    const pad = (n: number) => String(n).padStart(2, '0');
    return `${date.getFullYear()}/${pad(date.getMonth() + 1)}/${pad(date.getDate())}`;
  }
  return date.toLocaleDateString('en-US', { month: 'numeric', day: 'numeric', year: 'numeric' });
};

export default formatDateTime;
