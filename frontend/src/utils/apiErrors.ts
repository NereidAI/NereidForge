// Copyright (C) 2026 YIQISOFT
// SPDX-License-Identifier: Apache-2.0

/**
 * Convert an Axios/FastAPI error body into render-safe text.
 *
 * FastAPI request validation uses an array of structured error objects in
 * `detail`; passing those objects directly to Ant Design's message renderer
 * throws while React tries to render them. Only each validator's human-readable
 * `msg` is retained, avoiding echoing submitted values such as Hub tokens.
 */

interface ApiErrorShape {
  response?: {
    data?: {
      detail?: unknown;
      message?: unknown;
    };
  };
}

/**
 * apiErrorMessage extracts a concise string from known API error envelopes.
 * @param error Unknown thrown value, normally an Axios error.
 * @param fallback Localized message used when no safe textual detail exists.
 * @returns A single string suitable for message.error or Alert content.
 */
export const apiErrorMessage = (error: unknown, fallback: string): string => {
  const data = (error as ApiErrorShape | null | undefined)?.response?.data;
  const detail = data?.detail;
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (typeof item === 'string') return item.trim();
        if (item && typeof item === 'object' && 'msg' in item) {
          const message = (item as { msg?: unknown }).msg;
          return typeof message === 'string' ? message.trim() : '';
        }
        return '';
      })
      .filter(Boolean);
    if (messages.length) return messages.join('; ');
  }
  if (typeof data?.message === 'string' && data.message.trim()) return data.message;
  return fallback;
};

/**
 * primaryCandidatesFromError extracts safe relative paths returned after an
 * ambiguous model primary-artifact validation failure.
 * @param error Unknown thrown value, normally a 400 import-preview response.
 * @returns Candidate paths, or an empty array for every other error shape.
 */
export const primaryCandidatesFromError = (error: unknown): string[] => {
  const detail = (error as ApiErrorShape | null | undefined)?.response?.data as
    | { primary_candidates?: unknown }
    | undefined;
  if (!Array.isArray(detail?.primary_candidates)) return [];
  return detail.primary_candidates.filter(
    (item): item is string => typeof item === 'string' && item.trim().length > 0,
  );
};
