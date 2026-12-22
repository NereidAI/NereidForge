-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Published Model Registry versions are database references to their existing
-- S3 artifacts. Manual and S3-reconciled pool rows keep both source IDs NULL.
-- The IF NOT EXISTS forms also complete an earlier partial/manual rollout; the
-- transaction rolls back every change if the unique index cannot be built.
BEGIN;

ALTER TABLE base_models ADD COLUMN IF NOT EXISTS source_model_id VARCHAR;
ALTER TABLE base_models ADD COLUMN IF NOT EXISTS source_version_id VARCHAR;

-- A version can own at most one pool reference; PostgreSQL permits many NULLs.
CREATE UNIQUE INDEX IF NOT EXISTS uq_base_models_source_version
    ON base_models (source_version_id)
    WHERE source_version_id IS NOT NULL;

COMMIT;
