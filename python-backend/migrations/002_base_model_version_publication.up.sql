-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Published Model Registry versions are database references to their existing
-- S3 artifacts. Manual and S3-reconciled pool rows keep both source IDs NULL.
ALTER TABLE base_models ADD COLUMN source_model_id VARCHAR;
ALTER TABLE base_models ADD COLUMN source_version_id VARCHAR;

-- A version can own at most one pool reference; PostgreSQL permits many NULLs.
CREATE UNIQUE INDEX uq_base_models_source_version
    ON base_models (source_version_id)
    WHERE source_version_id IS NOT NULL;
