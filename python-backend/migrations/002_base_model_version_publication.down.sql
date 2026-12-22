-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Remove publication lineage without touching any model artifact bytes. The
-- transaction ensures that a failed rollback leaves the previous schema intact.
BEGIN;

DROP INDEX IF EXISTS uq_base_models_source_version;

ALTER TABLE base_models DROP COLUMN IF EXISTS source_version_id;
ALTER TABLE base_models DROP COLUMN IF EXISTS source_model_id;

COMMIT;
