-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Remove publication lineage without touching any model artifact bytes.
DROP INDEX IF EXISTS uq_base_models_source_version;

ALTER TABLE base_models DROP COLUMN source_version_id;
ALTER TABLE base_models DROP COLUMN source_model_id;
