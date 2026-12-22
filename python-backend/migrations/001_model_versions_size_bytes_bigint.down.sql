-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Restore the legacy 32-bit column. PostgreSQL deliberately fails if any
-- registered bundle size exceeds INTEGER range instead of truncating data.
ALTER TABLE model_versions
    ALTER COLUMN size_bytes TYPE INTEGER;
