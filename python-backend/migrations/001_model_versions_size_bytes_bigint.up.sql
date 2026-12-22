-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Widen registered artifact bundle sizes for multi-gigabyte model directories.
-- PostgreSQL rewrites the column atomically; existing values remain valid.
ALTER TABLE model_versions
    ALTER COLUMN size_bytes TYPE BIGINT;
