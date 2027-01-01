-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Remove the gpu_count column added by 005. Roll back the backend code first
-- so no writer expects this column.
BEGIN;

ALTER TABLE rpc_worker_leases
    DROP COLUMN IF EXISTS gpu_count;

COMMIT;
