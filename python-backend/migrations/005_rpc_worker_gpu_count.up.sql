-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Add the administrator-declared gpu_count to exclusive RPC Worker leases.
-- The value is snapshotted at reservation time so later directory edits do
-- not change the container resource limit of an already leased Worker.
BEGIN;

ALTER TABLE rpc_worker_leases
    ADD COLUMN IF NOT EXISTS gpu_count INTEGER NOT NULL DEFAULT 1;

COMMIT;
