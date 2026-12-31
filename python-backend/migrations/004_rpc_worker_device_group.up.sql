-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Add backend Profile identity to exclusive RPC Worker leases. The
-- device_group column is the cross-endpoint exclusion key for alternative
-- Vulkan/native Profiles that back the same physical GPU. Existing leases are
-- endpoint-only legacy rows, so their endpoint is also a safe unique group.
-- The unique index (rather than ALTER TABLE ADD CONSTRAINT) is idempotent and
-- matches the lightweight startup migration used by deployed backend images.
BEGIN;

ALTER TABLE rpc_worker_leases
    ADD COLUMN IF NOT EXISTS vendor VARCHAR NOT NULL DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS backend VARCHAR NOT NULL DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS device_group VARCHAR;

UPDATE rpc_worker_leases
SET device_group = endpoint
WHERE device_group IS NULL OR device_group = '';

-- Expand-only release: keep the column nullable while old API replicas may
-- still omit it from INSERT. New code always supplies the value, and the
-- endpoint primary key preserves legacy exact-endpoint exclusivity. A later
-- migration can set NOT NULL after every replica is rolled forward.
CREATE UNIQUE INDEX IF NOT EXISTS uq_rpc_worker_lease_device_group
    ON rpc_worker_leases (device_group);

COMMIT;
