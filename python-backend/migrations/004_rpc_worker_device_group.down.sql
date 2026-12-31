-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Remove the Profile/device-group lease identity. This does not scale or
-- delete any Worker; roll back the backend code before applying the down script
-- so no writer expects these columns or the device-group index. The constraint
-- drop covers databases created from the current ORM schema; the index drop
-- covers databases upgraded by 004 or the startup lightweight migration.
BEGIN;

ALTER TABLE rpc_worker_leases
    DROP CONSTRAINT IF EXISTS uq_rpc_worker_lease_device_group;

DROP INDEX IF EXISTS uq_rpc_worker_lease_device_group;

ALTER TABLE rpc_worker_leases
    DROP COLUMN IF EXISTS device_group,
    DROP COLUMN IF EXISTS backend,
    DROP COLUMN IF EXISTS vendor;

COMMIT;
