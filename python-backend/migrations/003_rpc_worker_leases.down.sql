-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Remove only NF's coordination records. This never scales or deletes an RPC
-- Deployment; roll back the backend first so it no longer reads these rows.
BEGIN;

DROP TABLE IF EXISTS rpc_worker_leases;

COMMIT;
