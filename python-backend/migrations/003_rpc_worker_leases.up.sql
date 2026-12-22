-- Copyright (C) 2026 NereidAI
-- SPDX-License-Identifier: Apache-2.0

-- Exclusive llama.cpp RPC endpoint ownership. One row exists from API task
-- reservation until the old predictor is gone and the bound Deployment has
-- reached zero replicas. Coordinates are copied from administrator config so a
-- directory edit cannot redirect reconciliation to a different Workload.
BEGIN;

CREATE TABLE rpc_worker_leases (
    endpoint VARCHAR PRIMARY KEY,
    deployment_namespace VARCHAR NOT NULL,
    deployment_name VARCHAR NOT NULL,
    service_name VARCHAR NOT NULL,
    owner_task_id VARCHAR NOT NULL,
    tenant_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    model_version VARCHAR NOT NULL,
    isvc_namespace VARCHAR NOT NULL,
    isvc_name VARCHAR NOT NULL,
    state VARCHAR NOT NULL DEFAULT 'reserved',
    scale_started BOOLEAN NOT NULL DEFAULT FALSE,
    creation_run_id VARCHAR NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_rpc_worker_lease_deployment
        UNIQUE (deployment_namespace, deployment_name)
);

CREATE INDEX idx_rpc_worker_leases_owner
    ON rpc_worker_leases (owner_task_id);

COMMIT;
