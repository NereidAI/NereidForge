# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Idempotent startup upgrade for RPC lease device-group identity.

The canonical PostgreSQL migration lives in ``migrations/004_*``. These tests
exercise the lightweight startup path on SQLite, including legacy-row
backfill, unique device-group exclusion, and safe repeated execution.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app.main import _ensure_rpc_worker_device_groups


def test_startup_migration_backfills_groups_and_enforces_uniqueness() -> None:
    """Legacy endpoint leases become isolated device groups and stay idempotent."""
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text(
            """
            CREATE TABLE rpc_worker_leases (
                endpoint VARCHAR PRIMARY KEY,
                owner_task_id VARCHAR NOT NULL
            )
            """
        ))
        conn.execute(text(
            "INSERT INTO rpc_worker_leases (endpoint, owner_task_id) "
            "VALUES ('rpc-xpu:50052', 'task-old')"
        ))

    _ensure_rpc_worker_device_groups(engine)
    # A second startup must not fail on existing columns/index.
    _ensure_rpc_worker_device_groups(engine)

    inspector = inspect(engine)
    columns = {
        column["name"]: column for column in inspector.get_columns("rpc_worker_leases")
    }
    assert {"vendor", "backend", "device_group"} <= set(columns)
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT vendor, backend, device_group FROM rpc_worker_leases"
        )).one()
    assert row == ("unknown", "unknown", "rpc-xpu:50052")

    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO rpc_worker_leases "
            "(endpoint, owner_task_id, device_group) "
            "VALUES ('rpc-xpu-vulkan:50052', 'task-new', 'shared-gpu')"
        ))
    with pytest.raises(IntegrityError):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO rpc_worker_leases "
                "(endpoint, owner_task_id, device_group) "
                "VALUES ('rpc-xpu-sycl:50052', 'task-other', 'shared-gpu')"
            ))


def test_startup_migration_skips_database_without_lease_table() -> None:
    """A fresh/partial database is left for create_all or later startup."""
    engine = create_engine("sqlite:///:memory:")
    _ensure_rpc_worker_device_groups(engine)
    assert "rpc_worker_leases" not in set(inspect(engine).get_table_names())
