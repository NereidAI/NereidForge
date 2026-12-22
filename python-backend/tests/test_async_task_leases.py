# Copyright (C) 2026 YIQISOFT
# SPDX-License-Identifier: Apache-2.0

"""Async-task lease behavior at the DatasetService public task boundary.

The in-memory database contains only ``async_tasks`` and no cluster clients.
Time is injected so stale-heartbeat decisions are deterministic.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.models.orm import AsyncTask
from app.services.dataset import DatasetService
from app.worker import Worker


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile task JSONB as SQLite JSON for isolated lease sessions."""
    return "JSON"


@pytest.fixture
def service() -> DatasetService:
    """Create a task-only service backed by one in-memory SQLite database."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_connection, _record):
        """Provide the timestamp function used by the ORM server default."""
        dbapi_connection.create_function("now", 0, lambda: datetime.now(timezone.utc).isoformat())

    AsyncTask.__table__.create(engine)
    db = Session(engine)
    yield DatasetService(db, s3=None)  # type: ignore[arg-type]
    db.close()


def _add_task(
    service: DatasetService,
    task_id: str,
    *,
    status: str = "pending",
    updated_at: datetime | None = None,
) -> None:
    """Persist one model-import task with realistic non-secret parameters."""
    task = AsyncTask(
        id=task_id,
        tenant_id="default",
        type="model_import",
        status=status,
        progress=20,
        params={
            "bundle_uri": "s3://nereidforge/models/m/imports/task/",
            "source_token_encrypted": "v1:secret",
        },
        created_by="tester",
        started_at=updated_at,
        updated_at=updated_at,
    )
    service.db.add(task)
    service.db.commit()


def test_pending_task_can_be_claimed_by_only_one_worker(service: DatasetService) -> None:
    """A successful claim fences other workers and hides lease internals from API output."""
    old = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    _add_task(service, "task-claim")

    assert service.claim_async_task("task-claim", "worker-a", now=old) is True
    assert service.claim_async_task("task-claim", "worker-b", now=old) is False

    public = service.get_async_task("default", "task-claim")
    assert public is not None
    assert public["status"] == "processing"
    assert public["started_at"] == old.isoformat()
    assert public["updated_at"] == old.isoformat()
    assert "_worker_owner" not in public["params"]
    assert public["params"]["source_token_encrypted"] == "***"


def test_heartbeat_keeps_a_processing_task_alive(service: DatasetService) -> None:
    """A recent owner heartbeat prevents stale-task recovery."""
    old = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    heartbeat = datetime(2026, 12, 21, 9, 0, 30, tzinfo=timezone.utc)
    now = datetime(2026, 12, 21, 9, 1, 20, tzinfo=timezone.utc)
    _add_task(service, "task-heartbeat")
    assert service.claim_async_task("task-heartbeat", "worker-a", now=old)

    assert service.heartbeat_async_task("task-heartbeat", "worker-a", now=heartbeat) is True
    expired = service.recover_expired_async_tasks(60, now=now)

    assert expired == []
    public = service.get_async_task("default", "task-heartbeat")
    assert public is not None
    assert public["status"] == "processing"
    assert public["updated_at"] == heartbeat.isoformat()


def test_expired_processing_task_fails_and_is_not_automatically_retried(
    service: DatasetService,
) -> None:
    """An orphaned task becomes visibly failed with credentials and lease removed."""
    old = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
    _add_task(service, "task-orphan", status="processing", updated_at=old)

    expired = service.recover_expired_async_tasks(60, now=now)

    assert [item["id"] for item in expired] == ["task-orphan"]
    assert expired[0]["type"] == "model_import"
    public = service.get_async_task("default", "task-orphan")
    assert public is not None
    assert public["status"] == "failed"
    assert public["completed_at"] == now.isoformat()
    assert "lease expired" in public["error_message"]
    assert "source_token" not in public["params"]
    assert "source_token_encrypted" not in public["params"]
    assert "_worker_owner" not in public["params"]

    assert service.recover_expired_async_tasks(60, now=now) == []
    assert service.claim_async_task("task-orphan", "worker-b", now=now) is False


def test_cancelled_task_is_never_recovered_as_stale(service: DatasetService) -> None:
    """User cancellation remains terminal even after its heartbeat becomes old."""
    old = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
    _add_task(service, "task-cancelled", status="cancelled", updated_at=old)

    assert service.recover_expired_async_tasks(60, now=now) == []
    public = service.get_async_task("default", "task-cancelled")
    assert public is not None
    assert public["status"] == "cancelled"


def test_worker_rolls_back_before_recording_a_failed_task(
    service: DatasetService,
    monkeypatch,
) -> None:
    """A flush failure must not leave the task processing or poison later cycles."""
    _add_task(service, "task-flush-failure")
    worker = Worker.__new__(Worker)
    worker.db = service.db
    worker.dataset = service
    worker.worker_id = "worker-a"
    # Skip lease recovery: this test exercises the per-task exception boundary.
    worker._last_task_recovery = float("inf")

    class _NoopHeartbeat:
        """Avoid a background thread while the synchronous task is running."""

        def __init__(self, *_args) -> None:
            """Accept the task id and owner used by the real heartbeat."""

        def start(self) -> None:
            """Do nothing."""

        def stop(self) -> None:
            """Do nothing."""

    monkeypatch.setattr("app.worker._AsyncTaskHeartbeat", _NoopHeartbeat)

    def fail_flush(_task: AsyncTask) -> None:
        """Force a database integrity error and an inactive ORM transaction."""
        service.db.add(AsyncTask(id="broken-row", tenant_id=None, type="probe"))  # type: ignore[arg-type]
        service.db.commit()

    worker.process_async_task = fail_flush  # type: ignore[method-assign]
    worker.process_async_tasks()

    public = service.get_async_task("default", "task-flush-failure")
    assert public is not None
    assert public["status"] == "failed"
    assert public["error_message"]
    assert service.recover_expired_async_tasks(60) == []

    # Services keep their session references across poll cycles; closing the
    # shared session must not make self.db diverge from dataset.db.
    worker._close_db()
    assert worker.db is service.db
    assert worker._db() is service.db
