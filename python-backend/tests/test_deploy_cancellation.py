# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for interruptible model deployment cancellation.

Fake KFP and Kubernetes doubles prove that only the task-owned run is
terminated, long waits observe cancellation promptly, and terminal model
metadata preserves the confirmed live InferenceService state without deleting
model records or S3 artifacts.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from app.api.routers.models import serving_status
from app.clients import cluster_ops
from app.clients import k8s as k8s_mod
from app.clients.k8s import K8sServingReader
from app.db.base import Base
from app.models.orm import AsyncTask
from app.models.orm import Model as ModelORM
from app.models.orm import ModelVersion as ModelVersionORM
from app.services.dataset import AsyncTaskCancelled, DatasetService
from app.services.models import ModelService
from app.worker import Worker


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile PostgreSQL JSONB columns as JSON for the isolated lifecycle DB."""
    return "JSON"


@pytest.fixture
def db(tmp_path):
    """Create a file-backed DB so a second session can commit cancellation."""
    engine = create_engine(f"sqlite:///{tmp_path / 'deploy-cancel.db'}")

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_connection, _record):
        """Provide the timestamp function used by ORM server defaults."""
        dbapi_connection.create_function(
            "now", 0, lambda: datetime.now().isoformat(),
        )

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def _create_version(
    db: Session,
    *,
    task_id: str = "task-1",
    deploy_status: str = "deploying",
    status: str = "deploying",
) -> ModelVersionORM:
    """Create one model and version owned by the supplied deployment task."""
    model = ModelORM(
        id="model-1",
        tenant_id="default",
        name="demo",
        description="",
        framework="onnx",
        task_type="detection",
        created_by="admin",
    )
    version = ModelVersionORM(
        id="mv-1",
        model_id=model.id,
        tenant_id="default",
        version="v1",
        description="",
        file_path="s3://nereidforge/models/model-1/v1/model.onnx",
        size_bytes=1,
        metadata_={
            "service": "model-model-1-v1",
            "deploy_task_id": task_id,
            "deploy_status": deploy_status,
            "deployed": False,
        },
        status=status,
        artifacts=[],
        created_by="admin",
    )
    db.add_all([model, version])
    db.commit()
    return version


def _params() -> dict:
    """Return the deployment coordinates used by reconciliation messages."""
    return {
        "tenant": "default",
        "model_id": "model-1",
        "version": "v1",
        "is_name": "model-model-1-v1",
        "ns": "nereidforge",
    }


def _reader(*, available: bool = True) -> K8sServingReader:
    """Construct a serving reader without loading Kubernetes configuration."""
    reader = K8sServingReader()
    reader._loaded = True
    reader._available = available
    return reader


def test_submit_pipeline_checks_cancellation_with_owned_run_id(monkeypatch) -> None:
    """A 20-second KFP poll becomes at most two-second cancellation slices."""
    runs = []

    class _Client:
        """Return one task-owned run and keep it in a nonterminal state."""

        @staticmethod
        def create_run_from_pipeline_package(**_kwargs):
            """Simulate KFP submission without compiling or contacting a cluster."""
            return SimpleNamespace(run_id="run-owned")

        @staticmethod
        def get_run(run_id):
            """Return a running detail object for the submitted run."""
            runs.append(run_id)
            return SimpleNamespace(state="RUNNING", error="")

    monkeypatch.setattr(cluster_ops, "_kfp_client", lambda: _Client())
    monkeypatch.setattr(cluster_ops, "_pipeline_package", lambda _name: "/tmp/fake.yaml")
    sleeps: list[float] = []
    monkeypatch.setattr(cluster_ops.time, "sleep", sleeps.append)
    checked: list[str] = []

    def cancel_check(run_id: str) -> None:
        """Raise on the third check after proving the run id is propagated."""
        checked.append(run_id)
        if len(checked) == 3:
            raise AsyncTaskCancelled("stop requested")

    with pytest.raises(AsyncTaskCancelled, match="stop requested"):
        cluster_ops.submit_pipeline(
            "deploy", {}, "deploy-run", poll_interval=20,
            cancel_check=cancel_check,
        )

    assert checked == ["run-owned", "run-owned", "run-owned"]
    assert runs == ["run-owned"]
    assert sleeps == [2.0]


def test_submit_pipeline_records_run_before_wait_and_cancel(monkeypatch) -> None:
    """The owner records the accepted run id before waiting or checking cancel."""

    class _Client:
        """Return one task-owned run without contacting a cluster."""

        @staticmethod
        def create_run_from_pipeline_package(**_kwargs):
            """Simulate KFP accepting the submitted pipeline."""
            return SimpleNamespace(run_id="run-recorded")

        @staticmethod
        def get_run(_run_id):
            """Reject polling because cancellation interrupts before the wait."""
            raise AssertionError("unexpected poll before cancellation check")

    monkeypatch.setattr(cluster_ops, "_kfp_client", lambda: _Client())
    monkeypatch.setattr(cluster_ops, "_pipeline_package", lambda _name: "/tmp/fake.yaml")
    events: list[tuple[str, str]] = []

    def on_submitted(run_id: str) -> None:
        """Record the durable ownership hook invocation."""
        events.append(("submitted", run_id))

    def cancel_check(run_id: str) -> None:
        """Interrupt immediately after proving submission hook order."""
        events.append(("cancel", run_id))
        raise AsyncTaskCancelled("stop requested")

    with pytest.raises(AsyncTaskCancelled, match="stop requested"):
        cluster_ops.submit_pipeline(
            "deploy", {}, "deploy-run", on_submitted=on_submitted,
            cancel_check=cancel_check,
        )

    assert events == [("submitted", "run-recorded"), ("cancel", "run-recorded")]


def test_submit_pipeline_cancels_run_when_owner_record_fails(monkeypatch) -> None:
    """An unrecorded creation run is terminated instead of left unfenced."""
    from app.clients import kfp as kfp_mod

    class _Client:
        """Return one task-owned run without contacting a cluster."""

        @staticmethod
        def create_run_from_pipeline_package(**_kwargs):
            """Simulate KFP accepting the submitted pipeline."""
            return SimpleNamespace(run_id="run-unrecorded")

    cancelled: list[str] = []

    class _KFPClient:
        """Record the REST termination call for the unrecorded run."""

        def __init__(self, _cfg) -> None:
            """Accept the config callback used by KFPClient."""

        def cancel_run(self, run_id: str) -> None:
            """Record the requested termination."""
            cancelled.append(run_id)

    monkeypatch.setattr(cluster_ops, "_kfp_client", lambda: _Client())
    monkeypatch.setattr(cluster_ops, "_pipeline_package", lambda _name: "/tmp/fake.yaml")
    monkeypatch.setattr(kfp_mod, "KFPClient", _KFPClient)

    def fail_record(_run_id: str) -> None:
        """Emulate a database failure persisting the run id."""
        raise RuntimeError("lease record unavailable")

    with pytest.raises(RuntimeError, match="lease record unavailable"):
        cluster_ops.submit_pipeline(
            "deploy", {}, "deploy-run", on_submitted=fail_record,
        )

    assert cancelled == ["run-unrecorded"]


def test_cancellation_awaits_terminal_kfp_run_state(monkeypatch) -> None:
    """Cancellation polls until the task-owned run can no longer apply."""
    worker = Worker.__new__(Worker)
    worker._task_cancelled = lambda _task_id: True
    worker.kfp = SimpleNamespace(cancel_run=lambda _run_id: None)
    states = iter([("RUNNING", ""), ("SUCCEEDED", "")])
    monkeypatch.setattr(
        "app.clients.cluster_ops.get_run_state", lambda _run_id: next(states),
    )
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    with pytest.raises(AsyncTaskCancelled, match="reached a terminal state"):
        worker._check_deploy_cancellation("task-1", "run-owned")

    assert sleeps == [2.0]


def test_wait_until_ready_checks_cancellation_between_live_reads(monkeypatch) -> None:
    """The five-second readiness sleep also yields within two seconds."""
    reader = _reader()
    monkeypatch.setattr(reader, "isvc_presence", lambda _name, _ns: True)
    monkeypatch.setattr(
        reader,
        "describe",
        lambda _name, _ns, force=False: {"ready": False, "error": "starting"},
    )
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    checks = {"count": 0}

    def cancel_check() -> None:
        """Stop during the first sleep slice."""
        checks["count"] += 1
        if checks["count"] == 3:
            raise AsyncTaskCancelled("stop requested")

    with pytest.raises(AsyncTaskCancelled, match="stop requested"):
        reader.wait_until_ready(
            "svc", "ns", timeout=60, interval=5, cancel_check=cancel_check,
        )

    assert sleeps == [2.0]


def test_cancellation_check_terminates_only_the_current_run() -> None:
    """The worker asks KFP to stop the exact run passed by the current wait."""
    cancelled: list[str] = []
    worker = Worker.__new__(Worker)
    worker._task_cancelled = lambda _task_id: True
    worker.kfp = SimpleNamespace(cancel_run=cancelled.append)

    with pytest.raises(AsyncTaskCancelled, match="run-owned"):
        worker._check_deploy_cancellation("task-1", "run-owned")

    assert cancelled == ["run-owned"]


def test_cancellation_survives_kfp_termination_error() -> None:
    """A failed termination request does not replace cancellation with failure."""
    worker = Worker.__new__(Worker)
    worker._task_cancelled = lambda _task_id: True

    def fail_termination(_run_id: str) -> None:
        """Emulate an unavailable KFP termination endpoint."""
        raise RuntimeError("KFP unavailable")

    worker.kfp = SimpleNamespace(cancel_run=fail_termination)

    with pytest.raises(AsyncTaskCancelled, match="may still be active"):
        worker._check_deploy_cancellation("task-1", "run-owned")


def test_task_cancellation_uses_a_fresh_database_session(db, monkeypatch) -> None:
    """A stale worker identity map cannot hide another session's cancellation."""
    task = AsyncTask(
        id="task-fresh",
        tenant_id="default",
        type="model_deploy",
        status="processing",
        progress=50,
        params={},
    )
    db.add(task)
    db.commit()
    worker = Worker.__new__(Worker)
    worker.db = db
    monkeypatch.setattr("app.worker.SessionLocal", lambda: Session(db.bind))
    assert worker._task_cancelled("task-fresh") is False

    other = Session(db.bind)
    try:
        other.get(AsyncTask, "task-fresh").status = "cancelled"
        other.commit()
    finally:
        other.close()

    assert worker._task_cancelled("task-fresh") is True


@pytest.mark.parametrize(
    ("presence", "live", "expected_state"),
    [
        (False, None, "absent"),
        (
            True,
            {"presence": True, "ready": True, "error": ""},
            "present_ready",
        ),
        (
            True,
            {
                "presence": True,
                "ready": False,
                "error": "ImagePullBackOff",
            },
            "present_not_ready",
        ),
        (None, None, "unknown"),
    ],
)
def test_observe_reports_presence_separately_from_readiness(
    monkeypatch, presence, live, expected_state,
) -> None:
    """Presence is tri-state so API failure is never reported as deletion."""
    reader = _reader()
    monkeypatch.setattr(reader, "isvc_presence", lambda _name, _ns: presence)

    def describe(_name, _ns, force=False):
        """Return the configured live bundle or fail if unexpectedly called."""
        assert presence is True
        return live

    monkeypatch.setattr(reader, "describe", describe)
    result = reader.observe("svc", "ns")

    assert result["state"] == expected_state
    assert result["presence"] is presence


@pytest.mark.parametrize(
    ("observed", "expected_deployed", "expected_ready", "message"),
    [
        (
            {"presence": False, "state": "absent", "ready": False, "error": ""},
            False,
            None,
            "confirmed InferenceService .* is absent",
        ),
        (
            {
                "presence": True,
                "state": "present_ready",
                "ready": True,
                "error": "",
            },
            True,
            True,
            "exists and reports Ready",
        ),
        (
            {
                "presence": True,
                "state": "present_not_ready",
                "ready": False,
                "error": "ImagePullBackOff",
            },
            True,
            False,
            "exists but is not Ready",
        ),
        (
            {"presence": None, "state": "unknown", "ready": False, "error": ""},
            False,
            None,
            "state for .* is unknown",
        ),
    ],
)
def test_cancelled_worker_persists_live_state_without_deleting_records(
    db, monkeypatch, observed, expected_deployed, expected_ready, message,
) -> None:
    """Cancellation records the observed rollout and preserves model artifacts."""
    version = _create_version(db)
    task = AsyncTask(
        id="task-1",
        tenant_id="default",
        type="model_deploy",
        status="cancelled",
        progress=50,
        params={"source_token_encrypted": "secret"},
    )
    db.add(task)
    db.commit()

    def forbidden_delete(*_args, **_kwargs):
        """Fail if cancellation enters any S3 cleanup path."""
        raise AssertionError("cancellation must not delete S3 objects")

    worker = Worker.__new__(Worker)
    worker.db = db
    worker.models = ModelService(
        db, SimpleNamespace(delete_prefix=forbidden_delete, delete_object=forbidden_delete),
    )
    worker.dataset = DatasetService(db, s3=None)  # type: ignore[arg-type]
    monkeypatch.setattr(
        k8s_mod, "serving_reader", SimpleNamespace(observe=lambda *_args: observed),
    )

    worker._deploy_model_cancelled(
        task, _params(), AsyncTaskCancelled("user requested cancellation"),
    )

    db.refresh(version)
    db.refresh(task)
    assert version.status == "deploy_cancelled"
    assert version.metadata_["deploy_status"] == "cancelled"
    assert version.metadata_["deployed"] is expected_deployed
    assert version.metadata_["deploy_live_state"] == observed["state"]
    assert version.metadata_.get("deploy_ready") is expected_ready
    assert "No automatic rollback or deletion was performed" in version.metadata_["deploy_error"]
    assert "model records and S3 artifacts were preserved" in task.error_message
    assert "source_token_encrypted" not in task.params
    assert task.completed_at is not None
    assert db.get(ModelORM, "model-1") is not None
    assert db.get(ModelVersionORM, "mv-1") is not None


def test_superseded_deploy_cannot_overwrite_newer_or_undeploy_state(db) -> None:
    """Task ownership and terminating state fence late worker mutations."""
    version = _create_version(db, task_id="new-task")
    models = ModelService(db, SimpleNamespace())

    assert not models.mark_deploy_cancelled(
        "default", "model-1", "v1", "old-task", "late cancel",
        deployed=False, live_state="absent",
    )
    assert not models.mark_deployed(
        "default", "model-1", "v1", "svc", "runtime", "domain",
        task_id="old-task",
    )
    models.mark_deploy_failed(
        "default", "model-1", "v1", "late failure", task_id="old-task",
    )
    db.refresh(version)
    assert version.status == "deploying"
    assert version.metadata_["deploy_status"] == "deploying"

    version.metadata_ = {
        **version.metadata_,
        "deploy_task_id": "task-1",
        "deploy_status": "terminating",
    }
    version.status = "deployed"
    db.commit()

    assert not models.mark_deploy_cancelled(
        "default", "model-1", "v1", "task-1", "late cancel",
        deployed=True, live_state="present_ready",
    )
    assert not models.mark_deployed(
        "default", "model-1", "v1", "svc", "runtime", "domain",
        task_id="task-1",
    )
    models.mark_deploy_failed(
        "default", "model-1", "v1", "late failure", task_id="task-1",
    )
    db.refresh(version)
    assert version.status == "deployed"
    assert version.metadata_["deploy_status"] == "terminating"


def test_serving_api_returns_cancelled_live_presence(monkeypatch) -> None:
    """The per-version endpoint exposes cancelled rather than not-deployed."""
    metadata = {
        "deploy_task_id": "task-1",
        "deploy_status": "cancelled",
        "deployed": True,
        "deploy_live_state": "present_not_ready",
        "deploy_error": "rollout incomplete",
        "domain": "",
    }
    models = SimpleNamespace(
        get_model=lambda _tenant, _name: {"id": "model-1"},
        get_version=lambda _tenant, _model_id, _version: {
            "status": "deploy_cancelled",
            "metadata": metadata,
        },
    )
    services = SimpleNamespace(model=models)
    monkeypatch.setattr(
        k8s_mod,
        "serving_reader",
        SimpleNamespace(
            available=True,
            observe=lambda _name, _ns: {
                "presence": True,
                "state": "present_not_ready",
                "ready": False,
                "error": "ImagePullBackOff",
            },
        ),
    )

    response = asyncio.run(serving_status(
        "demo", "v1", SimpleNamespace(headers={}), services,
    ))

    assert response["state"] == "cancelled"
    assert response["deployed"] is True
    assert response["ready"] is False
    assert response["live_state"] == "present_not_ready"
    assert response["error"] == "rollout incomplete"


def test_late_worker_result_cannot_restore_a_confirmed_undeploy(db) -> None:
    """Clearing deploy ownership on undeploy also fences the old task id."""
    version = _create_version(db)
    task = AsyncTask(
        id="task-1", tenant_id="default", type="model_deploy",
        status="cancelled", progress=50, params={},
    )
    version.status = "deployed"
    version.metadata_ = {
        **version.metadata_,
        "deploy_status": "terminating",
        "undeploy_task_id": "task-1",
    }
    db.add(task)
    db.commit()
    models = ModelService(db, SimpleNamespace())

    assert models.mark_undeployed(
        "default", "model-1", "v1", task_id="task-1",
    )
    assert not models.mark_deployed(
        "default", "model-1", "v1", "svc", "runtime", "domain",
        task_id="task-1",
    )
    models.mark_deploy_failed(
        "default", "model-1", "v1", "late failure", task_id="task-1",
    )

    db.refresh(version)
    assert version.status == "ready"
    assert "deploy_status" not in version.metadata_
    assert "deploy_task_id" not in version.metadata_

    models.mark_deploying(
        "default", "model-1", "v1", "svc", "runtime", "domain", "task-2",
        llama_cpp_options={"threads": 8},
    )
    assert not models.mark_undeploy_failed(
        "default", "model-1", "v1", "stale undeploy", task_id="task-1",
    )
    db.refresh(version)
    assert version.status == "deploying"
    assert version.metadata_["deploy_task_id"] == "task-2"
    assert version.metadata_["llama_cpp_options"] == {"threads": 8}


def test_late_worker_result_cannot_overwrite_undeploy_failure(db) -> None:
    """An object that remains present keeps the undeploy-failed lifecycle."""
    version = _create_version(db)
    version.status = "deployed"
    version.metadata_ = {
        **version.metadata_,
        "deploy_status": "terminating",
        "undeploy_task_id": "task-1",
    }
    db.commit()
    models = ModelService(db, SimpleNamespace())
    assert models.mark_undeploy_failed(
        "default", "model-1", "v1", "still present", task_id="task-1",
    )

    assert not models.mark_deployed(
        "default", "model-1", "v1", "svc", "runtime", "domain",
        task_id="task-1",
    )
    models.mark_deploy_failed(
        "default", "model-1", "v1", "late failure", task_id="task-1",
    )

    db.refresh(version)
    assert version.status == "deployed"
    assert version.metadata_["deploy_status"] == "undeploy_failed"
    assert version.metadata_["deploy_error"] == "still present"


def test_unclaimed_cancelled_deploy_is_finalized_by_reconciler(db, monkeypatch) -> None:
    """A pending task never reaches the worker exception handler but must finish."""
    version = _create_version(db)
    task = AsyncTask(
        id="task-1", tenant_id="default", type="model_deploy",
        status="cancelled", progress=0, params=_params(), started_at=None,
    )
    db.add(task)
    db.commit()
    worker = Worker.__new__(Worker)
    worker.db = db
    worker.models = ModelService(db, SimpleNamespace())
    worker.dataset = DatasetService(db, s3=None)  # type: ignore[arg-type]
    monkeypatch.setattr(
        k8s_mod, "serving_reader",
        SimpleNamespace(observe=lambda *_args: {
            "presence": False, "state": "absent", "ready": False, "error": "",
        }),
    )

    worker._reconcile_unclaimed_cancelled_deploys()

    db.refresh(version)
    db.refresh(task)
    assert version.status == "deploy_cancelled"
    assert version.metadata_["deploy_live_state"] == "absent"
    assert task.completed_at is not None
    assert "before worker claim" in task.error_message


def test_observe_marks_a_failed_full_read_unknown(monkeypatch) -> None:
    """A successful presence probe followed by a GET error is not absence."""
    reader = _reader()
    monkeypatch.setattr(reader, "isvc_presence", lambda _name, _ns: True)
    monkeypatch.setattr(
        reader, "_read_isvc",
        lambda _name, _ns: (None, "kube API timeout"),
    )
    monkeypatch.setattr(reader, "_predictor_pod", lambda _name, _ns: None)

    result = reader.observe("svc", "ns")

    assert result["presence"] is None
    assert result["state"] == "unknown"
    assert "kube API timeout" in result["error"]


def test_serving_api_does_not_reuse_stale_readiness_when_refresh_unknown(monkeypatch) -> None:
    """Unknown current presence omits ready instead of returning the old true."""
    metadata = {
        "deploy_task_id": "task-1",
        "deploy_status": "failed",
        "deployed": True,
        "deploy_live_state": "present_ready",
        "deploy_ready": True,
        "deploy_error": "pipeline failed",
        "domain": "",
    }
    models = SimpleNamespace(
        get_model=lambda _tenant, _name: {"id": "model-1"},
        get_version=lambda _tenant, _model_id, _version: {
            "status": "deploy_failed", "metadata": metadata,
        },
    )
    monkeypatch.setattr(
        k8s_mod, "serving_reader",
        SimpleNamespace(
            available=True,
            observe=lambda _name, _ns: {
                "presence": None, "state": "unknown", "ready": False,
                "error": "kube API unavailable",
            },
        ),
    )

    response = asyncio.run(serving_status(
        "demo", "v1", SimpleNamespace(headers={}), SimpleNamespace(model=models),
    ))

    assert response["state"] == "failed"
    assert response["live_state"] == "unknown"
    assert "ready" not in response
