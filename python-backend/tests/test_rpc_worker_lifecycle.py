# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Exclusive lease and safe scale-down tests for managed llama.cpp Workers.

The tests use the real ORM transaction boundaries and fake only Kubernetes.
They prove that busy endpoints fail before task creation, predictor uncertainty
never becomes permission to release, and a stale reconciler cannot delete a
new deployment's lease.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from app.api.helpers import get_svc
from app.api.routers.models import (
    DeployRequest,
    deploy_model_version,
    router as models_router,
)
from app.clients.rpc_worker_client import RpcWorkerClient, RpcWorkerClusterError
from app.core.auth import Claims, require_auth
from app.db.base import Base
from app.models.orm import AsyncTask, Model as ModelORM, ModelVersion, RpcWorkerLease
from app.services.rpc_workers import (
    LEASE_ACTIVE,
    LEASE_RELEASE_PENDING,
    LEASE_RESERVED,
    RpcWorkerBusy,
    RpcWorkerLeaseService,
)
from app.worker import AsyncTaskCancelled, Worker

_ENDPOINT = "rpc-a.llm-serving.svc.cluster.local:50052"
_OTHER_ENDPOINT = "rpc-b.llm-serving.svc.cluster.local:50052"
# Default managed Profile: AMD silicon on the Vulkan stack (the cross-vendor
# default). Every entry in the directory must declare a legal vendor/backend
# pair, so no fixture can leave these fields out.
_BINDING = {
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-a",
    "service": "rpc-a",
    "vendor": "amd",
    "backend": "vulkan",
}


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile PostgreSQL JSONB columns as JSON for the isolated lease DB."""
    return "JSON"


@pytest.fixture
def db(tmp_path):
    """Create an isolated file-backed database with all ORM tables."""
    from sqlalchemy import event

    engine = create_engine(f"sqlite:///{tmp_path / 'rpc-leases.db'}")

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_connection, _record):
        """Provide the timestamp function used by ORM server defaults."""
        dbapi_connection.create_function(
            "now", 0, lambda: datetime.now().isoformat(),
        )

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def _reserve(
    db: Session, task_id: str = "task-owner", *, commit: bool = True,
    scale_started: bool = True, endpoint: str = _ENDPOINT,
) -> RpcWorkerLease:
    """Create one lease with stable model and ISVC coordinates."""
    leases = RpcWorkerLeaseService(db).reserve(
        task_id=task_id,
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        endpoints=[endpoint],
        bindings={endpoint: _BINDING},
    )
    leases[0].scale_started = scale_started
    if commit:
        db.commit()
    return leases[0]


def _failed_task(db: Session, task_id: str = "task-owner") -> AsyncTask:
    """Create the terminal deploy task read by lease reconciliation."""
    task = AsyncTask(
        id=task_id,
        tenant_id="default",
        type="model_deploy",
        status="failed",
        progress=10,
        params={},
    )
    db.add(task)
    db.commit()
    return task


def _worker(db: Session) -> Worker:
    """Build only the database-dependent portion of the production Worker."""
    worker = Worker.__new__(Worker)
    worker.db = db
    worker._rollback_db = db.rollback
    worker._check_deploy_cancellation = lambda _task_id, run_id="": None
    return worker


def _patch_presence(monkeypatch, presence) -> list[tuple[str, str]]:
    """Patch tri-state consumer absence and return every probe's coordinates."""
    import app.clients.k8s as k8s_mod

    calls: list[tuple[str, str]] = []

    def _probe(name: str, namespace: str):
        """Return the configured ISVC/Pod presence without cluster access."""
        calls.append((name, namespace))
        return presence

    monkeypatch.setattr(
        k8s_mod,
        "serving_reader",
        SimpleNamespace(predictor_consumer_presence=_probe),
    )
    return calls


def _patch_scale_client(monkeypatch, *, error: Exception | None = None) -> list[str]:
    """Patch the process-wide scale-only client and record stop calls."""
    import app.clients.rpc_worker_client as client_mod

    calls: list[str] = []

    def _stop(lease, **_kwargs) -> None:
        """Record the endpoint or raise the configured scale-down failure."""
        calls.append(lease.endpoint)
        if error is not None:
            raise error

    monkeypatch.setattr(
        client_mod,
        "rpc_worker_client",
        SimpleNamespace(stop_and_wait=_stop),
    )
    return calls


def test_reservation_is_exclusive_and_fenced_after_release(db) -> None:
    """A second owner cannot reserve; a stale delete cannot remove its new row."""
    _reserve(db)
    with pytest.raises(RpcWorkerBusy, match="already in use"):
        RpcWorkerLeaseService(db).reserve(
            task_id="task-other",
            tenant_id="other",
            model_id="model-2",
            model_version="v1",
            isvc_namespace="nereidforge",
            isvc_name="model-2-v1",
            endpoints=[_ENDPOINT],
            bindings={_ENDPOINT: _BINDING},
        )

    service = RpcWorkerLeaseService(db)
    assert service.request_release_for_task("task-owner") == 1
    assert service.delete_released(_ENDPOINT, "task-owner") is True

    new_lease = _reserve(db, "task-new")
    assert service.delete_released(_ENDPOINT, "task-owner") is False
    service.record_release_error(
        _ENDPOINT, "task-owner", "stale reconciler must not update new owner",
    )
    db.refresh(new_lease)
    assert new_lease.owner_task_id == "task-new"
    assert new_lease.state == LEASE_RESERVED
    assert new_lease.last_error == ""


def test_device_group_lease_excludes_alternative_backend_profile(db) -> None:
    """Vulkan and native Profiles for one physical GPU cannot lease together."""
    vulkan_endpoint = "rpc-xpu-vulkan.llm-serving.svc.cluster.local:50052"
    sycl_endpoint = "rpc-xpu-sycl.llm-serving.svc.cluster.local:50052"
    vulkan_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-xpu-vulkan",
        "service": "rpc-xpu-vulkan",
        "vendor": "intel",
        "backend": "vulkan",
        "device_group": "ultra9/arc-b580-0",
    }
    sycl_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-xpu-sycl",
        "service": "rpc-xpu-sycl",
        "vendor": "intel",
        "backend": "sycl",
        "device_group": "ultra9/arc-b580-0",
    }

    RpcWorkerLeaseService(db).reserve(
        task_id="task-vulkan",
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        endpoints=[vulkan_endpoint],
        bindings={vulkan_endpoint: vulkan_binding},
    )
    db.commit()

    with pytest.raises(RpcWorkerBusy, match="device group|already in use"):
        RpcWorkerLeaseService(db).reserve(
            task_id="task-sycl",
            tenant_id="default",
            model_id="model-2",
            model_version="v1",
            isvc_namespace="nereidforge",
            isvc_name="model-2-v1",
            endpoints=[sycl_endpoint],
            bindings={sycl_endpoint: sycl_binding},
        )

    service = RpcWorkerLeaseService(db)
    assert service.choose_free_endpoint(
        [sycl_endpoint], {sycl_endpoint: sycl_binding},
    ) == ""
    assert service.choose_free_endpoint(
        [vulkan_endpoint, sycl_endpoint],
        {vulkan_endpoint: vulkan_binding, sycl_endpoint: sycl_binding},
    ) == ""


def test_failed_task_keeps_worker_while_predictor_or_api_is_uncertain(
    db, monkeypatch,
) -> None:
    """True and None both prevent scale-down; only confirmed absence may stop."""
    lease = _reserve(db)
    _failed_task(db)
    calls = _patch_scale_client(monkeypatch)

    for presence in (True, None):
        _patch_presence(monkeypatch, presence)
        _worker(db).reconcile_rpc_worker_leases(force=True)
        db.expire_all()
        current = db.get(RpcWorkerLease, _ENDPOINT)
        assert current is not None
        assert current.state == LEASE_RELEASE_PENDING

    assert calls == []
    assert lease.endpoint == _ENDPOINT


def test_confirmed_absence_stops_worker_and_deletes_lease(db, monkeypatch) -> None:
    """ISVC 404 plus no predictor Pods permits scale-down and row deletion."""
    _reserve(db)
    _failed_task(db)
    _patch_presence(monkeypatch, False)
    stops = _patch_scale_client(monkeypatch)

    _worker(db).reconcile_rpc_worker_leases(force=True)

    assert stops == [_ENDPOINT]
    assert db.get(RpcWorkerLease, _ENDPOINT) is None


def test_scale_down_failure_retains_lease_and_error(db, monkeypatch) -> None:
    """A failed stop leaves durable pending state for the next reconciliation."""
    _reserve(db)
    _failed_task(db)
    _patch_presence(monkeypatch, False)
    _patch_scale_client(monkeypatch, error=RuntimeError("scale API unavailable"))

    _worker(db).reconcile_rpc_worker_leases(force=True)

    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RELEASE_PENDING
    assert "scale API unavailable" in lease.last_error


def test_creation_run_fence_keeps_lease_until_run_is_terminal(db, monkeypatch) -> None:
    """A nonterminal apply run blocks scale-down; a terminal run permits release."""
    _reserve(db)
    _failed_task(db)
    _patch_presence(monkeypatch, False)
    stops = _patch_scale_client(monkeypatch)
    service = RpcWorkerLeaseService(db)
    assert service.set_creation_run("task-owner", "run-create-1") == 1
    state = {"value": "RUNNING"}
    monkeypatch.setattr(
        "app.clients.cluster_ops.get_run_state",
        lambda _run_id: (state["value"], ""),
    )
    cancelled: list[str] = []
    worker = _worker(db)
    worker.kfp = SimpleNamespace(cancel_run=cancelled.append)

    worker.reconcile_rpc_worker_leases(force=True)
    db.expire_all()
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RELEASE_PENDING
    assert lease.creation_run_id == "run-create-1"
    assert cancelled == ["run-create-1"]
    assert stops == []

    state["value"] = "FAILED"
    worker.reconcile_rpc_worker_leases(force=True)
    assert stops == [_ENDPOINT]
    assert db.get(RpcWorkerLease, _ENDPOINT) is None


def test_creation_run_fence_fails_closed_when_state_is_unreadable(db, monkeypatch) -> None:
    """An unreadable KFP run state must not release the RPC lease."""
    _reserve(db)
    _failed_task(db)
    _patch_presence(monkeypatch, False)
    stops = _patch_scale_client(monkeypatch)
    RpcWorkerLeaseService(db).set_creation_run("task-owner", "run-create-1")
    monkeypatch.setattr(
        "app.clients.cluster_ops.get_run_state", lambda _run_id: ("", ""),
    )

    _worker(db).reconcile_rpc_worker_leases(force=True)

    db.expire_all()
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.creation_run_id == "run-create-1"
    assert stops == []


def test_creation_run_callback_persists_run_and_clears_only_for_owner(db) -> None:
    """The accepted KFP run is recorded durably and cleared owner-conditionally."""
    _reserve(db)
    worker = _worker(db)
    worker._record_rpc_creation_run("task-owner", "run-create-1")
    db.expire_all()
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.creation_run_id == "run-create-1"

    assert RpcWorkerLeaseService(db).clear_creation_run(
        _ENDPOINT, "task-other", "run-create-1",
    ) is False
    db.expire_all()
    assert db.get(RpcWorkerLease, _ENDPOINT).creation_run_id == "run-create-1"
    worker._clear_rpc_creation_run("task-owner")
    db.expire_all()
    assert db.get(RpcWorkerLease, _ENDPOINT).creation_run_id == ""


def test_request_release_for_task_does_not_touch_replacement_lease(db) -> None:
    """ABA deletion/reinsertion cannot make a stale release update a new owner."""
    _reserve(db)
    service = RpcWorkerLeaseService(db)
    assert service.request_release_for_task("task-owner") == 1
    assert service.delete_released(_ENDPOINT, "task-owner") is True
    _reserve(db, "task-new")
    assert service.request_release_for_task("task-owner") == 0
    db.expire_all()
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.owner_task_id == "task-new"
    assert lease.state == LEASE_RESERVED


def test_reconcile_reads_fresh_version_metadata(db, monkeypatch) -> None:
    """A stale identity-map version cannot hide an undeployed lifecycle change."""
    from sqlalchemy.orm import Session

    lease = _reserve(db)
    lease.owner_task_id = "task-completed"
    db.commit()
    task = AsyncTask(
        id="task-completed",
        tenant_id="default",
        type="model_deploy",
        status="completed",
        progress=100,
        params={},
    )
    db.add(task)
    version = _lease_version(
        db, deploy_status="ready", deploy_task_id="task-completed",
        undeploy_task_id="",
    )
    # Load the version into this session's identity map before another action
    # clears deploy fields committed by the worker.
    assert db.get(ModelVersion, version.id) is not None
    other = Session(db.bind)
    try:
        other_version = other.get(ModelVersion, version.id)
        other_version.metadata_ = {"deploy_status": "ready"}
        other_version.metadata_.pop("deploy_task_id", None)
        other.commit()
    finally:
        other.close()
    _patch_presence(monkeypatch, False)
    stops = _patch_scale_client(monkeypatch)

    _worker(db).reconcile_rpc_worker_leases(force=True)

    assert stops == [_ENDPOINT]
    assert db.get(RpcWorkerLease, _ENDPOINT) is None


def test_acquisition_rechecks_predictor_absence_before_scale_up(db, monkeypatch) -> None:
    """The Worker refuses both a live predictor and an inconclusive API read."""
    _reserve(db, scale_started=False)
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    start_calls: list[str] = []
    monkeypatch.setattr(
        "app.clients.rpc_worker_client.rpc_worker_client",
        SimpleNamespace(scale_up=lambda *_a, **_k: start_calls.append("start")),
    )
    worker = _worker(db)
    for presence in (True, None):
        _patch_presence(monkeypatch, presence)
        with pytest.raises(RuntimeError, match="predictor|previous predictor"):
            worker._acquire_rpc_workers("task-owner")
        db.rollback()

    assert start_calls == []
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.scale_started is False


def test_acquisition_persists_scale_ownership_before_readiness_wait(
    db, monkeypatch,
) -> None:
    """A restart during readiness leaves scale_started durable for recovery."""
    _reserve(db, scale_started=False)
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    observed: dict[str, object] = {}

    def _wait(*_args, **_kwargs) -> None:
        """Read the committed flag from inside the readiness phase."""
        db.expire_all()
        current = db.get(RpcWorkerLease, _ENDPOINT)
        observed["scale_started"] = bool(current and current.scale_started)

    monkeypatch.setattr(
        "app.clients.rpc_worker_client.rpc_worker_client",
        SimpleNamespace(
            scale_up=lambda *_a, **_k: None,
            wait_for_ready=_wait,
        ),
    )

    _worker(db)._acquire_rpc_workers("task-owner")

    assert observed["scale_started"] is True
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_ACTIVE


def test_failed_preflight_never_scales_unowned_deployment_down(db, monkeypatch) -> None:
    """A lease without accepted scale-up uses read-only stopped confirmation."""
    _reserve(db, scale_started=False)
    _failed_task(db)
    _patch_presence(monkeypatch, False)
    calls: list[str] = []

    def _forbidden_stop(_lease, **_kwargs) -> None:
        """Fail if reconciliation issues a mutating scale-down for NF's failure."""
        calls.append("stop")
        raise AssertionError("unowned Deployment must not be scaled by NF")

    def _confirm(_lease, **_kwargs) -> None:
        """Record the read-only path and permit lease deletion."""
        calls.append("confirm")

    monkeypatch.setattr(
        "app.clients.rpc_worker_client.rpc_worker_client",
        SimpleNamespace(
            stop_and_wait=_forbidden_stop,
            confirm_stopped_without_scaling=_confirm,
        ),
    )
    _worker(db).reconcile_rpc_worker_leases(force=True)

    assert calls == ["confirm"]
    assert db.get(RpcWorkerLease, _ENDPOINT) is None


def _lease_version(
    db: Session,
    *,
    deploy_status: str = "terminating",
    deploy_task_id: str = "task-owner",
    undeploy_task_id: str = "task-undeploy",
) -> ModelVersion:
    """Create one version row carrying the current lifecycle ownership."""
    model = db.get(ModelORM, "model-1")
    if model is None:
        model = ModelORM(
            id="model-1",
            tenant_id="default",
            name="demo",
            description="",
            framework="gguf",
            task_type="detection",
            created_by="admin",
        )
        db.add(model)
    metadata = {"deploy_status": deploy_status}
    if deploy_task_id:
        metadata["deploy_task_id"] = deploy_task_id
    if undeploy_task_id:
        metadata["undeploy_task_id"] = undeploy_task_id
    version = ModelVersion(
        id="mv-1",
        model_id="model-1",
        tenant_id="default",
        version="v1",
        description="",
        file_path="s3://nereidforge/models/model-1/v1/model.gguf",
        size_bytes=1,
        metadata_=metadata,
        status="deployed",
        artifacts=[],
        created_by="admin",
    )
    db.add(version)
    db.commit()
    return version


def test_consumer_release_requires_current_undeploy_owner(db) -> None:
    """Only the version's current terminating undeploy may release its deploy lease."""
    _reserve(db)
    _lease_version(db)
    service = RpcWorkerLeaseService(db)

    assert service.request_release_for_consumer(
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="other-namespace",
        isvc_name="model-1-v1",
        undeploy_task_id="task-undeploy",
    ) == 0
    assert service.request_release_for_consumer(
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        undeploy_task_id="stale-undeploy",
    ) == 0
    assert service.request_release_for_consumer(
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        undeploy_task_id="task-undeploy",
    ) == 1
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RELEASE_PENDING


def test_stale_undeploy_cannot_release_newer_deployments_lease(db) -> None:
    """A delayed undeploy cannot mark a replacement deployment's active lease."""
    _reserve(db, "task-new-deploy")
    version = _lease_version(
        db,
        deploy_status="terminating",
        deploy_task_id="task-owner",
        undeploy_task_id="task-undeploy",
    )
    service = RpcWorkerLeaseService(db)

    # U1 is still terminating the old version row, but the lease now belongs
    # to a newer deployment task.
    assert service.request_release_for_consumer(
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        undeploy_task_id="task-undeploy",
    ) == 0
    db.refresh(version)
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.owner_task_id == "task-new-deploy"
    assert lease.state == LEASE_RESERVED

    version.metadata_ = {
        "deploy_status": "deploying",
        "deploy_task_id": "task-new-deploy",
    }
    version.status = "deploying"
    db.commit()
    assert service.request_release_for_consumer(
        tenant_id="default",
        model_id="model-1",
        model_version="v1",
        isvc_namespace="nereidforge",
        isvc_name="model-1-v1",
        undeploy_task_id="task-undeploy",
    ) == 0
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RESERVED


def _deploy_service(db: Session, marked: list[str]) -> SimpleNamespace:
    """Build the minimal model/admin services used by deploy admission."""

    class _Models:
        """Expose only the model reads and lifecycle transition used by deploy."""

        @staticmethod
        def get_model(_tenant: str, _name: str) -> dict:
            return {"id": "model-1", "name": "demo", "framework": "gguf"}

        @staticmethod
        def get_version(_tenant: str, _model_id: str, _version: str) -> dict:
            return {
                "status": "ready",
                "metadata": {
                    "artifact_format": "gguf",
                    "bundle_uri": "s3://bucket/models/model-1/v1/",
                    "primary_file": "model.gguf",
                },
            }

        @staticmethod
        def mark_deploying(*_args, **_kwargs) -> None:
            """Record an illegal transition after admission refusal."""
            marked.append("called")
            raise AssertionError("RPC admission failure reached deployment transition")

    admin = SimpleNamespace(get_system_config=lambda: {"model_rpc_workers": [{
        "endpoint": _ENDPOINT,
        **_BINDING,
    }]})
    return SimpleNamespace(model=_Models(), db=db, admin=admin)


def _invoke_deploy(svc: SimpleNamespace):
    """Invoke GGUF deployment admission with one managed endpoint."""
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_servers=[_ENDPOINT],
    )
    return asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))


def _deploy_http_client(svc: SimpleNamespace, claims: Claims):
    """Mount model routes with verified claims and an isolated service container."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(models_router, prefix="/api/v1")
    app.dependency_overrides[require_auth] = lambda: claims
    app.dependency_overrides[get_svc] = lambda: svc
    return TestClient(app)


def test_deploy_and_undeploy_reject_conflicting_tenant_header(db) -> None:
    """Verified claims, not the legacy tenant header, bound both lifecycle routes."""
    claims = Claims(
        subject="acme-user", issuer="nereidforge", tenant_id="acme", roles=["user"],
    )
    client = _deploy_http_client(_deploy_service(db, []), claims)
    headers = {"X-Tenant-Id": "default"}
    payload = {
        "runtime_type": "kserve-llama-cpp-rpc",
        "gpu": "cpu",
        "rpc_servers": [_ENDPOINT],
    }

    deploy = client.post(
        "/api/v1/models/demo/versions/v1/deploy", json=payload, headers=headers,
    )
    undeploy = client.post(
        "/api/v1/models/demo/versions/v1/undeploy", headers=headers,
    )

    assert deploy.status_code == 403
    assert undeploy.status_code == 403


def test_preexisting_predictor_check_uses_authenticated_tenant_namespace(
    db, monkeypatch,
) -> None:
    """A nondefault tenant is checked in its own predictor namespace, not default."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    presence = _patch_presence(monkeypatch, True)
    claims = Claims(
        subject="acme-user", issuer="nereidforge", tenant_id="acme", roles=["user"],
    )
    client = _deploy_http_client(_deploy_service(db, []), claims)
    payload = {
        "runtime_type": "kserve-llama-cpp-rpc",
        "gpu": "cpu",
        "rpc_servers": [_ENDPOINT],
    }

    response = client.post(
        "/api/v1/models/demo/versions/v1/deploy", json=payload,
    )

    assert response.status_code == 409
    assert presence == [("model-model-1-v1", "nereidforge-acme")]
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def _deploy_service_ok(
    db: Session,
    workers: list[dict] | None = None,
) -> SimpleNamespace:
    """Build a deploy service whose lifecycle transition commits the task."""
    svc = _deploy_service(db, [])
    svc.admin = SimpleNamespace(get_system_config=lambda: {
        "model_rpc_workers": workers or [{"endpoint": _ENDPOINT, **_BINDING}],
    })

    def _mark_and_commit(*_args, **_kwargs) -> None:
        """Mirror ModelService.mark_deploying's transactional commit."""
        db.commit()

    svc.model.mark_deploying = _mark_and_commit
    return svc


def test_auto_selection_chooses_free_managed_worker_and_enqueues(
    db, monkeypatch,
) -> None:
    """Automatic RPC selection resolves a free managed Worker before commit."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db)
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_ENDPOINT]
    assert task.params["rpc_selection"] == "auto"
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.owner_task_id == response["task_id"]


def test_auto_selection_narrows_by_node_and_records_declared_backend(
    db, monkeypatch,
) -> None:
    """Auto mode narrows by node only; the stack comes from the Worker itself.

    There is no deploy-time backend selector any more: the lease must carry the
    backend the chosen Profile declares, and the enqueued task must not carry a
    backend of its own.
    """
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    vulkan_endpoint = "rpc-xpu-vulkan.llm-serving.svc.cluster.local:50052"
    sycl_endpoint = "rpc-xpu-sycl.llm-serving.svc.cluster.local:50052"
    profile_fields = {
        "deployment_namespace": "llm-serving",
        "vendor": "intel",
        "device_group": "ultra9/arc-b580-0",
    }
    svc = _deploy_service_ok(db, [
        {
            "endpoint": sycl_endpoint,
            **profile_fields,
            "node": "ultra9",
            "deployment_name": "rpc-xpu-sycl",
            "service": "rpc-xpu-sycl",
            "backend": "sycl",
        },
        {
            "endpoint": vulkan_endpoint,
            **profile_fields,
            "node": "node-i-alt",
            "deployment_name": "rpc-xpu-vulkan",
            "service": "rpc-xpu-vulkan",
            "backend": "vulkan",
        },
    ])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
        rpc_worker_nodes=["node-i-alt"],
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [vulkan_endpoint]
    assert task.params["rpc_selection"] == "auto"
    assert task.params["rpc_worker_nodes"] == ["node-i-alt"]
    # The accelerator stack is directory metadata, never a deploy parameter.
    assert "rpc_backend" not in task.params
    lease = db.get(RpcWorkerLease, vulkan_endpoint)
    assert lease is not None
    assert lease.backend == "vulkan"
    assert lease.vendor == "intel"
    assert lease.device_group == "ultra9/arc-b580-0"


def test_auto_selection_without_any_eligible_worker_is_rejected(
    db, monkeypatch,
) -> None:
    """A node filter matching nothing fails closed instead of widening."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT,
        **_BINDING,
        "node": "amd-9060xt",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
        rpc_worker_nodes=["not-a-node"],
    )

    with pytest.raises(Exception) as excinfo:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))
    assert getattr(excinfo.value, "status_code", None) == 400
    assert "rpc_worker_nodes" in str(getattr(excinfo.value, "detail", excinfo.value))
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_illegal_directory_pairing_is_rejected_at_the_api_boundary(
    db, monkeypatch,
) -> None:
    """The pairing rule is API-enforced, not only UI-enforced.

    A stored directory entry whose vendor cannot drive its declared backend is
    rejected when the deploy route reads it, so a direct API caller or a
    hand-edited configuration row cannot smuggle an impossible Worker into a
    deployment.
    """
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT,
        **_BINDING,
        "node": "amd-9060xt",
        # AMD silicon with Intel's private stack: no legal pairing exists.
        "vendor": "amd",
        "backend": "sycl",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="selected",
        rpc_servers=[_ENDPOINT],
    )

    with pytest.raises(Exception) as excinfo:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))
    detail = str(getattr(excinfo.value, "detail", excinfo.value))
    assert getattr(excinfo.value, "status_code", None) == 400
    assert "cannot use backend" in detail
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_selected_mode_leases_every_worker_with_its_declared_backend(
    db, monkeypatch,
) -> None:
    """Two Workers from different silicon families lease together, each with
    its own stack: the deploy request never declares a backend for them."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    amd_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-amd",
        "service": "rpc-amd",
        "vendor": "amd",
        "backend": "hip",
    }
    intel_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-intel",
        "service": "rpc-intel",
        "vendor": "intel",
        "backend": "sycl",
    }
    svc = _deploy_service_ok(db, [
        {"endpoint": _ENDPOINT, **amd_binding, "node": "amd-9060xt"},
        {"endpoint": _OTHER_ENDPOINT, **intel_binding, "node": "ultra9"},
    ])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="selected",
        rpc_servers=[_ENDPOINT, _OTHER_ENDPOINT],
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_ENDPOINT, _OTHER_ENDPOINT]
    assert "rpc_backend" not in task.params
    for endpoint, (vendor, backend) in {
        _ENDPOINT: ("amd", "hip"),
        _OTHER_ENDPOINT: ("intel", "sycl"),
    }.items():
        lease = db.get(RpcWorkerLease, endpoint)
        assert lease is not None
        assert lease.vendor == vendor
        assert lease.backend == backend


def test_selected_mode_leases_directory_gpu_count_snapshot(db, monkeypatch) -> None:
    """A directory entry's gpu_count is snapshotted into the lease."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    entry = {
        "endpoint": _ENDPOINT,
        **_BINDING,
        "node": "amd-9060xt",
        "gpu_count": 2,
    }
    svc = _deploy_service_ok(db, [entry])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="selected",
        rpc_servers=[_ENDPOINT],
    )
    response = asyncio.run(
        deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ),
    )
    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.gpu_count == 2


def test_selected_mode_leases_multiple_managed_workers_on_distinct_nodes(
    db, monkeypatch,
) -> None:
    """Explicit managed selection reserves every selected Worker atomically."""
    second_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-b",
        "service": "rpc-b",
        "vendor": "amd",
        "backend": "vulkan",
    }
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [
        {"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"},
        {"endpoint": _OTHER_ENDPOINT, **second_binding, "node": "nuc"},
    ])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="selected",
        rpc_servers=[_ENDPOINT, _OTHER_ENDPOINT],
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_ENDPOINT, _OTHER_ENDPOINT]
    assert task.params["rpc_selection"] == "selected"
    for endpoint in (_ENDPOINT, _OTHER_ENDPOINT):
        lease = db.get(RpcWorkerLease, endpoint)
        assert lease is not None
        assert lease.owner_task_id == response["task_id"]


def test_selected_mode_rejects_invalid_managed_selection_before_enqueue(
    db, monkeypatch,
) -> None:
    """Selected mode validates directory membership, node metadata, and hosts."""
    second_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-b",
        "service": "rpc-b",
        "vendor": "amd",
        "backend": "vulkan",
    }
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    cases = (
        (
            [{"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"}],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="selected", rpc_servers=["external.lan:50052"],
            ),
            "unmanaged",
        ),
        (
            [{"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"}],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="selected", rpc_servers=[_ENDPOINT],
                rpc_worker_nodes=["amd-9060xt"],
            ),
            "only when rpc_selection is auto",
        ),
        (
            [{"endpoint": _ENDPOINT, **_BINDING}],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="selected", rpc_servers=[_ENDPOINT],
            ),
            "node metadata",
        ),
        (
            [
                {"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"},
                {"endpoint": _OTHER_ENDPOINT, **second_binding, "node": "amd-9060xt"},
            ],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="selected",
                rpc_servers=[_ENDPOINT, _OTHER_ENDPOINT],
            ),
            "at most one RPC Worker per node",
        ),
    )
    for workers, request, message in cases:
        svc = _deploy_service_ok(db, workers)
        with pytest.raises(Exception) as excinfo:
            asyncio.run(deploy_model_version(
                "demo", "v1", request, SimpleNamespace(headers={}), svc,
                tenant_scope="default",
            ))
        assert message in str(getattr(excinfo.value, "detail", excinfo.value))
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_selected_mode_rejects_disabled_namespace_and_busy_worker(
    db, monkeypatch,
) -> None:
    """Disabled namespaces return 400; leased Workers return 409 before enqueue."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", [],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
        rpc_selection="selected", rpc_servers=[_ENDPOINT],
    )
    with pytest.raises(Exception) as excinfo:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))
    assert "serving.rpc_worker_namespaces" in str(
        getattr(excinfo.value, "detail", excinfo.value)
    )

    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _reserve(db, "task-existing")
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt",
    }])
    with pytest.raises(Exception) as busy:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))
    assert getattr(busy.value, "status_code", None) == 409
    assert "already in use" in str(busy.value.detail)
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_auto_selection_leaves_predictor_scheduler_placed_by_default(
    db, monkeypatch,
) -> None:
    """Auto Worker selection never implicitly pins the predictor to its host."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    checked_nodes: list[str] = []
    monkeypatch.setattr(
        "app.clients.gpu_capacity.validate_cpu_node_placement",
        lambda node: checked_nodes.append(node),
    )
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_ENDPOINT]
    assert task.params["node"] == ""
    assert task.params["nodes"] == []
    assert checked_nodes == []


def test_auto_selection_colocates_predictor_only_when_requested(
    db, monkeypatch,
) -> None:
    """Explicit colocate_predictor uses the selected managed Worker's node."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    checked_nodes: list[str] = []
    monkeypatch.setattr(
        "app.clients.gpu_capacity.validate_cpu_node_placement",
        lambda node: checked_nodes.append(node),
    )
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
        colocate_predictor=True,
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_ENDPOINT]
    assert task.params["node"] == "amd-9060xt"
    assert task.params["colocate_predictor"] is True
    assert checked_nodes == ["amd-9060xt"]


def test_colocate_predictor_requires_worker_node_and_one_host(db, monkeypatch) -> None:
    """Colocation fails before enqueue when Worker node metadata is unusable."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    second_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-b",
        "service": "rpc-b",
        "vendor": "amd",
        "backend": "vulkan",
    }
    for workers, request, message in (
        (
            [{"endpoint": _ENDPOINT, **_BINDING}],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="auto", colocate_predictor=True,
            ),
            "node metadata",
        ),
        (
            [
                {"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"},
                {"endpoint": _OTHER_ENDPOINT, **second_binding, "node": "nuc"},
            ],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_servers=[_ENDPOINT, _OTHER_ENDPOINT],
                colocate_predictor=True,
            ),
            "one node",
        ),
        (
            [{"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"}],
            DeployRequest(
                runtime_type="kserve-llama-cpp-rpc", gpu="cpu",
                rpc_selection="auto", node="nuc", colocate_predictor=True,
            ),
            "cannot be combined",
        ),
    ):
        svc = _deploy_service_ok(db, workers)
        with pytest.raises(Exception) as excinfo:
            asyncio.run(deploy_model_version(
                "demo", "v1", request, SimpleNamespace(headers={}), svc,
                tenant_scope="default",
            ))
        assert message in str(getattr(excinfo.value, "detail", excinfo.value))
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_gguf_candidate_nodes_are_sorted_deduplicated_and_validated(
    db, monkeypatch,
) -> None:
    """nodes restricts placement to a validated candidate set without pinning one."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    checked_nodes: list[str] = []
    monkeypatch.setattr(
        "app.clients.gpu_capacity.validate_cpu_node_placement",
        lambda node: checked_nodes.append(node),
    )
    svc = _deploy_service_ok(db)
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_servers=[_ENDPOINT],
        nodes=["nuc", "amd-9060xt", "nuc"],
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["node"] == ""
    assert task.params["nodes"] == ["amd-9060xt", "nuc"]
    assert checked_nodes == ["amd-9060xt", "nuc"]


def test_auto_selection_respects_rpc_worker_nodes_filter(db, monkeypatch) -> None:
    """rpc_worker_nodes restricts automatic Worker choice to matching hosts."""
    second_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-b",
        "service": "rpc-b",
        "vendor": "amd",
        "backend": "vulkan",
    }
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [
        {"endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt"},
        {"endpoint": _OTHER_ENDPOINT, **second_binding, "node": "nuc"},
    ])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
        rpc_worker_nodes=["nuc"],
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_OTHER_ENDPOINT]
    assert task.params["rpc_worker_nodes"] == ["nuc"]


def test_explicit_gguf_predictor_node_overrides_worker_metadata(db, monkeypatch) -> None:
    """A caller-supplied node wins and still receives CPU-node validation."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    checked_nodes: list[str] = []
    monkeypatch.setattr(
        "app.clients.gpu_capacity.validate_cpu_node_placement",
        lambda node: checked_nodes.append(node),
    )
    svc = _deploy_service_ok(db, [{
        "endpoint": _ENDPOINT, **_BINDING, "node": "amd-9060xt",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_servers=[_ENDPOINT],
        node="nuc",
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["node"] == "nuc"
    assert checked_nodes == ["nuc"]


def test_auto_selection_skips_leased_worker_and_picks_next_free(db, monkeypatch) -> None:
    """Auto selection considers every enabled managed Worker deterministically."""
    second_binding = {
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-b",
        "service": "rpc-b",
        "vendor": "amd",
        "backend": "vulkan",
    }
    _reserve(db, "task-existing")
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [
        {"endpoint": _ENDPOINT, **_BINDING},
        {"endpoint": _OTHER_ENDPOINT, **second_binding},
    ])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
    )

    response = asyncio.run(deploy_model_version(
        "demo", "v1", request, SimpleNamespace(headers={}), svc,
        tenant_scope="default",
    ))

    task = db.get(AsyncTask, response["task_id"])
    assert task is not None
    assert task.params["rpc_servers"] == [_OTHER_ENDPOINT]
    assert db.get(RpcWorkerLease, _OTHER_ENDPOINT).owner_task_id == response["task_id"]


def test_auto_selection_returns_409_when_all_managed_workers_busy(
    db, monkeypatch,
) -> None:
    """An occupied managed directory fails before creating a task."""
    _reserve(db, "task-existing")
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db)
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
    )

    with pytest.raises(Exception) as caught:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))

    assert getattr(caught.value, "status_code", None) == 409
    assert "already in use" in str(caught.value.detail)
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_auto_selection_rejects_no_enabled_managed_worker(db, monkeypatch) -> None:
    """Auto selection cannot use disabled namespaces or unbound external entries."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", [],
    )
    _patch_presence(monkeypatch, False)
    svc = _deploy_service_ok(db, [{
        "endpoint": "external.lan:50052", "label": "external", "node": "node-a",
        "vendor": "amd", "backend": "vulkan",
    }])
    request = DeployRequest(
        runtime_type="kserve-llama-cpp-rpc",
        gpu="cpu",
        rpc_selection="auto",
    )

    with pytest.raises(Exception) as caught:
        asyncio.run(deploy_model_version(
            "demo", "v1", request, SimpleNamespace(headers={}), svc,
            tenant_scope="default",
        ))

    assert getattr(caught.value, "status_code", None) == 400
    assert "enabled NF-managed RPC Worker" in str(caught.value.detail)
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_busy_managed_endpoint_fails_before_task_enqueue(db, monkeypatch) -> None:
    """The deploy route returns 409 and never calls mark_deploying/AsyncTask add."""
    _reserve(db, "task-existing")
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    marked: list[str] = []

    with pytest.raises(Exception) as caught:
        _invoke_deploy(_deploy_service(db, marked))

    assert getattr(caught.value, "status_code", None) == 409
    assert "already in use" in str(caught.value.detail)
    assert marked == []
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_deployment_unique_constraint_race_rolls_back_task_enqueue(
    db, monkeypatch,
) -> None:
    """A concurrent owner of the same Deployment maps its DB race to 409.

    The competing row uses a different endpoint so preflight cannot see the
    endpoint primary-key conflict. The real SQLite unique index on Deployment
    coordinates raises at the same commit boundary used by PostgreSQL.
    """
    _reserve(db, "task-existing", endpoint=_OTHER_ENDPOINT)
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, False)
    marked: list[str] = []
    svc = _deploy_service(db, marked)

    def _mark_and_commit(*_args, **_kwargs) -> None:
        """Mirror ModelService.mark_deploying's transactional commit."""
        marked.append("called")
        db.commit()

    svc.model.mark_deploying = _mark_and_commit

    with pytest.raises(Exception) as caught:
        _invoke_deploy(svc)

    assert getattr(caught.value, "status_code", None) == 409
    assert "reserved by another deployment" in str(caught.value.detail)
    assert marked == ["called"]
    assert db.get(RpcWorkerLease, _ENDPOINT) is None
    assert db.get(RpcWorkerLease, _OTHER_ENDPOINT) is not None
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_unknown_predictor_absence_fails_before_lease_or_task_creation(
    db, monkeypatch,
) -> None:
    """A failed Kubernetes read returns 503 without reserving or enqueueing."""
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    _patch_presence(monkeypatch, None)
    marked: list[str] = []

    with pytest.raises(Exception) as caught:
        _invoke_deploy(_deploy_service(db, marked))

    assert getattr(caught.value, "status_code", None) == 503
    assert db.get(RpcWorkerLease, _ENDPOINT) is None
    assert marked == []
    assert db.scalar(select(AsyncTask).where(AsyncTask.type == "model_deploy")) is None


def test_cancellation_persists_release_intent(db) -> None:
    """The cancellation finalizer requests release after recording live state."""
    _reserve(db, scale_started=False)
    worker = _worker(db)
    worker._observe_deploy_live = lambda _params: {
        "presence": False, "state": "absent", "ready": False, "error": "",
    }
    worker.models = SimpleNamespace(
        mark_deploy_cancelled=lambda *_a, **_k: True,
    )
    worker.dataset = SimpleNamespace(
        finish_cancelled_async_task=lambda *_a, **_k: None,
    )
    task = SimpleNamespace(id="task-owner")

    worker._deploy_model_cancelled(
        task,
        {"tenant": "default", "model_id": "model-1", "version": "v1"},
        AsyncTaskCancelled("stop requested"),
    )

    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RELEASE_PENDING


def test_confirmed_undeploy_requests_consumer_release(db, monkeypatch) -> None:
    """The undeploy verification hook releases only its own terminating lease."""
    _reserve(db)
    _lease_version(db, undeploy_task_id="task-undeploy")
    worker = _worker(db)
    worker.dataset = SimpleNamespace(
        set_async_task_progress=lambda *_a, **_k: None,
        complete_async_task=lambda *_a, **_k: None,
    )
    worker.models = SimpleNamespace(mark_undeployed=lambda *_a, **_k: True)
    worker._task_cancelled = lambda _task_id: False
    monkeypatch.setattr(
        "app.clients.k8s.serving_reader",
        SimpleNamespace(available=True, isvc_presence=lambda *_a: False),
    )

    worker._undeploy_model(
        SimpleNamespace(id="task-undeploy"),
        {
            "tenant": "default",
            "model_id": "model-1",
            "version": "v1",
            "service": "model-1-v1",
            "namespace": "nereidforge",
            "run_id": "run-1",
        },
    )

    lease = db.get(RpcWorkerLease, _ENDPOINT)
    assert lease is not None
    assert lease.state == LEASE_RELEASE_PENDING


def _cluster_client(apps, core=None) -> RpcWorkerClient:
    """Build a scale client around fake Kubernetes API objects."""
    client = RpcWorkerClient()
    client._loaded = True
    client._available = True
    client._apps = apps
    client._core = core
    return client


def _cluster_lease() -> SimpleNamespace:
    """Return the coordinates consumed by the scale-only client."""
    return SimpleNamespace(
        endpoint=_ENDPOINT,
        deployment_namespace="llm-serving",
        deployment_name="rpc-a",
        service_name="rpc-a",
    )


def test_unowned_nonzero_deployment_is_never_scaled_down() -> None:
    """Read-only release refuses a nonzero desired replica count."""
    from kubernetes.client.rest import ApiException

    class _Apps:
        """Expose one externally owned desired replica and forbid writes."""

        @staticmethod
        def read_namespaced_deployment_scale(*_args, **_kwargs):
            """Return a running external Deployment."""
            return SimpleNamespace(spec=SimpleNamespace(replicas=1))

        @staticmethod
        def replace_namespaced_deployment_scale(*_args, **_kwargs):
            """Fail the test if NF attempts takeover."""
            raise AssertionError("unexpected scale mutation")

    client = _cluster_client(_Apps())
    with pytest.raises(RpcWorkerClusterError, match="leaving it untouched"):
        client.confirm_stopped_without_scaling(_cluster_lease(), timeout=0)

    class _Missing:
        """Report a confirmed Deployment 404 during release."""

        @staticmethod
        def read_namespaced_deployment_scale(*_args, **_kwargs):
            """Raise the Kubernetes not-found response."""
            raise ApiException(status=404)

    _cluster_client(_Missing()).stop_and_wait(_cluster_lease())


def test_successful_scale_marks_ownership_after_kubernetes_accepts_it() -> None:
    """The callback runs after the scale write and the Service port is ready."""
    calls: list[str] = []
    deployment_reads = 0

    class _Apps:
        """Serve a stopped Deployment that becomes ready after scale-up."""

        @staticmethod
        def read_namespaced_deployment_scale(*_args, **_kwargs):
            """Return desired replicas zero before the update."""
            return SimpleNamespace(spec=SimpleNamespace(replicas=0))

        @staticmethod
        def read_namespaced_deployment(*_args, **_kwargs):
            """Return zero replicas for preflight and one ready replica after."""
            nonlocal deployment_reads
            deployment_reads += 1
            if deployment_reads == 1:
                return SimpleNamespace(
                    metadata=SimpleNamespace(generation=2),
                    status=SimpleNamespace(
                        replicas=0, ready_replicas=0, observed_generation=2,
                    ),
                )
            return SimpleNamespace(
                metadata=SimpleNamespace(generation=2),
                status=SimpleNamespace(
                    replicas=1, ready_replicas=1, observed_generation=2,
                ),
            )

        @staticmethod
        def replace_namespaced_deployment_scale(_name, _namespace, *, body, **_kwargs):
            """Record the accepted scale request and mutated replica count."""
            calls.append(f"scale:{body.spec.replicas}")

    class _Core:
        """Expose one ready address on the endpoint's RPC port."""

        @staticmethod
        def read_namespaced_endpoints(*_args, **_kwargs):
            """Return a ready Endpoints subset matching port 50052."""
            return SimpleNamespace(subsets=[SimpleNamespace(
                addresses=[SimpleNamespace(ip="10.0.0.8")],
                ports=[SimpleNamespace(port=50052)],
            )])

    client = _cluster_client(_Apps(), _Core())
    client.scale_up(_cluster_lease())
    client.wait_for_ready(_cluster_lease(), timeout=1, interval=0)

    assert calls == ["scale:1"]


def test_scale_up_applies_lease_gpu_count_to_deployment_container_limit() -> None:
    """A lease with gpu_count > 1 patches the stopped Deployment's container limit."""
    calls: list[str] = []
    container: SimpleNamespace = SimpleNamespace(
        resources=SimpleNamespace(limits={"amd.com/gpu": "1"}),
    )

    class _Apps:
        @staticmethod
        def read_namespaced_deployment_scale(*_args, **kwargs):
            """Return zero desired replicas before the scale write."""
            return SimpleNamespace(spec=SimpleNamespace(replicas=0))

        @staticmethod
        def read_namespaced_deployment(*_args, **kwargs):
            """Return one stopped Deployment with a one-device AMD container limit."""
            return SimpleNamespace(
                metadata=SimpleNamespace(namespace="llm-serving", name="rpc-a"),
                status=SimpleNamespace(
                    replicas=0, ready_replicas=0, observed_generation=1,
                ),
                spec=SimpleNamespace(template=SimpleNamespace(
                    spec=SimpleNamespace(containers=[container]),
                )),
            )

        @staticmethod
        def replace_namespaced_deployment(*_args, **kwargs):
            """Record the container limit update."""
            calls.append("deploy-replace")

        @staticmethod
        def replace_namespaced_deployment_scale(_name, _namespace, *, body, **kwargs):
            """Record the accepted scale write."""
            calls.append(f"scale:{body.spec.replicas}")

    lease = SimpleNamespace(
        endpoint=_ENDPOINT,
        deployment_namespace="llm-serving",
        deployment_name="rpc-a",
        service_name="rpc-a",
        vendor="amd",
        backend="unknown",
        device_group="amd-9060xt",
        gpu_count=2,
    )
    client = _cluster_client(_Apps())
    client.scale_up(lease)

    assert calls == ["deploy-replace", "scale:1"]
    assert container.resources.limits["amd.com/gpu"] == "2"


def test_scale_up_aligns_container_limit_down_to_one() -> None:
    """A container limit above the lease's gpu_count is lowered on scale-up."""
    calls: list[str] = []
    container: SimpleNamespace = SimpleNamespace(
        resources=SimpleNamespace(limits={"amd.com/gpu": "2"}),
    )

    class _Apps:
        @staticmethod
        def read_namespaced_deployment_scale(*_args, **kwargs):
            """Return zero desired replicas before the scale write."""
            return SimpleNamespace(spec=SimpleNamespace(replicas=0))

        @staticmethod
        def read_namespaced_deployment(*_args, **kwargs):
            """Return one stopped Deployment with a two-device AMD container limit."""
            return SimpleNamespace(
                metadata=SimpleNamespace(namespace="llm-serving", name="rpc-a"),
                status=SimpleNamespace(
                    replicas=0, ready_replicas=0, observed_generation=1,
                ),
                spec=SimpleNamespace(template=SimpleNamespace(
                    spec=SimpleNamespace(containers=[container]),
                )),
            )

        @staticmethod
        def replace_namespaced_deployment(*_args, **kwargs):
            """Record the container limit update."""
            calls.append("deploy-replace")

        @staticmethod
        def replace_namespaced_deployment_scale(_name, _namespace, *, body, **kwargs):
            """Record the accepted scale write."""
            calls.append(f"scale:{body.spec.replicas}")

    lease = SimpleNamespace(
        endpoint=_ENDPOINT,
        deployment_namespace="llm-serving",
        deployment_name="rpc-a",
        service_name="rpc-a",
        vendor="amd",
        backend="unknown",
        device_group="amd-9060xt",
        gpu_count=1,
    )
    client = _cluster_client(_Apps())
    client.scale_up(lease)

    assert calls == ["deploy-replace", "scale:1"]
    assert container.resources.limits["amd.com/gpu"] == "1"


def test_scale_up_rejects_live_backend_drift() -> None:
    """NF refuses to scale a Deployment whose live backend differs from lease."""
    scale_writes: list[int] = []

    class _DriftedApps:
        """Serve a stopped SYCL Deployment for a lease declaring Vulkan."""

        @staticmethod
        def read_namespaced_deployment_scale(*_args, **_kwargs):
            """Return zero desired replicas before acquisition."""
            return SimpleNamespace(spec=SimpleNamespace(replicas=0))

        @staticmethod
        def read_namespaced_deployment(*_args, **_kwargs):
            """Return SYCL labels/image while the lease expects Vulkan."""
            container = SimpleNamespace(
                image="ghcr.io/nereidai/inference-rpc-sycl:0.0.0-dev",
            )
            return SimpleNamespace(
                metadata=SimpleNamespace(labels={"backend": "sycl"}),
                status=SimpleNamespace(replicas=0),
                spec=SimpleNamespace(template=SimpleNamespace(
                    spec=SimpleNamespace(containers=[container]),
                )),
            )

        @staticmethod
        def replace_namespaced_deployment_scale(_name, _namespace, *, body, **_kwargs):
            """Record any forbidden scale mutation."""
            scale_writes.append(body.spec.replicas)

    lease = SimpleNamespace(
        endpoint=_ENDPOINT,
        deployment_namespace="llm-serving",
        deployment_name="rpc-xpu-vulkan",
        service_name="rpc-xpu-vulkan",
        vendor="intel",
        backend="vulkan",
        device_group="ultra9/arc-b580-0",
    )
    client = _cluster_client(_DriftedApps())

    with pytest.raises(RpcWorkerClusterError, match="backend drift|declares vulkan"):
        client.scale_up(lease)

    assert scale_writes == []
