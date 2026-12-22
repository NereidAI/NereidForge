# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Stable PG model IDs keep slash-containing display names out of URL paths.

The route matrix uses the real tenant-scoped model resolver and stops each
operation at its first service boundary, where the tenant, model ID, and version
are recorded. This verifies HTTP routing and handler argument propagation
without requiring storage, Hub, Kubernetes, or ML Backend infrastructure.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.helpers import get_svc, require_platform_super_admin
from app.api.routers.models import router
from app.core.auth import Claims, require_auth
from app.db.base import Base
from app.models.orm import Model as ModelORM
from app.services.models import ModelService


TENANT = "tenant-a"
OTHER_TENANT = "tenant-b"
MODEL_ID = "m-slash-name"
MODEL_NAME = "owner/Qwen3.5-0.8B-GGUF"
VERSION = "v1"


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile PostgreSQL JSONB columns as JSON for the isolated route database."""
    return "JSON"


@pytest.fixture
def db() -> Session:
    """Provide a fresh ORM database for each route and isolation case."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_connection, _record):
        """Provide the SQL NOW function used by model timestamp defaults."""
        dbapi_connection.create_function("now", 0, lambda: datetime.now().isoformat())

    Base.metadata.create_all(engine)
    session = Session(engine)
    yield session
    session.close()


def _seed_model(
    db: Session,
    *,
    model_id: str = MODEL_ID,
    tenant_id: str = TENANT,
    name: str = MODEL_NAME,
) -> ModelORM:
    """Create one registered model without external registry or storage state."""
    model = ModelORM(
        id=model_id,
        tenant_id=tenant_id,
        name=name,
        description="",
        framework="transformers",
        task_type="text-generation",
        created_by="tester",
    )
    db.add(model)
    db.commit()
    return model


class _Reached(Exception):
    """Stop a route immediately after the service boundary under test."""

    def __init__(self, method: str) -> None:
        """Record the fake service method named by the exception response."""
        super().__init__(method)
        self.method = method


class _SpyModels:
    """Resolve models through the real service and record every later model call."""

    def __init__(self, resolver: ModelService) -> None:
        """Wrap the real resolver without implementing unrelated model operations."""
        self.resolver = resolver
        self.lookups: list[tuple[str, str]] = []
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def get_model(self, tenant_id: str, ref: str) -> dict | None:
        """Record the route's model reference and delegate ID/name resolution."""
        self.lookups.append((tenant_id, ref))
        return self.resolver.get_model(tenant_id, ref)

    def __getattr__(self, name: str):
        """Return a stopper for any downstream operation reached by a route."""

        def stop(*args: Any, **kwargs: Any) -> None:
            """Capture positional identity fields before interrupting the handler."""
            self.calls.append((name, args, kwargs))
            raise _Reached(name)

        return stop


def _client(db: Session) -> tuple[TestClient, _SpyModels]:
    """Mount the real model router with authenticated deletion and no external I/O."""
    hub = SimpleNamespace(
        enabled=lambda: True,
        list_models_detailed=lambda: [],
    )
    resolver = ModelService(db, SimpleNamespace(), hub=hub)
    models = _SpyModels(resolver)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_svc] = lambda: SimpleNamespace(
        model=models,
        admin=SimpleNamespace(get_system_config=lambda: {}),
        s3=SimpleNamespace(),
        db=db,
    )
    app.dependency_overrides[require_platform_super_admin] = lambda: None
    app.dependency_overrides[require_auth] = lambda: Claims(
        subject="tester", issuer="nereidforge", tenant_id=TENANT, roles=["user"],
    )

    @app.exception_handler(_Reached)
    async def _reached_handler(_request, exc: _Reached) -> JSONResponse:
        """Turn the intentional stop into a successful assertion point."""
        return JSONResponse({"reached": exc.method})

    return TestClient(app), models


def _headers() -> dict[str, str]:
    """Return the tenant and user headers consumed directly by model routes."""
    return {"X-Tenant-Id": TENANT, "X-Username": "tester"}


_VERSIONED = f"/models/{MODEL_ID}/versions/{VERSION}"


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "expected_method", "versioned"),
    [
        ("patch", f"/models/{MODEL_ID}", {"json": {"description": "new"}}, "update_model", False),
        ("delete", f"/models/{MODEL_ID}", {}, "delete_model", False),
        ("post", f"/models/{MODEL_ID}/versions", {"data": {"version": VERSION}}, "create_version", True),
        ("get", f"/models/{MODEL_ID}/versions", {}, "list_versions_paged", False),
        ("get", _VERSIONED, {}, "get_version", True),
        ("delete", _VERSIONED, {}, "delete_version", True),
        ("get", f"{_VERSIONED}/files", {}, "list_version_files", True),
        ("get", f"{_VERSIONED}/download", {}, "get_version", True),
        ("get", f"{_VERSIONED}/packages", {}, "get_version", True),
        ("get", f"{_VERSIONED}/package", {}, "get_version", True),
        ("get", f"{_VERSIONED}/try/schema", {}, "inspect_trial", True),
        (
            "post",
            f"{_VERSIONED}/try",
            {"files": {"image": ("pixel.png", b"image", "image/png")}},
            "try_predict",
            True,
        ),
        ("post", f"{_VERSIONED}/deploy", {"json": {}}, "get_version", True),
        ("post", f"{_VERSIONED}/undeploy", {}, "get_version", True),
        ("get", f"{_VERSIONED}/serving", {}, "get_version", True),
    ],
)
def test_model_id_reaches_every_model_scoped_handler_with_tenant_and_version(
    db: Session,
    method: str,
    path: str,
    kwargs: dict[str, Any],
    expected_method: str,
    versioned: bool,
) -> None:
    """Every migrated route resolves the PG ID and forwards the exact version."""
    _seed_model(db)
    client, models = _client(db)

    response = client.request(method, f"/api/v1{path}", headers=_headers(), **kwargs)

    assert response.status_code == 200, response.text
    assert response.json() == {"reached": expected_method}
    expected_lookups = [] if method == "patch" else [(TENANT, MODEL_ID)]
    assert models.lookups == expected_lookups
    assert models.calls
    called_method, args, _kwargs = models.calls[-1]
    assert called_method == expected_method
    expected_prefix = (TENANT, MODEL_ID, VERSION) if versioned else (TENANT, MODEL_ID)
    assert args[: len(expected_prefix)] == expected_prefix


@pytest.mark.parametrize("suffix", ["version-imports/preview", "version-imports"])
def test_import_routes_accept_the_pg_id_for_a_slash_named_model(
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    """Preview and create-import handlers resolve the tenant model before source I/O."""
    _seed_model(db)
    client, models = _client(db)

    def stop_listing(*_args: Any, **_kwargs: Any) -> None:
        """Interrupt source inspection after the route's model lookup."""
        raise _Reached("list_import_snapshot")

    monkeypatch.setattr("app.services.model_import.list_import_snapshot", stop_listing)
    payload = {
        "source": "s3",
        "source_uri": "s3://bucket/model",
        "version": VERSION,
    }
    response = client.post(
        f"/api/v1/models/{MODEL_ID}/{suffix}",
        headers=_headers(),
        json=payload,
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"reached": "list_import_snapshot"}
    assert models.lookups == [(TENANT, MODEL_ID)]


def test_get_model_by_id_returns_the_slash_named_pg_row(db: Session) -> None:
    """GET /models/{id} returns the display name without putting it in the URL."""
    _seed_model(db)
    client, models = _client(db)

    response = client.get(f"/api/v1/models/{MODEL_ID}", headers=_headers())

    assert response.status_code == 200, response.text
    assert response.json()["id"] == MODEL_ID
    assert response.json()["name"] == MODEL_NAME
    assert models.lookups == [(TENANT, MODEL_ID)]


def test_raw_slash_name_does_not_match_the_single_segment_route(db: Session) -> None:
    """A raw slash display name is not a valid substitute for the stable ID."""
    _seed_model(db)
    client, models = _client(db)

    response = client.post(
        f"/api/v1/models/{MODEL_NAME}/version-imports/preview",
        headers=_headers(),
        json={"source": "s3", "source_uri": "s3://bucket/model"},
    )

    assert response.status_code == 404
    assert models.lookups == []


def test_model_lookup_and_update_are_tenant_scoped_and_accept_simple_names(db: Session) -> None:
    """ID lookup cannot cross tenants, and PATCH retains name-based compatibility."""
    _seed_model(db, model_id="m-simple", name="demo")
    resolver = ModelService(db, SimpleNamespace())

    assert resolver.get_model(TENANT, "m-simple")["name"] == "demo"
    assert resolver.get_model(TENANT, "demo")["id"] == "m-simple"
    assert resolver.get_model(OTHER_TENANT, "m-simple") is None
    assert resolver.update_model(OTHER_TENANT, "m-simple", {"description": "denied"}) is None

    updated = resolver.update_model(TENANT, "demo", {"description": "by name"})
    assert updated is not None
    assert updated["id"] == "m-simple"
    assert updated["description"] == "by name"

    updated_by_id = resolver.update_model(TENANT, "m-simple", {"description": "by id"})
    assert updated_by_id is not None
    assert updated_by_id["description"] == "by id"


def test_cross_tenant_id_is_denied_before_hub_fallback(db: Session) -> None:
    """A known foreign ID cannot be reinterpreted as a global Hub model name."""
    _seed_model(db)

    def _unexpected_hub_list() -> list[dict]:
        """Fail if tenant isolation depends on filtering a Hub response later."""
        raise AssertionError("Hub lookup must not run for a known foreign model ID")

    hub = SimpleNamespace(enabled=lambda: True, list_models_detailed=_unexpected_hub_list)
    resolver = ModelService(db, SimpleNamespace(), hub=hub)

    assert resolver.get_model(OTHER_TENANT, MODEL_ID) is None
