# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for BaseModelService (S3 base-model pool).

Uses an in-memory SQLite session (JSONB compiled as JSON) for real ORM
queries plus an in-memory S3 double capturing uploaded objects.
"""

import io
import types
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.helpers import get_svc
from app.api.routers.base_models import router as base_pool_router
from app.api.routers.models import router as models_router
from app.api.routers.system import router as system_router
from app.core.auth import Claims, require_auth
from app.db.base import Base
from app.models.orm import BaseModel as BaseModelORM
from app.models.orm import Model as ModelORM
from app.models.orm import ModelVersion as ModelVersionORM
from app.services.admin import AdminService
from app.services.base_models import (
    BaseModelConflict,
    BaseModelError,
    BaseModelService,
    BasePublicationNotFound,
    infer_stock_arch,
)


# -- stock architecture inference -------------------------------------------

def test_infer_stock_arch_recognises_ultralytics_families():
    """Stock YOLO/RT-DETR file names encode the architecture in the stem."""
    assert infer_stock_arch("yolov8n.pt") == "yolov8n"
    assert infer_stock_arch("yolov8n-seg.pt") == "yolov8n-seg"
    assert infer_stock_arch("yolo11x-cls.pt") == "yolo11x-cls"
    assert infer_stock_arch("yolov5nu.pt") == "yolov5nu"
    assert infer_stock_arch("yolov9e.pth") == "yolov9e"
    assert infer_stock_arch("yolov10b.safetensors") == "yolov10b"
    assert infer_stock_arch("yolo12n-pose.pt") == "yolo12n-pose"
    assert infer_stock_arch("rtdetr-l.pt") == "rtdetr-l"
    assert infer_stock_arch("rtdetr-v2-x.pt") == "rtdetr-v2-x"


def test_infer_stock_arch_strips_s3_path_and_suffix():
    """The basename of a pool URI resolves the same as the bare file name."""
    assert infer_stock_arch(
        "s3://nereidforge/base-models/cv/yolov8n.pt"
    ) == "yolov8n"
    assert infer_stock_arch("/weights/YOLO11N-SEG.PT") == "yolo11n-seg"


def test_infer_stock_arch_rejects_arbitrary_names():
    """User checkpoint names and non-weight files carry no stock arch."""
    assert infer_stock_arch("my-finetuned-2026.pt") == ""
    assert infer_stock_arch("fasterrcnn_resnet50_fpn.pth") == ""
    assert infer_stock_arch("yolov8n.onnx") == ""
    assert infer_stock_arch("yolov8n") == ""
    assert infer_stock_arch("") == ""
    # A valid stem followed by a directory separator is not a file name.
    assert infer_stock_arch("cv/yolov8n.pt/extra") == ""


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile Postgres JSONB as SQLite JSON for the test session."""
    return "JSON"


class _MemS3:
    """In-memory S3 double: stores filer path -> bytes."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_fileobj(self, filer_path, fileobj):
        fileobj.seek(0)
        self.objects[filer_path] = fileobj.read()

    def put_object(self, filer_path, data):
        self.objects[filer_path] = bytes(data)

    def read_object(self, filer_path):
        return self.objects[filer_path]

    def delete_object(self, filer_path):
        self.objects.pop(filer_path, None)

    def object_size(self, uri_or_path):
        path = uri_or_path
        if path.startswith("s3://"):
            path = self.s3_uri_to_filer_path(path)
        return len(self.objects.get(path, b""))

    @staticmethod
    def s3_uri_to_filer_path(uri):
        assert uri.startswith("s3://")
        rest = uri[len("s3://"):]
        bucket, _, key = rest.partition("/")
        return f"/buckets/{bucket}/{key}"

    def walk(self, filer_path):
        return [p for p in self.objects if p.startswith(filer_path.rstrip("/") + "/")]

    def list_files_with_size(self, filer_path):
        base = filer_path.rstrip("/") + "/"
        return [
            (p[len(base):], len(data))
            for p, data in self.objects.items()
            if p.startswith(base) and "/" not in p[len(base):]
        ]

    def list_files_in_dir(self, file_uri):
        """Mirror recursive S3 listing below a DB-derived object's parent prefix."""
        filer_path = self.s3_uri_to_filer_path(file_uri)
        base = filer_path.rsplit("/", 1)[0] + "/"
        return [
            {"uri": self._uri(p), "size": len(data)}
            for p, data in sorted(self.objects.items())
            if p.startswith(base)
        ]

    @staticmethod
    def _uri(filer_path):
        """Convert a test filer path back to an S3 URI."""
        rest = filer_path[len("/buckets/"):]
        bucket, _, key = rest.partition("/")
        return f"s3://{bucket}/{key}"

    def list_entries(self, filer_path):
        base = filer_path.rstrip("/") + "/"
        out = []
        seen = set()
        for p in self.objects:
            if not p.startswith(base):
                continue
            rel = p[len(base):]
            if "/" in rel:
                name = rel.split("/")[0]
                if name not in seen:
                    seen.add(name)
                    out.append(types.SimpleNamespace(name=name, is_dir=True))
            else:
                out.append(types.SimpleNamespace(name=rel, is_dir=False))
        return out


@pytest.fixture
def ctx():
    """Build (service, mem s3) on a fresh in-memory database."""
    from datetime import datetime

    from sqlalchemy import event

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_conn, _record):
        # ORM columns use server_default=text("now()"), which SQLite lacks.
        dbapi_conn.create_function("now", 0, lambda: datetime.now().isoformat())

    Base.metadata.create_all(engine)
    db = Session(engine)
    mem = _MemS3()
    svc = BaseModelService(db, mem, bucket="nereidforge")
    yield svc, mem
    db.close()


def _bytes(n=10):
    """Return a small binary payload."""
    return b"x" * n


# -- cv upload -------------------------------------------------------------

def test_cv_upload_creates_row(ctx):
    svc, mem = ctx
    row = svc.upload_cv("default", "yolov8n.pt", io.BytesIO(_bytes(42)), "alice")
    assert row["kind"] == "cv"
    assert row["name"] == "yolov8n.pt"
    assert row["uri"] == "s3://nereidforge/base-models/cv/yolov8n.pt"
    assert row["size_bytes"] == 42
    assert mem.objects["/buckets/nereidforge/base-models/cv/yolov8n.pt"] == _bytes(42)


def test_upload_is_committed_for_a_fresh_session(ctx):
    # Regression: uploads must commit, not only flush, or rows vanish when
    # the request session closes.
    svc, mem = ctx
    svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"x"), "alice")
    fresh = Session(svc.db.bind)
    try:
        assert fresh.query(BaseModelORM).count() == 1
    finally:
        fresh.close()


def test_cv_upload_rejects_bad_suffix(ctx):
    svc, _ = ctx
    with pytest.raises(BaseModelError):
        svc.upload_cv("default", "model.txt", io.BytesIO(b"x"), "alice")


def test_cv_repeated_upload_upserts_same_row(ctx):
    svc, _ = ctx
    first = svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"a"), "alice")
    second = svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"bb"), "bob")
    assert first["id"] == second["id"]
    assert second["size_bytes"] == 2
    items, total = svc.list_paged("default")
    assert total == 1
    assert items[0]["uploaded_by"] == "bob"


# -- metadata: framework / task / status / source --------------------------

def test_cv_upload_infers_framework_and_task(ctx):
    svc, _ = ctx
    det = svc.upload_cv("default", "yolo11n.pt", io.BytesIO(b"x"), "alice")
    assert det["framework"] == "pytorch"
    assert det["task"] == "detection"
    assert det["status"] == "develop"
    assert det["source"] == "manual"


def test_cv_upload_infers_seg_and_cls_tasks(ctx):
    svc, _ = ctx
    seg = svc.upload_cv("default", "yolo11s-seg.pt", io.BytesIO(b"x"), "alice")
    cls = svc.upload_cv("default", "yolo11n-cls.pt", io.BytesIO(b"x"), "alice")
    assert seg["task"] == "segmentation"
    assert cls["task"] == "classification"


def test_cv_upload_records_explicit_metadata(ctx):
    svc, _ = ctx
    row = svc.upload_cv(
        "default", "custom.onnx", io.BytesIO(b"x"), "alice",
        framework="onnx", task="detection", status="production",
        description="exported detector",
    )
    assert row["framework"] == "onnx"
    assert row["status"] == "production"
    assert row["description"] == "exported detector"
    assert row["source"] == "manual"


def test_llm_upload_defaults_task_llm(ctx):
    svc, _ = ctx
    files = [("config.json", io.BytesIO(b"{}"))]
    row = svc.upload_llm_files(
        "default", "qwen3", files, "alice", task="vlm", status="original",
    )
    assert row["task"] == "vlm"
    assert row["status"] == "original"
    assert row["source"] == "manual"


# -- llm zip upload --------------------------------------------------------

def _zip_bytes(files):
    """Build a zip in memory from name -> bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf


def test_llm_zip_upload_extracts_files(ctx):
    svc, mem = ctx
    zf = _zip_bytes({"config.json": b"{}", "model.safetensors": _bytes(20)})
    row = svc.upload_llm_zip("default", "qwen3", zf, "alice")
    assert row["kind"] == "llm"
    assert row["name"] == "qwen3"
    assert row["uri"] == "s3://nereidforge/base-models/llm/qwen3/"
    assert row["size_bytes"] == 22
    assert "/buckets/nereidforge/base-models/llm/qwen3/config.json" in mem.objects
    assert "/buckets/nereidforge/base-models/llm/qwen3/model.safetensors" in mem.objects


def test_llm_zip_rejects_missing_config(ctx):
    svc, _ = ctx
    zf = _zip_bytes({"model.safetensors": b"xx"})
    with pytest.raises(BaseModelError):
        svc.upload_llm_zip("default", "qwen3", zf, "alice")


def test_llm_zip_rejects_zip_slip(ctx):
    svc, _ = ctx
    zf = _zip_bytes({"../evil.pt": b"x", "config.json": b"{}"})
    with pytest.raises(BaseModelError):
        svc.upload_llm_zip("default", "qwen3", zf, "alice")


def test_llm_bad_zip_rejected(ctx):
    svc, _ = ctx
    with pytest.raises(BaseModelError):
        svc.upload_llm_zip("default", "qwen3", io.BytesIO(b"not a zip"), "alice")


# -- llm multi-file upload -------------------------------------------------

def test_llm_multi_file_upload(ctx):
    svc, mem = ctx
    files = [
        ("config.json", io.BytesIO(b"{}")),
        ("model.safetensors", io.BytesIO(_bytes(5))),
    ]
    row = svc.upload_llm_files("default", "qwen3", files, "alice")
    assert row["name"] == "qwen3"
    assert row["size_bytes"] == 7


def test_llm_multi_file_requires_name(ctx):
    # The router enforces this; the service validates path safety.
    svc, _ = ctx
    with pytest.raises(BaseModelError):
        svc.upload_llm_files("default", "../bad", [("config.json", io.BytesIO(b"{}"))], "alice")


# -- listing ---------------------------------------------------------------

def test_list_filtered_by_kind(ctx):
    svc, _ = ctx
    svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"x"), "alice")
    svc.upload_llm_files("default", "qwen3", [("config.json", io.BytesIO(b"{}"))], "alice")
    cv_items, cv_total = svc.list_paged("default", kind="cv")
    llm_items, llm_total = svc.list_paged("default", kind="llm")
    assert cv_total == 1 and cv_items[0]["kind"] == "cv"
    assert llm_total == 1 and llm_items[0]["kind"] == "llm"
    assert len(svc.list_for_training("default", "cv")) == 1


def test_list_search_by_name(ctx):
    svc, _ = ctx
    svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"x"), "alice")
    svc.upload_cv("default", "yolo11n.pt", io.BytesIO(b"y"), "alice")
    items, total = svc.list_paged("default", search="11n")
    assert total == 1 and items[0]["name"] == "yolo11n.pt"
    # Search combines with the kind filter and is case-insensitive.
    assert svc.list_paged("default", kind="llm", search="YOLO")[1] == 0


# -- delete ----------------------------------------------------------------

def test_delete_removes_row_and_cv_file(ctx):
    svc, mem = ctx
    row = svc.upload_cv("default", "yolov8n.pt", io.BytesIO(b"x"), "alice")
    assert svc.delete("default", row["id"]) is True
    assert "/buckets/nereidforge/base-models/cv/yolov8n.pt" not in mem.objects
    assert svc.get("default", row["id"]) is None
    assert svc.delete("default", row["id"]) is False


def test_delete_llm_removes_prefix(ctx):
    svc, mem = ctx
    zf = _zip_bytes({"config.json": b"{}", "weights/part1": b"abc"})
    row = svc.upload_llm_zip("default", "qwen3", zf, "alice")
    assert svc.delete("default", row["id"]) is True
    assert mem.objects == {}


# -- reconcile metadata ----------------------------------------------------

def test_reconcile_backfills_metadata(ctx):
    svc, mem = ctx
    # Simulate a pre-existing stock checkpoint in S3 with no pool row.
    mem.objects["/buckets/nereidforge/base-models/cv/yolo11x-seg.pt"] = b"abc"
    n = svc.reconcile_with_s3("default")
    assert n == 1
    items, total = svc.list_paged("default", kind="cv")
    assert total == 1
    assert items[0]["source"] == "s3-reconcile"
    assert items[0]["status"] == "original"
    assert items[0]["framework"] == "pytorch"
    assert items[0]["task"] == "segmentation"


# -- Model Registry publication --------------------------------------------


def _registry_model(
    svc: BaseModelService,
    *,
    name: str = "demo",
    tenant: str = "default",
    task: str = "detection",
) -> ModelORM:
    """Create the tenant-scoped parent model for a publication test."""
    model = ModelORM(
        id=f"m-{tenant}-{name}", tenant_id=tenant, name=name, description="",
        framework="pytorch", task_type=task, created_by="alice",
    )
    svc.db.add(model)
    svc.db.commit()
    return model


def _registry_version(
    svc: BaseModelService,
    model: ModelORM,
    *,
    version: str = "v1",
    version_id: str = "",
    status: str = "ready",
    file_path: str = "",
    metadata: dict | None = None,
    tenant: str = "",
) -> ModelVersionORM:
    """Create one registry version with DB-derived artifact metadata."""
    uri = file_path or f"s3://nereidforge/models/{model.name}/{version}/best.pt"
    row = ModelVersionORM(
        id=version_id or f"mv-{model.tenant_id}-{model.name}-{version}",
        model_id=model.id, tenant_id=tenant or model.tenant_id, version=version,
        description="", file_path=uri, size_bytes=11,
        metadata_=metadata or {}, status=status, artifacts=[], created_by="alice",
    )
    svc.db.add(row)
    svc.db.commit()
    return row


def _store(mem: _MemS3, uri: str, data: bytes = b"weights") -> None:
    """Store a source artifact without copying it into the managed pool."""
    mem.put_object(mem.s3_uri_to_filer_path(uri), data)


def _publication_client(
    svc: BaseModelService, image=None, claims: Claims | None = None,
) -> TestClient:
    """Mount publication/pool/system routes with the supplied authenticated user."""
    app = FastAPI()
    app.include_router(
        models_router, prefix="/api/v1", dependencies=[Depends(require_auth)],
    )
    app.include_router(
        base_pool_router, prefix="/api/v1", dependencies=[Depends(require_auth)],
    )
    app.include_router(system_router, prefix="/api/v1")
    claims = claims or Claims(
        subject="ordinary-user", issuer="nereidforge", tenant_id="default",
        roles=["user"],
    )
    services = types.SimpleNamespace(
        admin=AdminService(svc.db), base_model=svc,
        image=image or types.SimpleNamespace(list_base_models=lambda: []),
        model=types.SimpleNamespace(list_trainable_versions=lambda tenant, task: []),
    )
    app.dependency_overrides[require_auth] = lambda: claims
    app.dependency_overrides[get_svc] = lambda: services
    return TestClient(app)


def test_publish_is_idempotent_and_unpublish_never_touches_source_bytes(ctx):
    """Repeated PUT updates one row; unpublish removes only its database reference."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model, metadata={"label": "validated candidate"})
    source_key = mem.s3_uri_to_filer_path(version.file_path)
    _store(mem, version.file_path)
    objects_before = dict(mem.objects)

    first = svc.publish_version(
        "default", version.id, "alice", status="develop", description="first",
    )
    second = svc.publish_version(
        "default", version.id, "bob", status="production", description="updated",
    )

    assert first["id"] == second["id"]
    assert first["name"] == "demo@v1"
    assert first["kind"] == "cv"
    assert first["framework"] == "pytorch"
    assert first["task"] == "detection"
    assert first["source"] == "model-version"
    assert first["source_model_id"] == model.id
    assert first["source_version_id"] == version.id
    assert first["source_label"] == "validated candidate"
    assert second["source_model_name"] == "demo"
    assert second["source_version"] == "v1"
    assert second["status"] == "production"
    assert second["description"] == "updated"
    assert second["uri"] == version.file_path
    assert svc.db.scalar(select(func.count()).select_from(BaseModelORM)) == 1
    assert mem.objects == objects_before

    assert svc.unpublish_version("default", version.id) is True
    assert svc.unpublish_version("default", version.id) is False
    assert svc.get("default", first["id"]) is None
    assert source_key in mem.objects
    assert svc.db.get(ModelVersionORM, version.id) is not None


def test_pool_delete_skips_s3_for_a_publication_reference(ctx):
    """The management-row delete path also preserves registry-owned artifacts."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    row = svc.publish_version("default", version.id, "alice")

    assert svc.delete("default", row["id"]) is True
    assert mem.s3_uri_to_filer_path(version.file_path) in mem.objects
    assert svc.db.get(ModelVersionORM, version.id) is not None


def test_publication_name_conflict_does_not_overwrite_manual_row(ctx):
    """A deterministic name owned by a manual entry returns an actionable 409."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    manual = BaseModelORM(
        id="bm-manual", tenant_id="default", kind="cv", name="demo@v1",
        uri="s3://nereidforge/base-models/cv/manual.pt", size_bytes=1,
        framework="pytorch", task="detection", status="original",
        description="keep me", source="manual",
    )
    svc.db.add(manual)
    svc.db.commit()

    with pytest.raises(BaseModelConflict, match="already owns the name"):
        svc.publish_version("default", version.id, "alice")

    rows = svc.db.scalars(select(BaseModelORM)).all()
    assert len(rows) == 1
    assert rows[0].id == "bm-manual"
    assert rows[0].description == "keep me"
    assert rows[0].source_version_id is None


def test_publication_name_conflict_with_another_version_is_not_overwritten(ctx):
    """A deterministic name cannot transfer ownership away from another version."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    other = BaseModelORM(
        id="bm-other-version", tenant_id="default", kind="cv", name="demo@v1",
        uri="s3://nereidforge/models/demo/other/best.pt", size_bytes=1,
        framework="pytorch", task="detection", status="develop",
        source="model-version", source_model_id=model.id,
        source_version_id="mv-other",
    )
    svc.db.add(other)
    svc.db.commit()

    with pytest.raises(BaseModelConflict, match="different base-model pool entry"):
        svc.publish_version("default", version.id, "alice")

    rows = svc.db.scalars(select(BaseModelORM)).all()
    assert len(rows) == 1
    assert rows[0].id == "bm-other-version"
    assert rows[0].source_version_id == "mv-other"


@pytest.mark.parametrize("status", ["draft", "deploying", "deploy_failed", "archived"])
def test_only_ready_or_deployed_versions_can_be_published(ctx, status):
    """Non-ready lifecycle states are rejected before any pool row is created."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model, status=status)
    _store(mem, version.file_path)

    with pytest.raises(BaseModelError, match="only ready or deployed"):
        svc.publish_version("default", version.id, "alice")
    assert svc.db.scalars(select(BaseModelORM)).all() == []


@pytest.mark.parametrize(
    "task,file_path,metadata,message",
    [
        ("sam", "s3://b/models/sam/best.pt", {}, "cannot be published"),
        ("detection", "s3://b/models/det/model.onnx", {}, "PyTorch .pt or .pth"),
        ("detection", "nfs://root/models/det/best.pt", {}, "PyTorch .pt or .pth"),
        ("classification", "s3://b/models/cls/best.pt", {}, "architecture metadata"),
    ],
)
def test_unsupported_cv_publication_is_actionable(
    ctx, task, file_path, metadata, message,
):
    """Unsupported tasks/formats/NFS and architecture-less classification fail 400."""
    svc, _mem = ctx
    model = _registry_model(svc, task=task)
    version = _registry_version(
        svc, model, file_path=file_path, metadata=metadata,
    )

    with pytest.raises(BaseModelError, match=message):
        svc.publish_version("default", version.id, "alice")


def test_classification_with_arch_and_sibling_checkpoint_can_publish(ctx):
    """Classification accepts a recorded arch and finds weights beside ONNX output."""
    svc, mem = ctx
    model = _registry_model(svc, task="classification")
    onnx = "s3://nereidforge/models/demo/v1/model.onnx"
    version = _registry_version(
        svc, model, file_path=onnx, metadata={"arch": "yolo11n-cls"},
    )
    weights = "s3://nereidforge/models/demo/v1/best.pt"
    _store(mem, weights)

    row = svc.publish_version("default", version.id, "alice")

    assert row["uri"] == weights
    assert row["task"] == "classification"


def test_llm_publication_uses_hf_bundle_and_requires_config(ctx):
    """Text-generation maps to llm, and bundle_uri must resolve to root config.json."""
    svc, mem = ctx
    model = _registry_model(svc, name="qwen", task="text-generation")
    bundle = "s3://nereidforge/models/qwen/v1/"
    version = _registry_version(
        svc, model, file_path=f"{bundle}model.safetensors",
        metadata={"bundle_uri": bundle},
    )

    with pytest.raises(BaseModelError, match="config.json"):
        svc.publish_version("default", version.id, "alice")

    _store(mem, f"{bundle}config.json", b"{}")
    row = svc.publish_version("default", version.id, "alice")
    assert row["kind"] == "llm"
    assert row["task"] == "llm"
    assert row["uri"] == bundle
    assert row["name"] == "qwen@v1"


def test_vlm_file_path_parent_and_nfs_rejection(ctx):
    """VLM uses the file_path parent when no bundle_uri exists; NFS is rejected."""
    svc, mem = ctx
    model = _registry_model(svc, name="vision", task="image-text-to-text")
    version = _registry_version(
        svc, model, file_path="s3://nereidforge/models/vision/v1/config.json",
    )
    _store(mem, version.file_path, b"{}")
    row = svc.publish_version("default", version.id, "alice")
    assert row["task"] == "vlm"
    assert row["uri"] == "s3://nereidforge/models/vision/v1/"

    nfs_model = _registry_model(svc, name="nfs", task="llm")
    nfs_version = _registry_version(
        svc, nfs_model, file_path="nfs://approved/models/nfs",
        metadata={"bundle_uri": "nfs://approved/models/nfs"},
    )
    with pytest.raises(BaseModelError, match="non-S3 bundles are unsupported"):
        svc.publish_version("default", nfs_version.id, "alice")


def test_cross_tenant_source_and_pool_row_are_denied(ctx):
    """Foreign stable IDs return 404, and unpublish cannot remove another tenant's row."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    published = svc.publish_version("default", version.id, "alice")

    with pytest.raises(BasePublicationNotFound):
        svc.publish_version("acme", version.id, "bob")
    with pytest.raises(BasePublicationNotFound):
        svc.unpublish_version("acme", version.id)
    assert svc.get("acme", published["id"]) is None
    assert svc.delete("acme", published["id"]) is False
    assert svc.get("default", published["id"]) is not None

    acme_model = _registry_model(svc, name="acme-model", tenant="acme")
    acme_version = _registry_version(svc, acme_model)

    # A mismatched parent must fail even if the orphan version row itself has
    # the caller's tenant id; otherwise publication could inherit foreign data.
    orphan_version = _registry_version(
        svc, acme_model, version="orphan", tenant="default",
    )
    with pytest.raises(BasePublicationNotFound, match="parent model"):
        svc.publish_version("default", orphan_version.id, "bob")
    with pytest.raises(BasePublicationNotFound, match="parent model"):
        svc.unpublish_version("default", orphan_version.id)

    foreign_row = BaseModelORM(
        id="bm-default-foreign-lineage", tenant_id="default", kind="cv",
        name="orphan-reference", uri="s3://b/source.pt", size_bytes=1,
        source="model-version", source_model_id=acme_model.id,
        source_version_id=acme_version.id,
    )
    svc.db.add(foreign_row)
    svc.db.commit()

    assert svc.unpublish_version("acme", acme_version.id) is False
    assert svc.db.get(BaseModelORM, foreign_row.id) is not None


def test_publication_routes_bind_tenant_to_authenticated_claims(ctx):
    """Ordinary users publish in their claim tenant; header swaps cannot cross it."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    foreign_model = _registry_model(svc, name="foreign", tenant="acme")
    foreign_version = _registry_version(svc, foreign_model)
    client = _publication_client(svc)

    response = client.put(
        f"/api/v1/model-versions/{version.id}/base-publication",
        json={"status": "production", "description": "validated"},
    )
    assert response.status_code == 200, response.text
    pool_id = response.json()["id"]
    assert response.json()["source_model_name"] == "demo"

    mismatch_put = client.put(
        f"/api/v1/model-versions/{version.id}/base-publication",
        headers={"X-Tenant-Id": "acme"}, json={},
    )
    mismatch_delete = client.delete(
        f"/api/v1/model-versions/{version.id}/base-publication",
        headers={"X-Tenant-Id": "acme"},
    )
    assert mismatch_put.status_code == 403
    assert mismatch_delete.status_code == 403
    assert client.get(
        "/api/v1/base-model-pool", headers={"X-Tenant-Id": "acme"},
    ).status_code == 403
    assert client.get(
        "/api/v1/base-models", headers={"X-Tenant-Id": "acme"},
    ).status_code == 403
    assert client.get(
        "/api/v1/models/trainable-versions", headers={"X-Tenant-Id": "acme"},
    ).status_code == 403
    assert client.get("/api/v1/models/trainable-versions").status_code == 200

    # A Hub-only label has no local stable-version lookup path. The service
    # container deliberately has no Hub fallback for this operation.
    hub_only = client.put(
        "/api/v1/model-versions/hub-demo-v1/base-publication", json={},
    )
    assert hub_only.status_code == 404
    assert client.delete(
        "/api/v1/model-versions/hub-demo-v1/base-publication",
    ).status_code == 404

    # A foreign stable ID remains indistinguishable from a missing ID when it
    # is requested without trying to override the authenticated tenant.
    foreign_put = client.put(
        f"/api/v1/model-versions/{foreign_version.id}/base-publication", json={},
    )
    foreign_delete = client.delete(
        f"/api/v1/model-versions/{foreign_version.id}/base-publication",
    )
    assert foreign_put.status_code == 404
    assert foreign_delete.status_code == 404
    assert svc.get("default", pool_id) is not None

    acme_claims = Claims(
        subject="acme-user", issuer="nereidforge", tenant_id="acme", roles=["user"],
    )
    acme_client = _publication_client(svc, claims=acme_claims)
    assert acme_client.put(
        f"/api/v1/model-versions/{version.id}/base-publication", json={},
    ).status_code == 404
    assert acme_client.delete(
        f"/api/v1/model-versions/{version.id}/base-publication",
    ).status_code == 404

    assert client.delete(
        f"/api/v1/model-versions/{version.id}/base-publication",
    ).status_code == 200
    repeated = client.delete(
        f"/api/v1/model-versions/{version.id}/base-publication",
    )
    assert repeated.status_code == 200
    assert repeated.json() == {"deleted": True}
    assert mem.s3_uri_to_filer_path(version.file_path) in mem.objects


def test_publication_http_preserves_int64_size_as_a_decimal_string(ctx):
    """The response model must not convert large string sizes back to JSON numbers."""
    svc, mem = ctx
    model = _registry_model(svc)
    version = _registry_version(svc, model)
    _store(mem, version.file_path)
    version.size_bytes = 2**53
    svc.db.commit()
    client = _publication_client(svc)

    response = client.put(
        f"/api/v1/model-versions/{version.id}/base-publication", json={},
    )

    assert response.status_code == 200, response.text
    assert response.json()["size_bytes"] == str(2**53)


def test_manual_pool_writes_still_require_platform_admin(ctx):
    """The product decision does not broaden manual upload/delete privileges."""
    svc, _mem = ctx
    client = _publication_client(svc)

    upload = client.post(
        "/api/v1/base-model-pool",
        data={"kind": "cv", "status": "develop"},
        files={"files": ("demo.pt", b"x", "application/octet-stream")},
    )
    delete = client.delete("/api/v1/base-model-pool/bm-any")

    assert upload.status_code == 403
    assert delete.status_code == 403


def test_legacy_llm_options_merge_and_deduplicate_pool_rows(ctx):
    """Legacy S3 discovery remains, with duplicate URI/name entries collapsed."""
    svc, mem = ctx
    model = _registry_model(svc, name="qwen", task="llm")
    bundle = "s3://nereidforge/models/qwen/v1/"
    version = _registry_version(
        svc, model, file_path=f"{bundle}config.json", metadata={"bundle_uri": bundle},
    )
    _store(mem, f"{bundle}config.json", b"{}")
    svc.publish_version("default", version.id, "alice")
    image = types.SimpleNamespace(list_base_models=lambda: [
        {
            "name": "legacy-qwen",
            "uri": "s3://nereidforge/base-models/qwen3/",
            "config_ok": True,
        },
        {
            "name": "duplicate-uri",
            "uri": "s3://nereidforge/base-models/qwen3",
            "config_ok": True,
        },
        {
            "name": "legacy-qwen",
            "uri": "s3://nereidforge/base-models/other-name/",
            "config_ok": True,
        },
    ])
    client = _publication_client(svc, image=image)

    response = client.get("/api/v1/base-models")
    assert response.status_code == 200, response.text
    payload = response.json()
    names = [item["name"] for item in payload["items"]]

    assert names == ["legacy-qwen", "qwen@v1"]
    assert payload["total"] == 2
    assert payload["items"][1]["uri"] == bundle
    assert payload["items"][1]["source_version_id"] == version.id


def test_publication_and_pool_routes_match_handwritten_openapi():
    """Generated and maintained API contracts expose the new stable-ID operations."""
    app = FastAPI()
    app.include_router(models_router, prefix="/api/v1")
    app.include_router(base_pool_router, prefix="/api/v1")
    generated = app.openapi()
    handwritten = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "docs/api/openapi.yaml").read_text()
    )

    publication_path = "/model-versions/{version_id}/base-publication"
    for method in ("put", "delete"):
        generated_operation = generated["paths"][f"/api/v1{publication_path}"][method]
        manual_operation = handwritten["paths"][publication_path][method]
        for operation in (generated_operation, manual_operation):
            assert operation["operationId"]
            for status in ("200", "400", "404", "409"):
                assert status in operation["responses"]

    for path in (
        "/base-model-pool", "/base-model-pool/{row_id}", "/base-models",
        "/models/trainable-versions",
    ):
        assert path in handwritten["paths"]
    assert "get" in handwritten["paths"]["/base-model-pool"]
    assert "post" in handwritten["paths"]["/base-model-pool"]
    assert "delete" in handwritten["paths"]["/base-model-pool/{row_id}"]

    trainable_generated = generated["paths"]["/api/v1/models/trainable-versions"]["get"]
    trainable_manual = handwritten["paths"]["/models/trainable-versions"]["get"]
    assert trainable_generated["operationId"] == "listTrainableModelVersions"
    assert trainable_manual["operationId"] == trainable_generated["operationId"]
