# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Direct NFS model registration, deployment, and read-only file access.

The tests use temporary local directories to reproduce the API/Worker mount
contract. Only S3 and Kubernetes side effects are doubled, proving that NFS
registration neither uploads nor downloads model bytes.
"""

from __future__ import annotations

import types
import urllib.parse

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.helpers import get_svc, require_platform_admin
from app.api.routers.models import router
from app.api.routers.system import router as system_router
from app.clients.k8s import InferenceServiceSpec, K8sService
from app.core.auth import Claims, require_auth
from app.core.config import ModelNfsRootConfig, StorageConfig, config
from app.services.model_import import (
    ModelImportError,
    NfsMount,
    configured_nfs_roots,
    list_import_snapshot,
    verify_nfs_root_mount,
)
from app.services.models import ModelService
from app.worker import Worker


def _nfs_uri(relative: str, root_id: str = "models") -> str:
    """Build a canonical test URI while encoding spaces and Unicode safely."""
    return f"nfs://{root_id}/{urllib.parse.quote(relative, safe='/')}"


@pytest.fixture
def nfs_library(tmp_path, monkeypatch):
    """Expose one temporary approved root at the configured local mount path."""
    export = tmp_path / "export"
    mount = tmp_path / "mount"
    export.mkdir()
    mount.mkdir()
    root = ModelNfsRootConfig(
        id="models",
        label="Shared models",
        server="nfs.test",
        export="/srv/nfs/models",
        mount_path=str(mount),
        tenants=["default"],
    )
    monkeypatch.setattr(config.storage, "model_nfs_roots", [root])
    return types.SimpleNamespace(export=export, mount=mount, root=root)


def _write_hf_bundle(directory) -> None:
    """Write the minimum valid HuggingFace root and nested weight layout."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    weights = directory / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"weights")


def _plain_env(container: dict) -> dict[str, str]:
    """Return literal container environment values excluding Secret references."""
    return {
        item["name"]: item["value"]
        for item in container.get("env", [])
        if "value" in item
    }


def test_nfs_root_configuration_rejects_ambiguous_or_unsafe_values() -> None:
    """Invalid aliases, traversal paths, and duplicates fail during config load."""
    root = {
        "id": "models",
        "server": "nfs.test",
        "export": "/srv/nfs/models",
        "mount_path": "/mnt/nfs/models",
    }
    assert StorageConfig(model_nfs_roots=[root]).model_nfs_roots[0].id == "models"
    with pytest.raises(ValidationError):
        ModelNfsRootConfig(**{**root, "id": "Models"})
    with pytest.raises(ValidationError):
        ModelNfsRootConfig(**{**root, "export": "/srv/../etc"})
    with pytest.raises(ValidationError):
        ModelNfsRootConfig(**{**root, "mount_path": "/"})
    with pytest.raises(ValidationError, match="duplicate NFS model root"):
        StorageConfig(model_nfs_roots=[root, root])
    with pytest.raises(ValidationError, match="invalid PVC name"):
        StorageConfig(nfs_pvc_claims={"models": "Bad_Name"})
    with pytest.raises(ValidationError, match="invalid NFS root id"):
        StorageConfig(nfs_pvc_claims={"BadRoot": "models-pvc"})


def test_saved_nfs_roots_override_yaml_only_when_key_is_present(nfs_library) -> None:
    """An explicit empty runtime list disables YAML roots; an absent key inherits them."""
    raw = nfs_library.root.model_dump(mode="json")

    assert configured_nfs_roots({}) == [nfs_library.root]
    assert configured_nfs_roots({"model_nfs_roots": []}) == []

    restricted = configured_nfs_roots({"model_nfs_roots": [{
        **raw, "tenants": ["other"],
    }]})
    with pytest.raises(ModelImportError, match="not available"):
        list_import_snapshot(
            source="nfs",
            source_uri=_nfs_uri("demo"),
            tenant="default",
            nfs_roots=restricted,
        )

    with pytest.raises(ModelImportError, match="must be a list"):
        configured_nfs_roots({"model_nfs_roots": "models"})
    with pytest.raises(ModelImportError, match="invalid NFS root system configuration"):
        configured_nfs_roots({"model_nfs_roots": [{"id": "broken"}]})


def test_platform_settings_recheck_active_user_and_limit_super_admin() -> None:
    """Federated default-tenant admins may edit settings, but only local admin is super."""
    from app.services.admin import AdminService

    user = types.SimpleNamespace(
        is_active=True,
        tenant_id="default",
        roles=["admin"],
        username="federated-admin",
        external_id="idp-user",
        external_issuer="keycloak",
    )

    class DB:
        """Resolve the current user row without a database connection."""

        def get(self, _model, key):
            """Return the active administrator only for its stable user id."""
            return user if key == "user-1" else None

    service = AdminService(DB())
    assert service.is_platform_admin("user-1", "default", ["admin"]) is True
    assert service.is_platform_super_admin("user-1", "default", ["admin"]) is False
    assert service.is_platform_admin("user-1", "tenant-a", ["admin"]) is False
    assert service.is_platform_admin("user-1", "default", ["viewer"]) is False
    assert service.is_platform_admin("missing", "default", ["admin"]) is False

    user.roles = ["viewer"]
    assert service.is_platform_admin("user-1", "default", ["admin"]) is False
    user.roles = ["admin"]
    user.is_active = False
    assert service.is_platform_admin("user-1", "default", ["admin"]) is False

    user.is_active = True
    user.username = "admin"
    user.external_id = None
    user.external_issuer = None
    assert service.is_platform_super_admin("user-1", "default", ["admin"]) is True


def test_unrelated_system_settings_save_does_not_pin_yaml_nfs_roots(nfs_library) -> None:
    """The admin form's YAML fallback is read-only and must not be persisted accidentally."""
    from app.services.admin import AdminService

    class Row:
        """Hold the platform JSON without requiring a database session."""

        value = {"name": "Platform"}

    row = Row()

    class DB:
        """Return the single platform row and record commits."""

        def get(self, _model, key):
            """Return the row only for the platform config key."""
            return row if key == "platform" else None

        def commit(self):
            """Simulate a successful unit-of-work commit."""

    service = AdminService(DB())
    service.update_system_config({"name": "Renamed"})
    assert "model_nfs_roots" not in row.value
    assert service.get_system_config()["model_nfs_roots"] == [
        nfs_library.root.model_dump(mode="json"),
    ]

    raw = nfs_library.root.model_dump(mode="json")
    with pytest.raises(ValueError, match="duplicate NFS model root"):
        service.update_system_config({"model_nfs_roots": [raw, raw]})
    saved = service.update_system_config({"model_nfs_roots": [raw]})
    assert saved["model_nfs_roots"] == [raw]


def test_worker_nfs_root_loader_uses_and_closes_a_fresh_session(nfs_library, monkeypatch) -> None:
    """The task Worker cannot keep serving a stale identity-mapped settings row."""
    from app import worker as worker_module

    class Row:
        """Expose one persisted runtime NFS root list."""

        value = {"model_nfs_roots": [nfs_library.root.model_dump(mode="json")]}

    class Session:
        """Track closure and return the current config row without an identity map."""

        def __init__(self) -> None:
            self.closed = False

        def get(self, _model, key):
            """Return the platform row for the settings read."""
            return Row() if key == "platform" else None

        def close(self):
            """Record that the short read session was released."""
            self.closed = True

    sessions: list[Session] = []

    def session_factory():
        """Create and retain one fake session for assertions."""
        session = Session()
        sessions.append(session)
        return session

    def stale_admin_read():
        """Fail if the loader reuses the Worker's long-lived admin service."""
        raise AssertionError("stale Worker admin session must not be used")

    monkeypatch.setattr(worker_module, "SessionLocal", session_factory)
    worker = types.SimpleNamespace(
        admin=types.SimpleNamespace(get_system_config=stale_admin_read),
    )
    roots = Worker._nfs_roots(worker)

    assert [root.id for root in roots] == ["models"]
    assert len(sessions) == 1
    assert sessions[0].closed is True


def test_nfs_connection_distinguishes_a_missing_local_mount_path(nfs_library) -> None:
    """Administrators should learn that a directory was never created or mounted."""
    missing = nfs_library.mount / "does-not-exist"
    root = nfs_library.root.model_copy(update={"mount_path": str(missing)})

    with pytest.raises(ModelImportError, match="mount path does not exist"):
        verify_nfs_root_mount(root)


def test_nfs_connection_verifies_exact_readonly_api_mount(nfs_library, monkeypatch) -> None:
    """A plain directory, wrong export, or read-write mount cannot pass as NFS."""
    from app.services import model_import

    root = nfs_library.root
    current = [NfsMount(
        target=str(nfs_library.mount),
        source=f"{root.server}:{root.export}",
        mount_root="/",
        read_only=True,
    )]
    monkeypatch.setattr(model_import, "_read_nfs_mounts", lambda: current)
    verify_nfs_root_mount(root)

    current[:] = []
    with pytest.raises(ModelImportError, match="not a separate NFS mount"):
        verify_nfs_root_mount(root)

    current[:] = [NfsMount(
        target=str(nfs_library.mount),
        source=f"{root.server}:/other-export",
        mount_root="/",
        read_only=True,
    )]
    with pytest.raises(ModelImportError, match="not nfs.test:/srv/nfs/models"):
        verify_nfs_root_mount(root)

    current[:] = [NfsMount(
        target=str(nfs_library.mount),
        source=f"{root.server}:{root.export}",
        mount_root="/",
        read_only=False,
    )]
    with pytest.raises(ModelImportError, match="not read-only"):
        verify_nfs_root_mount(root)


def test_nfsv4_mount_root_is_included_in_export_match(nfs_library, monkeypatch) -> None:
    """NFSv4 mountinfo may split the source and export across two fields."""
    from app.services import model_import

    root = nfs_library.root
    monkeypatch.setattr(model_import, "_read_nfs_mounts", lambda: [NfsMount(
        target=str(nfs_library.mount),
        source=f"{root.server}:/",
        mount_root=root.export,
        read_only=True,
    )])

    verify_nfs_root_mount(root)


def test_nfs_test_route_returns_honest_api_only_result(nfs_library, monkeypatch) -> None:
    """The admin route rejects a missing mount and never claims Worker verification."""
    from app.services import model_import

    app = FastAPI()
    app.include_router(system_router)
    app.dependency_overrides[require_platform_admin] = lambda: None
    client = TestClient(app)
    payload = {
        "endpoint": f"{nfs_library.root.server}:{nfs_library.root.export}",
        "mount_path": str(nfs_library.mount),
    }
    monkeypatch.setattr(model_import, "_read_nfs_mounts", lambda: [])

    invalid = client.post("/system/nfs/test", json={**payload, "endpoint": "nfs.test/export"})
    assert invalid.status_code == 400

    missing = client.post("/system/nfs/test", json=payload)
    assert missing.status_code == 400
    assert "separate NFS mount" in missing.json()["detail"]

    monkeypatch.setattr(model_import, "_read_nfs_mounts", lambda: [NfsMount(
        target=str(nfs_library.mount),
        source=f"{nfs_library.root.server}:{nfs_library.root.export}",
        mount_root="/",
        read_only=True,
    )])
    passed = client.post("/system/nfs/test", json=payload)
    assert passed.status_code == 200, passed.text
    assert passed.json()["ok"] is True
    assert "Worker" in passed.json()["message"]


def test_nfs_snapshot_preserves_relative_paths_and_source_uris(nfs_library) -> None:
    """A recursive inventory retains every companion below the selected root."""
    model_dir = nfs_library.mount / "demo"
    _write_hf_bundle(model_dir)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    snapshot = list_import_snapshot(
        source="nfs",
        source_uri=_nfs_uri("demo"),
        tenant="default",
    )

    assert {item.path for item in snapshot.files} == {
        "config.json",
        "tokenizer.json",
        "weights/model.safetensors",
    }
    by_path = {item.path: item for item in snapshot.files}
    assert by_path["weights/model.safetensors"].size == len(b"weights")
    assert by_path["config.json"].source_uri == _nfs_uri("demo/config.json")
    assert snapshot.total_bytes > 0


@pytest.mark.parametrize(
    "source_uri",
    [
        "nfs://unapproved/demo",
        "nfs://nfs.test/demo",
        "nfs://models/../outside",
        "nfs://models/%2e%2e/outside",
        "nfs://models//etc/passwd",
        "nfs://models/demo?download=1",
        "nfs://user@models/demo",
        "nfs://models/demo#fragment",
    ],
)
def test_nfs_parser_rejects_unapproved_roots_and_unsafe_paths(
    nfs_library, source_uri: str,
) -> None:
    """Callers cannot select a server, absolute path, query, or traversal."""
    with pytest.raises(ModelImportError):
        list_import_snapshot(source="nfs", source_uri=source_uri, tenant="default")


def test_nfs_tenant_allowlist_is_enforced(nfs_library) -> None:
    """A root authorized only for default is not usable by another tenant."""
    with pytest.raises(ModelImportError, match="not available"):
        list_import_snapshot(
            source="nfs", source_uri=_nfs_uri("demo"), tenant="tenant-a",
        )


def test_nfs_snapshot_rejects_symlink_escape(nfs_library, tmp_path) -> None:
    """A symlink cannot expose a file outside the selected model directory."""
    model_dir = nfs_library.mount / "demo"
    model_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (model_dir / "linked.json").symlink_to(outside)

    with pytest.raises(ModelImportError, match="unsafe or unavailable"):
        list_import_snapshot(
            source="nfs", source_uri=_nfs_uri("demo"), tenant="default",
        )


def test_nfs_snapshot_enforces_file_and_byte_limits(nfs_library) -> None:
    """The existing count and total-size import budgets still apply."""
    model_dir = nfs_library.mount / "demo"
    model_dir.mkdir()
    (model_dir / "config.json").write_bytes(b"{}")
    (model_dir / "model.onnx").write_bytes(b"12345")

    with pytest.raises(ModelImportError, match="more than 1 files"):
        list_import_snapshot(
            source="nfs",
            source_uri=_nfs_uri("demo"),
            tenant="default",
            max_files=1,
        )
    with pytest.raises(ModelImportError):
        list_import_snapshot(
            source="nfs",
            source_uri=_nfs_uri("demo"),
            tenant="default",
            max_bytes=4,
        )


def test_worker_nfs_import_registers_metadata_without_s3_io(
    nfs_library, monkeypatch,
) -> None:
    """The Worker creates a version row but never downloads, uploads, or deletes."""
    from app.services import model_import

    model_dir = nfs_library.mount / "demo"
    _write_hf_bundle(model_dir)

    def forbidden(*_args, **_kwargs):
        """Fail the test if any byte-copy path is entered."""
        raise AssertionError("NFS import must not perform S3 or download I/O")

    monkeypatch.setattr(model_import, "download_import_file", forbidden)
    datasets = types.SimpleNamespace(
        set_async_task_progress=lambda *_args: None,
        merge_async_task_params=lambda *_args: None,
        complete_async_task=lambda *_args: None,
    )
    captured = {}

    def create_version(*args):
        """Capture the registration tuple for source metadata assertions."""
        captured["args"] = args
        return {"id": "mv-nfs"}

    models = types.SimpleNamespace(
        create_version=create_version,
        register_to_hub=lambda *_args: True,
    )
    worker = types.SimpleNamespace(
        _nfs_roots=lambda: [nfs_library.root],
        dataset=datasets,
        models=models,
        s3=types.SimpleNamespace(
            upload_fileobj=forbidden,
            delete_prefix=forbidden,
        ),
        _task_cancelled=lambda _task_id: False,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "model_name": "demo",
        "version": "nfs-v1",
        "description": "",
        "source": "nfs",
        "source_uri": _nfs_uri("demo"),
        "bundle_uri": _nfs_uri("demo") + "/",
        "primary_file": "config.json",
        "artifact_format": "huggingface",
        "metadata": {},
    }

    Worker._import_model(
        worker, types.SimpleNamespace(id="task-nfs", created_by="tester"), params,
    )

    tenant, model_id, version, _description, file_path, size, metadata, user = (
        captured["args"]
    )
    assert (tenant, model_id, version, user) == (
        "default", "model-id", "nfs-v1", "tester",
    )
    assert file_path == _nfs_uri("demo/config.json")
    assert size == 9
    assert metadata["artifact_layout"] == "nfs"
    assert metadata["artifact_file_count"] == 2
    assert metadata["bundle_uri"] == _nfs_uri("demo") + "/"
    assert metadata["import_source"]["type"] == "nfs"
    assert metadata["import_source"]["source_uri"] == _nfs_uri("demo")


def test_worker_deploy_rejects_legacy_nfs_task_before_kfp(
    nfs_library, monkeypatch,
) -> None:
    """Queued NFS tasks fail clearly instead of waiting for Knative admission."""
    model_dir = nfs_library.mount / "demo"
    _write_hf_bundle(model_dir)
    captured = {}

    def fake_create(_self, spec):
        """Capture the deployment spec without submitting to KFP."""
        captured["spec"] = spec
        return "deployed via kfp run nfs-test"

    def forbidden_s3_list(_uri):
        """Fail if the Worker falls back to its S3 bundle expansion path."""
        raise AssertionError("NFS deployment must not list S3")

    monkeypatch.setattr(K8sService, "create_inference_service", fake_create)
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.available",
        property(lambda _self: False),
    )
    worker = types.SimpleNamespace(
        _nfs_roots=lambda: [nfs_library.root],
        s3=types.SimpleNamespace(list_files_in_dir=forbidden_s3_list),
        dataset=types.SimpleNamespace(
            set_async_task_progress=lambda *_args: None,
            complete_async_task=lambda *_args: None,
        ),
        models=types.SimpleNamespace(mark_deployed=lambda *_args, **_kwargs: None),
        _check_deploy_cancellation=lambda _task_id, _run_id="": None,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "nfs-v1",
        "ns": "nereidforge",
        "is_name": "model-nfs-v1",
        "runtime_type": "kserve-vllm",
        "model_uri": _nfs_uri("demo") + "/",
        "nfs_uri": _nfs_uri("demo") + "/",
        "artifact_format": "huggingface",
        "gpu": "nvidia",
    }

    with pytest.raises(
        ValueError,
        match="direct NFS model volumes are not supported by the KServe/Knative",
    ):
        Worker._deploy_model(
            worker, types.SimpleNamespace(id="task-nfs-deploy"), params,
        )

    assert captured == {}

    monkeypatch.setattr(
        config.storage, "nfs_pvc_claims", {"models": "llm-large-models"},
    )
    Worker._deploy_model(worker, types.SimpleNamespace(id="task-nfs-deploy"), params)

    spec = captured["spec"]
    assert spec.nfs_server == "nfs.test"
    assert spec.nfs_path == "/srv/nfs/models/demo"
    assert spec.nfs_pvc_claim == "llm-large-models"
    assert spec.nfs_sub_path == "demo"
    assert spec.model_uri == _nfs_uri("demo")
    assert spec.model_size_bytes == 9
    assert spec.model_files == ["config.json", "weights/model.safetensors"]


@pytest.mark.parametrize(
    ("artifact_format", "primary", "present", "missing"),
    [
        ("onnx", "model.onnx", [], "model.onnx"),
        ("openvino-ir", "model.xml", ["model.xml"], "model.bin"),
    ],
)
def test_worker_nfs_non_llm_checks_primary_and_ir_companion_before_kfp(
    nfs_library, monkeypatch, artifact_format: str, primary: str,
    present: list[str], missing: str,
) -> None:
    """A vanished ONNX/XML graph or IR weights file fails before KFP submission."""
    model_dir = nfs_library.mount / "demo"
    model_dir.mkdir()
    for name in present:
        (model_dir / name).write_bytes(b"artifact")

    def forbidden_create(*_args):
        """Fail if validation does not stop before deployment submission."""
        raise AssertionError("missing NFS artifact must not reach KFP")

    monkeypatch.setattr(K8sService, "create_inference_service", forbidden_create)
    progress = []
    worker = types.SimpleNamespace(
        _nfs_roots=lambda: [nfs_library.root],
        dataset=types.SimpleNamespace(
            set_async_task_progress=lambda _task, value, _status: progress.append(value),
        ),
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "nfs-v1",
        "ns": "nereidforge",
        "is_name": "model-nfs-cv",
        "runtime_type": "kserve-openvino",
        "model_uri": _nfs_uri("demo") + "/",
        "nfs_uri": _nfs_uri("demo") + "/",
        "artifact_format": artifact_format,
        "primary_file": primary,
        "gpu": "cpu",
    }

    with pytest.raises(ModelImportError, match=missing):
        Worker._deploy_model(
            worker, types.SimpleNamespace(id="task-nfs-missing"), params,
        )
    assert 50 not in progress


def test_worker_nfs_rejects_checkpoint_conversion_before_s3_access(
    nfs_library, monkeypatch,
) -> None:
    """Direct NFS .pt conversion fails clearly instead of entering the S3 path."""
    def forbidden_s3(*_args):
        """Fail if conversion tries to inspect an NFS URI as an S3 object."""
        raise AssertionError("NFS checkpoint must not enter S3 conversion")

    monkeypatch.setattr("app.services.model_format.detect_family", forbidden_s3)
    worker = types.SimpleNamespace(
        _nfs_roots=lambda: [nfs_library.root],
        dataset=types.SimpleNamespace(set_async_task_progress=lambda *_args: None),
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "nfs-v1",
        "ns": "nereidforge",
        "is_name": "model-nfs-pt",
        "runtime_type": "kserve-openvino",
        "model_uri": _nfs_uri("demo/model.pt"),
        "nfs_uri": _nfs_uri("demo"),
        "artifact_format": "pytorch",
        "primary_file": "model.pt",
        "gpu": "cpu",
    }

    with pytest.raises(ValueError, match="cannot convert .pt checkpoints"):
        Worker._deploy_model(
            worker, types.SimpleNamespace(id="task-nfs-convert"), params,
        )


@pytest.mark.parametrize(
    ("runtime_type", "artifact_format", "primary", "expected"),
    [
        ("kserve-vllm", "huggingface", "config.json", "--model /mnt/models"),
        (
            "kserve-openvino",
            "onnx",
            "nested/model.onnx",
            "/tmp/models/model/1/model.onnx",
        ),
        (
            "kserve-openvino",
            "openvino-ir",
            "model.xml",
            "/tmp/models/model/1/model.xml",
        ),
    ],
)
def test_nfs_kserve_deployment_requires_pvc_and_mounts_model_subpath(
    nfs_library, monkeypatch, runtime_type: str, artifact_format: str,
    primary: str, expected: str,
) -> None:
    """NFS serving uses a read-only claim and preserves runtime launch behavior."""
    spec = InferenceServiceSpec(
        name="model-nfs-v1",
        namespace="nereidforge",
        model_uri=_nfs_uri("demo") + "/",
        runtime_type=runtime_type,
        artifact_format=artifact_format,
        gpu="nvidia" if artifact_format == "huggingface" else "cpu",
        model_files=["config.json", "weights/model.safetensors"],
        model_file_sizes={"config.json": 2, "weights/model.safetensors": 7},
        model_size_bytes=9,
        model_primary_file=primary,
        nfs_server=nfs_library.root.server,
        nfs_path="/srv/nfs/models/demo",
    )

    def forbidden_submit(*_args, **_kwargs):
        """Fail the test instead of submitting an unsupported manifest to KFP."""
        raise AssertionError("unsupported NFS deployment reached KFP")

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", forbidden_submit)

    with pytest.raises(
        ValueError,
        match="direct NFS model volumes are not supported by the KServe/Knative",
    ):
        K8sService("nereidforge").create_inference_service(spec)

    spec.nfs_pvc_claim = "models-pvc"
    spec.nfs_sub_path = "demo"
    manifest = K8sService("nereidforge")._isvc_manifest(spec)
    predictor = manifest["spec"]["predictor"]
    container = predictor.get("model") or predictor["containers"][0]
    volume = next(
        item for item in predictor["volumes"] if item["name"] == "model-bundle"
    )
    assert volume == {
        "name": "model-bundle",
        "persistentVolumeClaim": {
            "claimName": "models-pvc",
            "readOnly": True,
        },
    }
    assert "nfs" not in volume
    mount = next(
        item for item in container["volumeMounts"]
        if item["name"] == "model-bundle"
    )
    assert mount["mountPath"] == "/mnt/models"
    assert mount["readOnly"] is True
    assert mount["subPath"] == "demo"

    script = container["command"][2]
    env = _plain_env(container)
    assert expected in script
    if artifact_format == "huggingface":
        assert "NF_MODEL_FILES" not in env
        assert all(
            item["name"] not in {"NF_S3_ACCESS_KEY", "NF_S3_SECRET_KEY"}
            for item in container.get("env", [])
        )
        assert "X-Amz-Date" not in script
        assert "ephemeral-storage" not in container["resources"]["requests"]
    else:
        assert "curl -sf" not in script
        assert env["NF_MODEL_PRIMARY_PATH"] == primary
        if artifact_format == "openvino-ir":
            assert env["NF_MODEL_BIN_PATH"] == "model.bin"
            assert "/tmp/models/model/1/model.bin" in script


def test_nfs_gguf_predictor_avoids_kserve_mms_agent_mount(nfs_library) -> None:
    """llama.cpp uses custom containers so KServe cannot add a duplicate mount."""
    spec = InferenceServiceSpec(
        name="model-nfs-gguf",
        namespace="nereidforge",
        model_uri=_nfs_uri("qwen") + "/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        gpu="cpu",
        rpc_servers=["worker.lan:50052"],
        model_files=["model-q4.gguf"],
        model_primary_file="model-q4.gguf",
        model_file_sizes={"model-q4.gguf": 7},
        model_size_bytes=7,
        nfs_server=nfs_library.root.server,
        nfs_path="/srv/nfs/models/qwen",
        nfs_pvc_claim="models-pvc",
        nfs_sub_path="qwen",
    )

    predictor = K8sService("nereidforge")._isvc_manifest(spec)["spec"]["predictor"]

    assert "model" not in predictor
    container = predictor["containers"][0]
    assert container["name"] == "kserve-container"
    mounts = [item["mountPath"] for item in container["volumeMounts"]]
    assert mounts.count("/mnt/models") == 1
    assert _plain_env(container)["NF_MODEL_RELATIVE_PATH"] == "model-q4.gguf"


class _NfsRouteModel:
    """Provide only the registry operations used by import and deploy routes."""

    def __init__(self, version: dict | None = None) -> None:
        self.version = version
        self.deploying = None

    def get_model(self, _tenant: str, _name: str) -> dict:
        """Return the stable model identity used in task parameters."""
        return {"id": "model-id", "name": "demo", "framework": "pytorch"}

    def get_version(self, *_args) -> dict | None:
        """Return the configured NFS version for deployment."""
        return self.version

    def mark_deploying(self, *args, **kwargs) -> None:
        """Capture the lifecycle call without a database."""
        self.deploying = args


class _RouteDB:
    """Capture asynchronous tasks without a real PostgreSQL session."""

    def __init__(self) -> None:
        self.tasks = []

    def add(self, task) -> None:
        """Queue one ORM task object."""
        self.tasks.append(task)

    def commit(self) -> None:
        """Simulate a successful transaction commit."""


def _route_client(
    model: _NfsRouteModel, tenant: str = "default",
) -> tuple[TestClient, _RouteDB]:
    """Mount the real model router with verified claims and minimal services."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    db = _RouteDB()
    app.dependency_overrides[get_svc] = lambda: types.SimpleNamespace(
        model=model,
        s3=types.SimpleNamespace(),
        db=db,
        admin=types.SimpleNamespace(get_system_config=lambda: {}),
    )
    app.dependency_overrides[require_auth] = lambda: Claims(
        subject="tester", issuer="nereidforge", tenant_id=tenant, roles=["user"],
    )
    return TestClient(app), db


def test_nfs_root_catalog_and_import_routes(nfs_library, monkeypatch) -> None:
    """The API exposes only aliases and enforces NFS validation before enqueue."""
    from app.services import model_upload

    original_prepare = model_upload.prepare_artifact_manifest
    layouts = []

    def capture_layout(*args, **kwargs):
        """Record the layout used by preview and create for consistency checks."""
        layouts.append(kwargs.get("layout"))
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(model_upload, "prepare_artifact_manifest", capture_layout)
    client, db = _route_client(_NfsRouteModel())

    roots = client.get(
        "/api/v1/models/import-nfs-roots", headers={"X-Tenant-Id": "default"},
    )
    assert roots.status_code == 200, roots.text
    assert roots.json() == {"roots": [{"id": "models", "label": "Shared models"}]}
    assert "nfs.test" not in roots.text
    assert "/srv/nfs" not in roots.text

    model_dir = nfs_library.mount / "demo"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    request = {
        "source": "nfs",
        "source_uri": _nfs_uri("demo"),
        "primary_file": "model.onnx",
    }
    preview = client.post(
        "/api/v1/models/demo/version-imports/preview", json=request,
        headers={"X-Tenant-Id": "default"},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["file_count"] == 1
    assert preview.json()["artifact_format"] == "onnx"

    created = client.post(
        "/api/v1/models/demo/version-imports",
        json={**request, "version": "nfs-onnx", "metadata": {}},
        headers={"X-Tenant-Id": "default", "X-Username": "tester"},
    )
    assert created.status_code == 202, created.text
    params = db.tasks[0].params
    assert params["source"] == "nfs"
    assert params["source_uri"] == _nfs_uri("demo")
    assert params["bundle_uri"] == _nfs_uri("demo") + "/"
    assert params["source_token_encrypted"] == ""
    assert layouts == ["nfs", "nfs"]


def test_nfs_deploy_route_requires_claim_mapping_then_enqueues(
    nfs_library, monkeypatch,
) -> None:
    """Tenant authorization precedes PVC gating; a mapped root can be queued."""
    version = {
        "status": "ready",
        "file_path": _nfs_uri("demo/model.onnx"),
        "metadata": {
            "artifact_format": "onnx",
            "artifact_capabilities": ["download", "deploy", "trial"],
            "bundle_uri": _nfs_uri("demo") + "/",
            "primary_file": "model.onnx",
        },
    }
    model = _NfsRouteModel(version)
    other_client, other_db = _route_client(model, tenant="other")

    denied = other_client.post(
        "/api/v1/models/demo/versions/nfs-onnx/deploy",
        json={"gpu": "cpu"},
        headers={"X-Tenant-Id": "other"},
    )
    assert denied.status_code == 400
    assert other_db.tasks == []

    client, db = _route_client(model)
    response = client.post(
        "/api/v1/models/demo/versions/nfs-onnx/deploy",
        json={"gpu": "cpu"},
        headers={"X-Tenant-Id": "default"},
    )
    assert response.status_code == 400, response.text
    assert (
        "direct NFS model volumes are not supported by the KServe/Knative"
        in response.json()["detail"]
    )
    assert db.tasks == []

    monkeypatch.setattr(
        config.storage, "nfs_pvc_claims", {"models": "models-pvc"},
    )
    accepted = client.post(
        "/api/v1/models/demo/versions/nfs-onnx/deploy",
        json={"gpu": "cpu"},
        headers={"X-Tenant-Id": "default"},
    )
    assert accepted.status_code == 200, accepted.text
    params = db.tasks[0].params
    assert params["model_uri"] == _nfs_uri("demo")
    assert params["nfs_uri"] == _nfs_uri("demo")
    assert params["primary_file"] == "model.onnx"


def test_s3_only_job_and_preannotation_reject_nfs_without_silent_fallback() -> None:
    """Optimization/evaluation and CNN pre-annotation fail with their real limit."""
    from app.services.jobs import JobArtifactSourceError, JobService
    from app.services.project import ProjectService

    version_row = types.SimpleNamespace(
        version="nfs-onnx",
        file_path=_nfs_uri("demo/model.onnx"),
        metadata_={},
    )
    jobs = JobService.__new__(JobService)
    jobs.db = types.SimpleNamespace(
        scalars=lambda _query: types.SimpleNamespace(first=lambda: version_row),
    )
    with pytest.raises(JobArtifactSourceError, match="S3-only optimization"):
        jobs._resolve_model_artifact_uri("default", "model-id", "nfs-onnx")

    rows = iter([
        types.SimpleNamespace(id="model-id"),
        types.SimpleNamespace(file_path=_nfs_uri("demo/model.pt"), metadata_={}),
    ])
    projects = ProjectService.__new__(ProjectService)
    projects.db = types.SimpleNamespace(scalar=lambda _query: next(rows))
    with pytest.raises(ValueError, match="S3-only image pre-annotation"):
        projects._resolve_backend_weights("default", "demo", "nfs-pt")


def test_nfs_image_trial_fails_before_ml_backend_dispatch() -> None:
    """S3-only trials reject direct NFS artifacts with an actionable error."""
    service = ModelService.__new__(ModelService)
    version = {
        "file_path": _nfs_uri("demo/model.onnx"),
        "metadata": {
            "artifact_format": "onnx",
            "artifact_capabilities": ["trial"],
            "bundle_uri": _nfs_uri("demo") + "/",
        },
    }

    with pytest.raises(ValueError, match="S3-only image trials"):
        service._resolve_trial_artifact(version)


def test_nfs_download_resolution_authorizes_primary_and_sibling(
    nfs_library, monkeypatch,
) -> None:
    """FileResponse receives a real local path only after URI authorization."""
    model_dir = nfs_library.mount / "demo"
    model_dir.mkdir()
    weights = model_dir / "weights"
    weights.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    (weights / "model.bin").write_bytes(b"bin")
    service = ModelService.__new__(ModelService)
    version = {
        "version": "nfs-onnx",
        "file_path": _nfs_uri("demo/model.onnx"),
        "metadata": {},
    }

    primary_path, _uri = service.resolve_nfs_download(
        "default", "model-id", version,
    )
    assert primary_path.read_bytes() == b"onnx"

    monkeypatch.setattr(
        service,
        "list_version_files",
        lambda *_args: [{
            "name": "weights/model.bin",
            "uri": _nfs_uri("demo/weights/model.bin"),
        }],
    )
    sibling_path, _uri = service.resolve_nfs_download(
        "default", "model-id", version, "weights/model.bin",
    )
    assert sibling_path.read_bytes() == b"bin"
    assert service.resolve_nfs_download(
        "default", "model-id", version, "../model.onnx",
    ) is None
