# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Multipart model-version routes persist validated bundles and enforce capabilities."""

from __future__ import annotations

import io
import json
import types
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.helpers import get_svc
from app.api.routers.models import router
from app.core.auth import Claims, require_auth
from app.core.config import config
from app.services.models import _json_safe_int64


class _MemS3:
    """Capture streamed objects without requiring a storage service."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_fileobj(self, filer: str, stream) -> None:
        """Store bytes at the exact filer key emitted by the route."""
        self.objects[filer] = stream.read()

    def object_size(self, filer: str) -> int:
        """Return a stored object's byte length."""
        return len(self.objects.get(filer, b""))


class _ClosingMemS3(_MemS3):
    """Emulate storage implementations that own and close an uploaded stream."""

    def upload_fileobj(self, filer: str, stream) -> None:
        """Capture bytes and close the source to verify context-manager cleanup."""
        try:
            super().upload_fileobj(filer, stream)
        finally:
            stream.close()


class _FailingClosingMemS3(_ClosingMemS3):
    """Close the source and fail to verify that cleanup preserves storage errors."""

    def upload_fileobj(self, filer: str, stream) -> None:
        """Raise the original storage failure after taking ownership of the stream."""
        super().upload_fileobj(filer, stream)
        raise RuntimeError("storage failed")


class _RouteModel:
    """Record version persistence while exposing the model route dependencies."""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.hub: list[tuple] = []
        self.marked: list[dict] = []
        self.version: dict | None = None
        # Version file listing returned by list_version_files (None = unset);
        # the deploy route only consults it when the request names a primary.
        self.version_files: list[dict] | None = None
        self.listed: list[tuple[str, str, str]] = []

    def get_model(self, _tenant: str, _name: str) -> dict:
        """Resolve the test model."""
        return {"id": "model-id", "name": "demo", "framework": "pytorch"}

    def get_version(self, *_args) -> dict | None:
        """Return the configured version for deployment capability checks."""
        return self.version

    def create_version(self, *args) -> dict:
        """Capture the canonical primary URI, size, and enriched metadata."""
        keys = (
            "tenant", "model_id", "version", "description", "file_path",
            "size_bytes", "metadata", "created_by",
        )
        call = dict(zip(keys, args))
        self.created.append(call)
        return {
            "id": "mv-1", "model_id": "model-id", "version": call["version"],
            "description": call["description"], "file_path": call["file_path"],
            "size_bytes": call["size_bytes"], "metadata": call["metadata"],
            "status": "ready", "artifacts": [], "artifacts_count": 0,
            "created_by": "tester", "created_at": "2026-11-06T00:00:00Z",
        }

    def register_to_hub(self, *args) -> bool:
        """Record best-effort hub registration."""
        self.hub.append(args)
        return True

    def mark_deploying(self, *_args, **kwargs) -> None:
        """Record the lifecycle transition and the deployment snapshot."""
        self.marked.append(kwargs)
        return None

    def list_deployed(self, _tenant: str) -> list[dict]:
        """Return no deployed rows unless a test supplies a fixture."""
        return []

    def list_version_files(self, tenant_id: str, model_id: str, version: str):
        """Return the configured version listing and record the lookup arguments.

        The deploy route consults this listing to bound an explicit primary-file
        choice inside the version, so a test can assert both the outcome and
        that the lookup was scoped to the right tenant/model/version.
        """
        self.listed.append((tenant_id, model_id, version))
        return self.version_files


class _RouteDB:
    """Capture asynchronous tasks created by the deploy route."""

    def __init__(self) -> None:
        self.tasks = []

    def add(self, task) -> None:
        """Persist a task in memory."""
        self.tasks.append(task)

    def commit(self) -> None:
        """Simulate the transaction boundary."""
        return None


def _client(model: _RouteModel, s3: _MemS3) -> TestClient:
    """Mount the real model router with only external services doubled."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    db = _RouteDB()
    admin = types.SimpleNamespace(get_system_config=lambda: {})
    app.dependency_overrides[get_svc] = lambda: types.SimpleNamespace(
        model=model, s3=s3, db=db, admin=admin,
    )
    app.dependency_overrides[require_auth] = lambda: Claims(
        subject="tester", issuer="nereidforge", tenant_id="default", roles=["user"],
    )
    app.state.route_db = db
    return TestClient(app)


def _zip(entries: dict[str, bytes]) -> bytes:
    """Build an archive payload for multipart tests."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return output.getvalue()


def test_artifact_catalog_is_public_and_typed() -> None:
    """The frontend can discover accepted containers and capabilities from the backend."""
    client = _client(_RouteModel(), _MemS3())
    response = client.get("/api/v1/models/artifact-formats")
    assert response.status_code == 200
    payload = response.json()
    assert ".tar.gz" in payload["archive_suffixes"]
    assert any(item["id"] == "openvino-ir" for item in payload["formats"])
    huggingface = next(item for item in payload["formats"] if item["id"] == "huggingface")
    assert huggingface["primary_names"] == ["config.json"]
    assert all("primary_names" in item for item in payload["formats"])


def test_serving_runtime_catalog_preserves_runtime_object_name() -> None:
    """The response model must not filter the KServe object name from runtime items."""
    client = _client(_RouteModel(), _MemS3())
    operation = client.app.openapi()["paths"][
        "/api/v1/models/serving-runtimes"
    ]["get"]
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert response_ref.endswith("/ServingRuntimeListResponse")
    item_ref = client.app.openapi()["components"]["schemas"][
        "ServingRuntimeListResponse"
    ]["properties"]["items"]["items"]["$ref"]
    assert item_ref.endswith("/ServingRuntimeResponse")

    client.app.dependency_overrides[get_svc] = lambda: types.SimpleNamespace(
        k8s=types.SimpleNamespace(list_serving_runtimes=lambda: [{
            "name": "kserve-vllm",
            "model_type": "huggingface",
            "image": "ghcr.io/nereidai/inference-vllm:test",
            "disabled": False,
            "serving_runtime": "nereidforge-vllm",
        }]),
    )
    response = client.get("/api/v1/models/serving-runtimes")
    assert response.status_code == 200, response.text
    assert response.json()["items"][0]["serving_runtime"] == "nereidforge-vllm"


def test_large_version_sizes_survive_typed_response_as_decimal_strings() -> None:
    """Values beyond JavaScript's safe integer range are not rounded in JSON."""
    size = 12_000_000_000
    assert _json_safe_int64(size) == size
    assert _json_safe_int64(2**53) == str(2**53)

    model = _RouteModel()
    model.version = {
        "id": "mv-large",
        "model_id": "model-id",
        "version": "large",
        "file_path": "s3://bucket/models/demo/large/config.json",
        "size_bytes": str(2**53),
        "metadata": {},
        "status": "ready",
        "artifacts": [],
        "created_by": "tester",
        "created_at": "2026-12-20T00:00:00Z",
    }
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/demo/versions/large")
    assert response.status_code == 200, response.text
    assert response.json()["size_bytes"] == str(2**53)


def test_multipart_ir_bundle_streams_every_member_and_enriches_metadata() -> None:
    """Two uploaded IR companions become one canonical version artifact set."""
    model = _RouteModel()
    s3 = _MemS3()
    client = _client(model, s3)
    response = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "v1", "description": "IR", "metadata": json.dumps({"input_shape": [1, 3, 640, 640]})},
        files=[
            ("file", ("model.xml", b"graph", "application/octet-stream")),
            ("file", ("model.bin", b"weights", "application/octet-stream")),
        ],
        headers={"X-Tenant-Id": "default", "X-Username": "tester"},
    )
    assert response.status_code == 200, response.text
    assert s3.objects == {
        "/buckets/nereidforge/models/demo/v1/model.xml": b"graph",
        "/buckets/nereidforge/models/demo/v1/model.bin": b"weights",
    }
    created = model.created[0]
    assert created["file_path"] == "s3://nereidforge/models/demo/v1/model.xml"
    assert created["size_bytes"] == len(b"graphweights")
    assert created["metadata"]["artifact_format"] == "openvino-ir"
    assert created["metadata"]["artifact_layout"] == "multi-file"
    assert created["metadata"]["bundle_uri"] == "s3://nereidforge/models/demo/v1/"
    assert created["metadata"]["primary_file"] == "model.xml"
    assert created["metadata"]["input_shape"] == [1, 3, 640, 640]
    assert model.hub


def test_multipart_ir_bundle_allows_storage_to_close_each_source() -> None:
    """A closed multipart source is a valid post-upload state, not a route failure."""
    model = _RouteModel()
    s3 = _ClosingMemS3()
    client = _client(model, s3)
    response = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "v1", "metadata": "{}"},
        files=[
            ("file", ("model.xml", b"graph", "application/octet-stream")),
            ("file", ("model.bin", b"weights", "application/octet-stream")),
        ],
    )
    assert response.status_code == 200, response.text
    assert len(s3.objects) == 2
    assert len(model.created) == 1


def test_closed_source_cleanup_does_not_mask_storage_failure() -> None:
    """The original storage exception remains visible when its source is closed."""
    client = _client(_RouteModel(), _FailingClosingMemS3())
    with pytest.raises(RuntimeError, match="storage failed"):
        client.post(
            "/api/v1/models/demo/versions",
            data={"version": "v1", "metadata": "{}"},
            files=[("file", ("model.onnx", b"onnx", "application/octet-stream"))],
        )


def test_huggingface_bin_bundle_preserves_nested_weight_paths() -> None:
    """Root config.json selects HF even though a nested .bin could be a checkpoint."""
    model = _RouteModel()
    s3 = _MemS3()
    client = _client(model, s3)
    response = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "llm-bin", "metadata": "{}"},
        files=[
            ("file", ("config.json", b'{"model_type":"demo"}', "application/json")),
            ("file", ("weights/pytorch_model.bin", b"weights", "application/octet-stream")),
            ("file", ("tokenizer.json", b"{}", "application/json")),
        ],
    )
    assert response.status_code == 200, response.text
    created = model.created[0]
    assert created["metadata"]["artifact_format"] == "huggingface"
    assert created["file_path"].endswith("/config.json")
    assert set(s3.objects) == {
        "/buckets/nereidforge/models/demo/llm-bin/config.json",
        "/buckets/nereidforge/models/demo/llm-bin/weights/pytorch_model.bin",
        "/buckets/nereidforge/models/demo/llm-bin/tokenizer.json",
    }


def test_model_route_uses_model_count_not_dataset_count(monkeypatch) -> None:
    """The dataset limit cannot reject a valid multi-file model bundle."""
    monkeypatch.setattr(config.storage, "upload_max_files", 1)
    monkeypatch.setattr(config.storage, "model_upload_max_files", 2)
    model = _RouteModel()
    s3 = _MemS3()
    client = _client(model, s3)
    files = [
        ("file", ("config.json", b"{}", "application/json")),
        ("file", ("model.safetensors", b"weights", "application/octet-stream")),
    ]
    accepted = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "v1", "metadata": "{}"},
        files=files,
    )
    assert accepted.status_code == 200, accepted.text

    monkeypatch.setattr(config.storage, "model_upload_max_files", 1)
    rejected = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "v2", "metadata": "{}"},
        files=files,
    )
    assert rejected.status_code == 400
    assert "more than 1 files" in rejected.json()["detail"]
    assert len(model.created) == 1


def test_zip_upload_extracts_before_registration() -> None:
    """A ZIP container is not registered as the primary model itself."""
    model = _RouteModel()
    s3 = _MemS3()
    client = _client(model, s3)
    archive = _zip({"wrapper/model.onnx": b"onnx", "wrapper/labels.txt": b"face\n"})
    response = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "v2", "metadata": "{}"},
        files=[("file", ("model.zip", archive, "application/zip"))],
    )
    assert response.status_code == 200, response.text
    assert set(s3.objects) == {
        "/buckets/nereidforge/models/demo/v2/model.onnx",
        "/buckets/nereidforge/models/demo/v2/labels.txt",
    }
    assert model.created[0]["metadata"]["artifact_layout"] == "zip"


def test_metadata_only_registration_cannot_forge_validated_bundle_claims() -> None:
    """The legacy no-file path retains custom metadata but not reserved upload proof."""
    model = _RouteModel()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions",
        data={
            "version": "legacy",
            "metadata": json.dumps({
                "custom": "kept",
                "artifact_format": "onnx",
                "artifact_capabilities": ["download", "deploy"],
                "bundle_uri": "s3://nereidforge/other/tenant/",
                "primary_file": "secret.onnx",
            }),
        },
    )
    assert response.status_code == 200, response.text
    metadata = model.created[0]["metadata"]
    assert metadata["custom"] == "kept"
    assert "artifact_format" not in metadata
    assert "artifact_capabilities" not in metadata
    assert "bundle_uri" not in metadata
    assert "primary_file" not in metadata


def test_invalid_archive_writes_no_objects_and_no_version() -> None:
    """Validation finishes before the first externally visible storage write."""
    model = _RouteModel()
    s3 = _MemS3()
    client = _client(model, s3)
    response = client.post(
        "/api/v1/models/demo/versions",
        data={"version": "bad", "metadata": "{}"},
        files=[("file", ("bad.zip", _zip({"../model.onnx": b"x"}), "application/zip"))],
    )
    assert response.status_code == 400
    assert "unsafe archive path" in response.json()["detail"]
    assert s3.objects == {}
    assert model.created == []


def test_package_listing_exposes_fp32_revision_and_digest() -> None:
    """NL can obtain the complete package identity before downloading bytes."""
    model = _RouteModel()
    model.version = {
        "metadata": {
            "packages": [{
                "precision": "fp32", "status": "ready", "revision": "mv-real",
                "package_uri": "s3://nereidforge/packages/m/nereid-model-fp32.tar.gz",
                "package_sha256": "c" * 64, "package_bytes": 123,
                "devices": [], "quality_gate_passed": None,
            }],
        },
    }
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/demo/versions/2021dec/packages")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "model_id": "model-id", "version": "2021dec",
        "packages": [{
            "precision": "FP32", "status": "ready", "revision": "mv-real",
            "package_uri": "s3://nereidforge/packages/m/nereid-model-fp32.tar.gz",
            "package_sha256": "c" * 64, "package_bytes": 123,
            "detection_count": None, "devices": [], "quality_gate_passed": None,
            "map50_baseline": None, "map50_candidate": None,
        }],
    }


def test_package_listing_has_typed_openapi_identity_contract() -> None:
    """Generated FastAPI schema retains FP32 revision and digest discovery fields."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    schema = app.openapi()
    operation = schema["paths"][
        "/api/v1/models/{model_name}/versions/{version}/packages"
    ]["get"]
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert response_ref.endswith("/EdgePackageListResponse")
    properties = schema["components"]["schemas"]["EdgePackageSummaryResponse"]["properties"]
    assert "revision" in properties
    assert "package_sha256" in properties


def test_registration_only_artifact_cannot_enter_deploy_task() -> None:
    """New OM metadata rejects deployment before any cluster or async-task access."""
    model = _RouteModel()
    model.version = {
        "file_path": "s3://nereidforge/models/demo/v3/model.om",
        "metadata": {
            "artifact_format": "ascend-om",
            "artifact_capabilities": ["download"],
        },
    }
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/v3/deploy",
        json={"target": "huawei", "runtime_type": "kserve-cann"},
    )
    assert response.status_code == 400
    assert "registration/download only" in response.json()["detail"]


def test_deploy_without_a_registered_version_returns_bad_request() -> None:
    """A hub-only model has no physical NF artifact and is not a missing model."""
    client = _client(_RouteModel(), _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/missing/deploy",
        json={"gpu": "nvidia"},
    )
    assert response.status_code == 400
    assert "no deployable artifact" in response.json()["detail"]


@pytest.mark.parametrize(
    ("version_status", "deploy_status", "expected_message"),
    [
        ("deploying", "", "deployment"),
        ("deployed", "deploying", "deployment"),
        ("deployed", "terminating", "undeployment"),
    ],
)
def test_deploy_rejects_every_recorded_lifecycle_transition(
    version_status: str, deploy_status: str, expected_message: str,
) -> None:
    """Terminating rows retain status=deployed, so metadata must also be checked."""
    model = _RouteModel()
    model.version = {
        "status": version_status,
        "file_path": "s3://nereidforge/models/demo/v1/config.json",
        "metadata": {
            "artifact_format": "huggingface",
            "artifact_capabilities": ["download", "deploy"],
            "bundle_uri": "s3://nereidforge/models/demo/v1/",
            "deploy_status": deploy_status,
        },
    }
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/v1/deploy",
        json={"gpu": "nvidia"},
    )
    assert response.status_code == 409, response.text
    assert expected_message in response.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_huggingface_deploy_enqueues_bundle_for_vllm_without_conversion() -> None:
    """The deploy task carries the S3 directory root and validated HF format."""
    model = _RouteModel()
    bundle = "s3://nereidforge/models/demo/llm-v1/"
    model.version = {
        "status": "ready",
        "file_path": bundle + "config.json",
        "metadata": {
            "artifact_format": "huggingface",
            "artifact_capabilities": ["download", "deploy"],
            "bundle_uri": bundle,
            "primary_file": "config.json",
        },
    }
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/llm-v1/deploy",
        json={"gpu": "nvidia"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["runtime"] == "kserve-vllm"
    assert payload["image"] == "vllm/vllm-openai:v0.36.0"
    task = client.app.state.route_db.tasks[0]
    assert task.params["model_uri"] == bundle
    assert task.params["artifact_format"] == "huggingface"
    assert task.params["gpu"] == "nvidia"


def test_huggingface_deploy_carries_customer_selected_capacity(monkeypatch) -> None:
    """Large customer models are not constrained by the legacy 1 CPU/2 GiB default."""
    monkeypatch.setattr(
        "app.clients.gpu_capacity.gpu_capacity",
        lambda: {"vendors": {"nvidia": {"nodes": [{"name": "gpu-a", "devices": 2}]}}},
    )
    model = _RouteModel()
    bundle = "s3://nereidforge/models/demo/llm-v2/"
    model.version = {
        "status": "ready",
        "file_path": bundle + "config.json",
        "metadata": {
            "artifact_format": "huggingface",
            "artifact_capabilities": ["download", "deploy"],
            "bundle_uri": bundle,
        },
    }
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/llm-v2/deploy",
        json={
            "gpu": "nvidia",
            "node": "gpu-a",
            "gpu_count": 2,
            "cpu_request": "16",
            "memory_request": "96Gi",
            "tensor_parallel_size": 2,
            "max_model_len": 65536,
            "domain": "LLM.Example.COM",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == ["vllm_vram_fit_not_verified"]
    assert response.json()["domain"] == "llm.example.com"
    assert response.json()["url"] == "http://llm.example.com"
    params = client.app.state.route_db.tasks[0].params
    assert params["gpu_count"] == 2
    assert params["node"] == "gpu-a"
    assert params["cpu_request"] == "16"
    assert params["memory_request"] == "96Gi"
    assert params["tensor_parallel_size"] == 2
    assert params["max_model_len"] == 65536


def test_huggingface_deploy_rejects_invalid_capacity_before_enqueue(monkeypatch) -> None:
    """Malformed quantities and impossible TP layouts are user errors, not KFP jobs."""
    monkeypatch.setattr(
        "app.clients.gpu_capacity.gpu_capacity",
        lambda: {"vendors": {"nvidia": {"nodes": [{"name": "gpu-a", "devices": 1}]}}},
    )
    model = _RouteModel()
    bundle = "s3://nereidforge/models/demo/llm-bad/"
    model.version = {
        "status": "ready",
        "file_path": bundle + "config.json",
        "metadata": {
            "artifact_format": "huggingface",
            "artifact_capabilities": ["download", "deploy"],
            "bundle_uri": bundle,
        },
    }
    client = _client(model, _MemS3())
    invalid_quantity = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "cpu_request": "sixteen"},
    )
    assert invalid_quantity.status_code == 400
    assert "cpu_request" in invalid_quantity.json()["detail"]

    excessive_tp = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "gpu_count": 2, "tensor_parallel_size": 4},
    )
    assert excessive_tp.status_code == 400
    assert "tensor_parallel_size" in excessive_tp.json()["detail"]

    llama_only = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "llama_cpp_options": {"threads": 4}},
    )
    assert llama_only.status_code == 400
    assert "llama_cpp_options" in llama_only.json()["detail"]
    assert client.app.state.route_db.tasks == []

    # AMD and Intel are supported vLLM vendors now (each resolves to its own
    # image); CPU is not, because no vLLM CPU image is pinned in this release.
    unsupported_vendor = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "cpu"},
    )
    assert unsupported_vendor.status_code == 400
    assert "CPU" in unsupported_vendor.json()["detail"]

    invalid_domain = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "domain": "https://llm.example.com/v1"},
    )
    assert invalid_domain.status_code == 400
    assert "domain" in invalid_domain.json()["detail"]

    malformed_node = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "node": "Bad Node"},
    )
    assert malformed_node.status_code == 400
    assert "node must be a valid Kubernetes node name" in malformed_node.json()["detail"]

    unknown_node = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "node": "gpu-b"},
    )
    assert unknown_node.status_code == 400
    assert "not ready/schedulable" in unknown_node.json()["detail"]

    insufficient_node = client.post(
        "/api/v1/models/demo/versions/llm-bad/deploy",
        json={"gpu": "nvidia", "node": "gpu-a", "gpu_count": 2},
    )
    assert insufficient_node.status_code == 400
    assert "fewer than the requested 2" in insufficient_node.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_deployment_list_keeps_openai_fields_only_for_llm_rows(monkeypatch) -> None:
    """The typed list response exposes vLLM discovery without inventing it for CV."""
    model = _RouteModel()
    client = _client(model, _MemS3())
    rows = [
        {
            "name": "model-llm-v1",
            "namespace": "nereidforge",
            "ready": True,
            "model_type": "HuggingFace",
            "openai_base_url": "http://llm.example.com/v1",
            "openai_cluster_url": (
                "http://model-llm-v1-predictor-default."
                "nereidforge.svc.cluster.local/v1"
            ),
            "openai_model": "model",
        },
        {"name": "model-cv-v1", "namespace": "nereidforge", "ready": True},
    ]
    monkeypatch.setattr(model, "list_deployed", lambda _tenant: rows)
    response = client.get("/api/v1/models/deployments")
    assert response.status_code == 200, response.text
    services = response.json()["services"]
    assert services[0]["openai_model"] == "model"
    assert services[0]["openai_cluster_url"].endswith("/v1")
    assert "openai_base_url" not in services[1]


def test_serving_status_returns_openai_discovery_while_deploying() -> None:
    """Clients can discover the eventual endpoint during the first rollout."""
    model = _RouteModel()
    model.version = {
        "status": "deploying",
        "metadata": {
            "artifact_format": "huggingface",
            "runtime": "kserve-vllm",
            "deploy_status": "deploying",
        },
    }
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/demo/versions/llm-v1/serving")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["deployed"] is False
    assert payload["state"] == "deploying"
    assert payload["openai_base_url"] == ""
    assert payload["openai_model"] == "model"
    assert payload["openai_cluster_url"] == (
        "http://model-model-id-llm-v1-predictor-default."
        "nereidforge.svc.cluster.local/v1"
    )


def _gguf_version() -> tuple[_RouteModel, str]:
    """Build one registered GGUF version with two quantization candidates."""
    model = _RouteModel()
    bundle = "s3://nereidforge/models/demo/gguf-v1/"
    model.version = {
        "status": "ready",
        "file_path": bundle + "q4/model-q4.gguf",
        "metadata": {
            "artifact_format": "gguf",
            "artifact_capabilities": ["download", "deploy"],
            "bundle_uri": bundle,
            "primary_file": "q4/model-q4.gguf",
        },
    }
    return model, bundle


def _gguf_version_with_quantizations() -> tuple[_RouteModel, str]:
    """Build the same GGUF version, this time listing every quantization.

    One model directory commonly holds several quantizations, so this is the
    real shape the deploy dialog filters: the version row records one primary
    while the storage listing exposes all of them.
    """
    model, bundle = _gguf_version()
    model.version_files = [
        {"name": "q4/model-q4.gguf", "size": 1024, "uri": bundle + "q4/model-q4.gguf"},
        {"name": "q8/model-q8_0.gguf", "size": 2048, "uri": bundle + "q8/model-q8_0.gguf"},
        {"name": "README.md", "size": 128, "uri": bundle + "README.md"},
        {"name": "config.json", "size": 64, "uri": bundle + "config.json"},
    ]
    return model, bundle


def test_gguf_deploy_enqueues_external_rpc_topology() -> None:
    """GGUF deploy carries the selected object, context, and RPC endpoints."""
    model, bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "cpu_request": "12",
            "memory_request": "48Gi",
            "max_model_len": 16384,
            "llama_cpp_options": {
                "parallel": 8,
                "threads": 12,
                "ubatch_size": 256,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "flash_attn": "off",
                "spec_type": "draft-mtp",
                "spec_draft_n_max": 2,
            },
            "rpc_servers": ["worker-a.lan:50052", "10.0.0.9:50052"],
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["runtime"] == "kserve-llama-cpp-rpc"
    assert "inference-model-server-llama-cpp" in payload["image"]
    assert payload["warnings"] == []
    params = client.app.state.route_db.tasks[0].params
    assert params["model_uri"] == bundle
    assert params["artifact_format"] == "gguf"
    assert params["primary_file"] == "q4/model-q4.gguf"
    assert params["rpc_servers"] == ["worker-a.lan:50052", "10.0.0.9:50052"]
    assert params["max_model_len"] == 16384
    assert params["llama_cpp_options"] == {
        "parallel": 8,
        "threads": 12,
        "ubatch_size": 256,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "flash_attn": "off",
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 2,
    }
    assert params["cpu_request"] == "12"
    assert params["memory_request"] == "48Gi"


def test_gguf_deploy_omitting_the_primary_keeps_the_recorded_one() -> None:
    """Omitting primary_file reproduces pre-feature behavior exactly.

    A version may list several quantizations, so the listing must not silently
    take over the choice: no choice was made, and the version row remains the
    single source. The listing is therefore never consulted on this path.
    """
    model, bundle = _gguf_version()
    model.version_files = [
        {"name": "q4/model-q4.gguf", "size": 1024},
        {"name": "q8/model-q8_0.gguf", "size": 2048},
    ]
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={"gpu": "cpu", "rpc_servers": ["worker-a.lan:50052"]},
    )
    assert response.status_code == 200, response.text
    assert client.app.state.route_db.tasks[0].params["primary_file"] == "q4/model-q4.gguf"
    assert client.app.state.route_db.tasks[0].params["model_uri"] == bundle
    assert model.listed == []


def test_gguf_deploy_accepts_a_listed_quantization_override() -> None:
    """A listed sibling quantization becomes the served primary.

    Switching quantization must not require re-importing the model: the whole
    directory is already mounted, so the request only narrows which entry the
    predictor loads. Both the queued task and the persisted snapshot must carry
    the operator's choice, because either one can outlive the other.
    """
    model, _bundle = _gguf_version_with_quantizations()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "primary_file": "q8/model-q8_0.gguf",
        },
    )
    assert response.status_code == 200, response.text
    # The listing is scoped to this tenant/model/version, never to a path the
    # caller controls.
    assert model.listed == [("default", "model-id", "gguf-v1")]
    task = client.app.state.route_db.tasks[0]
    assert task.params["primary_file"] == "q8/model-q8_0.gguf"
    # The bundle root is unchanged: selecting a file inside it must not redirect
    # serving to a different prefix.
    assert task.params["model_uri"].endswith("gguf-v1/")
    assert task.params["artifact_format"] == "gguf"
    assert model.marked[0]["deploy_request"]["primary_file"] == "q8/model-q8_0.gguf"


def test_gguf_deploy_rejects_an_unsafe_primary_path() -> None:
    """Traversal and absolute paths never reach the storage listing.

    A primary is chosen from an already-registered bundle, so any absolute path,
    leading parent traversal, or backslash separator is a request bug rather
    than something to resolve. Interior traversal is deliberately not listed:
    ``q8/../q4/model-q4.gguf`` normalizes to an in-bundle path, and the listing
    membership check below bounds it just like a literal name would.
    """
    model, _bundle = _gguf_version_with_quantizations()
    client = _client(model, _MemS3())
    for requested in (
        "../model-q8_0.gguf",
        "/etc/passwd",
        "q8\\model-q8_0.gguf",
    ):
        rejected = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={"gpu": "cpu", "rpc_servers": ["worker-a.lan:50052"],
                  "primary_file": requested},
        )
        assert rejected.status_code == 400, requested
        assert "relative artifact path" in rejected.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_gguf_deploy_rejects_a_file_the_version_does_not_list() -> None:
    """The candidate set stays bounded by the version itself.

    Without this check any syntactically valid path would become a deployable
    URI, so serving could be pointed at an object nobody registered.
    """
    model, _bundle = _gguf_version_with_quantizations()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "primary_file": "q4/model-Q4.gguf",
        },
    )
    assert response.status_code == 400, response.text
    assert "is not part of version 'gguf-v1'" in response.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_gguf_deploy_rejects_a_non_primary_file_in_the_version() -> None:
    """A listed file that is not a primary cannot become the served model.

    A model directory routinely carries a converter ``config.json`` and a
    ``README.md``; accepting either would let an operator deploy a metadata file
    as a model, so a listed name must still satisfy the format's primary rule.
    The message names what the format does accept, because "invalid" alone
    leaves an operator guessing.
    """
    model, _bundle = _gguf_version_with_quantizations()
    client = _client(model, _MemS3())
    for requested in ("config.json", "README.md"):
        rejected = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={
                "gpu": "cpu",
                "rpc_servers": ["worker-a.lan:50052"],
                "primary_file": requested,
            },
        )
        assert rejected.status_code == 400, requested
        detail = rejected.json()["detail"]
        assert f"primary_file '{requested}' is not a primary artifact" in detail, detail
        assert "GGUF model accepts *.gguf" in detail, detail

    # A legacy version row without format metadata has no declared format to
    # match, so the residual rule is that the name is a model artifact at all.
    model.version["metadata"].pop("artifact_format")
    legacy = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "primary_file": "README.md",
        },
    )
    assert legacy.status_code == 400, legacy.text
    assert "no artifact format recognizes it as a model" in legacy.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_gguf_deploy_persists_a_deployment_snapshot(monkeypatch) -> None:
    """A deploy records the operator's choices on the version row.

    The queued task alone cannot answer "what did I deploy?": it can be
    cancelled, superseded or pruned, while the version row shares its lifetime
    with the deployment. The snapshot must carry every deployment choice and
    nothing derived from the request itself.
    """
    # Node placement is validated against the live Node list, which a route
    # test has none of; the placement logic is covered by test_gpu_capacity.
    from app.clients import gpu_capacity

    monkeypatch.setattr(gpu_capacity, "validate_cpu_node_placement", lambda _node: None)

    model, bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            # The llama.cpp RPC main predictor is CPU-only: the accelerator is
            # whatever the selected RPC Worker runs, so the request carries cpu.
            "gpu": "cpu",
            "cpu_request": "12",
            "memory_request": "48Gi",
            "max_model_len": 16384,
            "node": "amd-9060xt",
            "llama_cpp_options": {
                "parallel": 8,
                "threads": 12,
                "cache_type_k": "q8_0",
            },
            "rpc_servers": ["worker-a.lan:50052"],
        },
    )
    assert response.status_code == 200, response.text

    snapshot = model.marked[0]["deploy_request"]
    assert snapshot is not None
    assert snapshot["runtime_type"] == "kserve-llama-cpp-rpc"
    assert snapshot["artifact_format"] == "gguf"
    assert snapshot["primary_file"] == "q4/model-q4.gguf"
    assert snapshot["model_uri"] == bundle
    assert snapshot["gpu"] == "cpu"
    assert snapshot["cpu_request"] == "12"
    assert snapshot["memory_request"] == "48Gi"
    assert snapshot["max_model_len"] == 16384
    assert snapshot["node"] == "amd-9060xt"
    assert snapshot["rpc_servers"] == ["worker-a.lan:50052"]
    # Omitted in the request, so the snapshot records the resolved default
    # rather than leaving the field absent.
    assert snapshot["rpc_selection"] == "manual"
    assert snapshot["llama_cpp_options"]["parallel"] == 8

    # Identity belongs on the deployment row, not in the choices snapshot.
    for key in ("tenant", "model_id", "model_name", "version", "service",
                "is_name", "ns", "domain", "created_by"):
        assert key not in snapshot, key


def test_deployment_snapshot_never_persists_the_llama_api_key() -> None:
    """The write-only credential stays in the task, never in the snapshot.

    Version metadata is readable through the version/list GET endpoints and
    prefills the deploy dialog, so a persisted api_key would leak to every
    tenant that can read the model. The queued task keeps the full mapping for
    the worker's manifest generation, so this is a deliberate split, not an
    omission.
    """
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "llama_cpp_options": {"parallel": 4, "api_key": "top-secret"},
        },
    )
    assert response.status_code == 200, response.text

    # The worker still needs the credential.
    assert client.app.state.route_db.tasks[0].params["llama_cpp_options"]["api_key"] == "top-secret"

    snapshot = model.marked[0]["deploy_request"]
    assert "api_key" not in snapshot["llama_cpp_options"]
    assert "top-secret" not in json.dumps(snapshot)


def test_deployed_services_expose_the_snapshot_and_the_live_command(
    monkeypatch,
) -> None:
    """The list carries both what was requested and what is running."""
    model = _RouteModel()
    rows = [{
        "name": "model-llm-v1",
        "namespace": "nereidforge",
        "ready": True,
        "deploy_request": {
            "runtime_type": "kserve-llama-cpp-rpc",
            "gpu": "amd",
            "max_model_len": 16384,
            "llama_cpp_options": {"parallel": 1},
        },
        "live_command": ["/bin/sh", "-c", "exec /app/llama-server"],
    }]
    monkeypatch.setattr(model, "list_deployed", lambda _tenant: rows)
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/deployments")
    assert response.status_code == 200, response.text

    service = response.json()["services"][0]
    assert service["deploy_request"]["gpu"] == "amd"
    assert service["deploy_request"]["max_model_len"] == 16384
    assert service["live_command"][-1] == "exec /app/llama-server"


def test_deployed_service_without_a_snapshot_omits_the_field(
    monkeypatch,
) -> None:
    """Pre-feature deployments must not look like they deployed with no choices.

    An empty object would render as a detail panel full of blanks; a missing
    field lets the UI say the snapshot was never recorded.
    """
    model = _RouteModel()
    monkeypatch.setattr(
        model, "list_deployed",
        lambda _tenant: [{"name": "old-v1", "namespace": "nereidforge"}],
    )
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/deployments")
    assert response.status_code == 200, response.text

    service = response.json()["services"][0]
    assert "deploy_request" not in service
    assert service["live_command"] == []


def test_deploy_request_snapshot_drops_derived_and_secret_keys() -> None:
    """Only the operator's choices survive into the snapshot."""
    from app.services.models import deploy_request_snapshot

    task_params = {
        "tenant": "acme",
        "model_id": "model-id",
        "model_name": "demo",
        "version": "v1",
        "runtime_type": "kserve-vllm",
        "gpu": "nvidia",
        "nodes": ["gpu-a", "gpu-b"],
        "llama_cpp_options": {"parallel": 2},
        "vllm_options": {"dtype": "auto"},
        "source_token_encrypted": "cipher-text",
        "ns": "nereidforge-acme",
    }
    snapshot = deploy_request_snapshot(task_params)

    assert snapshot["runtime_type"] == "kserve-vllm"
    assert snapshot["gpu"] == "nvidia"
    assert snapshot["nodes"] == ["gpu-a", "gpu-b"]
    assert snapshot["llama_cpp_options"] == {"parallel": 2}
    assert snapshot["vllm_options"] == {"dtype": "auto"}
    # Derived placement keys and encrypted credentials must never persist.
    for key in ("tenant", "model_id", "model_name", "version",
                "source_token_encrypted", "ns"):
        assert key not in snapshot, key

    # A missing key is omitted rather than invented as null.
    assert "colocate_predictor" not in snapshot
    # Collections are copied, so mutating the snapshot cannot corrupt the task.
    snapshot["nodes"].append("gpu-c")
    assert task_params["nodes"] == ["gpu-a", "gpu-b"]


def test_predictor_container_command_reads_the_kserve_container() -> None:
    """The live command extractor is defensive about shape and container order."""
    from app.clients.k8s import _predictor_container_command

    isvc = {"spec": {"predictor": {"containers": [
        {"name": "queue", "command": ["/bin/true"]},
        {"name": "kserve-container", "command": ["/bin/sh", "-c", "exec app"]},
    ]}}}
    assert _predictor_container_command(isvc) == ["/bin/sh", "-c", "exec app"]

    # Without the named container the first one is used, matching the rest of
    # the module's container selection.
    assert _predictor_container_command(
        {"spec": {"predictor": {"containers": [{"command": ["a"]}]}}}
    ) == ["a"]

    # A hand-edited or partially provisioned object degrades to empty instead
    # of raising inside the status fan-out.
    for broken in ({}, {"spec": None}, {"spec": {"predictor": {}}},
                   {"spec": {"predictor": {"containers": []}}}):
        assert _predictor_container_command(broken) == []


def test_gguf_deploy_rejects_irrelevant_mtp_draft_length() -> None:
    """A draft length cannot be silently ignored for ngram speculative decoding."""
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "llama_cpp_options": {
                "spec_type": "ngram-simple",
                "spec_draft_n_max": 2,
            },
        },
    )
    assert response.status_code == 400
    assert "spec_draft_n_max" in response.json()["detail"]

    for invalid_options in (
        {"parallel": 0},
        {"threads": 65},
        {"cache_type_k": "q4_0 --evil"},
        {"unknown_flag": "value"},
    ):
        invalid = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={
                "gpu": "cpu",
                "rpc_servers": ["worker-a.lan:50052"],
                "llama_cpp_options": invalid_options,
            },
        )
        assert invalid.status_code == 422, invalid.text
    assert client.app.state.route_db.tasks == []


def test_gguf_deploy_accepts_external_drafter_spec() -> None:
    """A complete draft-dflash2 request carries the drafter file and knobs."""
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "llama_cpp_options": {
                "spec_type": "draft-dflash2",
                "spec_draft_model_file": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "spec_draft_n_max": 15,
                "spec_draft_ngl": 999,
                "spec_draft_cache_type_k": "q4_0",
            },
        },
    )
    assert response.status_code == 200, response.text
    params = client.app.state.route_db.tasks[0].params
    assert params["llama_cpp_options"] == {
        "spec_type": "draft-dflash2",
        "spec_draft_model_file": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "spec_draft_n_max": 15,
        "spec_draft_ngl": 999,
        "spec_draft_cache_type_k": "q4_0",
    }


def test_gguf_deploy_accepts_spec_type_array_and_comma_string() -> None:
    """Both API input shapes canonicalize to the same comma-list task value."""
    for spec_type in (
        ["ngram-mod", "ngram-map-k4v"],
        "ngram-mod,ngram-map-k4v",
    ):
        model, _bundle = _gguf_version()
        client = _client(model, _MemS3())
        response = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={
                "gpu": "cpu",
                "rpc_servers": ["worker-a.lan:50052"],
                "llama_cpp_options": {
                    "spec_type": spec_type,
                    "spec_ngram_mod_n_match": 24,
                },
            },
        )
        assert response.status_code == 200, response.text
        params = client.app.state.route_db.tasks[-1].params
        assert params["llama_cpp_options"] == {
            "spec_type": "ngram-mod,ngram-map-k4v",
            "spec_ngram_mod_n_match": 24,
        }


def test_gguf_deploy_rejects_spec_contract_violations() -> None:
    """Cross-type draft/ngram rules fail with 400 before any task is queued."""
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    cases = [
        # External drafters require their companion GGUF.
        ({"spec_type": "draft-dflash2"}, "spec_draft_model_file is required"),
        # DFlash-family members share one runtime draft context.
        (
            {"spec_type": ["draft-dflash", "draft-dflash2"]},
            "cannot be combined",
        ),
        # draft-mtp never takes a drafter file.
        (
            {"spec_type": "draft-mtp", "spec_draft_model_file": "a.gguf"},
            "applies only",
        ),
        # ngram modes never take draft-model options.
        (
            {"spec_type": "ngram-simple", "spec_draft_ngl": 5},
            "applies only",
        ),
        # Wrong-mode ngram knobs.
        (
            {"spec_type": "ngram-mod", "spec_ngram_simple_size_n": 8},
            "spec_ngram_simple_size_n",
        ),
        # Reversed mod window.
        (
            {"spec_type": "ngram-mod", "spec_ngram_mod_n_min": 64,
             "spec_ngram_mod_n_max": 32},
            "must not exceed",
        ),
        # Traversal in the drafter filename.
        (
            {"spec_type": "draft-dflash2", "spec_draft_model_file": "../evil.gguf"},
            "plain filename",
        ),
        # Non-.gguf extension.
        (
            {"spec_type": "draft-dflash2", "spec_draft_model_file": "model.bin"},
            ".gguf",
        ),
    ]
    for options, expected in cases:
        response = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={
                "gpu": "cpu",
                "rpc_servers": ["worker-a.lan:50052"],
                "llama_cpp_options": options,
            },
        )
        assert response.status_code == 400, (options, response.text)
        assert expected in response.json()["detail"], (options, response.text)
    # Out-of-range integers are rejected by request validation before the
    # service layer runs, so the API answers 422 instead of 400.
    for options in (
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a.gguf",
         "spec_draft_ngl": 1000},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a.gguf",
         "spec_draft_n_max": 17},
    ):
        response = client.post(
            "/api/v1/models/demo/versions/gguf-v1/deploy",
            json={
                "gpu": "cpu",
                "rpc_servers": ["worker-a.lan:50052"],
                "llama_cpp_options": options,
            },
        )
        assert response.status_code == 422, (options, response.text)
    assert client.app.state.route_db.tasks == []


def test_gguf_deploy_carries_candidate_nodes(monkeypatch) -> None:
    """Multiple candidate nodes reach the deploy task in canonical order."""
    monkeypatch.setattr(
        "app.clients.gpu_capacity.validate_cpu_node_placement",
        lambda _node: None,
    )
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
            "rpc_servers": ["worker-a.lan:50052"],
            "nodes": ["nuc", "amd-9060xt"],
        },
    )
    assert response.status_code == 200, response.text
    params = client.app.state.route_db.tasks[0].params
    assert params["node"] == ""
    assert params["nodes"] == ["amd-9060xt", "nuc"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rpc_servers": []}, "at least one"),
        ({"rpc_servers": ["http://worker:50052"]}, "invalid RPC"),
        ({"gpu": "nvidia"}, "CPU-only"),
        ({"node": "Bad Node"}, "node must be a valid Kubernetes node name"),
        ({"node": "nuc", "nodes": ["amd-9060xt"]}, "mutually exclusive"),
        ({"nodes": ["Bad Node"]}, "must be a valid Kubernetes name"),
        ({"colocate_predictor": True, "node": "nuc"}, "cannot be combined"),
        ({"rpc_worker_nodes": ["nuc"]}, "only when rpc_selection is auto"),
        ({"colocate_predictor": True}, "node metadata"),
        ({"gpu_count": 2}, "does not request GPUs"),
        ({"tensor_parallel_size": 2}, "tensor_parallel_size"),
        ({"runtime_type": "kserve-vllm"}, "GGUF artifacts require"),
    ],
)
def test_gguf_deploy_rejects_invalid_runtime_and_rpc_before_enqueue(
    changes: dict, message: str,
) -> None:
    """Invalid RPC/GPU/TP/artifact combinations never create a task."""
    model, _bundle = _gguf_version()
    client = _client(model, _MemS3())
    payload = {
        "gpu": "cpu",
        "rpc_servers": ["worker:50052"],
        **changes,
    }
    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy", json=payload,
    )
    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    assert client.app.state.route_db.tasks == []


def test_gguf_status_and_openapi_include_openai_and_rpc_contract() -> None:
    """GGUF gets OpenAI discovery and the deploy schema exposes RPC endpoints."""
    model, _bundle = _gguf_version()
    model.version["metadata"]["deploy_status"] = "deploying"
    client = _client(model, _MemS3())
    response = client.get("/api/v1/models/demo/versions/gguf-v1/serving")
    assert response.status_code == 200, response.text
    assert response.json()["openai_model"] == "model"
    assert response.json()["openai_cluster_url"].endswith("/v1")

    schema = client.app.openapi()
    deploy = schema["paths"][
        "/api/v1/models/{model_name}/versions/{version}/deploy"
    ]["post"]
    assert deploy["operationId"] == "deployModelVersion"
    request_ref = deploy["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    properties = schema["components"]["schemas"][request_ref.rsplit("/", 1)[-1]]["properties"]
    assert "rpc_servers" in properties
    assert "rpc_selection" in properties
    assert "node" in properties


def _hf_import_snapshot():
    """Return one valid remote HF inventory for route tests."""
    from app.services.model_import import ImportFile, ImportSnapshot

    return ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        requested_revision="main",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=100),
            ImportFile(path="model.safetensors", size=200),
        ],
    )


def test_model_import_preview_returns_resolved_revision_and_manifest(monkeypatch) -> None:
    """Preview uses the same typed artifact manifest as registration."""
    model = _RouteModel()
    client = _client(model, _MemS3())
    monkeypatch.setattr(
        "app.services.model_import.list_import_snapshot",
        lambda **_kwargs: _hf_import_snapshot(),
    )
    response = client.post(
        "/api/v1/models/demo/version-imports/preview",
        json={
            "source": "huggingface",
            "repo_id": "owner/demo",
            "revision": "main",
            "token": "hf_secret",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["resolved_revision"] == "abc123"
    assert payload["primary_file"] == "config.json"
    assert payload["artifact_format"] == "huggingface"
    assert payload["file_count"] == 2
    assert payload["total_bytes"] == 300
    assert all("token" not in item for item in payload["files"])


def test_model_import_ambiguous_primary_returns_safe_candidates(monkeypatch) -> None:
    """A failed GGUF preview still gives the UI exact paths for an explicit retry."""
    from app.services.model_import import ImportFile, ImportSnapshot

    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc123",
        files=[
            ImportFile(path="q8/model-q8.gguf", size=200),
            ImportFile(path="q4/model-q4.gguf", size=100),
        ],
    )
    monkeypatch.setattr(
        "app.services.model_import.list_import_snapshot",
        lambda **_kwargs: snapshot,
    )
    client = _client(_RouteModel(), _MemS3())
    response = client.post(
        "/api/v1/models/demo/version-imports/preview",
        json={"source": "huggingface", "repo_id": "owner/demo"},
    )
    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": "multiple primary artifacts found; set primary_file explicitly",
        "primary_candidates": ["q4/model-q4.gguf", "q8/model-q8.gguf"],
    }


def test_model_import_create_enqueues_with_encrypted_one_time_token(monkeypatch) -> None:
    """The 202 response and task params never expose the raw Hub token."""
    monkeypatch.setattr(config.auth, "jwt_secret", "route-test-secret")
    monkeypatch.setattr(
        "app.services.model_import.list_import_snapshot",
        lambda **_kwargs: _hf_import_snapshot(),
    )
    model = _RouteModel()
    client = _client(model, _MemS3())
    response = client.post(
        "/api/v1/models/demo/version-imports",
        json={
            "source": "huggingface",
            "repo_id": "owner/demo",
            "revision": "abc123",
            "token": "hf_secret",
            "version": "imported-v1",
            "description": "imported",
        },
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "pending"
    assert body["resolved_revision"] == "abc123"
    task = client.app.state.route_db.tasks[0]
    assert task.type == "model_import"
    assert task.params["resolved_revision"] == "abc123"
    assert task.params["primary_file"] == "config.json"
    assert task.params["bundle_uri"].endswith(f"/imports/{task.id}/")
    assert task.params["source_token_encrypted"].startswith("v1:")
    assert "hf_secret" not in json.dumps(task.params)

    from app.services.dataset import _async_task_dict

    public = _async_task_dict(task)
    assert public["params"]["source_token_encrypted"] == "***"


def test_model_import_preview_skips_the_whole_tree_byte_budget(monkeypatch) -> None:
    """Preview must inventory oversized repos so the UI can offer file checkboxes."""
    captured: dict = {}

    def fake_list(**kwargs):
        """Record preview service flags and return the standard inventory."""
        captured.update(kwargs)
        return _hf_import_snapshot()

    monkeypatch.setattr(
        "app.services.model_import.list_import_snapshot", fake_list,
    )
    client = _client(_RouteModel(), _MemS3())
    response = client.post(
        "/api/v1/models/demo/version-imports/preview",
        json={"source": "huggingface", "repo_id": "owner/demo"},
    )
    assert response.status_code == 200, response.text
    assert captured["enforce_byte_limit"] is False


def test_model_import_create_persists_the_selected_file_subset(monkeypatch) -> None:
    """Create forwards selection and stores the normalized, re-validated subset."""
    from app.services.model_import import (
        ImportFile,
        ImportSnapshot,
        restrict_snapshot_to_selection,
    )

    full = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        requested_revision="main",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=100),
            ImportFile(path="model.safetensors", size=200),
            ImportFile(path="extra/unused-quant.gguf", size=999),
        ],
    )
    captured: dict = {}

    def fake_list(**kwargs):
        """Emulate the real service filtering against the fresh full listing."""
        captured.update(kwargs)
        return restrict_snapshot_to_selection(full, kwargs.get("selected_files"))

    monkeypatch.setattr(
        "app.services.model_import.list_import_snapshot", fake_list,
    )
    client = _client(_RouteModel(), _MemS3())
    response = client.post(
        "/api/v1/models/demo/version-imports",
        json={
            "source": "huggingface",
            "repo_id": "owner/demo",
            "revision": "abc123",
            "version": "selected-v1",
            "selected_files": ["config.json", "model.safetensors"],
        },
    )
    assert response.status_code == 202, response.text
    assert captured["selected_files"] == ["config.json", "model.safetensors"]
    task = client.app.state.route_db.tasks[0]
    assert task.params["selected_files"] == ["config.json", "model.safetensors"]
    assert task.params["file_count"] == 2
    assert task.params["total_bytes"] == 300
    assert task.params["primary_file"] == "config.json"


def test_model_import_create_rejects_a_path_absent_from_the_revision(monkeypatch) -> None:
    """A stale/typo selected path yields 400 instead of a partial import."""
    from app.services import model_import

    monkeypatch.setattr(
        model_import, "_huggingface_snapshot", lambda *_a, **_k: _hf_import_snapshot(),
    )
    client = _client(_RouteModel(), _MemS3())
    response = client.post(
        "/api/v1/models/demo/version-imports",
        json={
            "source": "huggingface",
            "repo_id": "owner/demo",
            "revision": "abc123",
            "version": "v1",
            "selected_files": ["weights/deleted-last-release.gguf"],
        },
    )
    assert response.status_code == 400, response.text
    assert "not present in the resolved revision" in response.json()["detail"]


def test_model_import_routes_have_typed_openapi_contract() -> None:
    """Both import operations and their write-only token are present in OpenAPI."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    schema = app.openapi()
    preview = schema["paths"]["/api/v1/models/{model_name}/version-imports/preview"]["post"]
    create = schema["paths"]["/api/v1/models/{model_name}/version-imports"]["post"]
    assert preview["operationId"] == "previewModelVersionImport"
    assert create["operationId"] == "createModelVersionImport"
    assert create["responses"]["202"]
    token = schema["components"]["schemas"]["ModelImportCreateRequest"]["properties"]["token"]
    assert token.get("writeOnly") is True
