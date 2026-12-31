# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for Hub/S3 repository discovery and import validation."""

from __future__ import annotations

import hashlib
import types
from datetime import datetime

import httpx
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.clients.s3 import SeaweedFSClient
from app.core.config import config
from app.models.orm import AsyncTask
from app.services import model_import
from app.services.dataset import AsyncTaskCancelled, DatasetService
from app.services.model_import import (
    ImportFile,
    ImportSnapshot,
    ModelImportError,
    decrypt_source_token,
    download_import_file,
    encrypt_source_token,
    list_import_snapshot,
    normalize_repo_id,
    normalize_revision,
)
from app.services.model_upload import (
    ArtifactUploadError,
    prepare_artifact_manifest,
)
from app.services.project import ProjectService
from app.worker import Worker


def test_repository_coordinates_reject_urls_and_path_traversal() -> None:
    """Only provider-native owner/name and safe revision selectors are accepted."""
    assert normalize_repo_id("owner/model") == "owner/model"
    assert normalize_revision("feature/llm-v1") == "feature/llm-v1"
    for bad in ("https://huggingface.co/owner/model", "owner", "../owner/model"):
        with pytest.raises(ModelImportError):
            normalize_repo_id(bad)
    for bad in ("../main", "main?x=1", "main#fragment", "a//b"):
        with pytest.raises(ModelImportError):
            normalize_revision(bad)


def test_provider_json_response_uses_explicit_close(monkeypatch) -> None:
    """A real httpx.Response cannot enter a with block but must still be closed."""
    response = httpx.Response(200, json={"ok": True})
    closed: list[bool] = []
    original_close = response.close

    def tracked_close() -> None:
        """Record deterministic caller ownership before closing the response."""
        closed.append(True)
        original_close()

    monkeypatch.setattr(response, "close", tracked_close)
    monkeypatch.setattr(
        model_import, "_open_provider_url", lambda *_args, **_kwargs: response,
    )

    payload, links = model_import._request_json(
        "https://www.modelscope.cn/api/v1/models/o/m",
        source="modelscope",
        base="https://www.modelscope.cn",
        token="",
    )

    assert payload == {"ok": True}
    assert links == {}
    assert closed == [True]


def test_provider_download_response_uses_explicit_close(monkeypatch, tmp_path) -> None:
    """Streaming downloads close an httpx.Response that has no context manager."""
    response = httpx.Response(200, content=b"abc")
    closed: list[bool] = []
    original_close = response.close

    def tracked_close() -> None:
        """Record deterministic caller ownership before closing the stream."""
        closed.append(True)
        original_close()

    monkeypatch.setattr(response, "close", tracked_close)
    monkeypatch.setattr(
        model_import, "_open_provider_url", lambda *_args, **_kwargs: response,
    )
    destination = tmp_path / "payload"

    size = download_import_file(
        ImportFile(path="config.json", size=3),
        source="huggingface",
        repo_id="o/m",
        revision="a" * 40,
        token="",
        destination=str(destination),
    )

    assert size == 3
    assert destination.read_bytes() == b"abc"
    assert closed == [True]


def test_huggingface_listing_resolves_sha_and_follows_link_pagination(monkeypatch) -> None:
    """Tree pages are combined and every object is anchored to the resolved SHA."""
    calls: list[str] = []

    def fake_json(url, *, source, base, token):
        """Return repository metadata followed by two tree pages."""
        calls.append(url)
        assert token == "secret"
        if "/tree/" not in url:
            return {"sha": "abc123"}, {}
        if "page=2" not in url:
            return [
                {"type": "file", "path": "./config.json", "size": 100},
                {"type": "directory", "path": "weights"},
            ], {"next": {"url": "https://huggingface.co/api/models/o/m/tree/abc123?page=2"}}
        return [{
            "type": "file",
            "path": "weights/model.safetensors",
            "size": 12_000_000_000,
            "lfs": {"oid": "a" * 64, "size": 12_000_000_000},
        }], {}

    monkeypatch.setattr(model_import, "_request_json", fake_json)
    snapshot = list_import_snapshot(
        source="huggingface", repo_id="o/m", token="secret",
    )

    assert snapshot.resolved_revision == "abc123"
    assert [item.path for item in snapshot.files] == [
        "config.json", "weights/model.safetensors",
    ]
    assert snapshot.files[1].sha256 == "a" * 64
    assert snapshot.total_bytes == 12_000_000_100
    assert len(calls) == 3


def test_huggingface_file_cap_stops_before_manifest_registration(monkeypatch) -> None:
    """The model-version file limit applies to remote repository listings."""
    def fake_json(url, **_kwargs):
        """Return repository metadata or an over-limit tree page."""
        if "/tree/" not in url:
            return {"sha": "abc"}, {}
        return [
            {"type": "file", "path": f"f{i}.bin", "size": 1}
            for i in range(3)
        ], {}

    monkeypatch.setattr(model_import, "_request_json", fake_json)
    with pytest.raises(ModelImportError, match="more than 2 files"):
        list_import_snapshot(
            source="huggingface", repo_id="o/m", max_files=2,
        )


def test_modelscope_resolves_branch_and_reads_legacy_file_entries(monkeypatch) -> None:
    """ModelScope branch names are resolved through RevisionMap before listing."""
    def fake_json(url, *, source, base, token):
        """Serve metadata, revisions, and the legacy blob listing."""
        if url.endswith("/revisions"):
            payload = {"Code": 200, "Success": True, "Data": {"RevisionMap": {
                "Branches": [{"Revision": "master", "Sha": "sha-master"}],
                "Tags": [{"Revision": "v1", "Sha": "sha-tag"}],
            }}}
        elif "/repo/files?" in url:
            assert "Revision=sha-master" in url
            payload = {"Code": 200, "Success": True, "Data": {"Files": [
                {"Type": "tree", "Path": "weights"},
                {"Type": "blob", "Path": "config.json", "Size": 10},
                {"Type": "blob", "Path": "weights/model.gguf", "Size": 20},
            ]}}
        else:
            payload = {"Code": 200, "Success": True, "Data": {"Revision": "master"}}
        return payload, {}

    monkeypatch.setattr(model_import, "_request_json", fake_json)
    snapshot = list_import_snapshot(source="modelscope", repo_id="o/m")
    assert snapshot.resolved_revision == "sha-master"
    assert [item.path for item in snapshot.files] == ["config.json", "weights/model.gguf"]


def test_modelscope_silent_truncation_fails_closed(monkeypatch) -> None:
    """A 3000-entry response is never interpreted as a complete repository."""
    entries = [{"Type": "blob", "Path": f"f{i}", "Size": 1} for i in range(3000)]

    def fake_json(url, **_kwargs):
        """Return the truncation-size page for every ModelScope request."""
        if "/revisions" in url:
            payload = {"Code": 200, "Data": {"RevisionMap": {
                "Branches": [{"Revision": "master", "Sha": "sha"}],
            }}}
        elif "/repo/files?" in url:
            payload = {"Code": 200, "Success": True, "Data": {"Files": entries}}
        else:
            payload = {"Code": 200, "Data": {"Revision": "master"}}
        return payload, {}

    monkeypatch.setattr(model_import, "_request_json", fake_json)
    with pytest.raises(ModelImportError, match="3000-entry"):
        list_import_snapshot(source="modelscope", repo_id="o/m")


class _ImportS3Client:
    """Emulate the paginated S3 list and object download operations."""

    def __init__(self, contents: list[dict]) -> None:
        self.contents = contents
        self.downloads: list[str] = []

    def list_objects_v2(self, **kwargs):
        """Return all fixture objects matching the requested key prefix."""
        prefix = kwargs["Prefix"]
        return {
            "Contents": [
                item for item in self.contents
                if item["Key"] == prefix or item["Key"].startswith(
                    prefix if prefix.endswith("/") else prefix + "/"
                )
            ],
            "IsTruncated": False,
        }

    def download_fileobj(self, bucket, key, output) -> None:
        """Write a deterministic payload and record the requested object."""
        self.downloads.append(key)
        output.write(b"abc")


def test_s3_import_lists_exact_object_and_children_without_prefix_siblings(monkeypatch) -> None:
    """S3 enumeration does not accidentally import ``v1-other`` keys."""
    monkeypatch.setattr(config.storage, "bucket", "nereidforge")
    client = _ImportS3Client([
        {"Key": "models/demo/v1/config.json", "Size": 10},
        {"Key": "models/demo/v1/weights/model.safetensors", "Size": 20},
        {"Key": "models/demo/v1-other/leak.safetensors", "Size": 30},
    ])
    s3 = types.SimpleNamespace(client=client)
    snapshot = list_import_snapshot(
        source="s3",
        source_uri="s3://nereidforge/models/demo/v1/",
        s3=s3,
    )
    assert [item.path for item in snapshot.files] == [
        "config.json", "weights/model.safetensors",
    ]
    assert all(item.source_uri.startswith("s3://nereidforge/") for item in snapshot.files)

    with pytest.raises(ModelImportError, match="bucket"):
        list_import_snapshot(
            source="s3", source_uri="s3://external/prefix/", s3=s3,
        )


def test_import_manifest_reuses_hf_and_gguf_primary_selection() -> None:
    """Remote sources cannot bypass upload format validation or explicit primary choice."""
    with pytest.raises(ArtifactUploadError, match="weights file"):
        prepare_artifact_manifest([("config.json", 10)])

    with pytest.raises(ArtifactUploadError, match="multiple primary"):
        prepare_artifact_manifest([
            ("q8/model.gguf", 100), ("q4/model.gguf", 50),
        ])
    prepared = prepare_artifact_manifest(
        [("q8/model.gguf", 100), ("q4/model.gguf", 50)],
        {"primary_file": "q4/model.gguf"},
    )
    assert prepared.primary_path == "q4/model.gguf"
    assert prepared.format_id == "gguf"
    assert prepared.size_bytes == 150


def test_source_token_encrypted_and_round_trips(monkeypatch) -> None:
    """A raw Hub token is never placed in asynchronous task parameters."""
    monkeypatch.setattr(config.auth, "jwt_secret", "test-jwt-secret")
    encrypted = encrypt_source_token("hf_private_token")
    assert encrypted.startswith("v1:")
    assert "hf_private_token" not in encrypted
    assert decrypt_source_token(encrypted) == "hf_private_token"
    with pytest.raises(ModelImportError):
        decrypt_source_token("v1:not-valid")


def test_s3_download_verifies_size_and_sha256(tmp_path) -> None:
    """A changed source object is rejected before the version can be registered."""
    digest = hashlib.sha256(b"abc").hexdigest()
    client = _ImportS3Client([])
    s3 = types.SimpleNamespace(client=client)
    item = ImportFile(
        path="model.gguf",
        size=3,
        sha256=digest,
        source_uri="s3://nereidforge/models/source/model.gguf",
    )
    destination = str(tmp_path / "model.gguf")
    download_import_file(
        item, source="s3", repo_id="", revision="", token="",
        destination=destination, s3=s3,
    )
    assert client.downloads == ["models/source/model.gguf"]

    item.sha256 = "0" * 64
    with pytest.raises(ModelImportError, match="SHA-256 mismatch"):
        download_import_file(
            item, source="s3", repo_id="", revision="", token="",
            destination=destination, s3=s3,
        )


def test_remote_import_byte_budget_covers_advertised_and_unknown_sizes(
    monkeypatch, tmp_path,
) -> None:
    """A total listing cap and a streaming per-object remainder both fail closed."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc",
        files=[ImportFile(path="model.safetensors", size=11)],
    )
    monkeypatch.setattr(
        model_import, "_huggingface_snapshot", lambda *_args: snapshot,
    )
    with pytest.raises(ModelImportError, match="10-byte import limit"):
        list_import_snapshot(
            source="huggingface", repo_id="owner/demo", max_bytes=10,
        )

    client = _ImportS3Client([])
    item = ImportFile(
        path="model.gguf", size=0,
        source_uri="s3://nereidforge/models/source/model.gguf",
    )
    with pytest.raises(ModelImportError, match="import budget"):
        download_import_file(
            item, source="s3", repo_id="", revision="", token="",
            destination=str(tmp_path / "bounded.gguf"),
            s3=types.SimpleNamespace(client=client), max_bytes=2,
        )


def test_preview_bypasses_total_byte_limit_but_create_checks_selected_subset(
    monkeypatch,
) -> None:
    """Oversized whole repos are listable; only the chosen subset is budgeted."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc",
        files=[
            ImportFile(path="config.json", size=100),
            ImportFile(path="weights/big-a.gguf", size=20 * 1024**3),
            ImportFile(path="weights/big-b.gguf", size=20 * 1024**3),
        ],
    )
    monkeypatch.setattr(model_import, "_huggingface_snapshot", lambda *_args: snapshot)

    # Preview-style listing ignores the whole-tree byte ceiling so the UI can
    # render checkboxes for a repository larger than model_import_max_bytes.
    preview = list_import_snapshot(
        source="huggingface", repo_id="owner/demo",
        enforce_byte_limit=False, max_bytes=10,
    )
    assert [item.path for item in preview.files] == [
        "config.json", "weights/big-a.gguf", "weights/big-b.gguf",
    ]

    # A small explicit subset fits a tight budget and is returned unchanged.
    selected = list_import_snapshot(
        source="huggingface", repo_id="owner/demo",
        selected_files=["config.json"], max_bytes=1000,
    )
    assert [item.path for item in selected.files] == ["config.json"]

    # Selecting an oversized weight still trips the subset byte check.
    with pytest.raises(ModelImportError, match="1000-byte import limit"):
        list_import_snapshot(
            source="huggingface", repo_id="owner/demo",
            selected_files=["weights/big-a.gguf"], max_bytes=1000,
        )


def test_selected_files_must_be_non_empty_and_match_the_resolved_listing(
    monkeypatch,
) -> None:
    """An empty selection or stale/unknown path fails closed with a clear error."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc",
        files=[ImportFile(path="config.json", size=1)],
    )
    monkeypatch.setattr(model_import, "_huggingface_snapshot", lambda *_args: snapshot)

    with pytest.raises(ModelImportError, match="at least one file"):
        list_import_snapshot(
            source="huggingface", repo_id="owner/demo", selected_files=[],
        )
    with pytest.raises(ModelImportError, match="not present in the resolved revision"):
        list_import_snapshot(
            source="huggingface", repo_id="owner/demo",
            selected_files=["weights/deleted-last-release.gguf"],
        )


def test_worker_import_forwards_selected_files_to_the_fresh_listing(
    monkeypatch,
) -> None:
    """The persisted selection is re-validated against the re-listed revision."""
    captured: dict = {}

    def fake_list(**kwargs):
        """Capture worker list arguments and stop before any download."""
        captured.update(kwargs)
        raise RuntimeError("stop-after-list")

    monkeypatch.setattr(model_import, "list_import_snapshot", fake_list)
    worker = types.SimpleNamespace(
        dataset=types.SimpleNamespace(set_async_task_progress=lambda *_a: None),
        s3=object(),
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "v1",
        "source": "huggingface",
        "repo_id": "owner/demo",
        "resolved_revision": "abc123",
        "bundle_uri": "s3://nereidforge/models/model-id/imports/task-1/",
        "selected_files": ["config.json", "model.gguf"],
    }
    with pytest.raises(RuntimeError, match="stop-after-list"):
        Worker._import_model(
            worker, types.SimpleNamespace(id="task-1", created_by="tester"), params,
        )
    assert captured["selected_files"] == ["config.json", "model.gguf"]


def test_modelscope_rejects_unresolved_non_sha_revision(monkeypatch) -> None:
    """An unknown branch name is not recorded as an immutable resolved revision."""
    def fake_json(url, **_kwargs):
        """Return an empty revision map for the unknown requested branch."""
        if url.endswith("/revisions"):
            payload = {"Code": 200, "Data": {"RevisionMap": {
                "Branches": [], "Tags": [],
            }}}
        else:
            payload = {"Code": 200, "Data": {"Revision": "master"}}
        return payload, {}

    monkeypatch.setattr(model_import, "_request_json", fake_json)
    with pytest.raises(ModelImportError, match="not a known branch/tag"):
        list_import_snapshot(
            source="modelscope", repo_id="o/m", revision="feature/not-listed",
        )


def test_public_snapshot_preview_omits_s3_source_uris() -> None:
    """Preview DTOs expose relative paths, not storage internals or credentials."""
    snapshot = ImportSnapshot(
        source="s3",
        files=[ImportFile(path="model.gguf", size=3, source_uri="s3://secret-bucket/key")],
    )
    assert snapshot.files[0].preview_dict() == {
        "path": "model.gguf", "size": 3, "sha256": "",
    }


def test_worker_import_uploads_unique_bundle_and_registers_only_after_download(
    monkeypatch,
) -> None:
    """The worker verifies every object before create_version and records provenance."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        requested_revision="main",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=7),
            ImportFile(path="model.safetensors", size=7),
        ],
    )
    monkeypatch.setattr(
        model_import, "list_import_snapshot", lambda **_kwargs: snapshot,
    )

    def fake_download(_item, *, destination, **_kwargs):
        """Write a seekable payload for the S3 upload step."""
        with open(destination, "wb") as output:
            output.write(b"payload")
        return 7

    monkeypatch.setattr(model_import, "download_import_file", fake_download)
    monkeypatch.setattr(model_import, "decrypt_source_token", lambda _value: "secret")

    class _Dataset:
        """Track task completion and sensitive-parameter cleanup."""

        def __init__(self) -> None:
            self.completed = False
            self.merged = {}

        def set_async_task_progress(self, *_args) -> None:
            """Accept progress."""

        def merge_async_task_params(self, _id, values) -> None:
            """Retain non-secret bundle metadata for task polling."""
            self.merged.update(values)

        def complete_async_task(self, _id) -> None:
            """Mark successful completion."""
            self.completed = True

    class _Models:
        """Capture version registration and hub best-effort calls."""

        def __init__(self) -> None:
            self.args = None
            self.hub = None

        def create_version(self, *args):
            """Return a stable version id after all uploads finish."""
            self.args = args
            return {"id": "mv-imported"}

        def register_to_hub(self, *args) -> None:
            """Record the optional hub registration call."""
            self.hub = args

    class _S3:
        """Store uploaded object names and contents in memory."""

        def __init__(self) -> None:
            self.objects = {}

        def upload_fileobj(self, filer, stream) -> None:
            """Capture one uploaded object."""
            self.objects[filer] = stream.read()

        def delete_object(self, filer) -> None:
            """Remove a failed task's object if cleanup is exercised."""
            self.objects.pop(filer, None)

    dataset = _Dataset()
    models = _Models()
    s3 = _S3()
    worker = types.SimpleNamespace(
        dataset=dataset,
        models=models,
        s3=s3,
        _task_cancelled=lambda _task_id: False,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "model_name": "demo",
        "version": "imported-v1",
        "description": "",
        "source": "huggingface",
        "repo_id": "owner/demo",
        "resolved_revision": "abc123",
        "bundle_uri": "s3://nereidforge/models/model-id/imports/task-1/",
        "source_token_encrypted": "v1:test-token-handoff",
        "primary_file": "config.json",
        "artifact_format": "huggingface",
        "metadata": {},
    }

    Worker._import_model(
        worker, types.SimpleNamespace(id="task-1", created_by="tester"), params,
    )

    assert len(s3.objects) == 2
    assert all(value == b"payload" for value in s3.objects.values())
    assert models.args is not None
    tenant, model_id, version, _desc, file_path, size, metadata, user = models.args
    assert (tenant, model_id, version, size, user) == (
        "default", "model-id", "imported-v1", 14, "tester",
    )
    assert file_path.endswith("/config.json")
    assert metadata["bundle_uri"] == params["bundle_uri"]
    assert metadata["import_source"]["resolved_revision"] == "abc123"
    assert dataset.completed is True
    assert dataset.merged["version_id"] == "mv-imported"
    assert models.hub is not None


def test_failed_worker_import_deletes_only_the_exact_task_prefix(monkeypatch) -> None:
    """A late failure removes every uploaded task object and never registers a version."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=1),
            ImportFile(path="model-00001.safetensors", size=1),
            ImportFile(path="model-00002.safetensors", size=1),
        ],
    )
    monkeypatch.setattr(
        model_import, "list_import_snapshot", lambda **_kwargs: snapshot,
    )

    def fail_third_download(item, *, destination, **_kwargs):
        """Write two payloads and fail before the final weight is uploaded."""
        if item.path == "model-00002.safetensors":
            raise RuntimeError("download interrupted")
        with open(destination, "wb") as output:
            output.write(b"x")
        return 1

    monkeypatch.setattr(model_import, "download_import_file", fail_third_download)
    deleted: list[str] = []
    uploaded: list[str] = []
    registrations: list[tuple] = []

    class _S3:
        """Record uploads and recursive cleanup without a real object store."""

        def upload_fileobj(self, filer, _stream) -> None:
            """Accept each completed file."""
            uploaded.append(filer)

        def delete_prefix(self, prefix) -> None:
            """Record the exact cleanup prefix."""
            deleted.append(prefix)

    worker = types.SimpleNamespace(
        dataset=types.SimpleNamespace(
            set_async_task_progress=lambda *_args: None,
        ),
        models=types.SimpleNamespace(
            create_version=lambda *args: registrations.append(args),
        ),
        s3=_S3(),
        _task_cancelled=lambda _task_id: False,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "v1",
        "source": "huggingface",
        "repo_id": "owner/demo",
        "resolved_revision": "abc123",
        "bundle_uri": "s3://nereidforge/models/model-id/imports/task-fail/",
        "primary_file": "config.json",
        "artifact_format": "huggingface",
        "metadata": {},
    }

    with pytest.raises(RuntimeError, match="download interrupted"):
        Worker._import_model(
            worker, types.SimpleNamespace(id="task-fail", created_by="tester"), params,
        )

    assert len(uploaded) == 2
    assert all("/imports/task-fail/" in path for path in uploaded)
    assert deleted == [params["bundle_uri"]]
    assert registrations == []


def test_cancelled_worker_import_cleans_partial_bundle_without_registration(
    monkeypatch,
) -> None:
    """Cancellation between files follows the same task-prefix cleanup boundary."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=1),
            ImportFile(path="model.safetensors", size=1),
        ],
    )
    monkeypatch.setattr(model_import, "list_import_snapshot", lambda **_kwargs: snapshot)

    def fake_download(_item, *, destination, **_kwargs):
        """Create a complete temporary payload for the first upload."""
        with open(destination, "wb") as output:
            output.write(b"x")
        return 1

    monkeypatch.setattr(model_import, "download_import_file", fake_download)
    checks = 0
    deleted: list[str] = []
    registrations: list[tuple] = []

    def cancelled(_task_id: str) -> bool:
        """Allow the first file and cancel before the second."""
        nonlocal checks
        checks += 1
        return checks > 1

    class _S3:
        """Record the one completed upload and recursive cleanup."""

        def __init__(self) -> None:
            self.uploads = 0

        def upload_fileobj(self, _filer, _stream) -> None:
            """Count the uploaded object."""
            self.uploads += 1

        def delete_prefix(self, prefix) -> None:
            """Record cleanup."""
            deleted.append(prefix)

    s3 = _S3()
    worker = types.SimpleNamespace(
        dataset=types.SimpleNamespace(set_async_task_progress=lambda *_args: None),
        models=types.SimpleNamespace(
            create_version=lambda *args: registrations.append(args),
        ),
        s3=s3,
        _task_cancelled=cancelled,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "v1",
        "source": "huggingface",
        "repo_id": "owner/demo",
        "resolved_revision": "abc123",
        "bundle_uri": "s3://nereidforge/models/model-id/imports/task-cancel/",
        "primary_file": "config.json",
        "artifact_format": "huggingface",
        "metadata": {},
    }

    with pytest.raises(AsyncTaskCancelled, match="cancelled before importing"):
        Worker._import_model(
            worker, types.SimpleNamespace(id="task-cancel", created_by="tester"), params,
        )

    assert s3.uploads == 1
    assert deleted == [params["bundle_uri"]]
    assert registrations == []


@pytest.mark.parametrize(
    "failure_stage", ["create_version", "merge_async_task_params", "complete_async_task"],
)
def test_registration_or_completion_failure_keeps_uploaded_bundle(
    monkeypatch, failure_stage: str,
) -> None:
    """Post-download failures never invoke cleanup that could delete registered bytes."""
    snapshot = ImportSnapshot(
        source="huggingface",
        repo_id="owner/demo",
        resolved_revision="abc123",
        files=[
            ImportFile(path="config.json", size=1),
            ImportFile(path="model.safetensors", size=1),
        ],
    )
    monkeypatch.setattr(model_import, "list_import_snapshot", lambda **_kwargs: snapshot)

    def fake_download(_item, *, destination, **_kwargs):
        """Write each verified payload."""
        with open(destination, "wb") as output:
            output.write(b"x")
        return 1

    monkeypatch.setattr(model_import, "download_import_file", fake_download)
    deleted: list[str] = []
    registrations: list[tuple] = []

    class _Dataset:
        """Fail at the selected post-registration persistence boundary."""

        def set_async_task_progress(self, *_args) -> None:
            """Accept progress updates."""

        def merge_async_task_params(self, _id, _values) -> None:
            """Merge results or emulate a metadata database failure."""
            if failure_stage == "merge_async_task_params":
                raise RuntimeError("merge_async_task_params unavailable")

        def complete_async_task(self, _id) -> None:
            """Complete the task or emulate a terminal-state database failure."""
            if failure_stage == "complete_async_task":
                raise RuntimeError("complete_async_task unavailable")

    class _Models:
        """Record registration and optionally fail its database commit boundary."""

        def create_version(self, *args):
            """Return a version unless this case simulates an uncertain commit."""
            registrations.append(args)
            if failure_stage == "create_version":
                raise RuntimeError("create_version unavailable")
            return {"id": "mv-imported"}

        def register_to_hub(self, *_args) -> None:
            """Keep best-effort Hub registration out of this test."""

    class _S3:
        """Track objects and forbidden post-registration deletion."""

        def __init__(self) -> None:
            self.uploads = 0

        def upload_fileobj(self, _filer, _stream) -> None:
            """Count one stored object."""
            self.uploads += 1

        def delete_prefix(self, prefix) -> None:
            """Record any unexpected cleanup."""
            deleted.append(prefix)

    task_id = f"task-{failure_stage.replace('_', '-')}"
    s3 = _S3()
    worker = types.SimpleNamespace(
        dataset=_Dataset(), models=_Models(), s3=s3,
        _task_cancelled=lambda _task_id: False,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "v1",
        "source": "huggingface",
        "repo_id": "owner/demo",
        "resolved_revision": "abc123",
        "bundle_uri": f"s3://nereidforge/models/model-id/imports/{task_id}/",
        "primary_file": "config.json",
        "artifact_format": "huggingface",
        "metadata": {},
    }

    with pytest.raises(RuntimeError, match=f"{failure_stage} unavailable"):
        Worker._import_model(
            worker, types.SimpleNamespace(id=task_id, created_by="tester"), params,
        )

    assert s3.uploads == 2
    assert len(registrations) == 1
    assert deleted == []


def test_s3_delete_prefix_batches_exact_keys_and_rejects_bucket_root() -> None:
    """Recursive cleanup lists and deletes only keys below the requested prefix."""
    prefix = "models/model-id/imports/task-1/"

    class _Client:
        """Emulate the two S3 calls used by prefix deletion."""

        def __init__(self) -> None:
            self.listed: list[str] = []
            self.deleted: list[list[str]] = []

        def list_objects_v2(self, **kwargs):
            """Return two objects below the requested prefix."""
            self.listed.append(kwargs["Prefix"])
            return {
                "Contents": [
                    {"Key": prefix + "config.json"},
                    {"Key": prefix + "weights/model.safetensors"},
                ],
                "IsTruncated": False,
            }

        def delete_objects(self, *, Bucket, Delete):
            """Record one delete-objects request and acknowledge every key."""
            assert Bucket == "nereidforge"
            keys = [item["Key"] for item in Delete["Objects"]]
            self.deleted.append(keys)
            return {"Deleted": [{"Key": key} for key in keys]}

    client = _Client()
    s3 = SeaweedFSClient.__new__(SeaweedFSClient)
    s3.client = client

    assert s3.delete_prefix(f"s3://nereidforge/{prefix}") == 2
    assert client.listed == [prefix]
    assert client.deleted == [[
        prefix + "config.json",
        prefix + "weights/model.safetensors",
    ]]
    with pytest.raises(ValueError, match="non-empty key prefix"):
        s3.delete_prefix("s3://nereidforge/")


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(element, compiler, **kw):
    """Compile task JSONB as SQLite JSON for the isolated lifecycle session."""
    return "JSON"


def _task_session() -> Session:
    """Create only the async-task table with PostgreSQL-compatible ``now()``."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _register_now(dbapi_connection, _record):
        """Provide the timestamp function used by the ORM server defaults."""
        dbapi_connection.create_function("now", 0, lambda: datetime.now().isoformat())

    AsyncTask.__table__.create(engine)
    return Session(engine)


@pytest.mark.parametrize("terminal", ["complete", "fail", "cancel"])
def test_terminal_task_transitions_discard_repository_credentials(terminal: str) -> None:
    """Success, failure, and cancellation remove both raw and encrypted tokens."""
    db = _task_session()
    task = AsyncTask(
        id=f"task-{terminal}",
        tenant_id="default",
        type="model_import",
        status="processing",
        progress=40,
        params={
            "source_token": "must-not-persist",
            "source_token_encrypted": "v1:must-not-persist",
            "bundle_uri": "s3://nereidforge/models/m/imports/task/",
        },
        created_by="tester",
    )
    db.add(task)
    db.commit()
    service = DatasetService(db, s3=None)  # type: ignore[arg-type]

    if terminal == "complete":
        service.complete_async_task(task.id)
    elif terminal == "fail":
        service.fail_async_task(task.id, "download interrupted")
    else:
        public = service.control_async_task("default", task.id, "cancel")
        assert public is not None
        assert public["status"] == "cancelled"

    db.expire_all()
    stored = db.get(AsyncTask, task.id)
    assert stored is not None
    assert "source_token" not in (stored.params or {})
    assert "source_token_encrypted" not in (stored.params or {})
    assert stored.params["bundle_uri"].startswith("s3://")
    db.close()


def test_project_task_cancellation_discards_repository_credentials() -> None:
    """The project control endpoint applies the same terminal token cleanup."""
    db = _task_session()
    task = AsyncTask(
        id="task-project-cancel",
        tenant_id="default",
        type="model_import",
        status="processing",
        progress=35,
        params={
            "source_token": "must-not-persist",
            "source_token_encrypted": "v1:must-not-persist",
            "bundle_uri": "s3://nereidforge/models/m/imports/task-project-cancel/",
        },
        created_by="tester",
    )
    db.add(task)
    db.commit()
    service = ProjectService.__new__(ProjectService)
    service.db = db

    public = service.control_async_task("default", task.id, "cancel")

    assert public is not None
    assert public["status"] == "cancelled"
    assert "source_token_encrypted" not in public["params"]
    db.expire_all()
    stored = db.get(AsyncTask, task.id)
    assert stored is not None
    assert "source_token" not in (stored.params or {})
    assert "source_token_encrypted" not in (stored.params or {})
    assert stored.params["_control"] == "cancel"
    db.close()
