# Copyright (C) 2026 YIQISOFT
# SPDX-License-Identifier: Apache-2.0

"""Classification of packager-domain failures vs infrastructure faults.

Pit 328: a packager rejection (NUMERIC_MISMATCH / BAD_REQUEST /
UNSUPPORTED_ONNX) used to be re-labelled with the generic
INFRASTRUCTURE_ERROR prefix because the worker wrapped every exception with
the mark_failed default code. These tests pin the domain-code preservation
end to end: result document -> failed record -> PackageTaskError ->
mark_failed(code=...), while genuine worker-side faults stay infrastructure.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.model_packages import ModelPackageService, PackageTaskError
from app.worker import Worker

RESULT_SCHEMA = "nereidforge.package-result/1"


def _failed_result_doc(code: str = "NUMERIC_MISMATCH", message: str = "detail") -> dict:
    """Build a minimal valid failed package-result/1 document."""
    return {
        "schema": RESULT_SCHEMA,
        "request_id": "req-1",
        "status": "failed",
        "precision": "int8",
        "error": {"code": code, "message": message},
    }


def test_package_task_error_keeps_separate_code_and_message() -> None:
    err = PackageTaskError("NUMERIC_MISMATCH", "detection count mismatch")
    assert err.code == "NUMERIC_MISMATCH"
    assert err.message == "detection count mismatch"
    # Logs still render the canonical "CODE: message" form.
    assert str(err) == "NUMERIC_MISMATCH: detection count mismatch"


def test_worker_package_task_error_strips_the_code_prefix() -> None:
    record = {
        "status": "failed",
        "error_code": "NUMERIC_MISMATCH",
        "error": "NUMERIC_MISMATCH: detection count mismatch: reference 2, device 3",
    }
    err = Worker._package_task_error(record)
    assert isinstance(err, PackageTaskError)
    assert err.code == "NUMERIC_MISMATCH"
    assert err.message == "detection count mismatch: reference 2, device 3"


def test_worker_package_task_error_falls_back_without_code() -> None:
    err = Worker._package_task_error({"status": "failed", "error": "boom"})
    assert err.code == "FAILED"
    assert err.message == "boom"
    err_empty = Worker._package_task_error({"status": "failed"})
    assert err_empty.code == "FAILED"
    assert err_empty.message == "package verification failed"


class _FakePackages:
    """Record mark_failed calls instead of touching the database."""

    def __init__(self, record: dict | None = None, raise_read: bool = False) -> None:
        self.record = record or {"status": "failed"}
        self.raise_read = raise_read
        self.mark_failed_calls: list[tuple] = []

    def set_job_name(self, task_id: str, job_name: str) -> None:
        pass

    def record_result(self, task: object) -> dict:
        if self.raise_read:
            raise RuntimeError("package result missing or unreadable")
        return self.record

    def mark_failed(self, task: object, message: str, code: str = "INFRASTRUCTURE_ERROR") -> None:
        self.mark_failed_calls.append((message, code))


class _FakePackageJobs:
    """Feed a scripted sequence of job states to the package watch loop."""

    def __init__(self, states: list[str]) -> None:
        self._states = list(states)
        self.submitted: list[str] = []
        self.deleted: list[str] = []

    def submit(self, spec_uri: str, profile: str, job_name: str) -> str:
        self.submitted.append(job_name)
        return job_name

    def delete(self, job_name: str) -> None:
        self.deleted.append(job_name)

    def get_state(self, job_name: str) -> SimpleNamespace:
        status = self._states.pop(0)
        return SimpleNamespace(status=status, message=None, reason=None, log_tail=None)


class _FakeDataset:
    """No-op progress/complete surface for the worker package loop."""

    def set_async_task_progress(self, task_id: str, progress: int, phase: str) -> None:
        pass

    def complete_async_task(self, task_id: str) -> None:
        pass


def _worker(packages: _FakePackages, states: list[str]) -> Worker:
    worker = Worker.__new__(Worker)
    worker.dataset = _FakeDataset()
    worker.package_jobs = _FakePackageJobs(states)
    worker.packages = packages
    worker._task_cancelled = lambda task_id: False
    return worker


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        id="t1",
        params={"request_uri": "s3://bucket/request.json", "job_name": "pkg-t1"},
    )


def test_package_model_raises_domain_error_when_succeeded_job_rejects_package() -> None:
    record = {
        "status": "failed",
        "error_code": "NUMERIC_MISMATCH",
        "error": "NUMERIC_MISMATCH: detection count mismatch: reference 2, device 3",
    }
    worker = _worker(_FakePackages(record=record), ["succeeded"])
    with pytest.raises(PackageTaskError) as exc_info:
        worker._package_model(_task(), _task().params)
    assert exc_info.value.code == "NUMERIC_MISMATCH"
    assert "reference 2, device 3" in exc_info.value.message


def test_package_model_raises_domain_error_on_failed_job_with_result_doc() -> None:
    record = {
        "status": "failed",
        "error_code": "BAD_REQUEST",
        "error": "BAD_REQUEST: unsupported precision fp8",
    }
    worker = _worker(_FakePackages(record=record), ["failed"])
    with pytest.raises(PackageTaskError, match="BAD_REQUEST") as exc_info:
        worker._package_model(_task(), _task().params)
    assert exc_info.value.code == "BAD_REQUEST"


def test_package_model_keeps_infra_classification_without_result_doc() -> None:
    # The container died without writing a result document: this is a real
    # worker/container fault and must stay INFRASTRUCTURE_ERROR, not domain.
    worker = _worker(_FakePackages(raise_read=True), ["failed"])
    with pytest.raises(RuntimeError, match="package job failed"):
        worker._package_model(_task(), _task().params)


def test_record_package_failure_preserves_domain_code() -> None:
    packages = _FakePackages()
    worker = _worker(packages, ["succeeded"])
    worker._record_package_failure(
        _task(), PackageTaskError("NUMERIC_MISMATCH", "detection count mismatch")
    )
    assert packages.mark_failed_calls == [
        ("detection count mismatch", "NUMERIC_MISMATCH")
    ]


def test_record_package_failure_defaults_to_infrastructure_for_other_errors() -> None:
    packages = _FakePackages()
    worker = _worker(packages, ["succeeded"])
    worker._record_package_failure(_task(), TimeoutError("package job pkg-t1 timed out after 2400s"))
    assert packages.mark_failed_calls == [
        ("package job pkg-t1 timed out after 2400s", "INFRASTRUCTURE_ERROR")
    ]


def test_mark_failed_persists_domain_code_and_canonical_message() -> None:
    service = ModelPackageService.__new__(ModelPackageService)
    captured: dict = {}

    def _fake_update(model_id: str, version: str, precision: str, patch: dict, tenant_id: str = "default") -> None:
        captured["patch"] = patch

    service._update_record = _fake_update
    task = SimpleNamespace(
        tenant_id="default",
        params={"model_id": "m1", "version": "v1", "precision": "int8"},
    )
    service.mark_failed(task, "detection count mismatch", code="NUMERIC_MISMATCH")
    assert captured["patch"]["error_code"] == "NUMERIC_MISMATCH"
    assert captured["patch"]["error"] == "NUMERIC_MISMATCH: detection count mismatch"

    # The default code stays the infrastructure classification.
    service.mark_failed(task, "package job timed out after 2400s")
    assert captured["patch"]["error_code"] == "INFRASTRUCTURE_ERROR"
    assert captured["patch"]["error"] == "INFRASTRUCTURE_ERROR: package job timed out after 2400s"


def test_record_result_failed_document_exposes_machine_code() -> None:
    service = ModelPackageService.__new__(ModelPackageService)
    doc = _failed_result_doc(
        "NUMERIC_MISMATCH", "detection count mismatch: reference 2, device 3"
    )
    service._read_json_uri = lambda uri: doc
    captured: dict = {}

    def _fake_update(model_id: str, version: str, precision: str, patch: dict, tenant_id: str = "default") -> None:
        captured["patch"] = patch

    service._update_record = _fake_update
    task = SimpleNamespace(
        tenant_id="default",
        params={"model_id": "m1", "version": "v1", "precision": "int8", "result_uri": "s3://b/r.json"},
    )
    record = service.record_result(task)
    assert record["status"] == "failed"
    assert record["error_code"] == "NUMERIC_MISMATCH"
    assert record["error"] == "NUMERIC_MISMATCH: detection count mismatch: reference 2, device 3"
    assert captured["patch"]["error_code"] == "NUMERIC_MISMATCH"
