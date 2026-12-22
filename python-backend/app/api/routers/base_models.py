# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""API router for the tenant-scoped training base-model pool.

Authenticated users can list pool entries and use published references. Manual
uploads and deletion of managed rows are platform-administrator operations;
published references can also be removed through the stable model-version
publication endpoint without deleting registry artifacts.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.helpers import (
    error,
    get_svc,
    not_found,
    require_platform_admin,
)
from app.core.util import paginate
from app.services import Services

router = APIRouter()
logger = logging.getLogger("nereidforge.api.basemodels")


class BaseModelPoolEntryResponse(BaseModel):
    """Describe one managed artifact or published Model Registry reference."""

    id: str
    kind: str
    name: str
    uri: str
    size_bytes: int = 0
    framework: str = "pytorch"
    task: str = "detection"
    status: str = "develop"
    description: str = ""
    source: str = "manual"
    source_model_id: Optional[str] = None
    source_version_id: Optional[str] = None
    source_model_name: Optional[str] = None
    source_version: Optional[str] = None
    source_label: Optional[str] = None
    uploaded_by: str = ""
    created_at: Optional[str] = None


class BaseModelPoolListResponse(BaseModel):
    """Return one page of the tenant's base-model pool."""

    items: list[BaseModelPoolEntryResponse] = Field(default_factory=list)
    total: int
    page: int
    page_size: int
    total_pages: int


class BaseModelPoolUploadResponse(BaseModel):
    """Return rows created or replaced by a manual upload request."""

    items: list[BaseModelPoolEntryResponse] = Field(default_factory=list)
    total: int


class BaseModelPoolDeleteResponse(BaseModel):
    """Confirm that a pool row or publication reference was removed."""

    deleted: bool = True


class BaseModelPoolErrorResponse(BaseModel):
    """Describe a validation, authorization, missing-resource, or ownership error."""

    detail: str


_POOL_WRITE_RESPONSES = {
    400: {"model": BaseModelPoolErrorResponse, "description": "Invalid upload or metadata"},
    403: {"model": BaseModelPoolErrorResponse, "description": "Platform administrator required"},
    409: {"model": BaseModelPoolErrorResponse, "description": "A published reference owns this name"},
}


@router.get(
    "/base-model-pool",
    response_model=BaseModelPoolListResponse,
    summary="List training base-model pool entries",
    operation_id="listBaseModelPool",
)
async def list_pool(
    request: Request,
    kind: str = "",
    source: str = "",
    search: str = "",
    page: int = 1,
    page_size: int = 20,
    svc: Services = Depends(get_svc),
):
    """List pool rows newest first, filtered by kind, source, and name search."""
    tenant = request.headers.get("X-Tenant-Id", "default")
    items, total = svc.base_model.list_paged(
        tenant, kind, search, page, page_size, source,
    )
    return paginate(items, total, page, page_size)


@router.post(
    "/base-model-pool",
    response_model=BaseModelPoolUploadResponse,
    responses=_POOL_WRITE_RESPONSES,
    summary="Upload manual CV checkpoints or an LLM model directory",
    operation_id="uploadBaseModelPoolEntries",
    dependencies=[Depends(require_platform_admin)],
)
async def upload_pool(
    request: Request,
    kind: str = Form(...),
    name: str = Form(""),
    framework: str = Form(""),
    task: str = Form(""),
    status: str = Form("develop"),
    description: str = Form(""),
    files: list[UploadFile] = File(...),
    svc: Services = Depends(get_svc),
):
    """Upload managed bytes to ``cv/`` or ``llm/`` and upsert their pool rows.

    ``kind=cv`` stores every file under its own filename. ``kind=llm`` accepts
    one zip or multiple files and requires a root ``config.json``. These
    operations never modify Model Registry publication references.
    """
    from app.services.base_models import (
        FRAMEWORKS,
        LLM_TASKS,
        STATUSES,
        CV_TASKS,
        BaseModelConflict,
        BaseModelError,
    )

    tenant = request.headers.get("X-Tenant-Id", "default")
    user = request.headers.get("X-Username", "anonymous")
    if not files:
        raise error(400, "at least one file is required")
    if status not in STATUSES:
        raise error(400, f"status must be one of: {', '.join(STATUSES)}")
    if framework and framework not in FRAMEWORKS:
        raise error(400, f"framework must be one of: {', '.join(FRAMEWORKS)}")
    if task:
        valid_tasks = (*CV_TASKS, *LLM_TASKS)
        if task not in valid_tasks:
            raise error(400, f"task must be one of: {', '.join(valid_tasks)}")

    def _persist():
        # Runs off the event loop: streams uploads straight to S3.
        if kind == "cv":
            out = [
                svc.base_model.upload_cv(
                    tenant, f.filename or "", f.file, user,
                    framework=framework, task=task, status=status,
                    description=description,
                )
                for f in files
            ]
            return {"items": out, "total": len(out)}
        if kind != "llm":
            raise error(400, "kind must be cv or llm")
        is_zip = len(files) == 1 and (files[0].filename or "").lower().endswith(".zip")
        if is_zip:
            dir_name = name or (files[0].filename or "")[: -len(".zip")]
            row = svc.base_model.upload_llm_zip(
                tenant, dir_name, files[0].file, user,
                framework=framework or "pytorch", task=task or "llm",
                status=status, description=description,
            )
        else:
            if not name:
                raise error(400, "name is required for multi-file llm uploads")
            pairs = [(f.filename or "", f.file) for f in files]
            row = svc.base_model.upload_llm_files(
                tenant, name, pairs, user,
                framework=framework or "pytorch", task=task or "llm",
                status=status, description=description,
            )
        return {"items": [row], "total": 1}

    try:
        return await run_in_threadpool(_persist)
    except BaseModelConflict as exc:
        raise error(409, str(exc)) from exc
    except BaseModelError as exc:
        raise error(400, str(exc)) from exc


@router.delete(
    "/base-model-pool/{row_id}",
    response_model=BaseModelPoolDeleteResponse,
    responses={
        403: {"model": BaseModelPoolErrorResponse, "description": "Platform administrator required"},
        404: {"model": BaseModelPoolErrorResponse, "description": "Pool row not found in this tenant"},
    },
    summary="Delete a manual base-model pool entry",
    operation_id="deleteBaseModelPoolEntry",
    dependencies=[Depends(require_platform_admin)],
)
async def delete_pool(
    request: Request,
    row_id: str,
    svc: Services = Depends(get_svc),
):
    """Delete a pool row and, for manual rows, its managed S3 objects.

    Registry artifact bytes are never deleted when the row is a publication
    reference. Ordinary users should use the version-scoped unpublish route,
    which performs the same reference removal with tenant-level source checks.
    """
    tenant = request.headers.get("X-Tenant-Id", "default")
    deleted = await run_in_threadpool(svc.base_model.delete, tenant, row_id)
    if not deleted:
        raise not_found()
    return {"deleted": True}
