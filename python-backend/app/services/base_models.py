# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Base-model pool service: uploads and Model Registry publication references.

Manual pool bytes live under ``s3://<bucket>/base-models/`` with two fixed
namespaces: ``cv/<file>.pt`` for single checkpoints and ``llm/<name>/`` for
HF-style model directories. A published registry version instead contributes
a database row pointing at the version's existing S3 checkpoint or HuggingFace
directory; publication and reference deletion never copy or delete those
source artifacts.
"""
from __future__ import annotations

import logging
import posixpath
import re
import zipfile
from typing import Any, BinaryIO, Optional

from sqlalchemy import and_, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.clients.s3 import SeaweedFSClient
from app.core.util import json_safe_int64, new_id, page_bounds
from app.models.orm import BaseModel, Model, ModelVersion

logger = logging.getLogger("nereidforge.basemodels")

# Checkpoint suffixes accepted for cv uploads (framework recorded separately).
_CV_SUFFIXES = (".pt", ".pth", ".h5", ".hdf5", ".keras", ".pb", ".onnx")
# Legacy pool entries (before cv/llm split) live at the pool root and are
# migrated into llm/ by reconcile_with_s3.
_LEGACY_ROOT = "base-models"
_CV_ROOT = "base-models/cv"
_LLM_ROOT = "base-models/llm"

# Enumerations for pool metadata (kept in one place so router and UI agree).
FRAMEWORKS = ("pytorch", "tensorflow", "onnx")
CV_TASKS = ("detection", "segmentation", "classification")
LLM_TASKS = ("llm", "vlm")
STATUSES = ("original", "develop", "production")
SOURCES = ("manual", "s3-reconcile", "seed", "model-version")


def infer_framework(filename: str) -> str:
    """Infer the framework of a checkpoint from its file suffix."""
    lowered = filename.lower()
    if lowered.endswith((".pt", ".pth", ".safetensors", ".bin")):
        return "pytorch"
    if lowered.endswith((".h5", ".hdf5", ".keras", ".pb")):
        return "tensorflow"
    if lowered.endswith(".onnx"):
        return "onnx"
    return "pytorch"


def infer_cv_task(filename: str) -> str:
    """Infer the CV task from a stock checkpoint name (yolo11n-seg.pt, ...)."""
    stem = filename.lower()
    if "-seg." in stem or "-seg-" in stem:
        return "segmentation"
    if "-cls." in stem or "-cls-" in stem:
        return "classification"
    return "detection"


# Weight suffixes from which a stock architecture id can be derived.
_STOCK_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors")
# Ultralytics naming families whose architecture id is fully encoded in the
# checkpoint file name: yolov8n.pt, yolov8n-seg.pt, yolov5nu.pt, yolo11x-cls.pt,
# yolov9c.pt, yolov10b.pt, yolo12n.pt plus Baidu RT-DETR (rtdetr-l.pt,
# rtdetr-v2-x.pt). These archs are NOT part of the NF torch trainer catalog
# (torchvision/timm/smp only): they target customer-owned ultralytics trainer
# images (ADR-016 BYOI). The match must stay deterministic — arbitrary user
# checkpoint names must never be mistaken for architecture ids.
_STOCK_ARCH_RE = re.compile(
    r"^(?:"
    r"yolo(?:v?\d{1,2})[nstmxlceb](?:u)?(?:-(?:seg|cls|pose|obb))?"
    r"|rtdetr(?:-v2)?-[a-z0-9]+"
    r")$"
)


def infer_stock_arch(filename: str) -> str:
    """Derive the stock architecture id encoded in a checkpoint file name.

    Returns the ultralytics-style arch id (``"yolov8n"``, ``"yolo11x-seg"``)
    when *filename* follows a stock naming family, or an empty string for
    arbitrary user checkpoint names / non-checkpoint paths. The basename is
    matched so ``s3://bucket/base-models/cv/yolov8n.pt`` resolves the same as
    a bare ``yolov8n.pt``; S3 keys always use POSIX separators.
    """
    base = posixpath.basename(str(filename or "").strip().lower())
    for suffix in _STOCK_WEIGHT_SUFFIXES:
        if base.endswith(suffix):
            stem = base[: -len(suffix)]
            return stem if _STOCK_ARCH_RE.match(stem) else ""
    return ""


class BaseModelError(ValueError):
    """Raised on invalid pool upload/publication input or a missing artifact."""


class BaseModelConflict(ValueError):
    """Raised when an existing pool row prevents an ownership-changing write."""


class BasePublicationNotFound(LookupError):
    """Raised when a stable version ID or its parent model is outside the tenant."""


class BaseModelService:
    """CRUD for the base-model pool on top of Postgres + S3."""

    def __init__(self, db: Session, s3: SeaweedFSClient, bucket: str = "nereidforge") -> None:
        self.db = db
        self.s3 = s3
        self.bucket = bucket

    # -- paths --------------------------------------------------------------

    def _cv_filer(self, filename: str) -> str:
        """Return the filer path for a cv checkpoint."""
        return f"/buckets/{self.bucket}/{_CV_ROOT}/{filename}"

    def _llm_filer(self, name: str) -> str:
        """Return the filer prefix for an llm model directory."""
        return f"/buckets/{self.bucket}/{_LLM_ROOT}/{name}"

    def _cv_uri(self, filename: str) -> str:
        """Return the s3 URI for a cv checkpoint."""
        return f"s3://{self.bucket}/{_CV_ROOT}/{filename}"

    def _llm_uri(self, name: str) -> str:
        """Return the s3 URI for an llm model directory."""
        return f"s3://{self.bucket}/{_LLM_ROOT}/{name}/"

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _safe_segment(value: str) -> str:
        """Validate a single user-supplied path segment (file/dir name)."""
        v = str(value or "").strip()
        if not v or v in (".", "..") or "/" in v or "\\" in v or v.startswith("."):
            raise BaseModelError("invalid name: a single non-empty file/dir segment is required")
        if any(ch in v for ch in ("\x00",)):
            raise BaseModelError("invalid name")
        return v

    def _check_cv_filename(self, filename: str) -> str:
        """Validate a cv checkpoint filename including its suffix."""
        name = self._safe_segment(filename)
        if not name.lower().endswith(_CV_SUFFIXES):
            raise BaseModelError(f"cv uploads must be a {'/'.join(_CV_SUFFIXES)} model file")
        return name

    @staticmethod
    def _safe_relpath(rel: str) -> str:
        """Validate an in-archive relative path (zip entry / llm file)."""
        p = str(rel or "").replace("\\", "/").strip().lstrip("/")
        if not p:
            return ""
        # Normalise and reject any path escaping the target directory (zip slip).
        normalized = posixpath.normpath(p)
        if normalized in (".", "..") or normalized.startswith("../") or "/../" in normalized:
            raise BaseModelError("unsafe path inside archive")
        return normalized

    # -- listing ------------------------------------------------------------

    def list_paged(
        self, tenant_id: str, kind: str = "", search: str = "",
        page: int = 1, page_size: int = 20, source: str = "",
    ) -> tuple[list[dict[str, Any]], int]:
        """List pool rows (newest first), filtered by kind, source, and name."""
        stmt = select(BaseModel).where(BaseModel.tenant_id == tenant_id)
        if kind:
            stmt = stmt.where(BaseModel.kind == kind)
        if source:
            stmt = stmt.where(BaseModel.source == source)
        if search:
            stmt = stmt.where(BaseModel.name.ilike(f"%{search.strip()}%"))
        total = int(self.db.scalar(select(func.count()).select_from(stmt.subquery())) or 0)
        limit, offset = page_bounds(page, page_size)
        rows = self.db.scalars(
            stmt.order_by(BaseModel.created_at.desc()).limit(limit).offset(offset)
        ).all()
        return self._serialize_rows(tenant_id, rows), total

    def list_for_training(self, tenant_id: str, kind: str) -> list[dict[str, Any]]:
        """List all rows of one kind for the training-form selectors."""
        rows = self.db.scalars(
            select(BaseModel)
            .where(BaseModel.tenant_id == tenant_id, BaseModel.kind == kind)
            .order_by(BaseModel.name)
        ).all()
        return self._serialize_rows(tenant_id, rows)

    def get(self, tenant_id: str, row_id: str) -> Optional[BaseModel]:
        """Get one pool row scoped to the tenant."""
        return self.db.scalar(
            select(BaseModel).where(
                BaseModel.id == row_id, BaseModel.tenant_id == tenant_id
            )
        )

    # -- Model Registry publication ----------------------------------------

    def _publication_source(
        self, tenant_id: str, version_id: str,
    ) -> tuple[Model, ModelVersion]:
        """Resolve a stable version ID and its parent within the tenant.

        Both lookups are mandatory: a version whose parent is absent or belongs
        to another tenant must not be published through an orphaned local row.
        """
        # Lock the source row before checking or changing its publication.
        # Registry deletion takes the same lock, closing the race where a new
        # reference could appear after the deletion guard has queried the pool.
        version = self.db.scalar(select(ModelVersion).where(
            and_(
                ModelVersion.id == version_id,
                ModelVersion.tenant_id == tenant_id,
            )
        ).with_for_update())
        if version is None:
            raise BasePublicationNotFound("model version not found")
        model = self.db.scalar(select(Model).where(
            and_(Model.id == version.model_id, Model.tenant_id == tenant_id)
        ))
        if model is None:
            raise BasePublicationNotFound("parent model not found")
        return model, version

    def _resolve_publication_artifact(
        self, model: Model, version: ModelVersion,
    ) -> tuple[str, str, str, str]:
        """Resolve and validate the existing artifact for a registry version.

        Returns ``(kind, task, uri, framework)``. Only URIs already stored on
        the tenant's version row are inspected; the publication request never
        supplies an artifact location. This prevents a caller from pointing
        the training pool at arbitrary S3 or NFS data.
        """
        from app.services.models import ModelService

        task = str(model.task_type or "")
        meta = version.metadata_ or {}
        if task in CV_TASKS:
            if task == "classification" and not str(meta.get("arch") or "").strip():
                raise BaseModelError(
                    "classification versions require recorded architecture metadata "
                    "(arch) before publication as a training base"
                )
            checkpoint = ModelService.resolve_trainable_checkpoint(self.s3, version)
            if not checkpoint:
                raise BaseModelError(
                    "only S3 PyTorch .pt or .pth checkpoints can be published for "
                    "CV training; ONNX-only, GGUF-only, and NFS versions are unsupported"
                )
            if self.s3.object_size(checkpoint) <= 0:
                raise BaseModelError(
                    f"resolved checkpoint is missing or empty in S3: {checkpoint}"
                )
            return "cv", task, checkpoint, "pytorch"

        llm_tasks = {
            "llm": "llm",
            "text-generation": "llm",
            "vlm": "vlm",
            "image-text-to-text": "vlm",
        }
        if task not in llm_tasks:
            raise BaseModelError(
                f"model task {task or '(empty)'} cannot be published as a training "
                "base; supported tasks are detection, segmentation, classification, "
                "llm, text-generation, vlm, and image-text-to-text"
            )

        bundle_uri = str(meta.get("bundle_uri") or "").strip()
        if bundle_uri:
            if not bundle_uri.startswith("s3://"):
                raise BaseModelError(
                    "LLM/VLM publication requires an S3 HuggingFace model directory; "
                    "NFS and other non-S3 bundles are unsupported"
                )
            root = bundle_uri.rstrip("/") + "/"
        else:
            file_path = str(version.file_path or "").strip()
            if not file_path.startswith("s3://"):
                raise BaseModelError(
                    "LLM/VLM publication requires an S3 HuggingFace model directory; "
                    "register the version with an S3 config.json or model weight path"
                )
            root = ModelService._anchor_dir(file_path)

        config_filer_path = self.s3.s3_uri_to_filer_path(root + "config.json")
        try:
            self.s3.read_object(config_filer_path)
        except Exception as exc:  # noqa: BLE001 - storage errors become a 400 hint
            raise BaseModelError(
                "resolved HuggingFace directory does not contain a readable root "
                f"config.json: {root}"
            ) from exc
        return "llm", llm_tasks[task], root, "pytorch"

    def publish_version(
        self, tenant_id: str, version_id: str, actor: str,
        status: Optional[str] = None, description: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create or update the idempotent pool reference for one version.

        Omitted status/description values preserve the existing publication
        metadata. The deterministic pool name is only a display/unique key;
        ``uri`` continues to point at the original registry artifact and no
        bytes are copied.
        """
        if status is not None and status not in STATUSES:
            raise BaseModelError(f"status must be one of: {', '.join(STATUSES)}")
        model, version = self._publication_source(tenant_id, version_id)
        if version.status not in ("ready", "deployed"):
            raise BaseModelError(
                "only ready or deployed model versions can be published as training "
                f"base models; current status is {version.status or 'unknown'}"
            )
        kind, task, uri, framework = self._resolve_publication_artifact(model, version)
        row = self._upsert_row(
            tenant_id,
            kind,
            f"{model.name}@{version.version}",
            uri,
            int(version.size_bytes or 0),
            actor,
            framework=framework,
            task=task,
            status=status,
            description=description,
            source="model-version",
            source_model_id=model.id,
            source_version_id=version.id,
        )
        return self._serialize_rows(tenant_id, [row])[0]

    def unpublish_version(self, tenant_id: str, version_id: str) -> bool:
        """Remove one version's tenant-scoped pool reference without S3 deletion.

        The source version and parent model are validated first so a foreign
        stable ID cannot be used to probe or remove another tenant's row.
        Returns whether a reference existed; repeated DELETE requests are safe.
        """
        model, version = self._publication_source(tenant_id, version_id)
        row = self.db.scalar(select(BaseModel).where(
            and_(
                BaseModel.tenant_id == tenant_id,
                BaseModel.source_model_id == model.id,
                BaseModel.source_version_id == version.id,
            )
        ))
        if row is None:
            return False
        self.db.delete(row)
        self.db.commit()
        logger.info("model version publication removed: %s/%s", model.name, version.version)
        return True

    # -- upload: cv ---------------------------------------------------------

    def upload_cv(
        self, tenant_id: str, filename: str, fileobj: BinaryIO, actor: str,
        framework: str = "", task: str = "", status: str = "develop",
        description: str = "",
    ) -> dict[str, Any]:
        """Upload one checkpoint to cv/ and upsert its pool row."""
        name = self._check_cv_filename(filename)
        filer = self._cv_filer(name)
        self.s3.upload_fileobj(filer, fileobj)
        uri = self._cv_uri(name)
        size = self.s3.object_size(uri)
        row = self._upsert_row(
            tenant_id, "cv", name, uri, size, actor,
            framework=framework or infer_framework(name),
            task=task or infer_cv_task(name),
            status=status, description=description, source="manual",
        )
        logger.info("base model cv uploaded: %s (%d bytes)", uri, size)
        return self._dict(row)

    # -- upload: llm --------------------------------------------------------

    def upload_llm_zip(
        self, tenant_id: str, name: str, fileobj: BinaryIO, actor: str,
        framework: str = "pytorch", task: str = "llm", status: str = "develop",
        description: str = "",
    ) -> dict[str, Any]:
        """Extract an uploaded HF-model zip into llm/<name>/ and upsert the row.

        The zip is read straight from the seekable spooled upload (never fully
        buffered in RAM); members are written one at a time.
        """
        dir_name = self._safe_segment(name)
        fileobj.seek(0)
        try:
            zf = zipfile.ZipFile(fileobj)
        except zipfile.BadZipFile as exc:
            raise BaseModelError("uploaded file is not a valid zip") from exc
        prefix = self._llm_filer(dir_name)
        total = 0
        n_files = 0
        with zf:
            pairs: list[tuple[zipfile.ZipInfo, str]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = self._safe_relpath(info.filename)
                if rel:
                    pairs.append((info, rel))
            self._require_config_names([rel for _, rel in pairs])
            for info, rel in pairs:
                with zf.open(info) as member:
                    size = self._stream_member(f"{prefix}/{rel}", member)
                total += size
                n_files += 1
        uri = self._llm_uri(dir_name)
        row = self._upsert_row(
            tenant_id, "llm", dir_name, uri, total, actor,
            framework=framework, task=task, status=status,
            description=description, source="manual",
        )
        logger.info("base model llm zip uploaded: %s (%d files, %d bytes)",
                    uri, n_files, total)
        return self._dict(row)

    def upload_llm_files(
        self,
        tenant_id: str,
        name: str,
        files: list[tuple[str, BinaryIO]],
        actor: str,
        framework: str = "pytorch",
        task: str = "llm",
        status: str = "develop",
        description: str = "",
    ) -> dict[str, Any]:
        """Upload individual files into llm/<name>/ (relative paths kept).

        Files stream to S3 one at a time; config.json must be among them.
        """
        dir_name = self._safe_segment(name)
        prepared = [(self._safe_relpath(rel), fileobj) for rel, fileobj in files]
        prepared = [(rel, fileobj) for rel, fileobj in prepared if rel]
        self._require_config_names([rel for rel, _ in prepared])
        prefix = self._llm_filer(dir_name)
        total = 0
        for rel, fileobj in prepared:
            fileobj.seek(0)
            total += self._stream_member(f"{prefix}/{rel}", fileobj)
        uri = self._llm_uri(dir_name)
        row = self._upsert_row(
            tenant_id, "llm", dir_name, uri, total, actor,
            framework=framework, task=task, status=status,
            description=description, source="manual",
        )
        logger.info("base model llm files uploaded: %s (%d files, %d bytes)",
                    uri, len(prepared), total)
        return self._dict(row)

    def _stream_member(self, filer_path: str, fileobj: BinaryIO) -> int:
        """Stream one member to S3 and return its stored byte size."""
        self.s3.upload_fileobj(filer_path, fileobj)
        return self.s3.object_size(filer_path)

    @staticmethod
    def _require_config_names(rels: list[str]) -> None:
        """Reject an llm upload lacking config.json at its root."""
        if "config.json" not in rels:
            raise BaseModelError(
                "llm model directory must include config.json at its root"
            )

    def _write_llm_members(self, prefix: str, members: list[tuple[str, bytes]]) -> int:
        """Write extracted members under the llm prefix; return total bytes."""
        total = 0
        for rel, content in members:
            self.s3.put_object(f"{prefix}/{rel}", content)
            total += len(content)
        return total

    @staticmethod
    def _require_config(members: list[tuple[str, bytes]]) -> None:
        """Reject an llm upload lacking config.json at its root."""
        if not any(rel == "config.json" for rel, _ in members):
            raise BaseModelError(
                "llm model directory must include config.json at its root"
            )

    # -- delete -------------------------------------------------------------

    def delete(self, tenant_id: str, row_id: str) -> bool:
        """Delete a pool row; only manual rows delete their managed S3 bytes.

        A ``model-version`` row is solely a reference. Its checkpoint or model
        directory belongs to the registry version and must survive unpublish.
        """
        row = self.get(tenant_id, row_id)
        if row is None:
            return False
        if row.source != "model-version" and not row.source_version_id:
            filer = self.s3.s3_uri_to_filer_path(row.uri)
            if row.kind == "cv":
                self.s3.delete_object(filer)
            else:
                for path in self.s3.walk(filer):
                    self.s3.delete_object(path)
        self.db.delete(row)
        self.db.commit()
        logger.info("base model deleted: %s/%s", row.kind, row.name)
        return True

    # -- upsert -------------------------------------------------------------

    def _upsert_row(
        self, tenant_id: str, kind: str, name: str, uri: str,
        size_bytes: int, actor: str,
        framework: str = "pytorch", task: str = "detection",
        status: Optional[str] = "develop", description: Optional[str] = "",
        source: str = "manual", source_model_id: Optional[str] = None,
        source_version_id: Optional[str] = None,
    ) -> BaseModel:
        """Create or update a pool row without changing another owner's reference.

        Publication lookup by stable version ID precedes the deterministic
        ``(tenant, kind, name)`` lookup, so retrying PUT always updates the same
        publication. A name already owned by a manual row or a different source
        version is a conflict rather than an implicit overwrite. Likewise, a
        manual upload can never replace a published reference and strand its
        lineage.
        """
        row = None
        if source_version_id:
            row = self.db.scalar(select(BaseModel).where(and_(
                BaseModel.tenant_id == tenant_id,
                BaseModel.source_version_id == source_version_id,
            )))
        if row is None:
            row = self.db.scalar(select(BaseModel).where(
                BaseModel.tenant_id == tenant_id,
                BaseModel.kind == kind,
                BaseModel.name == name,
            ))
        if row is not None:
            if source_version_id:
                if row.source_version_id != source_version_id:
                    raise BaseModelConflict(
                        f"a different base-model pool entry already owns the name {name}; "
                        "rename or remove that manual entry before publishing this version"
                    )
            elif row.source_version_id or row.source == "model-version":
                raise BaseModelConflict(
                    f"{name} is a published Model Registry reference; unpublish it "
                    "before uploading a manual entry with the same name"
                )

        effective_status = status or ("develop" if row is None else row.status or "develop")
        effective_description = (
            description if description is not None
            else ("" if row is None else row.description or "")
        )
        if row is None:
            row = BaseModel(
                id=new_id("bm"), tenant_id=tenant_id, kind=kind, name=name,
                uri=uri, size_bytes=size_bytes, uploaded_by=actor,
                framework=framework, task=task, status=effective_status,
                description=effective_description, source=source,
                source_model_id=source_model_id,
                source_version_id=source_version_id,
            )
            self.db.add(row)
        else:
            row.kind = kind
            row.name = name
            row.uri = uri
            row.size_bytes = size_bytes
            row.uploaded_by = actor
            row.framework = framework
            row.task = task
            row.status = effective_status
            row.description = effective_description
            row.source = source
            row.source_model_id = source_model_id
            row.source_version_id = source_version_id
        # Persist immediately: uploads are multi-file API requests and every
        # other NF service commits explicitly (no request-level commit).
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise BaseModelConflict(
                "the base-model name or registry version was published concurrently; "
                "reload the pool and retry"
            ) from exc
        return row

    # -- reconcile (legacy entries + backfill) ------------------------------

    def reconcile_with_s3(self, tenant_id: str = "default") -> int:
        """Align pool rows with what S3 already holds.

        Migrates legacy root-level model directories into ``llm/`` (copy then
        delete), and backfills missing rows for files already present under
        ``cv/`` or ``llm/``. Returns the number of rows ensured.
        """
        ensured = 0
        root = f"/buckets/{self.bucket}/{_LEGACY_ROOT}"
        try:
            entries = self.s3.list_entries(root)
        except Exception as exc:  # noqa: BLE001
            logger.warning("base model reconcile skipped: %s", exc)
            return 0
        for e in entries:
            if not e.is_dir or e.name in ("cv", "llm"):
                continue
            self._migrate_legacy_dir(e.name, tenant_id)
        ensured += self._backfill_kind(tenant_id, "cv")
        ensured += self._backfill_kind(tenant_id, "llm")
        return ensured

    def _migrate_legacy_dir(self, name: str, tenant_id: str) -> None:
        """Move a legacy base-models/<name>/ directory into llm/<name>/."""
        src_prefix = f"/buckets/{self.bucket}/{_LEGACY_ROOT}/{name}"
        dst_prefix = self._llm_filer(name)
        for path in self.s3.walk(src_prefix):
            rel = path[len(src_prefix):].lstrip("/")
            try:
                content = self.s3.read_object(path)
            except Exception:
                # Another replica migrating concurrently may have already
                # copied and deleted this object; nothing to do for it.
                continue
            self.s3.put_object(f"{dst_prefix}/{rel}", content)
            self.s3.delete_object(path)
        logger.info("migrated legacy base model %s -> llm/", name)

    def _backfill_kind(self, tenant_id: str, kind: str) -> int:
        """Create missing pool rows from existing cv/ or llm/ S3 content."""
        prefix = f"/buckets/{self.bucket}/base-models/{kind}"
        count = 0
        if kind == "cv":
            files = self.s3.list_files_with_size(prefix)
            for rel, size in files:
                uri = self._cv_uri(rel)
                if self._row_exists(tenant_id, kind, rel):
                    continue
                self.db.add(BaseModel(
                    id=new_id("bm"), tenant_id=tenant_id, kind=kind, name=rel,
                    uri=uri, size_bytes=size, uploaded_by="s3-reconcile",
                    framework=infer_framework(rel), task=infer_cv_task(rel),
                    status="original", source="s3-reconcile",
                ))
                count += 1
            self.db.flush()
            return count
        for e in self.s3.list_entries(prefix):
            if not e.is_dir or self._row_exists(tenant_id, kind, e.name):
                continue
            dir_prefix = f"{prefix}/{e.name}"
            size = sum(sz for _, sz in self.s3.list_files_with_size(dir_prefix))
            self.db.add(BaseModel(
                id=new_id("bm"), tenant_id=tenant_id, kind=kind, name=e.name,
                uri=self._llm_uri(e.name), size_bytes=size,
                uploaded_by="s3-reconcile", framework="pytorch", task="llm",
                status="original", source="s3-reconcile",
            ))
            count += 1
        self.db.flush()
        return count

    def _row_exists(self, tenant_id: str, kind: str, name: str) -> bool:
        """Return whether a pool row for the triple already exists."""
        return self.db.scalar(select(BaseModel.id).where(
            BaseModel.tenant_id == tenant_id,
            BaseModel.kind == kind,
            BaseModel.name == name,
        )) is not None

    # -- output -------------------------------------------------------------

    def _serialize_rows(
        self, tenant_id: str, rows: list[BaseModel],
    ) -> list[dict[str, Any]]:
        """Serialize rows with tenant-scoped source model/version display fields.

        Lineage names are read from the current registry rows rather than
        duplicated in the pool table. Publication deletion is blocked while a
        reference exists, so these joins normally resolve; missing lineage is
        surfaced as null rather than inventing a source name.
        """
        version_ids = [row.source_version_id for row in rows if row.source_version_id]
        versions: dict[str, ModelVersion] = {}
        models: dict[str, Model] = {}
        if version_ids:
            version_rows = self.db.scalars(select(ModelVersion).where(and_(
                ModelVersion.tenant_id == tenant_id,
                ModelVersion.id.in_(list(dict.fromkeys(version_ids))),
            ))).all()
            versions = {row.id: row for row in version_rows}
            model_ids = [row.model_id for row in version_rows]
            if model_ids:
                model_rows = self.db.scalars(select(Model).where(and_(
                    Model.tenant_id == tenant_id,
                    Model.id.in_(list(dict.fromkeys(model_ids))),
                ))).all()
                models = {row.id: row for row in model_rows}

        out: list[dict[str, Any]] = []
        for row in rows:
            item = self._dict(row)
            version = versions.get(row.source_version_id or "")
            model = models.get(version.model_id if version else "")
            meta = (version.metadata_ or {}) if version else {}
            source_label = str(meta.get("label") or (version.description if version else "") or "")
            item.update({
                "source_model_name": model.name if model else None,
                "source_version": version.version if version else None,
                "source_label": source_label or None,
            })
            out.append(item)
        return out

    @staticmethod
    def _dict(r: BaseModel) -> dict[str, Any]:
        """Serialize stored pool fields; source display names are enriched separately."""
        return {
            "id": r.id,
            "kind": r.kind,
            "name": r.name,
            "uri": r.uri,
            "size_bytes": json_safe_int64(r.size_bytes),
            "framework": r.framework or "pytorch",
            "task": r.task or "detection",
            "status": r.status or "develop",
            "description": r.description or "",
            "source": r.source or "manual",
            "source_model_id": r.source_model_id,
            "source_version_id": r.source_version_id,
            "source_model_name": None,
            "source_version": None,
            "source_label": None,
            "uploaded_by": r.uploaded_by,
            "created_at": r.created_at.isoformat() if getattr(r, "created_at", None) else None,
        }
