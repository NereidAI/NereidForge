# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Read model repositories, NF S3 prefixes, and approved NFS model directories.

Hub access is limited to fixed provider origins (or the operator's HF_ENDPOINT),
never caller-supplied URLs. Repository listings are pinned to a resolved
revision, normalized as relative artifact paths, and capped before a worker
downloads anything. NFS listings never read or copy model bytes. Redirected CDN
hosts never receive provider credentials.
"""
from __future__ import annotations

import base64
import hashlib
import os
import posixpath
import re
import time
import urllib.parse
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.core.config import NFS_ROOT_ID_PATTERN, ModelNfsRootConfig, config
from app.services.model_format import normalize_artifact_relative_path

SOURCE_HUGGINGFACE = "huggingface"
SOURCE_MODELSCOPE = "modelscope"
SOURCE_S3 = "s3"
SOURCE_NFS = "nfs"
IMPORT_SOURCES = (SOURCE_HUGGINGFACE, SOURCE_MODELSCOPE, SOURCE_S3, SOURCE_NFS)

_REPO_ID = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)
_REVISION = re.compile(r"^[A-Za-z0-9._/-]+$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
# Provider commit IDs are normally 40 hex characters; accept longer SHA-256
# Git object IDs as well, but never treat an unresolved branch as immutable.
_COMMIT_SHA = re.compile(r"^[0-9a-fA-F]{40,64}$")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class ModelImportError(ValueError):
    """Report a repository, revision, credential, or artifact input error."""


class ModelImportUpstreamError(RuntimeError):
    """Report a transport or provider-response failure without signed URLs."""


def import_artifact_layout(source: str) -> str:
    """Return the persisted bundle-layout id for one remote import source.

    Preview, task creation, and the Worker must share this mapping so primary
    selection and capability validation cannot disagree before registration.
    """
    if source == SOURCE_S3:
        return "s3-prefix"
    if source == SOURCE_NFS:
        return "nfs"
    if source in (SOURCE_HUGGINGFACE, SOURCE_MODELSCOPE):
        return "repository"
    raise ModelImportError(f"unsupported import source: {source}")


@dataclass
class ImportFile:
    """Describe one remote regular file before it is downloaded."""

    path: str
    size: int = 0
    sha256: str = ""
    source_uri: str = ""

    def preview_dict(self) -> dict[str, Any]:
        """Return the public preview representation without source credentials."""
        return {
            "path": self.path,
            "size": self.size,
            "sha256": self.sha256,
        }


@dataclass
class ImportSnapshot:
    """Hold one complete, bounded repository listing."""

    source: str
    repo_id: str = ""
    requested_revision: str = ""
    resolved_revision: str = ""
    files: list[ImportFile] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        """Return the sum of advertised file sizes."""
        return sum(item.size for item in self.files)


def normalize_repo_id(value: str) -> str:
    """Validate an ``owner/name`` repository identifier instead of a URL."""
    repo = str(value or "").strip()
    if not _REPO_ID.fullmatch(repo) or ".." in repo.split("/"):
        raise ModelImportError("repo_id must be a valid owner/name identifier")
    return repo


def normalize_revision(value: str) -> str:
    """Validate a branch, tag, or commit SHA used as one path/query component."""
    revision = str(value or "").strip()
    if not revision:
        return ""
    if (
        len(revision) > 200
        or not _REVISION.fullmatch(revision)
        or revision.startswith("/")
        or "//" in revision
        or ".." in revision.split("/")
    ):
        raise ModelImportError("revision contains unsupported characters")
    return revision


def normalize_source_uri(value: str) -> tuple[str, str]:
    """Validate an NF-bucket ``s3://`` object or prefix and return bucket/key."""
    uri = str(value or "").strip()
    if not uri.startswith("s3://"):
        raise ModelImportError("S3 import source_uri must use s3://")
    rest = uri[len("s3://"):]
    bucket, separator, key = rest.partition("/")
    expected = str(config.storage.bucket or "nereidforge")
    if bucket != expected or not separator or not key:
        raise ModelImportError(
            f"S3 import source must identify an object or prefix in bucket {expected}"
        )
    if any(part in ("", ".", "..") for part in key.split("/") if part):
        raise ModelImportError("S3 source_uri contains an unsafe path segment")
    return bucket, key


@dataclass(frozen=True)
class NfsSource:
    """Identify one approved NFS model directory without exposing its local mount.

    The root id is the only user-visible part of ``nfs://<root-id>/<relative>``.
    ``server``/``export`` are administrator-controlled deployment facts used to
    validate the approved mount and derive the version's server-side path.
    """

    root_id: str
    server: str
    export: str
    mount_path: str
    relative_path: str

    def uri(self, relative_path: str = "") -> str:
        """Return the canonical NFS URI for this source or one relative member."""
        relative = self.relative_path
        if relative_path:
            relative = posixpath.join(relative, normalize_artifact_relative_path(relative_path))
        return f"nfs://{self.root_id}/{urllib.parse.quote(relative, safe='/')}"

    def remote_path(self, relative_path: str = "") -> str:
        """Return the absolute server-side export path for the model directory."""
        relative = self.relative_path
        if relative_path:
            relative = posixpath.join(relative, normalize_artifact_relative_path(relative_path))
        export = "/" + str(self.export).strip("/")
        return posixpath.normpath(posixpath.join(export, relative))

    def with_relative_path(self, relative_path: str) -> "NfsSource":
        """Return the same approved root anchored at another normalized path."""
        return NfsSource(
            root_id=self.root_id,
            server=self.server,
            export=self.export,
            mount_path=self.mount_path,
            relative_path=normalize_artifact_relative_path(relative_path),
        )


def configured_nfs_roots(
    system_config: dict[str, Any] | None = None,
) -> list[ModelNfsRootConfig]:
    """Return persisted admin NFS roots, or deployment-file roots when unset.

    The Settings UI stores the validated list in platform system_config. The
    key's absence preserves YAML/Helm-managed installations; an explicit empty
    list disables NFS even when a lower-priority file still contains roots.
    """
    if system_config is None or "model_nfs_roots" not in system_config:
        return list(config.storage.model_nfs_roots)
    raw = system_config.get("model_nfs_roots")
    if not isinstance(raw, list):
        raise ModelImportError("model_nfs_roots system configuration must be a list")
    try:
        return [ModelNfsRootConfig.model_validate(item) for item in raw]
    except ValueError as exc:
        raise ModelImportError("invalid NFS root system configuration") from exc


def split_nfs_endpoint(endpoint: str) -> tuple[str, str]:
    """Split one administrator-entered ``server:/absolute/export`` endpoint."""
    raw = str(endpoint or "").strip()
    server, separator, export = raw.partition(":")
    if not separator or not server or not export.startswith("/"):
        raise ModelImportError("NFS endpoint must use server:/absolute/export")
    return server, export


def list_public_nfs_roots(
    tenant: str, roots: list[ModelNfsRootConfig] | None = None,
) -> list[dict[str, str]]:
    """Return NFS root aliases and labels available to one tenant.

    Server paths and local mount points are deliberately omitted from the
    public catalog. An empty tenant allowlist grants no access; ``*`` is the
    explicit all-tenant opt-in for an administrator-managed shared library.
    """
    result = []
    for root in (config.storage.model_nfs_roots if roots is None else roots):
        allowed = set(root.tenants or [])
        if "*" not in allowed and tenant not in allowed:
            continue
        result.append({"id": root.id, "label": root.label or root.id})
    return result


def _nfs_root(
    root_id: str, tenant: str, roots: list[ModelNfsRootConfig] | None = None,
) -> Any:
    """Find one configured root authorized for the tenant or raise a safe error."""
    if not re.fullmatch(NFS_ROOT_ID_PATTERN, root_id):
        raise ModelImportError("NFS source must identify a configured root")
    for root in (config.storage.model_nfs_roots if roots is None else roots):
        if root.id != root_id:
            continue
        allowed = set(root.tenants or [])
        if "*" not in allowed and tenant not in allowed:
            raise ModelImportError("NFS source is not available for this tenant")
        if (
            not root.server.strip()
            or not root.export.startswith("/")
            or ".." in root.export.split("/")
            or not root.mount_path.startswith("/")
        ):
            raise ModelImportError(f"NFS root {root_id} has invalid server path configuration")
        return root
    raise ModelImportError("NFS source is not configured")


def parse_nfs_uri(
    source_uri: str,
    tenant: str = "default",
    roots: list[ModelNfsRootConfig] | None = None,
) -> NfsSource:
    """Parse and authorize ``nfs://<configured-root>/<relative-model-path>``."""
    raw = str(source_uri or "").strip()
    parts = urlsplit(raw)
    if (
        parts.scheme != "nfs"
        or not parts.netloc
        or parts.query
        or parts.fragment
        or "@" in parts.netloc
        or ":" in parts.netloc
    ):
        raise ModelImportError(
            "NFS source_uri must use nfs://<configured-root-id>/<relative-path>"
        )
    root = _nfs_root(parts.netloc, tenant, roots)
    if not parts.path.startswith("/") or parts.path.startswith("//"):
        raise ModelImportError("NFS source must include a relative model directory")
    try:
        # Remove exactly the URI separator. The shared normalizer still rejects
        # an encoded leading slash, parent traversal, backslashes, and '.'/'..'.
        relative = normalize_artifact_relative_path(
            urllib.parse.unquote(parts.path[1:])
        )
    except ValueError as exc:
        raise ModelImportError(f"invalid NFS model path: {exc}") from exc
    return NfsSource(
        root_id=root.id,
        server=root.server.strip(),
        export=root.export,
        mount_path=root.mount_path,
        relative_path=relative,
    )


def _nfs_resolve(source: NfsSource, relative_path: str, *, directory: bool) -> Path:
    """Resolve one path below the approved root without following symlinks out."""
    relative = source.relative_path
    if relative_path:
        relative = posixpath.join(relative, normalize_artifact_relative_path(relative_path))
    try:
        root = Path(source.mount_path).resolve(strict=True)
    except OSError as exc:
        raise ModelImportError("NFS model root is unavailable") from exc
    try:
        resolved = (root / relative).resolve(strict=True)
        resolved.relative_to(root)
    except FileNotFoundError as exc:
        missing = source.relative_path if directory and not relative_path else relative
        raise ModelImportError(f"NFS model path does not exist: {missing}") from exc
    except (OSError, ValueError) as exc:
        raise ModelImportError("NFS model path is unavailable or escapes the approved root") from exc
    if directory and not resolved.is_dir():
        raise ModelImportError(f"NFS model directory does not exist: {source.relative_path}")
    if not directory and not resolved.is_file():
        raise ModelImportError(f"NFS model file does not exist: {relative}")
    return resolved


def resolve_nfs_directory(source: NfsSource) -> Path:
    """Return the existing local model directory for one authorized NFS source."""
    return _nfs_resolve(source, "", directory=True)


def resolve_nfs_file(source: NfsSource, relative_path: str) -> Path:
    """Return one existing regular file below an authorized NFS model directory."""
    return _nfs_resolve(source, relative_path, directory=False)


@dataclass(frozen=True)
class NfsMount:
    """Describe one Linux NFS mount entry relevant to administrator connection tests."""

    target: str
    source: str
    mount_root: str
    read_only: bool


def _decode_mountinfo_path(value: str) -> str:
    """Decode the octal escapes used by Linux mountinfo for spaces and backslashes."""
    return re.sub(
        r"\\([0-7]{3})",
        lambda match: chr(int(match.group(1), 8)),
        value,
    )


def _parse_nfs_mountinfo(text: str) -> list[NfsMount]:
    """Parse NFS entries from ``/proc/self/mountinfo`` without invoking mount tools."""
    mounts: list[NfsMount] = []
    for line in text.splitlines():
        fields = line.split()
        try:
            separator = fields.index("-")
        except ValueError:
            continue
        if len(fields) < separator + 4 or fields[separator + 1] not in {"nfs", "nfs4"}:
            continue
        options = set(fields[5].split(","))
        super_options = set(fields[separator + 3].split(","))
        mounts.append(NfsMount(
            target=_decode_mountinfo_path(fields[4]),
            source=_decode_mountinfo_path(fields[separator + 2]),
            mount_root=_decode_mountinfo_path(fields[3]),
            read_only="ro" in options or "ro" in super_options,
        ))
    return mounts


def _read_nfs_mounts() -> list[NfsMount]:
    """Read the API process's current mount namespace."""
    try:
        text = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelImportError("cannot inspect the API process mount table") from exc
    return _parse_nfs_mountinfo(text)


def _normalized_nfs_export(value: str) -> str:
    """Normalize one absolute NFS export path for mount-source comparison."""
    normalized = posixpath.normpath(value or "/")
    return normalized if normalized.startswith("/") else ""


def verify_nfs_root_mount(root: ModelNfsRootConfig) -> None:
    """Verify an administrator endpoint against the API's actual NFS mount.

    Database settings alone cannot attach a Kubernetes volume. Requiring an
    exact mountpoint and matching server/export prevents a plain host directory
    or a different export from being reported as a successful connection. The
    Worker has a separate mount namespace and is intentionally not claimed as
    verified by this API-only check.
    """
    try:
        directory = Path(root.mount_path).resolve(strict=True)
        if not directory.is_dir():
            raise ModelImportError(f"NFS mount path is not a directory: {root.mount_path}")
        # scandir() itself can succeed before NFS reads directory entries; force
        # one entry lookup so an unreachable or inaccessible export fails here.
        with os.scandir(directory) as entries:
            next(entries, None)
    except ModelImportError:
        raise
    except FileNotFoundError as exc:
        raise ModelImportError(
            f"NFS mount path does not exist: {root.mount_path}; create the "
            "directory and mount the export in this process's namespace"
        ) from exc
    except OSError as exc:
        raise ModelImportError(
            f"NFS mount path is unavailable or unreadable: {root.mount_path}"
        ) from exc

    target = str(directory)
    matching = [mount for mount in _read_nfs_mounts() if mount.target == target]
    if not matching:
        raise ModelImportError(
            "the API mount path is not a separate NFS mount; mount the approved "
            f"export at {root.mount_path} and restart the API/Worker after any "
            "deployment definition change"
        )
    mount = matching[-1]
    if not mount.read_only:
        raise ModelImportError(f"the NFS mount at {root.mount_path} is not read-only")

    actual_server, separator, actual_export = mount.source.partition(":")
    expected_export = _normalized_nfs_export(root.export)
    root_export = _normalized_nfs_export(mount.mount_root)
    source_export = _normalized_nfs_export(actual_export)
    candidates = {source_export}
    if source_export and root_export:
        candidates.add(_normalized_nfs_export(posixpath.join(source_export, root_export)))
    if (
        not separator
        or actual_server.lower() != root.server.lower()
        or expected_export not in candidates
    ):
        raise ModelImportError(
            f"the mount at {root.mount_path} uses {mount.source}, "
            f"not {root.server}:{root.export}"
        )


def _nfs_snapshot(
    source_uri: str,
    tenant: str,
    max_files: int,
    roots: list[ModelNfsRootConfig] | None = None,
) -> ImportSnapshot:
    """Inventory a regular-file NFS model directory without reading file contents.

    Every symlink target must remain inside the selected model directory;
    otherwise the predictor's read-only mount of that directory would expose a
    broken link or a path outside the administrator-approved model version.
    """
    source = parse_nfs_uri(source_uri, tenant, roots)
    directory = resolve_nfs_directory(source)
    visited = {directory}
    files: list[ImportFile] = []

    def walk(current: Path, relative_dir: str) -> None:
        """Visit one directory while preserving its paths relative to the model root."""
        if len(visited) > max_files:
            raise ModelImportError(
                f"NFS model directory contains more than {max_files} subdirectories"
            )
        try:
            scanner = os.scandir(current)
        except OSError as exc:
            raise ModelImportError(f"cannot read NFS model directory: {relative_dir or '.'}") from exc
        with scanner:
            for entry in scanner:
                relative = f"{relative_dir}/{entry.name}" if relative_dir else entry.name
                if len(relative) > 4096:
                    raise ModelImportError(f"NFS entry path is too long: {relative_dir}")
                try:
                    resolved = Path(entry.path).resolve(strict=True)
                    resolved.relative_to(directory)
                    if entry.is_dir(follow_symlinks=True):
                        if resolved in visited:
                            raise ModelImportError(
                                f"NFS directory symlink cycle or duplicate target at {relative}"
                            )
                        visited.add(resolved)
                        walk(Path(entry.path), relative)
                    elif entry.is_file(follow_symlinks=True):
                        size = int(entry.stat(follow_symlinks=True).st_size)
                        normalized = normalize_artifact_relative_path(relative)
                        files.append(ImportFile(
                            path=normalized,
                            size=size,
                            source_uri=source.uri(normalized),
                        ))
                        _check_file_limit(len(files), max_files)
                    else:
                        raise ModelImportError(f"unsupported non-regular NFS entry: {relative}")
                except ModelImportError:
                    raise
                except (OSError, ValueError) as exc:
                    raise ModelImportError(f"unsafe or unavailable NFS entry: {relative}") from exc

    walk(directory, "")
    return ImportSnapshot(source=SOURCE_NFS, files=files)


def _source_token_fernet() -> Fernet:
    """Derive a distinct model-import encryption key from the deployment JWT secret.

    HKDF domain separation prevents the stored-token encryption key from being
    the same value used to sign JWTs. Rotating the JWT secret makes still-queued
    task tokens undecryptable; affected imports must be submitted again.
    """
    secret = str(config.auth.jwt_secret or "")
    if not secret:
        raise ModelImportError(
            "private repository tokens require auth.jwt_secret or "
            "NEREIDFORGE_AUTH_JWT_SECRET to be configured"
        )
    key_material = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"nereidforge-model-import-v1",
        info=b"hub-token-encryption",
    ).derive(secret.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key_material))


def encrypt_source_token(token: str) -> str:
    """Encrypt an optional Hub token for the asynchronous worker's DB params.

    The API masks task parameters, and raw tokens are never placed there.
    Fernet provides authenticated encryption under the derived deployment key.
    """
    raw = str(token or "").strip()
    if not raw:
        return ""
    return "v1:" + _source_token_fernet().encrypt(raw.encode("utf-8")).decode("ascii")


def decrypt_source_token(ciphertext: str) -> str:
    """Decrypt a token created by :func:`encrypt_source_token` for worker use."""
    value = str(ciphertext or "")
    if not value:
        return ""
    if not value.startswith("v1:"):
        raise ModelImportError("stored repository token has an unsupported format")
    try:
        return _source_token_fernet().decrypt(value[3:].encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError) as exc:
        raise ModelImportError("stored repository token is invalid") from exc


def _provider_origin(url: str) -> str:
    """Return the scheme/host/port used to decide credential forwarding."""
    parts = urlsplit(url)
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def _huggingface_base() -> str:
    """Return the operator-overridable public Hugging Face API origin."""
    return str(os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def _modelscope_base() -> str:
    """Return the fixed public ModelScope API origin."""
    return "https://www.modelscope.cn"


def _provider_base(source: str) -> str:
    """Resolve the configured origin for one supported Hub provider."""
    if source == SOURCE_HUGGINGFACE:
        return _huggingface_base()
    if source == SOURCE_MODELSCOPE:
        return _modelscope_base()
    raise ModelImportError(f"unsupported import source: {source}")


def _provider_headers(source: str) -> dict[str, str]:
    """Return JSON accept headers for provider API calls."""
    del source
    return {"Accept": "application/json"}


def _open_provider_url(
    client: httpx.Client,
    url: str,
    *,
    source: str,
    base: str,
    token: str,
    stream: bool,
) -> httpx.Response:
    """Follow redirects without forwarding Hub credentials to another origin.

    ModelScope's legacy download route accepts either Bearer authentication or
    its session cookie, so both are sent only to the configured provider host.
    Signed CDN query parameters remain in the redirect URL but are never put in
    NF error messages or logs.
    """
    current = url
    for _hop in range(6):
        same_origin = _provider_origin(current) == _provider_origin(base)
        headers = _provider_headers(source)
        cookies: dict[str, str] = {}
        if same_origin and token:
            headers["Authorization"] = f"Bearer {token}"
            if source == SOURCE_MODELSCOPE:
                cookies["m_session_id"] = token
        request = client.build_request(
            "GET", current, headers=headers, cookies=cookies
        )
        response = client.send(request, stream=stream, follow_redirects=False)
        if response.status_code not in _REDIRECT_STATUSES:
            return response
        location = response.headers.get("Location", "")
        response.close()
        if not location:
            raise ModelImportUpstreamError(
                f"{source} returned a redirect without a Location header"
            )
        current = urljoin(current, location)
    raise ModelImportUpstreamError(f"{source} returned too many download redirects")


def _status_error(source: str, status: int, *, downloading: bool = False) -> None:
    """Translate common HTTP failures into actionable, non-secret messages."""
    action = "download" if downloading else "access"
    if status in (401, 403, 404):
        raise ModelImportError(
            f"{source} {action} failed: repository, revision, or file not found, "
            f"or credentials/approval are insufficient (HTTP {status})"
        )
    if status == 429:
        raise ModelImportUpstreamError(f"{source} rate limit reached (HTTP 429); retry later")
    if status >= 500:
        raise ModelImportUpstreamError(f"{source} service error (HTTP {status})")
    if status >= 400:
        raise ModelImportError(f"{source} rejected the import request (HTTP {status})")


def _request_json(
    url: str, *, source: str, base: str, token: str,
) -> tuple[Any, dict[str, dict[str, str]]]:
    """Fetch one JSON provider response with bounded retry for transient failures."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(
                timeout=httpx.Timeout(connect=15, read=60, write=30, pool=15),
                follow_redirects=False,
            ) as client:
                with closing(_open_provider_url(
                    client, url, source=source, base=base, token=token, stream=False,
                )) as response:
                    if response.status_code >= 400:
                        _status_error(source, response.status_code)
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise ModelImportUpstreamError(
                            f"{source} returned invalid JSON"
                        ) from exc
                    return payload, dict(response.links)
        except ModelImportError:
            raise
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise ModelImportUpstreamError(
        f"{source} connection failed: {last_error.__class__.__name__ if last_error else 'unknown'}"
    )


def _quote_path(path: str) -> str:
    """URL-escape every repository path segment while retaining separators."""
    return urllib.parse.quote(path, safe="/")


def _check_file_limit(count: int, maximum: int) -> None:
    """Stop repository enumeration at the configured model-version file cap."""
    if count > maximum:
        raise ModelImportError(
            f"model repository contains more than {maximum} files; narrow the "
            "source prefix or increase storage.model_upload_max_files deliberately"
        )


def _check_byte_limit(total: int, maximum: int) -> None:
    """Reject an advertised remote inventory above the import storage budget."""
    if total > maximum:
        raise ModelImportError(
            f"model repository exceeds the {maximum}-byte import limit; narrow "
            "the source prefix or increase storage.model_import_max_bytes deliberately"
        )


class _BoundedOutput:
    """Count bytes while boto3 streams an S3 object and stop past the remaining budget."""

    def __init__(self, stream: Any, maximum: int, path: str) -> None:
        """Wrap one binary output stream with an absolute byte allowance."""
        self._stream = stream
        self._maximum = maximum
        self._path = path
        self.written = 0

    def write(self, data: bytes) -> int:
        """Write one chunk only when the complete chunk stays within the allowance."""
        self.written += len(data)
        if self.written > self._maximum:
            raise ModelImportError(
                f"downloaded bytes for {self._path} exceed the remaining "
                f"{self._maximum}-byte import budget"
            )
        return self._stream.write(data)

    def flush(self) -> None:
        """Flush the wrapped file after a successful download."""
        self._stream.flush()


def _huggingface_snapshot(
    repo_id: str, revision: str, token: str, max_files: int,
) -> ImportSnapshot:
    """Resolve and recursively list a Hugging Face model repository."""
    source = SOURCE_HUGGINGFACE
    base = _huggingface_base()
    repo_path = urllib.parse.quote(repo_id, safe="/")
    if revision:
        endpoint = (
            f"{base}/api/models/{repo_path}/revision/"
            f"{urllib.parse.quote(revision, safe='/')}?expand=sha"
        )
    else:
        endpoint = f"{base}/api/models/{repo_path}?expand=sha"
    info, _ = _request_json(endpoint, source=source, base=base, token=token)
    if not isinstance(info, dict):
        raise ModelImportUpstreamError("Hugging Face repository metadata is invalid")
    resolved = str(info.get("sha") or "")
    if not resolved:
        raise ModelImportUpstreamError("Hugging Face did not return a revision SHA")

    files: list[ImportFile] = []
    next_url: str | None = (
        f"{base}/api/models/{repo_path}/tree/"
        f"{urllib.parse.quote(resolved, safe='/')}?recursive=true&expand=false"
    )
    visited: set[str] = set()
    while next_url:
        if next_url in visited:
            raise ModelImportUpstreamError("Hugging Face pagination repeated a page")
        visited.add(next_url)
        if _provider_origin(next_url) != _provider_origin(base):
            raise ModelImportUpstreamError("Hugging Face pagination left the provider origin")
        page, links = _request_json(next_url, source=source, base=base, token=token)
        if not isinstance(page, list):
            raise ModelImportUpstreamError("Hugging Face file listing is invalid")
        for entry in page:
            if not isinstance(entry, dict) or entry.get("type") == "directory":
                continue
            path = str(entry.get("path") or "")
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
            size = entry.get("size", lfs.get("size", 0))
            sha = str(lfs.get("oid") or "")
            files.append(ImportFile(
                path=path,
                size=int(size or 0),
                sha256=sha if _SHA256.fullmatch(sha) else "",
            ))
            _check_file_limit(len(files), max_files)
        next_link = links.get("next") or {}
        next_url = urljoin(next_url, str(next_link.get("url") or "")) if next_link else None
    return ImportSnapshot(
        source=source,
        repo_id=repo_id,
        requested_revision=revision,
        resolved_revision=resolved,
        files=files,
    )


def _modelscope_payload_ok(payload: Any) -> dict[str, Any]:
    """Validate ModelScope's business-level status even when HTTP is 200."""
    if not isinstance(payload, dict):
        raise ModelImportUpstreamError("ModelScope response is invalid")
    code = payload.get("Code")
    success = payload.get("Success")
    if success is False or code not in (None, 0, 200, "0", "200"):
        message = str(payload.get("Message") or "request failed")[:300]
        raise ModelImportError(f"ModelScope rejected the request: {message}")
    data = payload.get("Data")
    if not isinstance(data, dict):
        raise ModelImportUpstreamError("ModelScope response Data is missing")
    return data


def _modelscope_snapshot(
    repo_id: str, revision: str, token: str, max_files: int,
) -> ImportSnapshot:
    """Resolve a branch/tag and list ModelScope files with fail-closed truncation.

    The legacy recursive endpoint silently stops at 3000 entries. NF's default
    1000-file cap is already exceeded at that boundary, so refusing the listing
    is safer than registering a partial model.
    """
    source = SOURCE_MODELSCOPE
    base = _modelscope_base()
    repo_path = urllib.parse.quote(repo_id, safe="/")
    info_url = f"{base}/api/v1/models/{repo_path}"
    info_payload, _ = _request_json(info_url, source=source, base=base, token=token)
    info = _modelscope_payload_ok(info_payload)
    revisions_url = f"{base}/api/v1/models/{repo_path}/revisions"
    revisions_payload, _ = _request_json(
        revisions_url, source=source, base=base, token=token,
    )
    revisions = _modelscope_payload_ok(revisions_payload).get("RevisionMap") or {}
    branches = {
        str(item.get("Revision")): str(item.get("Sha"))
        for item in revisions.get("Branches", []) or []
        if isinstance(item, dict)
    }
    tags = {
        str(item.get("Revision")): str(item.get("Sha"))
        for item in revisions.get("Tags", []) or []
        if isinstance(item, dict)
    }
    requested = revision or str(info.get("Revision") or "")
    if requested in branches:
        resolved = branches[requested]
    elif requested in tags:
        resolved = tags[requested]
    elif revision and _COMMIT_SHA.fullmatch(revision):
        # An explicit commit SHA is already immutable. Listing and download use
        # that exact value, and task metadata records it for audit.
        resolved = revision
    elif revision:
        raise ModelImportError(
            f"ModelScope revision {revision!r} is not a known branch/tag or commit SHA; "
            "use a listed branch/tag or a full commit SHA"
        )
    else:
        raise ModelImportError(
            "ModelScope default branch could not be resolved to an immutable SHA; "
            "pass an explicit branch/tag or commit SHA"
        )
    if not resolved:
        raise ModelImportUpstreamError("ModelScope returned an empty revision SHA")

    query = urllib.parse.urlencode({
        "Revision": resolved,
        "Recursive": "true",
        "Root": "",
    })
    files_url = f"{base}/api/v1/models/{repo_path}/repo/files?{query}"
    files_payload, _ = _request_json(
        files_url, source=source, base=base, token=token,
    )
    data = _modelscope_payload_ok(files_payload)
    entries = data.get("Files") or []
    if len(entries) >= 3000:
        raise ModelImportError(
            "ModelScope listing reached its silent 3000-entry limit; import a "
            "narrower repository or a specific S3 prefix instead of a partial bundle"
        )
    files: list[ImportFile] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("Type") == "tree":
            continue
        path = str(entry.get("Path") or "")
        sha = str(entry.get("Sha256") or "")
        files.append(ImportFile(
            path=path,
            size=int(entry.get("Size") or 0),
            sha256=sha if _SHA256.fullmatch(sha) else "",
        ))
        _check_file_limit(len(files), max_files)
    return ImportSnapshot(
        source=source,
        repo_id=repo_id,
        requested_revision=revision,
        resolved_revision=resolved,
        files=files,
    )


def _s3_snapshot(source_uri: str, s3: Any, max_files: int) -> ImportSnapshot:
    """List one exact S3 object plus all objects below an optional key prefix.

    A non-slash source such as ``.../v1`` matches both that exact object and
    children under ``.../v1/`` but not unrelated keys beginning ``v1-other``.
    """
    bucket, key = normalize_source_uri(source_uri)
    client = s3.client
    prefix = key if key.endswith("/") else key + "/"
    files: list[ImportFile] = []
    kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": key}
    while True:
        response = client.list_objects_v2(**kwargs)
        for obj in response.get("Contents", []) or []:
            full_key = str(obj.get("Key") or "")
            if not full_key or full_key.endswith("/"):
                continue
            if full_key == key and not key.endswith("/"):
                relative = full_key.rsplit("/", 1)[-1]
            elif full_key.startswith(prefix):
                relative = full_key[len(prefix):]
            else:
                continue
            normalize_artifact_relative_path(relative)
            files.append(ImportFile(
                path=relative,
                size=int(obj.get("Size") or 0),
                source_uri=f"s3://{bucket}/{full_key}",
            ))
            _check_file_limit(len(files), max_files)
        if response.get("IsTruncated") and response.get("NextContinuationToken"):
            kwargs["ContinuationToken"] = response["NextContinuationToken"]
        else:
            break
    return ImportSnapshot(
        source=SOURCE_S3,
        repo_id="",
        resolved_revision="",
        files=files,
    )


def restrict_snapshot_to_selection(
    snapshot: ImportSnapshot, selected_files: list[str] | None,
) -> ImportSnapshot:
    """Restrict a normalized snapshot to the caller's explicit file subset.

    ``None`` keeps every listed file so older clients and full imports behave
    unchanged. An explicit empty list is rejected because a model version must
    contain at least one file. Every requested path must exactly match one
    normalized listing entry in the resolved revision; a stale or mistyped
    path fails closed instead of silently importing a smaller subset.
    """
    if selected_files is None:
        return snapshot
    try:
        selected = {
            normalize_artifact_relative_path(str(path))
            for path in selected_files
            if str(path or "").strip()
        }
    except ValueError as exc:
        raise ModelImportError(f"invalid selected file path: {exc}") from exc
    if not selected:
        raise ModelImportError("select at least one file to import")
    by_path = {item.path: item for item in snapshot.files}
    missing = sorted(selected.difference(by_path))
    if missing:
        shown = ", ".join(missing[:5])
        if len(missing) > 5:
            shown += f" (+{len(missing) - 5} more)"
        raise ModelImportError(
            "selected file(s) are not present in the resolved revision: " + shown
        )
    return ImportSnapshot(
        source=snapshot.source,
        repo_id=snapshot.repo_id,
        requested_revision=snapshot.requested_revision,
        resolved_revision=snapshot.resolved_revision,
        files=[item for item in snapshot.files if item.path in selected],
    )


def list_import_snapshot(
    *,
    source: str,
    repo_id: str = "",
    revision: str = "",
    source_uri: str = "",
    token: str = "",
    s3: Any = None,
    tenant: str = "default",
    nfs_roots: list[ModelNfsRootConfig] | None = None,
    max_files: int | None = None,
    max_bytes: int | None = None,
    selected_files: list[str] | None = None,
    enforce_byte_limit: bool = True,
) -> ImportSnapshot:
    """List one Hub/S3/NFS source, optionally selecting files and bounding bytes.

    Preview calls pass ``enforce_byte_limit=False`` so a repository whose full
    tree exceeds the import storage budget can still be inventoried for
    per-file selection. Create and Worker calls pass the chosen
    ``selected_files`` subset; the byte budget is then enforced on that subset
    rather than on the whole remote tree. Path normalization runs before
    selection so callers can name paths exactly as the preview returned them.
    """
    maximum = int(max_files or config.storage.model_upload_max_files)
    if maximum < 1:
        raise ModelImportError("model_upload_max_files must be at least one")
    byte_maximum = int(
        config.storage.model_import_max_bytes if max_bytes is None else max_bytes
    )
    if byte_maximum < 1:
        raise ModelImportError("model_import_max_bytes must be at least one")
    revision = normalize_revision(revision)
    if source == SOURCE_S3:
        if s3 is None:
            raise ModelImportError("S3 client is unavailable")
        snapshot = _s3_snapshot(source_uri, s3, maximum)
    elif source == SOURCE_NFS:
        snapshot = _nfs_snapshot(source_uri, tenant, maximum, nfs_roots)
    else:
        repo = normalize_repo_id(repo_id)
        if source == SOURCE_HUGGINGFACE:
            snapshot = _huggingface_snapshot(repo, revision, token, maximum)
        elif source == SOURCE_MODELSCOPE:
            snapshot = _modelscope_snapshot(repo, revision, token, maximum)
        else:
            raise ModelImportError(f"unsupported import source: {source}")
    try:
        for item in snapshot.files:
            item.path = normalize_artifact_relative_path(item.path)
    except ValueError as exc:
        raise ModelImportError(f"unsafe path in {source} repository: {exc}") from exc
    snapshot = restrict_snapshot_to_selection(snapshot, selected_files)
    if enforce_byte_limit:
        _check_byte_limit(snapshot.total_bytes, byte_maximum)
    return snapshot


def download_import_file(
    item: ImportFile,
    *,
    source: str,
    repo_id: str,
    revision: str,
    token: str,
    destination: str,
    s3: Any = None,
    max_bytes: int | None = None,
) -> int:
    """Download, size-bound, and digest-check one object, returning its byte count.

    ``max_bytes`` is the remaining total-import allowance for this object, not
    merely a comparison after download; both HTTP and S3 streams are stopped
    before they can exceed it. Advertised sizes and available provider SHA-256
    metadata are verified before the caller uploads the object to NF S3.
    """
    if max_bytes is not None:
        if max_bytes < 1 or (item.size and item.size > max_bytes):
            raise ModelImportError(
                f"import byte budget is insufficient for {item.path}"
            )
    if source == SOURCE_NFS:
        raise ModelImportError("NFS model files are registered in place and never copied")
    if source == SOURCE_S3:
        if s3 is None or not item.source_uri:
            raise ModelImportError("S3 source object is unavailable")
        bucket, key = normalize_source_uri(item.source_uri)
        with open(destination, "wb") as output:
            bounded = _BoundedOutput(
                output, max_bytes if max_bytes is not None else 2**63 - 1, item.path,
            )
            s3.client.download_fileobj(bucket, key, bounded)
    else:
        base = _provider_base(source)
        repo_path = urllib.parse.quote(repo_id, safe="/")
        safe_revision = urllib.parse.quote(revision, safe="/")
        if source == SOURCE_HUGGINGFACE:
            path = (
                f"{base}/{repo_path}/resolve/{safe_revision}/"
                f"{_quote_path(item.path)}"
            )
        elif source == SOURCE_MODELSCOPE:
            query = urllib.parse.urlencode({
                "Revision": revision,
                "FilePath": item.path,
            })
            path = f"{base}/api/v1/models/{repo_path}/repo?{query}"
        else:
            raise ModelImportError(f"unsupported import source: {source}")
        try:
            with httpx.Client(
                timeout=httpx.Timeout(connect=15, read=300, write=30, pool=15),
                follow_redirects=False,
            ) as client:
                with closing(_open_provider_url(
                    client, path, source=source, base=base,
                    token=token, stream=True,
                )) as response:
                    if response.status_code >= 400:
                        _status_error(source, response.status_code, downloading=True)
                    received = 0
                    with open(destination, "wb") as output:
                        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            received += len(chunk)
                            if max_bytes is not None and received > max_bytes:
                                raise ModelImportError(
                                    f"downloaded bytes for {item.path} exceed the "
                                    f"remaining {max_bytes}-byte import budget"
                                )
                            output.write(chunk)
        except ModelImportError:
            raise
        except httpx.HTTPError as exc:
            raise ModelImportUpstreamError(
                f"{source} download failed: {exc.__class__.__name__}"
            ) from exc

    actual_size = os.path.getsize(destination)
    if max_bytes is not None and actual_size > max_bytes:
        raise ModelImportError(
            f"downloaded bytes for {item.path} exceed the remaining import budget"
        )
    if item.size and actual_size != item.size:
        raise ModelImportError(
            f"downloaded size mismatch for {item.path}: expected {item.size}, "
            f"received {actual_size}"
        )
    if item.sha256:
        digest = hashlib.sha256()
        with open(destination, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != item.sha256.lower():
            raise ModelImportError(f"SHA-256 mismatch for imported file {item.path}")
    return actual_size
