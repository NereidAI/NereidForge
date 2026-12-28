#!/usr/bin/env python3
# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Plan and verify content-addressed development image publication.

The matrix composer owns inventory membership and tiering.  This module adds
the registry-aware decisions needed to avoid rebuilding an unchanged builder:

* hash the Dockerfile's literal ``COPY``/``ADD`` context closure, the
  Dockerfile itself, platforms, and the effective build arguments;
* resolve every ``FROM`` image through its ARG and pin that argument to the
  registry digest, including NF base images and mutable upstream bases;
* store the resulting fingerprint as an OCI manifest/index annotation;
* reuse a verified image when its fingerprint matches: prefer the floating
  alias, then fall back to prior immutable dev tags so an earlier failed run
  still saves rebuilding every image it already published;
* add the run's immutable tag to the reused digest without rewriting its
  original OCI revision/version provenance.

``GIT_SHA`` and ``BUILD_DATE`` are intentionally excluded from the fingerprint
because they are provenance labels, not build inputs.  A repository test keeps
them out of every other Dockerfile instruction.  Every other effective build
argument participates in the hash.  The two application images intentionally
remain on exact-SHA reuse: the frontend bakes ``VITE_APP_VERSION`` (the current
SHA) into its static bundle, so an older-SHA application is not input-equivalent
to a new commit.

The context parser understands the literal source forms used by the production
Dockerfiles.  Unsupported variable, wildcard, or bind-mount forms fall back to
hashing the whole context rather than guessing; an unsupported external
``COPY --from`` source is rejected because context hashing cannot represent
that dependency.  This is not a general Dockerfile parser, and mutable package
installs performed by ``RUN`` remain outside the fingerprint unless their
arguments or resolved base image change.  Registry authentication, network,
and malformed-manifest errors fail closed; only an explicit registry "not
found" response means that a reusable tag is absent.

ORAS 1.4 has no compare-and-swap operation for tag creation.  Preflight and
build-job absence checks plus post-write digest readback close ordinary races,
and a mismatch blocks floating aliases, but a writer that replaces an immutable
tag after the final readback remains an unavoidable registry-level TOCTOU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_build_matrix import (
    REQUIRED_ENV_ARGS,
    _validate_args,
    compose_matrices,
    load_inventory,
)

# FINGERPRINT_ANNOTATION is the OCI annotation carrying the complete input hash.
FINGERPRINT_ANNOTATION = "io.nereidai.forge.dev-input-fingerprint"

# FINGERPRINT_SCHEMA is the canonicalization version for input fingerprints.
FINGERPRINT_SCHEMA = "nf-dev-inputs/2"

# PLAN_SCHEMA is the plan contract consumed by final alias verification.
PLAN_SCHEMA = "nf-dev-publication-plan/2"

# PROVENANCE_ONLY_ARGS contains label values that do not alter the payload.
PROVENANCE_ONLY_ARGS = frozenset({"GIT_SHA", "BUILD_DATE"})

# APPLICATION_INVENTORY is the existing single source for app names/platforms.
APPLICATION_INVENTORY = Path("configs") / "application-image-inventory.json"

_DIGEST_RE = re.compile(r"^[a-z0-9][a-z0-9+._-]*:[0-9a-f]{32,}$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_DEV_VERSION_RE = re.compile(r"^0\.0\.0-dev-([0-9a-f]{7})(?:-r[0-9]+)?$")
_ARG_RE = re.compile(r"^ARG\s+([A-Za-z_][A-Za-z0-9_]*)(?:=(.*))?$")
_FROM_RE = re.compile(r"^FROM\s+(.*)$", re.IGNORECASE)
_VARIABLE_RE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}"
    r"|\$([A-Za-z_][A-Za-z0-9_]*)"
)


class RegistryError(RuntimeError):
    """RegistryError reports a failed or malformed OCI registry operation."""


class RegistryNotFound(RegistryError):
    """RegistryNotFound reports an explicit absent manifest or tag."""


def is_not_found_message(message: str) -> bool:
    """Return whether *message* is an explicit missing-manifest response.

    Authentication, authorization, network, TLS, and executable failures are
    checked first so they can never be misclassified as an absent tag.
    """
    lowered = message.lower()
    if not lowered:
        return False
    if any(
        token in lowered
        for token in (
            "command not found",
            "no such file or directory",
            "unauthorized",
            "forbidden",
            "authentication",
            "authoriz",
            "denied",
            "permission",
            "credential",
            "connection",
            "network",
            "timeout",
            "no such host",
            "dial ",
            "refused",
            "x509",
            "certificate",
            "tls",
        )
    ):
        return False
    return any(token in lowered for token in ("not found", "manifest unknown", "name unknown"))


class Oras:
    """Oras provides the small fail-closed OCI operations used by planning."""

    def __init__(self, config: str = "", executable: str = "oras") -> None:
        """Initialize an ORAS wrapper with an optional isolated config path."""
        self.config = config
        self.executable = executable

    def _run(self, arguments: list[str]) -> str:
        """Run ORAS and return stdout, translating missing-tag failures."""
        command = [self.executable, *arguments]
        if self.config:
            command.extend(["--registry-config", self.config])
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            if is_not_found_message(detail):
                raise RegistryNotFound(detail or "OCI artifact not found")
            raise RegistryError(f"oras {' '.join(arguments)} failed: {detail or result.returncode}")
        return result.stdout.strip()

    def resolve(self, reference: str) -> str | None:
        """Resolve *reference* to a digest, or return None when absent."""
        try:
            digest = self._run(["resolve", reference])
        except RegistryNotFound:
            return None
        if not _DIGEST_RE.fullmatch(digest):
            raise RegistryError(f"invalid digest for {reference}: {digest!r}")
        return digest

    def require(self, reference: str) -> str:
        """Resolve *reference* and raise when it is absent or malformed."""
        digest = self.resolve(reference)
        if digest is None:
            raise RegistryError(f"required OCI artifact is absent: {reference}")
        return digest

    def fetch_manifest(self, reference: str) -> dict[str, Any]:
        """Fetch and parse a manifest or index by tag or digest."""
        output = self._run(["manifest", "fetch", reference])
        try:
            manifest = json.loads(output)
        except json.JSONDecodeError as exc:
            raise RegistryError(f"invalid manifest JSON for {reference}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise RegistryError(f"manifest for {reference} is not a JSON object")
        return manifest

    def tag(self, repository: str, digest: str, tag: str) -> None:
        """Add *tag* to the exact *repository*@*digest* manifest."""
        self._run(["tag", f"{repository}@{digest}", tag])

    def list_tags(self, repository: str) -> list[str]:
        """Return the repository's tags, or an empty list when it is absent."""
        try:
            output = self._run(["repo", "tags", repository])
        except RegistryNotFound:
            return []
        return [line.strip() for line in output.splitlines() if line.strip()]


def _sha256_file(path: Path) -> str:
    """Hash one regular file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def hash_context(context: Path, selected_paths: list[str] | None = None) -> str:
    """Hash selected context paths and return a stable SHA-256 digest.

    Paths, file types, permission bits, symlink targets, and file contents are
    encoded as JSON records.  ``selected_paths=None`` hashes the whole context
    for unsupported Dockerfile syntax; an explicit list hashes only those
    literal ``COPY``/``ADD`` roots.  Ignore rules are deliberately not applied:
    hashing an ignored file is an over-invalidation, while omitting a file that
    Docker can copy would be unsafe.
    """
    if not context.is_dir():
        raise ValueError(f"build context is not a directory: {context}")
    digest = hashlib.sha256()
    digest.update(b"nf-dev-context/2\0")

    def visit(entry: Path, relative: str) -> None:
        """Append one entry and, for directories, all descendants."""
        mode = entry.lstat().st_mode & 0o7777
        record: dict[str, Any] = {
            "path": relative,
            "mode": f"{mode:o}",
        }
        if entry.is_symlink():
            record["type"] = "symlink"
            record["target"] = os.readlink(entry)
        elif entry.is_dir():
            record["type"] = "directory"
        elif entry.is_file():
            record["type"] = "file"
            record["sha256"] = _sha256_file(entry)
        else:
            raise ValueError(f"unsupported special file in build context: {entry}")
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
        if record["type"] == "directory":
            try:
                children = sorted(entry.iterdir(), key=lambda item: item.name)
            except OSError as exc:
                raise ValueError(f"cannot read build context directory {entry}: {exc}") from exc
            for child in children:
                visit(child, f"{relative}/{child.name}")

    if selected_paths is None:
        roots = sorted(context.iterdir(), key=lambda item: item.name)
        for root in roots:
            visit(root, root.name)
    else:
        for relative in sorted(set(selected_paths)):
            normalized = Path(relative)
            if normalized.is_absolute() or ".." in normalized.parts:
                raise ValueError(f"COPY source escapes the build context: {relative!r}")
            root = context / normalized
            if not root.exists() and not root.is_symlink():
                raise ValueError(f"COPY source is missing from build context: {relative}")
            visit(root, normalized.as_posix().rstrip("/") or ".")
    return digest.hexdigest()


def _dockerfile_stages(lines: list[str]) -> set[str]:
    """Return named and numeric stage references declared by FROM lines."""
    stages: set[str] = set()
    stage_index = 0
    for line in lines:
        from_match = _FROM_RE.match(line)
        if not from_match:
            continue
        stages.add(str(stage_index))
        stage_index += 1
        tokens = from_match.group(1).split()
        if len(tokens) >= 3 and tokens[-2].upper() == "AS":
            stages.add(tokens[-1])
    return stages


def dockerfile_context_sources(text: str) -> tuple[list[str], bool]:
    """Return literal context COPY roots and whether selective hashing is safe.

    The second result is ``False`` for syntax this small parser cannot resolve;
    callers must then hash the whole context.  ``COPY --from=<stage>`` copies
    only earlier build-stage outputs and contributes no context root.  An
    external ``--from`` image is a real dependency that context hashing cannot
    represent, so it raises instead of silently producing an incomplete hash.
    """
    lines = _logical_dockerfile_lines(text)
    stages = _dockerfile_stages(lines)
    sources: list[str] = []
    for line in lines:
        upper = line.upper()
        if upper.startswith("RUN ") and "--mount=type=bind" in line:
            # Bind mounts can read context or another stage directly.  Whole
            # context hashing is conservative only for the local-source form;
            # an external stage requires explicit dependency modeling.
            from_match = re.search(r"--mount=[^ ]*from=([^ ,]+)", line)
            if from_match and from_match.group(1) not in stages:
                raise ValueError(f"unsupported external RUN bind-mount source: {line}")
            return [], False
        if not (upper.startswith("COPY ") or upper.startswith("ADD ")):
            continue
        if line[4:].lstrip().startswith(("[", "<<")):
            return [], False
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError:
            return [], False
        if len(tokens) < 3:
            return [], False
        positional: list[str] = []
        copy_from: str | None = None
        for token in tokens[1:]:
            if token.startswith("--"):
                if token.startswith("--from="):
                    copy_from = token.split("=", 1)[1]
                    if copy_from not in stages:
                        raise ValueError(f"external COPY --from dependency is unsupported: {line}")
                continue
            positional.append(token)
        if copy_from is not None:
            # Every source in this instruction belongs to the earlier stage,
            # not to the local build context.
            continue
        if len(positional) < 2:
            return [], False
        for source in positional[:-1]:
            if "://" in source:
                # A remote ADD source is not pinned by a local content hash.
                raise ValueError(f"remote ADD/COPY source requires explicit pinning: {line}")
            if "$" in source or any(char in source for char in "*?["):
                return [], False
            sources.append(source)
    return sources, True


def _logical_dockerfile_lines(text: str) -> list[str]:
    """Join backslash-continued Dockerfile lines and strip comments."""
    logical: list[str] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        combined = (pending + line).strip()
        pending = ""
        if combined and not combined.startswith("#"):
            logical.append(combined)
    if pending:
        logical.append(pending.strip())
    return logical


def _expand_variable(value: str, variables: dict[str, str]) -> str:
    """Expand the Dockerfile variable forms used by base-image arguments."""

    def replace(match: re.Match[str]) -> str:
        """Replace one variable reference with its current value or default."""
        name = match.group(1) or match.group(3)
        fallback = match.group(2)
        current = variables.get(name, "")
        if current:
            return current
        return fallback if fallback is not None else ""

    return _VARIABLE_RE.sub(replace, value)


def dockerfile_base_arguments(text: str, build_args: dict[str, str]) -> list[tuple[str, str]]:
    """Return unique ``(ARG name, image reference)`` pairs for all FROM lines.

    Selected dev Dockerfiles expose every non-stage base through an ARG.  A
    direct external ``FROM`` is rejected because the workflow cannot pin it by
    digest without rewriting the Dockerfile.  Earlier named stages and
    ``scratch`` are not external bases and are omitted.
    """
    variables = dict(build_args)
    stages: set[str] = set()
    bases: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in _logical_dockerfile_lines(text):
        arg_match = _ARG_RE.match(line)
        if arg_match:
            name, default = arg_match.groups()
            if name not in variables and default is not None:
                variables[name] = _expand_variable(default, variables)
            continue
        from_match = _FROM_RE.match(line)
        if not from_match:
            continue
        tokens = from_match.group(1).split()
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if not tokens:
            raise ValueError(f"malformed FROM instruction: {line}")
        image_token = tokens[0]
        stage_name = ""
        if len(tokens) >= 3 and tokens[-2].upper() == "AS":
            stage_name = tokens[-1]
            stages.add(stage_name)
        expanded = _expand_variable(image_token, variables)
        if expanded == "scratch" or expanded in stages:
            continue
        variable_match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", image_token)
        if not variable_match:
            variable_match = re.fullmatch(r"\$([A-Za-z_][A-Za-z0-9_]*)", image_token)
        if not variable_match:
            raise ValueError(f"external FROM must use a named ARG so dev publication can pin it: {line}")
        name = variable_match.group(1)
        if not expanded or "$" in expanded:
            raise ValueError(f"cannot resolve base ARG {name!r} in FROM {line!r}")
        if name not in seen:
            bases.append((name, expanded))
            seen.add(name)
    return bases


def _split_image_reference(reference: str) -> tuple[str, str]:
    """Split an image reference into repository and tag/digest components."""
    digest_at = reference.find("@")
    if digest_at >= 0:
        return reference[:digest_at], reference[digest_at + 1 :]
    last_slash = reference.rfind("/")
    last_colon = reference.rfind(":")
    if last_colon > last_slash:
        return reference[:last_colon], reference[last_colon + 1 :]
    return reference, "latest"


def normalize_registry_reference(reference: str) -> str:
    """Normalize unqualified Docker Hub references for ORAS resolution."""
    repository, separator, version = reference.partition("@")
    if not separator:
        repository, tag = _split_image_reference(reference)
        version = tag
    first = repository.split("/", 1)[0]
    if "." not in first and ":" not in first and first != "localhost":
        if "/" not in repository:
            repository = f"docker.io/library/{repository}"
        else:
            repository = f"docker.io/{repository}"
    return f"{repository}@{version}" if separator else f"{repository}:{version}"


def _repository(reference: str) -> str:
    """Return the repository portion of a tag or digest reference."""
    return _split_image_reference(reference)[0]


def _is_nf_dependency(repository: str, dependency: str) -> bool:
    """Return whether *repository* is the expected NF dependency package."""
    return repository == f"ghcr.io/nereidai/{dependency}"


def effective_build_args(
    image: dict[str, Any],
    immutable: str,
    environment: dict[str, str] | os._Environ[str],
) -> dict[str, str]:
    """Resolve inventory argument tokens and add the constant dev VERSION.

    Bare tokens are read from the same job environment used by the build.
    ``@IMMUTABLE@`` remains a placeholder here and is replaced with the run tag
    before base resolution; successful planning rewrites NF bases to digests.
    """
    args: dict[str, str] = {"VERSION": "0.0.0-dev"}
    for spec in _validate_args(image):
        if "=" in spec:
            key, value = spec.split("=", 1)
            args[key] = value.replace("@IMMUTABLE@", immutable)
        else:
            args[spec] = environment.get(spec, "")
    return args


def load_application_platforms(root: Path) -> dict[str, list[str]]:
    """Load application names and platforms from the shared app inventory.

    The workflow keeps its static application build matrix because the frontend
    has extra version args; builder planning and tests use this same inventory
    to avoid maintaining a second production list of application platforms.
    """
    path = root / APPLICATION_INVENTORY
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read application inventory {path}: {exc}") from exc
    images = document.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("application inventory must contain a non-empty images list")
    result: dict[str, list[str]] = {}
    for image in images:
        name = image.get("name")
        platforms = image.get("platforms")
        if not isinstance(name, str) or not isinstance(platforms, list) or not platforms:
            raise ValueError("application inventory entry needs a name and platforms")
        if name in result:
            raise ValueError(f"duplicate application inventory entry: {name}")
        result[name] = platforms
    return result


def validate_required_build_args(image: dict[str, Any], args: dict[str, str]) -> None:
    """Fail before a vendor build when its mandatory wheel index is absent.

    Only images actually scheduled to build call this validator, so reusing an
    unchanged image does not require the current vendor secret or Actions var.
    Empty optional CPU/HF endpoints continue to mean pristine upstream sources.
    """
    missing = [name for name in _validate_args(image) if name in REQUIRED_ENV_ARGS and not args.get(name)]
    if missing:
        raise ValueError(
            f"{image['name']}: set {'/'.join(missing)} in GitHub Actions variables "
            "for this vendor build; no generic PyPI fallback is permitted"
        )


def validate_provenance_args(dockerfile_text: str, name: str) -> None:
    """Reject provenance-only ARGs used outside OCI label instructions.

    Fingerprints exclude ``GIT_SHA`` and ``BUILD_DATE`` because a new revision
    or build timestamp must not by itself force a rebuild.  That optimization
    is valid only while those values populate labels; any future ``RUN``,
    ``COPY``, or other instruction consuming them must invalidate the hash.
    """
    for line in _logical_dockerfile_lines(dockerfile_text):
        if re.search(r"\$(?:\{)?(?:GIT_SHA|BUILD_DATE)(?:\}|(?=[^A-Za-z0-9_]|$))", line):
            if not line.upper().startswith("LABEL"):
                raise ValueError(f"{name}: GIT_SHA/BUILD_DATE may be used only in LABEL instructions: {line}")


def resolve_image_inputs(
    image: dict[str, Any],
    root: Path,
    immutable: str,
    environment: dict[str, str] | os._Environ[str],
    oras: Oras,
    dependency_digests: dict[str, str] | None = None,
    context_cache: dict[str, str] | None = None,
    external_digest_cache: dict[str, str] | None = None,
    allow_pending_dependencies: bool = False,
    initial_args: dict[str, str] | None = None,
) -> tuple[dict[str, str], str]:
    """Resolve all base digests and return ``(extra build args, fingerprint)``.

    NF dependencies must already have a known digest unless
    *allow_pending_dependencies* is true; the pending form preserves their
    publication-tag reference for the post-base finalizer.  Other bases are
    resolved through ORAS unless the supplied args already pin a digest.
    *initial_args* carries the preflight-resolved external pins into dependent
    finalization and verification, avoiding a second mutable-tag resolution.
    The returned extra args contain every original inventory argument plus
    digest-pinned ARG values for defaults that were not explicit.
    """
    if initial_args is None:
        args = effective_build_args(image, immutable, environment)
    else:
        args = dict(initial_args)
        args.setdefault("VERSION", "0.0.0-dev")
    dockerfile_path = root / image["dockerfile"]
    dockerfile_bytes = dockerfile_path.read_bytes()
    dockerfile_text = dockerfile_bytes.decode("utf-8")
    validate_provenance_args(dockerfile_text, image["name"])
    dependency_digests = dependency_digests or {}
    for name, reference in dockerfile_base_arguments(dockerfile_text, args):
        repository = _repository(reference)
        dependency_name = next(
            (dependency for dependency in image.get("dependencies", []) if _is_nf_dependency(repository, dependency)),
            None,
        )
        if dependency_name is not None:
            digest = dependency_digests.get(dependency_name)
            if digest is None:
                if allow_pending_dependencies:
                    continue
                raise KeyError(f"pending NF dependency: {dependency_name}")
            if not _DIGEST_RE.fullmatch(digest):
                raise RegistryError(f"invalid digest for NF dependency {dependency_name}: {digest!r}")
        elif "@" in reference:
            digest = reference.rsplit("@", 1)[1]
            if not _DIGEST_RE.fullmatch(digest):
                raise RegistryError(f"invalid pinned external base for {image['name']}: {reference!r}")
        else:
            normalized = normalize_registry_reference(reference)
            if external_digest_cache is None:
                digest = oras.require(normalized)
            else:
                digest = external_digest_cache.get(normalized, "")
                if not digest:
                    digest = oras.require(normalized)
                    external_digest_cache[normalized] = digest
        args[name] = f"{repository}@{digest}"

    stamp_bytes = (root / "scripts" / "stamp-dev-image.sh").read_bytes()
    context = (root / image["context"]).resolve()
    copy_sources, selective = dockerfile_context_sources(dockerfile_text)
    selected_paths = copy_sources if selective else None
    context_key = json.dumps([str(context), selected_paths], sort_keys=True, separators=(",", ":"))
    if context_cache is None or context_key not in context_cache:
        context_digest = hash_context(context, selected_paths)
        if context_cache is not None:
            context_cache[context_key] = context_digest
    else:
        context_digest = context_cache[context_key]
    ignore_inputs = {}
    for label, ignore_path in (
        ("context", context / ".dockerignore"),
        ("dockerfile", dockerfile_path.with_name(dockerfile_path.name + ".dockerignore")),
    ):
        if ignore_path.is_file():
            ignore_inputs[label] = hashlib.sha256(ignore_path.read_bytes()).hexdigest()
    fingerprint_payload = {
        "schema": FINGERPRINT_SCHEMA,
        "image": image["name"],
        "context": image["context"],
        "context_sha256": context_digest,
        "dockerignore_sha256": ignore_inputs,
        "dockerfile_sha256": hashlib.sha256(dockerfile_bytes).hexdigest(),
        "stamp_sha256": hashlib.sha256(stamp_bytes).hexdigest(),
        "platforms": image["platforms"],
        "args": {key: value for key, value in sorted(args.items()) if key not in PROVENANCE_ONLY_ARGS},
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    extra_args = {key: value for key, value in args.items() if key != "VERSION"}
    return extra_args, fingerprint


def _manifest_annotations(manifest: dict[str, Any]) -> dict[str, str]:
    """Return string-valued OCI annotations from a manifest or index."""
    annotations = manifest.get("annotations", {})
    if not isinstance(annotations, dict):
        raise RegistryError("OCI annotations field is not an object")
    return {str(key): str(value) for key, value in annotations.items()}


def verify_platforms(name: str, manifest: dict[str, Any], platforms: list[str]) -> None:
    """Verify that a multi-platform index contains every requested platform."""
    if len(platforms) < 2:
        return
    children = manifest.get("manifests")
    if not isinstance(children, list):
        raise RegistryError(f"{name}: expected a multi-architecture manifest index")
    actual = {
        (
            item.get("platform", {}).get("os"),
            item.get("platform", {}).get("architecture"),
        )
        for item in children
        if isinstance(item, dict)
    }
    for platform in platforms:
        operating_system, architecture = platform.split("/", 1)
        if (operating_system, architecture) not in actual:
            raise RegistryError(f"{name}: missing required platform {platform} in {sorted(actual)}")


def _provenance(
    name: str,
    manifest: dict[str, Any],
    platforms: list[str],
) -> tuple[str, str, str | None]:
    """Validate and return ``(revision, version, input fingerprint)``."""
    annotations = _manifest_annotations(manifest)
    revision = annotations.get("org.opencontainers.image.revision", "")
    version = annotations.get("org.opencontainers.image.version", "")
    fingerprint = annotations.get(FINGERPRINT_ANNOTATION)
    if not _REVISION_RE.fullmatch(revision):
        raise RegistryError(f"{name}: invalid OCI source revision {revision!r}")
    match = _DEV_VERSION_RE.fullmatch(version)
    if not match or match.group(1) != revision[:7]:
        raise RegistryError(f"{name}: OCI version {version!r} does not match source revision {revision!r}")
    verify_platforms(name, manifest, platforms)
    return revision, version, fingerprint


def _image_repository(name: str) -> str:
    """Return the public GHCR repository for an NF image."""
    return f"ghcr.io/nereidai/{name}"


def _inspect_publication(
    oras: Oras,
    name: str,
    tag: str,
    platforms: list[str],
) -> dict[str, Any] | None:
    """Inspect an existing immutable tag and retain its actual provenance."""
    repository = _image_repository(name)
    digest = oras.resolve(f"{repository}:{tag}")
    if digest is None:
        return None
    manifest = oras.fetch_manifest(f"{repository}@{digest}")
    revision, version, fingerprint = _provenance(name, manifest, platforms)
    return {
        "digest": digest,
        "source_revision": revision,
        "source_version": version,
        "source_tag": version,
        "fingerprint": fingerprint,
    }


def _validate_existing(
    name: str,
    existing: dict[str, Any],
    current_revision: str,
    expected_version: str,
    fingerprint: str | None,
) -> bool:
    """Validate a publication tag and return True for a legacy exact-SHA image.

    A missing fingerprint is accepted only for the original same-SHA build;
    this lets an interrupted pre-change rerun finish.  Any different present
    fingerprint is an immutable-tag collision and fails closed.
    """
    actual_fingerprint = existing["fingerprint"]
    if actual_fingerprint is not None:
        if fingerprint is not None and actual_fingerprint != fingerprint:
            raise RegistryError(
                f"immutable collision for {name}:{expected_version}: "
                f"fingerprint={actual_fingerprint}, expected={fingerprint}"
            )
        if fingerprint is None:
            raise RegistryError(f"{name}: application publication unexpectedly has builder fingerprint")
        return False
    if existing["source_revision"] != current_revision or existing["source_version"] != expected_version:
        raise RegistryError(
            f"immutable collision for {name}:{expected_version}: legacy image revision="
            f"{existing['source_revision']!r}, version={existing['source_version']!r}"
        )
    return True


def _verified_floating_candidate(
    oras: Oras,
    name: str,
    floating: str,
    platforms: list[str],
    fingerprint: str,
) -> dict[str, Any] | None:
    """Return a floating image only when it matches *fingerprint* and source.

    A missing or different fingerprint means there is no reusable candidate.
    Once the desired fingerprint matches, malformed provenance or a missing
    source immutable tag is treated as a failed verification, not as a reason
    to silently build.
    """
    repository = _image_repository(name)
    digest = oras.resolve(f"{repository}:{floating}")
    if digest is None:
        return None
    manifest = oras.fetch_manifest(f"{repository}@{digest}")
    annotations = _manifest_annotations(manifest)
    if annotations.get(FINGERPRINT_ANNOTATION) != fingerprint:
        return None
    revision, version, actual_fingerprint = _provenance(name, manifest, platforms)
    source_digest = oras.require(f"{repository}:{version}")
    if source_digest != digest:
        raise RegistryError(f"{name}: floating digest {digest} does not match its source tag {version}@{source_digest}")
    return {
        "digest": digest,
        "source_revision": revision,
        "source_version": version,
        "source_tag": version,
        "fingerprint": actual_fingerprint,
    }


def _verified_immutable_candidate(
    oras: Oras,
    name: str,
    platforms: list[str],
    fingerprint: str,
) -> dict[str, Any] | None:
    """Return a prior immutable dev image carrying the matching *fingerprint*.

    The floating alias only moves after a complete successful run, so a failed
    run leaves its successful immutable builds unreachable through that alias.
    Scan prior immutable dev tags newest-listed first (ORAS returns GHCR tags
    in creation order, oldest first). A reused digest keeps its original OCI
    source version, so a newer immutable alias tag legitimately points at a
    manifest whose annotated source version is older; validate that manifest
    plus its provenance/platform/fingerprint and require the annotated source
    tag to still resolve to the same digest. A matching fingerprint with
    malformed provenance fails closed instead of falling back to a rebuild.
    """
    repository = _image_repository(name)
    for tag in reversed(oras.list_tags(repository)):
        if not _DEV_VERSION_RE.fullmatch(tag):
            continue
        try:
            manifest = oras.fetch_manifest(f"{repository}:{tag}")
        except RegistryNotFound:
            continue
        annotations = _manifest_annotations(manifest)
        if annotations.get(FINGERPRINT_ANNOTATION) != fingerprint:
            continue
        revision, version, actual_fingerprint = _provenance(name, manifest, platforms)
        digest = oras.require(f"{repository}:{tag}")
        source_digest = oras.require(f"{repository}:{version}")
        if source_digest != digest:
            raise RegistryError(
                f"{name}: immutable tag {tag} source tag {version} does not match its digest"
            )
        return {
            "digest": digest,
            "source_revision": revision,
            "source_version": version,
            "source_tag": version,
            "fingerprint": actual_fingerprint,
        }
    return None


def _prefer_newer_refresh(
    oras: Oras,
    name: str,
    floating: str,
    immutable: str,
    current_revision: str,
    platforms: list[str],
    fingerprint: str | None,
    exact: dict[str, Any],
) -> dict[str, Any] | None:
    """Prefer a same-SHA forced refresh over the protected canonical tag.

    The canonical ``0.0.0-dev-<sha7>`` tag can never be moved.  After a forced
    run at the same SHA, its floating alias points at a verified
    ``<canonical>-r<run-id>`` manifest.  Prefer that manifest on a later normal
    dispatch instead of rolling the floating alias back to the old canonical
    image.  Ordinary previous-commit floating images do not match this shape.
    """
    repository = _image_repository(name)
    floating_digest = oras.resolve(f"{repository}:{floating}")
    if floating_digest is None or floating_digest == exact["digest"]:
        return None
    manifest = oras.fetch_manifest(f"{repository}@{floating_digest}")
    annotations = _manifest_annotations(manifest)
    if annotations.get(FINGERPRINT_ANNOTATION) != fingerprint:
        return None
    # Do not let an unrelated old floating manifest block canonical reuse.
    # Full provenance/platform validation is reserved for a same-SHA refresh
    # whose version has the expected run-scoped shape.
    if annotations.get("org.opencontainers.image.revision") != current_revision:
        return None
    version = annotations.get("org.opencontainers.image.version", "")
    if not re.fullmatch(re.escape(immutable) + r"-r[0-9]+", version):
        return None
    revision, version, actual_fingerprint = _provenance(name, manifest, platforms)
    if actual_fingerprint != fingerprint:
        return None
    source_digest = oras.require(f"{repository}:{version}")
    if source_digest != floating_digest:
        raise RegistryError(f"{name}: refresh source tag {version} does not match floating digest")
    return {
        "digest": floating_digest,
        "source_revision": revision,
        "source_version": version,
        "source_tag": version,
        "fingerprint": actual_fingerprint,
    }


def _select_publication_target(
    oras: Oras,
    name: str,
    immutable: str,
    run_tag: str | None,
    force: bool,
    platforms: list[str],
) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None]:
    """Return ``(canonical, target, existing_at_target)`` for one image.

    A forced run fills a missing canonical SHA tag normally.  An occupied
    canonical tag is never moved: only that case selects the run-scoped audit
    tag for the replacement digest.  The caller records ``canonical`` so final
    verification can check both immutable tags.
    """
    canonical = _inspect_publication(oras, name, immutable, platforms)
    if not force or canonical is None:
        return canonical, immutable, canonical
    if run_tag is None:
        raise RegistryError(f"{name}: forced replacement of {immutable} requires a run tag")
    return canonical, run_tag, _inspect_publication(oras, name, run_tag, platforms)


def _new_build_result(
    platforms: list[str],
    revision: str,
    publication_tag: str,
    fingerprint: str | None,
    build_args: dict[str, str] | None = None,
    defer_fingerprint: bool = False,
) -> dict[str, Any]:
    """Return the plan entry for a manifest that still has to be built.

    ``build_args`` is present only for inventory-managed builders; its absence
    tells final verification that an application has no dependency fingerprint
    to recompute.
    """
    result = {
        "platforms": platforms,
        "fingerprint": fingerprint,
        "build": True,
        "defer_fingerprint": defer_fingerprint,
        "legacy": False,
        "digest": None,
        "source_revision": revision,
        "source_version": publication_tag,
        "source_tag": publication_tag,
        "publication_tag": publication_tag,
        "canonical": None,
    }
    if build_args is not None:
        result["build_args"] = build_args
    return result


def _application_plan(
    oras: Oras,
    name: str,
    platforms: list[str],
    immutable: str,
    run_tag: str | None,
    floating: str,
    current_revision: str,
    force: bool,
) -> dict[str, Any]:
    """Plan one application using exact-tag reuse and optional forced refresh."""
    canonical_exact, publication_tag, exact = _select_publication_target(
        oras, name, immutable, run_tag, force, platforms
    )
    canonical = None
    if exact is not None:
        legacy = _validate_existing(name, exact, current_revision, publication_tag, None)
        selected = exact
        if not force and publication_tag == immutable:
            refreshed = _prefer_newer_refresh(
                oras,
                name,
                floating,
                immutable,
                current_revision,
                platforms,
                None,
                exact,
            )
            if refreshed is not None:
                selected = refreshed
                canonical = dict(exact)
        elif publication_tag != immutable:
            canonical = dict(canonical_exact) if canonical_exact is not None else None
        return {
            "platforms": platforms,
            "fingerprint": None,
            "build": False,
            "defer_fingerprint": False,
            "legacy": legacy,
            "canonical": canonical,
            "publication_tag": publication_tag,
            **selected,
        }
    result = _new_build_result(platforms, current_revision, publication_tag, None)
    if publication_tag != immutable:
        result["canonical"] = dict(canonical_exact) if canonical_exact is not None else None
    return result


def plan_publication(
    document: dict[str, Any],
    profile: str,
    immutable: str,
    floating: str,
    current_revision: str,
    expected_count: int,
    environment: dict[str, str] | os._Environ[str],
    oras: Oras,
    root: Path = Path.cwd(),
    force: bool = False,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Resolve reuse for every selected image and build the workflow plan.

    NF dependencies are planned first.  If a base must be rebuilt, its
    dependents are marked for a deferred fingerprint because the new digest
    does not exist until the base build finishes.  The resulting matrices
    contain only images that actually need a build, while ``images`` retains
    provenance for final anonymous verification.
    """
    if force and (run_tag is None or not re.fullmatch(re.escape(immutable) + r"-r[0-9]+", run_tag)):
        raise ValueError("forced publication requires a run-scoped tag <immutable>-r<run-id>")
    if profile == "backend-frontend":
        application_platforms = load_application_platforms(root)
        names = list(application_platforms)
        if len(names) != expected_count:
            raise ValueError("backend-frontend expected count mismatch")
        images = {
            name: _application_plan(
                oras,
                name,
                application_platforms[name],
                immutable,
                run_tag,
                floating,
                current_revision,
                force,
            )
            for name in names
        }
        matrices = {"base": [], "dependent": []}
    else:
        selected = document["profiles"].get(profile)
        if selected is None:
            raise ValueError(f"unsupported builder profile: {profile!r}")
        if len(selected) != expected_count or len(set(selected)) != expected_count:
            raise ValueError(f"{profile}: selected {len(selected)} unique images, expected {expected_count}")
        inventory = {image["name"]: image for image in document["images"]}
        unknown = set(selected) - set(inventory)
        if unknown:
            raise ValueError(f"{profile}: unknown images {sorted(unknown)}")
        for name in selected:
            missing_dependencies = set(inventory[name].get("dependencies", [])) - set(selected)
            if missing_dependencies:
                raise ValueError(f"{name}: dependencies outside selected profile: {sorted(missing_dependencies)}")
        composed = compose_matrices(document, profile)
        context_cache: dict[str, str] = {}
        external_digest_cache: dict[str, str] = {}
        images = {}

        def plan_image(name: str) -> dict[str, Any]:
            """Plan one builder after all of its NF dependencies."""
            if name in images:
                return images[name]
            image = inventory[name]
            dependencies = image.get("dependencies", [])
            dependency_results = {dependency: plan_image(dependency) for dependency in dependencies}
            dependency_tags = {dependency: dependency_results[dependency]["source_tag"] for dependency in dependencies}
            pending = any(result["build"] for result in dependency_results.values())
            platforms = image["platforms"]
            canonical_exact, publication_tag, exact = _select_publication_target(
                oras, name, immutable, run_tag, force, platforms
            )
            if exact is not None and pending:
                raise RegistryError(
                    f"{name}:{publication_tag} already exists but an NF dependency must be "
                    "rebuilt under the same publication tag; refusing ambiguous recovery"
                )
            if pending:
                # Resolve and pin every external base now.  Only the NF base
                # digest remains unknown until the preceding build succeeds.
                extra_args, _ = resolve_image_inputs(
                    image,
                    root,
                    publication_tag,
                    environment,
                    oras,
                    context_cache=context_cache,
                    external_digest_cache=external_digest_cache,
                    allow_pending_dependencies=True,
                )
                validate_required_build_args(image, extra_args)
                result = _new_build_result(
                    platforms,
                    current_revision,
                    publication_tag,
                    "",
                    extra_args,
                    defer_fingerprint=True,
                )
                result["dependency_tags"] = dependency_tags
                if publication_tag != immutable:
                    result["canonical"] = dict(canonical_exact) if canonical_exact is not None else None
                images[name] = result
                return result

            dependency_digests = {dependency: dependency_results[dependency]["digest"] for dependency in dependencies}
            if any(not digest for digest in dependency_digests.values()):
                raise RegistryError(f"{name}: NF dependency has no verified digest")
            extra_args, fingerprint = resolve_image_inputs(
                image,
                root,
                publication_tag,
                environment,
                oras,
                dependency_digests,
                context_cache,
                external_digest_cache,
            )
            if exact is not None:
                selected_result = exact
                canonical = None
                legacy = False
                refreshed = None
                if not force and publication_tag == immutable:
                    refreshed = _prefer_newer_refresh(
                        oras,
                        name,
                        floating,
                        immutable,
                        current_revision,
                        platforms,
                        fingerprint,
                        exact,
                    )
                if refreshed is not None:
                    # The protected canonical tag may predate the forced
                    # refresh and therefore carry an older fingerprint.  That
                    # is not a collision when the floating run-tag manifest
                    # matches the current inputs and has a readable source.
                    if exact["fingerprint"] is None:
                        _validate_existing(name, exact, current_revision, immutable, fingerprint)
                    selected_result = refreshed
                    canonical = dict(exact)
                    canonical["legacy"] = exact["fingerprint"] is None
                else:
                    legacy = _validate_existing(name, exact, current_revision, publication_tag, fingerprint)
                    if publication_tag != immutable:
                        canonical = dict(canonical_exact) if canonical_exact is not None else None
                result = {
                    "platforms": platforms,
                    "build": False,
                    "defer_fingerprint": False,
                    "legacy": legacy,
                    "canonical": canonical,
                    "build_args": extra_args,
                    "dependency_tags": dependency_tags,
                    "publication_tag": publication_tag,
                    **selected_result,
                    "fingerprint": fingerprint,
                }
                images[name] = result
                return result

            if not force:
                candidate = _verified_floating_candidate(oras, name, floating, platforms, fingerprint)
                if candidate is None:
                    candidate = _verified_immutable_candidate(oras, name, platforms, fingerprint)
                if candidate is not None:
                    repository = _image_repository(name)
                    # Re-check immediately before promotion.  ORAS tag is not
                    # compare-and-swap, and the workflow concurrency group is
                    # the primary protection against overlapping publishers;
                    # this second lookup catches an intervening writer before
                    # this run attempts to move an existing immutable tag.
                    raced_digest = oras.resolve(f"{repository}:{publication_tag}")
                    if raced_digest is not None and raced_digest != candidate["digest"]:
                        raise RegistryError(
                            f"immutable collision for {name}:{publication_tag} appeared during reuse promotion"
                        )
                    if raced_digest is None:
                        oras.tag(repository, candidate["digest"], publication_tag)
                    tagged_digest = oras.require(f"{repository}:{publication_tag}")
                    if tagged_digest != candidate["digest"]:
                        raise RegistryError(f"{name}: immutable tag {publication_tag} changed during promotion")
                    print(
                        f"reused verified input fingerprint {fingerprint[:16]} "
                        f"from {candidate['source_version']} as {name}:{publication_tag}",
                        file=sys.stderr,
                    )
                    result = {
                        "platforms": platforms,
                        "build": False,
                        "defer_fingerprint": False,
                        "legacy": False,
                        "canonical": None,
                        "build_args": extra_args,
                        "dependency_tags": dependency_tags,
                        "publication_tag": publication_tag,
                        **candidate,
                        "fingerprint": fingerprint,
                    }
                    images[name] = result
                    return result

            validate_required_build_args(image, extra_args)
            print(f"build required for {name}: input fingerprint {fingerprint[:16]}", file=sys.stderr)
            result = _new_build_result(
                platforms,
                current_revision,
                publication_tag,
                fingerprint,
                extra_args,
            )
            result["dependency_tags"] = dependency_tags
            if publication_tag != immutable:
                result["canonical"] = dict(canonical_exact) if canonical_exact is not None else None
            images[name] = result
            return result

        for name in selected:
            plan_image(name)

        matrices = {"base": [], "dependent": []}
        for tier in ("base", "dependent"):
            for entry in composed[tier]:
                name = entry["name"]
                result = images[name]
                if not result["build"]:
                    continue
                build_args = result["build_args"]
                if isinstance(build_args, dict):
                    entry["build_args"] = "\n".join(f"{key}={value}" for key, value in build_args.items())
                else:
                    entry["build_args"] = build_args
                entry["input_fingerprint"] = result["fingerprint"]
                entry["defer_fingerprint"] = result["defer_fingerprint"]
                entry["publication_tag"] = result["publication_tag"]
                entry["dependency_tags"] = json.dumps(
                    result.get("dependency_tags", {}), sort_keys=True, separators=(",", ":")
                )
                matrices[tier].append(entry)

    return {
        "schema": PLAN_SCHEMA,
        "immutable": immutable,
        "run_tag": run_tag,
        "floating": floating,
        "revision": current_revision,
        "force": force,
        "selected": names if profile == "backend-frontend" else list(document["profiles"][profile]),
        "images": images,
        "matrices": matrices,
    }


def parse_build_args(value: str) -> dict[str, str]:
    """Parse the newline-delimited ``KEY=VALUE`` matrix representation."""
    args: dict[str, str] = {}
    for raw in value.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if "=" not in raw:
            raise ValueError(f"resolved build arg is not KEY=VALUE: {raw!r}")
        raw_key, argument_value = raw.split("=", 1)
        key = raw_key.strip()
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise ValueError(f"invalid resolved build arg name: {key!r}")
        if "\r" in argument_value or "\n" in argument_value:
            raise ValueError(f"build arg {key} contains a newline")
        # Keep the value verbatim: leading/trailing spaces can be significant.
        args[key] = argument_value
    return args


def finalize_dependent(
    name: str,
    immutable: str,
    root: Path,
    environment: dict[str, str] | os._Environ[str],
    oras: Oras,
    resolved_args: dict[str, str] | None = None,
    dependency_tags: dict[str, str] | None = None,
) -> dict[str, str]:
    """Resolve NF bases and finalize one dependent's input fingerprint.

    When supplied, *resolved_args* are the exact preflight arguments with
    external bases already pinned; no mutable external tag is resolved again.
    *dependency_tags* carries each base's verified source tag (canonical for
    an ordinary build/reuse, run-scoped for a newer forced refresh) so a mixed
    run cannot accidentally resolve every base from one tag.
    """
    document = load_inventory(root / "builders" / "image-inventory.json")
    image = next((item for item in document["images"] if item["name"] == name), None)
    if image is None:
        raise ValueError(f"unknown builder image: {name}")
    dependency_digests = {}
    for dependency in image.get("dependencies", []):
        tag = dependency_tags[dependency] if dependency_tags is not None else immutable
        if not tag:
            raise RegistryError(f"{name}: empty publication tag for NF dependency {dependency}")
        dependency_digests[dependency] = oras.require(f"{_image_repository(dependency)}:{tag}")
    args, fingerprint = resolve_image_inputs(
        image,
        root,
        immutable,
        environment,
        oras,
        dependency_digests,
        initial_args=resolved_args,
    )
    validate_required_build_args(image, args)
    return {
        "fingerprint": fingerprint,
        "build_args": "\n".join(f"{key}={value}" for key, value in args.items()),
    }


def _verify_expected_manifest(
    name: str,
    manifest: dict[str, Any],
    entry: dict[str, Any],
    *,
    canonical: bool = False,
) -> str:
    """Check one selected manifest's provenance and return its revision."""
    revision, version, actual_fingerprint = _provenance(name, manifest, entry["platforms"])
    if canonical:
        expected = entry["canonical"]
        if expected is None:
            raise RegistryError(f"{name}: missing canonical verification record")
    else:
        expected = entry
    if revision != expected["source_revision"] or version != expected["source_version"]:
        raise RegistryError(
            f"{name}: provenance mismatch: actual=({revision}, {version}), "
            f"expected=({expected['source_revision']}, {expected['source_version']})"
        )
    expected_fingerprint = expected.get("fingerprint")
    legacy = expected.get("legacy", entry.get("legacy", False))
    if expected_fingerprint and not legacy:
        if actual_fingerprint != expected_fingerprint:
            raise RegistryError(
                f"{name}: input fingerprint mismatch after publication: "
                f"{actual_fingerprint!r} != {expected_fingerprint!r}"
            )
    return revision


def _verification_order(plan: dict[str, Any], root: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Return dependency-first names and the inventory entries they need."""
    inventory_path = root / "builders" / "image-inventory.json"
    inventory: dict[str, dict[str, Any]] = {}
    if inventory_path.is_file():
        inventory = {image["name"]: image for image in load_inventory(inventory_path)["images"]}
    order: list[str] = []
    state: dict[str, int] = {}

    def visit(name: str) -> None:
        """Append one image after all of its NF dependencies."""
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            raise RegistryError(f"NF dependency cycle involving {name}")
        state[name] = 1
        for dependency in inventory.get(name, {}).get("dependencies", []):
            if dependency not in plan["images"]:
                raise RegistryError(f"{name}: dependency {dependency} is outside the plan")
            visit(dependency)
        state[name] = 2
        order.append(name)

    for name in plan["selected"]:
        visit(name)
    return order, inventory


def verify_plan(
    plan: dict[str, Any],
    oras: Oras,
    digest_file: Path,
    expected_revision: str,
    root: Path = Path.cwd(),
) -> dict[str, str]:
    """Anonymously verify all selected tags and write name-to-digest JSON.

    Reused manifests retain their old source revision and version.  The run's
    publication tag must point at the selected digest unless a same-SHA forced
    refresh intentionally leaves the protected canonical tag in place; that
    canonical manifest is verified separately in the latter case.  Builder
    fingerprints are recomputed from the preserved external pins and the
    verified NF dependency digests, including deferred dependents.
    """
    if plan.get("schema") != PLAN_SCHEMA:
        raise RegistryError("unsupported publication plan schema")
    if plan.get("revision") != expected_revision:
        raise RegistryError("publication plan revision does not match GITHUB_SHA")
    selected = plan["selected"]
    if len(selected) != len(set(selected)) or set(plan["images"]) != set(selected):
        raise RegistryError("publication plan image set does not match selected images")
    immutable = plan["immutable"]
    order, inventory = _verification_order(plan, root)
    context_cache: dict[str, str] = {}
    digests: dict[str, str] = {}
    for name in order:
        entry = plan["images"][name]
        if "build_args" in entry:
            image = inventory.get(name)
            if image is None:
                raise RegistryError(f"{name}: missing builder inventory entry")
            dependency_digests = {dependency: digests[dependency] for dependency in image.get("dependencies", [])}
            if any(not digest for digest in dependency_digests.values()):
                raise RegistryError(f"{name}: dependency digest unavailable during verification")
            _, expected_fingerprint = resolve_image_inputs(
                image,
                root,
                immutable,
                {},
                oras,
                dependency_digests,
                context_cache,
                initial_args=entry["build_args"],
            )
            planned_fingerprint = entry.get("fingerprint")
            if (
                not entry.get("defer_fingerprint", False)
                and planned_fingerprint
                and planned_fingerprint != expected_fingerprint
            ):
                raise RegistryError(f"{name}: publication plan fingerprint is inconsistent")
            entry["fingerprint"] = expected_fingerprint

        repository = _image_repository(name)
        target_tag = entry.get("publication_tag", immutable)
        if target_tag not in {immutable, plan.get("run_tag")}:
            raise RegistryError(f"{name}: unexpected publication target {target_tag!r}")
        target_digest = oras.require(f"{repository}:{target_tag}")
        canonical = entry.get("canonical")
        source_tag = entry["source_tag"]

        # On a later normal run, the protected canonical tag still names the
        # old image while the floating alias prefers a newer same-SHA refresh.
        # In every other case the per-image target is the selected manifest.
        canonical_refresh = canonical is not None and target_tag == immutable and source_tag != target_tag
        if canonical is not None:
            canonical_digest = oras.require(f"{repository}:{immutable}")
            if canonical_digest != canonical["digest"]:
                raise RegistryError(f"{name}: protected canonical tag {immutable} changed unexpectedly")
            canonical_manifest = oras.fetch_manifest(f"{repository}@{canonical_digest}")
            _verify_expected_manifest(name, canonical_manifest, entry, canonical=True)

        if canonical_refresh:
            selected_digest = oras.require(f"{repository}:{source_tag}")
            if entry.get("digest") is not None and selected_digest != entry["digest"]:
                raise RegistryError(f"{name}: refresh source digest changed before alias verification")
            selected_manifest = oras.fetch_manifest(f"{repository}@{selected_digest}")
            _verify_expected_manifest(name, selected_manifest, entry)
        else:
            if entry.get("digest") is not None and target_digest != entry["digest"]:
                raise RegistryError(f"{name}: publication digest changed before alias verification")
            target_manifest = oras.fetch_manifest(f"{repository}@{target_digest}")
            _verify_expected_manifest(name, target_manifest, entry)
            selected_digest = target_digest
            if source_tag != target_tag:
                source_digest = oras.require(f"{repository}:{source_tag}")
                if source_digest != selected_digest:
                    raise RegistryError(f"{name}: source tag {source_tag} does not match selected digest")
                source_manifest = oras.fetch_manifest(f"{repository}@{source_digest}")
                _verify_expected_manifest(name, source_manifest, entry)
        digests[name] = selected_digest
        print(f"verified {name}:{source_tag} source-revision={entry['source_revision']}@{selected_digest}")
    if len(digests) != len(plan["selected"]):
        raise RegistryError("verified image count does not match selected count")
    digest_file.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return digests


def guard_publication_target(plan: dict[str, Any], name: str, oras: Oras) -> tuple[str, bool]:
    """Check one build target immediately before its build/push step.

    Returns ``(target_tag, exists)``.  An existing tag is accepted only when
    its provenance and any already-known fingerprint match the plan; newly
    planned builds must also carry the expected current revision and target
    version.  This closes the common post-preflight race without overwriting
    an immutable tag.  Deferred dependents have no final fingerprint yet, so
    their source revision/version and platform shape are checked here and
    their input hash is verified after the dependent build.
    """
    entry = plan["images"].get(name)
    if entry is None:
        raise RegistryError(f"{name}: absent from publication plan")
    target = entry["publication_tag"]
    existing = _inspect_publication(oras, name, target, entry["platforms"])
    if existing is None:
        return target, False
    if entry.get("defer_fingerprint", False):
        if existing["source_revision"] != entry["source_revision"] or existing["source_version"] != target:
            raise RegistryError(f"immutable collision for {name}:{target} appeared before build")
    else:
        _validate_existing(
            name,
            existing,
            plan["revision"],
            target,
            entry.get("fingerprint"),
        )
        if entry.get("build") and (
            existing["source_revision"] != entry["source_revision"]
            or existing["source_version"] != target
        ):
            # A concurrent promotion of an older matching digest is safe in
            # principle, but this plan still expects a newly built manifest.
            # Fail for operator review rather than skipping the build and
            # letting final provenance verification reject the run.
            raise RegistryError(
                f"immutable target {name}:{target} appeared after preflight with reused provenance"
            )
    print(f"immutable target already exists and matches plan: {name}:{target}", file=sys.stderr)
    return target, True


def emit_plan_outputs(plan: dict[str, Any], output_path: Path) -> None:
    """Append selected/existing/matrix/plan values to GITHUB_OUTPUT.

    Multiline values use unique-enough heredoc delimiters because build args
    contain newlines.  The full compact JSON plan is transported to the alias
    job, which must verify original source provenance rather than assuming
    every selected manifest was built at the current SHA.
    """
    existing = [name for name, entry in plan["images"].items() if not entry["build"]]
    values = {
        "selected": json.dumps(plan["selected"], separators=(",", ":")),
        "existing": json.dumps(existing, separators=(",", ":")),
        "base_matrix": json.dumps(plan["matrices"]["base"], separators=(",", ":")),
        "dependent_matrix": json.dumps(plan["matrices"]["dependent"], separators=(",", ":")),
        "plan": json.dumps(plan, separators=(",", ":")),
    }
    with output_path.open("a", encoding="utf-8") as stream:
        for key, value in values.items():
            delimiter = f"NF_{key.upper()}_EOF"
            stream.write(f"{key}<<{delimiter}\n{value}\n{delimiter}\n")


def _plan_cli(arguments: list[str]) -> int:
    """Run the preflight planner using workflow environment variables."""
    parser = argparse.ArgumentParser(prog="dev_image_publication.py plan")
    parser.add_argument("profile")
    args = parser.parse_args(arguments)
    root = Path(os.environ.get("NF_ROOT", str(Path.cwd())))
    immutable = os.environ["IMMUTABLE"]
    floating = os.environ.get("FLOATING", "0.0.0-dev")
    expected_count = int(os.environ["EXPECTED_COUNT"])
    oras = Oras(os.environ.get("ORAS_REGISTRY_CONFIG", ""))
    force = os.environ.get("FORCE_REBUILD", "false") == "true"
    requested_tag = os.environ.get("PUBLICATION_TAG") or immutable
    run_tag = requested_tag if force else None
    document = load_inventory(root / "builders" / "image-inventory.json")
    plan = plan_publication(
        document,
        args.profile,
        immutable,
        floating,
        os.environ["GITHUB_SHA"],
        expected_count,
        os.environ,
        oras,
        root,
        force,
        run_tag,
    )
    plan_file = os.environ.get("PLAN_FILE")
    if plan_file:
        Path(plan_file).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        emit_plan_outputs(plan, Path(github_output))
    else:
        print(json.dumps(plan, separators=(",", ":")))
    return 0


def _finalize_cli(arguments: list[str]) -> int:
    """Run the post-base dependent fingerprint finalizer."""
    parser = argparse.ArgumentParser(prog="dev_image_publication.py finalize")
    parser.add_argument("name")
    args = parser.parse_args(arguments)
    root = Path(os.environ.get("NF_ROOT", str(Path.cwd())))
    oras = Oras(os.environ.get("ORAS_REGISTRY_CONFIG", ""))
    resolved_text = os.environ.get("RESOLVED_BUILD_ARGS")
    resolved_args = parse_build_args(resolved_text) if resolved_text is not None else None
    tags_text = os.environ.get("DEPENDENCY_TAGS")
    dependency_tags = json.loads(tags_text) if tags_text else None
    if dependency_tags is not None and not isinstance(dependency_tags, dict):
        raise ValueError("DEPENDENCY_TAGS must be a JSON object")
    result = finalize_dependent(
        args.name,
        os.environ["IMMUTABLE"],
        root,
        os.environ,
        oras,
        resolved_args,
        dependency_tags,
    )
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as stream:
            stream.write(f"fingerprint={result['fingerprint']}\n")
            stream.write("build_args<<NF_FINALIZE_ARGS_EOF\n")
            stream.write(result["build_args"] + "\n")
            stream.write("NF_FINALIZE_ARGS_EOF\n")
    print(json.dumps(result, separators=(",", ":")))
    return 0


def _target_cli(arguments: list[str]) -> int:
    """Print one image's canonical or run-scoped publication target."""
    parser = argparse.ArgumentParser(prog="dev_image_publication.py target")
    parser.add_argument("name")
    args = parser.parse_args(arguments)
    if os.environ.get("PLAN_JSON"):
        plan = json.loads(os.environ["PLAN_JSON"])
    else:
        plan = json.loads(Path(os.environ["PLAN_FILE"]).read_text(encoding="utf-8"))
    entry = plan["images"].get(args.name)
    if entry is None:
        raise RegistryError(f"{args.name}: absent from publication plan")
    print(entry["publication_tag"])
    return 0


def _guard_cli(arguments: list[str]) -> int:
    """Run the immediate pre-build immutable-target existence guard."""
    parser = argparse.ArgumentParser(prog="dev_image_publication.py guard")
    parser.add_argument("name")
    args = parser.parse_args(arguments)
    if os.environ.get("PLAN_JSON"):
        plan = json.loads(os.environ["PLAN_JSON"])
    else:
        plan = json.loads(Path(os.environ["PLAN_FILE"]).read_text(encoding="utf-8"))
    oras = Oras(os.environ.get("ORAS_REGISTRY_CONFIG", ""))
    target, exists = guard_publication_target(plan, args.name, oras)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as stream:
            stream.write(f"publication_tag={target}\n")
            stream.write(f"exists={'true' if exists else 'false'}\n")
    print(json.dumps({"publication_tag": target, "exists": exists}, separators=(",", ":")))
    return 0


def _verify_cli(arguments: list[str]) -> int:
    """Run final anonymous immutable/source verification."""
    parser = argparse.ArgumentParser(prog="dev_image_publication.py verify")
    parser.parse_args(arguments)
    plan = json.loads(Path(os.environ["PLAN_FILE"]).read_text(encoding="utf-8"))
    oras = Oras(os.environ.get("ORAS_REGISTRY_CONFIG", ""))
    verify_plan(
        plan,
        oras,
        Path(os.environ["DIGEST_FILE"]),
        os.environ["EXPECTED_REVISION"],
        Path(os.environ.get("NF_ROOT", str(Path.cwd()))),
    )
    return 0


def _cli(argv: list[str]) -> int:
    """Dispatch plan/finalize/verify subcommands and fail with a usage error."""
    if len(argv) >= 2 and argv[1] == "plan":
        return _plan_cli(argv[2:])
    if len(argv) >= 2 and argv[1] == "finalize":
        return _finalize_cli(argv[2:])
    if len(argv) >= 2 and argv[1] == "target":
        return _target_cli(argv[2:])
    if len(argv) >= 2 and argv[1] == "guard":
        return _guard_cli(argv[2:])
    if len(argv) >= 2 and argv[1] == "verify":
        return _verify_cli(argv[2:])
    print(
        "usage: dev_image_publication.py {plan|finalize|target|guard|verify} ...",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv))
