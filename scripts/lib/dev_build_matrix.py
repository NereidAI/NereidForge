#!/usr/bin/env python3
# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Compose profile-filtered GitHub Actions build matrices for publish-dev.

The development publication workflow used to carry one static matrix holding
all builder images, so even a two-image ``rocm`` dispatch scheduled one runner
per image whose build step was then skipped by a step-level condition.
This module turns the single-sourced ``builders/image-inventory.json``
profile membership into the exact ``include`` arrays a profile is allowed to
build, so each dispatch only schedules its own partition:

* ``compose_matrices`` splits the selected profile into a ``base`` tier
  (images without NF dependencies) and a ``dependent`` tier (images whose
  ``FROM`` references an NF base, which must be published first);
* every entry carries the context, Dockerfile, comma-joined platforms and
  newline-joined build arguments the workflow's stamp/build steps consume;
* bare argument tokens (e.g. ``TORCH_CPU_INDEX``) are passed through from the
  job-level environment, because values routed through a dynamic matrix
  cannot carry ``${{ vars.* }}`` expressions;
* malformed inventory data fails closed here, before any runner starts.

The CLI prints one tier as a compact JSON array for a workflow ``GITHUB_OUTPUT``
multiline variable: ``python3 scripts/lib/dev_build_matrix.py <profile> <tier>``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

#: Repository-rooted location of the single-sourced builder inventory.
INVENTORY_PATH = (
    Path(__file__).resolve().parents[2] / "builders" / "image-inventory.json"
)

#: Hardware profiles the workflow may dispatch (backend-frontend is handled
#: by a separate application matrix and never reaches this module).
HARDWARE_PROFILES = ("full", "core", "xpu", "cu", "rocm")

#: Matrix tiers; ordering mirrors the workflow's base -> dependent needs edge.
TIERS = ("base", "dependent")

#: The only bare build-arg tokens an image spec may request. Every one of them
#: is mapped from a GitHub Actions variable at the publish job's env block, so
#: an unknown token would silently build as an empty argument and is rejected.
ALLOWED_ENV_ARGS = frozenset(
    {
        "TORCH_CPU_INDEX",
        "TORCH_XPU_INDEX",
        "PADDLE_GPU_INDEX",
        "TORCH_ROCM_INDEX",
        "HF_ENDPOINT",
    }
)

# REQUIRED_ENV_ARGS lists vendor indexes that have no generic-PyPI fallback.
# Publication validates them only for images actually scheduled to build.
REQUIRED_ENV_ARGS = frozenset({"TORCH_XPU_INDEX", "PADDLE_GPU_INDEX", "TORCH_ROCM_INDEX"})

#: Literal build arguments use ``KEY=VALUE``; bare tokens are upper-case
#: environment names without an equals sign.
_BARE_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LITERAL_ARG = re.compile(r"^[A-Z][A-Z0-9_]*=.+$")


def load_inventory(path: Path | str = INVENTORY_PATH) -> dict[str, Any]:
    """Load and minimally validate the builder inventory document.

    Raises ``SystemExit`` with a diagnostic when the document is missing or
    not shaped like the published ``nf.builder-image-inventory/1`` contract,
    because every downstream failure mode is worse for a publication run.
    """
    inventory_path = Path(path)
    try:
        document = json.loads(inventory_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read builder inventory {inventory_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid builder inventory JSON: {exc}") from exc
    if not isinstance(document.get("images"), list) or not isinstance(document.get("profiles"), dict):
        raise SystemExit("builder inventory must contain 'images' and 'profiles'")
    return document


def _validate_args(image: dict[str, Any]) -> list[str]:
    """Return an image's dev build args after validating every token shape.

    Bare tokens must be part of :data:`ALLOWED_ENV_ARGS`; literals must be
    non-empty ``KEY=VALUE`` strings. The ``@IMMUTABLE@`` placeholder is legal
    inside literals and is substituted by ``stamp-dev-image.sh``.
    """
    spec = image.get("dev_build")
    if not isinstance(spec, dict) or not isinstance(spec.get("args"), list):
        raise SystemExit(f"image {image.get('name')!r} is missing dev_build.args")
    args = spec["args"]
    for arg in args:
        if not isinstance(arg, str) or not arg:
            raise SystemExit(f"image {image['name']!r} has a non-string build arg: {arg!r}")
        if "=" in arg:
            if not _LITERAL_ARG.match(arg):
                raise SystemExit(f"image {image['name']!r} has a malformed literal build arg: {arg!r}")
        elif not _BARE_TOKEN.match(arg) or arg not in ALLOWED_ENV_ARGS:
            raise SystemExit(
                f"image {image['name']!r} requests unknown bare build arg {arg!r}; "
                f"allowed: {sorted(ALLOWED_ENV_ARGS)}"
            )
    return args


def compose_matrices(
    document: dict[str, Any],
    profile: str,
) -> dict[str, list[dict[str, str]]]:
    """Build the ``base`` and ``dependent`` matrix arrays for *profile*.

    The selected membership comes exclusively from the inventory's
    ``profiles`` section; the two output arrays are therefore pairwise
    disjoint by construction and together equal the profile exactly. Images
    declaring NF dependencies go to ``dependent`` so the workflow can keep its
    base-before-dependent job ordering. Raises ``SystemExit`` on unknown
    profiles or references to images absent from the ``images`` section.
    """
    profiles = document["profiles"]
    if profile not in profiles:
        raise SystemExit(
            f"unsupported builder image profile: {profile!r}; "
            f"known: {sorted(profiles)}"
        )
    images = {image["name"]: image for image in document["images"]}
    matrices: dict[str, list[dict[str, str]]] = {"base": [], "dependent": []}
    for name in profiles[profile]:
        image = images.get(name)
        if image is None:
            raise SystemExit(f"profile {profile!r} references unknown image {name!r}")
        tier = "dependent" if image.get("dependencies") else "base"
        matrices[tier].append(
            {
                "name": name,
                "context": image["context"],
                "file": image["dockerfile"],
                "platforms": ",".join(image["platforms"]),
                "build_args": "\n".join(_validate_args(image)),
            }
        )
    return matrices


def _cli(argv: list[str]) -> int:
    """CLI entry point: print one profile tier as a single-line JSON array."""
    if len(argv) != 3 or argv[2] not in TIERS or argv[1] not in HARDWARE_PROFILES:
        program = argv[0] if argv else "dev_build_matrix.py"
        print(
            f"usage: {program} <{'|'.join(HARDWARE_PROFILES)}> <{'|'.join(TIERS)}>",
            file=sys.stderr,
        )
        return 2
    profile, tier = argv[1], argv[2]
    matrices = compose_matrices(load_inventory(), profile)
    print(json.dumps(matrices[tier], separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv))
