#!/usr/bin/env bash
# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${IMMUTABLE:?IMMUTABLE is required}"
: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
: "${PLATFORMS:?PLATFORMS is required}"

extra="${EXTRA_BUILD_ARGS:-}"
canonical_immutable="${CANONICAL_IMMUTABLE:-$IMMUTABLE}"
# @IMMUTABLE@ selects this run's actual base/publication tag.  Applications
# use @CANONICAL@ for the exact-SHA version compiled into the frontend, even
# when a forced rebuild publishes under an additional run-scoped audit tag.
extra="${extra//@CANONICAL@/$canonical_immutable}"
extra="${extra//@IMMUTABLE@/$IMMUTABLE}"
annotation_levels="manifest"
if [[ "$PLATFORMS" == *,* ]]; then
  annotation_levels="index,manifest"
fi

{
  echo "build_args<<BUILD_ARGS_EOF"
  # Development images keep the rolling 0.0.0-dev tag as their in-image
  # version. The immutable 0.0.0-dev-<sha7> identity stays on the registry
  # tag and on the OCI annotations below; baking it into VERSION would leak
  # a short-sha reference into runtime image selection (NF_IMAGE_TAG /
  # VITE_IMAGE_TAG feed compiled KFP pipelines and UI defaults), which must
  # resolve through the floating tag on every development deployment.
  echo "VERSION=0.0.0-dev"
  echo "GIT_SHA=$GITHUB_SHA"
  echo "BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ -n "$extra" ]]; then
    while IFS= read -r line; do
      [[ -z "$line" ]] && continue
      # Allow inline documentation in workflow build-arg blocks; comments are
      # not build arguments and '#' is not a valid shell variable name.
      [[ "$line" =~ ^[[:space:]]*# ]] && continue
      if [[ "$line" == *=* ]]; then
        # Literal KEY=VALUE spec (base images, versions, immutable refs).
        printf '%s\n' "$line"
      else
        # Bare KEY: pass through from the job-level environment, where the
        # workflow maps vars.* onto the allowed token vocabulary. An unset
        # variable expands to an empty build arg, identical to an empty
        # Actions variable in the previous static matrix.
        printf '%s=%s\n' "$line" "${!line:-}"
      fi
    done <<< "$extra"
  fi
  echo "BUILD_ARGS_EOF"

  echo "annotations<<ANNOTATIONS_EOF"
  printf '%s:org.opencontainers.image.source=https://github.com/NereidAI/NereidForge\n' "$annotation_levels"
  printf '%s:org.opencontainers.image.version=%s\n' "$annotation_levels" "$IMMUTABLE"
  printf '%s:org.opencontainers.image.revision=%s\n' "$annotation_levels" "$GITHUB_SHA"
  if [[ -n "${INPUT_FINGERPRINT:-}" ]]; then
    # Content fingerprint is present only for inventory-managed builder images.
    # Applications retain the original exact-SHA-only development reuse path.
    printf '%s:io.nereidai.forge.dev-input-fingerprint=%s\n' \
      "$annotation_levels" "$INPUT_FINGERPRINT"
  fi
  printf '%s:org.opencontainers.image.vendor=NereidAI\n' "$annotation_levels"
  printf '%s:org.opencontainers.image.licenses=Apache-2.0\n' "$annotation_levels"
  echo "ANNOTATIONS_EOF"
} >> "$GITHUB_OUTPUT"
