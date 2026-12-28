#!/usr/bin/env python3
# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Offline behavioral tests for content-based dev image reuse.

The fake registry models tags, immutable digests, OCI annotations, and promotion
calls.  No test contacts GHCR/Docker Hub or builds an image.  Temporary build
contexts make it possible to prove that copied source participates while
unrelated context files do not.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "scripts" / "lib" / "dev_image_publication.py"
SPEC = importlib.util.spec_from_file_location("dev_image_publication", MODULE_PATH)
publication = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(publication)

CURRENT_REVISION = "a" * 40
CURRENT_IMMUTABLE = "0.0.0-dev-aaaaaaa"
OLD_REVISION = "b" * 40
OLD_VERSION = "0.0.0-dev-bbbbbbb"
SHA256 = "sha256:" + "0123456789abcdef" * 4


def digest(value: str) -> str:
    """Return a stable registry-shaped digest for a test name."""
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


class FakeOras(publication.Oras):
    """FakeOras stores tags and manifests and records promotion operations."""

    def __init__(self) -> None:
        """Initialize empty tag/manifest stores without invoking ORAS."""
        super().__init__()
        self.tags: dict[str, str] = {}
        self.manifests: dict[str, dict] = {}
        self.external_digests: dict[str, str] = {}
        self.fail_resolve: set[str] = set()
        self.promotions: list[tuple[str, str, str]] = []

    def resolve(self, reference: str) -> str | None:
        """Resolve a fake GHCR tag or deterministically resolve an upstream ref."""
        if reference in self.fail_resolve:
            raise publication.RegistryError(f"injected registry failure for {reference}")
        if reference in self.tags:
            return self.tags[reference]
        if not reference.startswith("ghcr.io/nereidai/"):
            return self.external_digests.get(reference, digest(reference))
        return None

    def fetch_manifest(self, reference: str) -> dict:
        """Return the stored manifest addressed by a digest reference."""
        if "@" in reference:
            image_digest = reference.rsplit("@", 1)[1]
        else:
            image_digest = self.tags[reference]
        return copy.deepcopy(self.manifests[image_digest])

    def tag(self, repository: str, image_digest: str, tag: str) -> None:
        """Record and apply a digest-to-tag promotion."""
        self.promotions.append((repository, image_digest, tag))
        self.tags[f"{repository}:{tag}"] = image_digest

    def list_tags(self, repository: str) -> list[str]:
        """Return tags for *repository* in insertion order."""
        prefix = f"{repository}:"
        return [key[len(prefix):] for key in self.tags if key.startswith(prefix)]

    def add_image(
        self,
        name: str,
        image_digest: str,
        *,
        revision: str = OLD_REVISION,
        version: str = OLD_VERSION,
        fingerprint: str | None = None,
        floating: bool = True,
        platforms: list[str] | None = None,
    ) -> None:
        """Add a valid image, source tag, and optional floating alias."""
        annotations = {
            "org.opencontainers.image.revision": revision,
            "org.opencontainers.image.version": version,
        }
        if fingerprint is not None:
            annotations[publication.FINGERPRINT_ANNOTATION] = fingerprint
        self.manifests[image_digest] = {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "annotations": annotations,
        }
        if platforms and len(platforms) > 1:
            self.manifests[image_digest]["manifests"] = [
                {
                    "platform": {
                        "os": platform.split("/", 1)[0],
                        "architecture": platform.split("/", 1)[1],
                    }
                }
                for platform in platforms
            ]
        repository = f"ghcr.io/nereidai/{name}"
        self.tags[f"{repository}:{version}"] = image_digest
        if floating:
            self.tags[f"{repository}:0.0.0-dev"] = image_digest


class PublicationPlannerTest(unittest.TestCase):
    """Exercise the complete planner with a two-image NF dependency DAG."""

    def setUp(self) -> None:
        """Create temporary base/dependent contexts and a fake registry."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.registry = FakeOras()
        self.base = self._image(
            "nf-runtime",
            "base",
            "PYTHON_BASE_IMAGE=python:3.11-slim",
            [],
        )
        self.dependent = self._image(
            "train-evaluator",
            "dependent",
            "RUNTIME_IMAGE=ghcr.io/nereidai/nf-runtime:@IMMUTABLE@",
            ["nf-runtime"],
        )
        self.document = {
            "schema": "nf.builder-image-inventory/1",
            "images": [self.dependent, self.base],
            "profiles": {"test": ["train-evaluator", "nf-runtime"]},
        }
        inventory_directory = self.root / "builders"
        inventory_directory.mkdir()
        (inventory_directory / "image-inventory.json").write_text(json.dumps(self.document), encoding="utf-8")
        self.application_platforms = {
            "nereidforge-backend": ["linux/amd64", "linux/arm64"],
            "nereidforge-frontend": ["linux/amd64", "linux/arm64"],
        }
        config_directory = self.root / "configs"
        config_directory.mkdir()
        (config_directory / "application-image-inventory.json").write_text(
            json.dumps(
                {
                    "images": [
                        {"name": name, "platforms": platforms} for name, platforms in self.application_platforms.items()
                    ]
                }
            ),
            encoding="utf-8",
        )
        scripts_directory = self.root / "scripts"
        scripts_directory.mkdir()
        (scripts_directory / "stamp-dev-image.sh").write_text("# test stamp contract\n", encoding="utf-8")
        self.base_digest = digest("base-image")
        self.dependent_digest = digest("dependent-image")

    def tearDown(self) -> None:
        """Remove all temporary contexts."""
        self.temporary.cleanup()

    def _image(
        self,
        name: str,
        directory: str,
        build_arg: str,
        dependencies: list[str],
    ) -> dict:
        """Create one minimal Dockerfile/context and return its inventory entry."""
        context = self.root / directory
        context.mkdir()
        (context / "source.py").write_text(f"# {name}\n", encoding="utf-8")
        base_arg = "PYTHON_BASE_IMAGE" if not dependencies else "RUNTIME_IMAGE"
        base_ref = "python:3.11-slim" if not dependencies else ("ghcr.io/nereidai/nf-runtime:0.0.0-dev")
        (context / "Dockerfile").write_text(
            "ARG VERSION=0.0.0-dev\n"
            f"ARG {base_arg}={base_ref}\n"
            f"FROM ${{{base_arg}}}\n"
            "ARG GIT_SHA=unknown\n"
            'ARG BUILD_DATE=""\n'
            'LABEL org.opencontainers.image.revision="${GIT_SHA}" \\\n'
            '      org.opencontainers.image.created="${BUILD_DATE}"\n'
            "COPY source.py /app/source.py\n",
            encoding="utf-8",
        )
        return {
            "name": name,
            "dockerfile": f"{directory}/Dockerfile",
            "context": directory,
            "platforms": ["linux/amd64"],
            "dependencies": dependencies,
            "dev_build": {"args": [build_arg]},
        }

    def fingerprint(self, image: dict, dependencies: dict[str, str] | None = None) -> str:
        """Resolve one image's inputs against the fake registry."""
        _, fingerprint = publication.resolve_image_inputs(
            image,
            self.root,
            CURRENT_IMMUTABLE,
            {},
            self.registry,
            dependencies or {},
        )
        return fingerprint

    def plan(self, *, force: bool = False, publication_tag: str | None = None) -> dict:
        """Plan the two-image test profile."""
        return publication.plan_publication(
            self.document,
            "test",
            CURRENT_IMMUTABLE,
            "0.0.0-dev",
            CURRENT_REVISION,
            2,
            {},
            self.registry,
            self.root,
            force,
            publication_tag,
        )

    def seed_matching_floating_images(self) -> tuple[str, str]:
        """Seed verified old images whose fingerprints match current inputs."""
        base_fingerprint = self.fingerprint(self.base)
        dependent_fingerprint = self.fingerprint(self.dependent, {"nf-runtime": self.base_digest})
        self.registry.add_image("nf-runtime", self.base_digest, fingerprint=base_fingerprint)
        self.registry.add_image(
            "train-evaluator",
            self.dependent_digest,
            fingerprint=dependent_fingerprint,
        )
        return base_fingerprint, dependent_fingerprint

    def test_unchanged_dag_is_promoted_and_verified_with_old_provenance(self) -> None:
        """Matching base/dependent fingerprints reuse both old digests."""
        base_fingerprint, dependent_fingerprint = self.seed_matching_floating_images()
        plan = self.plan()

        self.assertEqual(plan["matrices"], {"base": [], "dependent": []})
        self.assertFalse(plan["images"]["nf-runtime"]["build"])
        self.assertFalse(plan["images"]["train-evaluator"]["build"])
        self.assertEqual(plan["images"]["nf-runtime"]["source_revision"], OLD_REVISION)
        self.assertEqual(plan["images"]["train-evaluator"]["source_version"], OLD_VERSION)
        self.assertEqual(
            {call[0].rsplit("/", 1)[-1] for call in self.registry.promotions},
            {"nf-runtime", "train-evaluator"},
        )
        for name, expected in (
            ("nf-runtime", base_fingerprint),
            ("train-evaluator", dependent_fingerprint),
        ):
            self.assertEqual(plan["images"][name]["fingerprint"], expected)

        digest_file = self.root / "digests.json"
        digests = publication.verify_plan(plan, self.registry, digest_file, CURRENT_REVISION, self.root)
        self.assertEqual(digests["nf-runtime"], self.base_digest)
        self.assertEqual(digests["train-evaluator"], self.dependent_digest)
        self.assertEqual(json.loads(digest_file.read_text()), digests)

    def test_prior_immutable_tags_are_retagged_when_floating_alias_never_moved(self) -> None:
        """A failed run's immutable builds stay reusable at a new commit SHA."""
        base_fingerprint = self.fingerprint(self.base)
        dependent_fingerprint = self.fingerprint(self.dependent, {"nf-runtime": self.base_digest})
        self.registry.add_image(
            "nf-runtime",
            self.base_digest,
            fingerprint=base_fingerprint,
            floating=False,
        )
        self.registry.add_image(
            "train-evaluator",
            self.dependent_digest,
            fingerprint=dependent_fingerprint,
            floating=False,
        )
        plan = self.plan()

        self.assertEqual(plan["matrices"], {"base": [], "dependent": []})
        for name, old_version, old_digest in (
            ("nf-runtime", OLD_VERSION, self.base_digest),
            ("train-evaluator", OLD_VERSION, self.dependent_digest),
        ):
            entry = plan["images"][name]
            self.assertFalse(entry["build"])
            self.assertEqual(entry["source_version"], old_version)
            self.assertEqual(entry["digest"], old_digest)
            repository = f"ghcr.io/nereidai/{name}"
            self.assertEqual(
                self.registry.tags[f"{repository}:{CURRENT_IMMUTABLE}"],
                old_digest,
            )
        digests = publication.verify_plan(
            plan,
            self.registry,
            self.root / "digests.json",
            CURRENT_REVISION,
            self.root,
        )
        self.assertEqual(
            digests,
            {"nf-runtime": self.base_digest, "train-evaluator": self.dependent_digest},
        )

    def test_stale_floating_alias_falls_back_to_matching_prior_immutable_tag(self) -> None:
        """An old floating alias must not hide a newer matching immutable build."""
        base_fingerprint = self.fingerprint(self.base)
        dependent_fingerprint = self.fingerprint(self.dependent, {"nf-runtime": self.base_digest})
        self.registry.add_image(
            "nf-runtime",
            self.base_digest,
            fingerprint=base_fingerprint,
            floating=False,
        )
        self.registry.add_image(
            "train-evaluator",
            self.dependent_digest,
            fingerprint=dependent_fingerprint,
            floating=False,
        )
        stale_digest = digest("stale-floating")
        self.registry.add_image(
            "nf-runtime",
            stale_digest,
            revision="c" * 40,
            version="0.0.0-dev-ccccccc",
            fingerprint="stale",
            floating=True,
        )
        self.registry.add_image(
            "train-evaluator",
            stale_digest,
            revision="c" * 40,
            version="0.0.0-dev-ccccccc",
            fingerprint="stale",
            floating=True,
        )
        plan = self.plan()

        self.assertEqual(plan["images"]["nf-runtime"]["digest"], self.base_digest)
        self.assertEqual(plan["images"]["train-evaluator"]["digest"], self.dependent_digest)
        self.assertEqual(plan["matrices"], {"base": [], "dependent": []})

    def test_force_rebuild_does_not_reuse_prior_immutable_tag(self) -> None:
        """A forced run must still rebuild matching prior immutable images."""
        base_fingerprint = self.fingerprint(self.base)
        self.registry.add_image(
            "nf-runtime",
            self.base_digest,
            fingerprint=base_fingerprint,
            floating=False,
        )
        plan = self.plan(force=True, publication_tag=f"{CURRENT_IMMUTABLE}-r12345")
        self.assertTrue(plan["images"]["nf-runtime"]["build"])

    def test_prior_immutable_tag_with_mismatched_source_digest_fails_closed(self) -> None:
        """A retagged alias cannot be reused when its source tag drifted."""
        base_fingerprint = self.fingerprint(self.base)
        self.registry.add_image(
            "nf-runtime",
            self.base_digest,
            fingerprint=base_fingerprint,
            floating=False,
        )
        repository = "ghcr.io/nereidai/nf-runtime"
        # A newer alias tag points at the matching manifest but the annotated
        # source tag now resolves elsewhere, so provenance is inconsistent.
        self.registry.tags[f"{repository}:0.0.0-dev-ccccccc"] = self.base_digest
        self.registry.tags[f"{repository}:{OLD_VERSION}"] = digest("drifted")
        with self.assertRaisesRegex(publication.RegistryError, "does not match its digest"):
            self.plan()

    def test_retagged_immutable_alias_reuses_its_annotated_source_version(self) -> None:
        """A newer tag added by an earlier reuse keeps the old source version."""
        base_fingerprint = self.fingerprint(self.base)
        self.registry.add_image(
            "nf-runtime",
            self.base_digest,
            fingerprint=base_fingerprint,
            floating=False,
        )
        repository = "ghcr.io/nereidai/nf-runtime"
        self.registry.tags[f"{repository}:0.0.0-dev-ccccccc"] = self.base_digest
        plan = self.plan()
        entry = plan["images"]["nf-runtime"]
        self.assertFalse(entry["build"])
        self.assertEqual(entry["source_version"], OLD_VERSION)
        self.assertEqual(entry["digest"], self.base_digest)

    def test_context_change_invalidates_image_and_defers_dependent_fingerprint(self) -> None:
        """A dependent rebuild is mandatory when its NF base must rebuild."""
        self.seed_matching_floating_images()
        (self.root / "base" / "source.py").write_text("# changed\n", encoding="utf-8")
        plan = self.plan()

        self.assertTrue(plan["images"]["nf-runtime"]["build"])
        self.assertTrue(plan["images"]["train-evaluator"]["build"])
        base_names = {entry["name"] for entry in plan["matrices"]["base"]}
        dependent_names = {entry["name"] for entry in plan["matrices"]["dependent"]}
        self.assertEqual(base_names, {"nf-runtime"})
        self.assertEqual(dependent_names, {"train-evaluator"})
        dependent_entry = plan["matrices"]["dependent"][0]
        self.assertTrue(dependent_entry["defer_fingerprint"])
        self.assertEqual(dependent_entry["input_fingerprint"], "")

    def test_deferred_dependent_is_finalized_and_independently_verified(self) -> None:
        """The alias verifier checks a newly built dependent's actual fingerprint."""
        self.seed_matching_floating_images()
        (self.root / "base" / "source.py").write_text("# changed\n", encoding="utf-8")
        plan = self.plan()
        base_entry = plan["images"]["nf-runtime"]
        rebuilt_base_digest = digest("rebuilt-base")
        self.registry.add_image(
            "nf-runtime",
            rebuilt_base_digest,
            revision=CURRENT_REVISION,
            version=CURRENT_IMMUTABLE,
            fingerprint=base_entry["fingerprint"],
            floating=False,
        )

        dependent_matrix = plan["matrices"]["dependent"][0]
        resolved_args = publication.parse_build_args(dependent_matrix["build_args"])
        # Changing the mutable upstream tag after preflight must not affect
        # finalization: the external reference is already digest-pinned.
        upstream = "docker.io/library/python:3.11-slim"
        self.registry.external_digests[upstream] = digest("moved-upstream")
        finalized = publication.finalize_dependent(
            "train-evaluator",
            CURRENT_IMMUTABLE,
            self.root,
            {},
            self.registry,
            resolved_args,
            json.loads(dependent_matrix["dependency_tags"]),
        )
        rebuilt_dependent_digest = digest("rebuilt-dependent")
        self.registry.add_image(
            "train-evaluator",
            rebuilt_dependent_digest,
            revision=CURRENT_REVISION,
            version=CURRENT_IMMUTABLE,
            fingerprint=finalized["fingerprint"],
            floating=False,
        )

        digests = publication.verify_plan(plan, self.registry, self.root / "digests.json", CURRENT_REVISION, self.root)
        self.assertEqual(digests["nf-runtime"], rebuilt_base_digest)
        self.assertEqual(digests["train-evaluator"], rebuilt_dependent_digest)
        self.assertEqual(
            plan["images"]["train-evaluator"]["fingerprint"],
            finalized["fingerprint"],
        )

    def test_missing_candidate_source_tag_fails_closed(self) -> None:
        """A floating fingerprint match is insufficient without its source tag."""
        self.seed_matching_floating_images()
        repository = "ghcr.io/nereidai/nf-runtime"
        del self.registry.tags[f"{repository}:{OLD_VERSION}"]
        with self.assertRaisesRegex(publication.RegistryError, "absent"):
            self.plan()

    def test_unused_context_file_does_not_invalidate_but_copy_and_upstream_do(self) -> None:
        """Only COPY closure and resolved upstream bases affect the hash."""
        before = self.fingerprint(self.base)
        (self.root / "base" / "not-copied-by-docker.dat").write_bytes(b"input")
        after_unused = self.fingerprint(self.base)
        self.assertEqual(before, after_unused)

        (self.root / "base" / "source.py").write_text("# copied change\n", encoding="utf-8")
        after_copy = self.fingerprint(self.base)
        self.assertNotEqual(before, after_copy)

        upstream = "docker.io/library/python:3.11-slim"
        self.registry.external_digests[upstream] = digest("new-upstream")
        after_upstream = self.fingerprint(self.base)
        self.assertNotEqual(after_copy, after_upstream)

    def test_shared_context_hashes_only_each_dockerfile_copy_closure(self) -> None:
        """An unrelated trainer directory cannot invalidate an SDK image."""
        shared = self.root / "shared"
        (shared / "sdk").mkdir(parents=True)
        (shared / "trainer-a").mkdir()
        (shared / "trainer-b").mkdir()
        (shared / "sdk" / "module.py").write_text("value = 1\n", encoding="utf-8")
        (shared / "trainer-a" / "train.py").write_text("train a\n", encoding="utf-8")
        (shared / "trainer-b" / "train.py").write_text("train b\n", encoding="utf-8")
        dockerfile = shared / "Dockerfile"
        dockerfile.write_text(
            "ARG BASE_IMAGE=python:3.14-slim\n"
            "FROM ${BASE_IMAGE}\n"
            "COPY sdk /opt/sdk\n"
            "COPY trainer-a/train.py /app/train.py\n",
            encoding="utf-8",
        )
        image = copy.deepcopy(self.base)
        image.update(
            {
                "name": "shared-trainer",
                "context": "shared",
                "dockerfile": "shared/Dockerfile",
                "dev_build": {"args": ["BASE_IMAGE=python:3.14-slim"]},
            }
        )
        before = self.fingerprint(image)
        (shared / "trainer-b" / "train.py").write_text("unrelated change\n", encoding="utf-8")
        self.assertEqual(before, self.fingerprint(image))
        (shared / "sdk" / "module.py").write_text("value = 2\n", encoding="utf-8")
        self.assertNotEqual(before, self.fingerprint(image))

    def test_build_args_and_platforms_participate_in_fingerprint(self) -> None:
        """Changing an explicit base arg or requested platform forces a rebuild."""
        before = self.fingerprint(self.base)
        changed_args = copy.deepcopy(self.base)
        changed_args["dev_build"]["args"] = ["PYTHON_BASE_IMAGE=python:3.12-slim"]
        self.assertNotEqual(before, self.fingerprint(changed_args))

        changed_platforms = copy.deepcopy(self.base)
        changed_platforms["platforms"] = ["linux/amd64", "linux/arm64"]
        self.assertNotEqual(before, self.fingerprint(changed_platforms))

        changed_dockerfile = copy.deepcopy(self.base)
        dockerfile = self.root / "base" / "Dockerfile"
        original = dockerfile.read_text(encoding="utf-8")
        try:
            dockerfile.write_text(
                original + 'LABEL io.nereidai.fingerprint-test="changed"\n',
                encoding="utf-8",
            )
            self.assertNotEqual(before, self.fingerprint(changed_dockerfile))
        finally:
            dockerfile.write_text(original, encoding="utf-8")

    def test_nf_dependency_digest_participates_in_dependent_fingerprint(self) -> None:
        """Two different NF base digests cannot produce the same dependent hash."""
        first = self.fingerprint(self.dependent, {"nf-runtime": self.base_digest})
        second = self.fingerprint(self.dependent, {"nf-runtime": digest("rebuilt-runtime")})
        self.assertNotEqual(first, second)

    def test_registry_error_is_not_treated_as_absence(self) -> None:
        """An injected floating-tag resolution error aborts planning."""
        self.seed_matching_floating_images()
        self.registry.fail_resolve.add("ghcr.io/nereidai/nf-runtime:0.0.0-dev")
        with self.assertRaises(publication.RegistryError):
            self.plan()

    def test_force_rebuild_uses_run_tag_only_when_canonical_exists(self) -> None:
        """A mixed forced run preserves old canonical tags and fills absent ones."""
        self.seed_matching_floating_images()
        base_repository = "ghcr.io/nereidai/nf-runtime"
        self.registry.tags[f"{base_repository}:{CURRENT_IMMUTABLE}"] = self.base_digest
        run_tag = f"{CURRENT_IMMUTABLE}-r12345"
        plan = self.plan(force=True, publication_tag=run_tag)

        self.assertEqual(plan["run_tag"], run_tag)
        self.assertTrue(plan["images"]["nf-runtime"]["build"])
        self.assertTrue(plan["images"]["train-evaluator"]["build"])
        self.assertEqual(plan["images"]["nf-runtime"]["publication_tag"], run_tag)
        self.assertEqual(plan["images"]["train-evaluator"]["publication_tag"], CURRENT_IMMUTABLE)
        self.assertEqual(
            plan["matrices"]["dependent"][0]["dependency_tags"],
            json.dumps({"nf-runtime": run_tag}, separators=(",", ":")),
        )
        self.assertEqual(self.registry.promotions, [])
        self.assertEqual(self.registry.tags[f"{base_repository}:{CURRENT_IMMUTABLE}"], self.base_digest)
        self.assertEqual(
            publication.guard_publication_target(plan, "nf-runtime", self.registry),
            (run_tag, False),
        )
        self.registry.tags[f"{base_repository}:{run_tag}"] = self.base_digest
        with self.assertRaisesRegex(publication.RegistryError, "reused provenance"):
            publication.guard_publication_target(plan, "nf-runtime", self.registry)
        del self.registry.tags[f"{base_repository}:{run_tag}"]

        rebuilt_base_digest = digest("forced-base")
        self.registry.add_image(
            "nf-runtime",
            rebuilt_base_digest,
            revision=CURRENT_REVISION,
            version=run_tag,
            fingerprint=plan["images"]["nf-runtime"]["fingerprint"],
            floating=False,
        )
        self.assertEqual(
            publication.guard_publication_target(plan, "nf-runtime", self.registry),
            (run_tag, True),
        )
        dependent_matrix = plan["matrices"]["dependent"][0]
        finalized = publication.finalize_dependent(
            "train-evaluator",
            CURRENT_IMMUTABLE,
            self.root,
            {},
            self.registry,
            publication.parse_build_args(dependent_matrix["build_args"]),
            {"nf-runtime": run_tag},
        )
        rebuilt_dependent_digest = digest("forced-dependent")
        self.registry.add_image(
            "train-evaluator",
            rebuilt_dependent_digest,
            revision=CURRENT_REVISION,
            version=CURRENT_IMMUTABLE,
            fingerprint=finalized["fingerprint"],
            floating=False,
        )
        digests = publication.verify_plan(plan, self.registry, self.root / "digests.json", CURRENT_REVISION, self.root)
        self.assertEqual(digests["nf-runtime"], rebuilt_base_digest)
        self.assertEqual(digests["train-evaluator"], rebuilt_dependent_digest)

    def test_same_sha_rerun_prefers_verified_forced_refresh_over_old_canonical(self) -> None:
        """A newer run tag can supersede a canonical fingerprint collision safely."""
        self.seed_matching_floating_images()
        for name, image_digest in (
            ("nf-runtime", self.base_digest),
            ("train-evaluator", self.dependent_digest),
        ):
            self.registry.tags[f"ghcr.io/nereidai/{name}:{CURRENT_IMMUTABLE}"] = image_digest

        (self.root / "base" / "source.py").write_text("# forced refresh\n", encoding="utf-8")
        refreshed_base_digest = digest("forced-base")
        refreshed_base_fingerprint = self.fingerprint(self.base)
        refreshed_dependent_fingerprint = self.fingerprint(self.dependent, {"nf-runtime": refreshed_base_digest})
        refreshed_dependent_digest = digest("forced-dependent")
        refresh_version = f"{CURRENT_IMMUTABLE}-r999"
        self.registry.add_image(
            "nf-runtime",
            refreshed_base_digest,
            revision=CURRENT_REVISION,
            version=refresh_version,
            fingerprint=refreshed_base_fingerprint,
        )
        self.registry.add_image(
            "train-evaluator",
            refreshed_dependent_digest,
            revision=CURRENT_REVISION,
            version=refresh_version,
            fingerprint=refreshed_dependent_fingerprint,
        )

        plan = self.plan()
        for name, selected_digest in (
            ("nf-runtime", refreshed_base_digest),
            ("train-evaluator", refreshed_dependent_digest),
        ):
            entry = plan["images"][name]
            self.assertFalse(entry["build"])
            self.assertEqual(entry["digest"], selected_digest)
            self.assertIsNotNone(entry["canonical"])
            self.assertEqual(entry["source_version"], refresh_version)

        digests = publication.verify_plan(plan, self.registry, self.root / "digests.json", CURRENT_REVISION, self.root)
        self.assertEqual(digests["nf-runtime"], refreshed_base_digest)
        self.assertEqual(digests["train-evaluator"], refreshed_dependent_digest)

    def test_fingerprint_collision_on_existing_sha_tag_fails_closed(self) -> None:
        """An immutable current-SHA tag cannot silently represent other inputs."""
        actual = digest("collision")
        self.registry.add_image(
            "nf-runtime",
            actual,
            revision=CURRENT_REVISION,
            version=CURRENT_IMMUTABLE,
            fingerprint="different",
            floating=False,
        )
        with self.assertRaisesRegex(publication.RegistryError, "immutable collision"):
            self.plan()

    def test_application_build_and_exact_sha_reuse_verify_without_builder_inventory(self) -> None:
        """Applications neither reuse an old SHA nor recompute builder inputs."""
        names = list(self.application_platforms)
        for name in names:
            self.registry.add_image(name, digest(f"old-{name}"))

        def plan_applications() -> dict:
            """Plan the application-only profile against the fake registry."""
            return publication.plan_publication(
                self.document,
                "backend-frontend",
                CURRENT_IMMUTABLE,
                "0.0.0-dev",
                CURRENT_REVISION,
                2,
                {},
                self.registry,
                self.root,
            )

        plan = plan_applications()
        for name in names:
            self.assertTrue(plan["images"][name]["build"])
            self.assertNotIn("build_args", plan["images"][name])
            image_digest = digest(f"new-{name}")
            self.registry.add_image(
                name,
                image_digest,
                revision=CURRENT_REVISION,
                version=CURRENT_IMMUTABLE,
                floating=False,
                platforms=self.application_platforms[name],
            )
        verified = publication.verify_plan(
            plan,
            self.registry,
            self.root / "application-digests.json",
            CURRENT_REVISION,
            self.root,
        )
        self.assertEqual(set(verified), set(names))

        rerun = plan_applications()
        for name in names:
            self.assertFalse(rerun["images"][name]["build"])
            self.assertTrue(rerun["images"][name]["legacy"])
        publication.verify_plan(
            rerun,
            self.registry,
            self.root / "application-rerun-digests.json",
            CURRENT_REVISION,
            self.root,
        )

    def test_missing_fingerprint_is_legacy_only_for_same_sha_rerun(self) -> None:
        """Pre-fingerprint images remain resumable only at their exact SHA/version."""
        actual = digest("legacy")
        self.registry.add_image(
            "nf-runtime",
            actual,
            revision=CURRENT_REVISION,
            version=CURRENT_IMMUTABLE,
            fingerprint=None,
            floating=False,
        )
        # The dependent is pending only if the base builds; the legacy base is
        # reused, so its known digest lets the planner resolve the dependent.
        plan = self.plan()
        self.assertTrue(plan["images"]["nf-runtime"]["legacy"])
        self.assertFalse(plan["images"]["nf-runtime"]["build"])


class InventoryAndDockerfileTest(unittest.TestCase):
    """Validate the real inventory and Dockerfile syntax against the planner."""

    def test_every_real_builder_can_resolve_and_fingerprint(self) -> None:
        """All 22 production Dockerfiles have pinnable external/NF FROM args."""
        document = json.loads((ROOT / "builders" / "image-inventory.json").read_text(encoding="utf-8"))
        registry = FakeOras()
        cache: dict[str, str] = {}
        for image in document["images"]:
            dependencies = {name: digest(f"dependency-{name}") for name in image.get("dependencies", [])}
            args, fingerprint = publication.resolve_image_inputs(
                image,
                ROOT,
                CURRENT_IMMUTABLE,
                {
                    "TORCH_CPU_INDEX": "",
                    "TORCH_XPU_INDEX": "",
                    "PADDLE_GPU_INDEX": "",
                    "TORCH_ROCM_INDEX": "",
                    "HF_ENDPOINT": "",
                },
                registry,
                dependencies,
                cache,
            )
            self.assertNotIn("VERSION", args)
            self.assertRegex(fingerprint, r"^[0-9a-f]{64}$", image["name"])

    def test_provenance_args_cannot_hide_in_a_build_instruction(self) -> None:
        """A future RUN consuming GIT_SHA/BUILD_DATE invalidates the shortcut."""
        valid = 'ARG GIT_SHA=unknown\nLABEL org.opencontainers.image.revision="${GIT_SHA}"\n'
        publication.validate_provenance_args(valid, "example")
        invalid = valid + 'RUN echo "${GIT_SHA}"\n'
        with self.assertRaisesRegex(ValueError, "only in LABEL"):
            publication.validate_provenance_args(invalid, "example")

    def test_direct_external_from_is_rejected(self) -> None:
        """An unpinned direct FROM fails instead of being omitted from the hash."""
        with self.assertRaisesRegex(ValueError, "named ARG"):
            publication.dockerfile_base_arguments("FROM python:3.14-slim\n", {})

    def test_required_vendor_indexes_fail_only_when_a_build_needs_them(self) -> None:
        """Missing mandatory XPU/ROCm/Paddle indexes cannot silently use PyPI."""
        image = {
            "name": "vendor-trainer",
            "dev_build": {"args": ["TORCH_XPU_INDEX", "TORCH_CPU_INDEX"]},
        }
        with self.assertRaisesRegex(ValueError, "TORCH_XPU_INDEX"):
            publication.validate_required_build_args(image, {"TORCH_CPU_INDEX": ""})
        publication.validate_required_build_args(
            image,
            {"TORCH_XPU_INDEX": "https://example.test/xpu", "TORCH_CPU_INDEX": ""},
        )
        optional = {"name": "cpu-trainer", "dev_build": {"args": ["TORCH_CPU_INDEX"]}}
        publication.validate_required_build_args(optional, {"TORCH_CPU_INDEX": ""})

    def test_copy_parser_falls_back_for_dynamic_sources_and_rejects_external_stage(self) -> None:
        """Unsupported local syntax over-hashes; stage copies add no context root."""
        sources, selective = publication.dockerfile_context_sources("ARG SRC=train.py\nCOPY ${SRC} /app/train.py\n")
        self.assertEqual((sources, selective), ([], False))
        for stage in ("builder", "0"):
            with self.subTest(stage=stage):
                sources, selective = publication.dockerfile_context_sources(
                    "FROM scratch AS builder\n"
                    f"COPY --from={stage} /out/server /app/server\n"
                    "COPY local.txt /app/local.txt\n"
                )
                self.assertEqual((sources, selective), (["local.txt"], True))
        with self.assertRaisesRegex(ValueError, "external COPY --from"):
            publication.dockerfile_context_sources("COPY --from=builder /out/server /app/server\n")

    def test_not_found_classification_keeps_auth_and_network_errors_fatal(self) -> None:
        """Explicit missing manifests and operational errors are distinguishable."""
        self.assertTrue(publication.is_not_found_message("manifest unknown"))
        self.assertFalse(publication.is_not_found_message("unauthorized"))
        self.assertFalse(publication.is_not_found_message("connection timeout"))
        self.assertFalse(publication.is_not_found_message(""))


if __name__ == "__main__":
    unittest.main()
