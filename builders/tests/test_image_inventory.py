# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Keep the builder-owned release inventory aligned with existing build gates."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import re

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "builders" / "image-inventory.json"
WORKFLOWS = ROOT / ".github" / "workflows"

EXPECTED_IMAGES = frozenset(
    {
        "inference-model-server-llama-cpp",
        "inference-model-server-openvino-xpu",
        "inference-rpc-cuda",
        "inference-rpc-hip",
        "inference-rpc-sycl",
        "inference-rpc-vulkan",
        "ml-backend",
        "ml-backend-custom",
        "nf-runtime",
        "prediction-jupyter-base",
        "train-evaluator",
        "train-evaluator-xpu",
        "train-optimizer",
        "trainer-convert",
        "trainer-convert-pp",
        "trainer-convert-tf",
        "trainer-llm-cu",
        "trainer-llm-rocm",
        "trainer-llm-xpu",
        "trainer-paddle-cpu",
        "trainer-paddle-cu",
        "trainer-torch-cpu",
        "trainer-torch-cu",
        "trainer-torch-rocm",
        "trainer-torch-xpu",
        "trainer-xpu-base",
    }
)
KFP_IMAGES = frozenset(
    {"nf-runtime", "trainer-convert", "trainer-convert-pp", "trainer-convert-tf"}
)
AMD_NVIDIA_IMAGES = frozenset(
    {
        "inference-rpc-cuda",
        "inference-rpc-hip",
        "trainer-llm-cu",
        "trainer-llm-rocm",
        "trainer-paddle-cu",
        "trainer-torch-cu",
        "trainer-torch-rocm",
    }
)
EXPECTED_DEPENDENCIES = {
    "train-evaluator": {"nf-runtime"},
    "train-optimizer": {"nf-runtime"},
    "train-evaluator-xpu": {"trainer-xpu-base"},
    "trainer-torch-xpu": {"trainer-xpu-base"},
    "trainer-llm-xpu": {"trainer-xpu-base"},
}
APPLICATION_IMAGES = frozenset({"nereidforge-backend", "nereidforge-frontend"})
# Hardware dev profiles partition the 26 builder images. Each partition is
# independently publishable: it contains every NF base its images depend on.
# The vendor-neutral Vulkan RPC Worker (Mesa RADV + ANV + lvp in one image)
# belongs to core rather than a single-vendor partition.
EXPECTED_PARTITIONS = {
    "core": frozenset(
        {
            "inference-model-server-llama-cpp",
            "inference-rpc-vulkan",
            "ml-backend",
            "ml-backend-custom",
            "nf-runtime",
            "prediction-jupyter-base",
            "train-evaluator",
            "train-optimizer",
            "trainer-convert",
            "trainer-convert-pp",
            "trainer-convert-tf",
            "trainer-paddle-cpu",
            "trainer-torch-cpu",
        }
    ),
    "xpu": frozenset(
        {
            "inference-model-server-openvino-xpu",
            "inference-rpc-sycl",
            "train-evaluator-xpu",
            "trainer-llm-xpu",
            "trainer-torch-xpu",
            "trainer-xpu-base",
        }
    ),
    "cu": frozenset(
        {
            "inference-rpc-cuda",
            "trainer-llm-cu",
            "trainer-paddle-cu",
            "trainer-torch-cu",
        }
    ),
    "rocm": frozenset(
        {
            "inference-rpc-hip",
            "trainer-llm-rocm",
            "trainer-torch-rocm",
        }
    ),
}
DEPENDENCY_PATTERN = re.compile(
    r"ghcr\.io/nereidai/(nf-runtime|trainer-xpu-base):"
)


@pytest.fixture(scope="module")
def inventory() -> dict:
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def images(inventory: dict) -> dict[str, dict]:
    return {image["name"]: image for image in inventory["images"]}


@lru_cache(maxsize=4)
def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


#: Bare build-arg tokens the publish jobs map from GitHub Actions variables.
#: Kept in lockstep with scripts/lib/dev_build_matrix.py ALLOWED_ENV_ARGS.
ALLOWED_ENV_ARGS = frozenset(
    {"TORCH_CPU_INDEX", "TORCH_XPU_INDEX", "PADDLE_GPU_INDEX", "TORCH_ROCM_INDEX", "HF_ENDPOINT"}
)
#: Hardware profiles whose matrices the composition module can produce.
HARDWARE_PROFILES = ("full", "core", "xpu", "cu", "rocm")


@lru_cache(maxsize=1)
def _matrix_module():
    """Load the workflow's stdlib matrix composer without package layout."""
    module_path = ROOT / "scripts" / "lib" / "dev_build_matrix.py"
    spec = importlib.util.spec_from_file_location("dev_build_matrix", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _dev_matrices() -> dict[str, dict[str, list[dict]]]:
    """Composed base/dependent matrices for every hardware profile."""
    module = _matrix_module()
    document = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    return {
        profile: module.compose_matrices(document, profile)
        for profile in HARDWARE_PROFILES
    }


@lru_cache(maxsize=1)
def _development_entries() -> dict[str, dict]:
    """All matrix entries of the full profile (the complete 26-image set)."""
    entries: dict[str, dict] = {}
    for tier in ("base", "dependent"):
        for entry in _dev_matrices()["full"][tier]:
            assert entry["name"] not in entries, entry["name"]
            entries[entry["name"]] = entry
    return entries


@lru_cache(maxsize=1)
def _production_steps() -> dict[str, dict]:
    document = _workflow("publish-images.yml")
    steps = {}
    for job_name in ("core", "vendor-xpu", "vendor-cu", "vendor-rocm"):
        for step in document["jobs"][job_name]["steps"]:
            if step.get("uses") != "docker/build-push-action@v6":
                continue
            match = re.search(
                r"ghcr\.io/nereidai/([a-z0-9-]+):", step["with"]["tags"]
            )
            assert match, step["name"]
            assert match.group(1) not in steps, match.group(1)
            steps[match.group(1)] = step["with"]
    return steps


@lru_cache(maxsize=1)
def _cache_warm_steps() -> dict[tuple[str, str], dict]:
    document = _workflow("ci.yml")
    steps = {}
    for job_name in ("core", "vendor-xpu", "vendor-cu", "vendor-rocm"):
        for step in document["jobs"][job_name]["steps"]:
            if step.get("uses") != "docker/build-push-action@v6":
                continue
            definition = step["with"]
            key = (definition["file"], definition["context"])
            assert key not in steps, key
            steps[key] = definition
    return steps


def _platforms(definition: dict) -> list[str]:
    return definition["platforms"].split(",")


def _assert_build_definition(image: dict, definition: dict) -> None:
    assert definition["file"] == image["dockerfile"], image["name"]
    assert definition["context"] == image["context"], image["name"]
    assert _platforms(definition) == image["platforms"], image["name"]


def test_inventory_has_exact_release_and_partition_profile_counts(inventory: dict) -> None:
    assert inventory["schema"] == "nf.builder-image-inventory/1"
    names = [image["name"] for image in inventory["images"]]
    assert len(names) == 26
    assert len(set(names)) == 26
    assert set(names) == EXPECTED_IMAGES
    profiles = inventory["profiles"]
    assert set(profiles) == {"full", "core", "xpu", "cu", "rocm"}
    assert len(profiles["full"]) == 26
    assert set(profiles["full"]) == EXPECTED_IMAGES
    expected_sizes = {"core": 13, "xpu": 6, "cu": 4, "rocm": 3}
    for profile_name, expected in EXPECTED_PARTITIONS.items():
        members = profiles[profile_name]
        assert len(members) == expected_sizes[profile_name], profile_name
        assert len(members) == len(set(members)), profile_name
        assert set(members) == expected, profile_name
    # The cu and rocm partitions together are exactly the vendor images that
    # never had an arm64 or Intel/CPU publication path.
    assert EXPECTED_PARTITIONS["cu"] | EXPECTED_PARTITIONS["rocm"] == AMD_NVIDIA_IMAGES
    assert "opt-tensorrt" not in names
    assert all("opt-tensorrt" not in profile for profile in profiles.values())


def test_hardware_partitions_are_disjoint_self_contained_and_compose_full(
    inventory: dict,
    images: dict[str, dict],
) -> None:
    """A narrow dispatch must work against an empty registry, so every NF base
    an image depends on has to ship inside the same hardware partition."""
    profiles = inventory["profiles"]
    seen: set[str] = set()
    for profile_name in ("core", "xpu", "cu", "rocm"):
        members = set(profiles[profile_name])
        assert members.isdisjoint(seen), profile_name
        seen |= members
        for name in members:
            assert set(images[name]["dependencies"]) <= members, (profile_name, name)
    assert seen == EXPECTED_IMAGES
    assert set(profiles["full"]) == seen


def test_inventory_declares_22_builder_and_four_kfp_dockerfiles(images: dict) -> None:
    builder_images = {
        name
        for name, image in images.items()
        if image["dockerfile"].startswith("builders/")
    }
    kfp_images = set(images) - builder_images
    assert len(builder_images) == 22
    assert kfp_images == KFP_IMAGES

    for name, image in images.items():
        dockerfile = Path(image["dockerfile"])
        context = Path(image["context"])
        assert context in dockerfile.parents, name
        assert (ROOT / dockerfile).is_file(), name
        assert (ROOT / context).is_dir(), name
        assert image["platforms"], name
        assert len(image["platforms"]) == len(set(image["platforms"])), name
        assert set(image["platforms"]) <= {"linux/amd64", "linux/arm64"}, name


def test_dependencies_are_explicit_and_reference_inventory_images(images: dict) -> None:
    actual = {}
    for name, image in images.items():
        dependencies = image["dependencies"]
        assert len(dependencies) == len(set(dependencies)), name
        assert name not in dependencies, name
        assert set(dependencies) <= set(images), name
        if dependencies:
            actual[name] = set(dependencies)
    assert actual == EXPECTED_DEPENDENCIES


def test_notebook_is_the_only_fixed_version_exception(images: dict) -> None:
    exceptions = {
        name: image.get("version")
        for name, image in images.items()
        if "version" in image
    }
    assert exceptions == {"prediction-jupyter-base": "py3.12"}

    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "prediction/jupyter-base py3.12" in makefile
    notebook_tags = _production_steps()["prediction-jupyter-base"]["tags"]
    assert "prediction-jupyter-base:py3.12\n" in notebook_tags
    assert "prediction-jupyter-base:py3.12-${{ steps.stamp.outputs.sha }}" in notebook_tags
    assert "prediction-jupyter-base:py3.12-${{ steps.stamp.outputs.ts }}" in notebook_tags


def test_development_build_matrices_match_inventory(images: dict) -> None:
    # Hardware dev profiles publish builder images only; the two application
    # images are exclusive to the backend-frontend profile matrix. The full
    # profile's composed matrices must therefore cover exactly the 26 builder
    # images with the inventory's own context/file/platforms and dependency
    # references, while every dev_build spec is vocabulary-checked.
    entries = _development_entries()
    assert set(entries) == EXPECTED_IMAGES
    assert set(entries).isdisjoint(APPLICATION_IMAGES)
    for name, image in images.items():
        definition = entries[name]
        _assert_build_definition(image, definition)
        dependencies = set(DEPENDENCY_PATTERN.findall(definition.get("build_args") or ""))
        assert dependencies == set(image["dependencies"]), name
        for arg in image["dev_build"]["args"]:
            if "=" in arg:
                assert re.match(r"^[A-Z][A-Z0-9_]*=.+$", arg), (name, arg)
            else:
                assert arg in ALLOWED_ENV_ARGS, (name, arg)


def test_dev_matrix_composition_is_profile_exact_and_partition_pure(
    inventory: dict,
    images: dict[str, dict],
) -> None:
    """A dispatch may only schedule its own partition's runner jobs.

    Each composed profile equals the inventory membership exactly (no image
    from another vendor partition leaks in), the base/dependent split follows
    the declared NF dependencies, and the rocm/cu profiles have an empty
    dependent tier whose workflow job skips via its own nonempty-matrix guard
    rather than relying on matrix emptiness (an uncreated matrix job reports as
    failure in the needs context, not skipped).
    """
    for profile in HARDWARE_PROFILES:
        matrices = _dev_matrices()[profile]
        composed = [
            entry["name"]
            for tier in ("base", "dependent")
            for entry in matrices[tier]
        ]
        # Order differs from the flat membership list because the matrix is
        # split into base/dependent tiers; membership and count must match.
        assert set(composed) == set(inventory["profiles"][profile]), profile
        assert len(composed) == len(inventory["profiles"][profile]), profile
        assert set(composed).isdisjoint(APPLICATION_IMAGES), profile
        for entry in matrices["base"]:
            assert images[entry["name"]]["dependencies"] == [], entry["name"]
            assert set(entry) == {"name", "context", "file", "platforms", "build_args"}
        for entry in matrices["dependent"]:
            assert images[entry["name"]]["dependencies"], entry["name"]

    # Explicit vendor-purity assertions for the narrow hardware profiles.
    by_suffix = {
        "rocm": {"inference-rpc-hip", "trainer-llm-rocm", "trainer-torch-rocm"},
        "cu": {
            "inference-rpc-cuda",
            "trainer-llm-cu",
            "trainer-paddle-cu",
            "trainer-torch-cu",
        },
    }
    for profile, expected in by_suffix.items():
        matrices = _dev_matrices()[profile]
        names = {entry["name"] for tier in matrices.values() for entry in tier}
        assert names == expected
        assert matrices["dependent"] == []
    xpu_names = {
        entry["name"]
        for tier in _dev_matrices()["xpu"].values()
        for entry in tier
    }
    assert xpu_names == EXPECTED_PARTITIONS["xpu"]
    # full is the union of the four disjoint partitions and splits 21 base
    # images plus 5 NF-dependent images.
    full = _dev_matrices()["full"]
    assert len(full["base"]) == 21 and len(full["dependent"]) == 5


def test_publish_dev_workflow_uses_dynamic_profile_matrices() -> None:
    """The workflow must not statically expand all 26 images per dispatch.

    Static include lists made a narrow rocm dispatch schedule every builder
    job and skip almost all of them at the step level. Both hardware jobs now
    consume the preflight content-plan matrices, and the only build-step gate
    is the verified-existing-image check; profile exclusion happens before any
    runner is scheduled.  The planner still delegates inventory membership and
    tiering to ``dev_build_matrix.py``.
    """
    document = _workflow("publish-dev.yml")
    jobs = document["jobs"]
    preflight_outputs = jobs["preflight"]["outputs"]
    assert "base_matrix" in preflight_outputs and "dependent_matrix" in preflight_outputs
    matrix_step = next(
        step for step in jobs["preflight"]["steps"] if step.get("id") == "matrix"
    )
    assert "scripts/lib/dev_image_publication.py plan" in matrix_step["run"]
    planner_source = (ROOT / "scripts/lib/dev_image_publication.py").read_text(
        encoding="utf-8"
    )
    assert "compose_matrices(document, profile)" in planner_source

    for job_name, output_name in (
        ("publish-base", "base_matrix"),
        ("publish-dependent", "dependent_matrix"),
    ):
        job = jobs[job_name]
        include = job["strategy"]["matrix"]["include"]
        assert isinstance(include, str)
        assert include == f"${{{{ fromJSON(needs.preflight.outputs.{output_name}) }}}}"
        # The five regional-index variables are the only vars.* surface; they
        # are interpolated at job level, never inside the dynamic matrix.
        env = job["env"]
        assert set(env) == set(ALLOWED_ENV_ARGS)
        build_step = next(
            step for step in job["steps"]
            if step.get("uses") == "docker/build-push-action@v6"
        )
        condition = build_step["if"]
        assert "fromJSON(needs.preflight.outputs.existing)" in condition
        assert "outputs.selected" not in condition
        assert "is excluded by the" not in str(job)

    # An empty dynamic matrix creates no runner job and GitHub then reports
    # result=='failure' (not 'skipped') in the needs context, which marks the
    # whole run red even though nothing failed (first rocm dispatch, run
    # 47035917733). The dependent tier is empty for cu/rocm, so
    # publish-dependent must skip through its OWN job-level nonempty guard.
    # GitHub expressions have no array length property: index zero is null
    # for an empty object array and non-null for every nonempty one.
    dependent_if = jobs["publish-dependent"]["if"]
    assert (
        "fromJSON(needs.preflight.outputs.dependent_matrix)[0] != null"
        in dependent_if
    )
    assert "inputs.image_profile != 'backend-frontend'" in dependent_if
    # Content reuse can empty the base tier too, so publish-base must skip
    # explicitly rather than allowing GitHub to report an uncreated matrix as
    # failure. The dependent job accepts that skip only for an empty tier.
    base_if = jobs["publish-base"]["if"]
    assert "fromJSON(needs.preflight.outputs.base_matrix)[0] != null" in base_if
    assert "needs.publish-base.result == 'skipped'" in dependent_if
    assert (
        "fromJSON(needs.preflight.outputs.base_matrix)[0] == null"
        in dependent_if
    )
    alias_if = jobs["alias-images"]["if"]
    assert "fromJSON(needs.preflight.outputs.base_matrix)[0] == null" in alias_if
    assert (
        "fromJSON(needs.preflight.outputs.dependent_matrix)[0] == null"
        in alias_if
    )
    assert ").length" not in str(document)
    # Fail-closed: the alias job must never accept an empty-matrix failure.
    assert "result == 'failure'" not in alias_if

    # ROCm storage preparation stays tied to actual rocm membership.
    rocm_step = next(
        step for step in jobs["publish-base"]["steps"]
        if "ROCm BuildKit storage" in step.get("name", "")
    )
    assert "trainer-torch-rocm" in rocm_step["if"]
    # The application matrix remains a dedicated static two-image job.
    applications = jobs["publish-applications"]["strategy"]["matrix"]["include"]
    assert {entry["name"] for entry in applications} == set(APPLICATION_IMAGES)


def test_development_application_matrix_owns_only_the_application_images() -> None:
    document = _workflow("publish-dev.yml")
    matrix = document["jobs"]["publish-applications"]["strategy"]["matrix"]["include"]
    names = {entry["name"] for entry in matrix}
    assert names == set(APPLICATION_IMAGES)
    assert names.isdisjoint(EXPECTED_IMAGES)


def test_production_build_steps_match_inventory_and_dependencies(images: dict) -> None:
    steps = _production_steps()
    assert set(steps) == EXPECTED_IMAGES
    for name, image in images.items():
        definition = steps[name]
        _assert_build_definition(image, definition)
        dependencies = set(DEPENDENCY_PATTERN.findall(definition.get("build-args") or ""))
        assert dependencies == set(image["dependencies"]), name
        assert definition["push"] is True, name
        assert definition["provenance"] is False, name
        assert definition["sbom"] is False, name


def test_cache_warm_builds_match_inventory_and_local_base_handoff(images: dict) -> None:
    steps = _cache_warm_steps()
    expected_keys = {(image["dockerfile"], image["context"]) for image in images.values()}
    assert set(steps) == expected_keys
    for name, image in images.items():
        definition = steps[(image["dockerfile"], image["context"])]
        _assert_build_definition(image, definition)
        dependencies = set(DEPENDENCY_PATTERN.findall(definition.get("build-args") or ""))
        assert dependencies == set(image["dependencies"]), name
        named_contexts = definition.get("build-contexts") or ""
        for dependency in image["dependencies"]:
            assert f"{dependency}:0.0.0-dev=oci-layout:///" in named_contexts, name
        assert definition["push"] is False, name


def test_cache_warm_cu_torch_step_is_not_gated_by_the_paddle_index_var() -> None:
    """torch-cu/llm-cu need no specialized index; only paddle-cu waits for it.

    A job-level PADDLE_GPU_INDEX gate skipped the whole CUDA cache-warm job
    in repositories without the Actions variable, so the CUDA 13 / torch
    2.14.1 vision trainer never got a real pre-release build. The variable
    gate now lives on the paddle step alone; the release workflow keeps its
    own fail-fast behavior.
    """
    document = _workflow("ci.yml")
    cu_job = document["jobs"]["vendor-cu"]
    assert "PADDLE_GPU_INDEX" not in cu_job["if"]
    assert "needs.path-scope.outputs.vendor == 'true'" in cu_job["if"]
    by_name = {step["name"]: step for step in cu_job["steps"] if "name" in step}
    paddle_step = by_name["Warm CUDA paddle trainer"]
    assert paddle_step.get("if") == "vars.PADDLE_GPU_INDEX != ''"
    # The index-free CUDA builders run whenever the job runs.
    for step_name in ("Warm CUDA torch trainer", "Warm CUDA LLM trainer"):
        assert "if" not in by_name[step_name], step_name
    # ROCm/XPU jobs keep their specialized-index job-level gates.
    for job_name, var_name in (
        ("vendor-rocm", "TORCH_ROCM_INDEX"),
        ("vendor-xpu", "TORCH_XPU_INDEX"),
    ):
        gated_if = document["jobs"][job_name]["if"]
        assert f"vars.{var_name} != ''" in gated_if, job_name


def test_builder_verification_workflow_is_pr_only_and_non_publishing() -> None:
    path = WORKFLOWS / "builders-verify.yml"
    text = path.read_text(encoding="utf-8")
    assert re.search(r"(?m)^on:\n  pull_request:\n", text)
    assert '"builders/**"' in text
    assert '"kfp-pipelines/docker/**"' in text
    assert '"optimizer-plugins/**"' in text
    assert '".github/workflows/builders-verify.yml"' in text
    assert re.search(r"(?m)^permissions:\n  contents: read\n", text)
    assert "make -C builders verify\n" in text
    assert "make -C builders verify-buildx\n" in text
    assert "onnx onnxruntime" in text
    assert "docker/setup-buildx-action@" in text
    makefile = (ROOT / "builders" / "Makefile").read_text(encoding="utf-8")
    assert "cd ../optimizer-plugins/tensorrt && $(PYTEST) tests -v" in makefile
    assert "workflow_dispatch:" not in text
    assert "packages: write" not in text
    assert "secrets." not in text
    assert "docker/login-action" not in text
    assert "push: true" not in text
