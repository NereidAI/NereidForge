# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the side-by-side selectable GGUF RPC Worker profiles.

``rpc-worker-profiles.yaml`` stages six independent ``replicas: 0``
Deployment/Service pairs in the ``llm-serving`` namespace, one per
device/backend combination. The profile pool must coexist with the legacy
``rpc-vulkan-workers.yaml`` / ``rpc-native-workers.yaml`` pool without any
selector overlap: legacy Services select ``app=llm-rpc-agent, vendor=<v>``
while every profile object is selected by the unique pair
``app=llm-rpc-profile, rpc.nereidai.io/profile=<deployment-name>``.

These tests parse the real checked-in YAML files with
``yaml.safe_load_all`` and never contact a cluster.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "manifests"
    / "llm-serving"
)
PROFILE_MANIFEST = MANIFEST_DIR / "rpc-worker-profiles.yaml"
LEGACY_MANIFESTS = (
    MANIFEST_DIR / "rpc-vulkan-workers.yaml",
    MANIFEST_DIR / "rpc-native-workers.yaml",
)

NAMESPACE = "llm-serving"
PROFILE_APP_LABEL = "llm-rpc-profile"
LEGACY_APP_LABEL = "llm-rpc-agent"
PROFILE_NAME_LABEL = "rpc.nereidai.io/profile"
RPC_PORT = 50052

# Site-specific coordinates that must never appear in the public profile
# manifest: internal IP ranges, node-hostname pinning, temporary local paths,
# site PVC names and site-only rocBLAS hotfix environment values.
FORBIDDEN_LITERALS = (
    "10.43.",
    "192.168.",
    "kubernetes.io/hostname",
    "/tmp/",
    "llm-large-models",
    "ROCBLAS_TENSILE_LIBPATH=/models",
    # NVIDIA GPUs are injected through runtimeClassName/env, never through the
    # extended resource request used by the other two vendors' device plugins.
    "nvidia.com/gpu",
)

# Expected profile identity and pod plumbing. Each entry mirrors the matching
# vendor section of the legacy manifests; ``probe`` is a literal substring of
# the readiness probe's shell command.
_PROFILES: dict[str, dict[str, Any]] = {
    "rpc-rx9060xt-vulkan": {
        "vendor": "amd",
        "backend": "vulkan",
        "image": "inference-rpc-vulkan",
        "probe": r"Vulkan[0-9]+:.*RX 9060 XT",
        "resource": ("amd.com/gpu", "1"),
        "groups": [44, 992],
        "runtime_class": None,
        "nvidia_env": False,
    },
    "rpc-rx9060xt-hip": {
        "vendor": "amd",
        "backend": "hip",
        "image": "inference-rpc-hip",
        "probe": r"ROCm[0-9]+:.*Radeon",
        "resource": ("amd.com/gpu", "1"),
        "groups": [44, 992],
        "runtime_class": None,
        "nvidia_env": False,
    },
    "rpc-rtx3060-vulkan": {
        "vendor": "nvidia",
        "backend": "vulkan",
        "image": "inference-rpc-vulkan",
        "probe": r"Vulkan[0-9]+:.*NVIDIA GeForce RTX 3060",
        "resource": None,
        "groups": [44, 992],
        "runtime_class": "nvidia",
        "nvidia_env": True,
    },
    "rpc-rtx3060-cuda": {
        "vendor": "nvidia",
        "backend": "cuda",
        "image": "inference-rpc-cuda",
        "probe": r"CUDA[0-9]+:.*NVIDIA GeForce RTX 3060",
        "resource": None,
        "groups": [44, 992],
        "runtime_class": "nvidia",
        "nvidia_env": True,
    },
    "rpc-xpu-vulkan": {
        "vendor": "intel",
        "backend": "vulkan",
        "image": "inference-rpc-vulkan",
        "probe": r"Vulkan[0-9]+:.*Arc.*B580",
        "resource": ("gpu.intel.com/xe", "1"),
        "groups": [44, 990, 992],
        "runtime_class": None,
        "nvidia_env": False,
    },
    "rpc-xpu-sycl": {
        "vendor": "intel",
        "backend": "sycl",
        "image": "inference-rpc-sycl",
        "probe": r"SYCL[0-9]+:.*Arc.*B580",
        "resource": ("gpu.intel.com/xe", "1"),
        "groups": [44, 990, 992],
        "runtime_class": None,
        "nvidia_env": False,
    },
}


def _documents(path: Path) -> list[dict]:
    """Load every non-empty YAML document from a multi-document manifest."""
    with path.open(encoding="utf-8") as handle:
        return [doc for doc in yaml.safe_load_all(handle) if doc is not None]


def _by_kind_name(documents: list[dict], kind: str, name: str) -> dict:
    """Return the unique document of one kind/name pair."""
    matches = [
        doc
        for doc in documents
        if doc.get("kind") == kind and doc.get("metadata", {}).get("name") == name
    ]
    assert len(matches) == 1, f"expected one {kind}/{name}, got {len(matches)}"
    return matches[0]


def _profile_selector(name: str) -> dict[str, str]:
    """Build the exact unique selector/label pair for one profile name."""
    return {"app": PROFILE_APP_LABEL, PROFILE_NAME_LABEL: name}


def _selector_matches(selector: dict, labels: dict) -> bool:
    """Report whether every selector key/value is present in the labels."""
    return all(labels.get(key) == value for key, value in selector.items())


@pytest.fixture(scope="module")
def profile_docs() -> list[dict]:
    """Parse the profile manifest once for the whole module."""
    assert PROFILE_MANIFEST.is_file(), PROFILE_MANIFEST
    return _documents(PROFILE_MANIFEST)


@pytest.fixture(scope="module")
def profile_raw() -> str:
    """Read the raw profile manifest text for literal scanning."""
    return PROFILE_MANIFEST.read_text(encoding="utf-8")


def test_profile_manifest_header_and_exact_document_set(
    profile_docs: list[dict],
    profile_raw: str,
) -> None:
    """The file carries the mandatory header and exactly six D/S pairs."""
    assert profile_raw.startswith("# Copyright (C) 2026 NereidAI")
    assert "SPDX-License-Identifier: Apache-2.0" in profile_raw.splitlines()[1]

    # The profile file is an add-on: the Namespace already belongs to the
    # legacy manifests, so its document set is exactly the twelve objects.
    assert len(profile_docs) == 12
    assert {doc["kind"] for doc in profile_docs} == {"Deployment", "Service"}

    services = [doc for doc in profile_docs if doc["kind"] == "Service"]
    deployments = [doc for doc in profile_docs if doc["kind"] == "Deployment"]
    assert len(services) == 6
    assert len(deployments) == 6
    assert {doc["metadata"]["name"] for doc in services} == set(_PROFILES)
    assert {doc["metadata"]["name"] for doc in deployments} == set(_PROFILES)
    for doc in profile_docs:
        assert doc["metadata"]["namespace"] == NAMESPACE


def test_expected_profile_names_vendors_backends_and_images(
    profile_docs: list[dict],
) -> None:
    """Every profile matches its pinned vendor/backend/image identity tuple."""
    actual = set()
    for name, expected in _PROFILES.items():
        deployment = _by_kind_name(profile_docs, "Deployment", name)
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        image = f"ghcr.io/nereidai/{expected['image']}:0.0.0-dev"
        assert container["image"] == image
        assert deployment["metadata"]["labels"]["vendor"] == expected["vendor"]
        assert deployment["metadata"]["labels"]["backend"] == expected["backend"]
        assert (
            deployment["metadata"]["labels"]["app.kubernetes.io/name"]
            == expected["image"]
        )

        service = _by_kind_name(profile_docs, "Service", name)
        assert service["metadata"]["labels"]["vendor"] == expected["vendor"]
        assert service["metadata"]["labels"]["backend"] == expected["backend"]
        assert (
            service["metadata"]["labels"]["app.kubernetes.io/name"]
            == expected["image"]
        )
        actual.add((
            name,
            deployment["metadata"]["labels"]["vendor"],
            deployment["metadata"]["labels"]["backend"],
            container["image"],
        ))

    expected_triples = {
        (
            name,
            spec["vendor"],
            spec["backend"],
            f"ghcr.io/nereidai/{spec['image']}:0.0.0-dev",
        )
        for name, spec in _PROFILES.items()
    }
    assert actual == expected_triples


def test_profile_services_have_unique_pair_selector_and_rpc_port(
    profile_docs: list[dict],
) -> None:
    """Each Service selects only its unique profile pair and exposes rpc."""
    for name in _PROFILES:
        service = _by_kind_name(profile_docs, "Service", name)
        assert service["metadata"]["name"] == name
        spec = service["spec"]
        assert spec["type"] == "ClusterIP"
        # A profile Service must never carry the legacy app selector.
        assert spec["selector"] == _profile_selector(name)
        assert LEGACY_APP_LABEL not in spec["selector"].values()
        assert "vendor" not in spec["selector"]
        # Omitting clusterIP lets apply preserve an assigned live ClusterIP.
        assert "clusterIP" not in spec
        assert spec["ports"] == [{
            "name": "rpc",
            "port": RPC_PORT,
            "targetPort": RPC_PORT,
            "protocol": "TCP",
        }]


def test_profile_deployments_are_stopped_with_exact_unique_selector(
    profile_docs: list[dict],
) -> None:
    """Deployments stay at zero replicas and select the exact profile pair."""
    for name, expected in _PROFILES.items():
        deployment = _by_kind_name(profile_docs, "Deployment", name)
        metadata = deployment["metadata"]
        assert metadata["labels"]["app"] == PROFILE_APP_LABEL
        assert metadata["labels"][PROFILE_NAME_LABEL] == name

        spec = deployment["spec"]
        # NF scale_up refuses a nonzero desired baseline; leases scale 0->1.
        assert spec["replicas"] == 0
        assert spec["strategy"]["type"] == "Recreate"
        assert spec["selector"]["matchLabels"] == _profile_selector(name)

        template_labels = spec["template"]["metadata"]["labels"]
        assert template_labels["app"] == PROFILE_APP_LABEL
        assert template_labels[PROFILE_NAME_LABEL] == name
        assert template_labels["vendor"] == expected["vendor"]
        assert template_labels["backend"] == expected["backend"]
        assert template_labels["app.kubernetes.io/name"] == expected["image"]
        # The pod template must not join the legacy selector pool.
        assert template_labels["app"] != LEGACY_APP_LABEL

        # The profile Service selector must match this Deployment's pods.
        service = _by_kind_name(profile_docs, "Service", name)
        assert _selector_matches(service["spec"]["selector"], template_labels)


def test_profile_vendor_plumbing_security_and_device_gates(
    profile_docs: list[dict],
) -> None:
    """Each profile preserves the matching legacy vendor pod invariants."""
    for name, expected in _PROFILES.items():
        deployment = _by_kind_name(profile_docs, "Deployment", name)
        pod_spec = deployment["spec"]["template"]["spec"]

        assert pod_spec["nodeSelector"] == {
            "nereidai.io/gpu-vendor": expected["vendor"],
        }
        assert pod_spec["restartPolicy"] == "Always"
        assert pod_spec["terminationGracePeriodSeconds"] == 30
        assert pod_spec["securityContext"]["supplementalGroups"] == expected[
            "groups"
        ]
        if expected["runtime_class"] is not None:
            assert pod_spec["runtimeClassName"] == expected["runtime_class"]
        else:
            assert "runtimeClassName" not in pod_spec

        assert len(pod_spec["containers"]) == 1
        container = pod_spec["containers"][0]
        assert container["name"] == "rpc-agent"
        assert container["imagePullPolicy"] == "IfNotPresent"
        assert container["ports"] == [{
            "name": "rpc",
            "containerPort": RPC_PORT,
            "protocol": "TCP",
        }]
        assert container["securityContext"]["allowPrivilegeEscalation"] is False
        assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]

        # NVIDIA relies on the runtime class plus device env injection and
        # requests no extended resource; AMD/Intel request their device plugin
        # resource exactly as in the legacy manifests.
        env = {entry["name"]: entry.get("value") for entry in container.get("env", [])}
        if expected["nvidia_env"]:
            assert pod_spec["runtimeClassName"] == "nvidia"
            assert env["NVIDIA_VISIBLE_DEVICES"] == "all"
            assert env["NVIDIA_DRIVER_CAPABILITIES"] == "all"
            assert "resources" not in container
        else:
            assert "env" not in container
            resource_name, resource_value = expected["resource"]
            assert container["resources"]["limits"][resource_name] == resource_value

        # Every flavor bind-mounts the host DRI render nodes read-only.
        dri_volumes = [v for v in pod_spec.get("volumes", []) if v["name"] == "dri"]
        dri_mounts = [m for m in container.get("volumeMounts", []) if m["name"] == "dri"]
        assert len(dri_volumes) == 1
        assert dri_volumes[0]["hostPath"]["path"] == "/dev/dri"
        assert dri_volumes[0]["hostPath"]["type"] == "Directory"
        assert len(dri_mounts) == 1
        assert dri_mounts[0]["mountPath"] == "/dev/dri"
        assert dri_mounts[0]["readOnly"] is True

        startup = container["startupProbe"]
        assert startup["tcpSocket"]["port"] == "rpc"
        assert startup["periodSeconds"] == 5
        assert startup["failureThreshold"] == 12

        readiness = container["readinessProbe"]
        assert readiness["exec"]["command"][0:2] == ["/bin/sh", "-ec"]
        gate_script = readiness["exec"]["command"][2]
        assert "/opt/rpc/llama-cli --list-devices" in gate_script
        assert expected["probe"] in gate_script
        assert readiness["periodSeconds"] == 15
        assert readiness["timeoutSeconds"] == 20
        assert readiness["failureThreshold"] == 3


def test_profile_selectors_are_isolated_from_legacy_pool() -> None:
    """No profile pod matches a legacy Service and vice versa."""
    legacy_service_selectors: list[dict] = []
    legacy_template_labels: list[dict] = []
    for path in LEGACY_MANIFESTS:
        assert path.is_file(), path
        for doc in _documents(path):
            if doc["kind"] == "Service":
                legacy_service_selectors.append(doc["spec"]["selector"])
            elif doc["kind"] == "Deployment":
                legacy_template_labels.append(
                    doc["spec"]["template"]["metadata"]["labels"],
                )

    profile_docs = _documents(PROFILE_MANIFEST)
    for name in _PROFILES:
        deployment = _by_kind_name(profile_docs, "Deployment", name)
        profile_labels = deployment["spec"]["template"]["metadata"]["labels"]
        profile_selector = _profile_selector(name)

        # Profile pods must not be endpoints of any legacy Service, even
        # though they carry the same vendor label.
        for legacy_selector in legacy_service_selectors:
            assert not _selector_matches(legacy_selector, profile_labels), (
                f"{name} matched legacy selector {legacy_selector}"
            )
            assert profile_selector != legacy_selector

        # Profile Services must not select any legacy pod.
        service = _by_kind_name(profile_docs, "Service", name)
        for legacy_labels in legacy_template_labels:
            assert not _selector_matches(
                service["spec"]["selector"],
                legacy_labels,
            ), f"profile Service {name} selected a legacy pod"


def test_profile_manifest_has_no_site_specific_literals(profile_raw: str) -> None:
    """The public GitOps file carries no site IPs, host pinning or hotfixes."""
    for literal in FORBIDDEN_LITERALS:
        assert literal not in profile_raw, f"forbidden literal found: {literal}"
