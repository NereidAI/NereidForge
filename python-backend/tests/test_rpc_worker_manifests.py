# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Identity and contract tests for the administrator-owned llm-serving manifests.

The checked-in YAML files are the GitOps persistence of the live native and
Vulkan RPC Worker pools. NF Worker records bind to exact Namespace/Deployment/
Service names and the Service selectors/ports, so these tests pin that runtime
identity and the zero-replica NF-managed baseline. They parse the real YAML
files without contacting a cluster.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

MANIFEST_DIR = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "manifests"
    / "llm-serving"
)
NATIVE_MANIFEST = MANIFEST_DIR / "rpc-native-workers.yaml"
VULKAN_MANIFEST = MANIFEST_DIR / "rpc-vulkan-workers.yaml"

_WORKERS = {
    "rpc-rx9060xt": {
        "vendor": "amd",
        "backend": "hip",
        "image": "inference-rpc-hip",
        "probe": "ROCm[0-9]+",
        "probe_vendor": "Radeon",
        "resource": ("amd.com/gpu", "1"),
        "groups": [44, 992],
        "runtime_class": None,
        "dri_host_path": True,
    },
    "rpc-rtx3060": {
        "vendor": "nvidia",
        "backend": "cuda",
        "image": "inference-rpc-cuda",
        "probe": "CUDA[0-9]+",
        "probe_vendor": "NVIDIA GeForce RTX 3060",
        "resource": None,
        "groups": [44, 992],
        "runtime_class": "nvidia",
        "dri_host_path": True,
    },
    "rpc-xpu": {
        "vendor": "intel",
        "backend": "sycl",
        "image": "inference-rpc-sycl",
        "probe": "SYCL[0-9]+",
        "probe_vendor": "Arc.*B580",
        "resource": ("gpu.intel.com/xe", "1"),
        "groups": [44, 990, 992],
        "runtime_class": None,
        "dri_host_path": True,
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


@pytest.fixture(scope="module")
def native_docs() -> list[dict]:
    """Parse the native vendor Worker manifest once for the module."""
    assert NATIVE_MANIFEST.is_file(), NATIVE_MANIFEST
    return _documents(NATIVE_MANIFEST)


def test_native_manifest_documents_and_header(native_docs: list[dict]) -> None:
    """The file ships the Namespace plus one Service/Deployment per Worker."""
    raw = NATIVE_MANIFEST.read_text(encoding="utf-8")
    assert raw.startswith("# Copyright (C) 2026 NereidAI")
    assert "SPDX-License-Identifier: Apache-2.0" in raw.splitlines()[1]
    kinds = [(doc["kind"], doc["metadata"]["name"]) for doc in native_docs]
    assert ("Namespace", "llm-serving") in kinds
    for name in _WORKERS:
        assert ("Service", name) in kinds
        assert ("Deployment", name) in kinds
    assert len(native_docs) == 7


def test_native_services_preserve_dns_identity_and_rpc_port(
    native_docs: list[dict],
) -> None:
    """Each Service keeps the app/vendor selector and the named rpc 50052 port."""
    for name, expected in _WORKERS.items():
        service = _by_kind_name(native_docs, "Service", name)
        assert service["metadata"]["namespace"] == "llm-serving"
        assert service["spec"]["type"] == "ClusterIP"
        assert service["spec"]["selector"] == {
            "app": "llm-rpc-agent",
            "vendor": expected["vendor"],
        }
        ports = service["spec"]["ports"]
        assert ports == [{
            "name": "rpc",
            "port": 50052,
            "targetPort": "rpc",
            "protocol": "TCP",
        }]
        # The manifest must not pin a live ClusterIP; apply preserves it.
        assert "clusterIP" not in service["spec"]


def test_native_deployments_preserve_lease_baseline_and_device_gate(
    native_docs: list[dict],
) -> None:
    """Deployments keep zero baseline, selectors, device resources and probes."""
    for name, expected in _WORKERS.items():
        deployment = _by_kind_name(native_docs, "Deployment", name)
        metadata = deployment["metadata"]
        assert metadata["namespace"] == "llm-serving"
        assert metadata["labels"]["app"] == "llm-rpc-agent"
        assert metadata["labels"]["vendor"] == expected["vendor"]
        assert metadata["labels"]["backend"] == expected["backend"]
        assert metadata["labels"]["app.kubernetes.io/name"] == expected["image"]

        spec = deployment["spec"]
        # NF scale_up refuses a nonzero desired baseline; leases scale 0->1.
        assert spec["replicas"] == 0
        assert spec["strategy"]["type"] == "Recreate"
        selector = {"app": "llm-rpc-agent", "vendor": expected["vendor"]}
        assert spec["selector"]["matchLabels"] == selector
        template = spec["template"]
        assert template["metadata"]["labels"]["app"] == "llm-rpc-agent"
        assert template["metadata"]["labels"]["vendor"] == expected["vendor"]
        assert template["metadata"]["labels"]["backend"] == expected["backend"]
        pod_spec = template["spec"]
        assert pod_spec["nodeSelector"] == {
            "nereidai.io/gpu-vendor": expected["vendor"],
        }
        assert pod_spec["securityContext"]["supplementalGroups"] == expected["groups"]
        if expected["runtime_class"]:
            assert pod_spec["runtimeClassName"] == expected["runtime_class"]
        else:
            assert "runtimeClassName" not in pod_spec

        assert len(pod_spec["containers"]) == 1
        container = pod_spec["containers"][0]
        assert container["name"] == "rpc-agent"
        assert container["image"].startswith(
            f"ghcr.io/nereidai/{expected['image']}:",
        )
        assert container["ports"] == [{
            "name": "rpc",
            "containerPort": 50052,
            "protocol": "TCP",
        }]
        assert container["securityContext"]["allowPrivilegeEscalation"] is False
        assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]

        startup = container["startupProbe"]
        assert startup["tcpSocket"]["port"] == "rpc"
        readiness_command = container["readinessProbe"]["exec"]["command"][-1]
        assert expected["probe"] in readiness_command
        assert expected["probe_vendor"] in readiness_command

        if expected["resource"] is not None:
            resource_name, resource_value = expected["resource"]
            assert container["resources"]["limits"][resource_name] == resource_value
        else:
            assert "resources" not in container or not container["resources"]

        volumes = pod_spec.get("volumes", [])
        mounts = container.get("volumeMounts", [])
        dri_volumes = [v for v in volumes if v["name"] == "dri"]
        dri_mounts = [m for m in mounts if m["name"] == "dri"]
        if expected["dri_host_path"]:
            assert len(dri_volumes) == 1
            assert dri_volumes[0]["hostPath"]["path"] == "/dev/dri"
            assert dri_mounts and dri_mounts[0]["mountPath"] == "/dev/dri"
        else:
            assert dri_volumes == []
            assert dri_mounts == []


def test_native_manifest_has_no_site_specific_coordinates(native_docs) -> None:
    """The GitOps file carries no node hostnames, internal IPs or site PVC path."""
    raw = NATIVE_MANIFEST.read_text(encoding="utf-8")
    assert "kubernetes.io/hostname" not in raw
    assert "10.43." not in raw
    assert "llm-large-models" not in raw
    assert "/models/llama-rpc-hip" not in raw
    # The temporary cluster hotfix env must not be persisted as a site path.
    assert "ROCBLAS_TENSILE_LIBPATH=/models" not in raw
    # Parsed docs still carry the operator-managed vendor node selector.
    assert native_docs


def test_native_and_vulkan_manifests_share_runtime_identity() -> None:
    """Either flavor must satisfy the same NF DB Worker bindings and DNS."""
    native = _documents(NATIVE_MANIFEST)
    vulkan = _documents(VULKAN_MANIFEST)
    for name, expected in _WORKERS.items():
        for docs in (native, vulkan):
            service = _by_kind_name(docs, "Service", name)
            deployment = _by_kind_name(docs, "Deployment", name)
            assert service["metadata"]["namespace"] == "llm-serving"
            assert service["spec"]["selector"] == {
                "app": "llm-rpc-agent",
                "vendor": expected["vendor"],
            }
            assert service["spec"]["ports"][0]["port"] == 50052
            assert deployment["metadata"]["name"] == name
            assert deployment["spec"]["selector"]["matchLabels"] == {
                "app": "llm-rpc-agent",
                "vendor": expected["vendor"],
            }
