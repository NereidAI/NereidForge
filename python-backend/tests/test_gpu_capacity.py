# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for the cluster GPU capacity discovery client."""

import asyncio
import types

import pytest

from app.clients import gpu_capacity


def _node(name, capacities, unschedulable=False, labels=None, ready=None):
    """Build a minimal Kubernetes Node-like object."""
    conditions = [] if ready is None else [
        types.SimpleNamespace(type="Ready", status="True" if ready else "False")
    ]
    return types.SimpleNamespace(
        metadata=types.SimpleNamespace(name=name, labels=labels or {}),
        spec=types.SimpleNamespace(unschedulable=unschedulable),
        status=types.SimpleNamespace(allocatable=capacities, conditions=conditions),
    )


def _patch_k8s(monkeypatch, nodes):
    """Replace the kubernetes config loader and node API with stubs."""
    fake_k8s = types.ModuleType("kubernetes")
    fake_config = types.ModuleType("kubernetes.config")
    fake_config.load_incluster_config = lambda: None
    fake_client = types.ModuleType("kubernetes.client")

    class FakeCoreV1Api:
        def list_node(self):
            return types.SimpleNamespace(items=nodes)

    fake_client.CoreV1Api = FakeCoreV1Api
    fake_k8s.config = fake_config
    fake_k8s.client = fake_client

    import sys

    monkeypatch.setitem(sys.modules, "kubernetes", fake_k8s)
    monkeypatch.setitem(sys.modules, "kubernetes.config", fake_config)
    monkeypatch.setitem(sys.modules, "kubernetes.client", fake_client)


def test_capacity_counts_shared_devices(monkeypatch):
    nodes = [
        _node("xpu-node-a", {"gpu.intel.com/xe": 20}),
        _node("xpu-node-b", {"gpu.intel.com/xe": 0}),
    ]
    _patch_k8s(monkeypatch, nodes)
    result = gpu_capacity.gpu_capacity()
    intel = result["vendors"]["intel"]
    assert intel["total"] == 20
    assert intel["max_per_node"] == 20
    assert intel["resource"] == "gpu.intel.com/xe"


def test_multiple_vendors_and_nodes(monkeypatch):
    nodes = [
        _node("gpu-a", {"nvidia.com/gpu": 4}),
        _node("gpu-b", {"nvidia.com/gpu": 8}),
    ]
    _patch_k8s(monkeypatch, nodes)
    result = gpu_capacity.gpu_capacity()
    nvidia = result["vendors"]["nvidia"]
    assert nvidia["total"] == 12
    assert nvidia["max_per_node"] == 8
    assert [n["name"] for n in nvidia["nodes"]] == ["gpu-a", "gpu-b"]


def test_cordoned_nodes_are_skipped(monkeypatch):
    nodes = [_node("drained", {"gpu.intel.com/xe": 20}, unschedulable=True)]
    _patch_k8s(monkeypatch, nodes)
    assert gpu_capacity.gpu_capacity()["vendors"] == {}


def test_quantity_string_parsed(monkeypatch):
    nodes = [_node("gpu-a", {"nvidia.com/gpu": "4"})]
    _patch_k8s(monkeypatch, nodes)
    assert gpu_capacity.gpu_capacity()["vendors"]["nvidia"]["total"] == 4


def test_node_models_and_not_ready_nodes(monkeypatch):
    """Placement options include product labels but exclude non-Ready nodes."""
    nodes = [
        _node(
            "gpu-a",
            {"nvidia.com/gpu": 1},
            labels={"nvidia.com/gpu.product": "NVIDIA RTX 3060"},
            ready=True,
        ),
        _node("gpu-b", {"nvidia.com/gpu": 1}, ready=False),
    ]
    _patch_k8s(monkeypatch, nodes)
    nvidia = gpu_capacity.gpu_capacity()["vendors"]["nvidia"]
    assert nvidia["nodes"] == [{
        "name": "gpu-a",
        "devices": 1,
        "gpu_model": "NVIDIA RTX 3060",
    }]


def test_validate_node_placement_checks_vendor_and_allocatable_count(monkeypatch):
    """An explicit node must currently advertise enough of the chosen resource."""
    nodes = [
        _node("gpu-a", {"nvidia.com/gpu": 1}),
        _node("gpu-b", {"nvidia.com/gpu": 2}),
    ]
    _patch_k8s(monkeypatch, nodes)

    gpu_capacity.validate_node_placement("gpu-b", "nvidia", 2)
    with pytest.raises(ValueError, match="fewer than the requested 2"):
        gpu_capacity.validate_node_placement("gpu-a", "nvidia", 2)
    with pytest.raises(ValueError, match="not ready/schedulable"):
        gpu_capacity.validate_node_placement("gpu-b", "amd", 1)
    with pytest.raises(ValueError, match="requires a non-CPU"):
        gpu_capacity.validate_node_placement("gpu-a", "cpu", 1)


def test_validate_cpu_node_placement_requires_ready_schedulable_node(monkeypatch):
    """CPU-only predictors may pin a ready node without an accelerator vendor."""
    nodes = [
        _node("cpu-a", {}, ready=True),
        _node("drained", {}, unschedulable=True),
        _node("not-ready", {}, ready=False),
    ]
    _patch_k8s(monkeypatch, nodes)

    gpu_capacity.validate_cpu_node_placement("cpu-a")
    with pytest.raises(ValueError, match="not ready/schedulable"):
        gpu_capacity.validate_cpu_node_placement("drained")
    with pytest.raises(ValueError, match="not ready/schedulable"):
        gpu_capacity.validate_cpu_node_placement("not-ready")
    with pytest.raises(ValueError, match="not ready/schedulable"):
        gpu_capacity.validate_cpu_node_placement("missing")


def test_compute_resources_exposes_node_details_and_rpc_directory(monkeypatch):
    """The deploy UI receives safe node and RPC directory fields only."""
    from app.api.routers.system import list_compute_resources

    nodes = [_node("gpu-a", {"nvidia.com/gpu": 1})]
    _patch_k8s(monkeypatch, nodes)

    class _Admin:
        """Return only the platform config needed by this response."""

        def get_system_config(self):
            """Provide one valid and normalized RPC suggestion."""
            return {"model_rpc_workers": [{
                "endpoint": "Worker-A.LAN:50052",
                "label": "RTX worker",
                "node": "gpu-a",
                "vendor": "nvidia",
                "backend": "cuda",
            }]}

    result = asyncio.run(list_compute_resources(
        types.SimpleNamespace(admin=_Admin()),
    ))
    cpu = next(item for item in result["resources"] if item["device"] == "cpu")
    assert cpu["nodes"] == []
    nvidia = next(item for item in result["resources"] if item["device"] == "nvidia")
    assert nvidia["nodes"] == [{
        "node": "gpu-a", "count": 1, "gpu_model": "",
    }]
    assert result["rpc_workers"] == [{
        "endpoint": "worker-a.lan:50052",
        "label": "RTX worker",
        "node": "gpu-a",
        # Every response entry always carries a concrete vendor/backend pair:
        # there is no 'unknown' member left to default to.
        "vendor": "nvidia",
        "backend": "cuda",
        "device_group": "worker-a.lan:50052",
        "gpu_count": 1,
        "managed": False,
        "enabled": False,
        "in_use": False,
        "device_group_in_use": False,
        "device_group_leased_by": "",
        "available": False,
        "backend_state": "unmanaged",
        "live_backend": "",
        "live_backend_label": "",
        "live_backend_image": "",
        "backend_drift": False,
        "drift_message": "",
    }]


def test_compute_resources_marks_enabled_managed_worker_available(monkeypatch):
    """Managed directory entries expose enablement and availability flags."""
    from app.api.routers import system as system_router
    from app.api.routers.system import list_compute_resources

    nodes = [_node("gpu-a", {})]
    _patch_k8s(monkeypatch, nodes)
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    monkeypatch.setattr(
        system_router,
        "_read_rpc_worker_backend_status",
        lambda *_args, **_kwargs: {
            "backend_state": "not_checked",
            "live_backend": "",
            "live_backend_label": "",
            "live_backend_image": "",
            "backend_drift": False,
            "drift_message": "",
        },
    )

    class _Admin:
        """Return one enabled managed Worker with node metadata."""

        def get_system_config(self):
            """Provide one managed RPC Worker directory entry."""
            return {"model_rpc_workers": [{
                "endpoint": "rpc-a.llm-serving.svc.cluster.local:50052",
                "label": "RX 9060 XT",
                "node": "amd-9060xt",
                "vendor": "amd",
                "backend": "vulkan",
                "deployment_namespace": "llm-serving",
                "deployment_name": "rpc-a",
                "service": "rpc-a",
            }]}

    result = asyncio.run(list_compute_resources(
        types.SimpleNamespace(admin=_Admin()),
    ))
    assert result["rpc_workers"] == [{
        "endpoint": "rpc-a.llm-serving.svc.cluster.local:50052",
        "label": "RX 9060 XT",
        "node": "amd-9060xt",
        "vendor": "amd",
        "backend": "vulkan",
        "device_group": "rpc-a.llm-serving.svc.cluster.local:50052",
        "gpu_count": 1,
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-a",
        "service": "rpc-a",
        "managed": True,
        "enabled": True,
        "in_use": False,
        "device_group_in_use": False,
        "device_group_leased_by": "",
        "available": True,
        "backend_state": "not_checked",
        "live_backend": "",
        "live_backend_label": "",
        "live_backend_image": "",
        "backend_drift": False,
        "drift_message": "",
    }]


def test_compute_resources_exposes_device_group_conflict_and_drift(monkeypatch):
    """Alternative Profiles on one leased GPU are unavailable and show drift."""
    from app.api.routers import system as system_router
    from app.api.routers.system import list_compute_resources

    _patch_k8s(monkeypatch, [])
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )

    sycl_endpoint = "rpc-xpu-sycl.llm-serving.svc.cluster.local:50052"
    vulkan_endpoint = "rpc-xpu-vulkan.llm-serving.svc.cluster.local:50052"

    class _Lease:
        """Minimal lease row consumed by the compute-resource selector."""

        endpoint = sycl_endpoint
        device_group = "ultra9/arc-b580-0"

    class _Scalars:
        """Return the one active device-group lease."""

        @staticmethod
        def all():
            return [_Lease()]

    class _DB:
        """Provide the SQLAlchemy scalars boundary used by the endpoint."""

        @staticmethod
        def scalars(_statement):
            return _Scalars()

    class _Admin:
        """Return paired Intel backend Profiles for the same physical GPU."""

        @staticmethod
        def get_system_config():
            return {"model_rpc_workers": [
                {
                    "endpoint": sycl_endpoint,
                    "node": "ultra9",
                    "vendor": "intel",
                    "backend": "sycl",
                    "device_group": "ultra9/arc-b580-0",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-xpu-sycl",
                    "service": "rpc-xpu-sycl",
                },
                {
                    "endpoint": vulkan_endpoint,
                    "node": "ultra9",
                    "vendor": "intel",
                    "backend": "vulkan",
                    "device_group": "ultra9/arc-b580-0",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-xpu-vulkan",
                    "service": "rpc-xpu-vulkan",
                },
            ]}

    def _live_status(_namespace, name, expected_backend):
        """Report the SYCL Profile as drifted and Vulkan as matched."""
        if name == "rpc-xpu-sycl":
            return {
                "backend_state": "drifted",
                "live_backend": "vulkan",
                "live_backend_label": "vulkan",
                "live_backend_image": "vulkan",
                "backend_drift": True,
                "drift_message": "lease declares 'sycl', live label='vulkan'",
            }
        assert expected_backend == "vulkan"
        return {
            "backend_state": "matched",
            "live_backend": "vulkan",
            "live_backend_label": "vulkan",
            "live_backend_image": "vulkan",
            "backend_drift": False,
            "drift_message": "",
        }

    monkeypatch.setattr(system_router, "_read_rpc_worker_backend_status", _live_status)

    result = asyncio.run(list_compute_resources(
        types.SimpleNamespace(admin=_Admin(), db=_DB()),
    ))
    by_endpoint = {item["endpoint"]: item for item in result["rpc_workers"]}
    sycl = by_endpoint[sycl_endpoint]
    vulkan = by_endpoint[vulkan_endpoint]

    assert sycl["in_use"] is True
    assert sycl["device_group_in_use"] is True
    assert sycl["device_group_leased_by"] == ""
    assert sycl["available"] is False
    assert sycl["backend_drift"] is True
    assert sycl["backend_state"] == "drifted"

    assert vulkan["in_use"] is False
    assert vulkan["device_group_in_use"] is True
    assert vulkan["device_group_leased_by"] == sycl_endpoint
    assert vulkan["available"] is False
    assert vulkan["backend_drift"] is False
    assert vulkan["backend_state"] == "matched"


def test_compute_resources_degrades_one_failing_probe(monkeypatch):
    """A raising live probe degrades only its own entry to not_checked."""
    from app.api.routers import system as system_router
    from app.api.routers.system import list_compute_resources

    _patch_k8s(monkeypatch, [])
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )

    def _live_status(_namespace, name, _expected_backend):
        """Raise for one Profile so the fan-out isolates the failure."""
        if name == "rpc-broken":
            raise RuntimeError("kubernetes API server unavailable")
        return {
            "backend_state": "matched",
            "live_backend": "vulkan",
            "live_backend_label": "vulkan",
            "live_backend_image": "vulkan",
            "backend_drift": False,
            "drift_message": "",
        }

    monkeypatch.setattr(system_router, "_read_rpc_worker_backend_status", _live_status)

    class _Admin:
        """Return one healthy and one failing managed Profile."""

        @staticmethod
        def get_system_config():
            return {"model_rpc_workers": [
                {
                    "endpoint": "rpc-ok.llm-serving.svc:50052",
                    "vendor": "amd",
                    "backend": "vulkan",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-ok",
                    "service": "rpc-ok",
                },
                {
                    "endpoint": "rpc-broken.llm-serving.svc:50052",
                    "vendor": "amd",
                    "backend": "vulkan",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-broken",
                    "service": "rpc-broken",
                },
            ]}

    result = asyncio.run(list_compute_resources(
        types.SimpleNamespace(admin=_Admin()),
    ))
    by_name = {
        item["deployment_name"]: item for item in result["rpc_workers"]
    }

    # The healthy Profile keeps its matched report.
    assert by_name["rpc-ok"]["backend_state"] == "matched"
    # The failing one still lists, without claiming any drift.
    broken = by_name["rpc-broken"]
    assert broken["backend_state"] == "not_checked"
    assert broken["backend_drift"] is False
    assert broken["drift_message"] == "Live Worker profile probe failed"


def test_compute_resources_probe_deadline_degrades_every_entry(monkeypatch):
    """A stalled Kubernetes read cannot block the deploy selector."""
    import time

    from app.api.routers import system as system_router
    from app.api.routers.system import list_compute_resources

    _patch_k8s(monkeypatch, [])
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )
    # Shrink the shared deadline so a slow probe trips it deterministically.
    monkeypatch.setattr(system_router, "_LIVE_BACKEND_PROBE_TIMEOUT_SECONDS", 0.05)

    def _live_status(_namespace, _name, _expected_backend):
        """Block longer than the probe deadline."""
        time.sleep(0.5)
        return {
            "backend_state": "matched",
            "live_backend": "",
            "live_backend_label": "",
            "live_backend_image": "",
            "backend_drift": False,
            "drift_message": "",
        }

    monkeypatch.setattr(system_router, "_read_rpc_worker_backend_status", _live_status)

    class _Admin:
        """Return two managed Profiles that both stall."""

        @staticmethod
        def get_system_config():
            return {"model_rpc_workers": [
                {
                    "endpoint": "rpc-slow-a.llm-serving.svc:50052",
                    "vendor": "amd",
                    "backend": "vulkan",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-slow-a",
                    "service": "rpc-slow-a",
                },
                {
                    "endpoint": "rpc-slow-b.llm-serving.svc:50052",
                    "vendor": "amd",
                    "backend": "vulkan",
                    "deployment_namespace": "llm-serving",
                    "deployment_name": "rpc-slow-b",
                    "service": "rpc-slow-b",
                },
            ]}

    result = asyncio.run(list_compute_resources(
        types.SimpleNamespace(admin=_Admin()),
    ))

    # Both probes sleep far longer than the deadline, so a 'not_checked'
    # report proves the fan-out gave up at _LIVE_BACKEND_PROBE_TIMEOUT_SECONDS
    # instead of waiting out the Kubernetes reads. (asyncio.run still drains
    # the abandoned probe threads at shutdown; that is test-harness cleanup,
    # not endpoint latency.)
    assert len(result["rpc_workers"]) == 2
    for item in result["rpc_workers"]:
        assert item["backend_state"] == "not_checked"
        assert item["backend_drift"] is False
        assert "deadline" in item["drift_message"]
