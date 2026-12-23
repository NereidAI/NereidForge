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
        "managed": False,
        "enabled": False,
        "in_use": False,
        "available": False,
    }]


def test_compute_resources_marks_enabled_managed_worker_available(monkeypatch):
    """Managed directory entries expose enablement and availability flags."""
    from app.api.routers.system import list_compute_resources

    nodes = [_node("gpu-a", {})]
    _patch_k8s(monkeypatch, nodes)
    monkeypatch.setattr(
        "app.core.config.config.serving.rpc_worker_namespaces", ["llm-serving"],
    )

    class _Admin:
        """Return one enabled managed Worker with node metadata."""

        def get_system_config(self):
            """Provide one managed RPC Worker directory entry."""
            return {"model_rpc_workers": [{
                "endpoint": "rpc-a.llm-serving.svc.cluster.local:50052",
                "label": "RX 9060 XT",
                "node": "amd-9060xt",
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
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-a",
        "service": "rpc-a",
        "managed": True,
        "enabled": True,
        "in_use": False,
        "available": True,
    }]
