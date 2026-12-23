# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Cluster GPU capacity discovery from node allocatable extended resources.

Device plugins advertise physical GPUs AND shared/vGPU devices (e.g. the
Intel GPU plugin's ``shared-dev-num`` is reflected in the allocatable count
of ``gpu.intel.com/xe``). Reading node objects therefore gives the real
upper bound a training job may request, without a hardcoded limit.

The module is intentionally tolerant: when the pod lacks RBAC to list
nodes or the in-cluster config is unavailable, callers receive an empty
result and the UI falls back to an unbounded GPU-count field.
"""
from __future__ import annotations

import logging
from typing import Any

from app.services.accelerators import ACCELERATOR_PROFILES
from app.services.serving import normalize_node_name

logger = logging.getLogger(__name__)


def _resource_count(quantity: Any) -> int:
    """Convert a Kubernetes resource quantity object/string to an int."""
    if isinstance(quantity, (int, float)):
        return int(quantity)
    if quantity is None:
        return 0
    try:
        return int(str(quantity))
    except (TypeError, ValueError):
        return 0


def _node_ready(node: Any) -> bool:
    """Return whether a Node explicitly reports Ready.

    Minimal test doubles and older cached objects may omit conditions; those
    retain the historical optimistic behavior. An explicit non-True Ready
    condition excludes the node so deployment suggestions do not offer a node
    that cannot currently start a Pod.
    """
    conditions = getattr(node.status, "conditions", None) or []
    ready = next(
        (condition for condition in conditions if getattr(condition, "type", "") == "Ready"),
        None,
    )
    return ready is None or str(getattr(ready, "status", "True")) == "True"


def _node_gpu_model(node: Any, vendor: str) -> str:
    """Read the vendor's public product label when the device plugin exposes it."""
    labels = getattr(node.metadata, "labels", None) or {}
    keys = {
        "nvidia": ("nvidia.com/gpu.product",),
        "amd": ("amd.com/gpu.product",),
        "intel": ("gpu.intel.com/product",),
    }.get(vendor, ())
    for key in keys:
        value = str(labels.get(key) or "").strip()
        if value:
            return value
    return ""


def validate_node_placement(node: str, vendor: str, gpu_count: int) -> None:
    """Reject an explicit GPU node that cannot satisfy the requested vendor/count.

    This checks current schedulable allocatable capacity, not free devices or
    model fit. Kubernetes remains authoritative for final placement; a node can
    fill up or become cordoned after this check and the Pod may stay Pending.
    Empty ``node`` preserves automatic scheduling and performs no discovery.
    """
    normalized = normalize_node_name(node)
    if not normalized:
        return
    profile = ACCELERATOR_PROFILES.get(vendor)
    resource = profile.get("resource") if profile else None
    if not resource:
        raise ValueError("node selection requires a non-CPU accelerator vendor")

    info = gpu_capacity()["vendors"].get(vendor) or {}
    match = next(
        (entry for entry in info.get("nodes", []) if entry["name"] == normalized),
        None,
    )
    if match is None:
        raise ValueError(
            f"node {normalized} is not ready/schedulable with {resource} capacity; "
            "leave node empty for automatic scheduling or choose a listed node"
        )
    if int(gpu_count) > int(match["devices"]):
        raise ValueError(
            f"node {normalized} has {match['devices']} allocatable {resource} "
            f"device(s), fewer than the requested {gpu_count}"
        )


def _schedulable_nodes() -> list[Any]:
    """List ready, schedulable Nodes or return an empty list when unavailable.

    Import and API failures degrade to an empty list because capacity discovery
    is advisory; callers that require explicit placement turn the empty result
    into a validation error instead of scheduling onto an unverified node.
    """
    try:
        from kubernetes import client as kclient
        from kubernetes import config as kconfig
    except ImportError:
        return []

    try:
        kconfig.load_incluster_config()
    except Exception:
        try:
            kconfig.load_kube_config()
        except Exception as e:
            logger.info("gpu capacity unavailable: %s", e)
            return []

    try:
        core = kclient.CoreV1Api()
        nodes = core.list_node().items
    except Exception as e:
        logger.info("gpu capacity node list denied: %s", e)
        return []

    # Skip cordoned and explicitly NotReady nodes: they should not appear as
    # placement choices or inflate training/deployment capacity totals.
    return [
        node for node in nodes
        if not getattr(getattr(node, "spec", None), "unschedulable", False)
        and _node_ready(node)
    ]


def validate_cpu_node_placement(node: str) -> None:
    """Reject an explicit node for a CPU-only predictor when it is unavailable.

    Unlike ``validate_node_placement``, a CPU-only predictor requests no
    extended accelerator resource, so placement only requires the named Node to
    exist and be ready/schedulable. llama.cpp RPC uses this to keep the main
    predictor beside its selected managed Worker on the same host.
    """
    normalized = normalize_node_name(node)
    if not normalized:
        return
    match = next(
        (
            item for item in _schedulable_nodes()
            if getattr(getattr(item, "metadata", None), "name", "") == normalized
        ),
        None,
    )
    if match is None:
        raise ValueError(
            f"node {normalized} is not ready/schedulable; "
            "leave node empty for automatic scheduling or choose a listed node"
        )


def gpu_capacity() -> dict[str, Any]:
    """Return per-vendor shared-device capacity across schedulable nodes.

    Shape::

        {
          "vendors": {
            "nvidia": {
              "resource": "nvidia.com/gpu",
              "total": 8,
              "max_per_node": 4,
              "nodes": [{"name": "node-a", "devices": 4}],
            },
          }
        }

    Vendors without any advertised devices are omitted. Returns an empty
    ``vendors`` map when the Kubernetes API cannot be reached.
    """
    # Vendor id -> collected node entries.
    collected: dict[str, list[dict[str, Any]]] = {}
    for node in _schedulable_nodes():
        allocatable = getattr(node.status, "allocatable", None) or {}
        for vendor, profile in ACCELERATOR_PROFILES.items():
            resource = profile.get("resource")
            if not resource:
                continue
            count = _resource_count(allocatable.get(resource))
            if count <= 0:
                continue
            collected.setdefault(vendor, []).append({
                "name": node.metadata.name,
                "devices": count,
                "gpu_model": _node_gpu_model(node, vendor),
            })

    vendors: dict[str, Any] = {}
    for vendor, entries in collected.items():
        entries.sort(key=lambda e: e["name"])
        vendors[vendor] = {
            "resource": ACCELERATOR_PROFILES[vendor]["resource"],
            "total": sum(e["devices"] for e in entries),
            "max_per_node": max(e["devices"] for e in entries),
            "nodes": entries,
        }
    return {"vendors": vendors}
