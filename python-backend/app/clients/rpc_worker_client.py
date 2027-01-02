# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Scale-only Kubernetes client for administrator-managed RPC Deployments.

NF never creates Worker Deployments. The privileged/hostNetwork
definition remains owned by cluster operators; this client changes replicas
through the Deployment scale subresource and reads the pre-existing Service
Endpoints. Optimistic resource versions prevent a delayed scale write from
overwriting a newer owner. A ready Endpoints subset proves only TCP endpoint
readiness, not GPU health, protocol compatibility, VRAM capacity, or model fit.
The only object edit this client performs is setting the bound Deployment's
container resource limit to the lease's snapshotted gpu_count, applied before
the zero-to-one scale so the new replica allocates that count.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Optional

from kubernetes import client as k8s_client
from kubernetes.client.rest import ApiException

from app.clients.k8s import _load_kube_config_once
from app.services.rpc_workers import RpcWorkerLease

_K8S_REQUEST_TIMEOUT_SECONDS = 30
_RPC_BACKEND_MARKERS = ("vulkan", "cuda", "hip", "sycl", "cpu")
# Container extended resource names keyed by vendor; CPU has none.
_VENDOR_GPU_RESOURCE_NAMES = {
    "nvidia": "nvidia.com/gpu",
    "amd": "amd.com/gpu",
    "intel": "gpu.intel.com/xe",
}


def vendor_gpu_resource_name(vendor: str) -> str | None:
    """Return the container extended resource name for a vendor, if any.

    CPU has no GPU extended resource, so it returns None.
    """
    return _VENDOR_GPU_RESOURCE_NAMES.get(str(vendor).strip().lower())


def deployment_profile_backend(deployment: Any) -> tuple[str, str]:
    """Return the live Deployment's declared label and image backend.

    The first value is the Deployment-level ``metadata.labels.backend`` token
    (the profile manifests set the same label on the Pod template too); the
    second is inferred from the public ``inference-rpc-<backend>`` image
    coordinate. Empty strings mean that signal is absent or uses an unexpected
    coordinate.
    """
    metadata = getattr(deployment, "metadata", None)
    labels = getattr(metadata, "labels", None) or {}
    label_backend = str(labels.get("backend", "") or "").strip().lower()
    image_backend = ""
    pod_spec = getattr(getattr(deployment, "spec", None), "template", None)
    pod_spec = getattr(pod_spec, "spec", None)
    for container in getattr(pod_spec, "containers", None) or []:
        image = str(getattr(container, "image", "") or "").lower()
        for candidate in _RPC_BACKEND_MARKERS:
            if f"inference-rpc-{candidate}" in image:
                image_backend = candidate
                break
        if image_backend:
            break
    return label_backend, image_backend


def profile_backend_drift_reason(expected: str, deployment: Any) -> str:
    """Return a fail-closed drift explanation, or an empty string when compatible.

    A known lease backend must agree with every present live signal. A missing
    label is tolerated when the image coordinate proves the backend; a missing
    image marker is tolerated when the template label proves it. Contradictory
    label/image values are drift because NF must never silently scale a mutated
    Worker flavor. A lease carrying no backend assertion (empty, or 'unknown'
    written before directory profile metadata existed) skips drift checking
    rather than inventing an expectation.
    """
    wanted = str(expected or "").strip().lower()
    if not wanted or wanted == "unknown":
        return ""
    label_backend, image_backend = deployment_profile_backend(deployment)
    contradictions: list[str] = []
    if label_backend and label_backend != wanted:
        contradictions.append(f"label={label_backend!r}")
    if image_backend and image_backend != wanted:
        contradictions.append(f"image backend={image_backend!r}")
    if contradictions:
        return (
            f"lease declares {wanted!r}, live " + ", ".join(contradictions)
        )
    if label_backend == wanted or image_backend == wanted:
        return ""
    return (
        f"lease declares {wanted!r}, live label={label_backend or '<missing>'!r}, "
        f"image backend={image_backend or '<unknown>'!r}"
    )


class RpcWorkerClusterError(RuntimeError):
    """Raised when a managed Worker cannot be scaled or verified."""


class RpcWorkerClient:
    """Lazy Kubernetes Apps/Core API wrapper for bound RPC workloads."""

    def __init__(self) -> None:
        """Initialize an unloaded client so non-cluster tests need no config."""
        self._loaded = False
        self._available = False
        self._load_lock = threading.Lock()
        self._apps: Any = None
        self._core: Any = None

    @property
    def available(self) -> bool:
        """Load Kubernetes credentials and the Apps API on first use."""
        with self._load_lock:
            if not _load_kube_config_once(self):
                return False
            if self._apps is None:
                self._apps = k8s_client.AppsV1Api()
            return True

    def scale_up(
        self,
        lease: RpcWorkerLease,
        *,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> None:
        """Scale one stopped Deployment to one replica under the lease lock.

        Nonzero desired or current replicas before acquisition indicate a
        manual, terminating, or otherwise unowned consumer; fail instead of
        stealing it. The caller must persist ``scale_started`` immediately after
        this method returns and before waiting for readiness, so a process crash
        during model loading cannot lose NF's ownership of the scale operation.
        """
        if not self.available or self._apps is None:
            raise RpcWorkerClusterError("kubernetes API unavailable for RPC Worker lifecycle")
        name = lease.deployment_name
        namespace = lease.deployment_namespace
        scale = self._read_scale(namespace, name)
        current = int(getattr(scale.spec, "replicas", 0) or 0)
        if current != 0:
            raise RpcWorkerClusterError(
                f"RPC Worker Deployment {namespace}/{name} has {current} desired "
                "replicas; NF only acquires a stopped, administrator-owned Worker"
            )
        deployment = self._read_deployment(namespace, name)
        running = int(getattr(deployment.status, "replicas", 0) or 0)
        if running != 0:
            raise RpcWorkerClusterError(
                f"RPC Worker Deployment {namespace}/{name} still has {running} "
                "current replicas; NF waits for an existing Worker to terminate"
            )
        self._verify_profile_backend(lease, deployment)
        if cancel_check is not None:
            cancel_check()
        if self._apply_gpu_count(lease, deployment):
            # The container limit patch changed the Deployment, so re-read
            # the scale for a fresh resource version before the replica write.
            scale = self._read_scale(namespace, name)
        scale.spec.replicas = 1
        self._replace_scale(namespace, name, scale)

    def wait_for_ready(
        self,
        lease: RpcWorkerLease,
        *,
        timeout: float = 600.0,
        interval: float = 5.0,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> None:
        """Wait for an observed ready Deployment and its matching RPC Endpoint.

        This method performs reads only. The caller has already durably recorded
        the scale operation and released the lease row lock, so release
        reconciliation can proceed if the task fails or is cancelled.
        """
        if not self.available or self._apps is None or self._core is None:
            raise RpcWorkerClusterError("kubernetes API unavailable for RPC Worker lifecycle")
        name = lease.deployment_name
        namespace = lease.deployment_namespace
        deadline = time.monotonic() + timeout
        last = "Deployment has no ready replica"
        while time.monotonic() < deadline:
            if cancel_check is not None:
                cancel_check()
            deployment = self._read_deployment(namespace, name)
            generation = int(getattr(deployment.metadata, "generation", 0) or 0)
            observed = int(getattr(deployment.status, "observed_generation", 0) or 0)
            ready = int(getattr(deployment.status, "ready_replicas", 0) or 0)
            if observed >= generation and ready >= 1:
                if self._service_endpoint_ready(lease):
                    return
                last = f"Service {namespace}/{lease.service_name} has no ready RPC endpoint"
            self._sleep(interval, cancel_check)
        if cancel_check is not None:
            cancel_check()
        raise RpcWorkerClusterError(
            f"RPC Worker {namespace}/{name} was not ready within {timeout:.0f}s: {last}"
        )

    def stop_and_wait(
        self,
        lease: RpcWorkerLease,
        *,
        timeout: float = 120.0,
        interval: float = 5.0,
    ) -> None:
        """Scale an owned Deployment to zero and wait until its replicas terminate.

        A confirmed 404 means there is no Worker left to stop and is safe for
        lease deletion. API errors, resource-version conflicts, and terminating
        Pods retain the lease so a later reconciler retries instead of allowing
        an overlapping consumer.
        """
        if not self.available or self._apps is None:
            raise RpcWorkerClusterError("kubernetes API unavailable for RPC Worker lifecycle")
        name = lease.deployment_name
        namespace = lease.deployment_namespace
        try:
            scale = self._read_scale(namespace, name)
        except RpcWorkerClusterError as exc:
            if self._is_not_found(exc.__cause__):
                return
            raise
        desired = int(getattr(scale.spec, "replicas", 0) or 0)
        if desired != 0:
            scale.spec.replicas = 0
            self._replace_scale(namespace, name, scale)
        self._wait_for_zero_replicas(lease, timeout=timeout, interval=interval)

    def confirm_stopped_without_scaling(
        self,
        lease: RpcWorkerLease,
        *,
        timeout: float = 120.0,
        interval: float = 5.0,
    ) -> None:
        """Wait for an unowned Deployment to reach zero without changing it.

        Used when NF failed before its zero-to-one scale was accepted. A nonzero
        desired replica count means an external consumer may own the Worker;
        raising retains the lease and forbids any mutating scale call. Once the
        external owner independently scales to zero and old replicas terminate,
        the reconciler can delete only NF's coordination row.
        """
        if not self.available or self._apps is None:
            raise RpcWorkerClusterError("kubernetes API unavailable for RPC Worker lifecycle")
        namespace, name = lease.deployment_namespace, lease.deployment_name
        try:
            scale = self._read_scale(namespace, name)
        except RpcWorkerClusterError as exc:
            if self._is_not_found(exc.__cause__):
                return
            raise
        desired = int(getattr(scale.spec, "replicas", 0) or 0)
        if desired != 0:
            raise RpcWorkerClusterError(
                f"RPC Worker Deployment {namespace}/{name} was not started by NF "
                f"and has {desired} desired replicas; leaving it untouched"
            )
        self._wait_for_zero_replicas(lease, timeout=timeout, interval=interval)

    def inspect_profile_backend(
        self,
        namespace: str,
        name: str,
        expected: str,
    ) -> dict[str, Any]:
        """Read live profile identity for compute-resource drift visibility.

        This read-only probe never mutates the Deployment. Cluster/API failures
        are normalized to ``unknown`` so the selector can show a warning while
        the authoritative pre-scale check still fails closed. ``expected`` is
        always a concrete backend token: directory entries cannot be 'unknown',
        so there is nothing left to skip verification for.
        """
        wanted = str(expected or "").strip().lower()
        result: dict[str, Any] = {
            "backend_state": "not_checked",
            "live_backend": "",
            "live_backend_label": "",
            "live_backend_image": "",
            "backend_drift": False,
            "drift_message": "",
        }
        if not self.available or self._apps is None:
            result.update({
                "backend_state": "unknown",
                "drift_message": "Kubernetes API is unavailable for live backend verification",
            })
            return result
        try:
            deployment = self._read_deployment(namespace, name)
        except RpcWorkerClusterError as exc:
            result.update({
                "backend_state": "unknown",
                "drift_message": str(exc),
            })
            return result
        label_backend, image_backend = deployment_profile_backend(deployment)
        live_backend = label_backend or image_backend
        reason = profile_backend_drift_reason(wanted, deployment)
        result.update({
            "live_backend": live_backend,
            "live_backend_label": label_backend,
            "live_backend_image": image_backend,
            "backend_drift": bool(reason),
            "drift_message": reason,
            "backend_state": "drifted" if reason else "matched",
        })
        return result

    def _verify_profile_backend(self, lease: RpcWorkerLease, deployment: Any) -> None:
        """Fail closed when the live Worker template is not the leased backend.

        NF never patches the template flavor, so a manual flavor switch on the
        same Deployment must not be silently adopted under a user's explicit
        backend choice. The Deployment label and public image coordinate are
        both checked. Legacy leases with backend ``unknown`` retain
        scale-only behavior.
        """
        expected = str(getattr(lease, "backend", "") or "unknown").strip().lower()
        reason = profile_backend_drift_reason(expected, deployment)
        if not reason:
            return
        raise RpcWorkerClusterError(
            f"RPC Worker backend drift for {lease.deployment_namespace}/"
            f"{lease.deployment_name}: {reason}; refusing to scale an unexpected "
            "Worker profile"
        )

    def _apply_gpu_count(self, lease: RpcWorkerLease, deployment: Any) -> bool:
        """Align the bound Deployment container limit with lease.gpu_count.

        The bound Deployment is stopped and operator-owned; NF may patch its
        container resource limit because the lease snapshots the directory's
        gpu_count. The limit is aligned whenever the container declares the
        vendor's GPU extended resource and the current value differs from the
        target, or when the target exceeds one and no limit is declared yet.
        A container without resource requirements has no limit to align.
        Returns True when the Deployment was modified, so the caller re-reads
        the scale for a fresh resource version.
        """
        gpu_count = int(getattr(lease, "gpu_count", None) or 1)
        vendor = str(getattr(lease, "vendor", "") or "").strip().lower()
        resource_name = vendor_gpu_resource_name(vendor)
        if resource_name is None:
            return False
        metadata = getattr(deployment, "metadata", None)
        namespace = str(getattr(metadata, "namespace", "") or "")
        name = str(getattr(metadata, "name", "") or "")
        spec = getattr(deployment, "spec", None)
        template = getattr(spec, "template", None)
        pod_spec = getattr(template, "spec", None)
        containers = getattr(pod_spec, "containers", None) or []
        if not containers:
            return False
        container = containers[0]
        resources = getattr(container, "resources", None)
        if resources is None:
            return False
        limits = getattr(resources, "limits", None)
        if limits is None:
            limits = {}
            resources.limits = limits
        current = limits.get(resource_name)
        if current == str(gpu_count):
            return False
        if current is None and gpu_count <= 1:
            return False
        limits[resource_name] = str(gpu_count)
        try:
            self._apps.replace_namespaced_deployment(
                name, namespace, body=deployment,
                _request_timeout=_K8S_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise RpcWorkerClusterError(
                f"update RPC Worker Deployment {namespace}/{name} container "
                f"limit failed; {exc}"
            ) from exc
        return True

    def _wait_for_zero_replicas(
        self, lease: RpcWorkerLease, *, timeout: float, interval: float,
    ) -> None:
        """Wait until Deployment status reports no nonterminated replicas.

        A confirmed Deployment 404 is as stopped as a zero-replica Deployment.
        Other read failures and the deadline retain the caller's lease rather
        than allowing a replacement consumer to start over uncertain Pods.
        """
        namespace, name = lease.deployment_namespace, lease.deployment_name
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                deployment = self._read_deployment(namespace, name)
            except RpcWorkerClusterError as exc:
                if self._is_not_found(exc.__cause__):
                    return
                raise
            replicas = int(getattr(deployment.status, "replicas", 0) or 0)
            if replicas == 0:
                return
            time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
        raise RpcWorkerClusterError(
            f"RPC Worker Deployment {namespace}/{name} did not terminate within "
            f"{timeout:.0f}s"
        )

    def _read_scale(self, namespace: str, name: str) -> Any:
        """Read the Deployment scale with its optimistic-concurrency version."""
        try:
            return self._apps.read_namespaced_deployment_scale(
                name, namespace, _request_timeout=_K8S_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - boundary normalizes SDK failures
            raise RpcWorkerClusterError(
                f"read RPC Worker scale {namespace}/{name} failed: {exc}"
            ) from exc

    def _replace_scale(self, namespace: str, name: str, scale: Any) -> None:
        """Replace the scale object using the resource version just read."""
        try:
            self._apps.replace_namespaced_deployment_scale(
                name, namespace, body=scale,
                _request_timeout=_K8S_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - conflict must abort acquisition/release
            raise RpcWorkerClusterError(
                f"set RPC Worker replicas for {namespace}/{name} failed: {exc}"
            ) from exc

    def _read_deployment(self, namespace: str, name: str) -> Any:
        """Read one Deployment and normalize Kubernetes failures for callers."""
        try:
            return self._apps.read_namespaced_deployment(
                name, namespace, _request_timeout=_K8S_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - boundary converts SDK failures
            raise RpcWorkerClusterError(
                f"read RPC Worker Deployment {namespace}/{name} failed: {exc}"
            ) from exc

    def _service_endpoint_ready(self, lease: RpcWorkerLease) -> bool:
        """Return whether the bound Service exposes a ready address and RPC port."""
        try:
            endpoints = self._core.read_namespaced_endpoints(
                lease.service_name,
                lease.deployment_namespace,
                _request_timeout=_K8S_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception:  # noqa: BLE001 - 404 and transient reads both retry
            return False
        port_text = lease.endpoint.rsplit(":", 1)[-1]
        expected_port = int(port_text)
        for subset in endpoints.subsets or []:
            addresses = subset.addresses or []
            ports = subset.ports or []
            if addresses and any(int(port.port or 0) == expected_port for port in ports):
                return True
        return False

    @staticmethod
    def _is_not_found(error: BaseException | None) -> bool:
        """Return whether the wrapped Kubernetes error is a confirmed 404."""
        return isinstance(error, ApiException) and error.status == 404

    @staticmethod
    def _sleep(interval: float, cancel_check: Optional[Callable[[], None]]) -> None:
        """Sleep in short slices so user cancellation remains responsive."""
        remaining = interval
        while remaining > 0:
            if cancel_check is not None:
                cancel_check()
            delay = min(2.0, remaining)
            time.sleep(delay)
            remaining -= delay


rpc_worker_client = RpcWorkerClient()
