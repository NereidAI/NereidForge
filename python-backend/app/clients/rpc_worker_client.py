# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Scale-only Kubernetes client for administrator-managed RPC Deployments.

NF never creates or patches Worker Pod templates. The privileged/hostNetwork
definition remains owned by cluster operators; this client changes replicas
through the Deployment scale subresource and reads the pre-existing Service
Endpoints. Optimistic resource versions prevent a delayed scale write from
overwriting a newer owner. A ready Endpoints subset proves only TCP endpoint
readiness, not GPU health, protocol compatibility, VRAM capacity, or model fit.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Optional

from kubernetes import client as k8s_client
from kubernetes.client.rest import ApiException

from app.clients.k8s import _load_kube_config_once
from app.services.rpc_workers import RpcWorkerLease

_K8S_REQUEST_TIMEOUT_SECONDS = 30


class RpcWorkerClusterError(RuntimeError):
    """Raised when a managed Worker cannot be scaled or verified."""


class RpcWorkerClient:
    """Lazy Kubernetes Apps/Core API wrapper for bound RPC workloads."""

    def __init__(self) -> None:
        """Initialize an unloaded client so non-cluster tests need no config."""
        self._loaded = False
        self._available = False
        self._apps: Any = None
        self._core: Any = None

    @property
    def available(self) -> bool:
        """Load Kubernetes credentials and the Apps API on first use."""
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
        if cancel_check is not None:
            cancel_check()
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
