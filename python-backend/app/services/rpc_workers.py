# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Durable exclusive leases for managed llama.cpp RPC Deployments.

The upstream RPC server serves one client connection at a time, so an endpoint
has at most one model-deployment owner. API reservation participates in the
same database transaction as version state and AsyncTask creation. Cluster
scaling and predictor-presence checks live elsewhere; this module enforces
ownership and persists release-pending work across Worker restarts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from app.models.orm import ModelVersion, RpcWorkerLease

LEASE_RESERVED = "reserved"
LEASE_STARTING = "starting"
LEASE_ACTIVE = "active"
LEASE_RELEASE_PENDING = "release_pending"


class RpcWorkerBusy(RuntimeError):
    """Raised when selected or auto-selected RPC endpoints are unavailable."""

    def __init__(
        self,
        endpoint: str,
        owner_task_id: str = "",
        *,
        message: str = "",
    ) -> None:
        """Identify the busy endpoint without exposing tenant or model data."""
        self.endpoint = endpoint
        self.owner_task_id = owner_task_id
        super().__init__(message or f"RPC Worker endpoint is already in use: {endpoint}")


class RpcWorkerLeaseService:
    """Create, query, fence, and remove exclusive RPC Worker leases."""

    def __init__(self, db: Session) -> None:
        """Bind the service to the caller's transaction/session."""
        self.db = db

    def reserve(
        self,
        *,
        task_id: str,
        tenant_id: str,
        model_id: str,
        model_version: str,
        isvc_namespace: str,
        isvc_name: str,
        endpoints: list[str],
        bindings: dict[str, dict[str, str]],
    ) -> list[RpcWorkerLease]:
        """Add missing leases for managed endpoints without committing.

        All existing rows are validated before any new row is added. Canonical
        endpoint ordering makes multi-Worker acquisition deterministic. An
        existing lease owned by the same task is idempotent unless release is
        pending; every other owner raises ``RpcWorkerBusy``. Endpoint primary
        keys and the Deployment unique constraint also resolve concurrent
        inserts at commit time, when one transaction loses the database race.
        """
        ordered = sorted({endpoint for endpoint in endpoints if endpoint in bindings})
        identity_by_endpoint = {
            endpoint: self._profile_identity(endpoint, bindings[endpoint])
            for endpoint in ordered
        }
        requested_groups = {
            identity["device_group"] for identity in identity_by_endpoint.values()
        }
        if len(requested_groups) != len(ordered):
            raise RpcWorkerBusy(
                "",
                message=(
                    "one deployment cannot reserve two RPC Worker Profiles from "
                    "the same physical device group"
                ),
            )
        existing = {
            endpoint: self.db.get(RpcWorkerLease, endpoint)
            for endpoint in ordered
        }
        group_leases = list(self.db.scalars(
            select(RpcWorkerLease).where(
                RpcWorkerLease.device_group.in_(requested_groups),
            )
        ).all())
        lease_by_group = {lease.device_group: lease for lease in group_leases}
        for endpoint in ordered:
            lease = existing[endpoint]
            identity = identity_by_endpoint[endpoint]
            group_lease = lease_by_group.get(identity["device_group"])
            if group_lease is not None and group_lease.endpoint != endpoint:
                raise RpcWorkerBusy(
                    group_lease.endpoint,
                    group_lease.owner_task_id,
                    message=(
                        f"RPC Worker device group {identity['device_group']} is "
                        f"already leased by {group_lease.endpoint}"
                    ),
                )
            if lease is None:
                continue
            binding = bindings[endpoint]
            if (
                lease.owner_task_id != task_id
                or lease.state == LEASE_RELEASE_PENDING
                or lease.isvc_name != isvc_name
                or lease.isvc_namespace != isvc_namespace
                or (lease.deployment_namespace, lease.deployment_name)
                != (binding["deployment_namespace"], binding["deployment_name"])
            ):
                raise RpcWorkerBusy(endpoint, lease.owner_task_id)

        leases: list[RpcWorkerLease] = []
        for endpoint in ordered:
            if existing[endpoint] is not None:
                leases.append(existing[endpoint])
                continue
            binding = bindings[endpoint]
            identity = identity_by_endpoint[endpoint]
            lease = RpcWorkerLease(
                endpoint=endpoint,
                deployment_namespace=binding["deployment_namespace"],
                deployment_name=binding["deployment_name"],
                service_name=binding["service"],
                vendor=identity["vendor"],
                backend=identity["backend"],
                device_group=identity["device_group"],
                gpu_count=binding.get("gpu_count", 1),
                owner_task_id=task_id,
                tenant_id=tenant_id,
                model_id=model_id,
                model_version=model_version,
                isvc_namespace=isvc_namespace,
                isvc_name=isvc_name,
                state=LEASE_RESERVED,
                scale_started=False,
                last_error="",
            )
            self.db.add(lease)
            leases.append(lease)
        return leases

    @staticmethod
    def _profile_identity(
        endpoint: str, binding: dict[str, str],
    ) -> dict[str, str]:
        """Return lease-snapshotted vendor/backend/device-group coordinates.

        ``managed_bindings`` normalizes every entry, so vendor and backend are
        always concrete profile tokens. The empty-string fallbacks only absorb
        hand-built bindings in tests and make an absent assertion explicit
        rather than re-introducing an 'unknown' token.
        """
        return {
            "vendor": str(binding.get("vendor") or ""),
            "backend": str(binding.get("backend") or ""),
            "device_group": str(binding.get("device_group") or endpoint),
        }

    def choose_free_endpoint(
        self,
        endpoints: list[str],
        bindings: dict[str, dict[str, str]] | None = None,
    ) -> str:
        """Return the first endpoint whose endpoint and device group are free.

        Automatic selection considers only administrator-configured NF-managed
        Workers whose namespace the operator enabled. Any lease row, including
        release-pending rows, excludes both the exact endpoint and every
        alternative Profile sharing its physical device group. A concurrent
        reservation race is resolved by the reservation unique constraints and
        returns 409.
        """
        ordered = sorted(set(endpoints))
        if not ordered:
            return ""
        profile_bindings = bindings or {}
        group_by_endpoint = {
            endpoint: str(
                profile_bindings.get(endpoint, {}).get("device_group") or endpoint
            )
            for endpoint in ordered
        }
        groups = set(group_by_endpoint.values())
        used_rows = list(self.db.scalars(
            select(RpcWorkerLease).where(
                or_(
                    RpcWorkerLease.endpoint.in_(ordered),
                    RpcWorkerLease.device_group.in_(groups),
                )
            )
        ).all())
        used_endpoints = {lease.endpoint for lease in used_rows}
        used_groups = {lease.device_group for lease in used_rows}
        for endpoint in ordered:
            if (
                endpoint not in used_endpoints
                and group_by_endpoint[endpoint] not in used_groups
            ):
                return endpoint
        return ""

    def for_task(self, task_id: str) -> list[RpcWorkerLease]:
        """Return all Workers owned by one deployment task in endpoint order."""
        return list(self.db.scalars(
            select(RpcWorkerLease)
            .where(RpcWorkerLease.owner_task_id == task_id)
            .order_by(RpcWorkerLease.endpoint)
        ).all())

    def all(self) -> list[RpcWorkerLease]:
        """Return every lease endpoint for terminal-task reconciliation."""
        return list(self.db.scalars(
            select(RpcWorkerLease).order_by(RpcWorkerLease.endpoint)
        ).all())

    def lock_for_update(
        self, endpoint: str, owner_task_id: str,
    ) -> RpcWorkerLease | None:
        """Lock one exact owner's lease through scaling and deletion.

        The owner predicate prevents a delayed reconciler from locking a new
        deployment's row after the old row was removed. PostgreSQL row locking
        makes acquisition, scale-down, and deletion one ownership critical
        section: a new owner cannot insert the same endpoint until the old
        transaction commits after zero replicas are confirmed. SQLite ignores
        ``FOR UPDATE`` in focused tests; endpoint/owner predicates still fence
        stale mutations.
        """
        return self.db.scalar(
            select(RpcWorkerLease)
            .where(
                RpcWorkerLease.endpoint == endpoint,
                RpcWorkerLease.owner_task_id == owner_task_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )

    def mark_starting(self, lease: RpcWorkerLease) -> None:
        """Record that the owner is about to scale its Deployment to one replica."""
        self._transition(lease, LEASE_STARTING)

    def mark_active(self, lease: RpcWorkerLease) -> None:
        """Record that the Worker has a ready Service endpoint."""
        self._transition(lease, LEASE_ACTIVE)

    def mark_scale_started(self, lease: RpcWorkerLease) -> None:
        """Remember that Kubernetes accepted this lease's zero-to-one scale."""
        lease.scale_started = True
        lease.updated_at = datetime.now(timezone.utc)

    def mark_release_pending(self, lease: RpcWorkerLease) -> None:
        """Mark a locked lease for release without committing its row lock."""
        if lease.state != LEASE_RELEASE_PENDING:
            lease.state = LEASE_RELEASE_PENDING
            lease.last_error = ""
            lease.updated_at = datetime.now(timezone.utc)

    def set_creation_run(self, task_id: str, run_id: str) -> int:
        """Persist the task-owned KFP creation run on every lease of the task.

        The owner predicate fences against a replacement lease that reused the
        endpoint after this task's row was deleted. A commit failure propagates
        to the caller, which must cancel the unrecorded run.
        """
        result = self.db.execute(
            update(RpcWorkerLease)
            .where(RpcWorkerLease.owner_task_id == task_id)
            .values(
                creation_run_id=run_id,
                updated_at=datetime.now(timezone.utc),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    def clear_creation_run(
        self, endpoint: str, owner_task_id: str, run_id: str = "",
    ) -> bool:
        """Clear the creation-run fence only for the exact recorded owner/run."""
        statement = update(RpcWorkerLease).where(
            RpcWorkerLease.endpoint == endpoint,
            RpcWorkerLease.owner_task_id == owner_task_id,
        )
        if run_id:
            statement = statement.where(RpcWorkerLease.creation_run_id == run_id)
        result = self.db.execute(
            statement.values(
                creation_run_id="",
                updated_at=datetime.now(timezone.utc),
            ).execution_options(synchronize_session=False)
        )
        self.db.commit()
        return bool(result.rowcount == 1)

    def clear_creation_run_for_task(self, task_id: str, run_id: str = "") -> int:
        """Clear the creation-run fence on every lease owned by the task."""
        statement = update(RpcWorkerLease).where(
            RpcWorkerLease.owner_task_id == task_id,
            RpcWorkerLease.creation_run_id != "",
        )
        if run_id:
            statement = statement.where(RpcWorkerLease.creation_run_id == run_id)
        result = self.db.execute(
            statement.values(
                creation_run_id="",
                updated_at=datetime.now(timezone.utc),
            ).execution_options(synchronize_session=False)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    def request_release_for_task(self, task_id: str) -> int:
        """Mark a failed/cancelled task's leases for live-absence-gated release.

        A single owner-qualified UPDATE avoids a read-modify-commit ABA that
        could overwrite a replacement lease reusing the same endpoint.
        """
        result = self.db.execute(
            update(RpcWorkerLease)
            .where(
                RpcWorkerLease.owner_task_id == task_id,
                RpcWorkerLease.state != LEASE_RELEASE_PENDING,
            )
            .values(
                state=LEASE_RELEASE_PENDING,
                last_error="",
                updated_at=datetime.now(timezone.utc),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    def request_release_for_consumer(
        self,
        *,
        tenant_id: str,
        model_id: str,
        model_version: str,
        isvc_namespace: str,
        isvc_name: str,
        undeploy_task_id: str,
    ) -> int:
        """Request release after an undeploy confirms the consumer ISVC is absent.

        The version row is locked and revalidated so a delayed undeploy task
        cannot release a newer deployment's lease that reused the deterministic
        ISVC name. Only leases owned by the version's current deployment task
        are marked; scale-down still waits for predictor-Pod absence.
        """
        version = self.db.scalar(
            select(ModelVersion)
            .where(
                ModelVersion.tenant_id == tenant_id,
                ModelVersion.model_id == model_id,
                ModelVersion.version == model_version,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        metadata = dict(getattr(version, "metadata_", {}) or {}) if version else {}
        if (
            version is None
            or metadata.get("deploy_status") != "terminating"
            or str(metadata.get("undeploy_task_id", "") or "") != undeploy_task_id
        ):
            self.db.rollback()
            return 0
        deploy_task_id = str(metadata.get("deploy_task_id", "") or "")
        if not deploy_task_id:
            self.db.rollback()
            return 0
        result = self.db.execute(
            update(RpcWorkerLease)
            .where(
                RpcWorkerLease.isvc_namespace == isvc_namespace,
                RpcWorkerLease.isvc_name == isvc_name,
                RpcWorkerLease.owner_task_id == deploy_task_id,
                RpcWorkerLease.state != LEASE_RELEASE_PENDING,
            )
            .values(
                state=LEASE_RELEASE_PENDING,
                last_error="",
                updated_at=datetime.now(timezone.utc),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    def record_release_error(
        self, endpoint: str, owner_task_id: str, error: str,
    ) -> None:
        """Persist a scale-down failure only while this task still owns the row.

        Coordinates are captured before the caller's rollback so an expired ORM
        object cannot refresh against a new owner. The conditional UPDATE also
        prevents a stale reconciler from overwriting a replacement lease.
        """
        self.db.execute(
            update(RpcWorkerLease)
            .where(
                RpcWorkerLease.endpoint == endpoint,
                RpcWorkerLease.owner_task_id == owner_task_id,
            )
            .values(
                state=LEASE_RELEASE_PENDING,
                last_error=str(error or "")[:2000],
                updated_at=datetime.now(timezone.utc),
            )
            .execution_options(synchronize_session=False)
        )
        self.db.commit()

    def delete_released(self, endpoint: str, owner_task_id: str) -> bool:
        """Delete the old owner's row after zero Worker replicas are confirmed.

        Endpoint and owner predicates fence a delayed caller against a row that
        was removed and recreated for another task. The caller must hold the
        endpoint row lock across the final Kubernetes stop and this DELETE.
        """
        result = self.db.execute(
            delete(RpcWorkerLease).where(
                RpcWorkerLease.endpoint == endpoint,
                RpcWorkerLease.owner_task_id == owner_task_id,
                RpcWorkerLease.state == LEASE_RELEASE_PENDING,
            ).execution_options(synchronize_session=False)
        )
        self.db.commit()
        return bool(result.rowcount == 1)

    @staticmethod
    def _transition(lease: RpcWorkerLease, state: str) -> None:
        """Update a lease timestamp; the Worker commits the shared transaction."""
        lease.state = state
        lease.last_error = ""
        lease.updated_at = datetime.now(timezone.utc)


def managed_bindings(system_config: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    """Extract validated managed bindings from platform system configuration."""
    from app.services.serving import managed_rpc_workers

    return managed_rpc_workers((system_config or {}).get("model_rpc_workers") or [])
