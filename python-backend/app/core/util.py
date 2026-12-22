# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities: ID generation, pagination, paginated response, datetime helpers."""
from __future__ import annotations

import re
import secrets
import time
from datetime import datetime, timezone
from typing import Any


_JSON_SAFE_INTEGER_MAX = 2**53 - 1
_K8S_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")


def normalize_k8s_label(value: object, *, field_name: str) -> str:
    """Validate an optional Kubernetes DNS-1035 label such as a namespace or Service.

    Empty input means that the binding or override is absent. Namespace and
    Service names reject dots and are limited to 63 characters, unlike node and
    Deployment DNS-subdomain names; syntax validation does not prove existence.
    This helper lives in core.util so configuration validators can use it
    without importing app.services, which would create an import cycle.
    """
    name = str(value or "").strip()
    if not name:
        return ""
    if len(name) > 63 or not _K8S_DNS_LABEL.fullmatch(name):
        raise ValueError(
            f"{field_name} must be a valid Kubernetes DNS label "
            "(lowercase alphanumeric, '-' boundaries, at most 63 characters)"
        )
    return name


def json_safe_int64(value: Any) -> int | str:
    """Preserve int64 artifact sizes beyond JavaScript's safe integer range.

    Small values remain JSON numbers for backward compatibility; larger values
    become decimal strings that browser clients treat as opaque or format only
    for display, never round-trip through a JavaScript number.
    """
    number = int(value or 0)
    return str(number) if abs(number) > _JSON_SAFE_INTEGER_MAX else number


def new_id(prefix: str) -> str:
    """Generate an ID matching the Go NewID format: {prefix}-{hex12}-{ms%100000}."""
    rand_hex = secrets.token_hex(6)
    ms = int(time.time() * 1000) % 100000
    return f"{prefix}-{rand_hex}-{ms}"


def page_bounds(page: int, page_size: int) -> tuple[int, int]:
    """Return (limit, offset) for a page/page_size pair."""
    if page < 1:
        page = 1
    if page_size < 1:
        page_size = 20
    return page_size, (page - 1) * page_size


def total_pages(total: int, page_size: int) -> int:
    """Compute the number of pages."""
    if page_size <= 0:
        return 1
    return (total + page_size - 1) // page_size


def paginate(items: list[Any], total: int, page: int, page_size: int) -> dict[str, Any]:
    """Build the standard paginated response envelope."""
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages(total, page_size),
    }


def iso(dt: datetime | None) -> str | None:
    """Serialize a datetime to ISO-8601 (Go-compatible)."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def now_utc() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(timezone.utc)
