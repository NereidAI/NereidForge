# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""API helpers: response envelopes, auth dependencies, service container access."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.auth import auth_required, require_auth, Claims
from app.db.session import SessionLocal
from app.services import Services


def get_db():
    """Yield a scoped DB session for the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_svc(request: Request, db: Session = Depends(get_db)) -> Services:
    """Build the Services container for the request (scoped to the DB session)."""
    return Services(db)


def tenant_id(
    request: Request,
    claims: Claims = Depends(require_auth),
) -> str:
    """Resolve the authenticated tenant and reject a conflicting tenant header.

    The browser still sends ``X-Tenant-Id`` for consistency with older routes,
    but it cannot broaden the caller's token scope. Only the unauthenticated
    development bypass may select another tenant through that header so local
    multi-tenant fixtures and manual API checks keep working.
    """
    claimed = claims.tenant_id or "default"
    selected = request.headers.get("X-Tenant-Id") or claimed
    if selected != claimed and (claims.issuer != "dev" or auth_required()):
        raise error(403, "X-Tenant-Id does not match the authenticated tenant")
    return selected


def username(claims: Claims = Depends(require_auth)) -> str:
    """Resolve the acting user from the verified token, never a spoofable header."""
    return claims.subject or "anonymous"


def require_platform_admin(
    claims: Claims = Depends(require_auth),
    svc: Services = Depends(get_svc),
) -> Claims:
    """Restrict global settings to current administrators in the default tenant."""
    is_dev_admin = (
        claims.issuer == "dev"
        and claims.subject == "admin"
        and claims.tenant_id == "default"
        and "admin" in claims.roles
    )
    if not is_dev_admin and not svc.admin.is_platform_admin(
        claims.subject, claims.tenant_id or "default", claims.roles,
    ):
        raise error(403, "platform administrator privileges required")
    return claims


def require_platform_super_admin(
    claims: Claims = Depends(require_auth),
    svc: Services = Depends(get_svc),
) -> Claims:
    """Restrict an operation to the enabled local admin in the default tenant.

    The development bypass already authenticates as that identity. Real tokens
    carry a user ID, so authorization resolves the current database row rather
    than trusting tenant headers or comparing the subject with a username.
    """
    is_dev_admin = (
        claims.issuer == "dev"
        and claims.subject == "admin"
        and claims.tenant_id == "default"
        and "admin" in claims.roles
    )
    if not is_dev_admin and not svc.admin.is_platform_super_admin(
        claims.subject, claims.tenant_id or "default", claims.roles,
    ):
        raise error(403, "platform super administrator privileges required")
    return claims


def error(status: int, message: str) -> HTTPException:
    """Build a Go-compatible error envelope."""
    return HTTPException(status_code=status, detail=message)


def not_found() -> HTTPException:
    """Return the standard 404 envelope."""
    return error(404, "resource not found")
