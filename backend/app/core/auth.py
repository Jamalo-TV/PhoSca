"""Database-backed tenant API-key authentication for the control plane."""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_URL, UUID, uuid5

from fastapi import Cookie, Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import get_async_session
from app.models import Album, ApiKey, ApiRole, Tenant


@dataclass(frozen=True)
class Principal:
    key_id: UUID | None
    tenant_id: UUID | None
    role: ApiRole
    username: str | None = None
    training_consent_id: str | None = None


PROFILE_COOKIE = "phosca_profile"
PROFILE_PREFIX = "phosca/local/"
LOCAL_LIBRARY = "Local library"
PROFILE_LIFETIME = timedelta(days=30)
OWNER_TENANT_ID = uuid5(NAMESPACE_URL, "urn:phosca:installation-owner")


def hash_api_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


async def get_principal(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    profile_cookie: str | None = Cookie(default=None, alias=PROFILE_COOKIE),
    session: AsyncSession = Depends(get_async_session),
    settings: Settings = Depends(get_settings),
) -> Principal | None:
    if not settings.auth_required and not profile_cookie and not x_api_key:
        # The original local API operates on the existing, unassigned library.
        return Principal(key_id=None, tenant_id=None, role=ApiRole.admin)
    token = x_api_key or (profile_cookie if not settings.auth_required else None)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="X-API-Key is required.")
    key_hash = hash_api_key(token)
    row = (await session.execute(
        select(ApiKey, Tenant.name, Tenant.training_consent_id).join(Tenant).where(
            ApiKey.is_active.is_(True), Tenant.is_active.is_(True), ApiKey.key_hash == key_hash)
    )).first()
    record = row[0] if row else None
    # Constant-time comparison prevents different handling for malformed keys.
    if record is None or not hmac.compare_digest(record.key_hash, key_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")
    if record.tenant_id == OWNER_TENANT_ID:
        raise HTTPException(403, "This credential is for the owner dashboard.")
    if row[1].startswith(PROFILE_PREFIX):
        cutoff = datetime.now(timezone.utc) - PROFILE_LIFETIME
        if settings.auth_required or x_api_key or record.created_at.replace(tzinfo=timezone.utc) < cutoff:
            raise HTTPException(401, "Please sign in again.")
        tenant_id = None if row[1] == PROFILE_PREFIX + LOCAL_LIBRARY.casefold() else record.tenant_id
        return Principal(record.id, tenant_id, ApiRole.editor, record.label, row.training_consent_id if tenant_id else None)
    if not x_api_key:
        raise HTTPException(401, "Please sign in again.")
    return Principal(key_id=record.id, tenant_id=record.tenant_id, role=record.role)


async def require_write_principal(principal: Principal | None = Depends(get_principal)) -> Principal | None:
    if principal is not None and principal.role == ApiRole.viewer:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This API key is read-only.")
    return principal


async def require_profile(principal: Principal = Depends(get_principal)) -> Principal:
    if principal.username is None:
        raise HTTPException(401, "Sign in to open your library.")
    return principal


async def require_admin_principal(principal: Principal | None = Depends(get_principal)) -> Principal | None:
    if principal is not None and principal.role != ApiRole.admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This endpoint requires an administrator API key.")
    return principal


async def album_for_principal(session: AsyncSession, album_id: UUID, principal: Principal | None) -> Album:
    query = select(Album).where(Album.id == album_id)
    if principal is not None:
        query = query.where(Album.tenant_id == principal.tenant_id)
    album = await session.scalar(query)
    if album is None:
        # Deliberately do not disclose whether a foreign album exists.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Album not found.")
    return album
