"""The installation's owner credential is provisioned from the host only."""
import asyncio
import hmac
import sys
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_URL, uuid5

from fastapi import Cookie, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import OWNER_TENANT_ID, hash_api_key
from app.database import get_async_session, get_session_factory
from app.models import ApiKey, ApiRole, Tenant

OWNER_KEY_ID = uuid5(NAMESPACE_URL, "urn:phosca:installation-owner-key")
OWNER_COOKIE = "phosca_owner_session"
OWNER_API = "/api/v1/admin"
SESSION_LIFETIME = timedelta(hours=8)
SESSION_LABEL = "Owner dashboard session"


def owner_key():
    return select(ApiKey).join(Tenant).where(
        ApiKey.id == OWNER_KEY_ID, Tenant.id == OWNER_TENANT_ID, Tenant.is_active.is_(True), ApiKey.is_active.is_(True),
    )


async def require_owner(
    cookie: str | None = Cookie(default=None, alias=OWNER_COOKIE),
    session: AsyncSession = Depends(get_async_session),
) -> ApiKey:
    if cookie and len(cookie) <= 128:
        key = await session.scalar(select(ApiKey).where(
            ApiKey.tenant_id == OWNER_TENANT_ID, ApiKey.label == SESSION_LABEL, ApiKey.is_active.is_(True),
            ApiKey.key_hash == hash_api_key(cookie), ApiKey.created_at > datetime.now(timezone.utc) - SESSION_LIFETIME,
            owner_key().correlate(None).exists(),
        ))
        if key is not None:
            return key
    raise HTTPException(401, "Unlock the dashboard with your owner key.")


async def provision(key: str) -> None:
    if not 40 <= len(key) <= 128 or not key.isascii():
        raise ValueError("Use the owner setup helper to generate the key.")
    digest = hash_api_key(key)
    async with get_session_factory()() as session, session.begin():
        existing = await session.get(ApiKey, OWNER_KEY_ID)
        if existing:
            if not hmac.compare_digest(existing.key_hash, digest) or not existing.is_active:
                raise ValueError("This installation already has a different or disabled owner key.")
            return
        session.add(Tenant(id=OWNER_TENANT_ID, name="phosca/installation-owner"))
        await session.flush()
        session.add(ApiKey(id=OWNER_KEY_ID, tenant_id=OWNER_TENANT_ID, label="Installation owner",
                           key_hash=digest, role=ApiRole.viewer))


if __name__ == "__main__":
    asyncio.run(provision(sys.stdin.readline(130).strip()))
