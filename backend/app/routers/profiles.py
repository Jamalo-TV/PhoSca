"""Username-only profiles for the local installation."""
import secrets
import unicodedata
from datetime import datetime, timezone

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, StrictBool
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.core.auth import (
    LOCAL_LIBRARY, PROFILE_COOKIE, PROFILE_LIFETIME, PROFILE_PREFIX,
    Principal, get_principal, hash_api_key, require_profile,
)
from app.database import get_async_session
from app.models import Album, ApiKey, ApiRole, Tenant

router = APIRouter(prefix="/api/v1/profile", tags=["profiles"])


class SignIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class TrainingChoice(BaseModel):
    enabled: StrictBool


def profile_details(username: str | None, tenant: Tenant | None) -> dict:
    result = {"username": username}
    if tenant is not None and username and username.casefold() != LOCAL_LIBRARY.casefold():
        result["training_opt_in"] = tenant.training_opt_in
    return result


@router.get("")
async def current_profile(
    principal: Principal = Depends(get_principal), session: AsyncSession = Depends(get_async_session),
):
    legacy = False
    if principal.key_id is None:
        legacy = bool(await session.scalar(select(Album.id).where(
            Album.tenant_id.is_(None), Album.order_number.is_(None),
        ).limit(1)))
    tenant = await session.get(Tenant, principal.tenant_id) if principal.username and principal.tenant_id else None
    return {**profile_details(principal.username, tenant), "has_local_library": legacy}


@router.post("")
async def sign_in(
    payload: SignIn, request: Request, response: Response,
    session: AsyncSession = Depends(get_async_session), settings: Settings = Depends(get_settings),
):
    if settings.auth_required:
        raise HTTPException(403, "Username sign-in is available in local mode.")
    username = unicodedata.normalize("NFKC", payload.username).strip()
    if not username or len(username) > 64 or not username.isprintable():
        raise HTTPException(422, "Enter a username of 1 to 64 visible characters.")
    if username.casefold() == LOCAL_LIBRARY.casefold():
        username = LOCAL_LIBRARY
    name = PROFILE_PREFIX + username.casefold()
    lookup = select(Tenant).where(Tenant.name == name)
    tenant = await session.scalar(lookup)
    if tenant is None:
        try:
            async with session.begin_nested():
                tenant = Tenant(name=name)
                session.add(tenant)
                await session.flush()
        except IntegrityError:
            tenant = (await session.scalars(lookup)).one()
    if not tenant.is_active:
        raise HTTPException(403, "This profile is unavailable.")
    await session.execute(delete(ApiKey).where(
        ApiKey.tenant_id == tenant.id, ApiKey.created_at < datetime.now(timezone.utc) - PROFILE_LIFETIME,
    ))
    token = secrets.token_urlsafe(32)
    session.add(ApiKey(tenant_id=tenant.id, label=username, role=ApiRole.editor, key_hash=hash_api_key(token)))
    await session.commit()
    response.set_cookie(PROFILE_COOKIE, token, max_age=int(PROFILE_LIFETIME.total_seconds()), httponly=True,
                        secure=request.url.scheme == "https", samesite="strict")
    return profile_details(username, tenant)


@router.patch("/training")
async def set_training_choice(
    payload: TrainingChoice, principal: Principal = Depends(require_profile),
    session: AsyncSession = Depends(get_async_session),
):
    if principal.tenant_id is None:
        raise HTTPException(403, "Scan improvement is available in personal libraries.")
    tenant = (await session.scalars(select(Tenant).where(Tenant.id == principal.tenant_id).with_for_update())).one()
    if tenant.training_opt_in is not payload.enabled:
        tenant.training_opt_in = payload.enabled
        # A fresh opt-in never reactivates pages from an earlier enrollment.
        tenant.training_consent_id = secrets.token_hex(16) if payload.enabled else None
        await session.commit()
    return profile_details(principal.username, tenant)


@router.delete("", status_code=204)
async def sign_out(
    cookie: str | None = Cookie(default=None, alias=PROFILE_COOKIE),
    session: AsyncSession = Depends(get_async_session),
):
    if cookie:
        await session.execute(delete(ApiKey).where(
            ApiKey.key_hash == hash_api_key(cookie), ApiKey.tenant.has(Tenant.name.startswith(PROFILE_PREFIX)),
        ))
        await session.commit()
    response = Response(status_code=204)
    response.delete_cookie(PROFILE_COOKIE, httponly=True, samesite="strict")
    return response
