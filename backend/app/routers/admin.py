import hmac
import secrets
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.core.auth import OWNER_TENANT_ID, hash_api_key
from app.core.owner import OWNER_API, OWNER_COOKIE, SESSION_LABEL, SESSION_LIFETIME, owner_key, require_owner
from app.core.rate_limit import limiter
from app.database import get_async_session
from app.models import ApiKey, ApiRole
from app.services.trainer_monitor import dashboard

router = APIRouter(prefix=OWNER_API, tags=["owner"], include_in_schema=False)


class Unlock(BaseModel):
    key: SecretStr


@router.post("/session", status_code=204)
@limiter.limit("10/minute")
async def unlock(request: Request, payload: Unlock, session: AsyncSession = Depends(get_async_session)):
    supplied = payload.key.get_secret_value()
    key = await session.scalar(owner_key())
    if not key or len(supplied) > 128 or not hmac.compare_digest(key.key_hash, hash_api_key(supplied)):
        raise HTTPException(401, "That owner key was not accepted.")
    await session.execute(delete(ApiKey).where(
        ApiKey.tenant_id == OWNER_TENANT_ID, ApiKey.label == SESSION_LABEL,
        ApiKey.created_at <= datetime.now(timezone.utc) - SESSION_LIFETIME,
    ))
    token = secrets.token_urlsafe(32)
    session.add(ApiKey(tenant_id=OWNER_TENANT_ID, label=SESSION_LABEL, key_hash=hash_api_key(token), role=ApiRole.viewer))
    await session.commit()
    response = Response(status_code=204)
    https = request.url.scheme == "https" or request.headers.get("origin", "").startswith("https://")
    response.set_cookie(OWNER_COOKIE, token, max_age=int(SESSION_LIFETIME.total_seconds()), path=OWNER_API,
                        httponly=True, samesite="strict", secure=https)
    return response


@router.delete("/session", status_code=204)
async def lock(key: ApiKey = Depends(require_owner), session: AsyncSession = Depends(get_async_session)):
    await session.delete(key)
    await session.commit()
    response = Response(status_code=204)
    response.delete_cookie(OWNER_COOKIE, path=OWNER_API, httponly=True, samesite="strict")
    return response


@router.get("/training", dependencies=[Depends(require_owner)])
def training_dashboard(settings: Settings = Depends(get_settings)):
    try:
        return dashboard(settings)
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "The trainer’s saved status could not be read. Try refreshing in a moment.")
