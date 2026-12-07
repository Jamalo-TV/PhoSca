from asyncio import to_thread
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from kombu.exceptions import OperationalError
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.core.auth import Principal, album_for_principal, get_principal, require_profile, require_write_principal
from app.core.rate_limit import limiter
from app.database import get_async_session
from app.models import Album, AlbumStatus, ExtractedPhoto, Page, PageStatus
from app.services.deletion import delete_page_with_assets
from app.services.downloads import ExportFormat, stream_zip
from app.services.library import (
    ExportScope, album_contents, checked_photo_signatures, customer_files, describe_page, describe_production_page, page_review,
    production_files,
)
from app.services.pipeline import process_pages_serialized
from app.services.uploads import save_page_uploads
from app.tasks.pipeline import process_pages_task

router = APIRouter(prefix="/api/v1/library", tags=["library"])


@router.get("")
async def library(session: AsyncSession = Depends(get_async_session), principal: Principal = Depends(require_profile)):
    first_page = (select(Page.id).where(Page.album_id == Album.id).order_by(Page.created_at, Page.id)
                  .limit(1).scalar_subquery())
    saved_photos = (
        ExtractedPhoto.album_id == Album.id, ExtractedPhoto.active_detection(), ExtractedPhoto.storage_path != "",
    )
    count = select(func.count(ExtractedPhoto.id)).where(*saved_photos).scalar_subquery()
    first_photo = (select(ExtractedPhoto.id).where(*saved_photos).order_by(ExtractedPhoto.created_at, ExtractedPhoto.id)
                   .limit(1).scalar_subquery())
    rows = await session.execute(select(Album, first_page, first_photo, count).where(
                                 Album.tenant_id == principal.tenant_id, Album.order_number.is_(None))
                                 .order_by(Album.updated_at.desc(), Album.created_at.desc(), Album.id))
    return [{"id": album.id, "name": album.name, "kind": album.kind, "updated_at": album.updated_at,
             "page_count": album.total_pages, "photo_count": photos, "cover_page": cover, "cover_photo": first}
            for album, cover, first, photos in rows]


@router.post("/quick-scans", status_code=201)
@limiter.limit("10/minute")
async def quick_scan(
    request: Request, files: list[UploadFile] = File(...), session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_profile), settings: Settings = Depends(get_settings),
):
    # The batch and its first upload commit together; a rejected file leaves no empty history item.
    name = Path(files[0].filename or "Quick scan").stem.strip() or "Quick scan"
    album = Album(name=name[:255], kind="scan", tenant_id=principal.tenant_id)
    session.add(album)
    await session.flush()
    await save_page_uploads(session=session, settings=settings, album_id=album.id, files=files, idempotent_retry=True, analyze=False)
    return {"id": album.id}


async def open_collection(session: AsyncSession, album_id: UUID, principal: Principal) -> Album:
    if principal.username is not None:
        return await album_for_principal(session, album_id, principal)
    album = await session.scalar(select(Album).where(
        Album.id == album_id, Album.tenant_id == principal.tenant_id, Album.order_number.is_not(None),
    ))
    if album is None:
        raise HTTPException(401, "Sign in to open your library.")
    return album


@router.get("/{album_id}")
async def collection(
    album_id: UUID, session: AsyncSession = Depends(get_async_session), principal: Principal = Depends(get_principal),
    settings: Settings = Depends(get_settings),
):
    album = await open_collection(session, album_id, principal)
    if album.order_number is not None:
        pages, photos = await album_contents(session, album.id, include_rejected=True)
        return {"id": album.id, "name": album.name, "order_number": album.order_number, "description": album.description,
                "pages": [{**describe_production_page(page, photos[page.id], settings)[0], "number": number}
                          for number, page in enumerate(pages, 1)]}
    pages, photos = await album_contents(session, album.id)
    return {"id": album.id, "name": album.name, "kind": album.kind,
            "pages": [describe_page(page, photos[page.id], settings) for page in pages]}


@router.post("/{album_id}/scan", status_code=202)
async def scan_uploaded_pages(
    album_id: UUID, background_tasks: BackgroundTasks, session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_write_principal), settings: Settings = Depends(get_settings),
    page_id: UUID | None = None, only_uploaded: bool = False,
):
    album = await open_collection(session, album_id, principal)
    eligible = (PageStatus.uploaded,) if only_uploaded else (PageStatus.uploaded, PageStatus.failed)
    query = select(Page).where(Page.album_id == album.id, Page.status.in_(eligible))
    if page_id is not None:
        query = query.where(Page.id == page_id)
    pages = (await session.scalars(query.order_by(Page.created_at, Page.id).with_for_update())).all()
    if not pages:
        return {"queued": 0}
    for page in pages:
        page.status = PageStatus.queued
    album.status = AlbumStatus.processing
    await session.flush()
    if settings.celery_task_always_eager:
        background_tasks.add_task(process_pages_serialized, [page.id for page in pages], settings)
    else:
        # The worker locks the page on entry, so it sees the queued state only after commit.
        try:
            await to_thread(process_pages_task.delay, [str(page.id) for page in pages])
        except OperationalError as exc:
            await session.rollback()
            raise HTTPException(503, "The scanner is unavailable. Your uploads are saved. Try scanning again.") from exc
    await session.commit()
    return {"queued": len(pages)}


async def collection_page(session, album_id, page_id, principal):
    album = await open_collection(session, album_id, principal)
    page = await session.scalar(select(Page).where(Page.id == page_id, Page.album_id == album.id).with_for_update())
    if page is None:
        raise HTTPException(404, "Page not found.")
    return album, page


class PageCheck(BaseModel):
    revision: str


@router.post("/{album_id}/pages/{page_id}/check")
async def keep_page(
    album_id: UUID, page_id: UUID, payload: PageCheck, session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_write_principal), settings: Settings = Depends(get_settings),
):
    album, page = await collection_page(session, album_id, page_id, principal)
    photos = (await session.scalars(select(ExtractedPhoto).where(
        ExtractedPhoto.page_id == page.id, ExtractedPhoto.active_detection(),
    ).order_by(ExtractedPhoto.created_at, ExtractedPhoto.id))).all()
    result, approved_crops = page_review(page, photos, settings)
    if result["state"] not in {"check", "ready"} or result["revision"] != payload.revision:
        raise HTTPException(409, "Die Seite wurde geändert. Öffne sie erneut, um die aktuellen Fotos zu prüfen."
                            if album.order_number else "This page has changed. Reopen it to check the latest photos.")
    if approved_crops is None:
        raise HTTPException(409, "Korrigiere oder entferne den leeren Rahmen, bevor du die Seite freigibst."
                            if album.order_number else "Adjust or remove the empty outline before keeping this page.")
    page.processing_metadata = {**(page.processing_metadata or {}), "customer_checked": result["revision"],
                                "customer_checked_crops": approved_crops,
                                "customer_checked_photos": checked_photo_signatures(page, result["photos"])}
    await session.commit()
    return {"state": "ready"}


@router.delete("/{album_id}/pages/{page_id}", status_code=204)
async def remove_page(
    album_id: UUID, page_id: UUID, session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_profile), settings: Settings = Depends(get_settings),
):
    album, page = await collection_page(session, album_id, page_id, principal)
    await session.refresh(album, with_for_update=True)
    await delete_page_with_assets(session, album, page, settings)
    return Response(status_code=204)


@router.get("/{album_id}/export")
async def export_production(
    album_id: UUID, session: AsyncSession = Depends(get_async_session), principal: Principal = Depends(get_principal),
    settings: Settings = Depends(get_settings),
    format: ExportFormat | None = None, scope: ExportScope | None = None,
):
    return await production_archive(album_id, session, principal, settings, format, scope=scope)


@router.post("/{album_id}/export")
async def export_selected_production(
    album_id: UUID, photo_ids: list[UUID] = Form(...), session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(get_principal), settings: Settings = Depends(get_settings),
    format: ExportFormat | None = None,
):
    return await production_archive(album_id, session, principal, settings, format, scope="selected", photo_ids=set(photo_ids))


async def production_archive(
    album_id: UUID, session: AsyncSession, principal: Principal, settings: Settings, export_format: ExportFormat | None,
    *, scope: ExportScope | None, photo_ids: set[UUID] | None = None,
):
    album = await open_collection(session, album_id, principal)
    if album.order_number is None:
        raise HTTPException(404, "Auftrag nicht gefunden.")
    files = await production_files(session, album, settings, export_format, scope=scope, photo_ids=photo_ids)
    return StreamingResponse(stream_zip(files, convert_images=export_format is not None), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{album.order_number}_PhoSca.zip"'})


@router.get("/{album_id}/download/{kind}")
async def download_collection(
    album_id: UUID, kind: Literal["photos", "pages"], session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_profile),
):
    return await collection_archive(album_id, kind, session, principal)


@router.post("/{album_id}/download/photos")
async def download_selected_photos(
    album_id: UUID, photo_ids: list[UUID] = Form(...), session: AsyncSession = Depends(get_async_session),
    principal: Principal = Depends(require_profile),
):
    return await collection_archive(album_id, "photos", session, principal, set(photo_ids))


async def collection_archive(
    album_id: UUID, kind: str, session: AsyncSession, principal: Principal, selected: set[UUID] | None = None,
):
    album = await album_for_principal(session, album_id, principal)
    pages, photos = await album_contents(session, album.id)
    files = []
    for number, page in enumerate(pages, 1):
        filename = Path(page.original_filename.replace("\\", "/")).name
        if kind == "pages":
            files.append((f"{number:03d} - {filename}", Path(page.storage_path)))
        else:
            for index, photo in enumerate(photos[page.id], 1):
                if selected is not None and photo.id not in selected:
                    continue
                path = customer_files(photo).primary
                if path:
                    files.append((f"{number:03d} - {Path(filename).stem} - photo {index:02d}{path.suffix}", path))
    if selected is not None and len(files) != len(selected):
        raise HTTPException(409, "Your selection has changed. Reopen the photos and choose them again.")
    if not files:
        raise HTTPException(404, "There are no files to download yet.")
    if any(not path.is_file() for _, path in files):
        raise HTTPException(409, "A file is missing from storage. The archive could not be prepared.")
    suffix = "selected photos" if selected is not None else kind
    name = quote(f"{album.name} - {suffix}.zip", safe="")
    return StreamingResponse(stream_zip(files), media_type="application/zip",
                             headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})
