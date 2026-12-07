import asyncio
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import Depends, Form, HTTPException
from pydantic import Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import dispose_engine, get_async_session
from app.main import create_app
from app.models import Album
from app.routers.albums import create_album_record
from app.schemas import AlbumCreate, AlbumRead
from app.schemas.common import StrictSchema
from app.services.desktop_folders import PRODUCTION, FolderWatch, local_folder, recover_interrupted_scans, write_photos
from app.services.downloads import ExportFormat
from app.services.library import ExportScope, production_files


class Folders(StrictSchema):
    input_directory: str | None = Field(default=None, max_length=512)
    output_directory: str | None = Field(default=None, max_length=512)
    auto_scan: bool = False


class DesktopOrder(AlbumCreate, Folders):
    order_number: str = Field(pattern=r"^[0-9]{1,12}$")


async def production_order(order_id: UUID, session: AsyncSession = Depends(get_async_session)) -> Album:
    order = await session.scalar(select(Album).where(Album.id == order_id, *PRODUCTION))
    if order is None:
        raise HTTPException(404, "Auftrag nicht gefunden.")
    return order


def create_desktop_app():
    app = create_app()
    watcher = FolderWatch()

    @asynccontextmanager
    async def lifespan(_):
        await recover_interrupted_scans()
        stop = asyncio.Event()
        monitor = asyncio.create_task(watcher.run(stop))
        try:
            yield
        finally:
            stop.set()
            await monitor
            await dispose_engine()

    app.router.lifespan_context = lifespan

    @app.post("/api/v1/desktop/orders", status_code=201, response_model=AlbumRead)
    async def create_order(payload: DesktopOrder, session: AsyncSession = Depends(get_async_session)):
        incoming = local_folder(payload.input_directory)
        outgoing = local_folder(payload.output_directory)
        return await create_album_record(
            payload, session, None, directory_path=str(incoming) if incoming else None,
            output_directory=str(outgoing) if outgoing else None, auto_scan=payload.auto_scan,
        )

    def folder_settings(order: Album):
        return {
            "input_directory": order.directory_path,
            "output_directory": order.output_directory,
            "auto_scan": order.auto_scan,
            "warning": watcher.warnings.get(order.id, "") if order.directory_path else "",
        }

    @app.get("/api/v1/desktop/orders/{order_id}/folders")
    async def get_folders(order: Album = Depends(production_order)):
        return folder_settings(order)

    @app.put("/api/v1/desktop/orders/{order_id}/folders")
    async def set_folders(payload: Folders, order: Album = Depends(production_order),
                          session: AsyncSession = Depends(get_async_session)):
        incoming = local_folder(payload.input_directory)
        outgoing = local_folder(payload.output_directory)
        async with watcher.settings_lock:
            if order.directory_path != (str(incoming) if incoming else None):
                watcher.observed.pop(order.id, None)
                watcher.warnings.pop(order.id, None)
            order.directory_path = str(incoming) if incoming else None
            order.output_directory = str(outgoing) if outgoing else None
            order.auto_scan = payload.auto_scan
            await session.commit()
        return folder_settings(order)

    @app.post("/api/v1/desktop/orders/{order_id}/export")
    async def export(order: Album = Depends(production_order), session: AsyncSession = Depends(get_async_session),
                     settings: Settings = Depends(get_settings), format: ExportFormat | None = None,
                     scope: ExportScope | None = None, photo_ids: list[UUID] | None = Form(None)):
        folder = local_folder(order.output_directory or order.directory_path)
        if folder is None:
            raise HTTPException(422, "Wähle einen Eingangs- oder Zielordner für den Export.")
        async with watcher.export_lock:
            files = await production_files(session, order, settings, format, scope=scope,
                                           photo_ids=set(photo_ids) if photo_ids is not None else None)
            try:
                return await asyncio.to_thread(write_photos, folder, files, convert_images=format is not None)
            except (OSError, ValueError) as exc:
                raise HTTPException(409, "Der Export wurde unterbrochen. Prüfe den Zielordner oder wähle ein anderes Dateiformat.") from exc

    return app
