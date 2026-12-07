import asyncio
import os
import re
import shutil
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import structlog
from fastapi import HTTPException, UploadFile
from sqlalchemy import select, update

from app.config import Settings, get_settings
from app.database import get_session_factory
from app.models import Album, Page, PageStatus
from app.pipeline.image_ops import sha256_file
from app.services.downloads import EXPORT_IMAGE_FORMATS, encode_export_image, export_encoder
from app.services.pipeline import process_pages_serialized
from app.services.uploads import save_validated_page_uploads
from app.utils.file_security import read_and_validate_upload
from app.utils.image_formats import SCAN_EXTENSIONS

EXPORT_NAME = re.compile(r"[0-9]{4,12}_p[0-9]{3,}_[0-9]{2,}(?:" + "|".join(map(re.escape, EXPORT_IMAGE_FORMATS)) + ")", re.IGNORECASE)
PRODUCTION = (Album.tenant_id.is_(None), Album.order_number.is_not(None))


def local_folder(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise HTTPException(422, "Wähle einen absoluten Ordner auf diesem PC.")
    try:
        path = path.resolve(strict=True)
        if path.is_dir() and not path.drive.startswith("\\\\") and len(str(path)) <= 512:
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(422, "Der gewählte Ordner ist nicht erreichbar.")


def write_photos(folder: Path, files: list[tuple[str, Path]], *, convert_images: bool = False) -> dict:
    pending = []
    staging = None
    with ExitStack() as stack:
        for name, source in files:
            target = folder / name
            exists = os.path.lexists(target)
            encoder = export_encoder(name, source) if convert_images else None
            if encoder or not exists:
                if staging is None:
                    staging = Path(stack.enter_context(TemporaryDirectory(prefix=".phosca-", dir=folder)))
                path = staging / name
                if encoder:
                    with path.open("wb") as output:
                        encode_export_image(source, output, encoder)
                else:
                    shutil.copyfile(source, path)
                source = path
            if exists:
                if target.is_symlink() or not target.is_file() or sha256_file(target) != sha256_file(source):
                    raise HTTPException(409, f"„{name}“ existiert bereits mit anderem Inhalt. Wähle einen anderen Zielordner.")
            else:
                pending.append((source, target))
        for source, target in pending:
            try:
                if os.name == "nt":
                    os.rename(source, target)
                else:
                    os.link(source, target)
            except FileExistsError as exc:
                raise HTTPException(409, f"„{target.name}“ wurde während des Exports angelegt. Prüfe den Zielordner.") from exc
    return {"folder": str(folder), "written": len(pending), "existing": len(files) - len(pending)}


def stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def scan_files(folder: Path) -> dict[Path, tuple[int, int, int]]:
    found = {}
    for path in sorted(folder.iterdir(), key=lambda file: file.name.casefold()):
        if path.suffix.lower() not in SCAN_EXTENSIONS or EXPORT_NAME.fullmatch(path.name):
            continue
        try:
            if not path.is_symlink() and path.is_file():
                found[path] = stamp(path)
        except OSError:
            continue
    return found


async def read_scan(path: Path, signature: tuple[int, int, int], settings: Settings):
    with path.open("rb") as source:
        try:
            scan, _ = await read_and_validate_upload(
                UploadFile(source, filename=path.name), max_file_size=settings.max_upload_size,
                max_request_size=settings.max_request_size, current_request_size=0, max_image_pixels=settings.max_image_pixels,
                max_image_frames=settings.max_image_frames,
            )
        except HTTPException:
            if stamp(path) != signature:
                return None
            raise
    return scan if stamp(path) == signature else None


class FolderWatch:
    def __init__(self):
        self.settings_lock = asyncio.Lock()
        self.export_lock = asyncio.Lock()
        self.warnings: dict[UUID, str] = {}
        self.observed: dict[UUID, dict] = {}
        self.processing: asyncio.Task | None = None
        self.last_scanned_order: UUID | None = None

    async def poll(self, settings: Settings) -> None:
        factory = get_session_factory()
        async with factory() as session:
            folders = (await session.execute(select(Album.id, Album.directory_path).where(
                *PRODUCTION, Album.directory_path.is_not(None),
            ))).all()
        for order_id, directory in folders:
            try:
                current = await asyncio.to_thread(scan_files, Path(directory))
            except OSError:
                self.warnings[order_id] = "Eingangsordner nicht erreichbar. PhoSca versucht es weiter."
                continue
            previous = self.observed.get(order_id, {})
            observed = {}
            failures = []
            now = time.monotonic()
            for path, signature in current.items():
                old, since, handled, issue = previous.get(path, (None, now, False, None))
                if old != signature:
                    since, handled, issue = now, False, None
                if not handled and signature[0] and now - since >= 2:
                    try:
                        scan = await read_scan(path, signature, settings)
                        if scan is not None:
                            async with self.settings_lock, factory() as session:
                                album = await session.get(Album, order_id)
                                if album and album.directory_path == directory:
                                    await save_validated_page_uploads(
                                        session=session, settings=settings, album_id=order_id,
                                        validated_uploads=[scan], idempotent_retry=True, analyze=False,
                                    )
                            handled, issue = True, None
                    except OSError:
                        issue = f"„{path.name}“ kann noch nicht gelesen werden."
                    except HTTPException:
                        handled = True
                        issue = f"„{path.name}“ konnte nicht importiert werden. Prüfe Dateiformat, Grösse und Inhalt des Scans."
                observed[path] = (signature, since, handled, issue)
                if issue:
                    failures.append(issue)
            self.observed[order_id] = observed
            self.warnings[order_id] = failures[0] if failures else ""

        if self.processing is not None:
            if not self.processing.done():
                return
            completed, self.processing = self.processing, None
            completed.result()
        async with self.settings_lock, factory() as session:
            query = select(Page).join(Album).where(
                *PRODUCTION, Album.auto_scan.is_(True), Page.status == PageStatus.uploaded,
            )
            if self.last_scanned_order is not None:
                # Continue after the last order and wrap around so large backlogs cannot block other orders.
                query = query.order_by(Page.album_id <= self.last_scanned_order, Page.album_id)
            page = await session.scalar(query.order_by(Page.created_at, Page.id).limit(1))
            if page:
                page.status = PageStatus.queued
                await session.commit()
                self.last_scanned_order = page.album_id
                self.processing = asyncio.create_task(process_pages_serialized([page.id], settings))

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.poll(get_settings())
            except Exception as exc:
                structlog.get_logger(__name__).exception("desktop_folder_poll_failed", error=str(exc))
            try:
                await asyncio.wait_for(stop.wait(), timeout=2)
            except asyncio.TimeoutError:
                continue
        if self.processing is not None:
            await self.processing


async def recover_interrupted_scans() -> None:
    async with get_session_factory()() as session:
        orders = select(Album.id).where(*PRODUCTION)
        await session.execute(update(Page).where(Page.album_id.in_(orders), Page.status == PageStatus.queued)
                              .values(status=PageStatus.uploaded))
        await session.execute(update(Page).where(Page.album_id.in_(orders), Page.status == PageStatus.processing)
                              .values(status=PageStatus.failed, error_message="PhoSca wurde während des Scans geschlossen."))
        await session.commit()
