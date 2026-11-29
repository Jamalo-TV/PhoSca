"""Verified deletion of an album and every locally managed derivative."""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Album, AlbumStatus, Page, PageStatus, ProcessingRun


def _inside(root: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _remove_tree(root: Path, target: Path) -> None:
    if target.exists() and _inside(root, target):
        shutil.rmtree(target)


async def delete_page_with_assets(session: AsyncSession, album: Album, page: Page, settings: Settings) -> None:
    if page.status in {PageStatus.queued, PageStatus.processing}:
        raise HTTPException(409, "This page is being scanned. Try again when it finishes.")
    root = settings.storage_path.resolve()
    uploads = root / "uploads" / str(album.id)
    original = Path(page.storage_path)
    run_ids = list(await session.scalars(select(ProcessingRun.id).where(ProcessingRun.page_id == page.id)))
    targets = [root / "processed" / str(album.id) / "runs" / str(run_id) for run_id in run_ids]
    targets.append(root / "failed" / "pages" / str(page.id))
    await session.delete(page)
    await session.flush()
    counts = dict((await session.execute(
        select(Page.status, func.count()).where(Page.album_id == album.id).group_by(Page.status)
    )).all())
    album.total_pages = sum(counts.values())
    album.processed_pages = counts.get(PageStatus.completed, 0) + counts.get(PageStatus.review_needed, 0)
    if any(state in counts for state in (PageStatus.processing, PageStatus.queued)):
        album.status = AlbumStatus.processing
    elif not counts or PageStatus.uploaded in counts:
        album.status = AlbumStatus.pending
    else:
        album.status = AlbumStatus.failed if PageStatus.failed in counts else AlbumStatus.completed
    await session.commit()
    if original.stem == str(page.id) and _inside(uploads, original):
        original.unlink(missing_ok=True)
    for target in targets:
        _remove_tree(root, target)


async def delete_album_with_assets(session: AsyncSession, album: Album, settings: Settings) -> dict:
    """Delete database rows and all album-scoped managed storage trees.

    Only paths deterministically derived from the configured storage root are
    removed; arbitrary database paths are never passed to recursive deletion.
    """
    root = settings.storage_path.resolve()
    pages = list(await session.scalars(select(Page).where(Page.album_id == album.id)))
    targets = [
        root / "uploads" / str(album.id),
        root / "processed" / str(album.id),
        *(root / "failed" / str(page.id) for page in pages),
    ]
    await session.delete(album)
    await session.commit()
    deleted: list[str] = []
    for target in targets:
        if target.exists() and _inside(root, target):
            _remove_tree(root, target)
            deleted.append(str(target))
    return {"album_id": str(album.id), "deleted_paths": deleted, "pages": len(pages)}
