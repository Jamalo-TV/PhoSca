"""A customer sees one result and at most one question per uploaded page."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Album, ExtractedPhoto, Page, PageStatus, PhotoStatus
from app.pipeline.variants import photo_image_url, released_variant_from_photo, variant_path_from_photo


# These flags describe an optional enhancement or tighter border. The released
# source crop can be kept even when PhoSca elects not to apply that variation.
OPTIONAL_REASONS = {
    "BORDER_TRIM_UNCERTAIN", "ENHANCEMENT_ARTIFACT_RISK", "FACE_RESTORATION_RISK", "TEXT_DISTORTION_RISK",
}


@dataclass(frozen=True)
class PhotoFiles:
    primary: Path | None
    variant: str | None
    optional_trim: Path | None
    verified_edges: bool


def existing_variant(photo: ExtractedPhoto, name: str) -> Path | None:
    path = variant_path_from_photo(photo, name)
    return Path(path) if path and Path(path).is_file() else None


def customer_files(photo: ExtractedPhoto) -> PhotoFiles:
    modes = ((photo.enhancement_applied or {}).get("correction") or {}).get("crop_modes") or {}
    full = existing_variant(photo, "full_print") if modes else None
    trim = existing_variant(photo, "image_only") if modes else None
    if trim and not full:
        # A verified inner image can stand on its own even when the paper edge is uncertain.
        return PhotoFiles(trim, "image_only", None, True)
    primary = existing_variant(photo, released_variant_from_photo(photo))
    return PhotoFiles(primary, None, trim if trim not in {primary, full} else None, bool(full))


def describe_photo(photo: ExtractedPhoto) -> dict:
    metadata = photo.enhancement_applied or {}
    correction = metadata.get("correction") or {}
    modes = correction.get("crop_modes") or {}
    full = modes.get("full_print") or {}
    files = customer_files(photo)
    reasons = set(metadata.get("review_reasons") or [])
    if files.variant == "image_only":
        reasons.difference_update(full.get("reason_codes") or [])
    needs_check = (
        not files.primary or not photo.geometry_valid or photo.status == PhotoStatus.failed
        or (bool(full) and not files.verified_edges)
        or (photo.status == PhotoStatus.review_needed and (bool(reasons - OPTIONAL_REASONS)
            or (not reasons and not photo.is_duplicate_of and not files.verified_edges)))
    )
    mask = photo.segmentation_mask or {}
    return {
        "id": photo.id, "image": photo_image_url(photo, files.variant) if files.primary else None,
        "trimmed_image": photo_image_url(photo, "image_only") if files.optional_trim else None,
        "needs_check": needs_check, "box": photo.bounding_box,
        "corners": mask.get("warp_quad") or full.get("warp_quad") or correction.get("warp_quad")
                   or (mask.get("polygon") if len(mask.get("polygon") or []) == 4 else None),
    }


def describe_page(page: Page, photos: list[ExtractedPhoto], settings: Settings, *, german: bool = False) -> dict:
    items = [describe_photo(photo) for photo in photos]
    # Bind the decision to the visible results; a later edit or rescan can ask again.
    snapshot = [page.file_hash_sha256, page.status.value, page.blur_score, page.error_message,
                [(photo.updated_at, item) for photo, item in zip(photos, items)]]
    revision = sha256(json.dumps(snapshot, default=str, sort_keys=True).encode()).hexdigest()
    metadata = page.processing_metadata or {}
    checked = metadata.get("customer_checked") == revision
    state = page.status.value
    reason = None
    if page.status in {PageStatus.completed, PageStatus.review_needed}:
        if not items:
            reason = ("PhoSca hat keine Fotos gefunden. Markiere fehlende Fotos oder bestätige die Seite ohne Fotos."
                      if german else "We couldn’t find any photos. You can mark a photo on this page or keep the page as it is.")
        elif any(not item["image"] for item in items):
            reason = ("Ein Rahmen muss korrigiert werden, damit PhoSca das Foto zuschneiden kann."
                      if german else "An outline needs adjusting before its photo can be saved.")
        elif any(item["needs_check"] for item in items):
            reason = ("Prüfe, ob die markierten Rahmen genau an den Fotokanten liegen."
                      if german else "Take a look at the outlines. Do they follow the edges of your photos?")
        elif page.blur_score is not None and page.blur_score < settings.blur_threshold:
            reason = ("Der Scan wirkt unscharf. Prüfe, ob die Fotos deutlich genug sind."
                      if german else "This page looks a little soft. Check that the photos look right to you.")
        elif page.error_message:
            reason = ("Prüfe, ob PhoSca alle Fotos auf dieser Seite erkannt hat."
                      if german else "Check that we found each photo on this page.")
        state = "check" if reason and not checked else "ready"
    return {
        "id": page.id, "name": page.original_filename, "state": state,
        "reason": reason if state == "check" else None, "revision": revision, "photos": items,
        "edits_to_confirm": bool(metadata.get("customer_edited")) and not checked,
    }


def describe_production_page(page: Page, photos: list[ExtractedPhoto], settings: Settings):
    # Rejected outlines keep their number so removing one cannot rename another crop.
    active = [(number, photo) for number, photo in enumerate(photos, 1)
              if (photo.enhancement_applied or {}).get("review_rejected_detection") is None]
    result = describe_page(page, [photo for _, photo in active], settings, german=True)
    if result["state"] == "ready" and result["edits_to_confirm"]:
        result["state"] = "check"
    for item, (number, _) in zip(result["photos"], active):
        item["number"] = number
    return result, active


async def album_contents(session: AsyncSession, album_id: UUID, *, include_rejected: bool = False):
    pages = (await session.scalars(select(Page).where(Page.album_id == album_id)
                                  .order_by(Page.created_at, Page.id))).all()
    photo_query = select(ExtractedPhoto).where(ExtractedPhoto.album_id == album_id)
    if not include_rejected:
        photo_query = photo_query.where(ExtractedPhoto.active_detection())
    photos = (await session.scalars(photo_query.order_by(ExtractedPhoto.created_at, ExtractedPhoto.id))).all()
    by_page = defaultdict(list)
    for photo in photos:
        by_page[photo.page_id].append(photo)
    return pages, by_page


async def production_files(session: AsyncSession, album: Album, settings: Settings) -> list[tuple[str, Path]]:
    pages, photos = await album_contents(session, album.id, include_rejected=True)
    files = []
    for page_number, page in enumerate(pages, 1):
        result, detections = describe_production_page(page, photos[page.id], settings)
        if result["state"] != "ready":
            raise HTTPException(409, f"Seite {page_number} muss vor dem Export geklärt werden.")
        for photo_number, photo in detections:
            path = customer_files(photo).primary
            if path is None:
                raise HTTPException(409, f"Seite {page_number} enthält eine fehlende Fotodatei.")
            files.append((f"{album.order_number}_p{page_number:03d}_{photo_number:02d}{path.suffix}", path))
    if not files:
        raise HTTPException(404, "Keine Fotos zum Exportieren vorhanden.")
    return files
