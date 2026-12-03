"""Build a private, per-run training set from confirmed customer edits."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import UUID

from sqlalchemy import select

from export_reviewed_yolo_labels import polygon_from_mask_or_box, yolo_line
from prepare_yolo_dataset import write_data_yaml
from validate_yolo_dataset import image_files, resolve_dataset_root

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "backend" if (repo / "backend" / "app").is_dir() else repo))

from app.config import get_settings
from app.core.auth import PROFILE_PREFIX
from app.database import dispose_engine, get_session_factory
from app.models import Album, ExtractedPhoto, Page, PageStatus, Tenant
from app.pipeline.image_ops import load_image, save_jpeg, sha256_file
from app.services.library import describe_page


def confirmed_outline(photo: dict) -> str:
    # Train on the same four corners (or displayed rectangle) the owner saw.
    corners = photo["corners"]
    use_corners = (isinstance(corners, list) and len(corners) == 4 and all(
        isinstance(p, dict) and isinstance(p.get(axis), (float, int)) and 0 <= p[axis] <= 1
        for p in corners for axis in ("x", "y")
    ))
    points = polygon_from_mask_or_box({"polygon": corners} if use_corners else None,
                                      photo["box"], include_box_fallback=True)
    if points is None:
        raise ValueError("Missing outline")
    return yolo_line(points, class_id=0)


def outline_digest(labels) -> str:
    return sha256("\n".join(sorted(labels)).encode()).hexdigest()


@dataclass(frozen=True)
class ConfirmedPage:
    id: UUID
    digest: str
    album: str
    revision: str
    consent: str
    label_hash: str
    source: Path

    @property
    def stem(self) -> str:
        return f"correction-{self.id.hex}"


def eligible_pages():
    # A gallery deletion can hide a real print. That original would supply
    # incomplete labels even if the customer later corrects another outline.
    has_library_deletion = select(ExtractedPhoto.id).where(
        ExtractedPhoto.page_id == Page.id, ~ExtractedPhoto.active_detection(),
        ExtractedPhoto.enhancement_applied["rejection_is_outline_correction"].as_boolean().is_not(True),
    ).exists()
    return select(Page).join(Album).join(Tenant).where(
        Tenant.is_active.is_(True), Tenant.name.startswith(PROFILE_PREFIX), Tenant.training_opt_in.is_(True),
        Page.training_edit_consent == Tenant.training_consent_id,
        Page.processing_metadata["customer_checked"].as_string().is_not(None),
        Page.status.in_((PageStatus.completed, PageStatus.review_needed)),
        ~has_library_deletion,
    )


async def confirmed_view(session, page, settings):
    photos = (await session.scalars(select(ExtractedPhoto).where(
        ExtractedPhoto.page_id == page.id, ExtractedPhoto.active_detection(),
    ).order_by(ExtractedPhoto.created_at, ExtractedPhoto.id))).all()
    view = describe_page(page, photos, settings)
    if (view["state"] == "ready" and page.processing_metadata.get("customer_checked") == view["revision"]
            and all(photo["image"] for photo in view["photos"])):
        return view
    return None


async def current_confirmations(*, verify_ids: set[UUID] | None = None) -> set[tuple]:
    """Poll inexpensive approval identities. Reverify the visible edits before publishing."""
    query = eligible_pages()
    try:
        async with get_session_factory()() as session:
            if verify_ids is None:
                rows = await session.execute(query.with_only_columns(
                    Page.id, Page.file_hash_sha256, Page.processing_metadata["customer_checked"].as_string(),
                    Page.training_edit_consent,
                ))
                return set(rows.tuples())
            rows = await session.stream_scalars(query.where(Page.id.in_(verify_ids)))
            confirmed = set()
            settings = get_settings()
            async for page in rows:
                view = await confirmed_view(session, page, settings)
                if view is not None:
                    confirmed.add((page.id, page.file_hash_sha256, view["revision"], page.training_edit_consent))
            return confirmed
    finally:
        await dispose_engine()


async def confirmation_counts(seen: dict) -> tuple[set, int, int]:
    """Count actual outline changes using metadata, without decoding the original images."""
    identities = await current_confirmations()
    first = {}
    for _, digest, revision, _ in sorted(identities):
        first.setdefault(digest, revision)
    # The exporter also takes the first eligible copy of an original, in page ID order.
    changed = {digest for digest, revision in first.items() if seen.get(digest, {}).get("revision") != revision}
    if not changed:
        return identities, 0, len(first)
    verified = set()
    pending = 0
    try:
        async with get_session_factory()() as session:
            rows = await session.stream_scalars(eligible_pages().where(Page.file_hash_sha256.in_(changed)).order_by(Page.id))
            settings = get_settings()
            async for page in rows:
                digest = page.file_hash_sha256
                if digest in verified or not Path(page.storage_path).is_file():
                    continue
                view = await confirmed_view(session, page, settings)
                if view is None:
                    continue
                try:
                    label = outline_digest(confirmed_outline(photo) for photo in view["photos"])
                except (ValueError, KeyError, TypeError):
                    continue
                verified.add(digest)
                pending += label != seen.get(digest, {}).get("label")
        return identities, pending, len(first) - len(changed) + len(verified)
    finally:
        await dispose_engine()


async def add_confirmed_pages(session, dataset: Path, known_hashes: set[str], samples: list[ConfirmedPage] | None = None) -> dict:
    settings = get_settings()
    pages = await session.stream_scalars(eligible_pages().order_by(Page.id).execution_options(yield_per=50))
    counts = {"pages": 0, "outlines": 0, "skipped": 0}
    images = dataset / "images" / "train"
    labels_dir = dataset / "labels" / "train"
    async for page in pages:
        view = await confirmed_view(session, page, settings)
        digest = page.file_hash_sha256
        stem = f"correction-{page.id.hex}"
        if view is None or digest in known_hashes or (labels_dir / f"{stem}.txt").exists():
            counts["skipped"] += 1
            continue
        try:
            labels = [confirmed_outline(item) for item in view["photos"]]
            source_path = Path(page.storage_path)
            source = source_path.read_bytes()
            if sha256(source).hexdigest() != digest:
                raise ValueError("Original page changed")
            pixels = load_image(BytesIO(source), extension=source_path.suffix)
        except (KeyError, TypeError, ValueError, OSError):
            # Dropping one invalid polygon would incorrectly label that print as background.
            counts["skipped"] += 1
            continue
        save_jpeg(images / f"{stem}.jpg", pixels, quality=95)
        (labels_dir / f"{stem}.txt").write_text("".join(line + "\n" for line in labels), encoding="utf-8")
        if samples is not None:
            label_hash = outline_digest(labels)
            samples.append(ConfirmedPage(page.id, digest, page.album_id.hex, view["revision"],
                                         page.training_edit_consent, label_hash, Path(page.storage_path)))
        known_hashes.add(digest)
        counts["pages"] += 1
        counts["outlines"] += len(labels)
    return counts


async def _collect(dataset: Path, known_hashes: set[str], samples: list[ConfirmedPage] | None) -> dict:
    try:
        async with get_session_factory()() as session:
            return await add_confirmed_pages(session, dataset, known_hashes, samples)
    finally:
        await dispose_engine()


@contextmanager
def customer_dataset(data_yaml: Path, golden_dir: Path, samples: list[ConfirmedPage] | None = None):
    base = resolve_dataset_root(data_yaml)
    # The container's temporary storage is also discarded if a job is killed.
    with TemporaryDirectory(prefix="phosca-training-batch-") as name:
        dataset = Path(name).resolve()
        known_hashes = {sha256_file(image) for image in image_files(golden_dir)}
        for split in ("train", "val"):
            images = dataset / "images" / split
            labels = dataset / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for image in image_files(base / "images" / split):
                digest = sha256_file(image)
                if samples is not None and digest in known_hashes:
                    raise ValueError("Duplicate reference image in the automatic training or evaluation data")
                known_hashes.add(digest)
                label = base / "labels" / split / f"{image.stem}.txt"
                shutil.copyfile(image, images / image.name)
                shutil.copyfile(label, labels / label.name)
        counts = asyncio.run(_collect(dataset, known_hashes, samples))
        yaml = dataset / "data.yaml"
        write_data_yaml(yaml, dataset)
        yield yaml, counts
