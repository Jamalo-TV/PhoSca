"""A customer sees one result and at most one question per uploaded page."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal
from uuid import UUID

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Album, ExtractedPhoto, Page, PageStatus, PhotoStatus
from app.pipeline.confidence import is_sha256
from app.pipeline.crop_sampling import OWNED_BILINEAR
from app.pipeline.crop_validation import CROP_VALIDATION_UNAVAILABLE, crop_validation_profile, segmentation_inference_error, transformer_run_matches
from app.pipeline.geometry import normalized_polygon_overlap
from app.pipeline.model_registry import artifact_digest
from app.pipeline.print_edges import PRINT_EDGE_CONFIRMATION_REQUIRED
from app.pipeline.segmentation_filter import MATCHING_FORM_PRINT
from app.pipeline.source_footprint import jpeg_digest, matches_source_footprint
from app.pipeline.variants import photo_image_url, released_variant_from_photo, variant_path_from_photo
from app.services.downloads import EXPORT_IMAGE_FORMATS, ExportFormat

ExportScope = Literal["ready", "all", "review", "selected"]


# These flags describe an optional enhancement or tighter border. The released
# source crop can be kept even when PhoSca elects not to apply that variation.
OPTIONAL_REASONS = {
    "BORDER_TRIM_UNCERTAIN", "ENHANCEMENT_ARTIFACT_RISK", "FACE_RESTORATION_RISK", "TEXT_DISTORTION_RISK",
}
FOOTPRINT_REASONS = OPTIONAL_REASONS | {
    CROP_VALIDATION_UNAVAILABLE, "SEGMENTATION_CONFIDENCE_UNCALIBRATED", "segmentation_confidence_uncalibrated",
    "ORIENTATION_UNCERTAIN", "PRINT_ASPECT_UNCERTAIN", "PRINT_CORNERS_UNCERTAIN", "PRINT_BOUNDARY_UNSUPPORTED",
    "chromatic_mount_boundary_needs_review",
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


def _outline_iou(outline, quad) -> float:
    try:
        first, second = [
            np.array([(p["x"], p["y"]) for p in points], dtype=float) for points in (outline, quad)
        ]
        if len(first) < 3 or second.shape != (4, 2):
            return 0.0
        low = np.minimum(first.min(axis=0), second.min(axis=0))
        span = np.maximum(first.max(axis=0), second.max(axis=0)) - low
        if not np.all(span > 0):
            return 0.0
    except (KeyError, TypeError, ValueError):
        return 0.0
    # Small prints need the same overlap resolution as full-page prints.
    return normalized_polygon_overlap((first - low) / span, (second - low) / span).iou


@lru_cache(maxsize=512)
def _jpeg_content(path: Path, modified_ns: int, size: int, expected_size: tuple[int, int]) -> str:
    """Distinguish aligned ink on uniform stock from a crop with distributed image tones."""
    with Image.open(path) as image:
        if image.size != expected_size:
            return "unavailable"
        image.draft("L", (480, 480))
        image.thumbnail((480, 480))
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    if min(height, width) < 32:
        return "unknown"
    y, x = max(1, height // 25), max(1, width // 25)
    core = gray[y:-y, x:-x]
    paper = float(np.median(core))
    if paper >= 125 and np.mean(np.abs(core.astype(float) - paper) <= 10) >= .8:
        ink = np.uint8(core < paper - 35)
        if .003 <= ink.mean() <= .18:
            _, _, components, _ = cv2.connectedComponentsWithStats(ink)
            for boxes, across, down in ((components[1:], width, height),
                                        (components[1:, [1, 0, 3, 2, 4]], height, width)):
                glyphs = [part for part in boxes if part[4] >= 3 and 2 <= part[3] <= .25 * down
                          and part[2] <= .52 * across and part[2] <= 12 * part[3]]
                if not 3 <= len(glyphs) <= 500 or sum(part[4] for part in glyphs) < .90 * ink.sum():
                    continue
                for part in glyphs:
                    baseline = part[1] + part[3]
                    line = [g for g in glyphs if abs(g[1] + g[3] - baseline) <= .55 * max(g[3], part[3])]
                    if len(line) >= 3 and max(g[0] + g[2] for g in line) - min(g[0] for g in line) >= .22 * across:
                        return "caption"
    histogram = np.bincount((core // 16).ravel(), minlength=16)
    if (histogram >= .015 * core.size).sum() >= 6:
        tiles = [tile for row in np.array_split(core, 3) for tile in np.array_split(row, 3, axis=1)]
        if sum(np.ptp(np.percentile(tile, [10, 90])) >= 30 for tile in tiles) >= 4:
            return "photographic"
    return "unknown"


def _source_content(path: str, shape: dict) -> str:
    try:
        source = Path(path)
        stat = source.stat()
        return _jpeg_content(source, stat.st_mtime_ns, stat.st_size, (shape.get("width"), shape.get("height")))
    except (OSError, ValueError, Image.DecompressionBombError):
        return "unavailable"


def _supported_source_crop(
    photo: ExtractedPhoto, settings: Settings, layout_route: dict | None = None,
    *, page_hash: str | None = None, neighbor_quads: list | None = None, transformer_verified: bool = False,
) -> bool:
    """Assess the untrimmed customer JPEG using the detected mask and the measured print edges."""
    metadata = photo.enhancement_applied or {}
    correction = metadata.get("correction") or {}
    full = (correction.get("crop_modes") or {}).get("full_print") or {}
    mask = photo.segmentation_mask or {}
    variant = released_variant_from_photo(photo)
    if (not photo.geometry_valid or photo.status == PhotoStatus.failed or mask.get("layout_disagreement")
            or photo.segmentation_confidence is None or photo.segmentation_confidence < settings.yolo_confidence_threshold
            or mask.get("source") not in {"yolo_seg_mask", "rf_detr_mask", "chromatic_mount_boundary"}
            or (mask.get("source") == "rf_detr_mask" and not transformer_verified)
            or variant not in {"original", "source_corrected"}
            or variant_path_from_photo(photo, variant) != correction.get("untrimmed_path")
            or correction.get("status") != "completed" or correction.get("rounded_stock_detected") or correction.get("reference_target_print")
            or (correction.get("protected_regions") or {}).get("passed") is not True):
        return False
    allowed = OPTIONAL_REASONS | {
        CROP_VALIDATION_UNAVAILABLE, "SEGMENTATION_CONFIDENCE_UNCALIBRATED", "segmentation_confidence_uncalibrated",
    }
    if (correction.get("orientation") or {}).get("decision") == "advisory_preserve":
        allowed.add("ORIENTATION_UNCERTAIN")
    # A customer source crop can retain the apparent proportions of a nearly flat scan.
    # Precise-mode downloads still require the independently validated physical aspect.
    aspect = correction.get("aspect_ratio_estimation") or {}
    plane = aspect.get("page_plane") or {}
    if aspect.get("method") == "projected_side_lengths" and (
        (correction.get("quad_validation") or {}).get("local_scale_variation", float("inf")) <= 1.05
        or aspect.get("projected_ratio_error_bound", float("inf")) <= .04
    ):
        allowed.add("PRINT_ASPECT_UNCERTAIN")
    if (plane.get("supporting_prints", 0) >= 6 and plane.get("independent_aspect_difference", 1) <= .01
            and plane.get("source_corner_residual_px", 1) <= .85):
        if aspect.get("method") == "affine_page_preview" and plane.get("affine_aspect_bound", 1) <= .04:
            allowed.add("PRINT_ASPECT_UNCERTAIN")
        elif aspect.get("method") in {"estimated_page_plane", "measured_page_plane"}:
            allowed.add("PRINT_ASPECT_REFERENCE_REVIEW")
    fitted = full.get("warp_quad")
    proposal = mask.get("proposal_polygon") or mask.get("polygon")
    proposal_iou = _outline_iou(proposal, fitted)
    boundary = correction.get("boundary_refinement") or {}
    if boundary.get("faint_outer_paper"):
        return False
    sides = [boundary.get(name) or {} for name in ("top", "right", "bottom", "left")]
    # Every detector can agree on the motif when a pale physical border blends into the page.
    if all(edge.get("exterior_stock_band") and "observed_rim_lab" not in edge
           and not edge.get("matched_print_rim") for edge in sides):
        return False
    motif = (correction.get("crop_modes") or {}).get("image_only") or {}
    trim = correction.get("border_trim") or {}
    if (trim.get("method") == "fitted_print_edges_v3" and motif.get("geometry_status") != "ready"
            and motif.get("status") != "ready" and "IMAGE_BOUNDARY_UNCERTAIN" in (motif.get("reason_codes") or [])):
        # Two opposite paper rims can survive a warp that clips the perpendicular rims at the image.
        edges = trim.get("edges") or {}
        confirmed = {side for side, edge in edges.items() if edge.get("is_physical_border")}
        missing = {side for side, edge in edges.items() if "NO_SUPPORTED_PHYSICAL_BORDER" in (edge.get("reason_codes") or [])}
        if ((confirmed == {"left", "right"} and missing == {"top", "bottom"})
                or (confirmed == {"top", "bottom"} and missing == {"left", "right"})):
            return False
    reasons = (set(metadata.get("review_reasons") or []) | set(metadata.get("segmentation_review_reasons") or [])
               | set(full.get("reason_codes") or []))
    footprint = correction.get("source_footprint") or {}
    # Older scans can already bind the same JPEG and transform through their measured paper footprint.
    receipt = correction.get("transformer_crop_receipt") or footprint
    chromatic = mask.get("source") == "chromatic_mount_boundary"
    variation = (correction.get("quad_validation") or {}).get("local_scale_variation")
    ratio_bound = aspect.get("projected_ratio_error_bound")
    near_flat = ((isinstance(variation, (int, float)) and 1 <= variation <= 1.05)
                 or (isinstance(ratio_bound, (int, float)) and 0 <= ratio_bound <= .04))
    lines = correction.get("paper_line_refinement") or {}
    if (isinstance(lines, dict) and lines.get("exposed_photograph") is True and lines.get("stable_sides") == 4
            and transformer_verified and not mask.get("transformer_ownership_conflict") and near_flat
            and neighbor_quads is not None and photo.segmentation_confidence >= .80
            and (correction.get("orientation") or {}).get("decision") == "advisory_preserve"
            and reasons <= FOOTPRINT_REASONS | {PRINT_EDGE_CONFIRMATION_REQUIRED, "PRINT_BOUNDARY_AMBIGUOUS"}
            and proposal_iou >= .90 and _outline_iou(mask.get("transformer_proposal_polygon"), fitted) >= .90
            and is_sha256(lines.get("model_sha256"))
            and lines["model_sha256"] == crop_validation_profile(settings).get("paper_line_model_sha256")
            and matches_source_footprint(correction.get("paper_line_receipt"), full, page_hash,
                                         correction["untrimmed_path"], neighbor_quads, max_neighbor_overlap=.03)):
        return True
    if (isinstance(footprint, dict) and footprint and near_flat and neighbor_quads is not None and photo.segmentation_confidence >= .70
            and (correction.get("orientation") or {}).get("decision") == "advisory_preserve"
            and full.get("reason_codes") and _outline_iou(mask.get("polygon"), fitted) >= (.97 if chromatic else .95)
            and (not chromatic or (mask.get("detector_source") == "chromatic_mount" and footprint.get("chromatic_backing")))
            and not reasons - FOOTPRINT_REASONS
            and matches_source_footprint(footprint, full, page_hash, correction["untrimmed_path"], neighbor_quads)
            and _source_content(correction["untrimmed_path"], full.get("shape") or {}) == "photographic"):
        return True
    if chromatic:
        score = mask.get("transformer_proposal_confidence")
        mount_reasons = allowed | {"chromatic_mount_boundary_needs_review", "PRINT_CORNERS_UNCERTAIN",
                                   "PRINT_BOUNDARY_UNSUPPORTED", "PRINT_BOUNDARY_AMBIGUOUS", "PRINT_EDGE_CONFIRMATION_REQUIRED"}
        return bool(
            transformer_verified and near_flat and mask.get("detector_source") == "chromatic_mount"
            and not mask.get("transformer_ownership_conflict") and neighbor_quads is not None
            and type(score) in (int, float) and .90 <= score <= 1
            and not reasons - mount_reasons and _outline_iou(mask.get("proposal_polygon"), fitted) >= .97
            and _outline_iou(mask.get("transformer_proposal_polygon"), fitted) >= .95
            and all(edge.get("ambiguous") is False and (edge.get("support") or 0) >= .80
                    and (edge.get("corner_support") or 0) >= .50 for edge in sides)
            and sum((edge.get("corner_support") or 0) >= .70 for edge in sides) >= 3
            and matches_source_footprint(receipt, full, page_hash,
                                         correction["untrimmed_path"], neighbor_quads, max_neighbor_overlap=.03)
            and _source_content(correction["untrimmed_path"], full.get("shape") or {}) == "photographic"
        )
    # A source JPEG can keep the observed proportions when all four physical paper edges are measured.
    if (transformer_verified and neighbor_quads is not None and not mask.get("transformer_ownership_conflict")
            and photo.segmentation_confidence >= .80 and type(variation) in (int, float) and 1 <= variation <= 1.10
            and correction.get("refined_visibility_source") == "physical_print_boundary"
            and (correction.get("orientation") or {}).get("decision") == "advisory_preserve"
            and "PRINT_ASPECT_UNCERTAIN" in (full.get("reason_codes") or [])
            and reasons <= {"PRINT_ASPECT_UNCERTAIN", "ORIENTATION_UNCERTAIN", CROP_VALIDATION_UNAVAILABLE,
                            "SEGMENTATION_CONFIDENCE_UNCALIBRATED", "segmentation_confidence_uncalibrated"}
            and proposal_iou >= .97 and _outline_iou(mask.get("transformer_proposal_polygon"), fitted) >= .95
            and all(edge.get("ambiguous") is False and (edge.get("support") or 0) >= .80
                    and (edge.get("corner_support") or 0) >= .65 for edge in sides)
            and matches_source_footprint(receipt, full, page_hash,
                                         correction["untrimmed_path"], neighbor_quads)
            and _source_content(correction["untrimmed_path"], full.get("shape") or {}) == "photographic"):
        return True
    independent = (
        proposal_iou >= .90 and _outline_iou(mask.get("corroborated_print_polygon"), fitted) >= .97
        and sum((edge.get("support") or 0) >= .80 for edge in sides) >= 3
        and all((edge.get("support") or 0) >= .50 for edge in sides)
    )
    mirrored = (
        proposal_iou >= .95 and _outline_iou(mask.get("mirrored_print_polygon"), fitted) >= .97
        and all((edge.get("support") or 0) >= .80 for edge in sides)
        and sum((edge.get("corner_support") or 0) >= .65 for edge in sides) >= 3
    )
    consensus_models = mask.get("layout_consensus_models") or {}
    consensus = bool(
        layout_route and is_sha256(layout_route.get("base_sha256")) and is_sha256(layout_route.get("model_sha256"))
        and layout_route["base_sha256"] != layout_route["model_sha256"] and consensus_models == {
            "base_sha256": layout_route["base_sha256"], "layout_sha256": layout_route["model_sha256"],
        }
        and proposal_iou >= .97 and _outline_iou(mask.get("layout_consensus_polygon"), fitted) >= .97
        and sum((edge.get("support") or 0) >= .80 for edge in sides) >= 3
        and all((edge.get("support") or 0) >= .60 for edge in sides)
    )
    if consensus:
        consensus = _source_content(correction["untrimmed_path"], full.get("shape") or {}) == "photographic"
    if (transformer_verified and near_flat and neighbor_quads is not None
            and _outline_iou(mask.get("transformer_proposal_polygon"), fitted) >= .97
            and _outline_iou(mask.get("transformer_peer_polygon"), fitted) >= .97
            and all((edge.get("support") or 0) >= .60 for edge in sides)
            and matches_source_footprint(receipt, full, page_hash,
                                         correction["untrimmed_path"], neighbor_quads)
            and _source_content(correction["untrimmed_path"], full.get("shape") or {}) == "photographic"):
        consensus = True
    if independent or consensus:
        allowed.update({"PRINT_CORNERS_UNCERTAIN", "PRINT_BOUNDARY_UNSUPPORTED", "PRINT_BOUNDARY_AMBIGUOUS",
                        "PRINT_EDGE_CONFIRMATION_REQUIRED"})
    elif mirrored:
        allowed.add("PRINT_CORNERS_UNCERTAIN")
    if reasons - allowed or not reasons or not full.get("reason_codes"):
        return False
    measured_border = ((motif.get("geometry_status") == "ready" or motif.get("status") == "ready")
                       and trim.get("method") == "fitted_print_edges_v3" and trim.get("applied") is True
                       and _outline_iou(proposal, motif.get("warp_quad")) >= .95)
    measured = ((proposal_iou >= .95 or measured_border) and correction.get("refined_visibility_source") == "physical_print_boundary"
            and full.get("sampling") == OWNED_BILINEAR
            and (full.get("geometry_status") == "ready"
                 or full.get("reason_codes") in (["PRINT_ASPECT_UNCERTAIN"], ["PRINT_ASPECT_REFERENCE_REVIEW"]))
            and all(edge.get("ambiguous") is False and (edge.get("support") or 0) >= .80
                    and (edge.get("corner_support") or 0) >= .65 for edge in sides))
    return ((consensus or independent or mirrored or measured)
            and _source_content(correction["untrimmed_path"], full.get("shape") or {}) not in {"caption", "unavailable"})


def _bind_review_files(page: Page, photos: list[ExtractedPhoto], items: list[dict]) -> str | None:
    """Version the displayed image URLs and identify the exact crops submitted for approval."""
    crops = []
    for photo, item in zip(photos, items, strict=True):
        files = customer_files(photo)
        if not files.primary:
            continue
        try:
            digest = jpeg_digest(files.primary)
        except OSError:
            item["image"] = None
            item["needs_check"] = True
            continue
        item["image"] = photo_image_url(photo, files.variant, content_sha256=digest)
        crops.append([str(photo.id), item["box"], item["corners"], files.variant, digest])
    if len(crops) != len(items):
        return None
    return sha256(json.dumps([page.file_hash_sha256, crops], sort_keys=True).encode()).hexdigest()


def checked_photo_signatures(page: Page, items: list[dict]) -> dict[str, str]:
    # The bound image URL identifies the photo, the displayed variant and the exact JPEG bytes.
    return {
        str(item["id"]): sha256(json.dumps(
            [page.file_hash_sha256, item["image"], item["box"], item["corners"]], sort_keys=True,
        ).encode()).hexdigest()
        for item in items if item["image"]
    }


async def preserve_previous_crop_checks(session: AsyncSession, page: Page) -> None:
    """Recover individual approvals from a pre-upgrade page receipt before the first edit."""
    metadata = page.processing_metadata or {}
    if "customer_checked_photos" in metadata or not is_sha256(metadata.get("customer_checked_crops")):
        return
    photos = (await session.scalars(select(ExtractedPhoto).where(
        ExtractedPhoto.page_id == page.id, ExtractedPhoto.active_detection(),
    ).order_by(ExtractedPhoto.created_at, ExtractedPhoto.id))).all()
    items = [describe_photo(photo) for photo in photos]
    if _bind_review_files(page, photos, items) == metadata["customer_checked_crops"]:
        page.processing_metadata = {**metadata, "customer_checked_photos": checked_photo_signatures(page, items)}


def page_review(page: Page, photos: list[ExtractedPhoto], settings: Settings, *, german: bool = False) -> tuple[dict, str | None]:
    items = [describe_photo(photo) for photo in photos]
    # Bind the decision to the visible results; a later edit or rescan can ask again.
    snapshot = [page.file_hash_sha256, page.status.value, page.blur_score, page.error_message,
                [(photo.updated_at, item) for photo, item in zip(photos, items)]]
    revision = sha256(json.dumps(snapshot, default=str, sort_keys=True).encode()).hexdigest()
    metadata = page.processing_metadata or {}
    checked = metadata.get("customer_checked") == revision
    state = page.status.value
    reason = None
    quality_note = None
    digest = None
    if page.status in {PageStatus.completed, PageStatus.review_needed}:
        accepted_sources = set()
        segmentation = ((metadata.get("steps") or {}).get("segmentation") or {})
        if (is_sha256((segmentation.get("model_artifact") or {}).get("sha256"))
                and not segmentation_inference_error(segmentation)
                and not segmentation.get("dense_tile_inference")
                and not (segmentation.get("source_contour_refinement") or {}).get("ownership_conflicts")
                and not (segmentation.get("visible_mask_refinement") or {}).get("ownership_unresolved")):
            route = segmentation.get("layout_inference") or {}
            active_hash = route.get("model_sha256") if route.get("selected") else route.get("base_sha256")
            if active_hash != segmentation["model_artifact"]["sha256"]:
                route = {}
            transformer_verified = False
            if segmentation.get("transformer_inference"):
                try:
                    transformer_verified = transformer_run_matches(
                        crop_validation_profile(settings), segmentation, artifact_digest(settings.yolo_model_path),
                    )
                except OSError:
                    pass
            quads = []
            for photo in photos:
                correction = (photo.enhancement_applied or {}).get("correction") or {}
                full = (correction.get("crop_modes") or {}).get("full_print") or {}
                quads.append(full.get("warp_quad"))
            for index, (photo, item) in enumerate(zip(photos, items)):
                if item["needs_check"] and item["image"] and _supported_source_crop(
                    photo, settings, route, page_hash=page.file_hash_sha256, neighbor_quads=quads[:index] + quads[index + 1:],
                    transformer_verified=transformer_verified,
                ):
                    item["needs_check"] = False
                    accepted_sources.add(photo.id)
            # Honor a matching pre-upgrade confirmation. Fresh confirmations use the actual displayed flags.
            if accepted_sources and not checked:
                revision = sha256(json.dumps(snapshot, default=str, sort_keys=True).encode()).hexdigest()
                checked = metadata.get("customer_checked") == revision
        digest = _bind_review_files(page, photos, items)
        # The revision confirmed by the client must name the JPEGs visible when the review opened.
        revision = sha256(json.dumps([revision, digest]).encode()).hexdigest()
        checked = digest is not None and (checked or metadata.get("customer_checked") == revision)
        approved_crops = metadata.get("customer_checked_crops")
        if approved_crops is not None:
            checked = is_sha256(approved_crops) and digest == approved_crops
        prior = metadata.get("customer_checked_photos")
        if not checked and isinstance(prior, dict) and prior:
            signatures = checked_photo_signatures(page, items)
            for photo, item in zip(photos, items, strict=True):
                key = str(photo.id)
                if key in prior and item["image"] and photo.status != PhotoStatus.failed:
                    item["needs_check"] = signatures[key] != prior[key]
                    if not item["needs_check"]:
                        accepted_sources.add(photo.id)
        if not items:
            reason = ("PhoSca hat keine Fotos gefunden. Markiere fehlende Fotos oder bestätige die Seite ohne Fotos."
                      if german else "We couldn’t find any photos. You can mark a photo on this page or keep the page as it is.")
        elif any(not item["image"] for item in items):
            reason = ("Ein Rahmen muss korrigiert werden, damit PhoSca das Foto zuschneiden kann."
                      if german else "An outline needs adjusting before its photo can be saved.")
        elif any(item["needs_check"] and MATCHING_FORM_PRINT in ((photo.enhancement_applied or {}).get("segmentation_review_reasons") or [])
                 for photo, item in zip(photos, items)):
            reason = ("Ein markierter Rahmen enthält denselben Aufdruck wie ein leeres Formular. Prüfe, ob darin ein separates Foto liegt."
                      if german else "An outlined item shares printing with a blank form on this page. Check whether it holds a separate photograph.")
        elif approved_crops is not None and not checked:
            reason = ("Die Fotos auf dieser Seite haben sich seit der Freigabe geändert. Prüfe die aktuelle Auswahl."
                      if german else "The photos on this page have changed since approval. Check the current selection.")
        elif any(item["needs_check"] and ((photo.enhancement_applied or {}).get("correction") or {})
                 .get("protected_regions", {}).get("review_untrimmed") for photo, item in zip(photos, items)):
            reason = ("Prüfe den Zuschnitt auf angeschnittene Gesichter."
                      if german else "Check the crop for faces cut off at the edges.")
        elif any(item["needs_check"] for item in items):
            reason = ("Prüfe, ob die markierten Rahmen genau an den Fotokanten liegen."
                      if german else "Take a look at the outlines. Do they follow the edges of your photos?")
        elif page.error_message:
            reason = ("Prüfe, ob PhoSca alle Fotos auf dieser Seite erkannt hat."
                      if german else "Check that we found each photo on this page.")
        elif page.blur_score is not None and page.blur_score < settings.blur_threshold and any(
            ((photo.enhancement_applied or {}).get("correction") or {}).get("source_blur_score", 0) < settings.blur_threshold
            for photo in photos
        ):
            softness = ("Der Scan wirkt unscharf. Prüfe, ob die Fotos deutlich genug sind."
                        if german else "This page looks a little soft. Check that the photos look right to you.")
            if all(photo.id in accepted_sources or customer_files(photo).verified_edges for photo in photos):
                quality_note = softness
            else:
                reason = softness
        state = "check" if reason and not checked else "ready"
        if checked:
            for item in items:
                item["needs_check"] = False
    return {
        "id": page.id, "name": page.original_filename, "state": state,
        "reason": reason if state == "check" else None, "quality_note": quality_note, "revision": revision, "photos": items,
        "edits_to_confirm": bool(metadata.get("customer_edited")) and not checked,
    }, digest


def describe_page(page: Page, photos: list[ExtractedPhoto], settings: Settings, *, german: bool = False) -> dict:
    return page_review(page, photos, settings, german=german)[0]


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


async def production_files(
    session: AsyncSession, album: Album, settings: Settings, export_format: ExportFormat | None = None,
    *, scope: ExportScope | None = None, photo_ids: set[UUID] | None = None,
) -> list[tuple[str, Path]]:
    if scope == "selected" and not photo_ids:
        raise HTTPException(422, "Wähle mindestens ein Foto für den Export aus.")
    if scope != "selected" and photo_ids is not None:
        raise HTTPException(422, "Wähle den Einzelexport für markierte Fotos.")
    pages, photos = await album_contents(session, album.id, include_rejected=True)
    files = []
    for page_number, page in enumerate(pages, 1):
        if scope is not None and page.status not in {PageStatus.completed, PageStatus.review_needed, PageStatus.failed}:
            continue
        page_photos = photos[page.id]
        if photo_ids is not None and not any(photo.id in photo_ids for photo in page_photos):
            continue
        result, detections = describe_production_page(page, page_photos, settings)
        ready = result["state"] == "ready"
        if scope is None and not ready:
            raise HTTPException(409, f"Seite {page_number} muss vor dem Export geklärt werden.")
        if (scope == "ready" and not ready) or (scope == "review" and ready):
            continue
        for (photo_number, photo), item in zip(detections, result["photos"], strict=True):
            if photo_ids is not None and photo.id not in photo_ids:
                continue
            if scope is not None and not item["image"]:
                continue
            path = customer_files(photo).primary
            if path is None:
                if scope is not None:
                    continue
                raise HTTPException(409, f"Seite {page_number} enthält eine fehlende Fotodatei.")
            suffix = path.suffix
            if export_format == "original":
                extension = Path(page.original_filename).suffix
                suffix = extension if extension.lower() in EXPORT_IMAGE_FORMATS else ".jpg"
            elif export_format:
                suffix = f".{export_format}"
            files.append((f"{album.order_number}_p{page_number:03d}_{photo_number:02d}{suffix}", path))
    if photo_ids is not None and len(files) != len(photo_ids):
        raise HTTPException(409, "Die Fotoauswahl hat sich geändert. Prüfe die markierten Fotos und versuche es erneut.")
    if not files:
        raise HTTPException(404, "Keine Fotos für diese Auswahl vorhanden." if scope else "Keine Fotos zum Exportieren vorhanden.")
    return files
