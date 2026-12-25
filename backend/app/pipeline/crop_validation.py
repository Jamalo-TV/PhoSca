"""Bind automatic precise crop downloads to the evaluated configuration."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2

from app.config import Settings
from app.pipeline.crop_sampling import OWNED_BILINEAR
from app.pipeline.confidence import is_sha256, load_confidence_calibration
from app.pipeline.decisions import ReviewReason
from app.pipeline.model_registry import layout_refiner_name, load_model_manifest, sha256
from app.pipeline.paper_lines import MODEL as PAPER_LINE_MODEL
from app.pipeline.protected_regions import HAAR_MAX_DIM
from app.pipeline.segmentation_filter import DETECTION_MAX_DIM, SOURCE_CONTOUR_REVISION

CROP_VALIDATION_SCHEMA = 34
CROP_VALIDATION_UNAVAILABLE = "CROP_VALIDATION_UNAVAILABLE"


@lru_cache(maxsize=8)
def _hash_file(path: Path, modified_ns: int, size: int) -> str:
    return sha256(path)


def _optional_hash(path: Path) -> str | None:
    try:
        stat = path.stat()
        return _hash_file(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def crop_validation_profile(settings: Settings) -> dict:
    visible_model = settings.visible_mask_model_path if settings.enable_precise_photo_crops else None
    layout = transformer = None
    if settings.require_registered_models and settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback:
        try:
            entry = load_model_manifest(settings.model_manifest_path).get(settings.yolo_model_path.name, {})
        except (OSError, ValueError):
            entry = {}
        if not isinstance(entry, dict):
            entry = {}
        name = layout_refiner_name(entry)
        if name and name != settings.yolo_model_path.name:
            layout = {"revision": 3, "model_sha256": _optional_hash(settings.model_manifest_path.parent / name)}
        name = layout_refiner_name(entry, "transformer_detector")
        if name and name != settings.yolo_model_path.name:
            path = settings.model_manifest_path.parent / name
            transformer = {"revision": 2, "model_sha256": _optional_hash(path),
                           "external_data_sha256": _optional_hash(path.with_suffix(".weights"))}
            color_name = layout_refiner_name(entry, "color_transformer_detector")
            if color_name and color_name != settings.yolo_model_path.name:
                color_path = settings.model_manifest_path.parent / color_name
                transformer.update(revision=4, color={
                    "model_sha256": _optional_hash(color_path),
                    "external_data_sha256": _optional_hash(color_path.with_suffix(".weights")),
                })
    return {
        "pipeline_version": settings.pipeline_version,
        "precise_photo_crops": settings.enable_precise_photo_crops,
        "paper_line_model_sha256": (
            _optional_hash(settings.model_manifest_path.with_name(PAPER_LINE_MODEL)) if settings.enable_precise_photo_crops else None
        ),
        "crop_sampling": OWNED_BILINEAR if settings.enable_precise_photo_crops else None,
        "page_plane_preview": 4 if settings.enable_precise_photo_crops else None,
        "print_boundary": 8 if settings.enable_precise_photo_crops else None,
        "registered_model_required": settings.require_registered_models,
        "model_registry_sha256": _optional_hash(settings.model_manifest_path) if settings.require_registered_models else None,
        "source_contour_refinement": SOURCE_CONTOUR_REVISION if settings.enable_precise_photo_crops and visible_model is None else None,
        "visible_mask_refinement": None if visible_model is None else {
            "model_sha256": _optional_hash(visible_model),
            "manifest_sha256": _optional_hash(settings.model_manifest_path),
            "sleeve_reflection_filter": 1,
            "ownership_polygon_check": 1,
        },
        "classical_fallback": settings.enable_classical_segmentation_fallback,
        "detection_working_max_dim": DETECTION_MAX_DIM,
        "classical_line_pairs": 2 if settings.enable_classical_segmentation_fallback else None,
        "model_set_risk": 3 if settings.enable_precise_photo_crops else None,
        "mirrored_inference": 1 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None,
        "layout_inference": layout,
        "transformer_inference": transformer,
        "layout_recovery": 2 if transformer else None,
        "local_paper_rejection": 2 if settings.enable_classical_segmentation_fallback else None,
        "blank_ruled_form_rejection": 2 if settings.enable_precise_photo_crops else None,
        "concentric_mount_resolution": (
            2 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "separated_contrast_prints": (
            3 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "empty_drawn_frame_rejection": (
            1 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "capture_surface_and_gap_detection": (
            3 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "album_window_detection": (
            1 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "dense_tile_inference": (
            4 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None
        ),
        "deskew_inference": 2 if settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback else None,
        "border_analysis": settings.enable_border_trim,
        "curved_motif_check": 6 if settings.enable_precise_photo_crops and settings.enable_border_trim else None,
        "protected_region_guard": settings.enable_protected_region_guard,
        "protected_face_max_dim": HAAR_MAX_DIM if settings.enable_protected_region_guard else None,
        "orientation_enabled": settings.enable_photo_orientation_correction,
        "orientation_advisory": 2 if settings.enable_photo_orientation_correction else None,
        "orientation_model_sha256": (
            _optional_hash(settings.photo_orientation_model_path) if settings.enable_photo_orientation_correction else None
        ),
        "require_confidence_calibration": settings.require_confidence_calibration,
        "calibration_sha256": _optional_hash(settings.segmentation_calibration_path),
        "proposal_threshold": settings.yolo_proposal_threshold,
        "acceptance_threshold": settings.yolo_confidence_threshold,
        "min_detection_aspect_ratio": settings.segmentation_min_aspect_ratio,
        "max_detection_aspect_ratio": settings.segmentation_max_aspect_ratio,
        "opencv_version": cv2.__version__,
    }


def segmentation_matches_crop_profile(settings: Settings, segmentation: dict) -> bool:
    expected = crop_validation_profile(settings)
    if (segmentation_inference_error(segmentation) or segmentation.get("validation_profile") != expected
            or (segmentation.get("transformer_inference") or {}).get("reference_target_print")):
        return False
    if (segmentation.get("layout_inference") or {}).get("selected"):
        if not _layout_run_matches(expected, segmentation, _optional_hash(settings.yolo_model_path)):
            return False
    return (_matches_refinement(expected, segmentation)
            and transformer_run_matches(expected, segmentation, _optional_hash(settings.yolo_model_path)))


def segmentation_inference_error(segmentation: dict) -> str | None:
    if "onnx_error" in segmentation:
        return f"full-page inference: {segmentation['onnx_error']}"
    for stage in ("dense_tile_inference", "deskew_inference", "gap_inference", "mirrored_inference", "layout_inference", "transformer_inference", "visible_mask_refinement", "source_contour_refinement"):
        result = segmentation.get(stage) or {}
        if "error" in result:
            return f"{stage}: {result['error']}"
        if stage == "transformer_inference" and "error" in (result.get("outline_inference") or {}):
            return f"transformer outline inference: {result['outline_inference']['error']}"
        if stage == "transformer_inference" and "error" in (result.get("rectified_view") or {}):
            return f"rectified page inference: {result['rectified_view']['error']}"
        if stage == "transformer_inference" and "error" in (result.get("page_view_inference") or {}):
            return f"transformer page-view inference: {result['page_view_inference']['error']}"
    return None


def _matches_refinement(profile: dict, segmentation: dict) -> bool:
    revision = profile["source_contour_refinement"]
    if revision is not None:
        used = segmentation.get("source_contour_refinement")
        return isinstance(used, dict) and used.get("revision") == revision and not used.get("error")
    refiner = profile["visible_mask_refinement"]
    if refiner is None:
        return True
    used = segmentation.get("visible_mask_refinement") or {}
    return bool(
        refiner["model_sha256"] and used.get("model_sha256") == refiner["model_sha256"]
        and not used.get("error") and not used.get("ownership_unresolved")
    )


def _layout_run_matches(profile: dict, segmentation: dict, base_hash: str | None) -> bool:
    route = segmentation.get("layout_inference") or {}
    layout = profile.get("layout_inference") or {}
    return bool(is_sha256(layout.get("model_sha256")) and is_sha256(base_hash) and route.get("base_sha256") == base_hash
                and layout["model_sha256"] == route.get("model_sha256") == (segmentation.get("model_artifact") or {}).get("sha256"))


def transformer_run_matches(profile: dict, segmentation: dict, base_hash: str | None) -> bool:
    expected = profile.get("transformer_inference")
    route = segmentation.get("transformer_inference")
    if expected is None:
        return route is None
    if not isinstance(route, dict) or route.get("error") or not is_sha256(base_hash) or route.get("base_sha256") != base_hash:
        return False
    if "rectified_view" in route:
        view = route["rectified_view"]
        if (not isinstance(view, dict) or view.get("error") or profile.get("layout_recovery") != 2
                or type(view.get("replaced")) is not bool or type(view.get("conflict")) is not bool
                or (view["replaced"] and not view["conflict"])):
            return False
        for role, artifact in (("color", expected.get("color")), ("monochrome", expected)):
            if (not artifact or not isinstance(view.get(role), dict)
                    or not all(is_sha256(artifact[key]) and view[role].get(key) == artifact[key]
                               for key in ("model_sha256", "external_data_sha256"))):
                return False
    if route.get("revision") != 4 and "page_view_inference" in route:
        return False
    if expected.get("color") is not None and route.get("revision") in (3, 4):
        mode = route.get("source_mode")
        if mode not in ("color", "monochrome"):
            return False
        if route["revision"] == 4:
            recovery = route.get("page_view_inference")
            if (expected.get("revision") != 4 or mode != "monochrome" or not isinstance(recovery, dict)
                    or recovery.get("error") or type(recovery.get("views")) is not int
                    or not 0 <= recovery["views"] <= 4 or type(recovery.get("replaced")) is not bool):
                return False
            if recovery["views"]:
                if not all(is_sha256(expected["color"][key]) and recovery.get(key) == expected["color"][key]
                           for key in ("model_sha256", "external_data_sha256")):
                    return False
            elif recovery["replaced"]:
                return False
        if mode == "color":
            outline = route.get("outline_inference")
            if (not isinstance(outline, dict) or outline.get("error")
                    or not all(is_sha256(expected[key]) and outline.get(key) == expected[key]
                               for key in ("model_sha256", "external_data_sha256"))):
                return False
            expected = expected["color"]
        elif route.get("outline_inference") is not None:
            return False
    elif route.get("revision") != 2 or "source_mode" in route:
        return False
    # A saved single-detector receipt still identifies the unchanged monochrome model.
    return all(is_sha256(expected[key]) and route.get(key) == expected[key]
               for key in ("model_sha256", "external_data_sha256"))


def detector_calibration_profile(settings: Settings, *, segmentation: dict | None = None) -> dict | None:
    profile = crop_validation_profile(settings)
    model = _optional_hash(settings.yolo_model_path)
    if not is_sha256(model) or not profile["model_registry_sha256"]:
        return None
    refiner = profile["visible_mask_refinement"]
    if refiner is not None and not (refiner["model_sha256"] and refiner["manifest_sha256"]):
        return None
    layout = profile["layout_inference"]
    if layout is not None and not is_sha256(layout["model_sha256"]):
        return None
    transformer = profile["transformer_inference"]
    if transformer is not None:
        for record in (transformer, transformer.get("color")):
            if record is not None and not all(is_sha256(record[key]) for key in ("model_sha256", "external_data_sha256")):
                return None
    if segmentation is not None:
        route = segmentation.get("layout_inference") or {}
        matches_model = (_layout_run_matches(profile, segmentation, model) if route.get("selected")
                         else (segmentation.get("model_artifact") or {}).get("sha256") == model)
        if (segmentation_inference_error(segmentation) or not matches_model or not _matches_refinement(profile, segmentation)
                or not transformer_run_matches(profile, segmentation, model)):
            return None
    return {"model_sha256": model, **{key: profile[key] for key in (
        "pipeline_version", "precise_photo_crops", "model_registry_sha256", "visible_mask_refinement", "source_contour_refinement",
        "print_boundary", "detection_working_max_dim", "local_paper_rejection", "protected_face_max_dim",
        "classical_fallback", "classical_line_pairs", "model_set_risk", "mirrored_inference", "layout_inference", "transformer_inference", "layout_recovery", "concentric_mount_resolution",
        "separated_contrast_prints", "empty_drawn_frame_rejection",
        "album_window_detection", "dense_tile_inference", "capture_surface_and_gap_detection",
        "deskew_inference", "proposal_threshold",
        "acceptance_threshold", "min_detection_aspect_ratio",
        "max_detection_aspect_ratio", "opencv_version",
    )}}


def route_ready_crop_modes_to_review(modes: dict, reasons: list[str]) -> None:
    for mode in modes.values():
        if mode.get("status") == "ready":
            mode.update(status="review_needed", geometry_status="ready", reason_codes=reasons.copy())


def automatic_crop_review_reasons(
    settings: Settings, confidence: float, geometry_valid: bool, calibrated: bool,
    detection_reasons: Sequence[str], orientation_reason: str | None,
) -> list[str]:
    reasons = list(detection_reasons)
    if settings.require_confidence_calibration and calibrated is not True:
        reasons.append("SEGMENTATION_CONFIDENCE_UNCALIBRATED")
    if not geometry_valid:
        reasons.append(ReviewReason.QUADRILATERAL_UNSTABLE.value)
    if not confidence >= settings.yolo_confidence_threshold:
        reasons.append(ReviewReason.PHOTO_COUNT_UNCERTAIN.value)
    if orientation_reason:
        reasons.append(orientation_reason)
    return reasons


def geometrically_ready_crop_modes(
    modes: dict, *, image_only_present: bool, image_only_is_full_print: bool,
) -> set[str]:
    full_ready = (modes.get("full_print") or {}).get("status") == "ready"
    ready = {"full_print"} if full_ready else set()
    motif = modes.get("image_only") or {}
    independent = motif.get("independent_of_full_print") is True and not image_only_is_full_print
    if image_only_present and motif.get("status") == "ready" and (full_ready or independent):
        ready.add("image_only")
    return ready


@lru_cache(maxsize=4)
def _read_report(path: Path, modified_ns: int, size: int) -> tuple[dict, str]:
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def crop_validation_evidence(settings: Settings, model_sha256: str | None) -> dict | None:
    """Return evidence only for an intact, matching real-album validation report."""
    if not isinstance(model_sha256, str) or len(model_sha256) != 64:
        return None
    try:
        path = settings.crop_validation_report_path
        stat = path.stat()
        report, digest = _read_report(path, stat.st_mtime_ns, stat.st_size)
        if (
            not isinstance(report, dict) or report.get("schema_version") != CROP_VALIDATION_SCHEMA
            or report.get("model_sha256") != model_sha256
            or _optional_hash(settings.yolo_model_path) != model_sha256
        ):
            return None
        current = crop_validation_profile(settings)
        if report.get("validation_profile") != current:
            return None
        if current["require_confidence_calibration"] or current["calibration_sha256"] is not None:
            load_confidence_calibration(settings.segmentation_calibration_path, detector_calibration_profile(settings))
        refiner = current["visible_mask_refinement"]
        if refiner is not None and not (refiner["model_sha256"] and refiner["manifest_sha256"]):
            return None
        split = report.get("split") or {}
        gates = report.get("validation_gates") or {}
        modes = gates.get("rendered_crop_modes") or {}
        manifest_sha256 = report.get("dataset_manifest_sha256")
        if (
            report.get("legacy_crop") is not False or report.get("geometry_only") is not False
            or split.get("synthetic") or split.get("album_independent") is not True
            or not is_sha256(manifest_sha256)
            or gates.get("locked_real_album_manifest") is not True
            or gates.get("locked_reference_artifacts") is not True
            or gates.get("calibration_holdout_disjoint") is not True
            or gates.get("standard_detection_thresholds") is not True
            or gates.get("detection") is not True or gates.get("final_instance_segmentation") is not True
            or modes.get("full_print") is not True or modes.get("image_only") is not True
        ):
            return None
        return {"model_sha256": model_sha256, "report_sha256": digest}
    except (OSError, ValueError, TypeError, AttributeError):
        return None
