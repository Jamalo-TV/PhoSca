from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from app.config import Settings
from app.pipeline.album_view import reconcile_album_view, tilted_leaf
from app.pipeline.album_windows import ALBUM_WINDOW_OCCLUDED, ALBUM_WINDOW_SOURCE, ALBUM_WINDOW_STOCK_UNCERTAIN, album_window_leaves
from app.pipeline.edge_ownership import PageSubstrateModel, estimate_page_substrate, sample_lab_float32
from app.pipeline.geometry import (
    PolygonOverlap,
    normalized_polygon_overlap,
    normalized_vertices_to_pixels,
    order_quad_cyclic,
    pixel_vertices_to_normalized,
    quad_from_polygon,
)
from app.pipeline.image_ops import normalized_box_to_pixels, pixel_box_to_normalized
from app.pipeline.mounted_prints import mounted_print_evidence
from app.pipeline.page_deskew import album_rotation, deskewed_view
from app.pipeline.print_edges import (
    _edge_band, _is_pale_stock, _observe_print_rim, _paper_stock, continuous_motif_rim,
    print_corner_coverage, refine_print_boundary, rounded_stock_detected, rounded_stock_geometry,
)
from app.pipeline.print_gaps import measured_gap_prints
from app.pipeline.quality import evaluate_segmentation_geometry
from app.pipeline.reference_target import is_margin_gray_scale, reference_print_outline
from app.pipeline.segmentation_filter import (
    CONTRAST_COMPONENT_SOURCE,
    DETECTION_MAX_DIM,
    MATCHING_FORM_PRINT,
    PRINT_LAYOUT_DISAGREEMENT,
    SOURCE_CONTOUR_REVISION,
    is_blank_ruled_form,
    matches_printed_stock,
    only_backing_outside_print,
    paper_and_edge_rejection_reasons,
    paper_around_nested_print,
    printed_stock_features,
)

_CLASSICAL_MIN_AREA_RATIO = 0.02


@dataclass(frozen=True)
class SegmentationDetection:
    bounding_box: dict[str, float]
    mask: dict
    confidence: float
    aspect_ratio: float
    geometry_valid: bool
    review_reasons: list[str]


@dataclass(frozen=True)
class SegmentationResult:
    detections: list[SegmentationDetection]
    metadata: dict


@dataclass(frozen=True)
class _ContourCandidate:
    box: tuple[int, int, int, int]
    contour: np.ndarray
    area_ratio: float
    source: str = "edge"


@dataclass(frozen=True)
class _AxisLine:
    position: float
    span_start: float
    span_end: float
    length: float


@dataclass(frozen=True)
class _CandidateAssessment:
    confidence: float
    edge_support: float
    border_contrast: float
    area_ratio: float
    rectangularity: float
    interior_texture: float
    edge_supported_sides: int
    outline_supported_sides: int
    exterior_background_support: float
    exterior_background_sides: int
    rejected: bool
    rejection_reasons: list[str]


@dataclass(frozen=True)
class _LetterboxTransform:
    source_width: int
    source_height: int
    input_width: int
    input_height: int
    scale: float
    resized_width: int
    resized_height: int
    pad_x: float
    pad_y: float


@lru_cache(maxsize=4)
def _cached_onnx_session(model_path: str, modified_ns: int, artifact_hashes: tuple[str, str] | None = None):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available and hasattr(ort, "preload_dlls"):
        # On Windows the CUDA DLLs bundled with PyTorch are not necessarily on
        # PATH.  ONNX Runtime can preload them before the CUDA provider is
        # created; failures still fall back safely to the CPU provider.
        try:
            ort.preload_dlls()
        except Exception:  # pragma: no cover - environment-specific DLL setup
            pass
    providers = [provider for provider in ("CUDAExecutionProvider", "CPUExecutionProvider") if provider in available]
    return ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])


def _frame_pixels(image: np.ndarray, frame_width: int) -> np.ndarray:
    top = image[:frame_width, :, :]
    bottom = image[-frame_width:, :, :]
    left = image[:, :frame_width, :]
    right = image[:, -frame_width:, :]
    return np.concatenate(
        [
            top.reshape(-1, image.shape[2]),
            bottom.reshape(-1, image.shape[2]),
            left.reshape(-1, image.shape[2]),
            right.reshape(-1, image.shape[2]),
        ],
        axis=0,
    )


def _clamp_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = points.astype(np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, max(0, width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0, max(0, height - 1))
    return clipped


def _detection_view(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if max(width, height) <= DETECTION_MAX_DIM:
        return image
    scale = DETECTION_MAX_DIM / max(width, height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _native_pixel_centers(points: np.ndarray, work_size: tuple[int, int], native_size: tuple[int, int]) -> np.ndarray:
    if work_size == native_size:
        return points
    work, native = np.float32(work_size), np.float32(native_size)
    mapped = (points + .5) / (work / native) - .5
    return np.where(points <= .5, 0., np.where(points >= work - 1.5, native - 1, mapped))


def _normalized_polygon(points: np.ndarray, width: int, height: int) -> list[dict[str, float]]:
    normalized = pixel_vertices_to_normalized(points, width, height)
    return [
        {
            "x": float(x),
            "y": float(y),
        }
        for x, y in normalized
    ]


def _build_letterbox_transform(
    source_width: int, source_height: int, input_width: int, input_height: int
) -> _LetterboxTransform:
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive for YOLO letterboxing.")
    scale = min(input_width / source_width, input_height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    pad_x = float((input_width - resized_width) // 2)
    pad_y = float((input_height - resized_height) // 2)
    return _LetterboxTransform(
        source_width=source_width,
        source_height=source_height,
        input_width=input_width,
        input_height=input_height,
        scale=scale,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def _letterbox_image(
    image: np.ndarray, input_width: int, input_height: int, *, mirrored: bool = False,
) -> tuple[np.ndarray, _LetterboxTransform]:
    source_height, source_width = image.shape[:2]
    transform = _build_letterbox_transform(source_width, source_height, input_width, input_height)
    resized = cv2.resize(
        image,
        (transform.resized_width, transform.resized_height),
        interpolation=cv2.INTER_AREA if transform.scale < 1.0 else cv2.INTER_LINEAR,
    )
    canvas = np.full((input_height, input_width, image.shape[2]), 114, dtype=image.dtype)
    left = int(transform.pad_x)
    top = int(transform.pad_y)
    canvas[top : top + transform.resized_height, left : left + transform.resized_width] = resized[:, ::-1] if mirrored else resized
    return canvas, transform


def _model_points_to_source(points: np.ndarray, transform: _LetterboxTransform) -> np.ndarray:
    mapped = points.astype(np.float32).copy()
    scale = max(transform.scale, 1e-6)
    mapped[:, 0] = (mapped[:, 0] - transform.pad_x) / scale
    mapped[:, 1] = (mapped[:, 1] - transform.pad_y) / scale
    return _clamp_points(mapped, transform.source_width, transform.source_height)


def _source_box_from_input_box(
    input_box: dict[str, float], transform: _LetterboxTransform, *, native: bool
) -> dict[str, float] | None:
    width = transform.resized_width if native else transform.scale * transform.source_width
    height = transform.resized_height if native else transform.scale * transform.source_height
    source_box = {
        "x1": (input_box["x1"] * transform.input_width - transform.pad_x) / width,
        "y1": (input_box["y1"] * transform.input_height - transform.pad_y) / height,
        "x2": (input_box["x2"] * transform.input_width - transform.pad_x) / width,
        "y2": (input_box["y2"] * transform.input_height - transform.pad_y) / height,
    }
    return _clip_normalized_box(source_box)


def _order_points(points: np.ndarray) -> np.ndarray:
    return order_quad_cyclic(points)


def _enhanced_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    background = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=18, sigmaY=18)
    normalized = cv2.addWeighted(enhanced, 1.45, background, -0.45, 24)
    return cv2.GaussianBlur(normalized, (3, 3), 0)


def _edge_support_map(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    lower = int(max(24, min(120, median * 0.55)))
    upper = int(max(lower + 30, min(220, median * 1.35)))
    edges = cv2.Canny(gray, lower, upper)
    fixed_edges = cv2.Canny(gray, 45, 140)
    edges = cv2.bitwise_or(edges, fixed_edges)
    return cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)


def _quadrilateral_from_contour(contour: np.ndarray) -> tuple[np.ndarray, str]:
    hull = cv2.convexHull(contour.reshape(-1, 1, 2))
    perimeter = cv2.arcLength(hull, True)
    hull_area = max(1.0, cv2.contourArea(hull))

    for epsilon_ratio in (0.012, 0.018, 0.025, 0.035, 0.05, 0.075):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        approx_area = cv2.contourArea(approx)
        if approx_area < hull_area * 0.78:
            continue
        return _order_points(approx.reshape(-1, 2).astype(np.float32)), "classical_border_quad"

    rect = cv2.minAreaRect(hull)
    return _order_points(cv2.boxPoints(rect).astype(np.float32)), "classical_min_area_rect"


def _quadrilateral_geometry_dimensions(
    points: np.ndarray, fallback_width: int, fallback_height: int
) -> tuple[float, float]:
    if len(points) != 4:
        return float(fallback_width), float(fallback_height)
    ordered = _order_points(points.astype(np.float32))
    top_width = np.linalg.norm(ordered[1] - ordered[0])
    bottom_width = np.linalg.norm(ordered[2] - ordered[3])
    left_height = np.linalg.norm(ordered[3] - ordered[0])
    right_height = np.linalg.norm(ordered[2] - ordered[1])
    corrected_width = max(top_width, bottom_width)
    corrected_height = max(left_height, right_height)
    if corrected_width <= 0 or corrected_height <= 0:
        return float(fallback_width), float(fallback_height)
    return float(corrected_width), float(corrected_height)


def _line_from_points(p1: np.ndarray, p2: np.ndarray) -> tuple[float, float, float]:
    a = float(p1[1] - p2[1])
    b = float(p2[0] - p1[0])
    c = float(p1[0] * p2[1] - p2[0] * p1[1])
    norm = float(np.hypot(a, b))
    if norm == 0:
        return 0.0, 0.0, 0.0
    return a / norm, b / norm, c / norm


def _line_distance(line: tuple[float, float, float], point: np.ndarray) -> float:
    return abs(line[0] * float(point[0]) + line[1] * float(point[1]) + line[2])


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) < 2:
        return None
    fit = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    direction = np.array([float(fit[0]), float(fit[1])], dtype=np.float32)
    origin = np.array([float(fit[2]), float(fit[3])], dtype=np.float32)
    if float(np.linalg.norm(direction)) == 0:
        return None
    return direction / np.linalg.norm(direction), origin


def _intersect_parametric_lines(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
) -> np.ndarray | None:
    d1, p1 = first
    d2, p2 = second
    matrix = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float32)
    determinant = float(np.linalg.det(matrix))
    if abs(determinant) < 1e-5:
        return None
    t, _ = np.linalg.solve(matrix, p2 - p1)
    return p1 + d1 * t


def _segment_near_side(
    line: np.ndarray,
    side_start: np.ndarray,
    side_end: np.ndarray,
    *,
    distance_tolerance: float,
    angle_tolerance_cos: float,
) -> bool:
    start = line[:2].astype(np.float32)
    end = line[2:].astype(np.float32)
    segment = end - start
    side = side_end - side_start
    segment_length = float(np.linalg.norm(segment))
    side_length = float(np.linalg.norm(side))
    if segment_length < max(16.0, side_length * 0.18) or side_length <= 0:
        return False

    segment_direction = segment / segment_length
    side_direction = side / side_length
    if abs(float(np.dot(segment_direction, side_direction))) < angle_tolerance_cos:
        return False

    side_line = _line_from_points(side_start, side_end)
    midpoint = (start + end) / 2.0
    if _line_distance(side_line, midpoint) > distance_tolerance:
        return False

    projection_start = float(np.dot(start - side_start, side_direction))
    projection_end = float(np.dot(end - side_start, side_direction))
    overlap_start = max(min(projection_start, projection_end), -side_length * 0.12)
    overlap_end = min(max(projection_start, projection_end), side_length * 1.12)
    return overlap_end - overlap_start > side_length * 0.12


def _refine_quadrilateral_with_lines(
    image: np.ndarray,
    points: np.ndarray,
    line_cache: dict[tuple[int, int, int, int], np.ndarray | None],
) -> tuple[np.ndarray, bool]:
    height, width = image.shape[:2]
    ordered = _order_points(points.astype(np.float32))
    x, y, w, h = cv2.boundingRect(ordered.astype(np.int32))
    pad = int(max(12, min(width, height) * 0.025))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(width, x + w + pad)
    y2 = min(height, y + h + pad)
    if x2 <= x1 or y2 <= y1:
        return ordered, False

    roi = (x1, y1, x2, y2)
    if roi not in line_cache:
        roi_gray = _enhanced_gray(image[y1:y2, x1:x2])
        try:
            detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        except Exception:
            detector = cv2.createLineSegmentDetector()
        if len(line_cache) >= 16:
            line_cache.pop(next(iter(line_cache)))
        line_cache[roi] = detector.detect(roi_gray)[0]
    detected = line_cache[roi]
    if detected is None or len(detected) < 4:
        return ordered, False

    lines = detected.reshape(-1, 4).astype(np.float32)
    lines[:, [0, 2]] += x1
    lines[:, [1, 3]] += y1
    # The L1 length is an upper bound. Leave near-threshold cases to the scalar check.
    line_length_upper_bounds = np.abs(lines[:, 2:] - lines[:, :2]).sum(axis=1, dtype=np.float64)

    fitted_sides: list[tuple[np.ndarray, np.ndarray] | None] = []
    for index in range(4):
        side_start = ordered[index]
        side_end = ordered[(index + 1) % 4]
        side_length = float(np.linalg.norm(side_end - side_start))
        distance_tolerance = max(8.0, side_length * 0.06, min(width, height) * 0.012)
        support_points: list[np.ndarray] = []
        minimum_length = max(16.0, side_length * 0.18) * (1.0 - 1e-6)
        for line in lines[line_length_upper_bounds >= minimum_length]:
            if _segment_near_side(
                line,
                side_start,
                side_end,
                distance_tolerance=distance_tolerance,
                angle_tolerance_cos=0.92,
            ):
                support_points.extend([line[:2], line[2:]])
        fitted_sides.append(_fit_line(np.array(support_points, dtype=np.float32)) if len(support_points) >= 4 else None)

    if any(side is None for side in fitted_sides):
        return ordered, False

    intersections: list[np.ndarray] = []
    for index in range(4):
        previous_side = fitted_sides[index - 1]
        current_side = fitted_sides[index]
        assert previous_side is not None and current_side is not None
        point = _intersect_parametric_lines(previous_side, current_side)
        if point is None:
            return ordered, False
        intersections.append(point)

    refined = _order_points(_clamp_points(np.array(intersections, dtype=np.float32), width, height))
    if not cv2.isContourConvex(refined.reshape(-1, 1, 2)):
        return ordered, False

    original_area = max(1.0, cv2.contourArea(ordered.reshape(-1, 1, 2)))
    refined_area = cv2.contourArea(refined.reshape(-1, 1, 2))
    if refined_area < original_area * 0.72 or refined_area > original_area * 1.28:
        return ordered, False
    return refined, True


def _mean_score(scores: list[float]) -> float:
    return float(np.mean(scores)) if scores else 0.0


def _edge_support_scores(edge_map: np.ndarray, points: np.ndarray) -> list[float]:
    height, width = edge_map.shape[:2]
    ordered = _order_points(points.astype(np.float32))
    side_scores: list[float] = []
    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        length = float(np.linalg.norm(end - start))
        samples = max(12, min(120, int(length / 6)))
        hits = 0
        for t in np.linspace(0.06, 0.94, samples):
            point = start + (end - start) * float(t)
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            if 0 <= x < width and 0 <= y < height and edge_map[y, x] > 0:
                hits += 1
        side_scores.append(hits / samples)
    return side_scores


def _border_contrast_scores(lab: np.ndarray, points: np.ndarray) -> list[float]:
    height, width = lab.shape[:2]
    ordered = _order_points(points.astype(np.float32))
    centroid = np.mean(ordered, axis=0)
    offset = max(3.0, min(width, height) * 0.006)
    side_scores: list[float] = []
    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 0:
            continue
        normal = np.array([-edge[1], edge[0]], dtype=np.float32) / length
        distances: list[float] = []
        for t in np.linspace(0.12, 0.88, max(10, min(80, int(length / 10)))):
            midpoint = start + edge * float(t)
            first = midpoint + normal * offset
            second = midpoint - normal * offset
            if np.linalg.norm(first - centroid) < np.linalg.norm(second - centroid):
                inside, outside = first, second
            else:
                inside, outside = second, first
            ix = int(round(float(np.clip(inside[0], 0, width - 1))))
            iy = int(round(float(np.clip(inside[1], 0, height - 1))))
            ox = int(round(float(np.clip(outside[0], 0, width - 1))))
            oy = int(round(float(np.clip(outside[1], 0, height - 1))))
            distances.append(float(np.linalg.norm(lab[iy, ix].astype(np.float32) - lab[oy, ox])))
        if distances:
            side_scores.append(min(1.0, float(np.median(distances)) / 30.0))
        else:
            side_scores.append(0.0)
    return side_scores


def _frame_background_lab_model(lab: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = lab.shape[:2]
    frame_width = max(6, min(width, height) // 24)
    frame = _frame_pixels(lab, frame_width).astype(np.float32)
    background = np.median(frame, axis=0)
    distances = np.linalg.norm(frame - background, axis=1)
    median_distance = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median_distance)))
    threshold = median_distance + max(12.0, 2.6 * mad)
    return background.astype(np.float32), threshold


def _exterior_background_scores(
    lab: np.ndarray, points: np.ndarray, lab_background: tuple[np.ndarray, float]
) -> list[float]:
    height, width = lab.shape[:2]
    background, threshold = lab_background
    ordered = _order_points(points.astype(np.float32))
    centroid = np.mean(ordered, axis=0)
    min_dimension = min(width, height)
    offsets = (max(4.0, min_dimension * 0.008), max(8.0, min_dimension * 0.018))
    side_scores: list[float] = []

    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 0:
            side_scores.append(0.0)
            continue

        normal = np.array([-edge[1], edge[0]], dtype=np.float32) / length
        middle = start + edge * 0.5
        first = middle + normal * offsets[0]
        second = middle - normal * offsets[0]
        outside_direction = normal if np.linalg.norm(first - centroid) > np.linalg.norm(second - centroid) else -normal
        hits = 0
        samples = 0
        for t in np.linspace(0.14, 0.86, max(10, min(70, int(length / 12)))):
            midpoint = start + edge * float(t)
            for offset in offsets:
                outside = midpoint + outside_direction * offset
                x = int(round(float(outside[0])))
                y = int(round(float(outside[1])))
                if not (0 <= x < width and 0 <= y < height):
                    continue
                samples += 1
                if float(np.linalg.norm(lab[y, x] - background)) <= threshold:
                    hits += 1
        side_scores.append(hits / samples if samples else 0.0)
    return side_scores


def _rectangularity_score(points: np.ndarray) -> float:
    contour = points.reshape(-1, 1, 2).astype(np.float32)
    area = float(cv2.contourArea(contour))
    rect = cv2.minAreaRect(contour)
    box_area = float(rect[1][0] * rect[1][1])
    if box_area <= 0:
        return 0.0
    return float(max(0.0, min(1.0, area / box_area)))


def _interior_texture_score(laplacian: np.ndarray, points: np.ndarray) -> float:
    height, width = laplacian.shape
    _, _, box_width, box_height = cv2.boundingRect(points.astype(np.int32))
    inset = max(3, min(21, int(round(min(box_width, box_height) * 0.06))))
    polygon = _clamp_points(points, width, height).astype(np.int32)
    x, y, polygon_width, polygon_height = cv2.boundingRect(polygon)
    radius = inset // 2
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = min(width, x + polygon_width + radius), min(height, y + polygon_height + radius)
    mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon - np.array([left, top], dtype=np.int32), 255)
    if cv2.countNonZero(mask) < max(64, int(width * height * 0.002)):
        return 0.0
    kernel = np.ones((inset | 1, inset | 1), dtype=np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)
    if cv2.countNonZero(eroded) > 0:
        mask = eroded
    texture = float(np.std(laplacian[top:bottom, left:right][mask > 0]))
    return float(max(0.0, min(1.0, texture / 42.0)))


def _assess_candidate(
    lab: np.ndarray,
    edge_map: np.ndarray,
    lab_background: tuple[np.ndarray, float],
    laplacian: np.ndarray,
    points: np.ndarray,
    *,
    area_ratio: float,
    polygon_source: str,
    detector_source: str,
    refined_by_lines: bool,
) -> _CandidateAssessment:
    edge_scores = _edge_support_scores(edge_map, points)
    border_scores = _border_contrast_scores(lab, points)
    exterior_scores = _exterior_background_scores(lab, points, lab_background)
    edge_support = _mean_score(edge_scores)
    border_contrast = _mean_score(border_scores)
    exterior_background_support = _mean_score(exterior_scores)
    rectangularity = _rectangularity_score(points)
    interior_texture = _interior_texture_score(laplacian, points)
    edge_supported_sides = sum(score >= 0.10 for score in edge_scores)
    outline_supported_sides = sum(
        max(edge_score, border_score, exterior_score * 0.6) >= 0.16
        for edge_score, border_score, exterior_score in zip(edge_scores, border_scores, exterior_scores, strict=False)
    )
    exterior_background_sides = sum(score >= 0.55 for score in exterior_scores)
    confidence = _candidate_confidence(
        edge_support=edge_support,
        border_contrast=border_contrast,
        area_ratio=area_ratio,
        polygon_source=polygon_source,
        refined_by_lines=refined_by_lines,
    )

    rejection_reasons: list[str] = []
    if rectangularity < 0.62:
        rejection_reasons.append("candidate_not_rectangular_enough")
    if area_ratio > 0.62:
        rejection_reasons.append("candidate_too_large_for_single_photo")
    image_height, image_width = lab.shape[:2]
    x, y, box_width, box_height = cv2.boundingRect(points.astype(np.int32))
    touches_frame = sum(
        [
            x <= 2,
            y <= 2,
            x + box_width >= image_width - 2,
            y + box_height >= image_height - 2,
        ]
    )
    if (
        area_ratio > 0.18
        and touches_frame >= 1
        and (box_width / image_width > 0.62 or box_height / image_height > 0.62)
    ):
        rejection_reasons.append("frame_touching_container_candidate")
    if edge_support < 0.08 and border_contrast < 0.16 and interior_texture < 0.32:
        rejection_reasons.append("weak_photo_boundary")
    if area_ratio < 0.16 and outline_supported_sides <= 2 and exterior_background_sides <= 1:
        rejection_reasons.append("incomplete_photo_outline")
    if (
        detector_source == "contrast_region"
        and edge_support < 0.12
        and border_contrast < 0.22
        and interior_texture < 0.16
    ):
        rejection_reasons.append("smooth_contrast_false_positive")
    contour_width, contour_height = _quadrilateral_geometry_dimensions(points, 0, 0)
    aspect_ratio = contour_width / contour_height if contour_height > 0 else 0.0
    if detector_source == "contrast_region" and interior_texture < 0.08 and (aspect_ratio < 0.55 or aspect_ratio > 2.1):
        rejection_reasons.append("smooth_extreme_aspect_false_positive")
    if polygon_source == "classical_min_area_rect" and edge_support < 0.16 and border_contrast < 0.24:
        rejection_reasons.append("unsupported_min_area_rectangle")
    if (
        detector_source in {"edge_contour", "line_pairs"}
        and area_ratio < 0.12
        and exterior_background_support < 0.18
        and exterior_background_sides == 0
    ):
        rejection_reasons.append("internal_edge_without_album_background")

    if rejection_reasons:
        confidence = round(max(0.25, confidence - 0.18), 3)

    return _CandidateAssessment(
        confidence=confidence,
        edge_support=edge_support,
        border_contrast=border_contrast,
        area_ratio=area_ratio,
        rectangularity=rectangularity,
        interior_texture=interior_texture,
        edge_supported_sides=edge_supported_sides,
        outline_supported_sides=outline_supported_sides,
        exterior_background_support=exterior_background_support,
        exterior_background_sides=exterior_background_sides,
        rejected=bool(rejection_reasons),
        rejection_reasons=rejection_reasons,
    )


def _candidate_confidence(
    *,
    edge_support: float,
    border_contrast: float,
    area_ratio: float,
    polygon_source: str,
    refined_by_lines: bool,
) -> float:
    size_score = min(1.0, max(0.0, area_ratio / 0.08))
    confidence = 0.42 + 0.28 * edge_support + 0.24 * border_contrast + 0.06 * size_score
    if refined_by_lines:
        confidence += 0.04
    if polygon_source == "classical_min_area_rect":
        confidence -= 0.06
    return round(float(max(0.35, min(0.98, confidence))), 3)


def _box_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[float, float]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0, 0.0
    intersection = (right - left) * (bottom - top)
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0, intersection / min(area_a, area_b)


def _box_area(box: tuple[int, int, int, int]) -> int:
    return box[2] * box[3]


def _mostly_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    _, overlap_min = _box_overlap_ratio(inner, outer)
    return overlap_min > 0.85


def _is_page_sized_box(box: tuple[int, int, int, int], image_width: int, image_height: int) -> bool:
    x, y, w, h = box
    width_ratio = w / image_width
    height_ratio = h / image_height
    touches = sum(
        [
            x <= 2,
            y <= 2,
            x + w >= image_width - 2,
            y + h >= image_height - 2,
        ]
    )
    return (width_ratio > 0.85 and height_ratio > 0.85) or touches >= 3


def _candidate_from_contour(
    contour: np.ndarray,
    *,
    width: int,
    height: int,
    image_area: int,
    min_area_ratio: float,
    source: str,
) -> _ContourCandidate | None:
    area = cv2.contourArea(contour)
    area_ratio = area / image_area
    if area_ratio < min_area_ratio or area_ratio > 0.75:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h else 0
    if aspect_ratio < 0.4 or aspect_ratio > 2.35:
        return None
    if w < 20 or h < 20 or _is_page_sized_box((x, y, w, h), width, height):
        return None
    return _ContourCandidate(box=(x, y, w, h), contour=contour, area_ratio=area_ratio, source=source)


def _merge_axis_lines(lines: list[_AxisLine], tolerance: float) -> list[_AxisLine]:
    if not lines:
        return []
    merged: list[_AxisLine] = []
    current = sorted(lines, key=lambda line: line.position)
    group: list[_AxisLine] = [current[0]]
    position_sum = current[0].position
    for line in current[1:]:
        if abs(line.position - position_sum / len(group)) <= tolerance:
            group.append(line)
            position_sum += line.position
            continue
        merged.extend(_merge_overlapping_axis_lines(group))
        group = [line]
        position_sum = line.position
    merged.extend(_merge_overlapping_axis_lines(group))
    return sorted(merged, key=lambda line: line.position)


def _merge_overlapping_axis_lines(group: list[_AxisLine]) -> list[_AxisLine]:
    ordered = sorted(group, key=lambda line: line.span_start)
    merged: list[_AxisLine] = []
    overlapping = [ordered[0]]
    end = ordered[0].span_end
    for line in ordered[1:]:
        if line.span_start > end:
            merged.append(_merge_axis_line_group(overlapping))
            overlapping = []
        overlapping.append(line)
        end = max(end, line.span_end)
    merged.append(_merge_axis_line_group(overlapping))
    return merged


def _merge_axis_line_group(group: list[_AxisLine]) -> _AxisLine:
    total_length = sum(line.length for line in group)
    if total_length <= 0:
        position = float(np.mean([line.position for line in group]))
    else:
        position = float(sum(line.position * line.length for line in group) / total_length)
    return _AxisLine(
        position=position,
        span_start=float(min(line.span_start for line in group)),
        span_end=float(max(line.span_end for line in group)),
        length=float(sum(line.length for line in group)),
    )


def _find_line_pair_candidates(image: np.ndarray, min_area_ratio: float) -> list[_ContourCandidate]:
    height, width = image.shape[:2]
    image_area = width * height
    edge_map = _edge_support_map(image)
    min_dimension = min(width, height)
    min_line_length = max(60, int(min_dimension * 0.16))
    lines = cv2.HoughLinesP(
        edge_map,
        rho=1,
        theta=np.pi / 180,
        threshold=max(45, int(min_dimension * 0.045)),
        minLineLength=min_line_length,
        maxLineGap=max(12, int(min_dimension * 0.025)),
    )
    if lines is None:
        return []

    horizontal: list[_AxisLine] = []
    vertical: list[_AxisLine] = []
    for raw_line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [float(value) for value in raw_line]
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_line_length:
            continue
        angle = abs(float(np.degrees(np.arctan2(dy, dx)))) % 180
        if angle <= 24 or angle >= 156:
            horizontal.append(
                _AxisLine(position=(y1 + y2) / 2.0, span_start=min(x1, x2), span_end=max(x1, x2), length=length)
            )
        elif 66 <= angle <= 114:
            vertical.append(
                _AxisLine(position=(x1 + x2) / 2.0, span_start=min(y1, y2), span_end=max(y1, y2), length=length)
            )

    horizontal = _merge_axis_lines(horizontal, max(10.0, min_dimension * 0.018))
    vertical = _merge_axis_lines(vertical, max(10.0, min_dimension * 0.018))
    if len(vertical) < 2:
        return []

    positions = np.array([line.position for line in vertical])
    starts = np.array([line.span_start for line in vertical])
    ends = np.array([line.span_end for line in vertical])
    candidates: list[_ContourCandidate] = []
    for top_index, top in enumerate(horizontal):
        for bottom in horizontal[top_index + 1 :]:
            y1, y2 = top.position, bottom.position
            rect_height = y2 - y1
            if rect_height < min_dimension * 0.10:
                continue
            estimated_width = (top.span_end - top.span_start + bottom.span_end - bottom.span_start) / 2
            x_tolerance = min(min_dimension * 0.045, max(8.0, estimated_width * 0.16))
            y_tolerance = min(min_dimension * 0.045, max(8.0, rect_height * 0.16))
            if max(abs(top.span_start - bottom.span_start), abs(top.span_end - bottom.span_end)) > 2 * x_tolerance:
                continue

            # Each side must end near both corners. Long, crossing lines in a texture
            # can cover a rectangle without supporting any of its corners.
            vertical_error = np.maximum(abs(starts - y1), abs(ends - y2)) / y_tolerance
            left_error = np.maximum(abs(positions - top.span_start), abs(positions - bottom.span_start)) / x_tolerance
            right_error = np.maximum(abs(positions - top.span_end), abs(positions - bottom.span_end)) / x_tolerance
            left_scores = np.maximum(left_error, vertical_error)
            right_scores = np.maximum(right_error, vertical_error)
            left_index, right_index = int(left_scores.argmin()), int(right_scores.argmin())
            if max(left_scores[left_index], right_scores[right_index]) > 1.0:
                continue
            x1, x2 = positions[left_index], positions[right_index]
            rect_width = x2 - x1
            if rect_width < min_dimension * 0.10 or rect_width * rect_height / image_area > 0.35:
                continue
            contour = np.rint([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).astype(np.int32).reshape(-1, 1, 2)
            candidate = _candidate_from_contour(
                contour,
                width=width,
                height=height,
                image_area=image_area,
                min_area_ratio=min_area_ratio,
                source="line_pairs",
            )
            if candidate is not None:
                candidates.append(candidate)
    return candidates


def _find_contrast_candidates(image: np.ndarray, min_area_ratio: float, scale: float = 1.) -> list[_ContourCandidate]:
    height, width = image.shape[:2]
    image_area = width * height
    candidates: list[_ContourCandidate] = []

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    frame_width = max(6, min(width, height) // 24)
    background = np.median(_frame_pixels(lab, frame_width), axis=0)
    color_distance = np.linalg.norm(lab - background, axis=2)
    median_distance = float(np.median(color_distance))
    mad = float(np.median(np.abs(color_distance - median_distance)))
    # Area averaging attenuates the local color peaks that connect a print's faint corners.
    distance_threshold = median_distance + max(12.0, 2.8 * mad * scale)
    saturation = hsv[:, :, 1].astype(np.float32)
    saturation_threshold = float(np.median(saturation)) + 24.0

    mask = (
        (color_distance > distance_threshold)
        | ((saturation > saturation_threshold) & (color_distance > distance_threshold * 0.55))
    ).astype(np.uint8) * 255
    kernel_size = max(5, min(25, (min(width, height) // 55) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        candidate = _candidate_from_contour(
            contour,
            width=width,
            height=height,
            image_area=image_area,
            min_area_ratio=min_area_ratio,
            source="contrast_region",
        )
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _component_has_print_stock(
    image: np.ndarray, quad: np.ndarray, background: np.ndarray | None, threshold: float, offset: float = 2,
) -> bool:
    x, y, w, h = cv2.boundingRect(quad)
    pad = int(np.ceil(offset)) + 1
    left, top = max(0, x - pad), max(0, y - pad)
    lab = cv2.cvtColor(image[top:y + h + pad, left:x + w + pad], cv2.COLOR_BGR2LAB)
    quad = quad - np.float32([left, top])
    edges = np.roll(quad, -1, axis=0) - quad
    inward = np.column_stack((-edges[:, 1], edges[:, 0]))
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    points = quad[:, None] + np.linspace(.12, .88, 30, dtype=np.float32)[None, :, None] * edges[:, None]
    offsets = points[:, None] + np.float32([offset, -offset])[None, :, None, None] * inward[:, None, None]
    coords = offsets.reshape(8, -1, 2)
    if np.any((coords < 0) | (coords > np.array(lab.shape[1::-1]) - 1)):
        return False
    colors = cv2.remap(lab, coords[:, :, 0].copy(), coords[:, :, 1].copy(), cv2.INTER_LINEAR).reshape(4, 2, -1, 3)
    inside, outside = colors[:, 0], colors[:, 1]
    stock = np.median(inside, axis=(0, 1))
    if background is None:
        background = np.median(outside, axis=(0, 1))
    if (not _is_pale_stock(stock) or np.linalg.norm(stock - background) <= threshold
            or np.any(np.mean(np.linalg.norm(inside - stock, axis=2) <= 10, axis=1) < .75)
            or np.any(np.mean(np.linalg.norm(outside - background, axis=2) <= threshold, axis=1) < .58)):
        return False

    target = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
    interior = cv2.warpPerspective(lab, cv2.getPerspectiveTransform(quad, target), (64, 64))[6:-6, 6:-6]
    if np.mean(np.linalg.norm(interior - background, axis=2) > threshold) < .55:
        return False
    # Pictures and plain labels can both have a bright rectangular border.
    bins = (interior // 4).astype(np.int32).reshape(-1, 3) @ [4096, 64, 1]
    return bool(np.unique(bins, return_counts=True)[1].max() < .65 * len(bins))


def _prints_with_closed_rims(
    work: np.ndarray, lab: np.ndarray, native_size: tuple[int, int], settings: Settings,
) -> list[SegmentationDetection]:
    # A light print border remains a closed ring on a dark leaf even when the
    # camera frame contains tabletop of an entirely different color.
    stock = cv2.inRange(lab, (185, 107, 107), (255, 149, 149))
    contours, hierarchy = cv2.findContours(stock, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    area = stock.size
    prints = []
    for index, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0 or child < 0:
            continue
        contour = contours[index]
        outer_area = cv2.contourArea(contour)
        if not .008 * area <= outer_area <= .50 * area:
            continue
        # A single substantial enclosed motif distinguishes a print from text
        # labels, and from album sheets containing several separate images.
        holes = []
        while child >= 0:
            if cv2.contourArea(contours[child]) > .10 * outer_area:
                holes.append(cv2.contourArea(contours[child]) / outer_area)
            child = hierarchy[0, child, 0]
        if len(holes) != 1 or not .52 <= holes[0] <= .98:
            continue
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, .018 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(quad) != 4 or not .95 <= outer_area / max(cv2.contourArea(quad), 1.) <= 1.06:
            continue
        quad = order_quad_cyclic(quad)
        inset = max(2., .02 * np.min(np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)))
        if not _component_has_print_stock(work, quad, None, 20., inset):
            continue
        visible = cv2.approxPolyDP(contour, .75, True).reshape(-1, 2).astype(np.float32)
        visible = _native_pixel_centers(visible, work.shape[1::-1], native_size)
        detection = _make_detection(
            box={}, points=visible, confidence=.90, image_width=native_size[0], image_height=native_size[1],
            settings=settings, source="classical_border_quad", detector_source=CONTRAST_COMPONENT_SOURCE,
        )
        if detection is not None and detection.geometry_valid:
            prints.append(replace(detection, mask=detection.mask | {"corner_refinement": "closed_stock_rim"}))
    return prints


def _borderless_print_patch(lab: np.ndarray, quad: np.ndarray) -> bool:
    target = np.float32([[12, 12], [107, 12], [107, 107], [12, 107]])
    extent = np.float32([lab.shape[1] - 1, lab.shape[0] - 1])
    mapping = cv2.getPerspectiveTransform(target, quad)
    corners = cv2.perspectiveTransform(np.float32([[[4, 4], [115, 4], [115, 115], [4, 115]]]), mapping)[0]
    if np.any((corners < 0) | (corners > extent)):
        return False
    patch = cv2.warpPerspective(lab, mapping, (120, 120), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR).astype(np.float32)
    sides = np.stack([np.rot90(patch, i)[:, 23:97] for i in range(4)])
    outside = sides[:, 5:10]
    backing = np.median(outside, axis=(1, 2))
    # Require one common material outside all four sides, allowing local lighting variation.
    if np.linalg.norm(backing - np.median(backing, axis=0), axis=1).max() > 14:
        return False
    residual = np.linalg.norm(outside - backing[:, None, None], axis=-1)
    noise = np.percentile(residual, 85, axis=(1, 2))
    if np.max(noise) > 9:
        return False
    # A pocket seam departs from the backing for a thin line and immediately returns.
    local = np.median(outside, axis=1)
    departure = np.linalg.norm(sides[:, [14, 16, 19]] - local[:, None], axis=-1)
    if np.any(np.mean(np.min(departure, axis=1) > np.maximum(4., 2 * noise)[:, None], axis=1) < .65):
        return False
    interior = patch[21:99, 21:99]
    spread = np.linalg.norm(interior - np.median(interior, axis=(0, 1)), axis=-1)
    return bool(np.percentile(spread, 50) > 9 and np.percentile(spread, 90) > 20)


def _prints_on_common_backing(
    lab: np.ndarray, native_size: tuple[int, int], settings: Settings, known: list[SegmentationDetection],
) -> list[SegmentationDetection]:
    height, width = lab.shape[:2]
    samples = lab[::max(1, height // 96), ::max(1, width // 96)].reshape(-1, 3)
    bins = (samples // 16).astype(np.int32) @ [256, 16, 1]
    counts = np.bincount(bins)
    backings = []
    prints = []
    for color in np.argsort(counts)[::-1]:
        if len(backings) == 2 or counts[color] < .05 * len(samples):
            break
        tone = np.median(samples[bins == color], axis=0).astype(int)
        if any(np.linalg.norm(tone - other) < 20 for other in backings):
            continue
        backings.append(tone)
        ink = cv2.bitwise_not(cv2.inRange(lab, np.uint8(np.maximum(0, tone - 5)), np.uint8(np.minimum(255, tone + 5))))
        contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not .014 * width * height <= area <= .52 * width * height:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            box = pixel_box_to_normalized(x, y, w, h, width, height)
            if any(_normalized_box_overlap(box, item.bounding_box)[0] > .80 for item in (*known, *prints)):
                continue
            hull = cv2.convexHull(contour)
            approx = cv2.approxPolyDP(hull, .014 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            for seed in (approx, cv2.boxPoints(cv2.minAreaRect(hull))):
                if len(seed) != 4 or not .91 <= area / max(cv2.contourArea(seed), 1.) <= 1.04:
                    continue
                quad = order_quad_cyclic(seed)
                if not _borderless_print_patch(lab, quad):
                    continue
                native = _native_pixel_centers(quad, (width, height), native_size)
                item = _make_detection(box=box, points=native, confidence=.86, image_width=native_size[0],
                                       image_height=native_size[1], settings=settings, source="classical_border_quad",
                                       detector_source=CONTRAST_COMPONENT_SOURCE)
                if item is not None and item.geometry_valid:
                    prints.append(replace(item, mask=item.mask | {"corner_refinement": "local_backing"}))
                break
    return prints


def _find_separated_contrast_prints(
    image: np.ndarray, settings: Settings, *, closed_rims_only: bool = False,
) -> list[SegmentationDetection]:
    height, width = image.shape[:2]
    work = _detection_view(image)
    work_size = work.shape[1::-1]
    stock_offset = 2 * max(width / work_size[0], height / work_size[1])
    area = work_size[0] * work_size[1]
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    rim_prints = _prints_with_closed_rims(work, lab, (width, height), settings)
    rim_prints += _prints_on_common_backing(lab, (width, height), settings, rim_prints)
    if closed_rims_only:
        return rim_prints
    background, _ = _frame_background_lab_model(lab)
    squared_distance = np.zeros(lab.shape[:2], np.float32)
    for index, tone in enumerate(background):
        difference = lab[:, :, index].astype(np.float32) - tone
        np.square(difference, out=difference)
        squared_distance += difference
    threshold = max(12., np.sqrt(np.quantile(squared_distance, .25)) + 9.)
    foreground = np.uint8(squared_distance > threshold**2)
    # Closing these components can bridge the visible album paper between prints.
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        if not .008 * area <= cv2.contourArea(contour) <= .10 * area:
            continue
        seed = cv2.approxPolyDP(contour, .024 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(seed) != 4 or not cv2.isContourConvex(seed):
            continue
        small_seed = order_quad_cyclic(seed)
        seed = _native_pixel_centers(small_seed, work_size, (width, height))
        if (not _component_has_print_stock(image, seed, background, threshold, stock_offset)
                and (work is image or not _component_has_print_stock(work, small_seed, background, threshold))):
            continue
        quad, sides, reasons = refine_print_boundary(image, seed)
        if quad is None or reasons or any(
            side["support"] < .80 or (side["corner_support"] or 0) < .60 for side in sides.values()
        ) or not _component_has_print_stock(image, quad, background, threshold, stock_offset):
            continue
        detection = _make_detection(
            box={}, points=quad, confidence=min(.98, min(side["support"] for side in sides.values())),
            image_width=width, image_height=height, settings=settings,
            source="classical_border_quad", detector_source=CONTRAST_COMPONENT_SOURCE,
        )
        if detection is not None and detection.geometry_valid:
            candidates.append(detection)
    # Keep existing native straight-edge fits where both methods found the print.
    return candidates + [item for item in rim_prints if not any(
        _normalized_box_overlap(item.bounding_box, other.bounding_box)[0] > .85 for other in candidates
    )]


def _find_contour_candidates(image: np.ndarray, min_area_ratio: float, scale: float = 1.) -> list[_ContourCandidate]:
    height, width = image.shape[:2]
    image_area = width * height
    gray = _enhanced_gray(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    candidates: list[_ContourCandidate] = []

    # Faded album photos vary enough that one Canny setting either splits prints
    # by internal detail or misses low-contrast prints entirely.
    passes = [
        ((50, 150), 7, 2),
        ((80, 180), 7, 2),
        ((50, 150), 15, 2),
    ]
    for canny_thresholds, kernel_size, iterations in passes:
        edges = cv2.Canny(blurred, canny_thresholds[0], canny_thresholds[1])
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            candidate = _candidate_from_contour(
                contour,
                width=width,
                height=height,
                image_area=image_area,
                min_area_ratio=min_area_ratio,
                source="edge_contour",
            )
            if candidate is not None:
                candidates.append(candidate)

    candidates.extend(_find_contrast_candidates(image, min_area_ratio, scale))
    if not candidates:
        candidates.extend(_find_line_pair_candidates(image, min_area_ratio))
    return candidates


def _consolidate_candidates(candidates: list[_ContourCandidate]) -> list[_ContourCandidate]:
    candidates = _discard_container_candidates(candidates)
    selected: list[_ContourCandidate] = []
    for candidate in sorted(
        candidates, key=lambda item: item.area_ratio + (0.01 if item.source == "edge_contour" else 0.0), reverse=True
    ):
        keep = True
        for kept in selected:
            iou, overlap_min = _box_overlap_ratio(candidate.box, kept.box)
            if overlap_min > 0.45 or iou > 0.25:
                keep = False
                break
        if keep:
            selected.append(candidate)
    return selected


def _discard_container_candidates(candidates: list[_ContourCandidate]) -> list[_ContourCandidate]:
    filtered: list[_ContourCandidate] = []
    for candidate in candidates:
        distinct_children: list[_ContourCandidate] = []
        for other in sorted(candidates, key=lambda item: item.area_ratio, reverse=True):
            if other is candidate or other.area_ratio >= candidate.area_ratio * 0.75:
                continue
            if not _mostly_inside(other.box, candidate.box):
                continue
            if any(_box_overlap_ratio(other.box, child.box)[1] > 0.55 for child in distinct_children):
                continue
            distinct_children.append(other)

        child_area_ratio = sum(_box_area(child.box) for child in distinct_children) / max(1, _box_area(candidate.box))
        if candidate.area_ratio > 0.18 and len(distinct_children) >= 3 and child_area_ratio > 0.35:
            continue
        if candidate.area_ratio > 0.24 and len(distinct_children) >= 2 and child_area_ratio > 0.28:
            continue
        filtered.append(candidate)
    return filtered


def _normalized_box_area(box: dict[str, float]) -> float:
    return max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])


def _normalized_box_overlap(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, float, float]:
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])
    if right <= left or bottom <= top:
        return 0.0, 0.0, 0.0, 0.0
    intersection = (right - left) * (bottom - top)
    area_a = _normalized_box_area(a)
    area_b = _normalized_box_area(b)
    union = area_a + area_b - intersection
    return (
        intersection / union if union > 0 else 0.0,
        intersection / min(area_a, area_b) if min(area_a, area_b) > 0 else 0.0,
        intersection / area_a if area_a > 0 else 0.0,
        intersection / area_b if area_b > 0 else 0.0,
    )


def _score_value(detection: SegmentationDetection, key: str, default: float = 0.0) -> float:
    scores = detection.mask.get("scores", {}) if detection.mask else {}
    try:
        return float(scores.get(key, default))
    except (TypeError, ValueError):
        return default


def _detection_polygon(detection: SegmentationDetection) -> np.ndarray:
    records = (detection.mask or {}).get("polygon") or []
    try:
        points = np.array([[float(point["x"]), float(point["y"])] for point in records], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        points = np.empty((0, 2), dtype=np.float32)
    if len(points) >= 3 and np.isfinite(points).all():
        return np.clip(points, 0.0, 1.0)
    box = detection.bounding_box
    return np.array(
        [[box["x1"], box["y1"]], [box["x2"], box["y1"]], [box["x2"], box["y2"]], [box["x1"], box["y2"]]],
        dtype=np.float32,
    )


def _boundary_inputs(image: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float], np.ndarray]:
    image = _detection_view(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    # Give printed borders with two Canny responses a narrow scoring tolerance.
    tolerant_edges = cv2.dilate(_edge_support_map(image), np.ones((5, 5), dtype=np.uint8), iterations=1)
    return lab, _frame_background_lab_model(lab), tolerant_edges


def _detection_boundary_evidence(
    detection: SegmentationDetection,
    lab: np.ndarray,
    lab_background: tuple[np.ndarray, float],
    tolerant_edge_map: np.ndarray,
) -> dict[str, float]:
    """Score physical-boundary evidence in the coordinate system of the evidence maps."""
    height, width = lab.shape[:2]
    try:
        polygon = normalized_vertices_to_pixels(_detection_polygon(detection), width, height)
        quad, _ = quad_from_polygon(polygon)
    except (cv2.error, ValueError):
        return {
            "score": 0.0,
            "edge_support": 0.0,
            "border_contrast": 0.0,
            "exterior_background_support": 0.0,
            "rectangularity": 0.0,
        }
    edge_support = _mean_score(_edge_support_scores(tolerant_edge_map, quad))
    border_contrast = _mean_score(_border_contrast_scores(lab, quad))
    exterior_background = _mean_score(_exterior_background_scores(lab, quad, lab_background))
    rectangularity = _rectangularity_score(quad)
    score = 0.35 * edge_support + 0.40 * border_contrast + 0.15 * exterior_background + 0.10 * rectangularity
    return {
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "edge_support": round(edge_support, 4),
        "border_contrast": round(border_contrast, 4),
        "exterior_background_support": round(exterior_background, 4),
        "rectangularity": round(rectangularity, 4),
    }


def _detection_geometry_evidence(detection: SegmentationDetection) -> dict:
    """Expose bounded, source-independent shape evidence for one proposal."""
    polygon = _detection_polygon(detection)
    try:
        quad, quad_method = quad_from_polygon(polygon)
        contour = quad.reshape(-1, 1, 2).astype(np.float32)
        convex = bool(cv2.isContourConvex(contour))
        rectangularity = _rectangularity_score(quad)
        area_ratio = abs(float(cv2.contourArea(contour)))
        quadrilateral_available = True
    except (cv2.error, ValueError):
        quad_method = "unavailable"
        convex = False
        rectangularity = 0.0
        area_ratio = _normalized_box_area(detection.bounding_box)
        quadrilateral_available = False

    validity = 1.0 if detection.geometry_valid else 0.0
    quad_score = 1.0 if quadrilateral_available and convex else 0.0
    score = 0.50 * validity + 0.30 * rectangularity + 0.20 * quad_score
    return {
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "valid": bool(detection.geometry_valid),
        "aspect_ratio": round(float(detection.aspect_ratio), 4),
        "area_ratio": round(float(np.clip(area_ratio, 0.0, 1.0)), 4),
        "rectangularity": round(float(np.clip(rectangularity, 0.0, 1.0)), 4),
        "quadrilateral_available": quadrilateral_available,
        "convex": convex,
        "quad_method": quad_method,
        "review_reasons": list(detection.review_reasons),
    }


def _model_set_risk_reasons(
    detections: list[SegmentationDetection],
    settings: Settings,
    evidence: dict[int, dict[str, float]],
) -> list[str]:
    if not detections:
        return ["MODEL_SET_EMPTY"]
    confident_set = any(
        detection.geometry_valid and detection.mask.get("source") == "yolo_seg_mask"
        and detection.confidence > min(0.98, float(settings.yolo_confidence_threshold) + 0.05)
        and evidence[index]["score"] >= 0.42
        for index, detection in enumerate(detections)
    )
    reasons: list[str] = []
    for index, detection in enumerate(detections):
        source = str((detection.mask or {}).get("source", ""))
        area_ratio = _score_value(detection, "area_ratio", _normalized_box_area(detection.bounding_box))
        if (confident_set and settings.enable_precise_photo_crops and detection.confidence < 0.42
                and evidence[index]["score"] < 0.42 and area_ratio < _CLASSICAL_MIN_AREA_RATIO):
            continue
        if not detection.geometry_valid:
            reasons.append(f"MODEL_GEOMETRY_INVALID:{index}")
        if source != "yolo_seg_mask":
            reasons.append(f"MODEL_MASK_UNAVAILABLE:{index}")
        if area_ratio > 0.62:
            reasons.append(f"MODEL_PAGE_CONTAINER_RISK:{index}")
        if detection.confidence <= min(0.98, float(settings.yolo_confidence_threshold) + 0.05):
            reasons.append(f"MODEL_CONFIDENCE_MARGIN_LOW:{index}")
        if evidence[index]["score"] < 0.42:
            reasons.append(f"MODEL_BOUNDARY_EVIDENCE_WEAK:{index}")
    return list(dict.fromkeys(reasons))


def _cross_source_same_instance(
    first: SegmentationDetection,
    second: SegmentationDetection,
) -> tuple[bool, dict[str, float]]:
    box_iou, box_overlap_min, _, _ = _normalized_box_overlap(first.bounding_box, second.bounding_box)
    if box_iou < 0.45 and box_overlap_min < 0.70:
        return False, {"box_iou": box_iou, "polygon_iou": 0.0}
    overlap = normalized_polygon_overlap(_detection_polygon(first), _detection_polygon(second))
    same = (
        overlap.iou >= 0.82
        or (overlap.iou >= 0.62 and box_iou >= 0.72)
        or (min(overlap.first_containment, overlap.second_containment) >= 0.82 and box_overlap_min >= 0.88)
    )
    return same, {
        "box_iou": round(box_iou, 4),
        "polygon_iou": round(overlap.iou, 4),
        "first_containment": round(overlap.first_containment, 4),
        "second_containment": round(overlap.second_containment, 4),
    }


def _fusion_score(detection: SegmentationDetection, boundary: dict[str, float]) -> float:
    geometry_score = 1.0 if detection.geometry_valid else 0.0
    return round(0.62 * boundary["score"] + 0.28 * detection.confidence + 0.10 * geometry_score, 4)


def fuse_candidate_evidence(
    image: np.ndarray,
    model_detections: list[SegmentationDetection],
    classical_detections: list[SegmentationDetection],
    *,
    model_evidence: dict[int, dict[str, float]] | None = None,
    inputs: tuple[np.ndarray, tuple[np.ndarray, float], np.ndarray] | None = None,
) -> tuple[list[SegmentationDetection], dict]:
    """Fuse proposal sources after assessment, preserving real overlapping instances."""
    records: list[dict] = []
    for family, detections in (("model", model_detections), ("classical", classical_detections)):
        for index, detection in enumerate(detections):
            if family == "model" and model_evidence is not None:
                boundary = model_evidence[index]
            else:
                if inputs is None:
                    inputs = _boundary_inputs(image)
                boundary = _detection_boundary_evidence(detection, *inputs)
            geometry = _detection_geometry_evidence(detection)
            records.append(
                {
                    "family": family,
                    "detection": detection,
                    "boundary": boundary,
                    "geometry": geometry,
                    "score": _fusion_score(detection, boundary),
                }
            )

    clusters: list[list[dict]] = []
    cluster_matches: list[list[dict[str, float]]] = []
    for record in records:
        matched_cluster = None
        matched_details: dict[str, float] | None = None
        for cluster_index, cluster in enumerate(clusters):
            for existing in cluster:
                # Never collapse two proposals from the same detector family:
                # overlapping physical prints are legitimate instances.
                if existing["family"] == record["family"]:
                    continue
                same, details = _cross_source_same_instance(existing["detection"], record["detection"])
                if same:
                    matched_cluster = cluster_index
                    matched_details = details
                    break
            if matched_cluster is not None:
                break
        if matched_cluster is None:
            clusters.append([record])
            cluster_matches.append([])
        else:
            clusters[matched_cluster].append(record)
            if matched_details is not None:
                cluster_matches[matched_cluster].append(matched_details)

    selected: list[SegmentationDetection] = []
    cluster_metadata: list[dict] = []
    replacements = 0
    model_records = [r for r in records if r["family"] == "model"]
    model_polys = [_detection_polygon(r["detection"]) for r in model_records]
    for cluster_index, cluster in enumerate(clusters):
        ranked = sorted(
            cluster,
            key=lambda item: (item["score"], item["boundary"]["score"], item["detection"].confidence),
            reverse=True,
        )
        winner = ranked[0]
        model_alternatives = [item for item in cluster if item["family"] == "model"]
        # Suppress spurious unmatched classical fallback blobs (slanted triangles or
        # low-evidence contrast spills that overlap much stronger model detections).
        if winner["family"] == "classical" and not model_alternatives and model_records:
            rect_score = float(winner["geometry"].get("rectangularity", 1.0))
            b_score = float(winner["boundary"].get("score", 0.0))
            e_support = float(winner["boundary"].get("edge_support", 0.0))
            c_poly = _detection_polygon(winner["detection"])
            spurious_overlap = False
            if rect_score < 0.72:
                spurious_overlap = any(
                    max(
                        normalized_polygon_overlap(c_poly, m_poly).first_containment,
                        normalized_polygon_overlap(c_poly, m_poly).second_containment,
                    ) >= 0.25
                    for m_poly in model_polys
                )
            else:
                for m_rec, m_poly in zip(model_records, model_polys, strict=True):
                    if m_rec["detection"].confidence < 0.65:
                        continue
                    ov = normalized_polygon_overlap(c_poly, m_poly)
                    # A classical sub-blob mostly contained inside a confident, boundary-confirmed
                    # model detection is an internal scene segment (e.g. sea/wall), not a second photo.
                    # Never suppress when the model box has weak boundary evidence (where classical
                    # fallback is rescuing an oversized risky model mask).
                    if (
                        m_rec["detection"].confidence >= 0.70
                        and m_rec["boundary"]["score"] >= 0.65
                        and m_rec["boundary"]["score"] >= b_score - 0.08
                        and ov.first_containment >= 0.72
                    ):
                        spurious_overlap = True
                        break
                    if (
                        (b_score < 0.56 or e_support < 0.20)
                        and m_rec["boundary"]["score"] > b_score + 0.12
                        and max(ov.first_containment, ov.second_containment) >= 0.35
                    ):
                        spurious_overlap = True
                        break
            if spurious_overlap:
                continue
        if winner["family"] == "classical" and model_alternatives:
            replacements += 1
        reason = "single_source_proposal"
        if len(cluster) > 1:
            runner_up = ranked[1]
            reason = (
                "higher_boundary_evidence"
                if winner["boundary"]["score"] > runner_up["boundary"]["score"] + 0.04
                else "higher_fused_evidence"
            )
        provenance = {
            "cluster_id": cluster_index,
            "decision": "selected",
            "selection_reason": reason,
            "selected_family": winner["family"],
            "selected_score": winner["score"],
            "boundary_evidence": winner["boundary"],
            "proposal_count": len(cluster),
            "proposal_families": sorted({item["family"] for item in cluster}),
        }
        winner_detection = winner["detection"]
        selected.append(
            replace(
                winner_detection,
                mask={
                    **(winner_detection.mask or {}),
                    "evidence_schema": "segmentation_detection_evidence_v1",
                    "boundary_evidence": winner["boundary"],
                    "geometry_evidence": winner["geometry"],
                    "fusion": provenance,
                },
            )
        )
        cluster_metadata.append(
            {
                **provenance,
                "matches": cluster_matches[cluster_index],
                "alternatives": [
                    {
                        "family": item["family"],
                        "detector_source": (item["detection"].mask or {}).get("detector_source"),
                        "confidence": item["detection"].confidence,
                        "boundary_score": item["boundary"]["score"],
                        "fusion_score": item["score"],
                    }
                    for item in ranked
                ],
            }
        )

    selected.sort(key=lambda detection: (detection.bounding_box["y1"], detection.bounding_box["x1"]))
    return selected, {
        "strategy": "mask_aware_staged_evidence_v1",
        "model_proposals": len(model_detections),
        "classical_proposals": len(classical_detections),
        "selected_instances": len(selected),
        "model_hypotheses_replaced": replacements,
        "clusters": cluster_metadata,
    }


def _distinct_nested_children(
    parent_index: int, detections: list[SegmentationDetection], areas: list[float]
) -> list[int]:
    parent = detections[parent_index]
    children: list[int] = []
    for index, detection in enumerate(detections):
        if index == parent_index or areas[index] >= areas[parent_index] * 0.72:
            continue
        _, _, child_inside_parent, _ = _normalized_box_overlap(detection.bounding_box, parent.bounding_box)
        if child_inside_parent < 0.82:
            continue
        if any(
            _normalized_box_overlap(detection.bounding_box, detections[child].bounding_box)[1] > 0.55
            for child in children
        ):
            continue
        children.append(index)
    return children


def _is_photo_like_parent(detection: SegmentationDetection) -> bool:
    area_ratio = _score_value(detection, "area_ratio", _normalized_box_area(detection.bounding_box))
    outline_sides = _score_value(detection, "outline_supported_sides")
    exterior_sides = _score_value(detection, "exterior_background_sides")
    return area_ratio <= 0.62 and (outline_sides >= 3 or exterior_sides >= 2 or detection.confidence >= 0.56)


def _filter_nested_classical_detections(
    detections: list[SegmentationDetection],
) -> tuple[list[SegmentationDetection], dict[str, int]]:
    if len(detections) < 2:
        return detections, {}

    rejected: dict[int, str] = {}
    areas = [_normalized_box_area(detection.bounding_box) for detection in detections]

    for index, detection in enumerate(detections):
        children = _distinct_nested_children(index, detections, areas)
        child_area_ratio = sum(areas[child] for child in children) / max(areas[index], 1e-9)
        if areas[index] > 0.18 and len(children) >= 2 and child_area_ratio > 0.24:
            rejected[index] = "container_detection_with_multiple_photo_regions"

    for index, detection in enumerate(detections):
        if index in rejected:
            continue
        for parent_index, parent in enumerate(detections):
            if parent_index == index or parent_index in rejected or areas[index] >= areas[parent_index] * 0.78:
                continue
            if not _is_photo_like_parent(parent):
                continue
            _, overlap_min, child_inside_parent, _ = _normalized_box_overlap(
                detection.bounding_box, parent.bounding_box
            )
            if child_inside_parent < 0.72 and overlap_min < 0.86:
                continue
            child_area_fraction = areas[index] / max(areas[parent_index], 1e-9)
            parent_outline = _score_value(parent, "outline_supported_sides")
            child_outline = _score_value(detection, "outline_supported_sides")
            child_exterior_sides = _score_value(detection, "exterior_background_sides")
            parent_is_at_least_as_plausible = (
                parent.confidence >= detection.confidence - 0.15 or parent_outline >= child_outline
            )
            if child_area_fraction < 0.78 and (parent_is_at_least_as_plausible or child_exterior_sides <= 1):
                rejected[index] = "partial_photo_inside_larger_candidate"
                break

    rejection_counts: dict[str, int] = {}
    for reason in rejected.values():
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
    return [detection for index, detection in enumerate(detections) if index not in rejected], rejection_counts


def select_candidate_set(detections: list[SegmentationDetection]) -> tuple[list[SegmentationDetection], dict[str, int]]:
    """Perform duplicate suppression only after every proposal was assessed.

    This intentionally differs from the historical contour-area-first NMS:
    a large page/container can no longer suppress a smaller valid print before
    it has a chance to fail the geometry and boundary gates.
    """
    filtered, rejected = _filter_nested_classical_detections(detections)
    selected: list[SegmentationDetection] = []
    duplicate_count = 0
    for candidate in sorted(filtered, key=lambda item: item.confidence, reverse=True):
        if any(_normalized_box_overlap(candidate.bounding_box, kept.bounding_box)[0] > 0.82 for kept in selected):
            duplicate_count += 1
            continue
        selected.append(candidate)
    if duplicate_count:
        rejected["near_duplicate_after_scoring"] = duplicate_count
    return selected, rejected


def detect_photos_classical(
    image: np.ndarray, *, min_area_ratio: float = _CLASSICAL_MIN_AREA_RATIO,
    max_line_refinement_pixels: int | None = None,
) -> SegmentationResult:
    started = perf_counter()
    native_height, native_width = image.shape[:2]
    image = _detection_view(image)
    height, width = image.shape[:2]
    area_gain = (width / native_width) * (height / native_height)
    if max_line_refinement_pixels is not None:
        max_line_refinement_pixels = int(max_line_refinement_pixels * area_gain)
    image_area = width * height
    edge_map = _edge_support_map(image)
    # Do not consolidate by area before candidate assessment.  Containers are
    # frequently larger than the true prints and used to erase them here.
    filtered_contours = _find_contour_candidates(image, min_area_ratio, area_gain ** .5)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab_background = _frame_background_lab_model(lab)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    detections: list[SegmentationDetection] = []
    source_counts: dict[str, int] = {}
    rejected_counts: dict[str, int] = {}
    line_cache: dict[tuple[int, int, int, int], np.ndarray | None] = {}
    line_pixels = 0
    unrefined_candidates = 0
    line_pad = 2 * int(max(12, min(width, height) * 0.025))
    for candidate in filtered_contours:
        polygon_points, polygon_source = _quadrilateral_from_contour(candidate.contour)
        _, _, candidate_width, candidate_height = candidate.box
        candidate_pixels = (candidate_width + line_pad) * (candidate_height + line_pad)
        refined_by_lines = False
        if max_line_refinement_pixels is None or line_pixels + candidate_pixels <= max_line_refinement_pixels:
            polygon_points, refined_by_lines = _refine_quadrilateral_with_lines(image, polygon_points, line_cache)
            line_pixels += candidate_pixels
        else:
            unrefined_candidates += 1
        polygon_points = _clamp_points(polygon_points, width, height)
        native_points = _native_pixel_centers(polygon_points, (width, height), (native_width, native_height))
        x, y, w, h = cv2.boundingRect(native_points.astype(np.int32))
        contour_width, contour_height = _quadrilateral_geometry_dimensions(native_points, w, h)
        quality = evaluate_segmentation_geometry(
            contour_width,
            contour_height,
            min_aspect_ratio=0.5,
            max_aspect_ratio=3.0,
        )
        quad_area_ratio = cv2.contourArea(polygon_points.reshape(-1, 1, 2)) / image_area
        assessment = _assess_candidate(
            lab,
            edge_map,
            lab_background,
            laplacian,
            polygon_points,
            area_ratio=max(candidate.area_ratio, quad_area_ratio),
            polygon_source=polygon_source,
            detector_source=candidate.source,
            refined_by_lines=refined_by_lines,
        )
        source_counts[candidate.source] = source_counts.get(candidate.source, 0) + 1
        if assessment.rejected or not quality.geometry_valid:
            for reason in assessment.rejection_reasons:
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            for reason in quality.review_reasons:
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            continue
        detections.append(
            SegmentationDetection(
                bounding_box=pixel_box_to_normalized(x, y, w, h, native_width, native_height),
                mask={
                    "polygon": _normalized_polygon(native_points, native_width, native_height),
                    "source": polygon_source,
                    "detector_source": candidate.source,
                    "corner_refinement": "line_segments" if refined_by_lines else "contour",
                    "scores": {
                        "edge_support": round(assessment.edge_support, 3),
                        "border_contrast": round(assessment.border_contrast, 3),
                        "area_ratio": round(float(assessment.area_ratio), 4),
                        "rectangularity": round(assessment.rectangularity, 3),
                        "interior_texture": round(assessment.interior_texture, 3),
                        "edge_supported_sides": float(assessment.edge_supported_sides),
                        "outline_supported_sides": float(assessment.outline_supported_sides),
                        "exterior_background_support": round(assessment.exterior_background_support, 3),
                        "exterior_background_sides": float(assessment.exterior_background_sides),
                    },
                },
                confidence=assessment.confidence,
                aspect_ratio=quality.aspect_ratio,
                geometry_valid=quality.geometry_valid,
                review_reasons=quality.review_reasons,
            )
        )

    detections, nested_rejections = select_candidate_set(detections)
    for reason, count in nested_rejections.items():
        rejected_counts[reason] = rejected_counts.get(reason, 0) + count
    detections.sort(key=lambda detection: (detection.bounding_box["y1"], detection.bounding_box["x1"]))
    classical_time_ms = round((perf_counter() - started) * 1000, 2)
    return SegmentationResult(
        detections=detections,
        metadata={
            "model": "classical_hybrid_quad",
            "classical_time_ms": classical_time_ms,
            # Compatibility for callers that historically treated any
            # detector runtime as inference time. New code should consume the
            # explicit classical/model component fields instead.
            "inference_time_ms": classical_time_ms,
            "fallback_used": True,
            "candidate_sources": source_counts,
            "rejected_candidates": rejected_counts,
            "line_refinement_skipped": unrefined_candidates,
        },
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _find_proto_output(outputs: list[np.ndarray]) -> np.ndarray | None:
    for output in outputs:
        array = np.asarray(output)
        if array.ndim != 4:
            continue
        if array.shape[0] == 1:
            array = array[0]
        if array.ndim != 3:
            continue
        if array.shape[-1] <= 64 and array.shape[-1] <= min(array.shape[0], array.shape[1]):
            return array.transpose(2, 0, 1).astype(np.float32)
        if array.shape[0] <= 64:
            return array.astype(np.float32)
        if array.shape[0] <= 256 and array.shape[0] <= min(array.shape[1], array.shape[2]):
            return array.astype(np.float32)
    return None


def _prediction_rows(outputs: list[np.ndarray]) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    for output in outputs:
        array = np.asarray(output)
        if array.ndim == 4:
            continue
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            continue
        if array.shape[0] <= 256 and array.shape[1] > 256 and array.shape[1] > array.shape[0]:
            array = array.T
        if array.shape[-1] >= 5:
            rows.append(array.astype(np.float32))
    return rows


def _clip_normalized_box(box: dict[str, float]) -> dict[str, float] | None:
    clipped = {
        "x1": max(0.0, min(1.0, box["x1"])),
        "y1": max(0.0, min(1.0, box["y1"])),
        "x2": max(0.0, min(1.0, box["x2"])),
        "y2": max(0.0, min(1.0, box["y2"])),
    }
    if clipped["x2"] <= clipped["x1"] or clipped["y2"] <= clipped["y1"]:
        return None
    return clipped


def _normalize_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    transform: _LetterboxTransform,
    native: bool = True,
) -> tuple[dict[str, float], dict[str, float]] | None:
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        input_box = {
            "x1": x1 / transform.input_width,
            "y1": y1 / transform.input_height,
            "x2": x2 / transform.input_width,
            "y2": y2 / transform.input_height,
        }
    else:
        input_box = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    clipped_input_box = _clip_normalized_box(input_box)
    if clipped_input_box is None:
        return None
    source_box = _source_box_from_input_box(clipped_input_box, transform, native=native)
    if source_box is None:
        return None
    return source_box, clipped_input_box


def _normalize_cxcywh(
    cx: float,
    cy: float,
    box_width: float,
    box_height: float,
    *,
    transform: _LetterboxTransform,
    native: bool = True,
) -> tuple[dict[str, float], dict[str, float]] | None:
    x1 = cx - box_width / 2.0
    y1 = cy - box_height / 2.0
    x2 = cx + box_width / 2.0
    y2 = cy + box_height / 2.0
    return _normalize_xyxy(x1, y1, x2, y2, transform=transform, native=native)


def _box_to_points(box: dict[str, float], width: int, height: int, *, native: bool) -> np.ndarray:
    if native:
        x1, y1, x2, y2 = normalized_box_to_pixels(box, width, height)
        x2, y2 = max(x1, x2 - 1), max(y1, y2 - 1)
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return np.array(
        [
            [box["x1"] * width, box["y1"] * height],
            [box["x2"] * width, box["y1"] * height],
            [box["x2"] * width, box["y2"] * height],
            [box["x1"] * width, box["y2"] * height],
        ],
        dtype=np.float32,
    )


def _expand_mask_polygon_to_pixel_edges(points: np.ndarray, mask_width: int, mask_height: int) -> np.ndarray:
    expanded = points.astype(np.float32).copy()
    if expanded.size == 0:
        return expanded
    max_x = float(np.max(expanded[:, 0]))
    max_y = float(np.max(expanded[:, 1]))
    expanded[np.isclose(expanded[:, 0], max_x), 0] = np.minimum(
        mask_width, expanded[np.isclose(expanded[:, 0], max_x), 0] + 1.0
    )
    expanded[np.isclose(expanded[:, 1], max_y), 1] = np.minimum(
        mask_height, expanded[np.isclose(expanded[:, 1], max_y), 1] + 1.0
    )
    return expanded


def _polygon_from_binary_mask(binary_mask: np.ndarray, *, legacy_expansion: bool = False) -> np.ndarray | None:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 8:
        return None
    perimeter = cv2.arcLength(contour, True)
    for epsilon_ratio in (0.004, 0.008, 0.012, 0.02, 0.035, 0.05):
        approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True).reshape(-1, 2)
        if 4 <= len(approx) <= 48:
            break
    else:
        approx = cv2.convexHull(contour).reshape(-1, 2)
        if len(approx) < 4:
            return None
    if legacy_expansion:
        return _expand_mask_polygon_to_pixel_edges(approx, binary_mask.shape[1], binary_mask.shape[0])
    if cv2.isContourConvex(approx):
        native = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        # Preserve inward deficits erased by simplification, within the established silhouette.
        if 4 < len(native) <= 128 and not cv2.isContourConvex(native) and all(
            cv2.pointPolygonTest(approx, tuple(map(float, point)), True) >= -1.0 for point in native
        ):
            return native.astype(np.float32)
    return approx.astype(np.float32)


def _native_mask_roi(logits: np.ndarray, box: dict[str, float], transform: _LetterboxTransform) -> tuple[np.ndarray, int, int]:
    width, height = transform.source_width, transform.source_height
    x1, x2 = (max(0, min(width, int(np.ceil(box[key] * width)))) for key in ("x1", "x2"))
    y1, y2 = (max(0, min(height, int(np.ceil(box[key] * height)))) for key in ("y1", "y2"))
    binary = np.empty((y2 - y1, x2 - x1), dtype=np.uint8)
    if not binary.size:
        return binary, x1, y1
    left, top = int(transform.pad_x), int(transform.pad_y)
    content_width, content_height = transform.resized_width, transform.resized_height
    # Undo the *actual* rounded letterbox before scaling logits to source pixel centres.
    model_logits = cv2.resize(logits, (transform.input_width, transform.input_height), interpolation=cv2.INTER_LINEAR)
    active = model_logits[top : top + content_height, left : left + content_width]
    sx, sy = content_width / width, content_height / height
    # Keep full-resolution float intermediates bounded even for large page-sized proposals.
    tile_size = 2048
    for row in range(0, binary.shape[0], tile_size):
        for column in range(0, binary.shape[1], tile_size):
            tile = binary[row : row + tile_size, column : column + tile_size]
            mapping = np.array(
                [[sx, 0, (x1 + column + 0.5) * sx - 0.5], [0, sy, (y1 + row + 0.5) * sy - 0.5]],
                dtype=np.float64,
            )
            resized = cv2.warpAffine(
                active, mapping, (tile.shape[1], tile.shape[0]),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            tile[:] = resized > 0
    return binary, x1, y1


def _polygon_from_proto_mask(
    proto: np.ndarray,
    coefficients: np.ndarray,
    box: dict[str, float],
    *,
    transform: _LetterboxTransform,
    source_box: dict[str, float],
    native: bool,
) -> np.ndarray | None:
    channels, mask_height, mask_width = proto.shape
    if coefficients.size != channels:
        return None
    logits = np.matmul(coefficients.astype(np.float32), proto.reshape(channels, -1)).reshape(mask_height, mask_width)
    if native:
        binary, x, y = _native_mask_roi(logits, source_box, transform)
        points = _polygon_from_binary_mask(binary) if binary.size else None
        return points + np.array([x, y], dtype=np.float32) if points is not None else None

    input_width, input_height = transform.input_width, transform.input_height
    mask = _sigmoid(logits)
    resized = cv2.resize(mask, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    binary = (resized > 0.5).astype(np.uint8) * 255

    x1 = int(round(box["x1"] * input_width))
    y1 = int(round(box["y1"] * input_height))
    x2 = int(round(box["x2"] * input_width))
    y2 = int(round(box["y2"] * input_height))
    crop_mask = np.zeros_like(binary)
    crop_mask[max(0, y1) : min(input_height, y2), max(0, x1) : min(input_width, x2)] = binary[
        max(0, y1) : min(input_height, y2),
        max(0, x1) : min(input_width, x2),
    ]
    points = _polygon_from_binary_mask(crop_mask, legacy_expansion=True)
    return _model_points_to_source(points, transform) if points is not None else None


def _make_detection(
    *,
    box: dict[str, float],
    points: np.ndarray,
    confidence: float,
    image_width: int,
    image_height: int,
    settings: Settings,
    source: str,
    detector_source: str,
    scores: dict[str, float] | None = None,
) -> SegmentationDetection | None:
    points = _clamp_points(points, image_width, image_height)
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    if w <= 0 or h <= 0:
        return None
    try:
        contour_width, contour_height = _quadrilateral_geometry_dimensions(points, w, h)
    except ValueError:
        # Clipping a mask at the page edge can collapse its four vertices into a triangle.
        return None
    quality = evaluate_segmentation_geometry(
        contour_width,
        contour_height,
        min_aspect_ratio=settings.segmentation_min_aspect_ratio,
        max_aspect_ratio=settings.segmentation_max_aspect_ratio,
    )
    normalized_box = pixel_box_to_normalized(x, y, w, h, image_width, image_height)
    clipped_box = _clip_normalized_box(normalized_box) or box
    mask_scores = dict(scores or {})
    mask_scores.setdefault(
        "area_ratio", round(float(cv2.contourArea(points.reshape(-1, 1, 2)) / max(1, image_width * image_height)), 4)
    )
    return SegmentationDetection(
        bounding_box=clipped_box,
        mask={
            "polygon": _normalized_polygon(points, image_width, image_height),
            "source": source,
            "detector_source": detector_source,
            "scores": mask_scores,
        },
        confidence=round(float(confidence), 3),
        aspect_ratio=quality.aspect_ratio,
        geometry_valid=quality.geometry_valid,
        review_reasons=quality.review_reasons,
    )


def _proposal_overlap(first: np.ndarray, second: np.ndarray) -> PolygonOverlap:
    if min(np.ptp(first, axis=0).min(), np.ptp(second, axis=0).min()) < .08:
        origin = np.minimum(first.min(axis=0), second.min(axis=0))
        span = np.maximum(first.max(axis=0), second.max(axis=0)) - origin
        if np.all(span > 0):
            first, second = (first - origin) / span, (second - origin) / span
    return normalized_polygon_overlap(first, second)


def _nms_detections(detections: list[SegmentationDetection], threshold: float = 0.80) -> list[SegmentationDetection]:
    """Suppress only mask-level duplicates, not merely overlapping boxes."""
    selected: list[SegmentationDetection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = False
        candidate_polygon = _detection_polygon(detection)
        for kept in selected:
            box_iou, box_overlap_min, _, _ = _normalized_box_overlap(detection.bounding_box, kept.bounding_box)
            if box_iou < 0.35 and box_overlap_min < 0.70:
                continue
            overlap = _proposal_overlap(candidate_polygon, _detection_polygon(kept))
            if overlap.iou > threshold or (
                min(overlap.first_containment, overlap.second_containment) > 0.92 and box_overlap_min > 0.92
            ):
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(detection)
    return sorted(selected, key=lambda detection: (detection.bounding_box["y1"], detection.bounding_box["x1"]))


def _parse_simple_box_outputs(
    outputs: list[np.ndarray],
    width: int,
    height: int,
    settings: Settings,
    *,
    input_width: int | None = None,
    input_height: int | None = None,
) -> list[SegmentationDetection]:
    input_width = input_width or width
    input_height = input_height or height
    transform = _build_letterbox_transform(width, height, input_width, input_height)
    proto = _find_proto_output(outputs)
    mask_channels = int(proto.shape[0]) if proto is not None else 0
    native = getattr(settings, "enable_precise_photo_crops", True)
    proposal_threshold = getattr(settings, "yolo_proposal_threshold", settings.yolo_confidence_threshold)
    detections: list[SegmentationDetection] = []
    for array in _prediction_rows(outputs):
        columns = array.shape[-1]
        if columns < 5:
            continue
        has_masks = proto is not None and columns >= 5 + mask_channels
        uses_centers = has_masks or columns > 7
        score_end = columns - mask_channels if has_masks else columns
        class_scores = array[:, 4:score_end] if uses_centers else array[:, 4:5]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(array)), class_ids]
        normalize = _normalize_cxcywh if uses_centers else _normalize_xyxy
        # Registered segmentation models reserve class 0 for photographs.
        accepted = confidences >= proposal_threshold
        if has_masks:
            accepted &= class_ids == 0
        for index in np.flatnonzero(accepted):
            row = array[index]
            normalized_boxes = normalize(*map(float, row[:4]), transform=transform, native=native)
            if normalized_boxes is None:
                continue
            source_box, input_box = normalized_boxes
            source = "yolo_box"
            points = None
            if has_masks:
                source = "yolo_seg_mask"
                points = _polygon_from_proto_mask(
                    proto,
                    row[score_end:],
                    input_box,
                    transform=transform,
                    source_box=source_box,
                    native=native,
                )
            if points is None:
                points = _box_to_points(source_box, width, height, native=native)
                if native:
                    source = "yolo_box"
            detection = _make_detection(
                box=source_box,
                points=points,
                confidence=float(confidences[index]),
                image_width=width,
                image_height=height,
                settings=settings,
                source=source,
                detector_source="yolo_onnx",
                scores={"mask_channels": float(mask_channels)} if mask_channels else None,
            )
            if detection is not None:
                detections.append(detection)
    return _nms_detections(detections)


def _tile_detections_on_page(
    detections: list[SegmentationDetection], bounds: tuple[int, int, int, int],
    width: int, height: int, *, min_confidence: float = .60,
) -> list[SegmentationDetection]:
    left, top, right, bottom = bounds
    scale = np.array([right - left - 1, bottom - top - 1])
    page_scale = np.array([width - 1, height - 1])
    clearance = max(3, round(.015 * min(width, height)))
    mapped = []
    for detection in detections:
        if detection.mask.get("source") != "yolo_seg_mask" or detection.confidence < min_confidence or not detection.geometry_valid:
            continue
        points = _detection_polygon(detection) * scale
        lower, upper = points.min(axis=0), points.max(axis=0)
        if ((left > 0 and lower[0] < clearance) or (top > 0 and lower[1] < clearance)
                or (right < width and scale[0] - upper[0] < clearance)
                or (bottom < height and scale[1] - upper[1] < clearance)):
            continue
        page_points = points + [left, top]
        polygon = _normalized_polygon(page_points, width, height)
        low, high = page_points.min(axis=0) / page_scale, page_points.max(axis=0) / page_scale
        box = {"x1": float(low[0]), "y1": float(low[1]), "x2": float(high[0]), "y2": float(high[1])}
        scores = (detection.mask.get("scores") or {}) | {
            "area_ratio": cv2.contourArea(page_points.astype(np.float32)) / (width * height),
        }
        mapped.append(replace(detection, bounding_box=box, mask=detection.mask | {
            "polygon": polygon, "scores": scores, "detector_source": "yolo_onnx_tiled",
        }))
    return mapped


def _recover_gap_print(
    prepared: np.ndarray, source: np.ndarray, detections: list[SegmentationDetection],
    infer: Callable[[np.ndarray], list[SegmentationDetection]], settings: Settings,
) -> SegmentationDetection | None:
    if not 4 <= len(detections) <= 10 or any(d.mask.get("source") != "yolo_seg_mask" for d in detections):
        return None
    height, width = prepared.shape[:2]
    extent = np.float32([width - 1, height - 1])
    polygons = [_detection_polygon(d) * extent for d in detections]
    for outline, gap in measured_gap_prints(source, polygons):
        area = cv2.contourArea(outline)
        if any(cv2.intersectConvexConvex(outline, cv2.convexHull(p))[0] > .04 * area for p in polygons):
            continue
        # A whole-page layout is only a search prior. Require the segmentation
        # model to recognize the independently measured stock in a closer view.
        padded = gap.mean(axis=0) + 1.6 * (gap - gap.mean(axis=0))
        left, top = np.maximum(0, np.floor(padded.min(axis=0)).astype(int))
        right, bottom = np.minimum([width, height], np.ceil(padded.max(axis=0)).astype(int) + 1)
        roi = prepared[top:bottom, left:right]
        local_outline = (outline - [left, top]) / (np.array(roi.shape[1::-1]) - 1)
        matching = [
            d for d in infer(roi) if d.geometry_valid and d.mask.get("source") == "yolo_seg_mask"
            and normalized_polygon_overlap(_detection_polygon(d), local_outline).iou >= .65
        ]
        # Limit this supplemental path to a single zoom per page.
        if len(matching) == 1:
            lower, upper = outline.min(axis=0) / extent, outline.max(axis=0) / extent
            candidate = _make_detection(
                box=dict(zip(("x1", "y1", "x2", "y2"), (*lower, *upper), strict=True)),
                points=outline, confidence=matching[0].confidence,
                image_width=width, image_height=height, settings=settings,
                source="gap_print", detector_source="yolo_onnx_gap",
            )
            if candidate is not None and candidate.geometry_valid:
                return replace(candidate, review_reasons=["PHOTO_COUNT_UNCERTAIN"])
        break
    return None


def _fuse_dense_views(
    views: list[list[SegmentationDetection]], evidence: list[list[dict[str, float]]],
    *, preserve_full_page: bool = False,
) -> list[tuple[SegmentationDetection, dict[str, float]]]:
    detections = [detection for view in views for detection in view]
    polygons = [_detection_polygon(detection) for detection in detections]
    boundaries = [item for view in evidence for item in view]
    view_ids = [index for index, view in enumerate(views) for _ in view]

    @lru_cache(maxsize=16_384)
    def comparison(first: int, second: int) -> tuple[float, bool]:
        box_iou, containment, *_ = _normalized_box_overlap(detections[first].bounding_box, detections[second].bounding_box)
        if box_iou < .35 and containment < .774:
            return box_iou, False
        overlap = _proposal_overlap(polygons[first], polygons[second])
        return box_iou, overlap.iou >= .50 or max(overlap.first_containment, overlap.second_containment) >= .86

    agreements = [{view} for view in view_ids]
    for first, first_view in enumerate(view_ids):
        for second in range(first + 1, len(detections)):
            second_view = view_ids[second]
            if first_view == second_view:
                continue
            box_iou, same = comparison(first, second)
            if same and box_iou >= .60:
                agreements[first].add(second_view)
                agreements[second].add(first_view)
    ranking = sorted(range(len(detections)), key=lambda index: (
        .8 * detections[index].confidence + .2 * boundaries[index]["score"] + .07 * min(3, len(agreements[index]) - 1)
    ), reverse=True)

    def duplicate(first: int, second: int) -> bool:
        if preserve_full_page and view_ids[first] == view_ids[second] == 0:
            return False
        box_iou, same = comparison(min(first, second), max(first, second))
        # Two views that each resolve both overlapping prints support keeping both.
        separate = box_iou < .60 and len(agreements[first] & agreements[second]) >= 2
        return same and not separate

    selected = []
    for index in ranking:
        if view_ids[index] and detections[index].confidence < .60 and len(agreements[index] - {0}) < 2:
            continue
        if any(duplicate(index, kept) for kept in selected):
            continue
        selected.append(index)
    return [(detections[index], boundaries[index]) for index in selected]


def _recover_dense_prints(
    image: np.ndarray, detections: list[SegmentationDetection], model_evidence: dict[int, dict[str, float]],
    infer: Callable[[np.ndarray], list[SegmentationDetection]],
    inputs: tuple[np.ndarray, tuple[np.ndarray, float], np.ndarray], *, model_size: tuple[int, int] | None = None,
) -> tuple[list[SegmentationDetection], dict[int, dict[str, float]], dict]:
    height, width = image.shape[:2]
    grid = 2
    if model_size is not None and detections:
        transform = _build_letterbox_transform(width, height, *model_size)
        predicted_size = np.median([min(
            (item.bounding_box["x2"] - item.bounding_box["x1"]) * transform.resized_width,
            (item.bounding_box["y2"] - item.bounding_box["y1"]) * transform.resized_height,
        ) for item in detections]) / .70
        if predicted_size < 140:
            grid = 3
    side_fraction = .70 if grid == 2 else .52
    tile_width, tile_height = round(side_fraction * width), round(side_fraction * height)
    views = [detections]
    for top in np.linspace(0, height - tile_height, grid).round().astype(int):
        for left in np.linspace(0, width - tile_width, grid).round().astype(int):
            right, bottom = left + tile_width, top + tile_height
            views.append(_tile_detections_on_page(
                infer(image[top:bottom, left:right]), (left, top, right, bottom), width, height,
                min_confidence=.45 if grid == 3 else .60,
            ))
    tile_proposals = sum(len(view) for view in views[1:])
    if not tile_proposals:
        return detections, model_evidence, {"tiles": grid ** 2, "proposals": tile_proposals, "selected": 0}
    evidence = [[model_evidence[index] for index in range(len(detections))]] + [
        [_detection_boundary_evidence(detection, *inputs) for detection in view] for view in views[1:]
    ]
    # Partial tile coverage may improve individual prints, but cannot resolve pairs seen only on the full page.
    winners = _fuse_dense_views(views, evidence, preserve_full_page=tile_proposals < len(detections))
    selected = [item for item, _ in winners]
    selected_evidence = {index: evidence for index, (_, evidence) in enumerate(winners)}
    return selected, selected_evidence, {"tiles": grid ** 2, "proposals": tile_proposals, "selected": sum(
        item.mask.get("detector_source") == "yolo_onnx_tiled" for item in selected
    )}


def _source_side_support(
    source: np.ndarray, points: np.ndarray, min_contrast: float, *, compare_exterior: bool = False,
) -> list[float]:
    try:
        quad, _ = quad_from_polygon(points)
    except ValueError:
        return [0.] * 4
    lengths = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
    offset = max(2., .018 * lengths.min())
    strength = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        offsets = [-2 * offset, -offset, offset, 2 * offset] if compare_exterior else [-offset, offset]
        band = _edge_band(source, start, end, offsets)
        if band is None:
            strength.append(0.)
        elif compare_exterior:
            # A textured album leaf can vary across a proposal without forming a print edge.
            exterior = np.linalg.norm(band[:, 0] - band[:, 1], axis=1)
            transition = np.linalg.norm(band[:, 1] - band[:, 2], axis=1)
            strength.append(float(np.mean(transition > np.maximum(min_contrast, 1.4 * exterior))))
        else:
            strength.append(float(np.mean(np.linalg.norm(band[:, 0] - band[:, 1], axis=1) >= min_contrast)))
    return strength


def _check_mirrored_view(
    source: np.ndarray, detections: list[SegmentationDetection], mirrored: list[SegmentationDetection], settings: Settings,
) -> tuple[list[SegmentationDetection], int]:
    """Keep a repeatable mask or recover an isolated print only when its four sides cross a material boundary."""
    height, width = source.shape[:2]
    selected = detections.copy()
    polygons = [_detection_polygon(item) for item in selected]
    confirmed = 0
    for item in mirrored:
        if (not item.geometry_valid or item.mask.get("source") != "yolo_seg_mask"
                or item.confidence < settings.yolo_confidence_threshold):
            continue
        polygon = _detection_polygon(item).copy()
        polygon[:, 0] = 1. - polygon[:, 0]
        points = normalized_vertices_to_pixels(polygon, width, height)
        if min(_source_side_support(source, points, 14.)) < .70:
            continue
        lower, upper = polygon.min(axis=0), polygon.max(axis=0)
        box = dict(x1=float(lower[0]), y1=float(lower[1]), x2=float(upper[0]), y2=float(upper[1]))
        overlaps = {}
        for i, candidate in enumerate(selected):
            if _normalized_box_overlap(box, candidate.bounding_box)[0] > 0:
                overlap = _proposal_overlap(polygon, polygons[i])
                if max(overlap.first_containment, overlap.second_containment) > .10:
                    overlaps[i] = overlap.iou
        if len(overlaps) == 1:
            i, iou = next(iter(overlaps.items()))
            if i < len(detections) and iou >= .94 and selected[i].mask.get("source") == "yolo_seg_mask":
                selected[i] = replace(selected[i], mask=selected[i].mask | {
                    "mirrored_print_polygon": _normalized_polygon(points, width, height),
                })
                confirmed += 1
        elif not overlaps:
            projected = _make_detection(
                box=box, points=points, confidence=item.confidence, image_width=width, image_height=height,
                settings=settings, source="yolo_seg_mask", detector_source="yolo_onnx_mirrored",
            )
            if projected is not None and projected.geometry_valid:
                selected.append(projected)
                polygons.append(polygon)
    return selected, confirmed


def _project_deskewed_detection(
    detection: SegmentationDetection, view_shape: tuple[int, ...], image_shape: tuple[int, ...],
    inverse: np.ndarray, settings: Settings,
) -> SegmentationDetection | None:
    if detection.mask.get("source") != "yolo_seg_mask":
        return None
    height, width = image_shape[:2]
    points = normalized_vertices_to_pixels(_detection_polygon(detection), view_shape[1], view_shape[0])
    points = cv2.transform(points[None], inverse)[0]
    if np.any(points < -1) or np.any(points > np.array([width, height])):
        return None  # A proposal in the inference padding has no native source pixels.
    scores = {key: value for key, value in detection.mask.get("scores", {}).items() if key != "area_ratio"}
    return _make_detection(
        box=detection.bounding_box, points=points, confidence=detection.confidence,
        image_width=width, image_height=height, settings=settings,
        source="yolo_seg_mask", detector_source="yolo_onnx_deskewed", scores=scores,
    )


def _deskew_retry(
    image: np.ndarray, source: np.ndarray | None, angle: float, initial: list[SegmentationDetection],
    initial_evidence: dict[int, dict[str, float]], inputs: tuple[np.ndarray, tuple[np.ndarray, float], np.ndarray],
    infer: Callable[[np.ndarray], list[SegmentationDetection]], settings: Settings, *, model_size: tuple[int, int],
) -> tuple[list[SegmentationDetection], dict[int, dict[str, float]], dict]:
    from app.pipeline.enhancement import prepare_for_cutout

    view, inverse = deskewed_view(source if source is not None else image, angle)
    if source is not None:
        view, _ = prepare_for_cutout(view)
    rotated = infer(view)
    view_inputs = _boundary_inputs(view)
    rotated_evidence = {index: _detection_boundary_evidence(item, *view_inputs) for index, item in enumerate(rotated)}
    rotated, _, tiles = _recover_dense_prints(view, rotated, rotated_evidence, infer, view_inputs, model_size=model_size)
    del view_inputs

    recovered = []
    for detection in rotated:
        item = _project_deskewed_detection(detection, view.shape, image.shape, inverse, settings)
        if item is not None:
            recovered.append(item)
    evidence = {index: _detection_boundary_evidence(item, *inputs) for index, item in enumerate(recovered)}

    def supported(item: SegmentationDetection, boundary: dict[str, float]) -> bool:
        return (item.geometry_valid and item.mask.get("source") == "yolo_seg_mask"
                and item.confidence >= .60 and boundary["score"] >= .60)

    base_support = sum(supported(item, initial_evidence[i]) for i, item in enumerate(initial))
    small_support = sum(
        supported(item, evidence[i]) and _score_value(item, "area_ratio") < _CLASSICAL_MIN_AREA_RATIO
        for i, item in enumerate(recovered)
    )
    metadata = {"angle_degrees": round(angle, 4), "base_supported": base_support, "small_supported": small_support,
                "view_width": view.shape[1], "view_height": view.shape[0], "tiles": tiles, "selected": False}
    if not tiles["selected"] or small_support < max(16, base_support + 4, 1.20 * base_support):
        return initial, initial_evidence, metadata

    # Keep independently supported full-page detections at places the retry does not cover.
    for index, item in enumerate(initial):
        if supported(item, initial_evidence[index]) and all(
            _normalized_box_overlap(item.bounding_box, candidate.bounding_box)[2] < .25 for candidate in recovered
        ):
            evidence[len(recovered)] = initial_evidence[index]
            recovered.append(item)
    return recovered, evidence, metadata | {"selected": True}


def refine_album_page_result(
    image: np.ndarray, result: SegmentationResult, *, source_image: np.ndarray | None = None,
) -> SegmentationResult:
    polygons = [detection.mask.get("polygon", []) for detection in result.detections]
    mount_rejections, quads = mounted_print_evidence(image, polygons)
    mount_polygons = [_normalized_polygon(order_quad_cyclic(quad), 1, 1) for quad in quads]
    paper_rejections = paper_and_edge_rejection_reasons(image, polygons + mount_polygons, source_image=source_image)
    rejected = {index: reason for index, reason in paper_rejections.items() if index < len(polygons)} | mount_rejections
    if source_image is not None and any(
        item.confidence >= .75 and item.geometry_valid and item.mask.get("source") == "yolo_seg_mask"
        for item in result.detections
    ):
        for index, item in enumerate(result.detections):
            if index not in rejected and item.confidence < .55 and _plain_capture_backing(source_image, item.bounding_box):
                rejected[index] = "plain_capture_backing"

    if source_image is not None:
        # Overlap alone cannot distinguish an offset duplicate from two stacked prints.
        # Use a better-supported perimeter, then inspect the part it does not explain.
        boundaries = [item.mask.get("boundary_evidence") or {} for item in result.detections]
        outlines = [_detection_polygon(item) for item in result.detections]
        anchors = sorted(
            (i for i, item in enumerate(result.detections) if i not in rejected and item.geometry_valid
             and boundaries[i].get("edge_support", 0) >= .55 and boundaries[i].get("border_contrast", 0) >= .55),
            key=lambda i: boundaries[i].get("score", 0), reverse=True,
        )
        for peer in anchors:
            if peer in rejected:
                continue
            for i, item in enumerate(result.detections):
                if i in rejected or boundaries[peer].get("score", 0) < boundaries[i].get("score", 0) + .12:
                    continue
                _, _, coverage, peer_coverage = _normalized_box_overlap(
                    item.bounding_box, result.detections[peer].bounding_box,
                )
                if (coverage >= .18 and peer_coverage >= .20
                        and only_backing_outside_print(source_image, outlines[i], outlines[peer])):
                    rejected[i] = "overlapping_capture_backing"

        peers = [item for i, item in enumerate(result.detections) if i not in rejected and item.geometry_valid
                 and item.confidence >= .75 and (item.mask.get("boundary_evidence", {}).get("score") or 0) >= .58]
        photo_peers = [item for i, item in enumerate(result.detections) if i not in rejected and item.geometry_valid
                       and item.confidence >= .60 and (item.mask.get("boundary_evidence", {}).get("score") or 0) >= .50]
        for index, item in enumerate(result.detections):
            if index in rejected:
                continue
            if peers and _unsupported_single_view(source_image, item, peers):
                rejected[index] = "weak_single_view_proposal"
            elif (item.confidence < .60 and (item.mask.get("boundary_evidence", {}).get("score") or 0) < .44
                  and item.mask.get("detector_source") != "yolo_onnx_tiled"
                  and len(item.mask.get("fusion", {}).get("proposal_families", [])) <= 1
                  and any(_plain_capture_backing(source_image, item.bounding_box, _detection_polygon(peer))
                          for peer in photo_peers)):
                rejected[index] = "plain_capture_backing"

    height, width = image.shape[:2]
    detections = [detection for index, detection in enumerate(result.detections) if index not in rejected]
    for offset, (quad, polygon) in enumerate(zip(quads, mount_polygons, strict=True)):
        if len(polygons) + offset in paper_rejections:
            continue
        left, top = quad.min(axis=0)
        right, bottom = quad.max(axis=0)
        bbox = {"x1": float(left), "y1": float(top), "x2": float(right), "y2": float(bottom)}
        quality = evaluate_segmentation_geometry((right - left) * width, (bottom - top) * height)
        detections.append(
            SegmentationDetection(
                bounding_box=bbox,
                mask={
                    "polygon": polygon,
                    "source": "chromatic_mount_boundary",
                    "detector_source": "chromatic_mount",
                },
                confidence=0.70,
                aspect_ratio=quality.aspect_ratio,
                geometry_valid=quality.geometry_valid,
                review_reasons=[*quality.review_reasons, "chromatic_mount_boundary_needs_review"],
            )
        )
    containers = _page_containers(detections, image)
    nested = _concentric_mounted_prints(source_image, detections, containers) if source_image is not None else {}
    inner_indices = {child for child, _ in nested.values()}
    if not rejected and not quads and not containers and not nested:
        return result
    detections = [
        replace(detection, mask=detection.mask | {"candidate_motif_polygon": nested[index][1]})
        if index in nested and nested[index][1] is not None else detection
        for index, detection in enumerate(detections) if index not in containers and index not in inner_indices
    ]
    detections.sort(key=lambda detection: (detection.bounding_box["y1"], detection.bounding_box["x1"]))
    replacement_count = sum(len(polygons) + offset not in paper_rejections for offset in range(len(quads)))
    metadata = {
        **result.metadata,
        "mount_replacements": replacement_count,
        "page_proposal_rejections": rejected,
        "container_rejections": len(containers),
        "concentric_mount_rejections": sum(motif is not None for _, motif in nested.values()),
        "shared_print_edge_rejections": sum(motif is None for _, motif in nested.values()),
    }
    return SegmentationResult(detections=detections, metadata=metadata)


def _unsupported_single_view(
    image: np.ndarray, item: SegmentationDetection, peers: list[SegmentationDetection],
) -> bool:
    score = item.mask.get("boundary_evidence", {}).get("score") or 0
    if (item.confidence >= .48 or score >= (.44 if item.geometry_valid else .50)
            or len(item.mask.get("fusion", {}).get("proposal_families", [])) > 1
            or item.mask.get("detector_source") == "yolo_onnx_tiled"):
        return False
    polygon = _detection_polygon(item)
    if not any(_normalized_box_overlap(item.bounding_box, peer.bounding_box)[0] == 0
               or _proposal_overlap(polygon, _detection_polygon(peer)).iou == 0 for peer in peers):
        return False
    try:
        seed, _ = quad_from_polygon(normalized_vertices_to_pixels(polygon, *image.shape[1::-1]))
        _, sides, _ = refine_print_boundary(image, seed)
    except (ValueError, cv2.error):
        return False
    return sum((side.get("support") or 0) >= .78 for side in sides.values()) <= 1


def _plain_capture_backing(image: np.ndarray, box: dict[str, float], peer: np.ndarray | None = None) -> bool:
    """Require uniform capture-edge material to continue through both short ends."""
    if box["y1"] <= .006 or box["y2"] >= .994:
        image = image.swapaxes(0, 1)
        if peer is not None:
            peer = peer[:, ::-1]
        left, top, right, bottom = (box[key] for key in ("y1", "x1", "y2", "x2"))
    else:
        left, top, right, bottom = (box[key] for key in ("x1", "y1", "x2", "y2"))
    height, width = image.shape[:2]
    if not (left <= .006 or right >= .994) or not .08 <= right - left <= .22 or not .20 <= bottom - top <= .8:
        return False
    x, y, x2, y2 = normalized_box_to_pixels({"x1": left, "x2": right, "y1": top, "y2": bottom}, width, height)
    w, h = x2 - x, y2 - y
    inset = max(2, round(w * .06))
    end = max(4, round(h * .08))
    if w <= 2 * inset or y < end or y + h + end > height:
        return False
    patch = image[y - end:y + h + end, x + inset:x + w - inset]
    if np.ptp(patch, axis=(0, 1)).max() <= 5:
        return True
    if peer is None:
        return False
    # A rotated print can enter the far edge of an otherwise uninterrupted scanner strip.
    points = normalized_vertices_to_pixels(peer, width, height)
    origin = np.array([x + inset, y - end])
    if np.any(points.max(axis=0) < origin - 12) or np.any(points.min(axis=0) > origin + patch.shape[1::-1] + 12):
        return False
    try:
        seed, _ = quad_from_polygon(points)
        outline, sides, reasons = refine_print_boundary(image, seed, search_radius=12)
    except (ValueError, cv2.error):
        return False
    if (outline is None or set(reasons) - {"PRINT_CORNERS_UNCERTAIN"}
            or len(sides) != 4 or any(side["support"] < .80 for side in sides.values())):
        return False
    outline = np.rint(outline - origin).astype(np.int32)
    occupied = cv2.fillPoly(np.zeros(patch.shape[:2], np.uint8), [outline], 1)
    cv2.polylines(occupied, [outline], True, 1, 3)
    if not 0 < occupied.mean() <= .10:
        return False
    return bool(np.ptp(patch[occupied == 0], axis=0).max() <= 5)


def _shared_print_edges(image: np.ndarray, outer: np.ndarray, inner: np.ndarray) -> bool:
    """A truncated view can share physical edges with a print and have no edge of its own."""
    def distances(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
        edges = np.roll(part, -1, axis=0) - part
        probes = part[:, None] + np.float32([.2, .8])[None, :, None] * edges[:, None]
        return np.array([max(abs(cv2.pointPolygonTest(whole, tuple(map(float, p)), True)) for p in pair)
                         for pair in probes])

    short = np.linalg.norm(np.roll(outer, -1, axis=0) - outer, axis=1).min()
    if (distances(inner, outer) <= .025 * short).sum() < 3:
        return False
    outline, sides, reasons = refine_print_boundary(image, outer)
    if outline is None or reasons or len(sides) != 4 or any(s["support"] < .80 for s in sides.values()):
        return False
    fragment, sides, _ = refine_print_boundary(image, inner)
    if fragment is None or len(sides) != 4:
        return False
    gap = distances(fragment, outline)
    support = np.array([sides[key]["support"] for key in ("top", "right", "bottom", "left")])
    shared = (gap <= 2.5) & (support >= .80)
    free = gap > .06 * short
    if not (shared & np.roll(shared, 2)).any() or not free.any() or np.any(support[free] >= .44):
        return False
    for start, end in zip(fragment[free], np.roll(fragment, -1, axis=0)[free], strict=True):
        band = _edge_band(image, start, end, [-3, 3])
        if band is None or np.percentile(np.linalg.norm(band[:, 0] - band[:, 1], axis=1), 85) > 8:
            return False
    return True


def _concentric_mounted_prints(
    image: np.ndarray, detections: list[SegmentationDetection], rejected: set[int],
) -> dict[int, tuple[int, list[dict[str, float]] | None]]:
    from app.pipeline.print_edges import _backing_color, _stock_ring

    polygons = [_detection_polygon(item) for item in detections]
    areas = [float(cv2.contourArea(polygon)) for polygon in polygons]
    height, width = image.shape[:2]
    matches = {}
    used = set(rejected)
    for index in sorted(range(len(detections)), key=areas.__getitem__, reverse=True):
        if index in used:
            continue
        outer = polygons[index]
        children = []
        for child, inner in enumerate(polygons):
            if child in used or not .32 * areas[index] <= areas[child] <= .85 * areas[index] or child == index:
                continue
            if _normalized_box_overlap(detections[child].bounding_box, detections[index].bounding_box)[2] < .92:
                continue
            if normalized_polygon_overlap(inner, outer).first_containment >= .92:
                children.append(child)
        if len(children) != 1:
            continue
        child = children[0]
        try:
            outer_quad, _ = quad_from_polygon(normalized_vertices_to_pixels(outer, width, height))
            inner_quad, _ = quad_from_polygon(normalized_vertices_to_pixels(polygons[child], width, height))
            if (normalized_polygon_overlap(polygons[child], outer).first_containment >= .97
                    and _shared_print_edges(image, outer_quad, inner_quad)):
                matches[index] = (child, None)
                used.update((index, child))
                continue
            outline, sides, outer_reasons = refine_print_boundary(image, outer_quad, search_radius=12)
            motif, _, inner_reasons = refine_print_boundary(image, inner_quad, search_radius=8)
        except (ValueError, cv2.error):
            continue
        if (outline is None or motif is None or inner_reasons or set(outer_reasons) - {"PRINT_CORNERS_UNCERTAIN"}
                or len(sides) != 4 or any(side["support"] < .80 for side in sides.values())):
            continue
        if (not all(cv2.pointPolygonTest(outline, tuple(map(float, point)), True) > 4 for point in motif)
                or not continuous_motif_rim(image, motif)):
            continue
        if not _stock_ring(image, outline, _backing_color(image)):
            neighbors = [normalized_vertices_to_pixels(p, width, height) for i, p in enumerate(polygons)
                         if i not in (index, child) and i not in rejected]
            substrate = estimate_page_substrate(image, [outline, *neighbors])
            if not rounded_stock_detected(image, outline, list(sides.values()), neighbors, substrate):
                continue
        matches[index] = (child, _normalized_polygon(motif, width, height))
        used.update((index, child))
    return matches


def _page_containers(detections: list[SegmentationDetection], image: np.ndarray) -> set[int]:
    if len(detections) < 3:
        return set()
    polygons = [_detection_polygon(detection) for detection in detections]
    areas = [float(cv2.contourArea(polygon)) for polygon in polygons]
    bounds = [(polygon.min(axis=0), polygon.max(axis=0)) for polygon in polygons]
    credible = []
    for index, (detection, polygon, area) in enumerate(zip(detections, polygons, areas, strict=True)):
        width, height = cv2.minAreaRect(polygon)[1]
        if detection.confidence >= 0.48 and area >= 0.012 and area >= 0.70 * width * height:
            credible.append(index)
    credible.sort(key=areas.__getitem__, reverse=True)

    @lru_cache(maxsize=None)
    def overlap(first: int, second: int):
        return normalized_polygon_overlap(polygons[first], polygons[second])

    rejected = set()
    for index in sorted(range(len(detections)), key=areas.__getitem__):
        area = areas[index]
        lower, upper = bounds[index]
        at_edge = np.any(lower <= 0.035) or np.any(upper >= 0.965)
        boundary = detections[index].mask.get("boundary_evidence", {})
        weak_outline = (
            area >= 0.22
            and detections[index].mask.get("source") == "yolo_seg_mask"
            and boundary.get("score", 1.0) < 0.42
            and boundary.get("edge_support", 1.0) < 0.12
        )
        broad_region = area > 0.40 or (area >= 0.16 and at_edge)
        detector_source = str(detections[index].mask.get("detector_source") or "")
        classical_carrier = (
            area >= 0.14
            and not detector_source.startswith("yolo_onnx")
            and detector_source != "chromatic_mount"
        )
        if not (broad_region or weak_outline or classical_carrier):
            continue
        children = []
        for child in credible:
            if child in rejected or areas[child] >= area * 0.68:
                continue
            child_lower, child_upper = bounds[child]
            intersection = np.maximum(0, np.minimum(upper, child_upper) - np.maximum(lower, child_lower)).prod()
            if intersection < areas[child] * 0.82 or overlap(child, index).first_containment < 0.82:
                continue
            if any(max(overlap(child, other).first_containment, overlap(child, other).second_containment) > 0.35 for other in children):
                continue
            children.append(child)
        if broad_region and len(children) >= 2 and sum(areas[child] for child in children) >= 0.25 * area:
            rejected.add(index)
        elif classical_carrier and len(children) >= 2 and sum(areas[child] for child in children) >= 0.28 * area:
            model_children = [
                child for child in children
                if str(detections[child].mask.get("detector_source") or "").startswith("yolo_onnx")
                and detections[child].confidence >= 0.60
            ]
            if len(model_children) >= 2:
                # Confirm the classical enclosure is not itself a clean single-print perimeter.
                h_img, w_img = image.shape[:2]
                try:
                    seed, _ = quad_from_polygon(normalized_vertices_to_pixels(polygons[index], w_img, h_img))
                    outline, _, reasons = refine_print_boundary(image, seed)
                except (ValueError, cv2.error):
                    outline, reasons = None, ["PRINT_BOUNDARY_UNSUPPORTED"]
                if outline is None or reasons:
                    rejected.add(index)
        elif weak_outline and len(children) == 1:
            child = children[0]
            child_boundary = detections[child].mask.get("boundary_evidence", {})
            if (
                areas[child] >= 0.30 * area
                and child_boundary.get("border_contrast", 0.0) >= 0.52
                and paper_around_nested_print(image, polygons[index], polygons[child])
            ):
                rejected.add(index)
    return rejected


def _refine_album_windows(image: np.ndarray, result: SegmentationResult) -> SegmentationResult:
    leaves = album_window_leaves(image)
    if not leaves:
        return result

    rejected = {}
    for index, detection in enumerate(result.detections):
        polygon = _detection_polygon(detection)
        extents = [normalized_polygon_overlap(polygon, leaf.outline) for leaf in leaves]
        if min(extent.second_containment for extent in extents) >= .68 and sum(
            extent.first_containment for extent in extents
        ) >= .85:
            rejected[index] = "album_spread"
            continue
        for leaf, extent in zip(leaves, extents, strict=True):
            if extent.first_containment < .85:
                continue
            if extent.second_containment >= .70:
                rejected[index] = "empty_album_leaf" if leaf.print_outline is None else "album_leaf"
            elif leaf.print_outline is not None:
                overlap = normalized_polygon_overlap(polygon, leaf.print_outline)
                if max(overlap.first_containment, overlap.second_containment) >= .80:
                    rejected[index] = "replaced_by_visible_album_window"
            elif leaf.decoration is not None:
                overlap = normalized_polygon_overlap(polygon, leaf.decoration)
                if overlap.first_containment >= .70 and overlap.second_containment >= .60:
                    rejected[index] = "empty_album_decoration"
    detections = [detection for index, detection in enumerate(result.detections) if index not in rejected]
    height, width = image.shape[:2]
    for leaf in leaves:
        if leaf.print_outline is None:
            continue
        lower, upper = leaf.print_outline.min(axis=0), leaf.print_outline.max(axis=0)
        extent = (upper - lower) * [width - 1, height - 1]
        quality = evaluate_segmentation_geometry(*extent)
        mask = {
            "polygon": _normalized_polygon(leaf.print_outline, 1, 1),
            "source": ALBUM_WINDOW_SOURCE,
            "detector_source": ALBUM_WINDOW_SOURCE,
        }
        reasons = list(quality.review_reasons)
        if leaf.aperture_quad is not None:
            mask["warp_quad"] = _normalized_polygon(leaf.aperture_quad, 1, 1)
            mask["album_window_occluded"] = True
            reasons.append(ALBUM_WINDOW_OCCLUDED)
        else:
            reasons.append(ALBUM_WINDOW_STOCK_UNCERTAIN)
        detections.append(SegmentationDetection(
            bounding_box={"x1": float(lower[0]), "y1": float(lower[1]), "x2": float(upper[0]), "y2": float(upper[1])},
            mask=mask, confidence=.70, aspect_ratio=quality.aspect_ratio,
            geometry_valid=quality.geometry_valid, review_reasons=reasons,
        ))
    detections.sort(key=lambda detection: (detection.bounding_box["y1"], detection.bounding_box["x1"]))
    return SegmentationResult(detections, {
        **result.metadata, "album_window_rejections": rejected,
        "album_window_detections": sum(leaf.print_outline is not None for leaf in leaves),
    })


def _recover_separated_contrast_prints(
    image: np.ndarray, result: SegmentationResult, settings: Settings, *, closed_rims_only: bool = False,
) -> SegmentationResult:
    candidates = _find_separated_contrast_prints(image, settings, closed_rims_only=closed_rims_only)
    if not candidates:
        return result
    originals = result.detections
    original_polygons = [_detection_polygon(item) for item in originals]
    verified_polygons = [_detection_polygon(item) for item in candidates]
    no_overlap = PolygonOverlap(0., 0., 0.)
    comparisons = [
        [normalized_polygon_overlap(original, verified)
         if _normalized_box_overlap(item.bounding_box, candidate.bounding_box)[0] > 0 else no_overlap
         for candidate, verified in zip(candidates, verified_polygons, strict=True)]
        for item, original in zip(originals, original_polygons, strict=True)
    ]
    matches = [{index for index, overlap in enumerate(row)
                if overlap.first_containment >= .94 and overlap.second_containment >= .70}
               for row in comparisons]
    corroborated = {}
    for old, (item, row) in enumerate(zip(originals, comparisons, strict=True)):
        if item.mask.get("source") != "yolo_seg_mask" or not str(item.mask.get("detector_source")).startswith("yolo_onnx"):
            continue
        agreeing = [j for j, overlap in enumerate(row) if overlap.iou >= .85]
        if len(agreeing) == 1 and sum(other[agreeing[0]].iou >= .50 for other in comparisons) == 1:
            corroborated[old] = replace(item, mask=item.mask | {
                "corroborated_print_polygon": candidates[agreeing[0]].mask["polygon"],
            })
    offsets = [{index for index, overlap in enumerate(row)
                if index not in matches[old] and overlap.iou > .10
                and only_backing_outside_print(image, original_polygons[old], verified_polygons[index])}
               for old, row in enumerate(comparisons)]
    if len(candidates) == 1 and not any(offsets):
        if not corroborated:
            return result
        return SegmentationResult([corroborated.get(i, item) for i, item in enumerate(originals)], result.metadata)
    containers = {}
    height, width = image.shape[:2]
    for index, (item, row) in enumerate(zip(originals, comparisons, strict=True)):
        score = (item.mask.get("boundary_evidence") or {}).get("score", 1.)
        children = {child for child, overlap in enumerate(row) if overlap.second_containment >= .28}
        if matches[index] or len(children) < 2 or sum(row[j].first_containment for j in children) < .24:
            continue
        if only_backing_outside_print(image, original_polygons[index], *(verified_polygons[j] for j in children)):
            containers[index] = children
            continue
        if score >= .55:
            continue
        try:
            seed, _ = quad_from_polygon(normalized_vertices_to_pixels(original_polygons[index], width, height))
            outline, _, reasons = refine_print_boundary(image, seed)
        except (ValueError, cv2.error):
            outline, reasons = None, []
        if outline is None or reasons:
            containers[index] = children

    adopted = {}
    replaced = set()
    for index, candidate in enumerate(candidates):
        duplicates = {old for old, group in enumerate(matches) if index in group}
        shifted = {old for old, group in enumerate(offsets) if index in group}
        if any(comparisons[old][index].second_containment >= .94 or (
            candidate.mask.get("corner_refinement") in ("closed_stock_rim", "local_backing")
            and originals[old].mask.get("source") == "yolo_seg_mask" and originals[old].confidence >= .75
        ) for old in duplicates):
            replaced.update(shifted)
            continue
        if any(row[index].second_containment > .20 for old, row in enumerate(comparisons)
               if old not in duplicates and old not in shifted and old not in containers):
            continue
        adopted[index] = candidate
        replaced.update(duplicates | shifted)
    if not (adopted or replaced or containers or corroborated):
        return result

    # Keep a weak enclosing proposal if the separate prints do not survive the overlap checks.
    for old, children in containers.items():
        represented = [child for child in children if child in adopted
                       or any(child in group and other not in replaced for other, group in enumerate(matches))]
        if len(represented) < 2 or sum(comparisons[old][child].first_containment for child in represented) < .24:
            return result
    kept = [corroborated.get(i, item) for i, item in enumerate(originals) if i not in replaced and i not in containers]
    if adopted:
        inputs = _boundary_inputs(image)
        for candidate in adopted.values():
            kept.append(replace(candidate, mask={**candidate.mask,
                "evidence_schema": "segmentation_detection_evidence_v1",
                "boundary_evidence": _detection_boundary_evidence(candidate, *inputs),
                "geometry_evidence": _detection_geometry_evidence(candidate),
            }))
    kept.sort(key=lambda item: (item.bounding_box["y1"], item.bounding_box["x1"]))
    return SegmentationResult(kept, {**result.metadata, "contrast_components": {
        "verified": len(candidates), "selected": len(adopted),
        "replaced": len(replaced), "containers_removed": len(containers),
    }})


def _shared_source_growth(
    first_raw: np.ndarray, first_measured: np.ndarray, second_raw: np.ndarray, second_measured: np.ndarray,
) -> bool:
    lower = np.maximum(first_measured.min(axis=0), second_measured.min(axis=0))
    upper = np.minimum(first_measured.max(axis=0), second_measured.max(axis=0))
    if np.any(upper - lower < 2):
        return False
    origin = np.floor(lower).astype(int)
    extent = np.ceil(upper).astype(int) - origin + 1

    def raster(points: np.ndarray) -> np.ndarray:
        vertices = np.rint(points - origin).astype(np.int32)
        return cv2.fillPoly(np.zeros(tuple(extent[::-1]), np.uint8), [vertices], 1)

    shared = raster(first_measured) & raster(second_measured) & (1 - (raster(first_raw) | raster(second_raw)))
    # A shared rasterized edge can be one pixel wide. Competing interior
    # extensions need review before assigning the same stock to two prints.
    return bool(cv2.erode(shared, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).any())


def _enclosing_stock_outline(
    image: np.ndarray, proposal: np.ndarray, neighbors: list[np.ndarray], substrate: PageSubstrateModel,
    measured: tuple[np.ndarray, str] | None, regions: list[dict],
) -> tuple[np.ndarray, np.ndarray | None] | None:
    from app.pipeline.perspective import _outer_contour_hypothesis, _PRINT_BOUNDARY_SOURCE
    from app.pipeline.protected_regions import validate_protected_regions

    seed, _ = quad_from_polygon(proposal)
    edges = np.roll(seed, -1, axis=0) - seed
    lengths = np.linalg.norm(edges, axis=1)
    outward = np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    colors = []
    for start, edge in zip(seed, edges, strict=True):
        band = _edge_band(image, start, start + edge, [-3, -5])
        if band is not None:
            tone = np.median(band, axis=(0, 1))
            if (_paper_stock(tone)
                    and np.mean(np.linalg.norm(band - tone, axis=2) <= 13) >= .75):
                colors.append(tone)
    if len(colors) < 2:
        return None
    colors = np.asarray(colors)
    agreement = np.linalg.norm(colors[:, None] - colors, axis=2) <= 13
    group = agreement[np.argmax(agreement.sum(axis=1))]
    if group.sum() < 2:
        return None
    stock = np.median(colors[group], axis=0)
    area = cv2.contourArea(seed)
    height, width = image.shape[:2]

    def encloses(quad: np.ndarray) -> bool:
        return bool(cv2.isContourConvex(quad) and np.all((quad >= 0) & (quad <= [width - 1, height - 1]))
                    and 1.10 * area <= cv2.contourArea(quad) <= 1.95 * area
                    and cv2.intersectConvexConvex(seed, quad)[0] >= .97 * area
                    and not any(cv2.intersectConvexConvex(quad, cv2.convexHull(n))[0] > 0 for n in neighbors))

    def verified_stock(quad: np.ndarray) -> bool:
        if not encloses(quad):
            return False
        if regions and not validate_protected_regions(quad, regions, width=width, height=height)["passed"]:
            return False
        # A near-diamond can change its canonical first corner as it expands.
        quad = min((np.roll(quad, shift, axis=0) for shift in range(4)), key=lambda q: np.linalg.norm(q - seed))
        lines = np.cross(np.column_stack((quad, np.ones(4))), np.column_stack((np.roll(quad, -1, axis=0), np.ones(4))))
        rims = [_observe_print_rim(image, a, b, line, minimum_transition=5, substrate=substrate, neighbor_polygons=neighbors)
                for a, b, line in zip(seed, np.roll(seed, -1, axis=0), lines, strict=True)]
        return (sum(rim is not None and not rim[3] and np.linalg.norm(rim[0] - stock) <= 14 for rim in rims) >= 2
                or sum(rim is not None and rim[2] <= 4.5 and np.linalg.norm(rim[0] - stock) <= 8 for rim in rims) >= 3)

    if measured is not None and measured[1] == _PRINT_BOUNDARY_SOURCE and len(measured[0]) == 4 and verified_stock(measured[0]):
        return measured[0], measured[0]

    # Follow contiguous stock outward. The median over each side ignores narrow captions and corner holders.
    along = seed[:, None] + np.linspace(.1, .9, 64, dtype=np.float32)[None, :, None] * edges[:, None]
    distances = np.linspace(3, max(8., .45 * lengths.min()), 96, dtype=np.float32)
    probes = along[:, :, None] + distances[None, None, :, None] * outward[:, None, None]
    outside = ((np.linalg.norm(sample_lab_float32(image, probes) - stock, axis=3) > 16)
               | np.any((probes < 0) | (probes > [width - 1, height - 1]), axis=3))
    ends = outside[:, :, :-1] & outside[:, :, 1:]
    shifts = np.zeros(4, np.float32)
    for i, side in enumerate(ends):
        traced = side.any(axis=1)
        if traced.mean() >= .60:
            shifts[i] = np.median(distances[side[traced].argmax(axis=1)])
    if np.count_nonzero(shifts > 4.5) < 2:
        return None
    starts = seed + shifts[:, None] * outward
    lines = np.cross(np.column_stack((starts, np.ones(4))), np.column_stack((starts + edges, np.ones(4))))
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    hypothesis = (corners[:, :2] / corners[:, 2:]).astype(np.float32)

    def hypotheses():
        yield seed  # Native fitting can already follow the model's four sides across the rim.
        if encloses(hypothesis):
            yield hypothesis
        contour = _outer_contour_hypothesis(image, seed)
        if contour is not None and encloses(contour):
            yield contour

    for candidate in hypotheses():
        outline, sides, reasons = refine_print_boundary(image, candidate, neighbor_polygons=neighbors, substrate=substrate)
        if outline is None or len(sides) != 4 or set(reasons) - {"PRINT_CORNERS_UNCERTAIN"}:
            continue
        is_rounded, rounded_outline = rounded_stock_geometry(image, outline, list(sides.values()), neighbors, substrate)
        if reasons and not is_rounded:
            continue
        if verified_stock(outline):
            if rounded_outline is not None and regions and not validate_protected_regions(
                rounded_outline, regions, width=width, height=height,
            )["passed"]:
                rounded_outline = None
            visible = None
            if measured is None or cv2.contourArea(measured[0]) < 0.88 * cv2.contourArea(outline):
                visible = rounded_outline if rounded_outline is not None else outline
            return outline, visible
    return None


def _refine_source_contours(
    image: np.ndarray, result: SegmentationResult, settings: Settings, protected_regions: list[dict] | None,
) -> SegmentationResult:
    from app.pipeline.edge_ownership import cache_peer_optical_edges
    from app.pipeline.perspective import _PRINT_BOUNDARY_SOURCE, apply_refined_visibility, measure_detected_visibility
    from app.pipeline.protected_regions import detect_protected_regions

    height, width = image.shape[:2]
    regions = [] if not settings.enable_protected_region_guard else protected_regions
    if regions is None:
        regions = detect_protected_regions(image) if result.detections else []
    originals = [normalized_vertices_to_pixels(_detection_polygon(item), width, height) for item in result.detections]
    substrate = estimate_page_substrate(image, originals) if originals else None
    candidates = {}
    enclosing = {}
    with cache_peer_optical_edges(image, substrate):
        for index, (item, own) in enumerate(zip(result.detections, originals, strict=True)):
            if item.mask.get("detector_source") == CONTRAST_COMPONENT_SOURCE or item.mask.get("transformer_selected_polygon"):
                continue
            neighbors = [other for i, other in enumerate(originals) if i != index]
            measured = measure_detected_visibility(
                image, item.mask, own, neighbors, regions,
                geometry_valid=item.geometry_valid, protect_regions=settings.enable_protected_region_guard,
                enable_classical_retry=settings.enable_classical_segmentation_fallback,
                page_substrate=substrate,
            )
            if measured is not None:
                candidates[index] = measured
        if settings.enable_classical_segmentation_fallback:
            for index, (item, own) in enumerate(zip(result.detections, originals, strict=True)):
                if (item.mask.get("detector_source") == CONTRAST_COMPONENT_SOURCE or item.mask.get("transformer_selected_polygon")
                        or not item.geometry_valid or item.confidence <= .75
                        or item.mask.get("source") != "yolo_seg_mask" or item.mask.get("warp_quad")):
                    continue
                enclosing_neighbors = [
                    candidates[i][0] if i in candidates else other
                    for i, other in enumerate(originals) if i != index
                ]
                measured = candidates.get(index)
                try:
                    rescued = _enclosing_stock_outline(image, own, enclosing_neighbors, substrate, measured, regions)
                except (ValueError, cv2.error):
                    rescued = None
                if rescued is not None:
                    outline, visible = rescued
                    outer = _make_detection(
                        box=item.bounding_box, points=outline, confidence=item.confidence,
                        image_width=width, image_height=height, settings=settings,
                        source=item.mask["source"], detector_source=item.mask.get("detector_source", "yolo_onnx"),
                    )
                    if outer is not None and outer.geometry_valid:
                        if visible is not None:
                            candidates[index] = visible, _PRINT_BOUNDARY_SOURCE
                        enclosing[index] = outer
    conflicts = set()
    for (i, (first, _)), (j, (second, _)) in combinations(candidates.items(), 2):
        if _shared_source_growth(originals[i], first, originals[j], second):
            conflicts.update((i, j))
    updated = result.detections.copy()
    for index, (outline, source) in candidates.items():
        item = updated[index]
        if index in conflicts:
            updated[index] = replace(item, review_reasons=[*item.review_reasons, "IMAGE_VISIBILITY_UNCERTAIN"])
        else:
            if index in enclosing:
                outer = enclosing[index]
                seed, _ = quad_from_polygon(originals[index])
                motif, _, reasons = refine_print_boundary(image, seed, search_radius=8)
                if motif is not None and not reasons and continuous_motif_rim(image, motif):
                    # Only an uninterrupted motif rim permits changing the cropper's seed.
                    # Otherwise its original silhouette is still needed to detect occlusion.
                    item = replace(item, mask=item.mask | {
                        "proposal_polygon": item.mask["polygon"], "polygon": outer.mask["polygon"],
                        "scores": (item.mask.get("scores") or {}) | outer.mask["scores"],
                    })
                item = replace(item, bounding_box=outer.bounding_box, aspect_ratio=outer.aspect_ratio)
            mask = apply_refined_visibility(item.mask, {
                "refined_visible_polygon": _normalized_polygon(outline, width, height),
                "refined_visibility_source": source,
            })
            updated[index] = replace(item, mask=mask)
    return SegmentationResult(updated, {**result.metadata, "source_contour_refinement": {
        "revision": SOURCE_CONTOUR_REVISION,
        "refined_detections": len(candidates) - len(conflicts),
        "enclosing_prints": len(enclosing.keys() - conflicts),
        "ownership_conflicts": len(conflicts),
    }})


def _unresolved_stock_seam(image: np.ndarray, first: np.ndarray, second: np.ndarray) -> bool:
    """Test whether two proposed facing print edges share a continuous band of pale stock."""
    first_edges = np.roll(first, -1, axis=0) - first
    second_edges = np.roll(second, -1, axis=0) - second
    first_lengths = np.linalg.norm(first_edges, axis=1)
    second_lengths = np.linalg.norm(second_edges, axis=1)
    shortest = min(first_lengths.min(), second_lengths.min())
    if shortest < 30:
        return False
    reach = float(np.clip(.035 * shortest, 3, 12))
    if np.any(np.maximum(first.min(axis=0), second.min(axis=0)) - np.minimum(first.max(axis=0), second.max(axis=0)) > reach):
        return False
    alignment = (first_edges / first_lengths[:, None]) @ (second_edges / second_lengths[:, None]).T
    for i, j in np.argwhere(alignment < -.98):
        start, edge = first[i], first_edges[i]
        other, opposing = second[j], second_edges[j]
        if first_lengths[i] > second_lengths[j]:
            start, edge, other, opposing = other, opposing, start, edge
        length = np.linalg.norm(opposing)
        direction = opposing / length
        normal = np.array([-direction[1], direction[0]])
        points = start + np.linspace(.08, .92, 24)[:, None] * edge
        along, distance = (points - other) @ direction, (points - other) @ normal
        near = (along >= .06 * length) & (along <= .94 * length) & (abs(distance) <= reach)
        if near.sum() < 12:
            continue
        # Cross both predicted edges at subpixel spacing so a narrow gap or change of stock tone is observable.
        centers = points[near] - .5 * distance[near, None] * normal
        radii = abs(distance[near]) / 2 + 3
        offsets = radii[:, None] * np.linspace(-1, 1, 2 * int(np.ceil(reach + 3)) + 1)
        samples = (centers[:, None, :] + offsets[:, :, None] * normal).astype(np.float32)
        stripes = cv2.remap(image, samples[:, :, 0], samples[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tones = np.median(stripes, axis=1)
        continuous = (np.ptp(stripes, axis=1).max(axis=1) <= 7) & (tones.min(axis=1) >= 155) & (np.ptp(tones, axis=1) <= 32)
        if continuous.mean() >= .80:
            return True
    return False


def _transformer_native_quads(image: np.ndarray, seeds: list[np.ndarray], *, strict: bool) -> list[np.ndarray]:
    if not seeds:
        return []
    substrate = estimate_page_substrate(image, seeds)
    sides = ("top", "right", "bottom", "left")
    result = []
    for i, seed in enumerate(seeds):
        fitted, evidence, reasons = refine_print_boundary(
            image, seed, substrate=substrate, neighbor_polygons=seeds[:i] + seeds[i + 1:],
        )
        supported = not strict or (not reasons and all(
            (evidence.get(s, {}).get("support") or 0.) >= .80 and
            (evidence.get(s, {}).get("corner_support") or 0.) >= .50 for s in sides
        ))
        chosen = seed
        if fitted is not None and supported:
            seed_area, fitted_area = cv2.contourArea(seed), cv2.contourArea(fitted)
            intersection = cv2.intersectConvexConvex(seed, fitted)[0]
            iou = intersection / max(1., seed_area + fitted_area - intersection)
            if fitted_area >= (.97 if strict else .95) * seed_area and (not strict or iou >= .85):
                chosen = fitted
        result.append(chosen)
    return result


def _registered_print_masks(image: np.ndarray, settings: Settings, name: str) -> tuple[list, dict]:
    from app.pipeline.model_registry import verify_model_artifact
    from app.pipeline.rf_detr import infer_print_masks

    path = settings.model_manifest_path.parent / name
    artifact = verify_model_artifact(path, settings.model_manifest_path, model_id=path.name)
    weights = artifact.get("external_data_sha256")
    if not weights:
        raise ValueError("Transformer manifest is missing its external weights digest")
    session = _cached_onnx_session(str(path.resolve()), path.stat().st_mtime_ns, (artifact["sha256"], weights))
    predictions = infer_print_masks(session, image, max(.50, settings.yolo_proposal_threshold))
    usable = []
    for score, contour in predictions:
        try:
            quad, _ = quad_from_polygon(contour)
        except ValueError:
            continue
        usable.append((score, contour, _clamp_points(quad, image.shape[1], image.shape[0])))
    if predictions and not usable:
        raise ValueError("Transformer produced no usable print contours")
    return usable, {"model_sha256": artifact["sha256"], "external_data_sha256": weights}


def _corroborated_transformer_quads(image: np.ndarray, seeds: list[np.ndarray], peers: list[np.ndarray]) -> list[np.ndarray]:
    """Keep the primary count and change a unique outline only when the paper edges support it."""
    from app.pipeline.rf_detr import _overlap

    if not seeds or not peers:
        return seeds
    scale = np.float32([max(1, image.shape[1] - 1), max(1, image.shape[0] - 1)])
    overlaps = np.array([[_proposal_overlap(seed / scale, peer / scale).iou for peer in peers] for seed in seeds])
    selected = seeds.copy()
    for i, seed in enumerate(seeds):
        matches = np.flatnonzero(overlaps[i] > .25)
        if len(matches) != 1:
            continue
        j = int(matches[0])
        if overlaps[i, j] < .70 or np.count_nonzero(overlaps[:, j] > .25) != 1:
            continue
        peer = min((np.roll(peers[j], k, axis=0) for k in range(4)), key=lambda q: np.linalg.norm(q - seed))
        choices = [seed, peer, (seed + peer) / 2]
        edges = np.array([_source_side_support(image, q, 10., compare_exterior=True) for q in choices])
        strength = edges.mean(axis=1) + edges.min(axis=1)
        best = int(np.argmax(strength))
        if strength[best] > strength[0] + .12:
            # A high-contrast diagonal inside the next print can outscore a
            # low-contrast seam. Do not introduce overlap between separate prints.
            candidate = choices[best]
            if any(j != i and _overlap(candidate, other, containment=True) > .05
                   and _overlap(seed, other, containment=True) <= .05 for j, other in enumerate(selected)):
                continue
            selected[i] = candidate
    return selected


def _recover_dense_outlines(
    image: np.ndarray, selected: list[SegmentationDetection], base_detections: list[SegmentationDetection],
    fitted: list[np.ndarray], peers: list[np.ndarray], settings: Settings,
) -> list[SegmentationDetection]:
    """Retain independently bounded prints dropped when switching to the page detector."""
    from app.pipeline.rf_detr import _overlap

    height, width = image.shape[:2]
    occupied = [normalized_vertices_to_pixels(_detection_polygon(d), width, height) for d in selected]
    typical = np.median([cv2.contourArea(q) for q in occupied])
    dimensions = np.sort([np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1) for q in occupied])
    recovered = []
    for detection, quad in zip(base_detections, fitted, strict=True):
        if (not detection.geometry_valid or detection.confidence < .90
                or not .55 * typical <= cv2.contourArea(quad) <= 1.8 * typical
                or any(_overlap(quad, other, containment=True) > .02 for other in occupied)):
            continue
        # A second detector may also have missed an entire row. In that case
        # require a learned mask and matching print dimensions, not a grid extrapolation.
        corroborated = any(_overlap(quad, peer) >= .85 for peer in peers)
        if not corroborated:
            if detection.mask.get("source") != "yolo_seg_mask":
                continue
            sizes = np.sort(np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1))
            similar = np.isclose(dimensions, sizes, rtol=.15).all(axis=1)
            if similar.sum() < 3:
                continue
        if min(_source_side_support(image, quad, 10., compare_exterior=True)) < .80:
            continue
        candidate = _make_detection(
            box={}, points=quad, confidence=detection.confidence, image_width=width, image_height=height,
            settings=settings, source=detection.mask["source"], detector_source=detection.mask.get("detector_source", "yolo_onnx"),
        )
        if candidate is not None and candidate.geometry_valid:
            recovered.append(replace(candidate, review_reasons=detection.review_reasons + candidate.review_reasons))
            occupied.append(quad)
    return recovered


def _review_layout(detection: SegmentationDetection) -> SegmentationDetection:
    return replace(detection, mask=detection.mask | {"layout_disagreement": True},
                   review_reasons=list(dict.fromkeys([*detection.review_reasons, PRINT_LAYOUT_DISAGREEMENT])))


def _enclosing_peer(
    image: np.ndarray, outlines: list, detections: list[SegmentationDetection], settings: Settings,
) -> SegmentationDetection | None:
    """A pale region may disappear from the motif mask. Preserve the larger verified print."""
    from app.pipeline.rf_detr import _overlap
    from app.pipeline.source_footprint import localized_paper_backing

    if len(outlines) != 1 or len(detections) != 1:
        return None
    score, _, quad = outlines[0]
    item = detections[0]
    h, w = image.shape[:2]
    if (score < .90 or not item.geometry_valid or item.confidence < .90
            or item.mask.get("source") != "yolo_seg_mask"):
        return None
    try:
        inner, _ = quad_from_polygon(normalized_vertices_to_pixels(_detection_polygon(item), w, h))
    except ValueError:
        return None
    fitted, _, reasons = refine_print_boundary(image, quad)
    if fitted is None or reasons or _overlap(quad, fitted) < .95:
        return None
    quad = fitted
    if (not .40 <= cv2.contourArea(inner) / cv2.contourArea(quad) <= .90
            or _overlap(inner, quad, containment=True) < .99
            or localized_paper_backing(image, quad) is None):
        return None
    return _make_detection(box={}, points=quad, confidence=score, image_width=w, image_height=h,
                           settings=settings, source="rf_detr_mask", detector_source="rf_detr_onnx")


def _check_album_view(image: np.ndarray, predictions: list, route: dict, settings: Settings) -> tuple[list, bool]:
    """Retry a skewed page with the same registered detector pair, in page coordinates."""
    camera = route.get("page_view_detector") or route["name"]
    archival = route.get("outline_detector") or route["name"]
    if camera == archival or len(predictions) > 24:
        return predictions, False
    receipt = {}

    def detect(view):
        first, receipt["color"] = _registered_print_masks(view, settings, camera)
        second, receipt["monochrome"] = _registered_print_masks(view, settings, archival)
        if receipt["color"]["external_data_sha256"] == receipt["monochrome"]["external_data_sha256"]:
            raise ValueError("Page verification requires two distinct detectors")
        return first, second

    def support(quad):
        return float(np.mean(_source_side_support(image, quad, 10., compare_exterior=True)))

    try:
        leaf = tilted_leaf(image)
        if leaf is None or min(_source_side_support(image, leaf, 10., compare_exterior=True)) < .60:
            return predictions, False
        revised, conflict = reconcile_album_view(image, leaf, predictions, detect, support)
        if receipt:
            route["rectified_view"] = dict(receipt, replaced=revised is not predictions, conflict=conflict)
        return revised, conflict
    except Exception as exc:
        # Never discard the original view when an optional inference fails.
        route["rectified_view"] = {"error": str(exc) or type(exc).__name__}
        return predictions, True


def _route_transformer_prints(image: np.ndarray, result: SegmentationResult, settings: Settings) -> SegmentationResult:
    route = result.metadata.get("transformer_inference")
    if not route:
        return result
    route = dict(route)
    metadata = result.metadata | {"transformer_inference": route}
    try:
        started = perf_counter()
        predictions, artifact = _registered_print_masks(image, settings, route["name"])
        route.update(artifact)
        if route.get("page_view_detector"):
            from app.pipeline.rf_detr import recover_nested_prints

            recovery = {"views": 0, "replaced": False}
            route["page_view_inference"] = recovery

            def detect_page_view(view):
                recovery["views"] += 1
                found, weights = _registered_print_masks(view, settings, route["page_view_detector"])
                recovery.update(weights)
                return found

            try:
                revised = recover_nested_prints(image, predictions, detect_page_view)
                recovery["replaced"] = revised is not predictions
                predictions = revised
            except Exception as exc:  # A failed optional view must preserve the full-page detections.
                recovery["error"] = str(exc) or type(exc).__name__
        peers = []
        outlines = []
        reference_detection = None
        if route.get("outline_detector"):
            try:
                outlines, route["outline_inference"] = _registered_print_masks(image, settings, route["outline_detector"])
                peers = [quad for _, _, quad in outlines]
                if len(outlines) == 1 and outlines[0][0] >= .85 and len(predictions) <= 1:
                    primary = predictions[0][2] if predictions else None
                    competing = ()
                    if primary is None and len(result.detections) > 1:
                        competing = tuple(normalized_vertices_to_pixels(_detection_polygon(d), image.shape[1], image.shape[0])
                                          for d in result.detections)
                    paper = reference_print_outline(image, peers[0], primary, base_polygons=competing)
                    if paper is not None:
                        reference_detection = _make_detection(
                            box={}, points=paper, confidence=outlines[0][0], image_width=image.shape[1],
                            image_height=image.shape[0], settings=settings, source="reference_target_print",
                            detector_source="reference_target_print",
                        )
            except Exception as exc:
                route["outline_inference"] = {"error": str(exc) or type(exc).__name__}
        conflict = False
        if reference_detection is None:
            predictions, conflict = _check_album_view(image, predictions, route, settings)
        height, width = image.shape[:2]
        route["inference_time_ms"] = round((perf_counter() - started) * 1000, 2)
        metadata["model_time_ms"] = round((metadata.get("model_time_ms") or 0) + route["inference_time_ms"], 2)
        reference_outline = None
        if (reference_detection is not None and reference_detection.geometry_valid
                and not paper_and_edge_rejection_reasons(image, [reference_detection.mask["polygon"]], source_image=image)):
            reference_outline = reference_detection.mask["polygon"]
        if not predictions:
            # The learned detector can miss small prints. A separately traced physical outline must confirm a fallback.
            physical = (_find_separated_contrast_prints(image, settings, closed_rims_only=True)
                        if result.detections and (not reference_outline or len(result.detections) > 1) else [])
            fallback = [d for d in result.detections if d.geometry_valid and any(
                _proposal_overlap(_detection_polygon(d), _detection_polygon(p)).iou >= .95 for p in physical
            )]
            if reference_outline and not fallback:
                detection = replace(reference_detection, review_reasons=[*reference_detection.review_reasons,
                                                                          "PRINT_EDGE_CONFIRMATION_REQUIRED"])
                route.update(proposals=0, selected=1, reference_target_print=True)
                return SegmentationResult([detection], {**metadata, "model": "album_transformer_ensemble_onnx"})
            if not fallback and outlines:
                peer = _enclosing_peer(image, outlines, result.detections, settings)
                if (peer is not None and peer.geometry_valid
                        and not paper_and_edge_rejection_reasons(image, [peer.mask["polygon"]], source_image=image)):
                    route.update(proposals=0, selected=1, enclosing_peer=True)
                    return SegmentationResult([_review_layout(peer)], {**metadata, "model": "album_transformer_ensemble_onnx"})
            if conflict:
                fallback = [_review_layout(d) for d in fallback]
            route.update(proposals=0, selected=len(fallback), retained_base_outlines=len(fallback))
            metadata["model"] = "album_transformer_ensemble_onnx"
            return SegmentationResult(fallback, metadata)
        scores, contours, seeds = zip(*predictions)
        fitted = _transformer_native_quads(image, _corroborated_transformer_quads(image, list(seeds), peers), strict=True)
        old, base_seeds = [], []
        for d in result.detections:
            try:
                seed, _ = quad_from_polygon(normalized_vertices_to_pixels(_detection_polygon(d), width, height))
            except ValueError:
                continue
            old.append(d)
            base_seeds.append(seed)
        base = _transformer_native_quads(image, base_seeds, strict=False)
        scale = np.float32([max(1, width - 1), max(1, height - 1)])
        overlaps = np.array([[_proposal_overlap(seed / scale, q / scale).iou for q in base] for seed in seeds])
        ambiguous = set()
        for i, j in combinations(range(len(seeds)), 2):
            if _unresolved_stock_seam(image, seeds[i], seeds[j]):
                ambiguous.update((i, j))
        selected = []
        retained = 0
        for i, (seed, quad, score) in enumerate(zip(seeds, fitted, scores, strict=True)):
            # A matching base outline can supply native geometry, but only for a unique print.
            matches = np.flatnonzero(overlaps[i] >= .40)
            original = None
            peer = None
            if len(matches) == 1:
                j = int(matches[0])
                if overlaps[i, j] >= .90 and np.count_nonzero(overlaps[:, j] >= .40) == 1 and old[j].geometry_valid:
                    if old[j].mask.get("source") == "yolo_seg_mask":
                        peer = _normalized_polygon(base_seeds[j], width, height)
                    if cv2.contourArea(base[j]) >= .97 * cv2.contourArea(seed):
                        original, quad = old[j], base[j]
            if i in ambiguous:
                original, quad = None, seed
            d = _make_detection(
                box={}, points=quad, confidence=original.confidence if original else score, image_width=width,
                image_height=height, settings=settings, source=original.mask["source"] if original else "rf_detr_mask",
                detector_source=original.mask.get("detector_source", "yolo_onnx") if original else "rf_detr_onnx",
            )
            if d is None:
                raise ValueError("Transformer print has degenerate geometry")
            if original is not None:
                retained += 1
                mask = original.mask | d.mask | {
                    "scores": (original.mask.get("scores") or {}) | d.mask["scores"],
                    "proposal_polygon": original.mask.get("proposal_polygon") or original.mask["polygon"],
                    "visible_polygon": original.mask.get("visible_polygon") or original.mask["polygon"],
                }
                d = replace(d, mask=mask, review_reasons=list(dict.fromkeys(original.review_reasons + d.review_reasons)))
            else:
                d = replace(d, mask=d.mask | {"visible_polygon": _normalized_polygon(contours[i], width, height)})
            chosen = d.mask["polygon"]
            mask = d.mask | {"transformer_proposal_polygon": _normalized_polygon(seed, width, height),
                             "transformer_proposal_confidence": float(score),
                             "transformer_selected_polygon": chosen}
            if peer is not None:
                mask["transformer_peer_polygon"] = peer
            if i in ambiguous:
                mask["transformer_ownership_conflict"] = True
                d = replace(d, review_reasons=list(dict.fromkeys([*d.review_reasons, "PRINT_POSSIBLY_OCCLUDED"])))
            selected.append(replace(d, mask=mask))
        if conflict:
            selected = [_review_layout(d) for d in selected]
        initial_count = len(selected)
        if metadata.get("dense_tile_inference") and 4 <= initial_count < len(old):
            missing = _recover_dense_outlines(image, selected, old, base, peers, settings)
            selected.extend(_review_layout(d) for d in missing)
        rejected = paper_and_edge_rejection_reasons(image, [d.mask["polygon"] for d in selected], source_image=image)
        removed = {i: reason for i, reason in rejected.items()
                   if i >= initial_count or selected[i].mask["source"] == "rf_detr_mask"}
        if len(selected) > initial_count:
            route["recovered_dense_outlines"] = sum(i not in removed for i in range(initial_count, len(selected)))
        selected = [d for i, d in enumerate(selected) if i not in removed]
        if reference_outline and len(selected) == 1:
            item = selected[0]
            selected[0] = replace(item, mask=item.mask | {"reference_target_outline": reference_outline})
        selected.sort(key=lambda d: (d.bounding_box["y1"], d.bounding_box["x1"]))
        route.update(proposals=len(predictions), selected=len(selected), retained_base_outlines=retained,
                     rejected_paper_or_edge=list(removed.values()))
        metadata["model"] = "album_transformer_ensemble_onnx"
        return SegmentationResult(selected, metadata)
    except Exception as exc:
        route["error"] = str(exc) or type(exc).__name__
        return SegmentationResult(result.detections, metadata)


def segment_album_page(
    image: np.ndarray, settings: Settings, *, source_image: np.ndarray | None = None,
    protected_regions: list[dict] | None = None,
) -> SegmentationResult:
    source = source_image if source_image is not None and source_image.shape == image.shape else None
    result = _segment_album_page(image, settings, source)
    if settings.enable_classical_segmentation_fallback:
        evidence_source = source if source is not None else image
        if settings.enable_precise_photo_crops:
            risky = result.metadata.get("fallback_used") or (result.metadata.get("model_set_risk") or {}).get("risky")
            result = _recover_separated_contrast_prints(evidence_source, result, settings, closed_rims_only=not risky)
        result = refine_album_page_result(image, result, source_image=evidence_source if settings.enable_precise_photo_crops else None)
        if settings.enable_precise_photo_crops:
            result = _refine_album_windows(evidence_source, result)
            result = _route_transformer_prints(evidence_source, result, settings)
    model_path = settings.visible_mask_model_path
    if not settings.enable_precise_photo_crops:
        return result
    original = source if source is not None else image
    scales = {i: d.mask["polygon"] for i, d in enumerate(result.detections)
              if d.mask.get("polygon") and is_margin_gray_scale(original, _detection_polygon(d))}
    if scales:
        result = SegmentationResult([d for i, d in enumerate(result.detections) if i not in scales],
                                    {**result.metadata, "gray_scale_rejections": scales})
    forms = {index: detection.mask["polygon"] for index, detection in enumerate(result.detections)
             if detection.geometry_valid and detection.mask.get("polygon")
             and is_blank_ruled_form(original, _detection_polygon(detection))}
    if forms:
        templates = []
        for index in forms:
            features = printed_stock_features(original, _detection_polygon(result.detections[index]))
            if features is not None:
                templates.append(features)
            if len(templates) == 4:
                break
        remaining = []
        for index, detection in enumerate(result.detections):
            if index in forms:
                continue
            if templates and detection.geometry_valid:
                features = printed_stock_features(original, _detection_polygon(detection))
                if features is not None and any(matches_printed_stock(template, features) for template in templates):
                    detection = replace(detection, review_reasons=[*detection.review_reasons, MATCHING_FORM_PRINT])
            remaining.append(detection)
        result = SegmentationResult(remaining, {**result.metadata, "ruled_form_rejections": forms})
    if model_path is None:
        return _refine_source_contours(original, result, settings, protected_regions)

    from app.pipeline.visible_mask_refinement import UnresolvedMaskOwnership, refine_visible_masks, resolve_mask_ownership

    fixed_indices = {index for index, detection in enumerate(result.detections)
                     if detection.mask.get("source") == ALBUM_WINDOW_SOURCE
                     or detection.mask.get("detector_source") == CONTRAST_COMPONENT_SOURCE
                     or detection.mask.get("transformer_selected_polygon")}
    refinable = [index for index in range(len(result.detections)) if index not in fixed_indices]
    originals = [_detection_polygon(result.detections[index]) for index in refinable]
    fixed = [_detection_polygon(result.detections[index]) for index in sorted(fixed_indices)]
    try:
        source = source_image if source_image is not None else image
        if source.shape != image.shape:
            raise ValueError("source and detection images have different shapes")
        outlines, digest = refine_visible_masks(source, originals, model_path, settings.model_manifest_path)
        if fixed and outlines:
            resolved = resolve_mask_ownership(source.shape, originals + fixed, outlines + fixed)
            if any(not np.array_equal(protected, outline)
                   for protected, outline in zip(fixed, resolved[len(originals):], strict=True)):
                raise UnresolvedMaskOwnership
            outlines = resolved[:len(originals)]
        updated = result.detections.copy()
        for index, original, outline in zip(refinable, originals, outlines, strict=True):
            if not np.array_equal(outline, original):
                detection = updated[index]
                updated[index] = replace(detection, mask={
                    **detection.mask, "visible_polygon": [{"x": float(x), "y": float(y)} for x, y in outline],
                })
        details = {"model_sha256": digest, "refined_detections": sum(
            original is not refined for original, refined in zip(result.detections, updated, strict=True)
        )}
        return SegmentationResult(updated, {**result.metadata, "visible_mask_refinement": details})
    except UnresolvedMaskOwnership:
        return SegmentationResult(result.detections, {
            **result.metadata, "visible_mask_refinement": {"ownership_unresolved": True},
        })
    except Exception as exc:  # ONNX provider errors preserve the initial proposals for review.
        return SegmentationResult(result.detections, {
            **result.metadata, "visible_mask_refinement": {"error": str(exc)},
        })


def _onnx_detector(path: Path, artifact: dict, settings: Settings):
    session = _cached_onnx_session(str(path), path.stat().st_mtime_ns)
    input_meta = session.get_inputs()[0]
    contract = artifact.get("input") or {}
    height = int(input_meta.shape[2] if isinstance(input_meta.shape[2], int) else contract.get("height", 640))
    width = int(input_meta.shape[3] if isinstance(input_meta.shape[3], int) else contract.get("width", 640))

    def infer(frame: np.ndarray, *, mirrored: bool = False):
        letterboxed, transform = _letterbox_image(frame, width, height, mirrored=mirrored)
        tensor = letterboxed[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        outputs = session.run(None, {input_meta.name: tensor[np.newaxis, ...]})
        return _parse_simple_box_outputs(outputs, frame.shape[1], frame.shape[0], settings,
                                         input_width=width, input_height=height), transform, outputs

    return session, width, height, infer


def _layout_edges(source: np.ndarray, detections: list[SegmentationDetection]) -> list[list[float]]:
    return [_source_side_support(source, normalized_vertices_to_pixels(_detection_polygon(d), *source.shape[1::-1]),
                                 10., compare_exterior=True) for d in detections]


def _flat_layout_interior(source: np.ndarray, polygon: np.ndarray) -> bool:
    try:
        quad, _ = quad_from_polygon(normalized_vertices_to_pixels(polygon, *source.shape[1::-1]))
    except ValueError:
        return False
    x, y, w, h = cv2.boundingRect(quad)
    x, y = max(0, x), max(0, y)
    w, h = min(w, source.shape[1] - x), min(h, source.shape[0] - y)
    interior = source[y + h // 8:y + 7 * h // 8, x + w // 8:x + 7 * w // 8]
    if not interior.size:
        return False
    deviation = np.linalg.norm(interior.astype(np.float32) - np.median(interior, axis=(0, 1)), axis=-1)
    return np.percentile(deviation, 90) < 19


def _unresolved_layout_rim(source: np.ndarray, polygons: list[np.ndarray]) -> bool:
    points = [normalized_vertices_to_pixels(p, *source.shape[1::-1]) for p in polygons]
    substrate = estimate_page_substrate(source, points)
    for i, contour in enumerate(points):
        try:
            quad, _ = quad_from_polygon(contour)
        except ValueError:
            continue
        fitted, sides, reasons = refine_print_boundary(source, quad, substrate=substrate, neighbor_polygons=points[:i] + points[i+1:])
        # A strongly measured outer stock edge contradicts a proposed ready crop on the motif.
        if fitted is not None and not reasons and any(
            isinstance(side, dict) and side.get("exterior_stock_band") and side.get("outward_search", {}).get("print_rim_supported")
            and "observed_rim_lab" not in side and not side.get("matched_print_rim") for side in sides.values()
        ):
            return True
    return False


def _prefer_layout_detector(source, base, layout, base_edges, settings):
    verified = [_detection_polygon(d) for d in _find_separated_contrast_prints(source, settings, closed_rims_only=True)]

    def observations(items, edges):
        rows = []
        for item, sides in zip(items, edges, strict=True):
            polygon = _detection_polygon(item)
            support = 0.
            if item.geometry_valid and item.mask.get("source") == "yolo_seg_mask":
                support = .5 * (float(np.mean(sides)) + min(sides))
                agreement = max((_proposal_overlap(polygon, p).iou for p in verified), default=0.)
                if agreement >= .80:
                    support = max(support, agreement)
            rows.append((polygon, support))
        return rows

    previous = observations(base, base_edges)
    candidate = observations(layout, _layout_edges(source, layout))
    # Unsupported extras count against the layout, even when its other prints are well measured.
    old_score, new_score = (sum(support - .47 for _, support in rows) for rows in (previous, candidate))
    if candidate:
        better = new_score > old_score + .22 and max(score for _, score in candidate) >= .55
        preserves_prints = all(
            any(_proposal_overlap(polygon, p).iou >= .54 for p, _ in candidate)
            for polygon, support in previous if support >= .65
        )
        choose = better and preserves_prints
    else:
        choose = bool(base) and not verified and all(
            item.confidence < .50 and support < .20 and _flat_layout_interior(source, polygon)
            for item, (polygon, support) in zip(base, previous, strict=True)
        )
    veto = bool(choose and candidate and _unresolved_layout_rim(source, [p for p, _ in candidate]))
    return choose and not veto, {"base_score": round(old_score, 2), "layout_score": round(new_score, 2),
                                 "native_rim_veto": veto, "base_proposals": len(base), "layout_proposals": len(layout)}


def _record_layout_consensus(
    selected: list[SegmentationDetection], other: list[SegmentationDetection],
    threshold: float, base_sha256: str, layout_sha256: str,
) -> list[SegmentationDetection]:
    if base_sha256 == layout_sha256:
        return selected
    def overlaps(item, polygon, peers):
        return [(index, _proposal_overlap(polygon, _detection_polygon(peer))) for index, peer in enumerate(peers)
                if _normalized_box_overlap(item.bounding_box, peer.bounding_box)[0] > 0]

    updated = selected.copy()
    for index, item in enumerate(selected):
        if item.mask.get("source") != "yolo_seg_mask" or item.confidence < threshold or not item.geometry_valid:
            continue
        polygon = _detection_polygon(item)
        if any(max(overlap.first_containment, overlap.second_containment) > .10
               for i, overlap in overlaps(item, polygon, selected) if i != index):
            continue
        competing = [(i, overlap) for i, overlap in overlaps(item, polygon, other)
                     if max(overlap.first_containment, overlap.second_containment) > .10]
        if len(competing) != 1 or competing[0][1].iou < .95:
            continue
        counterpart = other[competing[0][0]]
        if (counterpart.mask.get("source") != "yolo_seg_mask" or counterpart.confidence < threshold or not counterpart.geometry_valid
                or any(max(overlap.first_containment, overlap.second_containment) > .10 for i, overlap in
                       overlaps(counterpart, _detection_polygon(counterpart), other) if i != competing[0][0])):
            continue
        updated[index] = replace(item, mask=item.mask | {
            "layout_consensus_polygon": counterpart.mask["polygon"],
            "layout_consensus_models": {"base_sha256": base_sha256, "layout_sha256": layout_sha256},
        })
    return updated


def _segment_album_page(image: np.ndarray, settings: Settings, source: np.ndarray | None = None) -> SegmentationResult:
    model_path = Path(settings.yolo_model_path)
    inputs = None
    line_budget = min(3 * image.shape[0] * image.shape[1], 12_000_000) if settings.enable_precise_photo_crops else None
    metadata: dict = {
        "model_path": str(model_path),
        "confidence_threshold": settings.yolo_confidence_threshold,
        "proposal_threshold": settings.yolo_proposal_threshold,
    }
    if model_path.exists():
        try:
            if settings.require_registered_models:
                from app.pipeline.model_registry import verify_model_artifact

                metadata["model_artifact"] = verify_model_artifact(
                    model_path,
                    settings.model_manifest_path,
                    model_id=model_path.name,
                )
            import onnxruntime as ort

            started = perf_counter()
            base_artifact = metadata.get("model_artifact", {})
            if (settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback
                    and base_artifact.get("transformer_detector")):
                transformer = {"revision": 2, "name": base_artifact["transformer_detector"],
                               "base_sha256": base_artifact["sha256"]}
                if base_artifact.get("color_transformer_detector"):
                    from app.pipeline.rf_detr import has_scene_color

                    color = has_scene_color(source if source is not None else image)
                    transformer.update(revision=3, source_mode="color" if color else "monochrome")
                    if color:
                        transformer["outline_detector"] = transformer["name"]
                        transformer["name"] = base_artifact["color_transformer_detector"]
                    else:
                        transformer.update(revision=4, page_view_detector=base_artifact["color_transformer_detector"])
                metadata["transformer_inference"] = transformer
            session, target_width, target_height, infer = _onnx_detector(model_path, base_artifact, settings)
            detections, transform, outputs = infer(image)
            inputs = _boundary_inputs(image) if detections else None
            model_evidence = {i: _detection_boundary_evidence(d, *inputs) for i, d in enumerate(detections)}
            risk_reasons = _model_set_risk_reasons(detections, settings, model_evidence)
            deskew_enabled = settings.enable_precise_photo_crops and settings.enable_classical_segmentation_fallback
            layout_name = base_artifact.get("layout_refiner")
            if layout_name and deskew_enabled and len(detections) < 12:
                route = {"selected": False, "base_sha256": base_artifact["sha256"]}
                optical_source = source if source is not None else image
                try:
                    base_edges = _layout_edges(optical_source, detections)
                    competing = any(_normalized_box_overlap(a.bounding_box, b.bounding_box)[0] >= .18
                                    for a, b in combinations(detections, 2))
                    trusted_edges = all(min(edges) >= .55 and np.median(edges) >= .75 for edges in base_edges)
                    if competing or risk_reasons or not trusted_edges:
                        metadata["layout_inference"] = route
                        layout_path = settings.model_manifest_path.parent / layout_name
                        artifact = verify_model_artifact(layout_path, settings.model_manifest_path, model_id=layout_name)
                        layout_detector = _onnx_detector(layout_path, artifact, settings)
                        alternatives, view, tensors = layout_detector[3](image)
                        selected, comparison = _prefer_layout_detector(
                            optical_source, detections, alternatives, base_edges, settings,
                        )
                        route.update(comparison, model_sha256=artifact["sha256"])
                        confirmed = _record_layout_consensus(
                            alternatives if selected else detections, detections if selected else alternatives,
                            settings.yolo_confidence_threshold, base_artifact["sha256"], artifact["sha256"],
                        )
                        if selected:
                            if inputs is None and alternatives:
                                inputs = _boundary_inputs(image)
                            evidence = {i: _detection_boundary_evidence(d, *inputs) for i, d in enumerate(alternatives)}
                            reasons = _model_set_risk_reasons(alternatives, settings, evidence)
                            session, target_width, target_height, infer = layout_detector
                            transform, outputs = view, tensors
                            model_evidence, risk_reasons = evidence, reasons
                            metadata.update(model_path=str(layout_path), model_artifact=artifact)
                            route["selected"] = True
                        detections = confirmed
                except Exception as exc:
                    metadata["layout_inference"] = route | {"error": str(exc) or type(exc).__name__}
            model_time_ms = round((perf_counter() - started) * 1000, 2)
            cache_info = _cached_onnx_session.cache_info()
            metadata.update(
                {
                    "model": "yolov8_seg_onnx",
                    "onnxruntime_version": ort.__version__,
                    "providers": session.get_providers(),
                    "session_cache": {"strategy": "path_mtime_lru", "size": cache_info.currsize},
                    "inference_time_ms": model_time_ms,
                    "model_time_ms": model_time_ms,
                    "input_size": {"width": target_width, "height": target_height},
                    "letterbox": {
                        "scale": round(transform.scale, 6),
                        "resized": {"width": transform.resized_width, "height": transform.resized_height},
                        "pad": {"x": transform.pad_x, "y": transform.pad_y},
                        "source": {"width": transform.source_width, "height": transform.source_height},
                    },
                    "output_tensors": [list(np.asarray(output).shape) for output in outputs],
                    "fallback_used": False,
                }
            )
            if detections or deskew_enabled:
                metadata["model_set_risk"] = {
                    "risky": bool(risk_reasons),
                    "reasons": risk_reasons,
                    "boundary_evidence": {str(index): value for index, value in model_evidence.items()},
                }
                # Classical geometry is an expensive evidence channel. Run it
                # for an empty/risky model set, not universally and not merely
                # after total model failure.
                dense_small_prints = (
                    settings.enable_precise_photo_crops
                    and len(detections) >= 16
                    and np.median([_score_value(d, "area_ratio", _normalized_box_area(d.bounding_box)) for d in detections])
                    < _CLASSICAL_MIN_AREA_RATIO
                )
                if deskew_enabled and risk_reasons and not dense_small_prints:
                    retry_started = perf_counter()
                    try:
                        angle = album_rotation(source if source is not None else image)
                        if angle is not None:
                            if inputs is None:
                                inputs = _boundary_inputs(image)
                            recovered, recovered_evidence, retry = _deskew_retry(
                                image, source, angle, detections, model_evidence, inputs, lambda frame: infer(frame)[0], settings,
                                model_size=(target_width, target_height),
                            )
                            metadata["deskew_inference"] = retry | {
                                "runtime_ms": round((perf_counter() - retry_started) * 1000, 2),
                            }
                            if retry["selected"]:
                                selected, fusion = fuse_candidate_evidence(image, recovered, [], model_evidence=recovered_evidence, inputs=inputs)
                                metadata["fusion"] = fusion
                                return SegmentationResult(detections=selected, metadata=metadata)
                    except Exception as exc:  # Keep the original inference path if deskew cannot be evaluated.
                        metadata["deskew_inference"] = {"error": str(exc)}
                if settings.enable_classical_segmentation_fallback and risk_reasons and dense_small_prints:
                    metadata["classical_evidence_skipped"] = "dense_small_prints"
                    tile_started = perf_counter()
                    try:
                        recovered, recovered_evidence, tile_metadata = _recover_dense_prints(
                            image, detections, model_evidence, lambda frame: infer(frame)[0], inputs,
                            model_size=(target_width, target_height),
                        )
                    except Exception as exc:  # Preserve full-page proposals if a tile cannot be processed.
                        tile_metadata = {"error": str(exc)}
                    else:
                        if tile_metadata["selected"]:
                            detections, model_evidence = recovered, recovered_evidence
                    metadata["dense_tile_inference"] = tile_metadata | {
                        "runtime_ms": round((perf_counter() - tile_started) * 1000, 2),
                    }
                if deskew_enabled and not risk_reasons and 4 <= len(detections) <= 10:
                    try:
                        gap_print = _recover_gap_print(
                            image, source if source is not None else image, detections, lambda frame: infer(frame)[0], settings,
                        )
                    except Exception as exc:  # A failed zoom must preserve the successful full-page detections.
                        metadata["gap_inference"] = {"error": str(exc) or type(exc).__name__}
                    else:
                        if gap_print is not None:
                            model_evidence[len(detections)] = _detection_boundary_evidence(gap_print, *inputs)
                            detections.append(gap_print)
                            metadata["gap_inference"] = {"selected": 1}
                if deskew_enabled and len(detections) < 16:
                    try:
                        repeated, confirmed = _check_mirrored_view(
                            source if source is not None else image, detections, infer(image, mirrored=True)[0], settings,
                        )
                        added = len(repeated) - len(detections)
                        if added and inputs is None:
                            inputs = _boundary_inputs(image)
                        model_evidence.update({i: _detection_boundary_evidence(repeated[i], *inputs)
                                               for i in range(len(detections), len(repeated))})
                        detections = repeated
                        metadata["mirrored_inference"] = {"confirmed": confirmed, "added": added}
                    except Exception as exc:
                        metadata["mirrored_inference"] = {"error": str(exc) or type(exc).__name__}
                if detections and settings.enable_classical_segmentation_fallback and risk_reasons and not dense_small_prints:
                    fallback = detect_photos_classical(image, max_line_refinement_pixels=line_budget)
                    merged, fusion = fuse_candidate_evidence(
                        image, detections, fallback.detections, model_evidence=model_evidence, inputs=inputs,
                    )
                    metadata.update(
                        {
                            "fallback_used": True,
                            "classical_time_ms": fallback.metadata["classical_time_ms"],
                            "classical_evidence_trigger": risk_reasons,
                            "proposal_sources": {"yolo_onnx": len(detections), "classical": len(fallback.detections)},
                            "fusion": fusion,
                            "classical_metadata": fallback.metadata,
                        }
                    )
                    return SegmentationResult(detections=merged, metadata=metadata)
                if detections:
                    model_only, fusion = fuse_candidate_evidence(image, detections, [], model_evidence=model_evidence, inputs=inputs)
                    metadata["fusion"] = fusion
                    return SegmentationResult(detections=model_only, metadata=metadata)
            metadata["onnx_parse_warning"] = "No supported detections were parsed from model outputs."
        except Exception as exc:  # noqa: BLE001 - model loading should fail into reviewable metadata.
            metadata["onnx_error"] = str(exc)

    if not settings.enable_classical_segmentation_fallback:
        return SegmentationResult(detections=[], metadata={**metadata, "fallback_used": False})

    fallback = detect_photos_classical(image, max_line_refinement_pixels=line_budget)
    selected, fusion = fuse_candidate_evidence(image, [], fallback.detections, inputs=inputs)
    return SegmentationResult(
        detections=selected,
        metadata={
            **metadata,
            **fallback.metadata,
            "classical_evidence_trigger": ["MODEL_SET_EMPTY"],
            "fusion": fusion,
        },
    )
