"""Locate the four physical paper edges in independently sampled source strips."""
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.pipeline.edge_ownership import estimate_page_substrate, sample_lab_float32
from app.pipeline.model_registry import verify_model_artifact
from app.pipeline.print_edges import _paper_stock
from app.pipeline.print_stock import find_faint_paper_outline
from app.pipeline.source_footprint import localized_paper_backing

MODEL = "print-edge-lines.onnx"
_VIEWS = ((1., 0., False), (.78, -.024, True), (1.26, .031, False))
# The network predicts one transverse coordinate per eight columns in a 160 x 64 strip.
_COLUMNS = np.arange(20, dtype=np.float32) * 8 + 3.5


@lru_cache(maxsize=2)
def _load(manifest: Path, _artifact_stamps: tuple[int, int, int]):
    import onnxruntime as ort

    path = manifest.with_name(MODEL)
    record = verify_model_artifact(path, manifest)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]), record["sha256"]


def _fit_strip(positions: np.ndarray) -> tuple[np.ndarray, float]:
    x, y = _COLUMNS[2:-2], positions[2:-2]
    fit = np.polyfit(x, y, 1)
    error = np.abs(np.polyval(fit, x) - y)
    inliers = error <= max(1.3, 2 * np.median(error))
    if inliers.sum() >= 6:
        fit = np.polyfit(x[inliers], y[inliers], 1)
    ends = np.float32([16., 143.])
    line = np.column_stack((ends, np.polyval(fit, ends))).astype(np.float32)
    return line, float(np.median(abs(np.polyval(fit, x) - y)))


def _exposed_photograph(source, quad, neighbors):
    """Check for exposed album backing on every side and distributed continuous tones inside."""
    backing = estimate_page_substrate(source, [quad, *neighbors])
    if not backing.available:
        return False
    along = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(along, axis=1)
    outward = np.column_stack((along[:, 1], -along[:, 0])) / lengths[:, None]
    probes = quad[:, None] + np.linspace(.09, .91, 28, dtype=np.float32)[None, :, None] * along[:, None]
    depths = np.float32([-1., 1., 2.4, 4.5]) * max(2., .015 * lengths.min())
    coords = probes[None] + depths[:, None, None, None] * outward[None, :, None]
    if np.any(coords < 0) or np.any(coords > np.float32(source.shape[1::-1]) - 1):
        return False
    tones = sample_lab_float32(source, coords)
    distance = backing.distance(tones, coords)
    outside = np.all(distance[1:] <= backing.tolerance(scale=2., floor=4., ceiling=14.), axis=0)
    transition = np.linalg.norm(tones[0] - tones[1], axis=2)
    exterior = np.linalg.norm(tones[1] - tones[2], axis=2)
    if (outside.mean(axis=1).min() < .70 or (outside & (distance[0] > distance[1] + 11)).mean(axis=1).min() < .50
            or (transition > np.maximum(9., 1.4 * exterior)).mean(axis=1).min() < .65
            or find_faint_paper_outline(source, quad, neighbors) is not None):
        return False
    matrix = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [191, 0], [191, 191], [0, 191]]))
    crop = cv2.cvtColor(cv2.warpPerspective(source, matrix, (192, 192)), cv2.COLOR_BGR2GRAY)
    core = cv2.GaussianBlur(crop, (3, 3), .7)[12:-12, 12:-12]
    tiles = core.reshape(6, 28, 6, 28).transpose(0, 2, 1, 3).reshape(6, 6, 784)
    low, high = np.percentile(tiles, [8, 92], axis=2, keepdims=True)
    span = high - low
    middle = ((tiles > low + .18 * span) & (tiles < high - .18 * span)).mean(axis=2)
    detailed = (span[:, :, 0] >= 26) & (middle >= .26)
    return bool(detailed.sum() >= 24 and min(detailed[0].sum(), detailed[-1].sum(),
                                             detailed[:, 0].sum(), detailed[:, -1].sum()) >= 2)


def locate_paper_lines(
    image: np.ndarray, quad: np.ndarray, neighbors: list[np.ndarray], manifest: Path, *, keep_measured: bool = False,
) -> tuple[np.ndarray, dict] | None:
    """Return a corroborated outline in native pixel coordinates, or retain the original crop."""
    path = manifest.with_name(MODEL)
    if not path.is_file() or not manifest.is_file():
        return None
    height, width = image.shape[:2]
    if min(height, width) < 2 or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return None
    scale = min(1., 1600 / max(height, width))
    if min(height, width) * scale < 2:
        return None
    source = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    span = np.float32(source.shape[1::-1]) - 1
    ratio = span / np.float32([width - 1, height - 1])
    points = np.asarray(quad, dtype=np.float32) * ratio
    directions = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(directions, axis=1)
    shortest = lengths.min()
    if shortest < 40:
        return None
    strips, transforms = [], []
    for start, direction, length in zip(points, directions, lengths, strict=True):
        normal = np.float32([-direction[1], direction[0]]) / length
        along = direction / 127.
        for zoom, shift, flip in _VIEWS:
            across = normal * (shortest / 155.) * zoom
            origin = start + normal * (shortest * shift) - 16 * along - 31.5 * across
            transform = np.column_stack((along, across, origin)).astype(np.float32)
            strip = cv2.warpAffine(source, transform, (160, 64), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            strips.append(strip[:, ::-1] if flip else strip)
            transforms.append(transform)
    batch = np.ascontiguousarray(np.stack(strips).transpose(0, 3, 1, 2), dtype=np.float32) / 127.5 - 1
    try:
        session, digest = _load(manifest, (manifest.stat().st_mtime_ns, path.stat().st_mtime_ns, path.stat().st_size))
        positions, = session.run(["positions"], {"edge_strips": batch})
    except Exception as exc:
        # Missing optional runtimes and invalid deployments must preserve the existing source crop.
        logging.getLogger(__name__).warning("Paper edge inference unavailable: %s", exc)
        return None
    if positions.shape != (12, 20) or not np.isfinite(positions).all():
        return None
    fits, residuals = [], []
    for i, (values, transform) in enumerate(zip(positions, transforms, strict=True)):
        ends, residual = _fit_strip(values[::-1] if _VIEWS[i % 3][2] else values)
        fits.append(cv2.transform(ends[None], transform)[0])
        residuals.append(residual)
    fits = np.array(fits).reshape(4, 3, 2, 2)
    original = np.stack((points, np.roll(points, -1, axis=0)), axis=1)
    lines = np.median(fits, axis=1)
    disagreement = np.linalg.norm(fits - lines[:, None], axis=3).max(axis=(1, 2)) / shortest
    movement = np.linalg.norm(lines - original, axis=2).max(axis=1) / shortest
    errors = np.reshape(residuals, (4, 3)).max(axis=1)
    stable = (disagreement <= .012) & (errors <= 1.4) & (movement <= .18)
    inward = np.column_stack((-directions[:, 1], directions[:, 0])) / lengths[:, None]
    trimmed = np.sum((lines - original).mean(axis=1) * inward, axis=1)
    for side in np.flatnonzero(stable & (trimmed > .025 * shortest)):
        # A crisp picture seam can sit well inside a nearly invisible white paper rim.
        start, end = .5 * (lines[side] + original[side])
        probes = start + np.linspace(.12, .88, 24, dtype=np.float32)[:, None] * (end - start)
        material = sample_lab_float32(source, probes)
        median = np.median(material, axis=0)
        if _paper_stock(median) and np.percentile(np.linalg.norm(material - median, axis=1), 80) <= 8.:
            stable[side] = False
    if stable.sum() < 2:
        return None
    lines[~stable] = original[~stable]
    along = lines[:, 1] - lines[:, 0]
    equations = np.stack((np.roll(along, 1, axis=0), -along), axis=2)
    if np.any(np.abs(np.linalg.det(equations)) < 1):
        return None
    previous = np.roll(lines[:, 0], 1, axis=0)
    offsets = np.linalg.solve(equations, (lines[:, 0] - previous)[..., None])[:, 0]
    fitted = previous + offsets * np.roll(along, 1, axis=0)
    if (not cv2.isContourConvex(fitted) or cv2.contourArea(fitted, oriented=True) <= 0
            or np.any(fitted < 0) or np.any(fitted > span)):
        return None
    fitted = fitted / ratio
    for peer in neighbors:
        hull = cv2.convexHull(np.asarray(peer, dtype=np.float32))
        original_overlap = cv2.intersectConvexConvex(quad, hull)[0]
        if cv2.intersectConvexConvex(fitted, hull)[0] > max(2., original_overlap + .001 * cv2.contourArea(quad)):
            return None
    displacement = np.linalg.norm(fitted - quad, axis=1).max()
    applied = bool(not keep_measured and displacement > max(1.25, .004 * shortest / scale)
                   and localized_paper_backing(image, quad) is None)
    result = fitted if applied else quad
    verified = (stable.all() and disagreement.max() <= .009 and movement.max() <= .028 and errors.max() <= 1.1
                and _exposed_photograph(source, result * ratio, [peer * ratio for peer in neighbors]))
    return result, {
        "model_sha256": digest, "stable_sides": int(stable.sum()), "applied": applied,
        "exposed_photograph": bool(verified),
        "largest_view_disagreement": round(float(disagreement.max()), 5),
        "largest_side_offset": round(float(movement.max()), 5),
    }
