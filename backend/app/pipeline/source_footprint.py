"""Native evidence that an exported quadrilateral follows a print on exposed album backing."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from app.pipeline.confidence import is_sha256
from app.pipeline.geometry import normalized_polygon_overlap, normalized_vertices_to_pixels
from app.pipeline.image_ops import sha256_file
from app.pipeline.print_edges import _edge_band


def _points(outline):
    try:
        values = np.float32([(p["x"], p["y"]) for p in outline])
    except (TypeError, KeyError, ValueError, OverflowError):
        return None
    if (values.shape != (4, 2) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1))
            or not cv2.isContourConvex(values) or cv2.contourArea(values, oriented=True) <= 0):
        return None
    return values


def _binding(mode: dict, source_hash: str, output_hash: str) -> str:
    values = [1, source_hash, output_hash, mode.get("warp_quad"), mode.get("shape"), mode.get("page_to_output")]
    return sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def crop_asset_receipt(mode: dict, source_hash: str, output_hash: str) -> dict:
    return {"revision": 1, "binding": _binding(mode, source_hash, output_hash), "jpeg_sha256": output_hash}


def measure_source_footprint(image: np.ndarray, mode: dict, source_hash: str, output_hash: str) -> dict | None:
    """Require the same exterior material and a localized outward edge on all four sides."""
    points = _points(mode.get("warp_quad"))
    if points is None or not mode.get("page_to_output") or not is_sha256(source_hash) or not is_sha256(output_hash):
        return None
    quad = normalized_vertices_to_pixels(points, *image.shape[1::-1])
    backing = localized_paper_backing(image, quad)
    if backing is None:
        return None
    return crop_asset_receipt(mode, source_hash, output_hash) | {
        "chromatic_backing": bool(np.linalg.norm(backing[1:] - 128.) >= 12.),
    }


def localized_paper_backing(image: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Measure the exterior material only when all four transitions occur at the supplied edges."""
    shortest = np.min(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1))
    depth = np.clip(.016 * shortest, 2., 8.)
    offsets = np.arange(-8, 6, dtype=np.float32)
    samples = [-2.5 * depth, -1.4 * depth, -depth, depth, 1.4 * depth, 2.5 * depth, *offsets]
    bands = [_edge_band(image, start, end, samples) for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True)]
    if any(band is None for band in bands):
        return None
    bands = np.asarray(bands)
    outer = np.median(bands[:, :, :3], axis=2)
    inner = np.median(bands[:, :, 3:6], axis=2)
    backing = np.median(outer, axis=(0, 1))
    exterior = np.linalg.norm(outer - backing, axis=2)
    variation = np.linalg.norm(bands[:, :, 0] - bands[:, :, 2], axis=2)
    jump = np.linalg.norm(inner - outer, axis=2)
    supported = ((jump >= np.maximum(10., 1.5 * variation)) & (exterior < 16.)
                 & (np.linalg.norm(inner - backing, axis=2) > exterior + 7.))
    # A generally strong border could be several pixels outside the saved JPEG. Locate the first
    # sustained departure from the backing on each ray relative to the actual edge being exported.
    contrast = np.linalg.norm(bands[:, :, 6:] - outer[:, :, None], axis=3)
    transition = contrast > np.maximum(5., .5 * jump)[:, :, None]
    consecutive = transition[:, :, :-1] & transition[:, :, 1:]
    position = offsets[np.argmax(consecutive, axis=2)] - .5
    localized = consecutive.any(axis=2) & (np.abs(position) <= 2.) & supported
    if (supported.mean(axis=1).min() < .85 or localized.mean(axis=1).min() < .70
            or np.round(np.percentile(exterior, 85, axis=1), 1).max() > 14.):
        return None
    return backing


@lru_cache(maxsize=512)
def _jpeg_hash(path: Path, modified_ns: int, size: int) -> str:
    return sha256_file(path)


def jpeg_digest(path: Path) -> str:
    stat = path.stat()
    return _jpeg_hash(path, stat.st_mtime_ns, stat.st_size)


def matches_source_footprint(
    receipt: dict, mode: dict, source_hash: str | None, path: str, neighbors: list, *, max_neighbor_overlap: float = .10,
) -> bool:
    if (not isinstance(receipt, dict) or receipt.get("revision") != 1 or not is_sha256(source_hash)
            or not mode.get("page_to_output") or not mode.get("shape")):
        return False
    digest = receipt.get("jpeg_sha256")
    if not is_sha256(digest) or receipt.get("binding") != _binding(mode, source_hash, digest):
        return False
    points = _points(mode.get("warp_quad"))
    if points is None:
        return False
    for neighbor in neighbors:
        peer = _points(neighbor)
        if peer is None:
            return False
        if np.any(points.max(axis=0) < peer.min(axis=0)) or np.any(peer.max(axis=0) < points.min(axis=0)):
            continue
        overlap = normalized_polygon_overlap(points, peer)
        if max(overlap.first_containment, overlap.second_containment) >= max_neighbor_overlap:
            return False
    try:
        return jpeg_digest(Path(path)) == digest
    except (OSError, TypeError, ValueError):
        return False
