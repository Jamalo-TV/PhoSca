"""Page-level substrate modeling and coupled edge-ownership arbitration.

Resolves adjacent-print edge assignment in unshifted optical coordinates so a
print's boundary search cannot jump across a narrow album gap onto a neighbor's
higher-contrast edge, and prevents pale album gutters from being mistaken for
outer print paper rims.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

import cv2
import numpy as np


def sample_lab_float32(image: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Sample image pixels in continuous float32 Lab on OpenCV's [0..255] scale."""
    coords = np.asarray(coordinates, dtype=np.float32)
    shape = coords.shape[:-1]
    flat = coords.reshape(-1, 2)
    if not len(flat):
        return np.empty((*shape, 3), dtype=np.float32)
    chunks = [
        cv2.remap(image, pts[:, 0:1], pts[:, 1:2], cv2.INTER_LINEAR)
        for pts in np.array_split(flat, (len(flat) + 16_383) // 16_384)
    ]
    bgr = np.concatenate(chunks, axis=0)[:, 0].astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)[:, 0]
    lab[:, 0] *= 2.55
    lab[:, 1:] += 128.0
    return lab.reshape(*shape, 3)


def bgr_image_to_lab_float32(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to continuous float32 Lab on OpenCV's [0..255] scale."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab[..., 0] *= 2.55
    lab[..., 1:] += 128.0
    return lab


@dataclass(frozen=True)
class PageSubstrateModel:
    """Smooth illumination-aware Lab model of the album page backing."""

    available: bool
    plane: np.ndarray  # shape (3, 3): rows = [const, x_norm, y_norm], cols = [L, a, b]
    median_lab: np.ndarray  # shape (3,)
    residual_p85: float
    width: int
    height: int
    free_fraction: float

    def is_pale(self) -> bool:
        return bool(
            self.available
            and self.median_lab[0] >= 165.0
            and float(np.linalg.norm(self.median_lab[1:] - 128.0)) <= 24.0
        )

    def predict(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        orig_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 2)
        nx = (flat[:, 0] - 0.5 * (self.width - 1)) / max(self.width, 1)
        ny = (flat[:, 1] - 0.5 * (self.height - 1)) / max(self.height, 1)
        basis = np.column_stack((np.ones(len(flat), dtype=np.float32), nx, ny))
        return (basis @ self.plane).reshape(*orig_shape, 3)

    def distance(self, lab: np.ndarray, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.asarray(lab, dtype=np.float32) - self.predict(points), axis=-1)

    def tolerance(self, *, scale: float = 2.2, floor: float = 1.8, ceiling: float = 14.0) -> float:
        if not self.available:
            return ceiling
        return float(np.clip(scale * self.residual_p85 + 0.85, floor, ceiling))


def _empty_substrate(width: int, height: int) -> PageSubstrateModel:
    zeros = np.zeros((3, 3), dtype=np.float32)
    return PageSubstrateModel(
        available=False,
        plane=zeros,
        median_lab=np.zeros(3, dtype=np.float32),
        residual_p85=99.0,
        width=width,
        height=height,
        free_fraction=0.0,
    )


def estimate_page_substrate(
    image: np.ndarray,
    occupied_polygons: Sequence[np.ndarray] = (),
) -> PageSubstrateModel:
    """Estimate a smooth 2D Lab background plane from unoccupied album pixels."""
    height, width = image.shape[:2]
    if min(height, width) < 24:
        return _empty_substrate(width, height)

    scale = min(1.0, 640.0 / max(height, width))
    sw = max(16, round(width * scale))
    sh = max(16, round(height * scale))
    preview = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    lab = bgr_image_to_lab_float32(preview)

    gain = np.array([(sw - 1) / max(width - 1, 1), (sh - 1) / max(height - 1, 1)], dtype=np.float32)
    occupied = np.zeros((sh, sw), dtype=np.uint8)
    valid_polys: list[np.ndarray] = []
    for polygon in occupied_polygons:
        pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3 or not np.isfinite(pts).all():
            continue
        scaled = np.rint(pts * gain).astype(np.int32)
        cv2.fillPoly(occupied, [scaled], 1)
        valid_polys.append(scaled)

    pad = max(4, round(0.015 * min(sh, sw)))
    apron_band = None
    gutter_band = None
    hull_rim_safe = None
    rim_safe_occupied = None
    layout_density = 0.0
    if occupied.any():
        print_area = np.count_nonzero(occupied)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        # Use a wider exclusion margin when sampling album pixels so a proposal
        # starting inside a print's motif cannot leak its own white paper border into
        # the page substrate estimate.
        rim_safe_pad = max(pad + 6, round(0.042 * min(sh, sw)))
        rim_safe_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * rim_safe_pad + 1, 2 * rim_safe_pad + 1),
        )
        outer_pad = max(rim_safe_pad + 16, round(0.14 * min(sh, sw)))
        outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_pad + 1, 2 * outer_pad + 1))
        rim_safe_occupied = cv2.dilate(occupied, rim_safe_kernel)
        near_prints = cv2.dilate(occupied, outer_kernel) > 0
        occupied = cv2.dilate(occupied, kernel)
        apron_band = near_prints & (rim_safe_occupied == 0)
        if len(valid_polys) >= 2:
            # Prefer gaps among the prints, away from the outer edge of the leaf.
            hull = cv2.convexHull(np.vstack(valid_polys))
            hull_mask = cv2.fillConvexPoly(np.zeros((sh, sw), dtype=np.uint8), hull, 1) > 0
            hull_rim_safe = hull_mask & (rim_safe_occupied == 0)
            gutter_band = hull_mask & (occupied == 0)
            layout_density = print_area / np.count_nonzero(hull_mask)

    frame = np.zeros((sh, sw), dtype=bool)
    margin = max(2, round(0.01 * min(sh, sw)))
    frame[margin : sh - margin, margin : sw - margin] = True
    free = frame & (occupied == 0)
    free_fraction = float(free.mean())
    if free_fraction < 0.035:
        # Try unoccupied outer border ring before declaring substrate unavailable.
        ring = np.zeros((sh, sw), dtype=bool)
        band = max(4, round(0.05 * min(sh, sw)))
        ring[margin : sh - margin, margin : sw - margin] = True
        ring[band : sh - band, band : sw - band] = False
        free = ring & (occupied == 0)
        free_fraction = float(free.mean())
        if np.count_nonzero(free) < 80:
            return _empty_substrate(width, height)

    # In a dense layout the gaps can be narrower than the rim exclusion band.
    # Measure packing within the prints' hull so framing the album on a table
    # does not change which material we sample.
    chosen = free
    if hull_rim_safe is not None and np.count_nonzero(frame & hull_rim_safe) >= 250:
        chosen = frame & hull_rim_safe
    elif (
        gutter_band is not None
        and len(valid_polys) >= 3
        and layout_density >= 0.60
        and np.count_nonzero(free & gutter_band) >= 200
    ):
        chosen = free & gutter_band
    elif rim_safe_occupied is not None and np.count_nonzero(frame & (rim_safe_occupied == 0)) >= 200:
        chosen = frame & (rim_safe_occupied == 0)
    elif apron_band is not None and np.count_nonzero(free & apron_band) >= 120:
        chosen = free & apron_band
    ys, xs = np.nonzero(chosen)
    samples = lab[ys, xs]

    seed_median = np.median(samples, axis=0)
    seed_dist = np.linalg.norm(samples - seed_median, axis=1)
    mad = float(np.median(seed_dist))
    gate = max(12.0, min(32.0, 2.8 * mad + 4.0))
    inliers = seed_dist <= gate
    if np.count_nonzero(inliers) < 60:
        return _empty_substrate(width, height)

    ix = (xs[inliers].astype(np.float32) / max(gain[0], 1e-6) - 0.5 * (width - 1)) / max(width, 1)
    iy = (ys[inliers].astype(np.float32) / max(gain[1], 1e-6) - 0.5 * (height - 1)) / max(height, 1)
    inlier_lab = samples[inliers]
    median_lab = np.median(inlier_lab, axis=0).astype(np.float32)

    # Subsample deterministically for fast linear illumination plane fit.
    step = max(1, len(ix) // 4096)
    basis = np.column_stack((np.ones(len(ix[::step]), dtype=np.float32), ix[::step], iy[::step]))
    plane, *_ = np.linalg.lstsq(basis, inlier_lab[::step], rcond=None)
    plane = plane.astype(np.float32)

    full_basis = np.column_stack((np.ones(len(ix), dtype=np.float32), ix, iy))
    plane_err = np.linalg.norm(inlier_lab - full_basis @ plane, axis=1)
    const_err = np.linalg.norm(inlier_lab - median_lab, axis=1)
    p85_plane = float(np.percentile(plane_err, 85))
    p85_const = float(np.percentile(const_err, 85))
    if not np.isfinite(plane).all() or p85_plane > p85_const + 0.25 or np.max(np.abs(plane[1:])) > 80.0:
        plane = np.vstack((median_lab, np.zeros((2, 3), dtype=np.float32)))
        residual_p85 = p85_const
    else:
        residual_p85 = p85_plane

    if residual_p85 > 22.0:
        return _empty_substrate(width, height)

    return PageSubstrateModel(
        available=True,
        plane=plane,
        median_lab=median_lab,
        residual_p85=residual_p85,
        width=width,
        height=height,
        free_fraction=free_fraction,
    )


@dataclass(frozen=True)
class PeerOpticalEdge:
    """An unshifted optical boundary line belonging to a neighboring print."""

    line_optical: np.ndarray  # unit normal [a, b, c] with a*x + b*y + c > 0 pointing INTO the peer
    start: np.ndarray
    end: np.ndarray
    inward: np.ndarray  # unit vector pointing into the peer
    peer_index: int
    side_index: int
    measured: bool


def _optical_line_from_endpoints(start: np.ndarray, end: np.ndarray, inward: np.ndarray) -> np.ndarray | None:
    line = np.cross(
        np.array([start[0], start[1], 1.0], dtype=np.float64),
        np.array([end[0], end[1], 1.0], dtype=np.float64),
    )
    norm = float(np.linalg.norm(line[:2]))
    if norm < 1e-9:
        return None
    line /= norm
    if float(line[:2] @ inward) < 0:
        line = -line
    return line.astype(np.float64)


def _signed_distance_to_line(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    return points[:, 0] * line[0] + points[:, 1] * line[1] + line[2]


_peer_edge_cache: ContextVar[
    tuple[np.ndarray, PageSubstrateModel | None, dict[bytes, list[PeerOpticalEdge]]] | None
] = ContextVar("peer_edge_cache", default=None)


@contextmanager
def cache_peer_optical_edges(image: np.ndarray, substrate: PageSubstrateModel | None):
    token = _peer_edge_cache.set((image, substrate, {}))
    try:
        yield
    finally:
        _peer_edge_cache.reset(token)


def discover_peer_optical_edges(
    image: np.ndarray,
    target_proposal: np.ndarray,
    neighbor_polygons: Sequence[np.ndarray],
    substrate: PageSubstrateModel | None = None,
) -> list[PeerOpticalEdge]:
    """Pass-1 outer optical-edge discovery for neighbors close to the target print."""
    if not neighbor_polygons:
        return []
    scope = _peer_edge_cache.get()
    cache = scope[2] if scope is not None and scope[0] is image and scope[1] is substrate else None
    t_low = target_proposal.min(axis=0)
    t_high = target_proposal.max(axis=0)
    t_sides = np.linalg.norm(np.roll(target_proposal, -1, axis=0) - target_proposal, axis=1)
    reach = max(140.0, float(t_sides.min()) * 0.25)

    edges: list[PeerOpticalEdge] = []
    for peer_index, polygon in enumerate(neighbor_polygons):
        pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3 or not np.isfinite(pts).all():
            continue
        p_low, p_high = pts.min(axis=0), pts.max(axis=0)
        if np.any(p_high < t_low - reach) or np.any(p_low > t_high + reach):
            continue
        key = pts.tobytes()
        if cache is None:
            fitted = _fit_peer_optical_edges(image, pts, substrate)
        elif key in cache:
            fitted = cache[key]
        else:
            fitted = cache[key] = _fit_peer_optical_edges(image, pts, substrate)
        edges.extend(replace(edge, peer_index=peer_index) for edge in fitted)
    return edges


def _fit_peer_optical_edges(
    image: np.ndarray, pts: np.ndarray, substrate: PageSubstrateModel | None,
) -> list[PeerOpticalEdge]:
    from app.pipeline.geometry import order_quad_cyclic, quad_from_polygon
    from app.pipeline.print_edges import (
        _line_endpoints,
        _observe_print_rim,
        _pale_outside_strip,
        _side_line,
    )

    edges: list[PeerOpticalEdge] = []
    try:
        peer_quad = order_quad_cyclic(pts if len(pts) == 4 else quad_from_polygon(pts)[0])
    except (ValueError, cv2.error):
        return []
    peer_sides = np.linalg.norm(np.roll(peer_quad, -1, axis=0) - peer_quad, axis=1)
    if float(peer_sides.min()) < 16.0:
        return []
    radius = min(56, max(4, round(float(peer_sides.min()) * 0.042)))
    wider = min(130, round(float(peer_sides.min()) * 0.112))

    fitted: list[tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    rings: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for side_idx in range(4):
        start = peer_quad[side_idx]
        end = peer_quad[(side_idx + 1) % 4]
        tangent = end - start
        length = float(np.linalg.norm(tangent))
        if length < 12.0:
            continue
        inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
        line, res = _side_line(image, start, end, radius)
        opt_line = None
        measured = False
        if line is not None:
            # Undo the +0.5 inward pixel-center shift to obtain the exact optical crossing.
            first, last = _line_endpoints(start, end, line)
            opt_first = first - 0.5 * inward
            opt_last = last - 0.5 * inward
            opt_line = _optical_line_from_endpoints(opt_first, opt_last, inward)
            measured = opt_line is not None
            # Also check whether the peer's proposal started inside its motif (pale rim outside).
            if wider >= radius + 4 and not res["ambiguous"] and _pale_outside_strip(image, first, last):
                alt, _ = _side_line(image, first, last, wider, outward_only=True)
                obs = None if alt is None else _observe_print_rim(
                    image, first, last, alt, minimum_transition=5, substrate=substrate,
                )
                if obs is not None:
                    color, _ = obs
                    af, al = _line_endpoints(first, last, alt)
                    a_opt = _optical_line_from_endpoints(af - 0.5 * inward, al - 0.5 * inward, inward)
                    if a_opt is not None:
                        rings[side_idx] = (a_opt, af - 0.5 * inward, al - 0.5 * inward, color)
            fitted.append((opt_line, opt_first, opt_last, inward, measured))
        else:
            if wider >= radius + 4 and not res["ambiguous"]:
                alt, _ = _side_line(image, start, end, wider, outward_only=True)
                obs = None if alt is None else _observe_print_rim(
                    image, start, end, alt, minimum_transition=8, substrate=substrate,
                )
                if obs is not None:
                    color, _ = obs
                    af, al = _line_endpoints(start, end, alt)
                    a_opt = _optical_line_from_endpoints(af - 0.5 * inward, al - 0.5 * inward, inward)
                    if a_opt is not None:
                        rings[side_idx] = (a_opt, af - 0.5 * inward, al - 0.5 * inward, color)
            fallback = _optical_line_from_endpoints(start - 0.5 * inward, end - 0.5 * inward, inward)
            fitted.append((fallback, start - 0.5 * inward, end - 0.5 * inward, inward, False))

    # Promote coherent multi-side pale print rims (handles neighbor masks that started inside motif).
    if len(rings) >= 2:
        coherent = max(
            (
                [idx for idx, (*_, col) in rings.items() if float(np.linalg.norm(col - seed)) <= 14.0]
                for *_, seed in rings.values()
            ),
            key=len,
        )
        if len(coherent) >= 2:
            for idx in coherent:
                a_opt, af, al, _ = rings[idx]
                fitted[idx] = (a_opt, af, al, fitted[idx][3], True)

    for side_idx, (opt_line, opt_first, opt_last, inward, measured) in enumerate(fitted):
        if opt_line is not None:
            edges.append(
                PeerOpticalEdge(
                    line_optical=opt_line,
                    start=opt_first.astype(np.float32),
                    end=opt_last.astype(np.float32),
                    inward=inward.astype(np.float32),
                    peer_index=0,
                    side_index=side_idx,
                    measured=measured,
                )
            )
    return edges


def estimate_own_rim_lab(
    image: np.ndarray,
    fitted_sides: Sequence[tuple[np.ndarray | None, dict]],
    proposal: np.ndarray,
    *,
    exclude_side: int | None = None,
) -> np.ndarray | None:
    """Estimate the print's own edge paper Lab from its other well-supported sides."""
    from app.pipeline.print_edges import _line_endpoints

    height, width = image.shape[:2]
    upper = np.array([width - 1, height - 1], dtype=np.float32)
    collected: list[np.ndarray] = []
    for idx in range(4):
        if idx == exclude_side:
            continue
        line, info = fitted_sides[idx]
        if line is None or info.get("support", 0.0) < 0.72:
            continue
        start, end = proposal[idx], proposal[(idx + 1) % 4]
        first, last = _line_endpoints(start, end, line)
        tangent = last - first
        length = float(np.linalg.norm(tangent))
        if length < 12.0:
            continue
        inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
        mids = first + np.linspace(0.15, 0.85, 36, dtype=np.float32)[:, None] * tangent
        probes = mids[:, None, :] + np.array([1.0, 2.5, 4.0], dtype=np.float32)[None, :, None] * inward
        if np.any((probes < 0) | (probes > upper)):
            continue
        samples = sample_lab_float32(image, probes).reshape(-1, 3)
        med = np.median(samples, axis=0)
        # Keep only sides that have a coherent rim band (either paper rim or consistent edge).
        if float(np.mean(np.linalg.norm(samples - med, axis=1) <= 14.0)) >= 0.75:
            collected.append(med)
    if len(collected) < 2:
        return None
    # Verify at least two sides share a consistent stock color.
    for i, first_color in enumerate(collected):
        matches = [c for c in collected if float(np.linalg.norm(c - first_color)) <= 12.0]
        if len(matches) >= 2:
            return np.median(np.asarray(matches), axis=0).astype(np.float32)
    return None


def _collar_points(
    opt_start: np.ndarray,
    opt_end: np.ndarray,
    inward: np.ndarray,
    offsets: Sequence[float],
    *,
    t_min: float = 0.12,
    t_max: float = 0.88,
    count: int = 48,
) -> np.ndarray:
    tangent = opt_end - opt_start
    span = opt_start + np.linspace(t_min, t_max, count, dtype=np.float32)[:, None] * tangent
    return span[:, None, :] + np.asarray(offsets, dtype=np.float32)[None, :, None] * inward


def _check_corridor_and_overrun(
    image: np.ndarray,
    opt_start: np.ndarray,
    opt_end: np.ndarray,
    inward: np.ndarray,
    substrate: PageSubstrateModel,
    tol: float,
) -> tuple[bool, bool]:
    """Check whether the strip immediately inside this optical edge opens into substrate past corners.

    Returns (corridor_open, edge_overruns_corner).
    """
    height, width = image.shape[:2]
    upper = np.array([width - 1, height - 1], dtype=np.float32)
    tangent = opt_end - opt_start
    length = float(np.linalg.norm(tangent))
    if length < 16.0:
        return False, False
    along = tangent / length

    corridor_open = False
    edge_overruns = False
    # Check both corner ends: before start (negative along) and past end (positive along).
    for origin, direction in ((opt_start, -along), (opt_end, along)):
        # Corridor test: compare just inside the print corner (+2..+8 px along edge)
        # vs just outside the print corner (-2..-8 px past corner), at +0.75 and +1.5 px inward.
        along_out = np.array([2.5, 4.5, 7.0], dtype=np.float32)
        along_in = np.array([-2.5, -4.5, -7.0], dtype=np.float32)
        in_depths = np.array([0.75, 1.5], dtype=np.float32)
        out_depths = np.array([-0.75, -1.5], dtype=np.float32)

        pts_past_in = origin + along_out[:, None, None] * direction + in_depths[None, :, None] * inward
        pts_here_in = origin + along_in[:, None, None] * direction + in_depths[None, :, None] * inward
        pts_past_out = origin + along_out[:, None, None] * direction + out_depths[None, :, None] * inward

        all_pts = np.concatenate((pts_past_in.reshape(-1, 2), pts_here_in.reshape(-1, 2), pts_past_out.reshape(-1, 2)))
        if np.any((all_pts < 0) | (all_pts > upper)):
            continue

        lab_past_in = sample_lab_float32(image, pts_past_in)
        lab_here_in = sample_lab_float32(image, pts_here_in)
        lab_past_out = sample_lab_float32(image, pts_past_out)

        d_past_in_bg = float(np.median(substrate.distance(lab_past_in, pts_past_in)))
        d_here_in_bg = float(np.median(substrate.distance(lab_here_in, pts_here_in)))
        d_past_out_bg = float(np.median(substrate.distance(lab_past_out, pts_past_out)))
        step_across_corner = float(np.median(np.linalg.norm(lab_past_in - lab_here_in, axis=-1)))

        if d_past_in_bg <= tol and d_here_in_bg <= tol and step_across_corner <= max(1.8, 0.75 * tol):
            corridor_open = True
        if d_past_in_bg <= tol and d_past_out_bg >= max(tol + 4.0, 2.0 * d_past_in_bg + 3.0):
            edge_overruns = True

    return corridor_open, edge_overruns


def check_foreign_edge_claim(
    image: np.ndarray,
    proposal_start: np.ndarray,
    proposal_end: np.ndarray,
    line: np.ndarray,
    peer_edges: Sequence[PeerOpticalEdge],
    substrate: PageSubstrateModel | None,
    own_rim_lab: np.ndarray | None,
) -> tuple[bool, float | None, dict]:
    """Determine if a fitted target edge actually snapped onto a neighboring print's edge.

    Returns:
        (is_foreign, peer_optical_offset_from_proposal, details)
        where peer_optical_offset_from_proposal is measured along target's inward normal
        relative to (proposal_start, proposal_end).
    """
    from app.pipeline.print_edges import _line_endpoints

    height, width = image.shape[:2]
    upper = np.array([width - 1, height - 1], dtype=np.float32)
    tangent = proposal_end - proposal_start
    length = float(np.linalg.norm(tangent))
    if length < 12.0:
        return False, None, {}
    along = tangent / length
    inward = np.array([-along[1], along[0]], dtype=np.float32)

    first, last = _line_endpoints(proposal_start, proposal_end, line)
    opt_first = first - 0.5 * inward
    opt_last = last - 0.5 * inward
    opt_line = _optical_line_from_endpoints(opt_first, opt_last, inward)
    if opt_line is None:
        return False, None, {}

    # Mean signed offset of this optical line from the proposal along target's inward vector.
    mid_prop = 0.5 * (proposal_start + proposal_end)
    mid_opt = 0.5 * (opt_first + opt_last)
    cand_opt_offset = float(np.dot(mid_opt - mid_prop, inward))

    # Sample tight collars right beside the optical line (+0.5/+1.5 inward vs -0.5/-1.5 outward)
    # so even a 2-pixel gap is measured cleanly without crossing into the opposite print.
    in_pts = _collar_points(opt_first, opt_last, inward, (0.5, 1.5))
    out_pts = _collar_points(opt_first, opt_last, inward, (-0.5, -1.5))
    if np.any((in_pts < 0) | (in_pts > upper)) or np.any((out_pts < 0) | (out_pts > upper)):
        return False, None, {}

    in_lab = sample_lab_float32(image, in_pts)
    out_lab = sample_lab_float32(image, out_pts)

    has_sub = substrate is not None and substrate.available
    tol = substrate.tolerance() if has_sub else 8.0
    d_in_bg = float(np.median(substrate.distance(in_lab, in_pts))) if has_sub else float("inf")
    d_out_bg = float(np.median(substrate.distance(out_lab, out_pts))) if has_sub else float("inf")
    d_in_own = (
        float(np.median(np.linalg.norm(in_lab - own_rim_lab, axis=-1)))
        if own_rim_lab is not None
        else float("inf")
    )

    corridor_open, edge_overruns = (
        _check_corridor_and_overrun(image, opt_first, opt_last, inward, substrate, tol)
        if has_sub
        else (False, False)
    )

    # 1. Check direct optical-edge collision against any opposing peer edge.
    best_peer: tuple[float, PeerOpticalEdge, float] | None = None
    for peer in peer_edges:
        if float(np.dot(inward, peer.inward)) > -0.88:
            continue
        p_t0 = float(np.dot(peer.start - opt_first, along))
        p_t1 = float(np.dot(peer.end - opt_first, along))
        lo = max(0.0, min(p_t0, p_t1))
        hi = min(length, max(p_t0, p_t1))
        if hi - lo < 0.25 * length:
            continue
        span_pts = opt_first + np.linspace(lo, hi, 24, dtype=np.float32)[:, None] * along
        # Distance from target optical edge to peer optical edge (positive = inside peer).
        dist_to_peer = _signed_distance_to_line(span_pts, peer.line_optical)
        mean_abs_dist = float(np.mean(np.abs(dist_to_peer)))
        # Either exact shared optical edge (<= 1.75 px) OR target crossed into the peer.
        if mean_abs_dist <= 1.75 or float(np.mean(dist_to_peer)) > 0.75:
            # Compute peer's optical offset relative to target's proposal along target's inward vector.
            peer_offset_at_mid = cand_opt_offset - float(np.median(dist_to_peer))
            if best_peer is None or mean_abs_dist < best_peer[0]:
                best_peer = (mean_abs_dist, peer, peer_offset_at_mid)

    if best_peer is not None:
        mean_abs_dist, peer, peer_opt_offset = best_peer
        # Peer owns this optical line only when target's inward side is album substrate (gap)
        # while target's outward side (peer's interior) is distinct print material.
        # Overlapping prints and gap=0 touching prints have print material (not substrate)
        # on target's inward side, so they are intentionally handled by _neighbor_occlusion.
        inverted_material = (
            has_sub
            and d_in_bg <= tol
            and d_out_bg >= max(tol + 3.5, 2.0 * d_in_bg + 2.5)
        )
        closer_to_bg_than_own = (own_rim_lab is None) or (d_in_bg + 0.35 < d_in_own)
        if inverted_material and (closer_to_bg_than_own or corridor_open or edge_overruns):
            return True, peer_opt_offset, {
                "reason": "shared_peer_optical_edge",
                "peer_index": peer.peer_index,
                "peer_measured": peer.measured,
                "optical_distance_px": round(mean_abs_dist, 3),
                "inward_bg_dist": round(d_in_bg, 3),
                "outward_bg_dist": round(d_out_bg, 3),
                "corridor_open": corridor_open,
                "edge_overruns": edge_overruns,
            }

    # 2. Unpaired foreign-edge check (handles an adjacent print even without a neighbor mask).
    # Requires BOTH inverted material direction AND topological proof (open substrate corridor
    # plus corner overrun) so a printed stripe matching backing color inside a print is safe.
    if (
        has_sub
        and d_in_bg <= tol
        and d_out_bg >= max(tol + 5.0, 2.5 * d_in_bg + 4.0)
        and corridor_open
        and edge_overruns
        and (own_rim_lab is None or d_in_bg + 0.35 < d_in_own)
    ):
        return True, cand_opt_offset, {
            "reason": "inverted_material_open_corridor",
            "inward_bg_dist": round(d_in_bg, 3),
            "outward_bg_dist": round(d_out_bg, 3),
            "corridor_open": True,
            "edge_overruns": True,
        }

    return False, None, {}


def is_substrate_masquerading_as_rim(
    rim_lab: np.ndarray,
    outside_lab: np.ndarray,
    strip_points: np.ndarray,
    outside_points: np.ndarray,
    substrate: PageSubstrateModel | None,
) -> bool:
    """Reject a pale album gutter that `_observe_print_rim` mistook for a white print rim.

    On a pale album page (e.g. white album cardstock around borderless prints),
    the white page gutter matches local page substrate while the region beyond
    an outward candidate line is a darker neighboring photo or page binding.
    """
    if substrate is None or not substrate.available or not substrate.is_pale():
        return False
    tol = substrate.tolerance(scale=3.2, floor=5.5, ceiling=14.0)
    d_rim_bg = float(np.median(substrate.distance(rim_lab, strip_points)))
    d_out_bg = float(np.median(substrate.distance(outside_lab, outside_points)))
    # If the proposed "rim" matches the pale album substrate AND the outside is
    # noticeably further from substrate (a neighbor print or dark scan edge), it is a gutter!
    if d_rim_bg <= tol and d_out_bg >= max(tol + 6.0, 2.0 * d_rim_bg + 5.0):
        return True
    return False


def detect_interior_gutter_split(
    image: np.ndarray,
    quad: np.ndarray,
    substrate: PageSubstrateModel | None,
) -> tuple[np.ndarray, dict] | None:
    """Detect a full-span backing/pocket seam slicing off a secondary scene inside a quad.

    Intended for merged proposals caused by detector downsampling (e.g. stacked
    photo pockets or narrow album gutters). Only reports high-confidence,
    full-width uniform backing bands separating two distinct textured regions.
    """
    if substrate is None or not substrate.available:
        return None
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    width = max(32, round(float(max(sides[0], sides[2]))))
    height = max(32, round(float(max(sides[1], sides[3]))))
    scale = min(1.0, 640.0 / max(width, height))
    rw = max(32, round(width * scale))
    rh = max(32, round(height * scale))
    dst = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    try:
        mat = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
        inv = np.linalg.inv(mat)
    except (cv2.error, np.linalg.LinAlgError):
        return None

    patch = cv2.warpPerspective(image, mat, (rw, rh), flags=cv2.INTER_LINEAR)
    lab = bgr_image_to_lab_float32(patch)
    tol = substrate.tolerance(scale=2.6, floor=5.0, ceiling=16.0)

    # Map rectified pixel grid back to page coordinates to evaluate local illumination plane.
    yy, xx = np.mgrid[:rh, :rw].astype(np.float32)
    hom = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ inv.T
    page_pts = hom[..., :2] / np.where(np.abs(hom[..., 2:3]) > 1e-6, hom[..., 2:3], 1.0)
    bg_dist = substrate.distance(lab, page_pts)
    is_bg = bg_dist <= tol

    best: tuple[float, np.ndarray, dict] | None = None
    for axis, side_names in ((0, ("top", "bottom")), (1, ("left", "right"))):
        # axis=0 scans rows (horizontal seam); axis=1 scans columns (vertical seam).
        length = rh if axis == 0 else rw
        span = rw if axis == 0 else rh
        if length < 64 or span < 48:
            continue
        trim_span = max(2, round(0.06 * span))
        if axis == 0:
            row_bg_frac = is_bg[:, trim_span : span - trim_span].mean(axis=1)
            row_non_bg = (~is_bg[:, trim_span : span - trim_span]).mean(axis=1)
        else:
            row_bg_frac = is_bg[trim_span : span - trim_span, :].mean(axis=0)
            row_non_bg = (~is_bg[trim_span : span - trim_span, :]).mean(axis=0)

        seam_mask = row_bg_frac >= 0.88
        # Find contiguous seam runs in [5%..40%] or [60%..95%] of length.
        padded = np.r_[False, seam_mask, False]
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        min_seam_px = max(3, round(0.008 * length))
        for s, e in zip(starts, ends, strict=True):
            band_w = int(e - s)
            if band_w < min_seam_px or band_w > 0.18 * length:
                continue
            center_ratio = 0.5 * (s + e) / length
            if not (0.06 <= center_ratio <= 0.40 or 0.60 <= center_ratio <= 0.94):
                continue
            # Both sides of the seam must contain real non-background scene material.
            before_scene = float(row_non_bg[:s].mean()) if s >= 6 else 0.0
            after_scene = float(row_non_bg[e:].mean()) if length - e >= 6 else 0.0
            if before_scene < 0.55 or after_scene < 0.55:
                continue
            # Keep the larger side of the seam as the primary print suggestion.
            if s >= length - e:
                # Seam is near bottom/right -> keep [0 .. s - 1]
                cut_side = side_names[1]
                kept_rect = (
                    np.float32([[0, 0], [rw - 1, 0], [rw - 1, s - 1], [0, s - 1]])
                    if axis == 0
                    else np.float32([[0, 0], [s - 1, 0], [s - 1, rh - 1], [0, rh - 1]])
                )
            else:
                # Seam is near top/left -> keep [e .. length - 1]
                cut_side = side_names[0]
                kept_rect = (
                    np.float32([[0, e], [rw - 1, e], [rw - 1, rh - 1], [0, rh - 1]])
                    if axis == 0
                    else np.float32([[e, 0], [rw - 1, 0], [rw - 1, rh - 1], [e, rh - 1]])
                )
            suggested = cv2.perspectiveTransform(kept_rect.reshape(1, 4, 2), inv)[0].astype(np.float32)
            score = float(row_bg_frac[s:e].mean()) * min(before_scene, after_scene)
            details = {
                "cut_side": cut_side,
                "seam_width_px": round(band_w / scale, 2),
                "seam_support": round(float(row_bg_frac[s:e].mean()), 4),
                "primary_scene_fraction": round(max(before_scene, after_scene), 4),
                "secondary_scene_fraction": round(min(before_scene, after_scene), 4),
            }
            if best is None or score > best[0]:
                best = (score, suggested, details)

    if best is None:
        return None
    return best[1], best[2]
