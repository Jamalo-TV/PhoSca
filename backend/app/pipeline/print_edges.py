"""Locate the outer edges of a proposed print in the source image."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from app.pipeline.edge_ownership import (
    PageSubstrateModel,
    PeerOpticalEdge,
    bgr_image_to_lab_float32,
    check_foreign_edge_claim,
    discover_peer_optical_edges,
    estimate_own_rim_lab,
    estimate_page_substrate,
    is_substrate_masquerading_as_rim,
)


def _side_line(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, radius: int, *, outward_only: bool = False,
    rim_color: np.ndarray | None = None,
    min_offset: float | None = None,
    inward_radius: int | None = None,
    allow_faint_step: bool = False,
    substrate: PageSubstrateModel | None = None,
    own_rim_lab: np.ndarray | None = None,
) -> tuple[np.ndarray | None, dict]:
    length = float(np.linalg.norm(end - start))
    along = (end - start) / length
    inward = np.array([-along[1], along[0]], dtype=np.float32)
    positions = np.linspace(0.035, 0.965, min(112, max(24, int(length / 3))), dtype=np.float32) * length
    out_radius = radius
    in_radius = max(radius, inward_radius) if inward_radius is not None else radius
    margin = 4 if (rim_color is not None or allow_faint_step) else 2
    offsets = np.arange(-out_radius - margin, in_radius + margin + 1, dtype=np.float32)
    coordinates = start + positions[:, None, None] * along + offsets[None, :, None] * inward
    valid = ((coordinates >= 0) & (coordinates <= np.array(image.shape[1::-1]) - 1)).all(axis=2)
    colors = cv2.remap(image, coordinates[:, :, 0].copy(), coordinates[:, :, 1].copy(), cv2.INTER_LINEAR)
    if allow_faint_step:
        lab = bgr_image_to_lab_float32(colors)
    else:
        lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB).astype(np.float32)
    gradients = np.linalg.norm(np.diff(lab, axis=1), axis=2)
    gradients *= valid[:, 1:] & valid[:, :-1]
    min_grad = 1.35 if allow_faint_step else 2.0
    middle = gradients[:, 1:-1]
    peaks = (middle >= gradients[:, :-2]) & (middle > gradients[:, 2:])
    peaks &= middle >= np.maximum(min_grad, 2.0 * np.median(gradients, axis=1, keepdims=True))
    opt_positions = offsets[1:-2] + 0.5
    peaks &= (opt_positions >= -out_radius - 0.5) & (opt_positions <= in_radius + 0.5)
    if outward_only:
        peaks &= offsets[1:-2] < -3
    if min_offset is not None:
        peaks &= opt_positions > min_offset
    if allow_faint_step and substrate is not None and substrate.available:
        # Require a directed substrate-to-print transition so an inward rescue never
        # skips past the faint outer paper edge onto a higher-contrast inner motif edge.
        bg_pred = substrate.predict(coordinates[:, 1:-2, :])
        tol = substrate.tolerance()
        d_out_bg = np.linalg.norm(lab[:, 1:-2, :] - bg_pred, axis=2)
        d_in_bg = np.linalg.norm(lab[:, 2:-1, :] - bg_pred, axis=2)
        directed = (d_out_bg <= tol) & (d_in_bg > d_out_bg + 0.6)
        if own_rim_lab is not None:
            d_in_own = np.linalg.norm(lab[:, 2:-1, :] - own_rim_lab, axis=2)
            d_out_own = np.linalg.norm(lab[:, 1:-2, :] - own_rim_lab, axis=2)
            directed &= (d_in_own <= max(8.0, tol + 3.0)) & (d_in_own + 0.4 < d_out_own)
        peaks &= directed
    if allow_faint_step and np.mean(peaks.any(axis=1)) < 0.55 and lab.shape[1] >= 7:
        # Soft optical or JPEG-blurred low-contrast paper steps spread across 2 pixels;
        # a 2-pixel plateau difference restores SNR without shifting the optical center.
        left_band = 0.5 * (lab[:, :-3] + lab[:, 1:-2])
        right_band = 0.5 * (lab[:, 2:-1] + lab[:, 3:])
        plateau_grad = np.zeros_like(gradients)
        plateau_grad[:, 1:-1] = np.linalg.norm(right_band - left_band, axis=2)
        plateau_grad *= valid[:, 1:] & valid[:, :-1]
        p_mid = plateau_grad[:, 1:-1]
        p_peaks = (p_mid >= plateau_grad[:, :-2]) & (p_mid > plateau_grad[:, 2:])
        p_peaks &= p_mid >= np.maximum(1.5, 2.0 * np.median(plateau_grad, axis=1, keepdims=True))
        p_peaks &= (opt_positions >= -out_radius - 0.5) & (opt_positions <= in_radius + 0.5)
        if outward_only:
            p_peaks &= offsets[1:-2] < -3
        if min_offset is not None:
            p_peaks &= opt_positions > min_offset
        if substrate is not None and substrate.available:
            bg_pred = substrate.predict(coordinates[:, 1:-2, :])
            tol = substrate.tolerance()
            d_out_bg = np.linalg.norm(left_band - bg_pred, axis=2)
            d_in_bg = np.linalg.norm(right_band - bg_pred, axis=2)
            directed_p = (d_out_bg <= tol) & (d_in_bg > d_out_bg + 0.6)
            if own_rim_lab is not None:
                d_in_own = np.linalg.norm(right_band - own_rim_lab, axis=2)
                d_out_own = np.linalg.norm(left_band - own_rim_lab, axis=2)
                directed_p &= (d_in_own <= max(8.0, tol + 3.0)) & (d_in_own + 0.4 < d_out_own)
            p_peaks &= directed_p
        if np.mean(p_peaks.any(axis=1)) > np.mean(peaks.any(axis=1)):
            gradients, middle, peaks = plateau_grad, p_mid, p_peaks
    if rim_color is not None:
        # Verify which side of a transition belongs to the paper of this print.
        # Blur and a cast-shadow boundary can otherwise outscore the print edge.
        distance = np.linalg.norm(lab - rim_color, axis=2)
        inside = (distance[:, 3:-1] <= 13) & (distance[:, 4:] <= 13)
        outside = (distance[:, 1:-3] > 7) & (distance[:, :-4] > 7)
        peaks[:, :-1] &= inside & outside & valid[:, 4:] & valid[:, :-4]
        peaks[:, -1] = False
    strengths = np.where(peaks, middle, 0)
    # Keep competing peaks separate until a line has been supported across the side.
    columns = np.argsort(strengths, axis=1, kind="stable")[:, -4:] + 1
    rows = np.arange(len(positions))[:, None]
    left, center, right = (gradients[rows, columns + shift] for shift in (-1, 0, 1))
    curvature = left + right - 2 * center
    subpixel = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(center), where=curvature < -1e-3)
    distances = offsets[columns] + 0.5 + np.clip(subpixel, -0.5, 0.5)
    usable = peaks[rows, columns - 1]
    evidence = {"support": 0.0, "ambiguous": False, "corner_support": None,
                "maximum_residual_px": None, "search_radius_px": max(out_radius, in_radius)}
    if np.mean(usable.any(axis=1)) < 0.55:
        return None, evidence

    # Deterministic RANSAC hypotheses from separated portions of the same side.
    def anchors(first: float, last: float) -> tuple[np.ndarray, np.ndarray]:
        rows = np.unique(np.linspace(first, last, 8).astype(int))
        row, peak = np.nonzero(usable[rows])
        return positions[rows[row]], distances[rows[row], peak]

    count = len(positions) - 1
    first_pos, first_dist = anchors(0, 0.33 * count)
    last_pos, last_dist = anchors(0.67 * count, count)
    if not len(first_pos) or not len(last_pos):
        return None, evidence
    slopes = ((last_dist[None, :] - first_dist[:, None]) / (last_pos[None, :] - first_pos[:, None])).ravel()
    starts = (first_dist[:, None] - slopes.reshape(len(first_pos), -1) * first_pos[:, None]).ravel()
    ends = starts + length * slopes
    plausible = (
        (np.minimum(starts, ends) >= -out_radius - 0.5)
        & (np.maximum(starts, ends) <= in_radius + 0.5)
        & (np.abs(slopes) <= 0.13)
    )
    if min_offset is not None:
        plausible &= np.minimum(starts, ends) > min_offset
    starts, slopes = starts[plausible], slopes[plausible]
    if not len(starts):
        return None, evidence

    hypotheses = starts[:, None] + slopes[:, None] * positions
    delta = np.where(usable, np.abs(hypotheses[:, :, None] - distances), np.inf)
    inliers = delta.min(axis=2) <= 1.1
    support = inliers.mean(axis=1)
    weights = np.clip(np.log1p(center) / np.log(48.0), 0.0, 1.0)
    strength = np.where(delta <= 1.1, weights, 0).max(axis=2).mean(axis=1)
    # Evidence needs to be distributed over the side, even when its center is distinctive.
    coverage = np.stack([part.mean(axis=1) for part in np.array_split(inliers, 4, axis=1)], axis=1)
    residual_score = (1 - np.minimum(delta.min(axis=2), 1)).mean(axis=1)
    norm_radius = max(out_radius, in_radius)
    quality = 0.64 * support + 0.28 * strength + 0.08 * residual_score - 0.035 * np.abs(hypotheses).mean(axis=1) / norm_radius
    distributed = (support >= 0.66) & (coverage.min(axis=1) >= 0.28)
    if rim_color is not None:
        # Matching paper can hide the end of a seam where two prints meet.
        # Only one end can be inferred. Its adjacent edge must corroborate it.
        distributed |= ((support >= 0.78) & (coverage[:, 1:3].min(axis=1) >= 0.8)
                        & (coverage[:, [0, 3]].max(axis=1) >= 0.8))
    quality = np.where(distributed, quality, -1.0)
    winner = int(np.argmax(quality))
    evidence["support"] = round(float(support[winner]), 4)
    if quality[winner] < 0:
        return None, evidence
    separation = np.abs(hypotheses - hypotheses[winner]).mean(axis=1)
    competitors = (separation >= 2.4) & (quality >= quality[winner] - 0.045)
    if competitors.any():
        evidence["ambiguous"] = True
        return None, evidence

    nearest = distances[np.arange(len(positions)), delta[winner].argmin(axis=1)]
    chosen = inliers[winner]
    corner_span = int(np.ceil(0.12 * len(chosen)))
    start_support = round(float(chosen[:corner_span].mean()), 4)
    end_support = round(float(chosen[-corner_span:].mean()), 4)
    evidence.update(corner_support=min(start_support, end_support), start_support=start_support, end_support=end_support)
    fitted = np.column_stack([positions[chosen], nearest[chosen]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(fitted, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    slope = vy / vx
    origin = y0 - slope * x0
    residuals = np.abs(fitted[:, 1] - origin - slope * fitted[:, 0])
    evidence["maximum_residual_px"] = round(float(residuals.max()), 4)
    if np.percentile(residuals, 90) > 1.05:
        return None, evidence
    # The transition is measured between pixels. Start at the first print pixel center.
    first = start + inward * (origin + 0.5)
    last = end + inward * (origin + length * slope + 0.5)
    line = np.cross([*first, 1.0], [*last, 1.0])
    return line / np.linalg.norm(line[:2]), evidence


def _observe_print_rim(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, line: np.ndarray, *, minimum_transition: float,
    substrate: PageSubstrateModel | None = None,
    neighbor_polygons: Sequence[np.ndarray] = (),
) -> tuple[np.ndarray, float] | None:
    """Require material between an expanded line and the original proposal."""
    tangent = end - start
    inward = np.array([-tangent[1], tangent[0]], np.float32) / np.linalg.norm(tangent)
    positions = start + np.linspace(0.16, 0.84, 64, dtype=np.float32)[:, None] * tangent
    projected = -(positions @ line[:2] + line[2]) / float(line[:2] @ inward)
    depth = float(np.percentile(-projected, 15))
    if depth <= 4:
        return None
    offsets = np.column_stack((projected - 4, projected * 0.76, projected * 0.49, projected * 0.24))
    coordinates = positions[:, None, :] + offsets[:, :, None] * inward
    if np.any((coordinates < 0) | (coordinates > np.array(image.shape[1::-1]) - 1)):
        return None
    x, y = (coordinates[:, :, axis].astype(np.float32) for axis in (0, 1))
    strip = cv2.remap(image, x, y, cv2.INTER_LINEAR)
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = lab[:, 1:]
    rim = np.median(inside, axis=(0, 1))
    if rim[0] < 165 or np.linalg.norm(rim[1:] - 128) > 24:
        return None
    uniform = np.linalg.norm(inside - rim, axis=2) <= 13
    transition = np.linalg.norm(lab[:, 0] - inside[:, 0], axis=1)
    if np.mean(uniform) < 0.78 or np.mean(transition > minimum_transition) < 0.75:
        return None
    # Guard against white/pale album gutters being mistaken for a white photo border
    # when the outward search hits a neighboring photo or dark page edge.
    if substrate is not None and substrate.available:
        lab_f = bgr_image_to_lab_float32(strip)
        if is_substrate_masquerading_as_rim(
            lab_f[:, 1:], lab_f[:, 0], coordinates[:, 1:, :], coordinates[:, 0, :], substrate,
        ):
            return None
    if neighbor_polygons:
        outside_pts = coordinates[:, 0, :]
        for poly in neighbor_polygons:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(pts) < 3:
                continue
            low, high = pts.min(axis=0), pts.max(axis=0)
            if np.any(outside_pts.max(axis=0) < low) or np.any(outside_pts.min(axis=0) > high):
                continue
            hits = sum(cv2.pointPolygonTest(pts, (float(px), float(py)), False) >= 0 for px, py in outside_pts[::4])
            if hits >= max(4, len(outside_pts[::4]) // 2):
                # Outside the expanded line lies a neighboring print. Only allow this if
                # the rim itself is clearly distinct from a pale album substrate.
                if substrate is None or not substrate.available or substrate.is_pale():
                    if substrate is None or not substrate.available:
                        return None
                    lab_f = bgr_image_to_lab_float32(strip)
                    if float(np.median(substrate.distance(lab_f[:, 1:], coordinates[:, 1:, :]))) <= substrate.tolerance(
                        scale=2.8, floor=5.0, ceiling=14.0
                    ):
                        return None
    return rim, depth


def _line_endpoints(start: np.ndarray, end: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = end - start
    inward = np.array([-tangent[1], tangent[0]], np.float32) / np.linalg.norm(tangent)
    offsets = -((np.array([start, end]) @ line[:2] + line[2]) / (line[:2] @ inward))
    first, last = np.array([start, end]) + offsets[:, None] * inward
    return first.astype(np.float32), last.astype(np.float32)


def _pale_outside_strip(image: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    tangent = end - start
    inward = np.array([-tangent[1], tangent[0]], np.float32) / np.linalg.norm(tangent)
    positions = start + np.linspace(0.15, 0.85, 48, dtype=np.float32)[:, None] * tangent
    coordinates = positions[:, None, :] - np.array([3.0, 5.0], dtype=np.float32)[None, :, None] * inward
    if np.any((coordinates < 0) | (coordinates > np.array(image.shape[1::-1]) - 1)):
        return False
    sampled = cv2.remap(image, coordinates[:, :, 0].copy(), coordinates[:, :, 1].copy(), cv2.INTER_LINEAR)
    levels = cv2.cvtColor(sampled, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    color = np.median(levels, axis=0)
    return bool(color[0] >= 165 and np.linalg.norm(color[1:] - 128) <= 24
                and np.mean(np.linalg.norm(levels - color, axis=1) <= 13) >= 0.75)


def missing_corner_material(image: np.ndarray, quad: np.ndarray) -> bool:
    """Detect clear rounded or chipped corners that a rectangular warp would fill with page."""
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    directions = sides / lengths[:, None]
    min_len = float(lengths.min())
    scales = [float(np.clip(min_len * 0.006, 2., 10.))]
    if min_len >= 180.0:
        deep = float(np.clip(min_len * 0.024, 11., 18.))
        if deep > scales[0] + 2.0:
            scales.append(deep)
    offsets = np.array([[-0.7, 0], [0.7, 0], [0, 0], [0, -0.7], [0, 0.7]], dtype=np.float32)
    upper = np.array(image.shape[1::-1]) - 2
    for scale_idx, depth in enumerate(scales):
        for index, corner in enumerate(quad):
            first, second = depth * directions[index], -depth * directions[index - 1]
            diagonal = first + second
            points = np.array([
                corner - 1.3 * diagonal, corner + 0.75 * diagonal, corner + 3 * diagonal,
                corner + 5 * first + second, corner + first + 5 * second,
            ], dtype=np.float32)
            if np.any((points < 1) | (points > upper)):
                continue
            positions = points[:, None, :] + offsets
            colors = cv2.remap(image, positions[:, :, 0].copy(), positions[:, :, 1].copy(), cv2.INTER_LINEAR)
            exterior, tip, *interior = np.median(cv2.cvtColor(colors, cv2.COLOR_BGR2LAB), axis=1)
            interior = np.array(interior)
            rim = np.median(interior, axis=0)
            if (np.linalg.norm(exterior - tip) <= 9
                    and np.linalg.norm(tip - rim) >= 17
                    and np.max(np.linalg.norm(interior - rim, axis=1)) <= 12):
                if scale_idx == 0:
                    return True
                # For deeper corner probes, require the midway point along the diagonal
                # to also match exterior backing so dark corner scene details are not flagged.
                mid = corner + 1.5 * diagonal
                if np.all((mid >= 1) & (mid <= upper)):
                    mid_pts = mid[None, :] + offsets
                    mid_col = np.median(
                        cv2.cvtColor(
                            cv2.remap(image, mid_pts[:, 0:1].copy(), mid_pts[:, 1:2].copy(), cv2.INTER_LINEAR),
                            cv2.COLOR_BGR2LAB,
                        )[:, 0],
                        axis=0,
                    )
                    if np.linalg.norm(exterior - mid_col) <= 9:
                        return True
    return False


def _sample_lab(image: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    coordinates = coordinates.astype(np.float32, copy=False)
    # OpenCV remap limits the length of its destination axes.
    samples = np.concatenate([
        cv2.remap(image, points[:, 0:1], points[:, 1:2], cv2.INTER_LINEAR)
        for points in np.array_split(coordinates, (len(coordinates) + 16_383) // 16_384)
    ])
    return cv2.cvtColor(samples, cv2.COLOR_BGR2LAB)[:, 0].astype(np.float32)


def observed_rim_points(
    image: np.ndarray, quad: np.ndarray, points: np.ndarray, observed_sides: dict[int, tuple[np.ndarray, float]],
) -> np.ndarray:
    """Verify disputed mask pixels against the source stock of a fitted outer edge."""
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    directions = sides / lengths[:, None]
    inward = np.column_stack((-directions[:, 1], directions[:, 0]))
    upper = np.array(image.shape[1::-1]) - 1
    confirmed = np.zeros(len(points), dtype=bool)
    for index, (stock, observed_depth) in observed_sides.items():
        delta = points - quad[index]
        depth, along = delta @ inward[index], delta @ directions[index]
        reach = min(observed_depth, 0.075 * float(lengths.min()), 24.)
        candidates = np.flatnonzero(
            ~confirmed & (depth > 0) & (depth <= reach) & (along >= 0) & (along <= lengths[index])
        )
        if not len(candidates):
            continue
        edge = quad[index] + along[candidates, None] * directions[index]
        end = depth[candidates, None]
        start = np.minimum(.8, end * .25)
        steps = max(4, int(np.ceil(reach / 1.5)) + 1)
        depths = start + (end - start) * np.linspace(0., 1., steps)
        offsets = np.column_stack((depths, np.broadcast_to([-2., -3.5], (len(candidates), 2))))
        probes = edge[:, None, :] + offsets[:, :, None] * inward[index]
        in_frame = ((probes >= 0) & (probes <= upper)).all(axis=(1, 2))
        if not in_frame.any():
            continue
        distances = np.linalg.norm(
            _sample_lab(image, probes[in_frame].reshape(-1, 2)).reshape(-1, steps + 2, 3) - stock, axis=2,
        )
        continuous_stock = (distances[:, :steps] <= 11).all(axis=1)
        exterior_transition = (distances[:, steps:] >= 10).all(axis=1)
        confirmed[candidates[in_frame]] = continuous_stock & exterior_transition
    return confirmed


def _is_pale_stock(color: np.ndarray) -> bool:
    return color[0] >= 185 and np.max(np.abs(color[1:] - 128)) <= 21


def print_corner_coverage(image: np.ndarray, quad: np.ndarray) -> tuple[bool, bool]:
    """Return whether stock is missing at a corner and whether a holder is visible."""
    sides = np.roll(quad, -1, axis=0) - quad
    directions = sides / np.linalg.norm(sides, axis=1)[:, None]
    inward = np.column_stack((-directions[:, 1], directions[:, 0]))
    edge_positions = quad[:, None, :] + np.linspace(.17, .83, 32)[None, :, None] * sides[:, None, :]
    edge_positions += 2.75 * inward[:, None, :]
    edges = _sample_lab(image, edge_positions.reshape(-1, 2)).reshape(4, 32, 3)
    stock = np.median(edges, axis=(0, 1))
    support = (np.linalg.norm(edges - stock, axis=2) <= 13).mean(axis=1)
    if not _is_pale_stock(stock) or np.min(support) < .78:
        return False, False
    height, width = image.shape[:2]
    outside = edge_positions - 5.5 * inward[:, None, :]
    outside_in_frame = ((outside >= 0) & (outside <= [width - 1, height - 1])).all(axis=(1, 2))
    background = np.median(_sample_lab(image, outside.reshape(-1, 2)).reshape(4, 32, 3), axis=1)
    adjoining = np.stack((background, np.roll(background, 1, axis=0)), axis=1)
    known_background = outside_in_frame & np.roll(outside_in_frame, 1)
    previous = -np.roll(directions, 1, axis=0)
    offsets = np.array([[2.5, 2.5], [5.0, 2.5], [2.5, 5.0]])
    tips = quad[:, None] + directions[:, None] * offsets[None, :, :1] + previous[:, None] * offsets[None, :, 1:]
    tips = _sample_lab(image, tips.reshape(-1, 2)).reshape(4, 3, 3)
    material = np.median(tips, axis=1)
    different = np.linalg.norm(material - stock, axis=1) >= 24
    coherent = np.max(np.linalg.norm(tips - material[:, None], axis=2), axis=1) <= 15
    candidates = different & coherent
    stock_covered = False
    if candidates.any():
        # A holder crosses the outside of both adjoining edges.
        exterior = np.stack((quad + 4 * directions - 2 * inward,
                             quad + 4 * previous - 2 * np.roll(inward, 1, axis=0)), axis=1)[candidates]
        in_frame = ((exterior >= 0) & (exterior <= [width - 1, height - 1])).all(axis=(1, 2))
        colors = _sample_lab(image, exterior.reshape(-1, 2)).reshape(-1, 2, 3)
        same_material = (np.linalg.norm(colors - material[candidates, None], axis=2) <= 18).all(axis=1)
        covered = in_frame & same_material
        stock_covered = bool(np.any(covered))
        # A clipped corner can expose backing on both sides of the missing stock.
        distinct_holder = (np.linalg.norm(adjoining[candidates] - material[candidates, None], axis=2) >= 20).all(axis=1)
        if np.any(covered & known_background[candidates] & distinct_holder):
            return True, True
    outlined = _outlined_corner_mount(image, quad, directions, previous, stock, adjoining, known_background)
    return stock_covered or outlined, outlined


def _outlined_corner_mount(
    image: np.ndarray, quad: np.ndarray, directions: np.ndarray, previous: np.ndarray,
    stock: np.ndarray, adjoining: np.ndarray, known_background: np.ndarray,
) -> bool:
    """Trace an outline of different color from both outside arms into a print corner."""
    shortest = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).min()
    reach = int(np.clip(round(.14 * shortest), 16, 50))
    offsets = np.arange(-10, reach + 1, dtype=np.float32)
    first, second = np.meshgrid(offsets, offsets)
    first_arm = (first >= 5) & (second <= -2)
    second_arm = (second >= 5) & (first <= -2)
    interior = (first >= 3) & (second >= 3)
    upper = np.array(image.shape[1::-1]) - 1
    for index in np.flatnonzero(known_background):
        points = quad[index] + first[..., None] * directions[index] + second[..., None] * previous[index]
        in_frame = ((points >= 0) & (points <= upper)).all(axis=2)
        colors = _sample_lab(image, points.reshape(-1, 2)).reshape(*points.shape[:2], 3)[..., 1:]
        colored = np.linalg.norm(colors - stock[1:], axis=2) >= 22
        for neighbor in adjoining[index]:
            colored &= np.linalg.norm(colors - neighbor[1:], axis=2) >= 18
        count, labels = cv2.connectedComponents((colored & in_frame).astype(np.uint8))
        crosses = np.ones(count, dtype=bool)
        crosses[0] = False
        for region in (first_arm, second_arm, interior):
            crosses &= np.bincount(labels[region], minlength=count) >= 5
        if crosses.any():
            return True
    return False


def continuous_motif_rim(image: np.ndarray, quad: np.ndarray) -> bool:
    """Check an unbroken narrow band of the same stock outside all four motif sides."""
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    directions = sides / lengths[:, None]
    outward = np.column_stack((directions[:, 1], -directions[:, 0]))
    positions = np.concatenate([
        start + np.linspace(-2.5, length + 2.5, int(np.ceil(length)) + 6)[:, None] * direction + 2.5 * normal
        for start, length, direction, normal in zip(quad, lengths, directions, outward, strict=True)
    ])
    if np.any(positions < 0) or np.any(positions > np.array(image.shape[1::-1]) - 1):
        return False
    colors = _sample_lab(image, positions)
    stock = np.median(colors, axis=0)
    return _is_pale_stock(stock) and bool(np.all(np.linalg.norm(colors - stock, axis=1) <= 16))


def _edge_band(image: np.ndarray, start: np.ndarray, end: np.ndarray, offsets: list[float]) -> np.ndarray | None:
    edge = end - start
    inward = np.array([-edge[1], edge[0]], np.float32) / np.linalg.norm(edge)
    middle = start + np.linspace(.10, .90, 64, dtype=np.float32)[:, None] * edge
    points = middle[:, None] + np.float32(offsets)[None, :, None] * inward
    if np.any((points < 0) | (points > np.array(image.shape[1::-1]) - 1)):
        return None
    return _sample_lab(image, points.reshape(-1, 2)).reshape(*points.shape[:-1], 3)


def _backing_color(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    inset = min(width, height) // 48
    xs = np.linspace(inset, width - 1 - inset, 64, dtype=np.float32)
    ys = np.linspace(inset, height - 1 - inset, 64, dtype=np.float32)
    samples = np.concatenate([
        np.column_stack([xs, np.full_like(xs, y)]) for y in (inset, height - 1 - inset)
    ] + [np.column_stack([np.full_like(ys, x), ys]) for x in (inset, width - 1 - inset)])
    return np.median(_sample_lab(image, samples), axis=0)


def _stock_ring(image: np.ndarray, quad: np.ndarray, backing: np.ndarray) -> bool:
    bands = [_edge_band(image, start, end, [-2, 2]) for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True)]
    if any(band is None for band in bands):
        return False
    outside, inside = np.moveaxis(np.asarray(bands), 2, 0)
    stock = np.median(inside, axis=(0, 1))
    return bool(
        _is_pale_stock(stock) and np.linalg.norm(stock - backing) > 16
        and (np.mean(np.linalg.norm(inside - stock, axis=2) <= 10, axis=1) >= .75).all()
        and (np.mean(np.linalg.norm(outside - backing, axis=2) <= 16, axis=1) >= .75).all()
    )


def retry_ambiguous_stock_edge(
    image: np.ndarray, proposal: np.ndarray, quad: np.ndarray, evidence: dict,
) -> tuple[np.ndarray, dict] | None:
    """Resolve one ambiguous edge of a contrast component with a continuous paper rim."""
    sides = ("top", "right", "bottom", "left")
    missing = [i for i, side in enumerate(sides) if evidence[side]["corner_support"] is None]
    if len(missing) != 1 or any(
        side["support"] < .85 or side["corner_support"] < .60 for side in evidence.values()
        if side["corner_support"] is not None
    ):
        return None
    index = missing[0]
    next_index = (index + 1) % 4
    start, end = proposal[[index, next_index]]
    backing = _backing_color(image)
    if not _stock_ring(image, proposal, backing):
        return None

    radius = 3
    line, observed = _side_line(image, start, end, radius)
    if line is None or observed["support"] < .83 or observed["corner_support"] < .55:
        return None
    homogeneous = np.column_stack((quad, np.ones(4)))
    lines = np.cross(homogeneous, np.roll(homogeneous, -1, axis=0))
    lines[index] = line
    crossings = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(crossings[:, 2]) < 1e-6):
        return None
    candidate = np.float32(crossings[:, :2] / crossings[:, 2:3])
    if (np.max(np.linalg.norm(candidate - quad, axis=1)) > 1.8 * radius
            or not cv2.isContourConvex(candidate) or cv2.contourArea(candidate, oriented=True) <= 0
            or np.any((candidate < 0) | (candidate > np.array(image.shape[1::-1]) - 1))):
        return None
    exterior = _edge_band(image, candidate[index], candidate[next_index], [-2, -3, -4, -5, -6, -7, -8])
    # A near-background surround can still belong to the same print.
    if (exterior is None or (np.linalg.norm(exterior - backing, axis=2) >= 2).mean(axis=0).max() >= .50
            or not _stock_ring(image, candidate, backing)):
        return None
    observed["matched_stock_ring"] = True
    return candidate, {**evidence, sides[index]: observed}


def _flanks_support_single_side_extension(
    image: np.ndarray,
    proposal: np.ndarray,
    fitted: list[tuple[np.ndarray | None, dict]],
    index: int,
    alternate: np.ndarray,
    rim_color: np.ndarray,
) -> bool:
    """Verify both adjacent print edges visibly extend out to a single-side rim jump."""
    prev_line, prev_info = fitted[index - 1]
    next_line, next_info = fitted[(index + 1) % 4]
    if prev_line is None or next_line is None:
        return False
    if prev_info.get("support", 0.0) < 0.75 or next_info.get("support", 0.0) < 0.75:
        return False
    start_corner = np.cross(prev_line, alternate)
    end_corner = np.cross(alternate, next_line)
    if abs(start_corner[2]) < 1e-6 or abs(end_corner[2]) < 1e-6:
        return False
    c0 = (start_corner[:2] / start_corner[2]).astype(np.float32)
    c1 = (end_corner[:2] / end_corner[2]).astype(np.float32)
    upper = np.array(image.shape[1::-1], dtype=np.float32) - 1
    if np.any((c0 < 2) | (c0 > upper - 2) | (c1 < 2) | (c1 > upper - 2)):
        return False
    # Check along both extended flank arms that the stock color stays inside and
    # transitions outside across the extended flank lines.
    for anchor, ext_corner, adj_start, adj_end in (
        (proposal[index], c0, proposal[index - 1], proposal[index]),
        (proposal[(index + 1) % 4], c1, proposal[(index + 1) % 4], proposal[(index + 2) % 4]),
    ):
        arm = ext_corner - anchor
        arm_len = float(np.linalg.norm(arm))
        if arm_len < 4.0:
            return False
        adj_tan = adj_end - adj_start
        adj_inward = np.array([-adj_tan[1], adj_tan[0]], dtype=np.float32) / max(float(np.linalg.norm(adj_tan)), 1e-6)
        samples = anchor + np.linspace(0.25, 0.80, 8, dtype=np.float32)[:, None] * arm
        inside_pts = samples + 2.5 * adj_inward
        outside_pts = samples - 3.5 * adj_inward
        if np.any((inside_pts < 0) | (inside_pts > upper) | (outside_pts < 0) | (outside_pts > upper)):
            return False
        in_lab = _sample_lab(image, inside_pts)
        out_lab = _sample_lab(image, outside_pts)
        if (
            float(np.mean(np.linalg.norm(in_lab - rim_color, axis=1) <= 14.0)) < 0.75
            or float(np.mean(np.linalg.norm(out_lab - rim_color, axis=1) >= 8.0)) < 0.75
        ):
            return False
    return True


def refine_print_boundary(
    image: np.ndarray, proposal: np.ndarray, *, search_radius: int | None = None,
    neighbor_polygons: Sequence[np.ndarray] = (),
    substrate: PageSubstrateModel | None = None,
    peer_edges: Sequence[PeerOpticalEdge] | None = None,
) -> tuple[np.ndarray | None, dict, list[str]]:
    sides = np.linalg.norm(np.roll(proposal, -1, axis=0) - proposal, axis=1)
    radius = search_radius or min(56, max(4, round(float(sides.min()) * 0.042)))
    wider = min(130, round(float(sides.min()) * 0.112))
    maximum_excursion = radius
    if search_radius is None and substrate is None:
        substrate = estimate_page_substrate(image, [proposal, *neighbor_polygons])
    if search_radius is None and peer_edges is None and neighbor_polygons:
        peer_edges = discover_peer_optical_edges(image, proposal, neighbor_polygons, substrate)
    active_peers: Sequence[PeerOpticalEdge] = peer_edges or ()
    fitted = []
    rings = {}
    for index, (start, end) in enumerate(zip(proposal, np.roll(proposal, -1, axis=0))):
        line, result = _side_line(image, start, end, radius)
        if search_radius is None and not result["ambiguous"] and wider >= radius + 4:
            first, last = _line_endpoints(start, end, line) if line is not None else (start, end)
            if line is None or _pale_outside_strip(image, first, last):
                alternate, retry = _side_line(image, first, last, wider, outward_only=True)
                observation = None if alternate is None else _observe_print_rim(
                    image, first, last, alternate, minimum_transition=8 if line is None else 5,
                    substrate=substrate, neighbor_polygons=neighbor_polygons,
                )
                result["outward_search"] = {**retry, "print_rim_supported": observation is not None}
                if observation is not None:
                    color, depth = observation
                    retry.update(observed_rim_lab=color.tolist(), observed_rim_depth_px=depth)
                    rings[index] = alternate, retry, color, line is not None
        fitted.append((line, result))
    reasons = []
    if rings:
        coherent = max((
            [index for index, (_, _, color, _) in rings.items() if np.linalg.norm(color - seed) <= 14]
            for _, _, seed, _ in rings.values()
        ), key=len)
        replaces_any = any(replaces_supported for _, _, _, replaces_supported in rings.values())
        if len(coherent) >= 2:
            # A strong near line can bound the image ink. Move past it when a common
            # physical rim continues on more than one side.
            for index in coherent:
                alternate, retry, _, _ = rings[index]
                result = fitted[index][1]
                result.update(retry)
                fitted[index] = alternate, result
            maximum_excursion = wider + radius if replaces_any else wider
            if replaces_any and len(coherent) < 4:
                rim_color = np.median([rings[index][2] for index in coherent], axis=0)
                verified = set(coherent)
                for index in range(4):
                    if index in verified:
                        continue
                    line, retry = _side_line(
                        image, proposal[index], proposal[(index + 1) % 4],
                        maximum_excursion, rim_color=rim_color,
                    )
                    if line is not None:
                        fitted[index] = line, {**fitted[index][1], **retry, "matched_print_rim": True}
                        verified.add(index)
                if len(verified) < 4:
                    reasons.append("PRINT_OUTER_RIM_UNCERTAIN")
        elif len(coherent) == 1:
            # Never jump outward on a single unsupported side unless both adjacent
            # print flanks confirm continuous paper stock out to the expanded corners.
            index = coherent[0]
            alternate, retry, color, replaces_supported = rings[index]
            distinct_from_substrate = (
                substrate is None
                or not substrate.available
                or float(np.linalg.norm(color - substrate.median_lab)) >= max(10.0, 2.5 * substrate.residual_p85)
            )
            if (
                not replaces_supported
                and distinct_from_substrate
                and _flanks_support_single_side_extension(image, proposal, fitted, index, alternate, color)
            ):
                result = fitted[index][1]
                result.update(retry)
                fitted[index] = alternate, result
                maximum_excursion = wider

    # Coupled optical-edge ownership check: reject any side that jumped across a
    # narrow album gap onto a neighboring print's edge and refit strictly on this print's side.
    if search_radius is None and (active_peers or (substrate is not None and substrate.available)):
        for index in range(4):
            line, item = fitted[index]
            if line is None:
                continue
            start, end = proposal[index], proposal[(index + 1) % 4]
            own_rim = estimate_own_rim_lab(image, fitted, proposal, exclude_side=index)
            is_foreign, peer_opt_offset, foreign_info = check_foreign_edge_claim(
                image, start, end, line, active_peers, substrate, own_rim,
            )
            if not is_foreign or peer_opt_offset is None:
                continue
            min_offset = peer_opt_offset + 0.75
            inward_reach = min(130, max(radius + 16, round(max(0.0, peer_opt_offset) + 0.10 * float(sides.min()))))
            rescued_line, rescued_info = _side_line(
                image, start, end, radius,
                min_offset=min_offset,
                inward_radius=inward_reach,
                allow_faint_step=True,
                substrate=substrate,
                own_rim_lab=own_rim,
            )
            if rescued_line is not None:
                still_foreign, _, _ = check_foreign_edge_claim(
                    image, start, end, rescued_line, active_peers, substrate, own_rim,
                )
                if still_foreign:
                    rescued_line = None
            if rescued_line is not None:
                rescued_info["peer_edge_rejected"] = foreign_info
                rescued_info["rescued_from_foreign_edge"] = True
                fitted[index] = rescued_line, rescued_info
                maximum_excursion = max(maximum_excursion, inward_reach)
            else:
                # Fail closed: never approve a side whose only peak belongs to a neighbor.
                rejected_info = {
                    **item,
                    "corner_support": None,
                    "ambiguous": True,
                    "peer_edge_rejected": foreign_info,
                }
                fitted[index] = None, rejected_info

    evidence = {side: result[1] for side, result in zip(("top", "right", "bottom", "left"), fitted)}
    if any(line is None for line, _ in fitted):
        reason = "PRINT_BOUNDARY_AMBIGUOUS" if any(item["ambiguous"] for item in evidence.values()) else "PRINT_BOUNDARY_UNSUPPORTED"
        reasons.append(reason)
    for index, (line, item) in enumerate(fitted):
        if line is None or item["corner_support"] >= 0.44:
            continue
        previous_line, previous = fitted[index - 1]
        next_line, following = fitted[(index + 1) % 4]
        start_verified = item["start_support"] >= 0.44 or (
            previous_line is not None and previous["end_support"] >= 0.8
        )
        end_verified = item["end_support"] >= 0.44 or (
            next_line is not None and following["start_support"] >= 0.8
        )
        if not (item.get("matched_print_rim") and start_verified and end_verified):
            reasons.append("PRINT_CORNERS_UNCERTAIN")
            break
    if all(line is None for line, _ in fitted):
        return None, evidence, reasons
    # Keep unsupported sides of the original proposal in a review preview; the
    # other three sides still benefit from better independent evidence.
    fallback_lines = np.cross(np.column_stack((proposal, np.ones(4))),
                              np.column_stack((np.roll(proposal, -1, axis=0), np.ones(4))))
    lines = np.array([line if line is not None else fallback for (line, _), fallback in zip(fitted, fallback_lines)])
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(intersections[:, 2]) < 1e-6):
        return None, evidence, ["PRINT_BOUNDARY_UNSUPPORTED"]
    corners = (intersections[:, :2] / intersections[:, 2:3]).astype(np.float32)
    if (
        np.any(np.linalg.norm(corners - proposal, axis=1) > 1.8 * maximum_excursion)
        or not cv2.isContourConvex(corners)
        or cv2.contourArea(corners, oriented=True) <= 0
        or np.any(corners < 0)
        or np.any(corners > np.array(image.shape[1::-1]) - 1)
    ):
        return None, evidence, ["PRINT_BOUNDARY_UNSUPPORTED"]
    return corners, evidence, reasons
