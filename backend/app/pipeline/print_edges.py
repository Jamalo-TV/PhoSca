"""Locate the outer edges of a proposed print in the source image."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import cv2
import numpy as np

from app.pipeline.edge_ownership import (
    PageMeasurementCache,
    PageSubstrateModel,
    PeerOpticalEdge,
    bgr_image_to_lab_float32,
    check_foreign_edge_claim,
    discover_peer_optical_edges,
    estimate_own_rim_lab,
    estimate_page_substrate,
    is_substrate_masquerading_as_rim,
    sample_lab_float32,
)

PRINT_EDGE_CONFIRMATION_REQUIRED = "PRINT_EDGE_CONFIRMATION_REQUIRED"
_boundary_cache = PageMeasurementCache()
_corner_cache = PageMeasurementCache()


def _uninterrupted_rays(backing: np.ndarray) -> np.ndarray:
    crossed = np.logical_or.accumulate((backing[:, :-1] & backing[:, 1:])[:, ::-1], axis=1)[:, ::-1]
    return ~np.pad(crossed[:, 3:], ((0, 0), (0, 1)))


def _directed_stock_peaks(
    lab: np.ndarray, coordinates: np.ndarray, valid: np.ndarray, offsets: np.ndarray,
    substrate: PageSubstrateModel | None, rim: np.ndarray | None, outward_only: bool,
) -> np.ndarray:
    """Orient tight optical collars and stop outward rays at the first resolved backing."""
    if substrate is not None and substrate.available:
        background = substrate.predict(coordinates)
        tolerance = substrate.tolerance()
    else:
        exterior = lab[:, :3]
        background = np.median(exterior, axis=(0, 1))
        spread = np.percentile(np.linalg.norm(exterior - background, axis=2), 80)
        if spread > 10.5:
            return np.zeros((len(lab), lab.shape[1] - 3), dtype=bool)
        tolerance = max(1.8, spread)
    residual = lab - background
    outside = .5 * (residual[:, :-3] + residual[:, 1:-2])
    inside = .5 * (residual[:, 2:-1] + residual[:, 3:])
    valid_span = valid[:, :-3] & valid[:, 3:]
    eligible = (np.linalg.norm(outside, axis=2) + .8 < np.linalg.norm(inside, axis=2)) & valid_span
    if rim is None:
        collar = (-5 <= offsets) & (offsets <= -2) if outward_only else (2 <= offsets) & (offsets <= 5)
        samples = lab[:, collar][valid[:, collar]]
        if len(samples):
            color = np.median(samples, axis=0)
            if np.percentile(np.linalg.norm(samples - color, axis=1), 80) <= 4.5:
                rim = color
    if rim is not None:
        vector = rim - (background[:, 1:-2] if background.ndim == 3 else background)
        squared = np.sum(vector * vector, axis=-1)
        reliable = squared >= max(2.5, tolerance * 1.5) ** 2
        polarity = ((np.sum(inside * vector, axis=2) >= .75 * squared)
                    & (np.sum(outside * vector, axis=2) <= .25 * squared))
        if outward_only:
            # At a contact the adjoining material can be a second paper tone. It must
            # form its own plateau and the outward ray must still be free of backing.
            local = np.take(lab, np.maximum(np.arange(lab.shape[1] - 3) - 1, 0), axis=1)
            local_vector = rim - local
            d2 = np.sum(local_vector ** 2, axis=2)
            local_out = .5 * (lab[:, :-3] + lab[:, 1:-2]) - local
            local_in = .5 * (lab[:, 2:-1] + lab[:, 3:]) - local
            contact_plateau = ((np.linalg.norm(outside, axis=2) > 2 * tolerance) & (d2 >= 8 ** 2)
                               & (np.linalg.norm(local_out, axis=2) <= 4.5)
                               & (np.sum(local_out * local_vector, axis=2) <= .25 * d2)
                               & (np.sum(local_in * local_vector, axis=2) >= .75 * d2)) & valid_span
            eligible |= contact_plateau
            polarity |= contact_plateau
        eligible &= ~reliable | polarity
        if outward_only:
            broken = valid & (offsets <= -2) & (np.linalg.norm(lab - rim, axis=2) > 13)
            eligible &= _uninterrupted_rays(broken)
    backing = valid & (offsets <= 0) & (np.linalg.norm(residual, axis=2) <= tolerance)
    return eligible & _uninterrupted_rays(backing)


def _side_line(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, radius: int, *, outward_only: bool = False,
    rim_color: np.ndarray | None = None,
    min_offset: float | None = None,
    inward_radius: int | None = None,
    allow_faint_step: bool = False,
    substrate: PageSubstrateModel | None = None,
    own_rim_lab: np.ndarray | None = None,
    substrate_outer_only: bool = False,
    max_slope: float = 0.13,
    material_directed: bool = False,
    central_span: bool = False,
) -> tuple[np.ndarray | None, dict]:
    length = float(np.linalg.norm(end - start))
    along = (end - start) / length
    inward = np.array([-along[1], along[0]], dtype=np.float32)
    positions = np.linspace(0.035, 0.965, min(112, max(24, int(length / 3))), dtype=np.float32) * length
    out_radius = radius
    in_radius = max(radius, inward_radius) if inward_radius is not None else radius
    margin = 5 if substrate_outer_only else (4 if (rim_color is not None or allow_faint_step) else 2)
    offsets = np.arange(-out_radius - margin, in_radius + margin + 1, dtype=np.float32)
    coordinates = start + positions[:, None, None] * along + offsets[None, :, None] * inward
    valid = ((coordinates >= 0) & (coordinates <= np.array(image.shape[1::-1]) - 1)).all(axis=2)
    colors = cv2.remap(image, coordinates[:, :, 0].copy(), coordinates[:, :, 1].copy(), cv2.INTER_LINEAR)
    if allow_faint_step or substrate_outer_only or outward_only or material_directed or rim_color is not None:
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
    directed_stock = None
    if outward_only or material_directed:
        directed_stock = _directed_stock_peaks(lab, coordinates, valid, offsets, substrate, own_rim_lab, outward_only)
        peaks &= directed_stock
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
        if directed_stock is not None:
            p_peaks &= directed_stock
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
    if substrate_outer_only and substrate is not None and substrate.available and lab.shape[1] >= 10:
        # Filter strictly for exterior-substrate -> non-substrate print transitions so
        # internal photo texture and thin pen handwriting on the album page are ignored.
        # Use a slightly looser tolerance to accommodate curved-page illumination falloff.
        sub_tol = max(16.0, 3.2 * substrate.residual_p85 + 6.0)
        bg_out = substrate.predict(coordinates[:, 2:-5, :])
        bg_in = substrate.predict(coordinates[:, 5:-2, :])
        d_out2 = np.linalg.norm(lab[:, 2:-5, :] - bg_out, axis=2)
        d_out3 = np.linalg.norm(lab[:, 1:-6, :] - bg_out, axis=2)
        d_in2 = np.linalg.norm(lab[:, 5:-2, :] - bg_in, axis=2)
        d_in3 = np.linalg.norm(lab[:, 6:-1, :] - bg_in, axis=2)
        out_smooth = np.linalg.norm(lab[:, 2:-5, :] - lab[:, 1:-6, :], axis=2) <= 7.0
        ok_out = (d_out2 <= sub_tol) & (d_out3 <= sub_tol + 4.0) & out_smooth
        step_in2 = np.linalg.norm(lab[:, 5:-2, :] - lab[:, 2:-5, :], axis=2)
        step_in3 = np.linalg.norm(lab[:, 6:-1, :] - lab[:, 2:-5, :], axis=2)
        ok_in = (
            (d_in2 >= d_out2 + 5.0)
            & (d_in3 >= d_out2 + 5.0)
            & (step_in2 >= 6.0)
            & (step_in3 >= 6.0)
        )
        ok_val = valid[:, 1:-6] & valid[:, 6:-1]
        peaks[:, 2:-2] &= ok_out & ok_in & ok_val
        peaks[:, :2] = False
        peaks[:, -2:] = False
    if rim_color is not None:
        # Verify which side of a transition belongs to the paper of this print.
        # Blur and a cast-shadow boundary can otherwise outscore the print edge.
        distance = np.linalg.norm(lab - rim_color, axis=2)
        if not (allow_faint_step and material_directed):
            inside = (distance[:, 3:-1] <= 13) & (distance[:, 4:] <= 13)
            outside = (distance[:, 1:-3] > 7) & (distance[:, :-4] > 7)
            peaks[:, :-1] &= inside & outside & valid[:, 4:] & valid[:, :-4]
            peaks[:, -1] = False
        if substrate is not None and substrate.available:
            backing = valid & (offsets <= 0) & (substrate.distance(lab, coordinates) <= substrate.tolerance())
            peaks &= _uninterrupted_rays(backing)
        anchor = np.median(distance[:, (offsets >= -3) & (offsets <= -1)], axis=1) <= 10.
        peaks &= ~anchor[:, None] | _uninterrupted_rays(valid & (offsets <= -2) & (distance > 13))
    strengths = np.where(peaks, middle, 0)
    # Keep competing peaks separate until a line has been supported across the side.
    top_k = 8 if (out_radius + in_radius) > 55 else 4
    columns = np.argsort(strengths, axis=1, kind="stable")[:, -top_k:] + 1
    rows = np.arange(len(positions))[:, None]
    left, center, right = (gradients[rows, columns + shift] for shift in (-1, 0, 1))
    curvature = left + right - 2 * center
    subpixel = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(center), where=curvature < -1e-3)
    distances = offsets[columns] + 0.5 + np.clip(subpixel, -0.5, 0.5)
    usable = peaks[rows, columns - 1]
    full_positions, full_distances, full_usable = positions, distances, usable
    if central_span:
        span = (positions >= .15 * length) & (positions <= .85 * length)
        positions, distances, usable, center = positions[span], distances[span], usable[span], center[span]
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
        & (np.abs(slopes) <= max_slope)
    )
    if min_offset is not None:
        plausible &= np.minimum(starts, ends) > min_offset
    starts, slopes = starts[plausible], slopes[plausible]
    if not len(starts):
        return None, evidence

    support = np.empty(len(starts))
    quality = np.empty(len(starts))
    weights = np.clip(np.log1p(center) / np.log(48.0), 0.0, 1.0)
    valid_distances = np.where(usable, distances, np.inf)
    norm_radius = max(out_radius, in_radius)
    # Reduce over peaks as we go. All hypotheses retain their original order and scores.
    for first in range(0, len(starts), 128):
        batch = slice(first, first + 128)
        hypotheses = starts[batch, None] + slopes[batch, None] * positions
        min_delta = np.full_like(hypotheses, np.inf)
        max_weight = np.zeros(hypotheses.shape, dtype=weights.dtype)
        for distance, weight in zip(valid_distances.T, weights.T, strict=True):
            delta = np.abs(hypotheses - distance)
            np.minimum(min_delta, delta, out=min_delta)
            np.maximum(max_weight, weight, out=max_weight, where=delta <= 1.1)
        inliers = min_delta <= 1.1
        covered = inliers.mean(axis=1)
        support[batch] = covered
        strength = max_weight.mean(axis=1)
        # Evidence needs to be distributed over the side, even when its center is distinctive.
        coverage = np.stack([part.mean(axis=1) for part in np.array_split(inliers, 4, axis=1)], axis=1)
        residual_score = (1 - np.minimum(min_delta, 1)).mean(axis=1)
        score = 0.64 * covered + 0.28 * strength + 0.08 * residual_score - 0.035 * np.abs(hypotheses).mean(axis=1) / norm_radius
        distributed = (covered >= 0.66) & (coverage.min(axis=1) >= 0.28)
        if rim_color is not None:
            # One end can be inferred when matching paper hides a seam between prints.
            distributed |= ((covered >= 0.78) & (coverage[:, 1:3].min(axis=1) >= 0.8)
                            & (coverage[:, [0, 3]].max(axis=1) >= 0.8))
        if central_span:
            distributed = (covered >= .85) & (coverage.min(axis=1) >= .70)
        quality[batch] = np.where(distributed, score, -1.0)
    winner = int(np.argmax(quality))
    evidence["support"] = round(float(support[winner]), 4)
    if quality[winner] < 0:
        return None, evidence
    winning_line = starts[winner] + slopes[winner] * positions
    contenders = np.flatnonzero(quality >= quality[winner] - 0.045)
    for first in range(0, len(contenders), 128):
        batch = contenders[first:first + 128]
        hypotheses = starts[batch, None] + slopes[batch, None] * positions
        if (np.abs(hypotheses - winning_line).mean(axis=1) >= 2.4).any():
            evidence["ambiguous"] = True
            return None, evidence

    delta = np.where(usable, np.abs(winning_line[:, None] - distances), np.inf)
    nearest = distances[np.arange(len(positions)), delta.argmin(axis=1)]
    chosen = delta.min(axis=1) <= 1.1
    fitted = np.column_stack([positions[chosen], nearest[chosen]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(fitted, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    slope = vy / vx
    origin = y0 - slope * x0
    residuals = np.abs(fitted[:, 1] - origin - slope * fitted[:, 0])
    evidence["maximum_residual_px"] = round(float(residuals.max()), 4)
    p90 = float(np.percentile(residuals, 90))
    if p90 > 1.05:
        return None, evidence
    evidence["residual_p90_px"] = round(p90, 4)
    if central_span:
        evidence["central_span"] = True
        chosen = np.any(full_usable & (np.abs(origin + slope * full_positions[:, None] - full_distances) <= 1.1), axis=1)
    corner_span = int(np.ceil(0.12 * len(chosen)))
    start_support = round(float(chosen[:corner_span].mean()), 4)
    end_support = round(float(chosen[-corner_span:].mean()), 4)
    evidence.update(corner_support=min(start_support, end_support), start_support=start_support, end_support=end_support)
    # The transition is measured between pixels. Start at the first print pixel center.
    first = start + inward * (origin + 0.5)
    last = end + inward * (origin + length * slope + 0.5)
    line = np.cross([*first, 1.0], [*last, 1.0])
    return line / np.linalg.norm(line[:2]), evidence


def _outer_side_line(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, radius: int, substrate: PageSubstrateModel | None,
    *, outward_only: bool = False,
) -> tuple[np.ndarray | None, dict]:
    line, evidence = _side_line(image, start, end, radius, outward_only=outward_only, substrate=substrate)
    if line is not None:
        return line, evidence
    directed = None
    if evidence["ambiguous"] and not outward_only:
        directed, fit = _side_line(image, start, end, radius, substrate=substrate, material_directed=True)
    line, central = _side_line(image, start, end, radius, outward_only=outward_only, substrate=substrate,
                               central_span=True, allow_faint_step=outward_only)
    if line is not None and (outward_only or directed is not None and np.max(np.abs(
        np.asarray(_line_endpoints(start, end, line)) @ directed[:2] + directed[2])) <= 1.1):
        return line, {**central, "pass1_ambiguous": evidence["ambiguous"]}
    if directed is not None:
        return directed, {**fit, "pass1_ambiguous": True}
    if line is not None and not outward_only:
        a, b = _line_endpoints(start, end, line)
        checked, _ = _side_line(image, a, b, 2, substrate=substrate, material_directed=True)
        if (checked is not None and np.max(np.abs(np.array([a, b]) @ checked[:2] + checked[2])) <= 1.1
                and _continuous_outward_stock(image, start, end, line, substrate)):
            return line, {**central, "pass1_ambiguous": evidence["ambiguous"]}
    return None, evidence


def _paper_stock(color: np.ndarray) -> bool:
    return color[0] >= 155 and 116 <= color[1] <= 148 and 112 <= color[2] <= 168


def _native_stock_line(image, start, end, line, evidence):
    # Captions and adjoining prints can interrupt a stock collar while leaving its optical seam visible.
    if evidence["support"] < .85 or evidence["corner_support"] < .85:
        a, b = _line_endpoints(start, end, line)
        native, support = _side_line(image, a, b, 2)
        if (native is not None and support["support"] >= evidence["support"]
                and support["corner_support"] >= evidence["corner_support"]
                and np.max(np.abs(np.array([a, b]) @ native[:2] + native[2])) < .5):
            evidence.update(support, search_radius_px=evidence["search_radius_px"])
            return native
    return line


def _continuous_outward_stock(image, start, end, line, substrate, rim=None):
    tangent = end - start
    inward = np.float32([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    positions = start + np.linspace(.16, .84, 64, dtype=np.float32)[:, None] * tangent
    denominator = line[:2] @ inward
    if abs(denominator) < .85 * np.linalg.norm(line[:2]):
        return False
    projected = -(positions @ line[:2] + line[2]) / denominator
    if projected.min() >= -4:
        return True
    measured = positions + projected[:, None] * inward
    if np.any((measured < 0) | (measured > np.array(image.shape[1::-1]) - 1)):
        return False
    fractions = np.linspace(0, 1, max(2, int(np.ceil(-projected.min()))), dtype=np.float32)
    path = (projected[:, None] + 1.5) * (1 - fractions) - 2 * fractions
    points = positions[:, None] + path[:, :, None] * inward
    lab = sample_lab_float32(image, points)
    if substrate is not None and substrate.available:
        broken = substrate.distance(lab, points) <= substrate.tolerance()
    else:
        outside = sample_lab_float32(image, positions + (projected - 2.5)[:, None] * inward)
        broken = np.linalg.norm(lab - outside[:, None], axis=2) <= 1.8
    if rim is not None:
        broken |= np.linalg.norm(lab - rim, axis=2) > 13
    return np.mean((projected < -4) & (broken[:, :-1] & broken[:, 1:]).any(axis=1)) <= .12


def _observe_print_rim(
    image: np.ndarray, start: np.ndarray, end: np.ndarray, line: np.ndarray, *, minimum_transition: float,
    substrate: PageSubstrateModel | None = None,
    neighbor_polygons: Sequence[np.ndarray] = (),
) -> tuple[np.ndarray, float, float, bool] | None:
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
    lab = bgr_image_to_lab_float32(strip)
    inside = lab[:, 1:]
    rim = np.median(inside, axis=(0, 1))
    spread = float(np.percentile(np.linalg.norm(inside - rim, axis=2), 80))
    if not _paper_stock(rim) or spread > 10.5:
        return None
    transition = np.linalg.norm(lab[:, 0] - inside[:, 0], axis=1)
    strict = (not _is_pale_stock(rim) or np.linalg.norm(rim[1:] - 128) > 24
              or np.mean(transition >= minimum_transition) < .75)
    if strict and (spread > 4.5 or np.mean(transition >= 2.5) < .75
                   or substrate is None or not substrate.available):
        return None
    # Three isolated samples can miss an entire gutter between two sheets of identical stock.
    if not _continuous_outward_stock(image, start, end, line, substrate, rim):
        return None
    # Guard against white/pale album gutters being mistaken for a white photo border
    # when the outward search hits a neighboring photo or dark page edge.
    if substrate is not None and substrate.available:
        if is_substrate_masquerading_as_rim(
            inside, lab[:, 0], coordinates[:, 1:, :], coordinates[:, 0, :], substrate,
        ):
            return None
        if strict:
            sigma = max(substrate.residual_p85, 1.4826 * np.median(np.linalg.norm(inside - rim, axis=2)))
            if np.median(substrate.distance(inside, coordinates[:, 1:])) < max(2.5, 3.5 * sigma):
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
                    if float(np.median(substrate.distance(inside, coordinates[:, 1:, :]))) <= substrate.tolerance(
                        scale=2.8, floor=5.0, ceiling=14.0
                    ):
                        return None
    return rim, depth, spread, strict


def enclosing_stock_supported(image, seed, candidate, substrate, neighbors):
    vertices = np.column_stack((candidate, np.ones(4)))
    lines = np.cross(vertices, np.roll(vertices, -1, axis=0))
    observations = []
    for start, end, line in zip(seed, np.roll(seed, -1, axis=0), lines):
        if not _continuous_outward_stock(image, start, end, line, substrate):
            return False
        rim = _observe_print_rim(image, start, end, line, minimum_transition=5,
                                 substrate=substrate, neighbor_polygons=neighbors)
        if rim is not None:
            observations.append(rim)
    for a, b in combinations(observations, 2):
        if not a[3] and not b[3] and np.linalg.norm(a[0] - b[0]) <= 14:
            return True
    return any(all(r[2] <= 4.5 for r in group) and all(np.linalg.norm(a[0] - b[0]) <= 8
               for a, b in combinations(group, 2)) for group in combinations(observations, 3))


def _fitted_stock_color(image, start, end, line, substrate):
    """Identify an already fitted outer side when other sides expand past a motif."""
    if substrate is None or not substrate.available:
        return None
    first, last = _line_endpoints(start, end, line)
    tangent = last - first
    inward = np.float32([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    centers = first + np.linspace(.15, .85, 48, dtype=np.float32)[:, None] * tangent - .5 * inward
    points = centers[:, None] + np.float32([-1.5, -.5, .5, 1.5, 3, 4, -3])[:, None] * inward
    if np.any((points < 0) | (points > np.array(image.shape[1::-1]) - 1)):
        return None
    lab = sample_lab_float32(image, points)
    stock = np.median(lab[:, 4:6], axis=(0, 1))
    spread = np.linalg.norm(lab[:, 4:6] - stock, axis=2)
    if not _paper_stock(stock) or np.percentile(spread, 80) > 4.5:
        return None
    bg = substrate.predict(centers)
    vector = stock - bg
    squared = np.sum(vector * vector, axis=1)
    outside, inside = lab[:, :2].mean(axis=1) - bg, lab[:, 2:4].mean(axis=1) - bg
    supported = ((np.linalg.norm(outside, axis=1) + .8 < np.linalg.norm(inside, axis=1))
                 & (substrate.distance(lab[:, -1], points[:, -1]) <= substrate.tolerance())
                 & (np.sum(outside * vector, axis=1) <= .25 * squared)
                 & (np.sum(inside * vector, axis=1) >= .75 * squared)
                 & (squared >= max(2.5, 3.5 * substrate.residual_p85) ** 2))
    return stock if supported.mean() >= .72 else None


def _line_endpoints(start: np.ndarray, end: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = end - start
    inward = np.array([-tangent[1], tangent[0]], np.float32) / np.linalg.norm(tangent)
    offsets = -((np.array([start, end]) @ line[:2] + line[2]) / (line[:2] @ inward))
    first, last = np.array([start, end]) + offsets[:, None] * inward
    return first.astype(np.float32), last.astype(np.float32)


def _pale_outside_strip(image: np.ndarray, start: np.ndarray, end: np.ndarray, substrate=None) -> bool:
    tangent = end - start
    inward = np.array([-tangent[1], tangent[0]], np.float32) / np.linalg.norm(tangent)
    positions = start + np.linspace(0.15, 0.85, 48, dtype=np.float32)[:, None] * tangent
    coordinates = positions[:, None, :] - np.array([3.0, 5.0], dtype=np.float32)[None, :, None] * inward
    if np.any((coordinates < 0) | (coordinates > np.array(image.shape[1::-1]) - 1)):
        return False
    sampled = cv2.remap(image, coordinates[:, :, 0].copy(), coordinates[:, :, 1].copy(), cv2.INTER_LINEAR)
    levels = bgr_image_to_lab_float32(sampled).reshape(-1, 3)
    color = np.median(levels, axis=0)
    if substrate is not None and substrate.available:
        distinct = np.median(substrate.distance(levels.reshape(*coordinates.shape[:2], 3), coordinates))
        if distinct < max(2.5, 3.5 * substrate.residual_p85):
            return False
    return bool(_paper_stock(color) and np.percentile(np.linalg.norm(levels - color, axis=1), 80) <= 10.5)


def missing_corner_material(image: np.ndarray, quad: np.ndarray) -> bool:
    """Detect clear rounded or chipped corners that a rectangular warp would fill with page."""
    return _corner_cache.measure(image, ("missing", quad.tobytes()), lambda: _missing_corner_material(image, quad))


def _missing_corner_material(image: np.ndarray, quad: np.ndarray) -> bool:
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
    covered, holder, _ = _corner_observations(image, quad)
    return covered, holder


def _corner_observations(image, quad):
    return _corner_cache.measure(image, ("stock", quad.tobytes()), lambda: _measure_stock_corners(image, quad))


def _measure_stock_corners(image, quad):
    sides = np.roll(quad, -1, axis=0) - quad
    directions = sides / np.linalg.norm(sides, axis=1)[:, None]
    inward = np.column_stack((-directions[:, 1], directions[:, 0]))
    edge_positions = quad[:, None, :] + np.linspace(.17, .83, 32)[None, :, None] * sides[:, None, :]
    edge_positions += 2.75 * inward[:, None, :]
    edges = sample_lab_float32(image, edge_positions)
    stock = np.median(edges, axis=(0, 1))
    support = (np.linalg.norm(edges - stock, axis=2) <= 13).mean(axis=1)
    if np.min(support) < .78 and _paper_stock(stock):
        shallow = sample_lab_float32(image, edge_positions - 1.25 * inward[:, None])
        support = np.maximum(support, (np.linalg.norm(shallow - stock, axis=2) <= 13).mean(axis=1))
    if not _paper_stock(stock) or np.min(support) < .78:
        return False, False, None
    height, width = image.shape[:2]
    outside = edge_positions - 5.5 * inward[:, None, :]
    outside_in_frame = ((outside >= 0) & (outside <= [width - 1, height - 1])).all(axis=(1, 2))
    exterior_lab = sample_lab_float32(image, outside)
    background = np.median(exterior_lab, axis=1)
    sigma = np.maximum(1., 1.4826 * np.median(np.linalg.norm(exterior_lab - background[:, None], axis=2), axis=1))
    adjoining = np.stack((background, np.roll(background, 1, axis=0)), axis=1)
    known_background = outside_in_frame & np.roll(outside_in_frame, 1)
    previous = -np.roll(directions, 1, axis=0)
    reach = int(np.clip(.22 * np.linalg.norm(sides, axis=1).min(), 16, 320))
    thresholds = np.maximum(4.5, 4 * np.maximum(sigma, np.roll(sigma, 1)))
    fronts = [_corner_front(image, corner, arm, prior, stock, reach, bg, threshold)
              for corner, arm, prior, bg, threshold in zip(quad, directions, previous, adjoining, thresholds, strict=True)]
    offsets = np.array([[2.5, 2.5], [5.0, 2.5], [2.5, 5.0]])
    tips = quad[:, None] + directions[:, None] * offsets[None, :, :1] + previous[:, None] * offsets[None, :, 1:]
    tips = sample_lab_float32(image, tips)
    material = np.median(tips, axis=1)
    different = np.linalg.norm(material - stock, axis=1) >= 24
    coherent = np.max(np.linalg.norm(tips - material[:, None], axis=2), axis=1) <= 15
    candidates = different & coherent
    stock_covered = False
    holder = False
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
        difference = np.linalg.norm(adjoining - material[:, None], axis=2)
        diagonal = np.array([front is not None and front[0] != "arc" for front in fronts])
        holder = bool(np.any(known_background & candidates & diagonal & (difference.min(axis=1) >= thresholds))
                      or np.any(covered & known_background[candidates] & (difference[candidates].min(axis=1) >= 20)))
    if not holder:
        holder = _outlined_corner_mount(image, quad, directions, previous, stock, adjoining, known_background)
    return stock_covered or holder, holder, fronts


def _corner_front(image, corner, arm, prior, stock, reach, adjoining, threshold):
    """Measure seven native half-amplitude crossings in the coordinate frame of the two tangent sides."""
    basis = np.float32([arm, prior])
    sine = abs(float(np.linalg.det(basis)))
    if sine < .45:
        return None
    optical = corner - .5 * (arm + prior) / sine
    material = np.median(sample_lab_float32(image, optical + np.float32([.8, 1.3, 1.8])[:, None] * (arm + prior)), axis=0)
    delta = stock - material
    amplitude = np.linalg.norm(delta)
    if amplitude < 16:
        return None
    angles = np.deg2rad(np.linspace(5, 85, 7))
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    depths = np.arange(0, reach + .25, .25, dtype=np.float32)
    points = optical + (rays @ basis)[:, None] * depths[:, None]
    valid = ((points >= 0) & (points <= np.array(image.shape[1::-1]) - 1)).all(axis=2)
    profiles = sample_lab_float32(image, points)
    levels = (profiles - material) @ delta / amplitude ** 2
    crosses = (levels[:, :-1] < .5) & (levels[:, 1:] >= .5) & valid[:, :-1] & valid[:, 1:]
    if not crosses.any(axis=1).all():
        return None
    rows = np.arange(len(rays))
    col = crosses.argmax(axis=1)
    t = depths[col] + .25 * (.5 - levels[rows, col]) / np.maximum(levels[rows, col + 1] - levels[rows, col], .001)
    if (np.any(t < 2) or np.any(col + 16 >= len(depths))
            or np.any(levels[rows[:, None], col[:, None] + [8, 12, 16]].mean(axis=1) < .72)):
        return None
    local = t[:, None] * rays
    if np.any(np.diff(local[:, 0]) > .7) or np.any(np.diff(local[:, 1]) < -.7):
        return None
    native = (local @ basis).astype(np.float32)
    vx, vy, x, y = cv2.fitLine(native, cv2.DIST_HUBER, 0, .01, .01).ravel()
    normal = np.float32([-vy, vx])
    intercept = float(normal @ [x, y])
    projections = basis @ normal
    if np.all(np.abs(projections) > .15):
        intercepts = intercept / projections
        if (np.all((intercepts > 5) & (intercepts <= reach))
                and np.percentile(np.abs(native @ normal - intercept), 90) <= .85):
            if np.linalg.norm(np.median(profiles[3, col[3] + np.array([7, 10, 13])], axis=0) - stock) > 8:
                return None
            # Intersect the measured diagonal with the two fitted straight print sides.
            if intercept < 0:
                normal, intercept, projections = -normal, -intercept, -projections
            ends = (intercept + .5 - (corner - optical) @ normal) / projections
            return "clip", float(t[3] / np.sqrt(2)), np.float32([corner + ends[1] * prior, corner + ends[0] * arm])

    # The axis ratio allows foreshortening. For any ratio, each crossing independently
    # gives the radius of the ellipse tangent to both optical sides at this corner.
    ratios = np.geomspace(.55, 1 / .55, 49)[:, None]
    u, v = local.T
    radii = np.median(u + v / ratios + np.sqrt(2 * u * v / ratios), axis=1)[:, None]
    ru, rv = radii, radii * ratios
    a, b = u / ru - 1, v / rv - 1
    dual = np.linalg.inv(basis).T
    gradient = np.stack((2 * a / ru, 2 * b / rv), axis=2) @ dual
    distance = np.abs(a * a + b * b - 1) / np.maximum(np.linalg.norm(gradient, axis=2), .001)
    error = np.percentile(distance, 90, axis=1)
    fit = int(np.argmin(error))
    ru, rv = float(ru[fit, 0]), float(rv[fit, 0])
    if error[fit] > 1.2 or min(ru, rv) < 6 or max(ru, rv) > reach:
        return None
    # Verify Euclidean residuals against points on the fitted arc in source pixels.
    angles = np.linspace(0, np.pi / 2, int(np.ceil(np.pi * max(ru, rv))) + 1)
    arc = np.column_stack((ru * (1 - np.cos(angles)), rv * (1 - np.sin(angles)))) @ basis
    distances = np.linalg.norm(native[:, None] - arc, axis=2).min(axis=1)
    if np.percentile(distances, 90) > 1.2:
        return None
    theta = np.linspace(0, np.pi / 2, 13)
    c, s = np.cos(theta), np.sin(theta)
    curve = optical + np.column_stack((ru * (1 - c), rv * (1 - s))) @ basis
    inward = np.column_stack((c / ru, s / rv)) @ dual
    curve += .5 * inward / np.linalg.norm(inward, axis=1)[:, None]
    diagonal_depth = float(t[3] / np.sqrt(2))
    material_step = np.min(np.linalg.norm(adjoining - material, axis=1))
    if material_step >= threshold:
        # A small holder can cover the middle of an arc while leaving both tangencies visible.
        u = diagonal_depth * np.linspace(.30, 1.70, 9)
        v = np.arange(1.25, 2.5 * diagonal_depth + 2, .25)
        probes = optical + u[:, None, None] * arm + v[:, None] * prior
        distinct = np.linalg.norm(sample_lab_float32(image, probes) - material, axis=2) > min(8., .50 * material_step)
        exits = ~distinct[:, :-2] & distinct[:, 1:-1] & distinct[:, 2:]
        rows = exits.any(axis=1)
        if rows.sum() >= 7:
            depths = v[exits[rows].argmax(axis=1)] + .125
            slope, intercept = np.polyfit(u[rows], depths, 1)
            if -2. < slope < -.5 and np.percentile(np.abs(depths - slope * u[rows] - intercept), 90) <= 1.:
                witnessed = optical + native[::-1] + .5 * (arm + prior) / np.linalg.norm(arm + prior)
                return "clipped_arc", diagonal_depth, np.float32([curve[0], *witnessed, curve[-1]])
    return "arc", diagonal_depth, curve.astype(np.float32)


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
    previous = np.roll(outward, 1, axis=0)
    ring = quad + 2.5 * (previous + outward) / (1 + np.sum(previous * outward, axis=1))[:, None]
    positions = np.concatenate([
        np.linspace(start, end, int(np.ceil(np.linalg.norm(end - start))) + 1)
        for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True)
    ] + [quad + fraction * (ring - quad) for fraction in (.4, .7)])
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


def rounded_stock_detected(
    image: np.ndarray, quad: np.ndarray, sides: list[dict], neighbors: Sequence[np.ndarray],
    substrate: PageSubstrateModel | None,
) -> bool:
    return rounded_stock_geometry(image, quad, sides, neighbors, substrate)[0]


def rounded_stock_geometry(image, quad, sides, neighbors, substrate):
    """A measured rounded card can retain a localized clip in its visible outline."""
    if (substrate is None or not substrate.available or len(sides) != 4
            or any(side.get("corner_support") is None or side.get("support", 0) < .85 for side in sides)):
        return False, None
    key = ("rounded", quad.tobytes(), tuple(np.asarray(p).tobytes() for p in neighbors), substrate.cache_key())
    return _corner_cache.measure(image, key, lambda: _measure_rounded_stock(image, quad, neighbors, substrate))


def _measure_rounded_stock(image, quad, neighbors, substrate):
    near_peer = any(_side_near_neighbor(a, b, neighbors, reach=8.) for a, b in zip(quad, np.roll(quad, -1, axis=0)))
    _, _, fronts = _corner_observations(image, quad)
    if fronts is None or any(front is None for front in fronts):
        return False, None
    arcs = [i for i, front in enumerate(fronts) if front[0] == "arc"]
    if len(arcs) < 3 or np.ptp([fronts[i][1] for i in arcs]) > 3:
        return False, None
    if len(arcs) == 3 and fronts[next(i for i in range(4) if i not in arcs)][1] <= np.median([fronts[i][1] for i in arcs]):
        return False, None
    if not _stock_ring(image, quad, substrate.median_lab):
        return False, None
    edges = np.roll(quad, -1, axis=0) - quad
    directions = edges / np.linalg.norm(edges, axis=1)[:, None]
    tips = quad + directions - np.roll(directions, 1, axis=0)
    tolerance = substrate.tolerance(floor=8., ceiling=15.)
    if np.any(substrate.distance(sample_lab_float32(image, tips[arcs]), tips[arcs]) > tolerance):
        return False, None
    for i, (_, _, curve) in enumerate(fronts):
        start, end = curve[-1], fronts[(i + 1) % 4][2][0]
        line = np.linspace(start, end, max(4, int(np.ceil(np.linalg.norm(end - start) / 2))))
        inward = np.float32([-directions[i, 1], directions[i, 0]])
        probes = line[:, None] + np.float32([-2.5, 1.75])[:, None] * inward
        colors = sample_lab_float32(image, probes)
        seen = ((substrate.distance(colors[:, 0], probes[:, 0]) <= tolerance)
                & (np.linalg.norm(colors[:, 0] - colors[:, 1], axis=1) > 12))
        if np.any(~seen[:-2] & ~seen[1:-1] & ~seen[2:]):
            return not near_peer, None
    outline = np.concatenate([front[2] for front in fronts])
    if neighbors and not _rounded_peer_fringe(image, quad, outline, neighbors):
        return False, None
    return not near_peer, outline


def _rounded_peer_fringe(image, quad, outline, neighbors):
    """A competing mask may spill onto observed stock. A claim inside the image remains unresolved."""
    hull = cv2.convexHull(outline)
    stock = None
    for peer in neighbors:
        area, overlap = cv2.intersectConvexConvex(hull, cv2.convexHull(peer))
        if area <= 1 or overlap is None:
            continue
        if area > .05 * cv2.contourArea(hull):
            return False
        x, y, w, h = cv2.boundingRect(overlap)
        origin = np.int32([x - 2, y - 2])
        def raster(contour):
            return cv2.fillPoly(np.zeros((h + 4, w + 4), np.uint8),
                                [np.rint((contour - origin) * 16).astype(np.int32)], 1, shift=4)
        core = cv2.erode(raster(outline), np.ones((3, 3), np.uint8))
        rows, cols = np.nonzero(core & raster(peer))
        if not len(rows):
            continue
        if stock is None:
            bands = [_edge_band(image, a, b, [3, 4]) for a, b in zip(quad, np.roll(quad, -1, axis=0))]
            stock = np.median(bands, axis=(0, 1, 2))
        points = np.column_stack((cols, rows)) + origin
        if np.any(np.linalg.norm(sample_lab_float32(image, points) - stock, axis=1) > 12):
            return False
    return True


def pale_motif_margin_uncertain(
    image: np.ndarray, motif: np.ndarray, substrate: PageSubstrateModel | None = None,
) -> bool:
    """Veto an inner seam if a second pale band still separates it from the stock."""
    suspect_sides = 0
    backing = None
    for start, end in zip(motif, np.roll(motif, -1, axis=0), strict=True):
        tangent = end - start
        outward = np.float32([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
        centers = start + np.linspace(.17, .83, 48, dtype=np.float32)[:, None] * tangent
        depths = np.float32([2, 3, 4, 11, 13, 15])
        probes = centers[:, None, :] + depths[None, :, None] * outward
        if np.any((probes < 0) | (probes > np.array(image.shape[1::-1]) - 1)):
            continue
        colors = sample_lab_float32(image, probes)
        paper = np.median(colors[:, 3:], axis=1)
        pale = np.median(colors[:, :3], axis=1)
        center = np.median(paper, axis=0)
        if not _is_pale_stock(center):
            continue
        shifts = pale - paper
        delta = np.median(shifts, axis=0)
        distance = np.linalg.norm(delta)
        if 1.8 <= distance <= 15 and np.mean(
            (np.linalg.norm(paper - center, axis=1) <= 3)
            & (np.linalg.norm(shifts - delta, axis=1) <= max(1.6, distance * .55))
            & (np.linalg.norm(shifts, axis=1) >= 1.6)
        ) >= .78:
            if substrate is not None and substrate.available:
                backing_here = np.median(substrate.predict(probes[:, 4]), axis=0)
            else:
                if backing is None:
                    backing = _backing_color(image)
                backing_here = backing
            if np.linalg.norm(center - backing_here) > 9:
                suspect_sides += 1
    return suspect_sides >= 2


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


def _discarded_strip_is_exterior(
    image: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    cand_line: np.ndarray,
    substrate: PageSubstrateModel | None,
    own_rim: np.ndarray | None,
    *,
    strong_edge: bool,
) -> tuple[bool, float, float]:
    """Check whether a wider inward recovery only trims backing/exterior material.

    Returns (is_exterior, mid_offset, p85_offset).
    """
    tangent = end - start
    length = float(np.linalg.norm(tangent))
    if length < 12.0:
        return False, 0.0, 0.0
    inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
    positions = start + np.linspace(0.14, 0.86, 48, dtype=np.float32)[:, None] * tangent
    projected = -(positions @ cand_line[:2] + cand_line[2]) / float(cand_line[:2] @ inward)
    mid_offset = float(np.median(projected))
    p85_offset = float(np.percentile(projected, 85))
    if p85_offset <= 2.0:
        return True, mid_offset, p85_offset
    pos_mask = projected > 2.0
    if int(np.count_nonzero(pos_mask)) < 8:
        return True, mid_offset, p85_offset
    positions = positions[pos_mask]
    projected = projected[pos_mask]
    upper = np.array(image.shape[1::-1], dtype=np.float32) - 1
    offsets = np.column_stack((projected * 0.22, projected * 0.50, projected * 0.78))
    coords = positions[:, None, :] + offsets[:, :, None] * inward
    if np.any((coords < 0) | (coords > upper)):
        return False, mid_offset, p85_offset
    bgr = cv2.remap(image, coords[:, :, 0].astype(np.float32), coords[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    lab = bgr_image_to_lab_float32(bgr)
    flat = lab.reshape(-1, 3)
    med = np.median(flat, axis=0)
    spread_p80 = float(np.percentile(np.linalg.norm(flat - med, axis=1), 80))

    # Never trim away the print's own uniform pale paper border when the other fitted
    # sides sit on that same uniform pale paper stock (even on a pale album page,
    # trimming it would asymmetrically remove one side's paper border).
    if own_rim is not None and _is_pale_stock(own_rim):
        rim_dist = float(np.linalg.norm(med - own_rim))
        if rim_dist <= 14.0 and spread_p80 <= 12.0:
            return False, mid_offset, p85_offset

    if substrate is not None and substrate.available:
        tol = max(18.0, 3.0 * substrate.residual_p85 + 6.0)
        sub_ok = substrate.distance(lab, coords).ravel() <= tol
        if float(np.mean(sub_ok)) >= 0.55:
            return True, mid_offset, p85_offset
        chroma = np.linalg.norm(flat[:, 1:] - 128.0, axis=1)
        dark_ext = (flat[:, 0] <= 115.0) & (chroma <= 42.0)
        # Allow trimming dark table/frame exterior OR a mixed strip spanning both
        # album substrate and dark table outside the page edge.
        if strong_edge and float(np.mean(sub_ok | dark_ext)) >= 0.62:
            return True, mid_offset, p85_offset
        # Textured/ribbed pale album backing (e.g. vintage self-adhesive dots) combined
        # with substrate or dark table has high texture spread and differs from smooth print stock.
        ribbed_pale = (flat[:, 0] >= 145.0) & (chroma <= 42.0)
        if (
            strong_edge
            and spread_p80 >= 12.0
            and float(np.mean(sub_ok | dark_ext | ribbed_pale)) >= 0.72
            and (own_rim is None or float(np.linalg.norm(med - own_rim)) >= 12.0)
        ):
            return True, mid_offset, p85_offset
        return False, mid_offset, p85_offset

    # Fallback when page substrate could not be estimated (e.g., heavily textured page):
    if strong_edge and med[0] <= 115.0 and float(np.linalg.norm(med[1:] - 128.0)) <= 24.0:
        return True, mid_offset, p85_offset
    if (
        strong_edge
        and med[0] >= 145.0
        and float(np.linalg.norm(med[1:] - 128.0)) <= 30.0
        and (own_rim is None or float(np.linalg.norm(med - own_rim)) >= 14.0 or spread_p80 >= 12.0)
    ):
        return True, mid_offset, p85_offset
    return False, mid_offset, p85_offset


def _parallel_reseed(
    start: np.ndarray,
    end: np.ndarray,
    opp_line: np.ndarray | None,
    prev_line: np.ndarray | None = None,
    next_line: np.ndarray | None = None,
    max_clip: float = 160.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-orient a skewed proposal side parallel to its opposite edge and clip to fitted flanks."""
    s_out, e_out = start.astype(np.float32), end.astype(np.float32)
    raw_vec = e_out - s_out
    raw_len = float(np.linalg.norm(raw_vec))
    if raw_len < 12.0:
        return s_out, e_out
    raw_dir = raw_vec / raw_len
    if opp_line is not None:
        opp_dir = np.array([-opp_line[1], opp_line[0]], dtype=np.float32)
        opp_norm = float(np.linalg.norm(opp_dir))
        if opp_norm >= 1e-6:
            opp_dir /= opp_norm
            if float(opp_dir @ raw_dir) < 0.0:
                opp_dir = -opp_dir
            if float(opp_dir @ raw_dir) >= 0.85:
                mid = 0.5 * (s_out + e_out)
                s0 = float((s_out - mid) @ opp_dir)
                s1 = float((e_out - mid) @ opp_dir)
                if s1 - s0 >= 12.0:
                    s_out = (mid + s0 * opp_dir).astype(np.float32)
                    e_out = (mid + s1 * opp_dir).astype(np.float32)

    # Clip floating overhangs beyond already-fitted adjacent edges so empty corners
    # outside the print do not depress corner_support during coarse recovery.
    seg_line = np.cross(np.array([s_out[0], s_out[1], 1.0]), np.array([e_out[0], e_out[1], 1.0]))
    cur_len = float(np.linalg.norm(e_out - s_out))
    if cur_len < 12.0:
        return s_out, e_out
    new_s, new_e = s_out, e_out
    if prev_line is not None:
        hit = np.cross(seg_line, prev_line)
        if abs(hit[2]) > 1e-6:
            pt = (hit[:2] / hit[2]).astype(np.float32)
            if float(np.linalg.norm(pt - s_out)) <= max_clip:
                new_s = pt
    if next_line is not None:
        hit = np.cross(seg_line, next_line)
        if abs(hit[2]) > 1e-6:
            pt = (hit[:2] / hit[2]).astype(np.float32)
            if float(np.linalg.norm(pt - e_out)) <= max_clip:
                new_e = pt
    if float(np.linalg.norm(new_e - new_s)) >= 0.55 * cur_len and float((new_e - new_s) @ (e_out - s_out)) > 0:
        return new_s, new_e
    return s_out, e_out


def _is_inverted_page_edge(
    image: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    line: np.ndarray,
    substrate: PageSubstrateModel | None,
    own_rim: np.ndarray | None,
) -> tuple[bool, float]:
    """Return (True, opt_offset) if a line grabbed the album page's outer edge instead of the print.

    When a photo sits near the boundary of a pale album page, the high-contrast edge
    between the pale page and a dark table/floor/binding can outscore the true print
    edge. Its signature is inverted polarity: pale album backing sits INSIDE the fitted
    line while a much darker non-substrate region sits OUTSIDE it.
    """
    if substrate is None or not substrate.available or not substrate.is_pale():
        return False, 0.0
    tangent = end - start
    length = float(np.linalg.norm(tangent))
    if length < 12.0:
        return False, 0.0
    inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
    first, last = _line_endpoints(start, end, line)
    opt_first = first - 0.5 * inward
    opt_last = last - 0.5 * inward
    mid_prop = 0.5 * (start + end)
    mid_opt = 0.5 * (opt_first + opt_last)
    opt_offset = float(np.dot(mid_opt - mid_prop, inward))

    positions = opt_first + np.linspace(0.15, 0.85, 36, dtype=np.float32)[:, None] * (opt_last - opt_first)
    in_pts = np.stack((positions + 2.5 * inward, positions + 5.0 * inward), axis=1)
    out_pts = np.stack((positions - 2.5 * inward, positions - 5.0 * inward), axis=1)
    upper = np.array(image.shape[1::-1], dtype=np.float32) - 1
    if np.any((in_pts < 0) | (in_pts > upper) | (out_pts < 0) | (out_pts > upper)):
        return False, opt_offset

    in_lab = bgr_image_to_lab_float32(
        cv2.remap(image, in_pts[:, :, 0].astype(np.float32), in_pts[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    )
    out_lab = bgr_image_to_lab_float32(
        cv2.remap(image, out_pts[:, :, 0].astype(np.float32), out_pts[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    )
    d_in = float(np.median(substrate.distance(in_lab, in_pts)))
    d_out = float(np.median(substrate.distance(out_lab, out_pts)))
    in_med = np.median(in_lab.reshape(-1, 3), axis=0)
    out_med = np.median(out_lab.reshape(-1, 3), axis=0)
    in_p80 = float(np.percentile(np.linalg.norm(in_lab.reshape(-1, 3) - in_med, axis=1), 80))

    # Protect genuine smooth white-bordered prints if the other sides share the same stock.
    if own_rim is not None and _is_pale_stock(own_rim):
        if float(np.linalg.norm(in_med - own_rim)) <= 12.0 and in_p80 <= 10.0:
            return False, opt_offset

    tol_in = max(16.0, 3.0 * substrate.residual_p85 + 6.0)
    pale_or_sub_inside = (
        d_in <= tol_in
        or (in_med[0] >= 160.0 and float(np.linalg.norm(in_med[1:] - 128.0)) <= 28.0 and d_in <= 36.0)
    )
    much_darker_outside = (
        d_out >= max(tol_in + 14.0, 2.2 * d_in + 14.0)
        and float(in_med[0] - out_med[0]) >= 22.0
    )
    # Also catch a shaded pale-page edge against a very dark table/floor/backdrop
    # (on a pale album page, a real print's exterior is pale page, not a dark table).
    shaded_page_to_dark_table = (
        float(out_med[0]) <= 75.0
        and float(in_med[0] - out_med[0]) >= 35.0
        and d_out >= d_in + 30.0
    )
    return bool((pale_or_sub_inside and much_darker_outside) or shaded_page_to_dark_table), opt_offset


def _side_near_neighbor(
    start: np.ndarray,
    end: np.ndarray,
    neighbor_polygons: Sequence[np.ndarray],
    reach: float,
) -> bool:
    """Return True when a neighboring print lies immediately outside this side."""
    if not neighbor_polygons:
        return False
    tangent = end - start
    length = float(np.linalg.norm(tangent))
    if length < 12.0:
        return False
    inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
    positions = start + np.linspace(0.15, 0.85, 16, dtype=np.float32)[:, None] * tangent
    probes = np.vstack([positions - d * inward for d in (2.0, min(reach, 12.0))])
    for poly in neighbor_polygons:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3:
            continue
        low, high = pts.min(axis=0), pts.max(axis=0)
        if np.any(probes.max(axis=0) < low) or np.any(probes.min(axis=0) > high):
            continue
        if sum(cv2.pointPolygonTest(pts, (float(px), float(py)), False) >= 0 for px, py in probes) >= 4:
            return True
    return False


def _multiscale_print_side(
    image: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    reach: int,
    neighbor_polygons: Sequence[np.ndarray],
    substrate: PageSubstrateModel,
    own_rim: np.ndarray | None,
) -> tuple[np.ndarray, dict] | None:
    """Locate a missed side at print scale and verify its material at source resolution."""
    tangent = end - start
    length = float(np.linalg.norm(tangent))
    if length < 320:
        return None
    scale = 240.0 / length
    inward = np.array([-tangent[1], tangent[0]], dtype=np.float32) / length
    extent = np.array(image.shape[1::-1])
    pad = reach + int(np.ceil(5 / scale))
    origin = np.maximum(0, np.floor(np.minimum(start, end)).astype(int) - pad)
    limit = np.minimum(extent, np.ceil(np.maximum(start, end)).astype(int) + pad + 1)
    roi = image[origin[1]:limit[1], origin[0]:limit[0]]
    size = np.maximum(2, np.rint((limit - origin) * scale).astype(int))
    small = cv2.resize(roi, tuple(size), interpolation=cv2.INTER_AREA)
    gain = size / (limit - origin)
    a, b = np.float32((np.array([start, end]) - origin + .5) * gain - .5)
    radius = max(4, round(reach * scale))
    coarse, evidence = _side_line(small, a, b, radius, max_slope=.26)
    if coarse is None or evidence["support"] < .82 or evidence["corner_support"] < .55:
        return None
    ends = np.array(_line_endpoints(a, b, coarse))
    small_normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
    # _side_line returns the first inside pixel center. Undo its half-pixel
    # offset before changing grids, then apply it in native pixels.
    first, last = np.float32((ends - .5 * small_normal + .5) / gain + origin - .5 + .5 * inward)
    native_radius = max(4, int(np.ceil(2.5 / scale)))
    fractions = np.linspace(.06, .94, 48, dtype=np.float32)[:, None]
    measured = None
    fine, native = _side_line(image, first, last, native_radius)
    if fine is not None and native["support"] >= .82 and native["corner_support"] >= .55:
        first, last = _line_endpoints(first, last, fine)
        evidence = native
    else:
        # A gently bowed edge can miss the one-pixel straight-line fit over
        # its full length. Locate each endpoint from its own half of the edge.
        mid = (first + last) / 2
        halves = [_side_line(image, a, b, native_radius) for a, b in ((first, mid), (mid, last))]
        if all(line is not None and piece["support"] >= .82 and piece["corner_support"] >= .55
               for line, piece in halves):
            head, left_mid = _line_endpoints(first, mid, halves[0][0])
            right_mid, tail = _line_endpoints(mid, last, halves[1][0])
            if np.linalg.norm(left_mid - right_mid) <= native_radius:
                first, last = head, tail
                measured = np.where(fractions < .5, first + 2 * fractions * (left_mid - first),
                                    last + 2 * (1 - fractions) * (right_mid - last))
        evidence["maximum_residual_px"] = round(evidence["maximum_residual_px"] / scale, 4)

    if measured is None:
        measured = first + fractions * (last - first)
    seed = start + fractions * tangent
    support = _edge_material_support(image, measured, seed, inward, max(3.0, 1.5 / scale),
                                     neighbor_polygons, substrate, own_rim)
    if support is None:
        return None
    line = np.cross([*first, 1.0], [*last, 1.0])
    return line / np.linalg.norm(line[:2]), {
        **evidence, "multiscale_recovery": True, "search_radius_px": reach,
        "exterior_support": round(support, 4),
    }


def _edge_material_support(
    image: np.ndarray, measured: np.ndarray, seed: np.ndarray, inward: np.ndarray, depth: float,
    neighbor_polygons: Sequence[np.ndarray], substrate: PageSubstrateModel, own_rim: np.ndarray | None,
) -> float | None:
    outside, inside = measured - depth * inward, measured + depth * inward
    # Sample the disputed strip as well as the optical edge. A line inside a
    # scene can be perfectly straight, but the discarded pixels must be album
    # backing or belong to a neighboring photograph.
    strip = measured[:, None] + np.float32([.25, .55, .85])[None, :, None] * (seed - measured)[:, None]
    samples = np.concatenate((outside[:, None], inside[:, None], strip), axis=1)
    if np.any((samples < 0) | (samples > np.array(image.shape[1::-1]) - 1)):
        return None
    lab = sample_lab_float32(image, samples)
    residual = lab - substrate.predict(samples)
    tolerance = max(16.0, substrate.tolerance(scale=3.0, ceiling=24.0))
    anchors = np.linalg.norm(residual[:, 0], axis=1) <= tolerance
    if anchors.mean() < .30:
        return None
    # A curled album leaf can be locally darker than the page-wide lighting plane.
    local_bias = np.median(residual[anchors, 0], axis=0)
    distance = np.linalg.norm(residual - local_bias, axis=2)
    page_like = distance <= tolerance
    peer = np.zeros(page_like.shape, dtype=bool)
    low, high = samples.min(axis=(0, 1)), samples.max(axis=(0, 1))
    for polygon in neighbor_polygons:
        if np.any(polygon.max(axis=0) < low) or np.any(polygon.min(axis=0) > high):
            continue
        contour = np.asarray(polygon, dtype=np.float32)
        peer |= np.array([cv2.pointPolygonTest(contour, tuple(pt), False) >= 0
                          for pt in samples.reshape(-1, 2)]).reshape(peer.shape)
    material_step = np.linalg.norm(lab[:, 1] - lab[:, 0], axis=1) >= 7
    exposed = page_like[:, 0] & (distance[:, 1] > distance[:, 0] + 4)
    offset = (measured - seed) @ inward
    # A coarse peer mask can spill across a real seam. An inward move may
    # relinquish that shared strip if exposed backing corroborates the edge.
    open_page = exposed & ~peer[:, 0] & ~peer[:, 1]
    peer_edge = peer[:, 0] & (~peer[:, 1] | (offset >= 0))
    supported = material_step & ((exposed & ~peer[:, 1]) | peer_edge)
    if open_page.mean() < .30 or supported.mean() < .72:
        return None
    removed, added = offset > 2 * depth, offset < -2 * depth
    if removed.any():
        difference = lab[:, 2:] - lab[:, :1]
        # At a raised print edge, the first outside sample can sit in its shadow.
        matches_outside = (np.linalg.norm(difference, axis=2) <= 10) | (
            (difference[:, :, 0] >= 0) & (np.linalg.norm(difference[:, :, 1:], axis=2) <= 5)
        )
        exterior = (page_like[:, 2:] & matches_outside) | peer[:, 2:]
        # Thin marks on the leaf can cross a probe. Require a majority of
        # backing samples on nearly every ray, across the length of the strip.
        exterior_rays = exterior[removed].sum(axis=1) >= 2
        if exterior_rays.mean() < .88 or exterior[removed].mean() < .75:
            return None
        if own_rim is not None and _is_pale_stock(own_rim) and (
            np.linalg.norm(lab[removed, 2:] - own_rim, axis=2) <= 12
        ).mean() >= .65:
            return None
    if added.any() and (page_like[:, 2:] | peer[:, 2:])[added].mean() > .12:
        return None
    return float(supported.mean())


def refine_print_boundary(
    image: np.ndarray, proposal: np.ndarray, *, search_radius: int | None = None,
    neighbor_polygons: Sequence[np.ndarray] = (),
    substrate: PageSubstrateModel | None = None,
    peer_edges: Sequence[PeerOpticalEdge] | None = None,
) -> tuple[np.ndarray | None, dict, list[str]]:
    if peer_edges is not None:
        return _measure_print_boundary(image, proposal, search_radius, neighbor_polygons, substrate, peer_edges)
    key = (proposal.round(4).tobytes(), search_radius, tuple(np.asarray(p).tobytes() for p in neighbor_polygons),
           substrate.cache_key() if substrate is not None else None)
    return _boundary_cache.measure(image, key, lambda: _measure_print_boundary(
        image, proposal, search_radius, neighbor_polygons, substrate, None,
    ))


def _initial_print_sides(image, proposal, radius, wider, substrate, neighbor_polygons):
    maximum_excursion = radius
    fitted = []
    rings = {}
    for index, (start, end) in enumerate(zip(proposal, np.roll(proposal, -1, axis=0))):
        line, result = _outer_side_line(image, start, end, radius, substrate)
        if not result["ambiguous"] and wider >= radius + 4:
            first, last = _line_endpoints(start, end, line) if line is not None else (start, end)
            if line is None or _pale_outside_strip(image, first, last, substrate):
                if line is not None:
                    result["exterior_stock_band"] = True
                alternate, retry = _outer_side_line(image, first, last, wider, substrate, outward_only=True)
                if alternate is None and line is not None and not retry["ambiguous"]:
                    # Faint pale-paper edges on ribbed or pale pages can have low 1-px gradient.
                    alternate, retry = _side_line(
                        image, first, last, wider, outward_only=True, allow_faint_step=True, substrate=substrate,
                    )
                if alternate is not None:
                    alternate = _native_stock_line(image, first, last, alternate, retry)
                observation = None if alternate is None else _observe_print_rim(
                    image, first, last, alternate, minimum_transition=8 if line is None else 5,
                    substrate=substrate, neighbor_polygons=neighbor_polygons,
                )
                result["outward_search"] = {**retry, "print_rim_supported": observation is not None}
                if observation is not None:
                    color, depth, spread, strict = observation
                    retry.update(observed_rim_lab=color.tolist(), observed_rim_depth_px=depth,
                                 rim_spread_p80=spread, requires_three_sides=bool(strict))
                    rings[index] = alternate, retry, color, line is not None
        fitted.append((line, result))
    reasons = []
    if rings:
        direct = {i: color for i, (line, _) in enumerate(fitted) if i not in rings and line is not None
                  if (color := _fitted_stock_color(image, proposal[i], proposal[(i + 1) % 4], line, substrate)) is not None}
        # A warm or low-amplitude band needs independently matching stock on three sides.
        corroborated = set()
        colors = {**direct, **{i: ring[2] for i, ring in rings.items() if ring[1]["rim_spread_p80"] <= 4.5}}
        for group in combinations(colors, 3):
            if all(np.linalg.norm(colors[i] - colors[j]) <= 8 for i, j in combinations(group, 2)):
                corroborated.update(group)
        rings = {i: ring for i, ring in rings.items() if not ring[1]["requires_three_sides"] or i in corroborated}
    if rings:
        coherent = max((
            [index for index, (_, _, color, _) in rings.items() if np.linalg.norm(color - seed) <= 14]
            for _, _, seed, _ in rings.values()
        ), key=len)
        replaces_any = any(replaces_supported for _, _, _, replaces_supported in rings.values())
        if len(coherent) >= 2 or (rings[coherent[0]][1]["requires_three_sides"] and coherent[0] in corroborated):
            # A strong near line can bound the image ink. Move past it when a common
            # physical rim continues on more than one side.
            for index in coherent:
                alternate, retry, _, _ = rings[index]
                result = fitted[index][1]
                result.update(retry)
                fitted[index] = alternate, result
            maximum_excursion = max(maximum_excursion, wider + radius if replaces_any else wider)
            if replaces_any and len(coherent) < 4:
                rim_color = np.median([rings[index][2] for index in coherent], axis=0)
                verified = set(coherent)
                verified.update(i for i, color in direct.items() if np.linalg.norm(color - rim_color) <= 8)
                for index in range(4):
                    if index in verified:
                        continue
                    a, b = proposal[index], proposal[(index + 1) % 4]
                    faint = (len(corroborated) >= 3 and substrate is not None and substrate.available
                             and np.linalg.norm(rim_color - substrate.predict((a + b) * .5)) < 14)
                    line, retry = _side_line(
                        image, a, b, maximum_excursion, rim_color=rim_color, substrate=substrate,
                        allow_faint_step=faint, material_directed=faint, own_rim_lab=rim_color,
                    )
                    if line is not None:
                        line = _native_stock_line(image, a, b, line, retry)
                        fitted[index] = line, {**fitted[index][1], **retry, "matched_print_rim": True}
                        verified.add(index)
                if len(verified) < 4:
                    reasons.append("PRINT_OUTER_RIM_UNCERTAIN")
        elif len(coherent) == 1:
            # Allow a single-side rim jump only when corroborated either by:
            # (a) an unsupported side with stock distinct from substrate and confirmed flanks, or
            # (b) a single motif-snapped side whose pale exterior matches the pale paper rim
            #     already present on the other fitted sides, with confirmed flanks.
            index = coherent[0]
            alternate, retry, color, replaces_supported = rings[index]
            distinct_from_substrate = (
                substrate is None
                or not substrate.available
                or float(np.linalg.norm(color - substrate.median_lab)) >= max(10.0, 2.5 * substrate.residual_p85)
            )
            matches_other_sides_paper = False
            if replaces_supported:
                own_rim = estimate_own_rim_lab(image, fitted, proposal, exclude_side=index)
                if own_rim is not None and _is_pale_stock(own_rim) and float(np.linalg.norm(color - own_rim)) <= 14.0:
                    matches_other_sides_paper = True
            endpoints = proposal[[index, (index + 1) % 4]]
            recovered = _line_endpoints(*endpoints, alternate)
            # The stronger interior edge can be the motif. Recover the submitted
            # edge when the native outer line and stock on three sides agree.
            agrees_with_seed = index in corroborated and np.max(np.linalg.norm(recovered - endpoints, axis=1)) <= 1.5
            if (
                ((not replaces_supported and distinct_from_substrate) or matches_other_sides_paper)
                and (agrees_with_seed or _flanks_support_single_side_extension(image, proposal, fitted, index, alternate, color))
            ):
                result = fitted[index][1]
                result.update(retry)
                fitted[index] = alternate, result
                maximum_excursion = max(maximum_excursion, wider + radius if replaces_supported else wider)

    return fitted, reasons, maximum_excursion


def _measure_print_boundary(image, proposal, search_radius, neighbor_polygons, substrate, peer_edges):
    sides = np.linalg.norm(np.roll(proposal, -1, axis=0) - proposal, axis=1)
    radius = search_radius or min(56, max(4, round(float(sides.min()) * 0.042)))
    wider = min(130, round(float(sides.min()) * 0.112))
    if search_radius is None and substrate is None:
        substrate = estimate_page_substrate(image, [proposal, *neighbor_polygons])
    if search_radius is None and peer_edges is None and neighbor_polygons:
        peer_edges = discover_peer_optical_edges(image, proposal, neighbor_polygons, substrate)
    active_peers: Sequence[PeerOpticalEdge] = peer_edges or ()
    fitted, reasons, maximum_excursion = _initial_print_sides(
        image, proposal, radius, wider if search_radius is None else 0, substrate, neighbor_polygons,
    )
    # Coarse 512px-mask inward overshoot recovery (3 rounds so newly recovered sides can
    # parallel-reseed their opposite side and clip adjacent overhangs).
    # Require at least one already-supported side so a floating seed with zero Pass-1
    # anchor (e.g. inside a dark nested rectangle) fails closed rather than shrinking.
    if search_radius is None and any(line is not None for line, _ in fitted):
        # First, reject any Pass-1 side that actually snapped onto the album page's own
        # outer edge (pale page inside, dark table/floor/binding outside) so it can be
        # cleanly refit inward onto the real print boundary.
        for index in range(4):
            line, item = fitted[index]
            if line is None:
                continue
            start, end = proposal[index], proposal[(index + 1) % 4]
            if _side_near_neighbor(start, end, neighbor_polygons, float(radius)):
                continue
            own_rim = estimate_own_rim_lab(image, fitted, proposal, exclude_side=index)
            is_page_edge, page_opt_off = _is_inverted_page_edge(image, start, end, line, substrate, own_rim)
            if is_page_edge:
                fitted[index] = None, {
                    **item,
                    "corner_support": None,
                    "ambiguous": False,
                    "rejected_album_page_edge_offset_px": round(page_opt_off, 2),
                }

        coarse_in = min(190, max(radius + 78, round(0.26 * float(sides.min()))))
        coarse_out = min(28, max(radius + 6, round(0.06 * float(sides.min()))))
        for _round in range(3):
            recovered_any = False
            for index in range(4):
                line, item = fitted[index]
                if line is not None or item["ambiguous"]:
                    continue
                start, end = proposal[index], proposal[(index + 1) % 4]
                if _side_near_neighbor(start, end, neighbor_polygons, float(radius)):
                    continue
                opp_line, opp_info = fitted[(index + 2) % 4]
                prev_line, prev_info = fitted[index - 1]
                next_line, next_info = fitted[(index + 1) % 4]
                opp_ok = opp_line is not None and opp_info.get("support", 0.0) >= 0.78
                search_start, search_end = _parallel_reseed(
                    start,
                    end,
                    opp_line if opp_ok else None,
                    prev_line if (prev_line is not None and prev_info.get("support", 0.0) >= 0.78) else None,
                    next_line if (next_line is not None and next_info.get("support", 0.0) >= 0.78) else None,
                    max_clip=float(coarse_in),
                )
                coarse_max_slope = 0.13
                own_rim = estimate_own_rim_lab(image, fitted, proposal, exclude_side=index)
                min_off = item.get("rejected_album_page_edge_offset_px")
                if min_off is not None:
                    min_off = float(min_off) + 4.0

                def _try_coarse(mo: float | None) -> tuple[np.ndarray | None, dict, bool]:
                    c_sub, r_sub = (None, {})
                    if substrate is not None and substrate.available:
                        c_sub, r_sub = _side_line(
                            image, search_start, search_end, coarse_out,
                            inward_radius=coarse_in, min_offset=mo,
                            substrate=substrate, substrate_outer_only=True,
                            max_slope=coarse_max_slope,
                        )
                    if (
                        c_sub is not None
                        and not r_sub.get("ambiguous")
                        and r_sub.get("support", 0.0) >= 0.68
                        and (r_sub.get("corner_support") or 0) >= 0.18
                    ):
                        return c_sub, r_sub, True
                    c_std, r_std = _side_line(
                        image, search_start, search_end, coarse_out,
                        inward_radius=coarse_in, min_offset=mo,
                        max_slope=coarse_max_slope,
                    )
                    return c_std, r_std, False

                cand, cand_res, used_sub = _try_coarse(min_off)
                if cand is not None:
                    inv_page, page_off = _is_inverted_page_edge(
                        image, search_start, search_end, cand, substrate, own_rim,
                    )
                    if inv_page:
                        # Retry strictly inward past the album-page outer edge (and any
                        # adjacent ribbed glue-dot rows if the immediate band is ambiguous).
                        for step_in in (6.0, 18.0, 30.0, 42.0):
                            cand, cand_res, used_sub = _try_coarse(page_off + step_in)
                            if (
                                cand is not None
                                and not cand_res.get("ambiguous")
                                and cand_res.get("support", 0.0) >= 0.68
                                and (cand_res.get("corner_support") or 0) >= 0.18
                            ):
                                inv_again, _ = _is_inverted_page_edge(
                                    image, search_start, search_end, cand, substrate, own_rim,
                                )
                                if not inv_again:
                                    break
                            cand = None
                elif cand_res.get("ambiguous"):
                    # Parallel exterior features (e.g. album-page edge + ribbed adhesive rows)
                    # can compete with the real print edge in the outer band. Step inward only
                    # when the skipped band is verified exterior backing/table below.
                    base_mo = 0.0 if min_off is None else float(min_off)
                    for step_in in (8.0, 20.0):
                        c_try, r_try, sub_try = _try_coarse(base_mo + step_in)
                        if (
                            c_try is not None
                            and not r_try.get("ambiguous")
                            and r_try.get("support", 0.0) >= 0.78
                            and (r_try.get("corner_support") or 0) >= 0.40
                        ):
                            inv_again, _ = _is_inverted_page_edge(
                                image, search_start, search_end, c_try, substrate, own_rim,
                            )
                            if not inv_again:
                                cand, cand_res, used_sub = c_try, r_try, sub_try
                                break
                if (
                    cand is None
                    or cand_res.get("ambiguous")
                    or cand_res.get("support", 0.0) < 0.68
                    or (cand_res.get("corner_support") or 0) < 0.18
                ):
                    continue
                strong_edge = cand_res["support"] >= 0.80 and (cand_res["corner_support"] or 0) >= 0.35
                is_exterior, mid_offset, p85_offset = _discarded_strip_is_exterior(
                    image, start, end, cand, substrate, own_rim, strong_edge=strong_edge,
                )
                # Accept either:
                # (a) clean inward overshoot trimming (mid_offset > 2 and discarded strip is exterior), or
                # (b) near-Pass-1 recovery where a crisp edge (sup >= 0.92, cs >= 0.80) only missed Pass 1
                #     because one corner slightly exceeded the small Pass-1 radius on a coarse 512px mask.
                near_pass1 = (
                    cand_res["support"] >= 0.92
                    and (cand_res["corner_support"] or 0) >= 0.80
                    and 0.0 <= mid_offset <= max(float(radius), 12.0)
                    and p85_offset <= max(float(radius) + 12.0, 24.0)
                    and (own_rim is None or not _is_pale_stock(own_rim) or is_exterior)
                )
                if (mid_offset > 2.0 and is_exterior) or near_pass1:
                    merged = {
                        **item,
                        **cand_res,
                        "coarse_inward_recovery": True,
                        "coarse_substrate_guided": used_sub,
                    }
                    fitted[index] = cand, merged
                    maximum_excursion = max(maximum_excursion, coarse_in)
                    recovered_any = True
            if not recovered_any:
                break

    if (search_radius is None and substrate is not None and substrate.available and not reasons
            and sum(line is not None for line, _ in fitted) >= 2):
        reach = min(220, round(.20 * float(sides.min())))
        for index, (line, _) in enumerate(fitted):
            if line is not None:
                continue
            recovered = _multiscale_print_side(
                image, proposal[index], proposal[(index + 1) % 4], reach, neighbor_polygons, substrate,
                estimate_own_rim_lab(image, fitted, proposal, exclude_side=index),
            )
            if recovered is not None:
                fitted[index] = recovered
                maximum_excursion = max(maximum_excursion, reach)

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
    if any(line is not None and item.get("multiscale_recovery") for line, item in fitted):
        reasons.append(PRINT_EDGE_CONFIRMATION_REQUIRED)
    if any(line is None for line, _ in fitted):
        reason = "PRINT_BOUNDARY_AMBIGUOUS" if any(item["ambiguous"] for item in evidence.values()) else "PRINT_BOUNDARY_UNSUPPORTED"
        reasons.append(reason)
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
    weak = [(i, end) for i, (line, side) in enumerate(fitted) if line is not None
            for end in (0, 1) if side[("start_support", "end_support")[end]] < .44]
    for i, end in weak:
        side = fitted[i][1]
        adjacent, other = fitted[(i + (1 if end else -1)) % 4]
        opposite_support = other.get("start_support" if end else "end_support", 0) if adjacent is not None else 0
        if side.get("matched_print_rim") and opposite_support >= .8:
            continue
        if (len(weak) == 1 and side["corner_support"] >= .34 and opposite_support >= .78
                and all(line is not None and item["support"] >= .74 and item.get("residual_p90_px", np.inf) <= 1.05
                        for line, item in fitted)
                and _weak_corner_transition(image, corners, (i + end) % 4, substrate)
                and not missing_corner_material(image, corners)):
            side["endpoint_corroborated"] = True
            continue
        reasons.append("PRINT_CORNERS_UNCERTAIN")
        break
    return corners, evidence, reasons


def _weak_corner_transition(image, corners, index, substrate):
    sides = np.roll(corners, -1, axis=0) - corners
    directions = sides / np.linalg.norm(sides, axis=1)[:, None]
    arms = np.array([directions[index], -directions[index - 1]])
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))[[index, index - 1]]
    optical = corners[index] + np.float32([3, 5, 8])[:, None] * arms[:, None] - .5 * normals[:, None]
    offsets = np.arange(-3, 3.1, .25, dtype=np.float32)
    points = optical[:, :, None] + offsets[:, None] * normals[:, None, None]
    if np.any((points < 0) | (points > np.array(image.shape[1::-1]) - 1)):
        return False
    lab = sample_lab_float32(image, points)
    outside, inside = np.median(lab[:, :, :5], axis=2), np.median(lab[:, :, -5:], axis=2)
    delta = inside - outside
    amplitude = np.linalg.norm(delta, axis=2)
    if not (np.median(amplitude) < 14 or substrate is not None and substrate.available and substrate.median_lab[0] < 100):
        return False
    valid = amplitude >= 2.5
    if substrate is not None and substrate.available:
        bg = substrate.predict(optical)
        valid &= np.linalg.norm(outside - bg, axis=2) + .8 < np.linalg.norm(inside - bg, axis=2)
    progress = np.sum((lab - outside[:, :, None]) * delta[:, :, None], axis=3) / np.maximum(amplitude[:, :, None] ** 2, .01)
    before, after = progress[:, :, :-1], progress[:, :, 1:]
    crossing = offsets[:-1] + .25 * (.5 - before) / np.maximum(after - before, .001)
    near = ((before <= .5) & (after > .5) & (np.abs(crossing) <= 1.1)).any(axis=2)
    return bool(((valid & near).sum(axis=1) >= 2).all())
