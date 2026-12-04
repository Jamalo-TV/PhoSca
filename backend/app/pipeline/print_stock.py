"""Look for a faint outer print boundary beyond a stronger interior edge."""

from collections.abc import Iterator

import cv2
import numpy as np


_RECTANGLE = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
_SIDE_NAMES = ("top", "right", "bottom", "left")


def paper_continues_past_crop(image: np.ndarray, quad: np.ndarray, edges: dict) -> bool:
    """Check whether both paper flanks continue past a side with no observed border."""
    if len(edges) != 4:
        return False
    missing = [i for i, name in enumerate(_SIDE_NAMES) if not edges.get(name, {}).get("is_physical_border")]
    if len(missing) != 1:
        return False
    side = missing[0]
    steps = []
    for corner, back, flank in ((side, (side - 1) % 4, (side - 1) % 4),
                                ((side + 1) % 4, (side + 2) % 4, (side + 1) % 4)):
        rim = edges[_SIDE_NAMES[flank]].get("rim_bgr")
        arm = quad[corner] - quad[back]
        length = np.linalg.norm(arm)
        if rim is None or np.mean(rim) < 140 or length < 80:
            return False
        inward = np.float32([-arm[1], arm[0]]) / length
        if np.dot(inward, quad.mean(axis=0) - quad[corner]) < 0:
            inward = -inward
        along = np.linspace(.018, .09, 22, dtype=np.float32)[:, None, None]
        offsets = np.float32([-6, -4, -2.5, 2.5, 4, 6])[None, :, None]
        points = quad[corner] + along * arm + offsets * inward
        inside_frame = ((points >= 0) & (points < np.array(image.shape[1::-1]) - 1)).all(axis=(1, 2))
        if inside_frame.sum() < 15:
            return False
        points = points[inside_frame]
        colors = cv2.remap(image, points[..., 0].copy(), points[..., 1].copy(), cv2.INTER_LINEAR)
        outer, inner = colors[:, :3].mean(axis=1), colors[:, 3:].mean(axis=1)
        contrast = (inner - outer).mean(axis=1)
        step = np.median(contrast)
        if (abs(step) < 2 or np.mean(contrast * np.sign(step) > 1) < .75
                or np.percentile(np.abs(inner - rim), 85) > 12
                or np.percentile(np.abs(inner - np.median(inner, axis=0)), 85) > 6):
            return False
        steps.append(step)
    return bool(steps[0] * steps[1] > 0)


def _project(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), transform)[0].reshape(points.shape)


def _faint_paper_step(gray, transform, start, end, depths):
    edge = end - start
    outward = np.float32([edge[1], -edge[0]]) / np.linalg.norm(edge)
    along = np.linspace(.11, .89, 80, dtype=np.float32)[:, None, None]
    points = _project(start + along * edge + depths[None, :, None] * outward, transform)
    valid = ((points > 1) & (points < np.array(gray.shape[::-1]) - 2)).all(axis=2)
    samples = cv2.remap(gray, points[..., 0].copy(), points[..., 1].copy(), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    collar = samples[:, 8:12].mean(axis=1)
    if np.median(collar) < 140 or np.percentile(np.abs(collar - np.median(collar)), 85) > 9:
        return 0., 0.
    smooth = cv2.GaussianBlur(samples, (5, 1), .9)
    jump = smooth[:, 8:] - smooth[:, :-8]
    quarters = np.stack([part.mean(axis=0) for part in np.array_split(jump, 4)])
    step = np.median(quarters, axis=0)
    sign = np.sign(step)
    support = (quarters * sign).min(axis=0)
    sharpness = np.median(smooth[:, 6:-2] - smooth[:, 2:-6], axis=0) * sign
    offsets = depths[4:-4]
    possible = ((offsets >= 5) & (sharpness >= .6) & (support >= 1) & (support >= .42 * abs(step))
                & (abs(step) <= 35) & ((jump * sign >= .45).mean(axis=0) >= .68) & valid[:, 8:].all(axis=0))
    ranked = np.argsort(-(support + .25 * abs(step) + .5 * sharpness))
    for index in ranked[possible[ranked]]:
        strip = samples[:, 9:index + 2]
        if strip.shape[1] and np.percentile(np.abs(strip - collar[:, None]), 85) <= 6 and (
            np.percentile(np.abs(strip - np.median(strip, axis=1, keepdims=True)), 90) <= 5
        ):
            return float(offsets[index]), float(step[index])
    return 0., 0.


def _paper_step_ends(gray, start, end, sign):
    edge = end - start
    outward = np.float32([edge[1], -edge[0]]) / np.linalg.norm(edge)
    distance = np.float32([.025, .045, .065, .085, .11])
    along = np.r_[np.arange(.12, .90, .02), distance, 1-distance, -distance, 1+distance].astype(np.float32)
    points = start + along[:, None, None] * edge + np.float32([-6, -4, -3, 3, 4, 6])[None, :, None] * outward
    valid = ((points > 1) & (points < np.array(gray.shape[::-1]) - 2)).all(axis=(1, 2))
    samples = cv2.remap(gray, points[..., 0].copy(), points[..., 1].copy(), cv2.INTER_LINEAR)
    jump = (samples[:, 3:].mean(axis=1) - samples[:, :3].mean(axis=1)) * sign
    measurements = []
    for part in np.split(np.arange(len(along)), np.arange(len(along) - 20, len(along), 5)):
        available = valid[part]
        measurements.append(np.median(jump[part][available]) if available.mean() >= .60 else np.nan)
    mid, left, right, before, after = measurements
    near = np.array([left, right]) >= max(.65, .45 * mid)
    far = np.abs([before, after]) < max(1., .55 * mid)
    return (mid >= 1) & near & far, float(np.median(samples[:-20, :3]))


def find_faint_paper_outline(image: np.ndarray, quad: np.ndarray, neighbors) -> np.ndarray | None:
    """Recover a wide pale margin only where a common faint step ends at adjacent corners."""
    scale = min(1., 1400. / max(image.shape[:2]))
    directions = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(directions, axis=1) * scale
    if lengths.min() < 48:
        return None
    normals = np.column_stack((directions[:, 1], -directions[:, 0])) / lengths[:, None]
    probes = quad[:, None] + np.linspace(.11, .89, 32, dtype=np.float32)[None, :, None] * directions[:, None]
    probes += 3.5 * normals[:, None]
    collar = cv2.remap(image, probes[..., 0].copy(), probes[..., 1].copy(), cv2.INTER_LINEAR)
    light = cv2.cvtColor(collar, cv2.COLOR_BGR2GRAY).astype(np.float32)
    median = np.median(light, axis=1)
    if ((median >= 137) & (np.percentile(np.abs(light - median[:, None]), 85, axis=1) <= 12)).sum() < 3:
        return None
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seed = quad * np.float32(scale)
    size = np.float32([lengths[::2].mean(), lengths[1::2].mean()])
    rect = _RECTANGLE * size
    transform = cv2.getPerspectiveTransform(rect, seed)
    depths = np.arange(-6, min(160., .23 * size.min()) + 8, dtype=np.float32)
    offsets, steps = np.array([_faint_paper_step(gray, transform, a, b, depths)
                               for a, b in zip(rect, np.roll(rect, -1, axis=0), strict=True)]).T
    active = offsets >= max(8., .018 * lengths.min())
    if active.sum() < 3 or steps[active].min() * steps[active].max() <= 0 or abs(steps[active]).max() > 10:
        return None
    top, right, bottom, left = offsets
    candidate = _project(np.float32([[-left, -top], [size[0]+right, -top],
                                     [size[0]+right, size[1]+bottom], [-left, size[1]+bottom]]), transform)
    if (not cv2.isContourConvex(candidate)
            or np.any((candidate < 1) | (candidate > np.array(gray.shape[::-1]) - 2))):
        return None
    ends = np.zeros((4, 2), dtype=bool)
    tones = []
    for i in np.flatnonzero(active):
        ends[i], tone = _paper_step_ends(gray, candidate[i], candidate[(i + 1) % 4], np.sign(steps[i]))
        tones.append(tone)
    if min(tones) < 140 or np.ptp(tones) > 18 or np.sum(ends[:, 0] & np.roll(ends[:, 1], 1)) < 2:
        return None
    candidate /= np.float32(scale)
    if any(cv2.intersectConvexConvex(candidate, cv2.convexHull(peer))[0] > 1 for peer in neighbors):
        return None
    return candidate


def _sample(source: np.ndarray, transform: np.ndarray, across: np.ndarray, down: np.ndarray) -> np.ndarray | None:
    points = _project(np.stack(np.broadcast_arrays(across, down), axis=-1), transform)
    if np.any((points < 0) | (points > np.array(source.shape[1::-1]) - 1)):
        return None
    return cv2.remap(source, points[..., 0].reshape(-1, 1), points[..., 1].reshape(-1, 1),
                     cv2.INTER_LINEAR).reshape(points.shape[:-1])


def _side_candidates(source: np.ndarray, quad: np.ndarray, side: int) -> Iterator[tuple[np.ndarray, float, float, float]]:
    # In the print plane, the candidate and both adjoining sides continue
    # to meet at right angles as the candidate moves farther out.
    rotated = np.roll(quad, 2 - side, axis=0)
    sides = np.linalg.norm(np.roll(rotated, -1, axis=0) - rotated, axis=1)
    width, height = sides[::2].mean(), sides[1::2].mean()
    transform = cv2.getPerspectiveTransform(_RECTANGLE * [np.float32(width), np.float32(height)], rotated)
    offsets = np.arange(2.5, 8.01, .25, dtype=np.float32)
    positions = np.linspace(.12 * width, .88 * width, 57, dtype=np.float32)
    luminance = _sample(source, transform, positions[:, None, None],
                        height + offsets[:, None] + np.float32([-.95, -.35, .95, 1.55]))
    if luminance is None:
        return
    outer = luminance[..., 2:]
    differences = luminance[..., :2].mean(axis=2) - outer.mean(axis=2)
    steps = np.median(differences, axis=0)
    signs = np.sign(steps)
    strength = np.abs(steps)
    quarters = np.stack([block.mean(axis=0) for block in np.array_split(differences * signs, 4)])
    plausible = (strength >= .47) & (strength <= 5.) & (quarters.min(axis=0) >= .50 * strength)
    side_offsets = np.float32([-.90, -.55, .55, .90])
    for index in np.flatnonzero(plausible):
        offset = offsets[index]
        strip = np.linspace(max(1.45, .35 * offset), offset - .72, 9, dtype=np.float32)
        if np.ptp(strip) < 1.6:
            continue
        levels = outer[:, index]
        if np.percentile(np.abs(levels - np.median(levels)), 80) > 3.:
            continue
        down = height + np.r_[strip, offset + np.float32([1.15, 1.65, 2.15])]
        flanks = _sample(source, transform, np.stack((side_offsets, width - side_offsets))[..., None], down)
        if flanks is None:
            continue
        # Both adjacent print sides must continue to the faint edge and terminate there.
        jumps = flanks[:, 2:].mean(axis=1) - flanks[:, :2].mean(axis=1)
        sustained = np.median(jumps[:, :9] * signs[index], axis=1)
        beyond = np.median(np.abs(jumps[:, 9:]), axis=1).max()
        if sustained.min() < max(.30, .47 * strength[index]) or beyond > .55:
            continue
        candidate = _project(_RECTANGLE * [np.float32(width), np.float32(height + offset)], transform)
        score = float(strength[index] + sustained.min() - .20 * beyond)
        yield np.roll(candidate, side - 2, axis=0), score, float(offset), float(steps[index])


def _unresolved_exterior_step(source: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[float, float] | None:
    edge = end - start
    length = float(np.linalg.norm(edge))
    outwards = np.array([edge[1], -edge[0]], dtype=np.float32) / length
    middle = np.linspace(.08, .92, 96, dtype=np.float32)
    arms = np.r_[np.linspace(-11., -3., 12), np.linspace(length + 3., length + 11., 12)] / length
    along = np.r_[middle, arms].astype(np.float32)
    depths = np.arange(.75, 10.01, .25, dtype=np.float32)
    points = start + along[:, None, None] * edge + depths[None, :, None] * outwards
    if np.any((points < 0) | (points > np.array(source.shape[1::-1]) - 1)):
        return None
    light = cv2.remap(source, points[..., 0].copy(), points[..., 1].copy(), cv2.INTER_LINEAR)
    center, before_arm, after_arm = np.split(light, [len(middle), len(middle) + 12])
    options = []
    for column in range(7, len(depths) - 8):
        core = center[:, column + 4] - center[:, column - 4]
        step = float(np.median(core))
        if not 1.15 <= abs(step) <= 5.0 or np.mean(np.sign(step) * core >= .25) < .72:
            continue
        before = np.median(center[:, column - 2] - center[:, max(column - 8, 0)])
        after = np.median(center[:, column + 8] - center[:, column + 2])
        # A local step is steeper than the adjacent lighting drift and does not
        # continue beyond the print across the album page.
        if max(abs(before), abs(after)) > .62 * abs(step):
            continue
        across = [np.median(arm[:, column + 4] - arm[:, column - 4]) for arm in (before_arm, after_arm)]
        if max(abs(x) for x in across) > .62 * abs(step):
            continue
        options.append((float(depths[column]), -step))
    return max(options, key=lambda option: abs(option[1]), default=None)


def find_outer_stock_candidate(
    image: np.ndarray, quad: np.ndarray, neighbors: list[np.ndarray],
) -> tuple[np.ndarray, str, dict] | None:
    """Find a faint outer boundary, leaving the quad alone when its flanks are uncertain."""
    # Preserve fractional light levels and convert only the local image area.
    origin = np.maximum(0, np.floor(quad.min(axis=0)).astype(int) - 24)
    high = np.minimum(image.shape[1::-1], np.ceil(quad.max(axis=0)).astype(int) + 25)
    patch = image[origin[1]:high[1], origin[0]:high[0]]
    luminance = cv2.cvtColor(np.float32(patch) / 255., cv2.COLOR_BGR2LAB)[..., 0] * 2.55
    low, high = quad.min(axis=0) - 16, quad.max(axis=0) + 16
    nearby = [cv2.convexHull(poly) for poly in neighbors if np.all(poly.min(axis=0) < high)
              and np.all(poly.max(axis=0) > low)]
    overlap = [cv2.intersectConvexConvex(quad, poly)[0] for poly in nearby]

    candidates = []
    for index, name in enumerate(_SIDE_NAMES):
        for extended, score, depth, step in _side_candidates(luminance, quad - np.float32(origin), index):
            candidate = extended + np.float32(origin)
            if (not cv2.isContourConvex(candidate) or cv2.contourArea(candidate, oriented=True) <= 0
                    or np.any((candidate < 0) | (candidate > np.array(image.shape[1::-1]) - 1))
                    or any(cv2.intersectConvexConvex(candidate, poly)[0] > already + 2
                           for poly, already in zip(nearby, overlap, strict=True))):
                continue
            candidates.append((score, index, name, depth, step, candidate))
    if candidates:
        score, index, name, depth, step, candidate = max(candidates, key=lambda item: item[0])
        competing = any(other_score >= .91 * score and (index != other_index or abs(depth - other_depth) > 1.)
                        for other_score, other_index, _, other_depth, _, _ in candidates)
        if not competing:
            return candidate, name, {"depth_px": depth, "luminance_step": step, "flanks_confirmed": True}

    local_quad = quad - np.float32(origin)
    for name, start, end in zip(_SIDE_NAMES, local_quad, np.roll(local_quad, -1, axis=0), strict=True):
        edge = _unresolved_exterior_step(luminance, start, end)
        if edge is not None:
            depth, step = edge
            tangent = end - start
            outward = np.float32([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
            points = np.float32([start, end]) + origin.astype(np.float32)
            strip = np.vstack((points + (depth + 1) * outward, points[::-1] + (depth - 1) * outward))
            if any(cv2.intersectConvexConvex(strip, poly)[0] > 2 for poly in nearby):
                continue
            return quad, name, {"depth_px": depth, "luminance_step": step, "flanks_confirmed": False}
    return None
