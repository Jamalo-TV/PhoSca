"""Look for small prints in unoccupied junctions between larger prints."""

from itertools import combinations

import cv2
import numpy as np

from app.pipeline.geometry import order_quad_cyclic, quad_from_polygon


_WINDOW = np.float32([[24, 24], [103, 24], [103, 103], [24, 103]])
_ROTATE_CCW = np.float64([[0, 1, 0], [-1, 0, 127], [0, 0, 1]])


def _junctions(polygons: list[np.ndarray], page_area: int):
    # This pass complements the dense-grid detector. Bound its cost even on a
    # page with many confident, overlapping instances.
    if not 4 <= len(polygons) <= 10:
        return
    anchors = []
    for polygon in polygons:
        if cv2.contourArea(polygon) >= .025 * page_area:
            try:
                anchors.append(quad_from_polygon(polygon)[0])
            except ValueError:
                continue
    for group in combinations(anchors, 4):
        quads = np.asarray(group)
        center = quads.mean(axis=(0, 1))
        closest = np.linalg.norm(quads - center, axis=2).argmin(axis=1)
        try:
            gap = order_quad_cyclic(quads[np.arange(4), closest])
        except ValueError:
            continue
        area = cv2.contourArea(gap)
        if not .0015 * page_area <= area <= .025 * page_area:
            continue
        lengths = np.linalg.norm(np.roll(gap, -1, axis=0) - gap, axis=1)
        if lengths.min() < 28 or lengths.max() > 2.6 * lengths.min():
            continue
        # Sidestep interior scenes, already detected insets, and skewed junctions.
        # Use source-pixel intersections here; a small gap is only a few pixels
        # wide on the normalized overlap evaluator's default raster.
        if any(cv2.intersectConvexConvex(gap, cv2.convexHull(p))[0] > .04 * area for p in polygons):
            continue
        yield gap


def _stock_line(lab: np.ndarray) -> np.ndarray | None:
    # Pool six adjacent scanlines at a time. The first sustained departure
    # from local backing estimates the outer stock despite ink further in.
    profiles = np.median(lab[40:88, :42].reshape(8, 6, 42, 3), axis=1)
    paper = np.median(profiles[:, 5:14], axis=1, keepdims=True)
    distance = np.linalg.norm(profiles - paper, axis=2)
    noise = np.percentile(distance[:, 4:14], 90)
    contrast = distance[:, 12:42] >= max(9, 3 * noise)
    sustained = np.lib.stride_tricks.sliding_window_view(contrast, 4, axis=1).all(axis=2)
    hits = sustained.any(axis=1)
    if hits.sum() < 7:
        return None
    x = sustained.argmax(axis=1) + 11.5
    y = np.arange(42.5, 88, 6)
    vx, vy, cx, cy = cv2.fitLine(np.float32(np.column_stack((x[hits], y[hits]))),
                                  cv2.DIST_HUBER, 0, .01, .01).ravel()
    line = np.float64([vy, -vx, vx * cy - vy * cx])
    residual = np.abs(x * line[0] + y * line[1] + line[2])
    return line if abs(vx) <= .30 and (hits & (residual <= 2.5)).sum() >= 6 else None


def measured_gap_prints(image: np.ndarray, polygons: list[np.ndarray]):
    """Yield source-space stock outlines for independent zoom-in verification."""
    height, width = image.shape[:2]
    for gap in _junctions(polygons, width * height):
        mapping = cv2.getPerspectiveTransform(_WINDOW, gap)
        canvas = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
        mapped = cv2.perspectiveTransform(canvas[None], mapping)[0]
        if (not np.isfinite(mapped).all() or np.any(mapped < 0)
                or np.any(mapped > [width - 1, height - 1])):
            continue
        patch = cv2.warpPerspective(image, mapping, (128, 128), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        inner = cv2.cvtColor(patch[37:91, 37:91], cv2.COLOR_BGR2GRAY)
        low, high = np.percentile(inner, [5, 95])
        spread = high - low
        # Text and stamps can have high contrast, with intermediate tones
        # confined to antialiased edges. Require smooth midtones in the scene.
        local_range = cv2.dilate(inner, None) - cv2.erode(inner, None)
        midtones = (inner > low + .15 * spread) & (inner < high - .15 * spread)
        if spread < 24 or np.mean(midtones & (local_range < .15 * spread)) < .10:
            continue
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        lines = []
        for turn in range(4):
            line = _stock_line(np.rot90(lab, turn))
            if line is None:
                break
            lines.append(line @ np.linalg.matrix_power(_ROTATE_CCW, turn))
        if len(lines) < 4:
            continue
        corners = np.cross(lines, np.roll(lines, 1, axis=0))
        if np.any(np.abs(corners[:, 2]) < 1e-6):
            continue
        outline = (corners[:, :2] / corners[:, 2:]).astype(np.float32)
        if np.any(outline < 7) or np.any(outline > 120):
            continue
        outline = cv2.perspectiveTransform(outline[None], mapping)[0]
        yield order_quad_cyclic(outline), gap
