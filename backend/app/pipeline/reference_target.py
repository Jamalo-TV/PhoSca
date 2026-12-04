"""Identify an isolated print photographed beside a color separation guide."""
import cv2
import numpy as np

from app.pipeline.border_removal import motif_has_second_stock_band
from app.pipeline.geometry import order_quad_cyclic, quad_from_polygon


def _guide_patches(image: np.ndarray) -> tuple[int, np.ndarray] | None:
    sample = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA)
    hue, saturation, _ = cv2.split(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV))
    # The pigmented patches run magenta, red, yellow, green, cyan and blue at equal intervals.
    colors = [(hue >= 141) & (hue <= 172), (hue >= 172) | (hue <= 9), (hue >= 13) & (hue <= 38),
              (hue >= 45) & (hue <= 87), (hue >= 88) & (hue <= 110), (hue >= 113) & (hue <= 139)]
    kernel = np.ones((3, 3), np.uint8)
    patches = [cv2.erode(np.uint8(color & (saturation > 98)), kernel).astype(bool) for color in colors]
    if not all(patch.any() for patch in patches):
        return None
    for axis in (0, 1):
        strips = [patch if axis == 0 else patch.T for patch in patches]
        for sequence in (strips, strips[::-1]):
            for pitch in range(5, 24):
                length = 160 - 5 * pitch
                aligned = np.logical_and.reduce([patch[i * pitch:i * pitch + length] for i, patch in enumerate(sequence)])
                aligned[:, 32:128] = False
                if aligned.any():
                    rows, columns = np.nonzero(aligned)
                    # Select an observed run even when the matching pixels have a hole through their median.
                    idx = np.argmin((rows - np.median(rows)) ** 2 + (columns - np.median(columns)) ** 2)
                    centers = np.column_stack((np.full(6, columns[idx]), rows[idx] + pitch * np.arange(6)))
                    centers = (centers + .5) / 160
                    return axis, centers if axis == 0 else centers[:, ::-1]
    return None


def clips_reference_print(candidate: np.ndarray, paper: np.ndarray) -> bool:
    shared = cv2.intersectConvexConvex(candidate, paper)[0]
    return bool(shared >= .97 * cv2.contourArea(candidate) and .50 <= shared / cv2.contourArea(paper) < .95)


def _separate_stock(image: np.ndarray, paper: np.ndarray, inner: np.ndarray) -> bool:
    # A coarse detector edge can sit just outside the paper it outlines.
    inset = inner + .01 * (inner.mean(axis=0) - inner)
    return any(motif_has_second_stock_band(image, paper, edge) for edge in (inner, inset))


def _same_card_and_guide(image: np.ndarray, paper: np.ndarray, base_polygons: tuple[np.ndarray, ...],
                         axis: int, patches: np.ndarray) -> bool:
    """Account for competing detector proposals before recovering a missed studio card."""
    paper_area = cv2.contourArea(paper)
    extent = np.float32(image.shape[1::-1]) - 1
    measured = False
    for polygon in base_polygons:
        polygon = np.asarray(polygon, dtype=np.float32)
        try:
            quad, _ = quad_from_polygon(polygon)
        except ValueError:
            return False
        shared = cv2.intersectConvexConvex(quad, paper)[0]
        if shared >= .95 * (paper_area + cv2.contourArea(quad) - shared):
            if cv2.contourArea(polygon) < .95 * paper_area:
                return False
            measured = True
        elif clips_reference_print(quad, paper):
            if _separate_stock(image, paper, quad):
                return False
        elif (shared > 0 or np.max(abs(quad[:, axis] / extent[axis] - patches[0, axis])) > .15
              or not any(cv2.pointPolygonTest(polygon, tuple(center), False) >= 0 for center in patches * extent)):
            return False
    return measured


def reference_print_outline(image: np.ndarray, archival_quad: np.ndarray, primary: np.ndarray | None,
                            *, base_polygons: tuple[np.ndarray, ...] = ()) -> np.ndarray | None:
    """Corroborate an archival detector outline with a closed paper edge separate from the guide."""
    if primary is not None:
        overlap = cv2.intersectConvexConvex(primary, archival_quad)[0] / max(1., cv2.contourArea(archival_quad))
        if not .45 <= overlap < .97:
            return None
    guide = _guide_patches(image)
    if guide is None:
        return None
    axis, patches = guide
    position = patches[0, axis]
    height, width = image.shape[:2]
    scale = min(1., 600 / max(height, width))
    if min(height, width) * scale < 40:
        return None
    sample = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    dimension = (w, h)[axis]
    outlines = []
    # Pale paper on a dark backing should enclose the same rectangle at three brightness thresholds.
    for level in (89, 112, 138):
        contours, _ = cv2.findContours(np.uint8(gray > level), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not .16 * h * w < area < .85 * h * w:
                continue
            hull = cv2.convexHull(contour)
            points = cv2.approxPolyDP(hull, .012 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if (len(points) != 4 or not cv2.isContourConvex(points) or area < .965 * cv2.contourArea(points)
                    or np.any(points < 2) or np.any(points >= (w - 2, h - 2))):
                continue
            gap = (position - points[:, axis] / dimension) * (1 if position > .5 else -1)
            if gap.min() > .06:
                candidates.append(order_quad_cyclic(points.astype(np.float32)))
        if len(candidates) != 1:
            return None
        outlines.append(candidates[0])
    if any(np.linalg.norm(q - outlines[0], axis=1).max() > max(3, .01 * min(h, w)) for q in outlines[1:]):
        return None
    quad = np.float32(np.median(outlines, axis=0) * ((width - 1) / (w - 1), (height - 1) / (h - 1)))
    intersection = cv2.intersectConvexConvex(quad, archival_quad)[0]
    union = cv2.contourArea(quad) + cv2.contourArea(archival_quad) - intersection
    if intersection < .95 * union:
        return None
    if base_polygons and not _same_card_and_guide(image, quad, base_polygons, axis, patches):
        return None
    if primary is not None:
        if not clips_reference_print(primary, quad):
            return None
        if _separate_stock(image, quad, primary):
            return None
    return quad
