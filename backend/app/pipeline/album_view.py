"""Cross-check a tilted album leaf against the original camera view."""
from collections.abc import Callable
from itertools import combinations

import cv2
import numpy as np

from app.pipeline.border_removal import find_physical_border
from app.pipeline.geometry import order_quad_cyclic
from app.pipeline.rf_detr import PrintProposal, _overlap


def tilted_leaf(image: np.ndarray) -> np.ndarray | None:
    """Find a closed, well-separated outer quadrilateral, never a partial frame."""
    h, w = image.shape[:2]
    if min(h, w) < 160:
        return None
    scale = min(1., 1280 / max(w, h))
    preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 20, 60)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if not .14 * gray.size <= area <= .86 * gray.size:
        return None
    hull = cv2.convexHull(contour)
    corners = cv2.approxPolyDP(hull, .018 * cv2.arcLength(hull, True), True)
    if len(corners) != 4 or area < .95 * cv2.contourArea(hull):
        return None
    quad = order_quad_cyclic(corners.reshape(4, 2))
    if np.any(quad < 4) or np.any(quad > np.array(gray.shape[::-1]) - 5):
        return None
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 96 or lengths.max() > 4 * lengths.min():
        return None
    directions = sides / lengths[:, None]
    if np.max(abs(np.sum(directions * np.roll(directions, 1, axis=0), axis=1))) > .55:
        return None
    # Require skew on multiple edges. An isolated axis-aligned print is not a leaf.
    if np.median(np.min(abs(directions), axis=1)) < .08:
        return None
    return (quad + .5) / scale - .5


def _rectify(image: np.ndarray, leaf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.linalg.norm(leaf - np.roll(leaf, -1, axis=0), axis=1)
    dims = (lengths[:2] + lengths[2:]) * .5
    w, h = np.rint(dims * min(1., 1280 / max(dims))).astype(int)
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    to_view = cv2.getPerspectiveTransform(leaf, target)
    return cv2.warpPerspective(image, to_view, (w, h)), np.linalg.inv(to_view)


def _agreed_prints(view: np.ndarray, inverse: np.ndarray, detect) -> list[PrintProposal]:
    first, second = detect(view)
    if not 2 <= len(first) == len(second) <= 24:
        return []
    agreed = []
    for score, contour, quad in first:
        matches = [peer for peer in second if _overlap(quad, peer[2]) >= .90]
        if len(matches) != 1 or min(score, matches[0][0]) < .90:
            return []
        if cv2.contourArea(quad) > .60 * view.shape[0] * view.shape[1]:
            return []
        visible = cv2.perspectiveTransform(np.float32(contour)[None], inverse)[0]
        mapped = cv2.perspectiveTransform(quad[None], inverse)[0]
        agreed.append((min(score, matches[0][0]), visible, mapped))
    if any(_overlap(a[2], b[2], containment=True) > .05 for a, b in combinations(agreed, 2)):
        return []
    return agreed


def reconcile_album_view(
    image: np.ndarray, leaf: np.ndarray, original: list[PrintProposal],
    detect: Callable[[np.ndarray], tuple[list[PrintProposal], list[PrintProposal]]],
    support: Callable[[np.ndarray], float],
) -> tuple[list[PrintProposal], bool]:
    """Return original proposals on ambiguity. A competing layout always requires review."""
    if any(_overlap(leaf, p[2], containment=True) < .90 for p in original):
        return original, False
    view, inverse = _rectify(image, leaf)
    parent = any(_overlap(leaf, p[2]) >= .75 for p in original)
    children = _agreed_prints(view, inverse, detect)
    if not children:
        return original, parent
    if parent or not original:
        # A photograph depicting other prints may have its own continuous paper rim.
        edges = find_physical_border(view).edges
        rim = {side for side, edge in edges.items() if edge.is_physical_border and min(edge.insets) > 1}
        if {"left", "right"} <= rim or {"top", "bottom"} <= rim:
            return original, True

    # A new view cannot discard an unmatched print or force two prints into one.
    selected = children.copy()
    claimed = set()
    changed = parent
    for proposal in original:
        quad = proposal[2]
        if _overlap(leaf, quad) >= .75:
            continue
        overlaps = [_overlap(quad, p[2]) for p in children]
        index = int(np.argmax(overlaps))
        if index in claimed or overlaps[index] < .50:
            return original, True
        claimed.add(index)
        if overlaps[index] >= .90 or support(quad) >= support(children[index][2]):
            selected[index] = proposal
        else:
            changed = True
    if len(claimed) < len(children):
        changed = True
    if not changed:
        return original, False
    if any(p is children[i] and support(p[2]) < .50 for i, p in enumerate(selected)):
        return original, True
    if any(_overlap(a[2], b[2], containment=True) > .05 for a, b in combinations(selected, 2)):
        return original, True
    return selected, True
