"""Decode the registered single-class RF-DETR Seg Small album model."""

from collections.abc import Callable

import cv2
import numpy as np

from app.pipeline.border_removal import find_physical_border


def has_scene_color(image_bgr: np.ndarray) -> bool:
    """Detect local colors beyond a monochrome print or a uniform paper tint."""
    sample = cv2.resize(image_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.int16)
    luminance_band = lab[:, :, 0] // 32
    colorful = 0
    for band in np.unique(luminance_band):
        colors = lab[:, :, 1:][luminance_band == band]
        deviation = np.abs(colors - np.median(colors, axis=0))
        colorful += np.count_nonzero(deviation.max(axis=1) >= 10)
    return colorful >= .03 * luminance_band.size


def _model_pixels(image: np.ndarray, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h * w <= 8_000_000:
        return cv2.resize(image.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    # A 40 MP scan would need another 480 MB to cast the entire page before resizing.
    def axes(length):
        pos = np.clip((np.arange(size) + .5) * (length / size) - .5, 0, length - 1)
        lo = pos.astype(np.intp)
        return lo, np.minimum(lo + 1, length - 1), (pos - lo).astype(np.float32)

    x0, x1, x_weight = axes(w)
    y0, y1, y_weight = axes(h)
    x_weight = x_weight[None, :, None]
    y_weight = y_weight[:, None, None]
    upper = image[y0[:, None], x0] * (1 - x_weight) + image[y0[:, None], x1] * x_weight
    lower = image[y1[:, None], x0] * (1 - x_weight) + image[y1[:, None], x1] * x_weight
    return upper * (1 - y_weight) + lower * y_weight


def infer_print_masks(session, image_bgr: np.ndarray, confidence_threshold: float) -> list[tuple[float, np.ndarray]]:
    """Return confidence and the largest outer mask contour in source pixel-center coordinates."""
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.size:
        raise ValueError("RF-DETR requires a nonempty 8-bit BGR image")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("RF-DETR confidence threshold must be between zero and one")

    # Training stretched both axes to 480. Resize float pixels to preserve bilinear samples.
    rgb = _model_pixels(image_bgr, 480)[:, :, ::-1]
    normalized = (rgb / 255.0 - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    logits, masks = session.run(["labels", "masks"], {"input": tensor})
    if logits.shape != (1, 100, 2) or masks.shape != (1, 100, 120, 120):
        raise ValueError("Unexpected RF-DETR album model output shape")
    if not np.isfinite(logits).all():
        raise ValueError("RF-DETR returned non-finite class logits")

    # Class 0 is the trained print class. Each query has an independent sigmoid score.
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits[0, :, 0], -80, 80)))
    height, width = image_bgr.shape[:2]
    detections = []
    for index in np.argsort(-scores, kind="stable"):
        score = float(scores[index])
        if score <= confidence_threshold:
            break
        logit_mask = masks[0, index]
        if not np.isfinite(logit_mask).all():
            raise ValueError("RF-DETR returned a non-finite print mask")
        # The reference decoder interpolates logits before binarizing the native-size mask.
        binary = (cv2.resize(logit_mask, (width, height), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) >= 8:
                polygon = cv2.approxPolyDP(contour, .005 * cv2.arcLength(contour, True), True).reshape(-1, 2)
                if len(polygon) >= 3:
                    detections.append((score, polygon))
    return detections


PrintProposal = tuple[float, np.ndarray, np.ndarray]


def _colored_surround(image: np.ndarray, parent: np.ndarray) -> bool:
    """Look for different material beside two edges of the possible leaf."""
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
    scale = 127 / (np.float32(image.shape[1::-1]) - 1)
    mask = np.zeros((128, 128), np.uint8)
    corners = parent * scale
    cv2.fillConvexPoly(mask, np.rint(corners * 16).astype(np.int32), 1, shift=4)
    inside = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    outside = cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
    luminance = lab[:, :, 0] // 32
    chroma = lab[:, :, 1:]
    colorful = np.zeros_like(mask)
    for band in np.unique(luminance):
        reference = chroma[inside & (luminance == band)]
        if len(reference) < 24:
            continue
        median = np.median(reference, axis=0)
        scatter = np.percentile(np.abs(reference - median).max(axis=1), 85)
        deviation = np.abs(chroma - median).max(axis=2)
        colorful[outside & (luminance == band) & (deviation >= max(10., scatter + 5))] = 1
    components = cv2.connectedComponentsWithStats(colorful)[2][1:]
    if not np.any(components[:, cv2.CC_STAT_AREA] >= 16):
        return False
    # A colored object elsewhere on the desk tells us nothing about what surrounds this print.
    lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    reach = max(3, round(.15 * min(lengths)))
    supported = 0
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        strip = np.zeros_like(mask)
        a, b = np.rint([.88 * start + .12 * end, .12 * start + .88 * end]).astype(int)
        cv2.line(strip, tuple(a), tuple(b), 1, 2 * reach)
        supported += np.count_nonzero(colorful & strip) >= 8
    return bool(supported >= 2)


def _overlap(first: np.ndarray, second: np.ndarray, *, containment: bool = False) -> float:
    intersection = max(0., cv2.intersectConvexConvex(first, second)[0])
    a, b = cv2.contourArea(first), cv2.contourArea(second)
    return intersection / max(1., min(a, b) if containment else a + b - intersection)


def _replace_enclosing_prints(
    proposals: list[PrintProposal], parent_index: int, children: list[PrintProposal],
) -> list[PrintProposal] | None:
    retained = []
    resolved = children.copy()
    for i, proposal in enumerate(proposals):
        if i == parent_index:
            continue
        existing = proposal[2]
        similarities = [_overlap(existing, q) for _, _, q in children]
        closest = int(np.argmax(similarities))
        if similarities[closest] >= .72:
            if similarities[closest] >= .95:
                if resolved[closest] is not children[closest]:
                    return None
                resolved[closest] = proposal
            continue
        contained = sum(cv2.contourArea(existing) > 1.65 * cv2.contourArea(q)
                        and _overlap(existing, q, containment=True) > .89 for _, _, q in children)
        if contained >= 2:
            continue
        if any(_overlap(existing, q, containment=True) > .15 for _, _, q in children):
            return None
        retained.append(proposal)
    return retained + resolved


def recover_nested_prints(
    image: np.ndarray, proposals: list[PrintProposal], detect: Callable[[np.ndarray], list[PrintProposal]],
) -> list[PrintProposal]:
    """Reinspect a possible album leaf and map each physical print back to the original scan."""
    if not 1 <= len(proposals) <= 4:
        return proposals
    height, width = image.shape[:2]
    for parent_index in sorted(range(len(proposals)), key=lambda i: -cv2.contourArea(proposals[i][2])):
        parent = proposals[parent_index][2]
        area = cv2.contourArea(parent)
        if not .12 <= area / (height * width) <= .93:
            continue
        if any(i != parent_index and _overlap(parent, item[2]) >= .72 for i, item in enumerate(proposals)):
            continue
        if not _colored_surround(image, parent):
            continue
        sides = np.linalg.norm(parent - np.roll(parent, -1, axis=0), axis=1)
        dimensions = np.array([(sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2])
        w, h = np.maximum(48, np.rint(dimensions * min(1., 1200 / max(dimensions)))).astype(int)
        pad = max(3, round(min(w, h) * .06))
        dest = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]) + pad
        to_view = cv2.getPerspectiveTransform(parent, dest)
        view = cv2.warpPerspective(image, to_view, (w + 2 * pad, h + 2 * pad), borderMode=cv2.BORDER_REPLICATE)
        to_page = np.linalg.inv(to_view)
        children = []
        for score, contour, corners in detect(view):
            if score < .90:
                continue
            quad = cv2.perspectiveTransform(corners[None], to_page)[0]
            if (not cv2.isContourConvex(quad) or np.any(quad < 0) or np.any(quad > [width - 1, height - 1])
                    or cv2.contourArea(quad) * 1.65 >= area or _overlap(parent, quad, containment=True) < .89):
                continue
            if any(_overlap(quad, other, containment=True) > .15 for _, _, other in children):
                children.clear()
                break
            visible = cv2.perspectiveTransform(np.float32(contour)[None], to_page)[0]
            children.append((score, visible, quad))
        if len(children) >= 2:
            # A photograph of an album can also contain convincing smaller photographs.
            # An inward paper rim on opposite sides belongs to the enclosing physical print.
            edges = find_physical_border(view, reference_box=(pad, pad, pad + w, pad + h)).edges
            rim = {side for side, edge in edges.items() if edge.is_physical_border and min(edge.insets) > 1}
            if {"left", "right"} <= rim or {"top", "bottom"} <= rim:
                continue
            revised = _replace_enclosing_prints(proposals, parent_index, children)
            if revised is not None:
                return revised
    return proposals
