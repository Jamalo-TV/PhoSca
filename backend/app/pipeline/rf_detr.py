"""Decode the registered single-class RF-DETR Seg Small album model."""

import cv2
import numpy as np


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
