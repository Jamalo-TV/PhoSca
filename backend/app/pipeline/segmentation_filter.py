from collections.abc import Sequence
from itertools import combinations

import cv2
import numpy as np

from app.pipeline.geometry import normalized_vertices_to_pixels, quad_from_polygon
from app.pipeline.print_edges import _edge_band


SOURCE_CONTOUR_REVISION = 4
DETECTION_MAX_DIM = 1600
CONTRAST_COMPONENT_SOURCE = "contrast_component"
PRINT_LAYOUT_DISAGREEMENT = "PRINT_LAYOUT_DISAGREEMENT"
MATCHING_FORM_PRINT = "MATCHING_FORM_PRINT"


_FRAME_SIZE = 96
_FRAME_QUAD = np.float32([[15, 15], [80, 15], [80, 80], [15, 80]])
_FRAME_CORNERS = np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])
_FRAME_Y, _FRAME_X = np.mgrid[:_FRAME_SIZE, :_FRAME_SIZE]
_FRAME_PLANE = np.stack(
    (np.ones_like(_FRAME_X), (_FRAME_X - 47.5) / _FRAME_SIZE, (_FRAME_Y - 47.5) / _FRAME_SIZE), axis=2,
).astype(np.float32)
_FRAME_EXTERIOR = (
    ((_FRAME_X >= 25) & (_FRAME_X <= 70) & ((_FRAME_Y <= 7) | (_FRAME_Y >= 88)))
    | ((_FRAME_Y >= 25) & (_FRAME_Y <= 70) & ((_FRAME_X <= 7) | (_FRAME_X >= 88)))
)
_FRAME_EXTERIOR_FIT = np.linalg.pinv(_FRAME_PLANE[_FRAME_EXTERIOR]).astype(np.float32)


def _empty_drawn_frame(image: np.ndarray, polygon: np.ndarray) -> bool:
    height, width = image.shape[:2]
    try:
        quad, _ = quad_from_polygon(normalized_vertices_to_pixels(polygon, width, height))
        if np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).min() < 30:
            return False
        mapping = cv2.getPerspectiveTransform(_FRAME_QUAD, quad)
        if np.any(_FRAME_CORNERS @ mapping[2, :2] + mapping[2, 2] <= 1e-6):
            return False
        outside = cv2.perspectiveTransform(_FRAME_CORNERS[None], mapping)[0]
    except (ValueError, cv2.error):
        return False
    if not np.isfinite(outside).all() or np.any((outside < 0) | (outside > [width - 1, height - 1])):
        return False
    patch = cv2.warpPerspective(image, mapping, (_FRAME_SIZE, _FRAME_SIZE), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Fit the surrounding paper so a small lighting gradient is not mistaken for a stock change.
    difference = lab - _FRAME_PLANE @ (_FRAME_EXTERIOR_FIT @ lab[_FRAME_EXTERIOR])
    error = np.linalg.norm(difference, axis=2)
    interior = np.s_[23:73, 23:73]
    if (np.quantile(error[_FRAME_EXTERIOR], .95) > 3 or np.mean(error[interior] > 5) > .012
            or np.any(error[interior] > 11) or np.linalg.norm(np.median(difference[interior], axis=(0, 1))) > 1.2):
        return False
    # A printed stroke has the same backing on both sides and traces all four edges.
    strokes = np.array([np.rot90(error, turn)[8:23, 25:71] >= 13 for turn in range(4)])
    thickness = strokes.sum(axis=1)
    runs = strokes[:, 0] + np.sum(strokes[:, 1:] & ~strokes[:, :-1], axis=1)
    return bool(np.all(np.mean((runs == 1) & (thickness <= 8), axis=1) >= .83))


def _paper_reference(lab: np.ndarray) -> np.ndarray | None:
    shortest = min(lab.shape[:2])
    near, far = max(1, round(shortest * 0.035)), max(2, round(shortest * 0.12))
    band = np.concatenate(
        (
            lab[near:far, near:-near].reshape(-1, 3),
            lab[-far:-near, near:-near].reshape(-1, 3),
            lab[far:-far, near:far].reshape(-1, 3),
            lab[far:-far, -far:-near].reshape(-1, 3),
        )
    )
    bright = band[band[:, 0] >= np.percentile(band[:, 0], 60)]
    paper = np.median(bright, axis=0)
    # Neutral scan borders and bright monochrome prints are ambiguous.
    if paper[0] < 185 or paper[2] < 136:
        return None
    # Pale prints on dark album stock can dominate the bright tail without
    # matching enough of the actual page border to establish a paper color.
    nearby = ((band - paper) ** 2).sum(axis=1) <= 12**2
    return paper if nearby.mean() >= 0.50 else None


def _separate_form_text(components: np.ndarray, top: float, bottom: float, width: int) -> bool:
    letters = [(x, y + h, w, h) for x, y, w, h, area in components
               if (y > bottom + 3 or y + h < top - 3) and 3 <= h <= 17
               and 1 <= w <= 3.5 * h and 4 <= area <= .92 * w * h]
    if not 4 <= len(letters) <= 500:
        return False
    for _, baseline, _, height in letters:
        row = [box for box in letters if abs(box[1] - baseline) <= 2 and .6 * height <= box[3] <= 1.65 * height]
        if len(row) >= 4 and max(box[0] + box[2] for box in row) - min(box[0] for box in row) >= .18 * width:
            return True
    return False


def _blank_form_fields(ink: np.ndarray) -> bool:
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 67), np.uint8))
    strokes = [box for box in cv2.connectedComponentsWithStats(lines)[2][1:]
               if box[2] >= .49 * ink.shape[1] and box[3] <= 4 and box[4] >= .65 * box[2] * box[3]]
    if len(strokes) < 3:
        return False
    components = cv2.connectedComponentsWithStats(ink)[2][1:]
    for x, _, w, _, _ in strokes:
        centers = sorted(y + h / 2 for left, y, width, h, _ in strokes
                         if abs(left - x) <= 10 and abs(left + width - x - w) <= 12)
        for top, middle, bottom in zip(centers, centers[1:], centers[2:]):
            gaps = (middle - top, bottom - middle)
            if min(gaps) < 9 or max(gaps) > 1.16 * min(gaps):
                continue
            areas = [ink[int(a) + 4:int(b) - 3, x + 4:x + w - 4] for a, b in ((top, middle), (middle, bottom))]
            if (all(area.size and area.mean() < .018 for area in areas)
                    and _separate_form_text(components, top, bottom, ink.shape[1])):
                return True
    return False


def is_blank_ruled_form(image: np.ndarray, polygon: np.ndarray) -> bool:
    """Recognize blank printed fields and a separate text line on the same piece of paper."""
    try:
        quad, fit = quad_from_polygon(normalized_vertices_to_pixels(polygon, *image.shape[1::-1]))
    except ValueError:
        return False
    if fit == "minimum_area_rect" or np.min(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)) < 64:
        return False
    target = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
    patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (256, 256))[7:-7, 7:-7]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    paper = np.median(gray)
    if paper < 110 or np.mean(np.abs(gray.astype(np.int16) - paper) <= 13) < .77:
        return False
    # Preserve material with a separate image, even if most of its margin is blank or ruled.
    stock = np.median(patch.reshape(-1, 3), axis=0)
    printed = np.uint8(np.max(np.abs(patch.astype(np.int16) - stock), axis=2) > 24)
    if cv2.boxFilter(printed, cv2.CV_32F, (28, 28)).max() > .67:
        return False
    ink = np.uint8(gray < paper - 25)
    return _blank_form_fields(ink) or _blank_form_fields(np.ascontiguousarray(ink.T))


def printed_stock_features(image: np.ndarray, polygon: np.ndarray) -> tuple | None:
    """Read the printing inside the proposed paper without including its mounting edge."""
    try:
        quad, _ = quad_from_polygon(normalized_vertices_to_pixels(polygon, *image.shape[1::-1]))
    except ValueError:
        return None
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    size = (sides[:2] + sides[2:]) / 2
    if min(size) < 64:
        return None
    width, height = map(int, np.rint(size * min(1.75, 460 / max(size))))
    if min(width, height) < 16:
        return None
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (width, height))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    interior = np.zeros_like(gray)
    interior[5:-5, 5:-5] = 255
    points, descriptors = cv2.SIFT_create(nfeatures=360).detectAndCompute(gray, interior)
    if descriptors is None or len(points) < 10:
        return None
    return np.float32([p.pt for p in points]), descriptors, np.float32([width, height])


def matches_printed_stock(template: tuple, candidate: tuple) -> bool:
    pairs = cv2.BFMatcher().knnMatch(template[1], candidate[1], k=2)
    matches = [first for first, second in pairs if first.distance < .72 * second.distance]
    if len(matches) < 10:
        return False
    source = np.float32([template[0][m.queryIdx] for m in matches])
    target = np.float32([candidate[0][m.trainIdx] for m in matches])
    transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=2.25)
    if transform is None or not .55 <= np.linalg.norm(transform[:, 0]) <= 1.8:
        return False
    # Repeated corners of a single glyph or points on one ruled line do not establish a shared design.
    keep = inliers.ravel().astype(bool)
    for points, size in ((source[keep], template[2]), (target[keep], candidate[2])):
        if (len(np.unique(np.round(points), axis=0)) < 8 or max(np.ptp(points, axis=0) / size) < .22
                or cv2.contourArea(cv2.convexHull(points)) < .003 * size.prod()):
            return False
    return True


def _continuous_capture_surface(source: np.ndarray, start: float, end: float, depth: float) -> bool:
    """Is the proposed top strip part of a longer material edge crossing its free end?"""
    height, width = source.shape[:2]
    # Turn right-anchored strips into left-anchored ones. The far side must give
    # us enough independent evidence about the continuation of the surface.
    if end >= 0.985:
        source = source[:, ::-1]
        start, end = 1 - end, 1 - start
    if start > 0.015 or not 0.25 <= end <= 0.80:
        return False
    # A one-sensor-pixel paper seam can disappear completely in the preview.
    # Aggregate along the putative short side before looking for narrow lines.
    native_d = round(depth * height)
    native_e = round(end * width)
    band_width = max(3, round(native_d * 0.25))
    end_pixels = source[native_d // 6:round(0.80 * native_d), native_e - band_width:native_e + band_width]
    if min(end_pixels.shape[:2]) < 5:
        return False
    end_median = np.median(end_pixels, axis=0)
    if np.max(np.linalg.norm(end_median[2:] - end_median[:-2], axis=1)) >= 7:
        return False
    scale = min(1.0, 800 / max(width, height))
    d = round(depth * height * scale)
    if d < 6 or 1.6 * depth >= 1:
        return False
    band = source[:round(1.6 * depth * height)]
    dimensions = round(width * scale), round(len(band) * scale)
    if min(dimensions) < 5:
        return False
    preview = cv2.resize(band, dimensions, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(preview, cv2.COLOR_BGR2LAB).astype(np.float32)
    e = round(end * lab.shape[1])
    radius = max(2, round(0.2 * d))
    if min(e, lab.shape[1] - e) < radius:
        return False
    # Compare two cores on either side of the unsupported short edge. A real
    # panorama often has the same background along its long side, but ends here.
    core = lab[max(1, d // 6):d // 2]
    substrate = np.median(core[:, e:], axis=(0, 1))
    distance = np.linalg.norm(core - substrate, axis=2)
    if any(np.mean(region <= 15) < 0.90 for region in (distance[:, :e], distance[:, e:])):
        return False
    across_end = np.median(core[:, e - radius:e], axis=(0, 1)) - np.median(core[:, e:e + radius], axis=(0, 1))
    end_profile = np.median(distance[:, e - radius:e + radius], axis=0)
    if np.linalg.norm(across_end) > 5 or np.max(end_profile) > 15:
        return False
    # A grout line or scanner rail can enter from the capture edge. Preserve
    # isolated image detail and short physical edges that terminate inside it.
    inside = lab[:round(0.80 * d), :e + radius]
    distinct = (np.linalg.norm(inside - substrate, axis=2) > 17).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(distinct)
    if any(y > 0 and area >= max(4, 0.12 * d) for _, y, _, _, area in stats[1:]):
        return False
    # A sustained material step must trace the long side of the proposal and
    # continue at a comparable depth into the unclaimed span.
    beyond = np.median(lab[round(1.18 * d):], axis=0)
    step = np.linalg.norm(beyond - np.median(core, axis=0), axis=1)
    offset = max(1, round(0.08 * d))
    smooth = cv2.blur(lab, (3, offset))
    first, last = max(offset, round(0.45 * d)), min(len(lab) - offset, round(1.4 * d))
    if first >= last:
        return False
    edges = np.linalg.norm(smooth[first + offset:last + offset] - smooth[first - offset:last - offset], axis=2)
    depth_px = first + np.argmax(edges, axis=0)
    traced = (step >= 12) & (np.max(edges, axis=0) >= 8)
    supported = traced[:e] & (np.abs(depth_px[:e] - d) <= 0.30 * d)
    return bool(np.mean(supported) >= 0.75 and np.mean(traced[e:]) >= 0.75
                and abs(np.median(depth_px[e - radius:e]) - np.median(depth_px[e:e + radius])) <= 0.20 * d)


def _local_paper_evidence(preview: np.ndarray, quad: np.ndarray, interior: np.ndarray) -> tuple[bool, bool]:
    """Return whether this is a photo-like peer or continuous local backing."""
    dark, light = np.percentile(interior[:, 0], (10, 90))
    if light - dark > 32:
        return True, False
    strong_steps = 0
    continuous = []
    dark_backing = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        band = _edge_band(preview, start, end, [-14, -9, -4, 4, 7])
        if band is None:
            continue
        apron = band[:, :3]
        step = np.median(np.linalg.norm(np.median(apron, axis=1) - np.median(band[:, 3:], axis=1), axis=1))
        strong_steps += step > 32
        backing = np.median(apron, axis=(0, 1))
        if step < 4.5 and np.percentile(np.linalg.norm(apron - backing, axis=2), 85) <= 8:
            if backing[0] >= 175 and np.linalg.norm(backing[1:] - 128) <= 24:
                continuous.append(backing)
            elif backing[0] <= 100:
                dark_backing.append(backing)
    if strong_steps >= 2 or light - dark > 30:
        return strong_steps >= 2, False
    for first, second in combinations(continuous, 2):
        if np.linalg.norm(first - second) <= 8:
            backing = (first + second) * .5
            if np.mean(np.linalg.norm(interior - backing, axis=1) <= 12) >= .82:
                return False, True
    if len(dark_backing) >= 3 and not strong_steps:
        paper = np.median(dark_backing, axis=0)
        distance = np.linalg.norm(interior - paper, axis=1)
        if (np.max(np.linalg.norm(dark_backing - paper, axis=1)) <= 8
                and np.linalg.norm(np.median(interior, axis=0) - paper) <= 2.5
                and np.percentile(distance, 99) <= 10 and distance.max() <= 20):
            return False, True
    return False, False


def paper_and_edge_rejection_reasons(
    image: np.ndarray,
    polygons: Sequence[Sequence[dict[str, float]]],
    *,
    source_image: np.ndarray | None = None,
) -> dict[int, str]:
    """Identify paper boxes, edge strips and source-confirmed empty ink frames."""
    height, width = image.shape[:2]
    if not polygons or min(height, width) < 16:
        return {}
    scale = min(1.0, 800 / max(height, width))
    dimensions = (round(width * scale), round(height * scale))
    if min(dimensions) < 16:
        return {}
    preview = cv2.resize(image, dimensions, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(preview, cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    paper = _paper_reference(lab)
    kernel = np.ones((5, 5), np.uint8)
    source_preview, source_lab = preview, lab
    if len(polygons) >= 2 and source_image is not None and source_image is not image:
        source_preview = cv2.resize(source_image, dimensions, interpolation=cv2.INTER_AREA)
        source_lab = cv2.cvtColor(source_preview, cv2.COLOR_BGR2LAB).astype(np.float32)
    photo_peers = []
    local_labels = {}

    rejected = {}
    for index, polygon in enumerate(polygons):
        points = np.asarray([(point["x"], point["y"]) for point in polygon], dtype=np.float32)
        if len(points) < 3 or not np.isfinite(points).all():
            continue
        points = np.clip(points, 0.0, 1.0)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        span_x, span_y = x2 - x1, y2 - y1
        horizontal_strip = (
            (y1 <= 0.005 or y2 >= 0.995)
            and span_y <= 0.017
            and span_x >= 0.18
            and span_x * width >= 12 * span_y * height
        )
        vertical_strip = (
            (x1 <= 0.005 or x2 >= 0.995)
            and span_x <= 0.017
            and span_y >= 0.18
            and span_y * height >= 12 * span_x * width
        )
        if horizontal_strip or vertical_strip:
            rejected[index] = "thin_image_edge_fragment"
            continue
        # Reject frame-wide capture background strips (e.g. dark ceiling/table/bar above
        # or below an album cover) when normal interior photo proposals exist on the page.
        frame_bg_horizontal = (
            (y1 <= 0.015 or y2 >= 0.985)
            and x1 <= 0.025
            and x2 >= 0.975
            and span_y <= 0.25
            and span_x * width >= 3.2 * span_y * height
        )
        frame_bg_vertical = (
            (x1 <= 0.015 or x2 >= 0.985)
            and y1 <= 0.025
            and y2 >= 0.975
            and span_x <= 0.25
            and span_y * height >= 3.2 * span_x * width
        )
        partial = False
        if source_image is not None and len(polygons) >= 2:
            if (not frame_bg_horizontal and (y1 <= 0.008 or y2 >= 0.992) and span_y < 0.13
                    and span_x * width >= 7 * span_y * height):
                top = y1 <= 0.008
                frame_bg_horizontal = _continuous_capture_surface(
                    source_image if top else source_image[::-1], x1, x2, y2 if top else 1 - y1,
                )
                partial = frame_bg_horizontal
            if (not frame_bg_vertical and (x1 <= 0.008 or x2 >= 0.992) and span_x < 0.13
                    and span_y * height >= 7 * span_x * width):
                left = x1 <= 0.008
                transposed = source_image.swapaxes(0, 1)
                frame_bg_vertical = _continuous_capture_surface(
                    transposed if left else transposed[::-1], y1, y2, x2 if left else 1 - x1,
                )
                partial = partial or frame_bg_vertical
        if (frame_bg_horizontal or frame_bg_vertical) and len(polygons) >= 2:
            has_interior_peer = False
            for peer_idx, peer_poly in enumerate(polygons):
                if peer_idx == index:
                    continue
                p_pts = np.asarray([(pt["x"], pt["y"]) for pt in peer_poly], dtype=np.float32)
                if len(p_pts) < 3 or not np.isfinite(p_pts).all():
                    continue
                p_pts = np.clip(p_pts, 0.0, 1.0)
                px1, py1 = p_pts.min(axis=0)
                px2, py2 = p_pts.max(axis=0)
                pw, ph = (px2 - px1) * width, (py2 - py1) * height
                if pw <= 0 or ph <= 0 or (px2 - px1) * (py2 - py1) < 0.02:
                    continue
                p_aspect = max(pw / ph, ph / pw)
                if p_aspect > 2.8:
                    continue
                if partial:
                    # A nearby portrait at the same corner anchors the page
                    # side of the seam; a remote peer cannot establish it.
                    if frame_bg_horizontal:
                        shares_frame = (x1 <= 0.015 and px1 <= 0.025) or (x2 >= 0.985 and px2 >= 0.975)
                        gap = py1 - y2 if y1 <= 0.008 else y1 - py2
                        touches = abs(gap) <= 0.25 * span_y
                    else:
                        shares_frame = (y1 <= 0.015 and py1 <= 0.025) or (y2 >= 0.985 and py2 >= 0.975)
                        gap = px1 - x2 if x1 <= 0.008 else x1 - px2
                        touches = abs(gap) <= 0.25 * span_x
                    if not shares_frame or not touches:
                        continue
                # Peer lies cleanly on the interior side of the border strip.
                disjoint = (
                    (frame_bg_horizontal and ((y1 <= 0.015 and py1 >= y2 - 0.02) or (y2 >= 0.985 and py2 <= y1 + 0.02)))
                    or (frame_bg_vertical and ((x1 <= 0.015 and px1 >= x2 - 0.02) or (x2 >= 0.985 and px2 <= x1 + 0.02)))
                )
                if disjoint:
                    has_interior_peer = True
                    break
            if has_interior_peer:
                rejected[index] = "capture_background_strip"
                continue
        if source_image is not None and _empty_drawn_frame(source_image, points):
            rejected[index] = "empty_drawn_frame"
            continue
        if paper is None and len(polygons) < 2:
            continue

        pixels = np.rint(points * (width - 1, height - 1)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(pixels)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pixels - (x, y)], 1)
        mask = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        interior = lab[y : y + h, x : x + w][mask != 0]
        if len(interior) < 32:
            continue
        if paper is not None and np.mean(((interior - paper) ** 2).sum(axis=1) <= 12**2) >= 0.82:
            dark, light = np.percentile(interior[:, 0], (10, 90))
            if light - dark <= 30:
                rejected[index] = "paper_colored_region"
                continue
        if len(polygons) >= 2:
            try:
                quad, _ = quad_from_polygon(normalized_vertices_to_pixels(points, width, height))
            except ValueError:
                continue
            if source_lab is not lab:
                interior = source_lab[y:y + h, x:x + w][mask != 0]
            peer, label = _local_paper_evidence(source_preview, quad, interior)
            if peer and x > 0 and y > 0 and x + w < width and y + h < height:
                photo_peers.append(quad)
            elif label:
                local_labels[index] = quad
    for index, quad in local_labels.items():
        if any(cv2.intersectConvexConvex(quad, peer)[0] == 0 for peer in photo_peers):
            rejected[index] = "paper_colored_region"
    return rejected


def paper_around_nested_print(image: np.ndarray, parent: np.ndarray, child: np.ndarray) -> bool:
    """Verify that a weak outer outline is mostly plain backing around a print."""
    height, width = image.shape[:2]
    scale = min(1.0, 800 / max(height, width))
    width, height = round(width * scale), round(height * scale)
    if min(width, height) < 16:
        return False
    preview = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    parent_mask = np.zeros((height, width), np.uint8)
    child_mask = np.zeros_like(parent_mask)
    dimensions = (width - 1, height - 1)
    cv2.fillPoly(parent_mask, [np.rint(parent * dimensions).astype(np.int32)], 1)
    cv2.fillPoly(child_mask, [np.rint(child * dimensions).astype(np.int32)], 1)
    kernel = np.ones((9, 9), np.uint8)
    parent_mask = cv2.erode(parent_mask, kernel)
    child_mask = cv2.dilate(child_mask, kernel)
    remainder = (parent_mask != 0) & (child_mask == 0)
    if np.count_nonzero(remainder) < 0.05 * width * height:
        return False
    lab = cv2.cvtColor(preview, cv2.COLOR_BGR2LAB)[remainder].astype(np.float32)
    dark, median, light = np.percentile(lab[:, 0], (10, 50, 90))
    chroma_distance = np.abs(lab[:, 1:] - np.median(lab[:, 1:], axis=0))
    return bool(median >= 155 and light - dark <= 35 and np.percentile(chroma_distance, 90) <= 12)


def only_backing_outside_print(image: np.ndarray, proposal: np.ndarray, *prints: np.ndarray) -> bool:
    """Test for material of the proposal's own after masking independently verified prints."""
    height, width = image.shape[:2]
    extent = np.float32([width - 1, height - 1])
    own = proposal * extent
    short = np.ptp(own, axis=0).min()
    if short < 24:
        return False
    pad = max(6, round(short * .08))
    lo = np.maximum(0, np.floor(own.min(axis=0)).astype(int) - pad)
    hi = np.minimum([width, height], np.ceil(own.max(axis=0)).astype(int) + pad + 1)
    region = image[lo[1]:hi[1], lo[0]:hi[0]]
    if min(region.shape[:2]) < 2:
        return False
    scale = min(1., 256 / max(region.shape[:2]))
    if scale < 1.:
        region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def raster(points: np.ndarray) -> np.ndarray:
        projected = np.rint((points - lo + .5) * scale - .5).astype(np.int32)
        return cv2.fillPoly(np.zeros(region.shape[:2], np.uint8), [projected], 1)

    mask = raster(own)
    peer = np.zeros_like(mask)
    for polygon in prints:
        peer |= raster(polygon * extent)
    if np.count_nonzero(mask & peer) < .12 * mask.sum():
        return False
    radius = max(2, round(pad * scale * .55))
    collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    exposed = cv2.dilate(peer, collar) == 0
    inner = cv2.erode(mask, collar, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    outer = cv2.dilate(mask, collar)
    core = exposed & (inner != 0)
    surround = exposed & (outer > mask)
    edge = exposed & (outer > inner)
    min_core = max(48, .12 * mask.sum()) if len(prints) == 1 else 48
    if core.sum() < min_core or surround.sum() < 48 or (edge & (mask > inner)).sum() < 32:
        return False
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = np.median(lab[surround], axis=0)
    delta = np.linalg.norm(lab - paper, axis=2)
    spread = np.percentile(delta[surround], 85)
    if spread > 10 or np.linalg.norm(np.median(lab[core], axis=0) - paper) > 2.5:
        return False
    # Preserve a second physical print if its exposed face or rim differs from the backing.
    tolerance = max(7., spread + 5.)
    return bool(np.mean(delta[core] > tolerance) < .015 and np.mean(delta[edge] > tolerance) < .045)


def refine_visible_paper_rim(
    image: np.ndarray, proposal: np.ndarray, neighbors: Sequence[np.ndarray],
) -> np.ndarray | None:
    """Extend the instance only into observed pale print material near its mask."""
    x, y, width, height = cv2.boundingRect(proposal)
    source_radius = max(4, min(96, round(0.10 * min(width, height))))
    pad = round(2.5 * source_radius) + 2
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(image.shape[1], x + width + pad), min(image.shape[0], y + height + pad)
    bounds = np.float32([right - left - 1, bottom - top - 1])
    if min(bounds) < 12:
        return None
    roi = image[top:bottom, left:right]
    scale = min(1.0, 900 / max(roi.shape[:2]))
    if scale < 1.0:
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    origin = np.float32([left, top])
    gain = np.float32([roi.shape[1] - 1, roi.shape[0] - 1]) / bounds
    radius = max(3, round(float(source_radius * min(gain))))

    def raster(points: np.ndarray) -> np.ndarray:
        vertices = np.rint((points - origin) * gain).astype(np.int32)
        return cv2.fillPoly(np.zeros(roi.shape[:2], np.uint8), [vertices], 1)

    def distance(mask: np.ndarray) -> np.ndarray:
        return cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    core = raster(proposal)
    own_distance = distance(core)
    apron = (own_distance >= 1.3 * radius) & (own_distance <= 2.5 * radius)
    rival_distance = np.full(roi.shape[:2], np.inf, dtype=np.float32)
    for neighbor in neighbors:
        neighbor_low, neighbor_high = neighbor.min(axis=0), neighbor.max(axis=0)
        if np.any(neighbor_high < origin) or np.any(neighbor_low > (right - 1, bottom - 1)):
            continue
        rival = distance(raster(neighbor))
        neighbor_radius = max(3, round(0.10 * min((neighbor_high - neighbor_low) * gain)))
        apron &= rival >= 1.25 * neighbor_radius
        np.minimum(rival_distance, rival, out=rival_distance)
    if np.count_nonzero(apron) < 80:
        return None

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    exterior = lab[apron]
    backing = np.median(exterior, axis=0)
    residual = np.percentile(np.linalg.norm(exterior - backing, axis=1), 90)
    if residual > 9:
        return None
    contrast = np.linalg.norm(lab - backing, axis=2)
    foreground = contrast > max(12, residual + 7)
    kernel = np.ones((3, 3), np.uint8)
    substrate_edge = cv2.dilate((~foreground).astype(np.uint8), kernel) > 0
    pale = (lab[:, :, 0] >= max(165, backing[0] + 8)) & (np.linalg.norm(lab[:, :, 1:] - 128, axis=2) <= 24)
    plausible = foreground & pale & (own_distance <= radius) & (rival_distance >= own_distance + max(3, 0.25 * radius))
    rim_samples = lab[plausible & substrate_edge]
    if len(rim_samples) < radius:
        return None
    rim = np.median(rim_samples, axis=0)
    plausible &= np.linalg.norm(lab - rim, axis=2) <= 14
    count, components = cv2.connectedComponents((plausible & (core == 0)).astype(np.uint8))
    touches_core = np.bincount(components[cv2.dilate(core, kernel) != 0], minlength=count) > 0
    touches_backing = np.bincount(components[substrate_edge], minlength=count) >= 0.10 * radius
    keep = touches_core & touches_backing
    keep[0] = False
    addition = keep[components]
    added = np.count_nonzero(addition)
    core_area = np.count_nonzero(core)
    if added < max(1, 0.01 * core_area) or added > 0.32 * core_area:
        return None
    contours, _ = cv2.findContours(core | addition.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    points = cv2.approxPolyDP(contour, 0.45, True).reshape(-1, 2)
    return points.astype(np.float32) / gain + origin if len(points) >= 4 else None
