"""Regression tests for the SOTA cropping accuracy and performance upgrades."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.edge_ownership import PageMeasurementCache, cache_peer_optical_edges, estimate_page_substrate
from app.pipeline.enhancement import _blend_cutout_lightness, _filter_cutout_lab, normalize_bgr_uint8, prepare_for_cutout
from app.pipeline.geometry import normalized_vertices_to_pixels
from app.pipeline.perspective import correct_photo_crop
from app.pipeline.print_edges import refine_print_boundary
from app.pipeline.segmentation_filter import paper_and_edge_rejection_reasons


def _norm_vertices(points: np.ndarray, image: np.ndarray) -> list[dict[str, float]]:
    height, width = image.shape[:2]
    return [{"x": float(x / (width - 1)), "y": float(y / (height - 1))} for x, y in points]


def _make_rounded_card_page(
    *,
    holder_in_margin: bool = False,
    pale_outer_motif_band: bool = False,
) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(421)
    width, height = 340, 250
    margin = 16
    x, y = 90, 80
    size = (width + 2 * x, height + 2 * y)
    page = np.full((*size[::-1], 3), (48, 52, 50), np.uint8)
    stock = np.zeros(size[::-1], np.uint8)
    radius = 22
    right, bottom = x + width - 1, y + height - 1
    cv2.rectangle(stock, (x + radius, y), (right - radius, bottom), 1, -1)
    cv2.rectangle(stock, (x, y + radius), (right, bottom - radius), 1, -1)
    for cx in (x + radius, right - radius):
        for cy in (y + radius, bottom - radius):
            cv2.circle(stock, (cx, cy), radius, 1, -1)
    page[stock > 0] = (223, 231, 234)

    x0, y0, x1, y1 = x + margin, y + margin, right - margin, bottom - margin
    inner = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    photo_size = (x1 - x0 + 1, y1 - y0 + 1)
    v, u = np.indices(photo_size[::-1], np.float32) / np.float32([photo_size[1], photo_size[0]])[:, None, None]
    noise = cv2.resize(rng.normal(0, 8, (15, 19)).astype(np.float32), photo_size)
    level = np.where(v < 0.52 + 0.12 * np.cos(8 * u), 166 - 43 * v, 60 + 30 * u + 25 * v) + noise
    photo = np.uint8(np.clip(np.stack((level * 0.84, level * 1.01, level * 1.12), axis=2), 0, 255))
    if pale_outer_motif_band:
        pale = np.uint8(0.08 * photo + 0.92 * np.array([223, 231, 234]))
        pale[8:-8, 8:-8] = photo[8:-8, 8:-8]
        photo = pale
    page[y0 : y1 + 1, x0 : x1 + 1] = photo

    if holder_in_margin:
        arm = 2 * (margin - 5)
        occluder = np.zeros_like(stock)
        cv2.fillConvexPoly(occluder, np.int32([[x, y], [x + arm, y], [x, y + arm]]), 1)
        page[occluder > 0] = (32, 42, 47)
        stock &= 1 - occluder

    outer = np.float32([[x, y], [right, y], [right, bottom], [x, bottom]])
    proposal = outer + np.float32([[1.4, -1.6], [-1.8, 1.2], [1.5, 1.7], [-1.3, -1.5]])
    verts = _norm_vertices(proposal, page)
    mask = {"polygon": verts, "visible_polygon": verts, "source": "yolo_seg_mask"}
    return page, mask, inner, stock


def test_strip_tiled_prepare_for_cutout_is_bit_identical_to_full_frame() -> None:
    rng = np.random.default_rng(9104)
    # 1200 x 900 = 1,080,000 pixels (> 750,000 threshold for strip-tiled path)
    coarse = cv2.resize(rng.integers(20, 235, (60, 80, 3), dtype=np.uint8), (1200, 900), interpolation=cv2.INTER_CUBIC)
    grain = rng.integers(-6, 7, (900, 1200, 3), dtype=np.int16)
    image = np.clip(coarse.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    tiled, meta = prepare_for_cutout(image)
    normalized, _ = normalize_bgr_uint8(image)
    lab = cv2.cvtColor(normalized, cv2.COLOR_BGR2LAB)
    lightness = cv2.extractChannel(lab, 0)
    _blend_cutout_lightness(lightness)
    full_frame = _filter_cutout_lab(lab, lightness)

    assert meta["method"] == "conservative_cutout_prep"
    assert np.array_equal(tiled, full_frame)


def test_page_measurement_cache_invalidates_on_single_pixel_in_place_edit() -> None:
    cache = PageMeasurementCache()
    page = np.full((80, 100, 3), 180, dtype=np.uint8)
    calls = 0

    def compute() -> dict:
        nonlocal calls
        calls += 1
        return {"pixel": int(page[12, 15, 0]), "nested": [1, 2, 3]}

    first = cache.measure(page, ("probe",), compute)
    first["nested"].append(99)
    second = cache.measure(page, ("probe",), compute)
    assert calls == 1
    assert second == {"pixel": 180, "nested": [1, 2, 3]}

    # Mutate a single pixel in place at the exact same memory address.
    page[12, 15, 0] = 42
    third = cache.measure(page, ("probe",), compute)
    assert calls == 2
    assert third["pixel"] == 42


def test_rounded_stock_recovers_pale_outer_motif_band_and_clipped_margin_holder() -> None:
    for holder, pale_band in ((False, True), (True, False)):
        page, mask, expected_inner, expected_stock = _make_rounded_card_page(
            holder_in_margin=holder, pale_outer_motif_band=pale_band,
        )
        substrate = estimate_page_substrate(page, [normalized_vertices_to_pixels(
            [[p["x"], p["y"]] for p in mask["polygon"]], page.shape[1], page.shape[0],
        )])
        with cache_peer_optical_edges(page, substrate):
            crop = correct_photo_crop(
                page, {}, mask, dual_mode=True, auto_orient=False, protect_regions=False, page_substrate=substrate,
            )
        modes = crop.metadata["crop_modes"]
        assert modes["full_print"]["status"] == "review_needed"
        assert modes["image_only"]["status"] == "ready"
        assert crop.image_only is not None

        motif_quad = normalized_vertices_to_pixels(
            [[p["x"], p["y"]] for p in modes["image_only"]["warp_quad"]],
            page.shape[1], page.shape[0],
        )
        assert np.max(np.linalg.norm(motif_quad - expected_inner, axis=1)) <= 1.25

        refined_vis = crop.metadata.get("refined_visible_polygon")
        assert refined_vis is not None and len(refined_vis) > 8
        pts = normalized_vertices_to_pixels([[p["x"], p["y"]] for p in refined_vis], page.shape[1], page.shape[0])
        rendered_stock = cv2.fillPoly(np.zeros_like(expected_stock), [np.rint(pts * 16).astype(np.int32)], 1, shift=4)
        intersection = np.count_nonzero(rendered_stock & expected_stock)
        union = np.count_nonzero(rendered_stock | expected_stock)
        assert intersection / max(union, 1) >= 0.99


def test_local_neutral_paper_rejection_filters_blank_label_beside_real_photo() -> None:
    # Non-uniform dark album surround where global frame paper reference is None,
    # with one real high-contrast photo and one blank pale caption slip on a pale patch.
    page = np.full((420, 560, 3), 42, dtype=np.uint8)
    page[40:380, 40:520] = (224, 228, 230)
    # Real photo with rich tonal range
    rng = np.random.default_rng(77)
    photo = np.clip(rng.integers(25, 220, (180, 220, 3)), 0, 255).astype(np.uint8)
    page[80:260, 70:290] = photo
    # Blank label region continuous with the local pale backing
    photo_poly = _norm_vertices(np.float32([[70, 80], [289, 80], [289, 259], [70, 259]]), page)
    blank_poly = _norm_vertices(np.float32([[330, 120], [470, 120], [470, 210], [330, 210]]), page)

    reasons = paper_and_edge_rejection_reasons(page, [photo_poly, blank_poly], source_image=page)
    assert 0 not in reasons
    assert reasons.get(1) == "paper_colored_region"


def test_corroborated_faint_stock_edge_keeps_the_full_paper_margin() -> None:
    from app.evaluation.crop_fixtures import _photograph

    page = np.full((492, 612, 3), (222, 228, 231), np.uint8)
    page[107:378, 120:492] = (228, 234, 237)
    page[119:366, 132:480] = _photograph(247, 348, np.random.default_rng(429), white=False)
    rotation = cv2.getRotationMatrix2D((306, 246), 1.6, 1)
    page = cv2.warpAffine(page, rotation, (612, 492), borderMode=cv2.BORDER_REPLICATE)
    truth = cv2.transform(np.float32([[[120, 107], [491, 107], [491, 377], [120, 377]]]), rotation)[0]
    recovered, _, reasons = refine_print_boundary(page, truth, substrate=estimate_page_substrate(page, [truth]))
    assert not reasons
    assert recovered is not None and np.max(np.linalg.norm(recovered - truth, axis=1)) < 1
