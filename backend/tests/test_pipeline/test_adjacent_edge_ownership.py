"""Production regression tests for adjacent-print edge ownership, substrate rim guards,
interior pocket seam detection, and classical carrier filtering.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.evaluation.cropping import _source_center_footprint
from app.pipeline.crop_sampling import warp_owned_crop
from app.pipeline.edge_ownership import estimate_page_substrate, sample_lab_float32
from app.pipeline.geometry import normalized_vertices_to_pixels
from app.pipeline.image_ops import load_image
from app.pipeline.perspective import correct_photo_crop
from app.pipeline.segmentation import SegmentationDetection, _page_containers


SIZE = (720, 1000)


def _rect(left: float, top: float, right: float, bottom: float) -> np.ndarray:
    return np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])


def _source_mask(quad: np.ndarray, size: tuple[int, int] = SIZE) -> np.ndarray:
    mask = np.zeros(size, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 1)
    return mask.astype(bool)


def _proposal(quad: np.ndarray, size: tuple[int, int] = SIZE, *, detector: str = "yolo_onnx") -> dict:
    points = quad / np.array([size[1] - 1, size[0] - 1], dtype=np.float32)
    return {
        "source": "yolo_seg_mask",
        "detector_source": detector,
        "polygon": [{"x": float(x), "y": float(y)} for x, y in points],
    }


def _paint_motif(image: np.ndarray, quad: np.ndarray, seed: int) -> None:
    left, top = quad[0].astype(int)
    right, bottom = quad[2].astype(int) + 1
    texture = np.random.default_rng(seed).integers(39, 154, (13, 9, 3), dtype=np.uint8)
    image[top:bottom, left:right] = cv2.resize(texture, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)


def _adjacent_fixture(
    gap: int,
    *,
    backing: tuple[int, int, int] = (185, 191, 196),
    target_paper: tuple[int, int, int] = (188, 194, 199),
    neighbor_paper: tuple[int, int, int] = (239, 241, 245),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = _rect(82, 93, 439, 626)
    motif = _rect(101, 112, 420, 607)
    neighbor = _rect(440 + gap, 82, 907, 639)
    image = np.full((*SIZE, 3), backing, np.uint8)
    image[_source_mask(target)] = target_paper
    image[_source_mask(neighbor)] = neighbor_paper
    _paint_motif(image, motif, seed=42)
    _paint_motif(image, _rect(463 + gap, 110, 878, 617), seed=47)
    seed = target.copy()
    seed[1:3, 0] = round(439 + gap * 0.74)
    return image, target, motif, neighbor, seed


def _measure_ownership(mode: dict, reference: np.ndarray, other: np.ndarray, size: tuple[int, int] = SIZE) -> dict:
    out_size = (mode["shape"]["width"], mode["shape"]["height"])
    matrix = np.asarray(mode["page_to_output"])
    observed, corners = _source_center_footprint(size, matrix, out_size[::-1])
    paper = _source_mask(reference, size)
    peer = _source_mask(other, size)
    external, supported = warp_owned_crop(np.float32(~paper), matrix, out_size)
    assert supported
    return {
        "max_corner_error_px": float(np.linalg.norm(corners - reference, axis=1).max()),
        "outside_reference_centres": int(np.count_nonzero(observed & ~paper)),
        "omitted_reference_centres": int(np.count_nonzero(paper & ~observed)),
        "neighbor_centres": int(np.count_nonzero(observed & peer)),
        "foreign_weight_pixels": int(np.count_nonzero(external > 1e-6)),
    }


@pytest.mark.parametrize("gap", [2, 5, 10, 16])
def test_adjacent_prints_across_pale_gap_have_zero_foreign_pixels(gap: int) -> None:
    image, target, motif, neighbor, seed = _adjacent_fixture(gap)
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor)], enable_classical_retry=True,
    )
    modes = crop.metadata["crop_modes"]
    assert modes["full_print"]["status"] == "ready"
    assert modes["image_only"]["status"] == "ready"
    assert crop.metadata["boundary_refinement"]["right"].get("rescued_from_foreign_edge") is True

    full_metrics = _measure_ownership(modes["full_print"], target, neighbor)
    assert full_metrics["max_corner_error_px"] < 0.5
    assert full_metrics["outside_reference_centres"] == 0
    assert full_metrics["omitted_reference_centres"] == 0
    assert full_metrics["neighbor_centres"] == 0
    assert full_metrics["foreign_weight_pixels"] == 0

    motif_metrics = _measure_ownership(modes["image_only"], motif, neighbor)
    assert motif_metrics["max_corner_error_px"] < 0.5
    assert motif_metrics["foreign_weight_pixels"] == 0


def test_adjacent_print_with_neighbor_mask_starting_inside_motif() -> None:
    image, target, motif, neighbor, seed = _adjacent_fixture(16)
    neighbor_motif_only = _rect(463 + 16, 110, 878, 617)
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor_motif_only)], enable_classical_retry=True,
    )
    modes = crop.metadata["crop_modes"]
    assert modes["full_print"]["status"] == "ready"
    assert modes["image_only"]["status"] == "ready"
    metrics = _measure_ownership(modes["full_print"], target, neighbor)
    assert metrics["max_corner_error_px"] < 0.5
    assert metrics["outside_reference_centres"] == 0
    assert metrics["foreign_weight_pixels"] == 0


@pytest.mark.parametrize(
    ("neighbor_paper", "jpeg_quality"),
    [
        ((45, 50, 55), None),
        ((140, 185, 225), None),
        ((239, 241, 245), 75),
    ],
)
def test_adjacent_print_with_varied_neighbors_and_jpeg_compression(
    neighbor_paper: tuple[int, int, int], jpeg_quality: int | None,
) -> None:
    image, target, _, neighbor, seed = _adjacent_fixture(16, neighbor_paper=neighbor_paper)
    if jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        assert ok
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor)], enable_classical_retry=True,
    )
    full = crop.metadata["crop_modes"]["full_print"]
    if jpeg_quality is None:
        assert full["status"] == "ready"
        metrics = _measure_ownership(full, target, neighbor)
        assert metrics["max_corner_error_px"] < 0.75
        assert metrics["foreign_weight_pixels"] == 0
    else:
        # Under JPEG75 compression of a 3-level pale step, either it rescues cleanly
        # or fails closed to review — it must never approve the foreign neighbor edge.
        if full["status"] == "ready":
            metrics = _measure_ownership(full, target, neighbor)
            assert metrics["max_corner_error_px"] < 1.5
            assert metrics["neighbor_centres"] == 0
        else:
            assert "PRINT_BOUNDARY_AMBIGUOUS" in full["reason_codes"] or "PRINT_BOUNDARY_UNSUPPORTED" in full["reason_codes"]


def test_adjacent_print_without_neighbor_mask_caught_by_open_corridor() -> None:
    image, target, _, neighbor, seed = _adjacent_fixture(16)
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[], enable_classical_retry=True,
    )
    full = crop.metadata["crop_modes"]["full_print"]
    assert full["status"] == "ready"
    metrics = _measure_ownership(full, target, neighbor)
    assert metrics["max_corner_error_px"] < 0.5
    assert metrics["outside_reference_centres"] == 0
    assert metrics["foreign_weight_pixels"] == 0


def test_zero_gap_distinct_stock_stays_ready_while_same_stock_requires_review() -> None:
    # Distinct paper tones touching at 0px gap: clean true shared boundary.
    image, target, _, neighbor, seed = _adjacent_fixture(0)
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor)], enable_classical_retry=True,
    )
    full = crop.metadata["crop_modes"]["full_print"]
    assert full["status"] == "ready"
    metrics = _measure_ownership(full, target, neighbor)
    assert metrics["max_corner_error_px"] < 0.5
    assert metrics["foreign_weight_pixels"] == 0

    # Identical paper tones touching at 0px gap: unresolvable seam -> must fail closed.
    same_img, target_s, _, neighbor_s, seed_s = _adjacent_fixture(
        0, backing=(95, 95, 95), target_paper=(232, 232, 232), neighbor_paper=(232, 232, 232),
    )
    same_crop = correct_photo_crop(
        same_img, {}, _proposal(seed_s), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor_s)], enable_classical_retry=True,
    )
    assert same_crop.metadata["crop_modes"]["full_print"]["status"] == "review_needed"


def test_white_album_gutter_does_not_trigger_false_outward_rim_jump() -> None:
    # Reproduces real white-album-page borderless prints (e.g. Golden page_10 / page_26)
    # where one weak edge previously jumped 28-40px across white album cardstock into a neighbor.
    image = np.full((*SIZE, 3), (222, 224, 226), np.uint8)
    target = _rect(120, 120, 460, 560)
    neighbor = _rect(492, 120, 860, 560)  # 32 px white album gutter
    _paint_motif(image, target, seed=101)
    _paint_motif(image, neighbor, seed=202)
    # Make the right edge of target blend subtly into the pale background on its middle third
    # so initial _side_line fails on the right side and triggers outward_only search.
    image[240:440, 445:461] = (220, 222, 224)

    seed = target.copy()
    seed[1:3, 0] += 3  # slight proposal noise
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(neighbor)], enable_classical_retry=True,
    )
    full = crop.metadata["crop_modes"]["full_print"]
    corners = normalized_vertices_to_pixels(
        [(p["x"], p["y"]) for p in full["warp_quad"]], SIZE[1], SIZE[0],
    )
    # Must NOT jump 32px across the white gutter onto x=492!
    assert float(corners[1:3, 0].max()) < 470.0
    assert "observed_rim_depth_px" not in (crop.metadata["boundary_refinement"].get("right") or {})


def test_counterexample_asymmetric_polaroid_border_is_preserved() -> None:
    target = _rect(120, 80, 480, 560)
    motif = _rect(145, 105, 455, 455)  # 105px wide bottom Polaroid margin
    image = np.full((*SIZE, 3), (120, 125, 130), np.uint8)
    image[_source_mask(target)] = (240, 242, 245)
    _paint_motif(image, motif, seed=11)
    seed = target + np.float32([[2, -2], [-2, 2], [2, -2], [-2, 2]])
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False, protected_regions=[],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    assert full["status"] == "ready"
    corners = normalized_vertices_to_pixels(
        [(p["x"], p["y"]) for p in full["warp_quad"]], SIZE[1], SIZE[0],
    )
    assert float(np.linalg.norm(corners - target, axis=1).max()) < 0.75


def test_counterexample_internal_backing_colored_stripe_does_not_cut_print() -> None:
    target = _rect(82, 93, 455, 626)
    motif = _rect(101, 112, 420, 607)
    image = np.full((*SIZE, 3), (185, 191, 196), np.uint8)
    image[_source_mask(target)] = (232, 234, 238)
    # Printed stripe inside the print matching album backing color (terminates at top/bottom).
    image[93:627, 439:450] = (185, 191, 196)
    _paint_motif(image, motif, seed=42)
    seed = target.copy()
    seed[1:3, 0] -= 2
    crop = correct_photo_crop(
        image, {}, _proposal(seed), dual_mode=True, auto_orient=False, protected_regions=[],
    )
    # Must NOT falsely classify the true outer edge at x=455 as a foreign neighbor edge.
    right_info = crop.metadata["boundary_refinement"].get("right") or {}
    assert "peer_edge_rejected" not in right_info


def test_interior_gutter_seam_split_detected_on_merged_pocket_proposal() -> None:
    # Simulate a downsampled detector merging a primary photo + 14px album pocket seam +
    # top slice of a stacked photo underneath.
    image = np.full((*SIZE, 3), (235, 236, 238), np.uint8)
    top_photo = _rect(140, 80, 760, 440)
    bottom_photo = _rect(140, 456, 760, 650)  # 16 px backing seam at y=441..455
    _paint_motif(image, top_photo, seed=71)
    _paint_motif(image, bottom_photo, seed=72)
    # Merged mask spans the entire primary photo plus a large slice of the second photo,
    # with noisy bottom edge so full_print goes to review and triggers native gutter check.
    merged = _rect(140, 80, 760, 580)
    crop = correct_photo_crop(
        image, {}, _proposal(merged), dual_mode=True, auto_orient=False, protected_regions=[],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    assert full["status"] == "review_needed"
    assert "PRINT_INTERIOR_SEAM_DETECTED" in full["reason_codes"]
    assert "suggested_warp_quad" in full
    suggested = normalized_vertices_to_pixels(
        [(p["x"], p["y"]) for p in full["suggested_warp_quad"]], SIZE[1], SIZE[0],
    )
    # Bottom of suggested trim must stop right at the primary photo's bottom edge (~440),
    # cutting off the stacked second photo slice.
    assert abs(float(suggested[2:, 1].mean()) - 440.0) <= 4.0


def test_classical_carrier_container_enclosing_two_model_prints_is_filtered() -> None:
    image = np.full((600, 800, 3), (230, 232, 234), np.uint8)
    p1 = _rect(120, 120, 370, 440)
    p2 = _rect(410, 120, 660, 440)
    _paint_motif(image, p1, seed=1)
    _paint_motif(image, p2, seed=2)
    # Mid-page classical pocket/carrier container enclosing both photos (area ~0.34, not at frame edge).
    carrier = _rect(105, 105, 675, 455)

    def make_det(quad: np.ndarray, conf: float, detector_source: str) -> SegmentationDetection:
        pts = quad / np.array([799.0, 599.0], dtype=np.float32)
        low, high = pts.min(axis=0), pts.max(axis=0)
        return SegmentationDetection(
            bounding_box={"x1": float(low[0]), "y1": float(low[1]), "x2": float(high[0]), "y2": float(high[1])},
            mask={
                "polygon": [{"x": float(x), "y": float(y)} for x, y in pts],
                "source": "yolo_seg_mask" if detector_source == "yolo_onnx" else "classical_border_quad",
                "detector_source": detector_source,
            },
            confidence=conf,
            aspect_ratio=1.0,
            geometry_valid=True,
            review_reasons=[],
        )

    detections = [
        make_det(p1, 0.91, "yolo_onnx"),
        make_det(p2, 0.89, "yolo_onnx"),
        make_det(carrier, 0.58, "classical_edge_contour"),
    ]
    rejected = _page_containers(detections, image)
    assert rejected == {2}


def test_capture_background_strip_outside_album_is_rejected() -> None:
    from app.pipeline.segmentation_filter import paper_and_edge_rejection_reasons

    # Dark bar/table ceiling strip across the full top of the frame above a pale album page.
    image = np.full((600, 800, 3), (222, 224, 226), np.uint8)
    image[:95, :] = (28, 30, 34)
    p1 = _rect(90, 140, 360, 510)
    p2 = _rect(420, 140, 710, 510)
    _paint_motif(image, p1, seed=101)
    _paint_motif(image, p2, seed=102)
    bg_strip = _rect(0, 0, 799, 88)

    def to_poly(quad: np.ndarray) -> list[dict[str, float]]:
        pts = quad / np.array([799.0, 599.0], dtype=np.float32)
        return [{"x": float(x), "y": float(y)} for x, y in pts]

    reasons = paper_and_edge_rejection_reasons(
        image,
        [to_poly(bg_strip), to_poly(p1), to_poly(p2)],
    )
    assert reasons == {0: "capture_background_strip"}


def test_classical_sub_blob_inside_model_print_is_suppressed_in_fusion() -> None:
    from app.pipeline.segmentation import fuse_candidate_evidence

    image = np.full((600, 800, 3), (226, 228, 230), np.uint8)
    photo = _rect(120, 90, 620, 500)
    _paint_motif(image, photo, seed=201)
    inner_blob = _rect(200, 130, 540, 470)

    def make_det(quad: np.ndarray, conf: float, source: str, det_src: str) -> SegmentationDetection:
        pts = quad / np.array([799.0, 599.0], dtype=np.float32)
        low, high = pts.min(axis=0), pts.max(axis=0)
        return SegmentationDetection(
            bounding_box={"x1": float(low[0]), "y1": float(low[1]), "x2": float(high[0]), "y2": float(high[1])},
            mask={
                "polygon": [{"x": float(x), "y": float(y)} for x, y in pts],
                "source": source,
                "detector_source": det_src,
            },
            confidence=conf,
            aspect_ratio=1.2,
            geometry_valid=True,
            review_reasons=[],
        )

    fused, _ = fuse_candidate_evidence(
        image,
        [make_det(photo, 0.88, "yolo_seg_mask", "yolo_onnx")],
        [make_det(inner_blob, 0.78, "classical_border_quad", "contrast_region")],
    )
    assert len(fused) == 1
    assert fused[0].mask["detector_source"] == "yolo_onnx"


def test_coarse_overshoot_with_skewed_edge_recovers_via_parallel_reseed() -> None:
    # Simulate a coarse 512px YOLO mask whose left edge flared 90px outward at the top
    # onto the pale album page (e.g. pulled by handwritten album captions).
    image = np.full((*SIZE, 3), (222, 224, 226), np.uint8)
    target = _rect(240, 110, 740, 610)
    _paint_motif(image, target, seed=303)
    skewed_seed = np.float32([
        [150.0, 110.0],  # top-left flared 90px onto white album page
        [740.0, 110.0],
        [740.0, 610.0],
        [238.0, 610.0],
    ])
    crop = correct_photo_crop(
        image, {}, _proposal(skewed_seed), dual_mode=True, auto_orient=False, protected_regions=[],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    corners = normalized_vertices_to_pixels(
        [(p["x"], p["y"]) for p in full["warp_quad"]], SIZE[1], SIZE[0],
    )
    assert float(np.linalg.norm(corners - target, axis=1).max()) < 2.5
    assert crop.metadata["boundary_refinement"]["left"].get("coarse_inward_recovery") is True


def test_inverted_album_page_edge_is_rejected_and_refit_to_print() -> None:
    # Photo sits 34px below the top edge of a white album page surrounded by a dark table border.
    # Raw proposal sits near the album-page edge; Pass 1 would snap to the dark cover edge
    # unless the inverted album-page-edge guard rejects it and refits inward onto the print.
    image = np.full((*SIZE, 3), (38, 40, 44), np.uint8)
    image[32:688, 32:888] = (224, 226, 228)  # pale album page
    target = _rect(160, 66, 760, 580)
    _paint_motif(image, target, seed=404)
    overshot_seed = _rect(160, 36, 760, 580)  # top edge sits 4px inside album-page top border
    crop = correct_photo_crop(
        image, {}, _proposal(overshot_seed), dual_mode=True, auto_orient=False, protected_regions=[],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    corners = normalized_vertices_to_pixels(
        [(p["x"], p["y"]) for p in full["warp_quad"]], SIZE[1], SIZE[0],
    )
    assert float(np.linalg.norm(corners - target, axis=1).max()) < 2.5
    assert crop.metadata["boundary_refinement"]["top"].get("rejected_album_page_edge_offset_px") is not None


def test_cropped_and_wide_views_of_dense_album_sample_the_same_backing() -> None:
    image = np.full((*SIZE, 3), (45, 58, 74), np.uint8)
    image[133:564, 279:739] = (210, 223, 229)
    prints = [_rect(x, y, x + 120, y + 174) for x in (295, 450, 605) for y in (149, 366)]
    for index, quad in enumerate(prints):
        _paint_motif(image, quad, seed=index)
    point = np.float32([[435, 344]])
    expected = sample_lab_float32(image, point)
    origin = np.array([279, 133], np.float32)
    wide = estimate_page_substrate(image, prints)
    close = estimate_page_substrate(image[133:564, 279:739], [quad - origin for quad in prints])
    assert wide.available and close.available
    np.testing.assert_allclose(wide.predict(point), expected, atol=1.5)
    np.testing.assert_allclose(close.predict(point - origin), expected, atol=1.5)


def test_oblique_print_with_a_flared_proposal_recovers_the_photographed_corner() -> None:
    # Observed proposal on a curved album leaf. One corner follows the album
    # to the edge of the camera frame, over 100 source pixels beyond the print.
    directory = Path(__file__).resolve().parents[3] / "data/golden_fixtures"
    page = load_image(directory / "page_31.jpg")
    height, width = page.shape[:2]
    peer, target = np.loadtxt(directory / "labels/page_31.txt")[:, 1:].reshape(2, 4, 2)
    proposal = np.float32([[.57718, .31214], [.82376, .48150], [.66745, 1], [.38413, .79781]])
    dims = np.float32([width - 1, height - 1])
    crop = correct_photo_crop(
        page, {}, _proposal(proposal * dims, (height, width), detector="contrast_region"),
        dual_mode=True, auto_orient=False, protected_regions=[], neighbor_masks=[_proposal(peer * dims, (height, width))],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    corners = normalized_vertices_to_pixels([(p["x"], p["y"]) for p in full["warp_quad"]], width, height)
    assert np.linalg.norm(corners[2] - target[2] * dims) < 3
    assert np.linalg.norm(corners - target * dims, axis=1).max() < 7
    assert full["status"] == "review_needed"
    assert "PRINT_EDGE_CONFIRMATION_REQUIRED" in full["reason_codes"]


def test_visible_part_of_an_edge_can_resolve_an_overlapping_peer_proposal() -> None:
    directory = Path(__file__).resolve().parents[3] / "data/golden_fixtures"
    page = load_image(directory / "page_37.jpg")
    height, width = page.shape[:2]
    peer, target = np.loadtxt(directory / "labels/page_37.txt")[:, 1:].reshape(2, 4, 2)
    seed = target.copy()
    seed[:, 0] = [.5858, .8919, .8372, .5874]
    peer[2, 0] = .609  # The coarse mask of the print on the left crosses the photographed seam.
    dims = np.float32([width - 1, height - 1])
    crop = correct_photo_crop(
        page, {}, _proposal(seed * dims, (height, width)), dual_mode=True, auto_orient=False,
        protected_regions=[], neighbor_masks=[_proposal(peer * dims, (height, width))],
    )
    full = crop.metadata["crop_modes"]["full_print"]
    corners = normalized_vertices_to_pixels([(p["x"], p["y"]) for p in full["warp_quad"]], width, height)
    assert np.linalg.norm((corners - target * dims)[[0, 3]], axis=1).max() < 4
    assert "PRINT_EDGE_CONFIRMATION_REQUIRED" in full["reason_codes"]
