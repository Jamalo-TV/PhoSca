from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def _detection(
    box: dict[str, float],
    confidence: float,
    *,
    family: str,
    polygon: list[tuple[float, float]] | None = None,
):
    from app.pipeline.segmentation import SegmentationDetection

    points = polygon or [
        (box["x1"], box["y1"]),
        (box["x2"], box["y1"]),
        (box["x2"], box["y2"]),
        (box["x1"], box["y2"]),
    ]
    return SegmentationDetection(
        bounding_box=box,
        mask={
            "polygon": [{"x": x, "y": y} for x, y in points],
            "source": "yolo_seg_mask" if family == "model" else "classical_border_quad",
            "detector_source": "yolo_onnx" if family == "model" else "edge_contour",
            "scores": {"area_ratio": (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])},
        },
        confidence=confidence,
        aspect_ratio=(box["x2"] - box["x1"]) / (box["y2"] - box["y1"]),
        geometry_valid=True,
        review_reasons=[],
    )


def test_mirrored_inference_needs_four_visible_edges_and_an_isolated_instance() -> None:
    from app.config import Settings
    from app.pipeline.segmentation import _check_mirrored_view, _letterbox_image

    page = np.full((251, 401, 3), 45, np.uint8)
    page[50:151, 40:121] = 195
    page[75:176, 240:361] = 171
    def box_detection(left, top, right, bottom):
        return _detection(dict(x1=left, y1=top, x2=right, y2=bottom), .92, family="model")

    known = box_detection(.10, .20, .30, .60)
    repeat = box_detection(.70, .20, .90, .60)
    missing = box_detection(.10, .30, .40, .70)
    backing = box_detection(.45, .04, .60, .24)
    cross = box_detection(.08, .27, .37, .68)
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    recovered, confirmed = _check_mirrored_view(page, [known], [repeat, missing, backing, cross], settings)
    assert len(recovered) == 2 and confirmed == 1
    assert "mirrored_print_polygon" in recovered[0].mask
    assert recovered[1].mask["detector_source"] == "yolo_onnx_mirrored"
    assert recovered[1].bounding_box["x1"] == pytest.approx(.60, abs=.005)
    ambiguous, confirmed = _check_mirrored_view(page, [known, known], [repeat], settings)
    assert confirmed == 0 and ambiguous == [known, known]
    # Flipping before padding matters when the padding width is odd.
    a, _ = _letterbox_image(page, 105, 60, mirrored=True)
    b, _ = _letterbox_image(page[:, ::-1], 105, 60)
    np.testing.assert_allclose(a, b, atol=1)


def test_dense_tile_mapping_preserves_capture_edges_and_rejects_internal_edges() -> None:
    from app.pipeline.segmentation import _tile_detections_on_page

    full_edge = _detection({"x1": .2, "y1": .2, "x2": 1., "y2": 1.}, .9, family="model")
    cut_by_tile = _detection({"x1": 0., "y1": .15, "x2": .3, "y2": .4}, .91, family="model")
    mapped, = _tile_detections_on_page([full_edge, cut_by_tile], (31, 37, 101, 121), 101, 121)

    assert mapped.mask["detector_source"] == "yolo_onnx_tiled"
    assert mapped.bounding_box == pytest.approx({"x1": (31 + .2 * 69) / 100, "y1": (37 + .2 * 83) / 120,
                                                  "x2": 1., "y2": 1.})
    assert mapped.mask["polygon"][2] == {"x": 1., "y": 1.}


def test_dense_view_fusion_retains_separately_observed_overlaps() -> None:
    from app.pipeline.segmentation import _fuse_dense_views

    def box(left, right, confidence):
        return _detection({"x1": left, "y1": .10, "x2": right, "y2": .30}, confidence, family="model")

    first, second = box(.10, .30, .95), box(.16, .36, .92)
    clipped = box(.11, .25, .64)
    other = box(.60, .80, .85)
    views = [[first, second, clipped], [box(.10, .301, .89), box(.16, .359, .84), other]]
    evidence = [[{"score": .8} for _ in view] for view in views]

    winners = [item for item, _ in _fuse_dense_views(views, evidence)]
    assert winners == [first, second, other]


def test_weak_dense_proposal_requires_two_unclipped_local_views() -> None:
    from app.pipeline.segmentation import _fuse_dense_views

    small = _detection({"x1": .1, "y1": .1, "x2": .2, "y2": .2}, .50, family="model")
    evidence = {"score": .70}
    assert _fuse_dense_views([[], [small]], [[], [evidence]]) == []
    assert _fuse_dense_views([[], [small], [small]], [[], [evidence], [evidence]]) == [(small, evidence)]


def test_small_weak_proposal_does_not_trigger_classical_with_a_supported_print() -> None:
    from app.config import Settings
    from app.pipeline.segmentation import _model_set_risk_reasons

    settings = Settings(enable_precise_photo_crops=True, yolo_confidence_threshold=.70)
    print_ = _detection({"x1": .1, "y1": .1, "x2": .45, "y2": .45}, .91, family="model")
    ghost = _detection({"x1": .7, "y1": .7, "x2": .8, "y2": .8}, .30, family="model")
    assert _model_set_risk_reasons([print_, ghost], settings, {0: {"score": .78}, 1: {"score": .19}}) == []
    assert _model_set_risk_reasons([ghost], settings, {0: {"score": .19}})


def test_layout_retry_uses_source_evidence_and_binds_the_selected_model(tmp_path, monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    from app.config import Settings
    from app.pipeline import segmentation as seg
    from app.pipeline.crop_validation import detector_calibration_profile
    from app.pipeline.model_registry import sha256

    base = tmp_path / "base.onnx"
    base.write_bytes(b"base detector")
    layout = tmp_path / "layout.onnx"
    layout.write_bytes(b"layout detector")
    manifest = tmp_path / "manifest.json"
    records = {p.name: {"sha256": sha256(p), "license": "test"} for p in (base, layout)}
    records[base.name]["layout_refiner"] = layout.name
    manifest.write_text(json.dumps({"models": records}))
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0",
                        YOLO_MODEL_PATH=base, MODEL_MANIFEST_PATH=manifest, REQUIRE_REGISTERED_MODELS=True,
                        ENABLE_PRECISE_PHOTO_CROPS=True, ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=True)
    page = np.full((251, 401, 3), 45, np.uint8)
    page[50:151, 40:121] = 195
    page[75:176, 240:361] = 171
    first = _detection({"x1": .1, "y1": .2, "x2": .30, "y2": .60}, .94, family="model")
    second = _detection({"x1": .6, "y1": .3, "x2": .90, "y2": .70}, .95, family="model")
    ghost = _detection({"x1": .4, "y1": .15, "x2": .55, "y2": .55}, .3, family="model")
    proposals = {base: [first, ghost], layout: [first, second]}
    calls = []

    def load(path, artifact, _settings):
        def infer(frame, *, mirrored=False):
            calls.append((path, mirrored))
            transform = seg._build_letterbox_transform(*frame.shape[1::-1], 400, 400)
            return ([] if mirrored else proposals[path]), transform, []
        return SimpleNamespace(get_providers=lambda: ["test"]), 400, 400, infer

    monkeypatch.setattr(seg, "_onnx_detector", load)
    result = seg.segment_album_page(page, settings, source_image=page, protected_regions=[])
    assert (layout, True) in calls and (base, True) not in calls
    assert result.metadata["layout_inference"]["selected"]
    assert result.metadata["model_artifact"]["sha256"] == sha256(layout)
    confirmed = [d.mask for d in result.detections if d.mask.get("layout_consensus_polygon")]
    assert len(confirmed) == 1 and confirmed[0]["layout_consensus_polygon"] == first.mask["polygon"]
    assert confirmed[0]["layout_consensus_models"] == {"base_sha256": sha256(base), "layout_sha256": sha256(layout)}
    calibration = detector_calibration_profile(settings, segmentation=result.metadata)
    assert calibration == detector_calibration_profile(settings)
    assert calibration["model_sha256"] == sha256(base)
    assert calibration["layout_inference"]["model_sha256"] == sha256(layout)
    tampered = {**result.metadata, "model_artifact": {"sha256": sha256(base)}}
    assert detector_calibration_profile(settings, segmentation=tampered) is None

    # Keep a trusted ordinary page on the base detector and preserve base output if its retry fails.
    calls.clear()
    proposals[base] = [first]
    trusted = seg._segment_album_page(page, settings, page)
    assert layout not in [path for path, _ in calls]
    assert trusted.metadata["model_artifact"]["sha256"] == sha256(base)
    proposals[base] = [first, ghost]
    def broken_consensus(*_):
        raise ValueError("invalid model consensus")

    with monkeypatch.context() as patch:
        patch.setattr(seg, "_record_layout_consensus", broken_consensus)
        fallback = seg._segment_album_page(page, settings, page)
        assert fallback.detections and fallback.metadata["model_artifact"]["id"] == base.name
        assert fallback.metadata["layout_inference"]["error"] == "invalid model consensus"
        assert not fallback.metadata["layout_inference"]["selected"]
    with monkeypatch.context() as patch:
        patch.setattr(seg, "_unresolved_layout_rim", lambda *_: True)
        veto = seg._segment_album_page(page, settings, page)
        assert veto.metadata["model_artifact"]["id"] == base.name
        assert veto.metadata["layout_inference"]["native_rim_veto"] and not veto.metadata["layout_inference"]["selected"]
    layout.write_bytes(b"corrupt refiner")
    fallback = seg._segment_album_page(page, settings, page)
    assert fallback.detections and fallback.metadata["model_artifact"]["id"] == base.name
    assert "hash mismatch" in fallback.metadata["layout_inference"]["error"]


def test_layout_consensus_requires_two_isolated_high_confidence_semantic_masks() -> None:
    from dataclasses import replace
    from app.pipeline.segmentation import _record_layout_consensus

    first = _detection({"x1": .1, "y1": .1, "x2": .4, "y2": .4}, .92, family="model")
    peer = _detection({"x1": .101, "y1": .101, "x2": .4, "y2": .399}, .94, family="model")
    neighbor = _detection({"x1": .39, "y1": .1, "x2": .41, "y2": .3}, .7, family="model")
    classical = _detection(first.bounding_box, .99, family="classical")
    for selected, other in (([first], [peer]), ([peer], [first])):
        checked, = _record_layout_consensus(selected, other, .7, "a" * 64, "b" * 64)
        assert checked.mask["layout_consensus_polygon"] == other[0].mask["polygon"]
    for selected, other in (([first, neighbor], [peer]), ([first], [peer, neighbor]),
                            ([first], [classical]), ([replace(first, confidence=.6)], [peer])):
        assert all("layout_consensus_polygon" not in item.mask for item in
                   _record_layout_consensus(selected, other, .7, "a" * 64, "b" * 64))


def test_capture_backing_veto_keeps_a_clipped_print_with_a_visible_seam() -> None:
    from app.pipeline.segmentation import _plain_capture_backing

    image = np.full((180, 200, 3), 68, np.uint8)
    box = {"x1": 0., "y1": .2, "x2": .2, "y2": .8}
    assert _plain_capture_backing(image, box)
    image[36:144, :40] = 75
    assert not _plain_capture_backing(image, box)


def test_pale_motif_margin_veto_finds_a_second_native_band() -> None:
    from app.pipeline.print_edges import pale_motif_margin_uncertain

    image = np.full((180, 220, 3), 65, np.uint8)
    image[18:162, 22:198] = (223, 231, 234)
    image[35:145, 40:180] = (216, 221, 225)
    image[43:137, 48:172] = (72, 112, 130)
    inner = np.float32([[48, 43], [171, 43], [171, 136], [48, 136]])
    true_motif = np.float32([[40, 35], [179, 35], [179, 144], [40, 144]])
    assert pale_motif_margin_uncertain(image, inner)
    assert not pale_motif_margin_uncertain(image, true_motif)


def test_partial_dense_tiles_improve_observed_print_and_keep_unobserved_pair(monkeypatch) -> None:
    from app.pipeline import segmentation

    def box(left, top, right, bottom, confidence):
        return _detection({"x1": left, "y1": top, "x2": right, "y2": bottom}, confidence, family="model")

    first = box(.08, .13, .24, .26, .90)
    second = box(.11, .13, .27, .26, .88)
    approximate = box(.42, .42, .50, .50, .62)
    tiled = box(.42 / .7, .42 / .7, .50 / .7, .50 / .7, .97)
    views = iter(([tiled], [], [], []))
    evidence = {index: {"score": .7} for index in range(3)}
    monkeypatch.setattr(segmentation, "_detection_boundary_evidence", lambda *_: {"score": .85})

    result, result_evidence, meta = segmentation._recover_dense_prints(
        np.zeros((1001, 1001, 3), np.uint8), [first, second, approximate], evidence,
        lambda _: next(views), (),
    )

    assert meta == {"tiles": 4, "proposals": 1, "selected": 1}
    assert len(result) == 3 and first in result and second in result and approximate not in result
    winner = next(item for item in result if item.mask["detector_source"] == "yolo_onnx_tiled")
    assert winner.bounding_box == pytest.approx(approximate.bounding_box)
    assert result_evidence[result.index(winner)]["score"] == .85


def test_album_deskew_requires_page_level_orientation() -> None:
    from app.pipeline.page_deskew import album_rotation

    page = np.full((640, 840, 3), 218, np.uint8)
    cv2.rectangle(page, (24, 18), (815, 621), (103, 105, 110), 3)
    tilted_texture = page.copy()
    for x in range(105, 750, 31):
        cv2.line(tilted_texture, (x, 100), (x - 21, 550), (65, 76, 102), 2, cv2.LINE_AA)
    for y in range(105, 500, 31):
        cv2.line(tilted_texture, (100, y), (745, y + 31), (65, 76, 102), 2, cv2.LINE_AA)
    assert album_rotation(tilted_texture) is None

    for top in (59, 193, 327, 461):
        for left in (64, 243, 422, 601):
            cv2.rectangle(page, (left, top), (left + 151, top + 112), (95, 123, 161), -1)
    assert album_rotation(page) is None
    matrix = cv2.getRotationMatrix2D((419.5, 319.5), -3.7, .92)
    tilted = cv2.warpAffine(page, matrix, (840, 640), borderValue=(218, 218, 218))
    assert album_rotation(tilted) == pytest.approx(3.7, abs=.28)


def test_deskew_reprojects_source_corners_and_rejects_padding() -> None:
    from app.config import Settings
    from app.pipeline.page_deskew import deskewed_view
    from app.pipeline.segmentation import _detection_polygon, _project_deskewed_detection

    image = np.full((81, 119, 3), 218, np.uint8)
    view, inverse = deskewed_view(image, 8.)
    forward = cv2.invertAffineTransform(inverse)
    corners = np.float32([[0, 2], [32, 2], [32, 28], [0, 28]])
    projected = cv2.transform(corners[None], forward)[0] / (np.array(view.shape[1::-1]) - 1)
    box = {"x1": 0., "y1": .01, "x2": .4, "y2": .5}
    proposal = _detection(box, .91, family="model", polygon=projected.tolist())
    settings = Settings(DATABASE_URL="sqlite+aiosqlite:///./geometry-test.db", REDIS_URL="redis://localhost:6379/0")

    mapped = _project_deskewed_detection(proposal, view.shape, image.shape, inverse, settings)
    assert mapped is not None
    assert mapped.mask["detector_source"] == "yolo_onnx_deskewed"
    np.testing.assert_allclose(_detection_polygon(mapped) * [118, 80], corners, atol=1e-5)

    padding = _detection({"x1": 0., "y1": 0., "x2": .015, "y2": .015}, .91, family="model")
    assert _project_deskewed_detection(padding, view.shape, image.shape, inverse, settings) is None


def test_classical_line_pairs_find_adjacent_prints_with_broken_corners() -> None:
    from app.pipeline.segmentation import _find_line_pair_candidates

    page = np.full((640, 840, 3), 220, np.uint8)
    for left, right in ((130, 360), (425, 680)):
        for y in (155, 385):
            cv2.line(page, (left + 10, y), (right - 10, y), (85, 85, 85), 2, cv2.LINE_AA)
        for x in (left, right):
            cv2.line(page, (x, 165), (x, 375), (85, 85, 85), 2, cv2.LINE_AA)

    candidates = _find_line_pair_candidates(page, .02)
    assert len(candidates) == 2
    boxes = sorted(candidate.box for candidate in candidates)
    np.testing.assert_allclose(boxes, [(130, 155, 231, 231), (425, 155, 256, 231)], atol=3)


def test_classical_line_pairs_reject_rectangle_interiors_of_crossing_texture() -> None:
    from app.pipeline.segmentation import _find_line_pair_candidates

    page = np.full((640, 840, 3), 220, np.uint8)
    for x in range(80, 800, 36):
        cv2.line(page, (x, 20), (x - 15, 620), (85, 85, 85), 2, cv2.LINE_AA)
    for y in range(60, 600, 36):
        cv2.line(page, (20, y), (820, y + 20), (85, 85, 85), 2, cv2.LINE_AA)

    assert _find_line_pair_candidates(page, .02) == []


def test_separate_contrast_prints_replace_weak_container_and_inner_motif(monkeypatch) -> None:
    from app.config import Settings
    from app.evaluation.crop_fixtures import synthetic_crop_pages
    from app.evaluation.cropping import evaluate_page_crops
    from app.pipeline import segmentation

    page = next(page for page in synthetic_crop_pages("development") if page.name == "rotated_prints")
    height, width = page.image.shape[:2]
    container = _detection({"x1": .02, "y1": .07, "x2": .97, "y2": .89}, .73, family="model")
    container.mask["boundary_evidence"] = {"score": .27}
    motif = page.prints[0].reference_modes["image_only"].corners / [width - 1, height - 1]
    low, high = motif.min(axis=0), motif.max(axis=0)
    inner = _detection({"x1": low[0], "y1": low[1], "x2": high[0], "y2": high[1]}, .9,
                       family="model", polygon=motif.tolist())
    baseline = segmentation.SegmentationResult([container, inner], {"fallback_used": True})
    monkeypatch.setattr(segmentation, "_segment_album_page", lambda *_: baseline)
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0",
                        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=True, ENABLE_PRECISE_PHOTO_CROPS=True)

    result = segmentation.segment_album_page(page.image, settings, source_image=page.image)
    masks = [segmentation._detection_polygon(detection) for detection in result.detections]
    score = evaluate_page_crops([item.visible_polygon for item in page.prints], masks, width=width, height=height)

    assert score.true_positive == 12 and score.false_positive == 0
    assert min(row["mask_iou"] for row in score.matches) >= .97
    assert result.metadata["contrast_components"]["containers_removed"] == 1
    assert result.metadata["contrast_components"]["replaced"] == 1


@pytest.mark.parametrize("boundary_score", [.48, .82])
def test_separate_contrast_pass_preserves_an_observed_collage_outline(boundary_score) -> None:
    from app.config import Settings
    from app.evaluation.crop_fixtures import synthetic_crop_pages
    from app.pipeline import segmentation

    fixture = next(page for page in synthetic_crop_pages("development") if page.name == "rotated_prints")
    margin = 45
    page = cv2.copyMakeBorder(fixture.image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(139, 139, 139))
    height, width = page.shape[:2]
    parent = _detection({"x1": margin / (width - 1), "y1": margin / (height - 1),
                         "x2": (width - margin - 1) / (width - 1), "y2": (height - margin - 1) / (height - 1)},
                        .76, family="model")
    parent.mask["boundary_evidence"] = {"score": boundary_score}
    baseline = segmentation.SegmentationResult([parent], {})
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0")
    assert len(segmentation._find_separated_contrast_prints(page, settings)) >= 2

    assert segmentation._recover_separated_contrast_prints(page, baseline, settings) is baseline


def test_separate_contrast_pass_filters_hollow_frames_and_plain_labels() -> None:
    from app.config import Settings
    from app.pipeline.segmentation import _find_separated_contrast_prints

    page = np.full((640, 840, 3), 146, dtype=np.uint8)
    for row, top in enumerate((75, 285, 460)):
        for left in (85, 337, 588):
            if row == 1:
                cv2.rectangle(page, (left, top), (left + 147, top + 84), (231, 231, 231), 5)
            else:
                cv2.rectangle(page, (left, top), (left + 147, top + 84), (231, 231, 231), -1)
                cv2.putText(page, "Photo", (left + 22, top + 52), cv2.FONT_HERSHEY_SIMPLEX, .95, (52, 51, 47), 2)
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0")

    assert _find_separated_contrast_prints(page, settings) == []


def test_single_confident_enclosure_is_split_on_independent_print_rims(monkeypatch) -> None:
    from app.config import Settings
    from app.evaluation.crop_fixtures import _photograph
    from app.pipeline import segmentation
    from app.pipeline.geometry import normalized_vertices_to_pixels

    page = np.full((560, 840, 3), 161, np.uint8)
    page[38:527, 33:812] = 49
    y, x = np.indices((360, 300))
    stock = ((x >= 2 + 2 * np.cos(y * .31)) & (299 - x >= 2 + 2 * np.cos(y * .31))
             & (y >= 2 + 2 * np.cos(x * .31)) & (359 - y >= 2 + 2 * np.cos(x * .31)))
    truth = []
    for left in (78, 459):
        expected = np.zeros(page.shape[:2], np.uint8)
        expected[96:456, left:left + 300] = stock
        truth.append(expected)
        page[expected > 0] = 231
        page[111:441, left + 15:left + 285] = _photograph(330, 270, np.random.default_rng(left), white=False)

    parent = _detection({"x1": .093, "y1": .173, "x2": .902, "y2": .812}, .94, family="model")
    parent.mask["boundary_evidence"] = {"score": .82}
    monkeypatch.setattr(segmentation, "_segment_album_page", lambda *_: segmentation.SegmentationResult([parent], {}))
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0",
                        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=True, ENABLE_PRECISE_PHOTO_CROPS=True)
    result = segmentation.segment_album_page(page, settings, source_image=page, protected_regions=[])

    assert len(result.detections) == 2
    for print_, expected in zip(sorted(result.detections, key=lambda p: p.bounding_box["x1"]), truth, strict=True):
        polygon = normalized_vertices_to_pixels(segmentation._detection_polygon(print_), 840, 560)
        actual = cv2.fillPoly(np.zeros_like(expected), [np.rint(polygon).astype(np.int32)], 1)
        assert np.sum(actual & expected) / np.sum(actual | expected) > .99


def test_source_components_distinguish_borderless_prints_from_empty_sleeves_and_text() -> None:
    from app.config import Settings
    from app.evaluation.crop_fixtures import _photograph
    from app.pipeline import segmentation

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost:6379/0")
    page = np.full((650, 820, 3), 199, np.uint8)
    # Four pockets, two faded borderless photographs, a caption slip, and one empty pocket.
    for top in (39, 345):
        for left in (37, 438):
            cv2.rectangle(page, (left, top), (left + 341, top + 241), (149, 149, 149), 2)
    for left in (69, 470):
        photo = _photograph(180, 280, np.random.default_rng(left), white=False)
        page[70:250, left:left + 280] = cv2.addWeighted(photo, .61, np.full_like(photo, 173), .39, 0)
    page[399:514, 485:735] = 230
    cv2.putText(page, "Memories", (509, 456), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, .9, (75, 75, 75), 1)

    found = segmentation._find_separated_contrast_prints(page, settings)
    assert len(found) == 2
    for item, left in zip(sorted(found, key=lambda d: d.bounding_box["x1"]), (69, 470), strict=True):
        assert item.bounding_box == pytest.approx({"x1": left / 820, "y1": 70 / 650,
                                                   "x2": (left + 280) / 820, "y2": 250 / 650}, abs=.003)

    # A unique model agreement records the independent boundary even on a one-print page.
    page[70:250, 470:750] = 199
    proposal = _detection({"x1": .086, "y1": .111, "x2": .421, "y2": .38}, .96, family="model")
    initial = segmentation.SegmentationResult([proposal], {})
    out = segmentation._recover_separated_contrast_prints(page, initial, settings)
    assert out.detections[0].mask["corroborated_print_polygon"] != proposal.mask["polygon"]
    duplicate = segmentation.SegmentationResult([proposal, proposal], {})
    assert segmentation._recover_separated_contrast_prints(page, duplicate, settings) is duplicate
    classical = segmentation.SegmentationResult([found[0]], {})
    assert segmentation._recover_separated_contrast_prints(page, classical, settings) is classical


def test_quad_ordering_keeps_all_vertices_for_exact_diamond() -> None:
    from app.pipeline.geometry import order_quad_cyclic

    diamond = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], dtype=np.float32)
    ordered = order_quad_cyclic(diamond)

    assert len(np.unique(ordered, axis=0)) == 4
    assert {tuple(point) for point in ordered} == {tuple(point) for point in diamond}
    assert cv2.isContourConvex(ordered.reshape(-1, 1, 2))


def test_normalized_vertex_round_trip_includes_last_pixel_centers() -> None:
    from app.pipeline.geometry import normalized_vertices_to_pixels, pixel_vertices_to_normalized

    normalized = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    pixels = normalized_vertices_to_pixels(normalized, width=101, height=51)

    assert np.array_equal(pixels, np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float32))
    assert np.allclose(pixel_vertices_to_normalized(pixels, width=101, height=51), normalized)


def test_perspective_accepts_normalized_vertices_on_right_and_bottom_edges() -> None:
    from app.pipeline.perspective import crop_and_correct_photo_with_metadata

    image = np.full((80, 120, 3), 150, dtype=np.uint8)
    mask = {
        "source": "manual_quad",
        "polygon": [
            {"x": 0.0, "y": 0.0},
            {"x": 1.0, "y": 0.0},
            {"x": 1.0, "y": 1.0},
            {"x": 0.0, "y": 1.0},
        ],
    }

    crop, metadata = crop_and_correct_photo_with_metadata(
        image,
        {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0},
        mask,
        trim_border=False,
        auto_orient=False,
        protected_regions=[],
        protect_regions=False,
    )

    assert crop.size > 0
    assert np.array_equal(crop, image)
    assert metadata["quad_validation"]["maximum_local_anisotropy"] < 1.01


@pytest.mark.parametrize("automatic", [True, False])
def test_refined_crop_samples_page_once_and_records_the_exact_corners(monkeypatch, automatic: bool) -> None:
    from types import SimpleNamespace

    from app.pipeline import perspective
    from app.pipeline.geometry import normalized_vertices_to_pixels

    rng = np.random.default_rng(283)
    page = rng.integers(0, 256, (215, 290, 3), dtype=np.uint8)
    original_quad = np.array([[50, 44], [244, 35], [229, 171], [39, 180]], dtype=np.float32)
    mask = {
        "source": "yolo_seg_mask" if automatic else "manual_quad",
        "polygon": [{"x": float(x / 289), "y": float(y / 214)} for x, y in original_quad],
    }

    def fixed_seams(analysis, *, reference_box, protected_regions):
        left, top, right, bottom = reference_box
        if automatic:
            assert min(left, top, analysis.shape[1] - right, analysis.shape[0] - bottom) >= 2
        else:
            assert reference_box == (0, 0, analysis.shape[1], analysis.shape[0])
        width, height = right - left, bottom - top
        quad = np.array([[0, 7], [width - 2, -2 if automatic else 0],
                         [width - 3, height - 4], [5, height - 2]], np.float32)
        return SimpleNamespace(crop_quad=quad, confidence=1.0, metadata=lambda: {"applied": True})

    monkeypatch.setattr(perspective, "find_physical_border", fixed_seams)
    monkeypatch.setattr(perspective, "detect_protected_regions", lambda image: [])
    result = perspective.correct_photo_crop(page, {}, mask, protected_regions=[], auto_orient=False)
    h, w = result.image.shape[:2]
    destination = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    quad = normalized_vertices_to_pixels(
        [[p["x"], p["y"]] for p in result.metadata["warp_quad"]], page.shape[1], page.shape[0]
    )
    expected = cv2.warpPerspective(page, cv2.getPerspectiveTransform(quad, destination), (w, h))

    # Rounding normalized vertices for JSON can change a few interpolation bins.
    assert np.abs(result.image.astype(float) - expected).mean() < 0.02
    assert result.metadata["warp_quad"] != result.metadata["source_quad"]
    assert result.metadata["target_height"] == h and result.metadata["target_width"] == w
    assert result.metadata["border_trim"]["before"] == {
        "height": result.rectified_untrimmed.shape[0], "width": result.rectified_untrimmed.shape[1],
    }


def test_border_analysis_halo_stops_at_page_edges() -> None:
    from app.pipeline.perspective import _analysis_padding

    destination = np.float32([[0, 0], [100, 0], [100, 80], [0, 80]])
    assert _analysis_padding(destination, np.eye(3), 101, 81) == (0, 0, 0, 0)
    assert _analysis_padding(destination, np.eye(3), 201, 181) == (0, 0, 3, 3)


def test_mask_aware_nms_suppresses_duplicates_but_preserves_overlapping_prints() -> None:
    from app.pipeline.segmentation import _nms_detections

    first = _detection({"x1": 0.10, "y1": 0.10, "x2": 0.60, "y2": 0.70}, 0.95, family="model")
    overlapping_print = _detection({"x1": 0.32, "y1": 0.12, "x2": 0.82, "y2": 0.72}, 0.90, family="model")
    duplicate = _detection({"x1": 0.105, "y1": 0.105, "x2": 0.605, "y2": 0.705}, 0.80, family="model")

    selected = _nms_detections([first, overlapping_print, duplicate])

    assert selected == [first, overlapping_print]


def test_cross_source_fusion_replaces_weaker_boundary_hypothesis() -> None:
    from app.pipeline.segmentation import fuse_candidate_evidence

    image = np.full((200, 240, 3), 242, dtype=np.uint8)
    cv2.rectangle(image, (48, 40), (191, 159), (35, 35, 35), 3)
    image[44:156, 52:188] = (55, 110, 175)
    model = _detection({"x1": 0.17, "y1": 0.17, "x2": 0.83, "y2": 0.83}, 0.70, family="model")
    classical = _detection({"x1": 0.20, "y1": 0.20, "x2": 0.80, "y2": 0.80}, 0.66, family="classical")

    selected, metadata = fuse_candidate_evidence(image, [model], [classical])

    assert len(selected) == 1
    assert selected[0].mask["fusion"]["selected_family"] == "classical"
    assert selected[0].mask["fusion"]["selection_reason"] == "higher_boundary_evidence"
    assert selected[0].mask["evidence_schema"] == "segmentation_detection_evidence_v1"
    assert 0.0 <= selected[0].mask["boundary_evidence"]["score"] <= 1.0
    assert 0.0 <= selected[0].mask["geometry_evidence"]["score"] <= 1.0
    assert metadata["model_hypotheses_replaced"] == 1
    assert metadata["clusters"][0]["matches"][0]["polygon_iou"] > 0.7


def test_mounted_print_refinement_replaces_fragments_and_rejects_empty_slots() -> None:
    from app.pipeline.segmentation import SegmentationResult, refine_album_page_result

    image = np.full((500, 600, 3), (45, 30, 120), dtype=np.uint8)
    image[110:360, 75:245] = (160, 160, 160)
    image[110:360, 275:445] = (212, 212, 212)
    split_print = _detection({"x1": 0.12, "y1": 0.23, "x2": 0.30, "y2": 0.58}, 0.82, family="model")
    blank_slot = _detection({"x1": 0.78, "y1": 0.25, "x2": 0.94, "y2": 0.73}, 0.97, family="model")

    result = refine_album_page_result(image, SegmentationResult([split_print, blank_slot], {}))

    assert len(result.detections) == 2
    assert all(d.mask["source"] == "chromatic_mount_boundary" for d in result.detections)
    assert all("chromatic_mount_boundary_needs_review" in d.review_reasons for d in result.detections)
    assert [d.bounding_box["x1"] for d in result.detections] == pytest.approx([75 / 599, 275 / 599], abs=0.01)
    assert result.metadata["page_proposal_rejections"] == {0: "replaced_by_mount_outline", 1: "album_mount_region"}


def test_page_container_guard_keeps_each_photo_and_preserves_overlap() -> None:
    from app.pipeline.segmentation import _page_containers

    page = _detection({"x1": 0.0, "y1": 0.0, "x2": 0.95, "y2": 0.89}, 0.93, family="model")
    left = _detection({"x1": 0.06, "y1": 0.17, "x2": 0.40, "y2": 0.72}, 0.82, family="classical")
    right = _detection({"x1": 0.45, "y1": 0.19, "x2": 0.89, "y2": 0.78}, 0.83, family="model")
    overlapping = _detection({"x1": 0.12, "y1": 0.22, "x2": 0.55, "y2": 0.62}, 0.85, family="model")

    image = np.full((160, 240, 3), 200, dtype=np.uint8)
    assert _page_containers([page, left, right], image) == {0}
    assert _page_containers([page, left, overlapping], image) == set()


def test_weak_container_requires_plain_paper_outside_a_well_bounded_print() -> None:
    from app.pipeline.segmentation import _page_containers

    page = _detection({"x1": 0.08, "y1": 0.06, "x2": 0.76, "y2": 0.58}, 0.88, family="model")
    page.mask["boundary_evidence"] = {"score": 0.32, "edge_support": 0.08}
    photo = _detection({"x1": 0.25, "y1": 0.18, "x2": 0.65, "y2": 0.51}, 0.82, family="classical")
    photo.mask["boundary_evidence"] = {"border_contrast": 0.75}
    other = _detection({"x1": 0.2, "y1": 0.68, "x2": 0.78, "y2": 0.94}, 0.90, family="model")
    image = np.full((180, 240, 3), 213, dtype=np.uint8)
    image[32:92, 60:156] = 60

    assert _page_containers([page, photo, other], image) == {0}
    image[10:65, 20:58] = 55
    assert _page_containers([page, photo, other], image) == set()


def test_classical_segmentation_records_measured_elapsed_time(monkeypatch) -> None:
    import app.pipeline.segmentation as segmentation

    ticks = iter((20.0, 20.01234))
    monkeypatch.setattr(segmentation, "perf_counter", lambda: next(ticks))

    result = segmentation.detect_photos_classical(np.full((80, 100, 3), 128, dtype=np.uint8))

    assert result.metadata["classical_time_ms"] == 12.34
    assert result.metadata["inference_time_ms"] == 12.34


def test_evaluator_runtime_reports_end_to_end_and_component_breakdown(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import evaluate_onnx_segmentation as evaluator

    first = evaluator._page_runtime(
        {"model": "yolov8_seg_onnx", "inference_time_ms": 25.0},
        32.5,
    )
    second = evaluator._page_runtime(
        {
            "model": "yolov8_seg_onnx",
            "inference_time_ms": 26.0,
            "classical_metadata": {"classical_time_ms": 14.0},
        },
        47.0,
    )
    pure_classical = evaluator._page_runtime(
        {
            "model": "classical_hybrid_quad",
            "inference_time_ms": 8.0,
            "classical_time_ms": 8.0,
        },
        11.0,
    )
    summary = evaluator._runtime_summary([first, second, pure_classical])

    assert first == {
        "segmentation_end_to_end_ms": 32.5,
        "model_ms": 25.0,
        "classical_ms": None,
        "orchestration_ms": 7.5,
        "classical_invoked": False,
    }
    assert second["classical_ms"] == 14.0
    assert pure_classical["model_ms"] is None
    assert pure_classical["classical_ms"] == 8.0
    assert summary["segmentation_end_to_end"]["samples"] == 3
    assert summary["mean_end_to_end_ms"] == pytest.approx((32.5 + 47.0 + 11.0) / 3.0)
    assert summary["model"]["samples"] == 2
    assert summary["classical"]["samples"] == 2
    assert summary["classical_page_count"] == 2


def test_page_31_risky_model_mask_does_not_become_a_duplicate() -> None:
    from app.config import Settings
    from app.evaluation.cropping import evaluate_page_crops
    from app.pipeline.enhancement import prepare_for_cutout
    from app.pipeline.segmentation import segment_album_page

    model_path = Path("models/yolov8-seg-album.onnx")
    manifest_path = Path("models/manifest.json")
    image_path = Path("data/golden_fixtures/page_31.jpg")
    if not model_path.is_file() or not image_path.is_file():
        pytest.skip("Registered model and locked page_31 fixture are required.")
    image, _ = prepare_for_cutout(cv2.imread(str(image_path), cv2.IMREAD_COLOR))
    settings = Settings(
        DATABASE_URL="sqlite+aiosqlite:///./geometry-test.db",
        REDIS_URL="redis://localhost:6379/0",
        YOLO_MODEL_PATH=model_path,
        MODEL_MANIFEST_PATH=manifest_path,
        REQUIRE_REGISTERED_MODELS=True,
        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=True,
        YOLO_PROPOSAL_THRESHOLD=0.25,
        YOLO_CONFIDENCE_THRESHOLD=0.70,
    )

    result = segment_album_page(image, settings)

    assert result.metadata["model_set_risk"]["risky"] is True
    assert any(
        reason.startswith("MODEL_BOUNDARY_EVIDENCE_WEAK") for reason in result.metadata["classical_evidence_trigger"]
    )
    assert result.metadata["classical_time_ms"] > 0.0
    assert result.metadata["classical_time_ms"] == result.metadata["classical_metadata"]["classical_time_ms"]
    expected = np.loadtxt(image_path.parent / "labels/page_31.txt")[:, 1:].reshape(2, -1, 2)
    detected = [[(point["x"], point["y"]) for point in item.mask["polygon"]] for item in result.detections]
    height, width = image.shape[:2]
    metrics = evaluate_page_crops(expected, detected, width=width, height=height, iou_threshold=0.85)
    assert (metrics.true_positive, metrics.false_positive, metrics.false_negative) == (2, 0, 0)


def test_perspective_forwards_detection_evidence_for_confidence_aggregation() -> None:
    from app.pipeline.perspective import crop_and_correct_photo_with_metadata

    image = np.full((100, 140, 3), 128, dtype=np.uint8)
    boundary = {"score": 0.73, "edge_support": 0.8, "border_contrast": 0.66}
    geometry = {"score": 0.91, "valid": True, "rectangularity": 0.98}
    mask = {
        "source": "model_quad",
        "polygon": [
            {"x": 0.1, "y": 0.1},
            {"x": 0.9, "y": 0.1},
            {"x": 0.9, "y": 0.9},
            {"x": 0.1, "y": 0.9},
        ],
        "evidence_schema": "segmentation_detection_evidence_v1",
        "boundary_evidence": boundary,
        "geometry_evidence": geometry,
    }

    _, metadata = crop_and_correct_photo_with_metadata(
        image,
        {"x1": 0.1, "y1": 0.1, "x2": 0.9, "y2": 0.9},
        mask,
        trim_border=False,
        auto_orient=False,
        protected_regions=[],
        protect_regions=False,
    )

    assert metadata["boundary_evidence"] == boundary
    assert metadata["geometry_evidence"] == geometry
    assert metadata["boundary_confidence"] == 0.73
    assert metadata["geometry_confidence"] == 0.91


def test_heuristic_orientation_is_advisory_even_with_strong_landscape_bias() -> None:
    from app.pipeline.orientation import correct_photo_orientation

    rng = np.random.default_rng(2)
    image = np.zeros((240, 360, 3), dtype=np.uint8)
    image[:140] = (220, 180, 120)
    image[140:] = (50, 100, 60)
    image[145:] = np.clip(
        image[145:].astype(np.int16) + rng.integers(-35, 36, size=image[145:].shape),
        0,
        255,
    ).astype(np.uint8)
    cv2.line(image, (0, 140), (359, 140), (240, 240, 240), 2)

    corrected, metadata = correct_photo_orientation(image, model_path=None)

    assert np.array_equal(corrected, image)
    assert metadata["rotation_degrees"] == 0
    assert metadata["suggested_rotation_degrees"] == 180
    assert metadata["decision"] == "advisory_preserve"
    assert metadata["reason_code"] == "ORIENTATION_UNCERTAIN"
    assert 0.0 <= metadata["confidence"] <= 1.0


def test_high_confidence_orientation_model_still_rotates(monkeypatch) -> None:
    import app.pipeline.orientation as orientation

    monkeypatch.setattr(
        orientation,
        "_onnx_orientation_scores",
        lambda image, model_path: {0: 0.02, 90: 0.91, 180: 0.04, 270: 0.03},
    )
    image = np.full((40, 80, 3), 120, dtype=np.uint8)

    corrected, metadata = orientation.correct_photo_orientation(image, model_path=Path("model.onnx"))

    assert corrected.shape[:2] == (80, 40)
    assert metadata["rotation_degrees"] == 90
    assert metadata["decision"] == "auto_rotate"
    assert "reason_code" not in metadata
