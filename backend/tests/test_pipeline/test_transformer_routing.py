import hashlib
import json

import cv2
import numpy as np

from app.config import Settings
from app.pipeline import rf_detr
from app.pipeline import segmentation as seg


def test_collapsed_mask_at_page_edge_does_not_abort_other_detections():
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")

    def detect(points):
        return seg._make_detection(box={}, points=np.float32(points), confidence=.9, image_width=800,
                                   image_height=900, settings=settings, source="yolo_seg_mask", detector_source="yolo_onnx")

    assert detect([[13, 0], [0, 0], [0, 893], [2, 59]]) is None
    assert detect([[10, 12], [220, 12], [220, 152], [10, 152]]).geometry_valid


def test_corroborating_model_changes_only_an_isolated_measurably_better_outline():
    page = np.full((300, 420, 3), 40, np.uint8)
    page[60:201, 62:233] = 205
    paper = np.float32([[62, 60], [232, 60], [232, 200], [62, 200]])
    offset = paper + np.float32([8, 6])
    result = seg._corroborated_transformer_quads(page, [offset], [paper])
    np.testing.assert_array_equal(result[0], paper)
    ambiguous = seg._corroborated_transformer_quads(page, [offset], [paper, paper + 2])
    np.testing.assert_array_equal(ambiguous[0], offset)
    assert seg._corroborated_transformer_quads(page, [], [paper]) == []


def test_verified_transformer_adds_print_and_preserves_failure_fallback(tmp_path, monkeypatch):
    path = tmp_path / "prints.onnx"
    path.write_bytes(b"transformer")
    shard = path.with_suffix(".weights")
    shard.write_bytes(b"learned weights")
    graph_hash, weights_hash = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, shard)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {path.name: {"license": "test", "sha256": graph_hash,
                                                           "external_data_sha256": weights_hash}}}))
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost", MODEL_MANIFEST_PATH=manifest)
    page = np.full((301, 401, 3), 48, np.uint8)
    first = np.float32([[24, 41], [175, 41], [175, 158], [24, 158]])
    # Rounded corners on the second print must survive the four-point warp fit.
    second = np.float32([[209, 110], [218, 101], [351, 101], [360, 110],
                         [360, 209], [351, 218], [218, 218], [209, 209]])
    page[41:159, 24:176] = 180
    page[101:219, 209:361] = 215
    d = seg._make_detection(box={}, points=first, confidence=.94, image_width=401, image_height=301,
                            source="yolo_seg_mask", detector_source="yolo_onnx", settings=settings)
    result = seg.SegmentationResult([d], {"transformer_inference": {"name": path.name, "revision": 1,
                                                                     "base_sha256": "a" * 64}})
    sessions = []
    monkeypatch.setattr(seg, "_cached_onnx_session", lambda *key: sessions.append(key))
    d.mask["visible_polygon"] = seg._normalized_polygon(first + [2, 1], 401, 301)
    # The detector returns confidence order. The public API returns page order.
    monkeypatch.setattr(rf_detr, "infer_print_masks", lambda *_: [(.93, second), (.9, first)])
    routed = seg._route_transformer_prints(page, result, settings)
    route = routed.metadata["transformer_inference"]
    assert (route["model_sha256"], route["external_data_sha256"]) == (graph_hash, weights_hash)
    assert sessions[0][-1] == (graph_hash, weights_hash)
    assert route["retained_base_outlines"] == 1 and route["selected"] == 2
    assert [item.mask["source"] for item in routed.detections] == ["yolo_seg_mask", "rf_detr_mask"]
    assert routed.detections[1].mask["detector_source"] == "rf_detr_onnx"
    assert routed.detections[0].mask["transformer_peer_polygon"] == d.mask["polygon"]
    assert routed.detections[0].confidence == .94 and routed.detections[0].mask["transformer_proposal_confidence"] == .90
    assert "transformer_peer_polygon" not in routed.detections[1].mask
    assert routed.detections[0].mask["visible_polygon"] == d.mask["visible_polygon"]
    assert routed.detections[1].mask["visible_polygon"] == seg._normalized_polygon(second, 401, 301)
    for item in routed.detections:
        assert item.mask["polygon"] == item.mask["transformer_selected_polygon"]
        assert item.mask.get("warp_quad") is None

    paper = np.full_like(page, 180)
    frame = first + np.float32([60, 20])
    cv2.polylines(paper, [frame.astype(np.int32)], True, (35, 35, 35), 2)
    monkeypatch.setattr(rf_detr, "infer_print_masks", lambda *_: [(.99, frame)])
    empty_frame = seg._route_transformer_prints(paper, seg.SegmentationResult([], result.metadata), settings)
    assert empty_frame.detections == []
    assert empty_frame.metadata["transformer_inference"]["rejected_paper_or_edge"] == ["empty_drawn_frame"]

    monkeypatch.setattr(rf_detr, "infer_print_masks", lambda *_: [])
    monkeypatch.setattr(seg, "_find_separated_contrast_prints", lambda *_, **kw: [d])
    empty = seg._route_transformer_prints(page, result, settings)
    assert empty.detections == [d] and empty.metadata["transformer_inference"]["proposals"] == 0
    monkeypatch.setattr(seg, "_find_separated_contrast_prints", lambda *_, **kw: [])
    assert not seg._route_transformer_prints(page, result, settings).detections

    shard.write_bytes(b"different learned weights")
    failed = seg._route_transformer_prints(page, result, settings)
    assert failed.detections == result.detections and "hash mismatch" in failed.metadata["transformer_inference"]["error"]
    assert "model_sha256" not in result.metadata["transformer_inference"]
    manifest.write_text(json.dumps({"models": {path.name: {"license": "test", "sha256": graph_hash}}}))
    calls = len(sessions)
    failed = seg._route_transformer_prints(page, result, settings)
    assert failed.detections == result.detections and "external weights digest" in failed.metadata["transformer_inference"]["error"]
    assert len(sessions) == calls


def test_transformer_refinement_cannot_replace_whole_stock_with_inner_motif(monkeypatch):
    page = np.zeros((201, 301, 3), np.uint8)
    seed = np.float32([[25, 30], [225, 30], [225, 170], [25, 170]])
    tight = seed.copy()
    tight[:, 0] = np.where(seed[:, 0] < 100, seed[:, 0] + 7, seed[:, 0] - 7)
    sides = {s: {"support": 1., "corner_support": 1.} for s in ("top", "right", "bottom", "left")}
    monkeypatch.setattr(seg, "refine_print_boundary", lambda *_, **kw: (tight, sides, []))
    for strict in (True, False):
        np.testing.assert_equal(seg._transformer_native_quads(page, [seed], strict=strict)[0], seed)
    exterior = seed + np.float32([1, 0])
    monkeypatch.setattr(seg, "refine_print_boundary", lambda *_, **kw: (exterior, sides, []))
    np.testing.assert_equal(seg._transformer_native_quads(page, [seed], strict=True)[0], exterior)


def test_close_parallel_prints_require_a_measurable_division_in_their_stock():
    from app.pipeline.perspective import correct_photo_crop

    page = np.full((260, 440, 3), 92, np.uint8)
    first = np.float32([[40, 38], [212, 38], [212, 192], [40, 192]])
    second = np.float32([[212, 57], [386, 57], [386, 214], [212, 214]])
    page[38:193, 40:213] = 231
    page[57:215, 212:387] = 231
    page[47:184, 49:204] = (88, 98, 138)
    page[67:205, 222:377] = (123, 113, 71)
    assert seg._unresolved_stock_seam(page, first, second)
    assert seg._unresolved_stock_seam(page, second, first)
    mask = {"source": "rf_detr_mask", "polygon": seg._normalized_polygon(first, 440, 260)}
    def correct(**values):
        return correct_photo_crop(page, {}, mask | values, auto_orient=False, protect_regions=False, dual_mode=True)
    _ = correct()  # Populate the inspection cache with the unflagged proposal first.
    uncertain = correct(transformer_ownership_conflict=True)
    for mode in uncertain.metadata["crop_modes"].values():
        assert mode["status"] == "review_needed" and "PRINT_POSSIBLY_OCCLUDED" in mode["reason_codes"]
    manual = correct(source="manual", transformer_ownership_conflict=True)
    assert "PRINT_POSSIBLY_OCCLUDED" not in manual.metadata["crop_modes"]["full_print"]["reason_codes"]

    separate = page.copy()
    separate[57:193, 211:214] = 92
    assert not seg._unresolved_stock_seam(separate, first, second)
    separate[57:193, 211:214] = 214
    separate[57:215, 214:222] = 214
    assert not seg._unresolved_stock_seam(separate, first, second)
    assert not seg._unresolved_stock_seam(page, first, second + np.float32([14, 0]))


def test_final_warp_keeps_transformer_print_when_second_fit_clips_stock(monkeypatch):
    from app.pipeline import perspective

    page = np.zeros((201, 301, 3), np.uint8)
    seed = np.float32([[25, 30], [225, 30], [225, 170], [25, 170]])
    inner = seed.copy()
    inner[:, 0] = np.where(seed[:, 0] < 100, seed[:, 0] + 9, seed[:, 0] - 9)
    sides = {s: {"support": 1., "corner_support": 1.} for s in ("top", "right", "bottom", "left")}
    monkeypatch.setattr(perspective, "refine_print_boundary", lambda *a, **kw: (inner, sides, []))
    mask = {"source": "rf_detr_mask", "polygon": seg._normalized_polygon(seed, 301, 201)}
    def inspect():
        return perspective._inspect_print(page, seed, mask, seed, [], [], dual_mode=True, manual=False,
                                          allow_page_face_overlap=False, protect_regions=False, enable_classical_retry=False)
    np.testing.assert_equal(inspect().quad, inner)
    mask["transformer_proposal_polygon"] = mask["polygon"]
    result = inspect()
    np.testing.assert_equal(result.quad, seed)
    assert perspective.PRINT_EDGE_CONFIRMATION_REQUIRED in result.reasons
