import cv2
import numpy as np
import pytest

from app.config import Settings
from app.pipeline import segmentation as seg
from app.pipeline.perspective import correct_photo_crop


@pytest.fixture
def settings():
    return Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")


def _print(quad, settings):
    return seg._make_detection(
        points=quad, box={}, confidence=.96, image_width=800, image_height=500,
        settings=settings, source="yolo_seg_mask", detector_source="yolo_onnx",
    )


def test_dense_recovery_needs_a_disjoint_observed_print_with_four_edges(settings):
    page = np.full((500, 800, 3), 230, np.uint8)
    quad = np.float32([[30, 50], [140, 50], [140, 135], [30, 135]])
    quads = [quad + np.float32([i * 150, 0]) for i in range(5)]
    old = [_print(q, settings) for q in quads]
    for q in quads:
        cv2.fillConvexPoly(page, q.astype(int), (95, 30, 38))

    def recover():
        return seg._recover_dense_outlines(page, old[:4], old, quads, [], settings)

    extra, = recover()
    assert extra.bounding_box == old[-1].bounding_box
    page[35:65, 630:741] = (95, 30, 38)
    assert not recover()


def test_layout_disagreement_blocks_both_automatic_modes_and_respects_manual_edits(settings):
    page = np.full((500, 800, 3), 230, np.uint8)
    quad = np.float32([[30, 50], [340, 50], [340, 235], [30, 235]])
    cv2.fillConvexPoly(page, quad.astype(int), (100, 30, 45))
    candidate = seg._review_layout(_print(quad, settings))
    assert seg.PRINT_LAYOUT_DISAGREEMENT in candidate.review_reasons
    for manual in (False, True):
        mask = candidate.mask | ({"source": "manual_quad"} if manual else {})
        result = correct_photo_crop(page, candidate.bounding_box, mask, dual_mode=True, protected_regions=[])
        modes = result.metadata["crop_modes"]
        assert len(modes) == 2
        for mode in modes.values():
            assert (seg.PRINT_LAYOUT_DISAGREEMENT in mode["reason_codes"]) == (not manual)
            if not manual:
                assert mode["status"] == "review_needed"


def test_unconfirmed_prints_protect_edges_without_calibrating_neighbors(settings, monkeypatch):
    from app.pipeline import perspective

    image = np.full((500, 800, 3), 205, np.uint8)
    quad = np.float32([[30, 50], [125, 50], [125, 145], [30, 145]])
    prints = [_print(quad + np.float32([106 * i, 0]), settings) for i in range(7)]
    prints[-1] = seg._review_layout(prints[-1])
    tested = []

    def boundary(image, seed, *, neighbor_polygons, substrate):
        tested.append(seed)
        assert len(neighbor_polygons) == 6
        np.testing.assert_allclose(neighbor_polygons[-1].mean(axis=0), [713.5, 97.5], atol=1)
        return None, {}, []

    monkeypatch.setattr(perspective, "refine_print_boundary", boundary)
    perspective.page_plane_from_prints(image, None, [p.mask for p in prints])
    assert len(tested) == 6


def test_pale_motif_requires_a_localized_outer_edge(settings):
    page = np.full((500, 800, 3), 75, np.uint8)
    paper = np.float32([[90, 60], [630, 60], [630, 370], [90, 370]])
    motif = np.float32([[140, 120], [580, 120], [580, 330], [140, 330]])
    cv2.fillConvexPoly(page, paper.astype(int), (225,) * 3)
    cv2.fillConvexPoly(page, motif.astype(int), (85, 65, 45))
    item = _print(motif, settings)
    outer = [(.99, paper, paper)]
    assert seg._enclosing_peer(page, outer, [item], settings) is not None
    assert seg._enclosing_peer(page, outer, [item, item], settings) is None
    page[0:80] = 225
    assert seg._enclosing_peer(page, outer, [item], settings) is None
