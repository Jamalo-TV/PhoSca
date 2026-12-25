import cv2
import numpy as np
import pytest

from app.pipeline import album_view, segmentation
from app.pipeline.crop_validation import transformer_run_matches


@pytest.fixture
def tilted():
    page = np.zeros((500, 720, 3), np.uint8)
    corners = np.float32([[115, 44], [650, 132], [596, 460], [63, 374]])
    cv2.fillConvexPoly(page, corners.astype(int), (205, 215, 230))
    leaf = album_view.tilted_leaf(page)
    np.testing.assert_allclose(leaf, corners, atol=3)
    return page, leaf


def _pair(view):
    h, w = view.shape[:2]
    first = np.float32([[.1, .2], [.4, .2], [.4, .8], [.1, .8]]) * np.float32([w, h])
    second = first + np.float32([w / 2, 0])
    children = [(.96, q, q) for q in (first, second)]
    return children, children.copy()


def test_no_retry_for_flat_or_cut_off_page():
    page = np.zeros((500, 720, 3), np.uint8)
    page[45:438, 98:622] = 220
    assert album_view.tilted_leaf(page) is None
    clipped = np.zeros_like(page)
    cv2.fillConvexPoly(clipped, np.int32([[125, -10], [681, 80], [589, 404], [48, 340]]), (215,) * 3)
    assert album_view.tilted_leaf(clipped) is None


def test_reconcile_preserves_prints_and_needs_two_disjoint_detections(tilted):
    image, leaf = tilted
    parent = [(.97, leaf, leaf)]

    def check(original, detect=_pair, support=lambda q: .9):
        return album_view.reconcile_album_view(image, leaf, original, detect, support)

    for original in (parent, []):
        prints, review = check(original)
        assert review and len(prints) == 2
        for _, _, quad in prints:
            assert all(cv2.pointPolygonTest(leaf, tuple(pt), False) > 0 for pt in quad)
        same, review = check(prints)
        assert same is prints and not review
        combined, review = check([*parent, prints[0]])
        assert review and combined[0] is prints[0] and len(combined) == 2
        unsupported, review = check(original, support=lambda q: 0.)
        assert unsupported is original and review

    for detect in (lambda v: (_pair(v)[0], _pair(v)[1][:1]),
                   lambda v: (_pair(v)[0], _pair(v)[1][:1] * 2)):
        preserved, review = check(parent, detect=detect)
        assert preserved is parent and review
    unrelated = [(.98, leaf * .25 + 170, leaf * .25 + 170)]
    assert check(unrelated)[0] is unrelated


def test_failed_retry_keeps_original_and_requires_review(tilted, monkeypatch):
    image, leaf = tilted
    route = {"name": "primary", "outline_detector": "peer"}
    parent = [(.97, leaf, leaf)]

    def failed(*args):
        raise ValueError("unavailable")

    monkeypatch.setattr(segmentation, "_registered_print_masks", failed)
    result, conflict = segmentation._check_album_view(image, parent, route, None)
    assert result is parent and conflict
    assert route["rectified_view"]["error"] == "unavailable"


def test_diagonal_cannot_expand_a_print_into_its_neighbor(monkeypatch):
    page = np.zeros((260, 440, 3), np.uint8)
    first = np.float32([[10, 30], [190, 30], [190, 220], [10, 220]])
    next_print = first + np.float32([185, 0])
    diagonal = first.copy()
    diagonal[1, 0] += 68

    def support(image, quad, *args, **kwargs):
        return [float(np.array_equal(quad, diagonal))] * 4

    monkeypatch.setattr(segmentation, "_source_side_support", support)
    alone = segmentation._corroborated_transformer_quads(page, [first], [diagonal])
    np.testing.assert_array_equal(alone[0], diagonal)
    pair = segmentation._corroborated_transformer_quads(page, [first, next_print], [diagonal])
    np.testing.assert_array_equal(pair, [first, next_print])


def test_retry_receipt_requires_both_registered_weight_digests():
    mono = {"model_sha256": "b" * 64, "external_data_sha256": "c" * 64}
    color = {"model_sha256": "d" * 64, "external_data_sha256": "e" * 64}
    profile = {"transformer_inference": dict(mono, revision=4, color=color), "layout_recovery": 2}
    view = dict(monochrome=mono.copy(), color=color.copy(), replaced=True, conflict=True)
    metadata = {"transformer_inference": dict(color, base_sha256="a" * 64, revision=3, source_mode="color",
                                              outline_inference=mono, rectified_view=view)}
    assert transformer_run_matches(profile, metadata, "a" * 64)
    view["monochrome"]["external_data_sha256"] = "f" * 64
    assert not transformer_run_matches(profile, metadata, "a" * 64)


def test_continuous_rim_protects_a_photograph_of_photos():
    page = np.full((300, 410, 3), 45, np.uint8)
    page[45:256, 45:366] = 241
    page[59:242, 59:352] = np.random.default_rng(16).integers(18, 176, (183, 293, 3), dtype=np.uint8)
    leaf = np.float32([[45, 45], [365, 45], [365, 255], [45, 255]])
    parent = [(.99, leaf, leaf)]
    kept, review = album_view.reconcile_album_view(page, leaf, parent, _pair, lambda q: .98)
    assert kept is parent and review
