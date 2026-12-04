import cv2
import numpy as np

from app.pipeline.segmentation_filter import paper_and_edge_rejection_reasons


def _rectangle(x1, y1, x2, y2):
    return [{"x": x, "y": y} for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]


def test_blank_ruled_forms_use_native_source_and_keep_captioned_photos(monkeypatch):
    from app.config import Settings
    from app.pipeline import segmentation

    card = np.full((240, 340, 3), (212, 221, 231), np.uint8)
    for y in (40, 66, 92, 118):
        cv2.line(card, (26, y), (310, y), (82, 80, 78), 2)
    cv2.putText(card, "Field notes", (28, 184), cv2.FONT_HERSHEY_SIMPLEX, .65, (64, 62, 63), 1, cv2.LINE_AA)
    photo = card.copy()
    photo[132:176, 214:285] = np.random.default_rng(9).integers(25, 230, (44, 71, 3), dtype=np.uint8)
    page = np.full((300, 1110, 3), 65, np.uint8)
    page[30:270, 15:355] = card
    page[30:270, 386:726] = photo
    page[30:270, 755:1095] = np.random.default_rng(23).integers(25, 230, (240, 340, 3), dtype=np.uint8)
    polygons = [_rectangle(x / 1109, 30 / 299, (x + 339) / 1109, 269 / 299) for x in (15, 386, 755)]
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost",
                        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=False)
    monkeypatch.setattr(segmentation, "_refine_source_contours", lambda _, result, *_args: result)
    for _ in range(4):
        records = [segmentation.SegmentationDetection({}, {"polygon": p}, .95, 1.4, True, []) for p in polygons]
        monkeypatch.setattr(segmentation, "_segment_album_page", lambda *_: segmentation.SegmentationResult(records, {}))
        result = segmentation.segment_album_page(np.zeros_like(page), settings, source_image=page)
        matched, unrelated = result.detections
        assert matched.mask == records[1].mask and matched.review_reasons == [segmentation.MATCHING_FORM_PRINT]
        assert unrelated == records[2]
        assert result.metadata["ruled_form_rejections"] == {0: polygons[0]}
        assert segmentation.segment_album_page(np.zeros_like(page), settings).detections == records
        page = np.rot90(page)
        polygons = [[{"x": p["y"], "y": 1 - p["x"]} for p in poly] for poly in polygons]


def test_rejects_paper_and_border_slivers_while_retaining_bright_prints_and_panoramas():
    page = np.full((600, 800, 3), (173, 205, 225), dtype=np.uint8)
    cv2.putText(page, "Caption", (90, 169), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (68, 80, 83), 1)
    page[140:350, 421:721] = 238
    page[:40, 61:733] = (117, 126, 136)
    polygons = [
        _rectangle(0.05, 0.18, 0.45, 0.40),
        _rectangle(0.53, 0.24, 0.90, 0.58),
        _rectangle(0.08, 0.0, 0.91, 0.065),
        _rectangle(0.06, 0.989, 0.81, 1.0),
        _rectangle(0.0, 0.19, 0.009, 0.80),
    ]

    assert paper_and_edge_rejection_reasons(page, polygons) == {
        0: "paper_colored_region",
        3: "thin_image_edge_fragment",
        4: "thin_image_edge_fragment",
    }


def test_retains_uniform_neutral_subject_when_paper_color_is_ambiguous():
    page = np.full((300, 420, 3), 244, dtype=np.uint8)
    assert paper_and_edge_rejection_reasons(page, [_rectangle(0.15, 0.15, 0.55, 0.55)]) == {}


def test_dark_backing_requires_a_print_peer_and_preserves_sparse_subject():
    page = np.full((300, 500, 3), 50, dtype=np.uint8)
    page[75:225, 300:451] = 173
    proposals = [_rectangle(.10, .25, .40, .75), _rectangle(.60, .25, .90, .75)]
    assert paper_and_edge_rejection_reasons(page, proposals[:1], source_image=page) == {}
    assert paper_and_edge_rejection_reasons(page, proposals, source_image=page) == {0: "paper_colored_region"}
    cv2.circle(page, (130, 125), 4, (89, 87, 86), -1)
    assert paper_and_edge_rejection_reasons(page, proposals, source_image=page) == {}


def test_shallow_native_strip_rounds_to_valid_gradient_samples():
    page = np.full((320, 625, 3), 190, dtype=np.uint8)
    page[:7] = 95
    proposals = [_rectangle(0, 0, 0.5, 0.0205), _rectangle(0.2, 0.2, 0.5, 0.6)]
    assert paper_and_edge_rejection_reasons(page, proposals, source_image=page) == {}


def test_rejects_partial_table_proposals_only_with_a_continuing_material_edge_and_interior_print():
    height, width = 400, 720
    end, depth = 405, 26
    page = np.full((height, width, 3), 204, dtype=np.uint8)
    # The leaf has a slightly slanted edge. A dark join splits the table surface.
    for x in range(width):
        page[:depth + round(3 * x / width), x] = 119 + x // 130
    cv2.line(page, (80, 0), (100, depth), (45, 45, 45), 2)
    page[depth + 1:202, :320] = (80, 122, 164)
    strip = _rectangle(0, 0, end / (width - 1), depth / (height - 1))
    print_polygon = _rectangle(0, (depth + 1) / (height - 1), 319 / (width - 1), 201 / (height - 1))
    polygons = [strip, print_polygon]
    for _ in range(4):
        assert paper_and_edge_rejection_reasons(page, polygons, source_image=page) == {0: "capture_background_strip"}
        assert paper_and_edge_rejection_reasons(page, [polygons[0]], source_image=page) == {}
        page = np.rot90(page)
        polygons = [[{"x": pt["y"], "y": 1 - pt["x"]} for pt in polygon] for polygon in polygons]

    # A similarly placed, clipped panorama can have a faint but real end, a
    # subject against otherwise uniform material, or no continuation off its end.
    for kind in ("short_edge", "subject", "no_continuation"):
        control = np.ascontiguousarray(page).copy()
        if kind == "short_edge":
            cv2.line(control, (end, 0), (end, depth), (99, 99, 99), 2)
        elif kind == "subject":
            cv2.circle(control, (210, 18), 4, (75, 85, 100), -1)
        else:
            control[:2 * depth, end:] = 122
        assert paper_and_edge_rejection_reasons(control, polygons, source_image=control) == {}

    native = cv2.resize(page, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.line(native, (end * 3, 0), (end * 3, depth * 3), (112, 112, 112), 1)
    assert paper_and_edge_rejection_reasons(page, polygons, source_image=native) == {}


def test_retains_pale_sepia_print_against_dark_album_backing():
    row, col = np.indices((600, 800))
    fade = ((row + col) % 25).astype(np.uint8)
    page = np.array((37, 35, 107), dtype=np.uint8) + fade[:, :, None]
    page[23:572, 100:472] = (174, 188, 204)
    cv2.ellipse(page, (310, 210), (25, 65), 0, 0, 360, (94, 112, 130), 2)

    assert paper_and_edge_rejection_reasons(page, [_rectangle(0.125, 0.04, 0.59, 0.953)]) == {}


def test_rejects_empty_ink_rectangle_and_retains_faint_or_sparse_prints():
    height, width = 390, 700
    page = np.full((height, width, 3), 195, np.uint8)
    polygons = []
    top, bottom = 100, 251
    for index, left in enumerate((72, 281, 490)):
        right = left + 125
        if index == 1:
            page[top:bottom + 1, left:right + 1] = 198
        if index == 2:
            cv2.circle(page, (left + 62, 176), 4, (133, 132, 130), -1)
        cv2.rectangle(page, (left, top), (right, bottom), (79, 85, 94), 4)
        polygons.append(_rectangle(left / (width - 1), top / (height - 1), right / (width - 1), bottom / (height - 1)))

    # The source still contains the texture and stock transitions that preparation can change.
    prepared = np.full_like(page, 195)
    assert paper_and_edge_rejection_reasons(prepared, polygons, source_image=page) == {0: "empty_drawn_frame"}


def test_offset_duplicate_uses_exposed_material_to_distinguish_stacked_prints():
    from app.pipeline.segmentation import SegmentationDetection, SegmentationResult, refine_album_page_result

    page = np.full((300, 500, 3), (51, 48, 49), np.uint8)
    good = _rectangle(.32, .30, .67, .77)
    offset = _rectangle(.20, .18, .59, .69)
    def detection(points, score):
        box = dict(x1=points[0]["x"], y1=points[0]["y"], x2=points[2]["x"], y2=points[2]["y"])
        return SegmentationDetection(box, {"polygon": points, "source": "yolo_seg_mask",
            "boundary_evidence": {"score": score, "border_contrast": score, "edge_support": score}},
            .83, 1.25, True, [])

    first, second = detection(offset, .36), detection(good, .9)
    candidates = SegmentationResult([first, second], {})
    photo = np.random.default_rng(7).integers(81, 202, (142, 176, 3), dtype=np.uint8)
    for genuine in (False, True):
        if genuine:
            # The almost blank exposed back print has its own faint but continuous rim.
            cv2.rectangle(page, (100, 54), (294, 206), (67, 66, 65), 2)
        page[90:232, 160:336] = photo
        result = refine_album_page_result(page, candidates, source_image=page)
        assert result.detections == ([first, second] if genuine else [second])
        if not genuine:
            assert result.metadata["page_proposal_rejections"] == {0: "overlapping_capture_backing"}
