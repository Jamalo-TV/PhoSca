import cv2
import numpy as np
import pytest

from app.pipeline.geometry import order_quad_cyclic
from app.pipeline.reference_target import is_margin_gray_scale, reference_print_outline


def test_margin_gray_scale_requires_neutral_regular_steps_across_the_strip():
    scan = np.full((450, 600, 3), 56, np.uint8)
    box = np.float32([[80, 2], [479, 2], [479, 25], [80, 25]])
    pixels = scan[2:26, 80:480]
    steps = np.repeat(np.linspace(249, 18, 20), 20).astype(np.uint8)
    pixels[:] = steps[None, :, None]
    for turns in range(4):
        image = np.rot90(scan, turns)
        coords = box.copy()
        size = np.float32(scan.shape[1::-1]) - 1
        for _ in range(turns):
            coords = np.column_stack((coords[:, 1], size[0] - coords[:, 0]))
            size = size[::-1]
        assert is_margin_gray_scale(image, coords / size)
    assert not is_margin_gray_scale(np.roll(scan, 180, axis=0), (box + [0, 180]) / [599, 449])
    wide = np.pad(scan, ((0, 0), (0, 33000), (0, 0)))
    assert is_margin_gray_scale(wide, box / np.float32([33599, 449]))

    def recognized():
        return is_margin_gray_scale(scan, box / np.float32([599, 449]))

    # A panorama can have a smooth exposure gradient or a row of equally spaced photographic panels.
    pixels[:] = np.linspace(249, 18, 400).astype(np.uint8)[None, :, None]
    assert not recognized()
    pixels[:] = steps[None, :, None]
    pixels[:6] = np.random.default_rng(5).integers(0, 255, (6, 400, 1), dtype=np.uint8)
    assert not recognized()
    pixels[:] = steps[None, :, None]
    pixels[::2] = 80
    assert not recognized()
    pixels[:] = steps[None, :, None]
    pixels[:, :, 2] = 182
    assert not recognized()
    pixels[:] = np.tile([240] * 20 + [20] * 20, 10)[None, :, None]
    assert not recognized()


def test_capture_scale_rejected_even_when_the_detector_flags_its_aspect_ratio(monkeypatch):
    from app.config import Settings
    from app.pipeline import segmentation

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost",
                        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=False)
    source = np.full((480, 700, 3), 90, np.uint8)
    source[10:35, 75:575] = np.repeat(np.linspace(247, 20, 20), 25).astype(np.uint8)[None, :, None]
    def proposal(y, valid):
        polygon = [{"x": x / 699, "y": j / 479} for x, j in ((75, y), (574, y), (574, y + 24), (75, y + 24))]
        return segmentation.SegmentationDetection({}, {"polygon": polygon}, .9, 20, valid, [])
    ruler, photo = proposal(10, False), proposal(120, True)
    initial = segmentation.SegmentationResult([ruler, photo], {})
    monkeypatch.setattr(segmentation, "_segment_album_page", lambda *_: initial)
    monkeypatch.setattr(segmentation, "_refine_source_contours", lambda _, result, *_args: result)
    result = segmentation.segment_album_page(np.zeros_like(source), settings, source_image=source)
    assert result.detections == [photo]
    assert result.metadata["gray_scale_rejections"] == {0: ruler.mask["polygon"]}


@pytest.mark.parametrize("rotate", [False, True])
def test_reference_guide_corroborates_an_isolated_card_without_absorbing_its_mount(rotate):
    scan = np.full((480, 640, 3), 38, np.uint8)
    outer = np.float32([[45, 25], [388, 25], [388, 455], [45, 455]])
    inner = np.float32([[72, 57], [362, 57], [362, 421], [72, 421]])
    cv2.fillConvexPoly(scan, outer.astype(int), (207, 218, 226))
    y, x = np.indices((365, 291))
    scan[57:422, 72:363] = (80 + 28 * ((x // 9 + y // 13) % 3))[:, :, None]

    def outline(primary, *base):
        if not rotate:
            return reference_print_outline(scan, outer, primary, base_polygons=base)
        def turn(q):
            return order_quad_cyclic(np.column_stack((q[:, 1], scan.shape[1] - 1 - q[:, 0])).astype(np.float32))
        return reference_print_outline(np.rot90(scan), turn(outer), turn(primary) if primary is not None else None,
                                       base_polygons=tuple(turn(q) for q in base))

    assert outline(inner) is None
    for i, hue in enumerate((158, 1, 26, 70, 99, 126)):
        color = cv2.cvtColor(np.uint8([[[hue, 215, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        scan[66 + 48 * i:114 + 48 * i, 560:620] = color
    for primary in (None, inner):
        fitted = outline(primary)
        assert fitted is not None
        assert abs(cv2.contourArea(fitted) / cv2.contourArea(outer) - 1) < .02
    assert outline(outer) is None
    assert reference_print_outline(scan, inner, None) is None
    guide_fragment = np.float32([[552, 158], [621, 158], [621, 259], [552, 259]])
    other_object = guide_fragment - [100, 0]
    assert outline(None, outer, inner, guide_fragment) is not None
    assert outline(None, inner, guide_fragment) is None
    assert outline(None, outer, other_object) is None
    assert outline(None, outer, guide_fragment + [0, 210]) is None
    if not rotate:
        broken_edge = np.insert(outer, 2, [215, 160], axis=0)
        assert outline(None, broken_edge, guide_fragment) is None

    # Now the inset is itself a separate piece of pale paper on the bigger card.
    cv2.rectangle(scan, (65, 50), (370, 428), (196, 207, 215), 14)
    assert outline(inner) is None
    assert outline(None, outer, inner, guide_fragment) is None


def test_independent_outline_on_reference_target_scan_is_reviewed(monkeypatch):
    from app.config import Settings
    from app.pipeline import segmentation
    from app.pipeline.crop_validation import crop_validation_profile, segmentation_matches_crop_profile

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    scan = np.zeros((200, 200, 3), np.uint8)
    q = np.float32([[30, 14], [139, 14], [139, 181], [30, 181]])
    route = {"name": "camera", "outline_detector": "archive"}
    original = segmentation.SegmentationResult([], {"transformer_inference": route})
    monkeypatch.setattr(segmentation, "_registered_print_masks", lambda image, settings, name:
                        ([(.97, q, q)] if name == "archive" else [], {"model_sha256": "1" * 64}))
    monkeypatch.setattr(segmentation, "reference_print_outline", lambda image, quad, primary, **kwargs: q)
    monkeypatch.setattr(segmentation, "paper_and_edge_rejection_reasons", lambda *args, **kwargs: {})
    result = segmentation._route_transformer_prints(scan, original, settings)
    found, = result.detections
    assert found.mask["source"] == found.mask["detector_source"] == "reference_target_print"
    assert "PRINT_EDGE_CONFIRMATION_REQUIRED" in found.review_reasons
    assert result.metadata["transformer_inference"]["reference_target_print"]
    result.metadata["validation_profile"] = crop_validation_profile(settings)
    assert not segmentation_matches_crop_profile(settings, result.metadata)

    # A reference card cannot replace an existing, independently traced fallback print.
    base = segmentation.SegmentationResult([found, found], original.metadata)
    monkeypatch.setattr(segmentation, "_find_separated_contrast_prints", lambda *args, **kwargs: [found])
    preserved = segmentation._route_transformer_prints(scan, base, settings)
    assert preserved.detections == base.detections
    monkeypatch.setattr(segmentation, "_find_separated_contrast_prints", lambda *args, **kwargs: [])
    recovered = segmentation._route_transformer_prints(scan, base, settings)
    assert len(recovered.detections) == 1
    assert "PRINT_EDGE_CONFIRMATION_REQUIRED" in recovered.detections[0].review_reasons


def test_reference_outline_only_changes_the_rendered_crop_when_it_clips_paper():
    from app.pipeline.perspective import correct_photo_crop

    scan = np.full((240, 300, 3), 36, np.uint8)
    scan[22:218, 35:224] = (208, 218, 229)
    y, x = np.indices((162, 160))
    scan[31:193, 50:210] = (60 + 70 * ((x // 4 + y // 7) % 3))[:, :, None]

    def vertices(x1, y1, x2, y2):
        return [{"x": x / 299, "y": y / 239} for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]

    outer, inner = vertices(35, 22, 223, 217), vertices(50, 31, 209, 192)
    def render(polygon, **extra):
        return correct_photo_crop(scan, {}, {"source": "rf_detr_mask", "polygon": polygon, **extra},
                                  dual_mode=True, auto_orient=False, protect_regions=False)

    before = render(outer)
    same = render(outer, reference_target_outline=outer)
    assert not same.metadata.get("reference_target_print")
    np.testing.assert_array_equal(same.rectified_untrimmed, before.rectified_untrimmed)
    assert same.metadata["crop_modes"] == before.metadata["crop_modes"]
    grown = render(inner, reference_target_outline=outer)
    assert grown.metadata["reference_target_print"]
    assert "PRINT_EDGE_CONFIRMATION_REQUIRED" in grown.metadata["crop_modes"]["full_print"]["reason_codes"]
    assert grown.rectified_untrimmed.shape[:2] == before.rectified_untrimmed.shape[:2]
    hand = render(inner, source="manual_quad", reference_target_outline=outer)
    assert not hand.metadata.get("reference_target_print")
