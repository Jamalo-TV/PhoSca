import cv2
import numpy as np
import pytest

from app.config import Settings
from app.pipeline import segmentation
from app.pipeline.crop_validation import crop_validation_profile, segmentation_matches_crop_profile


def _box(left, top, right, bottom, shape):
    h, w = shape[:2]
    points = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
    return segmentation._make_detection(
        box={}, points=points, confidence=.91, image_width=w, image_height=h,
        settings=Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost"),
        source="yolo_seg_mask", detector_source="yolo_onnx",
    )


def _page(content):
    page = np.full((620, 620, 3), 220, np.uint8)
    anchors = []
    for top in (45, 355):
        for left in (45, 355):
            cv2.rectangle(page, (left, top), (left + 220, top + 220), (85, 103, 120), -1)
            anchors.append(_box(left, top, left + 220, top + 220, page.shape))
    if content != "empty":
        page[267:354, 267:354] = (147, 173, 186)
    if content == "picture":
        y, x = np.indices((75, 75))
        tones = np.uint8(103 + 50 * np.sin(x / 8) + 28 * np.cos(y / 12))
        page[273:348, 273:348] = tones[..., None]
    if content == "caption":
        cv2.putText(page, "PRINT", (269, 315), cv2.FONT_HERSHEY_SIMPLEX, .73, (30, 30, 30), 2)
    return page, anchors


@pytest.mark.parametrize("content", ["empty", "blank_card", "caption"])
def test_layout_without_photographic_evidence_does_not_trigger_zoom(content):
    page, anchors = _page(content)
    result = segmentation._recover_gap_print(page, page, anchors, lambda _: pytest.fail("unnecessary zoom"), None)
    assert result is None


def test_confirmed_gap_measures_the_stock_and_requires_count_review():
    page, anchors = _page("picture")
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")

    def zoom(roi):
        h, w = roi.shape[:2]
        return [_box(w // 2 - 37, h // 2 - 37, w // 2 + 37, h // 2 + 37, roi.shape)]

    assert segmentation._recover_gap_print(page, page, anchors, lambda _: [], settings) is None
    assert segmentation._recover_gap_print(page, page, anchors, lambda roi: zoom(roi) * 2, settings) is None
    found = segmentation._recover_gap_print(page, page, anchors, zoom, settings)
    assert found is not None and found.review_reasons == ["PHOTO_COUNT_UNCERTAIN"]
    corners = segmentation._detection_polygon(found) * 619
    assert np.allclose(corners.min(axis=0), (267, 267), atol=2)
    assert np.allclose(corners.max(axis=0), (353, 353), atol=2)
    occupied = anchors + [_box(276, 276, 344, 344, page.shape)]
    assert segmentation._recover_gap_print(page, page, occupied, lambda _: pytest.fail("duplicate print"), settings) is None


@pytest.mark.parametrize("message", ["zoom failed", ""])
def test_failed_gap_zoom_invalidates_automatic_release_evidence(message):
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    profile = crop_validation_profile(settings)
    metadata = {"validation_profile": profile, "source_contour_refinement": {"revision": profile["source_contour_refinement"]}}
    assert segmentation_matches_crop_profile(settings, metadata)
    assert not segmentation_matches_crop_profile(settings, metadata | {"gap_inference": {"error": message}})
