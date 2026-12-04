from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from app.pipeline.rf_detr import _model_pixels, infer_print_masks


def test_rf_detr_stretches_rgb_and_decodes_foreground_mask_in_source_coordinates():
    image = np.full((60, 240, 3), [15, 25, 75], dtype=np.uint8)
    image[:, 120:] = [95, 100, 110]
    logits = np.full((1, 100, 2), -20, np.float32)
    logits[0, 8] = [2., 15.]
    logits[0, 12] = [-20., 15.]  # A high logit outside the trained class must not release a print.
    logits[0, 5, 0] = 0.
    masks = np.full((1, 100, 120, 120), -1., np.float32)
    masks[0, 8, 30:90, 30:90] = .1
    masks[0, 8, 2:5, 2:5] = 1.
    session = Mock()
    session.run.return_value = logits, masks

    detections = infer_print_masks(session, image, .5)
    assert len(detections) == 1
    score, polygon = detections[0]
    assert score == pytest.approx(1 / (1 + np.exp(-2.)))
    assert cv2.boundingRect(polygon) == (61, 15, 118, 30)
    names, inputs = session.run.call_args.args
    assert names == ["labels", "masks"]
    tensor = inputs["input"]
    assert tensor.shape == (1, 3, 480, 480)
    assert tensor.dtype == np.float32
    mean, std = np.array([.485, .456, .406]), np.array([.229, .224, .225])
    np.testing.assert_allclose(tensor[0, :, 0, 0], (np.array([75, 25, 15]) / 255 - mean) / std, atol=1e-6)
    np.testing.assert_allclose(tensor[0, :, -1, -1], (np.array([110, 100, 95]) / 255 - mean) / std, atol=1e-6)


def test_rf_detr_rejects_incompatible_outputs():
    session = Mock()
    session.run.return_value = np.zeros((1, 100, 80)), np.zeros((1, 100, 4, 4))
    with pytest.raises(ValueError, match="output shape"):
        infer_print_masks(session, np.zeros((20, 40, 3), np.uint8), .5)


def test_large_scan_resizes_without_casting_the_entire_scan_to_float():
    image = np.random.default_rng(81).integers(0, 256, (2301, 3501, 3), dtype=np.uint8)
    reference = cv2.resize(image.astype(np.float32), (480, 480), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_allclose(_model_pixels(image, 480), reference, atol=5e-5, rtol=0)
