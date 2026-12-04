import cv2
import numpy as np

from app.pipeline.source_footprint import measure_source_footprint


def test_sustained_material_edge_must_coincide_with_all_four_saved_edges():
    image = np.full((201, 301, 3), (90, 145, 60), np.uint8)
    image[40:161, 70:231] = 226
    image[48:153, 78:223] = (123, 80, 92)
    corners = [(70, 40), (230, 40), (230, 160), (70, 160)]

    def measure(corners):
        mode = {"warp_quad": [{"x": x / 300, "y": y / 200} for x, y in corners],
                "shape": {"width": 161, "height": 121}, "page_to_output": [[1, 0, -70], [0, 1, -40], [0, 0, 1]]}
        return measure_source_footprint(image, mode, "a" * 64, "b" * 64)

    assert measure(corners)["chromatic_backing"]
    for moved in ([(74, 40), (230, 40), (230, 160), (74, 160)], corners[::-1], corners[:2]):
        assert measure(moved) is None
    # The print and backing are indistinguishable at the left. Three strong edges cannot certify it.
    image[40:161, :70] = 226
    assert measure(corners) is None
