"""Compare the two exported detectors through PhoSca's normal scan path."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from app.evaluation.cropping import evaluate_page_crops
from app.pipeline.enhancement import prepare_for_cutout
from app.pipeline.image_ops import load_image, sha256_file
from app.pipeline.protected_regions import detect_protected_regions
from app.pipeline.segmentation import segment_album_page
from validate_yolo_dataset import image_files, parse_yolo_segmentation_line


@dataclass(frozen=True)
class TestPage:
    source: Path
    labels: str
    digest: str


def golden_pages(directory: Path) -> list[TestPage]:
    return [TestPage(image, (directory / "labels" / f"{image.stem}.txt").read_text(encoding="utf-8"), sha256_file(image))
            for image in image_files(directory)]


def _page_errors(settings, original, prepared, protected, truth):
    result = segment_album_page(prepared, settings, source_image=original, protected_regions=protected)
    metadata = result.metadata
    if (metadata.get("onnx_error") or not metadata.get("output_tensors")
            or any((metadata.get(key) or {}).get("error") for key in
                   ("visible_mask_refinement", "source_contour_refinement", "dense_tile_inference", "deskew_inference"))):
        raise ValueError("Detector inference failed during the comparison")
    predictions = []
    for detection in result.detections:
        mask = detection.mask or {}
        points = mask.get("visible_polygon") or mask.get("polygon")
        if points:
            predictions.append([(p["x"], p["y"]) for p in points])
        else:
            b = detection.bounding_box
            predictions.append([(b["x1"], b["y1"]), (b["x2"], b["y1"]), (b["x2"], b["y2"]), (b["x1"], b["y2"])])
    # Inference uses the original resolution. Bound only the metric's rasterization.
    height, width = original.shape[:2]
    scale = min(1, 1024 / max(width, height))
    page = evaluate_page_crops(truth, predictions, width=max(1, round(width * scale)), height=max(1, round(height * scale)),
                               iou_threshold=0.85)
    return {"missed": page.false_negative, "extra": page.false_positive,
            "duplicates": page.duplicates, "serious": page.serious_failures}


def compare_detectors(champion, candidate, cases: list[TestPage]) -> dict:
    if not cases:
        raise ValueError("There are no held-out pages to compare")
    scores = {name: dict.fromkeys(("missed", "extra", "duplicates", "serious"), 0) for name in ("current", "candidate")}
    better = worse = photos = 0
    for case in cases:
        data = case.source.read_bytes()
        if sha256(data).hexdigest() != case.digest:
            raise ValueError("A held-out original changed before evaluation")
        truth = [parse_yolo_segmentation_line(line, class_count=1) for line in case.labels.splitlines() if line.strip()]
        photos += len(truth)
        original = load_image(BytesIO(data))
        prepared, _ = prepare_for_cutout(original)
        protected = detect_protected_regions(original) if champion.enable_protected_region_guard else []
        mistakes = []
        for name, settings in (("current", champion), ("candidate", candidate)):
            errors = _page_errors(settings, original, prepared, protected, truth)
            for key, n in errors.items():
                scores[name][key] += n
            mistakes.append(errors["missed"] + errors["extra"])
        better += mistakes[1] < mistakes[0]
        worse += mistakes[1] > mistakes[0]
    return {**scores, "pages": len(cases), "expected_photos": photos, "better_pages": better, "worse_pages": worse}


def improves_detection(customer: dict, golden: dict) -> bool:
    if golden["expected_photos"] < 1:
        return False
    for result in (customer, golden):
        if any(result["candidate"][key] > n for key, n in result["current"].items()):
            return False
    fewer_errors = any(customer["candidate"][key] < customer["current"][key] for key in ("missed", "extra"))
    return fewer_errors and customer["better_pages"] >= 2 and customer["better_pages"] > customer["worse_pages"]
