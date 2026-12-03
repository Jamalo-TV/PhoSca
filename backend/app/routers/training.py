from __future__ import annotations

import json
import math
import os
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.core.auth import require_admin_principal
from app.pipeline.image_ops import load_image, save_png
from app.pipeline.segmentation import segment_album_page
from app.utils.file_security import read_and_validate_upload, validate_original_filename


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
REPO_ROOT = Path(__file__).resolve().parents[2]
if not (REPO_ROOT / "scripts").is_dir():
    REPO_ROOT = REPO_ROOT.parent

router = APIRouter(
    prefix="/api/v1/training/segmentation",
    tags=["training"],
    dependencies=[Depends(require_admin_principal)],
)


class TrainingPoint(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class TrainingPolygon(BaseModel):
    points: list[TrainingPoint] = Field(min_length=4)
    source: str | None = None
    confidence: float | None = None


class TrainingLabelPayload(BaseModel):
    polygons: list[TrainingPolygon] = Field(default_factory=list)


def _workspace(settings: Settings) -> Path:
    path = settings.segmentation_training_workspace
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    for name in ("images", "labels", "exports"):
        (path / name).mkdir(parents=True, exist_ok=True)
    return path


def _image_dir(settings: Settings) -> Path:
    return _workspace(settings) / "images"


def _label_dir(settings: Settings) -> Path:
    return _workspace(settings) / "labels"


def _safe_image_path(filename: str, settings: Settings) -> Path:
    clean = validate_original_filename(filename)
    path = _image_dir(settings) / clean
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported image extension.")
    try:
        path.resolve().relative_to(_image_dir(settings).resolve())
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image path.") from exc
    return path


def _label_path_for_image(image_path: Path, settings: Settings) -> Path:
    return _label_dir(settings) / f"{image_path.stem}.txt"


def _image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                return height, width
            return width, height
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, None


def _image_record(path: Path, settings: Settings) -> dict:
    width, height = _image_size(path)
    label_path = _label_path_for_image(path, settings)
    polygons = _read_yolo_label(label_path) if label_path.exists() else []
    return {
        "name": path.name,
        "url": f"/api/v1/training/segmentation/images/{quote(path.name, safe='')}",
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
        "labels": len(polygons),
        "has_label": label_path.exists(),
    }


def _image_files(settings: Settings) -> list[Path]:
    image_dir = _image_dir(settings)
    return sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def _read_detection_suggestions(path: Path, settings: Settings) -> list[dict] | None:
    export = _workspace(settings) / "exports" / "detection_suggestions.json"
    try:
        entries = json.loads(export.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    draft = entries.get(path.name) if isinstance(entries, dict) else None
    if not isinstance(draft, dict):
        return None
    stamp = path.stat()
    if draft.get("mtime_ns") != stamp.st_mtime_ns or draft.get("bytes") != stamp.st_size:
        return None
    polygons = draft.get("polygons")
    return polygons if isinstance(polygons, list) else None


def _unique_upload_path(original_filename: str, extension: str, settings: Settings) -> Path:
    clean = validate_original_filename(original_filename)
    stem = Path(clean).stem[:180] or "album-page"
    candidate = _image_dir(settings) / f"{stem}{extension}"
    index = 2
    existing_stems = {path.stem.casefold() for path in _image_files(settings)}
    while candidate.stem.casefold() in existing_stems:
        candidate = _image_dir(settings) / f"{stem}-{index}{extension}"
        index += 1
    return candidate


def _polygon_area(points: list[TrainingPoint]) -> float:
    area = 0.0
    for index, point in enumerate(points):
        other = points[(index + 1) % len(points)]
        area += point.x * other.y - other.x * point.y
    return abs(area) / 2.0


def _validate_polygon(points: list[TrainingPoint]) -> None:
    if len(points) < 4:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Each polygon needs at least four points.")
    if any(not math.isfinite(point.x) or not math.isfinite(point.y) for point in points):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Polygon coordinates must be finite.")
    if _polygon_area(points) < 1e-5:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Polygon area is too small.")


def _read_yolo_label(path: Path) -> list[dict]:
    polygons: list[dict] = []
    if not path.exists():
        return polygons
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 9:
            continue
        coords = [float(value) for value in parts[1:]]
        points = [{"x": coords[index], "y": coords[index + 1]} for index in range(0, len(coords), 2)]
        polygons.append({"points": points, "source": "manual_yolo"})
    return polygons


def _write_yolo_label(path: Path, polygons: list[TrainingPolygon]) -> None:
    lines: list[str] = []
    for polygon in polygons:
        _validate_polygon(polygon.points)
        coords = " ".join(f"{point.x:.6f} {point.y:.6f}" for point in polygon.points)
        lines.append(f"0 {coords}")
    if lines:
        # Write beside the target and replace it only after the complete file
        # has been flushed.  A browser save can therefore never leave a
        # truncated YOLO label behind after an interrupted write.
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                temporary.write("\n".join(lines) + "\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            Path(temporary_name).replace(path)
        finally:
            if temporary_name:
                Path(temporary_name).unlink(missing_ok=True)
    elif path.exists():
        path.unlink()


@router.get("")
async def list_training_images(settings: Settings = Depends(get_settings)) -> dict:
    workspace = _workspace(settings)
    images = [_image_record(path, settings) for path in _image_files(settings)]
    return {
        "workspace": str(workspace),
        "images_dir": str(workspace / "images"),
        "labels_dir": str(workspace / "labels"),
        "exports_dir": str(workspace / "exports"),
        "images": images,
    }


@router.post("/images", status_code=status.HTTP_201_CREATED)
async def upload_training_images(
    files: list[UploadFile] | None = File(default=None),
    file: list[UploadFile] | None = File(default=None),
    settings: Settings = Depends(get_settings),
) -> dict:
    uploads = (files or []) + (file or [])
    if not uploads:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one file is required.")

    request_size = 0
    saved: list[dict] = []
    for upload in uploads:
        validated, request_size = await read_and_validate_upload(
            upload,
            max_file_size=settings.max_upload_size,
            max_request_size=settings.max_request_size,
            current_request_size=request_size,
            max_image_pixels=settings.max_image_pixels,
            max_image_frames=settings.max_image_frames,
        )
        if validated.extension in IMAGE_EXTENSIONS:
            target = _unique_upload_path(validated.original_filename, validated.extension, settings)
            target.write_bytes(validated.content)
        else:
            target = _unique_upload_path(validated.original_filename, ".png", settings)
            save_png(target, load_image(BytesIO(validated.content), extension=validated.extension))
        saved.append(_image_record(target, settings))
    return {"images": saved}


@router.get("/images/{filename}")
async def get_training_image(filename: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    path = _safe_image_path(filename, settings)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    return FileResponse(
        path,
        media_type=IMAGE_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"),
        filename=path.name,
        content_disposition_type="inline",
    )


@router.delete("/images/{filename}")
async def delete_training_image(filename: str, settings: Settings = Depends(get_settings)) -> dict:
    path = _safe_image_path(filename, settings)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    label_path = _label_path_for_image(path, settings)
    path.unlink()
    if label_path.exists():
        label_path.unlink()
    return {"deleted": path.name}


@router.get("/images/{filename}/labels")
async def get_training_labels(filename: str, settings: Settings = Depends(get_settings)) -> dict:
    image_path = _safe_image_path(filename, settings)
    if not image_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    label_path = _label_path_for_image(image_path, settings)
    image = _image_record(image_path, settings)
    payload = {"image": image, "polygons": _read_yolo_label(label_path)}
    if not image["has_label"]:
        suggestions = _read_detection_suggestions(image_path, settings)
        if suggestions is not None:
            payload["suggestions"] = suggestions
    return payload


@router.put("/images/{filename}/labels")
async def save_training_labels(filename: str, payload: TrainingLabelPayload, settings: Settings = Depends(get_settings)) -> dict:
    image_path = _safe_image_path(filename, settings)
    if not image_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    label_path = _label_path_for_image(image_path, settings)
    _write_yolo_label(label_path, payload.polygons)
    return {"image": _image_record(image_path, settings), "polygons": _read_yolo_label(label_path)}


@router.post("/images/{filename}/detect")
async def detect_training_labels(filename: str, settings: Settings = Depends(get_settings)) -> dict:
    image_path = _safe_image_path(filename, settings)
    if not image_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    try:
        image = load_image(image_path)
    except (ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Image could not be read.") from exc
    result = segment_album_page(image, settings)
    polygons = [
        {
            "points": detection.mask["polygon"],
            "source": detection.mask.get("source", "classical_hybrid_quad"),
            "confidence": detection.confidence,
        }
        for detection in result.detections
    ]
    return {"image": _image_record(image_path, settings), "polygons": polygons, "metadata": result.metadata}


@router.post("/prepare")
async def prepare_training_dataset(settings: Settings = Depends(get_settings)) -> dict:
    workspace = _workspace(settings)
    saved_count = sum(_label_path_for_image(image, settings).is_file() for image in _image_files(settings))
    if saved_count < 2:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Save labels for at least two pages before preparing the dataset.")
    scripts_dir = REPO_ROOT / "scripts"
    import sys

    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from prepare_yolo_dataset import prepare_dataset
    from validate_yolo_dataset import validate_dataset

    export = workspace / "exports" / "dataset"
    dataset = export / "yolo_dataset"
    golden = export / "golden_fixtures"
    data_yaml = dataset / "data.yaml"
    manifest = prepare_dataset(
        source_images=workspace / "images",
        source_labels=workspace / "labels",
        output_dataset=dataset,
        golden_dir=golden,
        seed=42,
        val_count=max(1, min(5, saved_count // 5)),
        golden_count=min(10, saved_count // 5),
        require_labels=True,
        reviewed_only=True,
        data_yaml=data_yaml,
    )
    report = validate_dataset(data_yaml, root=dataset, golden_dir=golden)
    return {"manifest": manifest.__dict__, "validation": report.as_dict()}
