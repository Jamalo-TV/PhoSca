from __future__ import annotations

import hashlib
import json

import pytest


def test_packaged_detector_preserves_the_installed_model_override(tmp_path) -> None:
    from app.config import Settings

    installed = tmp_path / "yolov8-seg-album.onnx"
    packaged = tmp_path / "bundled" / installed.name
    packaged.parent.mkdir()
    packaged.write_bytes(b"bundled")
    config = {"DATABASE_URL": "sqlite+aiosqlite://", "REDIS_URL": "redis://localhost"}
    assert Settings(YOLO_MODEL_PATH=installed, **config).yolo_model_path == packaged
    installed.write_bytes(b"locally installed")
    assert Settings(YOLO_MODEL_PATH=installed, **config).yolo_model_path == installed
    custom = tmp_path / "my-model.onnx"
    assert Settings(YOLO_MODEL_PATH=custom, **config).yolo_model_path == custom


@pytest.mark.parametrize("name", ["../layout.onnx", r"..\layout.onnx", "C:/layout.onnx", "layout.json", 7])
def test_layout_refiner_requires_a_local_onnx_basename(name) -> None:
    from app.pipeline.model_registry import layout_refiner_name

    assert layout_refiner_name({"layout_refiner": name}) is None


def test_model_registry_accepts_registered_hash(tmp_path) -> None:
    from app.pipeline.model_registry import verify_model_artifact

    model = tmp_path / "model.onnx"
    model.write_bytes(b"known-model")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"model.onnx": {"sha256": hashlib.sha256(b"known-model").hexdigest(), "license": "Apache-2.0"}}}))

    record = verify_model_artifact(model, manifest)
    assert record["id"] == "model.onnx"


def test_model_registry_rejects_tampered_or_unlicensed_artifact(tmp_path) -> None:
    from app.pipeline.model_registry import ModelArtifactError, verify_model_artifact

    model = tmp_path / "model.onnx"
    model.write_bytes(b"tampered")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"model.onnx": {"sha256": "0" * 64, "license": ""}}}))
    with pytest.raises(ModelArtifactError):
        verify_model_artifact(model, manifest)
