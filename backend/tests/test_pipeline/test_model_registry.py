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


def test_transformer_calibration_binds_both_artifacts_and_base(tmp_path):
    from app.config import Settings
    from app.pipeline.crop_validation import crop_validation_profile, transformer_run_matches
    from app.pipeline.model_registry import ModelArtifactError, sha256, verify_model_artifact

    base, graph, weights = [tmp_path / name for name in ("base.onnx", "print.onnx", "print.weights")]
    for path in (base, graph, weights):
        path.write_bytes(path.name.encode())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {
        base.name: {"sha256": sha256(base), "license": "test", "transformer_detector": graph.name},
        graph.name: {"sha256": sha256(graph), "license": "test", "external_data_sha256": sha256(weights)},
    }}))
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost",
                        MODEL_MANIFEST_PATH=manifest, YOLO_MODEL_PATH=base, ENABLE_PRECISE_PHOTO_CROPS=True,
                        ENABLE_CLASSICAL_SEGMENTATION_FALLBACK=True, REQUIRE_REGISTERED_MODELS=True)
    profile = crop_validation_profile(settings)
    verified = verify_model_artifact(graph, manifest)
    receipt = {"revision": 2, "base_sha256": sha256(base), "model_sha256": verified["sha256"],
               "external_data_sha256": verified["external_data_sha256"]}
    assert transformer_run_matches(profile, {"transformer_inference": receipt}, sha256(base))
    assert not transformer_run_matches(profile, {}, sha256(base))
    assert not transformer_run_matches(profile, {"transformer_inference": receipt}, "0" * 64)
    weights.write_bytes(b"changed parameters")
    assert not transformer_run_matches(crop_validation_profile(settings), {"transformer_inference": receipt}, sha256(base))
    with pytest.raises(ModelArtifactError, match="external weights"):
        verify_model_artifact(graph, manifest)


def test_two_registered_detectors_bind_the_selected_source_mode():
    from app.pipeline.crop_validation import transformer_run_matches

    base = "a" * 64
    mono = {"model_sha256": "1" * 64, "external_data_sha256": "2" * 64}
    color = {"model_sha256": "3" * 64, "external_data_sha256": "4" * 64}
    profile = {"transformer_inference": {"revision": 3, **mono, "color": color}}

    def accepts(revision, pair, **extra):
        route = {"revision": revision, "base_sha256": base, **pair, **extra}
        return transformer_run_matches(profile, {"transformer_inference": route}, base)

    assert accepts(3, color, source_mode="color", outline_inference=mono)
    assert not accepts(3, color, source_mode="color")
    assert not accepts(3, color, source_mode="color", outline_inference=color)
    assert accepts(3, mono, source_mode="monochrome")
    assert accepts(2, mono)
    assert not accepts(3, color, source_mode="monochrome")
    assert not accepts(3, mono, source_mode="color")
    assert not accepts(3, mono)
    assert not accepts(2, color)
    receipt = {"views": 1, "replaced": True, **color}
    assert not accepts(4, mono, source_mode="monochrome", page_view_inference=receipt)
    profile["transformer_inference"]["revision"] = 4
    assert accepts(4, mono, source_mode="monochrome", page_view_inference=receipt)
    assert accepts(4, mono, source_mode="monochrome", page_view_inference={"views": 0, "replaced": False})
    assert not accepts(4, mono, source_mode="monochrome", page_view_inference=receipt | mono)
    assert not accepts(4, mono, source_mode="monochrome", page_view_inference=receipt | {"views": 0})
    assert not accepts(4, mono, source_mode="monochrome", page_view_inference=receipt | {"error": "failed"})
    assert not accepts(3, mono, source_mode="monochrome", page_view_inference=receipt)
    assert not accepts(2, mono, page_view_inference=receipt)


def test_monochrome_paper_tint_and_color_photos_select_separate_detectors():
    import numpy as np
    from app.pipeline.rf_detr import has_scene_color

    gray = np.tile(np.arange(256, dtype=np.uint8), (128, 1))
    scan = np.stack((gray // 2, gray // 2 + 8, gray // 2 + 16), axis=2)
    assert not has_scene_color(scan)
    scan[32:96, 40:160] = [170, 80, 35]
    assert has_scene_color(scan)
