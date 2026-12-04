"""Local, hash-verified model artifact contract.

Runtime downloads make a visual pipeline non-reproducible.  A deployment can
opt into a model only when its local file is described by this manifest.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.config import Settings


class ModelArtifactError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise ModelArtifactError(f"model manifest missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactError(f"invalid model manifest: {path}") from exc
    models = payload.get("models", payload)
    if not isinstance(models, dict):
        raise ModelArtifactError("model manifest must contain a models object")
    return models


def verify_model_artifact(model_path: Path, manifest_path: Path, *, model_id: str | None = None) -> dict[str, Any]:
    if not model_path.is_file():
        raise ModelArtifactError(f"model artifact missing: {model_path}")
    models = load_model_manifest(manifest_path)
    identifier = model_id or model_path.name
    record = models.get(identifier)
    if not isinstance(record, dict):
        raise ModelArtifactError(f"model artifact is not registered: {identifier}")
    expected_hash = record.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ModelArtifactError(f"model artifact lacks a SHA-256: {identifier}")
    actual_hash = sha256(model_path)
    if actual_hash.lower() != expected_hash.lower():
        raise ModelArtifactError(f"model artifact hash mismatch: {identifier}")
    if not record.get("license"):
        raise ModelArtifactError(f"model artifact lacks license metadata: {identifier}")
    verified = {"id": identifier, "sha256": actual_hash, "license": record["license"], "input": record.get("input")}
    for field in ("layout_refiner", "transformer_detector", "color_transformer_detector"):
        companion = layout_refiner_name(record, field)
        if companion and companion != identifier:
            verified[field] = companion
    if "external_data_sha256" in record:
        shard = model_path.with_suffix(".weights")
        if not shard.is_file() or sha256(shard) != record["external_data_sha256"]:
            raise ModelArtifactError(f"external weights missing or hash mismatch: {shard.name}")
        verified["external_data_sha256"] = record["external_data_sha256"]
    return verified


def layout_refiner_name(record: dict, field: str = "layout_refiner") -> str | None:
    name = record.get(field)
    return name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.onnx", name) else None


def _signature(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=8)
def _digest(path: Path, signature: tuple) -> str:
    return sha256(path)


def artifact_digest(path: Path) -> str:
    return _digest(path, _signature(path))


@lru_cache(maxsize=4)
def _release_record(path: Path, signature: tuple) -> dict | None:
    return json.loads(path.read_bytes())["active"]


def active_detector(settings: "Settings") -> "Settings":
    """Resolve one immutable, verified detector for the lifetime of this scan."""
    state = settings.auto_model_dir / "state.json"
    try:
        record = _release_record(state, _signature(state))
        if not record:
            return settings
        digest = record["sha256"]
        if (not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef")
                or record["base_sha256"] != artifact_digest(settings.yolo_model_path)
                or record["base_manifest"] != artifact_digest(settings.model_manifest_path)):
            return settings
        model = settings.auto_model_dir / digest / settings.yolo_model_path.name
        manifest = model.with_name("manifest.json")
        if (artifact_digest(manifest) != record["manifest_sha256"] or artifact_digest(model) != digest):
            return settings
        return settings.model_copy(update={"yolo_model_path": model, "model_manifest_path": manifest})
    except (OSError, ValueError, KeyError, TypeError):
        return settings
