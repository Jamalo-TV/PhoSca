"""Aggregate status shared by the background trainer and the owner's dashboard."""
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from pydantic import BaseModel

from app.build_version import build_version
from app.pipeline.model_registry import artifact_digest


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def write_json(path: Path, data: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with staged.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(path)


class TrainerMonitor:
    def __init__(self, root: Path, target: int):
        self.path = root / "trainer-status.json"
        self.status = {**read_json(self.path), "target": target}

    def update(self, phase: str, **changes) -> None:
        self.status.update(phase=phase, updated_at=timestamp(), **changes)
        write_json(self.path, self.status)

class DetectionErrors(BaseModel):
    missed: int
    extra: int
    duplicates: int
    serious: int


class Comparison(BaseModel):
    current: DetectionErrors
    candidate: DetectionErrors
    expected_photos: int
    pages: int
    better_pages: int
    worse_pages: int


class Comparisons(BaseModel):
    customer: Comparison
    reference: Comparison


class TrainingCounts(BaseModel):
    pages: int
    held_out_pages: int
    outlines: int


class Batch(BaseModel):
    run: str
    decision: str
    current: str
    candidate: str
    training: TrainingCounts
    scores: Comparisons
    started_at: str | None = None
    finished_at: str | None = None


def recent_batches(state: dict) -> list:
    return state.get("recent_batches") or ([state["last_batch"]] if state.get("last_batch") else [])


@lru_cache(maxsize=4)
def _batch_history(path: Path, signature: tuple) -> list:
    return [Batch.model_validate(row).model_dump() for row in recent_batches(read_json(path))[:8]]


def dashboard(settings) -> dict:
    root = settings.auto_model_dir
    status = read_json(root / "trainer-status.json")
    trainer = {key: status.get(key) for key in (
        "phase", "checked_at", "pending", "target", "confirmed", "started_at", "epoch", "epochs",
        "failed_phase", "retry_at", "wait_reason",
    )}
    try:
        beat = (root / "trainer-heartbeat").stat().st_mtime
    except FileNotFoundError:
        beat = None
    trainer["heartbeat_at"] = datetime.fromtimestamp(beat, timezone.utc).isoformat() if beat is not None else None
    trainer["online"] = beat is not None and time.time() - beat < 150
    state = root / "state.json"
    try:
        stat = state.stat()
        history = _batch_history(state, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
    except FileNotFoundError:
        history = []
    try:
        digest = artifact_digest(settings.yolo_model_path)
    except OSError:
        digest = None
    return {"version": build_version(settings.pipeline_version), "trainer": trainer, "batches": history,
            "scanner": {"sha256": digest, "automatic": settings.yolo_model_path.is_relative_to(root)}}
