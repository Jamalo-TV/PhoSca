"""Run consented segmentation batches and publish only a measured improvement."""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256 as hash_bytes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from uuid import uuid4

from filelock import FileLock, Timeout

from customer_training import ConfirmedPage, confirmation_counts, current_confirmations, customer_dataset
from detection_comparison import TestPage, compare_detectors, golden_pages, improves_detection
from train_segmentation_model import parse_args as training_args, train_and_export
from validate_yolo_dataset import validate_dataset
from app.config import configured_settings
from app.pipeline.confidence import load_confidence_calibration
from app.pipeline.crop_validation import crop_validation_evidence, detector_calibration_profile
from app.pipeline.model_registry import active_detector, load_model_manifest, sha256, verify_model_artifact
from app.services.trainer_monitor import TrainerMonitor, recent_batches, timestamp, write_json


def read_state(root: Path) -> dict:
    try:
        state = json.loads((root / "state.json").read_bytes())
    except FileNotFoundError:
        return {"version": 1, "active": None, "seen": {}}
    if state.get("version") != 1 or not isinstance(state.get("seen"), dict) or "active" not in state:
        raise ValueError("Unreadable automatic training state")
    return state


def write_state(root: Path, state: dict) -> None:
    write_json(root / "state.json", state)


def holdout_pages(samples: list[ConfirmedPage], seen: dict) -> set[str]:
    """Keep historic roles fixed, including when a page is uploaded again."""
    held = {p.digest for p in samples if seen.get(p.digest, {}).get("holdout")}
    trained_albums = {row["album"] for row in seen.values() if not row["holdout"]}
    test_albums = {row["album"] for row in seen.values() if row["holdout"]} - trained_albums
    groups = defaultdict(list)
    for page in samples:
        if page.digest not in seen:
            groups[page.album].append(page.digest)
    changed = {p.digest for p in samples if seen.get(p.digest, {}).get("label") != p.label_hash}
    incoming = sum(map(len, groups.values()))
    target = max(2, math.ceil(len(samples) / 5), len(held) + math.ceil(incoming / 5))
    for album in sorted(groups, key=lambda a: (a not in test_albums, abs(len(groups[a]) - max(0, target - len(held))), a)):
        group = groups[album]
        if len(held) >= target and album not in test_albums:
            break
        if (album not in trained_albums and len(held) + len(group) <= len(samples) // 2
                and changed.difference(held, group)):
            held.update(group)
    # One large album can still supply unseen pages and leave pages for training.
    fresh = sorted(p.digest for p in samples if p.digest not in seen and p.digest not in held)
    remaining_changes = len(changed - held)
    held.update(fresh[:max(0, min(target - len(held), remaining_changes - 1))])
    return held


def seed_checkpoint(settings, base_hash: str, requested: Path | None) -> Path:
    if requested is not None:
        if not requested.is_file():
            raise FileNotFoundError("Requested local training checkpoint is missing")
        return requested
    model = settings.yolo_model_path
    registry_dir = settings.model_manifest_path.parent
    if model == registry_dir / "bundled" / "yolov8-seg-album.onnx":
        model = registry_dir / model.name
    receipt = model.with_suffix(".training.json")
    if receipt.is_file():
        record = json.loads(receipt.read_bytes())
        if record.get("onnx_sha256") == base_hash and record.get("best_checkpoint"):
            path = Path(record["best_checkpoint"]).resolve()
            if path.is_relative_to(Path("runs").resolve()) and path.is_file():
                return path
    for path in (model.parent / "yolo11n-seg.pt", Path("yolo11n-seg.pt")):
        if path.is_file():
            return path
    raise FileNotFoundError("Local segmentation training checkpoint is missing")


def has_calibration(settings) -> bool:
    try:
        load_confidence_calibration(settings.segmentation_calibration_path, detector_calibration_profile(settings))
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def register_candidate(current, path: Path, size: int):
    records = load_model_manifest(current.model_manifest_path)
    digest = sha256(path)
    records[path.name] = {"sha256": digest, "license": records[current.yolo_model_path.name]["license"],
                          "input": {"layout": "NCHW", "width": size, "height": size},
                          "training": "consented customer corrections"}
    manifest = path.with_name("manifest.json")
    manifest.write_text(json.dumps({"models": records}, indent=2, sort_keys=True), encoding="utf-8")
    verify_model_artifact(path, manifest)
    return current.model_copy(update={"yolo_model_path": path, "model_manifest_path": manifest}), digest


def publish_files(root: Path, candidate, digest: str) -> None:
    target = root / digest
    if not target.exists():
        with TemporaryDirectory(dir=root) as temporary:
            staged = Path(temporary) / "release"
            staged.mkdir()
            shutil.copyfile(candidate.yolo_model_path, staged / candidate.yolo_model_path.name)
            shutil.copyfile(candidate.model_manifest_path, staged / "manifest.json")
            if verify_model_artifact(staged / candidate.yolo_model_path.name, staged / "manifest.json")["sha256"] != digest:
                raise ValueError("Candidate changed during publication")
            staged.rename(target)
    if (sha256(target / "manifest.json") != sha256(candidate.model_manifest_path)
            or verify_model_artifact(target / candidate.yolo_model_path.name, target / "manifest.json")["sha256"] != digest):
        raise ValueError("An existing release does not match the evaluated candidate")


def run_batch(options, config, state: dict) -> str:
    monitor = TrainerMonitor(config.auto_model_dir, options.min_pages)
    monitor.update("checking", started_at=None, epoch=None, epochs=None, wait_reason=None, failed_phase=None, retry_at=None)
    try:
        return process_batch(options, config, state, monitor)
    except (Exception, SystemExit):
        monitor.update("error", failed_phase=monitor.status["phase"])
        raise


def check_queue(monitor: TrainerMonitor, seen: dict):
    identities, pending, confirmed = asyncio.run(confirmation_counts(seen))
    monitor.status.update(checked_at=timestamp(), pending=pending, confirmed=confirmed)
    return identities, pending


def process_batch(options, config, state: dict, monitor: TrainerMonitor) -> str:
    seen = state["seen"]
    identities, pending = check_queue(monitor, seen)
    if pending < options.min_pages:
        monitor.update("waiting")
        return f"Waiting for corrections ({pending}/{options.min_pages} new pages)."
    approval_key = hash_bytes(json.dumps(sorted(identities), default=str).encode()).hexdigest()
    deferred = state.get("deferred", {})
    if deferred.get("approvals") == approval_key and time.time() < deferred.get("retry_at", 0):
        monitor.update("waiting", pending=deferred.get("pending", pending), wait_reason=deferred.get("wait_reason", "usable"))
        return deferred["reason"]

    def defer(reason, count, wait_reason):
        # New approvals wake the next poll. Also retry if missing files are restored.
        state["deferred"] = {"approvals": approval_key, "retry_at": time.time() + 3600, "reason": reason,
                             "pending": count, "wait_reason": wait_reason}
        write_state(config.auto_model_dir, state)
        monitor.update("waiting", pending=count, wait_reason=wait_reason, started_at=None)
        return reason

    started_at = timestamp()
    monitor.update("preparing", started_at=started_at)
    validation = validate_dataset(options.data, golden_dir=options.golden_dir)
    if not validation.valid or not validation.golden_images:
        raise ValueError("The labeled training and held-out reference datasets must be available")
    samples = []
    with customer_dataset(options.data, options.golden_dir, samples) as (yaml, counts):
        changed = {p.digest for p in samples if seen.get(p.digest, {}).get("label") != p.label_hash}
        if len(changed) < options.min_pages:
            # A refresh or re-upload of identical labels must never trigger a training run.
            for p in samples:
                if p.digest in seen and p.digest not in changed:
                    seen[p.digest]["revision"] = p.revision
            return defer(f"Waiting for usable corrections ({len(changed)}/{options.min_pages} distinct changes).",
                         len(changed), "usable")
        held = holdout_pages(samples, seen)
        if len(held) < max(2, math.ceil(options.min_pages / 5)) or not changed - held:
            return defer("Waiting for separate training and comparison examples.", len(changed), "split")
        blind = []
        for p in samples:
            if p.digest in held:
                label = yaml.parent / "labels/train" / f"{p.stem}.txt"
                blind.append(TestPage(p.source, label.read_text(encoding="utf-8"), p.digest))
                label.unlink()
                (yaml.parent / "images/train" / f"{p.stem}.jpg").unlink()

        reference_pages = golden_pages(options.golden_dir)
        current = active_detector(config)
        incumbent = verify_model_artifact(current.yolo_model_path, current.model_manifest_path)
        base_hash = sha256(config.yolo_model_path)
        base_manifest = sha256(config.model_manifest_path)
        args = training_args([])
        args.project = options.project.resolve()
        args.name = "auto-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        job = args.project / args.name
        args.data, args.epochs, args.patience, args.batch = options.data, options.epochs, 8, 2
        args.base_model = str(seed_checkpoint(config, base_hash, options.base_model))
        args.imgsz = int((incumbent.get("input") or {}).get("width", 1024))
        args.export = job / "candidate" / config.yolo_model_path.name
        stats = {**counts, "pages": len(samples) - len(blind), "held_out_pages": len(blind),
                 "outlines": counts["outlines"] - sum(len(p.labels.splitlines()) for p in blind)}
        print(f"Training on {stats['pages']} shared pages. Comparing on {len(blind)} held-out pages and the reference set.", flush=True)
        monitor.update("training", pending=len(changed), epochs=args.epochs)
        train_and_export(args, yaml, stats, on_epoch=lambda epoch: monitor.update("training", epoch=epoch))
        monitor.update("evaluating")
        candidate, digest = register_candidate(current, args.export, args.imgsz)
        scores = {"customer": compare_detectors(current, candidate, blind),
                  "reference": compare_detectors(current, candidate, reference_pages)}
        decision = "promoted" if improves_detection(scores["customer"], scores["reference"]) else "kept_current"
        if decision == "promoted" and (
            (has_calibration(current) and not has_calibration(candidate))
            or (crop_validation_evidence(current, incumbent["sha256"]) and not crop_validation_evidence(candidate, digest))
        ):
            decision = "kept_current_evidence"

        captured = {(p.id, p.digest, p.revision, p.consent) for p in samples}
        if asyncio.run(current_confirmations(verify_ids={p.id for p in samples})) != captured:
            decision = "discarded_changed_corrections"
        latest = active_detector(config)
        if (read_state(config.auto_model_dir)["active"] != state["active"] or sha256(config.yolo_model_path) != base_hash
                or sha256(config.model_manifest_path) != base_manifest
                or verify_model_artifact(latest.yolo_model_path, latest.model_manifest_path)["sha256"] != incumbent["sha256"]):
            decision = "discarded_changed_incumbent"
        report = {"decision": decision, "run": args.name, "started_at": started_at, "finished_at": timestamp(), "current": incumbent["sha256"],
                  "candidate": digest, "training": stats, "scores": scores}
        (job / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if decision == "promoted":
            monitor.update("publishing")
            publish_files(config.auto_model_dir, candidate, digest)
            state["active"] = {"sha256": digest, "base_sha256": base_hash, "base_manifest": base_manifest,
                               "manifest_sha256": sha256(candidate.model_manifest_path)}
        if decision.startswith("discarded"):
            # An external change can invalidate this run. Preserve the newer release and its ledger.
            state = read_state(config.auto_model_dir)
        else:
            seen.update({p.digest: {"label": p.label_hash, "revision": p.revision, "album": p.album, "holdout": p.digest in held}
                         for p in samples})
            state.pop("deferred", None)
        state["recent_batches"] = [report, *recent_batches(state)][:8]
        if not decision.startswith("discarded"):
            state["last_batch"] = report
        # Activating the release and consuming the batch are one atomic operation.
        write_state(config.auto_model_dir, state)
        _, remaining = check_queue(monitor, state["seen"])
        monitor.update("queued" if remaining >= options.min_pages else "waiting", started_at=None, epoch=None, epochs=None)
        return decision


def heartbeat(root: Path):
    while True:
        (root / "trainer-heartbeat").touch()
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--min-pages", type=int, default=os.getenv("AUTO_TRAIN_MIN_PAGES", "20"))
    parser.add_argument("--data", type=Path, default=Path("data/data.yaml"))
    parser.add_argument("--golden-dir", type=Path, default=Path("data/golden_fixtures"))
    parser.add_argument("--project", type=Path, default=Path("runs/phosca-segmentation"))
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    options = parser.parse_args()
    if options.min_pages < 5 or options.epochs < 1:
        parser.error("A batch needs at least five pages and one training epoch.")
    config = configured_settings()
    root = config.auto_model_dir
    root.mkdir(parents=True, exist_ok=True)
    if options.once:
        try:
            with FileLock(root / "training.lock", timeout=0):
                Thread(target=heartbeat, args=(root,), daemon=True).start()
                print(run_batch(options, config, read_state(root)), flush=True)
        except Timeout:
            print("Another automatic trainer is checking this installation.", flush=True)
        return
    delay = 60
    Thread(target=heartbeat, args=(root,), daemon=True).start()
    while True:
        # Release Torch and ONNX memory completely between background batches.
        result = subprocess.run([sys.executable, __file__, "--once", *sys.argv[1:]])
        delay = 60 if result.returncode == 0 else min(delay * 2, 3600)
        if result.returncode:
            try:
                with FileLock(root / "training.lock", timeout=0):
                    monitor = TrainerMonitor(root, options.min_pages)
                    stage = monitor.status.get("failed_phase") or monitor.status.get("phase") or "checking"
                    retry = datetime.now(timezone.utc) + timedelta(seconds=delay)
                    monitor.update("error", failed_phase=stage, retry_at=retry.isoformat())
            except Timeout:
                pass
        time.sleep(delay)


if __name__ == "__main__":
    main()
