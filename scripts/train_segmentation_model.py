from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

from validate_yolo_dataset import validate_dataset


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export PhoSca's one-class photo segmentation model.")
    parser.add_argument("--data", type=Path, default=Path("data/data.yaml"), help="Ultralytics dataset YAML with polygon labels.")
    parser.add_argument("--golden-dir", type=Path, default=Path("data/golden_fixtures"), help="Held-out examples to check for leakage.")
    local_seed = Path("yolo11n-seg.pt")
    if not local_seed.is_file() and Path("models/yolo11n-seg.pt").is_file():
        local_seed = Path("models/yolo11n-seg.pt")
    parser.add_argument("--base-model", default=str(local_seed), help="YOLO segmentation checkpoint to fine-tune.")
    parser.add_argument("--project", type=Path, default=Path("runs/phosca-segmentation"), help="Training output directory.")
    parser.add_argument("--name", default="photo-seg", help="Run name inside --project.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Ultralytics device string, e.g. 0, cpu, or mps.")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--export", type=Path, help="Destination ONNX path. Customer batches default to a candidate in the run directory.")
    parser.add_argument("--customer-corrections", action="store_true", help="Train with currently opted-in, confirmed page corrections from this installation.")
    parser.add_argument("--skip-train", action="store_true", help="Export an existing --weights checkpoint instead of training.")
    parser.add_argument("--weights", type=Path, default=None, help="Existing .pt checkpoint for --skip-train exports.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise SystemExit(f"Dataset YAML not found: {args.data}")
    dataset_report = validate_dataset(args.data, golden_dir=args.golden_dir)
    if not dataset_report.valid:
        raise SystemExit("YOLO dataset is not trainable yet. Run scripts/validate_yolo_dataset.py for details.")

    if args.customer_corrections:
        from customer_training import customer_dataset

        if args.skip_train or not Path(args.base_model).is_file():
            raise SystemExit("Customer batches require training and a local --base-model checkpoint.")
        batch = customer_dataset(args.data, args.golden_dir)
    else:
        batch = nullcontext((args.data, None))
    with batch as (data, corrections):
        if corrections is not None:
            print(f"Confirmed customer training pages: {corrections['pages']}, outlines: {corrections['outlines']}.", flush=True)
            if not corrections["pages"]:
                print("There are no eligible corrections for this batch.")
                return
        train_and_export(args, data, corrections)


def train_and_export(args: argparse.Namespace, data: Path, corrections: dict | None, *, on_epoch=None) -> dict:
    if corrections is not None:
        config = data.parent / ".yolo"
        config.mkdir(exist_ok=True)
        os.environ.update(YOLO_CONFIG_DIR=str(config), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        os.environ.pop("ULTRALYTICS_API_KEY", None)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is required for training. Install it with: pip install ultralytics") from exc

    if corrections is not None:
        from ultralytics import settings

        integrations = ("sync", "hub", "platform", "clearml", "comet", "dvc", "mlflow", "neptune", "raytune", "tensorboard", "wandb")
        settings.update({key: False for key in integrations if key in settings})
    if args.skip_train:
        if args.weights is None or not args.weights.exists():
            raise SystemExit("--skip-train requires --weights pointing to an existing .pt checkpoint")
        model = YOLO(str(args.weights))
        train_result = {"skipped": True, "weights": str(args.weights)}
        export_model = model
    else:
        model = YOLO(args.base_model)
        if on_epoch:
            model.add_callback("on_train_epoch_start", lambda trainer: on_epoch(trainer.epoch + 1))
        train_result = model.train(
            data=str(data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            project=str(args.project),
            name=args.name,
            patience=args.patience,
            device=args.device,
            task="segment",
            plots=corrections is None,
        )
        # Ultralytics may normalize a relative --project path beneath its
        # task-specific run directory.  The returned save_dir is the only
        # authoritative location of the checkpoint for this invocation.
        save_dir = Path(getattr(train_result, "save_dir", args.project / args.name))
        best_weights = save_dir / "weights" / "best.pt"
        export_model = YOLO(str(best_weights)) if best_weights.exists() else model
        if corrections is not None and args.export is None:
            args.export = save_dir / "weights" / "candidate.onnx"

    args.export = args.export or Path("models/yolov8-seg-album.onnx")
    args.export.parent.mkdir(parents=True, exist_ok=True)
    export_result = export_model.export(format="onnx", imgsz=args.imgsz, dynamic=True, simplify=True)
    exported = Path(str(export_result))
    if exported.resolve() != args.export.resolve():
        args.export.write_bytes(exported.read_bytes())

    metric_keys = (
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "metrics/precision(M)",
        "metrics/recall(M)",
        "metrics/mAP50(M)",
        "metrics/mAP50-95(M)",
        "fitness",
    )
    result_metrics = getattr(train_result, "results_dict", {})
    metrics = {
        key: float(result_metrics[key])
        for key in metric_keys
        if isinstance(result_metrics, dict) and key in result_metrics
    }
    report = {
        "data": str(args.data),
        "base_model": args.base_model,
        "training": {"skipped": args.skip_train, "metrics": metrics},
        "export_weights": str(getattr(export_model, "ckpt_path", "") or args.weights or "in_memory_model"),
        "onnx_export": str(args.export),
        "imgsz": args.imgsz,
    }
    report_path = args.export.with_suffix(".training.json")
    if corrections is not None:
        report["training"]["customer_corrections"] = corrections
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
