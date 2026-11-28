# PhoSca Segmentation Training Workspace

PhoSca uses the configured `YOLO_MODEL_PATH` model to detect prints on album pages. The **Training** tab prepares example pages and labels for a new model.

1. Open **Training → Upload Images** and select album-page images. Select a page to load the detector’s suggested outlines.
2. Drag the corners to the outside paper edge of each print. Use **Add polygon** for missed prints and **Delete polygon** for stray outlines. Click **Save** for each reviewed page.
3. Click **Prepare Dataset** to export and validate the saved examples. The export needs at least two labelled pages to make training and validation splits.

To train a candidate from the exported dataset, run this from the project root in a Python environment with Ultralytics installed.

```powershell
python scripts/train_segmentation_model.py --data data/segmentation_training/exports/dataset/yolo_dataset/data.yaml --golden-dir data/segmentation_training/exports/dataset/golden_fixtures --export models/yolov8-seg-album-candidate.onnx
```

Evaluate the candidate before deploying it. To activate it in Docker, set `YOLO_MODEL_PATH` to `/app/models/yolov8-seg-album-candidate.onnx`, register its checksum in `models/manifest.json` when model registration is required, and restart the backend and workers. Confidence calibration must match the new model when calibration is enabled.

## Folders

- `images/`: put album page images here. The bootstrap command copies the existing examples from `data/raw_album_pages`.
- `labels/`: YOLO segmentation `.txt` labels go here, one file per image stem.
- `exports/`: put reviewed Label Studio JSON exports here, usually as `label_studio_export.json`.

YOLO polygon lines use one `photo` instance per line:

```text
0 x1 y1 x2 y2 x3 y3 x4 y4 ...
```

Coordinates are normalized to `0..1`.

## Fast Path

```powershell
python scripts/setup_segmentation_training.py bootstrap
```

Open Label Studio, import `data/segmentation_training/label_studio_tasks.json`, and review the preannotated `photo` polygons. Every complete printed photo should be one polygon; do not label internal sky/water/handwriting regions.

After exporting reviewed Label Studio JSON to `data/segmentation_training/exports/label_studio_export.json`:

```powershell
python scripts/convert_label_studio_to_yolo.py --input data/segmentation_training/exports/label_studio_export.json --output data/segmentation_training/labels
python scripts/setup_segmentation_training.py train
```

The train command prepares `data/yolo_dataset`, validates labels, fine-tunes `yolo11n-seg.pt`, and exports `models/yolov8-seg-album.onnx`.
