# Photo Album Digitization Platform

Local-first photo album digitization stack for high-resolution album page ingestion, segmentation, OCR review, enhancement, metadata persistence, and manual correction.

## PhoSca für Windows

Lade `PhoSca-Windows-x64.zip` aus den [GitHub Releases](https://github.com/Jamalo-TV/PhoSca/releases/latest) herunter, entpacke den ganzen Ordner und öffne `PhoSca.exe`. Das Paket enthält Python, das Scan-Backend und die Modelle. Falls Windows WebView2 oder die Visual-C++-Laufzeit fehlt, liegen die Microsoft-Offline-Installer in `Prerequisites`. Die SQLite-Datenbank und die Scans liegen unter `%LOCALAPPDATA%\PhoSca\production`.

Für die Entwicklung baut `./build_desktop.ps1 -Register` die App und trägt sie ins Startmenü ein. `./start_phosca.ps1` startet sie ebenfalls aus dem Checkout mit der lokalen Python-Umgebung. `./build_windows_release.ps1` baut das vollständige Downloadpaket aus einem eingecheckten Stand.

Wähle beim Anlegen eines Auftrags den Eingangsordner und optional einen Zielordner für Fotos. **Neue Seiten automatisch scannen** startet die Verarbeitung, sobald eine neue unterstützte Bilddatei vollständig im Eingangsordner liegt. Im manuellen Modus sammelst du die Seiten und klickst auf **Seiten scannen**. Über **Neues Fenster** oder **Strg+N** kannst du gleichzeitig einen weiteren Auftrag öffnen.

PhoSca importiert unter anderem JPEG, PNG, WebP, TIFF, HEIC/HEIF, AVIF, GIF, BMP, JPEG 2000 und zusammengeführte PSD-Bilder. Gängige Kamera-RAW-Formate wie DNG, CR2/CR3, NEF, ARW und RAF werden verarbeitet, sofern der Decoder das Kameramodell unterstützt. Jede Datei entspricht einer Scan-Seite. Exportiere mehrseitige oder animierte Dateien vor dem Import als einzelne Standbilder.

Klicke auf eine Seite, um ihre Zuschnitte zu prüfen. Über **Seiten zur Prüfung** gehst du die markierten Seiten durch. **Alle Seiten nacheinander prüfen** umfasst auch die automatisch freigegebenen Seiten. Sobald alle Seiten bereit sind, schreibt **Fotos exportieren** die Fotos in den Zielordner oder in den Eingangsordner. Identische Dateien werden übersprungen. Bei gleichnamigen Dateien mit anderem Inhalt meldet PhoSca einen Konflikt.

## Run With Docker Compose

1. Copy `.env.example` to `.env`.
2. Set `HOST_STORAGE_PATH` to the absolute path of this repository's `storage` directory.
3. On Windows, run `./start_phosca.ps1 -Web` in PowerShell. The launcher records the build's source revision, builds the images, and opens the web workspace. To run Compose directly from PowerShell, use both commands in the same shell:

```powershell
& ./scripts/set_build_version.ps1
docker compose up --build
```

The owner dashboard shows the pipeline version, the local commit and whether the checkout included changes, and a link to the GitHub default branch's commit at build time. For an offline build, pass `-Offline` to the version script to use the last synchronized branch reference. Builds from source archives and direct Compose builds without version metadata show unavailable revisions.

Services:

- Customer workspace: `http://localhost/`
- Backend API: `http://localhost:8000`
- Metrics: `http://localhost:8000/metrics`
- CPU worker queue: decode, geometry, hashing, persistence
- Analysis queue: segmentation/OCR, one resident process per accelerator
- Restoration queue: optional enhancement, one resident process per accelerator

The backend and worker run as UID `1000`, containers use `no-new-privileges`, and the storage volume is configured with `noexec,nosuid,nodev`.

## Enterprise im Browser

Öffne [Enterprise](http://localhost/enterprise) in der lokalen Web-Installation. Lege einen Auftrag mit numerischer Auftragsnummer an und lade Bilder über **Scandateien importieren** im Bereich **Eingang** hoch. Nach der Verarbeitung und Prüfung kannst du die Fotos als ZIP herunterladen. Die Dateien heissen zum Beispiel `0247_p012_03.jpg`.

## Customer workspace

Open PhoSca and enter a username. Returning to the same name opens its albums and scan history. Anyone with that name can open the profile on this local installation. Choose **Open existing local albums** for work created before profiles were introduced.

In **Analyze**, choose images for a quick scan or open a named album. Add the pages in the order you want them and press **Scan**. The scan continues if you leave the screen. **Albums** keeps originals and extracted photos together. **Gallery** groups photos by album and quick scan.

When PhoSca suggests checking a page, inspect its outlines and choose **Looks good**, adjust the corners, or mark a missed photo. Download individual photos, a selection, all extracted photos, or all original pages from the collection. The technical workstation remains at `/studio`.

**Gallery → Enhancer Beta** opens a local photo editor. Choose a photo, compare the restoration at full size, and download a PNG. The selected photo stays in the browser. [Restoration analysis and measured results](docs/GALLERY_ENHANCER.md)

## Database Migrations

The Compose backend applies pending migrations before serving requests. To run them manually inside that container:

```bash
python -m alembic upgrade head
```

The initial migration creates albums, pages, extracted photos, OCR results, audit logs, indexes, and a PostgreSQL full-text index over OCR text.

## Local Development

For a lightweight SQLite-backed dev run:

```powershell
$env:DATABASE_URL='sqlite+aiosqlite:///./dev.db'
$env:REDIS_URL='redis://localhost:6379/0'
$env:CELERY_TASK_ALWAYS_EAGER='true'
$env:STORAGE_PATH='C:\Users\gabri\Documents\Projects\PhoSca\storage'
$env:YOLO_MODEL_PATH=(Join-Path $PWD 'models/yolov8-seg-album.onnx')
$env:MODEL_MANIFEST_PATH=(Join-Path $PWD 'models/manifest.json')
python -m alembic upgrade head
python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
cd frontend
npm run dev
```

The development servers listen on all network interfaces. Open
`https://<PC-IP>:5173/mobile` on a phone in the same WLAN (for example,
`https://192.168.1.20:5173/mobile`). HTTPS is required for the live in-browser
camera. Trust the local certificate on the phone once; otherwise the browser
will block `getUserMedia`. The desktop interface remains available at the root
URL. Windows Firewall may ask once for permission on private networks.

Original mobile captures are stored unchanged below
`storage/uploads/<album-id>/`. The database keeps the original filename,
SHA-256 hash and the generated page ID. Derived photos are stored separately.
Mobile uploads trigger photo detection and extraction automatically. In the technical photo
detail, **Ganzer Abzug** keeps the original print border and **Nur Bildmotiv**
uses the verified inner edge. The preview and download follow the selected
option. Review the source page when a boundary cannot be verified. Reprocess
an existing photo to generate the new variants from its stored album page.
For a strongly oblique photo of a flat print, measure the print and enter the
width and height in millimetres in the corner editor. Use numbered edges 1–2
for width and 2–3 for height. PhoSca uses those measurements for perspective
correction in both crop modes and retains them for subsequent processing.

`ENABLE_BORDER_TRIM=false` disables automatic inner-edge detection. Reviewers
can still provide inner corners. `ENABLE_PRECISE_PHOTO_CROPS=false` switches
new processing to the legacy detector and crop path. Automatic downloads of
the two precise modes require a passing independent album report for the
deployed checkpoint and settings at `CROP_VALIDATION_REPORT_PATH`. The
preview and manual corner editor are available while automatic crops are in
review. See [crop evaluation](data/evaluation/README.md) for the report format.
For HDR JPEGs the app processes the primary image and keeps the original gain
map in the stored file.

## ML Models

PhoSca runs local RF-DETR models for archival scans and camera captures. When the archival detector outlines a whole album leaf, a second pass can recover the individual prints. PhoSca measures paper edges on the original scan, including faint margins outside the picture. A page approval applies to the exact JPEGs displayed and persists across reloads. On held-out customer scans, 72 of 97 prints had a saved crop with at least 90% overlap with the outer paper. All 21 outlined pages still requested operator review. [Crop accuracy and evaluation](docs/CROP_CAMERA_EVALUATION.md)

- `models/bundled/yolov8-seg-album.onnx` (default detector, also supported at the existing `models/yolov8-seg-album.onnx` installation path)
- `models/album-layout-v32.onnx` (album layout detector)
- `models/album-prints-v33.onnx` and `models/album-prints-v33.weights` (RF-DETR print segmenter and its external weights, kept together)
- `models/album-prints-camera.onnx` and `models/album-prints-camera.weights` (RF-DETR segmenter for camera captures, kept together)
- `models/photo-orientation.onnx` (optional 0/90/180/270 classifier)
- `models/paddleocr/`

The segmentation ONNX parser supports YOLO-style box outputs and segmentation prototype masks, including channels-first and channels-last prototype tensors. Classical boundary analysis is enabled as risk-triggered geometric evidence: it runs when the model is missing, empty, or produces a suspicious instance set, and is fused without suppressing legitimate overlaps. Photo orientation correction uses `models/photo-orientation.onnx` when present; without a calibrated model, face/detail evidence is advisory only and pixels are preserved for review. Train the optional orientation model from manually reviewed upright crops with `scripts/train_orientation_model.py`. PaddleOCR is loaded lazily; OCR can also be tested with `.ocr.json` sidecars next to uploaded page images.

## Tests And Scans

```bash
python -m pytest
cd frontend && npm run build && npm audit
python -m bandit -r backend/app
```

Current validation snapshot:

- Supplied dataset copied from `PHOTOALBUM/` to `data/raw_album_pages/`: 40 album-page JPEGs.
- Blur gate at `100.0`: 12 keep, 28 discard. See `data/blur_scores.csv`.
- Local real-data smoke run: 40 pages processed, 0 failures, 85 photos extracted with classical segmentation fallback.
- Synthetic load dataset generated: 400 images in `data/load_dataset/`.
- Test coverage: 74% line coverage with `pytest --cov=backend/app --cov-report=term-missing`.
- Security scans: `bandit -r backend/app` clean; `npm audit --audit-level=high` clean.

Docker Desktop note: containers were observed running inside the `docker-desktop` WSL VM, but the Windows Docker API/port proxy returned HTTP 500 and did not publish ports to `localhost`. Logs showed Docker Desktop waiting on the VM init control API. Restart Docker Desktop fully if `docker ps` returns API 500, then rerun `docker compose up --build -d`.

Fast segmentation-only smoke check:

```powershell
$env:SMOKE_LIMIT='3'
$env:SMOKE_SEGMENTATION_ONLY='true'
python scripts/run_real_data_smoke.py
```

Load-test scaffold:

```bash
locust -f locustfile.py --host http://localhost:8000
```

## Backups

See `docs/OPERATIONS.md` and `scripts/backup.sh`. Backups include PostgreSQL dumps and storage syncs, encrypted with GPG.

## Annotation And Regression

### Learning from customer corrections

New personal profiles choose whether to share corrections during sign-up. Existing profiles start with sharing off. Customers can change their choice in **Scan preferences** beside their username. After opting in, they can adjust an outline, mark a missed photo, or remove an extra detection, then confirm the whole page. Both albums and quick scans support this. Each eligible example contains the page image and every confirmed outline. Removing the last false detection and confirming the empty page supplies a background example.

The local Compose installation starts a background trainer. It checks once a minute and starts a batch after **20 distinct pages** have new or changed confirmed outlines. Set `AUTO_TRAIN_MIN_PAGES` in `.env` to change that threshold. The trainer uses the labeled base dataset below and the packaged scanner's training checkpoint when available, with `models/yolo11n-seg.pt` as the fallback. Customer training copies stay in temporary storage.

About one in five corrected pages is reserved for testing. The trainer keeps whole albums together where possible and remembers each original's assignment across runs. It compares the exported candidate with the live scanner on the held-out corrections and the ten labeled reference pages. A match requires 85% overlap with the confirmed photo outline. Promotion requires fewer detection errors overall on the customer test pages, with at least two pages improving and more pages improving than worsening. Missed photos, false detections, duplicates and serious outline errors must each hold steady or decrease on both sets.

After evaluation, the trainer rechecks consent and the confirmed revisions. Turning sharing off or deleting a page excludes it from subsequent batches. Opting back in requires a fresh edit and confirmation. Earlier model runs keep their learned weights. A passing model and its checksum-verified registry are activated together for subsequent scans. The previous model stays available. Aggregate results and candidate weights are under `runs/phosca-segmentation`, with the decision for each run in `comparison.json`. The trainer's latest status is available with `docker compose logs --tail 5 trainer`.

### Owner training dashboard

Open [the owner dashboard](http://localhost/admin) to see confirmed pages toward the next batch, live training stages and epochs, trainer availability, the active model, and the latest eight batch comparisons. Each comparison shows the candidate alongside the scanner active at the start of that run on both held-out corrections and reference pages. The dashboard refreshes every ten seconds while visible. The trainer normally checks new confirmations once a minute.

On a new installation, run `python scripts/setup_owner.py` once on the trusted host after starting Compose. It generates a private key in the current OS account’s PhoSca configuration directory and prints its location. On Windows the file is `%LOCALAPPDATA%\PhoSca\owner-key.txt`. Repeating setup uses the same key. The server stores a hash. Unlocking starts an eight-hour, HTTP-only owner session. **Lock dashboard** revokes that session immediately. Customer usernames and tenant API keys do not grant owner access.

See `docs/SEGMENTATION_STRATEGY.md` for the failure analysis, researched options, and selected segmentation/orientation architecture. The shortest path for YOLO polygon annotations is the workspace under `data/segmentation_training/`:

```bash
python scripts/setup_segmentation_training.py bootstrap
python scripts/convert_label_studio_to_yolo.py --input data/segmentation_training/exports/label_studio_export.json --output data/segmentation_training/labels
python scripts/setup_segmentation_training.py train
```

`bootstrap` copies the existing example pages from `data/raw_album_pages`, creates editable Label Studio preannotations, and writes `data/segmentation_training/label_studio_tasks.json`. Review complete printed photos as `photo` polygons, export the reviewed JSON into `data/segmentation_training/exports/label_studio_export.json`, then run the conversion and training commands. The training command prepares `data/yolo_dataset`, validates labels, fine-tunes the YOLO segmentation model, and exports `models/yolov8-seg-album.onnx`.

Use `docs/LABEL_STUDIO.md` for the labeling UI details. Ten locked golden pages and their verified polygon labels are available as a same-domain regression holdout; they are not an album-independent consumer benchmark. The lower-level commands remain available:

```bash
python scripts/export_label_studio_tasks.py --source-images data/raw_album_pages --output data/label_studio_tasks.json --preannotate
python scripts/convert_label_studio_to_yolo.py --input data/label_studio_export.json --output data/label_exports/yolo
# Or export masks reviewed inside PhoSca directly:
python scripts/export_reviewed_dataset.py --database-url $DATABASE_URL --output data/reviewed_dataset
python scripts/split_reviewed_dataset.py --input data/reviewed_dataset/manifest.jsonl --output data/reviewed_dataset/splits
# Derive legacy YOLO labels only from explicitly approved, valid geometry:
python scripts/export_reviewed_yolo_labels.py --album-id <album-id> --output data/label_exports/yolo --manual-only --require-complete
python scripts/prepare_yolo_dataset.py --source-images data/raw_album_pages --source-labels data/label_exports/yolo
python scripts/validate_yolo_dataset.py --data data/data.yaml
python scripts/train_segmentation_model.py --data data/data.yaml --export models/yolov8-seg-album.onnx
python scripts/train_orientation_model.py --images data/orientation_photos --output models/photo-orientation.onnx
python scripts/validate_segmentation.py --album-id <album-id>
python scripts/validate_ocr.py --album-id <album-id>
```

Safety and operations evidence. See [crop evaluation data](data/evaluation/README.md) for exporting calibration scores from reviewed albums.

```bash
python scripts/evaluate_onnx_segmentation.py --include-classical-fallback --output runs/cropping-current.json
python scripts/evaluate_enhancement.py --output-dir runs/enhancement-current
python scripts/fit_confidence_calibration.py runs/crop-quality/calibration-scores.json --holdout-id <independent-holdout-id>
python scripts/evaluate_shadow_drift.py stable.json shadow.json --output evidence/shadow-drift.json
python scripts/run_retention.py
python scripts/verify_launch_gates.py evidence/launch-gates.json
```

`scripts/setup_segmentation_training.py` orchestrates the normal bootstrap/prepare/train loop. `scripts/export_label_studio_tasks.py` creates Label Studio import JSON and can seed editable polygon predictions from the classical detector. `scripts/convert_label_studio_to_yolo.py` converts reviewed Label Studio JSON exports into YOLO segmentation labels. `scripts/export_reviewed_yolo_labels.py` exports masks corrected in the PhoSca review canvas into the same YOLO label directory. `scripts/prepare_yolo_dataset.py` recreates deterministic train/val/golden splits from raw images plus exported YOLO labels. `scripts/validate_yolo_dataset.py` checks label completeness, polygon validity, and golden leakage before training. `scripts/train_segmentation_model.py` lazily imports Ultralytics; install it only in the training environment if it is not already available. `scripts/train_orientation_model.py` requires PyTorch plus `onnx`, uses manually upright crops under `data/orientation_photos`, and exports a 0/90/180/270 correction classifier. `scripts/validate_segmentation.py` measures polygon IoU from saved segmentation masks and falls back to boxes only for legacy rows without masks. Production sign-off requires mean IoU `> 0.85` and mean CER `< 0.10`.
