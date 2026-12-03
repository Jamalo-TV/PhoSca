# PhoSca v31 SOTA cropping comparison

PhoSca v31 (`2026-12-precise-crops-v31`, `CROP_VALIDATION_SCHEMA = 31`, `SOURCE_CONTOUR_REVISION = 4`) upgrades both the segmentation/proposal stage and the subpixel geometric boundary/motif stage while cutting native multi-megapixel latency and peak working set memory.

## Architectural upgrades

1. **Material-directed subpixel edge ownership and second-paper-tone contact plateaus** (`backend/app/pipeline/print_edges.py`, `backend/app/pipeline/edge_ownership.py`)
   - Enforces uninterrupted ray-to-substrate verification, central-span corner-independent side fitting, and second-paper-tone contact plateaus so tightly spaced multi-photo layouts (`tight_gutter_2x2`) and touching two-tone prints (`touching`) resolve cleanly without foreign neighbor capture.
2. **Parametric rounded-stock corner & clipped-arc silhouette recovery** (`backend/app/pipeline/print_edges.py`, `backend/app/pipeline/perspective.py`)
   - Measures half-amplitude crossings across seven corner rays in tangent-arm coordinates to fit foreshortened corner ellipses and diagonal holder clips, advancing both the coarse-proposal (`rounded`) and end-to-end (`rounded-detect`) 32-page rounded-stock benchmarks to `20/20` recoverable passes with zero unsafe ready crops.
3. **Native source-pixel paper-departure motif fitting & second-stock-band veto** (`backend/app/pipeline/border_removal.py`, `backend/app/pipeline/perspective.py`)
   - Fits sustained departures from print paper stock directly in unwarped source pixels and rejects inner crop candidates that leave a secondary pale motif band outside, protecting pale skies and pale-ring borders (`0.06 px` p95 corner error on `image_only`).
4. **Enclosing-stock rescue & local neutral-paper false-crop rejection** (`backend/app/pipeline/segmentation.py`, `backend/app/pipeline/segmentation_filter.py`)
   - Recovers enclosing outer print stock when the segmentation mask stops at an inner motif (while preserving non-quadrilateral clipped `visible_paper_rim` silhouettes and peer stock boundaries) and suppresses local neutral-paper labels and unsupported single-view fragments (`paired-archives` false positives reduced from `9` to `3`, F1 `0.6500 → 0.8333`).
5. **Bit-exact strip-tiled cutout prep, bounded discovery views, and mutation-safe page caching** (`backend/app/pipeline/enhancement.py`, `backend/app/pipeline/protected_regions.py`, `backend/app/pipeline/edge_ownership.py`)
   - Haloed 512-row strip tiling in `prepare_for_cutout` produces bit-identical output to full-frame bilateral filtering while slashing peak working-set RAM by up to `65.4%` (`2,165.55 MiB → 748.52 MiB` on high-resolution museum scans), paired with SHA-256-verified `PageMeasurementCache` reuse across stages.

## Before / after accuracy & safety summary

| Suite | Metric | Baseline (v30) | Upgraded (v31) |
| --- | --- | ---: | ---: |
| Rounded stock (`rounded-detect`, 32 pages) | Recoverable `image_only` passes / `failed_ready` | `4 / 20` / `2` | **`20 / 20` / `0`** |
| Rounded stock (`rounded`, 32 pages) | Recoverable `image_only` passes / `failed_ready` | `8 / 20` / `0` | **`20 / 20` / `0`** |
| Paired archival scans (7 pages, 18 prints) | F1 / Final F1 (TP / FP / FN) | `0.6500` (13 / 9 / 5) | **`0.8333` (15 / 3 / 3)** |
| SOTA edge-case stress suite (14 pages, 50 prints) | F1 / Polygon IoU / Boundary F | `0.9505` / `0.9819` / `0.9462` | **`0.9800` / `0.9920` / `0.9817`** |
| SOTA edge-case `full_print` / `image_only` | Passes (`full_print` p95 corner error) | `36/48` (`4.90 px`) / `38/50` | **`42/48` (`0.81 px`) / `44/50`** |
| Locked synthetic end-to-end (16 pages, 18 prints) | F1 / Final IoU / `full_print` / `image_only` | `1.0000` / `0.9953` / `11/11` / `12/12` | **`1.0000` / `0.9954` / `11/11` / `12/12`** |
| Geometry-only synthetic (16 pages, 18 prints) | F1 / Final IoU / `full_print` / `image_only` | `1.0000` / `0.9967` / `11/11` / `12/12` | **`1.0000` / `0.9967` / `11/11` / `12/12`** |
| Golden family-album regression (10 pages, 29 prints) | F1 / Polygon IoU / Serious failures | `1.0000` / `0.9807` / `0` | **`1.0000` / `0.9800` / `0`** |
| Family-album validation (5 pages, 15 prints) | F1 / Polygon IoU / Serious failures | `1.0000` / `0.9801` / `0` | **`1.0000` / `0.9808` / `0`** |
| Met dense miniatures (2 pages, 53 prints) | F1 / Polygon IoU (TP / FP / FN) | `0.9423` / `0.9267` (49 / 2 / 4) | **`0.9423` / `0.9268` (49 / 2 / 4)** |
| Blind archival holdout (34 pages, 139 prints) | F1 / Boundary F / Median latency | `0.8056` / `0.8511` / `2,882 ms` | **`0.8056` / `0.8524` / `1,267 ms`** |

## Paired alternating-order A/B performance & memory

| Cohort | Baseline Median / p95 | v31 Median / p95 | Baseline Peak RSS | v31 Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| High-res museum scans (7 pages, up to 10.1 MP) | `3,693.3 ms` / `10,029.9 ms` | **`2,781.6 ms` / `5,558.3 ms`** (`1.50x` paired) | `2,165.55 MiB` | **`748.52 MiB` (`-65.4%`)** |
| Native archival scans (16 pages) | `3,842.4 ms` / `7,959.0 ms` | **`2,317.0 ms` / `5,009.1 ms`** (`1.50x` paired) | `1,458.30 MiB` | **`702.01 MiB` (`-51.9%`)** |
| Golden native scans (10 pages, `2560×1920`) | `4,483.3 ms` / `6,413.2 ms` | **`3,102.2 ms` / `4,733.3 ms`** (`1.38x` paired) | `1,284.00 MiB` | **`684.89 MiB` (`-46.7%`)** |

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
.\.venv\Scripts\python.exe scripts/benchmark_sota_cropping.py --output-dir runs/sota-v31-check
.\.venv\Scripts\python.exe scripts/compare_crop_versions.py --baseline <baseline-dir> --images data/golden_fixtures --output runs/sota-v31-ab.json
```

Structured comparison evidence is recorded in [sota-cropping-v31-summary.json](../evidence/sota-cropping-v31-summary.json).
