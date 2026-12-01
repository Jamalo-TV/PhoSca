# PhoSca v30 cropping comparison

PhoSca v30 recovers the fifth portrait on Met object 289066 and removes two strips of tabletop on family-album page 38. Those were known development cases. On 34 historical holdout pages from four other source groups, both versions matched 116 of 139 prints. The evidence supports two specific improvements. A higher automatic-download rate, a broad accuracy gain on new albums, and a worldwide ranking remain unestablished.

## What changed in the application

- When the first pass finds four to ten confident prints, v30 checks for a small unoccupied space between four of them. It looks for photographic tones inside that space, measures the transition from backing to stock on all four sides, and asks the existing detector to identify the print in one closer view. A recovered print enters review with its measured outline. Neither the expected count nor any reference polygon is available to the algorithm.
- A narrow strip at a capture corner can resemble a print. V30 checks whether its long edge continues into the surrounding surface and whether a nearby photo supports that interpretation. A short end seam or distinct subject detail preserves the proposal. The end-seam check uses source pixels because downsampling can erase a faint one-pixel paper edge.
- The validation profile records the new detector behavior. If the closer view fails, PhoSca retains the original detections and withholds automatic release. The benchmark rejects that run. The tested model was the same registered 1024-pixel ONNX detector in both versions.

## Paired detection results

A match requires a one-to-one assignment with mask intersection-over-union of at least 0.85. Extra detections and misses both count. Each row compares the same images and labels. The cohorts have different reference quality and some share physical albums, so we report them separately.

| Cohort | Pages | Labeled prints | Matched v29 → v30 | Extras v29 → v30 | Serious failures v29 → v30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Family-album development | 25 | 76 | 76 → 76 | **3 → 1** | **3 → 1** |
| Met development, draft outlines | 2 | 53 | **48 → 49** | 2 → 2 | **8 → 7** |
| Golden family-album regression | 10 | 29 | 29 → 29 | 0 → 0 | 0 → 0 |
| Family-album validation | 5 | 15 | 15 → 15 | 0 → 0 | 0 → 0 |
| Historical archival holdout | 34 | 139 | 116 → 116 | 33 → 33 | 37 → 37 |
| Paired archival scans, draft references | 7 | 18 | 13 → 13 | 9 → 9 | 10 → 10 |
| Smithsonian pilot | 2 | 5 | 5 → 5 | 0 → 0 | 2 → 2 |
| Locked synthetic end-to-end | 16 | 18 | 18 → 18 | 0 → 0 | 0 → 0 |

On the Met page, the recovered detector mask had **0.960 IoU**. The rendered full-print crop had **0.974 footprint IoU**, **0.835 px maximum corner error**, zero foreign interpolation samples and zero missing pixels beyond the one-pixel tolerance, against the draft reference. Physical aspect was unmeasured. The other four crops retained their previous geometry. On page 38 the three genuine outlines, including the frame-touching photo, were identical between versions. [Met comparison](../evidence/met-miniature-comparison.webp) · [Family-album comparison](../evidence/tabletop-crop-comparison.webp)

## How far the results travel

- **Changed capture.** V30 recovered the Met miniature on the original and eight of thirteen additional scale, JPEG, rotation and perspective variants. The branch added zero proposals on 14 modified negative controls. Both versions still labeled one stamped card as a photo. On twelve page-38 variants both versions retained all 36 labeled instances. Extras fell from 29 to 24, with gains in three variants. These are repeated views of the same two pages.
- **Unseen layouts.** On 28 constructed pages using photographs from other sources, both versions matched 121 of 124 prints, including nine of twelve central miniatures. Both produced four extras on stamps. In a separate fixed-layout substitution test, both found all eight replacement subjects and made the same four errors on five nonphoto inserts.
- **Clipped photos.** A first tabletop filter discarded four faint genuine subjects. The retained filter preserved all 20 clipped photographic fragments on a fresh challenge, including examples with a competing proposal. It eliminated six of eight nuisance strips when the neighboring photo met the long edge. It retained all eight when the neighboring photo was separated. This tests the filter on supplied proposals.
- **Rendered crops and release.** Both versions passed all 11 recoverable full-print and all 12 recoverable image-only geometric checks on the locked synthetic suite. Neither marked an obstructed crop ready there. The configured pipeline automatically released zero precise downloads in these comparisons. An independent 32-page rounded-stock challenge also exposed an existing weakness in both versions. On three faint motifs, crops marked geometrically ready cut into the picture. Exact corner and ownership checks matter even after the detector finds the print.
- **Rejected rounded-corner candidate.** A candidate independently approved the inner picture when paper corners were uncertain. It improved some isolated rounded-card examples. The locked end-to-end fixture `touching_same_color` exposed an obstructed picture it marked ready. We removed that candidate and restored the original motif and perspective code byte-for-byte before the final comparison.
- **Runtime.** On four native golden pages, we alternated which version went first and warmed both ONNX sessions. Median time from image to JPEG was 8.46 seconds for v29 and 8.42 seconds for v30. Median process CPU time was 12.34 and 12.27 seconds respectively. This small sample supports comparable performance on those pages.

## Verification and reproduction

All 353 backend tests passed. A separate fault-injection test failed the closer ONNX view on the actual Met page. All four original detections survived with their exact previous outlines, confidence and review reasons. The failed run could neither supply confidence calibration nor produce a validation report.

The baseline is a snapshot of the dirty working tree at the start of the experiment, based on Git commit `570bfb239a992c041545d4754164aa575f37f353`. Both arms used the same native inputs except for the historical holdout, which was scored at a maximum long edge of 1024 px in both arms. Both used OpenCV 4.10.0, CPU ONNX Runtime with two inference threads, identical weights, and the same matching and release criteria. Source and model hashes, input fingerprints, page-level errors, crop metrics, and runtime measurements are in the [paired results](../evidence/crop-upgrade-comparison.json).

The [reproduction archive](../evidence/crop-v30-reproduction.zip) contains the frozen evaluator sources, experiment drivers, and raw measurements. Extract into a separate copy of the project. Run these commands from its root with the registered model and backend dependencies available. The Met, Smithsonian, paired-reference, and historical-holdout runs also require their locally staged source images. The archive identifies those inputs and includes their measured results.

```powershell
python runs/crop-upgrade-work/bench_suite.py old golden locked
python runs/crop-upgrade-work/bench_suite.py guarded golden locked
```

The synthetic and golden runs cover the normal segmentation and rendering entry points. The separate `geometry` suite supplies both crop implementations with the same approximate starting proposals to isolate the geometry stage. The regression, development, and challenge results share the single model artifact with SHA-256 `4d8235880ea1868a0ce6c77fd313522ae979329eed1441385cb2c256e2cf960f`.
