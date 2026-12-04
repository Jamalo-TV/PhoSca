# Photo cropping v32

PhoSca v32 adds a second local detector for uncertain album layouts. The scanner compares both sets of proposals against the original scan. It checks the material on either side of the proposed edges and looks for exposed album backing between separate prints. A mirrored inference pass can recover an isolated print with four visible edges. The captured page and its original pixels remain available for review.

The customer gallery can clear a source JPEG for export when independent measurements agree with its actual crop. Crops with unresolved occlusion, likely content loss or conflicting outlines still go to review. Full-print and image-only precision downloads retain their independent validation requirements. A new scan uses the new detector. Previously exported JPEGs retain the pixels that were originally saved.

## Model provenance

The layout model started from the existing PhoSca album checkpoint. Its training split contained 75 existing development pages and 120 generated album layouts composed exclusively from prints on those pages. The separate development validation split contained 16 existing pages and 32 generated layouts derived from those 16 pages. The supplied customer test photos were used exclusively for local evaluation.

Both ONNX files are shipped locally and verified against their SHA-256 digests. The model registry records the licenses and the training script checks the ordered data split, source files and starting checkpoint. [Model manifest](../models/manifest.json) · [Model license](../models/AGPL-3.0-LICENSE.txt) · [Training recipe](../scripts/train_layout_refiner.py)

The following PowerShell command reproduces the prepared dataset on a workstation with the original development artifacts. Preparing it reproduced all 486 image and annotation files byte for byte. Omit `--prepare-only` to run the recorded 15-epoch training and ONNX export on a CUDA workstation with Ultralytics.

```powershell
$prior = "runs/segmentation-review-2026-11-22/finetune"
python scripts/train_layout_refiner.py --manifest "$prior/sample_manifest.json" --dataset "$prior/dataset" --checkpoint "$prior/jobs/warm_finetune/weights/best.pt" --output runs/layout-v32-reproduction --prepare-only
```

The boundary checks draw on published work that ranks competing outlines using inside/outside contrast. The second model view follows the use of flips at inference time to test object detections. [Tropin et al., *Approach for Document Detection by Contours and Contrasts*](https://arxiv.org/abs/2008.02615) · [Ultralytics, *Test-Time Augmentation*](https://docs.ultralytics.com/yolov5/tutorials/test-time-augmentation)

## How the comparisons were measured

The desktop comparison starts with a clean local database for each version. The baseline is commit `ea988cdf`. The 101 supplied files contain 99 distinct scans. Their hashes were checked before and after processing. Neither their file hashes nor their perceptual hashes (within six bits) matched the 75 training or 16 development validation sources.

The reference labels were fixed before inspecting the outputs. On 84 pages, the number of visible prints was clear enough to score. Fifteen other pages contained ambiguous partial photos or documents. For crop accuracy, every seventh filename in natural order was selected, counting duplicates once. That supplied 15 pages with 69 individually outlined prints. The eight reported examples contain 36 outlined prints, with two pages also present in the systematic sample. The two groups are reported separately.

A crop passes if a JPEG exists and its footprint matches one reference outline at an intersection-over-union of at least 90%. Each reference and output can match once. This measures whether the correct stock was captured. Rotation, rectified proportions and image sharpness require separate measurements. A check on a geometrically correct crop counts as a review prompt even if image quality independently merits attention.

## Results on the supplied scans

| Held-out measure | Original v31 | v32 |
| --- | ---: | ---: |
| Pages with the exact print count | 21/84 (25.0%) | 30/84 (35.7%) |
| Correct crops out of 69 expected prints in the systematic sample | 32/69 (46.4%) | 36/69 (52.2%) |
| Correct crops out of all outputs in the systematic sample | 32/71 (45.1%) | 36/66 (54.5%) |
| Correct crops individually flagged in the systematic sample | 32/32 | 34/36 |
| Correct crops on the eight reported pages | 17/36 (47.2%) | 19/36 (52.8%) |
| Correct crops individually flagged on the eight reported pages | 17/17 | 15/19 |

The new branch processed all 99 distinct scans without an inference error. The second detector ran on 96 scans and supplied the selected outlines on 21. Eleven countable pages gained the correct count, and two lost it. In the systematic sample, 19 reference prints lacked even a 50% overlap with an output, 16 outputs had no matching print at that threshold, and 14 partially matched prints missed the 90% crop requirement.

Every page in both outlined groups still prompted for review, including both completely correct pages in the systematic group. The two individually unflagged crops in that group were correct. On the eight reported pages, all four individually unflagged crops were correct. The small number of releases prevents a reliable estimate of automatic approval precision.

An earlier v32 experiment scored 39/69 and 22/36 in these groups and cleared a handwritten caption as a photo. The selected version improved performance on the separate development and historical archive sets and withheld approval on the caption. It scored lower on both supplied groups than that first experiment. The file-level results and before/after gallery stay in the local evaluation directory alongside the source and label hashes.

The measured result falls short of the requested 99% business target. Keep a person responsible for confirming page completeness and crop boundaries before delivery. Establishing unattended accuracy would require a new independently annotated sample from the intended customer population and assessment of the exported images.

## Development and regression results

| Dataset | Result with the selected detector |
| --- | --- |
| 48 development pages, 186 prints | 45 pages had a complete set of detections. 183 correct, 4 extra and 3 missed. |
| 10 family scanner pages | All 29 prints detected, no extras. Mean outline overlap was 97.8%. |
| 34 historical archive pages, 139 prints | 123 correct, 26 extra and 16 missed. 18 pages had a complete set. |
| 7 paired archive pages, 18 prints | 17 correct, 1 extra and 1 missed. 5 pages had a complete set. |
| 14 synthetic stress pages | All 50 prints detected. 44/48 full-print and 45/50 image-only outputs passed strict rendering checks. One full-print crop marked ready retained a fringe of at most one pixel. |
| 16 locked synthetic fixtures | All 18 prints detected. 10/11 full-print and 11/12 image-only strict checks passed. A glare fixture required review in both modes. Every crop marked ready passed. |

The archive comparisons use the repository's 85% outline-overlap threshold. Two historical pages regressed relative to the first v32 detector selector. One lost a correct detection, and another gained an extra region. The archive references cover outlines only. The synthetic rendering checks compare actual output pixels to known source material.

On the 48 development pages, 50 of 187 candidate JPEGs qualified for automatic approval. All 50 matched a unique print at 95% overlap or better and agreed with an independent rendering of the original pixels. Eight approvals came from real pages and 42 from synthetic pages. Three entire pages qualified and were correct. Requiring agreement between both models where the optical evidence alone was insufficient added three correct approvals.
