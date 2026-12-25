# Album layout recovery

## Local evaluation

The baseline is PhoSca v33.0.0 at `b990be3`. The ten labeled scans in `data/golden_fixtures` come from one album. All 29 photos already passed on those originals. The private images behind [the earlier customer evaluation](CROP_CAMERA_EVALUATION.md) were unavailable. Repeated views of the same prints and artificial pages help reproduce failures, but cannot estimate performance on new albums.

| Source | Pages | Prints | Baseline passes | After dense and pale recovery | Final passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original scans | 10 | 29 | 29 | 29 | 29 |
| Synthetic edge cases | 14 | 50 | 50 | 50 | 50 |
| Development fixtures | 18 | 60 | 48 | 59 | 59 |
| Locked fixtures | 16 | 18 | 16 | 17 | 17 |
| Simulated camera views A | 10 | 29 | 21 | 21 | 29 |
| Simulated camera views B | 10 | 29 | 22 | 22 | 29 |
| **Total** | **78** | **215** | **186** | **198** | **213** |

A pass requires at least 0.90 intersection over union (IoU) between the **rendered full-print warp** and the labeled polygon. Each reference and prediction can match once. The assignment maximizes summed IoU on each page. Missing prints score zero. Empty pages count toward exact page counts only. Matching is independent of whether the application requests review. This measures geometric coverage, not orientation, appearance or a guarantee of subject preservation.

The baseline produced 199 crops. Four whole-page crops covered multiple photos, accounting for six failed matches after assigning the other crops. Fourteen photos were missing without a merged detection, seven crops extended too far and two prints were obstructed. No failure was primarily a cut into the print. Comparing matched count alone would miss bad pages that combined an enclosing detection and a missing photo.

The repository fixtures alone went from 143/157 to 155/157. Both simulated sets combined went from 43/58 to 58/58. At the stricter 0.95 threshold the full set went from 182/215 to 208/215. Exact page counts rose from 72/78 to 78/78. The final run produced 215 crops with no missing or merged photos.

All 186 previously passing photos retained their score or improved. Of those, 183 full-print benchmark JPEGs were identical. Three changed in simulated camera views. Two had identical IoU and one improved from 0.9692 to 0.9713. No previous pass at 0.95 was lost.

## What changed

* **Ten missed prints on a dense page.** The base pass detected the prints. The later page detector dropped them. Recovery checks the observed outline against existing prints, local size distribution, independent proposals and exterior contrast on all four sides. It never fills empty grid cells. A recovered print constrains adjacent boundaries but cannot set their physical aspect ratio before confirmation.
* **Six merged matches and two misses in tilted views.** A continuous, skewed outer quadrilateral can trigger a second view, even when the primary detector found nothing. Both registered models must agree on distinct, disjoint inner prints. The proposed layout is mapped back to source coordinates. Existing prints must match uniquely. A continuous opposing paper rim protects a photo depicting other photos.
* **Seven crops with excess area.** Source edge support decides between competing outlines. A diagonal crossing into an adjacent print cannot replace a previously separate edge.
* **Two pale motifs.** If the primary detector returns nothing, a single outer proposal can enclose a smaller high-confidence motif. Recovery requires a refined physical outline and localized transitions to the surrounding backing.
* **Two obscured prints.** The synthetic overlap cases preserve the earlier occlusion warning. The second print covers 12,747 and 12,739 of the original 75,696 pixels of the lower print, including 10,267 and 10,268 image pixels respectively. Any quadrilateral containing the entire visible region also contains its convex hull. The visible polygon area divided by its hull area bounds IoU from above at 82.95% and 82.96%. Reaching 90% would require dropping visible content. The measured output overlaps slightly exceed these bounds because of small boundary losses.

## Review and validation

The deterministic `PRINT_LAYOUT_DISAGREEMENT` reason blocks automatic release in both full-print and image-only modes when a layout is recovered or still disputed. A failed secondary inference preserves the primary proposals and requests review. The crop validation profile distinguishes the new logic and checks both model and external weight digests. Manual edits remain available. Existing `PRINT_POSSIBLY_OCCLUDED` protections apply to both prints on the overlapping pages.

The new reason applied to 31 crops, including neighboring prints on disputed pages. Across the 78-page benchmark, 74 of the 76 baseline geometry-ready crops passed. In the final run all 74 geometry-ready crops exceeded 0.95. The application assesses customer JPEGs separately, using additional evidence from the saved file and the rest of the page.

The full application saved the same 29 original JPEGs byte for byte and gave each the same review decision. The lowest original IoU was 0.974 and the mean was 0.990. Six originals cleared individual review, all six above 0.95. All ten pages still contained at least one photo requiring review.

On six additional pages (dense gutters, white motif, overlap, two tilted pages from set A and one from set B), 41/42 saved crops passed. The two automatically accepted crops both passed. The lower print in the overlap case failed and both prints on that page required review. Across this 71-photo application run, the eight automatic decisions were all correct at 0.90. This small, selected sample has low automatic coverage. The other 63 photos still needed review. The installation lacks the independent customer calibration report. These results do not authorize bypassing review.

## Test method

* Run `segment_album_page` on the prepared image with the source pixels and protected regions. Use `_render_crops` in `scripts/evaluate_onnx_segmentation.py` for the actual warp, including the optional paper model on the synthetic development, locked and simulated view sets. For originals and the edge suite use the repository benchmark defaults. Match normalized polygons by continuous area. Compare each reference to its baseline match at both 0.90 and 0.95.
* Use all cases from `scripts/benchmark_sota_cropping.py` and both splits from `app.evaluation.crop_fixtures.synthetic_crop_pages`. Use the fixture's visible polygon, including on partly covered prints. The overlap counts compare the generated layer masks before and after stacking.
* For each simulated set, use NumPy's default generator with seed 10841 or 42751 in sorted filename order. Project the four corners to a 1152 × 960 canvas. In clockwise order from top left, offset the corners of the square from −1 to 1 by (−0.02, 0.10), (0.02, −0.10), (0.10, 0.06), (−0.10, −0.06). Scale x and y by 368 and 276, then rotate by a random sign times a uniform angle of 9–24 degrees and center on (576, 480). Use a backdrop with uniform brightness from 55 to 150, three independent channel offsets from −20 to 20, and linearly enlarged 18 × 24 Gaussian noise with standard deviation 4. Warp with OpenCV transparent borders, JPEG round-trip at quality 90 and project the labels with the same homography. Set B exposed the zero-proposal case and thus also informed development.
* Separately use `scripts/run_real_data_smoke.py` with isolated SQLite storage to check the original saved JPEGs, their SHA-256 digests and `page_review` decisions. The full pipeline also ran on six selected generated pages. All image processing and model inference ran locally.

The full detector and renderer ran on all pages at baseline, after the dense and pale recovery, and after the tilted-page changes. The final change only affects page-plane calibration for six or more prints with at least one disputed layout. It restored the original aspect decisions for three otherwise correct prints. The final regression run rerendered all pages using saved segmentation proposals, with fresh detection and a separate end-to-end rerun for the only affected page, the 30-print dense case.

The full backend suite passed at each milestone (447 baseline tests, then 449, 455 and 457). All 14 frontend tests passed on every run. The commands were `python3 -m pytest -q` and `node --test frontend/tests/*`.
