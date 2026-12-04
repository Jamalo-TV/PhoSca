# Camera capture and paper-edge evaluation

On the supplied album pages, PhoSca finds the exact print count on **68 of 84 pages (81.0%)**. It produces a correct saved JPEG for **72 of 97 outlined prints (74.2%)**, including **31 of 36 (86.1%)** in the eight reported examples. All 21 outlined pages still enter review. These results support a supervised workflow. They fall short of the 99% goal for unattended processing.

## Customer test

| Outcome | Original v31 | v33 | Camera ensemble v35 | Current branch |
| --- | ---: | ---: | ---: | ---: |
| Exact print count on 84 countable pages | 21 | 61 | 68 | **68** |
| Correct saved crops on the 15 systematically sampled pages, 69 prints | 32 | 49 | 49 | **49** |
| Correct saved crops on the eight reported examples, 36 prints | 17 | 28 | 31 | **31** |
| Correct saved crops on all 21 distinct outlined pages, 97 prints | 42 | 69 | 72 | **72** |
| Saved crops at 95% overlap on those 21 pages | 35 | 50 | 51 | **51** |

A correct crop overlaps the manually traced outer paper by at least 90% intersection over union. Each label can match only one detection. For v33 and the new ensemble, the evaluator decoded the served JPEG, checked its dimensions and compared its pixels with the original page after applying the recorded perspective transform. The 15-page and eight-page groups overlap. Of 101 source files, 99 were distinct and 84 had unambiguous counts. All 101 original hashes matched before and after evaluation. These scans and their labels were used exclusively for testing. [Previous evaluation and baseline methodology](CROP_V33_EVALUATION.md)

Nine countable pages had too few detections and seven had too many. The 21 detailed pages yielded 95 detections and 93 downloadable JPEGs. Six crops cleared ordinary review, and all six exceeded 95% overlap. The app still flagged 66 of the 72 correct crops. It requested review on 12 pages where every crop passed 90%, including nine where every crop passed 95%.

## What changed

PhoSca uses the archival detector for monochrome or uniformly tinted captures. On pages with locally distinct colors it uses the camera-trained detector to locate physical prints. A second transformer supplies an alternative outline for each unique match. PhoSca compares the proposed paper edges, their midpoint and the surrounding material on the original scan. It adopts a different outline only when the native edge measurements improve. Rounded and occluded prints retain their visible masks. A malformed edge fragment can be discarded while the other prints on the page finish processing.

The archival detector sometimes outlines a whole album leaf on a monochrome-looking camera capture. When material beside at least two of its edges differs in color from the interior at similar brightness, PhoSca straightens the region and runs its existing camera detector again. It maps separated prints back to the original scan. A measured paper rim on opposing sides protects a single photograph that depicts an album. A neighboring crop that closely agrees with a recovered print keeps its original outline.

An ordinary full-print JPEG can clear an aspect-ratio warning when the registered transformer agrees with the saved outline, the source shows all four paper edges and corners, and the protected-content, nearby-print and JPEG checks pass. A customer who explicitly approves a page can keep that approval when a review rule changes. The stored approval binds the source page, the included photos, their outlines, the selected variants and the JPEG bytes. Edits and rescans invalidate it.

The desktop order list now counts the pages that actually need a decision. Its former count added page and photo flags recorded during scanning, which could leave an approved, exportable order marked “Prüfung erforderlich”. Across 197 public evaluation pages, the old order list would have flagged 26 pages that were already ready. The order list now follows the same decision as the page editor and export.

## Independent checks

The National Archives worktable test used 17 embedded source photographs from a public conservation presentation. Sixteen had unambiguous counts. Fourteen physical prints were traceable across five photographs. Eight scenes were empty or showed non-photographic material. The source labels were pinned before model inference. Several photographs show the same album.

| National Archives desktop outcome | Previous v33 | Camera and paper-edge ensemble |
| --- | ---: | ---: |
| Exact print count | 7 / 16 | **11 / 16** |
| Unwanted JPEGs on the eight negative scenes | 10 | **4** |
| Matched JPEGs at 90% overlap | 13 / 14 | **13 / 14** |
| Matched JPEGs at 95% overlap | 9 / 14 | **12 / 14** |

The camera detector on its own counted 12 of 16 worktable scenes correctly but lost six of the previous 18 correct crops on the Minnesota grayscale album. The shipped routing preserves all 18. On the Met Herzfeld album the ensemble matches all 52 prints at 90% overlap and 50 at 95%, equal to v33. On the ten Holladay album pages it finds all 37 prints at 90%, with 36 at 95%. [National Archives presentation](https://www.archives.gov/files/calendar/genealogy-fair/2021-05-04-holmes-durham-presentation.pdf) · [Frozen worktable references](../data/evaluation/nara-worktable-print-references.json) · [Holladay source](https://vlp.cah.ucf.edu/instructionalmaterials/UCF-VLP-JohnMichaelDandridgeHolladayPacket.pdf)

Replaying the aspect-ratio review change against the same 400 saved crops on 112 public regression pages raised automatic approvals from 189 to 219. All 30 additional approvals exceeded 95% overlap. The lowest was 95.98%. Complete pages released automatically rose from 18 to 26. Twenty-seven of the additional approvals came from the development split. The new rule added no approvals on the supplied 21 customer pages.

Two archive groups showed small regressions from v33. In the 139-print historical archive, matches fell from 132 to 131 at 90% overlap and from 120 to 119 at 95%. Miami retained 14 of 14 outlines at 90% and 13 at 95%, down from 14 at the stricter threshold. One Miami JPEG also failed the source-pixel correlation check, leaving 13 and 12 verified JPEGs respectively. The paired reference group retained 17 of 18 at 90% and 15 of 18 at 95%.

## Training and alternatives

The camera model starts from the v33 RF-DETR Seg Small checkpoint. Five epochs at 480 pixels used 784 training pages and 3,040 physical-print instances. The training set contained 434 previous training images, 90 color layouts and 260 staged camera views. The rendered scenes used annotated training leaves, perspective changes, single and facing pages, shadows, empty albums and five CC0 photographed materials. The 48-page flat development split was reserved for checkpoint selection. [Poly Haven material license](https://polyhaven.com/license) · [Training record and split hashes](../models/album-prints-camera.training.json) · [Model notice](../models/RF-DETR-NOTICE.md) · [Registered model hashes](../models/manifest.json)

Forty-two separate staged camera test scenes used different source-leaf hashes and three different materials. The v35 ensemble raised correct counts from 11 to 38 pages. Out of 197 prints, matching JPEGs rose from 115 to 165 at 90% overlap and from 84 to 116 at 95%. Unwanted crops on empty scenes fell from seven to one.

Repeated closer views found no additional prints across eight public evaluation groups under the tested agreement rule. Averaging the two model checkpoints weakened camera detection. A local Qwen3-VL-2B comparison counted seven of 16 National Archives scenes correctly and localized ten of the 14 traced prints even at a more permissive 50% rectangular overlap. PhoSca ships the small local segmentation models. [Slicing-aided detection](https://arxiv.org/abs/2202.06934) · [Weight averaging](https://proceedings.mlr.press/v162/wortsman22a.html) · [Weighted box fusion](https://arxiv.org/abs/1910.13302) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

A separate classifier learned to judge the four paper edges from 29,433 training proposals. Its cutoff cleared 56 proposals on a separate validation split, all above 95% overlap. On independent camera scenes it cleared ten additional crops, including one below 95%, and released no additional crops on six archival groups. The classifier has no authority to clear review in this release.

A second experiment used native image strips to locate the edge before the app rendered the JPEG. It moved the staged camera result from 116 to 125 matches at 95% overlap. It retained 165 at 90% and left both thresholds unchanged on the 14 National Archives prints and the 139 historical archive prints. The production branch retains the simpler paper-edge comparison.

For a purpose-built external baseline, we ran the published OpenCV album splitter at its default settings on the same public source images. Its full-resolution background and contour method recovered zero of 14 National Archives prints and one of 37 Holladay prints at 90% overlap. These numbers apply to the pinned implementation, input scans and outer-paper target used here. [Evaluated splitter revision](https://github.com/schaltauge/extract-photos/tree/e88d3aff9f300053078cf14d9ac52b67677d7f85)

## Pocket albums and candid photographs

An additional 42 generated scenes contain 141 physical prints in plastic pockets. The test uses held-out source photographers and backing materials. It includes empty pockets, captions, reflections and facing pages. The released desktop pipeline counted 26 pages correctly and saved 132 matching crops at 90% overlap and 106 at 95%. Fine-tuning a separate detector on pocket albums raised the exact count to 34 and the 95% result to 113, but reduced the 90% result to 130. On the earlier 197-print camera test it reduced the 90% result from 165 to 156. [National Archives guidance on album materials](https://www.archives.gov/preservation/family-archives/storing)

Six public DVIDS photographs show albums held by people, a flooded page and closed decorated covers. The outer paper was traced on the source images before running the detectors. Four scenes had unambiguous total counts. In this set the released pipeline counted none of those four correctly, recovered one of eight traceable prints at 90% overlap and cropped the cover in both negative scenes. Two other scenes have partial labels, so extra crops on those pages cannot be scored reliably. The reference file records the original dimensions, file hashes and per-image source URLs. [DVIDS annotations](../data/evaluation/dvids-camera-print-references.json) · [Displayed spiral album](https://www.dvidshub.net/image/794469/lt-col-david-butler-2) · [Flood-damaged album](https://www.dvidshub.net/image/385119/japan-road-repair)

We also evaluated the published DocQuadNet archival document detector as an independent verifier. At a 96% overlap threshold between its paper outline and PhoSca’s crop, 4 of 32 additionally accepted camera crops and 3 of 9 pocket crops missed 95% overlap with the reference paper. This agreement alone would release incorrect crops. [DocQuadNet model card](https://huggingface.co/agusnieto77/docquadnet-256-entropia)

The EyCon archive project reported that it extracted about 80% of photographs from a mixed corpus of albums and newspapers. Its publication describes misses and layout-specific difficulties. It evaluates extraction for archival use and gives no corresponding 90% or 95% outer-paper overlap score for the PhoSca test sets. [EyCon dataset paper, section 4.1](https://reference-global.com/article/10.5334/johd.213)

The final second pass raised the staged camera test from 165 to 179 of 197 matching JPEGs at 90% overlap and from 116 to 128 at 95%. It counted 40 of 42 pages correctly, up from 38. The DVIDS and pocket results above stayed the same after adding the second pass.

Two additional sets used distinct source images to depict an album within a single mounted photographic print. An early second pass split 12 of 24 rimmed prints. The final version preserved all 24 at 95% overlap and returned exactly one crop on each page. A separate 24-image set included borderless prints, asymmetric rims and textured backing. The final version preserved all 24 physical prints at 95%. Six extra crops remained across that set. A variant of the same 24 inputs added color or exposure changes and a colored object outside the print. All 24 passed 95% and five extra crops remained. Both extra-crop counts matched v35.

## ScanSplitter public benchmark

We also ran PhoSca and the published ScanSplitter v7 locally on the same independently generated fixtures. On the 47-page robustness holdout, PhoSca returned the expected count on **46 pages (97.9%)** and ScanSplitter on **35 (74.5%)**, reproducing its published count. PhoSca missed the single print on the third Polaroid case. This comparison measures count only. On the four countable DVIDS scenes, ScanSplitter counted three correctly and PhoSca counted zero. [Published robustness results](https://github.com/Madnex/ScanSplitter/blob/6ccd3c8ea2fec66e9ddfcf1552a30787928f994f/benchmarks/results/robust-holdout-v7.md)

Both applications counted all 54 prints correctly across ten mounted-photo fixtures. ScanSplitter labels the image inside the paper. PhoSca's full-print mode preserves the outer paper. We reconstructed visible paper boundaries from the fixture generator's borders, rotations, scalloping and overlap order. The scores below show why the target matters. PhoSca's matches also passed the decoded-JPEG source check. The ScanSplitter measurements use its returned rectangles. Its inner-image result at 85% overlap reproduced the published 45 of 54. [Fixture generator and scoring method](https://github.com/Madnex/ScanSplitter/tree/6ccd3c8ea2fec66e9ddfcf1552a30787928f994f/benchmarks)

| Matches on 54 prints | PhoSca full-print JPEG | ScanSplitter v7 |
| --- | ---: | ---: |
| Outer paper at 90% overlap | 44 | 0 |
| Outer paper at 95% overlap | 36 | 0 |
| Inner image at 90% overlap | 7 | 40 |
| Inner image at 95% overlap | 5 | 34 |

## Desktop verification

The camera graph and its external weights add 124,085,553 bytes. The desktop CPU export and the training checkpoint produced the same 206 detections on 47 independent images at a 0.50 confidence threshold. The lowest matched mask overlap was 99.93%. This comparison measures export fidelity.

Cropping code at commit `2877d9f` passed all 419 backend tests and all 14 frontend tests in a clean checkout. The Windows desktop backend imported a public museum page from a watched folder and served four JPEGs with the same hashes as the evaluated outputs. Explicit approval persisted across reload, the order list dropped from one outstanding page to zero, and folder export wrote four files with matching hashes.
