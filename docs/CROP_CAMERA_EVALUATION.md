# Camera capture and paper-edge evaluation

On the supplied album pages, PhoSca finds the exact print count on **68 of 84 pages (81.0%)**. It produces a correct saved JPEG for **76 of 97 outlined prints (78.4%)**, including **35 of 36 (97.2%)** in the eight reported examples. All 21 outlined pages still enter review. These results support a supervised workflow. They fall short of the 99% goal for unattended processing.

## Customer test

| Outcome | Original v31 | v33 | Prior branch release | With the paper-edge model |
| --- | ---: | ---: | ---: | ---: |
| Exact print count on 84 countable pages | 21 | 61 | 68 | **68** |
| Correct saved crops on the 15 systematically sampled pages, 69 prints | 32 | 49 | 49 | **49** |
| Correct saved crops on the eight reported examples, 36 prints | 17 | 28 | 31 | **35** |
| Correct saved crops on all 21 distinct outlined pages, 97 prints | 42 | 69 | 72 | **76** |
| Saved crops at 95% overlap on those 21 pages | 35 | 50 | 51 | **58** |

A correct crop overlaps the manually traced outer paper by at least 90% intersection over union. Each label can match only one detection. From v33 onward, the evaluator decoded the served JPEG, checked its dimensions and compared its pixels with the original page after applying the recorded perspective transform. The 15-page and eight-page groups overlap. Of 101 source files, 99 were distinct and 84 had unambiguous counts. All 101 original hashes matched before and after evaluation. These scans and their labels were used exclusively for testing. [Previous evaluation and baseline methodology](CROP_V33_EVALUATION.md)

Nine countable pages had too few detections and seven had too many. The 21 detailed pages yielded 95 detections and 93 downloadable JPEGs. Of the 93 JPEGs, 76 correctly matched distinct physical prints (81.7%) and 17 failed the match (18.3%). Of the 97 reference prints, 21 lacked a correct JPEG. At 50% overlap, 91 of the 97 prints matched a JPEG. Six crops cleared ordinary review, and all six exceeded 95% overlap. The app still flagged 70 of the 76 correct crops. It requested review on 14 pages where every crop passed 90%, including ten where every crop passed 95%.

We reran the build at `d798158` on all 99 distinct customer scans after freezing the studio-card and repeat-review changes. Every scan retained the same detection count as the paper-edge release. Across the 21 manually outlined pages, all 93 JPEG hashes, crop coordinates, selected variants and first-scan review decisions matched the preceding evaluation. All 101 supplied files retained their original hashes.

The Windows preview at `c56a7df` completed a further frozen run on all 99 distinct scans. Every detection count matched `d798158`. On all 21 detailed pages the saved JPEG hashes, crop coordinates, selected variants and first-scan review flags also matched. The changes to studio cards, gray scales, camera previews and repeat approval brought no further first-scan gains on this customer set. We checked all 101 source hashes again after the run.

## What changed

PhoSca uses the archival detector for monochrome or uniformly tinted captures. On pages with locally distinct colors it uses the camera-trained detector to locate physical prints. A second transformer supplies an alternative outline for each unique match. PhoSca compares the proposed paper edges, their midpoint and the surrounding material on the original scan. It adopts a different outline only when the native edge measurements improve. Rounded and occluded prints retain their visible masks. A malformed edge fragment can be discarded while the other prints on the page finish processing.

The archival detector sometimes outlines a whole album leaf on a monochrome-looking camera capture. When material beside at least two of its edges differs in color from the interior at similar brightness, PhoSca straightens the region and runs its existing camera detector again. It maps separated prints back to the original scan. A measured paper rim on opposing sides protects a single photograph that depicts an album. A neighboring crop that closely agrees with a recovered print keeps its original outline.

An ordinary full-print JPEG can clear an aspect-ratio warning when the registered transformer agrees with the saved outline, the source shows all four paper edges and corners, and the protected-content, nearby-print and JPEG checks pass. A customer who explicitly approves a page can keep that approval when a review rule changes. The stored approval binds the source page, the included photos, their outlines, the selected variants and the JPEG bytes. Edits and rescans invalidate it.

The review screen identifies which JPEG bytes the operator saw. If a scan replaces a JPEG while that screen is open, confirmation asks the operator to reload. Once the operator approves a page, PhoSca records the approval for each visible photo. Editing or removing one outline preserves approval for the unchanged photos. A change to the source, outline, selected variant or JPEG reopens that photo for review. Production export requires confirmation of the edited page and its photo count. Pages approved by the previous release acquire individual approvals on their first edit when the saved outputs still match.

PhoSca also records the source, outline and output JPEG for individually detected transformer proposals. Replaying the review decision on 1,407 saved exports across 469 public evaluation pages cleared 13 additional crops and seven complete pages. All 13 exceeded 97.6% paper overlap and passed the source-pixel check. All seven pages had the correct count and every crop exceeded 95% overlap. The replay includes repeated variants of the same sources. The customer test had no additional automatic clearances.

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

On the two 47-page robustness splits we replayed the pinned public generator and recovered its paper geometry, including overlaps, clipped slivers and the camera transform. The reconstructed inner rectangles reproduced the published labels before we compared any predictions. The holdout yielded 176 of 179 saved full-print JPEGs at 90% overlap and 166 at 95%. The separate development split yielded 153 of 155 at 90%, 145 at 95% and 47 correct counts. All 15 pages marked ready across both splits had the correct count and all crops passed 90%. [Pinned fixture generator](https://github.com/Madnex/ScanSplitter/blob/6ccd3c8ea2fec66e9ddfcf1552a30787928f994f/benchmarks/_build_robustness.py)

## Candid family albums and faint paper

Seven independently sourced Wikimedia Commons views included collaged portraits, lifted plastic, scalloped prints, aged mounts and closed albums. We recorded visible paper and unambiguous counts before inference. PhoSca saved 10 of 13 traceable prints at 90% overlap and six at 95%. It counted two of four countable views correctly. It missed both prints in an aged spread and extracted a false photo from a closed blue cover. All seven views went to review. A scenic inset on a second closed cover could not be identified reliably from the source and has no count label. [Source images, credits and frozen outlines](../data/evaluation/commons-family-album-references.json)

We rendered two additional 48-page sets with known physical paper, illumination gradients, shadows and paper close in tone to its backing. The first used ScanSplitter image textures. The independent set used different museum imagery and varied the four margins, paper tone and shadow independently.

| Faint-paper result | Prior crop | Current crop |
| --- | ---: | ---: |
| Matching JPEGs on the first set, 90% / 95% overlap | 54 / 45 of 64 | 57 / 48 of 64 |
| Matching JPEGs on the independent set, 90% / 95% overlap | 67 / 63 of 75 | 68 / 63 of 75 |
| Correct counts on the two sets, each 48 pages | 47 / 48 | 47 / 48 |
| Incorrect ready pages on the first set | 2 of 11 | 0 of 9 |
| Incorrect ready pages on the independent set | 1 of 14 | 1 of 14 |

When only three paper rims are visible, PhoSca checks whether both adjoining paper edges continue past the proposed fourth side. In 156 deliberately clipped test crops this caught 10, with zero alerts on 39 corresponding intact controls. When the image lies inside a wider, pale rim, PhoSca looks for a second edge on at least three sides. The change in tone must have a consistent direction and must end at two corners. The expanded crop retains a review request. On six deliberately inset museum-image controls, the recovered outlines improved from 75–80% overlap to 92–100%, rounded to whole percentages. On 39 borderless prints rendered on separate pale mounting cards with a cast shadow, the test expanded none. One of 14 ready pages in the independent set still contained an incorrect crop.

We tested Grounding DINO Tiny as a local second detector with the fixed prompt “photograph. album cover. open book.” At a phrase score of 0.25, its photograph boxes matched five of the 13 Commons references at 50% rectangular overlap. PhoSca’s boxes matched all 13 at that threshold. Grounding DINO counted the two prints in the aged spread, but also called three objects photographs on the closed blue cover. On National Archives worktable scenes it reported a photograph on every one of eight empty views. These results give it no role in automatic approval. [Official pretrained detector](https://huggingface.co/IDEA-Research/grounding-dino-tiny)

We also tested two independent foreground segmentations initialized on opposite sides of the proposed outline. Both could follow the inner photographic image and miss a physical rim. Changing lighting digitally and repeating the two learned detector views also produced strong agreement on incorrect borders. Neither agreement test met the precision needed to waive operator review. [GrabCut paper](https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/)

A separate four-corner model trained on 22,644 perturbed crops from 784 public training pages. Checkpoint selection used 1,037 crops from 48 other public pages, with disjoint image hashes. Replacing every returned outline with this model raised the staged camera geometry score from 179 to 192 of 197 at 90% overlap. On plastic pockets it fell from 132 to 100 of 141. Even when three differently positioned views agreed and the source showed strong edges, the model accepted ten incorrect catalog-card detections in an additional 42-page challenge. Those cards included photographic thumbnails printed directly on the cards. The corner model remains experimental.

The shipped caption check recognizes isolated dates and short handwriting on plain stock, including when the detectors agree on the card's shape. In a replay of 1,659 public outputs, it moved five non-photo outputs back into review and kept every correct crop's previous decision. All five were on public pocket pages. A fresh run marked two pocket pages ready and both were correct. Four incorrect individual outputs still lacked a warning on pages that did require review.

## Blank forms and illustrated catalog cards

The 42-page catalog-card challenge mixes 61 separate photographs with 107 cards. Some cards carry a photographic thumbnail. The second pass checks for evenly spaced blank fields and separate lettering on uniform stock. It omits a confirmed blank form and records its outline. If another candidate on the page shares the same printing, PhoSca keeps the JPEG and asks whether there is a separate photo on that card. The operator can confirm it or remove the outline. Matching uses local SIFT features and a geometric consistency check. [OpenCV feature matching documentation](https://docs.opencv.org/4.x/d5/d6f/tutorial_feature_flann_matcher.html)

| Saved JPEG or review outcome | Before form recognition | With form recognition |
| --- | ---: | ---: |
| Reference prints matched at 90% paper overlap | 61 / 61 | 61 / 61 |
| Reference prints matched at 95% paper overlap | 58 / 61 | 58 / 61 |
| Extra JPEGs | 96 | 74 |
| Pages with the correct count | 6 / 42 | 7 / 42 |
| Incorrect crops carrying no individual warning | 33 | 10 |
| Incorrect pages marked ready | 2 of 3 | 1 of 2 |

The production pipeline removed 22 blank forms. It recognized the shared printing on another 44 illustrated cards. The remaining incorrect ready page had no recognized blank form to compare against. A broader classifier trained on 12,108 public examples also identified genuine street-sign and low-light photos as documents. The release uses the source measurements and requires an operator decision for illustrated items with matching printing. At commit `2331e84`, processing all 99 distinct supplied scans yielded 72 of 97 correct crops and six automatically accepted JPEGs.

We also tested 18 actual portfolio scans from the Heinrich Wölfflin collection at the University of Zurich. We selected six covers and twelve art reproductions at evenly spaced positions in the two published file lists. We recorded counts for all 18 and traced eight unambiguous paper boundaries before running PhoSca. The app found one item on each reproduction page and five of the six covers correctly yielded zero. It flagged the extra item on the sixth cover. All eight traced prints produced a saved JPEG with at least 95% physical-paper overlap and matching source pixels. Seven of those eight correct JPEGs still carried a warning. [FoNDUE collection, CC BY 4.0](https://github.com/FoNDUE-HTR/FoNDUE_Wolfflin_Fotosammlung/tree/40e10ceccfba805ba4244d76af1236cf8255bc06) · [Test inputs and reference outlines](../data/evaluation/uzh-portfolio-references.json)

## Second pass on the four paper edges

PhoSca now samples each proposed edge three times from the original scan, at different positions and scales. A small local model estimates where the paper ends along each strip. PhoSca fits a line through those estimates and intersects adjacent lines to recover the corners. It keeps independently measured edges, skips operator edits, and vetoes adjustments that enter a neighboring print or remove a wide strip of pale paper. PhoSca applies the resulting transform to the full-resolution scan for export. The use of a learned local estimate followed by geometric line fitting draws on published line-refinement work. [Pautrat et al., CVPR 2023](https://rpautrat.github.io/deeplsd.html)

The model trained from scratch on 89,447 strips drawn from 1,040 distinct training images. Checkpoint selection used 7,000 strips from 80 separate validation images. The ONNX artifact is 439,437 bytes. Its CPU output differed from the training model by at most 0.000012 strip pixels across 2,400 tested edge locations. [Model and split provenance](../models/print-edge-lines.training.json)

| Public reference prints | Previous JPEGs at 90% / 95% paper overlap | With the edge model |
| --- | ---: | ---: |
| Staged camera captures, 197 | 179 / 128 | **187 / 166** |
| Plastic pockets, 141 | 132 / 106 | **134 / 125** |
| ScanSplitter robustness holdout, 179 | 176 / 166 | **177 / 172** |
| First faint-paper set, 64 | 57 / 48 | **57 / 52** |
| Independent faint-paper set, 75 | 68 / 63 | **68 / 65** |
| Ten mounted-photo fixtures, 54 | 44 / 36 | **44 / 36** |
| Genuine prints among catalog cards, 61 | 61 / 58 | **61 / 61** |
| Wikimedia family album references, 13 | 10 / 6 | **11 / 7** |

The desktop pipeline produced the JPEGs in this table. On 20 further University of Zurich scans chosen by a fixed hash ordering, the previous release matched eight of nine manually traced prints at 90% overlap. The new release matched all nine. Eight met the stricter 95% threshold in both releases. Both counted 18 of the 20 pages correctly. All five covers and fifteen reproductions had count references before either release processed them. [Collection and license](https://github.com/FoNDUE-HTR/FoNDUE_Wolfflin_Fotosammlung/tree/40e10ceccfba805ba4244d76af1236cf8255bc06) · [Reference outlines and source identifiers](../data/evaluation/uzh-paper-lines-references.json)

To clear a customer review automatically, the new path checks that the exposed album backing continues beyond all four edges and that photographic tones fill the interior. It also checks the detector outline, neighboring crops, active model hash and saved JPEG. A catalog card with a printed thumbnail remains a difficult case. On the 42-page mixed-card challenge, one incorrect page still showed as ready.

Two further public tests exposed limits on automatically removing review prompts. A DINOv2-Small classifier fitted on 12,108 public examples and calibrated on 2,604 separate examples identified 42 illustrated catalog cards as photos. It also labeled six genuine photographs of album pages as documents in each of three copy-photo controls. A search that removed known prints from a page and ran the detector again found 33 additional outlines across six public cohorts. None matched a missed reference print at 50% overlap. Both experiments stayed outside the release. [DINOv2 model documentation](https://huggingface.co/facebook/dinov2-small)

## Printed illustrations and wide photograph borders

We rendered 96 additional test pages using 29 public Minnesota image textures, with 72 separate prints and 24 non-photographic items. The reference outline marked the physical paper, including wide and low-contrast borders. An illustrated catalog form had zero reference prints. A separate photographic reproduction of that form had one. Reference outlines, counts and source hashes were fixed before the desktop run.

The desktop produced the right count on 80 of 96 pages. Of 72 reference prints, 69 had matching saved JPEGs at 95% overlap. The app warned about 46 of those 69 and produced 13 extra JPEGs. Of the 30 pages it marked ready, seven showed an illustrated form that it had counted as a photo.

We tested three independent ways to inspect doubtful crops. Tracing the surrounding album paper verified 52 previously flagged outputs at 95% overlap in the earlier public tests. On additional controls it also accepted an inset photo and a printed card. Docling Heron, applied both to the full page and to each crop, sometimes identified the illustrated part of a wide-bordered print as the entire photo. In one case the accepted outline overlapped only 55% of the physical print. [Suzuki and Abe on contour tracing](https://www.sciencedirect.com/science/article/pii/0734189X85900167) · [Official Docling Heron model](https://huggingface.co/docling-project/docling-layout-heron)

A separate local segmentation model trained on 17,214 windows from 1,040 public training images. Checkpoint selection used 2,340 windows from 80 different source images. Its mean mask overlap on validation positives was 94.6%. On the 96-page challenge, evaluating three different views of each saved crop still confidently accepted an illustrated form and rejected a genuine photographic copy of a catalog. Moving the outline to the model's estimate also lost correct paper boundaries on both faint-stock tests. These experiments did not qualify for use in first-scan approval or export.

## Studio portraits photographed beside a color guide

The camera detector sometimes stops at the portrait inside a studio card, cutting off the photographer's credit. When PhoSca sees six equally spaced color patches outside a single light card, it checks whether three brightness thresholds trace the same four paper edges and the archival detector agrees with that outline. A second paper band around the inner image can identify a separate photo mounted on a larger board. The final check compares the measured card against the crop that would actually be saved, after the ordinary paper-edge refinements. PhoSca expands a clipped crop, flags the change and preserves an already matching JPEG and its review decision. [Kodak color separation guide](https://www.kodak.com/en/motion/page/color-separation-guides-and-gray-scales/) · [Columbia Libraries on positioning a guide and scale](https://www1.columbia.edu/sec/cu/libraries/bts/digital_scriptorium/technical/image_contribution/standards.html)

| Digitized cards with a saved JPEG at 95% paper overlap | Previous branch | Final branch |
| --- | ---: | ---: |
| Nine evenly spaced cards from Zürich album GKN 440 | 4 / 9 | 7 / 9 |
| Remaining cards from the same album | 20 / 32 | 24 / 32 |
| Both published cards from a second album, GKN 441 | 1 / 2 | 1 / 2 |

On GKN 440, both versions found 33 of the 41 cards. Seven previously clipped JPEGs gained their outer paper. The other JPEGs matched their previous hashes, and all 41 pages kept their previous review state. The second album is a separate test from the same institution. Its two JPEGs and review decisions also matched the preceding release. The 43 source scans have public identifiers, checksums and manually traced outlines. [First album](https://doi.org/10.7891/e-manuscripta-63837) · [Second album](https://doi.org/10.7891/e-manuscripta-37294) · [Reference outlines](../data/evaluation/zb-zurich-portrait-references.json)

On 64 additional rendered controls, the criteria rejected the illustrated forms, labels and larger album leaves as alternative card boundaries. On another 45 controls containing a portrait mounted on a second piece of stock, the source measurements vetoed all four larger mounts proposed with high confidence by the archival detector. The color-guide test did not activate on 556 earlier public scan paths.

We also tested whether agreement between both detectors and the measured card would justify clearing review. Three of the 43 real scans passed that agreement test, including one incorrect outline. None of the three passed the additional checks for exposed backing and photographic tones. The release preserves the existing first-scan review decision on matching cards.

When a detector also boxes individual color patches, PhoSca now checks each extra box against the positions of the six measured patches. It can recover the card when the archival detector and the paper contour agree and every other box is accounted for. On GKN 440, detected cards rose from 33 to 35 out of 41. Verified JPEGs at 95% overlap rose from 31 to 33. Both recovered cards went to review. All 35 pre-existing JPEGs across the two albums kept their previous hashes, and all 43 pages kept their previous review state. [Reference outlines and source scans](../data/evaluation/zb-zurich-portrait-references.json)

## Calibration scales and camera thumbnails

The six published Eaton album views include five open spreads and one closed cover. In the previous release, each spread produced an extra JPEG of the digitization gray scale. The new filter checks the narrow source strip near the frame margin for regularly spaced, neutral steps from light to dark. It removed the extra JPEG on all five spreads. All 20 real-photo JPEGs retained their exact bytes. All 20 matched the traced paper at 90% overlap, and 19 matched at 95%. The number of correct photos flagged fell from 11 to 10. All six pages still requested review, and the closed cover still produced a false photo. [Eaton family album](https://dp.la/item/9cabbfbcc3f25061f7ba2b62f4460f30) · [Kodak gray-scale specification](https://www.kodak.com/en/motion/page/color-separation-guides-and-gray-scales/)

The filter removed five proposals out of 1,557 across 675 public page views in 24 evaluation groups. All five were the Eaton scales. It retained all 1,403 traced print outlines, including ones missed by detection. These groups include rendered and repeated views. On a separate controlled test it identified all 64 rendered scales across four orientations. It preserved all 168 comparison items, including photographic panoramas, contact sheets assembled from real prints, and crops that included a scale alongside actual image content.

Five camera photographs of the Dzhalil family album previously failed at import. The camera stored a full-size photograph alongside a tagged thumbnail in each JPEG. Both upload validation and cropping now use the original frame when the MP Index identifies the additional frames as dependent VGA or Full HD thumbnails. All five originals imported at their full displayed resolution. The desktop app saved ten of the eleven fully visible print appearances at 90% overlap, and nine at 95%. It counted three of four unambiguous views correctly. The five views repeat the same four physical prints. The fourth view includes a clipped second print and has no count label. All five pages needed review. [Album images, credits, checksums and outlines](../data/evaluation/eaton-dzhalil-album-references.json) · [CIPA Multi-Picture Format registry](https://www.cipa.jp/std/documents/e/CIPA_DC-007-SepDoc_E.pdf#page=4)

A further test asked the local Qwen visual model to judge both the full page and an enlarged crop, with the answer choices reversed on a second pass. Among 60 pairs with a correct outer boundary and an incorrect inner boundary, the model preferred the correct one 47 times. Across 268 public saved candidates, no review warning met the 90% confidence requirement in both answer orders. A separate test of two detectors and three page views recovered plausible new candidates at 90% overlap on five previously missed pages. The same agreement rule proposed crops on 19 labeled empty pages. Both experiments leave first-scan approval with the existing policy. [Qwen3-VL model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

A wide print can now retain explicit operator approval when a different outline is removed, even when its aspect ratio originally triggered review. The API tests cover both current and legacy page confirmations, a changed JPEG, changed coordinates, a missing file and export after reconfirming the edited page.

## Desktop verification

The camera graph and its external weights add 124,085,553 bytes. The desktop CPU export and the training checkpoint produced the same 206 detections on 47 independent images at a 0.50 confidence threshold. The lowest matched mask overlap was 99.93%. This comparison measures export fidelity.

The release at `f5baacb` passed all 14 frontend tests. All 431 backend tests passed in a clean checkout at `c5bc89f`, which adds explicit database settings to one test. The packaged Windows application opened its enterprise interface in WebView2 and closed cleanly. The desktop backend imported a public museum page from a watched folder and served four JPEGs with the same hashes as the evaluated outputs. Explicit approval persisted across reload, the order list dropped from one outstanding page to zero, and folder export wrote four files with matching hashes.

At `50b9cc8`, all 434 backend tests and all 14 frontend tests passed in a clean checkout. The rebuilt Windows app opened in WebView2. The watched-folder test exported the same four museum JPEGs after approval. Removing one outline reopened the page for confirmation and left zero warnings on the three unchanged photos. After confirmation, all three exported JPEGs matched their original hashes.

The application at `d798158` passed all 438 backend tests, including the optional ONNX training-switch test, and all 14 frontend tests. Its clean Windows build opened in WebView2 and passed the same watched-folder, approval, edit and byte-for-byte export checks.

The Windows preview built from `c56a7df` opened its enterprise page in WebView2. A watched folder imported the public museum scan and produced four JPEGs matching the evaluated bytes. After approval and reload, the order showed zero outstanding pages. Removing one outline left zero photo warnings on the three unchanged photos. Confirming the edited page exported the same three JPEGs. All 14 frontend tests passed. The clean checkout at `10afe2f`, which corrects a panorama test fixture and has the same application code, passed all 444 backend tests.
