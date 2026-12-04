# Local photo cropping v33

Run a fresh scan to use the new cropper. PhoSca applies a transformer to the original color scan, matches each print to the existing detector when the match is unique, and measures the proposed paper edges at native resolution. It keeps the visible mask for occluded and rounded stock. Touching prints with no measurable seam go to review. Source JPEGs can clear ordinary review when independent evidence supports the actual saved crop. The physical full-print and image-only variants have separate release requirements.

## Customer evaluation

All 101 supplied files retained their original SHA-256 hashes. Two pairs were byte duplicates. Of the 99 distinct pages, 84 had unambiguous manual counts. An independent source-only annotation pass covered 21 distinct pages, including all eight reported examples. The same labels and matching rules were used for every version. The customer images, labels and saved JPEGs were used exclusively for evaluation.

| Desktop outcome | Original v31 | v32 | Final v33 |
| --- | ---: | ---: | ---: |
| Exact number of prints on 84 pages | 21 | 30 | 61 |
| Correct saved crops on the 15 systematically sampled pages, 69 prints | 32 | 36 | 49 |
| Correct saved crops on eight reported examples, 36 prints | 17 | 19 | 28 |
| Correct saved crops on all 21 distinct outlined pages, 97 prints | 42 | 48 | 69 |
| Saved crops meeting the stricter 95% overlap on those same 21 pages | 35 | 39 | 50 |

A correct crop in the 90% rows has at least 90% intersection over union with the labeled outer physical print. Matching is one to one. The original v31 figures use the recorded outline for crops with an export. For v32 and v33, the evaluation also checked that the downloaded JPEG pixels matched the source warp. The 15-page and eight-page groups overlap. Exact counts measure an easier task than accurate crops.

On the 21 pages, v33 returned 98 detections and 96 downloadable JPEGs. Seven JPEGs cleared ordinary review. All seven passed 90% and six passed 95%. Of the 69 crops that passed 90%, 62 still prompted. All 21 pages prompted, including ten on which every crop passed 90%. On the larger count-only group, 17 pages had too few detections and six had too many. These results fall short of 99% customer accuracy and unattended business use.

## Independent albums and regression fixtures

The Met Libraries Herzfeld album evaluation used 15 predetermined pages and 52 independently outlined prints. V33 returned exactly 52 JPEGs. All 52 passed 90% overlap and 50 passed 95%. All 19 crops released automatically passed 95%, including six cleared by the final mounted-print check. The remaining 33 correctly cropped prints prompted. Every page prompted. V32 returned 63 JPEGs, matched 49 at 90% and had the right count on ten pages. [Met Libraries collection](https://libmma.contentdm.oclc.org/digital/collection/p16028coll11/id/7999)

The Minnesota Historical Society McHie album supplied a separate family-album evaluation with 15 pages, 27 physical prints and four genuinely empty leaves. V33 counted all 11 photo-bearing pages correctly and returned unwanted crops on two empty pages. Eighteen JPEGs passed 90% and 16 passed 95%. Both unflagged crops passed 95%. All pages prompted. These research scans remain local. [Minnesota Historical Society collection](https://storage.googleapis.com/mnhs-finding-aids-public/library/findaids/00057.html)

The desktop gave a reason on each of the 51 outlined customer, Met and Minnesota pages. An individual crop triggered edge review on 47 pages, two pages lacked a JPEG for a detected outline, and two pages returned no photos. One flagged crop is enough to put a page in the queue, even when every other crop on the page is ready.

All 129 distinct pages in these three evaluations completed inference with the expected local model hashes. The final desktop run had 177 downloadable JPEGs on the 51 fully processed pages. Every JPEG was byte-identical to its counterpart in the preceding v33 evaluation. Of the 28 crops automatically accepted, 28 passed 90% overlap and 27 passed 95%.

| Development comparison using actual JPEG footprints | Correct / reference at 85% | Fully correct pages at 85% | Correct at 95% |
| --- | ---: | ---: | ---: |
| Historical archive | 133 / 139 | 29 / 34 | 120 |
| Development split | 185 / 186 | 47 / 48 | 178 |
| Paired archival pages | 17 / 18 | 6 / 7 | 15 |
| Separate Miami album | 14 / 14 | 9 / 9 | 14 |

The touching-stock guard passed the locked 16-page suite with 18 matched instances and zero unsafe ready modes. The 14-page stress suite matched all 50 final instances. One previously observed subpixel full-print error remained among the geometrically ready outputs. Geometry checks alone cannot establish that every print on the page was found.

Across 112 public regression pages with 400 output crops, requiring agreement between the transformer, the physical paper edges and the saved JPEG raised automatic approvals from 161 to 189. All 28 additional approvals exceeded 97.9% overlap with their source labels. Of the 189 approvals, all exceeded 90% and 188 exceeded 95%. Complete pages cleared for automatic use rose from 16 to 18.

## Alternatives tested

On an independent group of 16 public pages, a SAM 2.1 Tiny refinement produced 46 of 58 correct crops at 90% overlap, compared with 56 from the selected pipeline. Using its output only when both methods agreed tied the selected pipeline and added about 1.8 seconds per page on the test CPU. Higher-resolution 720-pixel transformer models reduced correct detections on the 34-page historical archive from 133 to 130 or 124, depending on training. On ten separately outlined sides of the Holladay color album, the 480-pixel model and both 720-pixel models each found all 37 prints at 85% overlap, with 35 at 95%. The desktop release uses the 480-pixel model. [UCF Holladay source packet](https://vlp.cah.ucf.edu/instructionalmaterials/UCF-VLP-JohnMichaelDandridgeHolladayPacket.pdf) · [Meta SAM 2](https://github.com/facebookresearch/sam2)

A separate crop-quality classifier learned from 3,211 labeled examples on one Princeton album. Its cutoff was fixed on 1,319 examples from another album before testing on 50 separate archive, paired and Miami pages. It cleared zero additional crops out of 77 awaiting review. A lower cutoff approved joined prints and clipped edges in the calibration album, including a crop with only 46.4% overlap. The desktop retains the measured-edge checks. A separate test restored six nonoverlapping outlines that only the earlier detector found on 41 archival pages. None met 90% overlap. [Research on predicting mask quality](https://openaccess.thecvf.com/content_CVPR_2019/html/Huang_Mask_Scoring_R-CNN_CVPR_2019_paper.html)

## Desktop verification

The committed backend passed 412 tests and the frontend passed 14. A clean Windows desktop backend imported a public museum page through a watched folder using its normal model and thread settings. It served four JPEGs identical to the evaluated files. Approving the page once persisted across a reload, and the folder export wrote all four files with matching hashes.

## Model and data provenance

The model starts from RF-DETR Seg Small. Training used 75 pre-existing authorized pages, 75 Princeton album sides with 335 marked prints, and 284 derived layouts. The first stage used 253 pages for 18 epochs at 480 pixels with seed 3301. The second stage started from the best first-stage checkpoint and used 434 pages with 1,504 print masks for ten epochs with seed 3303. The 48 validation pages and nine Miami pages stayed out of training. The Princeton ledger contains source URLs, image hashes and normalized polygon vertices. The museum images stay at the source. Image courtesy of the Princeton University Art Museum. [Princeton annotation ledger](../data/segmentation_training/princeton-physical-prints-v33.json) · [Museum image access](https://artmuseum.princeton.edu/art/our-collections/image-use-and-access)

The Python training stack is separate from the desktop runtime. PhoSca uses ONNX Runtime and verifies the local graph and its external FP32 weights. The two files total 124,085,307 bytes. Across 48 development pages, the desktop CPU runtime returned all 186 native-framework instances at confidence 0.20, 0.50 and 0.70. The minimum matched mask overlap was 99.9898%. This measures export fidelity. [Model manifest](../models/manifest.json) · [Model and license notice](../models/RF-DETR-NOTICE.md) · [RF-DETR segmentation documentation](https://rfdetr.roboflow.com/latest/learn/run/segmentation/)
