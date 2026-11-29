# Restoring old photographs in PhoSca

Open **Gallery → Enhancer Beta** to work on one photograph. Choose a local file or try the included sample, make a repair, compare it with the original, and download a full-size PNG. A family archivist can see where a repair happened, check whether the person still looks familiar, and choose what goes into the exported file.

## How Microsoft’s restoration works

**Training.** Real old prints rarely come with an undamaged copy. Wan and colleagues trained on real old photos, artificially damaged photos, and their clean counterparts. Two variational autoencoders learn representations of damaged and clean images. The paired synthetic examples teach a mapping between those representations. Including real prints on the damaged side helps the mapping transfer beyond the specific noise, blur and JPEG artifacts used during training. A local branch handles small-scale degradation. A mask-aware nonlocal branch can borrow information from distant intact regions to repair a scratch, which is particularly valuable when a tear has destroyed the pixels immediately beside it. [CVPR paper](https://arxiv.org/abs/2004.09484)

**Scratch detection and scale.** The released driver selects either a quality-only model or a scratch-aware model. In the latter path a grayscale U-Net predicts damage. Even with full-size input, the detector resamples its tensor to a short side near 256 pixels, expands the prediction with nearest-neighbor interpolation, and thresholds it at 0.4. The high-resolution restoration path adds patch attention and dilates the mask. A one-pixel scratch on a large scan can disappear during detection. An overly wide mask can also cover a neighboring eyelash or pen stroke. Selecting the high-resolution checkpoint alone cannot restore evidence discarded by the detector. [Detector](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/blob/master/Global/detection.py) · [Global restoration](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/blob/master/Global/test.py)

**Faces.** The driver restores the whole frame, detects and aligns faces using landmarks, runs a face generator on 256- or 512-pixel crops, then warps and blends them back. The separate face prior can produce convincing eyes and hair on a damaged portrait. Whether a generated eyelid or tooth belonged to that person is a different question. The journal paper’s face experiments show how perceptual scores and fidelity to the source can move in different directions. [Pipeline driver](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/blob/master/run.py) · [Face experiments, section IV-D](https://arxiv.org/html/2009.07047v1)

**Operation and evidence.** The reference supports local CPU use and documents an Ubuntu/NVIDIA setup. The released global and face weight archives are listed at 1.9 GB and 653 MB, in addition to the landmark predictor. The driver launches separate programs and exchanges images through stage directories. Those intermediate files help a researcher inspect a run. For an interactive tool they also add startup, disk traffic and cleanup. The authors report reference-based metrics on synthetic damage and human judgments on real prints. They identify uneven illumination as a failure case. Those distinctions matter when evaluating a phone photograph of a glossy album page. [Release assets](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/expanded_assets/v1.0) · [Reference implementation](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) · [Evaluation and limitations](https://arxiv.org/html/2009.07047v1)

## What the Gallery Beta improves

| Problem | Shipped behavior | Tradeoff |
| --- | --- | --- |
| Fine damage disappears at preview scale | Detects light and dark ridges at native resolution. Nearby strong evidence can extend through a fainter section. Larger scans receive additional detection scales. The brush lets the user specify the damaged area directly. | Hair, lettering and scratches can have the same shape. Automatic detection starts off on personal uploads. |
| A global correction changes an intentional look | Samples native noise and luminance percentiles, reduces grain with a color-edge-aware filter, and bounds the tone curve. A narrow cluster of midtones protects subjects such as writing on gray paper. Picking a known neutral patch applies channel curves anchored at black and white. | A single neutral reference corrects an overall cast. Mixed lighting and spatial stains need local treatment. |
| Reconstructing faces can change recognizable features | Repair uses intact source pixels on opposite sides of a mark. It chooses a direction with similar flank colors and weights the samples by distance. Optional sharpening increases supported local contrast within the surrounding intensity range. | Large missing facial features and broad tears need more context than these local samples contain. |
| A thumbnail hides mistakes | A movable split shows the same image area on both sides. At 100%, switch between original and enhanced while keeping the same scroll position. Changing a setting invalidates the previous export. | A new pass starts from the selected original each time. |
| Trying an enhancer creates library records | A cancellable browser worker processes overlapping strips against the same original and tone plan. A browser-decoder fallback runs the identical pixel kernel. Gallery uploads create temporary object URLs. Removing a photo or leaving the tab releases them. | The fallback needs more memory. The Beta accepts still JPG, PNG and WebP up to 24 MP, 12,000 pixels per side and 40 MiB. |

Export produces an 8-bit PNG in the browser’s standard RGB canvas color space, with the displayed orientation, transparency and original pixel dimensions. Scan metadata, high-bit-depth samples and HDR gain maps remain available in the source file. The export contains the rendered pixels. The existing profile and Gallery continue to use their own APIs. The enhancer sends user photos to no endpoint and creates no album, scan, training example or restoration job.

## Comparison with the released examples

The center column below comes from running PhoSca on the damaged panel of Microsoft’s published figure. Each run used Balanced tone and grain with automatic scratches enabled. The right column is the authors’ published result. The source panels are already JPEGs and these historical subjects have no known clean reference, so this comparison supports visual observations. [Original figure](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/blob/master/imgs/0001.jpg)

![Three rows compare the published input, PhoSca Beta, and Microsoft's published result for a school portrait, a street scene, and a heavily cracked couple's portrait.](gallery-enhancer-comparison.webp)

On the school portrait, Microsoft produces a cooler complexion and more defined hair. PhoSca keeps the warm cast until the user identifies a neutral point. On the street scene, Microsoft gives the sky a more uniform tone. The Beta retains more of the paper texture. The couple’s portrait shows the clearest limit. Microsoft removes a network of broad folds that remain visible in the automatic Beta result. For a badly torn print, stronger contextual inpainting would be a substantive quality improvement.

## Paired measurements

The reproducible test adds a known fade, seeded grain, light and dark scratches, and dust to each reference image. It runs the shipping JavaScript kernel at the same Balanced and automatic settings. Higher peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) indicate closer agreement with the pristine pixels. The baseline in both columns is the damaged input. The comparison with Microsoft uses the published images above.

| Reference | PSNR before → after, dB | SSIM before → after |
| --- | ---: | ---: |
| Camera | 20.18 → 25.26 | 0.661 → 0.795 |
| Astronaut | 18.89 → 22.34 | 0.632 → 0.726 |
| Coffee | 18.81 → 21.78 | 0.643 → 0.748 |
| Text | 26.00 → 26.25 | 0.738 → 0.811 |
| Chelsea, held out | 22.49 → 23.96 | 0.741 → 0.833 |
| Rocket, held out | 18.99 → 19.25 | 0.620 → 0.761 |
| Moon, held out | 25.26 → 27.00 | 0.642 → 0.854 |
| Page, held out | 21.18 → 24.24 | 0.767 → 0.836 |

The four held-out images were first evaluated after tuning. Their mean SSIM rose from 0.693 to 0.821. A separate scratches-only test exposes a cost hidden by whole-image scores. On the held-out text page, mean absolute channel error inside the damage fell only from 44.0 to 41.3, and automatic repair changed 2.39% of the undamaged pixels. This is a case for the manual brush. On the clean Chelsea photograph, Balanced also moved color values by an average of 6.84 levels out of 255. The original and the Off setting are valuable controls for an already healthy print.

Run `python scripts/evaluate_gallery_enhancer.py` from the repository root with Node, NumPy, Pillow and scikit-image available. The script also measures clean-image drift and the effect of optional sharpening on mild Gaussian blur. The pixel and file-validation regression tests run with `node --test frontend/tests/restoration.test.mjs`. The in-app sample uses Lav Varshney’s CC0 *Camera* photograph with simulated wear. [scikit-image sample provenance](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

Browser checks against the deployed frontend covered drag-and-drop, comparison, brush input, color sampling, cancellation, navigation during a run and PNG downloads at desktop and phone viewport sizes. A 99 × 53 JPEG with a rotation tag exported upright at 53 × 99. A 6,000 × 4,000 WebP exported at 6,000 × 4,000 with automatic detection enabled. The compatibility decoder produced the same sample pixels as the worker decoder. Only the normal profile and library reads appeared in the API trace.

## Where a subsequent version could improve most

1. **Large tears.** Add a contextual inpainting candidate inside a user-approved mask. Keep the current repair available for comparison, and measure changes outside the mask. The couple’s portrait is a more informative acceptance case than a higher average score on fine scratches.
2. **Uneven illumination.** Collect pairs of the same physical print under directional light and on a flatbed. A correction can then be scored against the paper and against real scene shadows separately. An overall white balance adjustment cannot distinguish them.
3. **Fidelity on real family prints.** Compare methods blind on held-out albums with small faces, handwritten captions and intentional tinting. Record changed letters and facial features, preferences at full size, and peak memory on phones alongside the synthetic metrics. A library rollout would need this evidence.
