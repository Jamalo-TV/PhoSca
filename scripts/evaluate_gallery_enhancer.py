"""Measure the shipping Gallery pixel kernel on repeatable, paired photographs."""

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parents[1]
RUN_KERNEL = """
import { readFileSync, writeFileSync } from 'node:fs';
import { restorePhoto } from './frontend/src/restoration.js';
const [width, height, strength, auto, detail] = process.argv.slice(1).map(Number);
const source = new Uint8ClampedArray(readFileSync(0));
const result = new Uint8ClampedArray(source.length);
restorePhoto({width, height, strength, automatic: Boolean(auto), detail: Boolean(detail),
  read: (y, rows) => source.subarray(y * width * 4, (y + rows) * width * 4),
  write: (band, y) => result.set(band, y * width * 4),
});
writeFileSync(1, result);
"""


def restore(rgb, strength, automatic, detail=False):
    h, w = rgb.shape[:2]
    rgba = np.asarray(Image.fromarray(rgb).convert("RGBA"))
    result = subprocess.run(
        ["node", "--input-type=module", "-e", RUN_KERNEL, str(w), str(h), str(strength), str(int(automatic)), str(int(detail))],
        cwd=ROOT, input=rgba.tobytes(), stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]


def scores(reference, candidate):
    return (peak_signal_noise_ratio(reference, candidate, data_range=255),
            structural_similarity(reference, candidate, data_range=255, channel_axis=2))


def evaluate(name, source, seed):
    reference = np.asarray(Image.fromarray(source).convert("RGB"))
    h, w = reference.shape[:2]
    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 6, (h, w, 1))
    faded = np.uint8(np.clip(np.rint(45 + .68 * reference + grain), 0, 255))
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    draw.line([(w*.72, h*.05), (w*.69, h*.48), (w*.66, h*.91)], fill=255, width=2)
    draw.line([(w*.08, h*.29), (w*.16, h*.38), (w*.28, h*.55)], fill=128, width=1)
    for x, y in zip(rng.integers(5, w-5, 20), rng.integers(5, h-5, 20)):
        draw.ellipse((x-1, y-1, x+1, y+1), fill=255)
    labels = np.asarray(mask)
    damaged = labels > 0
    mixed = faded.copy()
    mixed[labels == 255] = 224
    mixed[labels == 128] = 28
    fixed = restore(mixed, .8, True)
    before, after = scores(reference, mixed), scores(reference, fixed)

    scratches = reference.copy()
    scratches[damaged] = mixed[damaged]
    repaired = restore(scratches, 0, True)
    mask_error = lambda rgb: np.abs(rgb[damaged].astype(float) - reference[damaged]).mean()
    collateral = np.any(repaired != scratches, axis=2)[~damaged].mean() * 100
    clean_drift = np.abs(restore(reference, .8, False).astype(float) - reference).mean()
    blurred = np.asarray(Image.fromarray(reference).filter(ImageFilter.GaussianBlur(1.5)))
    blur_gain = scores(reference, restore(blurred, 0, False, detail=True))[0] - scores(reference, blurred)[0]
    print(f"{name:10} {before[0]:5.2f} -> {after[0]:5.2f}   {before[1]:.3f} -> {after[1]:.3f}   "
          f"{mask_error(scratches):5.1f} -> {mask_error(repaired):5.1f}   {collateral:5.2f}%   "
          f"{clean_drift:5.2f}   {blur_gain:+5.2f}")


if __name__ == "__main__":
    print("Image       mixed PSNR dB     mixed SSIM      scratch-mask MAE    off-mask   clean MAE   blur dB gain")
    for i, (name, source) in enumerate([("camera", data.camera), ("astronaut", data.astronaut),
                                        ("coffee", data.coffee), ("text", data.text)]):
        evaluate(name, source(), 9401 + i)
    print("Additional photographs held out during tuning")
    for i, (name, source) in enumerate([("chelsea", data.chelsea), ("rocket", data.rocket),
                                        ("moon", data.moon), ("page", data.page)]):
        evaluate(name, source(), 17801 + i)
