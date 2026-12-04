"""Reproduce the 1024-pixel layout detector from the authorized development split."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.pipeline.geometry import order_quad_cyclic, quad_from_polygon


MANIFEST_SHA256 = "f22520dca1803c578f4d8e3fa133d4fd15750e834a707fe1938d2451de794422"
DATASET_SHA256 = "36e76e70322bcfc1c6dc0609ea987f78d232adb532405f91a4a49cdc134fb88f"
STARTING_SHA256 = "2a573ae901cde95d924a17a33302d7eb7bee8999ef4858ed207700d617772e4d"
FIRST_LAYOUT_SHA256 = {
    "train": "60abffbf9790a576aab5905411164f013dc1dadb5530040a631f256dc9987dca",
    "val": "01daf1ec9b1dfa80f697e417ae585c78afec97ce39d66e417d95e244310e6dc3",
}


def verified_splits(manifest_path, source, checkpoint):
    manifest = json.loads(manifest_path.read_bytes())
    ordered = [manifest["train"], manifest["val"]]
    manifest_bytes = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Expected the original 75 training and 16 validation records in their recorded order.")
    train, val = ({row["source_sha256"] for row in records} for records in ordered)
    if train & val:
        raise ValueError("A source capture occurs in both splits.")
    dataset_hash = hashlib.sha256()
    for split in ("train", "val"):
        for record in manifest[split]:
            image = source / "images" / split / record["image"]
            label = source / "labels" / split / image.with_suffix(".txt").name
            # Prepared JPEGs may differ from the original captures named by source_sha256.
            dataset_hash.update(hashlib.sha256(image.read_bytes()).digest())
            dataset_hash.update(hashlib.sha256(label.read_text(encoding="utf-8").encode()).digest())
    if dataset_hash.hexdigest() != DATASET_SHA256:
        raise ValueError("Prepared source images or polygon labels differ from the recorded training run.")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != STARTING_SHA256:
        raise ValueError("Expected the original warm_finetune best.pt starting checkpoint.")
    return manifest


def copy_split_and_extract_patches(source, dataset, split, records):
    patches = []
    for folder in ("images", "labels"):
        (dataset / folder / split).mkdir(parents=True)
    for record in records:
        image_path = source / "images" / split / record["image"]
        label_path = source / "labels" / split / image_path.with_suffix(".txt").name
        shutil.copyfile(image_path, dataset / "images" / split / image_path.name)
        shutil.copyfile(label_path, dataset / "labels" / split / label_path.name)
        image = cv2.imread(str(image_path))
        for line in label_path.read_text(encoding="utf-8").splitlines():
            vertices = np.float32(line.split()[1:]).reshape(-1, 2) * (np.array(image.shape[1::-1]) - 1)
            if len(vertices) < 4:
                continue
            quad, _ = quad_from_polygon(vertices)
            center = quad.mean(axis=0)
            quad = center + .82 * (quad - center)
            sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
            width, height = np.maximum(8, np.rint([sides[::2].mean(), sides[1::2].mean()])).astype(int)
            if min(width, height) < 36:
                continue
            scale = min(1., 540 / max(width, height))
            width, height = max(2, round(width * scale)), max(2, round(height * scale))
            dest = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            patches.append(cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, dest), (width, height)))
    return patches


def composite(rng, patches):
    width, height = rng.choice([(928, 1160), (1120, 880), (990, 990), (826, 1120)])
    rows, cols = int(rng.integers(1, 5)), int(rng.integers(1, 4))
    y, x = np.ogrid[:height, :width]
    tone = rng.choice([30, 48, 62, 108, 146, 186, 208, 230])
    shading = (x / width - .5) * rng.uniform(-30, 30) + (y / height - .5) * rng.uniform(-20, 20)
    noise = rng.normal(0, rng.uniform(.3, 3), (height, width)).astype("float32")
    canvas = np.uint8(np.clip((tone + shading + noise)[:, :, None] + rng.uniform(-10, 10, 3), 0, 255))
    pad_x, pad_y = int(width * rng.uniform(.025, .09)), int(height * rng.uniform(.025, .06))
    cell_w, cell_h = (width - 2 * pad_x) / cols, (height - 2 * pad_y) / rows
    if rng.random() < .4:
        seam = (int(tone + 12),) * 3
        for row in range(rows + 1):
            line_y = round(pad_y + row * cell_h)
            cv2.line(canvas, (pad_x, line_y), (width - pad_x, line_y), seam, 3, cv2.LINE_AA)
        for col in range(cols + 1):
            line_x = round(pad_x + col * cell_w)
            cv2.line(canvas, (line_x, pad_y), (line_x, height - pad_y), seam, 2, cv2.LINE_AA)
        for hole_y in np.linspace(.1 * height, .9 * height, 7):
            cv2.circle(canvas, (pad_x // 2, round(hole_y)), max(4, pad_x // 8), (int(tone * .65),) * 3, -1, cv2.LINE_AA)

    labels = []
    for row in range(rows):
        for col in range(cols):
            cx = pad_x + (col + .5) * cell_w + rng.uniform(-.045, .045) * cell_w
            cy = pad_y + (row + .5) * cell_h + rng.uniform(-.045, .045) * cell_h
            if rng.random() < .18:
                if rng.random() < .6:
                    caption = rng.choice(["1948", "Summer trip", "Family", "III", "Lake view"])
                    cv2.putText(canvas, caption, (int(cx - .3 * cell_w), int(cy)), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                                min(cell_w, cell_h) / 240, (int(245 - tone),) * 3, int(rng.integers(1, 3)), cv2.LINE_AA)
                continue
            patch = patches[int(rng.integers(len(patches)))]
            aspect = float(rng.choice([.65, .73, .9, 1., 1.3, 1.5, 1.7]))
            span = min(cell_w * rng.uniform(.62, .95), cell_h * aspect * rng.uniform(.64, .94))
            pw, ph = max(30, int(span)), max(30, int(span / aspect))
            frame = int(rng.uniform(.008, .105) * min(pw, ph)) if rng.random() < .68 else 0
            stock = int(rng.integers(172, 255))
            card = np.full((ph, pw, 3), np.clip(stock + rng.integers(-6, 7, 3), 0, 255), np.uint8)
            face = cv2.resize(patch, (pw - 2 * frame, ph - 2 * frame), interpolation=cv2.INTER_AREA)
            if rng.random() < .65:
                face = cv2.cvtColor(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            fade = rng.uniform(0., .55)
            faded = face * (1 - fade) + fade * rng.uniform(80, 210) + rng.uniform(-8, 8, 3)
            card[frame:ph - frame, frame:pw - frame] = np.uint8(np.clip(faded, 0, 255))
            src = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
            dst = cv2.boxPoints(((cx, cy), (pw - 1, ph - 1), float(rng.uniform(-8, 8))))
            dst = order_quad_cyclic(dst) + np.float32(rng.uniform(-.018, .018, (4, 2)) * [pw, ph])
            left, top, w, h = cv2.boundingRect(dst)
            if left < 0 or top < 0 or left + w > width or top + h > height:
                continue
            transform = cv2.getPerspectiveTransform(src, (dst - [left, top]).astype(np.float32))
            mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), transform, (w, h))
            warped = cv2.warpPerspective(card, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
            cv2.copyTo(warped, mask, canvas[top:top + h, left:left + w])
            labels.append("0 " + " ".join(f"{value:.6f}" for value in (dst / [width, height]).ravel()))
    return canvas, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Original warm fine-tune sample_manifest.json")
    parser.add_argument("--dataset", type=Path, required=True, help="Its prepared images/ and labels/ directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Its warm_finetune/weights/best.pt")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for dataset, weights and ONNX")
    parser.add_argument("--prepare-only", action="store_true", help="Generate and verify the dataset without GPU training")
    args = parser.parse_args()
    manifest = verified_splits(args.manifest, args.dataset, args.checkpoint)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "model-data"
    for split, count, seed in (("train", 120, 1204), ("val", 32, 7921)):
        patches = copy_split_and_extract_patches(args.dataset, dataset, split, manifest[split])
        rng = np.random.default_rng(seed)
        for index in range(count):
            image, labels = composite(rng, patches)
            name = f"layout-{index:03d}"
            path = dataset / "images" / split / f"{name}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"Could not write {path}")
            if index == 0 and hashlib.sha256(path.read_bytes()).hexdigest() != FIRST_LAYOUT_SHA256[split]:
                raise ValueError(f"First generated {split} JPEG differs from the recorded run.")
            (dataset / "labels" / split / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")
    config = dataset / "dataset.yaml"
    config.write_text(f'path: {json.dumps(dataset.as_posix())}\ntrain: images/train\nval: images/val\nnames: {{0: photo}}\n',
                      encoding="utf-8")
    if args.prepare_only:
        return
    os.environ.update(YOLO_CONFIG_DIR=str(output / "yolo-settings"), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", WANDB_DISABLED="true")
    from ultralytics import YOLO

    model = YOLO(str(args.checkpoint))
    model.train(data=str(config), project=str(output), name="layout-finetune", epochs=15, imgsz=1024, batch=6,
                device="0", optimizer="AdamW", lr0=.0004, patience=6, workers=0, seed=1204, amp=False,
                plots=False, cache=False, mosaic=.1, close_mosaic=3, scale=.18, translate=.05, save=True, verbose=False)
    best = YOLO(str(output / "layout-finetune" / "weights" / "best.pt"))
    best.export(format="onnx", imgsz=1024, dynamic=False, opset=17, simplify=False, device="cpu")


if __name__ == "__main__":
    main()
