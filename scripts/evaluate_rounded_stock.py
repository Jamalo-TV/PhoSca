"""Paired stress test for the image inside a rounded photographic mount.

Run once per source tree, e.g. python scripts/evaluate_rounded_stock.py
--source . --output runs/rounded-stock.json. Add --detect for end-to-end inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def make_page(seed: int, case: str):
    rng = np.random.default_rng(seed)
    width, height = int(rng.integers(290, 380)), int(rng.integers(215, 280))
    margin = int(rng.integers(11, 20))
    x, y = int(rng.integers(78, 120)), int(rng.integers(70, 110))
    size = (width + 2*x, height + 2*y)
    mount = int(rng.integers(33, 86))
    page = np.full((*size[::-1], 3), (mount, mount + 3, mount + 2), np.uint8)
    stock = np.zeros(size[::-1], np.uint8)
    radius = int(rng.integers(14, 28))
    right, bottom = x + width - 1, y + height - 1
    cv2.rectangle(stock, (x + radius, y), (right - radius, bottom), 1, -1)
    cv2.rectangle(stock, (x, y + radius), (right, bottom - radius), 1, -1)
    for cx in (x + radius, right - radius):
        for cy in (y + radius, bottom - radius):
            cv2.circle(stock, (cx, cy), radius, 1, -1)
    page[stock > 0] = (223, 231, 234)
    x0, y0, x1, y1 = x + margin, y + margin, right - margin, bottom - margin
    inner = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    photo_size = (x1 - x0 + 1, y1 - y0 + 1)
    # A textured sky, distant hills and foreground, independent of the existing generator.
    v, u = np.indices(photo_size[::-1], np.float32) / np.float32([photo_size[1], photo_size[0]])[:, None, None]
    noise = cv2.resize(rng.normal(0, 9, (15, 19)).astype(np.float32), photo_size)
    level = np.where(v < .52 + .12*np.cos(8*u), 166 - 43*v, 60 + 30*u + 25*v) + noise
    photo = np.uint8(np.clip(np.stack((level*.84, level*1.01, level*1.12), axis=2), 0, 255))
    if case == 'pale_scene':
        photo = np.uint8(.18*photo + .82*np.array([223, 231, 234]))
    if case == 'pale_scene_with_dark_center':
        # A genuine pale picture edge enclosing darker content. Trimming through it loses detail.
        pale = np.uint8(.08*photo + .92*np.array([223, 231, 234]))
        pale[8:-8, 8:-8] = photo[8:-8, 8:-8]
        photo = pale
    if case == 'caption':
        cv2.putText(page, 'A. Martin  1911', (x + width//3, bottom - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    .27, (65, 74, 80), 1, cv2.LINE_AA)
    page[y0:y1 + 1, x0:x1 + 1] = photo
    owned = np.zeros_like(stock)
    owned[y0:y1 + 1, x0:x1 + 1] = 1
    occluder = np.zeros_like(stock)
    if case in {'corner_holder_in_margin', 'corner_intrusion_small', 'corner_intrusion_large'}:
        # Signed intrusion is measured along both axes from the actual motif corner.
        depth = {'corner_holder_in_margin': -5, 'corner_intrusion_small': 3, 'corner_intrusion_large': 16}[case]
        arm = 2*(margin + depth)
        cv2.fillConvexPoly(occluder, np.int32([[x, y], [x + arm, y], [x, y + arm]]), 1)
    if case == 'side_tab':
        cv2.rectangle(occluder, (x + width//3, y - 3), (x + width//3 + 18, y0 + 6), 1, -1)
    recoverable = not np.any(owned & occluder)
    page[occluder > 0] = (32, 42, 47)
    owned &= 1 - occluder
    stock &= 1 - occluder
    # Two unrotated and two gently rotated measurements for each condition.
    angle = {421: 0, 1779: -2.2, 8011: 3.25, 18883: 0}[seed]
    transform = cv2.getRotationMatrix2D((size[0]/2, size[1]/2), angle, 1)
    page = cv2.warpAffine(page, transform, size, borderMode=cv2.BORDER_REPLICATE)
    owned = cv2.warpAffine(owned, transform, size, flags=cv2.INTER_NEAREST)
    stock = cv2.warpAffine(stock, transform, size, flags=cv2.INTER_NEAREST)
    inner = cv2.transform(inner[None], transform)[0]
    # The detector estimate is deliberately a coarse quadrilateral with corner errors.
    # Neither the exact silhouette nor the inner corners are given to the cropper.
    outer = np.float32([[x, y], [right, y], [right, bottom], [x, bottom]])
    proposal = cv2.transform((outer + rng.uniform(-2, 2, (4, 2))).astype(np.float32)[None], transform)[0]
    proposal = proposal / (np.array(size) - 1)
    points = [{'x': u, 'y': v} for u, v in proposal.tolist()]
    box = dict(zip(('x1', 'y1', 'x2', 'y2'), [*proposal.min(axis=0), *proposal.max(axis=0)]))
    return page, (box, {'polygon': points, 'visible_polygon': points, 'source': 'yolo_seg_mask'}, True), {
        'corners': inner, 'mask': owned, 'shape': photo.shape[:2], 'verified': True, 'recoverable': recoverable,
    }, photo, stock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('.'), help='Repository or frozen source snapshot')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--detect', action='store_true', help='Use production detector instead of identical coarse proposals')
    args = parser.parse_args()
    root = args.source.resolve()
    sys.path[:0] = [str(root/'backend'), str(root/'scripts')]
    from evaluate_onnx_segmentation import _points, _render_crops, _rendered_quality, _runtime_settings
    from app.evaluation.cropping import evaluate_page_crops
    from app.pipeline.enhancement import prepare_for_cutout
    from app.pipeline.protected_regions import detect_protected_regions
    from app.pipeline.segmentation import segment_album_page

    settings = _runtime_settings(argparse.Namespace(model=Path('models/yolov8-seg-album.onnx'), visible_mask_model=None,
        manifest=Path('models/manifest.json'), include_classical_fallback=True, proposal_threshold=.25,
        acceptance_threshold=.70, legacy_crop=False))
    rows = []
    with TemporaryDirectory(prefix='phosca-rounded-stock-') as temp:
        for seed in (421, 1779, 8011, 18883):
            for case in ('intact', 'caption', 'pale_scene', 'pale_scene_with_dark_center', 'corner_holder_in_margin',
                         'corner_intrusion_small', 'corner_intrusion_large', 'side_tab'):
                page, proposal, truth, reference, stock = make_page(seed, case)
                proposals = [proposal]
                protected = detect_protected_regions(page)
                if args.detect:
                    prepared, _ = prepare_for_cutout(page)
                    detection = segment_album_page(prepared, settings, source_image=page, protected_regions=protected)
                    if detection.metadata.get('onnx_error'):
                        raise RuntimeError(detection.metadata['onnx_error'])
                    proposals = [(d.bounding_box, d.mask, d.geometry_valid) for d in detection.detections]
                crops = _render_crops(page, proposals, settings, Path(temp), protected=protected)
                contours, _ = cv2.findContours(stock, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                h, w = stock.shape
                outline = max(contours, key=cv2.contourArea).reshape(-1, 2) / [w-1, h-1]
                predictions = [_points(mask.get('visible_polygon') or mask['polygon']) for _, mask, _ in proposals]
                metrics = evaluate_page_crops([outline.tolist()], predictions, width=w, height=h,
                                              iou_threshold=.85, truth_masks=[stock])
                row, = _rendered_quality([{'image_only': truth}], metrics.matches, crops, 'hard', [set()] * len(crops))
                row['passes'] &= (len(crops) == 1 and row['valid_detection'] and row.get('corner_error_max_px', float('inf')) <= 2
                                  and row.get('orientation_matches_reference') is True)
                row.update(seed=seed, case=case, detections=len(crops))
                selected = row['prediction_index']
                row['extra_ready'] = sum(c['modes'].get('image_only', {}).get('status') == 'ready'
                                         for i, c in enumerate(crops) if i != selected)
                output = crops[selected]['images'].get('image_only') if selected is not None else None
                if output is not None:
                    resized = cv2.resize(output, reference.shape[1::-1], interpolation=cv2.INTER_LINEAR)
                    row['mean_absolute_pixel_error'] = float(np.abs(resized.astype(float) - reference).mean())
                row.pop('automatic_release_passes', None)
                rows.append(row)
    report = {'crop_stage': 'end_to_end' if args.detect else 'coarse_proposals', 'pages': len(rows),
              'recoverable': sum(r['recoverable'] for r in rows), 'passing': sum(r['passes'] for r in rows),
              'obstructed_ready': sum(r['status'] == 'ready' and not r['recoverable'] for r in rows),
              'failed_ready': sum(r['status'] == 'ready' and not r['passes'] for r in rows),
              'extra_ready': sum(r['extra_ready'] for r in rows), 'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print({k: v for k, v in report.items() if k != 'rows'})


if __name__ == '__main__':
    main()
