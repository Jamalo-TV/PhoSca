"""Reproducible SOTA cropping benchmark: accuracy, edge cases, latency, and memory.

Evaluates the cropping pipeline across:
1. Standard & Real Suites (golden, validation, locked, geometry, rounded, rounded-detect, met, paired-archives, archival-blind)
2. SOTA Edge-Case Stress Suite (skewed, low-contrast, multi-photo tight gutters, false-crop distractors, rounded/mounted prints)
3. Native-Resolution Performance & Memory Benchmark (wall_ms, cpu_ms, python_peak_mib, rss_mib)
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import tracemalloc

import cv2
import numpy as np


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _win_memory_mib() -> tuple[float, float]:
    if not sys.platform.startswith("win"):
        return 0.0, 0.0
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    get_proc = ctypes.windll.kernel32.GetCurrentProcess
    get_proc.restype = ctypes.c_void_p
    fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
    fn.restype = ctypes.wintypes.BOOL
    ok = fn(get_proc(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / 2**20, 2), round(pmc.PeakWorkingSetSize / 2**20, 2)


def _natural_photo(height: int, width: int, rng: np.random.Generator, variant: str = "landscape") -> np.ndarray:
    """Synthesize realistic multi-scale photographic scenes with horizon, subjects, and film grain."""
    y, x = np.mgrid[:height, :width].astype(np.float32)
    u = x / max(width - 1, 1)
    v = y / max(height - 1, 1)
    fine = cv2.resize(rng.normal(0, 7.5, (max(12, height // 6), max(12, width // 6))).astype(np.float32), (width, height))
    coarse = cv2.resize(rng.normal(0, 14.0, (6, 8)).astype(np.float32), (width, height))

    if variant == "dark_portrait":
        # Low-key studio portrait on dark backdrop
        bg = np.stack([26 + 10 * v, 28 + 10 * v, 31 + 12 * v], axis=-1)
        cx, cy = 0.5 + rng.uniform(-0.04, 0.04), 0.44
        dist = np.hypot((u - cx) / 0.22, (v - cy) / 0.28)
        subject = np.clip(1.0 - np.clip((dist - 0.65) / 0.35, 0.0, 1.0), 0.0, 1.0)[..., None]
        shoulders = np.clip(1.0 - np.clip((np.hypot((u - cx) / 0.38, (v - 0.88) / 0.28) - 0.7) / 0.3, 0.0, 1.0), 0.0, 1.0)[..., None]
        face_col = np.array([118.0, 142.0, 174.0], dtype=np.float32)
        coat_col = np.array([52.0, 56.0, 64.0], dtype=np.float32)
        img = bg * (1 - np.maximum(subject, shoulders)) + coat_col * shoulders * (1 - subject) + face_col * subject
        img += 0.65 * fine[..., None] + 0.35 * coarse[..., None]
        return np.clip(img, 0, 255).astype(np.uint8)

    if variant == "faded_sepia":
        horizon = 0.46 + 0.07 * np.sin(u * 9.0) + 0.03 * np.cos(u * 23.0)
        luma = np.where(v < horizon, 188 - 22 * v, 128 + 24 * u - 18 * v) + 0.7 * fine + 0.5 * coarse
        # Add architectural / tree shapes so interior has photographic structure
        tree = ((np.abs(u - 0.28) < 0.07) & (v > 0.24) & (v < 0.72)).astype(np.float32)
        luma = luma * (1 - 0.32 * tree)
        bgr = np.stack([luma * 0.76, luma * 0.92, luma * 1.08], axis=-1)
        return np.clip(bgr, 0, 255).astype(np.uint8)

    if variant == "pale_sky":
        horizon = 0.62 + 0.06 * np.cos(u * 7.5)
        sky = np.stack([238 - 16 * v, 236 - 14 * v, 233 - 12 * v], axis=-1)
        hills = np.stack([92 + 30 * u, 118 + 25 * u, 112 + 20 * v], axis=-1)
        img = np.where((v < horizon)[..., None], sky, hills) + 0.5 * fine[..., None]
        return np.clip(img, 0, 255).astype(np.uint8)

    if variant == "pale_ring_motif":
        # Genuine pale vignette/frame inside the photographic motif with darker central scene
        base = _natural_photo(height, width, rng, "landscape").astype(np.float32)
        pale = 0.10 * base + 0.90 * np.array([224.0, 230.0, 233.0], dtype=np.float32)
        pad = max(8, min(height, width) // 18)
        pale[pad:-pad, pad:-pad] = base[pad:-pad, pad:-pad]
        return np.clip(pale, 0, 255).astype(np.uint8)

    # Rich natural landscape
    horizon = 0.45 + 0.08 * np.sin(u * 10.0 + rng.uniform(0, 3.0)) + 0.04 * np.cos(u * 29.0)
    sky = np.stack([214 - 52 * v, 182 - 56 * v, 142 - 44 * v], axis=-1)
    ground = np.stack([68 + 38 * u, 102 + 34 * u, 134 - 38 * v], axis=-1)
    cabin = ((u > 0.58) & (u < 0.76) & (v > horizon - 0.08) & (v < horizon + 0.14)).astype(np.float32)[..., None]
    cabin_col = np.array([62.0, 78.0, 112.0], dtype=np.float32)
    img = np.where((v < horizon)[..., None], sky, ground)
    img = img * (1 - cabin) + cabin_col * cabin + fine[..., None] + 0.4 * coarse[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _rect(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def _place_print(
    page: np.ndarray,
    owner: np.ndarray,
    idx: int,
    rng: np.random.Generator,
    *,
    width: int,
    height: int,
    dst_corners: np.ndarray,
    margin: int = 10,
    stock_bgr: tuple[int, int, int] = (232, 236, 238),
    variant: str = "landscape",
    rounded_radius: int = 0,
) -> dict:
    page_h, page_w = page.shape[:2]
    card = np.full((height, width, 3), stock_bgr, dtype=np.uint8)
    photo = _natural_photo(height - 2 * margin, width - 2 * margin, rng, variant=variant)
    if margin > 0:
        card[margin : height - margin, margin : width - margin] = photo
    else:
        card[:] = photo

    stock_local = np.zeros((height, width), dtype=np.uint8)
    if rounded_radius > 0:
        r = rounded_radius
        cv2.rectangle(stock_local, (r, 0), (width - 1 - r, height - 1), 1, -1)
        cv2.rectangle(stock_local, (0, r), (width - 1, height - 1 - r), 1, -1)
        for cx in (r, width - 1 - r):
            for cy in (r, height - 1 - r):
                cv2.circle(stock_local, (cx, cy), r, 1, -1)
    else:
        stock_local[:] = 1

    src_quad = _rect(0, 0, width - 1, height - 1)
    H = cv2.getPerspectiveTransform(src_quad, dst_corners.astype(np.float32))
    warped_card = cv2.warpPerspective(card, H, (page_w, page_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_stock = cv2.warpPerspective(stock_local, H, (page_w, page_h), flags=cv2.INTER_NEAREST)

    vis = warped_stock > 0
    page[vis] = warped_card[vis]
    owner[vis] = idx

    landmarks_norm = np.array([[0.15, 0.14], [0.76, 0.18], [0.48, 0.52], [0.22, 0.82], [0.84, 0.76]], dtype=np.float32)
    refs = {}
    for mode, inset in (("full_print", 0), ("image_only", margin)):
        if mode == "full_print":
            local_m = stock_local.copy()
        else:
            local_m = np.zeros((height, width), dtype=np.uint8)
            local_m[inset : height - inset, inset : width - inset] = 1
            local_m &= stock_local
        src_m = cv2.warpPerspective(local_m, H, (page_w, page_h), flags=cv2.INTER_NEAREST)
        c_local = _rect(inset, inset, width - 1 - inset, height - 1 - inset)
        c_page = cv2.perspectiveTransform(c_local.reshape(1, 4, 2), H)[0]
        shape = (height - 2 * inset, width - 2 * inset)
        tgt_lm = landmarks_norm * np.array([shape[1] - 1, shape[0] - 1], dtype=np.float32)
        src_lm = cv2.perspectiveTransform((tgt_lm + inset).reshape(1, -1, 2), H)[0]
        in_frame = bool(((c_page >= 0) & (c_page <= [page_w - 1, page_h - 1])).all())
        recoverable = in_frame and not (mode == "full_print" and rounded_radius > 0)
        refs[mode] = {
            "mask": src_m,
            "corners": c_page,
            "shape": shape,
            "source_landmarks": src_lm,
            "landmarks": tgt_lm,
            "recoverable": recoverable,
            "verified": True,
            "native_instance_mask": rounded_radius > 0 and mode == "full_print",
        }
    return refs


def _rotated_quad(cx: float, cy: float, w: float, h: float, angle_deg: float) -> np.ndarray:
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float32)
    rad = math.radians(angle_deg)
    R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    return pts @ R.T + np.array([cx, cy], dtype=np.float32)


def build_sota_edge_cases() -> list[dict]:
    """Construct 14 challenging SOTA edge-case pages with exact pixel & subpixel truth."""
    rng = np.random.default_rng(20261203)
    cases: list[dict] = []

    def finalize_page(name: str, category: str, page: np.ndarray, owner: np.ndarray, print_refs: list[dict]) -> dict:
        h, w = page.shape[:2]
        expected = []
        references = []
        for idx, refs in enumerate(print_refs, start=1):
            vis = (owner == idx).astype(np.uint8)
            contours, _ = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = max(contours, key=cv2.contourArea).reshape(-1, 2) / np.array([w - 1, h - 1], dtype=np.float32)
            expected.append([tuple(map(float, pt)) for pt in poly])
            modes = {}
            for mode, ref in refs.items():
                obstructed = bool(np.any(ref["mask"] & (1 - vis)))
                modes[mode] = {
                    **ref,
                    "mask": (ref["mask"] & vis).astype(np.uint8),
                    "recoverable": bool(ref["recoverable"] and not obstructed),
                }
            references.append(modes)
        return {"id": name, "category": category, "image": page, "expected": expected, "references": references}

    # 1. Skewed 6-photo album grid (8.5 deg page skew + narrow gutters)
    w, h = 1100, 860
    grain = cv2.resize(rng.normal(0, 1.2, (28, 36)).astype(np.float32), (w, h))
    page = np.clip(218 + grain[..., None] + np.array([-6, 0, 5], dtype=np.float32), 0, 255).astype(np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = []
    rad = math.radians(8.5)
    R_page = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    idx = 0
    for r in range(2):
        for c in range(3):
            idx += 1
            local_c = np.array([(c - 1) * 290.0, (r - 0.5) * 250.0], dtype=np.float32) @ R_page.T + [w / 2, h / 2]
            q = _rotated_quad(float(local_c[0]), float(local_c[1]), 256, 196, 8.5 + rng.uniform(-0.6, 0.6))
            refs.append(_place_print(page, owner, idx, rng, width=256, height=196, dst_corners=q, margin=10))
    cases.append(finalize_page("skewed_page_grid_8deg", "skewed", page, owner, refs))

    # 2. Multi-angle skewed prints (-21, +16, -28, +24 deg)
    w, h = 1080, 860
    page = np.full((h, w, 3), (142, 146, 150), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = []
    specs = [(290, 235, -21.0), (780, 240, 16.5), (295, 625, 24.0), (775, 620, -28.0)]
    for idx, (cx, cy, ang) in enumerate(specs, start=1):
        q = _rotated_quad(cx, cy, 310, 220, ang)
        refs.append(_place_print(page, owner, idx, rng, width=310, height=220, dst_corners=q, margin=12))
    cases.append(finalize_page("skewed_multi_angle_prints", "skewed", page, owner, refs))

    # 3. Perspective trapezoid multi-photo capture
    w, h = 1040, 820
    page = np.full((h, w, 3), (125, 130, 136), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    q1 = np.array([[135, 165], [465, 145], [485, 615], [110, 640]], dtype=np.float32)
    q2 = np.array([[555, 145], [885, 170], [910, 635], [535, 615]], dtype=np.float32)
    refs = [
        _place_print(page, owner, 1, rng, width=340, height=460, dst_corners=q1, margin=14),
        _place_print(page, owner, 2, rng, width=340, height=460, dst_corners=q2, margin=14),
    ]
    cases.append(finalize_page("perspective_trapezoid_multi", "skewed", page, owner, refs))

    # 4. Low-contrast cream border on warm ivory leaf
    w, h = 960, 740
    grain = cv2.resize(rng.normal(0, 0.9, (24, 32)).astype(np.float32), (w, h))
    page = np.clip(np.array([224, 236, 243], dtype=np.float32) + grain[..., None], 0, 255).astype(np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(
            page, owner, 1, rng, width=350, height=260,
            dst_corners=_rotated_quad(280, 370, 350, 260, -1.8),
            margin=16, stock_bgr=(202, 221, 234),
        ),
        _place_print(
            page, owner, 2, rng, width=350, height=260,
            dst_corners=_rotated_quad(685, 372, 350, 260, 1.4),
            margin=16, stock_bgr=(202, 221, 234),
        ),
    ]
    cases.append(finalize_page("cream_on_ivory", "low_contrast", page, owner, refs))

    # 5. Low-contrast dark portrait on black magnetic/paper album leaf
    w, h = 920, 720
    grain = cv2.resize(rng.normal(0, 1.1, (24, 32)).astype(np.float32), (w, h))
    page = np.clip(np.array([20, 21, 23], dtype=np.float32) + grain[..., None], 0, 255).astype(np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(
            page, owner, 1, rng, width=320, height=420,
            dst_corners=_rotated_quad(275, 360, 320, 420, 0.8),
            margin=0, variant="dark_portrait",
        ),
        _place_print(
            page, owner, 2, rng, width=320, height=420,
            dst_corners=_rotated_quad(645, 360, 320, 420, -1.1),
            margin=12, stock_bgr=(224, 228, 232), variant="dark_portrait",
        ),
    ]
    cases.append(finalize_page("dark_print_on_black_leaf", "low_contrast", page, owner, refs))

    # 6. Faded vintage sepia prints on tan archival paper
    w, h = 960, 740
    grain = cv2.resize(rng.normal(0, 1.4, (24, 32)).astype(np.float32), (w, h))
    page = np.clip(np.array([154, 182, 204], dtype=np.float32) + grain[..., None], 0, 255).astype(np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(
            page, owner, 1, rng, width=360, height=260,
            dst_corners=_rotated_quad(280, 370, 360, 260, -0.9),
            margin=14, stock_bgr=(188, 212, 228), variant="faded_sepia",
        ),
        _place_print(
            page, owner, 2, rng, width=360, height=260,
            dst_corners=_rotated_quad(685, 370, 360, 260, 1.2),
            margin=0, variant="faded_sepia",
        ),
    ]
    cases.append(finalize_page("faded_sepia_low_contrast", "low_contrast", page, owner, refs))

    # 7. Borderless pale-sky print on white cardstock
    w, h = 900, 700
    page = np.full((h, w, 3), (245, 246, 247), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(
            page, owner, 1, rng, width=420, height=300,
            dst_corners=_rotated_quad(450, 350, 420, 300, 0.0),
            margin=0, variant="pale_sky",
        )
    ]
    cases.append(finalize_page("pale_sky_borderless_on_white", "low_contrast", page, owner, refs))

    # 8. Multi-photo 2x2 with tight 7-px gutters (must NOT merge or jump gutters)
    w, h = 980, 780
    page = np.full((h, w, 3), (58, 62, 66), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = []
    pw, ph, gap = 340, 250, 7
    x0, y0 = (w - (2 * pw + gap)) / 2 + pw / 2, (h - (2 * ph + gap)) / 2 + ph / 2
    for r in range(2):
        for c in range(2):
            idx = r * 2 + c + 1
            cx = x0 + c * (pw + gap)
            cy = y0 + r * (ph + gap)
            refs.append(_place_print(
                page, owner, idx, rng, width=pw, height=ph,
                dst_corners=_rotated_quad(cx, cy, pw, ph, 0.0), margin=10,
            ))
    cases.append(finalize_page("tight_gutter_2x2", "multi_photo", page, owner, refs))

    # 9. Mixed sizes 5-photo layout (4 standard + 1 central miniature)
    w, h = 1120, 880
    page = np.full((h, w, 3), (178, 192, 204), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(page, owner, 1, rng, width=340, height=250, dst_corners=_rotated_quad(255, 220, 340, 250, 0.0), margin=10),
        _place_print(page, owner, 2, rng, width=340, height=250, dst_corners=_rotated_quad(865, 220, 340, 250, 0.0), margin=10),
        _place_print(page, owner, 3, rng, width=340, height=250, dst_corners=_rotated_quad(255, 660, 340, 250, 0.0), margin=10),
        _place_print(page, owner, 4, rng, width=340, height=250, dst_corners=_rotated_quad(865, 660, 340, 250, 0.0), margin=10),
        _place_print(page, owner, 5, rng, width=136, height=172, dst_corners=_rotated_quad(560, 440, 136, 172, 0.0), margin=7),
    ]
    cases.append(finalize_page("mixed_sizes_5photo", "multi_photo", page, owner, refs))

    # 10. Dense 4x4 miniatures (16 prints on a large album page)
    w, h = 1280, 1024
    page = np.full((h, w, 3), (168, 180, 190), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = []
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c + 1
            cx = 200 + c * 290
            cy = 155 + r * 235
            refs.append(_place_print(
                page, owner, idx, rng, width=210, height=165,
                dst_corners=_rotated_quad(cx, cy, 210, 165, rng.uniform(-1.0, 1.0)), margin=8,
            ))
    cases.append(finalize_page("dense_miniatures_4x4", "multi_photo", page, owner, refs))

    # 11. False-crop trap: 2 real photos + captions, ruled empty ink frame, and text card
    w, h = 1080, 840
    page = np.full((h, w, 3), (222, 228, 232), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(page, owner, 1, rng, width=360, height=260, dst_corners=_rotated_quad(280, 260, 360, 260, 0.0), margin=11),
        _place_print(page, owner, 2, rng, width=360, height=260, dst_corners=_rotated_quad(790, 260, 360, 260, 0.0), margin=11),
    ]
    # Add handwritten/printed captions below photos
    cv2.putText(page, "Summer 1968 - Lake Lucerne", (130, 430), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.8, (55, 60, 68), 2, cv2.LINE_AA)
    cv2.putText(page, "Uncle Arthur & Family", (640, 430), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.8, (55, 60, 68), 2, cv2.LINE_AA)
    # Drawn empty frame on bottom-left (no photo mounted yet)
    cv2.rectangle(page, (120, 510), (440, 750), (75, 80, 88), 2)
    # Blank paper label on bottom-right with thin text
    cv2.rectangle(page, (640, 540), (920, 710), (225, 230, 234), -1)
    cv2.putText(page, "ALBUM III", (710, 632), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 94, 100), 2, cv2.LINE_AA)
    cases.append(finalize_page("captions_and_empty_frames", "false_crop_trap", page, owner, refs))

    # 12. Tabletop strip + spine crease trap around 2 real photos
    w, h = 1080, 840
    page = np.full((h, w, 3), (226, 230, 233), dtype=np.uint8)
    # Dark tabletop strip along top edge and right edge
    page[:38, :] = (36, 40, 46)
    page[:, -34:] = (36, 40, 46)
    owner = np.zeros((h, w), dtype=np.uint8)
    refs = [
        _place_print(page, owner, 1, rng, width=370, height=270, dst_corners=_rotated_quad(290, 440, 370, 270, -1.0), margin=12),
        _place_print(page, owner, 2, rng, width=370, height=270, dst_corners=_rotated_quad(760, 440, 370, 270, 0.8), margin=12),
    ]
    cases.append(finalize_page("tabletop_border_trap", "false_crop_trap", page, owner, refs))

    # 13. Rounded card on dark album leaf with dark corner holders strictly in paper margin
    w, h = 620, 500
    page = np.full((h, w, 3), (44, 48, 52), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    pw, ph, margin = 360, 264, 18
    x0, y0 = (w - pw) // 2, (h - ph) // 2
    ref = _place_print(
        page, owner, 1, rng, width=pw, height=ph,
        dst_corners=_rect(x0, y0, x0 + pw - 1, y0 + ph - 1),
        margin=margin, stock_bgr=(225, 232, 235), rounded_radius=20,
    )
    # Add dark corner holders strictly in the margin (arm = 24 -> diagonal reaches 12 < 18 margin!)
    arm = 24
    clips = np.zeros((h, w), dtype=np.uint8)
    for (cx, cy), (sx, sy) in (
        ((x0, y0), (1, 1)),
        ((x0 + pw - 1, y0), (-1, 1)),
        ((x0 + pw - 1, y0 + ph - 1), (-1, -1)),
        ((x0, y0 + ph - 1), (1, -1)),
    ):
        tri = np.array([[cx, cy], [cx + sx * arm, cy], [cx, cy + sy * arm]], dtype=np.int32)
        cv2.fillConvexPoly(clips, tri, 1)
    page[clips > 0] = (36, 42, 46)
    owner[clips > 0] = 0
    cases.append(finalize_page("rounded_dark_mount_holder", "rounded_stock", page, owner, [ref]))

    # 14. Pale motif ring with dark center inside white margin on rounded mount
    w, h = 620, 500
    page = np.full((h, w, 3), (52, 56, 60), dtype=np.uint8)
    owner = np.zeros((h, w), dtype=np.uint8)
    ref = _place_print(
        page, owner, 1, rng, width=352, height=258,
        dst_corners=_rotated_quad(w / 2, h / 2, 352, 258, -2.1),
        margin=16, stock_bgr=(224, 231, 234), variant="pale_ring_motif", rounded_radius=20,
    )
    cases.append(finalize_page("pale_motif_ring_rounded", "rounded_stock", page, owner, [ref]))

    return cases


def evaluate_edge_cases(root: Path) -> dict:
    sys.path[:0] = [str(root / "backend"), str(root / "scripts")]
    from app.evaluation.cropping import evaluate_cropping_dataset, evaluate_page_crops
    from app.pipeline.enhancement import prepare_for_cutout
    from app.pipeline.protected_regions import detect_protected_regions
    from app.pipeline.segmentation import segment_album_page
    from evaluate_onnx_segmentation import (
        _detected_polygon,
        _points,
        _quality_summary,
        _render_crops,
        _rendered_quality,
        _runtime_settings,
    )

    settings = _runtime_settings(
        argparse.Namespace(
            model=Path("models/yolov8-seg-album.onnx"),
            visible_mask_model=None,
            manifest=Path("models/manifest.json"),
            include_classical_fallback=True,
            proposal_threshold=0.25,
            acceptance_threshold=0.70,
            legacy_crop=False,
        )
    )
    cases = build_sota_edge_cases()
    page_metrics = []
    final_page_metrics = []
    crop_rows = []
    case_details = []
    wall_times = []

    with TemporaryDirectory(prefix="phosca-sota-edge-") as tmp:
        for case in cases:
            image = case["image"]
            h, w = image.shape[:2]
            t0 = perf_counter()
            protected = detect_protected_regions(image)
            prepared, _ = prepare_for_cutout(image)
            result = segment_album_page(prepared, settings, source_image=image, protected_regions=protected)
            proposals = [(d.bounding_box, d.mask, d.geometry_valid) for d in result.detections]
            rendered = _render_crops(image, proposals, settings, Path(tmp), protected=protected)
            elapsed_ms = (perf_counter() - t0) * 1000.0
            wall_times.append(elapsed_ms)

            detected = [_detected_polygon(d) for d in result.detections]
            native_masks = [
                m["full_print"]["mask"] if m["full_print"].get("native_instance_mask") else None
                for m in case["references"]
            ]
            pm = evaluate_page_crops(
                case["expected"], detected, width=w, height=h, iou_threshold=0.85, truth_masks=native_masks
            )
            page_metrics.append(pm)

            refined_polys = [(item.get("metadata") or {}).get("refined_visible_polygon") for item in rendered]
            final_polys = [
                _points(ref) if ref else raw for raw, ref in zip(detected, refined_polys, strict=True)
            ]
            fm = evaluate_page_crops(
                case["expected"], final_polys, width=w, height=h, iou_threshold=0.85, truth_masks=native_masks
            )
            final_page_metrics.append(fm)

            rows = _rendered_quality(
                case["references"], fm.matches, rendered, "hard", [frozenset()] * len(detected)
            )
            crop_rows.extend(rows)
            case_details.append({
                "id": case["id"],
                "category": case["category"],
                "expected": len(case["expected"]),
                "detected": len(detected),
                "tp": fm.true_positive,
                "fp": fm.false_positive,
                "fn": fm.false_negative,
                "iou": round(fm.polygon_iou, 4),
                "cutoff": round(fm.content_cutoff, 4),
                "bg_retained": round(fm.background_retained, 4),
                "serious_failures": fm.serious_failures,
                "wall_ms": round(elapsed_ms, 1),
                "full_print_passes": sum(r["passes"] for r in rows if r["mode"] == "full_print" and r["recoverable"]),
                "full_print_recoverable": sum(1 for r in rows if r["mode"] == "full_print" and r["recoverable"]),
                "image_only_passes": sum(r["passes"] for r in rows if r["mode"] == "image_only" and r["recoverable"]),
                "image_only_recoverable": sum(1 for r in rows if r["mode"] == "image_only" and r["recoverable"]),
            })

    agg = evaluate_cropping_dataset(page_metrics)
    final_agg = evaluate_cropping_dataset(final_page_metrics)
    modes = _quality_summary(crop_rows)
    return {
        "metrics": agg.as_dict(),
        "final_instance_metrics": final_agg.as_dict(),
        "crop_modes": modes,
        "latency": {
            "mean_ms": round(float(np.mean(wall_times)), 2),
            "median_ms": round(float(median(wall_times)), 2),
            "p95_ms": round(float(np.percentile(wall_times, 95)), 2),
        },
        "cases": case_details,
    }


def benchmark_native_performance(root: Path, image_dir: Path, limit: int | None = None) -> dict:
    sys.path[:0] = [str(root / "backend"), str(root / "scripts")]
    from app.pipeline.enhancement import prepare_for_cutout
    from app.pipeline.image_ops import load_image
    from app.pipeline.protected_regions import detect_protected_regions
    from app.pipeline.segmentation import segment_album_page
    from evaluate_onnx_segmentation import _render_crops, _runtime_settings

    settings = _runtime_settings(
        argparse.Namespace(
            model=Path("models/yolov8-seg-album.onnx"),
            visible_mask_model=None,
            manifest=Path("models/manifest.json"),
            include_classical_fallback=True,
            proposal_threshold=0.25,
            acceptance_threshold=0.70,
            legacy_crop=False,
        )
    )
    images = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if limit is not None:
        images = images[:limit]

    # Warmup ONNX + OpenCV
    warm = load_image(images[0])
    wp, _ = prepare_for_cutout(warm)
    _ = segment_album_page(wp, settings, source_image=warm, protected_regions=[])
    del warm, wp
    gc.collect()

    rows = []
    with TemporaryDirectory(prefix="phosca-perf-") as tmp:
        for path in images:
            gc.collect()
            tracemalloc.start()
            t0, c0 = perf_counter(), process_time()
            image = load_image(path)
            regions = detect_protected_regions(image) if settings.enable_protected_region_guard else []
            prepared, _ = prepare_for_cutout(image)
            result = segment_album_page(prepared, settings, source_image=image, protected_regions=regions)
            del prepared
            proposals = [(d.bounding_box, d.mask, d.geometry_valid) for d in result.detections]
            crops = _render_crops(image, proposals, settings, Path(tmp), protected=regions)
            wall_ms = (perf_counter() - t0) * 1000.0
            cpu_ms = (process_time() - c0) * 1000.0
            _, py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_mib, peak_wset_mib = _win_memory_mib()
            rows.append({
                "image": path.name,
                "size": [image.shape[1], image.shape[0]],
                "detections": len(proposals),
                "wall_ms": round(wall_ms, 2),
                "cpu_ms": round(cpu_ms, 2),
                "py_peak_mib": round(py_peak / 2**20, 2),
                "rss_mib": rss_mib,
                "peak_wset_mib": peak_wset_mib,
            })
            del image, crops, result
    walls = [r["wall_ms"] for r in rows]
    cpus = [r["cpu_ms"] for r in rows]
    py_peaks = [r["py_peak_mib"] for r in rows]
    return {
        "images": len(rows),
        "median_wall_ms": round(float(median(walls)), 2),
        "mean_wall_ms": round(float(np.mean(walls)), 2),
        "p95_wall_ms": round(float(np.percentile(walls, 95)), 2),
        "median_cpu_ms": round(float(median(cpus)), 2),
        "max_py_peak_mib": round(float(max(py_peaks)), 2),
        "median_py_peak_mib": round(float(median(py_peaks)), 2),
        "peak_wset_mib": max((r["peak_wset_mib"] for r in rows), default=0.0),
        "rows": rows,
    }


def _run_eval_subprocess(root: Path, args_list: list[str], output_path: Path) -> dict:
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    cmd = [sys.executable, str(root / "scripts/evaluate_onnx_segmentation.py"), "--include-classical-fallback", *args_list, "--output", str(output_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode not in (0, 2) or not output_path.is_file():
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}\n{proc.stdout}")
    data = json.loads(output_path.read_text(encoding="utf-8"))
    return {
        "pages": data["page_count"],
        "expected": data["metrics"]["expected_photos"],
        "detected": data["metrics"]["detected_photos"],
        "tp": data["true_positive"],
        "fp": data["false_positive"],
        "fn": data["false_negative"],
        "precision": round(data["metrics"]["detection_precision"], 4),
        "recall": round(data["metrics"]["detection_recall"], 4),
        "f1": round(data["metrics"]["detection_f1"], 4),
        "polygon_iou": round(data["metrics"]["polygon_iou"], 4),
        "final_f1": round(data["final_instance_metrics"]["detection_f1"], 4),
        "final_iou": round(data["final_instance_metrics"]["polygon_iou"], 4),
        "boundary_f_score": round(data["final_instance_metrics"]["boundary_f_score"], 4),
        "content_cutoff": round(data["final_instance_metrics"]["content_cutoff"], 4),
        "background_retained": round(data["final_instance_metrics"]["background_retained"], 4),
        "serious_failures": data["final_instance_metrics"]["totals"]["serious_failures"],
        "page_perfect": data["page_perfect"],
        "full_print_passes": data["crop_modes"]["full_print"]["passing_recoverable"],
        "full_print_recoverable": data["crop_modes"]["full_print"]["recoverable"],
        "full_print_obstructed_ready": data["crop_modes"]["full_print"]["obstructed_marked_ready"],
        "full_print_failed_ready": data["crop_modes"]["full_print"]["verified_ready_failures"],
        "image_only_passes": data["crop_modes"]["image_only"]["passing_recoverable"],
        "image_only_recoverable": data["crop_modes"]["image_only"]["recoverable"],
        "image_only_obstructed_ready": data["crop_modes"]["image_only"]["obstructed_marked_ready"],
        "image_only_failed_ready": data["crop_modes"]["image_only"]["verified_ready_failures"],
        "median_image_to_jpeg_ms": data["runtime"]["image_to_jpeg"]["median_ms"],
    }


def _run_rounded_subprocess(root: Path, detect: bool, output_path: Path) -> dict:
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    cmd = [sys.executable, str(root / "scripts/evaluate_rounded_stock.py"), "--source", str(root), "--output", str(output_path)]
    if detect:
        cmd.append("--detect")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0 or not output_path.is_file():
        raise RuntimeError(f"Rounded eval failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
    d = json.loads(output_path.read_text(encoding="utf-8"))
    return {
        "pages": d["pages"],
        "recoverable": d["recoverable"],
        "passing": d["passing"],
        "failed_ready": d["failed_ready"],
        "obstructed_ready": d["obstructed_ready"],
        "extra_ready": d["extra_ready"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-holdouts", action="store_true", help="Include blind archival holdout suite")
    args = parser.parse_args()

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"
    cv2.setNumThreads(2)

    root = args.root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    suites_cfg = {
        "golden": [],
        "validation": ["--images", "data/yolo_dataset/images/val", "--labels", "data/yolo_dataset/labels/val"],
        "locked": ["--synthetic", "locked"],
        "geometry": ["--synthetic", "locked", "--geometry-only"],
        "met": ["--dataset-manifest", "runs/crop-quality/met-pilot/manifest.json"],
        "paired-archives": ["--dataset-manifest", "runs/crop-upgrade-work/paired-archive-manifest.json"],
    }
    if args.include_holdouts and Path("runs/crop-upgrade-work/blind/manifest.json").is_file():
        suites_cfg["archival-blind"] = ["--dataset-manifest", "runs/crop-upgrade-work/blind/manifest.json"]

    report: dict = {"suites": {}, "rounded_stock": {}, "sota_edge_cases": {}, "performance": {}}
    for name, sargs in suites_cfg.items():
        print(f"[suite] {name} ...", flush=True)
        report["suites"][name] = _run_eval_subprocess(root, sargs, out_dir / f"suite-{name}.json")

    for rname, det in (("rounded", False), ("rounded-detect", True)):
        print(f"[rounded] {rname} ...", flush=True)
        report["rounded_stock"][rname] = _run_rounded_subprocess(root, det, out_dir / f"{rname}.json")

    print("[edge-cases] running 14 SOTA edge-case pages ...", flush=True)
    report["sota_edge_cases"] = evaluate_edge_cases(root)

    print("[performance] benchmarking native golden pages ...", flush=True)
    report["performance"]["golden_native"] = benchmark_native_performance(root, Path("data/golden_fixtures"))

    summary_path = out_dir / "benchmark-summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full benchmark summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
