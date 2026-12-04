"""Measure two source trees on the same local images without running training."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, process_time


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _source_digest(root: Path) -> str:
    files = sorted((root / "backend/app").rglob("*.py")) + [root / "scripts/evaluate_onnx_segmentation.py"]
    return _digest({
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in files
    })


def _process_peak_rss_bytes(process) -> int | None:
    if process is not None:
        memory = process.memory_info()
        peak = getattr(memory, "peak_wset", None)
        if peak is not None:
            return int(peak)
    if sys.platform.startswith("win"):
        import ctypes
        from ctypes import wintypes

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

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = ctypes.c_void_p
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(get_proc(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
    if sys.platform.startswith("linux"):
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return None


def _worker(root: Path, pipe: Connection, model_path: Path) -> None:
    try:
        import cv2
        import onnxruntime as ort
        try:
            import psutil
        except ImportError:
            psutil = None

        cv2.setNumThreads(2)
        session_type = ort.InferenceSession

        def cpu_session(model, sess_options=None, **kwargs):
            options = sess_options or ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            kwargs["providers"] = ["CPUExecutionProvider"]
            return session_type(model, sess_options=options, **kwargs)

        ort.InferenceSession = cpu_session
        sys.path[:0] = [str(root / "backend"), str(root / "scripts")]
        from evaluate_onnx_segmentation import _render_crops, _runtime_settings

        from app.pipeline.crop_validation import segmentation_inference_error
        from app.pipeline.enhancement import prepare_for_cutout
        from app.pipeline.image_ops import load_image
        from app.pipeline.protected_regions import detect_protected_regions
        from app.pipeline.segmentation import segment_album_page

        settings = _runtime_settings(argparse.Namespace(
            model=model_path, manifest=Path("models/manifest.json"),
            visible_mask_model=None, include_classical_fallback=True, proposal_threshold=.25,
            acceptance_threshold=.70, legacy_crop=False,
        ))
        process = psutil.Process() if psutil is not None else None
        pipe.send({"opencv": cv2.__version__, "onnxruntime": ort.__version__})
        with TemporaryDirectory(prefix="phosca-comparison-") as directory:
            while (path := pipe.recv()) is not None:
                wall, cpu = perf_counter(), process_time()
                image = load_image(path)
                regions = detect_protected_regions(image) if settings.enable_protected_region_guard else []
                prepared, _ = prepare_for_cutout(image)
                result = segment_album_page(prepared, settings, source_image=image, protected_regions=regions)
                del prepared
                error = segmentation_inference_error(result.metadata)
                if error:
                    raise RuntimeError(error)
                proposals = [(item.bounding_box, item.mask, item.geometry_valid) for item in result.detections]
                crops = _render_crops(image, proposals, settings, Path(directory), protected=regions)
                wall, cpu = perf_counter() - wall, process_time() - cpu
                peak = _process_peak_rss_bytes(process)
                pipe.send({
                    "size": list(image.shape[1::-1]),
                    "wall_ms": round(wall * 1000, 3),
                    "cpu_ms": round(cpu * 1000, 3),
                    "process_peak_rss_mib": round(peak / 2**20, 2) if peak else None,
                    "detections": len(proposals),
                    "detection_sha256": _digest([
                        [box, mask.get("polygon"), mask.get("visible_polygon"),
                         detection.confidence, valid, detection.review_reasons]
                        for (box, mask, valid), detection in zip(proposals, result.detections, strict=True)
                    ]),
                    "crops": [
                        {"reason": crop.get("reason"), "modes": {
                            name: {
                                "status": mode["status"], "reason_codes": mode.get("reason_codes", []),
                                "geometry_sha256": _digest([mode.get("warp_quad"), mode.get("page_to_output"), mode.get("sampling")]),
                                "pixels_sha256": hashlib.sha256(crop["images"][name].tobytes()).hexdigest()
                                if name in crop["images"] else None,
                            }
                            for name, mode in crop["modes"].items()
                        }}
                        for crop in crops
                    ],
                })
                del image, crops, result
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        pipe.close()


def _receive(pipe: Connection) -> dict:
    result = pipe.recv()
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Directory containing baseline backend and scripts")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, default=Path("data/golden_fixtures/page_04.jpg"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    image_folder = args.images.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(image_folder):
        parser.error("Write the report outside the image folder.")
    images = sorted(path for path in image_folder.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})
    if not images:
        parser.error("No supported images found.")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "2"
    pipes, workers = {}, {}
    rows = []
    model = Path("models/yolov8-seg-album.onnx")
    if not model.is_file():
        model = model.parent / "bundled" / model.name
    report = {
        "platform": platform.platform(), "worker_threads": 2,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "measurements": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for name, source in (("baseline", args.baseline.resolve()), ("candidate", root)):
            parent, child = multiprocessing.Pipe()
            worker = multiprocessing.Process(target=_worker, args=(source, child, model))
            worker.start()
            child.close()
            pipes[name], workers[name] = parent, worker
            report[name + "_runtime"] = _receive(parent)
            report[name + "_source_sha256"] = _source_digest(source)
            parent.send(args.warmup.resolve(strict=True))
            _receive(parent)
        for index, path in enumerate(images):
            initial_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            order = list(pipes) if index % 2 == 0 else list(reversed(pipes))
            row = {"image": path.relative_to(image_folder).as_posix(), "input_sha256": initial_sha, "order": order}
            for name in order:
                pipes[name].send(path)
                row[name] = _receive(pipes[name])
            if hashlib.sha256(path.read_bytes()).hexdigest() != initial_sha:
                raise RuntimeError(f"Image changed during comparison: {path}")
            rows.append(row)
            print(f"[{len(rows)}/{len(images)}] {row['baseline']['wall_ms']:.0f} -> {row['candidate']['wall_ms']:.0f} ms", flush=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["summary"] = {
            "images": len(rows),
            "identical_detections": sum(row["baseline"]["detection_sha256"] == row["candidate"]["detection_sha256"] for row in rows),
            "identical_crops": sum(row["baseline"]["crops"] == row["candidate"]["crops"] for row in rows),
            "median_paired_speedup": median(row["baseline"]["wall_ms"] / row["candidate"]["wall_ms"] for row in rows),
            **{name: {
                "median_wall_ms": median(row[name]["wall_ms"] for row in rows),
                "median_cpu_ms": median(row[name]["cpu_ms"] for row in rows),
                "peak_rss_mib": max((row[name]["process_peak_rss_mib"] or 0 for row in rows), default=0) or None,
            } for name in pipes},
        }
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        for name, pipe in pipes.items():
            if workers[name].is_alive():
                try:
                    pipe.send(None)
                except (BrokenPipeError, OSError):
                    pass
            pipe.close()
        for worker in workers.values():
            worker.join()


if __name__ == "__main__":
    main()
