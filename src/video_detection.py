"""Frame-by-frame steel surface defect detection on MP4/AVI/MOV videos using YOLO26s V1."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable
import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "experiments" / "yolo26s_v1" / "weights" / "best.pt"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments" / "video_v1"
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov"}
HEADER_HEIGHT = 54

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "crazing": (255, 90, 60),
    "inclusion": (0, 175, 255),
    "patches": (220, 40, 200),
    "pitted_surface": (0, 215, 225),
    "rolled-in_scale": (255, 170, 0),
    "scratches": (170, 95, 255),
}
FALLBACK_COLOR_BGR = (80, 220, 80)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for frame-by-frame steel defect video detection."""
    parser = argparse.ArgumentParser(description="Run frame-by-frame steel defect detection on a video.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to YOLO model checkpoint (.pt) (default: experiments/yolo26s_v1/weights/best.pt).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to input video file (.mp4, .avi, .mov).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output video path (.mp4/.avi). Defaults to a timestamped folder under experiments/video_v1/.",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold (default: 0.20).")
    parser.add_argument("--iou", type=float, default=0.40, help="NMS IoU threshold (default: 0.40).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on ('auto', '0', 'cpu'). 'auto' selects CUDA 0 if available else CPU.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    """Resolve inference device string cleanly."""
    if device_arg.lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_arg


def _model_label(weights_path: Path) -> str:
    return weights_path.parent.parent.name if weights_path.parent.name == "weights" else weights_path.stem


def resolve_output_path(
    source: Path,
    weights: Path,
    output: Path | None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> Path:
    """Resolve a non-overwriting output MP4 path under experiments/video_v1/ unless specified."""
    if output is not None:
        out_path = output if output.is_absolute() else (REPO_ROOT / output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path

    root = output_root if output_root.is_absolute() else (REPO_ROOT / output_root).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (root / f"run_{stamp}_{source.stem}").resolve()
    suffix = 1
    while run_dir.exists():
        run_dir = (root / f"run_{stamp}_{source.stem}_{suffix}").resolve()
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return (run_dir / f"{source.stem}_{_model_label(weights)}_annotated.mp4").resolve()


def extract_detections(boxes: Any, names: dict[int, str], frame_w: int, frame_h: int) -> list[dict]:
    """Convert Ultralytics boxes into clamped, sorted detection dictionaries."""
    detections: list[dict] = []
    if boxes is None or not len(boxes):
        return detections

    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    for (x1f, y1f, x2f, y2f), score, cls_raw in zip(xyxy_list, conf_list, cls_list):
        cls_id = int(cls_raw)
        x1 = max(0.0, min(float(frame_w), float(x1f)))
        y1 = max(0.0, min(float(frame_h), float(y1f)))
        x2 = max(x1, min(float(frame_w), float(x2f)))
        y2 = max(y1, min(float(frame_h), float(y2f)))
        detections.append(
            {
                "class_id": cls_id,
                "class_name": names.get(cls_id, f"class_{cls_id}"),
                "confidence": round(float(score), 4),
                "xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def draw_detection_boxes(
    canvas: np.ndarray,
    boxes: list[dict],
    scale_xy: tuple[float, float] = (1.0, 1.0),
    color_fn: Callable[[dict], tuple[int, int, int]] | None = None,
    label_fn: Callable[[dict], str] | None = None,
) -> None:
    """Draw scaled bounding boxes and label badges onto a BGR image in place."""
    disp_h, disp_w = canvas.shape[:2]
    sx, sy = scale_xy
    thickness = max(2, round(min(disp_w, disp_h) / 280))
    font_scale = max(0.46, min(disp_w, disp_h) / 1050.0)
    get_color = color_fn or (lambda b: CLASS_COLORS_BGR.get(b["class_name"], FALLBACK_COLOR_BGR))
    get_label = label_fn or (lambda b: f"{b['class_name']} {b['confidence']:.2f}")

    for box in boxes:
        x1f, y1f, x2f, y2f = box["xyxy"]
        color = get_color(box)
        label = get_label(box)

        x1 = max(0, min(disp_w - 1, int(round(x1f * sx))))
        y1 = max(0, min(disp_h - 1, int(round(y1f * sy))))
        x2 = max(x1, min(disp_w - 1, int(round(x2f * sx))))
        y2 = max(y1, min(disp_h - 1, int(round(y2f * sy))))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        tag_h = th + baseline + 6
        tag_y1 = y1 - tag_h if y1 - tag_h >= 0 else min(disp_h - tag_h, y1 + 2)
        tag_x1 = max(0, min(x1, disp_w - tw - 9))
        tag_x2 = min(disp_w - 1, tag_x1 + tw + 8)
        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y1 + tag_h), color, -1)
        cv2.putText(
            canvas,
            label,
            (tag_x1 + 4, tag_y1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _fit_hud_text(text: str, max_width: int, start_scale: float = 0.50) -> tuple[str, float]:
    """Scale and cleanly truncate HUD text so it never clips off narrow video frames."""
    scale = start_scale
    while scale > 0.34 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
        scale -= 0.03
    trimmed = text
    while len(trimmed) > 10 and cv2.getTextSize(trimmed, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
        trimmed = trimmed[:-4] + "..."
    return trimmed, scale


def render_annotated_video_frame(
    frame: np.ndarray,
    detections: list[dict],
    class_names: list[str],
    frame_idx: int,
    total_frames: int,
    weights_name: str,
    conf_thresh: float,
    iou_thresh: float,
    elapsed_s: float = 0.0,
    live_fps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Draw detections onto frame and render a non-clipping top HUD banner."""
    h, w = frame.shape[:2]
    annotated = frame.copy()
    draw_detection_boxes(annotated, detections)

    counts = Counter({name: 0 for name in class_names})
    for det in detections:
        counts[det["class_name"]] += 1
    per_class = {name: int(counts[name]) for name in class_names}

    # Ensure even output dimensions for codec compatibility across arbitrary inputs
    pad_right = w % 2
    banner_h = HEADER_HEIGHT + ((h + HEADER_HEIGHT) % 2)
    banner = cv2.copyMakeBorder(
        annotated, banner_h, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=(24, 24, 24)
    )

    total_str = str(total_frames) if total_frames > 0 else "?"
    det_total = len(detections)
    line1_raw = f"F:{frame_idx}/{total_str} | t={elapsed_s:.1f}s | FPS={live_fps:.1f} | Dets={det_total}"
    nonzero_cls = ", ".join(f"{k}:{v}" for k, v in per_class.items() if v > 0) or "none"
    line2_raw = f"{weights_name} conf={conf_thresh:.2f} iou={iou_thresh:.2f} | {nonzero_cls}"

    max_text_w = max(80, w + pad_right - 16)
    line1, s1 = _fit_hud_text(line1_raw, max_text_w, start_scale=0.50)
    line2, s2 = _fit_hud_text(line2_raw, max_text_w, start_scale=0.45)

    cv2.putText(banner, line1, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, s1, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (8, 43), cv2.FONT_HERSHEY_SIMPLEX, s2, (195, 225, 210), 1, cv2.LINE_AA)
    return annotated, banner, per_class


def draw_detections(
    frame: np.ndarray,
    boxes: Any,
    names: dict[int, str],
    frame_idx: int,
    total_frames: int,
    weights_name: str,
    conf_thresh: float,
    iou_thresh: float,
    elapsed_s: float = 0.0,
    live_fps: float = 0.0,
) -> tuple[np.ndarray, Counter]:
    """Backwards-compatible wrapper accepting Ultralytics boxes or pre-extracted detection dicts."""
    h, w = frame.shape[:2]
    class_names = [names[k] for k in sorted(names)]
    detections = boxes if isinstance(boxes, list) else extract_detections(boxes, names, w, h)
    _, banner, per_class = render_annotated_video_frame(
        frame=frame,
        detections=detections,
        class_names=class_names,
        frame_idx=frame_idx,
        total_frames=total_frames,
        weights_name=weights_name,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        elapsed_s=elapsed_s,
        live_fps=live_fps,
    )
    return banner, Counter({k: v for k, v in per_class.items() if v > 0})


def _open_video_writer(output_path: Path, fps: float, out_w: int, out_h: int) -> tuple[cv2.VideoWriter, str]:
    """Initialize VideoWriter using a broadly compatible codec for the requested container."""
    candidates = ["XVID", "MJPG"] if output_path.suffix.lower() == ".avi" else ["mp4v"]
    for codec in candidates:
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (out_w, out_h))
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for: {output_path} ({out_w}x{out_h} @ {fps} FPS)")


def process_video(
    weights_path: Path | None,
    source_path: Path,
    output_path: Path | None,
    conf: float = 0.20,
    iou: float = 0.40,
    imgsz: int = 640,
    device: str = "auto",
    model: YOLO | None = None,
    progress_callback: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Stream video frames through YOLO26s V1, write annotated video, and save frame-wise JSON."""
    weights_resolved = (
        DEFAULT_WEIGHTS if weights_path is None else (weights_path if weights_path.is_absolute() else (REPO_ROOT / weights_path).resolve())
    )
    if not weights_resolved.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_resolved}")
    if not source_path.exists():
        raise FileNotFoundError(f"Input video not found: {source_path}")
    if source_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video format '{source_path.suffix}'. Expected one of {sorted(SUPPORTED_VIDEO_EXTS)}.")

    resolved_device = resolve_device(device)
    out_resolved = resolve_output_path(source_path, weights_resolved, output_path)

    active_model = model if model is not None else YOLO(str(weights_resolved))
    names = {int(k): str(v) for k, v in active_model.names.items()}
    class_names = [names[k] for k in sorted(names)]
    weights_sha = hashlib.sha256(weights_resolved.read_bytes()).hexdigest()

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {source_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0.0 or fps > 240.0:
        fps = 12.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) in: {source_path}")

    pad_right = width % 2
    banner_h = HEADER_HEIGHT + ((h_mod := (height + HEADER_HEIGHT) % 2))
    del h_mod
    out_w = width + pad_right
    out_h = height + banner_h
    writer, codec_used = _open_video_writer(out_resolved, fps, out_w, out_h)

    # Pre-loop warmup on one blank frame matching resolution so steady-state FPS excludes CUDA/model init
    t_warm0 = time.perf_counter()
    _ = active_model.predict(
        source=np.zeros((height, width, 3), dtype=np.uint8),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=resolved_device,
        verbose=False,
        save=False,
    )
    warmup_s = time.perf_counter() - t_warm0

    total_counts: Counter = Counter({c: 0 for c in class_names})
    frame_records: list[dict] = []
    frames_processed = 0
    frames_with_detections = 0
    cancelled = False
    model_tag = _model_label(weights_resolved)

    t_proc0 = time.perf_counter()
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            frames_processed += 1
            results = active_model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=resolved_device,
                verbose=False,
                save=False,
            )
            boxes = results[0].boxes if results else None
            detections = extract_detections(boxes, names, width, height)

            elapsed_s = time.perf_counter() - t_proc0
            live_fps = frames_processed / max(elapsed_s, 1e-6)
            annotated, banner, per_class = render_annotated_video_frame(
                frame=frame,
                detections=detections,
                class_names=class_names,
                frame_idx=frames_processed,
                total_frames=reported_frames,
                weights_name=model_tag,
                conf_thresh=conf,
                iou_thresh=iou,
                elapsed_s=elapsed_s,
                live_fps=live_fps,
            )
            writer.write(banner)

            if detections:
                frames_with_detections += 1
            total_counts.update(per_class)
            frame_records.append(
                {
                    "frame_index": frames_processed,
                    "timestamp_sec": round((frames_processed - 1) / fps, 3),
                    "num_detections": len(detections),
                    "per_class_counts": per_class,
                    "detections": detections,
                }
            )

            if progress_callback is not None:
                progress_callback(
                    {
                        "frame_index": frames_processed,
                        "total_frames": reported_frames,
                        "elapsed_seconds": elapsed_s,
                        "live_fps": live_fps,
                        "orig_frame": frame,
                        "annotated_frame": annotated,
                        "detections": detections,
                        "frame_per_class": per_class,
                        "cumulative_per_class": {c: int(total_counts[c]) for c in class_names},
                    }
                )
    finally:
        cap.release()
        writer.release()

    proc_s = time.perf_counter() - t_proc0
    total_s = warmup_s + proc_s
    avg_proc_fps = frames_processed / max(proc_s, 1e-6)
    overall_fps = frames_processed / max(total_s, 1e-6)

    summary = {
        "model": {
            "weights": str(weights_resolved),
            "model_label": model_tag,
            "sha256": weights_sha,
            "classes": class_names,
        },
        "settings": {
            "conf": round(float(conf), 4),
            "iou": round(float(iou), 4),
            "imgsz": int(imgsz),
            "device": resolved_device,
        },
        "video_info": {
            "source": str(source_path),
            "output": str(out_resolved),
            "codec": codec_used,
            "input_resolution": [width, height],
            "output_resolution": [out_w, out_h],
            "source_fps": round(fps, 3),
            "reported_total_frames": reported_frames,
            "frames_processed": frames_processed,
            "frames_with_detections": frames_with_detections,
            "cancelled": cancelled,
        },
        "performance": {
            "warmup_seconds": round(warmup_s, 3),
            "processing_seconds": round(proc_s, 3),
            "total_elapsed_seconds": round(total_s, 3),
            "average_processing_fps": round(avg_proc_fps, 2),
            "overall_fps_including_warmup": round(overall_fps, 2),
        },
        "summary_counts": {
            "total_detections": int(sum(total_counts.values())),
            "detections_per_class": {c: int(total_counts[c]) for c in class_names},
        },
        "frames": frame_records,
    }

    json_path = out_resolved.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Checkpoint : {weights_resolved} (sha256={weights_sha[:12]}...)")
    print(f"Video out  : {out_resolved} ({frames_processed} frames, {out_w}x{out_h} @ {fps:.2f} src FPS)")
    print(f"JSON report: {json_path} ({len(frame_records)} frame records)")
    print(
        f"Performance: warmup={warmup_s:.2f}s | processing={proc_s:.2f}s ({avg_proc_fps:.2f} FPS) | "
        f"overall={overall_fps:.2f} FPS"
    )
    print(f"Counts     : {summary['summary_counts']['detections_per_class']}")
    return summary


def main() -> int:
    """CLI entrypoint for steel defect video inference."""
    args = parse_args()
    weights_path = args.weights if args.weights.is_absolute() else (REPO_ROOT / args.weights).resolve()
    source_path = args.source if args.source.is_absolute() else (REPO_ROOT / args.source).resolve()
    output_path = resolve_output_path(source_path, weights_path, args.output)

    process_video(
        weights_path=weights_path,
        source_path=source_path,
        output_path=output_path,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
