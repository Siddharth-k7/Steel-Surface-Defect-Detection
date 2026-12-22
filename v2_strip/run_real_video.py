"""Task 3: Qualitative real-footage runner for Strip V2 (no labels / no accuracy metrics).

Runs exp_b_yolo26s_640 frame-by-frame in FP16 at conf=0.25 (default) on any video path,
streams output to an annotated MP4, saves a JSON summary (qualitative counts only),
and exports 6 evenly spaced screenshots + a 2x3 contact sheet.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
DEFAULT_WEIGHTS = (
    REPO / "weights" / "strip_v2_best.pt"
    if (REPO / "weights" / "strip_v2_best.pt").exists()
    else V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
)
DEFAULT_OUT_ROOT = V2_ROOT / "real_outputs"

CLASS_COLORS_BGR = {
    "scratch_linear": (0, 140, 255),
    "inclusion": (0, 215, 255),
    "patch_spot": (220, 90, 255),
    "pit": (60, 60, 255),
    "dent_deformation": (255, 190, 40),
    "hole_punch": (80, 230, 80),
    "other": (180, 180, 180),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Strip V2 (exp_b_yolo26s_640) on real factory video (qualitative only).")
    p.add_argument("--source", type=Path, required=True, help="Input video file (.mp4, .avi, .mov, .ogv, .webm, .mkv).")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Model weights path.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output folder (default: v2_strip/real_outputs/<stem>_<ts>).")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    p.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold (default: 0.60).")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    p.add_argument("--device", type=str, default="auto", help="CUDA device or 'cpu' (default: auto).")
    p.add_argument("--num-shots", type=int, default=6, help="Number of evenly spaced screenshots (default: 6).")
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (0 = process all frames).")
    return p.parse_args()


def resolve_device(dev_arg: str) -> tuple[str | int, bool]:
    if dev_arg.lower() == "auto":
        if torch.cuda.is_available():
            return 0, True
        return "cpu", False
    if dev_arg.lower() == "cpu":
        return "cpu", False
    return int(dev_arg) if dev_arg.isdigit() else dev_arg, torch.cuda.is_available()


def draw_overlay(
    frame: np.ndarray,
    dets: list[dict],
    frame_idx: int,
    total_frames: int,
    elapsed_s: float,
    live_fps: float,
    conf_thr: float,
    iou_thr: float,
    source_name: str,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    thick = max(2, round(min(w, h) / 360))
    fscale = max(0.45, min(w, h) / 1150.0)
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        col = CLASS_COLORS_BGR.get(d["class_name"], (0, 165, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        lbl = f"{d['class_name']} {d['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fscale, 1)
        ty1 = y1 - th - base - 6 if y1 - th - base - 6 >= 0 else min(h - th - base - 6, y1 + 2)
        tx1 = max(0, min(x1, w - tw - 8))
        cv2.rectangle(canvas, (tx1, ty1), (tx1 + tw + 6, ty1 + th + base + 5), col, -1)
        cv2.putText(canvas, lbl, (tx1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (20, 20, 20), 1, cv2.LINE_AA)

    pad_r = w % 2
    hdr_h = 54 + ((h + 54) % 2)
    out = cv2.copyMakeBorder(canvas, hdr_h, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    per_cls = Counter(d["class_name"] for d in dets)
    cls_str = ", ".join(f"{k}:{v}" for k, v in sorted(per_cls.items())) or "none"
    tstr = str(total_frames) if total_frames > 0 else "?"
    l1 = f"QUALITATIVE ONLY (NO LABELS) | {source_name} | F:{frame_idx}/{tstr} | t={elapsed_s:.1f}s | {live_fps:.1f} FPS"
    l2 = f"Strip V2 exp_b_640 FP16 | conf={conf_thr:.2f} iou={iou_thr:.2f} | dets={len(dets)} | {cls_str}"
    hs = max(0.36, min(0.50, w / 1650.0))
    cv2.putText(out, l1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, hs, (140, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(out, l2, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, hs, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def make_contact_sheet(shots: list[tuple[int, np.ndarray]], out_path: Path, title: str) -> None:
    if not shots:
        return
    tile_w = 560
    sample_h, sample_w = shots[0][1].shape[:2]
    tile_h = max(180, int(round(tile_w * sample_h / max(sample_w, 1))))
    tiles = []
    for fidx, img in shots:
        rs = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA if img.shape[1] > tile_w else cv2.INTER_CUBIC)
        tiles.append(cv2.copyMakeBorder(rs, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(240, 240, 240)))
    while len(tiles) % 3 != 0:
        tiles.append(np.full_like(tiles[0], 30))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    grid = np.vstack(rows)
    hdr = np.full((38, grid.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(hdr, title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([hdr, grid]))


def main() -> None:
    args = parse_args()
    src = args.source if args.source.is_absolute() else (REPO / args.source).resolve()
    weights = args.weights if args.weights.is_absolute() else (REPO / args.weights).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    if args.output_dir is not None:
        out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO / args.output_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = (DEFAULT_OUT_ROOT / f"{src.stem}_{stamp}").resolve()
    shots_dir = out_dir / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    import logging
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    device, use_half = resolve_device(args.device)
    model = YOLO(str(weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    class_list = [names[k] for k in sorted(names)]

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    effective_total = min(reported, args.max_frames) if (args.max_frames > 0 and reported > 0) else (args.max_frames or reported)

    # Precompute 6 evenly spaced 1-based target frame indices inside effective_total
    if effective_total >= args.num_shots and args.num_shots > 0:
        shot_targets = {
            int(round(1 + i * (effective_total - 1) / max(args.num_shots - 1, 1)))
            for i in range(args.num_shots)
        }
        # Avoid very first/last black fade frame when video is long (>30 frames)
        if effective_total >= 30 and args.num_shots == 6:
            shot_targets = {
                int(round(effective_total * frac))
                for frac in (0.08, 0.25, 0.42, 0.58, 0.75, 0.92)
            }
    else:
        shot_targets = set(range(1, max(2, effective_total + 1)))

    out_w = w + (w % 2)
    out_h = h + 54 + ((h + 54) % 2)
    out_mp4 = out_dir / f"{src.stem}_strip_v2_annotated.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open MP4 writer: {out_mp4}")

    # Warmup once on CUDA
    if use_half:
        dummy = np.zeros((min(h, 640), min(w, 640), 3), dtype=np.uint8)
        model.predict(source=dummy, imgsz=args.imgsz, conf=args.conf, iou=args.iou, half=True, device=device, verbose=False)

    total_counts: Counter = Counter({c: 0 for c in class_list})
    conf_samples: dict[str, list[float]] = {c: [] for c in class_list}
    frames_with_dets = 0
    frame_records = []
    saved_shots: list[tuple[int, np.ndarray]] = []
    shot_paths: list[str] = []

    t0 = time.perf_counter()
    fidx = 0
    try:
        while True:
            if args.max_frames > 0 and fidx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            fidx += 1
            res = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                half=use_half,
                device=device,
                verbose=False,
                save=False,
            )[0]
            dets = []
            if res.boxes is not None and len(res.boxes):
                for (x1, y1, x2, y2), sc, ci in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                ):
                    cname = names.get(int(ci), f"class_{int(ci)}")
                    dets.append({
                        "class_id": int(ci),
                        "class_name": cname,
                        "confidence": round(float(sc), 4),
                        "xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                    })
                    total_counts[cname] += 1
                    conf_samples[cname].append(float(sc))
            if dets:
                frames_with_dets += 1

            elapsed = time.perf_counter() - t0
            live_fps = fidx / max(elapsed, 1e-6)
            ann = draw_overlay(frame, dets, fidx, effective_total, elapsed, live_fps, args.conf, args.iou, src.name)
            writer.write(ann)

            if fidx in shot_targets:
                shot_p = shots_dir / f"shot_{len(saved_shots) + 1:02d}_f{fidx:05d}.jpg"
                cv2.imwrite(str(shot_p), ann, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved_shots.append((fidx, ann))
                shot_paths.append(str(shot_p))

            frame_records.append({
                "frame_index": fidx,
                "timestamp_s": round((fidx - 1) / fps, 3),
                "num_detections": len(dets),
                "per_class_counts": {k: int(v) for k, v in Counter(d["class_name"] for d in dets).items()},
                "detections": dets,
            })
    finally:
        cap.release()
        writer.release()

    proc_s = time.perf_counter() - t0
    contact_path = out_dir / f"{src.stem}_contact_sheet.jpg"
    make_contact_sheet(
        saved_shots,
        contact_path,
        f"{src.name} — Strip V2 exp_b_640 FP16 conf={args.conf:.2f} (QUALITATIVE ONLY, NO LABELS)",
    )

    per_cls_summary = {}
    for c in class_list:
        vals = conf_samples[c]
        per_cls_summary[c] = {
            "count": int(total_counts[c]),
            "mean_conf": round(float(np.mean(vals)), 4) if vals else None,
            "max_conf": round(float(np.max(vals)), 4) if vals else None,
        }

    summary = {
        "evaluation_mode": "qualitative_only_no_ground_truth_labels",
        "accuracy_metrics": None,
        "model_weights": str(weights),
        "fp16": use_half,
        "settings": {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "device": str(device)},
        "video_info": {
            "source": str(src),
            "output_mp4": str(out_mp4),
            "contact_sheet": str(contact_path),
            "screenshots": shot_paths,
            "input_resolution": [w, h],
            "source_fps": round(fps, 3),
            "frames_processed": fidx,
            "frames_with_detections": frames_with_dets,
            "pct_frames_with_detections": round(frames_with_dets / max(fidx, 1) * 100.0, 1),
        },
        "performance": {
            "processing_seconds": round(proc_s, 3),
            "average_e2e_fps": round(fidx / max(proc_s, 1e-6), 2),
        },
        "detection_counts_unverified": {
            "total_predicted_boxes": int(sum(total_counts.values())),
            "mean_boxes_per_frame": round(sum(total_counts.values()) / max(fidx, 1), 2),
            "per_class": per_cls_summary,
        },
        "frames": frame_records,
    }
    json_path = out_dir / f"{src.stem}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Source      : {src.name} ({w}x{h}, {fidx} frames processed @ {summary['performance']['average_e2e_fps']} E2E FPS)")
    print(f"Output MP4  : {out_mp4}")
    print(f"JSON        : {json_path}")
    print(f"Screenshots : {len(shot_paths)} -> {shots_dir}")
    print(f"Contact     : {contact_path}")
    print(f"Pred counts (NO GT): total={summary['detection_counts_unverified']['total_predicted_boxes']} | "
          f"frames_w_det={frames_with_dets}/{fidx} ({summary['video_info']['pct_frames_with_detections']}%)")
    for c in class_list:
        if per_cls_summary[c]["count"] > 0:
            print(f"  {c:18s}: {per_cls_summary[c]['count']:5d} (mean_conf={per_cls_summary[c]['mean_conf']}, max={per_cls_summary[c]['max_conf']})")


if __name__ == "__main__":
    main()
