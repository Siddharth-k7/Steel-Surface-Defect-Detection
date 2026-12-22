"""Task 2: Forensic analysis of the 66 false positives on v10_clean_fp_vert.

Saves:
  - v2_strip/metrics/v10_false_positives.csv & .json (all 66 FPs with seam dist & source crop)
  - v2_strip/artifacts/v10_fp_6crops.png (6 context crops: raw unboxed | red pred box + seam line)
"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from eval_scroll_videos import MERGED_CLASSES, SimpleIoUTracker

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
WEIGHTS = V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
VID_DIR = V2_ROOT / "videos" / "v10_clean_fp_vert"
TEST_IMG_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "images" / "test_cr7"
TEST_LBL_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "labels" / "test_cr7"
ART_DIR = V2_ROOT / "artifacts"
MET_DIR = V2_ROOT / "metrics"


def parse_crop_spec(spec: str) -> tuple[str, int, int]:
    """Parse 'cr7_punching425.jpg[111:400]' -> ('cr7_punching425.jpg', 111, 400)."""
    fname, rest = spec.split("[")
    y0, y1 = rest.rstrip("]").split(":")
    return fname, int(y0), int(y1)


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    MET_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((V2_ROOT / "videos" / "videos_manifest.json").read_text(encoding="utf-8"))
    v10 = next(v for v in manifest["videos"] if v["video_id"] == "v10_clean_fp_vert")
    speed = int(v10["speed_px_per_frame"])
    win_w, win_h = v10["window_size"]
    src_specs = [parse_crop_spec(s) for s in v10["source_images"]]

    # Reconstruct exact canvas vertical seam positions & segment mapping
    segments = []
    seams = []
    cur_y = 0
    for fname, y0, y1 in src_specs:
        span = y1 - y0
        segments.append({"fname": fname, "src_y0": y0, "src_y1": y1, "canvas_y0": cur_y, "canvas_y1": cur_y + span})
        cur_y += span
        seams.append(cur_y)
    seams = seams[:-1]  # internal seams only
    print(f"v10 canvas height reconstructed={cur_y} (manifest={v10['canvas_size'][1]}), seams={seams}")

    gt_data = json.loads((VID_DIR / "gt_frames.json").read_text(encoding="utf-8"))
    gt_boxes_total = sum(len(f["gt_boxes"]) for f in gt_data["frames"])
    assert gt_boxes_total == 0, f"Expected 0 GT boxes in v10, got {gt_boxes_total}"

    import logging
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    model = YOLO(str(WEIGHTS))
    tracker = SimpleIoUTracker(iou_thr=0.20, max_age=4)
    cap = cv2.VideoCapture(str(VID_DIR / "v10_clean_fp_vert.mp4"))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)

    fp_rows = []
    frames_cache: dict[int, np.ndarray] = {}
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(source=frame, imgsz=640, conf=0.25, iou=0.60, half=True, device=0, verbose=False, save=False)[0]
        if res.boxes is not None and len(res.boxes):
            pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pc = res.boxes.cls.cpu().numpy().astype(np.int64)
            ps = res.boxes.conf.cpu().numpy().astype(np.float32)
            tids = tracker.update(pb, pc, ps, fidx)
            frames_cache[fidx] = frame.copy()
            # Map frame offset -> canvas y
            y_off = fidx * speed
            for b, c, s, tid in zip(pb, pc, ps, tids):
                x1, y1, x2, y2 = [float(v) for v in b]
                cy_canvas = y_off + (y1 + y2) / 2.0
                # Find nearest seam to box [y_off+y1, y_off+y2]
                by1_c, by2_c = y_off + y1, y_off + y2
                dist_seam = min(
                    0.0 if by1_c <= sm <= by2_c else min(abs(by1_c - sm), abs(by2_c - sm))
                    for sm in seams
                )
                seg = next((sg for sg in segments if sg["canvas_y0"] <= cy_canvas < sg["canvas_y1"]), segments[-1])
                fp_rows.append({
                    "fp_index": len(fp_rows) + 1,
                    "frame_index": fidx,
                    "timestamp_s": round(fidx / fps, 3),
                    "track_id": int(tid),
                    "class_name": MERGED_CLASSES[int(c)],
                    "conf": round(float(s), 4),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                    "w_px": round(x2 - x1, 1),
                    "h_px": round(y2 - y1, 1),
                    "canvas_y_center": round(cy_canvas, 1),
                    "src_y_est": round(seg["src_y0"] + (cy_canvas - seg["canvas_y0"]), 1),
                    "source_crop": f"{seg['fname']}[{seg['src_y0']}:{seg['src_y1']}]",
                    "nearest_seam_px": round(float(dist_seam), 1),
                    "overlaps_seam": bool(dist_seam == 0.0),
                })
        fidx += 1
    cap.release()

    print(f"Total frames={fidx} | Total FPs={len(fp_rows)} | Tracks={len(tracker.tracks)}")
    print("By class:", Counter(r["class_name"] for r in fp_rows))
    print("By track:", Counter(r["track_id"] for r in fp_rows))
    print("Overlaps seam:", sum(1 for r in fp_rows if r["overlaps_seam"]), "/", len(fp_rows))

    # Summarize each track
    track_summary = {}
    for tid in sorted(tracker.tracks.keys()):
        tr_rows = [r for r in fp_rows if r["track_id"] == tid]
        peak = max(tr_rows, key=lambda r: r["conf"])
        track_summary[str(tid)] = {
            "count": len(tr_rows),
            "classes": dict(Counter(r["class_name"] for r in tr_rows)),
            "frames": [tr_rows[0]["frame_index"], tr_rows[-1]["frame_index"]],
            "conf_range": [min(r["conf"] for r in tr_rows), max(r["conf"] for r in tr_rows)],
            "source_crops": sorted({r["source_crop"] for r in tr_rows}),
            "seam_overlaps": sum(1 for r in tr_rows if r["overlaps_seam"]),
            "peak_frame": peak["frame_index"],
            "peak_conf": peak["conf"],
            "peak_bbox": [peak["x1"], peak["y1"], peak["x2"], peak["y2"]],
        }
    print("Track summary:", json.dumps(track_summary, indent=2))

    # Save CSV + JSON of all 66 FPs
    csv_path = MET_DIR / "v10_false_positives.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(fp_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(fp_rows)
    (MET_DIR / "v10_false_positives.json").write_text(
        json.dumps({"total_fps": len(fp_rows), "track_summary": track_summary, "seams_canvas_y": seams, "false_positives": fp_rows}, indent=2),
        encoding="utf-8",
    )

    # Select 6 informative crops: 1 peak crop from each of the 4 tracks, plus 2 more diverse frames (mid-conf / seam / alternate location)
    selected = []
    seen_frames = set()
    for tid in sorted(tracker.tracks.keys()):
        tr_rows = sorted([r for r in fp_rows if r["track_id"] == tid], key=lambda r: -r["conf"])
        pick = next((r for r in tr_rows if r["frame_index"] not in seen_frames), tr_rows[0])
        selected.append(pick)
        seen_frames.add(pick["frame_index"])
    # Add 2 more distinct frames from the longest track(s) (earliest/lowest-conf and median)
    by_len = sorted(track_summary.items(), key=lambda kv: -kv[1]["count"])
    for tid_s, _ in by_len:
        if len(selected) >= 6:
            break
        tr_rows = sorted([r for r in fp_rows if r["track_id"] == int(tid_s) and r["frame_index"] not in seen_frames], key=lambda r: r["conf"])
        if tr_rows:
            pick = tr_rows[0] if len(selected) == 4 else tr_rows[len(tr_rows) // 2]
            selected.append(pick)
            seen_frames.add(pick["frame_index"])

    # Also build side-by-side raw ORIGINAL (unblurred test_cr7!) + v10 raw + v10 boxed crop
    pad = 75
    tile_w, tile_h = 220, 220
    cards = []
    for idx, r in enumerate(selected[:6], start=1):
        fr = frames_cache[r["frame_index"]]
        fh, fw = fr.shape[:2]
        x1, y1, x2, y2 = int(round(r["x1"])), int(round(r["y1"])), int(round(r["x2"])), int(round(r["y2"]))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(fw, x2 + pad), min(fh, y2 + pad)

        crop_raw = fr[cy1:cy2, cx1:cx2].copy()
        crop_box = crop_raw.copy()
        # Draw red predicted box
        cv2.rectangle(crop_box, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (25, 25, 235), 2)
        # Draw yellow dashed line for any seam falling inside crop
        y_off = r["frame_index"] * speed
        for sm in seams:
            sy = int(round(sm - y_off - cy1))
            if 0 <= sy < crop_box.shape[0]:
                for sx in range(0, crop_box.shape[1], 12):
                    cv2.line(crop_box, (sx, sy), (min(sx + 6, crop_box.shape[1] - 1), sy), (0, 230, 255), 1)

        # Also extract unblurred original test_cr7 region for direct human inspection!
        src_fname = r["source_crop"].split("[")[0]
        orig_im = cv2.imread(str(TEST_IMG_DIR / src_fname))
        # Center around src_y_est and same x range
        oh, ow = orig_im.shape[:2]
        half_h = (cy2 - cy1) // 2
        oy_c = int(round(r["src_y_est"]))
        oy1, oy2 = max(0, oy_c - half_h), min(oh, oy_c + half_h)
        orig_crop = orig_im[oy1:oy2, cx1:cx2].copy()

        # Resize 3 sub-tiles side-by-side: [Orig CR7] | [v10 Raw] | [v10 + Red Box]
        def sq(img, tag, color):
            rs = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(rs, (0, 0), (tile_w, 22), (24, 24, 24), -1)
            cv2.putText(rs, tag, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
            return rs

        t1 = sq(orig_crop, "Orig CR7 (clean)", (130, 235, 130))
        t2 = sq(crop_raw, "v10 Raw (blur+bri)", (225, 225, 225))
        t3 = sq(crop_box, "v10 Pred (Red)", (110, 110, 255))
        row_t = np.hstack([t1, t2, t3])
        hdr = np.full((34, row_t.shape[1], 3), 38, dtype=np.uint8)
        caption = (
            f"Crop {idx}: F{r['frame_index']} Track#{r['track_id']} | {r['class_name']} ({r['conf']:.2f}) "
            f"| {r['w_px']:.0f}x{r['h_px']:.0f}px | seam_dist={r['nearest_seam_px']:.0f}px | {r['source_crop']}"
        )
        cv2.putText(hdr, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        card = np.vstack([hdr, row_t])
        cards.append(cv2.copyMakeBorder(card, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(245, 245, 245)))

    # Stack 3x2 grid (3 rows x 2 cols -> crisp readable width!)
    grid_rows = []
    for i in range(0, len(cards), 2):
        grid_rows.append(np.hstack(cards[i : i + 2]))
    full = np.vstack(grid_rows)
    title = np.full((42, full.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        title,
        "v10_clean_fp_vert — 6 Representative False Positive Crops (total 66 FPs across 4 tracks | yellow dash = stitch seam)",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    out_img = ART_DIR / "v10_fp_6crops.png"
    cv2.imwrite(str(out_img), np.vstack([title, full]))
    print(f"Saved: {out_img} ({full.shape[1]}x{full.shape[0] + 42})")


if __name__ == "__main__":
    main()
