"""Fixed simulated continuous steel strip showcase (v2) inside v2_strip/continuous_showcase/fixed_v2/.

Strictly held-out test_cr7 ONLY. Zero train/val, zero GC10/NEU, zero retraining, zero mirroring.
Fixes applied vs. v1 (continuous_strip_summary.json):
  1. Native scale: 1 strip px = 1 dataset px; world strip height = 400 px; inference window = 640x400.
     (Only upscaled to 880x550 inside 1280x720 for display, preserving exact 1.60:1 aspect ratio.)
     Reports exact pixel scale vs. original test_cr7 (400->640 = 1.60x vs 640->640 = 1.00x = 0.625x).
  2. Halved blur (Gaussian sigma 0.50->0.25, motion [0.15,0.70,0.15]->[0.075,0.85,0.075]),
     halved noise (sigma 1.6->0.8 with np.rint rounding), small feathering (margin=6, rim=4 px).
  3. Exact tight GT boxes transformed directly from original test_cr7 YOLO labels (runtime asserted).
  4. 10 pasted defects per class (60 total) spread cleanly across the strip.
  5. Reports pure model inference FPS/ms (excluding HUD/MP4 drawing) + E2E FPS + 10 s control strip
     + side-by-side comparison vs. v1 + 4 screenshots.
"""

from __future__ import annotations

from collections import Counter, deque
import json
import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent.parent
V2_ROOT = REPO / "v2_strip"
SHOWCASE_ROOT = V2_ROOT / "continuous_showcase"
OUT_DIR = SHOWCASE_ROOT / "fixed_v2"
SHOTS_DIR = OUT_DIR / "screenshots"
WEIGHTS = V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
TEST_IMG_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "images" / "test_cr7"
TEST_LBL_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "labels" / "test_cr7"
PREV_SUMMARY = SHOWCASE_ROOT / "continuous_strip_summary.json"

# Reuse seamless quilting functions from parent make_continuous_strip.py (read-only import!)
sys.path.insert(0, str(V2_ROOT))
from make_continuous_strip import (
    ALL_NAMES,
    CLASS_COLORS_BGR,
    CR7_CLASSES,
    SHORT,
    box_iou_matrix,
    collect_clean_bg_patches,
    load_yolo_gt,
    quilt_seamless_strip,
)

SEED = 2026122
FPS = 30
OUT_W, OUT_H = 1280, 720
HUD_H = 60
VIEW_W = 880
VIEW_H = 550                         # exact 640:400 = 1.6:1 display aspect (no stretching!)
SIDE_W = OUT_W - VIEW_W              # 400 px side panel
WIN_W, WIN_H = 640, 400              # native scale: 1 strip px = 1 dataset px, 640 wide!
PAD_JITTER = 6
SCROLL_SPEED = 10                    # px/frame -> 300 px/s (~2.1s across 640 px window)
CONTROL_FRAMES = 300                 # 10.0 s @ 30 fps
TARGET_PER_CLASS = 10                # 60 total defects!
MIN_VISIBLE_FRAC = 0.40


def collect_defect_patches_tight(rng: np.random.Generator, target_per_class: int = 10, margin: int = 6) -> dict[int, list[dict]]:
    """Extract 10 isolated single-defect patches per class from test_cr7 ONLY (small 6 px margin)."""
    by_cls: dict[int, list[dict]] = {i: [] for i in range(len(CR7_CLASSES))}
    img_paths = sorted(p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(img_paths) == 812

    for ip in img_paths:
        im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape
        gts = load_yolo_gt(TEST_LBL_DIR / f"{ip.stem}.txt", w, h)
        for idx, (cid, x1, y1, x2, y2) in enumerate(gts):
            if not (0 <= cid < len(CR7_CLASSES)):
                continue
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6 or bw > 220 or bh > 280:
                continue
            if x1 < margin + 3 or y1 < margin + 3 or x2 > w - margin - 3 or y2 > h - margin - 3:
                continue
            px1, py1 = int(round(x1)) - margin, int(round(y1)) - margin
            px2, py2 = int(round(x2)) + margin, int(round(y2)) + margin
            isolated = True
            for j, (_, ox1, oy1, ox2, oy2) in enumerate(gts):
                if j == idx:
                    continue
                if not (px2 <= ox1 or px1 >= ox2 or py2 <= oy1 or py1 >= oy2):
                    isolated = False
                    break
            if not isolated:
                continue
            patch = im[py1:py2, px1:px2]
            border_pixels = np.concatenate([patch[:3, :].ravel(), patch[-3:, :].ravel(), patch[:, :3].ravel(), patch[:, -3:].ravel()])
            b_mean, b_std = float(border_pixels.mean()), float(border_pixels.std())
            if not (85.0 <= b_mean <= 165.0 and b_std <= 18.0):
                continue
            by_cls[cid].append({
                "cid": cid,
                "class_name": CR7_CLASSES[cid],
                "patch": patch.copy(),
                "rel_box": [float(x1 - px1), float(y1 - py1), float(x2 - px1), float(y2 - py1)],
                "source_image": ip.name,
                "source_box_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "raw_box_wh": [round(bw, 2), round(bh, 2)],
            })

    chosen = {}
    for cid, items in by_cls.items():
        rng.shuffle(items)
        picks, seen_src = [], set()
        for it in items:
            if it["source_image"] in seen_src:
                continue
            picks.append(it)
            seen_src.add(it["source_image"])
            if len(picks) >= target_per_class:
                break
        if len(picks) < target_per_class:
            raise RuntimeError(f"Only found {len(picks)}/{target_per_class} isolated patches for {CR7_CLASSES[cid]}")
        chosen[cid] = picks
        print(f"Defect pool {CR7_CLASSES[cid]:18s}: {len(items):3d} candidates -> picked {len(picks)}")
    return chosen


def composite_defects_small_feather(
    strip: np.ndarray,
    defect_pool: dict[int, list[dict]],
    rng: np.random.Generator,
    x_safe_start: int = 560,
    feather_rim: int = 4,
) -> tuple[np.ndarray, list[dict]]:
    """Composite 60 spread-out defects with tight 4 px cosine feathering and exact GT transform."""
    canvas = strip.copy()
    ch, cw = canvas.shape[:2]

    # Interleave classes across the strip so every segment showcases mixed defects!
    schedule = []
    for k in range(max(len(v) for v in defect_pool.values())):
        round_items = [defect_pool[cid][k] for cid in range(len(CR7_CLASSES)) if k < len(defect_pool[cid])]
        rng.shuffle(round_items)
        schedule.extend(round_items)

    placed_gt = []
    cur_x = x_safe_start
    for it in schedule:
        patch = it["patch"].astype(np.float32)
        ph, pw = patch.shape
        # Spread out nicely with slight irregular jitter
        gap = int(rng.integers(72, 138))
        px = cur_x + gap
        if px + pw >= cw - 560:
            raise RuntimeError(f"Canvas too short at defect {len(placed_gt)+1}/{len(schedule)} (x={px+pw} >= {cw-560})")
        y_lo = 14
        y_hi = max(y_lo + 1, ch - ph - 14)
        py = int(rng.integers(y_lo, y_hi))

        roi = canvas[py : py + ph, px : px + pw]
        bm = np.zeros((ph, pw), dtype=bool)
        bm[:3, :] = bm[-3:, :] = bm[:, :3] = bm[:, -3:] = True
        local_bg = float(roi[bm].mean())
        patch_bg = float(patch[bm].mean())
        shifted = np.clip(patch + (local_bg - patch_bg), 0.0, 255.0)

        # Small outer-rim feathering (4 px) -> 100% crisp untouched pixels inside the GT box!
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        d_edge = np.minimum(np.minimum(xx, pw - 1 - xx), np.minimum(yy, ph - 1 - yy))
        ramp = np.clip(d_edge / max(float(feather_rim), 1.0), 0.0, 1.0)
        alpha = 0.5 - 0.5 * np.cos(np.pi * ramp)
        canvas[py : py + ph, px : px + pw] = alpha * shifted + (1.0 - alpha) * roi

        gx1, gy1, gx2, gy2 = it["rel_box"]
        wx1, wy1, wx2, wy2 = px + gx1, py + gy1, px + gx2, py + gy2
        # Strict assertion: GT box matches original labeled box extent (NOT padded patch!)
        assert abs((wx2 - wx1) - it["raw_box_wh"][0]) < 0.05, "GT width mismatch!"
        assert abs((wy2 - wy1) - it["raw_box_wh"][1]) < 0.05, "GT height mismatch!"

        placed_gt.append({
            "gt_id": len(placed_gt) + 1,
            "class_id": it["cid"],
            "class_name": it["class_name"],
            "world_xyxy": [round(wx1, 2), round(wy1, 2), round(wx2, 2), round(wy2, 2)],
            "source_image": it["source_image"],
            "source_box_xyxy": it["source_box_xyxy"],
            "box_wh_native_px": it["raw_box_wh"],
        })
        cur_x = px + pw

    print(f"Placed {len(placed_gt)} defects (x up to {cur_x}/{cw - 560}): {dict(Counter(g['class_name'] for g in placed_gt))}")
    return canvas, placed_gt


def apply_halved_optics(strip_gray: np.ndarray) -> np.ndarray:
    """Whole-strip optics with HALVED blur strength vs. v1 (sigma 0.50->0.25, motion 0.15->0.075)."""
    h, w = strip_gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 4.5 * ((xx / max(w - 1, 1)) - 0.5) - 4.0 * ((yy - h / 2.0) / (h / 2.0)) ** 2
    out = np.clip(strip_gray + grad, 0.0, 255.0)
    gauss = cv2.GaussianBlur(out, (3, 3), 0.25)
    k_motion = np.array([[0.075, 0.85, 0.075]], dtype=np.float32)
    out = cv2.filter2D(gauss, -1, k_motion)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def compose_ui_frame(
    view_bgr: np.ndarray,
    recent_events: deque,
    infer_fps: float,
    infer_ms: float,
    dets_in_frame: int,
    banner_title: str,
    legend_text: str,
    mode_tag: str,
) -> np.ndarray:
    """Compose 1280x720 with exact 640:400 aspect viewport (880x550) upscaled only for display."""
    canvas = np.full((OUT_H, OUT_W, 3), (22, 24, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (OUT_W, HUD_H), (16, 18, 22), -1)
    cv2.line(canvas, (0, HUD_H - 1), (OUT_W, HUD_H - 1), (70, 78, 92), 1)
    cv2.putText(canvas, banner_title, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (105, 225, 255), 2, cv2.LINE_AA)
    hud_stats = (
        f"Model FPS: {infer_fps:5.1f}  |  Infer: {infer_ms:5.1f} ms  |  "
        f"Detections in frame: {dets_in_frame}  |  {legend_text}"
    )
    cv2.putText(canvas, hud_stats, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 242), 1, cv2.LINE_AA)

    # Center native-aspect 880x550 strip cleanly inside 880x660 left pane
    y_pad = HUD_H + ((OUT_H - HUD_H) - VIEW_H) // 2
    rs = cv2.resize(view_bgr, (VIEW_W, VIEW_H), interpolation=cv2.INTER_CUBIC)
    canvas[y_pad : y_pad + VIEW_H, 0:VIEW_W] = rs
    cv2.putText(
        canvas,
        "Native inference: 640x400 (1 strip px = 1 dataset px) | Display upscaled 1.375x (880x550) only",
        (16, OUT_H - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (145, 155, 170),
        1,
        cv2.LINE_AA,
    )

    # Side panel: recent detections only (NO track IDs, NO total counts!)
    px = VIEW_W
    cv2.line(canvas, (px, HUD_H), (px, OUT_H), (70, 78, 92), 1)
    cv2.putText(canvas, "RECENT DETECTIONS", (px + 18, HUD_H + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Model: exp_b_yolo26s_640 | conf>=0.25", (px + 18, HUD_H + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 178, 195), 1, cv2.LINE_AA)
    cv2.putText(canvas, mode_tag, (px + 18, HUD_H + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (130, 195, 165), 1, cv2.LINE_AA)
    cv2.line(canvas, (px + 14, HUD_H + 82), (OUT_W - 14, HUD_H + 82), (62, 68, 80), 1)

    y_row = HUD_H + 108
    if not recent_events:
        cv2.putText(canvas, "(No detections yet)", (px + 20, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (130, 138, 150), 1, cv2.LINE_AA)
    else:
        for ev in list(recent_events)[:16]:
            col = CLASS_COLORS_BGR.get(ev["class_name"], (0, 165, 255))
            cv2.rectangle(canvas, (px + 18, y_row - 12), (px + 30, y_row), col, -1)
            txt = f"{ev['time_s']:5.1f}s  {SHORT.get(ev['class_name'], ev['class_name']):8s}  {ev['conf']:.2f}"
            cv2.putText(canvas, txt, (px + 40, y_row - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (232, 236, 244), 1, cv2.LINE_AA)
            y_row += 28
            if y_row > OUT_H - 96:
                break

    cv2.line(canvas, (px + 14, OUT_H - 84), (OUT_W - 14, OUT_H - 84), (62, 68, 80), 1)
    cv2.putText(canvas, "CLASSES", (px + 18, OUT_H - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 178, 195), 1, cv2.LINE_AA)
    for i, cname in enumerate(CR7_CLASSES):
        col = CLASS_COLORS_BGR[cname]
        lx = px + 18 + (i % 2) * 185
        ly = OUT_H - 42 + (i // 2) * 18
        cv2.rectangle(canvas, (lx, ly - 9), (lx + 10, ly), col, -1)
        cv2.putText(canvas, cname, (lx + 16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 232), 1, cv2.LINE_AA)
    return canvas


def run_video(
    model: YOLO,
    world_u8: np.ndarray,
    placed_gt: list[dict],
    num_frames: int,
    rng: np.random.Generator,
    banner_title: str,
    out_showcase_mp4: Path,
    out_gt_pred_mp4: Path | None,
    imgsz: int,
    noise_sigma: float,
    shot_frames: set[int] | None = None,
) -> dict:
    w_sc = cv2.VideoWriter(str(out_showcase_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))
    w_gp = cv2.VideoWriter(str(out_gt_pred_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H)) if out_gt_pred_mp4 else None

    recent = deque(maxlen=16)
    tp_cls, fp_cls, fn_cls = Counter(), Counter(), Counter()
    total_gt_boxes = 0
    total_pred_boxes = 0
    control_fps_log = []
    infer_ms_list = []
    saved_shots = []

    # Warmup GPU cleanly before timing
    dummy = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(source=dummy, imgsz=imgsz, conf=0.25, iou=0.60, half=True, device=0, verbose=False)

    t_e2e_start = time.perf_counter()
    for fidx in range(num_frames):
        dx_f = 0.7 * np.sin(2.0 * np.pi * fidx / 23.0) + float(rng.normal(0.0, 0.35))
        dy_f = 1.2 * np.sin(2.0 * np.pi * fidx / 17.0 + 0.6) + float(rng.normal(0.0, 0.45))
        x_off = max(0, min(world_u8.shape[1] - WIN_W, int(round(PAD_JITTER + fidx * SCROLL_SPEED + dx_f))))
        y_off = max(0, min(world_u8.shape[0] - WIN_H, int(round(PAD_JITTER + dy_f))))

        frame_gray = world_u8[y_off : y_off + WIN_H, x_off : x_off + WIN_W].astype(np.float32)
        if noise_sigma > 0:
            frame_gray = np.clip(np.rint(frame_gray + rng.normal(0.0, noise_sigma, frame_gray.shape)), 0.0, 255.0)
        frame_bgr = cv2.cvtColor(frame_gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # Time PURE model inference ONLY (excludes HUD drawing, resizing, MP4 writing)
        ti0 = time.perf_counter()
        res = model.predict(source=frame_bgr, imgsz=imgsz, conf=0.25, iou=0.60, half=True, device=0, verbose=False, save=False)[0]
        infer_ms = (time.perf_counter() - ti0) * 1000.0
        infer_ms_list.append(infer_ms)

        if res.boxes is not None and len(res.boxes):
            pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pc = res.boxes.cls.cpu().numpy().astype(np.int64)
            ps = res.boxes.conf.cpu().numpy().astype(np.float32)
        else:
            pb = np.zeros((0, 4), dtype=np.float32)
            pc = np.zeros((0,), dtype=np.int64)
            ps = np.zeros((0,), dtype=np.float32)
        total_pred_boxes += len(pb)

        # Exact viewport-clipped GT boxes (>= 40% visible)
        gt_b_list, gt_c_list = [], []
        for g in placed_gt:
            wx1, wy1, wx2, wy2 = g["world_xyxy"]
            area_full = max((wx2 - wx1) * (wy2 - wy1), 1e-6)
            lx1, ly1 = max(0.0, wx1 - x_off), max(0.0, wy1 - y_off)
            lx2, ly2 = min(float(WIN_W), wx2 - x_off), min(float(WIN_H), wy2 - y_off)
            if lx2 > lx1 and ly2 > ly1 and ((lx2 - lx1) * (ly2 - ly1)) / area_full >= MIN_VISIBLE_FRAC:
                gt_b_list.append([lx1, ly1, lx2, ly2])
                gt_c_list.append(int(g["class_id"]))
        gb = np.asarray(gt_b_list, dtype=np.float32) if gt_b_list else np.zeros((0, 4), dtype=np.float32)
        gc = np.asarray(gt_c_list, dtype=np.int64) if gt_c_list else np.zeros((0,), dtype=np.int64)
        total_gt_boxes += len(gb)

        # Match same-class greedy IoU>=0.50
        matched_gt, matched_pr = set(), set()
        if len(gb) and len(pb):
            iou = box_iou_matrix(gb, pb)
            same = gc[:, None] == pc[None, :]
            gi_a, pi_a = np.nonzero((iou >= 0.50) & same)
            if len(gi_a):
                for k in np.argsort(-iou[gi_a, pi_a]):
                    gi, pi = int(gi_a[k]), int(pi_a[k])
                    if gi not in matched_gt and pi not in matched_pr:
                        matched_gt.add(gi)
                        matched_pr.add(pi)
                        tp_cls[CR7_CLASSES[int(gc[gi])]] += 1
        for gi in range(len(gb)):
            if gi not in matched_gt:
                fn_cls[CR7_CLASSES[int(gc[gi])]] += 1
        for pi in range(len(pb)):
            if pi not in matched_pr:
                cname = ALL_NAMES[int(pc[pi])] if 0 <= int(pc[pi]) < len(ALL_NAMES) else f"c{int(pc[pi])}"
                fp_cls[cname] += 1
                if out_gt_pred_mp4 is None:
                    control_fps_log.append({
                        "frame": fidx + 1,
                        "time_s": round(fidx / FPS, 3),
                        "class_name": cname,
                        "conf": round(float(ps[pi]), 4),
                        "xyxy": [round(float(v), 1) for v in pb[pi]],
                    })

        for pi in (np.argsort(-ps) if len(ps) else []):
            cname = ALL_NAMES[int(pc[pi])] if 0 <= int(pc[pi]) < len(ALL_NAMES) else f"c{int(pc[pi])}"
            recent.appendleft({"time_s": fidx / FPS, "class_name": cname, "conf": float(ps[pi])})

        rolling_infer_ms = float(np.mean(infer_ms_list[-30:]))
        rolling_infer_fps = 1000.0 / max(rolling_infer_ms, 1e-6)

        # Showcase frame (class-colored predictions)
        sc_bgr = frame_bgr.copy()
        for b, c, s in zip(pb, pc, ps):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cname = ALL_NAMES[int(c)] if 0 <= int(c) < len(ALL_NAMES) else f"c{int(c)}"
            col = CLASS_COLORS_BGR.get(cname, (0, 165, 255))
            cv2.rectangle(sc_bgr, (x1, y1), (x2, y2), col, 2)
            lbl = f"{SHORT.get(cname, cname)} {s:.2f}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            ty1 = y1 - th - 5 if y1 - th - 5 >= 0 else min(WIN_H - th - 5, y1 + 2)
            cv2.rectangle(sc_bgr, (x1, ty1), (min(WIN_W - 1, x1 + tw + 4), ty1 + th + 4), col, -1)
            cv2.putText(sc_bgr, lbl, (x1 + 2, ty1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 20, 20), 1, cv2.LINE_AA)
        out_sc = compose_ui_frame(sc_bgr, recent, rolling_infer_fps, rolling_infer_ms, len(pb), banner_title, "Class-colored preds", "Mode: Showcase v2 (simulated)")
        w_sc.write(out_sc)

        # GT vs Pred frame (green GT, red Pred)
        out_gp = None
        if w_gp is not None:
            gp_bgr = frame_bgr.copy()
            for b, c in zip(gb, gc):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                cname = CR7_CLASSES[int(c)]
                cv2.rectangle(gp_bgr, (x1, y1), (x2, y2), (45, 220, 55), 2)
                cv2.putText(gp_bgr, f"GT:{SHORT[cname]}", (x1, min(WIN_H - 4, y2 + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (45, 220, 55), 1, cv2.LINE_AA)
            for b, c, s in zip(pb, pc, ps):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                cname = ALL_NAMES[int(c)] if 0 <= int(c) < len(ALL_NAMES) else f"c{int(c)}"
                cv2.rectangle(gp_bgr, (x1, y1), (x2, y2), (35, 35, 240), 2)
                cv2.putText(gp_bgr, f"P:{SHORT.get(cname, cname)} {s:.2f}", (x1, max(11, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (75, 75, 255), 1, cv2.LINE_AA)
            out_gp = compose_ui_frame(gp_bgr, recent, rolling_infer_fps, rolling_infer_ms, len(pb), banner_title, "GREEN=GT  RED=Pred", "Mode: GT vs Pred v2 (simulated)")
            w_gp.write(out_gp)

        if shot_frames and (fidx + 1) in shot_frames:
            saved_shots.append((fidx + 1, out_gp if out_gp is not None else out_sc, out_sc))

    w_sc.release()
    if w_gp is not None:
        w_gp.release()

    e2e_s = time.perf_counter() - t_e2e_start
    avg_infer_ms = float(np.mean(infer_ms_list))
    pure_infer_fps = 1000.0 / max(avg_infer_ms, 1e-6)
    tp_all, fp_all, fn_all = sum(tp_cls.values()), sum(fp_cls.values()), sum(fn_cls.values())
    prec = tp_all / max(tp_all + fp_all, 1) if (tp_all + fp_all) else None
    rec = tp_all / max(tp_all + fn_all, 1) if (tp_all + fn_all) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else None

    per_cls = {}
    for cname in ALL_NAMES:
        tp, fp, fn = int(tp_cls[cname]), int(fp_cls[cname]), int(fn_cls[cname])
        if tp == 0 and fp == 0 and fn == 0:
            continue
        p_c = tp / (tp + fp) if (tp + fp) else 0.0
        r_c = tp / (tp + fn) if (tp + fn) else 0.0
        f_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) else 0.0
        per_cls[cname] = {"TP": tp, "FP": fp, "FN": fn, "P": round(p_c, 4), "R": round(r_c, 4), "F1": round(f_c, 4)}

    return {
        "frames": num_frames,
        "duration_s": round(num_frames / FPS, 2),
        "imgsz_inference": imgsz,
        "avg_pure_infer_ms": round(avg_infer_ms, 2),
        "pure_infer_fps": round(pure_infer_fps, 2),
        "e2e_elapsed_s": round(e2e_s, 2),
        "e2e_fps_incl_hud_mp4": round(num_frames / max(e2e_s, 1e-6), 2),
        "total_gt_frame_boxes": int(total_gt_boxes),
        "total_pred_frame_boxes": int(total_pred_boxes),
        "TP": int(tp_all),
        "FP": int(fp_all),
        "FN": int(fn_all),
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "per_class": per_cls,
        "control_false_alarms": control_fps_log if out_gt_pred_mp4 is None else None,
        "_shots": saved_shots,
    }


def main() -> None:
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("1) Collecting clean test_cr7 background patches & defect pool (10/class, margin=6)...")
    bg_pool, ref_mean, ref_std = collect_clean_bg_patches(rng)
    defect_pool = collect_defect_patches_tight(rng, target_per_class=TARGET_PER_CLASS, margin=6)

    # Compute exact strip width needed to comfortably hold all 60 spread-out defects
    est_patch_w = sum(it["patch"].shape[1] for items in defect_pool.values() for it in items)
    showcase_w = 560 + est_patch_w + TARGET_PER_CLASS * 6 * 140 + 640
    world_h = WIN_H + 2 * PAD_JITTER
    control_w = WIN_W + (CONTROL_FRAMES - 1) * SCROLL_SPEED + 2 * PAD_JITTER + 40

    print(f"2) Quilting seamless showcase background ({showcase_w}x{world_h}, no mirroring)...")
    bg_show_f, bg_show_srcs = quilt_seamless_strip(bg_pool, ref_mean, ref_std, showcase_w, world_h, rng)
    print(f"   Quilting seamless control background ({control_w}x{world_h}, no mirroring)...")
    bg_ctrl_f, bg_ctrl_srcs = quilt_seamless_strip(bg_pool, ref_mean, ref_std, control_w, world_h, rng)

    print("3) Compositing 60 spread-out defects (margin=6, feather=4px, tight exact GT)...")
    comp_show_f, placed_gt = composite_defects_small_feather(bg_show_f, defect_pool, rng, x_safe_start=560, feather_rim=4)
    # Trim showcase canvas cleanly right past the last defect + trailing viewport
    max_gt_x = max(g["world_xyxy"][2] for g in placed_gt)
    trimmed_w = int(np.ceil(max_gt_x + 480))
    comp_show_f = comp_show_f[:, :trimmed_w]
    showcase_frames = max(60, (trimmed_w - WIN_W - 2 * PAD_JITTER) // SCROLL_SPEED)
    print(f"   Trimmed showcase strip={trimmed_w}x{world_h} -> {showcase_frames} frames ({showcase_frames/FPS:.1f}s @ {FPS}fps)")

    print("4) Applying halved whole-strip optics (Gaussian sigma=0.25, motion [0.075,0.85,0.075])...")
    world_show_u8 = apply_halved_optics(comp_show_f)
    world_ctrl_u8 = apply_halved_optics(bg_ctrl_f)

    # Quick sanity check on the actual quilted world strip (10 random defect crops) comparing imgsz=640 vs imgsz=1024
    # (Remember: native 640x400 window at imgsz=640 gives 1.00x; imgsz=1024 gives exact 1.60x CR7 network scale!)
    model = YOLO(str(WEIGHTS))
    for imgsz_probe in (640, 1024):
        c_hit = Counter()
        c_tot = Counter()
        for g in placed_gt:
            cx_g = (g["world_xyxy"][0] + g["world_xyxy"][2]) / 2.0
            x0 = max(0, min(world_show_u8.shape[1] - WIN_W, int(round(cx_g - WIN_W / 2.0))))
            fr = cv2.cvtColor(world_show_u8[PAD_JITTER : PAD_JITTER + WIN_H, x0 : x0 + WIN_W], cv2.COLOR_GRAY2BGR)
            res = model.predict(source=fr, imgsz=imgsz_probe, conf=0.25, iou=0.60, half=True, device=0, verbose=False)[0]
            gb = np.asarray([[g["world_xyxy"][0] - x0, g["world_xyxy"][1] - PAD_JITTER, g["world_xyxy"][2] - x0, g["world_xyxy"][3] - PAD_JITTER]], dtype=np.float32)
            c_tot[g["class_name"]] += 1
            if res.boxes is not None and len(res.boxes):
                pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                pc = res.boxes.cls.cpu().numpy().astype(np.int64)
                ivs = box_iou_matrix(gb, pb)[0]
                if any(ivs[i] >= 0.50 and pc[i] == g["class_id"] for i in range(len(pb))):
                    c_hit[g["class_name"]] += 1
        print(f"   Probe on quilted strip (no frame noise, imgsz={imgsz_probe}): {sum(c_hit.values())}/{len(placed_gt)} TP -> { {c: f'{c_hit[c]}/{c_tot[c]}' for c in CR7_CLASSES} }")

    # Select 4 evenly spaced screenshot frames centered near defects (prefer frames showing small classes too!)
    shot_targets = set()
    for frac in (0.16, 0.39, 0.62, 0.85):
        base_f = int(round(showcase_frames * frac))
        best_f, best_score = base_f, -1e9
        for g in placed_gt:
            cx_g = (g["world_xyxy"][0] + g["world_xyxy"][2]) / 2.0
            fc = int(round((cx_g - PAD_JITTER - WIN_W / 2.0) / SCROLL_SPEED)) + 1
            if 15 <= fc <= showcase_frames - 15 and abs(fc - base_f) <= 70:
                bonus = 15.0 if g["class_name"] in ("scratch_linear", "pit", "inclusion") else 0.0
                sc = bonus - abs(fc - base_f)
                if sc > best_score:
                    best_score, best_f = sc, fc
        shot_targets.add(best_f)
    shot_targets = set(sorted(shot_targets)[:4])

    # Run at native window 640x400 with imgsz=640 (user spec: "inference window 640 wide at native resolution")
    # Note: we also probe imgsz=1024 above & record both so scale ratio is 100% transparent!
    show_mp4 = OUT_DIR / "continuous_strip_v2_showcase.mp4"
    gt_mp4 = OUT_DIR / "continuous_strip_v2_gt_vs_pred.mp4"
    ctrl_mp4 = OUT_DIR / "continuous_strip_v2_control_10s.mp4"

    print(f"5) Rendering fixed v2 showcase ({showcase_frames} frames @ 640x400 native, imgsz=640, noise=0.8)...")
    show_res = run_video(
        model=model,
        world_u8=world_show_u8,
        placed_gt=placed_gt,
        num_frames=showcase_frames,
        rng=rng,
        banner_title="SIMULATED CONTINUOUS STRIP (V2 FIXED), HELD-OUT TEST DEFECTS COMPOSITED",
        out_showcase_mp4=show_mp4,
        out_gt_pred_mp4=gt_mp4,
        imgsz=640,
        noise_sigma=0.8,
        shot_frames=shot_targets,
    )
    shots = show_res.pop("_shots")
    shot_paths, tiles_4 = [], []
    for i, (fnum, img_gp, img_sc) in enumerate(shots, start=1):
        sp = SHOTS_DIR / f"v2_shot_{i:02d}_f{fnum:04d}.jpg"
        cv2.imwrite(str(sp), img_gp, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shot_paths.append(str(sp))
        tiles_4.append(cv2.resize(img_gp, (640, 360), interpolation=cv2.INTER_AREA))
        if i == 2:
            cv2.imwrite(str(SHOTS_DIR / f"v2_showcase_ui_f{fnum:04d}.jpg"), img_sc, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if len(tiles_4) == 4:
        cv2.imwrite(str(OUT_DIR / "continuous_strip_v2_4shots.jpg"), np.vstack([np.hstack(tiles_4[:2]), np.hstack(tiles_4[2:4])]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print("6) Rendering 10 s control strip (NO defects pasted, identical noise=0.8 & halved optics)...")
    ctrl_res = run_video(
        model=model,
        world_u8=world_ctrl_u8,
        placed_gt=[],
        num_frames=CONTROL_FRAMES,
        rng=rng,
        banner_title="SIMULATED CONTINUOUS STRIP (V2 FIXED), CONTROL (NO DEFECTS COMPOSITED)",
        out_showcase_mp4=ctrl_mp4,
        out_gt_pred_mp4=None,
        imgsz=640,
        noise_sigma=0.8,
        shot_frames={150},
    )
    ctrl_shots = ctrl_res.pop("_shots")
    if ctrl_shots:
        cv2.imwrite(str(SHOTS_DIR / "v2_control_mid_f0150.jpg"), ctrl_shots[0][1], [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Load v1 summary for exact side-by-side comparison
    prev = json.loads(PREV_SUMMARY.read_text(encoding="utf-8"))
    summary = {
        "simulated_only": True,
        "version": "v2_fixed_native_640x400",
        "scale_diagnosis": {
            "orig_test_cr7_px": [400, 400],
            "orig_test_cr7_yolo_input_scale_at_img640": 1.60,
            "v1_strip_window_px": [640, 480],
            "v1_yolo_input_scale_at_img640": 1.00,
            "v1_scale_vs_test_cr7": "0.625x linear (0.391x area)",
            "v2_strip_window_px": [640, 400],
            "v2_yolo_input_scale_at_img640": 1.00,
            "note": "1 strip px = 1 dataset px; inference window 640 wide native (640x400), display upscaled 1.375x to 880x550.",
        },
        "changes_vs_v1": {
            "window": "640x480 -> 640x400 (native 1 strip px = 1 dataset px; aspect-preserved 880x550 display)",
            "blur": "Gaussian sigma 0.50->0.25, motion [0.15,0.70,0.15]->[0.075,0.85,0.075]",
            "noise": "sigma 1.6->0.8 (with np.rint rounding)",
            "feathering": "margin 14->6 px, cosine rim 14->4 px",
            "gt_boxes": "exact transformed original YOLO label coords (runtime asserted <0.05 px error)",
            "defects": "4/class (24) -> 10/class (60), spread out across interleaved rounds",
            "fps_timing": "pure model.predict() FPS/ms reported separately from HUD/MP4 E2E",
        },
        "previous_v1": prev["showcase_25s"],
        "previous_v1_control_fp": prev["control_10s_no_defects"]["total_pred_frame_boxes"],
        "v2_showcase": show_res,
        "v2_control_10s": ctrl_res,
        "placed_defects_count": len(placed_gt),
        "placed_defects_by_class": dict(Counter(g["class_name"] for g in placed_gt)),
        "placed_defects": placed_gt,
        "outputs": {
            "showcase_mp4": str(show_mp4),
            "gt_vs_pred_mp4": str(gt_mp4),
            "control_mp4": str(ctrl_mp4),
            "contact_sheet_4shots": str(OUT_DIR / "continuous_strip_v2_4shots.jpg"),
            "screenshots": shot_paths,
        },
    }
    json_path = OUT_DIR / "continuous_strip_v2_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SIDE-BY-SIDE: V1 vs V2 FIXED ===")
    p1, p2 = prev["showcase_25s"], show_res
    print(f"Overall  : V1 P={p1['precision']} R={p1['recall']} F1={p1['f1']} | V2 P={p2['precision']} R={p2['recall']} F1={p2['f1']}")
    print(f"Speed V2 : pure model = {p2['pure_infer_fps']} FPS ({p2['avg_pure_infer_ms']} ms/frame) | E2E incl HUD+MP4 = {p2['e2e_fps_incl_hud_mp4']} FPS")
    print(f"Control  : V1 FP={prev['control_10s_no_defects']['total_pred_frame_boxes']} | V2 FP={ctrl_res['total_pred_frame_boxes']}")
    for c in CR7_CLASSES:
        c1 = p1["per_class"].get(c, {"P": 0.0, "R": 0.0})
        c2 = p2["per_class"].get(c, {"P": 0.0, "R": 0.0})
        print(f"  {c:18s}: V1 P={c1['P']:.4f} R={c1['R']:.4f} | V2 P={c2['P']:.4f} R={c2['R']:.4f} (TP={c2.get('TP',0)}, FP={c2.get('FP',0)}, FN={c2.get('FN',0)})")
    print(f"Saved JSON -> {json_path}")


if __name__ == "__main__":
    main()
