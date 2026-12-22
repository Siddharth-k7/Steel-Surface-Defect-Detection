"""Build a continuous simulated steel strip showcase strictly from held-out test_cr7.

Outputs inside v2_strip/continuous_showcase/:
  - continuous_bg_check.jpg           (wide quilted background seam-check preview)
  - continuous_strip_showcase.mp4     (1280x720, 30 fps, 25 s; class-colored preds + HUD + side panel)
  - continuous_strip_gt_vs_pred.mp4   (1280x720, 30 fps, 25 s; green GT vs red Pred)
  - continuous_strip_control_10s.mp4  (1280x720, 30 fps, 10 s; NO defects pasted, false-alarm check)
  - screenshots/shot_01..04.jpg + continuous_strip_4shots.jpg
  - continuous_strip_summary.json

Strictly uses ONLY held-out test_cr7 images/boxes. Zero train/val, zero GC10/NEU, zero mirroring.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
WEIGHTS = V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
TEST_IMG_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "images" / "test_cr7"
TEST_LBL_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "labels" / "test_cr7"
OUT_DIR = V2_ROOT / "continuous_showcase"
SHOTS_DIR = OUT_DIR / "screenshots"

CR7_CLASSES = [
    "scratch_linear",
    "inclusion",
    "patch_spot",
    "pit",
    "dent_deformation",
    "hole_punch",
]
ALL_NAMES = CR7_CLASSES + ["other"]
SHORT = {
    "scratch_linear": "scratch",
    "inclusion": "incl",
    "patch_spot": "patch",
    "pit": "pit",
    "dent_deformation": "dent",
    "hole_punch": "hole",
    "other": "other",
}
CLASS_COLORS_BGR = {
    "scratch_linear": (0, 145, 255),
    "inclusion": (0, 220, 255),
    "patch_spot": (225, 85, 255),
    "pit": (70, 70, 255),
    "dent_deformation": (255, 195, 50),
    "hole_punch": (90, 235, 120),
    "other": (180, 180, 180),
}

SEED = 202612
FPS = 30
OUT_W, OUT_H = 1280, 720
HUD_H = 58
VIEW_W, VIEW_H = 880, OUT_H - HUD_H  # 880x662 (~4:3 matching 640x480 world window)
SIDE_W = OUT_W - VIEW_W              # 400 px side panel
WIN_W, WIN_H = 640, 480              # world camera window (1:1 scale for CR7 patches!)
SCROLL_SPEED = 6                     # px/frame -> 180 px/s
SHOWCASE_FRAMES = 750                # 25.0 s @ 30 fps
CONTROL_FRAMES = 300                 # 10.0 s @ 30 fps
PAD_JITTER = 8                       # extra canvas margin for camera vibration


def load_yolo_gt(lbl_path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * w)
        y1 = max(0.0, (cy - bh / 2.0) * h)
        x2 = min(float(w), (cx + bw / 2.0) * w)
        y2 = min(float(h), (cy + bh / 2.0) * h)
        out.append((cid, x1, y1, x2, y2))
    return out


def match_histogram_to_ref(patch: np.ndarray, ref_mean: float, ref_std: float) -> np.ndarray:
    """Continuous linear float flattening + bounded variance matching (zero CDF posterization!).

    Removes per-tile low-frequency lighting gradient (sigma=28) so quilted seams disappear
    completely while preserving authentic CR7 brushed steel grain, then softly aligns contrast.
    """
    src = patch.astype(np.float32)
    low_freq = cv2.GaussianBlur(src, (0, 0), sigmaX=28.0, sigmaY=28.0, borderType=cv2.BORDER_REFLECT_101)
    grain = src - low_freq
    g_std = float(grain.std())
    # Bounded gentle gain so flat patches are never amplified into harsh noise/specks
    gain = float(np.clip(ref_std / max(g_std, 1.0), 0.75, 1.25))
    out = grain * gain + ref_mean
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def min_cut_vertical_seam(err: np.ndarray) -> np.ndarray:
    """Efros-Freeman dynamic programming minimum-error vertical seam through overlap strip (H x Ov)."""
    h, ov = err.shape
    dp = err.astype(np.float64).copy()
    back = np.zeros((h, ov), dtype=np.int32)
    for y in range(1, h):
        prev = dp[y - 1]
        for x in range(ov):
            x0, x1 = max(0, x - 1), min(ov, x + 2)
            rel = int(np.argmin(prev[x0:x1]))
            best_x = x0 + rel
            dp[y, x] += prev[best_x]
            back[y, x] = best_x
    seam = np.zeros(h, dtype=np.int32)
    seam[h - 1] = int(np.argmin(dp[h - 1]))
    for y in range(h - 2, -1, -1):
        seam[y] = back[y + 1, seam[y + 1]]
    return seam


def min_cut_horizontal_seam(err: np.ndarray) -> np.ndarray:
    return min_cut_vertical_seam(err.T)


def collect_clean_bg_patches(rng: np.random.Generator, tile_h: int = 152, tile_w: int = 152) -> tuple[list[dict], float, float]:
    """Mine genuinely clean, uniform, non-lined, non-edge steel patches from test_cr7 ONLY.

    Avoids y=200 symmetry axis so no butterfly mirror pattern can enter the background.
    """
    candidates = []
    img_paths = sorted(p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(img_paths) == 812, f"Expected 812 test_cr7 images, got {len(img_paths)}"

    for ip in img_paths:
        im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape
        gts = load_yolo_gt(TEST_LBL_DIR / f"{ip.stem}.txt", w, h)
        # Strictly inside top half [8..194] or bottom half [206..392] to avoid y=200 mirror axis
        y_starts = [8, 30, h - 8 - tile_h, h - 30 - tile_h]
        y_starts = sorted({y for y in y_starts if (8 <= y and y + tile_h <= 196) or (204 <= y and y + tile_h <= h - 8)})
        x_starts = list(range(12, w - 12 - tile_w + 1, 48))
        for yb0 in y_starts:
            yb1 = yb0 + tile_h
            for xb0 in x_starts:
                xb1 = xb0 + tile_w
                # Must be >= 20 px away from EVERY GT box in the image
                clear = True
                for _, gx1, gy1, gx2, gy2 in gts:
                    if not (xb1 + 20 <= gx1 or xb0 - 20 >= gx2 or yb1 + 20 <= gy1 or yb0 - 20 >= gy2):
                        clear = False
                        break
                if not clear:
                    continue
                crop = im[yb0:yb1, xb0:xb1]
                mean_l = float(crop.mean())
                std_l = float(crop.std())
                # Require real brushed steel grain (avoid dead flat bands AND noisy/blotchy patches)
                if not (98.0 <= mean_l <= 145.0 and 3.5 <= std_l <= 9.5):
                    continue
                if float(crop.min()) < 65 or float(crop.max()) > 190:
                    continue
                # Check high-pass grain uniformity (reject speckles, pits, blotches, or compression artifacts)
                low_f = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), sigmaX=24.0, sigmaY=24.0)
                grain = crop.astype(np.float32) - low_f
                g_std = float(grain.std())
                if not (2.8 <= g_std <= 7.5):
                    continue
                max_abs_dev = float(np.abs(grain).max())
                p99_abs_dev = float(np.percentile(np.abs(grain), 99.5))
                if max_abs_dev > 16.5 or p99_abs_dev > 10.5:
                    continue
                # Reject any crop containing vertical/horizontal scratches or roll lines (incl. short edge lines)
                gx = np.abs(cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3))
                gy = np.abs(cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3))
                col_peak = float(gx.mean(axis=0).max())
                row_peak = float(gy.mean(axis=1).max())
                if col_peak > 12.5 or row_peak > 12.5 or float(np.percentile(gx, 99.5)) > 32.0:
                    continue
                candidates.append({
                    "patch": crop.copy(),
                    "g_std": g_std,
                    "source": f"{ip.name}[y={yb0}:{yb1},x={xb0}:{xb1}]",
                    "score": max_abs_dev + 1.5 * p99_abs_dev + 0.4 * col_peak + 0.4 * row_peak,
                })

    candidates.sort(key=lambda d: d["score"])
    if len(candidates) < 20:
        raise RuntimeError(f"Too few ultra-clean bg patches found ({len(candidates)})")
    selected = []
    per_img_cnt: Counter = Counter()
    for c in candidates:
        fname = c["source"].split("[")[0]
        if per_img_cnt[fname] >= 2:
            continue
        selected.append(c)
        per_img_cnt[fname] += 1
        if len(selected) >= 80:
            break

    ref_mean = 122.0
    ref_std = float(np.median([c["g_std"] for c in selected]))
    print(f"Clean bg pool: {len(candidates)} passed strict grain filters -> kept {len(selected)} patches "
          f"(from {len(per_img_cnt)} test_cr7 imgs; target mean={ref_mean:.1f}, median grain std={ref_std:.2f})")
    return selected, ref_mean, ref_std


def quilt_seamless_strip(
    bg_pool: list[dict],
    ref_mean: float,
    ref_std: float,
    canvas_w: int,
    canvas_h: int,
    rng: np.random.Generator,
    overlap: int = 48,
    feather: int = 21,
) -> tuple[np.ndarray, list[str]]:
    """Build a seamless continuous steel texture via Efros-Freeman min-cut quilting (NO mirroring)."""
    th, tw = bg_pool[0]["patch"].shape
    step_y = th - overlap
    step_x = tw - overlap
    n_rows = (canvas_h + step_y - 1) // step_y + 1
    n_cols = (canvas_w + step_x - 1) // step_x + 1
    out_h = (n_rows - 1) * step_y + th
    out_w = (n_cols - 1) * step_x + tw
    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    used_sources = set()

    # Pre-match all pool patches via continuous high-pass flattening (no CDF posterization!)
    norm_pool = [
        {
            "patch": match_histogram_to_ref(c["patch"], ref_mean, ref_std),
            "source": c["source"],
        }
        for c in bg_pool
    ]

    recent_idxs: deque[int] = deque(maxlen=8)

    for r in range(n_rows):
        y0 = r * step_y
        for c in range(n_cols):
            x0 = c * step_x
            # Sample candidate subset & pick lowest overlap L2 error (avoid repeating recent patches!)
            sample_idxs = rng.choice(len(norm_pool), size=min(18, len(norm_pool)), replace=False)
            best_i, best_err = int(sample_idxs[0]), 1e18
            for si in sample_idxs:
                si = int(si)
                if si in recent_idxs:
                    continue
                p = norm_pool[si]["patch"]
                err = 0.0
                if c > 0:
                    diff = canvas[y0 : y0 + th, x0 : x0 + overlap] - p[:, :overlap]
                    err += float((diff * diff).mean())
                if r > 0:
                    diff = canvas[y0 : y0 + overlap, x0 : x0 + tw] - p[:overlap, :]
                    err += float((diff * diff).mean())
                if err < best_err:
                    best_err = err
                    best_i = si
            recent_idxs.append(best_i)
            p = norm_pool[best_i]["patch"].copy()
            used_sources.add(norm_pool[best_i]["source"].split("[")[0])

            if r == 0 and c == 0:
                canvas[y0 : y0 + th, x0 : x0 + tw] = p
                continue

            # Start with alpha=1 for new patch, zero out behind min-cut seams
            mask = np.ones((th, tw), dtype=np.float32)
            if c > 0:
                existing_ov = canvas[y0 : y0 + th, x0 : x0 + overlap]
                e_sq = (existing_ov - p[:, :overlap]) ** 2
                seam_x = min_cut_vertical_seam(e_sq)
                for yy in range(th):
                    mask[yy, : seam_x[yy]] = 0.0
            if r > 0:
                existing_ov = canvas[y0 : y0 + overlap, x0 : x0 + tw]
                e_sq = (existing_ov - p[:overlap, :]) ** 2
                seam_y = min_cut_horizontal_seam(e_sq)
                for xx in range(tw):
                    mask[: seam_y[xx], xx] = 0.0

            # Soft feather strictly around min-cut seam so transition is invisible
            if feather > 1:
                k = feather if feather % 2 == 1 else feather + 1
                mask = cv2.GaussianBlur(mask, (k, k), 0)
            roi = canvas[y0 : y0 + th, x0 : x0 + tw]
            canvas[y0 : y0 + th, x0 : x0 + tw] = mask * p + (1.0 - mask) * roi

    # Crop exact requested dimensions and remove tiny residual macro seam drift via soft high-pass blend
    strip = canvas[:canvas_h, :canvas_w].copy()

    # Add slow realistic illumination drift (smooth low-freq lighting variation across coil!)
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    drift = (
        6.5 * np.sin(2.0 * np.pi * xx / 1550.0 + 0.4)
        + 3.5 * np.cos(2.0 * np.pi * xx / 680.0 - 0.8)
        + 5.0 * np.sin(2.0 * np.pi * yy / (canvas_h * 1.15) - 0.3)
        - 3.2 * ((yy - canvas_h / 2.0) / (canvas_h / 2.0)) ** 2
    )
    strip = np.clip(strip + drift, 0.0, 255.0).astype(np.float32)
    return strip, sorted(used_sources)


def collect_defect_patches(rng: np.random.Generator, target_per_class: int = 5) -> dict[int, list[dict]]:
    """Extract clean, isolated, labeled single-defect patches from test_cr7 ONLY."""
    by_cls: dict[int, list[dict]] = {i: [] for i in range(len(CR7_CLASSES))}
    img_paths = sorted(p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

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
            # Keep boxes reasonable for a 480px tall strip & cleanly away from black strip borders
            if bw < 6 or bh < 6 or bw > 220 or bh > 280:
                continue
            margin = 14 if cid != 4 else 16
            # Skip boxes touching image edges so we never paste cut-off edges or black margins
            if x1 < margin + 4 or y1 < margin + 4 or x2 > w - margin - 4 or y2 > h - margin - 4:
                continue
            px1, py1 = int(round(x1)) - margin, int(round(y1)) - margin
            px2, py2 = int(round(x2)) + margin, int(round(y2)) + margin
            # Ensure NO other GT box overlaps this padded crop!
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
            # Reject patches overlapping bright white edges or black background margins (except hole_punch interior!)
            border_pixels = np.concatenate([patch[:5, :].ravel(), patch[-5:, :].ravel(), patch[:, :5].ravel(), patch[:, -5:].ravel()])
            b_mean, b_std = float(border_pixels.mean()), float(border_pixels.std())
            if not (85.0 <= b_mean <= 165.0 and b_std <= 18.0):
                continue
            by_cls[cid].append({
                "cid": cid,
                "class_name": CR7_CLASSES[cid],
                "patch": patch.copy(),
                "rel_box": [float(x1 - px1), float(y1 - py1), float(x2 - px1), float(y2 - py1)],
                "box_w": round(bw, 1),
                "box_h": round(bh, 1),
                "border_mean": b_mean,
                "source_image": ip.name,
                "source_box_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })

    chosen = {}
    for cid, items in by_cls.items():
        if not items:
            raise RuntimeError(f"No isolated patch found for class {CR7_CLASSES[cid]} in test_cr7")
        rng.shuffle(items)
        # Prefer unique source images
        picks = []
        seen_src = set()
        for it in items:
            if it["source_image"] in seen_src:
                continue
            picks.append(it)
            seen_src.add(it["source_image"])
            if len(picks) >= target_per_class:
                break
        chosen[cid] = picks
        print(f"Defect pool {CR7_CLASSES[cid]:18s}: {len(items):3d} isolated candidates -> picked {len(picks)}")
    return chosen


def composite_defects_onto_strip(
    strip: np.ndarray,
    defect_pool: dict[int, list[dict]],
    rng: np.random.Generator,
    x_safe_start: int = 720,
    x_safe_end: int = 4900,
) -> tuple[np.ndarray, list[dict]]:
    """Feather-blend defect patches onto seamless strip at irregular realistic positions."""
    canvas = strip.copy()
    ch, cw = canvas.shape[:2]

    # Flatten ~30 defects across all 6 classes and shuffle order
    schedule = []
    for cid in range(len(CR7_CLASSES)):
        for it in defect_pool[cid]:
            schedule.append(it)
    rng.shuffle(schedule)

    placed_gt = []
    cur_x = x_safe_start
    for it in schedule:
        patch = it["patch"].astype(np.float32)
        ph, pw = patch.shape
        # Realistic irregular spacing (sometimes tight pair, sometimes wider clean stretch)
        if rng.random() < 0.30 and len(placed_gt) > 0:
            gap = int(rng.integers(18, 52))
        else:
            gap = int(rng.integers(58, 128))
        px = cur_x + gap
        if px + pw >= x_safe_end:
            break
        y_lo = 22
        y_hi = max(y_lo + 1, ch - ph - 22)
        py = int(rng.integers(y_lo, y_hi))

        # Match patch border mean luminance to local strip background mean (zero rectangular halo!)
        roi = canvas[py : py + ph, px : px + pw]
        border_mask = np.zeros((ph, pw), dtype=bool)
        border_mask[:6, :] = True
        border_mask[-6:, :] = True
        border_mask[:, :6] = True
        border_mask[:, -6:] = True
        local_bg = float(roi[border_mask].mean())
        patch_bg = float(patch[border_mask].mean())
        shifted = np.clip(patch + (local_bg - patch_bg), 0.0, 255.0)

        # Smooth cosine-feathered alpha mask: 1.0 inside GT box, ramping smoothly to 0 at patch edges
        gx1, gy1, gx2, gy2 = it["rel_box"]
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        # Signed distance to outer crop edge normalized by margin width
        d_left = xx / max(gx1, 1.0)
        d_right = (pw - 1 - xx) / max(pw - 1 - gx2, 1.0)
        d_top = yy / max(gy1, 1.0)
        d_bot = (ph - 1 - yy) / max(ph - 1 - gy2, 1.0)
        ramp = np.clip(np.minimum(np.minimum(d_left, d_right), np.minimum(d_top, d_bot)), 0.0, 1.0)
        # Raised cosine (smoothstep) feathering
        alpha = 0.5 - 0.5 * np.cos(np.pi * ramp)
        canvas[py : py + ph, px : px + pw] = alpha * shifted + (1.0 - alpha) * roi

        wx1, wy1, wx2, wy2 = px + gx1, py + gy1, px + gx2, py + gy2
        placed_gt.append({
            "gt_id": len(placed_gt) + 1,
            "class_id": it["cid"],
            "class_name": it["class_name"],
            "world_xyxy": [round(wx1, 1), round(wy1, 1), round(wx2, 1), round(wy2, 1)],
            "source_image": it["source_image"],
            "source_box_xyxy": it["source_box_xyxy"],
        })
        cur_x = px + int(round(gx2)) if rng.random() < 0.35 else px + pw

    # Re-ensure we check class coverage
    cls_counts = Counter(g["class_name"] for g in placed_gt)
    print(f"Placed {len(placed_gt)} defects (x up to {cur_x}/{x_safe_end}): {dict(cls_counts)}")
    return canvas, placed_gt


def apply_whole_strip_optics(strip_gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle camera optics to the WHOLE finished strip (not per tile)."""
    h, w = strip_gray.shape
    # Gentle horizontal illumination gradient + slight vertical vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 4.5 * ((xx / max(w - 1, 1)) - 0.5) - 4.0 * ((yy - h / 2.0) / (h / 2.0)) ** 2
    out = np.clip(strip_gray + grad, 0.0, 255.0)
    # Mild Gaussian blur + subtle directional motion blur (line-scan exposure, preserves hairlines!)
    gauss = cv2.GaussianBlur(out, (3, 3), 0.50)
    k_motion = np.array([[0.15, 0.70, 0.15]], dtype=np.float32)
    out = cv2.filter2D(gauss, -1, k_motion)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-6)


def compose_ui_frame(
    view_bgr: np.ndarray,
    recent_events: deque,
    fps_live: float,
    infer_ms: float,
    dets_in_frame: int,
    banner_title: str,
    legend_text: str,
    mode_tag: str,
) -> np.ndarray:
    """Compose 1280x720 frame: top HUD + 880x662 steel feed + 400x662 recent-detections side panel."""
    canvas = np.full((OUT_H, OUT_W, 3), (22, 24, 28), dtype=np.uint8)
    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (OUT_W, HUD_H), (16, 18, 22), -1)
    cv2.line(canvas, (0, HUD_H - 1), (OUT_W, HUD_H - 1), (70, 78, 92), 1)
    cv2.putText(canvas, banner_title, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (105, 225, 255), 2, cv2.LINE_AA)
    hud_stats = f"FPS: {fps_live:5.1f}  |  Frame: {infer_ms:5.1f} ms  |  Detections in frame: {dets_in_frame}  |  {legend_text}"
    cv2.putText(canvas, hud_stats, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 235, 242), 1, cv2.LINE_AA)

    # Steel feed viewport (880x662)
    rs = cv2.resize(view_bgr, (VIEW_W, VIEW_H), interpolation=cv2.INTER_LINEAR)
    canvas[HUD_H:OUT_H, 0:VIEW_W] = rs

    # Right Side Panel: Recent Detections (NO track IDs, NO total counts!)
    px = VIEW_W
    cv2.line(canvas, (px, HUD_H), (px, OUT_H), (70, 78, 92), 1)
    cv2.putText(canvas, "RECENT DETECTIONS", (px + 18, HUD_H + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Model: exp_b_yolo26s_640 | conf>=0.25", (px + 18, HUD_H + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (165, 178, 195), 1, cv2.LINE_AA)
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

    # Footer class legend (no counts!)
    cv2.line(canvas, (px + 14, OUT_H - 84), (OUT_W - 14, OUT_H - 84), (62, 68, 80), 1)
    cv2.putText(canvas, "CLASSES", (px + 18, OUT_H - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 178, 195), 1, cv2.LINE_AA)
    for i, cname in enumerate(CR7_CLASSES):
        col = CLASS_COLORS_BGR[cname]
        lx = px + 18 + (i % 2) * 185
        ly = OUT_H - 42 + (i // 2) * 18
        cv2.rectangle(canvas, (lx, ly - 9), (lx + 10, ly), col, -1)
        cv2.putText(canvas, cname, (lx + 16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 232), 1, cv2.LINE_AA)
    return canvas


def run_strip_video(
    model: YOLO,
    world_u8: np.ndarray,
    placed_gt: list[dict],
    num_frames: int,
    rng: np.random.Generator,
    banner_title: str,
    out_showcase_mp4: Path,
    out_gt_pred_mp4: Path | None = None,
    shot_frames: set[int] | None = None,
) -> dict:
    w_showcase = cv2.VideoWriter(str(out_showcase_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))
    w_gt = cv2.VideoWriter(str(out_gt_pred_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H)) if out_gt_pred_mp4 else None

    recent = deque(maxlen=16)
    tp_cls, fp_cls, fn_cls = Counter(), Counter(), Counter()
    total_gt_boxes = 0
    total_pred_boxes = 0
    control_fps_log = []
    infer_ms_list = []
    saved_shots = []

    # Warmup once
    dummy = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=640, conf=0.25, iou=0.60, half=True, device=0, verbose=False)

    t_start = time.perf_counter()
    for fidx in range(num_frames):
        # Smooth sinusoidal + micro-vibration camera jitter (whole frame!)
        dx_f = 0.7 * np.sin(2.0 * np.pi * fidx / 23.0) + float(rng.normal(0.0, 0.35))
        dy_f = 1.4 * np.sin(2.0 * np.pi * fidx / 17.0 + 0.6) + float(rng.normal(0.0, 0.5))
        x_off = int(round(PAD_JITTER + fidx * SCROLL_SPEED + dx_f))
        y_off = int(round(PAD_JITTER + dy_f))
        x_off = max(0, min(world_u8.shape[1] - WIN_W, x_off))
        y_off = max(0, min(world_u8.shape[0] - WIN_H, y_off))

        frame_gray = world_u8[y_off : y_off + WIN_H, x_off : x_off + WIN_W].astype(np.float32)
        # Subtle live sensor noise per frame
        noise = rng.normal(0.0, 1.6, size=frame_gray.shape).astype(np.float32)
        frame_gray = np.clip(frame_gray + noise, 0.0, 255.0).astype(np.uint8)
        frame_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

        # Inference (FP16, conf=0.25)
        tf0 = time.perf_counter()
        res = model.predict(source=frame_bgr, imgsz=640, conf=0.25, iou=0.60, half=True, device=0, verbose=False, save=False)[0]
        infer_ms = (time.perf_counter() - tf0) * 1000.0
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

        # Clip GT boxes to current viewport (keep >= 40% visible)
        gt_b_list, gt_c_list = [], []
        for g in placed_gt:
            wx1, wy1, wx2, wy2 = g["world_xyxy"]
            area_full = max((wx2 - wx1) * (wy2 - wy1), 1e-6)
            lx1 = max(0.0, wx1 - x_off)
            ly1 = max(0.0, wy1 - y_off)
            lx2 = min(float(WIN_W), wx2 - x_off)
            ly2 = min(float(WIN_H), wy2 - y_off)
            if lx2 > lx1 and ly2 > ly1:
                vis_frac = ((lx2 - lx1) * (ly2 - ly1)) / area_full
                if vis_frac >= 0.40:
                    gt_b_list.append([lx1, ly1, lx2, ly2])
                    gt_c_list.append(int(g["class_id"]))
        gb = np.asarray(gt_b_list, dtype=np.float32) if gt_b_list else np.zeros((0, 4), dtype=np.float32)
        gc = np.asarray(gt_c_list, dtype=np.int64) if gt_c_list else np.zeros((0,), dtype=np.int64)
        total_gt_boxes += len(gb)

        # Match predictions vs GT (same-class greedy IoU>=0.50)
        if len(gb) or len(pb):
            matched_gt, matched_pr = set(), set()
            if len(gb) and len(pb):
                iou = box_iou_matrix(gb, pb)
                same = gc[:, None] == pc[None, :]
                gi_a, pi_a = np.nonzero((iou >= 0.50) & same)
                if len(gi_a):
                    order = np.argsort(-iou[gi_a, pi_a])
                    for k in order:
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

        # Push recent detections (top entries from current frame; no track IDs, no totals!)
        order_conf = np.argsort(-ps) if len(ps) else []
        for pi in order_conf:
            cname = ALL_NAMES[int(pc[pi])] if 0 <= int(pc[pi]) < len(ALL_NAMES) else f"c{int(pc[pi])}"
            recent.appendleft({"time_s": fidx / FPS, "class_name": cname, "conf": float(ps[pi])})

        fps_live = (fidx + 1) / max(time.perf_counter() - t_start, 1e-6)

        # Render Showcase frame (class-colored predictions)
        sc_bgr = frame_bgr.copy()
        for b, c, s in zip(pb, pc, ps):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cname = ALL_NAMES[int(c)] if 0 <= int(c) < len(ALL_NAMES) else f"c{int(c)}"
            col = CLASS_COLORS_BGR.get(cname, (0, 165, 255))
            cv2.rectangle(sc_bgr, (x1, y1), (x2, y2), col, 2)
            lbl = f"{SHORT.get(cname, cname)} {s:.2f}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty1 = y1 - th - 5 if y1 - th - 5 >= 0 else min(WIN_H - th - 5, y1 + 2)
            cv2.rectangle(sc_bgr, (x1, ty1), (min(WIN_W - 1, x1 + tw + 5), ty1 + th + 4), col, -1)
            cv2.putText(sc_bgr, lbl, (x1 + 2, ty1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        out_sc = compose_ui_frame(sc_bgr, recent, fps_live, infer_ms, len(pb), banner_title, "Class-colored preds", "Mode: Showcase (simulated)")
        w_showcase.write(out_sc)

        # Render GT vs Pred frame (green GT, red Pred)
        out_gp = None
        if w_gt is not None:
            gp_bgr = frame_bgr.copy()
            for b, c in zip(gb, gc):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                cname = CR7_CLASSES[int(c)]
                cv2.rectangle(gp_bgr, (x1, y1), (x2, y2), (45, 220, 55), 2)
                cv2.putText(gp_bgr, f"GT:{SHORT[cname]}", (x1, min(WIN_H - 5, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (45, 220, 55), 1, cv2.LINE_AA)
            for b, c, s in zip(pb, pc, ps):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                cname = ALL_NAMES[int(c)] if 0 <= int(c) < len(ALL_NAMES) else f"c{int(c)}"
                cv2.rectangle(gp_bgr, (x1, y1), (x2, y2), (35, 35, 240), 2)
                cv2.putText(gp_bgr, f"P:{SHORT.get(cname, cname)} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (65, 65, 255), 1, cv2.LINE_AA)
            out_gp = compose_ui_frame(gp_bgr, recent, fps_live, infer_ms, len(pb), banner_title, "GREEN=GT  RED=Pred", "Mode: GT vs Pred (simulated)")
            w_gt.write(out_gp)

        if shot_frames and (fidx + 1) in shot_frames:
            saved_shots.append((fidx + 1, out_gp if out_gp is not None else out_sc, out_sc))

    w_showcase.release()
    if w_gt is not None:
        w_gt.release()

    total_s = time.perf_counter() - t_start
    tp_all = sum(tp_cls.values())
    fp_all = sum(fp_cls.values())
    fn_all = sum(fn_cls.values())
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
        "elapsed_s": round(total_s, 2),
        "avg_e2e_fps": round(num_frames / max(total_s, 1e-6), 2),
        "avg_infer_ms": round(float(np.mean(infer_ms_list)), 2),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--bg-only", action="store_true", help="Only generate continuous_bg_check.jpg for visual seam inspection.")
    args = parser.parse_args()
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("1) Collecting ultra-clean non-edge background patches from test_cr7 ONLY...")
    bg_pool, ref_mean, ref_std = collect_clean_bg_patches(rng)

    world_h = WIN_H + 2 * PAD_JITTER
    showcase_w = WIN_W + (SHOWCASE_FRAMES - 1) * SCROLL_SPEED + 2 * PAD_JITTER + 40
    control_w = WIN_W + (CONTROL_FRAMES - 1) * SCROLL_SPEED + 2 * PAD_JITTER + 40

    print(f"2) Quilting seamless showcase background ({showcase_w}x{world_h}, no mirroring)...")
    bg_show_f, bg_show_srcs = quilt_seamless_strip(bg_pool, ref_mean, ref_std, showcase_w, world_h, rng)
    if not args.bg_only:
        print(f"   Quilting seamless control background ({control_w}x{world_h}, no mirroring)...")
        bg_ctrl_f, bg_ctrl_srcs = quilt_seamless_strip(bg_pool, ref_mean, ref_std, control_w, world_h, rng)

    # Save wide background check preview (2 stacked horizontal strips before defects)
    preview_a = np.clip(bg_show_f[:, :2200], 0, 255).astype(np.uint8)
    preview_b = np.clip(bg_show_f[:, 2200:4400], 0, 255).astype(np.uint8)
    prev_hdr = np.full((34, 2200), 25, dtype=np.uint8)
    sep = np.full((12, 2200), 220, dtype=np.uint8)
    bg_check = np.vstack([prev_hdr, preview_a, sep, preview_b])
    bg_check_bgr = cv2.cvtColor(bg_check, cv2.COLOR_GRAY2BGR)
    cv2.putText(
        bg_check_bgr,
        "SEAMLESS BACKGROUND CHECK (quilted test_cr7 clean grain patches + high-pass flat + slow drift; NO mirroring, NO defects)",
        (14, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(OUT_DIR / "continuous_bg_check.jpg"), bg_check_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if args.bg_only:
        print(f"BG-only check saved: {OUT_DIR / 'continuous_bg_check.jpg'}")
        return

    print("3) Extracting isolated test_cr7 defect patches & feather-compositing onto strip...")
    defect_pool = collect_defect_patches(rng, target_per_class=4)
    comp_show_f, placed_gt = composite_defects_onto_strip(
        bg_show_f, defect_pool, rng, x_safe_start=520, x_safe_end=showcase_w - 520
    )

    print("4) Applying whole-strip camera optics (gradient, mild blur, micro motion blur)...")
    world_show_u8 = apply_whole_strip_optics(comp_show_f, rng)
    world_ctrl_u8 = apply_whole_strip_optics(bg_ctrl_f, rng)

    print("5) Running exp_b_yolo26s_640 (FP16, conf=0.25) on 25 s showcase (dual MP4)...")
    model = YOLO(str(WEIGHTS))
    # Pick 4 evenly spaced screenshot frames where defects are clearly visible (fall back to even spacing)
    shot_targets = set()
    for frac in (0.18, 0.40, 0.62, 0.84):
        base_f = int(round(SHOWCASE_FRAMES * frac))
        # Find nearest frame containing at least 1 GT box centered inside window
        best_f = base_f
        best_dist = 9999
        for g in placed_gt:
            cx_g = (g["world_xyxy"][0] + g["world_xyxy"][2]) / 2.0
            f_center = int(round((cx_g - PAD_JITTER - WIN_W / 2.0) / SCROLL_SPEED)) + 1
            if 15 <= f_center <= SHOWCASE_FRAMES - 15 and abs(f_center - base_f) < best_dist:
                best_dist = abs(f_center - base_f)
                best_f = f_center
        shot_targets.add(best_f)
    # Guarantee exactly 4 distinct targets
    for extra in (140, 300, 460, 620):
        if len(shot_targets) >= 4:
            break
        shot_targets.add(extra)
    shot_targets = set(sorted(shot_targets)[:4])

    show_mp4 = OUT_DIR / "continuous_strip_showcase.mp4"
    gt_mp4 = OUT_DIR / "continuous_strip_gt_vs_pred.mp4"
    ctrl_mp4 = OUT_DIR / "continuous_strip_control_10s.mp4"

    show_res = run_strip_video(
        model=model,
        world_u8=world_show_u8,
        placed_gt=placed_gt,
        num_frames=SHOWCASE_FRAMES,
        rng=rng,
        banner_title="SIMULATED CONTINUOUS STRIP, HELD-OUT TEST DEFECTS COMPOSITED",
        out_showcase_mp4=show_mp4,
        out_gt_pred_mp4=gt_mp4,
        shot_frames=shot_targets,
    )
    shots = show_res.pop("_shots")
    shot_paths = []
    tiles_4 = []
    for i, (fnum, img_gp, img_sc) in enumerate(shots, start=1):
        sp = SHOTS_DIR / f"shot_{i:02d}_f{fnum:04d}.jpg"
        cv2.imwrite(str(sp), img_gp, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shot_paths.append(str(sp))
        tiles_4.append(cv2.resize(img_gp, (640, 360), interpolation=cv2.INTER_AREA))
        if i == 2:
            cv2.imwrite(str(SHOTS_DIR / f"showcase_ui_f{fnum:04d}.jpg"), img_sc, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if len(tiles_4) == 4:
        grid = np.vstack([np.hstack(tiles_4[:2]), np.hstack(tiles_4[2:4])])
        cv2.imwrite(str(OUT_DIR / "continuous_strip_4shots.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print("6) Running exp_b_yolo26s_640 (FP16, conf=0.25) on 10 s control strip (NO defects)...")
    ctrl_res = run_strip_video(
        model=model,
        world_u8=world_ctrl_u8,
        placed_gt=[],
        num_frames=CONTROL_FRAMES,
        rng=rng,
        banner_title="SIMULATED CONTINUOUS STRIP, CONTROL (NO DEFECTS COMPOSITED)",
        out_showcase_mp4=ctrl_mp4,
        out_gt_pred_mp4=None,
        shot_frames={150},
    )
    ctrl_shots = ctrl_res.pop("_shots")
    if ctrl_shots:
        cv2.imwrite(str(SHOTS_DIR / "control_mid_f0150.jpg"), ctrl_shots[0][1], [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    summary = {
        "simulated_only": True,
        "disclaimer": (
            "Simulated continuous strip built strictly from held-out test_cr7 clean background crops "
            "and feathered defect patches. Does NOT represent real factory coil video or prove live-line generalization."
        ),
        "weights": str(WEIGHTS),
        "settings": {
            "seed": SEED,
            "fp16": True,
            "conf": 0.25,
            "nms_iou": 0.60,
            "match_iou": 0.50,
            "min_visible_frac": 0.40,
            "imgsz": 640,
            "output_res": [OUT_W, OUT_H],
            "fps": FPS,
            "world_window": [WIN_W, WIN_H],
            "scroll_speed_px_per_frame": SCROLL_SPEED,
        },
        "source_provenance": {
            "split": "test_cr7 ONLY (zero train/val, zero GC10/NEU, zero mirroring)",
            "bg_unique_source_images_showcase": len(bg_show_srcs),
            "bg_unique_source_images_control": len(bg_ctrl_srcs),
            "placed_defects_count": len(placed_gt),
            "placed_defects_by_class": dict(Counter(g["class_name"] for g in placed_gt)),
            "placed_defects": placed_gt,
        },
        "showcase_25s": show_res,
        "control_10s_no_defects": ctrl_res,
        "outputs": {
            "bg_check": str(OUT_DIR / "continuous_bg_check.jpg"),
            "showcase_mp4": str(show_mp4),
            "gt_vs_pred_mp4": str(gt_mp4),
            "control_mp4": str(ctrl_mp4),
            "screenshots": shot_paths,
            "contact_sheet_4shots": str(OUT_DIR / "continuous_strip_4shots.jpg"),
        },
    }
    json_path = OUT_DIR / "continuous_strip_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CONTINUOUS STRIP SUMMARY ===")
    print(f"Showcase 25s : {show_res['frames']} frames | {show_res['avg_e2e_fps']} E2E FPS | {show_res['avg_infer_ms']} ms/frame")
    print(f"  GT={show_res['total_gt_frame_boxes']} | Pred={show_res['total_pred_frame_boxes']} | TP={show_res['TP']} FP={show_res['FP']} FN={show_res['FN']}")
    print(f"  Precision={show_res['precision']} | Recall={show_res['recall']} | F1={show_res['f1']}")
    print("  Per-class:", json.dumps(show_res["per_class"]))
    print(f"Control 10s  : {ctrl_res['frames']} frames | {ctrl_res['avg_e2e_fps']} E2E FPS | FALSE ALARMS = {ctrl_res['total_pred_frame_boxes']} boxes")
    print(f"Saved JSON   : {json_path}")


if __name__ == "__main__":
    main()
