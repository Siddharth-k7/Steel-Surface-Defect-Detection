"""Phase 3: Build 10 scrolling line-scan videos from strictly held-out test_cr7 images.

Features:
- Stitches test_cr7 images (400x400) horizontally or vertically into continuous strips.
- Translates every GT box with the scrolling window, clips to window bounds, and drops boxes < 40% visible.
- Applies reproducible per-video variations (scroll speed, window size, brightness/contrast, motion blur).
- Builds 2 clean-background false-positive check videos (v09, v10):
    * Uses `--clean-dir <path>` (e.g., Severstal defect-free images) automatically when provided.
    * Otherwise crops defect-free steel strips (>= 18 px away from every GT box, mean luma >= 45)
      from held-out test_cr7 images only.
- Saves MP4s, per-frame GT JSONs, and videos_manifest.json under `v2_strip/videos/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
TEST_IMG_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "images" / "test_cr7"
TEST_LBL_DIR = V2_ROOT / "datasets" / "exp_b_with_cr7_train" / "labels" / "test_cr7"
OUT_ROOT = V2_ROOT / "videos"
MERGED_CLASSES = [
    "scratch_linear",
    "inclusion",
    "patch_spot",
    "pit",
    "dent_deformation",
    "hole_punch",
    "other",
]
MIN_VISIBLE_FRAC = 0.40
FPS_OUT = 20.0

VIDEO_SPECS = [
    {"id": "v01_horiz_base", "dir": "H", "n_imgs": 7, "win_w": 400, "win_h": 400, "speed": 12, "alpha": 1.00, "beta": 0, "blur": 0, "clean": False},
    {"id": "v02_vert_base", "dir": "V", "n_imgs": 7, "win_w": 400, "win_h": 400, "speed": 12, "alpha": 1.00, "beta": 0, "blur": 0, "clean": False},
    {"id": "v03_horiz_wide_fast", "dir": "H", "n_imgs": 8, "win_w": 640, "win_h": 400, "speed": 20, "alpha": 1.00, "beta": 0, "blur": 0, "clean": False},
    {"id": "v04_horiz_slow_bright", "dir": "H", "n_imgs": 7, "win_w": 480, "win_h": 400, "speed": 8, "alpha": 1.12, "beta": 18, "blur": 0, "clean": False},
    {"id": "v05_vert_dark_contrast", "dir": "V", "n_imgs": 7, "win_w": 400, "win_h": 480, "speed": 14, "alpha": 0.85, "beta": -18, "blur": 0, "clean": False},
    {"id": "v06_horiz_blur3", "dir": "H", "n_imgs": 7, "win_w": 400, "win_h": 400, "speed": 16, "alpha": 1.00, "beta": 0, "blur": 3, "clean": False},
    {"id": "v07_vert_blur5_bright", "dir": "V", "n_imgs": 7, "win_w": 400, "win_h": 520, "speed": 16, "alpha": 1.10, "beta": 10, "blur": 5, "clean": False},
    {"id": "v08_horiz_hard_combo", "dir": "H", "n_imgs": 8, "win_w": 560, "win_h": 400, "speed": 18, "alpha": 0.88, "beta": -12, "blur": 3, "clean": False},
    {"id": "v09_clean_fp_horiz", "dir": "H", "n_imgs": 10, "win_w": 400, "win_h": 400, "speed": 12, "alpha": 1.00, "beta": 0, "blur": 0, "clean": True},
    {"id": "v10_clean_fp_vert", "dir": "V", "n_imgs": 10, "win_w": 400, "win_h": 400, "speed": 12, "alpha": 1.08, "beta": 8, "blur": 3, "clean": True},
]


def load_test_records() -> list[dict]:
    records = []
    for p in sorted(TEST_IMG_DIR.glob("*.jpg")):
        lp = TEST_LBL_DIR / p.with_suffix(".txt").name
        boxes = []
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
                x1 = (xc - bw / 2.0) * 400.0
                y1 = (yc - bh / 2.0) * 400.0
                x2 = (xc + bw / 2.0) * 400.0
                y2 = (yc + bh / 2.0) * 400.0
                boxes.append({"class_id": cid, "class_name": MERGED_CLASSES[cid], "xyxy": [x1, y1, x2, y2]})
        records.append({"name": p.name, "path": p, "boxes": boxes, "classes": sorted({b["class_id"] for b in boxes})})
    return records


def pick_balanced_subset(records: list[dict], n_imgs: int, rng: random.Random, used: set[str]) -> list[dict]:
    by_cls: dict[int, list[dict]] = {c: [] for c in range(6)}
    for r in records:
        if r["name"] in used:
            continue
        for c in r["classes"]:
            if c in by_cls:
                by_cls[c].append(r)
    chosen: list[dict] = []
    chosen_names: set[str] = set()
    # First cover all 6 classes (0..5) once each
    cls_order = list(range(6))
    rng.shuffle(cls_order)
    for c in cls_order:
        if len(chosen) >= n_imgs:
            break
        pool = [r for r in by_cls[c] if r["name"] not in chosen_names]
        if pool:
            pick = rng.choice(pool)
            chosen.append(pick)
            chosen_names.add(pick["name"])
    # Fill remaining slots randomly from unused pool
    rem = [r for r in records if r["name"] not in used and r["name"] not in chosen_names]
    rng.shuffle(rem)
    for r in rem:
        if len(chosen) >= n_imgs:
            break
        chosen.append(r)
        chosen_names.add(r["name"])
    used.update(chosen_names)
    rng.shuffle(chosen)
    return chosen


def longest_false_run(occ: np.ndarray) -> tuple[int, int]:
    best_l, best_s, cur_l, cur_s = 0, 0, 0, 0
    for i, v in enumerate(occ):
        if not v:
            if cur_l == 0:
                cur_s = i
            cur_l += 1
            if cur_l > best_l:
                best_l, best_s = cur_l, cur_s
        else:
            cur_l = 0
    return best_s, best_l


def collect_clean_crops(
    records: list[dict],
    orientation: str,
    count: int,
    rng: random.Random,
    clean_dir: Path | None = None,
    margin_px: int = 18,
    min_span: int = 180,
) -> tuple[list[np.ndarray], list[str], str]:
    """Return clean defect-free steel strips (400px on cross-axis) and provenance tag."""
    if clean_dir is not None and clean_dir.exists():
        ext_imgs = sorted(p for p in clean_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        rng.shuffle(ext_imgs)
        crops, names = [], []
        for p in ext_imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            if orientation == "H":
                sc = 400.0 / h
                im = cv2.resize(im, (max(200, int(w * sc)), 400), interpolation=cv2.INTER_AREA)
            else:
                sc = 400.0 / w
                im = cv2.resize(im, (400, max(200, int(h * sc))), interpolation=cv2.INTER_AREA)
            crops.append(im)
            names.append(p.name)
            if len(crops) >= count:
                return crops, names, f"external_clean_dir:{clean_dir.name}"

    cands = []
    for r in records:
        occ = np.zeros(400, dtype=bool)
        for b in r["boxes"]:
            x1, y1, x2, y2 = b["xyxy"]
            if orientation == "H":
                occ[max(0, int(x1) - margin_px) : min(400, int(x2) + margin_px)] = True
            else:
                occ[max(0, int(y1) - margin_px) : min(400, int(y2) + margin_px)] = True
        s, length = longest_false_run(occ)
        if length >= min_span:
            im = cv2.imread(str(r["path"]))
            if im is None:
                continue
            crop = im[:, s : s + length] if orientation == "H" else im[s : s + length, :]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Exclude pitch-black side margins & flat constant regions
            if float(gray.mean()) >= 50.0 and float(gray.std()) >= 2.5:
                cands.append((crop, f"{r['name']}[{s}:{s+length}]"))
    rng.shuffle(cands)
    picked = cands[:count]
    return [c[0] for c in picked], [c[1] for c in picked], "test_cr7_defect_free_bg_crops"


def apply_photometric_blur(frame: np.ndarray, alpha: float, beta: float, blur_k: int, direction: str) -> np.ndarray:
    out = frame
    if alpha != 1.0 or beta != 0:
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if blur_k >= 3:
        kernel = np.zeros((blur_k, blur_k), dtype=np.float32)
        if direction == "H":
            kernel[blur_k // 2, :] = 1.0 / blur_k
        else:
            kernel[:, blur_k // 2] = 1.0 / blur_k
        out = cv2.filter2D(out, -1, kernel)
    return out


def build_video(
    spec: dict,
    records: list[dict],
    rng: random.Random,
    used_defect_imgs: set[str],
    clean_dir: Path | None,
) -> dict:
    vid_id = spec["id"]
    direction = spec["dir"]
    win_w, win_h = spec["win_w"], spec["win_h"]
    speed = spec["speed"]
    alpha, beta, blur_k = spec["alpha"], spec["beta"], spec["blur"]

    strip_imgs: list[np.ndarray] = []
    strip_boxes: list[dict] = []  # global strip coords with unique obj_id
    source_names: list[str] = []
    obj_id = 1
    cursor = 0

    if spec["clean"]:
        crops, src_names, clean_source = collect_clean_crops(records, direction, spec["n_imgs"], rng, clean_dir=clean_dir)
        if not crops:
            raise RuntimeError(f"No clean crops available for {vid_id}")
        strip_imgs = crops
        source_names = src_names
    else:
        clean_source = None
        subset = pick_balanced_subset(records, spec["n_imgs"], rng, used_defect_imgs)
        for rec in subset:
            im = cv2.imread(str(rec["path"]))
            h, w = im.shape[:2]
            strip_imgs.append(im)
            source_names.append(rec["name"])
            for b in rec["boxes"]:
                x1, y1, x2, y2 = b["xyxy"]
                if direction == "H":
                    strip_boxes.append({"obj_id": obj_id, "class_id": b["class_id"], "class_name": b["class_name"], "xyxy": [x1 + cursor, y1, x2 + cursor, y2], "orig_area": max((x2 - x1) * (y2 - y1), 1e-6)})
                else:
                    strip_boxes.append({"obj_id": obj_id, "class_id": b["class_id"], "class_name": b["class_name"], "xyxy": [x1, y1 + cursor, x2, y2 + cursor], "orig_area": max((x2 - x1) * (y2 - y1), 1e-6)})
                obj_id += 1
            cursor += w if direction == "H" else h

    canvas = np.hstack(strip_imgs) if direction == "H" else np.vstack(strip_imgs)
    ch, cw = canvas.shape[:2]
    max_off = (cw - win_w) if direction == "H" else (ch - win_h)
    offsets = list(range(0, max(1, max_off + 1), speed))
    if max_off > 0 and offsets[-1] != max_off:
        offsets.append(max_off)

    vdir = OUT_ROOT / vid_id
    vdir.mkdir(parents=True, exist_ok=True)
    mp4_path = vdir / f"{vid_id}.mp4"
    gt_json_path = vdir / "gt_frames.json"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (win_w, win_h))
    assert writer.isOpened(), f"Failed to open writer for {mp4_path}"

    frames_meta = []
    cls_box_totals = Counter()
    total_gt_boxes = 0

    for fidx, off in enumerate(offsets):
        if direction == "H":
            crop = canvas[:win_h, off : off + win_w]
            ox, oy = off, 0
        else:
            crop = canvas[off : off + win_h, :win_w]
            ox, oy = 0, off

        frame = np.ascontiguousarray(apply_photometric_blur(crop, alpha, beta, blur_k, direction))
        writer.write(frame)

        f_boxes = []
        for b in strip_boxes:
            gx1, gy1, gx2, gy2 = b["xyxy"]
            lx1 = max(0.0, min(float(win_w), gx1 - ox))
            ly1 = max(0.0, min(float(win_h), gy1 - oy))
            lx2 = max(0.0, min(float(win_w), gx2 - ox))
            ly2 = max(0.0, min(float(win_h), gy2 - oy))
            vis_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
            vis_frac = vis_area / b["orig_area"]
            if vis_frac >= MIN_VISIBLE_FRAC and (lx2 - lx1) >= 2.0 and (ly2 - ly1) >= 2.0:
                f_boxes.append({
                    "obj_id": b["obj_id"],
                    "class_id": b["class_id"],
                    "class_name": b["class_name"],
                    "xyxy": [round(lx1, 2), round(ly1, 2), round(lx2, 2), round(ly2, 2)],
                    "visible_frac": round(vis_frac, 3),
                })
                cls_box_totals[b["class_name"]] += 1
                total_gt_boxes += 1

        frames_meta.append({"frame_index": fidx, "scroll_offset": off, "gt_boxes": f_boxes})

    writer.release()
    meta = {
        "video_id": vid_id,
        "mp4_path": str(mp4_path),
        "gt_json_path": str(gt_json_path),
        "direction": direction,
        "window_size": [win_w, win_h],
        "canvas_size": [cw, ch],
        "fps": FPS_OUT,
        "speed_px_per_frame": speed,
        "brightness_alpha": alpha,
        "brightness_beta": beta,
        "motion_blur_k": blur_k,
        "is_clean_fp_check": bool(spec["clean"]),
        "clean_source": clean_source,
        "min_visible_frac": MIN_VISIBLE_FRAC,
        "num_frames": len(offsets),
        "total_frame_gt_boxes": total_gt_boxes,
        "unique_strip_gt_objects": len(strip_boxes),
        "gt_boxes_by_class": dict(cls_box_totals),
        "source_images": source_names,
        "frames": frames_meta,
    }
    gt_json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = {k: v for k, v in meta.items() if k != "frames"}
    print(
        f"Built {vid_id:24s}: dir={direction} win={win_w}x{win_h} spd={speed:2d} "
        f"a={alpha:.2f} b={beta:+3d} blur={blur_k} | frames={len(offsets):3d} | "
        f"gt_boxes={total_gt_boxes:4d} (uniq={len(strip_boxes):2d}) | clean={spec['clean']}"
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", type=Path, default=None, help="Optional folder of Severstal/clean defect-free steel images.")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    records = load_test_records()
    print(f"Loaded {len(records)} strictly held-out test_cr7 images.")
    rng = random.Random(args.seed)
    used: set[str] = set()
    summaries = [build_video(spec, records, rng, used, args.clean_dir) for spec in VIDEO_SPECS]
    manifest = {"seed": args.seed, "source_split": str(TEST_IMG_DIR), "videos": summaries}
    (OUT_ROOT / "videos_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest -> {OUT_ROOT / 'videos_manifest.json'} ({len(summaries)} videos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
