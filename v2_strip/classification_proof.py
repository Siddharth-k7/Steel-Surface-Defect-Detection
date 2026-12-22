"""Task 1: Classification proof on held-out test_cr7 (812 imgs) with exp_b_yolo26s_640.

Produces inside v2_strip/:
  1. Confusion matrix (6 CR7 classes + background) at conf=0.25, match IoU=0.50 (raw & col-normalized)
     - v2_strip/artifacts/cr7_test_confusion_matrix.png
     - v2_strip/metrics/cr7_test_confusion_matrix.{json,csv}
  2. 6x5 example grid (5 examples per class, GT=green, Pred=red, incl. 1-2 wrong preds per class)
     - v2_strip/artifacts/cr7_test_examples_grid.png
     - v2_strip/metrics/cr7_examples_metadata.json
  3. Dataset sanity table (images, boxes, median box size, <32px %, intensity diversity)
     - v2_strip/metrics/cr7_dataset_sanity.{json,md}
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
WEIGHTS = V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
DS_ROOT = V2_ROOT / "datasets" / "exp_b_with_cr7_train"
TEST_IMG_DIR = DS_ROOT / "images" / "test_cr7"
TEST_LBL_DIR = DS_ROOT / "labels" / "test_cr7"
ART_DIR = V2_ROOT / "artifacts"
MET_DIR = V2_ROOT / "metrics"

CR7_CLASSES = [
    "scratch_linear",
    "inclusion",
    "patch_spot",
    "pit",
    "dent_deformation",
    "hole_punch",
]
NC = len(CR7_CLASSES)  # 6 CR7 classes; index 6 = background
SHORT = {
    "scratch_linear": "scratch",
    "inclusion": "incl",
    "patch_spot": "patch",
    "pit": "pit",
    "dent_deformation": "dent",
    "hole_punch": "hole",
}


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


def load_yolo_gt(lbl_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, cls = [], []
    if lbl_path.exists():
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
            boxes.append([x1, y1, x2, y2])
            cls.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(cls, dtype=np.int64)


def match_class_agnostic(
    gt_b: np.ndarray, gt_c: np.ndarray, pr_b: np.ndarray, pr_c: np.ndarray, iou_thr: float = 0.50
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Standard Ultralytics detection confusion-matrix 1-to-1 greedy matching across ALL classes."""
    matches: list[tuple[int, int, float]] = []
    matched_gt, matched_pr = set(), set()
    if len(gt_b) == 0 or len(pr_b) == 0:
        return matches, matched_gt, matched_pr
    iou = box_iou_matrix(gt_b, pr_b)
    gi_arr, pi_arr = np.nonzero(iou >= iou_thr)
    if len(gi_arr) == 0:
        return matches, matched_gt, matched_pr
    order = np.argsort(-iou[gi_arr, pi_arr])
    for k in order:
        gi, pi = int(gi_arr[k]), int(pi_arr[k])
        if gi not in matched_gt and pi not in matched_pr:
            matched_gt.add(gi)
            matched_pr.add(pi)
            matches.append((gi, pi, float(iou[gi, pi])))
    return matches, matched_gt, matched_pr


def compute_dataset_sanity() -> dict:
    """Compute per-class image/box counts, median box sizes, and grayscale intensity stats."""
    splits_to_scan = {
        "test_cr7": (DS_ROOT / "images" / "test_cr7", DS_ROOT / "labels" / "test_cr7"),
        "val_cr7_only": (DS_ROOT / "images" / "val_cr7_only", DS_ROOT / "labels" / "val_cr7_only"),
        "train_cr7_only": (DS_ROOT / "images" / "train", DS_ROOT / "labels" / "train"),
    }
    def scan(split_name: str, img_dir: Path, lbl_dir: Path, only_cr7_prefix: bool) -> dict:
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if only_cr7_prefix:
            imgs = [p for p in imgs if p.name.startswith("cr7_")]
        per_cls_imgs = [set() for _ in range(NC)]
        per_cls_w = [[] for _ in range(NC)]
        per_cls_h = [[] for _ in range(NC)]
        per_cls_area = [[] for _ in range(NC)]
        per_cls_minside = [[] for _ in range(NC)]
        per_cls_mean_luma = [[] for _ in range(NC)]
        per_cls_std_luma = [[] for _ in range(NC)]
        img_sizes = Counter()
        for ip in imgs:
            im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            h, w = im.shape
            img_sizes[(w, h)] += 1
            ml, sl = float(im.mean()), float(im.std())
            gb, gc = load_yolo_gt(lbl_dir / f"{ip.stem}.txt", w, h)
            seen_in_img = set()
            for b, c in zip(gb, gc):
                ci = int(c)
                if 0 <= ci < NC:
                    bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                    per_cls_w[ci].append(bw)
                    per_cls_h[ci].append(bh)
                    per_cls_area[ci].append(bw * bh)
                    per_cls_minside[ci].append(min(bw, bh))
                    per_cls_imgs[ci].add(ip.name)
                    if ci not in seen_in_img:
                        seen_in_img.add(ci)
                        per_cls_mean_luma[ci].append(ml)
                        per_cls_std_luma[ci].append(sl)
        rows = {}
        for ci, name in enumerate(CR7_CLASSES):
            ws = np.asarray(per_cls_w[ci], dtype=np.float32)
            hs = np.asarray(per_cls_h[ci], dtype=np.float32)
            ar = np.asarray(per_cls_area[ci], dtype=np.float32)
            ms = np.asarray(per_cls_minside[ci], dtype=np.float32)
            lum = np.asarray(per_cls_mean_luma[ci], dtype=np.float32)
            cst = np.asarray(per_cls_std_luma[ci], dtype=np.float32)
            rows[name] = {
                "images": len(per_cls_imgs[ci]),
                "boxes": int(len(ws)),
                "median_w_px": round(float(np.median(ws)), 1) if len(ws) else 0.0,
                "median_h_px": round(float(np.median(hs)), 1) if len(hs) else 0.0,
                "median_area_px2": round(float(np.median(ar)), 1) if len(ar) else 0.0,
                "iqr_minside_px": [round(float(np.percentile(ms, 25)), 1), round(float(np.percentile(ms, 75)), 1)] if len(ms) else [0.0, 0.0],
                "min_max_area_px2": [round(float(ar.min()), 1), round(float(ar.max()), 1)] if len(ar) else [0.0, 0.0],
                "pct_minside_lt_32px": round(float((ms < 32.0).mean() * 100.0), 1) if len(ms) else 0.0,
                "img_luma_mean_avg": round(float(lum.mean()), 1) if len(lum) else 0.0,
                "img_luma_mean_std": round(float(lum.std()), 1) if len(lum) else 0.0,
                "img_contrast_avg": round(float(cst.mean()), 1) if len(cst) else 0.0,
                "img_contrast_std": round(float(cst.std()), 1) if len(cst) else 0.0,
            }
        return {
            "total_images": len(imgs),
            "image_resolutions": {f"{k[0]}x{k[1]}": v for k, v in img_sizes.items()},
            "per_class": rows,
        }

    out = {}
    for k, (idir, ldir) in splits_to_scan.items():
        if idir.exists():
            out[k] = scan(k, idir, ldir, only_cr7_prefix=(k == "train_cr7_only"))

    # Also compute combined CR7-all summary from unique counts
    md_lines = [
        "### CR7-DET Dataset Sanity Table (400×400 grayscale)",
        "",
        "#### `test_cr7` (812 held-out images)",
        "| Class | Images | Boxes | Median W×H (px) | Median Area (px²) | Min-side IQR (px) | Min–Max Area (px²) | <32px (%) | Img Luma μ±σ | Img Contrast μ±σ |",
        "| --- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: |",
    ]
    for name in CR7_CLASSES:
        r = out["test_cr7"]["per_class"][name]
        md_lines.append(
            f"| `{name}` | {r['images']} | {r['boxes']} | {r['median_w_px']}×{r['median_h_px']} | "
            f"{r['median_area_px2']} | {r['iqr_minside_px'][0]}–{r['iqr_minside_px'][1]} | "
            f"{r['min_max_area_px2'][0]:.0f}–{r['min_max_area_px2'][1]:.0f} | {r['pct_minside_lt_32px']}% | "
            f"{r['img_luma_mean_avg']}±{r['img_luma_mean_std']} | {r['img_contrast_avg']}±{r['img_contrast_std']} |"
        )
    if "train_cr7_only" in out:
        md_lines += [
            "",
            f"#### `train_cr7` ({out['train_cr7_only']['total_images']} training images)",
            "| Class | Images | Boxes | Median W×H (px) | Median Area (px²) | <32px (%) | Img Luma μ±σ | Img Contrast μ±σ |",
            "| --- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
        ]
        for name in CR7_CLASSES:
            r = out["train_cr7_only"]["per_class"][name]
            md_lines.append(
                f"| `{name}` | {r['images']} | {r['boxes']} | {r['median_w_px']}×{r['median_h_px']} | "
                f"{r['median_area_px2']} | {r['pct_minside_lt_32px']}% | "
                f"{r['img_luma_mean_avg']}±{r['img_luma_mean_std']} | {r['img_contrast_avg']}±{r['img_contrast_std']} |"
            )

    (MET_DIR / "cr7_dataset_sanity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (MET_DIR / "cr7_dataset_sanity.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out


def plot_confusion_matrices(raw_cm: np.ndarray, norm_cm: np.ndarray, out_path: Path) -> None:
    labels = CR7_CLASSES + ["background"]
    short_labels = [SHORT[c] for c in CR7_CLASSES] + ["bg"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=160)
    fig.suptitle(
        "Exp B YOLO26s (640) — Held-out test_cr7 (812 imgs) Confusion Matrix (conf=0.25, match IoU=0.50, NMS IoU=0.60)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Raw counts
    ax = axes[0]
    im0 = ax.imshow(raw_cm, cmap="Blues", aspect="auto")
    ax.set_title("Raw Counts (pred rows vs. true cols)", fontsize=11, pad=10)
    ax.set_xticks(range(NC + 1))
    ax.set_yticks(range(NC + 1))
    ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=9.5)
    ax.set_yticklabels(short_labels, fontsize=9.5)
    ax.set_xlabel("True Class (GT)", fontsize=10.5)
    ax.set_ylabel("Predicted Class", fontsize=10.5)
    thresh0 = raw_cm.max() * 0.55 if raw_cm.max() > 0 else 1.0
    for r in range(NC + 1):
        for c in range(NC + 1):
            v = int(raw_cm[r, c])
            ax.text(c, r, f"{v}", ha="center", va="center", fontsize=9,
                    color="white" if v > thresh0 else "#1a1a1a", fontweight="bold" if r == c and v > 0 else "normal")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)

    # Panel 2: Column-normalized
    ax = axes[1]
    im1 = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title("Column-Normalized (fraction of each true col)", fontsize=11, pad=10)
    ax.set_xticks(range(NC + 1))
    ax.set_yticks(range(NC + 1))
    ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=9.5)
    ax.set_yticklabels(short_labels, fontsize=9.5)
    ax.set_xlabel("True Class (GT)", fontsize=10.5)
    ax.set_ylabel("Predicted Class", fontsize=10.5)
    for r in range(NC + 1):
        for c in range(NC + 1):
            v = float(norm_cm[r, c])
            txt = f"{v:.2f}" if v >= 0.005 else ("0" if v == 0 else "<.01")
            ax.text(c, r, txt, ha="center", va="center", fontsize=8.8,
                    color="white" if v > 0.55 else "#1a1a1a", fontweight="bold" if r == c and v > 0 else "normal")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_example_tile(
    img_bgr: np.ndarray,
    gt_b: np.ndarray,
    gt_c: np.ndarray,
    pr_b: np.ndarray,
    pr_c: np.ndarray,
    pr_s: np.ndarray,
    title: str,
    is_error: bool,
) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    # GT in GREEN
    for b, c in zip(gt_b, gt_c):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 210, 40), 2)
        lbl = f"G:{SHORT.get(CR7_CLASSES[int(c)], str(int(c))) if 0 <= int(c) < NC else str(int(c))}"
        cv2.putText(canvas, lbl, (x1, min(h - 4, y2 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 210, 40), 1, cv2.LINE_AA)
    # Prediction in RED (BGR = (30, 30, 235))
    for b, c, s in zip(pr_b, pr_c, pr_s):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 30, 235), 2)
        lbl = f"P:{SHORT.get(CR7_CLASSES[int(c)], 'oth') if 0 <= int(c) < NC else 'oth'} {s:.2f}"
        cv2.putText(canvas, lbl, (x1, max(13, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (30, 30, 235), 1, cv2.LINE_AA)

    bar_color = (35, 35, 165) if is_error else (35, 110, 40)
    tile = cv2.copyMakeBorder(canvas, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=bar_color)
    cv2.putText(tile, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    MET_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Computing CR7-DET dataset sanity table...")
    sanity = compute_dataset_sanity()
    print((MET_DIR / "cr7_dataset_sanity.md").read_text(encoding="utf-8"))

    print("2) Running exp_b_yolo26s_640 on held-out test_cr7 (812 imgs) at conf=0.25, iou_nms=0.60...")
    model = YOLO(str(WEIGHTS))
    img_paths = sorted(p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(img_paths) == 812, f"Expected 812 test_cr7 images, got {len(img_paths)}"

    raw_cm = np.zeros((NC + 1, NC + 1), dtype=np.int64)  # [pred, true]
    other_preds_025 = 0
    per_image_records = []

    for ip in img_paths:
        im = cv2.imread(str(ip))
        h, w = im.shape[:2]
        gb, gc = load_yolo_gt(TEST_LBL_DIR / f"{ip.stem}.txt", w, h)
        res = model.predict(
            source=im,
            imgsz=640,
            conf=0.25,
            iou=0.60,
            half=True,
            device=0,
            verbose=False,
            save=False,
        )[0]
        if res.boxes is not None and len(res.boxes):
            pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pc = res.boxes.cls.cpu().numpy().astype(np.int64)
            ps = res.boxes.conf.cpu().numpy().astype(np.float32)
        else:
            pb = np.zeros((0, 4), dtype=np.float32)
            pc = np.zeros((0,), dtype=np.int64)
            ps = np.zeros((0,), dtype=np.float32)

        # Track any class 6 (other) predictions separately
        oth_mask = pc == 6
        if oth_mask.any():
            other_preds_025 += int(oth_mask.sum())
            pb, pc, ps = pb[~oth_mask], pc[~oth_mask], ps[~oth_mask]

        matches, m_gt, m_pr = match_class_agnostic(gb, gc, pb, pc, iou_thr=0.50)
        wrong_cls_pairs = []
        for gi, pi, iv in matches:
            p_cid, g_cid = int(pc[pi]), int(gc[gi])
            raw_cm[p_cid, g_cid] += 1
            if p_cid != g_cid:
                wrong_cls_pairs.append((g_cid, p_cid, round(float(ps[pi]), 3), round(iv, 3)))
        missed_gt_c = []
        for gi in range(len(gc)):
            if gi not in m_gt:
                raw_cm[NC, int(gc[gi])] += 1
                missed_gt_c.append(int(gc[gi]))
        fp_pr_c = []
        for pi in range(len(pc)):
            if pi not in m_pr:
                raw_cm[int(pc[pi]), NC] += 1
                fp_pr_c.append(int(pc[pi]))

        per_image_records.append({
            "path": ip,
            "name": ip.name,
            "gt_b": gb,
            "gt_c": gc,
            "pr_b": pb,
            "pr_c": pc,
            "pr_s": ps,
            "wrong_cls": wrong_cls_pairs,
            "missed_gt": missed_gt_c,
            "fp_pr": fp_pr_c,
        })

    # Column-normalized confusion matrix (each true col sums to 1.0)
    col_sums = raw_cm.sum(axis=0, keepdims=True)
    norm_cm = np.divide(raw_cm.astype(np.float64), np.maximum(col_sums, 1), dtype=np.float64)

    # Top confusions: (a) class-to-class only, (b) all off-diagonal incl. background
    cls_to_cls = []
    all_offdiag = []
    all_names = CR7_CLASSES + ["background"]
    for p_i in range(NC + 1):
        for t_i in range(NC + 1):
            if p_i == t_i:
                continue
            cnt = int(raw_cm[p_i, t_i])
            if cnt == 0:
                continue
            entry = {
                "true_class": all_names[t_i],
                "predicted_as": all_names[p_i],
                "count": cnt,
                "pct_of_true_col": round(float(norm_cm[p_i, t_i] * 100.0), 2),
            }
            all_offdiag.append(entry)
            if p_i < NC and t_i < NC:
                cls_to_cls.append(entry)
    cls_to_cls.sort(key=lambda x: -x["count"])
    all_offdiag.sort(key=lambda x: -x["count"])

    cm_payload = {
        "weights": str(WEIGHTS),
        "split": "test_cr7 (812 images)",
        "conf": 0.25,
        "match_iou": 0.50,
        "nms_iou": 0.60,
        "class_6_other_preds_at_025": other_preds_025,
        "labels_order": all_names,
        "convention": "rows=predicted_class, cols=true_gt_class; greedy 1-to-1 class-agnostic IoU>=0.50 matching",
        "total_gt_boxes": int(raw_cm[:, :NC].sum()),
        "total_pred_boxes": int(raw_cm[:NC, :].sum()),
        "total_correct_tp": int(np.trace(raw_cm[:NC, :NC])),
        "raw_counts": raw_cm.tolist(),
        "col_normalized": [[round(float(x), 4) for x in row] for row in norm_cm],
        "top_5_class_to_class_confusions": cls_to_cls[:5],
        "top_5_overall_off_diagonal": all_offdiag[:5],
    }
    (MET_DIR / "cr7_test_confusion_matrix.json").write_text(json.dumps(cm_payload, indent=2), encoding="utf-8")

    with (MET_DIR / "cr7_test_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["pred\\true"] + all_names + ["row_sum"])
        for r in range(NC + 1):
            wtr.writerow([all_names[r]] + [int(v) for v in raw_cm[r]] + [int(raw_cm[r].sum())])
        wtr.writerow(["col_sum"] + [int(v) for v in raw_cm.sum(axis=0)] + [int(raw_cm.sum())])

    plot_confusion_matrices(raw_cm, norm_cm, ART_DIR / "cr7_test_confusion_matrix.png")

    print("\n--- CONFUSION MATRIX SUMMARY ---")
    print(f"Total GT: {cm_payload['total_gt_boxes']} | Total Pred (0..5): {cm_payload['total_pred_boxes']} | other@0.25: {other_preds_025} | Exact TP: {cm_payload['total_correct_tp']}")
    print("Top 5 class-to-class confusions:")
    for e in cls_to_cls[:5]:
        print(f"  True {e['true_class']} -> Pred {e['predicted_as']}: {e['count']} ({e['pct_of_true_col']}% of true)")
    print("Top 5 overall off-diagonal (incl. background FN/FP):")
    for e in all_offdiag[:5]:
        print(f"  True {e['true_class']} -> Pred {e['predicted_as']}: {e['count']} ({e['pct_of_true_col']}% of col)")

    # 3) Build 6x5 example grid (3 correct + 2 wrong per class where possible)
    print("\n3) Building 6x5 example grid...")
    used_images = set()
    rows_tiles = []
    grid_meta = {}
    for cid, cname in enumerate(CR7_CLASSES):
        # Gather candidates containing GT class `cid` (or FP of `cid`)
        wrong_cls_cands = [r for r in per_image_records if any(g == cid for g, p, _, _ in r["wrong_cls"]) and r["name"] not in used_images]
        missed_cands = [r for r in per_image_records if cid in r["missed_gt"] and r["name"] not in used_images]
        fp_cands = [r for r in per_image_records if cid in r["fp_pr"] and cid in r["gt_c"].tolist() and r["name"] not in used_images]
        good_cands = [
            r for r in per_image_records
            if cid in r["gt_c"].tolist()
            and not any(g == cid for g, p, _, _ in r["wrong_cls"])
            and cid not in r["missed_gt"]
            and cid not in r["fp_pr"]
            and r["name"] not in used_images
        ]
        # Prefer diverse good examples (moderate box count so readable)
        good_cands.sort(key=lambda r: (abs(len(r["gt_c"]) - 2), -float(r["pr_s"].mean() if len(r["pr_s"]) else 0.0)))

        chosen: list[tuple[dict, str, bool]] = []
        # Pick up to 2 error examples: prefer class misclassification first, then missed GT, then FP
        for cand_list, err_tag in ((wrong_cls_cands, "WRONG_CLS"), (missed_cands, "MISSED_GT"), (fp_cands, "FP_EXTRA")):
            for r in cand_list:
                if sum(1 for _, _, is_e in chosen if is_e) >= 2:
                    break
                if r["name"] in used_images:
                    continue
                if err_tag == "WRONG_CLS":
                    g, p, sc, _ = next(x for x in r["wrong_cls"] if x[0] == cid)
                    lbl = f"{SHORT[cname]} ERR: {SHORT[CR7_CLASSES[g]]}->{SHORT[CR7_CLASSES[p]]}"
                elif err_tag == "MISSED_GT":
                    lbl = f"{SHORT[cname]} ERR: missed GT"
                else:
                    lbl = f"{SHORT[cname]} ERR: extra FP"
                used_images.add(r["name"])
                chosen.append((r, lbl, True))

        # Fill remaining up to 5 with clean correct examples
        for r in good_cands:
            if len(chosen) >= 5:
                break
            if r["name"] in used_images:
                continue
            used_images.add(r["name"])
            lbl = f"{SHORT[cname]} OK: {r['name'].replace('cr7_', '')}"
            chosen.append((r, lbl, False))

        # Order: 3 OK on left, 2 ERR on right
        chosen.sort(key=lambda x: (1 if x[2] else 0))
        row_imgs = []
        grid_meta[cname] = []
        for r, lbl, is_err in chosen:
            im = cv2.imread(str(r["path"]))
            tile = draw_example_tile(im, r["gt_b"], r["gt_c"], r["pr_b"], r["pr_c"], r["pr_s"], lbl, is_err)
            row_imgs.append(tile)
            grid_meta[cname].append({"image": r["name"], "label": lbl, "is_error": is_err})
        rows_tiles.append(np.hstack(row_imgs))

    # Add header legend strip
    grid = np.vstack(rows_tiles)
    hdr = np.full((44, grid.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        hdr,
        "test_cr7 Examples (6 classes x 5): GREEN = Ground Truth (G:cls) | RED = Prediction @conf=0.25 (P:cls score) | Right cols = Error cases (WRONG_CLS / MISSED / FP)",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    final_grid = np.vstack([hdr, grid])
    out_grid = ART_DIR / "cr7_test_examples_grid.png"
    cv2.imwrite(str(out_grid), final_grid)
    (MET_DIR / "cr7_examples_metadata.json").write_text(json.dumps(grid_meta, indent=2), encoding="utf-8")
    print(f"Saved: {out_grid} ({final_grid.shape[1]}x{final_grid.shape[0]})")
    print("DONE Task 1.")


if __name__ == "__main__":
    main()
