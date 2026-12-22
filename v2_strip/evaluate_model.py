"""Unified object-detection evaluator for Phase 2 (V1 baseline, Exp A, Exp B, and tiled/hi-res).

Uses Ultralytics' exact `ap_per_class` across IoU thresholds 0.50:0.05:0.95
with predictions collected at conf=0.001, iou=0.60, max_det=300 (standard mAP protocol).
Also reports:
  - Per-class mAP50, mAP50-95, P/R at optimal F1 (Ultralytics convention), and P/R at conf=0.25
  - Macro averages across CR7-overlapping classes (0..5) separately from class 6 (other)
  - Exact count of class-6 (other) predictions appearing on CR7 images at conf>=0.001 / 0.10 / 0.25 / 0.50
  - Read-only evaluation (never modifies checkpoints or datasets).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"

MERGED_CLASSES = [
    "scratch_linear",
    "inclusion",
    "patch_spot",
    "pit",
    "dent_deformation",
    "hole_punch",
    "other",
]
NC = len(MERGED_CLASSES)

# V1 (experiments/yolo26s_v1/weights/best.pt) class ID -> merged 7-class ID
V1_TO_MERGED = {
    0: 6,  # crazing -> other
    1: 1,  # inclusion -> inclusion
    2: 2,  # patches -> patch_spot
    3: 3,  # pitted_surface -> pit
    4: 6,  # rolled-in_scale -> other
    5: 0,  # scratches -> scratch_linear
}


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute IoU matrix (N, M) for xyxy arrays."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    ix1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    iy1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    ix2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    iy2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-6)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iouv: np.ndarray,
) -> np.ndarray:
    """Return bool matrix (N_pred, len(iouv)) of correct matches (Ultralytics protocol)."""
    correct = np.zeros((len(pred_boxes), len(iouv)), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return correct
    iou = box_iou_np(gt_boxes, pred_boxes)  # (N_gt, N_pred)
    correct_class = gt_cls[:, None] == pred_cls[None, :]
    for k, thr in enumerate(iouv):
        matches = np.nonzero((iou >= thr) & correct_class)
        if matches[0].size == 0:
            continue
        vals = iou[matches[0], matches[1]]
        order = np.argsort(-vals)
        m_gt = matches[0][order]
        m_pr = matches[1][order]
        used_gt = set()
        used_pr = set()
        for gi, pi in zip(m_gt.tolist(), m_pr.tolist()):
            if gi not in used_gt and pi not in used_pr:
                used_gt.add(gi)
                used_pr.add(pi)
                correct[pi, k] = True
    return correct


def predict_image_tiled(
    model: YOLO,
    img_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    max_det: int,
    tile_large: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run prediction on a single image, optionally tiling wide GC10-scale images (>1400px)."""
    bgr = cv2.imread(str(img_path))
    h, w = bgr.shape[:2]
    if not tile_large or max(w, h) <= 1400:
        res = model.predict(
            source=bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=device,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            res.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            res.boxes.conf.detach().cpu().numpy().astype(np.float32),
            res.boxes.cls.detach().cpu().numpy().astype(np.int64),
        )

    # Overlapping square-ish tiles (3x1 for 2048x1000) + full-image global view for large boxes
    tile_s = min(h, w)
    xs = [0, (w - tile_s) // 2, w - tile_s] if w > tile_s else [0]
    windows = [(0, 0, w, h)]
    for x in sorted(set(xs)):
        windows.append((x, 0, x + tile_s, h))
    crops = [bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in windows]
    results = model.predict(
        source=crops,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        verbose=False,
    )
    all_b, all_c, all_k = [], [], []
    for (wx1, wy1, _, _), r in zip(windows, results):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.detach().cpu()
        s = r.boxes.conf.detach().cpu()
        c = r.boxes.cls.detach().cpu().long()
        b[:, [0, 2]] += wx1
        b[:, [1, 3]] += wy1
        all_b.append(b)
        all_c.append(s)
        all_k.append(c)
    if not all_b:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    bt = torch.cat(all_b, 0)
    st = torch.cat(all_c, 0)
    kt = torch.cat(all_k, 0)
    keep = batched_nms(bt, st, kt, iou_threshold=iou)[:max_det]
    return bt[keep].numpy().astype(np.float32), st[keep].numpy().astype(np.float32), kt[keep].numpy().astype(np.int64)


def load_gt_xyxy(lbl_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not lbl_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    boxes, clss = [], []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = [float(v) for v in parts[1:]]
        boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
        clss.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(clss, dtype=np.int64)


def evaluate(
    weights: Path,
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.60,
    max_det: int = 300,
    device: str = "0",
    v1_remap: bool = False,
    tile_large: bool = False,
    batch_size: int = 16,
) -> dict:
    model = YOLO(str(weights))
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    iouv = np.linspace(0.50, 0.95, 10, dtype=np.float32)

    stats_tp = []
    stats_conf = []
    stats_pred_cls = []
    stats_target_cls = []

    other_preds_counts = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    other_imgs_counts = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    pred_counts_025 = Counter()
    gt_counts = Counter()

    # Fixed conf=0.25 P/R/F1 counters per class
    tp_025 = Counter()
    fp_025 = Counter()
    fn_025 = Counter()

    t0 = time.perf_counter()
    if not tile_large:
        # Batched fast prediction path (non-tiled)
        for s in range(0, len(img_paths), batch_size):
            chunk = img_paths[s : s + batch_size]
            results = model.predict(
                source=[str(p) for p in chunk],
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                device=device,
                verbose=False,
            )
            for p, res in zip(chunk, results):
                h, w = res.orig_shape
                gt_b, gt_c = load_gt_xyxy(lbl_dir / p.with_suffix(".txt").name, w, h)
                for c in gt_c.tolist():
                    gt_counts[c] += 1
                if res.boxes is not None and len(res.boxes) > 0:
                    pr_b = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                    pr_s = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                    pr_c = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
                    if v1_remap:
                        pr_c = np.array([V1_TO_MERGED[int(c)] for c in pr_c], dtype=np.int64)
                        # After merging V1 classes 0+4 -> 6, apply class-aware NMS cleanly
                        keep = batched_nms(torch.from_numpy(pr_b), torch.from_numpy(pr_s), torch.from_numpy(pr_c), iou_threshold=iou)[:max_det]
                        idx_k = keep.numpy()
                        pr_b, pr_s, pr_c = pr_b[idx_k], pr_s[idx_k], pr_c[idx_k]
                else:
                    pr_b = np.zeros((0, 4), dtype=np.float32)
                    pr_s = np.zeros((0,), dtype=np.float32)
                    pr_c = np.zeros((0,), dtype=np.int64)

                # Track class-6 (other) predictions across thresholds
                for thr in (0.001, 0.10, 0.25, 0.50):
                    cnt_o = int(np.sum((pr_c == 6) & (pr_s >= thr)))
                    other_preds_counts[f"conf>={thr:.3f}"] += cnt_o
                    if cnt_o > 0:
                        other_imgs_counts[f"conf>={thr:.3f}"] += 1

                # Sort descending by confidence for standard AP matching
                if len(pr_s) > 0:
                    ord_idx = np.argsort(-pr_s)
                    pr_b, pr_s, pr_c = pr_b[ord_idx], pr_s[ord_idx], pr_c[ord_idx]
                correct = match_predictions(pr_b, pr_c, gt_b, gt_c, iouv)
                stats_tp.append(correct)
                stats_conf.append(pr_s)
                stats_pred_cls.append(pr_c)
                stats_target_cls.append(gt_c)

                # Fixed conf=0.25 stats
                m25 = pr_s >= 0.25
                for cid in range(NC):
                    c_gt = int(np.sum(gt_c == cid))
                    c_pr_mask = m25 & (pr_c == cid)
                    c_pr = int(np.sum(c_pr_mask))
                    pred_counts_025[cid] += c_pr
                    c_tp = int(np.sum(correct[c_pr_mask, 0]))
                    tp_025[cid] += c_tp
                    fp_025[cid] += c_pr - c_tp
                    fn_025[cid] += c_gt - c_tp
    else:
        for p in img_paths:
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            gt_b, gt_c = load_gt_xyxy(lbl_dir / p.with_suffix(".txt").name, w, h)
            for c in gt_c.tolist():
                gt_counts[c] += 1
            pr_b, pr_s, pr_c = predict_image_tiled(model, p, imgsz, conf, iou, device, max_det, tile_large=True)
            if v1_remap and len(pr_c) > 0:
                pr_c = np.array([V1_TO_MERGED[int(c)] for c in pr_c], dtype=np.int64)
                keep = batched_nms(torch.from_numpy(pr_b), torch.from_numpy(pr_s), torch.from_numpy(pr_c), iou_threshold=iou)[:max_det]
                idx_k = keep.numpy()
                pr_b, pr_s, pr_c = pr_b[idx_k], pr_s[idx_k], pr_c[idx_k]
            for thr in (0.001, 0.10, 0.25, 0.50):
                cnt_o = int(np.sum((pr_c == 6) & (pr_s >= thr)))
                other_preds_counts[f"conf>={thr:.3f}"] += cnt_o
                if cnt_o > 0:
                    other_imgs_counts[f"conf>={thr:.3f}"] += 1
            if len(pr_s) > 0:
                ord_idx = np.argsort(-pr_s)
                pr_b, pr_s, pr_c = pr_b[ord_idx], pr_s[ord_idx], pr_c[ord_idx]
            correct = match_predictions(pr_b, pr_c, gt_b, gt_c, iouv)
            stats_tp.append(correct)
            stats_conf.append(pr_s)
            stats_pred_cls.append(pr_c)
            stats_target_cls.append(gt_c)
            m25 = pr_s >= 0.25
            for cid in range(NC):
                c_gt = int(np.sum(gt_c == cid))
                c_pr_mask = m25 & (pr_c == cid)
                c_pr = int(np.sum(c_pr_mask))
                pred_counts_025[cid] += c_pr
                c_tp = int(np.sum(correct[c_pr_mask, 0]))
                tp_025[cid] += c_tp
                fp_025[cid] += c_pr - c_tp
                fn_025[cid] += c_gt - c_tp

    elapsed_s = time.perf_counter() - t0
    tp_all = np.concatenate(stats_tp, axis=0) if stats_tp else np.zeros((0, 10), dtype=bool)
    conf_all = np.concatenate(stats_conf, axis=0) if stats_conf else np.zeros((0,), dtype=np.float32)
    pcls_all = np.concatenate(stats_pred_cls, axis=0) if stats_pred_cls else np.zeros((0,), dtype=np.int64)
    tcls_all = np.concatenate(stats_target_cls, axis=0) if stats_target_cls else np.zeros((0,), dtype=np.int64)

    res_ap = ap_per_class(tp_all, conf_all, pcls_all, tcls_all, plot=False, names={i: n for i, n in enumerate(MERGED_CLASSES)})
    p_opt, r_opt, f1_opt, ap_mat, unique_cls = res_ap[2], res_ap[3], res_ap[4], res_ap[5], res_ap[6]
    # Note: ap_per_class returns (tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values)
    per_class = {}
    ap_by_cid = {}
    for row_i, cid_val in enumerate(unique_cls.tolist()):
        cid = int(cid_val)
        ap50 = float(ap_mat[row_i, 0])
        ap50_95 = float(ap_mat[row_i].mean())
        p_o = float(p_opt[row_i])
        r_o = float(r_opt[row_i])
        ap_by_cid[cid] = (p_o, r_o, ap50, ap50_95)

    for cid, cname in enumerate(MERGED_CLASSES):
        gt_n = int(gt_counts[cid])
        pr_n = int(pred_counts_025[cid])
        tp_n, fp_n, fn_n = int(tp_025[cid]), int(fp_025[cid]), int(fn_025[cid])
        p25 = tp_n / max(tp_n + fp_n, 1)
        r25 = tp_n / max(tp_n + fn_n, 1)
        p_o, r_o, ap50, ap50_95 = ap_by_cid.get(cid, (0.0, 0.0, 0.0, 0.0))
        not_in_v1 = v1_remap and cid in (4, 5)
        per_class[cname] = {
            "class_id": cid,
            "gt_boxes": gt_n,
            "preds_at_025": pr_n,
            "in_model_vocab": not not_in_v1,
            "precision_opt": None if (gt_n == 0 or not_in_v1) else round(p_o, 4),
            "recall_opt": None if (gt_n == 0 or not_in_v1) else round(r_o, 4),
            "mAP50": None if (gt_n == 0 or not_in_v1) else round(ap50, 4),
            "mAP50_95": None if (gt_n == 0 or not_in_v1) else round(ap50_95, 4),
            "P_at_025": None if (gt_n == 0 or not_in_v1) else round(p25, 4),
            "R_at_025": None if (gt_n == 0 or not_in_v1) else round(r25, 4),
            "TP_025": tp_n,
            "FP_025": fp_n,
            "FN_025": fn_n,
        }

    def macro_over(cids: list[int]) -> dict:
        valid = [per_class[MERGED_CLASSES[c]] for c in cids if per_class[MERGED_CLASSES[c]]["gt_boxes"] > 0]
        if not valid:
            return {"classes": [], "precision_opt": None, "recall_opt": None, "mAP50": None, "mAP50_95": None, "P_at_025": None, "R_at_025": None}
        # Treat missing V1 vocab classes as 0.0 when explicitly evaluating 0..5 macro
        vals = lambda k: [0.0 if v[k] is None else v[k] for v in valid]
        return {
            "classes": [v["class_id"] for v in valid],
            "precision_opt": round(float(np.mean(vals("precision_opt"))), 4),
            "recall_opt": round(float(np.mean(vals("recall_opt"))), 4),
            "mAP50": round(float(np.mean(vals("mAP50"))), 4),
            "mAP50_95": round(float(np.mean(vals("mAP50_95"))), 4),
            "P_at_025": round(float(np.mean(vals("P_at_025"))), 4),
            "R_at_025": round(float(np.mean(vals("R_at_025"))), 4),
        }

    out = {
        "weights": str(weights),
        "img_dir": str(img_dir),
        "images": len(img_paths),
        "total_gt_boxes": int(sum(gt_counts.values())),
        "imgsz": imgsz,
        "conf_eval": conf,
        "iou_nms": iou,
        "v1_remap": v1_remap,
        "tile_large": tile_large,
        "elapsed_sec": round(elapsed_s, 2),
        "fps": round(len(img_paths) / max(elapsed_s, 1e-6), 2),
        "macro_classes_0_to_5": macro_over([0, 1, 2, 3, 4, 5]),
        "macro_all_present_0_to_6": macro_over([0, 1, 2, 3, 4, 5, 6]),
        "macro_v1_covered_0_to_3": macro_over([0, 1, 2, 3]) if v1_remap else None,
        "class_6_other_preds": other_preds_counts,
        "class_6_other_images": other_imgs_counts,
        "per_class": per_class,
    }
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--img-dir", type=Path, required=True)
    ap.add_argument("--lbl-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--v1-remap", action="store_true")
    ap.add_argument("--tile-large", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    res = evaluate(
        weights=args.weights.resolve(),
        img_dir=args.img_dir.resolve(),
        lbl_dir=args.lbl_dir.resolve(),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        v1_remap=args.v1_remap,
        tile_large=args.tile_large,
        batch_size=args.batch_size,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}")
    print(f"  images={res['images']} | gt={res['total_gt_boxes']} | fps={res['fps']} | imgsz={res['imgsz']} | tiled={res['tile_large']}")
    print("  macro(0..5):", res["macro_classes_0_to_5"])
    if res["macro_v1_covered_0_to_3"] is not None:
        print("  macro(0..3 V1-covered):", res["macro_v1_covered_0_to_3"])
    print("  macro(0..6 present):", res["macro_all_present_0_to_6"])
    print("  class_6 (other) preds:", res["class_6_other_preds"], "| imgs:", res["class_6_other_images"])
    for cn, st in res["per_class"].items():
        print(f"    {st['class_id']}:{cn:17s} gt={st['gt_boxes']:4d} p@025={st['preds_at_025']:4d} | mAP50={str(st['mAP50']):>6s} mAP50-95={str(st['mAP50_95']):>6s} P={str(st['precision_opt']):>6s} R={str(st['recall_opt']):>6s} | P25={str(st['P_at_025']):>6s} R25={str(st['R_at_025']):>6s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
