"""One-time unbiased evaluation of the selected champion model on the held-out test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    """Parse CLI options for final held-out test evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate final selected model on held-out test split (run ONCE).")
    parser.add_argument("--weights", type=Path, required=True, help="Path to final selected champion checkpoint (.pt).")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "neu_det_yolo_multilabel" / "data.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments" / "final_test_evaluation")
    parser.add_argument("--conf", type=float, default=0.20, help="Operating confidence threshold chosen on val.")
    parser.add_argument("--iou", type=float, default=0.40, help="Operating NMS IoU chosen on val.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    return parser.parse_args()


def box_iou(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)))
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    a1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    a2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-9)


def main() -> int:
    """Run final unbiased test-split evaluation."""
    args = parse_args()
    wpath = args.weights if args.weights.is_absolute() else (REPO_ROOT / args.weights).resolve()
    if not wpath.exists():
        raise FileNotFoundError(f"Champion weights not found: {wpath}")

    data_info = check_det_dataset(str(args.data))
    test_img_dir = Path(data_info["test"]).resolve()
    test_lbl_dir = test_img_dir.parent.parent / "labels" / test_img_dir.name
    assert "test" in test_img_dir.parts

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(wpath))
    is_end2end = bool(getattr(model.model, "end2end", False))

    m = model.val(
        data=str(args.data),
        split="test",
        imgsz=args.imgsz,
        conf=0.001,
        iou=0.70,
        batch=8,
        device=args.device,
        workers=0,
        plots=True,
        save=False,
        project=str(args.out_dir),
        name="ultralytics_test_iou_0.70",
        exist_ok=True,
        verbose=False,
    )

    test_imgs = sorted(p for p in test_img_dir.iterdir() if p.is_file())
    gts: dict[str, np.ndarray] = {}
    for img_p in test_imgs:
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        rows = []
        for line in (test_lbl_dir / f"{img_p.stem}.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c, xc, yc, bw, bh = map(float, line.split())
            rows.append([int(c), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
        gts[img_p.name] = np.array(rows, dtype=float) if rows else np.zeros((0, 5))

    preds_map: dict[str, np.ndarray] = {}
    for i in range(0, len(test_imgs), 16):
        batch = [str(p) for p in test_imgs[i : i + 16]]
        res_list = model.predict(batch, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False, save=False)
        for img_p, res in zip(test_imgs[i : i + 16], res_list):
            if len(res.boxes):
                preds_map[img_p.name] = np.column_stack(
                    [res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.xyxy.cpu().numpy()]
                )
            else:
                preds_map[img_p.name] = np.zeros((0, 6))

    names = model.names
    per_class_op = {}
    tot_tp = tot_fp = tot_fn = 0
    for cid in sorted(names):
        tp = fp = fn = 0
        for img_p in test_imgs:
            iname = img_p.name
            gt_c = gts[iname][gts[iname][:, 0] == cid][:, 1:]
            pb_c = preds_map[iname][preds_map[iname][:, 0] == cid]
            if len(pb_c):
                pb_c = pb_c[np.argsort(-pb_c[:, 1])]
            used: set[int] = set()
            ious = box_iou(pb_c[:, 2:] if len(pb_c) else np.zeros((0, 4)), gt_c)
            for pi in range(len(pb_c)):
                bi, best = -1, 0.0
                for gi in range(len(gt_c)):
                    if gi not in used and ious[pi, gi] > best:
                        best, bi = ious[pi, gi], gi
                if best >= 0.50:
                    tp += 1
                    used.add(bi)
                else:
                    fp += 1
            fn += len(gt_c) - len(used)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        p_ap, r_ap, ap50, ap = m.box.class_result(cid)
        per_class_op[names[cid]] = {
            "ap_precision": round(float(p_ap), 4),
            "ap_recall": round(float(r_ap), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
            "op_tp": tp,
            "op_fp": fp,
            "op_fn": fn,
            "op_precision": round(p, 4),
            "op_recall": round(r, 4),
            "op_f1": round(f1, 4),
        }

    mp = tot_tp / max(tot_tp + tot_fp, 1)
    mr = tot_tp / max(tot_tp + tot_fn, 1)
    mf1 = 2 * mp * mr / max(mp + mr, 1e-12)

    report = {
        "weights": str(wpath),
        "split": "test",
        "images": len(test_imgs),
        "end2end": is_end2end,
        "standard_val_iou_0.70": {
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "mAP50": round(float(m.box.map50), 4),
            "mAP50_95": round(float(m.box.map), 4),
        },
        "operating_point": {
            "conf": args.conf,
            "nms_iou": args.iou,
            "eval_match_iou": 0.50,
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1": round(mf1, 4),
        },
        "per_class": per_class_op,
    }

    with (args.out_dir / "final_test_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    csv_rows = [{"class": cname, **vals} for cname, vals in per_class_op.items()]
    with (args.out_dir / "final_test_per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("=== FINAL HELD-OUT TEST REPORT ===")
    print(f"Weights: {wpath}")
    print(
        f"Test Standard (conf=0.001, iou=0.70): P={m.box.mp:.4f}, R={m.box.mr:.4f}, "
        f"mAP50={m.box.map50:.4f}, mAP50-95={m.box.map:.4f}"
    )
    print(
        f"Test Operating (conf={args.conf:.2f}, iou={args.iou:.2f}): TP={tot_tp}, FP={tot_fp}, FN={tot_fn}, "
        f"P={mp:.4f}, R={mr:.4f}, F1={mf1:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
