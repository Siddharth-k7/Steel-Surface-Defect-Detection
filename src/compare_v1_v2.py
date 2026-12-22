"""Compare V1 and V2 YOLO11n checkpoints strictly on the validation split."""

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

CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 90, 60),
    1: (0, 175, 255),
    2: (220, 40, 200),
    3: (0, 215, 225),
    4: (255, 170, 0),
    5: (170, 95, 255),
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for V1 vs V2 validation comparison."""
    parser = argparse.ArgumentParser(description="Compare V1 and V2 steel defect detectors on validation split only.")
    parser.add_argument("--v1-weights", type=Path, default=REPO_ROOT / "steel_defect_best.pt")
    parser.add_argument("--v2-weights", type=Path, default=REPO_ROOT / "experiments" / "yolo11n_v2" / "weights" / "best.pt")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "neu_det_yolo_multilabel" / "data.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments" / "v1_vs_v2_comparison")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--op-conf", type=float, default=0.20)
    parser.add_argument("--op-iou", type=float, default=0.40)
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


def run_standard_val(model: YOLO, data_yaml: Path, out_dir: Path, run_name: str, iou: float, imgsz: int, device: str) -> dict:
    """Run Ultralytics validation strictly on split='val' with conf=0.001."""
    m = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        conf=0.001,
        iou=iou,
        batch=8,
        device=device,
        workers=0,
        plots=True,
        save=False,
        project=str(out_dir),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )
    names = model.names
    per_class = {}
    for cid in sorted(names):
        p, r, ap50, ap = m.box.class_result(cid)
        per_class[names[cid]] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }
    return {
        "nms_iou": iou,
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "per_class": per_class,
        "save_dir": str(m.save_dir),
    }


def load_val_gts(val_img_dir: Path, val_lbl_dir: Path) -> tuple[list[Path], dict[str, np.ndarray]]:
    """Load ground-truth boxes for all validation images."""
    val_imgs = sorted(val_img_dir.glob("*"))
    gts = {}
    for img_p in val_imgs:
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        rows = []
        for l in (val_lbl_dir / f"{img_p.stem}.txt").read_text().splitlines():
            if not l.strip():
                continue
            c, xc, yc, bw, bh = map(float, l.split())
            rows.append([int(c), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
        gts[img_p.name] = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
    return val_imgs, gts


def run_operating_point_eval(
    model: YOLO,
    val_imgs: list[Path],
    gts: dict[str, np.ndarray],
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate greedy 1-to-1 TP/FP/FN/P/R/F1 at eval_match_iou=0.50."""
    preds_map: dict[str, np.ndarray] = {}
    for i in range(0, len(val_imgs), 16):
        batch = [str(p) for p in val_imgs[i : i + 16]]
        res_list = model.predict(batch, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False, save=False)
        for img_p, res in zip(val_imgs[i : i + 16], res_list):
            if len(res.boxes):
                preds_map[img_p.name] = np.column_stack(
                    [res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.xyxy.cpu().numpy()]
                )
            else:
                preds_map[img_p.name] = np.zeros((0, 6))

    names = model.names
    per_class = {}
    tot_tp = tot_fp = tot_fn = 0
    for cid in sorted(names):
        tp = fp = fn = 0
        for img_p in val_imgs:
            iname = img_p.name
            gt_c = gts[iname][gts[iname][:, 0] == cid][:, 1:]
            pb_c = preds_map[iname][preds_map[iname][:, 0] == cid]
            if len(pb_c):
                pb_c = pb_c[np.argsort(-pb_c[:, 1])]
            used = set()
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
        per_class[names[cid]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    mp = tot_tp / max(tot_tp + tot_fp, 1)
    mr = tot_tp / max(tot_tp + tot_fn, 1)
    mf1 = 2 * mp * mr / max(mp + mr, 1e-12)
    return {
        "conf": conf,
        "nms_iou": iou,
        "eval_match_iou": 0.50,
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1": round(mf1, 4),
        "per_class": per_class,
    }, preds_map


def draw_panel_tile(raw_bgr: np.ndarray, boxes_xyxy, labels: list[str], colors: list[tuple[int, int, int]], title: str, is_gt: bool = False) -> np.ndarray:
    """Draw clean upscaled comparison tile."""
    canvas = cv2.resize(raw_bgr, (360, 360), interpolation=cv2.INTER_NEAREST)
    sx, sy = 360 / raw_bgr.shape[1], 360 / raw_bgr.shape[0]
    for box, lbl, col in zip(boxes_xyxy, labels, colors):
        x1, y1, x2, y2 = int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)), int(round(box[3] * sy))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 4, th + 6)
        cv2.rectangle(canvas, (x1, ty - th - 4), (min(x1 + tw + 4, 359), ty + 2), col, -1)
        cv2.putText(canvas, lbl, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0) if is_gt else (255, 255, 255), 1, cv2.LINE_AA)
    tile = np.full((392, 360, 3), 26, dtype=np.uint8)
    cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    tile[32:, :] = canvas
    return tile


def generate_visual_comparisons(
    val_img_dir: Path,
    gts: dict[str, np.ndarray],
    v1_preds: dict[str, np.ndarray],
    v2_preds: dict[str, np.ndarray],
    names: dict[int, str],
    out_dir: Path,
) -> list[str]:
    """Generate GT | V1 | V2 visual panels across weak & representative validation images."""
    sample_names = [
        "crazing_190.jpg",
        "crazing_30.jpg",
        "crazing_20.jpg",
        "crazing_124.jpg",
        "rolled-in_scale_101.jpg",
        "rolled-in_scale_255.jpg",
        "rolled-in_scale_167.jpg",
        "rolled-in_scale_284.jpg",
        "inclusion_24.jpg",
        "patches_290.jpg",
        "pitted_surface_156.jpg",
        "scratches_273.jpg",
    ]
    panels_dir = out_dir / "visual_panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    divider = np.full((392, 6, 3), 230, dtype=np.uint8)
    for iname in sample_names:
        img_p = val_img_dir / iname
        if not img_p.exists():
            continue
        raw = cv2.imread(str(img_p))
        gt = gts[iname]
        p_v1 = v1_preds[iname]
        p_v2 = v2_preds[iname]
        t_gt = draw_panel_tile(raw, gt[:, 1:] if len(gt) else [], [names[int(r[0])] for r in gt], [(50, 230, 50)] * len(gt), f"GT ({len(gt)})", is_gt=True)
        t_v1 = draw_panel_tile(raw, p_v1[:, 2:] if len(p_v1) else [], [f"{names[int(r[0])]} {r[1]:.2f}" for r in p_v1], [CLASS_COLORS_BGR[int(r[0])] for r in p_v1], f"V1 ({len(p_v1)})")
        t_v2 = draw_panel_tile(raw, p_v2[:, 2:] if len(p_v2) else [], [f"{names[int(r[0])]} {r[1]:.2f}" for r in p_v2], [CLASS_COLORS_BGR[int(r[0])] for r in p_v2], f"V2 ({len(p_v2)})")
        out_p = panels_dir / f"{img_p.stem}_v1_vs_v2.jpg"
        cv2.imwrite(str(out_p), np.hstack([t_gt, divider, t_v1, divider, t_v2]))
        saved.append(str(out_p))
    return saved


def main() -> int:
    """Compare V1 vs V2 strictly on split='val' and select the better checkpoint."""
    args = parse_args()
    data_info = check_det_dataset(str(args.data))
    val_img_dir = Path(data_info["val"]).resolve()
    val_lbl_dir = val_img_dir.parent.parent / "labels" / val_img_dir.name
    assert "val" in val_img_dir.parts and "test" not in val_img_dir.parts

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m1 = YOLO(str(args.v1_weights))
    m2 = YOLO(str(args.v2_weights))

    results = {"v1_weights": str(args.v1_weights), "v2_weights": str(args.v2_weights), "val_ap": {}, "operating_point": {}}
    for iou in (0.70, 0.50, 0.40):
        results["val_ap"][f"v1_iou_{iou:.2f}"] = run_standard_val(m1, args.data, args.out_dir, f"v1_val_iou_{iou:.2f}", iou, args.imgsz, args.device)
        results["val_ap"][f"v2_iou_{iou:.2f}"] = run_standard_val(m2, args.data, args.out_dir, f"v2_val_iou_{iou:.2f}", iou, args.imgsz, args.device)

    val_imgs, gts = load_val_gts(val_img_dir, val_lbl_dir)
    v1_op, v1_preds = run_operating_point_eval(m1, val_imgs, gts, args.op_conf, args.op_iou, args.imgsz, args.device)
    v2_op, v2_preds = run_operating_point_eval(m2, val_imgs, gts, args.op_conf, args.op_iou, args.imgsz, args.device)
    results["operating_point"] = {"v1": v1_op, "v2": v2_op}
    results["visual_panels"] = generate_visual_comparisons(val_img_dir, gts, v1_preds, v2_preds, m2.names, args.out_dir)

    # Select winner primarily on mAP50-95 (at standard iou=0.70), then mAP50 & operating F1
    v1_map95 = results["val_ap"]["v1_iou_0.70"]["mAP50_95"]
    v2_map95 = results["val_ap"]["v2_iou_0.70"]["mAP50_95"]
    winner = "v2" if v2_map95 > v1_map95 else ("v1" if v1_map95 > v2_map95 else ("v2" if v2_op["f1"] >= v1_op["f1"] else "v1"))
    results["selected_model"] = winner
    results["selected_weights"] = str(args.v2_weights if winner == "v2" else args.v1_weights)

    with (args.out_dir / "v1_vs_v2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_rows = []
    for key, val in results["val_ap"].items():
        model_tag = "V1" if key.startswith("v1") else "V2"
        csv_rows.append({"model": model_tag, "nms_iou": val["nms_iou"], "class": "all", "precision": val["precision"], "recall": val["recall"], "mAP50": val["mAP50"], "mAP50_95": val["mAP50_95"]})
        for cname, cvals in val["per_class"].items():
            csv_rows.append({"model": model_tag, "nms_iou": val["nms_iou"], "class": cname, **cvals})
    with (args.out_dir / "v1_vs_v2_val_ap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n=== V1 vs V2 VALIDATION AP SUMMARY ===")
    for tag in ("0.70", "0.50", "0.40"):
        a1 = results["val_ap"][f"v1_iou_{tag}"]
        a2 = results["val_ap"][f"v2_iou_{tag}"]
        print(f"iou={tag} | V1: P={a1['precision']:.4f} R={a1['recall']:.4f} mAP50={a1['mAP50']:.4f} mAP50-95={a1['mAP50_95']:.4f} | "
              f"V2: P={a2['precision']:.4f} R={a2['recall']:.4f} mAP50={a2['mAP50']:.4f} mAP50-95={a2['mAP50_95']:.4f}")
    print(f"Operating (conf={args.op_conf:.2f}, iou={args.op_iou:.2f}) | V1 F1={v1_op['f1']:.4f} (TP={v1_op['tp']}, FP={v1_op['fp']}, FN={v1_op['fn']}) | "
          f"V2 F1={v2_op['f1']:.4f} (TP={v2_op['tp']}, FP={v2_op['fp']}, FN={v2_op['fn']})")
    print(f"SELECTED MODEL: {winner.upper()} -> {results['selected_weights']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
