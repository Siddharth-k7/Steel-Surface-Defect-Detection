"""Phase 4: Evaluate Exp B YOLO26s on all 10 scrolling line-scan videos.

Computes:
  - Per-video and overall frame-level Precision, Recall, F1 (at conf=0.25, IoU>=0.50)
  - Per-video and overall per-class mAP50 and mAP50-95 (official Ultralytics ap_per_class)
  - End-to-end and inference-only FPS
  - Clean-background false-positive box counts (v09, v10)
  - Optional lightweight IoU tracking counts (unique defect tracks vs raw frame detections)
Saves:
  - Annotated MP4s (predictions = orange/cyan, GT = green) under `v2_strip/video_outputs/`
  - Per-video JSON reports
  - Summary CSV and Markdown table (`video_benchmark_summary.{csv,md}`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
DEFAULT_WEIGHTS = V2_ROOT / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
VIDEOS_MANIFEST = V2_ROOT / "videos" / "videos_manifest.json"
OUT_ROOT = V2_ROOT / "video_outputs"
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


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-6)


def match_frame(pr_b: np.ndarray, pr_c: np.ndarray, gt_b: np.ndarray, gt_c: np.ndarray, iouv: np.ndarray) -> np.ndarray:
    correct = np.zeros((len(pr_b), len(iouv)), dtype=bool)
    if len(pr_b) == 0 or len(gt_b) == 0:
        return correct
    iou = box_iou_matrix(gt_b, pr_b)
    cc = gt_c[:, None] == pr_c[None, :]
    for k, thr in enumerate(iouv):
        ms = np.nonzero((iou >= thr) & cc)
        if ms[0].size == 0:
            continue
        vals = iou[ms[0], ms[1]]
        order = np.argsort(-vals)
        ug, up = set(), set()
        for gi, pi in zip(ms[0][order].tolist(), ms[1][order].tolist()):
            if gi not in ug and pi not in up:
                ug.add(gi)
                up.add(pi)
                correct[pi, k] = True
    return correct


def compute_ap_summary(tp_list, conf_list, pcls_list, tcls_list) -> dict:
    tp_all = np.concatenate(tp_list, axis=0) if tp_list else np.zeros((0, 10), dtype=bool)
    cf_all = np.concatenate(conf_list, axis=0) if conf_list else np.zeros((0,), dtype=np.float32)
    pc_all = np.concatenate(pcls_list, axis=0) if pcls_list else np.zeros((0,), dtype=np.int64)
    tc_all = np.concatenate(tcls_list, axis=0) if tcls_list else np.zeros((0,), dtype=np.int64)
    if len(tc_all) == 0:
        return {"present_mAP50": None, "present_mAP50_95": None, "per_class": {}}
    res = ap_per_class(tp_all, cf_all, pc_all, tc_all, plot=False, names={i: n for i, n in enumerate(MERGED_CLASSES)})
    p_opt, r_opt, ap_mat, u_cls = res[2], res[3], res[5], res[6]
    per_cls = {}
    for row_i, cid in enumerate(u_cls.tolist()):
        c = int(cid)
        per_cls[MERGED_CLASSES[c]] = {
            "P_opt": round(float(p_opt[row_i]), 4),
            "R_opt": round(float(r_opt[row_i]), 4),
            "mAP50": round(float(ap_mat[row_i, 0]), 4),
            "mAP50_95": round(float(ap_mat[row_i].mean()), 4),
        }
    return {
        "present_mAP50": round(float(np.mean([v["mAP50"] for v in per_cls.values()])), 4),
        "present_mAP50_95": round(float(np.mean([v["mAP50_95"] for v in per_cls.values()])), 4),
        "per_class": per_cls,
    }


class SimpleIoUTracker:
    def __init__(self, iou_thr: float = 0.20, max_age: int = 4) -> None:
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    def update(self, boxes: np.ndarray, cls_ids: np.ndarray, confs: np.ndarray, fidx: int) -> list[int]:
        tids = []
        used = set()
        order = np.argsort(-confs) if len(confs) else []
        assigned = {}
        for idx in order:
            b = boxes[idx : idx + 1]
            c = int(cls_ids[idx])
            best_t, best_i = -1, 0.0
            for tid, tr in self.tracks.items():
                if tid in used or tr["cid"] != c or fidx - tr["last"] > self.max_age:
                    continue
                iv = float(box_iou_matrix(b, tr["box"][None, :])[0, 0])
                if iv >= self.iou_thr and iv > best_i:
                    best_i, best_t = iv, tid
            if best_t == -1:
                best_t = self.next_id
                self.next_id += 1
                self.tracks[best_t] = {"cid": c, "box": boxes[idx].copy(), "last": fidx, "hits": 1}
            else:
                self.tracks[best_t]["box"] = boxes[idx].copy()
                self.tracks[best_t]["last"] = fidx
                self.tracks[best_t]["hits"] += 1
            used.add(best_t)
            assigned[int(idx)] = best_t
        for i in range(len(boxes)):
            tids.append(assigned[i])
        return tids


def draw_frame_overlay(frame: np.ndarray, gt_b, gt_c, pr_b, pr_c, pr_s, pr_tids, info: dict) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    # Ground Truth: crisp green boxes (drawn first)
    for b, c in zip(gt_b, gt_c):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (50, 225, 65), 2)
        cv2.putText(canvas, f"GT:{MERGED_CLASSES[int(c)][:6]}", (x1, min(h - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (50, 225, 65), 1, cv2.LINE_AA)
    # Predictions: bright orange/amber boxes
    for i, (b, c, s) in enumerate(zip(pr_b, pr_c, pr_s)):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
        tprefix = f"#{pr_tids[i]} " if pr_tids else ""
        lbl = f"{tprefix}{MERGED_CLASSES[int(c)][:6]} {s:.2f}"
        cv2.putText(canvas, lbl, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 195, 255), 1, cv2.LINE_AA)

    hdr_h = 46
    out = np.full((h + hdr_h, max(w, 400), 3), (24, 28, 34), dtype=np.uint8)
    out[hdr_h : hdr_h + h, :w] = canvas
    l1 = f"{info['id']} | F {info['f']+1}/{info['n']} | spd={info['spd']} blur={info['blur']} a={info['alpha']:.2f}"
    l2 = f"GT(green)={len(gt_b)} | Pred(orange)={len(pr_b)} | FPS={info['fps']:.1f}"
    cv2.putText(out, l1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(out, l2, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (125, 240, 165), 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf-op", type=float, default=0.25)
    ap.add_argument("--iou-nms", type=float, default=0.60)
    ap.add_argument("--device", default="0")
    ap.add_argument("--track", action="store_true", help="Include optional IoU tracking counts.")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(VIDEOS_MANIFEST.read_text(encoding="utf-8"))
    model = YOLO(str(args.weights.resolve()))
    iouv = np.linspace(0.50, 0.95, 10, dtype=np.float32)

    all_tp, all_cf, all_pc, all_tc = [], [], [], []
    all_tp25 = all_fp25 = all_fn25 = 0
    all_cls_tp25, all_cls_fp25, all_cls_fn25 = Counter(), Counter(), Counter()
    video_rows = []
    full_reports = []

    for vmeta in manifest["videos"]:
        vid_id = vmeta["video_id"]
        gt_data = json.loads(Path(vmeta["gt_json_path"]).read_text(encoding="utf-8"))
        mp4_in = Path(vmeta["mp4_path"])
        mp4_out = OUT_ROOT / f"{vid_id}_annotated.mp4"
        cap = cv2.VideoCapture(str(mp4_in))
        fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        writer = None

        v_tp, v_cf, v_pc, v_tc = [], [], [], []
        tp25 = fp25 = fn25 = 0
        raw_preds_25 = 0
        tracker = SimpleIoUTracker() if args.track else None
        infer_sec = 0.0
        t_wall0 = time.perf_counter()

        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gt_list = gt_data["frames"][fidx]["gt_boxes"]
            if gt_list:
                gt_b = np.array([g["xyxy"] for g in gt_list], dtype=np.float32)
                gt_c = np.array([g["class_id"] for g in gt_list], dtype=np.int64)
            else:
                gt_b = np.zeros((0, 4), dtype=np.float32)
                gt_c = np.zeros((0,), dtype=np.int64)

            ti0 = time.perf_counter()
            res = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=0.001,
                iou=args.iou_nms,
                max_det=300,
                device=args.device,
                verbose=False,
            )[0]
            infer_sec += time.perf_counter() - ti0

            if res.boxes is not None and len(res.boxes) > 0:
                pr_b = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                pr_s = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                pr_c = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
                ord_i = np.argsort(-pr_s)
                pr_b, pr_s, pr_c = pr_b[ord_i], pr_s[ord_i], pr_c[ord_i]
            else:
                pr_b = np.zeros((0, 4), dtype=np.float32)
                pr_s = np.zeros((0,), dtype=np.float32)
                pr_c = np.zeros((0,), dtype=np.int64)

            corr = match_frame(pr_b, pr_c, gt_b, gt_c, iouv)
            v_tp.append(corr)
            v_cf.append(pr_s)
            v_pc.append(pr_c)
            v_tc.append(gt_c)
            all_tp.append(corr)
            all_cf.append(pr_s)
            all_pc.append(pr_c)
            all_tc.append(gt_c)

            m25 = pr_s >= args.conf_op
            op_b, op_s, op_c = pr_b[m25], pr_s[m25], pr_c[m25]
            raw_preds_25 += len(op_b)
            for cid in range(NC):
                cg = int(np.sum(gt_c == cid))
                cm = m25 & (pr_c == cid)
                cp = int(np.sum(cm))
                ctp = int(np.sum(corr[cm, 0]))
                tp25 += ctp
                fp25 += cp - ctp
                fn25 += cg - ctp
                all_cls_tp25[cid] += ctp
                all_cls_fp25[cid] += cp - ctp
                all_cls_fn25[cid] += cg - ctp

            tids = tracker.update(op_b, op_c, op_s, fidx) if tracker is not None else []
            live_fps = (fidx + 1) / max(time.perf_counter() - t_wall0, 1e-6)
            ann = draw_frame_overlay(
                frame, gt_b, gt_c, op_b, op_c, op_s, tids,
                {"id": vid_id, "f": fidx, "n": vmeta["num_frames"], "spd": vmeta["speed_px_per_frame"], "blur": vmeta["motion_blur_k"], "alpha": vmeta["brightness_alpha"], "fps": live_fps},
            )
            if writer is None:
                writer = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (ann.shape[1], ann.shape[0]))
            writer.write(ann)
            fidx += 1

        cap.release()
        if writer is not None:
            writer.release()

        wall_sec = max(time.perf_counter() - t_wall0, 1e-6)
        all_tp25 += tp25
        all_fp25 += fp25
        all_fn25 += fn25
        prec = tp25 / max(tp25 + fp25, 1) if not vmeta["is_clean_fp_check"] else None
        rec = tp25 / max(tp25 + fn25, 1) if not vmeta["is_clean_fp_check"] else None
        ap_sum = compute_ap_summary(v_tp, v_cf, v_pc, v_tc)
        uniq_tracks = len(tracker.tracks) if tracker is not None else None
        row = {
            "video_id": vid_id,
            "dir": vmeta["direction"],
            "window": f"{vmeta['window_size'][0]}x{vmeta['window_size'][1]}",
            "speed": vmeta["speed_px_per_frame"],
            "alpha_beta": f"{vmeta['brightness_alpha']:.2f}/{vmeta['brightness_beta']:+d}",
            "blur_k": vmeta["motion_blur_k"],
            "clean_fp_check": vmeta["is_clean_fp_check"],
            "frames": fidx,
            "gt_boxes": int(tp25 + fn25),
            "pred_boxes_025": raw_preds_25,
            "TP_025": tp25,
            "FP_025": fp25,
            "FN_025": fn25,
            "P_025": round(prec, 4) if prec is not None else "N/A (clean)",
            "R_025": round(rec, 4) if rec is not None else "N/A (clean)",
            "mAP50": ap_sum["present_mAP50"] if ap_sum["present_mAP50"] is not None else "N/A (clean)",
            "mAP50_95": ap_sum["present_mAP50_95"] if ap_sum["present_mAP50_95"] is not None else "N/A (clean)",
            "infer_fps": round(fidx / max(infer_sec, 1e-6), 2),
            "e2e_fps": round(fidx / wall_sec, 2),
            "unique_pred_tracks": uniq_tracks if uniq_tracks is not None else "off",
        }
        video_rows.append(row)
        rep = {"summary": row, "ap_per_class": ap_sum["per_class"], "output_mp4": str(mp4_out)}
        (OUT_ROOT / f"{vid_id}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        full_reports.append(rep)
        print(f"[{vid_id:24s}] F={fidx:3d} GT={row['gt_boxes']:4d} P@25={str(row['P_025']):>6s} R@25={str(row['R_025']):>6s} FP={fp25:3d} mAP50={str(row['mAP50']):>6s} inferFPS={row['infer_fps']:5.1f} e2eFPS={row['e2e_fps']:4.1f} tracks={row['unique_pred_tracks']}")

    # Aggregate across all 8 defect videos & per-class metrics
    overall_ap = compute_ap_summary(all_tp, all_cf, all_pc, all_tc)
    per_cls_op = {}
    for cid, cname in enumerate(MERGED_CLASSES):
        tp, fp, fn = all_cls_tp25[cid], all_cls_fp25[cid], all_cls_fn25[cid]
        if tp + fn == 0 and fp == 0:
            continue
        p = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        per_cls_op[cname] = {
            "TP": tp, "FP": fp, "FN": fn,
            "P_025": round(p, 4), "R_025": round(rc, 4),
            "mAP50": overall_ap["per_class"].get(cname, {}).get("mAP50"),
            "mAP50_95": overall_ap["per_class"].get(cname, {}).get("mAP50_95"),
        }

    # Save CSV
    csv_path = OUT_ROOT / "video_benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(video_rows[0].keys()))
        w.writeheader()
        w.writerows(video_rows)

    # Save Markdown table
    md_lines = [
        "| Video | Dir | Win | Spd | α/β | Blur | Frames | GT | Pred@0.25 | TP | FP | FN | P@0.25 | R@0.25 | mAP50 | mAP50-95 | Infer FPS | E2E FPS | Tracks |",
        "| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in video_rows:
        md_lines.append(
            f"| `{r['video_id']}` | {r['dir']} | {r['window']} | {r['speed']} | {r['alpha_beta']} | {r['blur_k']} | "
            f"{r['frames']} | {r['gt_boxes']} | {r['pred_boxes_025']} | {r['TP_025']} | {r['FP_025']} | {r['FN_025']} | "
            f"{r['P_025']} | {r['R_025']} | {r['mAP50']} | {r['mAP50_95']} | {r['infer_fps']} | {r['e2e_fps']} | {r['unique_pred_tracks']} |"
        )
    md_lines.append("")
    md_lines.append("### Overall Frame-Level Per-Class Metrics (All 10 Videos)")
    md_lines.append("| Class | TP | FP | FN | P@0.25 | R@0.25 | mAP50 | mAP50-95 |")
    md_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cname, st in per_cls_op.items():
        md_lines.append(f"| `{cname}` | {st['TP']} | {st['FP']} | {st['FN']} | {st['P_025']} | {st['R_025']} | {st['mAP50']} | {st['mAP50_95']} |")
    (OUT_ROOT / "video_benchmark_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Save aggregate JSON
    agg_p = all_tp25 / max(all_tp25 + all_fp25, 1)
    agg_r = all_tp25 / max(all_tp25 + all_fn25, 1)
    agg = {
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "conf_op": args.conf_op,
        "iou_nms": args.iou_nms,
        "overall_all10_TP": all_tp25,
        "overall_all10_FP": all_fp25,
        "overall_all10_FN": all_fn25,
        "overall_all10_P_025": round(agg_p, 4),
        "overall_all10_R_025": round(agg_r, 4),
        "overall_all10_mAP50": overall_ap["present_mAP50"],
        "overall_all10_mAP50_95": overall_ap["present_mAP50_95"],
        "per_class": per_cls_op,
        "videos": video_rows,
    }
    (OUT_ROOT / "video_benchmark_aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\nOVERALL (all 10 videos):", f"P@0.25={agg['overall_all10_P_025']} R@0.25={agg['overall_all10_R_025']} mAP50={agg['overall_all10_mAP50']} mAP50-95={agg['overall_all10_mAP50_95']} TP={all_tp25} FP={all_fp25} FN={all_fn25}")
    print("PER-CLASS:", json.dumps(per_cls_op, indent=2))
    print("Saved summaries to ->", OUT_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
