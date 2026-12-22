"""Official Ultralytics `.val()` evaluator + class-6 (other) prediction counter on CR7.

Using Ultralytics DetectionValidator ensures standard `multi_label=True`, `rect=True`,
exact LetterBox preprocessing, and published mAP50 / mAP50-95 / P / R semantics.
Also reports operational `class 6 (other)` prediction counts via `.predict()` at
conf >= 0.001 / 0.10 / 0.25 / 0.50 (strictly read-only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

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


def count_other_preds(
    model: YOLO,
    img_dir: Path,
    imgsz: int,
    device: str,
    batch_size: int = 32,
) -> tuple[dict[str, int], dict[str, int]]:
    img_paths = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    preds = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    imgs = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    for s in range(0, len(img_paths), batch_size):
        chunk = img_paths[s : s + batch_size]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=0.001,
            iou=0.60,
            max_det=300,
            device=device,
            verbose=False,
        )
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                continue
            cls_a = res.boxes.cls.detach().cpu().numpy()
            cnf_a = res.boxes.conf.detach().cpu().numpy()
            for thr in (0.001, 0.10, 0.25, 0.50):
                n_o = int(np.sum((cls_a == 6) & (cnf_a >= thr)))
                preds[f"conf>={thr:.3f}"] += n_o
                if n_o > 0:
                    imgs[f"conf>={thr:.3f}"] += 1
    return preds, imgs


def eval_split(model: YOLO, data_yaml: Path, split: str, imgsz: int, batch: int, device: str, count_other: bool) -> dict:
    r = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=False,
        verbose=False,
    )
    names = r.names
    ap50 = r.box.ap50.tolist()
    ap = r.box.ap.tolist()
    p = r.box.p.tolist()
    rc = r.box.r.tolist()
    present_cids = r.box.ap_class_index.tolist()
    per_cls = {}
    for idx, cid in enumerate(present_cids):
        cid_i = int(cid)
        per_cls[MERGED_CLASSES[cid_i]] = {
            "class_id": cid_i,
            "P": round(float(p[idx]), 4),
            "R": round(float(rc[idx]), 4),
            "mAP50": round(float(ap50[idx]), 4),
            "mAP50_95": round(float(ap[idx]), 4),
        }
    c05 = [per_cls[MERGED_CLASSES[c]] for c in range(6) if MERGED_CLASSES[c] in per_cls]
    macro_05 = {
        k: round(float(np.mean([v[k] for v in c05])), 4) if c05 else None
        for k in ("P", "R", "mAP50", "mAP50_95")
    }
    res = {
        "data_yaml": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "all_present_P": round(float(r.box.mp), 4),
        "all_present_R": round(float(r.box.mr), 4),
        "all_present_mAP50": round(float(r.box.map50), 4),
        "all_present_mAP50_95": round(float(r.box.map), 4),
        "macro_0_to_5": macro_05,
        "per_class": per_cls,
    }
    if count_other:
        import yaml

        dy = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        img_dir = Path(dy["path"]) / dy[split]
        preds_o, imgs_o = count_other_preds(model, img_dir, imgsz, device)
        res["class_6_other_preds"] = preds_o
        res["class_6_other_images"] = imgs_o
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--mode", choices=["exp_a", "exp_b"], required=True)
    args = ap.parse_args()

    model = YOLO(str(args.weights.resolve()))
    results = {}
    if args.mode == "exp_a":
        jobs = [
            ("val", V2_ROOT / "datasets/exp_a_zero_shot_cr7/data.yaml", "val", False),
            ("test_cr7_subset", V2_ROOT / "datasets/exp_a_zero_shot_cr7/data_cr7_subset.yaml", "test", True),
            ("test_cr7_full", V2_ROOT / "datasets/exp_a_zero_shot_cr7/data.yaml", "test", True),
        ]
    else:
        val_cr7_yml = V2_ROOT / "datasets/exp_b_with_cr7_train/data_val_cr7.yaml"
        if not val_cr7_yml.exists():
            import yaml

            base = yaml.safe_load((V2_ROOT / "datasets/exp_b_with_cr7_train/data.yaml").read_text(encoding="utf-8"))
            base["val"] = "images/val_cr7_only"
            val_cr7_yml.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        jobs = [
            ("val_combined", V2_ROOT / "datasets/exp_b_with_cr7_train/data.yaml", "val", False),
            ("val_cr7_only", val_cr7_yml, "val", True),
            ("test_cr7", V2_ROOT / "datasets/exp_b_with_cr7_train/data.yaml", "test", True),
        ]
    for tag, yml, sp, cnt_o in jobs:
        r = eval_split(model, yml, sp, args.imgsz, args.batch, args.device, cnt_o)
        results[tag] = r
        print(f"=== {tag} (imgsz={args.imgsz}) ===")
        print(f"  all_present: P={r['all_present_P']} R={r['all_present_R']} mAP50={r['all_present_mAP50']} mAP50-95={r['all_present_mAP50_95']}")
        print(f"  macro(0..5): {r['macro_0_to_5']}")
        if "class_6_other_preds" in r:
            print(f"  class_6_other_preds: {r['class_6_other_preds']} | imgs: {r['class_6_other_images']}")
        for cn, st in r["per_class"].items():
            print(f"    {st['class_id']}:{cn:17s} P={st['P']:.4f} R={st['R']:.4f} mAP50={st['mAP50']:.4f} mAP50-95={st['mAP50_95']:.4f}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved ->", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
