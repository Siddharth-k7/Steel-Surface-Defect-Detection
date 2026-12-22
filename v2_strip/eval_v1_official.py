"""Build read-only V1-compatible remapped label dirs for official Ultralytics .val() on CR7.

Does NOT modify experiments/yolo26s_v1 or any original dataset.
Maps CR7 merged class IDs -> V1 class IDs for the 4 classes V1 covers:
  merged 0 (scratch_linear) -> V1 5 (scratches)
  merged 1 (inclusion)      -> V1 1 (inclusion)
  merged 2 (patch_spot)     -> V1 2 (patches)
  merged 3 (pit)            -> V1 3 (pitted_surface)
Merged 4 (dent_deformation) and 5 (hole_punch) are omitted from V1's GT label files
because V1's 6-class vocabulary cannot represent them (reported as N/A in Phase 2 tables).
Also evaluates V1 false predictions on V1 classes 0 (crazing) & 4 (rolled-in_scale) = merged 6 (other).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import numpy as np
from ultralytics import YOLO
import yaml

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
V1_WEIGHTS = REPO / "experiments" / "yolo26s_v1" / "weights" / "best.pt"
V1_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
MERGED_TO_V1 = {0: 5, 1: 1, 2: 2, 3: 3}
V1_TO_MERGED_NAME = {
    0: "other",
    1: "inclusion",
    2: "patch_spot",
    3: "pit",
    4: "other",
    5: "scratch_linear",
}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_remapped_split(split_name: str, src_img_dir: Path, src_lbl_dir: Path, dst_root: Path) -> int:
    img_out = dst_root / "images" / split_name
    lbl_out = dst_root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_p in imgs:
        link_or_copy(img_p, img_out / img_p.name)
        src_lp = src_lbl_dir / img_p.with_suffix(".txt").name
        lines_out = []
        if src_lp.exists():
            for ln in src_lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                mcid = int(parts[0])
                if mcid in MERGED_TO_V1:
                    lines_out.append(f"{MERGED_TO_V1[mcid]} {' '.join(parts[1:])}")
        (lbl_out / src_lp.name).write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
    return len(imgs)


def count_v1_other_preds(model: YOLO, img_dir: Path, imgsz: int = 640, device: str = "0") -> tuple[dict, dict]:
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    preds = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    imgs = {f"conf>={t:.3f}": 0 for t in (0.001, 0.10, 0.25, 0.50)}
    for s in range(0, len(img_paths), 32):
        chunk = img_paths[s : s + 32]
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
            is_other = (cls_a == 0) | (cls_a == 4)  # crazing + rolled-in_scale
            for thr in (0.001, 0.10, 0.25, 0.50):
                n_o = int(np.sum(is_other & (cnf_a >= thr)))
                preds[f"conf>={thr:.3f}"] += n_o
                if n_o > 0:
                    imgs[f"conf>={thr:.3f}"] += 1
    return preds, imgs


def main() -> int:
    dst_root = V2_ROOT / "datasets" / "v1_eval_remapped"
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    src_base = V2_ROOT / "datasets" / "exp_a_zero_shot_cr7"
    n_sub = build_remapped_split(
        "test_cr7_subset", src_base / "images" / "test_cr7_subset", src_base / "labels" / "test_cr7_subset", dst_root
    )
    n_full = build_remapped_split(
        "test_cr7_full", src_base / "images" / "test_cr7_full", src_base / "labels" / "test_cr7_full", dst_root
    )
    yml_sub = dst_root / "data_subset.yaml"
    yml_full = dst_root / "data_full.yaml"
    for yml, sp in ((yml_sub, "test_cr7_subset"), (yml_full, "test_cr7_full")):
        yml.write_text(
            yaml.safe_dump(
                {"path": str(dst_root.resolve()), "train": f"images/{sp}", "val": f"images/{sp}", "nc": 6, "names": V1_NAMES},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    print(f"Prepared V1 remapped CR7 splits: subset={n_sub}, full={n_full}")

    model = YOLO(str(V1_WEIGHTS))
    out = {}
    for tag, yml, sp in (("test_cr7_subset", yml_sub, "test_cr7_subset"), ("test_cr7_full", yml_full, "test_cr7_full")):
        r = model.val(data=str(yml), split="val", imgsz=640, batch=16, device="0", plots=False, verbose=False)
        per_cls = {}
        ap50 = r.box.ap50.tolist()
        ap = r.box.ap.tolist()
        p = r.box.p.tolist()
        rc = r.box.r.tolist()
        present = r.box.ap_class_index.tolist()
        for idx, cid in enumerate(present):
            cid_i = int(cid)
            per_cls[f"{V1_NAMES[cid_i]}->{V1_TO_MERGED_NAME[cid_i]}"] = {
                "v1_id": cid_i,
                "P": round(float(p[idx]), 4),
                "R": round(float(rc[idx]), 4),
                "mAP50": round(float(ap50[idx]), 4),
                "mAP50_95": round(float(ap[idx]), 4),
            }
        preds_o, imgs_o = count_v1_other_preds(model, dst_root / "images" / sp)
        out[tag] = {
            "v1_covered_4cls_P": round(float(r.box.mp), 4),
            "v1_covered_4cls_R": round(float(r.box.mr), 4),
            "v1_covered_4cls_mAP50": round(float(r.box.map50), 4),
            "v1_covered_4cls_mAP50_95": round(float(r.box.map), 4),
            "per_class": per_cls,
            "class_6_other_preds": preds_o,
            "class_6_other_images": imgs_o,
        }
        print(f"=== V1 official .val() {tag} ===")
        print(f"  4-cls covered: P={out[tag]['v1_covered_4cls_P']} R={out[tag]['v1_covered_4cls_R']} mAP50={out[tag]['v1_covered_4cls_mAP50']} mAP50-95={out[tag]['v1_covered_4cls_mAP50_95']}")
        print(f"  class_6_other_preds: {preds_o} | imgs: {imgs_o}")
        for k, v in per_cls.items():
            print("   ", k, v)
    out_p = V2_ROOT / "metrics" / "v1_baseline_official_val.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
