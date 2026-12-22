"""Phase 1: Convert CR7-DET, GC10-DET, NEU-DET (and optional Severstal) to unified YOLO format.

- Original datasets under `datasets/GC10-DET` and `neu_det_yolo_multilabel` are NEVER modified.
- All outputs are written under `v2_strip/`.
- Runs exact SHA256 and perceptual dHash duplicate/leakage audits across all images.
- Builds two clearly separated datasets:
    1. `v2_strip/datasets/exp_a_zero_shot_cr7/`:
         train/val from GC10-DET + NEU-DET (+ Severstal if present);
         test_cr7 = held-out CR7-DET (both full CR7 and shared cr7_test subset for apples-to-apples comparison).
    2. `v2_strip/datasets/exp_b_with_cr7_train/`:
         train/val add CR7-DET train/val splits; test_cr7 = CR7-DET test split (strictly held out).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
CONV_ROOT = V2_ROOT / "converted"
DATASETS_ROOT = V2_ROOT / "datasets"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42

# Unified 7-class merged ontology (target ~6 classes + clean hole_punch class).
MERGED_CLASSES = [
    "scratch_linear",   # 0: linear scratches, roller scratches
    "inclusion",        # 1: discrete non-metallic inclusions / foreign matter
    "patch_spot",       # 2: patches, oil spots, water spots, silk spots, macular spots
    "pit",              # 3: pitted surface, gravure pits
    "dent_deformation", # 4: dents, creases, waist folding, rolled-pit indentations
    "hole_punch",       # 5: punched holes & crescent edge cutouts (missing metal)
    "other",            # 6: crazing, rolled-in_scale, welding_line (explicitly listed)
]
MERGED_ID = {name: idx for idx, name in enumerate(MERGED_CLASSES)}

# Dataset-specific raw label -> merged class mapping (NO silent drops).
RAW_TO_MERGED: dict[str, dict[str, str]] = {
    "cr7_det": {
        "inclusion": "inclusion",
        "dents": "dent_deformation",
        "oil_spots": "patch_spot",
        "pits": "pit",
        "punching": "hole_punch",
        "linear": "scratch_linear",
        "macular": "patch_spot",
    },
    "gc10_det": {
        "1_chongkong": "hole_punch",       # punching hole
        "2_hanfeng": "other",              # welding line (coil seam, not a scratch)
        "3_yueyawan": "hole_punch",        # crescent gap (edge cutout/missing metal)
        "4_shuiban": "patch_spot",         # water spot
        "5_youban": "patch_spot",          # oil spot
        "6_siban": "patch_spot",           # silk spot
        "7_yiwu": "inclusion",             # inclusion (foreign body)
        "8_yahen": "dent_deformation",     # rolled pit / indentation mark
        "9_zhehen": "dent_deformation",    # crease / fold
        "10_yaozhed": "dent_deformation",  # waist folding (deformation bands)
        "10_yaozhe": "dent_deformation",   # spelling alias safety
    },
    "neu_det": {
        "crazing": "other",                # fine micro-crack network (distinct from linear scratches)
        "inclusion": "inclusion",
        "patches": "patch_spot",
        "pitted_surface": "pit",
        "rolled-in_scale": "other",        # hot-rolled oxide scale (not in cold-rolled CR7)
        "scratches": "scratch_linear",
    },
}

CR7_RAW_NAMES = {
    0: "inclusion",
    1: "dents",
    2: "oil_spots",
    3: "pits",
    4: "punching",
    5: "linear",
    6: "macular",
}


def link_or_copy(src: Path, dst: Path) -> None:
    """Create hardlink when possible to save disk space; fall back to copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_thumb32(bgr: np.ndarray) -> np.ndarray:
    """Compute 32x32 grayscale thumbnail (uint8) for robust near-duplicate checks."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)


def safe_stem(raw_name: str) -> str:
    """Sanitize spaces/special chars in filenames while preserving uniqueness."""
    return raw_name.replace(" ", "_").replace("..", ".")


def check_severstal_status() -> dict:
    sev_dir = V2_ROOT / "raw" / "severstal"
    train_csv = sev_dir / "train.csv"
    train_imgs = sev_dir / "train_images"
    present = train_csv.exists() and train_imgs.exists()
    n_imgs = len(list(train_imgs.glob("*.jpg"))) if train_imgs.exists() else 0
    return {
        "present": present,
        "train_csv_exists": train_csv.exists(),
        "train_images_count": n_imgs,
        "expected_path": str(sev_dir),
    }


def convert_all_available() -> list[dict]:
    """Convert CR7-DET, GC10-DET, and NEU-DET to clean intermediate records."""
    if CONV_ROOT.exists():
        shutil.rmtree(CONV_ROOT)
    CONV_ROOT.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    skipped_annotations = Counter()

    # 1. CR7-DET (already YOLO .txt under lengzha/)
    cr7_raw = REPO / "v2_strip" / "raw" / "CR7-DET" / "CR7-DET-main" / "lengzha"
    cr7_out_img = CONV_ROOT / "cr7_det" / "images"
    cr7_out_lbl = CONV_ROOT / "cr7_det" / "labels"
    cr7_out_img.mkdir(parents=True, exist_ok=True)
    cr7_out_lbl.mkdir(parents=True, exist_ok=True)
    for img_p in sorted((cr7_raw / "image").glob("*.jpg")):
        lbl_p = cr7_raw / "label" / img_p.with_suffix(".txt").name
        if not lbl_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        stem = f"cr7_{safe_stem(img_p.stem)}"
        dst_img = cr7_out_img / f"{stem}{img_p.suffix.lower()}"
        dst_lbl = cr7_out_lbl / f"{stem}.txt"
        link_or_copy(img_p, dst_img)

        merged_lines: list[str] = []
        raw_cls_list: list[str] = []
        merged_cls_list: list[str] = []
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            rcid = int(parts[0])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            # Clamp cleanly to [0, 1]
            x1 = max(0.0, xc - bw / 2.0)
            y1 = max(0.0, yc - bh / 2.0)
            x2 = min(1.0, xc + bw / 2.0)
            y2 = min(1.0, yc + bh / 2.0)
            if x2 <= x1 or y2 <= y1:
                skipped_annotations["cr7_zero_box"] += 1
                continue
            nxc, nyc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            nbw, nbh = x2 - x1, y2 - y1
            raw_name = CR7_RAW_NAMES[rcid]
            mname = RAW_TO_MERGED["cr7_det"][raw_name]
            mid = MERGED_ID[mname]
            merged_lines.append(f"{mid} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")
            raw_cls_list.append(raw_name)
            merged_cls_list.append(mname)
        dst_lbl.write_text("\n".join(merged_lines) + ("\n" if merged_lines else ""), encoding="utf-8")
        records.append(
            {
                "uid": stem,
                "dataset": "cr7_det",
                "orig_split": "all",
                "orig_path": str(img_p),
                "conv_img": str(dst_img),
                "conv_lbl": str(dst_lbl),
                "width": w,
                "height": h,
                "sha256": sha256_file(img_p),
                "dhash64": compute_thumb32(bgr),
                "raw_classes": raw_cls_list,
                "merged_classes": merged_cls_list,
                "num_boxes": len(merged_lines),
            }
        )

    # 2. GC10-DET (COCO JSON under datasets/GC10-DET/{train,test})
    gc_raw = REPO / "datasets" / "GC10-DET"
    gc_out_img = CONV_ROOT / "gc10_det" / "images"
    gc_out_lbl = CONV_ROOT / "gc10_det" / "labels"
    gc_out_img.mkdir(parents=True, exist_ok=True)
    gc_out_lbl.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        sp = gc_raw / split
        coco_p = sp / "_annotations.coco.json"
        if not coco_p.exists():
            continue
        coco = json.loads(coco_p.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        for im_info in coco["images"]:
            img_p = sp / im_info["file_name"]
            if not img_p.exists():
                continue
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            stem = f"gc10_{split}_{safe_stem(img_p.stem)}"
            dst_img = gc_out_img / f"{stem}{img_p.suffix.lower()}"
            dst_lbl = gc_out_lbl / f"{stem}.txt"
            link_or_copy(img_p, dst_img)

            merged_lines = []
            raw_cls_list = []
            merged_cls_list = []
            for a in anns_by_img.get(im_info["id"], []):
                raw_name = cats[a["category_id"]]
                if raw_name not in RAW_TO_MERGED["gc10_det"]:
                    skipped_annotations[f"gc10_unmapped_{raw_name}"] += 1
                    continue
                bx, by, bw, bh = [float(v) for v in a["bbox"]]
                x1 = max(0.0, min(float(w), bx))
                y1 = max(0.0, min(float(h), by))
                x2 = max(0.0, min(float(w), bx + bw))
                y2 = max(0.0, min(float(h), by + bh))
                if x2 <= x1 or y2 <= y1:
                    skipped_annotations["gc10_zero_box"] += 1
                    continue
                nxc = ((x1 + x2) / 2.0) / w
                nyc = ((y1 + y2) / 2.0) / h
                nbw = (x2 - x1) / w
                nbh = (y2 - y1) / h
                mname = RAW_TO_MERGED["gc10_det"][raw_name]
                mid = MERGED_ID[mname]
                merged_lines.append(f"{mid} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")
                raw_cls_list.append(raw_name)
                merged_cls_list.append(mname)
            dst_lbl.write_text("\n".join(merged_lines) + ("\n" if merged_lines else ""), encoding="utf-8")
            records.append(
                {
                    "uid": stem,
                    "dataset": "gc10_det",
                    "orig_split": split,
                    "orig_path": str(img_p),
                    "conv_img": str(dst_img),
                    "conv_lbl": str(dst_lbl),
                    "width": w,
                    "height": h,
                    "sha256": sha256_file(img_p),
                    "dhash64": compute_thumb32(bgr),
                    "raw_classes": raw_cls_list,
                    "merged_classes": merged_cls_list,
                    "num_boxes": len(merged_lines),
                }
            )

    # 3. NEU-DET (already YOLO .txt under neu_det_yolo_multilabel/)
    neu_raw = REPO / "neu_det_yolo_multilabel"
    neu_yaml = yaml.safe_load((neu_raw / "data.yaml").read_text(encoding="utf-8"))
    neu_names = neu_yaml["names"]
    neu_out_img = CONV_ROOT / "neu_det" / "images"
    neu_out_lbl = CONV_ROOT / "neu_det" / "labels"
    neu_out_img.mkdir(parents=True, exist_ok=True)
    neu_out_lbl.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        sp_img = neu_raw / "images" / split
        sp_lbl = neu_raw / "labels" / split
        if not sp_img.exists():
            continue
        for img_p in sorted(p for p in sp_img.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
            lbl_p = sp_lbl / img_p.with_suffix(".txt").name
            if not lbl_p.exists():
                continue
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            stem = f"neu_{split}_{safe_stem(img_p.stem)}"
            dst_img = neu_out_img / f"{stem}{img_p.suffix.lower()}"
            dst_lbl = neu_out_lbl / f"{stem}.txt"
            link_or_copy(img_p, dst_img)

            merged_lines = []
            raw_cls_list = []
            merged_cls_list = []
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                rcid = int(parts[0])
                raw_name = neu_names[rcid] if isinstance(neu_names, list) else neu_names[rcid]
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
                x1 = max(0.0, xc - bw / 2.0)
                y1 = max(0.0, yc - bh / 2.0)
                x2 = min(1.0, xc + bw / 2.0)
                y2 = min(1.0, yc + bh / 2.0)
                if x2 <= x1 or y2 <= y1:
                    skipped_annotations["neu_zero_box"] += 1
                    continue
                nxc, nyc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                nbw, nbh = x2 - x1, y2 - y1
                mname = RAW_TO_MERGED["neu_det"][raw_name]
                mid = MERGED_ID[mname]
                merged_lines.append(f"{mid} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")
                raw_cls_list.append(raw_name)
                merged_cls_list.append(mname)
            dst_lbl.write_text("\n".join(merged_lines) + ("\n" if merged_lines else ""), encoding="utf-8")
            records.append(
                {
                    "uid": stem,
                    "dataset": "neu_det",
                    "orig_split": split,
                    "orig_path": str(img_p),
                    "conv_img": str(dst_img),
                    "conv_lbl": str(dst_lbl),
                    "width": w,
                    "height": h,
                    "sha256": sha256_file(img_p),
                    "dhash64": compute_thumb32(bgr),
                    "raw_classes": raw_cls_list,
                    "merged_classes": merged_cls_list,
                    "num_boxes": len(merged_lines),
                }
            )

    if skipped_annotations:
        print("Skipped invalid annotations:", dict(skipped_annotations))
    else:
        print("Skipped invalid annotations: 0")
    return records


def audit_duplicates(records: list[dict], mae_thresh: float = 2.5, corr_thresh: float = 0.990) -> dict:
    """Detect exact SHA256 duplicates and strict near-duplicate 32x32 MAE+corr clusters.

    Replaces coarse 9x8 dHash (which falsely chains uniform flat gray steel backgrounds)
    with Pearson correlation >= 0.990 AND pixel MAE <= 2.5/255 on 32x32 grayscale thumbnails.
    """
    n = len(records)
    # 1. Exact SHA256 duplicates
    sha_groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        sha_groups[r["sha256"]].append(i)
    exact_dup_groups = [idxs for idxs in sha_groups.values() if len(idxs) > 1]
    exact_cross_ds = sum(
        1 for idxs in exact_dup_groups if len({records[i]["dataset"] for i in idxs}) > 1
    )
    exact_cross_orig_split = sum(
        1
        for idxs in exact_dup_groups
        if len({(records[i]["dataset"], records[i]["orig_split"]) for i in idxs}) > 1
    )
    exact_extra_count = sum(len(g) - 1 for g in exact_dup_groups)
    exact_by_ds = Counter(
        tuple(sorted({records[i]["dataset"] for i in g})) for g in exact_dup_groups
    )

    keep_exact = [True] * n
    dropped_exact_indices = []
    for idxs in exact_dup_groups:
        sorted_idxs = sorted(
            idxs,
            key=lambda i: (
                {"train": 0, "val": 1, "all": 1, "test": 2}.get(records[i]["orig_split"], 3),
                records[i]["uid"],
            ),
        )
        for drop_i in sorted_idxs[1:]:
            keep_exact[drop_i] = False
            dropped_exact_indices.append(drop_i)

    # 2. Strict near-duplicate check via BLAS Pearson correlation + exact 32x32 MAE check
    kept_idxs = [i for i in range(n) if keep_exact[i]]
    thumbs = np.stack([records[i]["dhash64"].reshape(-1).astype(np.float32) for i in kept_idxs], axis=0)
    means = thumbs.mean(axis=1, keepdims=True)
    centered = thumbs - means
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid_norm = (norms[:, 0] > 1e-6)
    unit = np.where(norms > 1e-6, centered / np.maximum(norms, 1e-6), 0.0)

    parent = {i: i for i in kept_idxs}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    near_pairs_same_ds = 0
    near_pairs_cross_ds = 0
    near_pairs_cross_orig_split = 0
    chunk = 512
    for s in range(0, len(kept_idxs), chunk):
        e = min(len(kept_idxs), s + chunk)
        corr_mat = unit[s:e] @ unit.T
        for row_off in range(e - s):
            gi = s + row_off
            if not valid_norm[gi]:
                continue
            cand_js = np.nonzero(corr_mat[row_off, gi + 1 :] >= corr_thresh)[0]
            if cand_js.size == 0:
                continue
            ri = kept_idxs[gi]
            ti = thumbs[gi]
            for c_off in cand_js:
                gj = gi + 1 + int(c_off)
                mae = float(np.abs(ti - thumbs[gj]).mean())
                if mae > mae_thresh:
                    continue
                rj = kept_idxs[gj]
                if records[ri]["dataset"] == records[rj]["dataset"]:
                    near_pairs_same_ds += 1
                    if records[ri]["orig_split"] != records[rj]["orig_split"]:
                        near_pairs_cross_orig_split += 1
                    union(ri, rj)
                else:
                    near_pairs_cross_ds += 1
                    union(ri, rj)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in kept_idxs:
        clusters[find(i)].append(i)
    near_multi_clusters = [c for c in clusters.values() if len(c) > 1]
    for cid, members in enumerate(clusters.values()):
        for i in members:
            records[i]["cluster_id"] = cid
            records[i]["exact_duplicate_dropped"] = False
    for drop_i in dropped_exact_indices:
        records[drop_i]["exact_duplicate_dropped"] = True
        records[drop_i]["cluster_id"] = -1

    report = {
        "total_input_images": n,
        "exact_sha256_dup_groups": len(exact_dup_groups),
        "exact_sha256_by_dataset": {",".join(k): int(v) for k, v in sorted(exact_by_ds.items())},
        "exact_sha256_extra_images_dropped": exact_extra_count,
        "exact_cross_dataset_groups": exact_cross_ds,
        "exact_cross_orig_split_groups": exact_cross_orig_split,
        "kept_unique_images": len(kept_idxs),
        "near_dup_metric": f"32x32 grayscale corr>={corr_thresh} AND MAE<={mae_thresh}/255",
        "near_dup_pairs_same_dataset": near_pairs_same_ds,
        "near_dup_pairs_cross_dataset": near_pairs_cross_ds,
        "near_dup_pairs_cross_orig_split": near_pairs_cross_orig_split,
        "near_dup_multi_image_clusters": len(near_multi_clusters),
        "largest_near_cluster_size": max((len(c) for c in near_multi_clusters), default=1),
        "sample_exact_groups": [[records[i]["uid"] for i in g] for g in exact_dup_groups[:5]],
        "sample_near_clusters": [[records[i]["uid"] for i in c[:4]] for c in near_multi_clusters[:5]],
    }
    print("=" * 72)
    print("DUPLICATE & LEAKAGE AUDIT")
    print("=" * 72)
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


def split_clusters_stratified(
    items: list[dict],
    ratios: dict[str, float],
    label_key: str,
    rng: random.Random,
) -> dict[str, list[dict]]:
    """Assign entire dHash clusters to splits using greedy rare-class stratified balancing."""
    clusters: dict[int, list[dict]] = defaultdict(list)
    for r in items:
        clusters[r["cluster_id"]].append(r)

    total_imgs = len(items)
    target_imgs = {sp: total_imgs * frac for sp, frac in ratios.items()}
    total_cls = Counter()
    for r in items:
        total_cls.update(r[label_key])
    target_cls = {
        sp: {c: cnt * frac for c, cnt in total_cls.items()}
        for sp, frac in ratios.items()
    }

    # Order clusters: rarest class first, then largest cluster, random tie-break
    cluster_list = list(clusters.values())
    rng.shuffle(cluster_list)

    def rarity_key(cl: list[dict]) -> tuple[int, int]:
        c_set = set()
        for r in cl:
            c_set.update(r[label_key])
        min_freq = min((total_cls[c] for c in c_set), default=10**9)
        return (min_freq, -len(cl))

    cluster_list.sort(key=rarity_key)

    assigned: dict[str, list[dict]] = {sp: [] for sp in ratios}
    cur_imgs = {sp: 0 for sp in ratios}
    cur_cls = {sp: Counter() for sp in ratios}

    for cl in cluster_list:
        cl_cls = Counter()
        for r in cl:
            cl_cls.update(r[label_key])
        # Pick split with largest average relative deficit on classes present (and image count)
        best_sp = None
        best_score = -1e18
        for sp in ratios:
            if cl_cls:
                cls_scores = [
                    (target_cls[sp][c] - cur_cls[sp][c]) / max(target_cls[sp][c], 1.0)
                    for c in cl_cls
                ]
                score = float(np.mean(cls_scores)) + 0.35 * (
                    (target_imgs[sp] - cur_imgs[sp]) / max(target_imgs[sp], 1.0)
                )
            else:
                score = (target_imgs[sp] - cur_imgs[sp]) / max(target_imgs[sp], 1.0)
            if score > best_score:
                best_score = score
                best_sp = sp
        assigned[best_sp].extend(cl)
        cur_imgs[best_sp] += len(cl)
        cur_cls[best_sp].update(cl_cls)
    return assigned


def write_yolo_split(split_records: list[dict], dst_root: Path, split_name: str) -> None:
    img_dir = dst_root / "images" / split_name
    lbl_dir = dst_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for r in split_records:
        src_img = Path(r["conv_img"])
        src_lbl = Path(r["conv_lbl"])
        link_or_copy(src_img, img_dir / src_img.name)
        link_or_copy(src_lbl, lbl_dir / src_lbl.name)


def summarize_split(name: str, recs: list[dict]) -> dict:
    ds_cnt = Counter(r["dataset"] for r in recs)
    raw_cnt = Counter()
    m_cnt = Counter()
    empty = 0
    for r in recs:
        raw_cnt.update(f"{r['dataset']}:{c}" for c in r["raw_classes"])
        m_cnt.update(r["merged_classes"])
        if r["num_boxes"] == 0:
            empty += 1
    return {
        "split": name,
        "images": len(recs),
        "empty_images": empty,
        "total_boxes": int(sum(m_cnt.values())),
        "by_dataset": dict(sorted(ds_cnt.items())),
        "merged_class_boxes": {c: int(m_cnt[c]) for c in MERGED_CLASSES},
        "raw_class_boxes": dict(sorted(raw_cnt.items())),
    }


def verify_zero_leakage(splits: dict[str, list[dict]], label: str) -> None:
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sa = {r["sha256"] for r in splits[a]}
            sb = {r["sha256"] for r in splits[b]}
            ca = {r["cluster_id"] for r in splits[a]}
            cb = {r["cluster_id"] for r in splits[b]}
            sha_ov = len(sa & sb)
            cl_ov = len(ca & cb)
            if sha_ov or cl_ov:
                raise RuntimeError(f"LEAKAGE in {label} between {a} and {b}: sha={sha_ov}, cluster={cl_ov}")
    print(f"Leakage check [{label}]: ZERO sha256 overlap and ZERO dHash cluster overlap across {names}.")


def build_datasets(records: list[dict], dup_report: dict) -> dict:
    if DATASETS_ROOT.exists():
        shutil.rmtree(DATASETS_ROOT)
    DATASETS_ROOT.mkdir(parents=True, exist_ok=True)

    unique = [r for r in records if not r["exact_duplicate_dropped"]]
    base_pool = [r for r in unique if r["dataset"] in ("gc10_det", "neu_det")]
    cr7_pool = [r for r in unique if r["dataset"] == "cr7_det"]

    # Check if any cluster spans base_pool and cr7_pool (prevent cross-dataset cluster leak!)
    base_clusters = {r["cluster_id"] for r in base_pool}
    cr7_clusters = {r["cluster_id"] for r in cr7_pool}
    cross_base_cr7 = base_clusters & cr7_clusters
    if cross_base_cr7:
        print(f"WARNING: {len(cross_base_cr7)} near-dup clusters span (GC10+NEU) and CR7! Moving them out of base_pool.")
        base_pool = [r for r in base_pool if r["cluster_id"] not in cross_base_cr7]

    rng_a = random.Random(SEED)
    base_splits = split_clusters_stratified(
        base_pool,
        ratios={"train": 0.85, "val": 0.15},
        label_key="merged_classes",
        rng=rng_a,
    )

    rng_cr7 = random.Random(SEED + 100)
    cr7_splits = split_clusters_stratified(
        cr7_pool,
        ratios={"cr7_train": 0.70, "cr7_val": 0.10, "cr7_test": 0.20},
        label_key="raw_classes",
        rng=rng_cr7,
    )

    # Experiment A: zero-shot CR7-DET (CR7 NEVER in train/val)
    exp_a_dir = DATASETS_ROOT / "exp_a_zero_shot_cr7"
    exp_a_splits = {
        "train": base_splits["train"],
        "val": base_splits["val"],
        "test_cr7_full": cr7_pool,
        "test_cr7_subset": cr7_splits["cr7_test"],  # exact same test subset as Exp B!
    }
    verify_zero_leakage(
        {"train": exp_a_splits["train"], "val": exp_a_splits["val"], "test_cr7_full": exp_a_splits["test_cr7_full"]},
        "exp_a_zero_shot_cr7",
    )
    for sp, recs in exp_a_splits.items():
        write_yolo_split(recs, exp_a_dir, sp)
    exp_a_yaml = {
        "path": str(exp_a_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test_cr7_full",
        "nc": len(MERGED_CLASSES),
        "names": MERGED_CLASSES,
    }
    (exp_a_dir / "data.yaml").write_text(yaml.safe_dump(exp_a_yaml, sort_keys=False), encoding="utf-8")
    # Secondary YAML pointing test directly to cr7_test subset for apples-to-apples Exp A vs Exp B test
    exp_a_sub_yaml = dict(exp_a_yaml)
    exp_a_sub_yaml["test"] = "images/test_cr7_subset"
    (exp_a_dir / "data_cr7_subset.yaml").write_text(yaml.safe_dump(exp_a_sub_yaml, sort_keys=False), encoding="utf-8")

    # Experiment B: base train/val + CR7 train/val -> test strictly on CR7 test
    exp_b_dir = DATASETS_ROOT / "exp_b_with_cr7_train"
    exp_b_splits = {
        "train": base_splits["train"] + cr7_splits["cr7_train"],
        "val": base_splits["val"] + cr7_splits["cr7_val"],
        "val_cr7_only": cr7_splits["cr7_val"],
        "test_cr7": cr7_splits["cr7_test"],
    }
    verify_zero_leakage(
        {"train": exp_b_splits["train"], "val": exp_b_splits["val"], "test_cr7": exp_b_splits["test_cr7"]},
        "exp_b_with_cr7_train",
    )
    for sp, recs in exp_b_splits.items():
        write_yolo_split(recs, exp_b_dir, sp)
    exp_b_yaml = {
        "path": str(exp_b_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test_cr7",
        "nc": len(MERGED_CLASSES),
        "names": MERGED_CLASSES,
    }
    (exp_b_dir / "data.yaml").write_text(yaml.safe_dump(exp_b_yaml, sort_keys=False), encoding="utf-8")

    # Save low-defect / clean candidates report for Phase 3 FP videos
    clean_imgs = [r for r in cr7_splits["cr7_test"] if r["num_boxes"] == 0]
    one_box_cr7 = sorted(cr7_splits["cr7_test"], key=lambda r: (r["num_boxes"], r["uid"]))[:15]

    summary = {
        "severstal_status": check_severstal_status(),
        "merged_classes": MERGED_CLASSES,
        "raw_to_merged": RAW_TO_MERGED,
        "duplicate_audit": dup_report,
        "per_dataset_unique_stats": {
            ds: summarize_split(ds, [r for r in unique if r["dataset"] == ds])
            for ds in ("cr7_det", "gc10_det", "neu_det")
        },
        "exp_a_zero_shot_cr7": {sp: summarize_split(sp, recs) for sp, recs in exp_a_splits.items()},
        "exp_b_with_cr7_train": {sp: summarize_split(sp, recs) for sp, recs in exp_b_splits.items()},
        "cr7_test_zero_defect_images": len(clean_imgs),
        "cr7_test_lowest_defect_samples": [
            {"uid": r["uid"], "num_boxes": r["num_boxes"], "raw_classes": r["raw_classes"]}
            for r in one_box_cr7[:10]
        ],
    }
    (V2_ROOT / "phase1_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (V2_ROOT / "class_map.json").write_text(
        json.dumps({"merged_classes": MERGED_CLASSES, "raw_to_merged": RAW_TO_MERGED}, indent=2),
        encoding="utf-8",
    )
    return summary


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 72)
    print("MERGED CLASS MAP (7 classes, NO silent drops)")
    print("=" * 72)
    for ds, mp in summary["raw_to_merged"].items():
        print(f"  [{ds}]")
        for raw_c, merged_c in mp.items():
            if ds == "gc10_det" and raw_c == "10_yaozhe":
                continue
            print(f"    {raw_c:20s} -> {MERGED_ID[merged_c]}: {merged_c}")

    print("\n" + "=" * 72)
    print("PER-DATASET UNIQUE STATS (after exact SHA256 deduplication)")
    print("=" * 72)
    for ds, st in summary["per_dataset_unique_stats"].items():
        print(f"  {ds:10s}: imgs={st['images']:4d} | empty={st['empty_images']:2d} | boxes={st['total_boxes']:5d}")
        print(f"    merged: {st['merged_class_boxes']}")

    print("\n" + "=" * 72)
    print("EXPERIMENT A (ZERO-SHOT CR7-DET — CR7 NEVER IN TRAIN/VAL)")
    print("=" * 72)
    for sp, st in summary["exp_a_zero_shot_cr7"].items():
        print(f"  {sp:18s}: imgs={st['images']:4d} | empty={st['empty_images']:2d} | boxes={st['total_boxes']:5d} | ds={st['by_dataset']}")
        print(f"    merged: {st['merged_class_boxes']}")

    print("\n" + "=" * 72)
    print("EXPERIMENT B (WITH CR7 TRAIN SPLIT — TEST ON HELD-OUT CR7 TEST)")
    print("=" * 72)
    for sp, st in summary["exp_b_with_cr7_train"].items():
        print(f"  {sp:18s}: imgs={st['images']:4d} | empty={st['empty_images']:2d} | boxes={st['total_boxes']:5d} | ds={st['by_dataset']}")
        print(f"    merged: {st['merged_class_boxes']}")

    print("\n" + "=" * 72)
    print("SEVERSTAL STATUS:", summary["severstal_status"])
    print("CR7 TEST zero-defect images:", summary["cr7_test_zero_defect_images"])
    print("Saved manifest ->", V2_ROOT / "phase1_manifest.json")


def main() -> int:
    sev = check_severstal_status()
    print("Severstal check:", sev)
    records = convert_all_available()
    dup_report = audit_duplicates(records, mae_thresh=2.5, corr_thresh=0.990)
    summary = build_datasets(records, dup_report)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
