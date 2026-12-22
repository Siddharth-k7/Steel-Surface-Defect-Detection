"""Audit CR7-DET for dihedral (H-flip, V-flip, 90/180/270-rot, transpose) near-duplicates.

Checks ALL 4,081 unique CR7-DET images across current exp_b splits (train/val/test)
using 32x32 grayscale Pearson correlation >= 0.990 AND MAE <= 2.5/255.
If any cross-split dihedral leakage is found, reports exact counts and can rebuild
exp_a_zero_shot_cr7/test_cr7_subset and exp_b_with_cr7_train atomically by cluster.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
DATASETS_ROOT = V2_ROOT / "datasets"
CONV_CR7 = V2_ROOT / "converted" / "cr7_det"
SEED = 42

TRANSFORMS = {
    "id": lambda a: a,
    "fliph": lambda a: np.fliplr(a),
    "flipv": lambda a: np.flipud(a),
    "rot90": lambda a: np.rot90(a, 1),
    "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3),
    "transpose": lambda a: a.T,
    "transverse": lambda a: np.rot90(a.T, 2),
}


def load_current_cr7_split_map() -> dict[str, str]:
    split_map: dict[str, str] = {}
    exp_b = DATASETS_ROOT / "exp_b_with_cr7_train" / "images"
    for sp, sp_name in [("train", "cr7_train"), ("val", "cr7_val"), ("test_cr7", "cr7_test")]:
        for p in (exp_b / sp).glob("cr7_*.*"):
            split_map[p.stem] = sp_name
    return split_map


def unit_norm(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    unit = np.where(norms > 1e-6, centered / np.maximum(norms, 1e-6), 0.0)
    return unit, valid


def audit_dihedral(mae_thresh: float = 2.5, corr_thresh: float = 0.990) -> dict:
    split_map = load_current_cr7_split_map()
    stems = sorted(split_map.keys())
    n = len(stems)
    print(f"Loaded {n} unique CR7-DET images from exp_b splits: {dict(Counter(split_map.values()))}")

    imgs32 = []
    for st in stems:
        p = CONV_CR7 / "images" / f"{st}.jpg"
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        imgs32.append(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    imgs32 = np.stack(imgs32, axis=0)  # (N, 32, 32)
    base_flat = imgs32.reshape(n, -1)
    base_unit, base_valid = unit_norm(base_flat)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs_by_transform: dict[str, int] = {}
    cross_split_pairs_by_transform: dict[str, int] = {}
    all_cross_pairs = set()
    sample_cross: list[tuple[str, str, str, str, str, float, float]] = []

    chunk = 512
    for tname, tfn in TRANSFORMS.items():
        if tname == "id":
            t_flat = base_flat
            t_unit, t_valid = base_unit, base_valid
        else:
            t_imgs = np.stack([tfn(im) for im in imgs32], axis=0)
            t_flat = t_imgs.reshape(n, -1)
            t_unit, t_valid = unit_norm(t_flat)

        t_pairs = 0
        t_cross = 0
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            corr = base_unit[s:e] @ t_unit.T  # (chunk, N)
            for row_off in range(e - s):
                i = s + row_off
                if not base_valid[i]:
                    continue
                # For identity check only j > i; for non-identity check j != i (avoid self mirror counting as dup!)
                if tname == "id":
                    js = np.nonzero(corr[row_off, i + 1 :] >= corr_thresh)[0] + (i + 1)
                else:
                    js = np.nonzero(corr[row_off] >= corr_thresh)[0]
                if js.size == 0:
                    continue
                ti = base_flat[i]
                for j_val in js:
                    j = int(j_val)
                    if j <= i:
                        continue  # symmetric pair counted once (for j > i)
                    mae = float(np.abs(ti - t_flat[j]).mean())
                    if mae > mae_thresh:
                        continue
                    t_pairs += 1
                    si, sj = split_map[stems[i]], split_map[stems[j]]
                    if si != sj:
                        t_cross += 1
                        all_cross_pairs.add((i, j))
                        if len(sample_cross) < 10:
                            sample_cross.append((tname, stems[i], si, stems[j], sj, round(float(corr[row_off, j]), 4), round(mae, 2)))
                    union(i, j)
        pairs_by_transform[tname] = t_pairs
        cross_split_pairs_by_transform[tname] = t_cross
        print(f"  transform={tname:11s}: pairs={t_pairs:5d} | cross_split_pairs={t_cross:4d}")

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)
    multi = [c for c in clusters.values() if len(c) > 1]
    cross_clusters = [c for c in multi if len({split_map[stems[i]] for i in c}) > 1]

    # Check also self-symmetry (just informative, NOT leakage!)
    self_sym = {}
    for tname in ("fliph", "flipv", "rot180"):
        tfn = TRANSFORMS[tname]
        cnt = 0
        for i in range(n):
            im = imgs32[i]
            tim = tfn(im)
            mae = float(np.abs(im - tim).mean())
            if mae <= 5.0:
                cnt += 1
        self_sym[tname] = cnt

    result = {
        "total_cr7_unique_images": n,
        "metric": f"32x32 grayscale corr>={corr_thresh} AND MAE<={mae_thresh}/255",
        "pairs_by_transform": pairs_by_transform,
        "cross_split_pairs_by_transform": cross_split_pairs_by_transform,
        "unique_cross_split_pairs": len(all_cross_pairs),
        "total_dihedral_clusters": len(clusters),
        "multi_image_dihedral_clusters": len(multi),
        "largest_dihedral_cluster": max((len(c) for c in multi), default=1),
        "cross_split_dihedral_clusters": len(cross_clusters),
        "self_symmetry_mae_le_5": self_sym,
        "sample_cross_split_pairs": [
            {"transform": t, "a": a, "split_a": sa, "b": b, "split_b": sb, "corr": c, "mae": m}
            for t, a, sa, b, sb, c, m in sample_cross
        ],
    }

    # Check if we also missed any flipped/rotated pairs where corr was slightly below or MAE slightly higher (print counts at MAE<=5.0, corr>=0.985 for awareness)
    report_path = V2_ROOT / "cr7_dihedral_audit.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(result, indent=2))
    return result, stems, list(clusters.values())


def resplit_cr7_by_dihedral_clusters(stems: list[str], clusters: list[list[int]]) -> None:
    """Rebuild CR7 splits atomically using dihedral clusters and refresh Exp A/B links."""
    import os

    def link_or_copy(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    # Load merged class counts per CR7 stem from converted labels
    class_map = json.loads((V2_ROOT / "class_map.json").read_text(encoding="utf-8"))
    merged_classes = class_map["merged_classes"]
    raw_names = ["inclusion", "dents", "oil_spots", "pits", "punching", "linear", "macular"]

    item_labels: dict[str, list[int]] = {}
    for st in stems:
        lp = CONV_CR7 / "labels" / f"{st}.txt"
        cids = [int(ln.split()[0]) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        item_labels[st] = cids

    ratios = {"cr7_train": 0.70, "cr7_val": 0.10, "cr7_test": 0.20}
    total_imgs = len(stems)
    target_imgs = {sp: total_imgs * f for sp, f in ratios.items()}
    total_cls = Counter(c for st in stems for c in item_labels[st])
    target_cls = {sp: {c: cnt * f for c, cnt in total_cls.items()} for sp, f in ratios.items()}

    rng = random.Random(SEED + 200)
    cl_stems = [[stems[i] for i in c] for c in clusters]
    rng.shuffle(cl_stems)
    cl_stems.sort(
        key=lambda cl: (
            min((total_cls[c] for st in cl for c in item_labels[st]), default=10**9),
            -len(cl),
        )
    )

    assigned: dict[str, list[str]] = {sp: [] for sp in ratios}
    cur_imgs = {sp: 0 for sp in ratios}
    cur_cls = {sp: Counter() for sp in ratios}
    for cl in cl_stems:
        cl_cls = Counter(c for st in cl for c in item_labels[st])
        best_sp, best_sc = None, -1e18
        for sp in ratios:
            if cl_cls:
                csc = [
                    (target_cls[sp][c] - cur_cls[sp][c]) / max(target_cls[sp][c], 1.0)
                    for c in cl_cls
                ]
                sc = float(np.mean(csc)) + 0.35 * ((target_imgs[sp] - cur_imgs[sp]) / max(target_imgs[sp], 1.0))
            else:
                sc = (target_imgs[sp] - cur_imgs[sp]) / max(target_imgs[sp], 1.0)
            if sc > best_sc:
                best_sc = sc
                best_sp = sp
        assigned[best_sp].extend(cl)
        cur_imgs[best_sp] += len(cl)
        cur_cls[best_sp].update(cl_cls)

    # Preserve base GC10 + NEU splits from Exp A verbatim!
    exp_a = DATASETS_ROOT / "exp_a_zero_shot_cr7"
    exp_b = DATASETS_ROOT / "exp_b_with_cr7_train"
    base_train = sorted((exp_a / "images" / "train").glob("*.*"))
    base_val = sorted((exp_a / "images" / "val").glob("*.*"))
    base_train_lbls = [exp_a / "labels" / "train" / p.with_suffix(".txt").name for p in base_train]
    base_val_lbls = [exp_a / "labels" / "val" / p.with_suffix(".txt").name for p in base_val]

    # Save base file paths to temp lists before clearing CR7-containing dirs
    bt_pairs = [(p, lp) for p, lp in zip(base_train, base_train_lbls)]
    bv_pairs = [(p, lp) for p, lp in zip(base_val, base_val_lbls)]

    # Rebuild exp_a/test_cr7_subset
    for sub in ("images/test_cr7_subset", "labels/test_cr7_subset"):
        d = exp_a / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    for st in assigned["cr7_test"]:
        link_or_copy(CONV_CR7 / "images" / f"{st}.jpg", exp_a / "images/test_cr7_subset" / f"{st}.jpg")
        link_or_copy(CONV_CR7 / "labels" / f"{st}.txt", exp_a / "labels/test_cr7_subset" / f"{st}.txt")

    # Rebuild exp_b completely from base + new CR7 dihedral-grouped splits
    if exp_b.exists():
        # Copy base files via temp stage if exp_b had hardlinks to exp_a (exp_a still holds them!)
        shutil.rmtree(exp_b)
    for sub in (
        "images/train", "labels/train",
        "images/val", "labels/val",
        "images/val_cr7_only", "labels/val_cr7_only",
        "images/test_cr7", "labels/test_cr7",
    ):
        (exp_b / sub).mkdir(parents=True, exist_ok=True)

    for p, lp in bt_pairs:
        link_or_copy(p, exp_b / "images/train" / p.name)
        link_or_copy(lp, exp_b / "labels/train" / lp.name)
    for p, lp in bv_pairs:
        link_or_copy(p, exp_b / "images/val" / p.name)
        link_or_copy(lp, exp_b / "labels/val" / lp.name)
    for st in assigned["cr7_train"]:
        link_or_copy(CONV_CR7 / "images" / f"{st}.jpg", exp_b / "images/train" / f"{st}.jpg")
        link_or_copy(CONV_CR7 / "labels" / f"{st}.txt", exp_b / "labels/train" / f"{st}.txt")
    for st in assigned["cr7_val"]:
        link_or_copy(CONV_CR7 / "images" / f"{st}.jpg", exp_b / "images/val" / f"{st}.jpg")
        link_or_copy(CONV_CR7 / "labels" / f"{st}.txt", exp_b / "labels/val" / f"{st}.txt")
        link_or_copy(CONV_CR7 / "images" / f"{st}.jpg", exp_b / "images/val_cr7_only" / f"{st}.jpg")
        link_or_copy(CONV_CR7 / "labels" / f"{st}.txt", exp_b / "labels/val_cr7_only" / f"{st}.txt")
    for st in assigned["cr7_test"]:
        link_or_copy(CONV_CR7 / "images" / f"{st}.jpg", exp_b / "images/test_cr7" / f"{st}.jpg")
        link_or_copy(CONV_CR7 / "labels" / f"{st}.txt", exp_b / "labels/test_cr7" / f"{st}.txt")

    exp_b_yaml = {
        "path": str(exp_b.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test_cr7",
        "nc": len(merged_classes),
        "names": merged_classes,
    }
    (exp_b / "data.yaml").write_text(yaml.safe_dump(exp_b_yaml, sort_keys=False), encoding="utf-8")

    # Verify zero dihedral cluster overlap across cr7_train / cr7_val / cr7_test
    stem_to_sp = {st: sp for sp, lst in assigned.items() for st in lst}
    for c in cl_stems:
        sps = {stem_to_sp[st] for st in c}
        assert len(sps) == 1, f"Cluster leaked across {sps}!"

    stats = {}
    for sp, lst in assigned.items():
        cc = Counter(merged_classes[c] for st in lst for c in item_labels[st])
        stats[sp] = {"images": len(lst), "boxes": int(sum(cc.values())), "merged": {m: int(cc[m]) for m in merged_classes}}
    print("RE-SPLIT CR7-DET ATOMICALLY BY DIHEDRAL CLUSTERS:")
    print(json.dumps(stats, indent=2))
    print("Exp B rebuilt total counts:", {
        sp: len(list((exp_b / "images" / sp).glob("*.*")))
        for sp in ("train", "val", "val_cr7_only", "test_cr7")
    })
    (V2_ROOT / "cr7_resplit_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    res, stems, clusters = audit_dihedral(mae_thresh=2.5, corr_thresh=0.990)
    if res["cross_split_dihedral_clusters"] > 0:
        print(f"\nFOUND {res['cross_split_dihedral_clusters']} cross-split dihedral clusters -> RE-SPLITTING...")
        resplit_cr7_by_dihedral_clusters(stems, clusters)
    else:
        print("\nZERO cross-split dihedral clusters found -> existing splits kept unchanged.")
