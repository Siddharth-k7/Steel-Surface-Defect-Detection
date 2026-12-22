"""Inspect raw CR7-DET, GC10-DET, and NEU-DET dataset layouts, formats, and quality."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def img_color_info(bgr: np.ndarray) -> tuple[bool, float]:
    """Return (is_exact_grayscale, max_channel_diff_mean)."""
    if bgr.ndim == 2:
        return True, 0.0
    b, g, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    diff = float((np.abs(b - r) + np.abs(g - r)).mean())
    return diff == 0.0, diff


def inspect_cr7() -> None:
    print("=" * 72)
    print("CR7-DET (v2_strip/raw/CR7-DET)")
    print("=" * 72)
    root = REPO / "v2_strip" / "raw" / "CR7-DET"
    top_dirs = sorted(p for p in root.iterdir())
    print("Top entries:", [p.name for p in top_dirs])
    for child in root.rglob("*"):
        if child.is_file() and child.name.lower().startswith(("readme", "license")):
            print(f"Doc file: {child.relative_to(root)}")
            if child.stat().st_size < 6000:
                print(child.read_text(encoding="utf-8", errors="replace")[:1500])

    # Count files by parent directory & extension
    dir_ext = Counter()
    all_imgs: list[Path] = []
    all_jsons: list[Path] = []
    all_txts: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parent = str(p.parent.relative_to(root))
        ext = p.suffix.lower()
        dir_ext[(rel_parent, ext)] += 1
        if ext in IMG_EXTS:
            all_imgs.append(p)
        elif ext == ".json":
            all_jsons.append(p)
        elif ext == ".txt":
            all_txts.append(p)
    print("Files by (dir, ext):")
    for (d, e), cnt in sorted(dir_ext.items()):
        print(f"  {d:45s} {e:8s}: {cnt}")

    print(f"Total images={len(all_imgs)}, json={len(all_jsons)}, txt={len(all_txts)}")

    # Check LabelMe JSON contents
    shape_types = Counter()
    labels = Counter()
    json_errs = 0
    empty_jsons = 0
    img_by_stem_and_dir = {(p.parent, p.stem): p for p in all_imgs}
    img_by_stem = {}
    dup_img_stems = 0
    for p in all_imgs:
        if p.stem in img_by_stem:
            dup_img_stems += 1
        else:
            img_by_stem[p.stem] = p
    print(f"Duplicate image stems across CR7-DET subdirs: {dup_img_stems}")

    matched_imgs = set()
    orphan_jsons = 0
    dim_counter = Counter()
    box_ws, box_hs, box_areas = [], [], []
    imgs_with_json_but_zero_boxes = 0
    sample_json_keys = set()
    has_embedded_imgdata = 0
    size_mismatch = 0

    for jp in all_jsons:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            json_errs += 1
            continue
        if isinstance(data, dict):
            sample_json_keys.update(data.keys())
        shapes = data.get("shapes", []) if isinstance(data, dict) else []
        if data.get("imageData"):
            has_embedded_imgdata += 1
        # match image
        img_p = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG"):
            cand = jp.with_suffix(ext)
            if cand.exists():
                img_p = cand
                break
        if img_p is None and data.get("imagePath"):
            cand_name = Path(str(data["imagePath"]).replace("\\", "/")).name
            cand = jp.parent / cand_name
            if cand.exists():
                img_p = cand
            elif Path(cand_name).stem in img_by_stem:
                img_p = img_by_stem[Path(cand_name).stem]
        if img_p is None and jp.stem in img_by_stem:
            img_p = img_by_stem[jp.stem]
        if img_p is None:
            orphan_jsons += 1
        else:
            matched_imgs.add(img_p)

        iw = data.get("imageWidth")
        ih = data.get("imageHeight")
        if img_p is not None:
            bgr = cv2.imread(str(img_p))
            if bgr is not None:
                rh, rw = bgr.shape[:2]
                if iw and ih and (int(iw) != rw or int(ih) != rh):
                    size_mismatch += 1

        if not shapes:
            empty_jsons += 1
            imgs_with_json_but_zero_boxes += 1
        for sh in shapes:
            st = sh.get("shape_type")
            lbl = sh.get("label")
            pts = sh.get("points", [])
            shape_types[st] += 1
            labels[lbl] += 1
            if pts:
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                box_ws.append(max(xs) - min(xs))
                box_hs.append(max(ys) - min(ys))
                box_areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))

    # Image sizes & color check (sample up to 200 evenly + check all readable)
    corrupt = 0
    gray_cnt = 0
    color_diffs = []
    for p in all_imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            corrupt += 1
            continue
        dim_counter[(bgr.shape[1], bgr.shape[0])] += 1
        is_g, diff = img_color_info(bgr)
        if is_g:
            gray_cnt += 1
        color_diffs.append(diff)

    unmatched_imgs = len(all_imgs) - len(matched_imgs)
    print(f"JSON keys: {sorted(sample_json_keys)}")
    print(f"JSON errs={json_errs}, empty_jsons={empty_jsons}, has_imageData={has_embedded_imgdata}, size_mismatch={size_mismatch}")
    print(f"Matched imgs={len(matched_imgs)}, unmatched imgs (no json)={unmatched_imgs}, orphan jsons={orphan_jsons}")
    print(f"Corrupt imgs={corrupt}, exact_grayscale={gray_cnt}/{len(all_imgs)}, mean_ch_diff={np.mean(color_diffs):.3f}, max_ch_diff={np.max(color_diffs):.3f}")
    print("Top image dims (W, H):", dim_counter.most_common(10))
    print("Shape types:", dict(shape_types))
    print("Raw class labels (exact spelling):")
    for k, v in labels.most_common():
        print(f"  {repr(k):28s}: {v}")
    if box_ws:
        arr_w, arr_h, arr_a = np.array(box_ws), np.array(box_hs), np.array(box_areas)
        print(
            f"Box W p5/med/p95/max: {np.percentile(arr_w,5):.1f}/{np.median(arr_w):.1f}/{np.percentile(arr_w,95):.1f}/{arr_w.max():.1f} | "
            f"H: {np.percentile(arr_h,5):.1f}/{np.median(arr_h):.1f}/{np.percentile(arr_h,95):.1f}/{arr_h.max():.1f} | "
            f"small(<32px min side): {int(np.sum(np.minimum(arr_w, arr_h) < 32))}/{len(arr_w)} ({100*np.mean(np.minimum(arr_w, arr_h)<32):.1f}%)"
        )
    # Check if unmatched images exist & sample their names
    if unmatched_imgs > 0:
        um = [p for p in all_imgs if p not in matched_imgs]
        print("Sample unmatched images:", [str(p.relative_to(root)) for p in um[:10]])


def inspect_gc10() -> None:
    print("=" * 72)
    print("GC10-DET (datasets/GC10-DET)")
    print("=" * 72)
    root = REPO / "datasets" / "GC10-DET"
    for split in ("train", "valid", "test"):
        sp = root / split
        if not sp.exists():
            continue
        coco_p = sp / "_annotations.coco.json"
        imgs = [p for p in sp.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        coco = json.loads(coco_p.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        cls_cnt = Counter()
        img_has_ann = set()
        ws, hs = [], []
        zero_area = 0
        for a in coco["annotations"]:
            cls_cnt[cats[a["category_id"]]] += 1
            img_has_ann.add(a["image_id"])
            bx, by, bw, bh = a["bbox"]
            ws.append(bw)
            hs.append(bh)
            if bw <= 0 or bh <= 0:
                zero_area += 1
        empty_imgs = len(coco["images"]) - len(img_has_ann)
        dims = Counter((im["width"], im["height"]) for im in coco["images"])
        print(f"Split '{split}': disk_imgs={len(imgs)}, coco_imgs={len(coco['images'])}, coco_anns={len(coco['annotations'])}, empty_imgs={empty_imgs}, zero_area={zero_area}")
        print(f"  dims: {dims.most_common(5)}")
        print(f"  categories: {coco['categories']}")
        print("  per-class:", dict(sorted(cls_cnt.items())))
        if ws:
            aw, ah = np.array(ws), np.array(hs)
            print(f"  Box W p5/med/p95: {np.percentile(aw,5):.1f}/{np.median(aw):.1f}/{np.percentile(aw,95):.1f} | H: {np.percentile(ah,5):.1f}/{np.median(ah):.1f}/{np.percentile(ah,95):.1f}")
        # Check color on sample 30 images
        g_cnt = 0
        sample = imgs[:: max(1, len(imgs) // 30)][:30]
        for p in sample:
            bgr = cv2.imread(str(p))
            if bgr is not None and img_color_info(bgr)[0]:
                g_cnt += 1
        print(f"  exact grayscale (sample {len(sample)}): {g_cnt}/{len(sample)}")


def inspect_neu() -> None:
    print("=" * 72)
    print("NEU-DET (neu_det_yolo_multilabel)")
    print("=" * 72)
    root = REPO / "neu_det_yolo_multilabel"
    dy = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    print("data.yaml:", dy)
    names = dy["names"]
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        lbls = sorted(lbl_dir.glob("*.txt"))
        cls_cnt = Counter()
        empty = 0
        missing_lbl = 0
        dims = Counter()
        ws, hs = [], []
        for p in imgs:
            lp = lbl_dir / p.with_suffix(".txt").name
            bgr = cv2.imread(str(p))
            rw, rh = (bgr.shape[1], bgr.shape[0]) if bgr is not None else (0, 0)
            dims[(rw, rh)] += 1
            if not lp.exists():
                missing_lbl += 1
                continue
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty += 1
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                cname = names[cid] if isinstance(names, dict) else names[cid]
                cls_cnt[cname] += 1
                ws.append(float(parts[3]) * rw)
                hs.append(float(parts[4]) * rh)
        print(f"Split '{split}': imgs={len(imgs)}, lbls={len(lbls)}, missing={missing_lbl}, empty={empty}, dims={dims.most_common(5)}")
        print("  per-class:", dict(sorted(cls_cnt.items())))
        if ws:
            aw, ah = np.array(ws), np.array(hs)
            print(f"  Box W p5/med/p95: {np.percentile(aw,5):.1f}/{np.median(aw):.1f}/{np.percentile(aw,95):.1f} | H: {np.percentile(ah,5):.1f}/{np.median(ah):.1f}/{np.percentile(ah,95):.1f}")
        sample = imgs[:: max(1, len(imgs) // 30)][:30]
        g_cnt = sum(1 for p in sample if (bgr := cv2.imread(str(p))) is not None and img_color_info(bgr)[0])
        print(f"  exact grayscale (sample {len(sample)}): {g_cnt}/{len(sample)}")


if __name__ == "__main__":
    inspect_cr7()
    inspect_gc10()
    inspect_neu()
