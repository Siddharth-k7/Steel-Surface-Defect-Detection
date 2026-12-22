"""Fast diagnostic comparing pixel scale, blur/noise, and feathering on test_cr7 pasted defects."""
from __future__ import annotations
from collections import Counter
import json
import logging
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO

logging.getLogger("ultralytics").setLevel(logging.ERROR)

REPO = Path(__file__).resolve().parent.parent.parent
V2 = REPO / "v2_strip"
WEIGHTS = V2 / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
IMG_DIR = V2 / "datasets" / "exp_b_with_cr7_train" / "images" / "test_cr7"
LBL_DIR = V2 / "datasets" / "exp_b_with_cr7_train" / "labels" / "test_cr7"
PREV_JSON = V2 / "continuous_showcase" / "continuous_strip_summary.json"
CR7_CLASSES = ["scratch_linear", "inclusion", "patch_spot", "pit", "dent_deformation", "hole_punch"]

def iou_mat(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-6)

def eval_one(model, img_bgr, gt_box, gt_cls, imgsz):
    res = model.predict(source=img_bgr, imgsz=imgsz, conf=0.25, iou=0.60, half=True, device=0, verbose=False)[0]
    if res.boxes is None or not len(res.boxes):
        return "MISS", -1, 0.0, 0.0
    pb = res.boxes.xyxy.cpu().numpy()
    pc = res.boxes.cls.cpu().numpy().astype(int)
    ps = res.boxes.conf.cpu().numpy()
    ivs = iou_mat(np.asarray([gt_box], dtype=np.float32), pb)[0]
    best = int(np.argmax(ivs))
    if ivs[best] >= 0.50 and pc[best] == gt_cls:
        return "TP", int(pc[best]), float(ps[best]), float(ivs[best])
    if ivs[best] >= 0.50:
        return "SWAP", int(pc[best]), float(ps[best]), float(ivs[best])
    if ivs[best] >= 0.15:
        return "LOW_IOU", int(pc[best]), float(ps[best]), float(ivs[best])
    return "MISS", int(pc[best]), float(ps[best]), float(ivs[best])

def paste_on_bg(bg_base, orig_gray, src_box, margin, feather_rim, blur_sigma, noise_std, rng):
    h, w = orig_gray.shape
    x1, y1, x2, y2 = src_box
    px1 = max(0, int(round(x1)) - margin)
    py1 = max(0, int(round(y1)) - margin)
    px2 = min(w, int(round(x2)) + margin)
    py2 = min(h, int(round(y2)) + margin)
    patch = orig_gray[py1:py2, px1:px2].astype(np.float32)
    ph, pw = patch.shape
    bh, bw = bg_base.shape
    py = (bh - ph) // 2
    px = (bw - pw) // 2
    canvas = bg_base.copy()
    roi = canvas[py:py+ph, px:px+pw]
    bm = np.zeros((ph, pw), dtype=bool)
    bm[:3, :] = bm[-3:, :] = bm[:, :3] = bm[:, -3:] = True
    shifted = np.clip(patch + (float(roi[bm].mean()) - float(patch[bm].mean())), 0, 255)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    d = np.minimum(np.minimum(xx, pw - 1 - xx), np.minimum(yy, ph - 1 - yy))
    ramp = np.clip(d / max(float(feather_rim), 1.0), 0.0, 1.0)
    alpha = 0.5 - 0.5 * np.cos(np.pi * ramp)
    canvas[py:py+ph, px:px+pw] = alpha * shifted + (1 - alpha) * roi
    if blur_sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (3, 3), blur_sigma)
    if noise_std > 0:
        canvas = np.clip(canvas + rng.normal(0, noise_std, canvas.shape).astype(np.float32), 0, 255)
    gt_t = [px + (x1 - px1), py + (y1 - py1), px + (x2 - px1), py + (y2 - py1)]
    return cv2.cvtColor(canvas.astype(np.uint8), cv2.COLOR_GRAY2BGR), gt_t

def main():
    prev = json.loads(PREV_JSON.read_text(encoding="utf-8"))
    defects = prev["source_provenance"]["placed_defects"]
    model = YOLO(str(WEIGHTS))
    rng = np.random.default_rng(7)
    bg400 = np.full((400, 400), 122.0, dtype=np.float32)
    bg640 = np.full((400, 640), 122.0, dtype=np.float32)
    bg640_480 = np.full((480, 640), 122.0, dtype=np.float32)

    configs = [
        ("A_orig_400x400_img640 (1.60x net)", None, 640),
        ("B_prev_paste_640x480_img640 (1.00x net, m14/b0.5/n1.6)", (bg640_480, 14, 14, 0.50, 1.6), 640),
        ("C_fix_paste_640x400_img640 (1.00x net, m6/f4/b0.25/n0.8)", (bg640, 6, 4, 0.25, 0.8), 640),
        ("D_fix_paste_640x400_img1024 (1.60x net, m6/f4/b0.25/n0.8)", (bg640, 6, 4, 0.25, 0.8), 1024),
        ("E_fix_paste_400x400_img640 (1.60x net, m6/f4/b0.25/n0.8)", (bg400, 6, 4, 0.25, 0.8), 640),
    ]
    # Note: verify on exact same 24 test_cr7 defects used in previous showcase
    for label, pcfg, imgsz in configs:
        stats = Counter()
        per_cls = {c: Counter() for c in CR7_CLASSES}
        for d in defects:
            im = cv2.imread(str(IMG_DIR / d["source_image"]), cv2.IMREAD_GRAYSCALE)
            if pcfg is None:
                inp = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                gt_b = d["source_box_xyxy"]
            else:
                bg, m, fr, bs, ns = pcfg
                inp, gt_b = paste_on_bg(bg, im, d["source_box_xyxy"], m, fr, bs, ns, rng)
            st, pc, ps, iv = eval_one(model, inp, gt_b, d["class_id"], imgsz)
            stats[st] += 1
            per_cls[d["class_name"]][st] += 1
        print(f"\n[{label}] -> {dict(stats)}")
        for c in CR7_CLASSES:
            print(f"  {c:18s}: {dict(per_cls[c])}")

    print("\n--- DETAIL ON scratch_linear, pit, patch_spot (NO blur/noise!) ---")
    for d in defects:
        if d["class_name"] not in ("scratch_linear", "pit", "patch_spot"):
            continue
        im = cv2.imread(str(IMG_DIR / d["source_image"]), cv2.IMREAD_GRAYSCALE)
        stA, cA, sA, iA = eval_one(model, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), d["source_box_xyxy"], d["class_id"], 640)
        inpE, gtE = paste_on_bg(bg400, im, d["source_box_xyxy"], 6, 4, 0.0, 0.0, rng)
        stE, cE, sE, iE = eval_one(model, inpE, gtE, d["class_id"], 640)
        inpD, gtD = paste_on_bg(bg640, im, d["source_box_xyxy"], 6, 4, 0.0, 0.0, rng)
        stD, cD, sD, iD = eval_one(model, inpD, gtD, d["class_id"], 1024)
        nA = CR7_CLASSES[cA][:5] if cA >= 0 else "none"
        nE = CR7_CLASSES[cE][:5] if cE >= 0 else "none"
        nD = CR7_CLASSES[cD][:5] if cD >= 0 else "none"
        bw = d["source_box_xyxy"][2] - d["source_box_xyxy"][0]
        bh = d["source_box_xyxy"][3] - d["source_box_xyxy"][1]
        print(f"{d['class_name'][:7]:7s} {d['source_image']:20s} ({bw:4.1f}x{bh:5.1f}) | A:{stA[:4]}({nA},{sA:.2f},i={iA:.2f}) | E400:{stE[:4]}({nE},{sE:.2f},i={iE:.2f}) | D1024:{stD[:4]}({nD},{sD:.2f},i={iD:.2f})")

    print("\n--- ABLATION: BLUR ONLY vs NOISE ONLY (on D1024, m6/f4) ---")
    for lbl, bs, ns in [("no_blur_no_noise", 0.0, 0.0), ("blur_0.25_only", 0.25, 0.0), ("noise_0.8_only", 0.0, 0.8), ("blur_0.25_noise_0.8", 0.25, 0.8), ("noise_0.4_only", 0.0, 0.4)]:
        st_c = Counter()
        for d in defects:
            im = cv2.imread(str(IMG_DIR / d["source_image"]), cv2.IMREAD_GRAYSCALE)
            inp, gt = paste_on_bg(bg640, im, d["source_box_xyxy"], 6, 4, bs, ns, rng)
            st, _, _, _ = eval_one(model, inp, gt, d["class_id"], 1024)
            st_c[st] += 1
        print(f"  {lbl:22s}: {dict(st_c)}")

    print("\n--- ABLATION ON REAL UNMODIFIED test_cr7 400x400 (check if model is noise-fragile!) ---")
    for lbl, ns in [("orig_clean", 0.0), ("orig_noise_0.4", 0.4), ("orig_noise_0.8", 0.8), ("orig_noise_1.6", 1.6)]:
        st_c = Counter()
        for d in defects:
            im = cv2.imread(str(IMG_DIR / d["source_image"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            if ns > 0:
                im = np.clip(np.rint(im + rng.normal(0, ns, im.shape)), 0, 255)
            inp = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            st, _, _, _ = eval_one(model, inp, d["source_box_xyxy"], d["class_id"], 640)
            st_c[st] += 1
        print(f"  {lbl:22s}: {dict(st_c)}")

if __name__ == "__main__":
    main()
