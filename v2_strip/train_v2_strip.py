"""Phase 2 trainer for v2_strip (grayscale strip augmentations + YOLO26s).

- All checkpoints and logs go under `v2_strip/runs/<name>/`.
- Never touches `experiments/yolo26s_v1`, root weights, or existing datasets.
- Injects `StripPhotometricAugment` (brightness/contrast, gamma LUT, linear motion blur)
  strictly on `mode == "train"` so validation remains deterministic and clean.
- Supports `--dry-run` and `--resume`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionTrainer

REPO = Path(__file__).resolve().parent.parent
V2_ROOT = REPO / "v2_strip"
DEFAULT_PRETRAINED = REPO / "pretrained" / "yolo26s.pt"


class StripPhotometricAugment:
    """In-place photometric & motion-blur augmentations suited to grayscale steel strips."""

    def __init__(
        self,
        bc_prob: float = 0.50,
        alpha_range: tuple[float, float] = (0.80, 1.25),
        beta_range: tuple[float, float] = (-25.0, 25.0),
        gamma_prob: float = 0.35,
        gamma_range: tuple[float, float] = (0.70, 1.40),
        blur_prob: float = 0.25,
        blur_kernels: tuple[int, ...] = (3, 5, 7),
    ) -> None:
        self.bc_prob = bc_prob
        self.alpha_range = alpha_range
        self.beta_range = beta_range
        self.gamma_prob = gamma_prob
        self.gamma_range = gamma_range
        self.blur_prob = blur_prob
        self.blur_kernels = blur_kernels
        self.calls = 0

    def __call__(self, labels: dict) -> dict:
        img = labels.get("img")
        if img is None or not isinstance(img, np.ndarray) or img.dtype != np.uint8:
            return labels
        self.calls += 1
        out = img
        if random.random() < self.bc_prob:
            alpha = random.uniform(*self.alpha_range)
            beta = random.uniform(*self.beta_range)
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        if random.random() < self.gamma_prob:
            gamma = random.uniform(*self.gamma_range)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
        if random.random() < self.blur_prob:
            k = random.choice(self.blur_kernels)
            kernel = np.zeros((k, k), dtype=np.float32)
            if random.random() < 0.5:
                kernel[k // 2, :] = 1.0 / k  # horizontal scroll blur
            else:
                kernel[:, k // 2] = 1.0 / k  # vertical scroll blur
            out = cv2.filter2D(out, -1, kernel)
        labels["img"] = out
        return labels


def _inject_strip_aug(dataset, aug: StripPhotometricAugment) -> None:
    if not hasattr(dataset, "transforms") or not hasattr(dataset.transforms, "transforms"):
        return
    tlist = dataset.transforms.transforms
    if any(isinstance(t, StripPhotometricAugment) for t in tlist):
        return
    insert_at = max(0, len(tlist) - 1)  # right before Format
    tlist.insert(insert_at, aug)


class GrayscaleStripTrainer(DetectionTrainer):
    """DetectionTrainer injecting StripPhotometricAugment into training datasets only."""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        ds = super().build_dataset(img_path, mode=mode, batch=batch)
        if mode == "train":
            if not hasattr(self, "_strip_aug"):
                self._strip_aug = StripPhotometricAugment()
            _inject_strip_aug(ds, self._strip_aug)
        return ds


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_PRETRAINED)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=18)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--nbs", type=int, default=64)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--save-period", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cache", choices=["none", "disk", "ram"], default="none")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — refusing to train on CPU.")
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"GPU: {props.name} | VRAM free={free_b // (1024*1024)} MB / total={total_b // (1024*1024)} MB")

    data_yaml = args.data.resolve()
    model_path = args.model.resolve()
    assert data_yaml.exists(), f"Missing data.yaml: {data_yaml}"
    assert model_path.exists(), f"Missing pretrained weights: {model_path}"
    project_dir = (V2_ROOT / "runs").resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    overrides = {
        "task": "detect",
        "mode": "train",
        "model": str(model_path),
        "data": str(data_yaml),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "nbs": args.nbs,
        "device": 0,
        "workers": args.workers,
        "cache": False if args.cache == "none" else args.cache,
        "amp": True,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "weight_decay": 0.0005,
        # Grayscale-safe native augmentations (NO hue/saturation jitter)
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.25,
        "degrees": 0.0,
        "translate": 0.10,
        "scale": 0.50,
        "shear": 0.0,
        "perspective": 0.0005,
        "flipud": 0.50,
        "fliplr": 0.50,
        "bgr": 0.0,
        "mosaic": 1.0,
        "close_mosaic": args.close_mosaic,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        # Output & reproducibility
        "seed": args.seed,
        "deterministic": True,
        "val": True,
        "plots": True,
        "save": True,
        "save_period": args.save_period,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": args.resume,
        "resume": args.resume,
    }
    print("TRAINING CONFIG:", overrides)

    # Sanity-test StripPhotometricAugment on a synthetic uint8 patch
    aug = StripPhotometricAugment()
    dummy = {"img": np.full((64, 64, 3), 120, dtype=np.uint8)}
    aug(dummy)
    assert dummy["img"].shape == (64, 64, 3) and dummy["img"].dtype == np.uint8

    if args.dry_run:
        print("DRY RUN PASSED: GPU, paths, config, and StripPhotometricAugment verified.")
        return 0

    t0 = time.perf_counter()
    trainer = GrayscaleStripTrainer(overrides=overrides)
    trainer.add_callback(
        "on_train_epoch_start",
        lambda tr: _inject_strip_aug(tr.train_loader.dataset, tr._strip_aug)
        if hasattr(tr, "_strip_aug") and hasattr(tr, "train_loader")
        else None,
    )
    trainer.train()
    dt = time.perf_counter() - t0
    calls = getattr(trainer, "_strip_aug", None)
    print(f"TRAINING COMPLETE [{args.name}] in {dt/60.0:.2f} min | StripPhotometricAugment calls={calls.calls if calls else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
