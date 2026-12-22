"""Generic reproducible training entrypoint for steel surface defect detection experiments."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import LOGGER
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
PROTECTED_PATHS = (
    (REPO_ROOT / "steel_defect_best.pt").resolve(),
    (REPO_ROOT / "runs").resolve(),
    (REPO_ROOT / "experiments" / "eval_yolo11n_val").resolve(),
    (REPO_ROOT / "experiments" / "combined_threshold_sweep").resolve(),
    (REPO_ROOT / "experiments" / "yolo11n_v2").resolve(),
    (REPO_ROOT / "experiments" / "v1_vs_v2_comparison").resolve(),
    (REPO_ROOT / "experiments" / "video_demo").resolve(),
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for experiment training or pre-flight dry-run verification."""
    parser = argparse.ArgumentParser(description="Run a controlled YOLO steel defect experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML training configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CUDA, dataset, weights, and output path without starting training.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional path to an incomplete checkpoint (e.g. experiments/yolo11s_v1/weights/last.pt).",
    )
    return parser.parse_args()


def load_training_config(config_path: Path) -> dict:
    """Load and validate required keys from a YAML training configuration."""
    resolved = config_path if config_path.is_absolute() else (REPO_ROOT / config_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Training config not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in {resolved}, got {type(cfg).__name__}")
    for required in ("model", "data", "project", "name", "epochs", "batch", "imgsz", "optimizer"):
        if required not in cfg:
            raise KeyError(f"Missing required config key: '{required}'")
    return cfg


def verify_cuda(device_arg: int | str) -> dict:
    """Verify CUDA GPU availability and return device diagnostics."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Refusing CPU training.")
    device_index = int(device_arg) if isinstance(device_arg, (int, str)) and str(device_arg).isdigit() else 0
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested CUDA device {device_index}, found {torch.cuda.device_count()} device(s).")
    props = torch.cuda.get_device_properties(device_index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    return {
        "device_index": device_index,
        "name": props.name,
        "total_vram_mb": total_bytes // (1024 * 1024),
        "free_vram_mb": free_bytes // (1024 * 1024),
        "torch_version": torch.__version__,
    }


def verify_dataset(data_yaml: Path) -> dict:
    """Verify dataset paths, image/label counts, and exact 6-class ordering."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    data_info = check_det_dataset(str(data_yaml))
    names_map = data_info.get("names", {})
    ordered_names = [names_map[i] for i in sorted(names_map)]
    if ordered_names != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected class names: {ordered_names} != {EXPECTED_CLASSES}")

    split_counts = {}
    for split in ("train", "val", "test"):
        img_dir = Path(data_info[split])
        lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        if not img_dir.exists() or not lbl_dir.exists():
            raise FileNotFoundError(f"Missing {split} images/labels dir: {img_dir} / {lbl_dir}")
        n_imgs = len([p for p in img_dir.iterdir() if p.is_file()])
        n_lbls = len(list(lbl_dir.glob("*.txt")))
        if n_imgs == 0 or n_imgs != n_lbls:
            raise RuntimeError(f"Split '{split}' mismatch: {n_imgs} images vs {n_lbls} labels")
        split_counts[split] = {"images": n_imgs, "labels": n_lbls, "dir": str(img_dir)}
    return {"yaml": str(data_yaml), "nc": data_info["nc"], "names": ordered_names, "splits": split_counts}


def verify_weights_and_output_safety(cfg: dict, resume_ckpt: Path | None) -> tuple[Path, Path]:
    """Ensure base pretrained weights exist and output folder never touches protected artifacts."""
    model_path = Path(cfg["model"])
    if not model_path.is_absolute():
        model_path = (REPO_ROOT / model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {model_path}")

    project_dir = Path(cfg["project"])
    if not project_dir.is_absolute():
        raise ValueError(f"'project' must be an absolute path: {project_dir}")
    out_dir = (project_dir / str(cfg["name"])).resolve()

    for protected in PROTECTED_PATHS:
        if out_dir == protected or protected in out_dir.parents or out_dir in protected.parents:
            raise RuntimeError(f"Refusing output dir conflicting with protected path ({protected}): {out_dir}")

    if model_path.resolve() == (REPO_ROOT / "steel_defect_best.pt").resolve() and resume_ckpt is None:
        raise RuntimeError("New experiments must start from pretrained base weights, not V1 steel_defect_best.pt.")

    if resume_ckpt is not None:
        resume_resolved = resume_ckpt if resume_ckpt.is_absolute() else (REPO_ROOT / resume_ckpt).resolve()
        if not resume_resolved.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_resolved}")
        return resume_resolved, out_dir

    if out_dir.exists() and not cfg.get("exist_ok", False):
        raise FileExistsError(
            f"Target directory already exists ({out_dir}) and exist_ok=False. "
            "Use --resume <checkpoint> or pick a distinct experiment name."
        )
    return model_path, out_dir


def format_preflight_report(
    gpu_info: dict,
    dataset_info: dict,
    weights_path: Path,
    out_dir: Path,
    cfg: dict,
    resume_mode: bool,
) -> list[str]:
    """Format pre-flight checks and complete hyperparameter dump."""
    lines = [
        "=" * 78,
        f"EXPERIMENT PRE-FLIGHT VERIFICATION: {cfg['name']}",
        "=" * 78,
        f"PyTorch: {gpu_info['torch_version']} | CUDA device {gpu_info['device_index']}: {gpu_info['name']}",
        f"VRAM: {gpu_info['free_vram_mb']} MB free / {gpu_info['total_vram_mb']} MB total",
        f"Mode: {'RESUME' if resume_mode else 'FRESH PRETRAINED START'} | Weights: {weights_path}",
        f"Output directory: {out_dir} (exist_ok={cfg.get('exist_ok', False)})",
        f"Dataset YAML: {dataset_info['yaml']} (nc={dataset_info['nc']})",
        f"Classes: {dataset_info['names']}",
    ]
    for split, info in dataset_info["splits"].items():
        lines.append(f"  {split:5s}: {info['images']} images, {info['labels']} labels ({info['dir']})")
    lines.append("-" * 78)
    lines.append("Complete training parameters:")
    for key, value in cfg.items():
        lines.append(f"  {key}: {value}")
    lines.append("=" * 78)
    return lines


def attach_run_log_callback(model: YOLO, preflight_lines: list[str], exp_name: str) -> None:
    """Attach FileHandler to Ultralytics LOGGER inside save_dir."""
    state: dict[str, logging.Handler | None] = {"handler": None}

    def _on_pretrain_routine_start(trainer) -> None:
        if state["handler"] is not None:
            return
        log_path = Path(trainer.save_dir) / f"{exp_name}.log"
        handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        LOGGER.addHandler(handler)
        state["handler"] = handler
        for line in preflight_lines:
            LOGGER.info(line)
        LOGGER.info(f"Saving complete training log to: {log_path}")

    def _on_train_end(trainer) -> None:
        handler = state.get("handler")
        if handler is not None:
            handler.flush()
            LOGGER.removeHandler(handler)
            handler.close()
            state["handler"] = None

    model.add_callback("on_pretrain_routine_start", _on_pretrain_routine_start)
    model.add_callback("on_train_end", _on_train_end)


def main() -> int:
    """Validate configuration and run (or dry-run) an experiment."""
    args = parse_args()
    cfg = load_training_config(args.config)
    gpu_info = verify_cuda(cfg.get("device", 0))
    dataset_info = verify_dataset(Path(cfg["data"]))
    weights_path, out_dir = verify_weights_and_output_safety(cfg, args.resume)

    train_kwargs = {k: v for k, v in cfg.items() if k not in {"model", "mode", "task"}}
    resolved_cfg = get_cfg(overrides={**train_kwargs, "model": str(weights_path), "mode": "train", "task": "detect"})
    resolved_save_dir = get_save_dir(resolved_cfg)
    if args.resume is None and resolved_save_dir != out_dir:
        raise RuntimeError(f"Resolved Ultralytics save_dir ({resolved_save_dir}) != expected ({out_dir})")

    preflight_lines = format_preflight_report(
        gpu_info=gpu_info,
        dataset_info=dataset_info,
        weights_path=weights_path,
        out_dir=out_dir,
        cfg=cfg,
        resume_mode=args.resume is not None,
    )
    print("\n".join(preflight_lines))

    model = YOLO(str(weights_path))
    print(f"Loaded weights cleanly: {weights_path} (checkpoint classes={len(model.names)})")
    print(f"Ultralytics schema validated | resolved save_dir: {resolved_save_dir}")

    if args.dry_run:
        print("DRY RUN COMPLETE: All checks passed. Training was NOT started.")
        return 0

    attach_run_log_callback(model, preflight_lines, str(cfg["name"]))
    if args.resume is not None:
        model.train(
            resume=True,
            workers=cfg["workers"],
            batch=cfg["batch"],
            device=cfg["device"],
            save_period=cfg["save_period"],
            plots=cfg["plots"],
        )
    else:
        model.train(**train_kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
