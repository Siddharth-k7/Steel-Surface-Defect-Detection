"""Interactive and CLI inference-only playground for YOLO26s steel defect detection."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO

try:
    from src.video_detection import (
        CLASS_COLORS_BGR,
        DEFAULT_OUTPUT_ROOT as VIDEO_DEFAULT_OUTPUT_ROOT,
        FALLBACK_COLOR_BGR,
        SUPPORTED_VIDEO_EXTS,
        draw_detection_boxes,
        extract_detections,
        process_video,
        resolve_device,
        resolve_output_path as resolve_video_output_path,
    )
except ImportError:
    from video_detection import (
        CLASS_COLORS_BGR,
        DEFAULT_OUTPUT_ROOT as VIDEO_DEFAULT_OUTPUT_ROOT,
        FALLBACK_COLOR_BGR,
        SUPPORTED_VIDEO_EXTS,
        draw_detection_boxes,
        extract_detections,
        process_video,
        resolve_device,
        resolve_output_path as resolve_video_output_path,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
STRIP_V2_WEIGHTS = (
    REPO_ROOT / "weights" / "strip_v2_best.pt"
    if (REPO_ROOT / "weights" / "strip_v2_best.pt").exists()
    else REPO_ROOT / "v2_strip" / "runs" / "exp_b_yolo26s_640" / "weights" / "best.pt"
)
DEFAULT_WEIGHTS = (
    REPO_ROOT / "experiments" / "yolo26s_v1" / "weights" / "best.pt"
    if (REPO_ROOT / "experiments" / "yolo26s_v1" / "weights" / "best.pt").exists()
    else STRIP_V2_WEIGHTS
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments" / "inference_playground"
STRIP_V2_OUTPUT_ROOT = REPO_ROOT / "v2_strip" / "video_outputs" / "gui_runs"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_ORDER = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
GT_BOX_COLOR_BGR = (50, 215, 50)
IGNORED_SUBDIRS = {"side_by_side", "annotated", "visual_panels"}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for GUI or headless batch image inference."""
    parser = argparse.ArgumentParser(
        description="Inference-only Steel Defect Image Playground (never trains or modifies weights)."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to saved YOLO model checkpoint (default: experiments/yolo26s_v1/weights/best.pt).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        nargs="+",
        default=None,
        help="Optional image file(s), folder(s), or a .mp4/.avi/.mov video to load on startup (or run in --no-gui mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root output directory for saved annotated predictions (default: experiments/inference_playground).",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold (default: 0.20).")
    parser.add_argument("--iou", type=float, default=0.40, help="NMS IoU threshold (default: 0.40).")
    parser.add_argument(
        "--conf-sweep",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of confidence thresholds to test in --no-gui mode without retraining.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', '0', 'cpu'). 'auto' selects CUDA 0 if available else CPU.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run headless inference and save side-by-side results + JSON summary without opening a window.",
    )
    return parser.parse_args()


def resolve_repo_path(path_arg: Path) -> Path:
    """Resolve relative paths against the repository root."""
    return path_arg if path_arg.is_absolute() else (REPO_ROOT / path_arg).resolve()


def collect_image_paths(sources: list[Path]) -> list[Path]:
    """Expand files and folders (with nested split fallback) into sorted image paths."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for raw in sources:
        resolved = resolve_repo_path(raw)
        if not resolved.exists():
            raise FileNotFoundError(f"Input path not found: {resolved}")
        if resolved.is_file():
            if resolved.suffix.lower() not in SUPPORTED_EXTS:
                raise ValueError(f"Unsupported image format: {resolved.name}")
            if resolved not in seen:
                seen.add(resolved)
                collected.append(resolved)
        elif resolved.is_dir():
            direct = [
                child
                for child in sorted(resolved.iterdir())
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS
            ]
            candidates = direct if direct else sorted(
                child
                for child in resolved.rglob("*")
                if child.is_file()
                and child.suffix.lower() in SUPPORTED_EXTS
                and not any(part in IGNORED_SUBDIRS for part in child.relative_to(resolved).parts[:-1])
            )
            for child in candidates:
                if child not in seen:
                    seen.add(child)
                    collected.append(child)
    return collected


def load_coco_gt_for_image(
    img_path: Path,
    coco_cache: dict[Path, dict[str, list[dict]]],
) -> list[dict]:
    """Look up optional COCO ground-truth boxes for an image without mixing into model predictions."""
    coco_candidates = [img_path.parent / "_annotations.coco.json", img_path.parent.parent / "_annotations.coco.json"]
    coco_json = next((p.resolve() for p in coco_candidates if p.exists()), None)
    if coco_json is None:
        return []

    if coco_json not in coco_cache:
        with coco_json.open("r", encoding="utf-8") as f:
            data = json.load(f)
        id_to_name = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
        id_to_file = {int(im["id"]): str(im["file_name"]) for im in data.get("images", [])}
        by_file: dict[str, list[dict]] = {}
        for ann in data.get("annotations", []):
            fname = id_to_file.get(int(ann["image_id"]))
            if not fname:
                continue
            bx, by, bw, bh = ann.get("bbox", [0.0, 0.0, 0.0, 0.0])
            by_file.setdefault(fname, []).append(
                {
                    "class_name": id_to_name.get(int(ann["category_id"]), f"cat_{ann['category_id']}"),
                    "xyxy": [round(float(bx), 2), round(float(by), 2), round(float(bx + bw), 2), round(float(by + bh), 2)],
                }
            )
        coco_cache[coco_json] = by_file

    return list(coco_cache[coco_json].get(img_path.name, []))


def resolve_coco_gt_for_image(
    img_path: Path,
    coco_cache: dict[Path, dict[str, list[dict]]],
    enabled: bool = True,
) -> tuple[bool, list[dict]]:
    """Return (has_coco_file, gt_boxes) without modifying or mixing into model predictions."""
    if not enabled:
        return False, []
    gt_boxes = load_coco_gt_for_image(img_path, coco_cache)
    has_coco = any((base / "_annotations.coco.json").resolve() in coco_cache for base in (img_path.parent, img_path.parent.parent))
    return has_coco, gt_boxes


def predict_raw_detections(
    model: YOLO,
    img_bgr: np.ndarray,
    nms_iou: float,
    imgsz: int,
    device: str,
    min_conf: float = 0.05,
) -> list[dict]:
    """Run inference once at low confidence so interactive threshold sliders filter instantly."""
    results = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=min_conf,
        iou=nms_iou,
        device=device,
        verbose=False,
        save=False,
    )
    names = {int(k): str(v) for k, v in model.names.items()}
    boxes = results[0].boxes if results else None
    return extract_detections(boxes, names, img_bgr.shape[1], img_bgr.shape[0])


def filter_detections(detections: list[dict], conf_thresh: float) -> list[dict]:
    """Filter cached detections by the active confidence threshold."""
    return [d for d in detections if d["confidence"] >= conf_thresh]


def summarize_counts(detections: list[dict], class_names: list[str]) -> tuple[int, dict[str, int]]:
    """Compute total detections and full per-class count dictionary."""
    counts = Counter({name: 0 for name in class_names})
    for det in detections:
        counts[det["class_name"]] += 1
    return len(detections), {name: int(counts[name]) for name in class_names}


def _fit_panel_dimensions(src_w: int, src_h: int, target_size: int = 520) -> tuple[int, int]:
    """Scale image dimensions cleanly while preserving aspect ratio for any input photo."""
    scale = max(target_size / max(src_w, 1), target_size / max(src_h, 1)) if max(src_w, src_h) < target_size else (
        min(target_size / src_w, target_size / src_h)
    )
    return max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))


def render_annotated_tile(
    img_bgr: np.ndarray,
    detections: list[dict],
    target_size: int = 520,
) -> tuple[np.ndarray, np.ndarray]:
    """Render aspect-preserving Original and Annotated image tiles of identical display size."""
    h, w = img_bgr.shape[:2]
    disp_w, disp_h = _fit_panel_dimensions(w, h, target_size=target_size)
    interp = cv2.INTER_CUBIC if disp_w >= w else cv2.INTER_AREA
    orig_disp = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=interp)
    ann_disp = orig_disp.copy()

    draw_detection_boxes(
        ann_disp,
        detections,
        scale_xy=(disp_w / w, disp_h / h),
        color_fn=lambda d: CLASS_COLORS_BGR.get(d["class_name"], FALLBACK_COLOR_BGR),
        label_fn=lambda d: f"{d['class_name']} {d['confidence']:.2f}",
    )
    return orig_disp, ann_disp


def render_gt_tile(
    orig_disp: np.ndarray,
    src_shape: tuple[int, int],
    gt_boxes: list[dict],
) -> np.ndarray:
    """Render a separate reference tile for external COCO ground-truth boxes."""
    h, w = src_shape
    disp_h, disp_w = orig_disp.shape[:2]
    gt_disp = orig_disp.copy()
    draw_detection_boxes(
        gt_disp,
        gt_boxes,
        scale_xy=(disp_w / w, disp_h / h),
        color_fn=lambda _b: GT_BOX_COLOR_BGR,
        label_fn=lambda b: f"[GT] {b['class_name']}",
    )
    return gt_disp


def compose_side_by_side(
    orig_disp: np.ndarray,
    ann_disp: np.ndarray,
    image_name: str,
    model_label: str,
    conf_thresh: float,
    nms_iou: float,
    total_dets: int,
    per_class: dict[str, int],
    gt_disp: np.ndarray | None = None,
    gt_boxes: list[dict] | None = None,
) -> np.ndarray:
    """Create a labeled Original | Annotated comparison image, plus optional separate GT row."""
    h, w = orig_disp.shape[:2]
    top_h = 34
    bot_h = 34
    gap = 8
    total_w = w * 2 + gap
    gt_section_h = (32 + h) if gt_disp is not None else 0
    canvas = np.full((top_h + h + bot_h + gt_section_h, total_w, 3), 26, dtype=np.uint8)

    title_left = f"ORIGINAL | {image_name}"
    while len(title_left) > 14 and cv2.getTextSize(title_left, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)[0][0] > max(60, w - 16):
        title_left = title_left[:-4] + "..."
    cv2.putText(canvas, title_left, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{model_label} | conf>={conf_thresh:.2f} iou={nms_iou:.2f} | total={total_dets}",
        (w + gap + 10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    canvas[top_h : top_h + h, :w] = orig_disp
    canvas[top_h : top_h + h, w : w + gap] = (210, 210, 210)
    canvas[top_h : top_h + h, w + gap :] = ann_disp

    nonzero_text = ", ".join(f"{k}: {v}" for k, v in per_class.items() if v > 0) or "No defects above threshold"
    cv2.putText(
        canvas,
        f"Counts -> {nonzero_text}",
        (10, top_h + h + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 240, 255),
        1,
        cv2.LINE_AA,
    )

    if gt_disp is not None:
        gt_y = top_h + h + bot_h
        gt_list = gt_boxes or []
        gt_counts = Counter(b["class_name"] for b in gt_list)
        cv2.line(canvas, (0, gt_y), (total_w - 1, gt_y), (90, 90, 90), 1)
        cv2.putText(
            canvas,
            f"GC10 GROUND TRUTH (Reference Only - NOT Model Output) | {len(gt_list)} box(es)",
            (10, gt_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 240, 120),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "COCO REFERENCE SUMMARY (Separate Label Space)",
            (w + gap + 10, gt_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (120, 240, 120),
            1,
            cv2.LINE_AA,
        )
        canvas[gt_y + 32 : gt_y + 32 + h, :w] = gt_disp
        canvas[gt_y + 32 : gt_y + 32 + h, w : w + gap] = (210, 210, 210)

        info_y = gt_y + 56
        cv2.putText(
            canvas,
            "Dataset GT (COCO annotations):",
            (w + gap + 12, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        info_y += 24
        if gt_counts:
            for cls_name, cnt in gt_counts.items():
                if info_y > gt_y + 32 + h - 30:
                    break
                cv2.putText(
                    canvas,
                    f"- [GT] {cls_name}: {cnt}",
                    (w + gap + 18, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (130, 235, 130),
                    1,
                    cv2.LINE_AA,
                )
                info_y += 20
        else:
            cv2.putText(
                canvas,
                "- (0 GT boxes annotated for this image)",
                (w + gap + 18, info_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (190, 190, 190),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "Note: Green [GT] boxes are reference only; top-right is YOLO26s.",
            (w + gap + 12, gt_y + 32 + h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 195, 210),
            1,
            cv2.LINE_AA,
        )

    return canvas


def prepare_run_output_dir(output_root: Path, label: str | None = None) -> Path:
    """Create a fresh run directory inside the playground output root without overwriting prior work."""
    root = resolve_repo_path(output_root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"run_{stamp}_{label}" if label else f"run_{stamp}"
    out_dir = (root / folder_name).resolve()
    suffix = 1
    while out_dir.exists():
        out_dir = (root / f"{folder_name}_{suffix}").resolve()
        suffix += 1
    (out_dir / "side_by_side").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotated").mkdir(parents=True, exist_ok=True)
    return out_dir


def run_batch_inference(
    model: YOLO,
    image_paths: list[Path],
    output_dir: Path,
    conf_thresh: float,
    nms_iou: float,
    imgsz: int,
    device: str,
    weights_path: Path,
    include_coco_gt: bool = True,
) -> dict:
    """Run inference over image_paths at (conf_thresh, nms_iou) and save side-by-side + annotated outputs."""
    names = [model.names[k] for k in sorted(model.names)]
    aggregate_counts: Counter = Counter({n: 0 for n in names})
    per_image_records: list[dict] = []
    coco_cache: dict[Path, dict[str, list[dict]]] = {}

    for idx, img_p in enumerate(image_paths, start=1):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_p}")
        raw_dets = predict_raw_detections(model, img_bgr, nms_iou, imgsz, device, min_conf=conf_thresh)
        dets = filter_detections(raw_dets, conf_thresh)
        total_dets, per_class = summarize_counts(dets, names)
        aggregate_counts.update(per_class)

        has_coco_file, gt_boxes = resolve_coco_gt_for_image(img_p, coco_cache, enabled=include_coco_gt)

        orig_disp, ann_disp = render_annotated_tile(img_bgr, dets, target_size=520)
        gt_disp = render_gt_tile(orig_disp, img_bgr.shape[:2], gt_boxes) if has_coco_file else None
        model_label = weights_path.parent.parent.name if weights_path.parent.name == "weights" else weights_path.stem
        panel = compose_side_by_side(
            orig_disp,
            ann_disp,
            img_p.name,
            model_label,
            conf_thresh,
            nms_iou,
            total_dets,
            per_class,
            gt_disp=gt_disp,
            gt_boxes=gt_boxes if has_coco_file else None,
        )

        stem = f"{idx:03d}_{img_p.stem}" if len(image_paths) > 1 else img_p.stem
        sbs_path = output_dir / "side_by_side" / f"{stem}_conf{conf_thresh:.2f}.png"
        ann_path = output_dir / "annotated" / f"{stem}_conf{conf_thresh:.2f}.png"
        cv2.imwrite(str(sbs_path), panel)
        cv2.imwrite(str(ann_path), ann_disp)

        record = {
            "image": str(img_p),
            "total_detections": total_dets,
            "per_class_counts": per_class,
            "detections": dets,
            "side_by_side_output": str(sbs_path),
            "annotated_output": str(ann_path),
        }
        if has_coco_file:
            record["gc10_ground_truth_reference"] = gt_boxes
        per_image_records.append(record)

    summary = {
        "weights": str(weights_path),
        "device": device,
        "imgsz": imgsz,
        "conf": round(conf_thresh, 4),
        "iou": round(nms_iou, 4),
        "total_images": len(image_paths),
        "total_detections": int(sum(aggregate_counts.values())),
        "per_class_counts": {n: int(aggregate_counts[n]) for n in names},
        "images": per_image_records,
    }
    with (output_dir / "predictions_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


class DefectPlaygroundApp:
    """Simple desktop playground for interactive threshold exploration and side-by-side inspection."""

    def __init__(
        self,
        root: tk.Tk,
        model: YOLO,
        weights_path: Path,
        output_root: Path,
        init_images: list[Path],
        init_conf: float,
        init_iou: float,
        imgsz: int,
        device: str,
        init_video: Path | None = None,
    ) -> None:
        self.root = root
        self.model = model
        self.weights_path = weights_path
        self.output_root = output_root
        self.imgsz = imgsz
        self.device = device
        self.v1_class_names = [model.names[k] for k in sorted(model.names)]
        self.class_names = list(self.v1_class_names)

        self.engine_choices = [
            ("factory_unified_15cls", "Factory A->C: Unified 15-Class (YOLOv8s)"),
            ("factory_gc10_yolo26s", "Factory A->C: GC10 10-Class (YOLO26s)"),
            ("factory_neu_yolo26s_v1", "Factory A->C: NEU 6-Class (V1)"),
            ("v1_single_stage", "V1 Single-Stage Only (YOLO26s)"),
            ("strip_v2_640", "Strip V2: 7-Class Cold-Strip (Exp B 640)"),
        ]
        self._engine_label_to_key = {lbl: key for key, lbl in self.engine_choices}
        self._engine_key_to_label = {key: lbl for key, lbl in self.engine_choices}
        self._factory_inspectors: dict[str, Any] = {}
        self._strip_v2_model: YOLO | None = None
        self._strip_v2_class_names: list[str] = []
        self.strip_v2_track_var = tk.BooleanVar(value=False)
        self.engine_mode_var = tk.StringVar(value=self._engine_key_to_label["strip_v2_640"])
        self.stage_a_summary_var = tk.StringVar(value="Stage A: disabled (Strip V2 Exp B 640)")
        self.cached_stage_ab_bgr: np.ndarray | None = None
        self.cached_stage_ab_meta: dict[str, Any] | None = None
        self._active_vid_is_factory: bool = False
        self.class_count_vars: dict[str, tk.StringVar] = {}
        self.class_counts_frame: ttk.Frame | None = None

        self.mode: str = "image"
        self.image_paths: list[Path] = init_images
        self.current_idx = 0
        self.current_bgr: np.ndarray | None = None
        self.cached_raw_dets: list[dict] = []
        self.cached_iou: float | None = None
        self.photo_ref: ImageTk.PhotoImage | None = None
        self.session_dir: Path | None = None
        self.coco_cache: dict[Path, dict[str, list[dict]]] = {}
        init_ref = init_video or (init_images[0] if init_images else None)
        self.last_browse_dir: Path = init_ref.parent if init_ref else REPO_ROOT

        self.video_path: Path | None = None
        self.video_cap: cv2.VideoCapture | None = None
        self.video_total_frames: int = 0
        self.video_fps: float = 12.0
        self.video_frame_idx: int = 0
        self.video_running: bool = False
        self.video_stop_event: threading.Event | None = None
        self.video_queue: queue.Queue = queue.Queue(maxsize=2)
        self.last_video_summary: dict | None = None

        self.conf_var = tk.DoubleVar(value=init_conf)
        self.iou_var = tk.DoubleVar(value=init_iou)
        self.show_gt_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(
            value=f"Loaded {weights_path.name} on device={device}. Select image(s), folder, or video."
        )
        self.video_status_var = tk.StringVar(value="Video: none selected (supports .mp4, .avi, .mov)")
        self.total_var = tk.StringVar(value="Total Detections: 0")
        self.class_count_vars = {name: tk.StringVar(value=f"{name}: 0") for name in self.class_names}

        self.root.title("Steel Defect Inference Playground (YOLO26s)")
        self.root.geometry("1180x710")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.saved_records: list[dict] = []
        self._build_ui()

        if init_video is not None:
            self._open_video_file(init_video)
        elif self.image_paths:
            self._load_current_image()

    def _build_ui(self) -> None:
        """Build clean single-window controls, video bar, side-by-side viewer, and per-class summary."""
        ctrl = ttk.Frame(self.root, padding=(10, 8, 10, 4))
        ctrl.pack(fill=tk.X)

        self.btn_sel_imgs = ttk.Button(ctrl, text="Select Image(s)", command=self.select_images)
        self.btn_sel_imgs.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_sel_dir = ttk.Button(ctrl, text="Select Folder", command=self.select_folder)
        self.btn_sel_dir.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(ctrl, text="< Prev", command=self.prev_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Next >", command=self.next_image).pack(side=tk.LEFT, padx=(2, 14))

        ttk.Label(ctrl, text="Confidence:").pack(side=tk.LEFT)
        self.conf_lbl = ttk.Label(ctrl, text=f"{self.conf_var.get():.2f}", width=5)
        self.conf_lbl.pack(side=tk.LEFT, padx=(2, 4))
        ttk.Scale(
            ctrl,
            from_=0.05,
            to=0.90,
            variable=self.conf_var,
            orient=tk.HORIZONTAL,
            length=180,
            command=self._on_conf_change,
        ).pack(side=tk.LEFT, padx=(0, 10))

        for preset in (0.15, 0.20, 0.30, 0.35):
            ttk.Button(ctrl, text=f"{preset:.2f}", width=5, command=lambda p=preset: self.set_conf(p)).pack(
                side=tk.LEFT, padx=1
            )

        ttk.Label(ctrl, text="  NMS IoU:").pack(side=tk.LEFT, padx=(8, 0))
        self.iou_lbl = ttk.Label(ctrl, text=f"{self.iou_var.get():.2f}", width=5)
        self.iou_lbl.pack(side=tk.LEFT, padx=(2, 4))
        iou_scale = ttk.Scale(
            ctrl,
            from_=0.10,
            to=0.85,
            variable=self.iou_var,
            orient=tk.HORIZONTAL,
            length=130,
            command=self._on_iou_slide,
        )
        iou_scale.pack(side=tk.LEFT, padx=(0, 12))
        iou_scale.bind("<ButtonRelease-1>", lambda _e: self._rerun_current_inference())

        ttk.Button(ctrl, text="Save Current", command=self.save_current).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(ctrl, text="Save All", command=self.save_all).pack(side=tk.RIGHT, padx=2)

        video_bar = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        video_bar.pack(fill=tk.X)
        self.btn_sel_vid = ttk.Button(video_bar, text="Select Video", command=self.select_video)
        self.btn_sel_vid.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_proc_vid = ttk.Button(
            video_bar, text="Process & Save Video", command=self.start_video_processing, state=tk.DISABLED
        )
        self.btn_proc_vid.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop_vid = ttk.Button(
            video_bar, text="Stop Video", command=self.stop_video_processing, state=tk.DISABLED
        )
        self.btn_stop_vid.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_sel_factory_vid = ttk.Button(
            video_bar, text="Open Factory Video (.ogv/.mp4)", command=self.select_any_video
        )
        self.btn_sel_factory_vid.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            video_bar,
            text="IoU Track (Strip V2)",
            variable=self.strip_v2_track_var,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(video_bar, textvariable=self.video_status_var, font=("Segoe UI", 9)).pack(side=tk.LEFT, fill=tk.X)

        body = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        body.pack(fill=tk.BOTH, expand=True)

        self.image_label = ttk.Label(body, anchor=tk.CENTER, background="#1a1a1a")
        self.image_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sidebar = ttk.Frame(body, width=305, padding=(12, 0, 0, 0))
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="Inspection Pipeline Mode", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.engine_combo = ttk.Combobox(
            sidebar,
            textvariable=self.engine_mode_var,
            values=[lbl for _, lbl in self.engine_choices],
            state="readonly",
            width=36,
        )
        self.engine_combo.pack(fill=tk.X, pady=(0, 4))
        self.engine_combo.bind("<<ComboboxSelected>>", self._on_engine_mode_change)
        ttk.Label(sidebar, textvariable=self.stage_a_summary_var, font=("Segoe UI", 8, "bold"), foreground="#1d6f42").pack(
            anchor=tk.W, pady=(0, 6)
        )

        ttk.Label(sidebar, textvariable=self.total_var, font=("Segoe UI", 11, "bold")).pack(anchor=tk.W, pady=(2, 4))
        ttk.Label(sidebar, text="Per-Class Detections", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.class_counts_frame = ttk.Frame(sidebar)
        self.class_counts_frame.pack(fill=tk.X, pady=(0, 4))
        self._rebuild_class_count_labels(self.class_names)

        ttk.Label(sidebar, text="Predicted Defect Boxes", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(6, 2))
        self.det_listbox = tk.Listbox(sidebar, font=("Consolas", 9), height=8)
        self.det_listbox.pack(fill=tk.BOTH, expand=True)

        ttk.Checkbutton(
            sidebar,
            text="Show COCO GT Panel (Reference)",
            variable=self.show_gt_var,
            command=self._refresh_view,
        ).pack(anchor=tk.W, pady=(8, 2))
        ttk.Label(sidebar, text="Dataset GT Boxes (Reference Only)", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(2, 2))
        self.gt_listbox = tk.Listbox(sidebar, font=("Consolas", 9), height=5)
        self.gt_listbox.pack(fill=tk.X, expand=False)

        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 4))
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _on_conf_change(self, _val: str) -> None:
        self.conf_lbl.config(text=f"{self.conf_var.get():.2f}")
        self._refresh_view()

    def _on_iou_slide(self, _val: str) -> None:
        self.iou_lbl.config(text=f"{self.iou_var.get():.2f}")

    def set_conf(self, preset: float) -> None:
        self.conf_var.set(preset)
        self.conf_lbl.config(text=f"{preset:.2f}")
        self._refresh_view()

    def _release_video_cap(self) -> None:
        if self.video_cap is not None:
            self.video_cap.release()
            self.video_cap = None

    def _on_close(self) -> None:
        if self.video_stop_event is not None:
            self.video_stop_event.set()
        self._release_video_cap()
        self.root.destroy()

    def _active_engine_key(self) -> str:
        return self._engine_label_to_key.get(self.engine_mode_var.get(), "factory_unified_15cls")

    def _is_factory_mode(self) -> bool:
        return self._active_engine_key().startswith("factory_")

    def _is_strip_v2_mode(self) -> bool:
        return self._active_engine_key() == "strip_v2_640"

    def _get_strip_v2_model(self) -> YOLO:
        if self._strip_v2_model is None:
            if not STRIP_V2_WEIGHTS.exists():
                raise FileNotFoundError(f"Strip V2 checkpoint not found: {STRIP_V2_WEIGHTS}")
            self.status_var.set(f"Loading Strip V2 ({STRIP_V2_WEIGHTS.parent.parent.name}) on {self.device}...")
            self.root.update_idletasks()
            loaded = YOLO(str(STRIP_V2_WEIGHTS))
            self._strip_v2_model = loaded
            self._strip_v2_class_names = [loaded.names[k] for k in sorted(loaded.names)]
        return self._strip_v2_model

    def _attach_strip_v2_tracking(self, summary: dict, json_path: Path) -> None:
        """Optional post-pass IoU tracking summary for Strip V2 videos (leaves video_detection.py untouched)."""
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from v2_strip.eval_scroll_videos import SimpleIoUTracker

        tracker = SimpleIoUTracker(iou_thr=0.20, max_age=4)
        cls_to_id = {name: i for i, name in enumerate(summary["model"]["classes"])}
        for fr in summary.get("frames", []):
            dets = fr.get("detections", [])
            if dets:
                boxes = np.asarray([d["xyxy"] for d in dets], dtype=np.float32)
                cids = np.asarray([int(d.get("class_id", cls_to_id.get(d["class_name"], 0))) for d in dets], dtype=np.int64)
                confs = np.asarray([float(d["confidence"]) for d in dets], dtype=np.float32)
                tids = tracker.update(boxes, cids, confs, int(fr["frame_index"]))
                for d, tid in zip(dets, tids):
                    d["track_id"] = int(tid)
        per_cls_tracks: Counter = Counter()
        for tr in tracker.tracks.values():
            per_cls_tracks[summary["model"]["classes"][tr["cid"]]] += 1
        summary["tracking"] = {
            "enabled": True,
            "method": "SimpleIoUTracker(iou_thr=0.20, max_age=4)",
            "unique_tracks": int(len(tracker.tracks)),
            "per_class_tracks": {c: int(per_cls_tracks[c]) for c in summary["model"]["classes"]},
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def _get_factory_inspector(self):
        key = self._active_engine_key()
        preset = key.removeprefix("factory_")
        if preset not in self._factory_inspectors:
            try:
                from steel_factory_pipeline import SteelFactoryInspector
            except ImportError as exc:
                raise ImportError(
                    "Factory A->C (Stage A / YOLOE) is archived in ../Steel_project_archive. "
                    "Select 'Strip V2' or 'V1 Single-Stage' mode instead."
                ) from exc

            self.status_var.set(f"Loading Stage A (YOLOE) + Stage C ({preset}) on {self.device}...")
            self.root.update_idletasks()
            self._factory_inspectors[preset] = SteelFactoryInspector(
                stage_c_preset=preset,
                device=self.device,
                imgsz=self.imgsz,
                conf=0.05,
                iou=round(float(self.iou_var.get()), 2),
            )
        return self._factory_inspectors[preset]

    def _rebuild_class_count_labels(self, names: list[str]) -> None:
        if self.class_counts_frame is None:
            return
        for child in self.class_counts_frame.winfo_children():
            child.destroy()
        self.class_count_vars = {}
        two_cols = len(names) > 8
        for idx, name in enumerate(names):
            var = tk.StringVar(value=f"{name[:13]:13s}: 0" if two_cols else f"{name:16s}: 0")
            self.class_count_vars[name] = var
            lbl = ttk.Label(
                self.class_counts_frame,
                textvariable=var,
                font=("Consolas", 8 if two_cols else 10),
            )
            if two_cols:
                lbl.grid(row=idx // 2, column=idx % 2, sticky=tk.W, padx=(0, 6))
            else:
                lbl.grid(row=idx, column=0, sticky=tk.W, pady=1)

    def _on_engine_mode_change(self, _event=None) -> None:
        if self.video_running:
            return
        if self._is_factory_mode():
            try:
                inspector = self._get_factory_inspector()
            except ImportError as exc:
                messagebox.showinfo("Archived Pipeline Mode", str(exc))
                self.engine_mode_var.set(self._engine_key_to_label["strip_v2_640"])
                self._get_strip_v2_model()
                self.class_names = list(self._strip_v2_class_names)
                self.stage_a_summary_var.set("Stage A: disabled (Strip V2 Exp B 640)")
            else:
                self.class_names = [inspector.defect_names[k] for k in sorted(inspector.defect_names)]
                self.stage_a_summary_var.set(f"Stage A: YOLOE active | {inspector.preset_key}")
        elif self._is_strip_v2_mode():
            self._get_strip_v2_model()
            self.class_names = list(self._strip_v2_class_names)
            self.stage_a_summary_var.set("Stage A: disabled (Strip V2 Exp B 640)")
        else:
            self.class_names = list(self.v1_class_names)
            self.stage_a_summary_var.set("Stage A: disabled (V1 Single-Stage)")
        self._rebuild_class_count_labels(self.class_names)
        self.cached_iou = None
        self.cached_stage_ab_bgr = None
        self.cached_stage_ab_meta = None
        if self.current_bgr is not None:
            self._rerun_current_inference()

    def select_any_video(self) -> None:
        if self.video_running:
            return
        path = filedialog.askopenfilename(
            title="Select Factory or Steel Inspection Video",
            initialdir=str(self.last_browse_dir),
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.ogv *.webm *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self._open_video_file(Path(path))

    def _set_video_controls_running(self, running: bool) -> None:
        self.video_running = running
        idle_state = tk.DISABLED if running else tk.NORMAL
        for btn in (self.btn_sel_imgs, self.btn_sel_dir, self.btn_sel_vid, self.btn_sel_factory_vid):
            btn.config(state=idle_state)
        self.engine_combo.config(state="disabled" if running else "readonly")
        self.btn_proc_vid.config(state=tk.DISABLED if running or self.video_path is None else tk.NORMAL)
        self.btn_stop_vid.config(state=tk.NORMAL if running else tk.DISABLED)

    def select_images(self) -> None:
        if self.video_running:
            return
        paths = filedialog.askopenfilenames(
            title="Select Steel Defect Image(s)",
            initialdir=str(self.last_browse_dir),
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")],
        )
        if not paths:
            return
        self._release_video_cap()
        self.mode = "image"
        self.image_paths = [Path(p) for p in paths]
        self.last_browse_dir = self.image_paths[0].parent
        self.current_idx = 0
        self.btn_proc_vid.config(state=tk.DISABLED)
        self._load_current_image()

    def select_folder(self) -> None:
        if self.video_running:
            return
        folder = filedialog.askdirectory(
            title="Select Folder of Steel Images",
            initialdir=str(self.last_browse_dir),
        )
        if not folder:
            return
        self.last_browse_dir = Path(folder)
        images = collect_image_paths([Path(folder)])
        if not images:
            messagebox.showwarning("No Images", f"No supported images found in:\n{folder}")
            return
        self._release_video_cap()
        self.mode = "image"
        self.image_paths = images
        self.current_idx = 0
        self.btn_proc_vid.config(state=tk.DISABLED)
        self._load_current_image()

    def select_video(self) -> None:
        if self.video_running:
            return
        path = filedialog.askopenfilename(
            title="Select Steel Inspection Video",
            initialdir=str(self.last_browse_dir),
            filetypes=[("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")],
        )
        if not path:
            return
        self._open_video_file(Path(path))

    def _open_video_file(self, video_path: Path) -> None:
        resolved = resolve_repo_path(video_path)
        if not resolved.exists():
            messagebox.showerror("Video Not Found", f"Video file not found:\n{resolved}")
            return
        if resolved.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
            messagebox.showerror("Unsupported Format", f"Supported formats: {sorted(SUPPORTED_VIDEO_EXTS)}")
            return
        cap = cv2.VideoCapture(str(resolved))
        if not cap.isOpened():
            messagebox.showerror("Open Error", f"Could not open video:\n{resolved}")
            return

        self._release_video_cap()
        self.video_cap = cap
        self.video_path = resolved
        self.last_browse_dir = resolved.parent
        self.video_total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.video_fps = fps if (fps and np.isfinite(fps) and 0 < fps <= 240) else 12.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.mode = "video"
        self.video_frame_idx = 0
        self.btn_proc_vid.config(state=tk.NORMAL)
        self.video_status_var.set(
            f"Video: {resolved.name} | {w}x{h} @ {self.video_fps:.1f} FPS | {self.video_total_frames or '?'} frames"
        )
        self._load_video_frame(0)

    def _load_video_frame(self, frame_idx: int) -> None:
        if self.video_cap is None or self.video_path is None:
            return
        max_idx = max(0, self.video_total_frames - 1)
        idx = max(0, min(frame_idx, max_idx)) if self.video_total_frames > 0 else max(0, frame_idx)
        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.video_cap.read()
        if not ok or frame is None:
            messagebox.showerror("Frame Read Error", f"Could not read frame {idx + 1} from:\n{self.video_path.name}")
            return
        self.video_frame_idx = idx
        self.current_bgr = frame
        self._rerun_current_inference()

    def prev_image(self) -> None:
        if self.video_running:
            return
        if self.mode == "video" and self.video_cap is not None:
            target = (self.video_frame_idx - 1) if self.video_frame_idx > 0 else max(0, self.video_total_frames - 1)
            self._load_video_frame(target)
            return
        if not self.image_paths:
            return
        self.current_idx = (self.current_idx - 1) % len(self.image_paths)
        self._load_current_image()

    def next_image(self) -> None:
        if self.video_running:
            return
        if self.mode == "video" and self.video_cap is not None:
            target = (self.video_frame_idx + 1) % max(1, self.video_total_frames)
            self._load_video_frame(target)
            return
        if not self.image_paths:
            return
        self.current_idx = (self.current_idx + 1) % len(self.image_paths)
        self._load_current_image()

    def _load_current_image(self) -> None:
        if not self.image_paths:
            return
        img_p = self.image_paths[self.current_idx]
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            messagebox.showerror("Load Error", f"Could not read image:\n{img_p}")
            return
        self.current_bgr = bgr
        self._rerun_current_inference()

    def _rerun_current_inference(self) -> None:
        if self.current_bgr is None or self.video_running:
            return
        cur_iou = round(float(self.iou_var.get()), 2)
        if self._is_factory_mode():
            inspector = self._get_factory_inspector()
            desired_names = [inspector.defect_names[k] for k in sorted(inspector.defect_names)]
            if desired_names != self.class_names:
                self.class_names = desired_names
                self._rebuild_class_count_labels(self.class_names)
            f_res = inspector.inspect_frame(self.current_bgr, frame_index=0, conf=0.05, iou=cur_iou)
            ab = f_res.stage_ab
            vis = self.current_bgr.copy()
            if ab.steel_mask is not None and ab.steel_mask.any() and ab.mode == "segmented":
                ov = vis.copy()
                ov[ab.steel_mask] = (45, 200, 60)
                vis = cv2.addWeighted(ov, 0.18, vis, 0.82, 0.0)
            if ab.exclude_mask is not None and ab.exclude_mask.any():
                ov2 = vis.copy()
                ov2[ab.exclude_mask] = (40, 40, 210)
                vis = cv2.addWeighted(ov2, 0.12, vis, 0.88, 0.0)
            for roi in ab.rois:
                rx1, ry1, rx2, ry2 = roi["bbox_xyxy"]
                cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 235, 255), 2)
            self.cached_stage_ab_bgr = vis
            self.cached_stage_ab_meta = {
                "mode": ab.mode,
                "steel_coverage": ab.steel_coverage,
                "roi_count": len(ab.rois),
                "preset": inspector.preset_key,
            }
            self.stage_a_summary_var.set(
                f"Stage A: {ab.mode} | Steel {ab.steel_coverage * 100:.1f}% | {len(ab.rois)} ROI(s)"
            )
            self.cached_raw_dets = [
                {
                    "class_id": d["class_id"],
                    "class_name": d["class_name"],
                    "confidence": d["confidence"],
                    "xyxy": d["bbox_xyxy"],
                }
                for d in f_res.defects
            ]
        elif self._is_strip_v2_mode():
            strip_model = self._get_strip_v2_model()
            if self._strip_v2_class_names != self.class_names:
                self.class_names = list(self._strip_v2_class_names)
                self._rebuild_class_count_labels(self.class_names)
            self.cached_stage_ab_bgr = None
            self.cached_stage_ab_meta = None
            self.stage_a_summary_var.set("Stage A: disabled (Strip V2 Exp B 640)")
            self.cached_raw_dets = predict_raw_detections(
                strip_model, self.current_bgr, cur_iou, self.imgsz, self.device, min_conf=0.05
            )
        else:
            self.cached_stage_ab_bgr = None
            self.cached_stage_ab_meta = None
            self.stage_a_summary_var.set("Stage A: disabled (V1 Single-Stage)")
            self.cached_raw_dets = predict_raw_detections(
                self.model, self.current_bgr, cur_iou, self.imgsz, self.device, min_conf=0.05
            )
        self.cached_iou = cur_iou
        self._refresh_view()

    def _update_panel_and_sidebar(
        self,
        bgr: np.ndarray,
        dets: list[dict],
        display_name: str,
        conf: float,
        iou: float,
        has_coco: bool = False,
        gt_boxes: list[dict] | None = None,
        show_gt_panel: bool = False,
        gt_empty_msg: str = "  (No COCO GT file for image)",
        stage_ab_bgr: np.ndarray | None = None,
    ) -> tuple[int, dict[str, int]]:
        total, per_class = summarize_counts(dets, self.class_names)
        tile_target = 260 if (show_gt_panel and bgr.shape[0] * 1.5 > bgr.shape[1]) else 420
        ann_source = stage_ab_bgr if stage_ab_bgr is not None else bgr
        orig_disp, _ = render_annotated_tile(bgr, [], target_size=tile_target)
        _, ann_disp = render_annotated_tile(ann_source, dets, target_size=tile_target)
        gt_list = gt_boxes or []
        gt_disp = render_gt_tile(orig_disp, bgr.shape[:2], gt_list) if show_gt_panel else None
        if self._is_factory_mode() and stage_ab_bgr is not None:
            model_label = f"Factory:{self._active_engine_key().removeprefix('factory_')}"
        elif self._is_strip_v2_mode():
            model_label = "strip_v2_exp_b_640"
        else:
            model_label = (
                self.weights_path.parent.parent.name
                if self.weights_path.parent.name == "weights"
                else self.weights_path.stem
            )
        panel_bgr = compose_side_by_side(
            orig_disp,
            ann_disp,
            display_name,
            model_label,
            conf,
            iou,
            total,
            per_class,
            gt_disp=gt_disp,
            gt_boxes=gt_list if show_gt_panel else None,
        )
        panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        self.photo_ref = ImageTk.PhotoImage(Image.fromarray(panel_rgb))
        self.image_label.config(image=self.photo_ref)

        two_cols = len(self.class_names) > 8
        self.total_var.set(f"Total Detections: {total}")
        for name in self.class_names:
            val = per_class.get(name, 0)
            if name in self.class_count_vars:
                fmt = f"{name[:13]:13s}: {val}" if two_cols else f"{name:16s}: {val}"
                self.class_count_vars[name].set(fmt)

        self.det_listbox.delete(0, tk.END)
        for i, d in enumerate(dets, start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
            self.det_listbox.insert(tk.END, f"{i:2d}. {d['class_name']} ({d['confidence']:.2f}) [{x1},{y1},{x2},{y2}]")

        self.gt_listbox.delete(0, tk.END)
        if not has_coco:
            self.gt_listbox.insert(tk.END, gt_empty_msg)
        elif not gt_list:
            self.gt_listbox.insert(tk.END, "  (0 GT boxes annotated)")
        else:
            for i, g in enumerate(gt_list, start=1):
                x1, y1, x2, y2 = [int(round(v)) for v in g["xyxy"]]
                self.gt_listbox.insert(tk.END, f"{i:2d}. [GT] {g['class_name']} [{x1},{y1},{x2},{y2}]")
        return total, per_class

    def _refresh_view(self) -> None:
        if self.current_bgr is None or self.video_running:
            return
        if self.mode == "image" and not self.image_paths:
            return
        if self.mode == "video" and self.video_path is None:
            return

        conf = round(float(self.conf_var.get()), 2)
        iou = round(float(self.iou_var.get()), 2)
        if self.cached_iou != iou:
            self._rerun_current_inference()
            return

        dets = filter_detections(self.cached_raw_dets, conf)
        if self.mode == "video" and self.video_path is not None:
            total_str = str(self.video_total_frames) if self.video_total_frames > 0 else "?"
            disp_name = f"{self.video_path.name} (F {self.video_frame_idx + 1}/{total_str})"
            total, _ = self._update_panel_and_sidebar(
                self.current_bgr,
                dets,
                disp_name,
                conf,
                iou,
                has_coco=False,
                gt_empty_msg="  (Video mode - no COCO GT)",
                stage_ab_bgr=self.cached_stage_ab_bgr,
            )
            self.status_var.set(
                f"Video Frame {self.video_frame_idx + 1}/{total_str}: {self.video_path.name} | "
                f"conf={conf:.2f} | iou={iou:.2f} | frame_dets={total}"
            )
            return

        img_p = self.image_paths[self.current_idx]
        has_coco, gt_boxes = resolve_coco_gt_for_image(img_p, self.coco_cache, enabled=True)
        show_gt_panel = has_coco and bool(self.show_gt_var.get())
        total, _ = self._update_panel_and_sidebar(
            self.current_bgr,
            dets,
            img_p.name,
            conf,
            iou,
            has_coco=has_coco,
            gt_boxes=gt_boxes,
            show_gt_panel=show_gt_panel,
            stage_ab_bgr=self.cached_stage_ab_bgr,
        )
        gt_suffix = f" | GT={len(gt_boxes)}" if has_coco else ""
        ab_suffix = (
            f" | StageA={self.cached_stage_ab_meta['mode']}"
            if self.cached_stage_ab_meta is not None
            else ""
        )
        self.status_var.set(
            f"Image {self.current_idx + 1}/{len(self.image_paths)}: {img_p.name} | "
            f"conf={conf:.2f} | iou={iou:.2f} | total={total}{ab_suffix}{gt_suffix}"
        )

    def start_video_processing(self) -> None:
        if self.video_running or self.video_path is None:
            return
        conf = round(float(self.conf_var.get()), 2)
        iou = round(float(self.iou_var.get()), 2)
        is_factory = self._is_factory_mode()
        is_strip_v2 = self._is_strip_v2_mode()
        self._active_vid_is_factory = is_factory

        self._release_video_cap()
        self.video_stop_event = threading.Event()
        while not self.video_queue.empty():
            try:
                self.video_queue.get_nowait()
            except queue.Empty:
                break

        self._set_video_controls_running(True)
        video_src = self.video_path
        stop_evt = self.video_stop_event

        if is_factory:
            from datetime import datetime
            from steel_factory_pipeline import (
                DEFAULT_OUTPUT_ROOT as FACTORY_OUTPUT_ROOT,
                process_factory_video,
            )

            inspector = self._get_factory_inspector()
            desired_names = [inspector.defect_names[k] for k in sorted(inspector.defect_names)]
            if desired_names != self.class_names:
                self.class_names = desired_names
                self._rebuild_class_count_labels(self.class_names)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_root = self.output_root if self.output_root != DEFAULT_OUTPUT_ROOT else FACTORY_OUTPUT_ROOT
            out_mp4 = (out_root / f"{video_src.stem}_{inspector.preset_key}_{stamp}" / f"{video_src.stem}_factory_annotated.mp4").resolve()
            self.video_status_var.set(f"Factory Pipeline ({inspector.preset_key}) warming up on {self.device}...")
            self.status_var.set(f"Streaming Factory Pipeline -> {out_mp4}")

            def _on_factory_frame(info: dict) -> None:
                fres = info["frame_result"]
                ab = fres.stage_ab
                ann_src = None
                orig_bgr = None
                if fres.defects or ab.rois:
                    # Annotated image already composed by pipeline with HUD; also build canvas copy
                    pass
                # Send lightweight copy to UI queue using annotated header-cropped frame
                ann_full = info["annotated_frame_bgr"]
                h_full, w_full = ann_full.shape[:2]
                canvas_bgr = ann_full[74:h_full, :w_full] if h_full > 74 else ann_full
                dets_ui = [
                    {
                        "class_id": d["class_id"],
                        "class_name": d["class_name"],
                        "confidence": d["confidence"],
                        "xyxy": d["bbox_xyxy"],
                    }
                    for d in fres.defects
                ]
                payload = (
                    "FRAME",
                    {
                        "is_factory": True,
                        "frame_index": info["frame_index"] + 1,
                        "total_frames": info["total_frames"],
                        "elapsed_seconds": round(info["processed_frames"] / max(info["running_fps"], 0.1), 1),
                        "live_fps": info["running_fps"],
                        "stage_a_mode": info["stage_a_mode"],
                        "steel_coverage": info["steel_coverage"],
                        "orig_frame": canvas_bgr,
                        "stage_ab_bgr": canvas_bgr,
                        "detections": dets_ui,
                        "cumulative_per_class": info["per_class_totals"],
                        "conf": conf,
                        "iou": iou,
                    },
                )
                if self.video_queue.full():
                    try:
                        self.video_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.video_queue.put_nowait(payload)
                except queue.Full:
                    pass

            def _worker_factory() -> None:
                try:
                    summary = process_factory_video(
                        source_path=video_src,
                        output_path=out_mp4,
                        conf=conf,
                        iou=iou,
                        imgsz=self.imgsz,
                        device=self.device,
                        enable_tracking=True,
                        inspector=inspector,
                        progress_callback=_on_factory_frame,
                        stop_event=stop_evt,
                    )
                    summary["is_factory"] = True
                    self.video_queue.put(("DONE", summary))
                except Exception as exc:
                    self.video_queue.put(("ERROR", str(exc)))

            threading.Thread(target=_worker_factory, daemon=True).start()
            self.root.after(30, self._poll_video_queue)
            return

        if is_strip_v2:
            strip_model = self._get_strip_v2_model()
            if self._strip_v2_class_names != self.class_names:
                self.class_names = list(self._strip_v2_class_names)
                self._rebuild_class_count_labels(self.class_names)
            active_model = strip_model
            active_weights = STRIP_V2_WEIGHTS
            enable_tracking = bool(self.strip_v2_track_var.get())
            out_root = self.output_root if self.output_root != DEFAULT_OUTPUT_ROOT else STRIP_V2_OUTPUT_ROOT
            out_mp4 = resolve_video_output_path(self.video_path, active_weights, None, output_root=out_root)
            self.video_status_var.set(f"Processing Strip V2: {self.video_path.name} on {self.device}...")
            self.status_var.set(f"Streaming Strip V2 video -> {out_mp4}")
        else:
            active_model = self.model
            active_weights = self.weights_path
            enable_tracking = False
            out_root = self.output_root if self.output_root != DEFAULT_OUTPUT_ROOT else VIDEO_DEFAULT_OUTPUT_ROOT
            out_mp4 = resolve_video_output_path(self.video_path, active_weights, None, output_root=out_root)
            self.video_status_var.set(f"Processing {self.video_path.name} (warming up model on {self.device})...")
            self.status_var.set(f"Streaming video -> {out_mp4}")

        def _on_frame(info: dict) -> None:
            payload = (
                "FRAME",
                {
                    "is_factory": False,
                    "frame_index": info["frame_index"],
                    "total_frames": info["total_frames"],
                    "elapsed_seconds": info["elapsed_seconds"],
                    "live_fps": info["live_fps"],
                    "orig_frame": info["orig_frame"],
                    "stage_ab_bgr": None,
                    "detections": info["detections"],
                    "cumulative_per_class": info["cumulative_per_class"],
                    "conf": conf,
                    "iou": iou,
                },
            )
            if self.video_queue.full():
                try:
                    self.video_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.video_queue.put_nowait(payload)
            except queue.Full:
                pass

        def _worker() -> None:
            try:
                summary = process_video(
                    weights_path=active_weights,
                    source_path=video_src,
                    output_path=out_mp4,
                    conf=conf,
                    iou=iou,
                    imgsz=self.imgsz,
                    device=self.device,
                    model=active_model,
                    progress_callback=_on_frame,
                    stop_event=stop_evt,
                )
                if is_strip_v2 and enable_tracking:
                    self._attach_strip_v2_tracking(summary, out_mp4.with_suffix(".json"))
                summary["is_factory"] = False
                self.video_queue.put(("DONE", summary))
            except Exception as exc:
                self.video_queue.put(("ERROR", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()
        self.root.after(30, self._poll_video_queue)

    def stop_video_processing(self) -> None:
        if self.video_running and self.video_stop_event is not None:
            self.video_stop_event.set()
            self.video_status_var.set("Stopping video cleanly at current frame...")

    def _poll_video_queue(self) -> None:
        latest_frame = None
        done_summary = None
        error_msg = None
        while True:
            try:
                kind, payload = self.video_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "FRAME":
                latest_frame = payload
            elif kind == "DONE":
                done_summary = payload
            elif kind == "ERROR":
                error_msg = payload

        if latest_frame is not None and self.video_path is not None:
            f_idx = latest_frame["frame_index"]
            f_tot = latest_frame["total_frames"] or "?"
            el_s = latest_frame["elapsed_seconds"]
            l_fps = latest_frame["live_fps"]
            cum_total = sum(latest_frame["cumulative_per_class"].values())
            is_fac = latest_frame.get("is_factory", False)
            dets_for_panel = [] if is_fac else latest_frame["detections"]
            self._update_panel_and_sidebar(
                latest_frame["orig_frame"],
                dets_for_panel,
                f"{self.video_path.name} (F {f_idx}/{f_tot})",
                latest_frame["conf"],
                latest_frame["iou"],
                has_coco=False,
                gt_empty_msg="  (Video mode - no COCO GT)",
                stage_ab_bgr=latest_frame.get("stage_ab_bgr"),
            )
            if is_fac:
                # Populate sidebar counts + det_listbox accurately without double-drawing boxes
                raw_dets = latest_frame["detections"]
                total_f, per_cls_f = summarize_counts(raw_dets, self.class_names)
                two_cols = len(self.class_names) > 8
                self.total_var.set(f"Total Detections: {total_f}")
                for name in self.class_names:
                    val = per_cls_f.get(name, 0)
                    if name in self.class_count_vars:
                        self.class_count_vars[name].set(
                            f"{name[:13]:13s}: {val}" if two_cols else f"{name:16s}: {val}"
                        )
                self.det_listbox.delete(0, tk.END)
                for i, d in enumerate(raw_dets, start=1):
                    x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
                    self.det_listbox.insert(tk.END, f"{i:2d}. {d['class_name']} ({d['confidence']:.2f}) [{x1},{y1},{x2},{y2}]")
                self.stage_a_summary_var.set(
                    f"Stage A: {latest_frame['stage_a_mode']} | Steel {latest_frame['steel_coverage'] * 100:.1f}%"
                )
            self.video_status_var.set(
                f"Streaming: F {f_idx}/{f_tot} | Elapsed {el_s:.1f}s | FPS {l_fps:.1f} | Cum. dets {cum_total}"
            )

        if error_msg is not None:
            self._set_video_controls_running(False)
            self.video_status_var.set(f"Video error: {error_msg}")
            messagebox.showerror("Video Inference Error", error_msg)
            return

        if done_summary is not None:
            self._set_video_controls_running(False)
            self.last_video_summary = done_summary
            if done_summary.get("is_factory"):
                summ = done_summary["summary"]
                out_mp4 = Path(done_summary["output_video"])
                json_path = Path(done_summary["json_report"])
                self.video_status_var.set(
                    f"Completed Factory Run: {summ['processed_frames']} frames | {summ['average_fps']:.1f} FPS | "
                    f"steel={summ['steel_present_frames']}f | dets={summ['total_detections']} (tracks={summ['unique_tracked_defects']})"
                )
                self.status_var.set(f"Saved Factory video -> {out_mp4} + {json_path.name}")
                if self.video_path is not None:
                    self._open_video_file(self.video_path)
                messagebox.showinfo(
                    "Factory Video Inspection Complete",
                    f"Processed frames: {summ['processed_frames']}\n"
                    f"Steel detected in: {summ['steel_present_frames']} frames (no-steel: {summ['no_steel_frames']})\n"
                    f"Average FPS: {summ['average_fps']:.2f}\n"
                    f"Total detections: {summ['total_detections']} | Unique defect tracks: {summ['unique_tracked_defects']}\n"
                    f"Per-class: {summ['per_class_total_detections']}\n\n"
                    f"Video: {out_mp4}\nJSON: {json_path}",
                )
                return
            vinfo = done_summary["video_info"]
            perf = done_summary["performance"]
            sc = done_summary["summary_counts"]
            out_mp4 = Path(vinfo["output"])
            json_path = out_mp4.with_suffix(".json")
            state_lbl = "Stopped early" if vinfo["cancelled"] else "Completed"
            track_info = done_summary.get("tracking")
            track_sfx = f" | tracks={track_info['unique_tracks']}" if track_info else ""
            track_line = f"Unique IoU tracks: {track_info['unique_tracks']} ({track_info['per_class_tracks']})\n" if track_info else ""
            self.video_status_var.set(
                f"{state_lbl}: {vinfo['frames_processed']} frames | proc={perf['processing_seconds']:.2f}s "
                f"({perf['average_processing_fps']:.1f} FPS) | total dets={sc['total_detections']}{track_sfx} | -> {out_mp4.name}"
            )
            self.status_var.set(f"Saved annotated video -> {out_mp4} + {json_path.name}")
            if self.video_path is not None:
                self._open_video_file(self.video_path)
            messagebox.showinfo(
                "Video Processing Complete",
                f"{state_lbl} ({vinfo['frames_processed']} frames)\n"
                f"Processing FPS: {perf['average_processing_fps']:.2f} (overall w/ warmup: {perf['overall_fps_including_warmup']:.2f})\n"
                f"Total detections: {sc['total_detections']}\n"
                f"{track_line}"
                f"Per-class: {sc['detections_per_class']}\n\n"
                f"Video: {out_mp4}\nJSON: {json_path}",
            )
            return

        if self.video_running:
            self.root.after(30, self._poll_video_queue)

    def _ensure_session_dir(self) -> Path:
        if self.session_dir is None:
            self.session_dir = prepare_run_output_dir(self.output_root, label="gui")
        return self.session_dir

    def save_current(self) -> None:
        if self.current_bgr is None or (self.mode == "image" and not self.image_paths):
            messagebox.showinfo("Nothing to Save", "Please load at least one image or video first.")
            return
        if self.video_running:
            return
        out_dir = self._ensure_session_dir()
        conf = round(float(self.conf_var.get()), 2)
        iou = round(float(self.iou_var.get()), 2)
        stage_ab_bgr = None
        if self._is_factory_mode():
            inspector = self._get_factory_inspector()
            fres = inspector.inspect_frame(self.current_bgr, frame_index=0, conf=conf, iou=iou)
            dets = [
                {
                    "class_id": d["class_id"],
                    "class_name": d["class_name"],
                    "confidence": d["confidence"],
                    "xyxy": d["bbox_xyxy"],
                }
                for d in fres.defects
            ]
            ab = fres.stage_ab
            vis = self.current_bgr.copy()
            if ab.steel_mask is not None and ab.steel_mask.any() and ab.mode == "segmented":
                ov = vis.copy()
                ov[ab.steel_mask] = (45, 200, 60)
                vis = cv2.addWeighted(ov, 0.18, vis, 0.82, 0.0)
            for roi in ab.rois:
                rx1, ry1, rx2, ry2 = roi["bbox_xyxy"]
                cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 235, 255), 2)
            stage_ab_bgr = vis
            model_label = f"Factory:{inspector.preset_key}"
        elif self._is_strip_v2_mode():
            strip_model = self._get_strip_v2_model()
            raw_dets = predict_raw_detections(strip_model, self.current_bgr, iou, self.imgsz, self.device, min_conf=conf)
            dets = filter_detections(raw_dets, conf)
            model_label = "strip_v2_exp_b_640"
        else:
            raw_dets = predict_raw_detections(self.model, self.current_bgr, iou, self.imgsz, self.device, min_conf=conf)
            dets = filter_detections(raw_dets, conf)
            model_label = (
                self.weights_path.parent.parent.name
                if self.weights_path.parent.name == "weights"
                else self.weights_path.stem
            )
        total, per_class = summarize_counts(dets, self.class_names)

        if self.mode == "video" and self.video_path is not None:
            src_label = f"{self.video_path} (frame {self.video_frame_idx + 1})"
            disp_name = f"{self.video_path.name} (F {self.video_frame_idx + 1})"
            stem = f"{self.video_path.stem}_f{self.video_frame_idx + 1:05d}"
            has_coco, gt_boxes = False, []
        else:
            img_p = self.image_paths[self.current_idx]
            src_label = str(img_p)
            disp_name = img_p.name
            stem = img_p.stem
            has_coco, gt_boxes = resolve_coco_gt_for_image(
                img_p, self.coco_cache, enabled=bool(self.show_gt_var.get())
            )

        orig_disp, _ = render_annotated_tile(self.current_bgr, [], target_size=520)
        _, ann_disp = render_annotated_tile(
            stage_ab_bgr if stage_ab_bgr is not None else self.current_bgr, dets, target_size=520
        )
        gt_disp = render_gt_tile(orig_disp, self.current_bgr.shape[:2], gt_boxes) if has_coco else None
        panel = compose_side_by_side(
            orig_disp,
            ann_disp,
            disp_name,
            model_label,
            conf,
            iou,
            total,
            per_class,
            gt_disp=gt_disp,
            gt_boxes=gt_boxes if has_coco else None,
        )
        tag = f"{len(self.saved_records) + 1:03d}_{stem}_conf{conf:.2f}.png"
        sbs_path = out_dir / "side_by_side" / tag
        ann_path = out_dir / "annotated" / tag
        cv2.imwrite(str(sbs_path), panel)
        cv2.imwrite(str(ann_path), ann_disp)

        record = {
            "image": src_label,
            "model_label": model_label,
            "conf": conf,
            "iou": iou,
            "total_detections": total,
            "per_class_counts": per_class,
            "detections": dets,
            "side_by_side_output": str(sbs_path),
            "annotated_output": str(ann_path),
        }
        if has_coco:
            record["gc10_ground_truth_reference"] = gt_boxes
        self.saved_records.append(record)
        agg = Counter({name: 0 for name in self.class_names})
        for rec in self.saved_records:
            agg.update(rec["per_class_counts"])
        with (out_dir / "predictions_summary.json").open("w", encoding="utf-8") as f:
            saved_weights = STRIP_V2_WEIGHTS if self._is_strip_v2_mode() else self.weights_path
            json.dump(
                {
                    "weights": str(saved_weights),
                    "device": self.device,
                    "imgsz": self.imgsz,
                    "total_saved_items": len(self.saved_records),
                    "total_detections": int(sum(agg.values())),
                    "per_class_counts": {n: int(agg[n]) for n in self.class_names},
                    "records": self.saved_records,
                },
                f,
                indent=2,
            )
        self.status_var.set(f"Saved {disp_name} ({total} dets @ conf={conf:.2f}) -> {out_dir}")

    def save_all(self) -> None:
        if self.mode == "video":
            self.start_video_processing()
            return
        if not self.image_paths:
            messagebox.showinfo("Nothing to Save", "Please load image(s) or a folder first.")
            return
        conf = round(float(self.conf_var.get()), 2)
        iou = round(float(self.iou_var.get()), 2)
        out_dir = prepare_run_output_dir(self.output_root, label="gui_batch")
        if self._is_factory_mode():
            inspector = self._get_factory_inspector()
            agg = Counter({n: 0 for n in self.class_names})
            recs = []
            for idx, img_p in enumerate(self.image_paths, start=1):
                bgr = cv2.imread(str(img_p))
                if bgr is None:
                    continue
                fres = inspector.inspect_frame(bgr, frame_index=idx - 1, conf=conf, iou=iou)
                dets = [
                    {
                        "class_id": d["class_id"],
                        "class_name": d["class_name"],
                        "confidence": d["confidence"],
                        "xyxy": d["bbox_xyxy"],
                    }
                    for d in fres.defects
                ]
                total, per_class = summarize_counts(dets, self.class_names)
                agg.update(per_class)
                vis = bgr.copy()
                if fres.stage_ab.steel_mask is not None and fres.stage_ab.steel_mask.any() and fres.stage_ab.mode == "segmented":
                    ov = vis.copy()
                    ov[fres.stage_ab.steel_mask] = (45, 200, 60)
                    vis = cv2.addWeighted(ov, 0.18, vis, 0.82, 0.0)
                for roi in fres.stage_ab.rois:
                    rx1, ry1, rx2, ry2 = roi["bbox_xyxy"]
                    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 235, 255), 2)
                orig_disp, _ = render_annotated_tile(bgr, [], target_size=520)
                _, ann_disp = render_annotated_tile(vis, dets, target_size=520)
                panel = compose_side_by_side(
                    orig_disp,
                    ann_disp,
                    img_p.name,
                    f"Factory:{inspector.preset_key}",
                    conf,
                    iou,
                    total,
                    per_class,
                )
                stem = f"{idx:03d}_{img_p.stem}" if len(self.image_paths) > 1 else img_p.stem
                sbs_p = out_dir / "side_by_side" / f"{stem}_conf{conf:.2f}.png"
                ann_p = out_dir / "annotated" / f"{stem}_conf{conf:.2f}.png"
                cv2.imwrite(str(sbs_p), panel)
                cv2.imwrite(str(ann_p), ann_disp)
                recs.append(
                    {
                        "image": str(img_p),
                        "stage_a_mode": fres.stage_ab.mode,
                        "steel_coverage": fres.stage_ab.steel_coverage,
                        "total_detections": total,
                        "per_class_counts": per_class,
                        "detections": dets,
                    }
                )
            summary = {
                "pipeline": f"Factory:{inspector.preset_key}",
                "total_images": len(recs),
                "total_detections": int(sum(agg.values())),
                "per_class_counts": {n: int(agg[n]) for n in self.class_names},
                "images": recs,
            }
            (out_dir / "predictions_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        elif self._is_strip_v2_mode():
            summary = run_batch_inference(
                model=self._get_strip_v2_model(),
                image_paths=self.image_paths,
                output_dir=out_dir,
                conf_thresh=conf,
                nms_iou=iou,
                imgsz=self.imgsz,
                device=self.device,
                weights_path=STRIP_V2_WEIGHTS,
                include_coco_gt=False,
            )
        else:
            summary = run_batch_inference(
                model=self.model,
                image_paths=self.image_paths,
                output_dir=out_dir,
                conf_thresh=conf,
                nms_iou=iou,
                imgsz=self.imgsz,
                device=self.device,
                weights_path=self.weights_path,
                include_coco_gt=bool(self.show_gt_var.get()),
            )
        self.status_var.set(
            f"Saved {summary['total_images']} images ({summary['total_detections']} total dets) -> {out_dir}"
        )
        messagebox.showinfo(
            "Batch Saved",
            f"Processed {summary['total_images']} images\n"
            f"Total detections: {summary['total_detections']}\n"
            f"Per-class: {summary['per_class_counts']}\n\nSaved to:\n{out_dir}",
        )


def main() -> int:
    """Load selected YOLO weights strictly for inference and run CLI or GUI playground."""
    args = parse_args()
    weights_path = resolve_repo_path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {weights_path}")

    device = resolve_device(args.device)
    model = YOLO(str(weights_path))

    factory_video_exts = SUPPORTED_VIDEO_EXTS | {".ogv", ".webm", ".mkv"}
    init_video: Path | None = None
    init_images: list[Path] = []
    if args.source:
        resolved_first = resolve_repo_path(args.source[0])
        if len(args.source) == 1 and resolved_first.is_file() and resolved_first.suffix.lower() in factory_video_exts:
            init_video = resolved_first
        else:
            init_images = collect_image_paths(args.source)

    if args.no_gui:
        if init_video is not None:
            thresholds = args.conf_sweep if args.conf_sweep else [args.conf]
            vid_root = args.output_dir if args.output_dir != DEFAULT_OUTPUT_ROOT else VIDEO_DEFAULT_OUTPUT_ROOT
            for conf_val in thresholds:
                out_vid = resolve_video_output_path(init_video, weights_path, None, output_root=vid_root)
                process_video(
                    weights_path=weights_path,
                    source_path=init_video,
                    output_path=out_vid,
                    conf=float(conf_val),
                    iou=float(args.iou),
                    imgsz=args.imgsz,
                    device=device,
                    model=model,
                )
            return 0
        if not init_images:
            raise ValueError("--source is required when running with --no-gui.")
        thresholds = args.conf_sweep if args.conf_sweep else [args.conf]
        for conf_val in thresholds:
            out_dir = prepare_run_output_dir(args.output_dir, label=f"conf{conf_val:.2f}")
            summary = run_batch_inference(
                model=model,
                image_paths=init_images,
                output_dir=out_dir,
                conf_thresh=float(conf_val),
                nms_iou=float(args.iou),
                imgsz=args.imgsz,
                device=device,
                weights_path=weights_path,
            )
            print(
                f"[conf={conf_val:.2f}, iou={args.iou:.2f}] images={summary['total_images']} | "
                f"total_detections={summary['total_detections']} | per_class={summary['per_class_counts']}"
            )
            print(f"  Saved outputs -> {out_dir}")
        return 0

    root = tk.Tk()
    DefectPlaygroundApp(
        root=root,
        model=model,
        weights_path=weights_path,
        output_root=args.output_dir,
        init_images=init_images,
        init_conf=args.conf,
        init_iou=args.iou,
        imgsz=args.imgsz,
        device=device,
        init_video=init_video,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
