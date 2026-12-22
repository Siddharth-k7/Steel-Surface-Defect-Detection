# Steel Strip Defect Detection (v2_strip) — Final Technical Report

> **Scope status:** Phases 1–4 complete. Selected production checkpoint: `v2_strip/runs/exp_b_yolo26s_640/weights/best.pt`. All existing V1 artifacts (`experiments/yolo26s_v1`, root weights, `datasets/GC10-DET/`, `neu_det_yolo_multilabel/`, `src/video_detection.py`) were preserved unchanged; `src/inference_playground.py` only gained an additive `"strip_v2_640"` mode with all existing modes intact.

---

## 1. Phase 1 Summary — Datasets, Class Map, Deduplication & Splits

### Sources
- **CR7-DET** (Zenodo `14263275`, `cc-by-4.0`): `4,140` cold-rolled grayscale `400×400` strip images, `11,020` YOLO `.txt` boxes (`60.2%` have min side `< 32 px`). MD5 verified (`adb0f1fd14a30cac7d1b2a16961cc8be`). Note: vertical-reflection symmetry artifact exists in many raw CR7 images (`self_symmetry_mae_le_5`: `fliph=2,059`, `flipv=1,455`, `rot180=1,104`).
- **GC10-DET** (reused read-only from `datasets/GC10-DET/`): `2,294` grayscale `2048×1000` images, `3,564` COCO boxes, `2` empty images.
- **NEU-DET** (reused read-only from `neu_det_yolo_multilabel/`): `1,800` grayscale `200×200` images, `4,187` raw boxes (`4,186` after exact dedup), `0` empty images.
- **Severstal (Kaggle):** Skipped for now (no Kaggle creds locally). Clean-image hooks will be supported in Phase 3 so defect-free Severstal images can be added later.

### Merged 7-Class Map (No Silent Drops)
| ID | Merged Class | CR7-DET | GC10-DET | NEU-DET |
| ---: | --- | --- | --- | --- |
| 0 | `scratch_linear` | `linear` (`1,517`) | *(none)* | `scratches` (`548`) |
| 1 | `inclusion` | `inclusion` (`1,840`) | `7_yiwu` (`347`) | `inclusion` (`1,011`) |
| 2 | `patch_spot` | `oil_spots` + `macular` (`3,175`) | `4_shuiban` + `5_youban` + `6_siban` (`1,807`) | `patches` (`878`) |
| 3 | `pit` | `pits` (`1,816`) | *(none)* | `pitted_surface` (`432`) |
| 4 | `dent_deformation` | `dents` (`1,226`) | `8_yahen` + `9_zhehen` + `10_yaozhed` (`303`) | *(none)* |
| 5 | `hole_punch` | `punching` (`1,285`) | `1_chongkong` + `3_yueyawan` (`594`) | *(none)* |
| 6 | `other` | *(none)* | `2_hanfeng` (`513`) | `crazing` + `rolled-in_scale` (`1,317`) |

### Duplicate, Leakage & Dihedral Audit
- **Exact SHA256 duplicates removed:** `60` groups / `60` extra copies (`59` in CR7-DET, `1` across original NEU-DET splits, `0` cross-dataset). Remaining unique images: **`8,174`**.
- **Strict near-duplicate clustering** (`32×32` grayscale `corr >= 0.990 AND MAE <= 2.5/255`): `0` cross-dataset pairs; `34` cross-original-split pairs inside NEU/GC10 (kept atomically inside the same new split).
- **Pre-training CR7-DET dihedral audit** (`v2_strip/audit_cr7_dihedral.py`, all 8 flip/rotation/transpose transforms): Found **`34` `fliph` + `3` `flipv` cross-split pairs** (`0` rot90/180/270/transpose) forming `7` cross-split clusters. **Re-split CR7-DET atomically by dihedral cluster** (`cr7_train=2,869`, `cr7_val=400`, `cr7_test=812`) and rebuilt both `exp_a/test_cr7_subset` and `exp_b_with_cr7_train` identically.
- **Post-resplit CR7-DET dihedral re-verification** (`v2_strip/cr7_dihedral_audit.json`, `4,081` unique images, `32×32` grayscale `corr >= 0.990 AND MAE <= 2.5/255`):
  - Within-split pairs: `id=481`, `fliph=80`, `flipv=33`, `rot90=0`, `rot180=0`, `rot270=0`, `transpose=0`, `transverse=0` (`3,731` clusters, `79` multi-image, largest `71`).
  - **Cross-split pairs across ALL 8 transforms: `0`** (`unique_cross_split_pairs=0`, `cross_split_dihedral_clusters=0`). No further re-split or re-training was required.

### Final Dataset Splits (`v2_strip/datasets/`)
- **`exp_a_zero_shot_cr7`:** `train=3,473` (`GC10: 1,946`, `NEU: 1,527`), `val=620` (`GC10: 348`, `NEU: 272`), `test_cr7_full=4,081`, `test_cr7_subset=812` (`2,175` boxes — exact same split as Exp B's `test_cr7`).
- **`exp_b_with_cr7_train`:** `train=6,342` (`base + 2,869 CR7`), `val=1,020` (`base + 400 CR7`), `val_cr7_only=400` (`1,092` boxes), `test_cr7=812` (`2,175` boxes).

---

## 2. Phase 2 Training Setup

- **Architecture & Pretrained Weights:** `YOLO26s` (`pretrained/yolo26s.pt`, `9,467,889` fused params, `20.8 GFLOPs`).
- **Optimizer & Schedule:** `AdamW`, `cos_lr=True`, `amp=True`, `seed=42`, `nbs=64`, `workers=2`, `cache=disk`. No hyperparameter tuning was performed on test splits.
  - **`exp_a_yolo26s_640`:** `imgsz=640`, `batch=16`, `epochs=45`, `patience=15`, `lr0=0.001`, `close_mosaic=10`. (`1.98 h` wall time including a ~`25 min` laptop sleep/throttle dip during Epochs 7–8; `~6.1 ms` inference / image.)
  - **`exp_b_yolo26s_640`:** Exact same settings on `exp_b_with_cr7_train`. (`~4.8 GB / 6 GB` VRAM; cleanly paused at Epoch 37 and resumed Epoch 38→45; `~6.0 ms` inference / image.)
  - **`exp_b_yolo26s_960`:** Fine-tuned from `exp_b_yolo26s_640/weights/best.pt` (`708/708` tensors transferred) at `imgsz=960`, `batch=4`, `epochs=8`, `lr0=0.0002`, `lrf=0.1`, `close_mosaic=2` (`640` `.npy` disk cache cleared first so native `2048×1000` GC10 images were read fresh). (`104.1 min`, `2.94 GB / 6 GB` VRAM, `~25.6 ms` inference / image in `.val()`.)
- **Augmentations (grayscale-safe, no color jitter):** `hsv_h=0.0, hsv_s=0.0, hsv_v=0.25`, `perspective=0.0005`, `scale=0.5`, `translate=0.1`, `fliplr=0.5`, `flipud=0.5`, `mosaic=1.0`, plus custom `StripPhotometricAugment` (brightness/contrast `p=0.50`, gamma LUT `p=0.35`, horizontal/vertical motion blur `k∈{3,5,7}` `p=0.25`). Confirmed visually in `train_batch0.jpg`. *(Note: parent process printed `calls=0` only because Windows `workers=2` pickled independent copies into worker subprocesses.)*

---

## 3. Phase 2 Evaluation Results (Official Ultralytics `.val()`)

> All numbers below use official Ultralytics `.val()` (`rect=True`, `multi_label=True`). `class 6 (other)` prediction counts on CR7 images come from `.predict(conf=0.001, iou=0.60, max_det=300)` across thresholds.

### Headline Cross-Dataset vs. In-Domain Comparison (`test_cr7_subset`, `812` imgs, `2,175` boxes)
| Model | Scope | `0..5 macro mAP50` | `mAP50-95` | `P` | `R` | `class 6 (other)` preds `>=0.25` (`imgs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **V1 Baseline** (`yolo26s_v1`, read-only) | `4` V1-covered classes (`0..3`)* | `0.0164` *(4-cls)* | `0.0063` | `0.0426` | `0.1672` | `328` (`133` imgs) |
| **Exp A `yolo26s_640`** | Zero-shot CR7 (`0..5`, no CR7 in train/val) | `0.2100` | `0.0753` | `0.3780` | `0.2410` | `26` (`24` imgs) |
| **Exp B `yolo26s_640`** | In-domain (`+ CR7_train`, `0..5`) | **`0.8885`** | **`0.5674`** | **`0.8655`** | **`0.8453`** | **`0`** (`0` imgs) |
| **Exp B `yolo26s_960`** | In-domain hi-res fine-tune (`8` ep, `0..5`) | `0.8731` | `0.5403` | `0.8229` | `0.8520` | **`0`** (`0` imgs) |

*\*V1 cannot predict `4: dent_deformation` or `5: hole_punch` (`N/A`). V1 `crazing` + `rolled-in_scale` predictions are counted as `class 6 (other)`.*

### Per-Class Results — Validation Splits
| Class | `Exp A 640` `val` (`620` imgs) `P / R / mAP50 / 50-95` | `Exp B 640` `val_comb` (`1,020` imgs) `P / R / mAP50 / 50-95` | `Exp B 960` `val_comb` (`1,020` imgs) `P / R / mAP50 / 50-95` |
| --- | --- | --- | --- |
| `0: scratch_linear` | `0.838 / 0.940 / 0.940 / 0.515` | `0.765 / 0.783 / 0.819 / 0.410` | `0.598 / 0.761 / 0.745 / 0.357` |
| `1: inclusion` | `0.770 / 0.650 / 0.762 / 0.380` | `0.732 / 0.691 / 0.770 / 0.396` | `0.714 / 0.680 / 0.749 / 0.370` |
| `2: patch_spot` | `0.820 / 0.715 / 0.801 / 0.414` | `0.776 / 0.796 / 0.844 / 0.505` | `0.767 / 0.798 / 0.832 / 0.469` |
| `3: pit` | `0.910 / 0.769 / 0.906 / 0.533` | `0.850 / 0.770 / 0.809 / 0.380` | `0.819 / 0.698 / 0.770 / 0.345` |
| `4: dent_deformation` | `0.692 / 0.478 / 0.562 / 0.228` | `0.878 / 0.856 / 0.888 / 0.678` | `0.818 / 0.832 / 0.884 / 0.661` |
| `5: hole_punch` | `0.861 / 0.978 / 0.952 / 0.552` | `0.913 / 0.964 / 0.962 / 0.706` | `0.906 / 0.972 / 0.974 / 0.709` |
| **`macro (0..5)`** | `0.815 / 0.755 / 0.821 / 0.437` | **`0.819 / 0.810 / 0.849 / 0.513`** | `0.770 / 0.790 / 0.826 / 0.485` |
| `6: other` *(GC10+NEU only)* | `0.809 / 0.486 / 0.696 / 0.328` | `0.732 / 0.545 / 0.682 / 0.312` | `0.762 / 0.409 / 0.616 / 0.276` |
| **`all (0..6)`** | `0.814 / 0.717 / 0.803 / 0.422` | **`0.807 / 0.772 / 0.825 / 0.484`** | `0.769 / 0.736 / 0.796 / 0.455` |

### Per-Class Results — Held-Out CR7-DET (`test_cr7` `812` imgs; plus `test_cr7_full` `4,081` imgs for V1 & Exp A)
| Class | `V1` (`subset`) `mAP50` | `V1` (`full`) `mAP50` | `Exp A 640` (`subset`) `P / R / mAP50` | `Exp A 640` (`full`) `P / R / mAP50` | `Exp B 640` (`test_cr7`) `P / R / mAP50 / 50-95` | `Exp B 960` (`test_cr7`) `P / R / mAP50 / 50-95` |
| --- | ---: | ---: | --- | --- | --- | --- |
| `0: scratch_linear` | `0.0065` | `0.0114` | `0.000 / 0.000 / 0.0055` | `0.000 / 0.000 / 0.0092` | **`0.803 / 0.714 / 0.794 / 0.337`** | `0.651 / 0.789 / 0.766 / 0.311` |
| `1: inclusion` | `0.0104` | `0.0146` | `0.045 / 0.116 / 0.0244` | `0.050 / 0.132 / 0.0294` | **`0.851 / 0.768 / 0.843 / 0.439`** | `0.809 / 0.765 / 0.803 / 0.397` |
| `2: patch_spot` | `0.0483` | `0.0419` | `0.484 / 0.571 / 0.4727` | `0.465 / 0.518 / 0.4205` | `0.829 / 0.884 / 0.926 / 0.628` | **`0.815 / 0.891 / 0.927 / 0.600`** |
| `3: pit` | `0.0005` | `0.0001` | `1.000 / 0.000 / 0.0003` | `0.000 / 0.000 / 0.0001` | **`0.793 / 0.751 / 0.796 / 0.335`** | `0.800 / 0.715 / 0.786 / 0.333` |
| `4: dent_deformation` | `N/A` | `N/A` | `0.388 / 0.674 / 0.4831` | `0.369 / 0.690 / 0.4505` | **`0.929 / 0.963 / 0.985 / 0.838`** | `0.886 / 0.963 / 0.972 / 0.795` |
| `5: hole_punch` | `N/A` | `N/A` | `0.351 / 0.086 / 0.2741` | `0.431 / 0.095 / 0.3010` | **`0.989 / 0.992 / 0.986 / 0.828`** | `0.977 / 0.988 / 0.986 / 0.807` |
| **`macro (0..5)`** | `0.0164`* | `0.0170`* | `0.378 / 0.241 / 0.2100` | `0.219 / 0.239 / 0.2018` | **`0.866 / 0.845 / 0.889 / 0.567`** | `0.823 / 0.852 / 0.873 / 0.540` |

### `class 6 (other)` Predictions on CR7-DET (should be `0` — `other` is absent in CR7)
| Model / Split | `>=0.001` (imgs) | `>=0.100` (imgs) | `>=0.250` (imgs) | `>=0.500` (imgs) |
| --- | ---: | ---: | ---: | ---: |
| `V1` / `test_cr7_subset` (`812`) | `4,799` (`447`) | `473` (`167`) | `328` (`133`) | `195` (`94`) |
| `V1` / `test_cr7_full` (`4,081`) | `25,304` (`2,299`) | `2,404` (`854`) | `1,627` (`669`) | `929` (`473`) |
| `Exp A 640` / `test_cr7_subset` (`812`) | `3,381` (`597`) | `57` (`43`) | `26` (`24`) | `20` (`20`) |
| `Exp A 640` / `test_cr7_full` (`4,081`) | `17,325` (`3,091`) | `209` (`165`) | `105` (`98`) | `73` (`73`) |
| `Exp B 640` / `val_cr7_only` (`400`) | `8` (`7`) | **`0`** (`0`) | **`0`** (`0`) | **`0`** (`0`) |
| `Exp B 640` / `test_cr7` (`812`) | `42` (`28`) | **`0`** (`0`) | **`0`** (`0`) | **`0`** (`0`) |
| `Exp B 960` / `val_cr7_only` (`400`) | **`0`** (`0`) | **`0`** (`0`) | **`0`** (`0`) | **`0`** (`0`) |
| `Exp B 960` / `test_cr7` (`812`) | `25` (`17`) | **`0`** (`0`) | **`0`** (`0`) | **`0`** (`0`) |

---

## 4. Phase 3 & Phase 4 — Scrolling Line-Scan Video Benchmark

### Benchmark Construction (`v2_strip/make_scroll_videos.py`, `v2_strip/videos/videos_manifest.json`)
- **Source split:** Strictly held-out `test_cr7` (`812` images) only — zero train/val images used.
- **Settings:** `MIN_VISIBLE_FRAC=0.40`, `FPS_OUT=20.0`, `seed=2026`. Stitched canvases scrolled horizontally (`H`) or vertically (`V`) across varying window sizes, speeds (`8–20 px/frame`), brightness/contrast (`alpha/beta`), and motion blur (`k ∈ {0, 3, 5}`).
- **Clean FP-check videos (`v09`, `v10`):** Defect-free steel background strips cropped from `test_cr7` images with margin around annotated GT boxes (no Severstal negatives available yet; `--clean-dir` hook is built into `make_scroll_videos.py` for future Severstal integration).
- **Totals:** **`1,815` total frames** (`1,432` defect frames + `383` clean FP-check frames), **`4,872` frame-level GT boxes** across **`159` unique strip GT objects** (`v01–v08`).

### Evaluation Settings (`v2_strip/eval_scroll_videos.py --track`)
- **Model:** `v2_strip/runs/exp_b_yolo26s_640/weights/best.pt`
- **Inference:** `imgsz=640`, `conf_op=0.25`, `iou_nms=0.60`, FP16 on RTX 3050 6GB Laptop GPU.
- **Outputs:** `v2_strip/video_outputs/` contains 10 annotated MP4s (orange = prediction, green = moving GT), 10 JSON reports, `video_benchmark_summary.{csv,md}`, and `video_benchmark_aggregate.json`. Visual spot-check collage saved at `v2_strip/artifacts/scroll_video_inspection.jpg`.

### Per-Video Frame-Level Benchmark Results
| Video | Dir | Win | Spd | α/β | Blur | Frames | GT | Pred@0.25 | TP | FP | FN | P@0.25 | R@0.25 | mAP50 | mAP50-95 | Infer FPS | E2E FPS | Tracks |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v01_horiz_base` | H | 400x400 | 12 | 1.00/+0 | 0 | 201 | 496 | 514 | 457 | 57 | 39 | 0.8891 | 0.9214 | 0.9083 | 0.5270 | 14.07* | 13.14* | 69 |
| `v02_vert_base` | V | 400x400 | 12 | 1.00/+0 | 0 | 201 | 668 | 793 | 581 | 212 | 87 | 0.7327 | 0.8698 | 0.8042 | 0.5757 | 42.39 | 34.76 | 275 |
| `v03_horiz_wide_fast` | H | 640x400 | 20 | 1.00/+0 | 0 | 129 | 612 | 499 | 358 | 141 | 254 | 0.7174 | 0.5850 | 0.6585 | 0.4630 | 42.98 | 33.81 | 177 |
| `v04_horiz_slow_bright` | H | 480x400 | 8 | 1.12/+18 | 0 | 291 | 1000 | 912 | 690 | 222 | 310 | 0.7566 | 0.6900 | 0.7609 | 0.4922 | 41.40 | 34.37 | 301 |
| `v05_vert_dark_contrast` | V | 400x480 | 14 | 0.85/-18 | 0 | 167 | 494 | 593 | 294 | 299 | 200 | 0.4958 | 0.5951 | 0.6385 | 0.4017 | 42.43 | 34.99 | 169 |
| `v06_horiz_blur3` | H | 400x400 | 16 | 1.00/+0 | 3 | 151 | 415 | 483 | 260 | 223 | 155 | 0.5383 | 0.6265 | 0.6217 | 0.4512 | 42.76 | 35.13 | 158 |
| `v07_vert_blur5_bright` | V | 400x520 | 16 | 1.10/+10 | 5 | 144 | 487 | 333 | 235 | 98 | 252 | 0.7057 | 0.4825 | 0.8271 | 0.5308 | 45.07 | 36.88 | 57 |
| `v08_horiz_hard_combo` | H | 560x400 | 18 | 0.88/-12 | 3 | 148 | 700 | 632 | 589 | 43 | 111 | 0.9320 | 0.8414 | 0.7961 | 0.4806 | 42.83 | 33.88 | 267 |
| `v09_clean_fp_horiz` | H | 400x400 | 12 | 1.00/+0 | 0 | 223 | 0 | 0 | 0 | 0 | 0 | N/A | N/A | N/A | N/A | 41.99 | 36.21 | 0 |
| `v10_clean_fp_vert` | V | 400x400 | 12 | 1.08/+8 | 3 | 160 | 0 | 66 | 0 | 66 | 0 | N/A | N/A | N/A | N/A | 41.93 | 36.17 | 4 |
| **Overall (all 10)** | — | — | — | — | — | **1,815** | **4,872** | **4,825** | **3,464** | **1,361** | **1,408** | **0.7179** | **0.7110** | **0.7165** | **0.4512** | **41.4–45.1*** | **33.8–36.9*** | **1,477** |

*\*`v01_horiz_base` incurred cold CUDA initialization/warmup during the first run; steady-state speed on `v02–v10` was `41.40–45.07` inference FPS / `33.81–36.88` end-to-end FPS.*

### Overall Frame-Level Per-Class Metrics (All 10 Videos)
| Class | TP | FP | FN | P@0.25 | R@0.25 | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scratch_linear` | 379 | 233 | 547 | 0.6193 | 0.4093 | 0.4940 | 0.1884 |
| `inclusion` | 583 | 295 | 388 | 0.6640 | 0.6004 | 0.6074 | 0.2774 |
| `patch_spot` | 842 | 240 | 45 | 0.7782 | 0.9493 | 0.9161 | 0.6207 |
| `pit` | 366 | 356 | 344 | 0.5069 | 0.5155 | 0.4415 | 0.1452 |
| `dent_deformation` | 662 | 111 | 16 | 0.8564 | 0.9764 | 0.9623 | 0.7947 |
| `hole_punch` | 632 | 125 | 68 | 0.8349 | 0.9029 | 0.8780 | 0.6809 |
| `other` | 0 | 1 | 0 | 0.0000 | 0.0000 | None | None |

### Interactive Playground Integration (`src/inference_playground.py`)
- Added **`Strip V2: 7-Class Cold-Strip (Exp B 640)`** (`strip_v2_640`) to the existing **Inspection Pipeline Mode** dropdown. All prior modes (`factory_unified_15cls`, `factory_gc10_yolo26s`, `factory_neu_yolo26s_v1`, `v1_single_stage`) remain unchanged.
- Supports single images, folders, and videos (`.mp4/.avi/.mov/.ogv/.webm/.mkv`) via existing `src/video_detection.py` streaming, writing outputs under `v2_strip/video_outputs/gui_runs/`.
- Includes an optional **`IoU Track (Strip V2)`** checkbox that appends post-pass `SimpleIoUTracker(iou_thr=0.20, max_age=4)` track IDs and counts into the saved JSON report without altering `src/video_detection.py`.

---

## 5. Classification Proof on Held-Out `test_cr7` (`812` images)

Evaluated with `v2_strip/classification_proof.py` using `v2_strip/runs/exp_b_yolo26s_640/weights/best.pt` (`imgsz=640`, `conf=0.25`, `NMS IoU=0.60`, greedy 1-to-1 class-agnostic matching at `IoU=0.50`, FP16). **`class 6 (other)` predictions at `conf>=0.25`: `0`.**

- **Artifacts:** `v2_strip/artifacts/cr7_test_confusion_matrix.png`, `v2_strip/metrics/cr7_test_confusion_matrix.{json,csv}`, `v2_strip/artifacts/cr7_test_examples_grid.png`, `v2_strip/metrics/cr7_examples_metadata.json`, `v2_strip/metrics/cr7_dataset_sanity.{json,md}`.

### Confusion Matrix (Rows = Predicted, Cols = True GT)

#### Raw Counts (`Total GT = 2,175`, `Total Pred = 2,240`, `Exact TP = 1,864`)
| Pred \ True | `scratch` | `incl` | `patch` | `pit` | `dent` | `hole` | `bg` (FP) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scratch_linear` | **224** | 1 | 0 | 0 | 0 | 0 | 85 |
| `inclusion` | 0 | **300** | 4 | 0 | 0 | 0 | 61 |
| `patch_spot` | 0 | 3 | **571** | 1 | 0 | 0 | 111 |
| `pit` | 0 | 0 | 2 | **276** | 0 | 0 | 79 |
| `dent_deformation` | 0 | 0 | 0 | 6 | **238** | 0 | 18 |
| `hole_punch` | 0 | 1 | 0 | 0 | 0 | **255** | 4 |
| `bg` (missed GT) | 78 | 66 | 61 | 78 | 7 | 3 | 0 |

#### Column-Normalized (fraction of each true column; `bg` col = fraction of all `358` FPs)
| Pred \ True | `scratch` | `incl` | `patch` | `pit` | `dent` | `hole` | `bg` (FP share) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scratch_linear` | **0.74** | <.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.24 |
| `inclusion` | 0.00 | **0.81** | 0.01 | 0.00 | 0.00 | 0.00 | 0.17 |
| `patch_spot` | 0.00 | 0.01 | **0.89** | <.01 | 0.00 | 0.00 | 0.31 |
| `pit` | 0.00 | 0.00 | <.01 | **0.76** | 0.00 | 0.00 | 0.22 |
| `dent_deformation` | 0.00 | 0.00 | 0.00 | 0.02 | **0.97** | 0.00 | 0.05 |
| `hole_punch` | 0.00 | <.01 | 0.00 | 0.00 | 0.00 | **0.99** | 0.01 |
| `bg` (missed GT) | 0.26 | 0.18 | 0.10 | 0.22 | 0.03 | 0.01 | 0.00 |

### Top 5 Confusions
- **Class-to-class confusions (only `18` total swaps out of `2,175` GT boxes — `0.83%`!):**
  1. True `pit` → Pred `dent_deformation`: **`6`** (`1.66%` of true `pit`)
  2. True `patch_spot` → Pred `inclusion`: **`4`** (`0.63%` of true `patch_spot`)
  3. True `inclusion` → Pred `patch_spot`: **`3`** (`0.81%` of true `inclusion`)
  4. True `patch_spot` → Pred `pit`: **`2`** (`0.31%` of true `patch_spot`)
  5. True `inclusion` → Pred `scratch_linear`: **`1`** (`0.27%` of true `inclusion`) *(plus `1` `pit→patch_spot` and `1` `inclusion→hole_punch`)*
- **Overall off-diagonal (errors are overwhelmingly background FP/FN, not class swaps):**
  1. `background` → `patch_spot`: **`111`** (`31.01%` of FPs)
  2. `background` → `scratch_linear`: **`85`** (`23.74%` of FPs)
  3. `background` → `pit`: **`79`** (`22.07%` of FPs)
  4. `scratch_linear` → `background` (missed): **`78`** (`25.83%` of true `scratch_linear`)
  5. `pit` → `background` (missed): **`78`** (`21.61%` of true `pit`)

### Visual Example Grid (`6 classes × 5`, GT = green, Pred = red)
See **`v2_strip/artifacts/cr7_test_examples_grid.png`** (`3` OK tiles left, `2` error tiles right per class):
- **Mirror-symmetry uniformity:** Almost every CR7 image displays vertical reflection ("butterfly") symmetry across a central horizontal axis (`oil_spots467`, `dents196/423/131`, `punching19/12`, `pits96`, `inclusions504`). This acquisition/preprocessing uniformity makes `dent_deformation` (`97%` recall) and `hole_punch` (`99%` recall) unusually easy in-domain and would not reflect diverse real factory cameras.
- **Error-tile observations:**
  - `cr7_linear101.jpg`: One faint dotted vertical scratch fragmented into 2 shorter predicted boxes (`IoU < 0.50` → logged as missed GT + FP).
  - `cr7_dents518.jpg`: Model localized two distinct dents tightly; GT merged them into one tall green rectangle.
  - `cr7_punching564.jpg`: Single touching hole pair split differently from GT.
  - `cr7_punching27.jpg`: Extra red boxes (`P:incl` / `P:hole`) hit clearly visible dark spots flanking the labeled punched hole that were unannotated in CR7-DET.
  - `cr7_pits263.jpg` & `cr7_pits277.jpg`: Right-edge partial pits misread as `dent_deformation`.

### CR7-DET Dataset Sanity Table (`400×400` grayscale)
| Split / Class | Images | Boxes | Median W×H (px) | Median Area (px²) | Min-side IQR (px) | Min–Max Area (px²) | `<32px` (%) | Img Luma μ±σ | Img Contrast μ±σ |
| --- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: |
| **`test_cr7` — `scratch_linear`** | 121 | 302 | 11.7×104.9 | 1,206.2 | 9.3–14.7 | 76–12,784 | **100.0%** | 123.5±15.4 | 9.9±9.1 |
| **`test_cr7` — `inclusion`** | 124 | 371 | 19.9×14.6 | 286.4 | 9.4–17.7 | 28–26,893 | 92.5% | 116.9±16.0 | 13.6±13.7 |
| **`test_cr7` — `patch_spot`** | 225 | 638 | 35.9×78.4 | 3,109.1 | 20.2–56.4 | 15–77,380 | 45.0% | 92.5±37.5 | 25.8±18.7 |
| **`test_cr7` — `pit`** | 108 | 361 | 16.0×16.2 | 240.1 | 9.5–17.4 | 37–36,790 | 92.2% | 111.1±23.7 | 17.0±17.1 |
| **`test_cr7` — `dent_deformation`** | 120 | 245 | 108.6×99.0 | 9,389.5 | 51.3–103.4 | 1,190–47,853 | 1.2% | 123.5±13.4 | 12.6±9.7 |
| **`test_cr7` — `hole_punch`** | 125 | 258 | 61.1×**37.0** | 2,139.6 | 33.4–**37.0** | 179–5,750 | 19.8% | 119.1±34.5 | 17.9±8.7 |
| `train_cr7` — `scratch_linear` | 428 | 1,063 | 12.6×150.0 | 1,916.7 | — | — | 99.6% | 126.1±12.4 | 10.6±8.6 |
| `train_cr7` — `inclusion` | 452 | 1,284 | 21.7×13.8 | 310.2 | — | — | 89.8% | 116.5±18.4 | 12.1±10.8 |
| `train_cr7` — `patch_spot` | 859 | 2,218 | 41.3×90.4 | 3,975.2 | — | — | 40.8% | 102.3±31.4 | 23.3±19.0 |
| `train_cr7` — `pit` | 355 | 1,268 | 15.5×15.1 | 231.0 | — | — | 94.5% | 112.8±25.2 | 14.9±15.1 |
| `train_cr7` — `dent_deformation` | 414 | 860 | 112.1×97.4 | 9,865.6 | — | — | 2.8% | 123.7±13.0 | 11.9±8.3 |
| `train_cr7` — `hole_punch` | 418 | 899 | 41.9×**37.0** | 1,970.8 | — | — | 19.7% | 122.8±33.4 | 19.1±8.8 |

**Diversity takeaway:** `patch_spot` and `hole_punch` span wide image brightness (`σ ≈ 31–38`), whereas `scratch_linear` (`σ ≈ 12–15`), `dent_deformation` (`σ ≈ 13`), and `inclusion` (`σ ≈ 16–18`) sit in a narrow mid-gray lighting band. Strikingly, **`hole_punch` has a median height of exactly `37.0 px` in both `train_cr7` and `test_cr7` (`test` IQR min-side `33.4–37.0 px`)**, confirming strong geometric uniformity in CR7-DET punching defects.

---

## 6. False-Alarm Analysis on `v10_clean_fp_vert`

- **FP32 vs. FP16 note:** `eval_scroll_videos.py` (default FP32) logged **`66` FPs** across 4 tracks; `analyze_v10_fp.py` (`half=True` FP16) logged **`67` FPs** across 5 tracks — identical detections plus **1 borderline FP16 box** (`Track #4`, `inclusion`, `conf=0.251`).
- **Full list (all 67 rows with coordinates, confidence, seam distance, and source crop):** `v2_strip/metrics/v10_false_positives.csv` and `.json`.
- **6 inspected crops (`Orig CR7 clean` | `v10 Raw` | `v10 Pred Red` + yellow dashed stitch seams):** `v2_strip/artifacts/v10_fp_6crops.png`.

| Track | Count | Class | Frames | Conf Range | Source Crop | Seam Overlaps | Visual Verdict (from `v10_fp_6crops.png`) |
| ---: | ---: | --- | :---: | :---: | --- | ---: | --- |
| `#1` | 11 | `patch_spot` | 62–72 | 0.27–0.55 | `cr7_inclusions483.jpg[0:203]` | 0 | **True false alarm** — fires on textured steel band beside bright vertical strip edge highlight/margin (Crop 1). |
| `#2` | 18 | `patch_spot` | 77–94 | 0.28–0.56 | `cr7_inclusions483.jpg[0:203]` | 0 | **True false alarm** — same edge reflection/band region split across frames (Crop 2). |
| `#3` | 36 | `scratch_linear` | 109–149 | 0.35–0.56 | `cr7_pits521.jpg[172:353]` | 20* | **Real unlabeled faint linear defect** — unblurred original shows a continuous dark vertical scratch/roll line top-to-bottom (Crops 3 & 6). |
| `#4` | 1 | `inclusion` | 127 | 0.251 | `cr7_punching371.jpg[0:231]` | 0 | **Real unlabeled faint defect** (FP16-borderline only) — faint dark paired speck visible in original `cr7_punching371.jpg` (Crop 4). |
| `#5` | 1 | `other` | 133 | 0.456 | `cr7_punching371.jpg[0:231]` | 1 | **True false alarm (synthetic seam)** — `400×24 px` horizontal box centered directly on the stitched crop boundary (Crop 5); explains the only `other` FP across all 10 videos. |

*\*Track #3's tall vertical box extended across the crop boundary (`seam_overlaps=20`), though the vertical line itself is genuinely present inside `cr7_pits521.jpg[172:353]`.*

**Summary verdict:** Out of 67 FP16 (66 FP32) boxes, **`37` (`55%`) hit real unlabeled faint surface marks** (36 frames on one vertical line + 1 borderline inclusion), **`29` (`43%`) are true false alarms** on a single strip-edge lighting band, and **`1` (`1.5%`) is a synthetic stitch-seam artifact**.

---

## 7. Real Footage (Qualitative Only — No Labels)

- **Runner:** `v2_strip/run_real_video.py` (FP16, `conf=0.25`, `NMS IoU=0.60`, `imgsz=640`; exports annotated MP4, JSON summary with `accuracy_metrics: null`, 6 evenly spaced screenshots, and a `2×3` contact sheet).
- **Clips & Provenance (`v2_strip/real_clips/README.md`):** 3 sub-clips derived from SIJ Acroni Jesenice hot-rolled steel plate mill footage (`CC BY-SA 3.0`, `User:MZaplotnik`, Wikimedia Commons). No freely downloadable CC-licensed close-up **cold-rolled strip** video was available during this run; **drop any licensed cold-steel MP4 into `v2_strip/real_clips/` and re-run `run_real_video.py`.**

| Clip | Steel Type | Frames | Res | E2E FPS | Unverified Pred Boxes | Frames w/ Det | Predicted Classes (`mean / max conf`) | Contact Sheet |
| --- | :---: | ---: | :---: | ---: | ---: | :---: | --- | --- |
| `acroni_plate_closeup_exit.mp4` | **Hot steel** | 300 | 1280×720 | 10.52 | 1 | 1 / 300 (0.3%) | `inclusion`: 1 (`0.289 / 0.289`) | `real_outputs/acroni_plate_closeup_exit/acroni_plate_closeup_exit_contact_sheet.jpg` |
| `acroni_slab_roller_line.mp4` | **Hot steel** | 300 | 1280×720 | 7.43 | 278 | 270 / 300 (90.0%) | `pit`: 278 (`0.297 / 0.390`) | `real_outputs/acroni_slab_roller_line/acroni_slab_roller_line_contact_sheet.jpg` |
| `acroni_machinery_empty_line.mp4` | **No steel** (neg. ctrl) | 120 | 1280×720 | 7.39 | 120 | 120 / 120 (100.0%) | `pit`: 120 (`0.559 / 0.696`) | `real_outputs/acroni_machinery_empty_line/acroni_machinery_empty_line_contact_sheet.jpg` |

**Honest failure commentary (from inspecting all 3 contact sheets):**
1. **`acroni_plate_closeup_exit.mp4` (blind under hot glow, not "high precision"):** All 6 screenshots show `0` boxes (`1` box in 300 frames). Because the glowing incandescent white/pink slab bears zero resemblance to grayscale cold-rolled strip textures, the detector simply does not respond.
2. **`acroni_slab_roller_line.mp4` (90% giant background `pit` hallucinations):** Nearly every red box wraps the **dark concrete factory floor and conveyor rollers**, ignoring the glowing steel slab completely.
3. **`acroni_machinery_empty_line.mp4` (100% false alarm rate on empty mill):** Even with zero steel present, **every single frame emits a full-frame `pit` box (`conf 0.43–0.69`)** spanning the entire industrial bay. This directly reflects **`NEU-DET` `pitted_surface` texture bias** (large mottled gray boxes in training) triggered without steel-region ROI cropping or cold-strip camera framing.

---

## 8. Continuous Strip Showcase (Simulated)

> **Explicit disclaimer:** This showcase is **SIMULATED**. It is constructed by quilting clean `test_cr7` background patches and feather-compositing isolated `test_cr7` defect patches onto a continuous canvas. It is **not** real factory video.

- **Builder script:** `v2_strip/make_continuous_strip.py` (strictly held-out `test_cr7` ONLY — zero train/val, zero GC10/NEU, zero mirroring; `seed=202612`).
- **Seamless background quilting:** `59` ultra-clean patches passed strict grain/gradient/edge filters (kept `40` from `24` `test_cr7` images, strictly outside the `y=200` mirror axis; `23` unique images used in showcase, `22` in control). Built with Efros–Freeman DP min-cut seams, continuous high-pass flattening (no discrete CDF posterization), bounded variance matching, `21 px` feathering, and slow low-frequency lighting drift. Visually verified in `v2_strip/continuous_showcase/continuous_bg_check.jpg` (zero grid seams, zero bright specks, zero repeating mirror tiles).
- **Defects & whole-strip optics:** `24` isolated labeled defects (`4` per class across all 6 CR7 classes) feather-composited with border mean-matching at irregular gaps onto a `5,190×496` canvas. Whole-strip illumination gradient, subtle Gaussian + directional `k=3` blur (`[0.15, 0.70, 0.15]`), live per-frame Gaussian noise (`σ=1.6`), and slight sinusoidal/micro camera vibration were applied after compositing.
- **Inference & UI (`1280×720`, `30 fps`):** `exp_b_yolo26s_640` (FP16, `conf=0.25`, `NMS IoU=0.60`, `imgsz=640` on `640×480` native camera window). HUD displays FPS, per-frame ms, detections in frame, and **`"SIMULATED CONTINUOUS STRIP, HELD-OUT TEST DEFECTS COMPOSITED"`**; right side panel lists recent detections (no track IDs, no total counts).

### Outputs (`v2_strip/continuous_showcase/`)
- **Showcase MP4 (class-colored preds, 25 s):** `continuous_strip_showcase.mp4` (`750` frames, `14.7 MB`, `6.94` E2E FPS / `59.25 ms` avg infer)
- **GT-vs-Pred MP4 (green GT vs. red Pred, 25 s):** `continuous_strip_gt_vs_pred.mp4` (`750` frames, `15.1 MB`)
- **Control MP4 (NO pasted defects, 10 s):** `continuous_strip_control_10s.mp4` (`300` frames, `2.2 MB`, `8.12` E2E FPS / `64.69 ms` avg infer)
- **Screenshots & summary:** `continuous_strip_4shots.jpg`, `screenshots/shot_01_f0147.jpg` .. `shot_04_f0606.jpg`, `screenshots/showcase_ui_f0299.jpg`, `screenshots/control_mid_f0150.jpg`, `continuous_bg_check.jpg`, `continuous_strip_summary.json`.

### Quantitative Results on This Simulated Clip (`match IoU=0.50`, `conf=0.25`, visible `>=40%`)
| Clip / Class | Frames | GT Boxes | Pred Boxes | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Control 10 s (NO defects)** | 300 | 0 | **0** | 0 | **0** | 0 | N/A | N/A | N/A |
| **Showcase 25 s — Overall** | 750 | 2,592 | 1,692 | 795 | 897 | 1,797 | **0.4699** | **0.3067** | **0.3711** |
| `scratch_linear` (`4` pasted) | — | 427 | 0 | 0 | 0 | 427 | 0.0000 | 0.0000 | 0.0000 |
| `inclusion` (`4` pasted) | — | 430 | 370 | 26 | 344 | 404 | 0.0703 | 0.0605 | 0.0650 |
| `patch_spot` (`4` pasted) | — | 426 | 340 | 10 | 330 | 416 | 0.0294 | 0.0235 | 0.0261 |
| `pit` (`4` pasted) | — | 430 | 0 | 0 | 0 | 430 | 0.0000 | 0.0000 | 0.0000 |
| `dent_deformation` (`4` pasted) | — | 443 | 622 | 436 | 186 | 7 | 0.7010 | **0.9842** | **0.8188** |
| `hole_punch` (`4` pasted) | — | 436 | 360 | 323 | 37 | 113 | **0.8972** | 0.7408 | **0.8116** |

**What the screenshots reveal (`shot_01–04`):**
- **Control strip passed cleanly:** **`0` false alarms across `300` frames (`10.0 s`)** on the seamless quilted texture with camera noise, vibration, blur, and lighting drift.
- **Large defects stayed strong:** `dent_deformation` (`R=0.984`) and `hole_punch` (`P=0.897, R=0.741`) held up well (though 1 of the 3 visible holes in `shot_03_f0458.jpg` dropped below `0.25`).
- **Why small/narrow classes scored low under strict same-class `IoU>=0.50`:** (1) **Looser boxes** on skinny pasted defects (`shot_02_f0299.jpg` `P:patch 0.47` and `shot_03_f0458.jpg` `P:patch 0.39` wrap the GT cleanly but drop IoU below `0.50`, counting as both FP and FN; same for `shot_01_f0147.jpg` `P:incl 0.32`). (2) **Class swaps** when CR7's `400×400` context (`1.6×` upscaling to `640`) is replaced by a `640×480` uniform strip (`shot_01`: `GT:scratch → P:incl 0.36`; `shot_03`: `GT:pit → P:dent 0.42`). (3) **Missed faint/tiny specks** under mild blur + noise (`shot_02` two tiny pits, `shot_04` two faint inclusions). (4) **High variance from tiny sample (`4` pasted defects/class)** — a single defect controls `~25%` of its class score.

### Fixed V2 Continuous Strip Showcase (`v2_strip/continuous_showcase/fixed_v2/`, `make_continuous_strip_v2.py`)

Diagnosed why v1 (`640×480` window, `b=0.50`, `n=1.6`, `margin=14`) hit `P=0.47, R=0.31` with `scratch_linear` and `pit` at zero (`diagnose_scale.py`):
- **Exact pixel scale:** Original `test_cr7` (`400×400`) is upscaled **`1.60×`** at `imgsz=640` (`640 / 400`). A `640`-wide strip window at `imgsz=640` runs at **`1.00×`** (**`0.625×` linear / `0.391×` area** vs. `test_cr7`).
- **Noise-sensitivity finding (key ablation on the same 24 defects, `m=6 / rim=4`):**
  - Unmodified `test_cr7` (`400×400`, `imgsz=640`): clean = `20/24 TP`, `σ=0.4/0.8` = `20/24 TP`, `σ=1.6` = `16/24 TP`.
  - Pasted onto flat `640×400` canvas (`imgsz=1024`): clean = **`19/24 TP`**, `blur σ=0.25` only = **`19/24 TP`**, **`noise σ=0.8` only = `8/24 TP`**, `noise σ=0.4` only = `9/24 TP`.
  - Pasted onto the quilted `v2` strip (`60` defects, halved blur, no live frame noise): `imgsz=640` = **`45/60 TP`** (`scratch: 5/10`, `pit: 8/10`, `incl: 6/10`, `patch: 6/10`, `dent: 10/10`, `hole: 10/10`); `imgsz=1024` = **`47/60 TP`** (`scratch: 6/10`, `pit: 7/10`, `incl: 8/10`).
- **Fixes applied in `fixed_v2`:** Native `640×400` inference window (`1 strip px = 1 dataset px`, display upscaled `1.375×` to `880×550`), halved blur (`σ 0.50→0.25`, motion `[0.15,0.70,0.15]→[0.075,0.85,0.075]`), halved noise (`σ 1.6→0.8` with `np.rint`), tight feathering (`margin=6 px`, `4 px` rim), runtime-asserted tight GT boxes (`< 0.05 px` error vs. raw YOLO label), `10` defects/class (**`60` total**, `998` frames / `33.3 s @ 30 fps`), and pure-model inference FPS/ms timed **separately** from HUD drawing / MP4 encoding.

| Metric / Class | Prev V1 (`4/cls`, `640×480`, `b=0.50`, `n=1.6`) | Fixed V2 (`10/cls`, `640×400`, `b=0.25`, `n=0.8`) | V2 `TP / FP / FN` |
| --- | :---: | :---: | :---: |
| **Overall Precision** | `0.4699` | **`0.8221`** | `2,339` TP |
| **Overall Recall** | `0.3067` | **`0.6049`** | `506` FP |
| **Overall F1** | `0.3711` | **`0.6970`** | `1,528` FN |
| `scratch_linear` | P `0.0000` / R `0.0000` | P `0.7419` / R `0.0717` *(5/10 w/o noise)* | `46 / 16 / 596` |
| `inclusion` | P `0.0703` / R `0.0605` | P `0.6524` / R `0.6534` | `411 / 219 / 218` |
| `patch_spot` | P `0.0294` / R `0.0235` | P `0.8962` / R `0.6155` | `397 / 46 / 248` |
| `pit` | P `0.0000` / R `0.0000` | P `0.7753` / R `0.2750` *(8/10 w/o noise)* | `176 / 51 / 464` |
| `dent_deformation` | P `0.7010` / R `0.9842` | P `0.8458` / R `0.9970` | `658 / 120 / 2` |
| `hole_punch` | P `0.8972` / R `0.7408` | P `0.9234` / R `1.0000` | `651 / 54 / 0` |
| **10 s Control Strip FPs** (`300`f, 0 defects) | `0` boxes | **`14` boxes** *(all `inclusion` `0.25–0.48` during `0.0–0.8 s`; `0` during `0.8–10.0 s`)* | — |
| **Speed (Pure Model, excl. HUD/MP4)** | *(not split in v1)* | **`26.63 FPS` (`37.55 ms/frame`)** | — |
| **Speed (E2E incl. HUD + noise + MP4)** | `6.94 FPS` | `10.97 FPS` | — |

- **Committed `fixed_v2` outputs:** `continuous_strip_v2_showcase.mp4` (`20.52 MB`), `continuous_strip_v2_gt_vs_pred.mp4` (`20.79 MB`), `continuous_strip_v2_4shots.jpg`, `screenshots/v2_shot_01..04.jpg`, `screenshots/v2_showcase_ui_f0395.jpg`, `screenshots/v2_control_mid_f0150.jpg`, `continuous_strip_v2_summary.json`.

**What this simulated showcase does NOT prove:**
- It does **not** prove performance on any real continuous steel coil, rolling mill, line-scan optics, alloy reflectivity, oil sheen, vibration spectrum, or camera angle.
- Because pasted defects come from held-out `CR7-DET` (the same dataset distribution as `train_cr7`), strong `dent_deformation`/`hole_punch` recall and `0` control false alarms do **not** contradict the severe hot-steel / empty-mill failure in Section 7.

---

## 9. Key Findings & Limitations

1. **Cross-dataset gap vs. class-definition mismatch:** **Class definitions and annotation granularities differ sharply across datasets, so low cross-dataset scores (`Exp A 640` zero-shot `mAP50 = 0.210` on CR7 vs. `Exp B 640` in-domain `0.889` — a `0.679` gap) reflect labeling differences and not only domain shift.**
   - Specifically, **`dent_deformation`** (`0.483`), **`patch_spot`** (`0.473`), and **`hole_punch`** (`0.274`) transferred meaningfully zero-shot from GC10+NEU to CR7.
   - Conversely, **`scratch_linear`** (`0.006`) and **`pit`** (`0.0003`) collapsed zero-shot because NEU-DET labels wide glowing bars / full-frame mottled textures, whereas CR7-DET labels razor-thin dark hairlines and tiny isolated pit dots.
2. **Why `exp_b_yolo26s_960` did not beat `exp_b_yolo26s_640`:** Jumping directly from converged `640` weights to `960` with `warmup_bias_lr=0.1` and `batch=4` dropped Epoch 1 `val_combined` mAP50 to `0.758`, and only recovered to `0.797` in 8 epochs (`test_cr7: 0.873` vs `640: 0.889`, while `~4×` slower in inference at `25.6 ms` vs `6.0 ms`). **Selected checkpoint:** **`v2_strip/runs/exp_b_yolo26s_640/weights/best.pt`**.
3. **Video robustness & small-object behavior:**
   - Base horizontal scrolling (`v01_horiz_base`) retained **`mAP50 = 0.9083`**, close to static `test_cr7` (`0.8885`).
   - Strong brightness reduction (`v05_vert_dark_contrast`, `0.85/-18`) and motion blur (`v06_horiz_blur3`, `blur=3`) reduced frame-level mAP50 to `0.6385` and `0.6217`, driven mostly by small hairline `scratch_linear` (`0.4940`) and tiny `pit` (`0.4415`), while `dent_deformation` (`0.9623`), `patch_spot` (`0.9161`), and `hole_punch` (`0.8780`) remained strong.
   - Clean background checks showed `0` FPs on `v09_clean_fp_horiz` (`223` frames) and `66` FP32 / `67` FP16 FPs on `v10_clean_fp_vert` (Section 6: `55%` real unlabeled marks, `43%` edge-highlight FPs, `1.5%` stitch seam).
4. **Simple IoU tracking fragmentation:** `SimpleIoUTracker(iou_thr=0.20, max_age=4)` operates on raw boxes without motion compensation/scroll-speed prediction. Because `60.2%` of CR7 boxes are `< 32 px` and frames scroll `8–20 px/frame`, inter-frame box overlap often drops below `0.20`, splitting `159` unique GT objects into `1,473` predicted tracks across `v01–v08`. Treat track counts as rough upper bounds until a velocity-compensated / Kalman tracker is added.
5. **Limitations:**
   - **Data scope:** All quantitative results are measured on held-out images from three grayscale cold-rolled/surface strip datasets (`CR7-DET`, `GC10-DET`, `NEU-DET`) and synthetic scrolling line-scan videos stitched from `test_cr7`. **These results are NOT validated on any specific real-world factory camera line.**
   - **Camera-domain failure:** Strip V2 expects overhead, flat, grayscale steel strip imagery with no factory floor or machinery in view. On wide color mill-bay videos (`acroni_slab_roller_line`, `acroni_machinery_empty_line`), it hallucinates full-frame `pit` boxes (`90–100%` of frames) due to NEU-DET `pitted_surface` texture bias.
   - **Synthetic video seams & negatives:** Stitched strips contain artificial boundary seams between concatenated `400×400` images (causing the lone `other` box in `v10`), and `v09`/`v10` clean strips are cropped from defect-bearing `test_cr7` images rather than true defect-free production coils (Severstal was skipped for now; add via `--clean-dir` later).
   - **Dataset artifact & uniformity:** Raw `CR7-DET` images exhibit vertical/horizontal butterfly reflection symmetry and uniform `37.0 px` median `hole_punch` height (Sections 1 & 5; zero cross-split dihedral pairs remain after atomic cluster re-splitting), meaning in-domain CR7 scores are optimistic relative to uncurated production coils.
   - **Missing cold-steel real video:** All 3 clips currently in `v2_strip/real_clips/` are hot-rolled SIJ Acroni footage or empty mill machinery; real cold-rolled strip line-scan video remains untested.
