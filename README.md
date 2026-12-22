# Steel Surface Defect Detection (`v2_strip`)

Multi-object steel surface defect detector built with **YOLO26s** (`weights/strip_v2_best.pt`, 19.4 MB) on merged grayscale steel strip datasets (`CR7-DET`, `GC10-DET`, `NEU-DET`), evaluated with a leak-audited held-out split, 10 synthetic scrolling line-scan videos, a continuous composited strip showcase, and qualitative real mill footage.

> **Interactive Showcase Videos (simulated, held-out `test_cr7` defects composited onto seamless quilted steel):**
> - [Showcase (`continuous_strip_v2_showcase.mp4`, 20.5 MB)](v2_strip/continuous_showcase/fixed_v2/continuous_strip_v2_showcase.mp4)
> - [GT vs. Prediction (`continuous_strip_v2_gt_vs_pred.mp4`, 20.8 MB)](v2_strip/continuous_showcase/fixed_v2/continuous_strip_v2_gt_vs_pred.mp4)

![Continuous Strip Showcase V2 — 4 screenshots](v2_strip/continuous_showcase/fixed_v2/continuous_strip_v2_4shots.jpg)

---

## Key Results (Measured, Held-Out Data Only)

| Benchmark | Model / Setting | Result |
| --- | --- | --- |
| **Held-out `test_cr7` images** (`812` imgs, `2,175` boxes) | Exp B `YOLO26s` (`640`, official `.val()`) | **`mAP50 = 0.889`**, `mAP50-95 = 0.567`, `P = 0.866`, `R = 0.845` |
| **10 scrolling line-scan videos** (`1,815` frames, `test_cr7` only) | Exp B `YOLO26s` (`conf=0.25`, `NMS IoU=0.60`) | **`mAP50 = 0.717`**, `mAP50-95 = 0.451`, `P = 0.718`, `R = 0.711` |
| **Continuous strip showcase (`fixed_v2`)** (`998` frames, `60` defects, `10/cls`) | Native `640×400`, FP16, `conf=0.25` | **`P = 0.822`**, **`R = 0.605`**, `F1 = 0.697` |
| **10 s clean control strip (`fixed_v2`)** (`300` frames, `0` defects) | Same pipeline, halved blur/noise | `14` FPs (all `inclusion` during `0.0–0.8 s`; `0` from `0.8–10.0 s`) |
| **Speed (RTX 3050 6 GB Laptop GPU, FP16)** | Pure `model.predict()` (excl. HUD/MP4) | **`26.6 FPS`** (`37.55 ms/frame`) *(~`41–45` infer FPS on `400×400`)* |

### Cross-Dataset vs. In-Domain (`test_cr7_subset`, `812` imgs)

| Experiment | Training Data | `0..5` macro `mAP50` | `mAP50-95` | `other` preds `>=0.25` |
| --- | --- | ---: | ---: | ---: |
| **V1 Baseline** (`yolo26s_v1`, 4 covered classes) | NEU-DET only | **`0.016`** | `0.006` | `328` (`133` imgs) |
| **Exp A** (zero-shot CR7) | GC10-DET + NEU-DET | **`0.210`** | `0.075` | `26` (`24` imgs) |
| **Exp B** (`weights/strip_v2_best.pt`) | GC10-DET + NEU-DET + `CR7_train` | **`0.889`** | `0.567` | **`0`** (`0` imgs) |

> Class definitions differ sharply across datasets (e.g., NEU wide glowing bars vs. CR7 razor-thin dark hairlines), so the V1/Exp A gap reflects **both** labeling granularity differences and domain shift.

**Merged 7-class ontology (`v2_strip/class_map.json`):** `scratch_linear`, `inclusion`, `patch_spot`, `pit`, `dent_deformation`, `hole_punch`, `other` *(absent in CR7-DET)*.  
**Full technical breakdown (per-class tables, confusion matrix, 6×5 example grid, `v10` false-alarm crops, dihedral leakage audit):** [v2_strip/REPORT.md](v2_strip/REPORT.md).

---

## Limitations (Read Before Using)

1. **Not validated on live factory footage:** Quantitative metrics come exclusively from held-out cold-strip dataset images (`CR7-DET`) and simulated scrolling/composited videos.
2. **Fails on hot steel & general factory scenes:** On unlabeled SIJ Acroni hot-rolled mill footage (color, wide angle, dark bay), the detector goes blind on glowing hot slabs (`0.3%` frames w/ boxes) and hallucinates full-frame `pit` boxes on concrete floors/machinery (`90–100%` of frames — driven by NEU-DET `pitted_surface` texture bias). See [v2_strip/real_clips/README.md](v2_strip/real_clips/README.md) and [v2_strip/REPORT.md](v2_strip/REPORT.md#7-real-footage-qualitative-only--no-labels).
3. **Weak on thin scratches and tiny pits under blur/noise:** On `fixed_v2`, `scratch_linear` (`R=0.072`) and `pit` (`R=0.275`) dropped sharply with live noise (`σ=0.8`), compared to `5/10` and `8/10` TP without frame noise.
4. **Synthetic composites are harder than real images (noise sensitivity):** Ablation showed unmodified `test_cr7` keeps `20/24` TP up to `σ=0.8`, whereas pasted defects on uniform `640×400` steel drop from `19/24` TP (clean) to `8/24` TP at `σ=0.8`.
5. **CR7-DET dataset uniformity:** Raw CR7 images show vertical/horizontal mirror symmetry and geometrically uniform `hole_punch` defects (median height exactly `37.0 px` in both train and test). Cross-split dihedral flips were deduplicated (`0` cross-split pairs across all 8 transforms after cluster re-splitting).

---

## Experiments Tried & Dropped

Moved outside the repo to `../Steel_project_archive/` (nothing permanently deleted):
- **V1 single-dataset runs (`yolo11n_v2`, `yolo11s_v1`, `yolo26s_v1`):** Trained on NEU-DET only; failed cross-dataset (`0.016` mAP50 on CR7). Scripts/configs kept in `src/` & `configs/` for traceability.
- **Stage A / YOLOE zero-shot steel-region factory pipeline (`steel_region_detector.py`, `steel_factory_pipeline.py`):** Slow (`~2.55 FPS`) and mainly boxed roller shadows on unlabeled hot-slab footage; dropped.
- **`exp_b_yolo26s_960` (8-epoch fine-tune at `960 px`):** Dropped Epoch 1 `val_combined` mAP50 to `0.758`, peaked at `0.797` (`test_cr7: 0.873` vs. `640: 0.889`), and ran `~4×` slower.
- **Continuous showcase v1 (`640×480` window, heavier blur/noise, 4/class):** Superseded by `fixed_v2/` (`P 0.47→0.82`, `R 0.31→0.60`); v1 JSON kept for side-by-side comparison.
- **Candidate benchmarks, demo video builder, and scratch notebooks (`*.ipynb`).**

---

## Quick Start

### 1. Setup
```bash
git clone https://github.com/Siddharth-k7/Steel-Surface-Defect-Detection.git
cd Steel-Surface-Defect-Detection
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Run the Interactive Playground (uses committed `weights/strip_v2_best.pt`)
```bash
python src/inference_playground.py
```
Default mode is **`Strip V2: 7-Class Cold-Strip (Exp B 640)`**. Supports images, folders, videos, confidence/NMS sliders, and optional post-pass IoU tracking.

### 3. Run on Any Video (Qualitative Only, No Labels)
```bash
python v2_strip/run_real_video.py --source path/to/video.mp4
```

### 4. Reproduce Datasets, Training & Evaluation
Datasets are not committed (`.gitignore`). Download them locally into the paths expected by `v2_strip/prepare_phase1.py`:
- **CR7-DET** — Zenodo record [`14263275`](https://zenodo.org/records/14263275) (`CC BY 4.0`) → `v2_strip/raw/CR7-DET/`
- **GC10-DET** — [Hugging Face `imaadd05/gc10-det`](https://huggingface.co/datasets/imaadd05/gc10-det) / [GitHub `lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets`](https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets) → `datasets/GC10-DET/`
- **NEU-DET** — Northeastern University surface defect dataset (YOLO format) → `neu_det_yolo_multilabel/`

Then run (see relative config templates in `v2_strip/configs/`):
```bash
python v2_strip/prepare_phase1.py
python v2_strip/audit_cr7_dihedral.py
python v2_strip/train_v2_strip.py --data v2_strip/datasets/exp_b_with_cr7_train/data.yaml --name exp_b_yolo26s_640
python v2_strip/eval_official.py
python v2_strip/classification_proof.py
python v2_strip/make_scroll_videos.py
python v2_strip/eval_scroll_videos.py --track
python v2_strip/analyze_v10_fp.py
python v2_strip/continuous_showcase/make_continuous_strip_v2.py
```

---

## Credits, Licenses & Future Work

- **CR7-DET:** Zenodo `14263275` — **CC BY 4.0**.
- **Real factory clips (metadata only, not committed):** SIJ Acroni Jesenice plate mill video, `User:MZaplotnik`, Wikimedia Commons — **CC BY-SA 3.0** (full attribution in [v2_strip/real_clips/README.md](v2_strip/real_clips/README.md)).
- **GC10-DET & NEU-DET:** Used for academic/research benchmarking under their respective original repository terms.
- **Future work:** Add true defect-free **hard negatives** (e.g., Severstal Steel Defect coils), train with **Gaussian noise & mild motion-blur augmentation**, add a lightweight **steel-region/framing gate** to prevent factory-floor `pit` hallucinations, upgrade to a **velocity-compensated tracker**, and validate on real labeled **cold-rolled strip line-scan video**.
