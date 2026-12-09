# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added (MLOps phase 7)
- README architecture diagram (full Kaggle path and local DVC path) and `docs/CV_BULLETS.md`, every number with its source file.

### Changed
- README tables no longer show AUC (kept in the results files); public surfaces report balanced accuracy, macro-F1 and melanoma sensitivity.

### Added (MLOps phase 6)
- `scripts/gradcam.py`: Grad-CAM of the 4 served members (last ConvNeXt stage, averaged) for the 7 samples, as transparent layers in `results/gradcam/`; the Space shows them with a "Show Grad-CAM" toggle.

### Added (MLOps phase 5)
- `scripts/eval_isic2019.py`: external validation of the served ensemble on ISIC 2019 minus all HAM10000 images, lesion-bootstrap CIs, SCC excluded or counted as akiec. Results in `results/isic2019_external.json`: balanced accuracy 0.409, melanoma sensitivity 0.292.
- `scripts/drift.py`: colour drift check against the HAM10000 training reference (`results/drift_reference.json`); flags ISIC 2019 (`results/isic2019_drift.json`).

### Added (MLOps phase 4)
- `k8s/`: Deployment (2 replicas, startup/readiness/liveness probes on `/health`, CPU and memory requests/limits, `ORT_THREADS=2`), Service, kind config and `smoke.sh`.
- CI job `k8s`: kind cluster with the stub-model image, waits for 2 ready pods, checks `/predict`.

### Added (MLOps phase 3)
- DVC: `data/raw.dvc` (HAM10000, 2.8 GB) on a private Google Drive remote, and `dvc.yaml` with the stages train (smoke) → export, driven by `params.yaml`.
- `src/train.py --smoke` writes `smoke_metrics.json` (labelled `smoke_run: true`).
- `scripts/export_smoke.py` exports the smoke checkpoint to ONNX and checks it on `data/samples`.
- `pip install -e ".[data]"` extra.

### Added (MLOps phase 2)
- `src/tracking.py`: optional MLflow tracking, which does nothing without mlflow. Wired into `src/train.py` (per-epoch metrics, smoke tag) and `kaggle/r2/train.py` (validation metrics only).
- `scripts/log_v21_eval.py`: logs `results/final_r2_metrics.json` once and registers `skin-lesion-ensemble` v1 (alias `production`). The source is the served ONNX manifest, with the 5-vs-4-member caveat.
- `scripts/publish_model_card.py`: the HF model card rendered from the metrics JSON (no AUC), tested against the JSON.
- `pip install -e ".[tracking]"` extra; `mlruns/` gitignored.

### Added (MLOps phase 1)
- `Dockerfile` + `.dockerignore`: torch-free service image; the build downloads the 4 ONNX members from the HF model repo (`MODEL_SOURCE=none` skips it). Measurements in `results/docker_image.json`.
- `serving/app.py`: one inference at a time per process (lock); model loading guarded separately so `/health` never waits behind a prediction.
- `scripts/make_stub_ensemble.py` and a CI job that builds the image, mounts the stub models and calls `/health` and `/predict`.
- `serving/requirements.txt` pinned.

### Changed (MLOps phase 0)
- Hugging Face Space rebuilt as a static page (`space/index.html`) that runs the 4-member ensemble in the browser (onnxruntime-web + opencv.js, 8-bit weights). The old static page simulated predictions and showed the retracted 94.2% figure; it was removed. Free accounts no longer get CPU for Gradio Spaces.
- `scripts/quantize_int8.py` (8-bit members, `results/int8_parity.json`), `scripts/deploy_space.py` (deploy, `--check` writes `results/space_parity.json`).
- `app.py` is now a local Gradio demo on the ONNX ensemble (no PyTorch); `resolve_weights` / `resolve_ensemble_dir` moved to `demo.py`.

### Added (2.1.0 candidate, not yet committed)
- ConvNeXt-S ensemble (`src/ensemble.py`, `models/ensemble/ensemble_config.json`): 384/448 px, flip TTA, log-prob average, per-class bias tuned on validation. Test (second look, fixed configuration): accuracy 0.837, macro-F1 0.786, balanced accuracy 0.819, melanoma sensitivity 0.720, versus ViT-B/16 0.806 / 0.710 / 0.712 / 0.673.
- `kaggle/r1`, `kaggle/r2`: Kaggle training scripts; `scripts/final_eval_r2.py` (single-use final evaluation); `tests/test_ensemble.py`.
- `app.py` and `demo.py` run the 4-member ensemble (the 5th reported member's weights were not kept).

### Findings
- Resolution 384/448 and a ConvNeXt backbone helped most; a metadata branch (age, sex, site) did not help; seed variance is large.

### Caveats
- The test set has now been used twice (baselines, then the fixed ensemble). Reported ensemble numbers refer to the 5-member ensemble, the demo runs 4 members.

### Planned
- Grad-CAM visualisation for model interpretability
- ONNX export support
- Streamlit inference demo

---

## [2.0.0] — 2026-11-09

### Changed (all reported numbers)
- Evaluation now uses a lesion-grouped 70/15/15 split (`src/split.py`, `results/splits.csv`); model selection on validation macro-F1; test set used once.
- **Replaced the v1.0.0 results.** The 94.2% accuracy claim came from a notebook that could not be reproduced. Verified results: ViT-B/16 accuracy 0.806, macro-F1 0.710, macro-AUC 0.955 (melanoma sensitivity 0.673); EfficientNet-B3 accuracy 0.741, macro-F1 0.612, macro-AUC 0.934.
- Prediction CSVs in `results/` regenerated from the new runs; figures regenerated by `scripts/report.py`.
- `app.py` is now a Gradio app that runs the trained ViT-B/16 (top-3 probabilities, research-only disclaimer); `demo.py` is a thin CLI over the same code (`src/inference.py`).

### Added
- `scripts/report.py`: metrics with 95% lesion-level bootstrap CIs (`results/metrics.json`, `results/metrics.md`).
- `scripts/train_all.ps1`, `scripts/train_status.ps1`, `scripts/export_weights.py`; GPU data pipeline and image cache.
- CPU tests for inference and the report helpers (no checkpoint needed).

### Removed
- `index.html` (a JavaScript page that simulated predictions) and `compute_calibrated_probabilities` (heuristic stand-in probabilities used when no weights were present).
- Stale figures and Kaggle-notebook outputs that showed the old numbers.

---

## [1.0.0] — 2026-04-26

### Added
- Full training pipeline for EfficientNet-B3 and ViT-B/16 on HAM10000
- Hair removal preprocessing using Black-Hat morphology + TELEA inpainting (`src/preprocess.py`)
- Focal Loss with class-frequency weighting (`src/loss.py`)
- WeightedRandomSampler for class imbalance mitigation (`src/dataset.py`)
- 2-phase fine-tuning: frozen backbone → full unfreeze at epoch 5 (`src/train.py`)
- EarlyStopping on validation AUC with patience=7 (`src/train.py`)
- Per-class evaluation: Accuracy, Precision, Recall, F1, AUC (`src/evaluate.py`)
- Visualisation suite: ROC curves, confusion matrices, training history, model comparison (`src/visualize.py`)
- Stratified 70/15/15 train/val/test split (`src/dataset.py`)
- Experiment results, plots, and prediction CSVs (`results/`)
- Comprehensive README with architecture diagram, dataset details, and usage examples
- MIT License
- `.gitignore` for Python, PyTorch, and Jupyter environments

### Note
- The results originally published with this release were not reproducible and are retracted; see 2.0.0.

---

[Unreleased]: https://github.com/Yasir-Alazmi/skin-lesion-classification/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/Yasir-Alazmi/skin-lesion-classification/releases/tag/v2.0.0
[1.0.0]: https://github.com/Yasir-Alazmi/skin-lesion-classification/releases/tag/v1.0.0
