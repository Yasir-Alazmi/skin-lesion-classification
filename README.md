# Skin Lesion Classification (HAM10000)

7-class dermoscopy classifier evaluated on a **lesion-grouped** split (no lesion in both train and test).
Balanced accuracy **0.819** [95% CI 0.783–0.852] for an ensemble of five fine-tuned ConvNeXt-S models vs **0.712** for a fine-tuned ViT-B/16 baseline, on 1,503 held-out images.
Melanoma sensitivity 0.72: about 1 in 4 is still missed.

![Ensemble vs baseline](results/ensemble_vs_baseline.png)

*Held-out test set, 1,503 images, lesion-grouped; 95% bootstrap CIs. Built from [`results/final_r2_metrics.json`](results/final_r2_metrics.json) by `scripts/plot_ensemble_vs_baseline.py`.*

> **Research project, not a medical device.** Not clinically validated. See [Limitations](#limitations).

[![CI](https://github.com/Yasir-Alazmi/skin-lesion-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Yasir-Alazmi/skin-lesion-classification/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Architecture

```mermaid
flowchart LR
  subgraph full["Full training (Kaggle T4 GPUs)"]
    K[kaggle/r2/train.py] --> W[".pt weights"]
    W --> E[scripts/final_eval_r2.py] --> M[results/final_r2_metrics.json]
    M --> F[MLflow run + registry<br/>scripts/log_v21_eval.py]
  end
  W --> X[ONNX export<br/>scripts/export_onnx.py] --> HF[HF model repo]
  HF --> D[Docker image<br/>serving/ FastAPI + ONNX Runtime] --> KD[Kubernetes kind<br/>k8s/, 2 replicas]
  X --> Q[int8 copies] --> S[HF Space<br/>in-browser inference + Grad-CAM]
  W --> V[ISIC 2019 external check<br/>+ colour drift]
  subgraph local["Local small profile (DVC)"]
    R[(data/raw on Google Drive)] --> T[train --smoke] --> O[smoke.onnx + smoke_metrics.json]
  end
```

- **Full path:** models are trained on Kaggle; the test set was evaluated once per version and the metrics JSON is the single source for every reported number. MLflow logs that JSON and registers the served ONNX build. The same ONNX files feed the Docker service (tested on Kubernetes) and, as 8-bit copies, the browser demo.
- **Local path:** `dvc repro` runs a small smoke training and ONNX export on a 280-image subset. It checks that the pipeline works; it is not a model result.
- **Limits:** trained on HAM10000 only and does not transfer to ISIC 2019 (see [External validation](#external-validation-isic-2019)); the served 4-member ensemble was never scored on the test set; research only, not a medical device.

## Run the API

With Docker (the build downloads the four ONNX members from the Hugging Face model repo):

```bash
docker build -t skin-lesion .
docker run -p 8080:8080 skin-lesion
curl -F file=@data/samples/sample_mel.jpg http://127.0.0.1:8080/predict
```

Without Docker (Python 3.12, as in the image; the pins need Python 3.11 or newer):

```bash
pip install -r serving/requirements.txt huggingface_hub
huggingface-cli download Yasir-Alazmi/skin-lesion-convnext-ensemble --include "*.onnx" "ensemble_config.json" --local-dir models/ensemble
MODEL_DIR=models/ensemble uvicorn serving.app:app --port 8080
```

This serves the **4-member** ensemble with ONNX Runtime (about 3.7 s per image on a laptop CPU, see [ONNX serving](#serving-with-onnx-runtime)). Its test score was not measured; the 0.819 above is the 5-member ensemble. Endpoints: `GET /health`, `GET /info`, `POST /predict`. On Windows PowerShell set the variable with `$env:MODEL_DIR="models/ensemble"` first.

## Results

Held-out test set: 1,503 images (1,118 lesions). 95% bootstrap CIs in brackets (lesion-level resampling, 1,000 resamples, seed 42).

### v2.1: ConvNeXt-S ensemble

Five ConvNeXt-S models, pre-trained on ImageNet-22k and fully fine-tuned on HAM10000 (384 and 448 px, two seeds, flip test-time augmentation), averaged in log-probability space, with a per-class bias tuned on the validation set. Compared with the v2.0 ViT-B/16 baseline below:

| Model | Accuracy | Macro-F1 | Balanced acc. | Melanoma sens. |
|-------|----------|----------|---------------|----------------|
| **ConvNeXt-S ensemble + bias** | 0.837 [0.815, 0.860] | **0.786** [0.738, 0.824] | **0.819** [0.783, 0.852] | 0.720 [0.640, 0.801] |
| Same ensemble, no bias | 0.850 | 0.780 | 0.770 | 0.649 |
| ViT-B/16 (v2.0 baseline) | 0.806 | 0.710 | 0.712 | 0.673 |

Paired bootstrap difference to the baseline: balanced accuracy +0.063 to +0.153, macro-F1 +0.034 to +0.123 (95% intervals, both exclude 0). Numbers: [`results/final_r2_metrics.json`](results/final_r2_metrics.json). The ensemble's per-image test predictions are not committed; only these aggregate metrics are.

Read these numbers with care:
- **The bias is a trade-off, not free accuracy.** It shifts predictions towards rare classes: balanced accuracy rises from 0.770 to 0.819 while plain accuracy falls from 0.850 to 0.837 (nevus sensitivity 0.88). Its effect was checked by lesion-disjoint cross-fitting inside the validation set (balanced accuracy 0.716 to 0.763 on the held-out half).
- **The test set was looked at twice**: once for the v2.0 baselines and once for this ensemble, whose configuration was fixed beforehand (`scripts/final_eval_r2.py` refuses a second run). Every further change must be judged on validation.
- **The demo runs 4 of the 5 members.** One member (from the first sweep) was not kept as a weights file, so the reported ensemble cannot be re-run exactly; the 4-member ensemble in `models/ensemble/` was not scored on the test set.
- Rare classes are small in the test set (dermatofibroma 17 images, vascular lesions 21), so their per-class numbers are wide.
- **Melanoma is still missed about once in four** (sensitivity 0.72).

### Baselines (v2.0.0)

Evaluated once on the same test set. Full per-class tables: [`results/metrics.md`](results/metrics.md).

| Model | Accuracy | Macro-F1 | Balanced acc. |
|-------|----------|----------|---------------|
| **ViT-B/16** | **0.806** [0.782, 0.830] | **0.710** [0.661, 0.751] | **0.712** [0.663, 0.761] |
| EfficientNet-B3 | 0.741 [0.715, 0.765] | 0.612 [0.560, 0.655] | 0.653 [0.603, 0.704] |

ViT-B/16 beats EfficientNet-B3 by 0.098 macro-F1 (95% CI [0.053, 0.151], paired bootstrap).

Melanoma (ViT-B/16): sensitivity **0.673** [0.574, 0.764], specificity 0.907 [0.889, 0.924].


![ViT-B/16 confusion matrix](results/confusion_matrix_vit_b16.png)

EfficientNet-B3 plots and per-class sensitivity/specificity charts are in [`results/`](results/README.md).

### How the ensemble was found

Validation-only results of the two sweeps ([`kaggle/r1`](kaggle/r1/train.py), [`kaggle/r2`](kaggle/r2/train.py), all trained on Kaggle T4 GPUs on the same lesion-grouped split):

| Run | Val. accuracy | Val. macro-F1 |
|---|---|---|
| ViT-B/16 224 (v2.0 pipeline) | 0.812 | 0.684 |
| ViT-B/16 384 | 0.818 | 0.709 |
| EfficientNet-B3 384 | 0.717 | 0.653 |
| ConvNeXt-S 384 (R1) | 0.854 | 0.743 |
| ConvNeXt-S 384, seed 42 / 7 (R2, +TTA) | 0.847 / 0.832 | 0.761 / 0.723 |
| ConvNeXt-S 448, seed 42 / 7 (R2, +TTA) | 0.853 / 0.857 | 0.783 / 0.740 |

- **Higher resolution and a ConvNeXt backbone helped** more than anything else.
- **Metadata (age, sex, lesion site) did not help**: macro-F1 fell from 0.709 to 0.700 (ViT) and from 0.743 to 0.717 (ConvNeXt) when added.
- **Seed noise is large**: the same configuration varied by up to 0.06 in validation balanced accuracy and 0.2 in melanoma sensitivity, so single-run rankings are unreliable; ensembling and bias tuning were judged on lesion-resampled validation data.
- External data: see [External validation (ISIC 2019)](#external-validation-isic-2019).

## External validation (ISIC 2019)

The served 4-member ensemble was run once on the ISIC 2019 training set after removing every HAM10000 image (10,015 of 25,331; no lesion id is shared either). That leaves 15,316 images, mostly from Barcelona (BCN_20000) with other devices and clinics. Nothing was tuned on this data. From [`results/isic2019_external.json`](results/isic2019_external.json), 95% CIs by lesion-level bootstrap (images without a lesion id count as their own lesion):

| SCC handling | Images (lesions) | Accuracy | Balanced acc. | Melanoma sens. |
|---|---|---|---|---|
| SCC excluded (not a training class) | 14,885 (6,339) | 0.574 [0.561, 0.587] | 0.409 [0.381, 0.440] | 0.292 [0.262, 0.325] |
| SCC counted correct when predicted akiec | 15,316 (6,461) | 0.571 [0.557, 0.585] | 0.416 [0.388, 0.446] | 0.292 [0.263, 0.322] |

The model does not transfer. Nevus sensitivity stays at 0.897, but many lesions of other classes are predicted as nevus, including 1,853 of 3,409 melanomas. This is not a like-for-like comparison with the 0.819 above, which belongs to a different 5-member build tested on HAM10000 with its own class mix.

A simple colour check shows the shift. `scripts/drift.py` compares per-channel colour statistics of an image folder with the HAM10000 training images ([`results/drift_reference.json`](results/drift_reference.json)). On the ISIC 2019 images ([`results/isic2019_drift.json`](results/isic2019_drift.json)) the mean red level is 1.6 reference standard deviations lower and contrast is higher in every channel, so the check flags drift.

```bash
python scripts/eval_isic2019.py predict   # GPU; images in ../skin-lesion-data/isic2019/images, never committed
python scripts/eval_isic2019.py metrics
python scripts/drift.py compare <image folder> --reference results/drift_reference.json
```

`predict` uses the PyTorch weights of the served members on the GPU and first checks them against the ONNX build on `data/samples` (max probability difference 8.9e-05). ISIC 2019 data is CC BY-NC 4.0, like HAM10000.

## Evaluation methodology

- **Lesion-grouped split.** HAM10000 has several photos of many lesions. Splitting by image leaks near-duplicates between train and test and inflates scores. Here all images of a `lesion_id` go to one split: 70/15/15 over 7,470 lesions (`StratifiedGroupKFold`, seed 42), 7,009 / 1,503 / 1,503 images. The assignment is committed in [`results/splits.csv`](results/splits.csv).
- **Model selection on validation only.** The best epoch is chosen by validation macro-F1 (ViT-B/16: epoch 26, early stop at 33).
- **Test-set use.** v2.0: used once, after selection, for the two baselines (`results/*_test_predictions.csv`). v2.1: used once more for the fixed ensemble (see above). Nothing was selected or tuned on it.
- **Confidence intervals.** `scripts/report.py` recomputes every number from those CSVs and resamples at the lesion level, so repeated images of a lesion do not shrink the intervals.
- **Earlier numbers retracted.** Earlier versions of this repo reported 94.2% accuracy. Those figures came from a notebook that was not reproducible; they were replaced by the results above in v2.0.0.

## Limitations

- **Trained on one dataset, does not transfer.** Trained on HAM10000 only. On ISIC 2019 images from other clinics, balanced accuracy falls to 0.409 and melanoma sensitivity to 0.292 (see [External validation](#external-validation-isic-2019)). Performance on other skin types is unknown.
- **Class imbalance.** 67% of images are nevi. Rare classes have few test lesions (vascular 21, dermatofibroma 17 images), so their estimates are wide.
- **Melanoma sensitivity is 72%** for the v2.1 ensemble (ViT-B/16: 67%, EfficientNet-B3: 53%): roughly one melanoma in four is still missed.
- **Not clinically validated.** No prospective study, no clinician comparison, no calibration analysis. Do not use it for diagnosis or triage.

## Demo

Live: [Hugging Face Space `Yasir-Alazmi/tashkhees-skin-lesion`](https://huggingface.co/spaces/Yasir-Alazmi/tashkhees-skin-lesion). It is a static page (`space/index.html`) that runs the 4-member ensemble **in the visitor's browser** with onnxruntime-web and opencv.js, using copies of the models with most weights stored in 8 bits (about 57 MB each; first use downloads them). Hugging Face no longer gives free accounts CPU for Gradio Spaces, so the demo does not use a server. The page mirrors `serving/preprocess.py` and `serving/model.py` step by step and reads every number it shows from committed results files.

Three variants, three different claims:

| Variant | Where | What is known |
|---|---|---|
| 5 members, full precision | evaluation only | test results above (`results/final_r2_metrics.json`) |
| 4 members, full precision | `serving/`, `app.py`, Docker image | not scored on the test set (the 5th member's weights were not kept) |
| 4 members, 8-bit | the Space | agreement with the 4-member full-precision ensemble on validation images: `results/int8_parity.json` |

`results/space_parity.json` records the deployed page's probabilities against the Python 8-bit ensemble on the 7 sample images.

**Grad-CAM.** `python scripts/gradcam.py` computes Grad-CAM (a heatmap of where one class score is most sensitive to the image) on the last ConvNeXt stage of each of the 4 full-precision members, for the class the ensemble predicts, and averages the 4 maps. It writes one transparent colour layer per sample to `results/gradcam/` (no image pixels) and `results/gradcam/gradcam.json` with the explained class. The Space lays the layer over the sample when "Show Grad-CAM" is ticked. It is precomputed for the 7 samples only, so the Space stays static. For 2 of the 7 samples the ensemble's class is wrong (bcc predicted as akiec, df as nv), and the heatmap then explains the wrong class. Grad-CAM shows sensitivity, not reasoning.

```bash
python scripts/quantize_int8.py --images <HAM10000 image folder>   # 8-bit members + results/int8_parity.json
HF_TOKEN=... python scripts/deploy_space.py                        # replace the Space contents
python scripts/deploy_space.py --check                             # headless Chromium vs Python -> results/space_parity.json
```

`app.py` is a local Gradio demo on the full-precision ONNX ensemble (`serving.model`, no PyTorch):

```bash
pip install -r serving/requirements.txt gradio huggingface_hub
python app.py                                        # http://127.0.0.1:7860
python demo.py --image data/samples/sample_mel.jpg   # command-line version (PyTorch, .pt weights)
```

Ensemble files: `ENSEMBLE_DIR` if set, otherwise `models/ensemble/` (config + `.onnx`), otherwise downloaded from the Hugging Face model repo [`Yasir-Alazmi/skin-lesion-convnext-ensemble`](https://huggingface.co/Yasir-Alazmi/skin-lesion-convnext-ensemble) (`ENSEMBLE_REPO` overrides), which holds both `.pt` and `.onnx` files. The v2.0 ViT-B/16 weights are not published; `demo.py --weights` takes a local checkpoint.

## Serving with ONNX Runtime

`scripts/export_onnx.py` exports the four ensemble members to ONNX (opset 17). The `serving/` package runs them with ONNX Runtime behind a FastAPI app, and it does not need PyTorch:

```bash
python scripts/export_onnx.py --model-dir models/ensemble   # writes models/ensemble/*.onnx and results/onnx_export.json
MODEL_DIR=models/ensemble uvicorn serving.app:app --port 8080
curl -F file=@data/samples/sample_mel.jpg http://127.0.0.1:8080/predict
```

The endpoints are `GET /health`, `GET /info` and `POST /predict`. The service runs one inference at a time per process (a lock), so a burst of requests queues instead of multiplying memory; scale with more replicas. The ONNX ensemble applies the same preprocessing, flip TTA and bias rule as the PyTorch code.

From [`results/onnx_export.json`](results/onnx_export.json), measured on 2026-11-25 on a laptop CPU:

| Check | Result |
|---|---|
| Parity with PyTorch on the 9 files then in `data/samples` (7 unique images; 2 files were byte-identical duplicates, since removed) | max absolute probability difference 1.2e-06; top-1 agreement 9/9 |
| CPU latency per image (4 members x 4 flip views, including hair removal) | ONNX Runtime median 3.68 s; PyTorch median 4.15 s |

### Docker image

`Dockerfile` builds the service on `python:3.12-slim` with pinned `serving/requirements.txt` (no PyTorch). From [`results/docker_image.json`](results/docker_image.json), measured on 2026-12-08 on the developer PC (Docker Desktop, no container limits):

| Check | Result |
|---|---|
| Image size | 896 MB compressed (ONNX models 815 MB, Python packages 326 MB, uncompressed layers) |
| Memory | about 1.0 GiB after the models load; peak 2.6 GiB during a prediction |
| Latency per image | 9.6 s first request, 5.0 s warm |

CI builds the same Dockerfile with `--build-arg MODEL_SOURCE=none`, mounts a stub ensemble of two tiny random models (`scripts/make_stub_ensemble.py`), and checks that `/health` answers and `/predict` returns one of the 7 classes. That proves the container works, not the model's quality.

Parity was checked on the demo images only, not on the test set, which is not re-used. The served model is the 4-member ensemble. Its own test score was never measured, because the reported 0.819 belongs to the 5-member ensemble (see [Limitations](#limitations)). `tests/test_serving.py` checks the preprocessing, the TTA views, the combination rule and the API against the PyTorch code, using small stand-in models.

### Kubernetes (kind)

`k8s/deployment.yaml` runs the image with 2 replicas behind `k8s/service.yaml`. Startup, readiness and liveness probes call `/health`; the first call loads the models, so only the startup probe allows a long wait. Requests and limits (1-2 CPU, 1.5-3 GiB) come from the Docker measurements above, and `ORT_THREADS=2` matches the CPU limit. There is no autoscaler.

```bash
docker build -t skin-lesion:latest .
bash k8s/smoke.sh        # needs docker, kind and kubectl; KEEP_CLUSTER=1 keeps the cluster
```

`k8s/smoke.sh` creates a kind cluster, loads the image, applies the manifests, waits for 2 ready pods and checks that `/predict` returns one of the 7 classes, then deletes the cluster. `k8s/kind-config.yaml` gives kubeadm 5 minutes instead of 1, because the API server can start slowly on Docker Desktop (WSL2). CI runs the same script on an image with the stub ensemble baked in, so it tests the deployment, not the model.

## Experiment tracking (MLflow)

Optional: `pip install -e ".[tracking]"`. Without mlflow, training runs as before.

- `src/train.py` logs params and per-epoch metrics to `mlruns/` (gitignored). Smoke runs are tagged `smoke=true`.
- `kaggle/r2/train.py` logs validation metrics only, to `mlruns/` inside the Kaggle outputs. Tracking was added after the v2.1 runs.
- `python scripts/log_v21_eval.py` logs the committed `results/final_r2_metrics.json`. It does not re-run the test evaluation, and a second run does nothing. It also registers `skin-lesion-ensemble` v1 with the alias `production`. The version's source is a manifest with the HF revision and the sha256 of each served ONNX file. The run is tagged `ensemble_members=5` and `served_members=4`, because the test numbers belong to the 5-member ensemble and the served 4-member build was never scored.
- `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` shows the runs and the model.
- `python scripts/publish_model_card.py` renders the Hugging Face model card from the same JSON. It only prints the card unless `HF_TOKEN` is set. `tests/test_model_card.py` checks the card's numbers against the JSON.

## Reproduce

```bash
git clone https://github.com/Yasir-Alazmi/skin-lesion-classification.git
cd skin-lesion-classification
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Download HAM10000 (Harvard Dataverse, DOI 10.7910/DVN/DBW86T) into <DataRoot>/raw/:
#    HAM10000_metadata.csv, HAM10000_images_part_1/, HAM10000_images_part_2/

# 2. Train both models on the committed split (Windows PowerShell), then evaluate each
#    best-validation checkpoint once on the test set
powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1 -DataRoot D:\skin-lesion-data
powershell -File scripts\train_status.ps1           # progress

# 3. Copy <DataRoot>\runs\<model>\test_predictions.csv to results/{vit,efficientnet}_test_predictions.csv
#    and history.json to results/history_{vit_b16,efficientnet_b3}.json, then:
python scripts/report.py                            # writes results/metrics.{json,md} and figures
pytest tests/ -v
```

Training uses focal loss (gamma 2), AdamW (lr 1e-4), a frozen backbone for the first 5 epochs, ReduceLROnPlateau, a weighted sampler and early stopping on validation macro-F1. Seed 42 everywhere (`src/config.py`).

### Data versioning and the smoke pipeline (DVC)

`data/raw` (HAM10000 images and metadata, 2.8 GB) is versioned with DVC in a private Google Drive folder. `data/raw.dvc` records the hash. The images are CC BY-NC and are never committed to git.

```bash
pip install -e ".[data]"
dvc pull          # needs access to the Drive folder (owner's own OAuth client, see below)
dvc repro         # train (smoke) -> export
dvc metrics show  # outputs/runs/smoke/smoke_metrics.json
```

- `dvc.yaml` has two stages. `train` runs `src/train.py --smoke` with the settings in `params.yaml`: about 280 images and 2 epochs. `export` writes `smoke.onnx` and checks it against PyTorch on `data/samples`.
- This is a pipeline check, not a model result. A smoke run makes its own small split, never runs the test evaluation, and its metrics carry `smoke_run: true`.
- Full training runs on Kaggle (`kaggle/r2/train.py`).
- A second `dvc repro` skips every stage. CI never runs `dvc repro`, because CI has no data.
- Google blocks DVC's shared sign-in app, so the Drive remote needs your own Desktop OAuth client. Store it outside git with `dvc remote modify --local gdrive gdrive_client_id ...` and `... gdrive_client_secret ...`.

## Project structure

```
app.py, demo.py        local Gradio demo (ONNX) and CLI (real model inference)
space/                 static Hugging Face Space (in-browser inference)
src/                   config, split, dataset, preprocess, models, loss, train, evaluate, visualize, inference, ensemble
serving/               ONNX Runtime + FastAPI server (GET /health, /info, POST /predict)
scripts/               train_all.ps1, train_status.ps1, report.py, export_weights.py, final_eval_r2.py,
                       export_onnx.py, plot_ensemble_vs_baseline.py
kaggle/                r1, r2: Kaggle training scripts for the ConvNeXt sweeps (2 x T4)
models/ensemble/       ensemble_config.json (tracked); member weights (.pt, ignored)
results/               splits.csv, test predictions, metrics.{json,md}, figures
tests/                 CPU-only tests (no dataset or checkpoint needed)
data/samples/          example images for the demo
```

## Data and citation

HAM10000: Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5, 180161, [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161) (CC BY-NC 4.0). Hair removal: Black-Hat morphology + TELEA inpainting (Telea, 2004). Loss: Lin et al., Focal Loss (ICCV 2017).

See [CHANGELOG.md](CHANGELOG.md) and [CONTRIBUTING.md](CONTRIBUTING.md). License: MIT.
