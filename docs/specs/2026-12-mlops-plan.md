# MLOps plan: skin-lesion-classification (2026-12)

Status: reviewed (EGM, 2026-12-07; findings applied). Owner: Yasir Alazmi. Author: Claude (Opus).

## Goal

Turn the research repo into a small, honest MLOps portfolio: a real live demo, a container, tracked
runs, a reproducible pipeline, a Kubernetes deployment, an external-validation result and
explainability. Each part must be runnable and every public number must come from a committed file.

## Terms

- **v2.1 ensemble:** the 5-member ConvNeXt-S ensemble evaluated in `results/final_r2_metrics.json`.
- **Served ensemble:** the 4 members in `models/ensemble/ensemble_config.json` (4 members x 4 flip
  views = 16 forward passes per image).
- **Stub ensemble:** two tiny random ONNX models with the real config format, for CI only.
- **Space parity:** on the 7 samples, the deployed page's probabilities equal the local Python int8
  ensemble (`load_onnx_ensemble(models/ensemble/int8)`) within 0.02 per class. Agreement with fp32
  is recorded, not gated (int8 may honestly differ).

## Ground truth (do not drift)

| Fact | Source |
|---|---|
| Balanced accuracy 0.819 [0.783, 0.852] on 1,503 lesion-grouped test images | `results/final_r2_metrics.json`; count from `results/splits.csv` |
| Melanoma sensitivity 0.720 [0.640, 0.801] | same JSON |
| Baseline ViT-B/16 balanced accuracy 0.712 | same JSON (`baseline_vit224`) |
| Those scores are for a **5-member** ensemble; the served ensemble has **4** members and its test score was never measured | `ensemble_config.json` (`note`) |
| ONNX: 188.8 MB per member (755 MB total); CPU median 3.68 s per image on the export machine | `results/onnx_export.json` |
| 94.2% accuracy is retracted | `README.md`, `CHANGELOG.md` |

Rules: every public surface (README, model card, Space, CV text) says "research only, not a medical
device" and states the 5-vs-4-member caveat wherever 0.819 appears next to the demo. AUC is not shown
on the Space. Any latency shown publicly comes from a committed measurement.

Data rule: HAM10000/ISIC images are CC BY-NC. They are never committed to git or published; the only
exceptions are the 7 existing `data/samples/sample_*.jpg`. The private DVC remote is the only other
copy.

## Current state (2026-12-07)

- `serving/` is a torch-free ONNX Runtime + FastAPI service with tests (`tests/test_serving.py`).
- Root `app.py` was a torch Gradio app loading `.pt` weights; `demo.py` imports two helpers from it.
- HF model repo `Yasir-Alazmi/skin-lesion-convnext-ensemble` held only the 4 `.pt` files + config.
- HF Space `Yasir-Alazmi/tashkhees-skin-lesion` is a static page whose "Predict" is simulated
  (hand-written colour features plus fixed per-class priors; no model call). It shows 94.2% and AUC
  badges, ships `.pyc` files and old notebook images.

## Phases (one PR each)

### Phase 0: honest live demo (static Space, in-browser inference)

Hugging Face gives free accounts 0 cpu-basic quota for Gradio/Docker Spaces (403 on restart,
2026-12-07); only static Spaces are free. Owner chose in-browser inference over PRO.

Spike (2026-12-07, scratch, numbers to be re-measured and committed by the phase): dynamic int8
quantisation of the MatMul weights shrinks a member from 198 MB on disk to 57 MB; on 196 images (7 samples
+ 189 stratified validation images) int8 and fp32 gave the same top class for one member (max
probability difference 0.09). onnxruntime-web 1.22 (WASM, 12 threads, cross-origin isolated) runs one
384 px member x 4 views in ~4.1 s; opencv.js 4.10 has black-hat `morphologyEx` and Telea `inpaint`.

- **Variants (say this on the page):** 5-member fp32 = measured on test; 4-member fp32 = `serving/`
  and the Docker image; 4-member int8 = the browser demo.
- `scripts/quantize_int8.py`: writes `models/ensemble/int8/*.onnx` (gitignored) and
  `results/int8_parity.json`: full 4-member int8 vs fp32 ensemble on a stratified validation subset
  (30 per class, seed 0; never the test set): top-class agreement and max probability difference.
  This is agreement, not a new accuracy claim.
- `space/index.html` (written fresh): loads onnxruntime-web and opencv.js (pinned, jsDelivr), the 4
  int8 members, `ensemble_config.json`, `final_r2_metrics.json` and `int8_parity.json` from the Space
  itself; mirrors `serving/preprocess.py` (black-hat hair mask + Telea inpaint, INTER_AREA resize,
  ImageNet norm, 4 flip views) and `serving/model.py` (mean log-prob + bias). Shows all 7
  probabilities, progress while it runs, the disclaimer, the 5/4/int8 note, the retraction sentence,
  links. All numbers come from the JSON files at runtime.
- `space/README.md`: `sdk: static`, `custom_headers` for COOP/COEP (multi-threaded WASM); model files
  live in the Space repo (same origin).
- `scripts/deploy_space.py`: uploads exactly the files above plus the 7 samples; deletes every other
  file except `.gitattributes`. `--check` drives the deployed page in headless Chromium on the 7
  samples and compares the full probability vector with the local Python int8 ensemble (tolerance
  0.02 per class) and the top class with fp32 `serving/`; writes `results/space_parity.json` incl.
  page latency. Any disagreement is reported, not tuned away.
- Root `app.py` stays as the local Gradio demo on the fp32 ONNX ensemble.
- EGM (2026-12-07) applied: members run one at a time and are released (one model in memory);
  images decoded with `createImageBitmap(..., {colorSpaceConversion: "none"})`; uploads over 1600 px
  downscaled first (samples unaffected); the Space gets a cut-down `metrics_public.json` without AUC;
  `--check` uses Playwright (dev dependency) and records both sides' library versions and
  `crossOriginIsolated`; `quantize_int8.py` needs HAM10000 locally.
- Done when: Space is RUNNING; `results/space_parity.json` shows 7/7 within tolerance; the deployed
  files contain no "94.2" except the retraction sentence and no "auc"; `tests/test_app.py` (card and
  page numbers vs committed files, no AUC) passes in CI.

### Phase 1: Docker

- `Dockerfile` (python:3.12-slim, the Python version the pinned `serving/requirements.txt` was tested
  on; CI's unit-test job stays on 3.10), `.dockerignore` (allowlist: `serving/` only).
  Build arg `MODEL_SOURCE=hf|none`: `hf` downloads the served ensemble from the model repo at build
  time; `none` builds without models, and CI mounts the stub ensemble from
  `scripts/make_stub_ensemble.py` (pure `onnx`, no torch) at `/app/models`.
- `serving/app.py`: an inference lock (one prediction at a time per process) and a separate
  double-checked load lock, so `/health` never waits behind a running prediction.
- Done when: CI builds the stub image, the container answers `/health` 200 and `/predict` on
  `sample_mel.jpg` returns one of the 7 classes; the real image size and peak memory are measured
  locally (`results/docker_image.json`) and written to README.

### Phase 2: MLflow

- `src/tracking.py`: a small helper (params, per-epoch metrics, artifacts); no-op when mlflow is
  missing. Called from `src/train.py` (small-profile and local runs). The Kaggle trainer
  (`kaggle/r2/train.py`) gets the same calls plus instructions for logging to a local `mlruns/`
  that is downloaded with the Kaggle outputs.
- `scripts/log_v21_eval.py`: logs the committed `results/final_r2_metrics.json` (never re-runs the
  test evaluation), tagged `ensemble_members=5`, plus the HF revision and sha256 of each served ONNX
  file. Registers `skin-lesion-ensemble` v1 pointing at that run with alias `production` and a
  description stating the 5-vs-4 caveat. `mlruns/` is gitignored.
- `scripts/publish_model_card.py`: renders the HF model card from the metrics JSON and pushes it.
- Done when: `mlflow ui` shows the v2.1 run with the JSON's metrics; a test covers the helper; a
  test checks the rendered card numbers equal the JSON.

### Phase 3: DVC

- Copy the raw data into gitignored `data/raw/`, `dvc add data/raw`; remote = Google Drive
  (owner's choice), credentials set with `dvc remote modify --local` (never committed).
- `params.yaml` maps onto existing `src/train.py` flags; the pipeline always uses `--smoke` so the
  test set is never touched, and writes a metrics JSON.
- `dvc.yaml`: `train(small) -> export`; a stage needs a CLI entry point, so any new entry point is
  listed in the PR.
- CI never runs `dvc repro` (no data in CI).
- Done when: `dvc repro` runs end to end locally (RTX 3050 or CPU), a second run skips every stage,
  `dvc metrics show` prints the smoke metrics labelled as a smoke run.

### Phase 4: Kubernetes (kind)

- `k8s/deployment.yaml` (2 replicas; startupProbe, readiness and liveness on `/health`;
  requests/limits from Phase 1 measurements), `k8s/service.yaml`; one script `k8s/smoke.sh`.
  No HPA.
- Done when: a CI job creates a kind cluster, loads the stub image, applies the manifests, waits for
  2 ready pods and gets a valid class from `/predict`.

### Phase 5: external validation

- Go/no-go: confirm the ISIC 2019 licence and size first.
- Drop every row whose `image_id` is in HAM10000 and assert none remain. Report SCC both ways
  (excluded; and counted as correct when predicted `akiec`, since akiec includes Bowen's disease).
- Run the frozen served ensemble once on the RTX 3050 (or Kaggle); lesion/patient-bootstrap CIs
  where ids allow. Results JSON + README section, whatever the numbers are.
- Drift: one batch script comparing per-channel colour mean/std of an image folder against the
  HAM10000 training reference, used on the ISIC set as its first consumer.
- Done when: results JSON committed, README section cites it, drift script has a test.

### Phase 6: explainability

- Grad-CAM script from the `.pt` weights (torch), last ConvNeXt stage, reusing `src/visualize.py`
  helpers. Heatmaps for the 7 samples are rendered offline and shown as static images in the Space,
  so the Space stays static.
- Done when: a test checks heatmap shape on a tiny model; the Space shows the 7 heatmaps.

### Phase 7: docs and handover

- README architecture diagram with two paths: Kaggle full training -> metrics JSON -> MLflow ->
  ONNX -> Docker -> kind / Space; and the local small-profile DVC path. How to run each part,
  honest limits. `docs/CV_BULLETS.md`: 3-4 bullets backed by what was built.
- Done when: every number in README and CV bullets traces to a committed file.

## Process

- Branch per phase from `origin/main`; stage files by name. The owner's untracked
  `models/ensemble/README.md` is never staged; `.onnx`/`.pt` are gitignored.
- `/ponytail-review` on each PR before merge; merge only after CI is green.
- Secrets: HF write token via the secret prompt only, passed as an environment variable.
- Local GPU: RTX 3050 8 GB. Full training is Kaggle-only; local and CI use the small profile.

## Decisions (2026-12-07, owner)

1. Approved: commit, push branches, open and merge own PRs after green CI, upload ONNX to the model
   repo, rebuild the Space.
2. EGM review is run by the agent for this project.
3. DVC remote: Google Drive.

## Risks

- Browser demo: ~227 MB first download and ~20-40 s per image on a laptop; slow phones may fail.
- ISIC 2019 overlap with HAM10000 must be removed exactly, or external numbers are inflated.
- Google Drive as a DVC remote may need the owner's own OAuth client.
