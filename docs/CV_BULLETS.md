# CV bullets: skin lesion classification

Each bullet only states what the repository shows. The source of every number is listed under it.
Research project, not a medical device.

- **Built a 7-class dermoscopy classifier with an honest evaluation:** a ConvNeXt-S ensemble on a lesion-grouped HAM10000 split reached balanced accuracy 0.819 (95% CI 0.783-0.852) on 1,503 held-out images, against 0.712 for a ViT-B/16 baseline, with melanoma sensitivity 0.72. Retracted an earlier, unreproducible 94.2% accuracy claim.
  - Source: `results/final_r2_metrics.json`, `results/splits.csv`.
- **Shipped the model as a tested service:** torch-free FastAPI + ONNX Runtime API (max probability difference to PyTorch 1.2e-6), a Docker image, and a Kubernetes deployment (kind, 2 replicas, health probes, CPU/memory limits); CI builds the image and runs the cluster test on every pull request. A static Hugging Face Space runs 8-bit copies of the models in the browser.
  - Source: `results/onnx_export.json`, `results/docker_image.json`, `k8s/`, `.github/workflows/ci.yml`, `results/int8_parity.json`.
- **Added MLOps tooling:** MLflow experiment tracking and a model registry entry (alias `production`) pointing at the served ONNX files by sha256; DVC versioning of the 2.8 GB dataset on a Google Drive remote, with a reproducible train-to-export smoke pipeline.
  - Source: `src/tracking.py`, `scripts/log_v21_eval.py`, `data/raw.dvc`, `dvc.yaml`, `dvc.lock`.
- **Tested generalisation and reported the failure:** on 15,316 ISIC 2019 images with every HAM10000 image removed, balanced accuracy fell to 0.409 (95% CI 0.381-0.440) and melanoma sensitivity to 0.292; built a colour drift check that flags this shift, and Grad-CAM heatmaps for the demo samples.
  - Source: `results/isic2019_external.json`, `results/isic2019_drift.json`, `results/gradcam/gradcam.json`.
