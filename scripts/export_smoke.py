"""Export the smoke-run EfficientNet-B3 checkpoint to ONNX (the `export` stage in dvc.yaml).

    python scripts/export_smoke.py models/checkpoints/best_efficientnet_b3_smoke.pth out.onnx

Checks ONNX Runtime against PyTorch on the demo images in data/samples (never the test set).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_onnx import export_model  # noqa: E402
from src.config import IMG_SIZE  # noqa: E402
from src.models import build_efficientnet  # noqa: E402
from src.preprocess import read_image_bgr  # noqa: E402


def main(ckpt: str, out: str) -> None:
    model = build_efficientnet(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model_state_dict"])
    model.eval()
    export_model(model, IMG_SIZE, Path(out))
    # Real images, not random noise: noise drives a 2-epoch model into unstable activations
    # where even PyTorch disagrees with itself across batch sizes.
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    images = [
        (cv2.resize(read_image_bgr(p)[:, :, ::-1], (IMG_SIZE, IMG_SIZE)) / 255.0 - mean) / std
        for p in sorted((ROOT / "data" / "samples").glob("*.jpg"))
    ]
    x = torch.tensor(np.stack(images).transpose(0, 3, 1, 2), dtype=torch.float32)
    with torch.no_grad():
        want = model(x).numpy()
    got = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(want - got).max())
    if diff > 1e-3:
        sys.exit(f"ONNX output differs from PyTorch by {diff}")
    print(f"exported {out}; max |torch - onnx| = {diff:.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
