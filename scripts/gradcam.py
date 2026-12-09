"""
Grad-CAM for the served 4-member ConvNeXt-S ensemble, rendered offline for the 7 demo samples.

    python scripts/gradcam.py            # writes results/gradcam/sample_<class>.png + gradcam.json

For each sample: the class the full-precision ensemble predicts, then per member the Grad-CAM of
that class on the last ConvNeXt stage (identity view only, no flip TTA), averaged over members and
resized to the image. Each PNG is a transparent colour layer only (no image pixels), so the Space
lays it over the sample it already shows. Grad-CAM shows where the gradient of one class score is
large; it is not proof of what the model "understood". Research only, not a medical device.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "gradcam"


def gradcam(model: nn.Module, layer: nn.Module, x: torch.Tensor, target: int) -> np.ndarray:
    """(1, 3, H, W) input -> (H, W) map in [0, 1] for class ``target`` at ``layer``'s output."""
    store = {}
    handle = layer.register_forward_hook(lambda m, i, o: store.update(act=o))
    try:
        x = x.detach().requires_grad_(True)  # keeps a graph even if the weights are frozen
        score = model(x)[0, target]
        grad = torch.autograd.grad(score, store["act"])[0]
    finally:
        handle.remove()
    act = store["act"].detach()
    cam = torch.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1))[0]
    cam = nn.functional.interpolate(cam[None, None], size=x.shape[2:], mode="bilinear")[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp_min(1e-8)).cpu().numpy()


def colour_layer(cam: np.ndarray, width: int, height: int) -> np.ndarray:
    """(H, W) map in [0, 1] -> RGBA uint8 image: jet colours, alpha grows with the map."""
    cam = cv2.resize(cam.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.dstack([rgb, np.uint8(170 * cam)])


def main() -> None:
    from src.ensemble import load_ensemble, preprocess
    from src.preprocess import read_image_bgr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ens = load_ensemble(ROOT / "models" / "ensemble", device=device)
    classes = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in sorted((ROOT / "data" / "samples").glob("sample_*.jpg")):
        rgb = read_image_bgr(str(path))[:, :, ::-1].copy()
        probs = ens.predict_probs(rgb)
        target = int(probs.argmax())
        maps = []
        for model, size in ens.members:
            x = preprocess(rgb, size).to(device)
            cam = gradcam(model, model.backbone.stages[-1], x, target)
            maps.append(cv2.resize(cam, (448, 448)))  # common grid before averaging
        layer = colour_layer(np.mean(maps, axis=0), rgb.shape[1], rgb.shape[0])
        cv2.imwrite(str(OUT / f"{path.stem}.png"), cv2.cvtColor(layer, cv2.COLOR_RGBA2BGRA))
        summary[path.stem] = {
            "true_class": path.stem.removeprefix("sample_"),
            "explained_class": classes[target],
            "probability": round(float(probs[target]), 4),
        }
        print(path.stem, summary[path.stem])
    (OUT / "gradcam.json").write_text(
        json.dumps(
            {
                "date": datetime.date.today().isoformat(),
                "method": "Grad-CAM on backbone.stages[-1] of each of the 4 served ConvNeXt-S "
                "members (fp32, identity view), averaged; target = the ensemble's predicted class",
                "samples": summary,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
