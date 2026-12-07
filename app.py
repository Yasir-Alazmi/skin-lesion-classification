"""
app.py -- Gradio research demo (Hugging Face Space) for the ConvNeXt-S ensemble
===============================================================================
Runs the real models with ONNX Runtime on CPU (no PyTorch): hair removal -> resize 384/448 ->
ImageNet normalisation -> 4-view flip TTA -> mean log-probability + class bias (``serving.model``,
the same code as the FastAPI service). Shows the probabilities of the 7 HAM10000 classes.

Ensemble files (first that works): ``ENSEMBLE_DIR``; ``models/ensemble/`` if it holds the config
and ``.onnx`` files; else the Hugging Face model repo ``ENSEMBLE_REPO``.

Run locally:  python app.py        Deploy:  python scripts/deploy_space.py
RESEARCH DEMO ONLY -- not a medical device, not clinically validated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from serving.model import load_onnx_ensemble
from serving.preprocess import CLASS_NAMES

ROOT = Path(__file__).parent
ENSEMBLE_REPO = os.environ.get("ENSEMBLE_REPO", "Yasir-Alazmi/skin-lesion-convnext-ensemble")
GITHUB = "https://github.com/Yasir-Alazmi/skin-lesion-classification"
SAMPLES = [ROOT / "data" / "samples" / f"sample_{c}.jpg" for c in CLASS_NAMES]
NAMES = {
    "nv": "Melanocytic nevus",
    "mel": "Melanoma",
    "bkl": "Benign keratosis",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "vasc": "Vascular lesion",
    "df": "Dermatofibroma",
}

_M = json.loads((ROOT / "results" / "final_r2_metrics.json").read_text(encoding="utf-8"))
_BA_LO, _BA_HI = _M["ci95"]["bal_acc"]
_MS_LO, _MS_HI = _M["ci95"]["mel_sens"]
# 1,503 = test rows in results/splits.csv (checked by tests/test_app.py; the Space does not ship it).
RESULTS_TEXT = f"""
**Research demo, not a medical device.** Trained on HAM10000 only and not clinically validated.
Never use it to make or delay a medical decision; see a clinician for any skin concern.

Reported results on 1,503 lesion-grouped HAM10000 test images (5-member ensemble):
balanced accuracy **{_M['ensemble_biased']['bal_acc']:.3f}** [95% CI {_BA_LO:.3f}-{_BA_HI:.3f}],
melanoma sensitivity **{_M['ensemble_biased']['mel_sens']:.2f}** [{_MS_LO:.2f}-{_MS_HI:.2f}]
(about one melanoma in four is missed). Single ViT-B/16 baseline: balanced accuracy
{_M['baseline_vit224']['bal_acc']:.3f}. This demo runs 4 of those 5 members (the fifth model's
weights were not kept); the 4-member ensemble's own test score was not measured.

Earlier versions of this project reported 94.2% accuracy; that figure was retracted because it
could not be reproduced. Code and details: [GitHub]({GITHUB}) ·
[model card](https://huggingface.co/{ENSEMBLE_REPO}).
"""

_ENSEMBLE = None


def ensemble_dir() -> str:
    env = os.environ.get("ENSEMBLE_DIR")
    if env:
        return env
    local = ROOT / "models" / "ensemble"
    if (local / "ensemble_config.json").is_file() and any(local.glob("*.onnx")):
        return str(local)
    from huggingface_hub import snapshot_download

    return snapshot_download(ENSEMBLE_REPO, allow_patterns=["*.onnx", "ensemble_config.json"])


def get_ensemble():
    global _ENSEMBLE
    if _ENSEMBLE is None:
        _ENSEMBLE = load_onnx_ensemble(ensemble_dir())
    return _ENSEMBLE


def classify(image: np.ndarray | None) -> dict[str, float]:
    """Gradio callback: RGB array -> {"Class name (code)": probability} for all 7 classes."""
    if image is None:
        raise ValueError("Please upload or select a dermoscopic image.")
    probs = get_ensemble().predict_probs(image)
    return {f"{NAMES[c]} ({c})": float(p) for c, p in zip(CLASS_NAMES, probs)}


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Skin lesion classifier (research demo)") as demo:
        gr.Markdown("# Skin lesion classifier: ConvNeXt-S ensemble on HAM10000")
        gr.Markdown(RESULTS_TEXT)
        with gr.Row():
            inp = gr.Image(type="numpy", label="Dermoscopic image", image_mode="RGB")
            out = gr.Label(num_top_classes=7, label="Class probabilities")
        btn = gr.Button("Classify", variant="primary")
        btn.click(classify, inputs=inp, outputs=out, api_name="classify")
        gr.Examples([str(p) for p in SAMPLES if p.is_file()], inputs=inp)
        gr.Markdown(
            "Pipeline: hair removal (black-hat + Telea inpainting) -> resize 384/448 -> ImageNet "
            "normalisation -> 4 ConvNeXt-S models x 4 flip views (ONNX Runtime, CPU) -> mean "
            "log-probability + per-class bias. Each image needs 16 forward passes, so expect a wait "
            "on the free CPU. "
            "Sample images: HAM10000 (CC BY-NC 4.0)."
        )
    return demo


if __name__ == "__main__":
    get_ensemble()  # load (and download) the models before the first request
    build_demo().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
