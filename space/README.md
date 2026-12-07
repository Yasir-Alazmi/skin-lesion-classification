---
title: Tashkhees Skin Lesion Classifier (research demo)
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: ConvNeXt-S ensemble on HAM10000, ONNX on CPU (research only)
---

# Skin lesion classifier: ConvNeXt-S ensemble (research demo)

**Research demo, not a medical device.** Trained on HAM10000 only and not clinically validated.
Never use it to make or delay a medical decision; see a clinician for any skin concern.

Upload a dermoscopic image (or pick a sample) to get the probabilities of the 7 HAM10000 classes.
The Space runs the real models: 4 ConvNeXt-S networks with ONNX Runtime on CPU (hair removal,
resize 384/448, 4-view flip TTA, mean log-probability plus a per-class bias).

## Results (from `results/final_r2_metrics.json`)

On 1,503 lesion-grouped HAM10000 test images, the 5-member ensemble reached balanced accuracy
**0.819** [95% CI 0.783-0.852] and melanoma sensitivity **0.72** [0.64-0.80], so about one melanoma
in four is missed. A single ViT-B/16 baseline reached 0.712. This Space runs 4 of those 5 members
(the fifth model's weights were not kept); the 4-member ensemble's own test score was not measured.

Earlier versions of this project reported 94.2% accuracy. That figure was retracted because it could
not be reproduced.

## Links

- Code, training and evaluation: <https://github.com/Yasir-Alazmi/skin-lesion-classification>
- Model card and weights: <https://huggingface.co/Yasir-Alazmi/skin-lesion-convnext-ensemble>

Sample images are from HAM10000 (CC BY-NC 4.0). Code: MIT.
