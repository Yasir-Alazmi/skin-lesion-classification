---
title: Tashkhees Skin Lesion Classifier (research demo)
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
pinned: true
license: mit
short_description: ConvNeXt-S ensemble on HAM10000, runs in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Skin lesion classifier: ConvNeXt-S ensemble (research demo)

**Research demo, not a medical device.** Trained on HAM10000 only and not clinically validated.
Never use it to make or delay a medical decision; see a clinician for any skin concern.

Pick a sample or upload a dermoscopic image to get the probabilities of the 7 HAM10000 classes. The
real models run in your browser (onnxruntime-web and opencv.js); the image is not uploaded anywhere.
First use downloads about 230 MB of model files.

## Results (from `results/final_r2_metrics.json`)

On 1,503 lesion-grouped HAM10000 test images, the 5-member full-precision ensemble reached balanced
accuracy **0.819** [95% CI 0.783-0.852] and melanoma sensitivity **0.72** [0.64-0.80], so about one
melanoma in four is missed. A single ViT-B/16 baseline reached 0.712.

This page runs 4 of those 5 members (the fifth model's weights were not kept), with most weights stored in 8 bits
so they fit in a browser. The 4-member ensemble's own test score was not measured. How closely the 8-bit
version agrees with full precision is in `results/int8_parity.json`.

Earlier versions of this project reported 94.2% accuracy. That figure was retracted because it could
not be reproduced.

## Links

- Code, training and evaluation: <https://github.com/Yasir-Alazmi/skin-lesion-classification>
- Model card and full-precision weights: <https://huggingface.co/Yasir-Alazmi/skin-lesion-convnext-ensemble>

Sample images are from HAM10000 (CC BY-NC 4.0). Code: MIT.
