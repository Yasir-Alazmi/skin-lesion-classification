"""
Quantise the 4 ONNX ensemble members to int8 (MatMul weights, dynamic) for the in-browser demo, and
measure how closely the int8 ensemble agrees with the fp32 ensemble.

    python scripts/quantize_int8.py --images <HAM10000 image root>

Writes ``models/ensemble/int8/*.onnx`` (+ ``ensemble_config.json``) and ``results/int8_parity.json``.
Agreement is measured on a stratified validation subset (30 images per class, seed 0); the test set
is never used. This is agreement with fp32, not a new accuracy result.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.model import load_onnx_ensemble  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--images", required=True, help="folder searched recursively for ISIC_*.jpg")
    ap.add_argument("--src", default=str(ROOT / "models" / "ensemble"))
    ap.add_argument("--per-class", type=int, default=30)
    args = ap.parse_args()

    src = Path(args.src)
    dst = src / "int8"
    dst.mkdir(exist_ok=True)
    shutil.copy(src / "ensemble_config.json", dst / "ensemble_config.json")
    for f in sorted(src.glob("*.onnx")):
        if not (dst / f.name).is_file():
            quantize_dynamic(f, dst / f.name, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)

    splits = pd.read_csv(ROOT / "results" / "splits.csv")
    val = splits[splits.split == "val"]
    val = val.groupby("dx", group_keys=False).apply(
        lambda g: g.sample(min(len(g), args.per_class), random_state=0))
    files = {p.stem: p for p in Path(args.images).rglob("ISIC_*.jpg")}

    fp32, int8 = load_onnx_ensemble(src), load_onnx_ensemble(dst)
    agree, max_diff = 0, 0.0
    for image_id in val.image_id:
        rgb = cv2.cvtColor(cv2.imread(str(files[image_id])), cv2.COLOR_BGR2RGB)
        a, b = fp32.predict_probs(rgb), int8.predict_probs(rgb)
        agree += int(a.argmax() == b.argmax())
        max_diff = max(max_diff, float(np.abs(a - b).max()))

    out = {
        "date": date.today().isoformat(),
        "what": "4-member int8 (dynamic, MatMul weights) vs fp32 ONNX ensemble; validation subset",
        "images": len(val), "per_class": args.per_class, "seed": 0,
        "top1_agreement": f"{agree}/{len(val)}",
        "max_abs_prob_diff": round(max_diff, 4),
        "int8_mb": {f.name: round(f.stat().st_size / 1e6, 1) for f in sorted(dst.glob("*.onnx"))},
    }
    (ROOT / "results" / "int8_parity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
