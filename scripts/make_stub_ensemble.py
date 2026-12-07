"""
Write a tiny stand-in ensemble (2 random ONNX members + ensemble_config.json) for CI container tests.

    python scripts/make_stub_ensemble.py <out_dir>

Each member is GlobalAveragePool -> Flatten -> MatMul -> Add: the real input/output contract
((N, 3, S, S) image -> (N, 7) logits) without real weights. Needs only ``onnx`` and ``numpy``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]


def make_member(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    w = numpy_helper.from_array(rng.standard_normal((3, 7)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.standard_normal(7).astype(np.float32), "b")
    nodes = [helper.make_node("GlobalAveragePool", ["image"], ["p"]),
             helper.make_node("Flatten", ["p"], ["f"]),
             helper.make_node("MatMul", ["f", "w"], ["m"]),
             helper.make_node("Add", ["m", "b"], ["logits"])]
    graph = helper.make_graph(
        nodes, "stub", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["N", 3, "H", "W"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 7])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8  # readable by older onnxruntime too
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    members = [{"file": "stub_a.pt", "size": 32}, {"file": "stub_b.pt", "size": 48}]
    for i, m in enumerate(members):
        make_member(out / m["file"].replace(".pt", ".onnx"), seed=i)
    cfg = {"description": "stub ensemble for CI (random weights, not a model)", "members": members,
           "class_order": CLASSES, "bias": [0.0] * 7}
    (out / "ensemble_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"stub ensemble written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
