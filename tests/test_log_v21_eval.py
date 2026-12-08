"""scripts/log_v21_eval.flatten covers every numeric leaf of results/final_r2_metrics.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "scripts"))

import log_v21_eval  # noqa: E402

DATA = json.loads((repo_root / "results" / "final_r2_metrics.json").read_text(encoding="utf-8"))


def _leaves(x):
    if isinstance(x, dict):
        return sum(_leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(_leaves(v) for v in x)
    return int(isinstance(x, (int, float)) and not isinstance(x, bool))


def test_every_numeric_leaf_is_flattened():
    flat = log_v21_eval.flatten(DATA)
    assert len(flat) == _leaves(DATA)
    assert flat["ensemble_biased.bal_acc"] == DATA["ensemble_biased"]["bal_acc"]
    assert flat["per_class_sensitivity.vasc"] == DATA["per_class_sensitivity"]["vasc"]
    assert set(flat.values()) == set(_numbers(DATA))


def _numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)
    elif isinstance(x, list):
        for v in x:
            yield from _numbers(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x


def test_ci95_and_bias_keys(monkeypatch):
    flat = log_v21_eval.flatten(DATA)
    lo, hi = DATA["ci95"]["bal_acc"]
    assert flat["ci95.bal_acc.lo"] == lo and flat["ci95.bal_acc.hi"] == hi
    classes = json.loads(
        (repo_root / "models" / "ensemble" / "ensemble_config.json").read_text(encoding="utf-8")
    )["class_order"]
    assert flat[f"bias.{classes[0]}"] == DATA["bias"][0]
    monkeypatch.setattr(log_v21_eval, "_class_order", lambda: None)
    assert log_v21_eval.flatten({"bias": [1, 2]}) == {"bias.0": 1, "bias.1": 2}
    assert log_v21_eval.flatten({"x": {"s": "a", "n": 3}}) == {"x.n": 3}
