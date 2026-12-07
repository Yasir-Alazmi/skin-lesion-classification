"""Tests for the Gradio Space app (``app.py``): classify() and the honesty of the Space card."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("onnxruntime")

import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeEnsemble:
    def predict_probs(self, image):
        return np.array([0.05, 0.6, 0.1, 0.1, 0.05, 0.05, 0.05])


def test_classify_returns_all_classes_named(monkeypatch):
    monkeypatch.setattr(app, "_ENSEMBLE", FakeEnsemble())
    out = app.classify(np.zeros((8, 8, 3), dtype=np.uint8))
    assert len(out) == 7
    assert out["Melanoma (mel)"] == pytest.approx(0.6)
    assert sum(out.values()) == pytest.approx(1.0)


def test_classify_rejects_empty_input():
    with pytest.raises(ValueError):
        app.classify(None)


def test_space_card_and_app_text_use_committed_numbers():
    m = json.loads((ROOT / "results" / "final_r2_metrics.json").read_text(encoding="utf-8"))
    n_test = int((pd.read_csv(ROOT / "results" / "splits.csv").split == "test").sum())
    lo, hi = m["ci95"]["bal_acc"]
    expected = [
        f"{m['ensemble_biased']['bal_acc']:.3f}",
        f"{lo:.3f}",
        f"{hi:.3f}",
        f"{m['ensemble_biased']['mel_sens']:.2f}",
        f"{m['baseline_vit224']['bal_acc']:.3f}",
        f"{n_test:,}",
    ]
    card = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
    for text in (card, app.RESULTS_TEXT):
        for value in expected:
            assert value in text, value
        assert "not a medical device" in text.lower()
        assert "auc" not in text.lower()
        assert "94.2" not in text or "retracted" in text.lower()


def test_static_page_shows_the_true_test_count_and_no_auc():
    n_test = int((pd.read_csv(ROOT / "results" / "splits.csv").split == "test").sum())
    page = (ROOT / "space" / "index.html").read_text(encoding="utf-8")
    assert f"{n_test:,} lesion-grouped" in page
    assert "not a medical device" in page.lower()
    assert "auc" not in page.lower()
