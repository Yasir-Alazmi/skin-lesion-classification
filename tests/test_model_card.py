"""The HF model card is rendered from results/ files, so it cannot drift from them."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "scripts"))

import publish_model_card  # noqa: E402

M = json.loads((repo_root / "results" / "final_r2_metrics.json").read_text(encoding="utf-8"))
with open(repo_root / "results" / "splits.csv", newline="", encoding="utf-8") as f:
    TEST = [r["dx"] for r in csv.DictReader(f) if r["split"] == "test"]
CARD = publish_model_card.render()


def test_numbers_come_from_files():
    e, ci = M["ensemble_biased"], M["ci95"]
    lo, hi = ci["bal_acc"]
    rare = [Counter(TEST)[c] for c in ("vasc", "df")]
    for s in (
        f"{len(TEST):,} images",
        f"balanced accuracy {e['bal_acc']:.3f} [{lo:.3f}, {hi:.3f}]",
        f"macro-F1 {e['macro_f1']:.3f}",
        f"accuracy {e['acc']:.3f}",
        f"melanoma sensitivity {e['mel_sens']:.3f}",
        f"only {min(rare)}-{max(rare)} test images",
        "Melanoma sensitivity 95% CI: [{:.2f}, {:.2f}]".format(*ci["mel_sens"]),
    ):
        assert s in CARD


def test_honesty_wording():
    assert CARD.startswith("---\nlicense: mit")
    assert "Not a medical device" in CARD
    assert "has not been scored on the test set" in CARD
    assert "auc" not in CARD.lower()
    assert "94.2" not in CARD
