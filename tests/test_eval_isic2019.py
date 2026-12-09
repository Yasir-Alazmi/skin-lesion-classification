"""External-set selection and the two SCC views of scripts/eval_isic2019.py, on tiny fake tables."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_isic2019 import CODES, evaluate, external_set  # noqa: E402

COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]


def gt_table(rows):
    data = []
    for image, label in rows:
        data.append({"image": image, **{c: float(c == label) for c in COLS}})
    return pd.DataFrame(data)


def test_external_set_drops_ham_and_maps_labels():
    gt = gt_table([("ISIC_1", "MEL"), ("ISIC_2", "AK"), ("ISIC_3", "SCC"), ("HAM_1", "NV")])
    meta = pd.DataFrame(
        {
            "image": ["ISIC_1", "ISIC_2", "ISIC_3", "HAM_1"],
            "lesion_id": ["BCN_1", np.nan, "BCN_1", "HAM_L"],
        }
    )
    df = external_set(gt, meta, {"HAM_1"})
    assert list(df["image"]) == ["ISIC_1", "ISIC_2", "ISIC_3"]
    assert list(df["label"]) == ["mel", "akiec", "scc"]
    assert list(df["group"]) == ["BCN_1", "ISIC_2", "BCN_1"]  # missing lesion id -> own group


def test_external_set_rejects_unk():
    with pytest.raises(ValueError):
        external_set(
            gt_table([("ISIC_1", "UNK")]),
            pd.DataFrame({"image": ["ISIC_1"], "lesion_id": [np.nan]}),
            set(),
        )


def test_scc_views():
    labels = ["mel", "nv", "scc", "scc"]
    df = pd.DataFrame({"label": labels, "group": ["a", "b", "c", "d"]})
    probs = np.full((4, 7), 0.01)
    for i, c in enumerate(["mel", "nv", "akiec", "bcc"]):  # SCC predicted akiec once, bcc once
        probs[i, CODES.index(c)] = 0.9
    out = evaluate(df, probs, n_boot=20, seed=0)
    assert out["scc_excluded"]["n_images"] == 2
    assert out["scc_excluded"]["accuracy"]["value"] == 1.0
    assert out["scc_as_akiec"]["n_images"] == 4
    assert out["scc_as_akiec"]["accuracy"]["value"] == 0.75
