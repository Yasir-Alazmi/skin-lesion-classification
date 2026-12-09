"""
External validation of the served 4-member ensemble on ISIC 2019 (images not in HAM10000).

    python scripts/eval_isic2019.py predict --data-dir ../skin-lesion-data/isic2019
    python scripts/eval_isic2019.py metrics --data-dir ../skin-lesion-data/isic2019

``predict`` runs the PyTorch twin of the served ONNX ensemble (same weights, preprocessing, flip TTA
and bias rule; checked against ONNX Runtime on data/samples first) on the GPU and appends one row
per image to a gitignored CSV, so it can resume. ``metrics`` writes
``results/isic2019_external.json`` with lesion-bootstrap 95% CIs. ISIC 2019 images and labels are
CC BY-NC 4.0 and never committed. Research only, not a medical device.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report import compute_metrics, lesion_bootstrap, pack  # noqa: E402

CODES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]  # model output order
ISIC_TO_CODE = {
    "NV": "nv",
    "MEL": "mel",
    "BKL": "bkl",
    "BCC": "bcc",
    "AK": "akiec",
    "VASC": "vasc",
    "DF": "df",
    "SCC": "scc",
}
PRED_CSV = ROOT / "outputs" / "isic2019_predictions.csv"
OUT_JSON = ROOT / "results" / "isic2019_external.json"


def external_set(gt: pd.DataFrame, meta: pd.DataFrame, ham_ids: set[str]) -> pd.DataFrame:
    """ISIC 2019 rows not in HAM10000: image, label (project code or 'scc'), group for bootstrap."""
    label = gt.drop(columns="image").idxmax(axis=1)
    df = pd.DataFrame({"image": gt["image"], "isic_label": label})
    df = df[~df["image"].isin(ham_ids)].merge(meta[["image", "lesion_id"]], on="image", how="left")
    if df["image"].isin(ham_ids).any():
        raise AssertionError("HAM10000 images left in the external set")
    if not df["isic_label"].isin(ISIC_TO_CODE).all():  # UNK is never used in the training labels
        raise ValueError(f"unexpected labels: {set(df['isic_label']) - set(ISIC_TO_CODE)}")
    df["label"] = df["isic_label"].map(ISIC_TO_CODE)
    # Images without a lesion id count as their own lesion.
    df["group"] = df["lesion_id"].fillna(df["image"])
    return df.reset_index(drop=True)


def evaluate(df: pd.DataFrame, probs: np.ndarray, n_boot: int, seed: int) -> dict:
    """Two views of SCC (not a training class): excluded, or a true SCC counted as akiec."""
    pred = probs.argmax(axis=1)
    keep = (df["label"] != "scc").to_numpy()
    index = {c: i for i, c in enumerate(CODES)}
    views = {
        "scc_excluded": (keep, df["label"].map(index)),
        "scc_as_akiec": (np.ones(len(df), bool), df["label"].replace("scc", "akiec").map(index)),
    }
    out = {}
    for name, (mask, y) in views.items():
        y = y.to_numpy()[mask].astype(int)
        args = (y, pred[mask], probs[mask])
        boots = lesion_bootstrap(df["group"].to_numpy()[mask], {name: args}, n_boot, seed)
        out[name] = {
            "n_images": int(mask.sum()),
            "n_lesions": int(df["group"][mask].nunique()),
            **pack(compute_metrics(*args), boots[name]),
        }
    return out


def load_tables(data_dir: Path) -> pd.DataFrame:
    gt = pd.read_csv(data_dir / "ISIC_2019_Training_GroundTruth.csv")
    meta = pd.read_csv(data_dir / "ISIC_2019_Training_Metadata.csv")
    ham = pd.read_csv(ROOT / "data" / "raw" / "HAM10000_metadata.csv")
    return external_set(gt, meta, set(ham["image_id"]))


def sample_images() -> list[np.ndarray]:
    from src.preprocess import read_image_bgr

    paths = sorted((ROOT / "data" / "samples").glob("*.jpg"))
    return [read_image_bgr(str(p))[:, :, ::-1].copy() for p in paths]


def onnx_reference(images: list[np.ndarray]) -> list[np.ndarray]:
    """Served ONNX build's probabilities; loaded and freed before the PyTorch models (RAM)."""
    from serving.model import load_onnx_ensemble

    onnx = load_onnx_ensemble(ROOT / "models" / "ensemble", threads=2)
    return [onnx.predict_probs(im) for im in images]


def predict(data_dir: Path, image_dir: Path, limit: int | None) -> None:
    import torch

    from src.ensemble import load_ensemble
    from src.preprocess import read_image_bgr

    images = sample_images()
    ref = onnx_reference(images)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ens = load_ensemble(ROOT / "models" / "ensemble", device=device)
    parity = float(max(np.abs(ens.predict_probs(im) - r).max() for im, r in zip(images, ref)))
    print(f"parity with ONNX on data/samples: max diff {parity:.2e}")
    if parity > 1e-3:
        sys.exit("PyTorch and ONNX disagree; not running")

    df = load_tables(data_dir)
    # shortcut: resume assumes one run at a time; two parallel runs append duplicate rows (metrics rejects them).
    done = set(pd.read_csv(PRED_CSV)["image"]) if PRED_CSV.is_file() else set()
    todo = [i for i in df["image"] if i not in done][:limit]
    print(f"{len(df)} external images, {len(done)} done, {len(todo)} to run on {device}")

    def run(image_id: str) -> list:
        rgb = read_image_bgr(str(image_dir / f"{image_id}.jpg"))[:, :, ::-1].copy()
        return [image_id, *np.round(ens.predict_probs(rgb), 6)]

    PRED_CSV.parent.mkdir(exist_ok=True)
    new = not PRED_CSV.is_file()
    with open(PRED_CSV, "a", newline="") as f, ThreadPoolExecutor(2) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["image", *CODES])
        for k, row in enumerate(pool.map(run, todo), 1):
            w.writerow(row)
            if k % 200 == 0:
                f.flush()
                print(f"{k}/{len(todo)}", flush=True)
    (PRED_CSV.parent / "isic2019_predict_meta.json").write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                "parity_max_abs_diff_vs_onnx_on_samples": parity,
            },
            indent=1,
        )
    )


def metrics(data_dir: Path, n_boot: int, seed: int) -> None:
    df = load_tables(data_dir)
    preds = pd.read_csv(PRED_CSV)
    if set(preds["image"]) != set(df["image"]) or len(preds) != len(df):
        sys.exit(
            f"predictions cover {len(preds)} images, expected exactly the {len(df)} external ones"
        )
    probs = df[["image"]].merge(preds, on="image")[CODES].to_numpy()
    run_meta = json.loads((PRED_CSV.parent / "isic2019_predict_meta.json").read_text())
    result = {
        "meta": {
            "date": datetime.date.today().isoformat(),
            "model": "served 4-member ConvNeXt-S ensemble (models/ensemble/ensemble_config.json), "
            "PyTorch fp32 twin of the ONNX build",
            **run_meta,
            "data": "ISIC 2019 training set (CC BY-NC 4.0) minus every HAM10000 image_id",
            "n_isic2019": 25331,
            "n_dropped_ham10000": 25331 - len(df),
            "label_counts": df["label"].value_counts().to_dict(),
            "bootstrap": f"{n_boot} resamples by lesion_id (images without one = own lesion), "
            f"seed {seed}, 95% percentile CI",
            "note": "Not comparable 1:1 with the HAM10000 test score (0.819, 5-member ensemble): "
            "different model build, sources, devices and class mix. SCC is not a "
            "training class. Research only, not a medical device.",
        },
        **evaluate(df, probs, n_boot, seed),
    }
    OUT_JSON.write_text(json.dumps(result, indent=1))
    for k in ("scc_excluded", "scc_as_akiec"):
        b, mel = result[k]["balanced_accuracy"], result[k]["per_class"]["mel"]["sensitivity"]
        print(
            f"{k}: balanced acc {b['value']:.3f} [{b['ci_low']:.3f}-{b['ci_high']:.3f}], "
            f"mel sens {mel['value']:.3f} [{mel['ci_low']:.3f}-{mel['ci_high']:.3f}]"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["predict", "metrics"])
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "skin-lesion-data" / "isic2019")
    ap.add_argument("--image-dir", type=Path, help="default: <data-dir>/images")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.step == "predict":
        predict(a.data_dir, a.image_dir or a.data_dir / "images", a.limit)
    else:
        metrics(a.data_dir, a.n_boot, a.seed)


if __name__ == "__main__":
    main()
