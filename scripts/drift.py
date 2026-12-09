"""Colour-drift check: per-channel RGB mean/std of an image folder vs the HAM10000 train reference.

Commands:
    python scripts/drift.py reference --splits results/splits.csv \
        --image-dirs data/raw/HAM10000_images_part_1 data/raw/HAM10000_images_part_2 \
        --out results/drift_reference.json
    python scripts/drift.py compare <folder> --reference results/drift_reference.json \
        [--out file.json] [--limit N] [--threshold 0.5]

Each image is resized to 128x128, scaled to [0, 1], and reduced to a per-channel mean and std.
The reference stores mean/std (across images) of those per-image means and stds. `compare` reports
z-scores of the folder's mean-of-means / mean-of-stds against the reference, and flags drift when
any |z| exceeds the threshold.

Research only, not a medical device.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CHANNELS = ("R", "G", "B")
SIZE = 128
EXTS = {".jpg", ".jpeg", ".png"}


def image_stats(path):
    """Return a (2, 3) array [means, stds] per RGB channel, or None if unreadable."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.resize(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA
    )
    img = img.astype(np.float32) / 255.0
    return np.stack([img.mean(axis=(0, 1)), img.std(axis=(0, 1))])


def load_stats(paths):
    """Compute stats for many files in threads; returns (stats array (N, 2, 3), n_skipped)."""
    with ThreadPoolExecutor() as ex:
        results = list(ex.map(image_stats, paths))
    ok = [r for r in results if r is not None]
    return (np.stack(ok) if ok else np.empty((0, 2, 3))), len(results) - len(ok)


def summarize(stats):
    """Per channel: mean/std across images of the per-image means and of the per-image stds."""
    stats = np.asarray(stats, dtype=np.float64)
    out = {"n_images": int(len(stats))}
    for i, c in enumerate(CHANNELS):
        out[c] = {
            "mean_of_means": float(stats[:, 0, i].mean()),
            "std_of_means": float(stats[:, 0, i].std()),
            "mean_of_stds": float(stats[:, 1, i].mean()),
            "std_of_stds": float(stats[:, 1, i].std()),
        }
    return out


def compare(summary, reference, threshold=0.5):
    """Add z-scores vs the reference; flag drift if any |z| > threshold."""
    out = dict(summary)
    drift = False
    for c in CHANNELS:
        s, r = summary[c], reference[c]
        z_mean = (s["mean_of_means"] - r["mean_of_means"]) / r["std_of_means"]
        z_std = (s["mean_of_stds"] - r["mean_of_stds"]) / r["std_of_stds"]
        out[c] = {**s, "z_mean": float(z_mean), "z_std": float(z_std)}
        drift = drift or abs(z_mean) > threshold or abs(z_std) > threshold
    out["threshold"] = threshold
    out["drift"] = bool(drift)
    return out


def _emit(result, out):
    text = json.dumps(result, indent=2)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="build the reference from train rows of splits.csv")
    r.add_argument("--splits", default="results/splits.csv")
    r.add_argument("--image-dirs", nargs="+", required=True)
    r.add_argument("--out", default="results/drift_reference.json")
    c = sub.add_parser("compare", help="compare an image folder against the reference")
    c.add_argument("folder")
    c.add_argument("--reference", default="results/drift_reference.json")
    c.add_argument("--out")
    c.add_argument("--limit", type=int)
    c.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args(argv)

    if a.cmd == "reference":
        ids = pd.read_csv(a.splits).query("split == 'train'")["image_id"]
        dirs = [Path(d) for d in a.image_dirs]
        paths = [d / f"{i}.jpg" for i in ids for d in dirs if (d / f"{i}.jpg").exists()]
        stats, skipped = load_stats(paths)
        result = summarize(stats)
        result.update(
            skipped=skipped + len(ids) - len(paths),
            source=f"HAM10000 train split ({a.splits}), {SIZE}x{SIZE} INTER_AREA, RGB in [0,1]",
            date=date.today().isoformat(),
        )
        _emit(result, a.out)
    else:
        paths = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in EXTS)
        paths = paths[: a.limit] if a.limit else paths
        stats, skipped = load_stats(paths)
        if not len(stats):
            raise SystemExit("no readable images found")
        reference = json.loads(Path(a.reference).read_text())
        result = compare(summarize(stats), reference, a.threshold)
        result.update(skipped=skipped, folder=str(a.folder))
        _emit(result, a.out)


if __name__ == "__main__":
    main()
