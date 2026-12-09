"""Tests for scripts/drift.py using tiny synthetic PNGs (no data files, no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "scripts"))

import drift  # noqa: E402


def _folder(root, name, seed, red_shift=0, n=12):
    d = root / name
    d.mkdir()
    rng = np.random.default_rng(seed)
    for i in range(n):
        img = rng.integers(80, 160, (32, 32, 3)).astype(np.int32)  # RGB
        img[..., 0] += red_shift
        cv2.imwrite(
            str(d / f"{i}.png"),
            cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
        )
    return d


def _summary(folder):
    stats, skipped = drift.load_stats(sorted(folder.glob("*.png")))
    assert skipped == 0
    return drift.summarize(stats)


def test_image_stats_constant_image(tmp_path):
    path = tmp_path / "c.png"
    cv2.imwrite(str(path), np.full((10, 20, 3), (0, 51, 255), np.uint8))  # BGR -> R=255,G=51,B=0
    s = drift.image_stats(path)
    assert s.shape == (2, 3)
    np.testing.assert_allclose(s[0], [1.0, 0.2, 0.0], atol=1e-3)
    np.testing.assert_allclose(s[1], 0.0, atol=1e-3)


def test_image_stats_unreadable(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert drift.image_stats(bad) is None


def test_compare_same_vs_shifted(tmp_path):
    ref = _summary(_folder(tmp_path, "ref", seed=0, n=30))
    same = drift.compare(_summary(_folder(tmp_path, "same", seed=1, n=30)), ref)
    shifted = drift.compare(_summary(_folder(tmp_path, "shift", seed=2, red_shift=60, n=30)), ref)
    assert same["drift"] is False
    assert shifted["drift"] is True
    assert shifted["R"]["z_mean"] > 0.5
