"""Grad-CAM on a tiny model: map shape, range, and that it finds where the class evidence is."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.gradcam import colour_layer, gradcam  # noqa: E402


def tiny_model() -> tuple[nn.Module, nn.Module]:
    conv = nn.Conv2d(3, 4, 3, padding=1)
    model = nn.Sequential(conv, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
    with torch.no_grad():  # channel 0 copies the red input; class 1 reads only channel 0
        conv.weight.zero_()
        conv.bias.zero_()
        conv.weight[0, 0, 1, 1] = 1.0
        model[4].weight.zero_()
        model[4].weight[1, 0] = 1.0
    return model, conv


def test_gradcam_shape_range_and_location():
    model, conv = tiny_model()
    x = torch.zeros(1, 3, 32, 24)
    x[0, 0, :8, :8] = 1.0  # red patch in the top-left corner
    cam = gradcam(model, conv, x, target=1)
    assert cam.shape == (32, 24)
    assert cam.min() >= 0 and abs(cam.max() - 1) < 1e-6
    assert cam[:8, :8].mean() > 5 * cam[16:, 12:].mean()


def test_colour_layer_is_rgba_with_alpha_from_map():
    layer = colour_layer(np.array([[0.0, 1.0]]), width=4, height=3)
    assert layer.shape == (3, 4, 4) and layer.dtype == np.uint8
    assert layer[:, 0, 3].max() < layer[:, -1, 3].min()
