"""Unit tests for LensViT and MC-Dropout uncertainty estimation."""

import torch

from src.models.lens_vit import build_lens_vit


def test_lens_vit_forward_3band_and_5band():
    m3 = build_lens_vit(in_channels=3)
    x3 = torch.randn(2, 3, 128, 128)
    assert m3(x3).shape == (2,)

    m5 = build_lens_vit(in_channels=5)
    x5 = torch.randn(2, 5, 96, 96)
    assert m5(x5).shape == (2,)


def test_lens_vit_mc_dropout_uncertainty():
    torch.manual_seed(42)
    model = build_lens_vit(in_channels=3, dropout=0.3)
    x = torch.randn(3, 3, 128, 128)
    mean_p, std_p = model.predict_with_uncertainty(x, n_samples=8)
    assert mean_p.shape == (3,)
    assert std_p.shape == (3,)
    assert (mean_p >= 0.0).all() and (mean_p <= 1.0).all()
    assert (std_p > 0.0).all()
