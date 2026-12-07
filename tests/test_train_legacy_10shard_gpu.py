"""Tests for 10-shard Legacy DR10 GPU training helpers."""

import numpy as np
import torch

from src.training.train_legacy_10shard_gpu import (
    FocalBCEWithLogitsLoss,
    HalfTensorDataset,
    build_model,
    generate_synthetic_positives,
)


def test_focal_bce_with_logits_loss_finite():
    crit = FocalBCEWithLogitsLoss(alpha=0.75, gamma=2.0, pos_weight=4.0)
    logits = torch.tensor([2.0, -2.0, 0.1, -0.5], dtype=torch.float32)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0


def test_half_tensor_dataset_casts_to_float32():
    x_fp16 = torch.randn(4, 3, 128, 128, dtype=torch.float16)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    ds = HalfTensorDataset(x_fp16, y, augment_d4=True, seed=42)
    xi, yi = ds[0]
    assert xi.dtype == torch.float32
    assert xi.shape == (3, 128, 128)
    assert float(yi.item()) == 1.0


def test_generate_synthetic_positives_and_build_model():
    hosts = [np.random.default_rng(0).normal(0.0, 0.01, size=(3, 128, 128)).astype(np.float32)]
    synths = generate_synthetic_positives(hosts, n_samples=2, seed=42)
    assert len(synths) == 2
    assert synths[0].shape == (3, 128, 128)
    m_eq, use_d4 = build_model("equivariant")
    assert use_d4 is False
    out = m_eq(torch.zeros(1, 3, 128, 128))
    assert out.shape == (1,)
