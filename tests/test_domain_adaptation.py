"""Unit tests for DomainAdaptiveClassifier, GradientReversalLayer, and MMD loss."""

import torch

from src.models.cnn_baseline import build_cnn_baseline
from src.models.domain_adaptation import (
    DomainAdaptiveClassifier,
    GradientReversalLayer,
    mmd_rbf_loss,
)
from src.models.equivariant_cnn import build_equivariant_cnn


def test_gradient_reversal_negates_gradient():
    x = torch.randn(4, 16, requires_grad=True)
    grl = GradientReversalLayer()
    y = grl(x, alpha=0.5)
    loss = (y ** 2).sum()
    loss.backward()
    assert torch.allclose(x.grad, -0.5 * 2.0 * x.detach(), atol=1e-5)


def test_mmd_loss_zero_for_identical_distributions():
    feats = torch.randn(16, 32)
    loss_same = mmd_rbf_loss(feats, feats.clone())
    loss_diff = mmd_rbf_loss(feats, feats + 5.0)
    assert loss_same.item() < 1e-5
    assert loss_diff.item() > 0.1


def test_domain_adaptive_classifier_compact_and_equivariant():
    for arch, backbone in (
        ("compact", build_cnn_baseline(in_channels=3)),
        ("equivariant", build_equivariant_cnn(in_channels=3, base_channels=8)),
    ):
        model = DomainAdaptiveClassifier(backbone, arch=arch)
        x = torch.randn(2, 3, 96, 96)
        lens_logits, dom_logits, feats = model(x, grl_alpha=1.0)
        assert lens_logits.shape == (2,)
        assert dom_logits.shape == (2,)
        assert feats.ndim == 2
