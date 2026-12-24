"""Unsupervised Domain Adaptation (DANN + MMD) modules for cross-survey lens finding.

Implements:
  - GradientReversalLayer (Ganin et al. 2016) for Domain-Adversarial Neural Networks (DANN)
  - Multi-kernel RBF Maximum Mean Discrepancy (MMD) loss for feature distribution alignment
  - DomainAdaptiveClassifier wrapping CompactResNet or D4EquivariantResNet to expose
    penultimate embeddings, lens classification logits, and domain discrimination logits.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Reverses gradients scaled by `alpha` during backpropagation."""

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return _GradientReversalFn.apply(x, alpha)


def mmd_rbf_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0),
) -> torch.Tensor:
    """Compute unbiased-style multi-kernel RBF Maximum Mean Discrepancy (MMD^2)."""
    if source_features.size(0) < 2 or target_features.size(0) < 2:
        return torch.tensor(0.0, device=source_features.device, dtype=source_features.dtype)

    def _pdist2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_norm = (a * a).sum(dim=1, keepdim=True)
        b_norm = (b * b).sum(dim=1, keepdim=True).t()
        return torch.clamp(a_norm + b_norm - 2.0 * (a @ b.t()), min=0.0)

    d_ss = _pdist2(source_features, source_features)
    d_tt = _pdist2(target_features, target_features)
    d_st = _pdist2(source_features, target_features)

    loss = torch.tensor(0.0, device=source_features.device, dtype=source_features.dtype)
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma * sigma)
        k_ss = torch.exp(-gamma * d_ss).mean()
        k_tt = torch.exp(-gamma * d_tt).mean()
        k_st = torch.exp(-gamma * d_st).mean()
        loss = loss + (k_ss + k_tt - 2.0 * k_st)
    return loss / len(sigmas)


class DomainAdaptiveClassifier(nn.Module):
    """Wraps a lens-finding backbone with feature extraction and a DANN domain head."""

    def __init__(self, backbone: nn.Module, arch: str = "compact"):
        super().__init__()
        self.backbone = backbone
        self.arch = arch
        if arch == "compact":
            feat_dim = backbone.fc.in_features
        elif arch == "equivariant":
            feat_dim = backbone.fc.in_features
        else:
            raise ValueError(f"Unsupported arch for DomainAdaptiveClassifier: {arch}")

        self.grl = GradientReversalLayer()
        self.domain_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "compact":
            out = self.backbone.stem(x)
            out = self.backbone.stage1(out)
            out = self.backbone.stage2(out)
            out = self.backbone.stage3(out)
            out = self.backbone.avgpool(out)
            return torch.flatten(out, 1)
        else:
            out = self.backbone.pool2(self.backbone.pool1(self.backbone.stem(x)))
            out = self.backbone.pool1(self.backbone.stage1(out))
            out = self.backbone.pool1(self.backbone.stage2(out))
            out = self.backbone.stage3(out)
            out = out.max(dim=2).values
            return F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)

    def forward(
        self, x: torch.Tensor, grl_alpha: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (lens_logits, domain_logits, features)."""
        feats = self.extract_features(x)
        lens_logits = self.backbone.fc(self.backbone.dropout(feats)).squeeze(-1)
        domain_logits = self.domain_head(self.grl(feats, alpha=grl_alpha)).squeeze(-1)
        return lens_logits, domain_logits, feats
