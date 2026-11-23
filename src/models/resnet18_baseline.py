"""ResNet-18 binary classifier adapted for 5-band astronomical strong lens finding.

Architecture:
- Backbone: torchvision.models.resnet18(weights=None) initialized strictly from scratch
  without external ImageNet pre-training weights.
- Input: 5-channel multi-band cutouts (B, 5, 128, 128) corresponding strictly to
  [HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y].
- Stem: First convolution replaced with Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False).
- Body: Standard 4 residual stages of BasicBlocks with skip connections:
    layer1: 64 channels, 2 blocks -> (B, 64, 32, 32)
    layer2: 128 channels, 2 blocks (stride 2) -> (B, 128, 16, 16)
    layer3: 256 channels, 2 blocks (stride 2) -> (B, 256, 8, 8)
    layer4: 512 channels, 2 blocks (stride 2) -> (B, 512, 4, 4)
- Head: AdaptiveAvgPool2d((1, 1)) -> Dropout(p=dropout) -> Linear(512, 1).
- Output: Single scalar logit per candidate (no sigmoid activation; compatible with BCEWithLogitsLoss).

Design principles:
- Standard established deep residual baseline (11.18M parameters) to contrast with
  the custom lightweight CompactResNet (~702k parameters).
- Trained from scratch to ensure fair comparison under the small pilot dataset (182 train candidates).
- Dropout layer (p=0.3 by default) added before the final linear layer to alleviate
  overfitting on the small sample size.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18Baseline(nn.Module):
    """ResNet-18 binary classifier adapted for 5-band astronomical lensing cutouts.

    Args:
        in_channels: Number of input filter channels (default: 5 for HSC-G, R, I, Z, Y).
        dropout: Dropout probability before the final linear classification layer (default: 0.3).
    """

    def __init__(
        self,
        in_channels: int = 5,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.dropout_rate = dropout

        # Initialize torchvision ResNet18 without pre-trained weights (from scratch)
        self.backbone = resnet18(weights=None)

        # Modify stem convolution for 5 input channels instead of standard 3 (RGB)
        self.backbone.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")

        # Replace 1000-class ImageNet linear head with binary single-logit classifier
        # Prepend dropout layer to mitigate severe overfitting on small astronomical datasets
        if dropout > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(512, 1),
            )
            nn.init.xavier_uniform_(self.backbone.fc[1].weight)
            nn.init.constant_(self.backbone.fc[1].bias, 0.0)
        else:
            self.backbone.fc = nn.Linear(512, 1)
            nn.init.xavier_uniform_(self.backbone.fc.weight)
            nn.init.constant_(self.backbone.fc.bias, 0.0)

    def forward(self, x: torch.Tensor, squeeze: bool = True) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 5, H, W).
            squeeze: If True, returns 1D tensor (B,) instead of (B, 1).

        Returns:
            Scalar logit per candidate of shape (B,) if squeeze=True, else (B, 1).
        """
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {x.shape}")
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels (HSC-G, R, I, Z, Y), got {x.size(1)}"
            )

        logits = self.backbone(x)

        if squeeze:
            return logits.view(-1)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute sigmoid positive-class probabilities P(label=1 | x)."""
        logits = self.forward(x, squeeze=True)
        return torch.sigmoid(logits)

    def get_config(self) -> Dict[str, Any]:
        """Return model architecture configuration dictionary for reproducibility."""
        return {
            "model_type": "ResNet18",
            "weights": None,
            "in_channels": self.in_channels,
            "dropout": self.dropout_rate,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def build_resnet18_baseline(
    in_channels: int = 5,
    dropout: float = 0.3,
) -> ResNet18Baseline:
    """Convenience factory function for the ResNet18 baseline model."""
    return ResNet18Baseline(
        in_channels=in_channels,
        dropout=dropout,
    )
