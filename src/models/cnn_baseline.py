"""Compact ResNet-style binary classifier for strong gravitational lensing candidates.

Architecture:
- Input: 5-channel multi-band cutouts (B, 5, 128, 128) corresponding strictly to
  [HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y].
- Conv stem: 7x7 conv (stride 2) + BatchNorm + ReLU + 3x3 MaxPool (stride 2) -> (B, 32, 32, 32).
- Residual stages: 3 stages of BasicBlocks with skip connections:
    Stage 1: 32 channels, 2 blocks -> (B, 32, 32, 32)
    Stage 2: 64 channels, 2 blocks (stride 2) -> (B, 64, 16, 16)
    Stage 3: 128 channels, 2 blocks (stride 2) -> (B, 128, 8, 8)
- Head: AdaptiveAvgPool2d(1, 1) + Dropout(0.3) + Linear(128, 1) -> (B,) logits.
- Output: Single scalar logit per candidate (no activation; compatible with BCEWithLogitsLoss).

Design principles:
- Compact parameter footprint (~385k params) tailored for small pilot dataset (182 train candidates).
- Preserves multi-band chromatic features (such as red lens core vs blue lensed arcs)
  without destructive flattening or early band collapsing.
- Trained from scratch without external pre-trained weights.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNetBlock(nn.Module):
    """Standard residual basic block with two 3x3 convolutions and identity skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection for dimension matching
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)
        return out


class CompactResNet(nn.Module):
    """Compact ResNet binary classifier for 5-band astronomical lensing cutouts.

    Args:
        in_channels: Number of input filter channels (default: 5 for HSC-G, R, I, Z, Y).
        base_channels: Channel width of the initial stage (default: 32).
        layers: Number of residual blocks per stage (default: (2, 2, 2)).
        dropout: Dropout rate before the final classification head (default: 0.3).
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channels: int = 32,
        layers: Tuple[int, int, int] = (2, 2, 2),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.layers_config = layers
        self.dropout_rate = dropout

        # 1. Stem: input (B, 5, 128, 128) -> (B, base_channels, 32, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # 2. Residual stages
        ch1 = base_channels
        ch2 = base_channels * 2
        ch3 = base_channels * 4

        self.stage1 = self._make_stage(ch1, ch1, blocks=layers[0], stride=1)
        self.stage2 = self._make_stage(ch1, ch2, blocks=layers[1], stride=2)
        self.stage3 = self._make_stage(ch2, ch3, blocks=layers[2], stride=2)

        # 3. Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(ch3, 1)

        self._initialize_weights()

    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        layers = [ResNetBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks):
            layers.append(ResNetBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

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

        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        logits = self.fc(out)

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
            "model_type": "CompactResNet",
            "in_channels": self.in_channels,
            "base_channels": self.base_channels,
            "layers": self.layers_config,
            "dropout": self.dropout_rate,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def build_cnn_baseline(
    in_channels: int = 5,
    base_channels: int = 32,
    layers: Tuple[int, int, int] = (2, 2, 2),
    dropout: float = 0.3,
) -> CompactResNet:
    """Convenience factory function for the CNN baseline model."""
    return CompactResNet(
        in_channels=in_channels,
        base_channels=base_channels,
        layers=layers,
        dropout=dropout,
    )
