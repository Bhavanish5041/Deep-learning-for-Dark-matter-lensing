"""Exact D4-Equivariant Residual CNN for strong gravitational lens finding.

Inspired by DeepLense group-equivariant architectures (C8SteerableCNN / E(2)-CNNs),
implemented in pure PyTorch without external e2cnn/escnn dependencies so it runs
portably on CPU and Colab GPUs across arbitrary input channel counts (3-band Legacy/ECLIPSE
or 5-band HSC-SSP).

Mathematical guarantee:
  For any dihedral transformation g in D4 (0/90/180/270 deg rotations x reflections),
  the network output logit satisfies f(g * x) == f(x) up to floating-point precision.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Precompute D4 Cayley table:
# Elements 0..3: rot90 by k (k=0,1,2,3)
# Elements 4..7: flip(rot90(x, k))
# Let g = (f_g, r_g) where f_g in {0, 1} (flip after rotation) and r_g in {0, 1, 2, 3}.
# Applying g to x: rot90(x, r_g), then flip(-1) if f_g == 1.
def _d4_compose(g: int, h: int) -> int:
    """Return index of group composition g * h in D4."""
    fg, rg = g // 4, g % 4
    fh, rh = h // 4, h % 4
    if fg == 0:
        # r_g * (f_h * r_h) = f_h * (r_g * r_h) if fh==0 else f_h * (r_g^{-1} * r_h)?
        # Wait: let's derive with action on coordinates or direct 2D tensor test:
        # Actually: rot90(flip(rot90(x, rh)), rg) = flip(rot90(x, (rh - rg) % 4))
        if fh == 0:
            return (rg + rh) % 4
        return 4 + ((rh - rg) % 4)
    else:
        # flip(rot90(rot90(x, rh), rg)) = flip(rot90(x, (rg + rh) % 4))
        # flip(rot90(flip(rot90(x, rh)), rg)) = rot90(x, (rh - rg) % 4)
        if fh == 0:
            return 4 + ((rg + rh) % 4)
        return (rh - rg) % 4


def _d4_inverse(g: int) -> int:
    """Return index of group inverse g^{-1} in D4."""
    for h in range(8):
        if _d4_compose(g, h) == 0 and _d4_compose(h, g) == 0:
            return h
    raise RuntimeError(f"Inverse not found for {g}")


def apply_d4_to_tensor(x: torch.Tensor, g: int) -> torch.Tensor:
    """Apply D4 element g (0..7) to the last two spatial dimensions (H, W) of x."""
    fg, rg = g // 4, g % 4
    out = torch.rot90(x, k=rg, dims=(-2, -1)) if rg != 0 else x
    if fg == 1:
        out = torch.flip(out, dims=(-1,))
    return out


_D4_INV = [_d4_inverse(g) for g in range(8)]
# For output index g and input index h, we need index k = g^{-1} * h
_D4_INV_MUL = [[_d4_compose(_D4_INV[g], h) for h in range(8)] for g in range(8)]


class D4LiftingConv2d(nn.Module):
    """Lifting convolution from Z^2 (B, C_in, H, W) to D4 feature maps (B, C_out, 8, H', W')."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int = 2,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Build (8 * C_out, C_in, k, k) filter bank
        filters = torch.stack(
            [apply_d4_to_tensor(self.weight, g) for g in range(8)], dim=1
        )  # (C_out, 8, C_in, k, k)
        filters = filters.reshape(self.out_channels * 8, self.in_channels, *self.weight.shape[-2:])
        bias = self.bias.repeat_interleave(8) if self.bias is not None else None
        out = F.conv2d(x, filters, bias=bias, stride=self.stride, padding=self.padding)
        b, _, h, w = out.shape
        return out.view(b, self.out_channels, 8, h, w)


class D4GroupConv2d(nn.Module):
    """Regular D4 group convolution: (B, C_in, 8, H, W) -> (B, C_out, 8, H', W')."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, 8, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c_in, _, h, w = x.shape
        x_flat = x.reshape(b, c_in * 8, h, w)

        # Build (C_out, 8, C_in, 8, k, k)
        expanded = []
        for g in range(8):
            inv_idx = _D4_INV_MUL[g]
            w_g = self.weight[:, :, inv_idx, :, :]  # (C_out, C_in, 8, k, k)
            w_g = apply_d4_to_tensor(w_g, g)
            expanded.append(w_g)
        filters = torch.stack(expanded, dim=1)  # (C_out, 8, C_in, 8, k, k)
        filters = filters.reshape(
            self.out_channels * 8, self.in_channels * 8, *self.weight.shape[-2:]
        )
        bias = self.bias.repeat_interleave(8) if self.bias is not None else None
        out = F.conv2d(x_flat, filters, bias=bias, stride=self.stride, padding=self.padding)
        _, _, oh, ow = out.shape
        return out.view(b, self.out_channels, 8, oh, ow)


class D4ResNetBlock(nn.Module):
    """Equivariant D4 residual block (stride=1 to preserve exact D4 pixel alignment)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = D4GroupConv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = D4GroupConv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                D4GroupConv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class D4EquivariantResNet(nn.Module):
    """D4-equivariant residual classifier outputting a single scalar logit per cutout."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 16,
        layers: Tuple[int, int, int] = (2, 2, 2),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.stem = nn.Sequential(
            D4LiftingConv2d(in_channels, base_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )
        # 2x2 non-overlapping pooling preserves exact D4 symmetry on even-sized (128x128) grids
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.stage1 = self._make_stage(base_channels, base_channels, layers[0])
        self.stage2 = self._make_stage(base_channels, base_channels * 2, layers[1])
        self.stage3 = self._make_stage(base_channels * 2, base_channels * 4, layers[2])

        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(base_channels * 4, 1)

    def _make_stage(self, in_c: int, out_c: int, num_blocks: int) -> nn.Sequential:
        blocks = [D4ResNetBlock(in_c, out_c)]
        for _ in range(1, num_blocks):
            blocks.append(D4ResNetBlock(out_c, out_c))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pool2(self.pool1(self.stem(x)))  # 128 -> 32
        out = self.pool1(self.stage1(out))           # 32 -> 16
        out = self.pool1(self.stage2(out))           # 16 -> 8
        out = self.stage3(out)                       # 8 -> 8
        # Group pooling (max over 8 D4 orientations -> D4-invariant spatial map)
        out = out.max(dim=2).values  # (B, C, H, W)
        out = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        out = self.dropout(out)
        return self.fc(out).squeeze(-1)


def build_equivariant_cnn(
    in_channels: int = 3,
    base_channels: int = 16,
    layers: Tuple[int, int, int] = (2, 2, 2),
    dropout: float = 0.3,
) -> D4EquivariantResNet:
    """Factory function for D4EquivariantResNet."""
    return D4EquivariantResNet(
        in_channels=in_channels,
        base_channels=base_channels,
        layers=layers,
        dropout=dropout,
    )
