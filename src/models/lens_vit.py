"""Compact Convolutional Vision Transformer (LensViT) with MC-Dropout Uncertainty.

Inspired by DeepLense transformer architectures (CCT / Lensiformer), combining:
  1. A multi-band convolutional tokenizer stem that preserves local arc edges
  2. Multi-head self-attention layers that capture global Einstein-ring continuity
  3. Attention pooling + MC-Dropout uncertainty estimation (mean probability & epistemic std).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LensViT(nn.Module):
    """Compact Convolutional Vision Transformer for multi-band strong lens finding."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
        image_size: int = 128,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        # Convolutional tokenizer: (B, C, 128, 128) -> (B, embed_dim, 16, 16) = 256 tokens
        self.tokenizer = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128 -> 32
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),  # 32 -> 16
        )

        token_grid = image_size // 8
        num_tokens = token_grid * token_grid
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # Sequence attention pooling (learns which spatial tokens matter most)
        self.attn_pool = nn.Linear(embed_dim, 1)
        self.head_drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(embed_dim, 1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)  # (B, D, H', W')
        b, d, h, w = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, N, D)

        if tokens.size(1) == self.pos_embed.size(1):
            tokens = tokens + self.pos_embed
        else:
            # Interpolate positional embeddings if input resolution differs (e.g., 96x96)
            g = int(self.pos_embed.size(1) ** 0.5)
            pe = self.pos_embed.transpose(1, 2).reshape(1, d, g, g)
            pe = F.interpolate(pe, size=(h, w), mode="bilinear", align_corners=False)
            tokens = tokens + pe.flatten(2).transpose(1, 2)

        tokens = self.pos_drop(tokens)
        tokens = self.norm(self.encoder(tokens))

        attn_weights = F.softmax(self.attn_pool(tokens), dim=1)  # (B, N, 1)
        pooled = (tokens * attn_weights).sum(dim=1)  # (B, D)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.fc(self.head_drop(feats)).squeeze(-1)

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor, n_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run MC-Dropout stochastic forward passes to estimate epistemic uncertainty."""
        was_training = self.training
        self.eval()
        # Enable only dropout layers for MC sampling while keeping BatchNorm fixed
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

        probs = torch.stack([torch.sigmoid(self.forward(x)) for _ in range(n_samples)], dim=0)
        mean_prob = probs.mean(dim=0)
        std_prob = probs.std(dim=0)

        self.train(was_training)
        return mean_prob, std_prob


def build_lens_vit(
    in_channels: int = 3,
    embed_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 4,
    dropout: float = 0.2,
    image_size: int = 128,
) -> LensViT:
    """Factory function for LensViT."""
    return LensViT(
        in_channels=in_channels,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        image_size=image_size,
    )
