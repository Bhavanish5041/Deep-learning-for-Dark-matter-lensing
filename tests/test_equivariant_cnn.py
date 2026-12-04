"""Unit tests for D4EquivariantResNet exact dihedral invariance and shapes."""

import torch

from src.models.equivariant_cnn import apply_d4_to_tensor, build_equivariant_cnn


def test_d4_equivariant_resnet_exact_invariance():
    torch.manual_seed(42)
    model = build_equivariant_cnn(in_channels=3, base_channels=8, dropout=0.0)
    model.eval()

    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        base_logits = model(x)
        for g in range(8):
            xg = apply_d4_to_tensor(x, g)
            logits_g = model(xg)
            assert torch.allclose(base_logits, logits_g, atol=1e-4, rtol=1e-4), (
                f"D4 invariance failed for group element g={g}: "
                f"max diff={(base_logits - logits_g).abs().max().item()}"
            )


def test_d4_equivariant_resnet_5band_hsc_shape():
    model = build_equivariant_cnn(in_channels=5, base_channels=16)
    x = torch.randn(4, 5, 128, 128)
    out = model(x)
    assert out.shape == (4,)
