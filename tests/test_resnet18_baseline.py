"""Unit tests for ResNet18 baseline architecture, parameter count, and training steps."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.resnet18_baseline import ResNet18Baseline, build_resnet18_baseline


class TestResNet18Baseline(unittest.TestCase):
    """Test suite for ResNet18Baseline output shape, parameter count, and gradient updates."""

    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.model = build_resnet18_baseline(
            in_channels=5,
            dropout=0.3,
        ).to(self.device)

    def test_model_construction_and_parameter_count(self):
        """Verify model initializes with weights=None, non-zero parameters, and expected count."""
        config = self.model.get_config()
        self.assertEqual(config["model_type"], "ResNet18")
        self.assertIsNone(config["weights"])
        self.assertEqual(config["in_channels"], 5)
        self.assertEqual(config["dropout"], 0.3)

        total_params = config["total_parameters"]
        trainable_params = config["trainable_parameters"]

        self.assertGreater(total_params, 0)
        self.assertEqual(total_params, trainable_params)
        # ResNet-18 with 5-channel conv1 and (Dropout + Linear(512, 1)) has exactly 11,183,297 parameters
        self.assertEqual(total_params, 11183297)

    def test_five_channel_input_compatibility_and_output_shapes(self):
        """Verify model accepts 5-band input (B, 5, 128, 128) and outputs correct shapes."""
        self.model.eval()
        for batch_size in [1, 2, 4]:
            x = torch.randn(batch_size, 5, 128, 128, device=self.device)

            # Squeezed 1D logits (B,)
            logits_1d = self.model(x, squeeze=True)
            self.assertEqual(logits_1d.shape, (batch_size,))
            self.assertEqual(logits_1d.dtype, torch.float32)

            # Unsqueezed 2D logits (B, 1)
            logits_2d = self.model(x, squeeze=False)
            self.assertEqual(logits_2d.shape, (batch_size, 1))
            self.assertEqual(logits_2d.dtype, torch.float32)

    def test_finite_outputs(self):
        """Verify forward pass outputs are finite numbers (no NaN or Inf)."""
        self.model.eval()
        x = torch.randn(4, 5, 128, 128, device=self.device)
        logits = self.model(x, squeeze=True)
        self.assertTrue(torch.isfinite(logits).all(), "Logits contain NaN or Inf.")

    def test_predict_proba_range(self):
        """Verify predict_proba returns probabilities strictly bounded in [0, 1]."""
        self.model.eval()
        x = torch.randn(4, 5, 128, 128, device=self.device)
        probs = self.model.predict_proba(x)
        self.assertEqual(probs.shape, (4,))
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_invalid_input_dimensions_raise_error(self):
        """Verify model raises ValueError on invalid channel count or tensor dimensionality."""
        # 3 channels instead of 5
        x_3ch = torch.randn(2, 3, 128, 128, device=self.device)
        with self.assertRaises(ValueError) as ctx:
            self.model(x_3ch)
        self.assertIn("Expected 5 channels", str(ctx.exception))

        # 4 channels instead of 5
        x_4ch = torch.randn(2, 4, 128, 128, device=self.device)
        with self.assertRaises(ValueError) as ctx:
            self.model(x_4ch)
        self.assertIn("Expected 5 channels", str(ctx.exception))

        # 3D tensor instead of 4D
        x_3d = torch.randn(5, 128, 128, device=self.device)
        with self.assertRaises(ValueError) as ctx:
            self.model(x_3d)
        self.assertIn("Expected 4D input tensor", str(ctx.exception))

    def test_backpropagation_and_weight_updates(self):
        """Verify gradients flow through all layers and AdamW updates model weights."""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        pos_weight = torch.tensor([25.0], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        x = torch.randn(4, 5, 128, 128, device=self.device)
        y = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        initial_conv1_weight = self.model.backbone.conv1.weight.clone().detach()
        initial_fc_weight = self.model.backbone.fc[1].weight.clone().detach()

        # Step 1: Forward
        self.model.train()
        logits = self.model(x, squeeze=True)
        loss = criterion(logits, y)
        self.assertTrue(torch.isfinite(loss))

        # Step 2: Backward
        optimizer.zero_grad()
        loss.backward()

        # Gradients must exist and be finite
        self.assertIsNotNone(self.model.backbone.conv1.weight.grad)
        self.assertTrue(torch.isfinite(self.model.backbone.conv1.weight.grad).all())
        self.assertGreater(float(self.model.backbone.conv1.weight.grad.abs().sum()), 0.0)

        self.assertIsNotNone(self.model.backbone.fc[1].weight.grad)
        self.assertTrue(torch.isfinite(self.model.backbone.fc[1].weight.grad).all())

        # Step 3: Optimizer step
        optimizer.step()

        # Verify weights have changed
        updated_conv1_weight = self.model.backbone.conv1.weight.detach()
        updated_fc_weight = self.model.backbone.fc[1].weight.detach()

        self.assertFalse(torch.allclose(initial_conv1_weight, updated_conv1_weight))
        self.assertFalse(torch.allclose(initial_fc_weight, updated_fc_weight))

    def test_checkpoint_roundtrip(self):
        """Verify state_dict can be saved, reloaded into a fresh instance, and produce identical outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "resnet18_test.pt"

            self.model.eval()
            x = torch.randn(2, 5, 128, 128, device=self.device)
            initial_logits = self.model(x, squeeze=True).detach()

            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "model_config": self.model.get_config(),
            }
            torch.save(checkpoint, ckpt_path)
            self.assertTrue(ckpt_path.exists())

            # Load into fresh instance
            fresh_model = build_resnet18_baseline(in_channels=5, dropout=0.3).to(self.device)
            loaded_ckpt = torch.load(ckpt_path, weights_only=False)
            fresh_model.load_state_dict(loaded_ckpt["model_state_dict"])
            fresh_model.eval()

            loaded_logits = fresh_model(x, squeeze=True).detach()
            torch.testing.assert_close(initial_logits, loaded_logits)


if __name__ == "__main__":
    unittest.main()
