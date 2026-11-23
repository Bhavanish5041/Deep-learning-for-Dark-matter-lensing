"""Unit tests for CNN baseline architecture, finite loss, and minimal training step."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.cnn_baseline import CompactResNet, build_cnn_baseline
from src.training.train_cnn_baseline import compute_metrics, set_seed


class TestCNNBaseline(unittest.TestCase):
    """Test suite for CompactResNet output shape, loss calculation, and optimization steps."""

    def setUp(self):
        set_seed(42)
        self.device = torch.device("cpu")
        self.model = build_cnn_baseline(
            in_channels=5,
            base_channels=16,  # Use lighter base width for rapid testing
            layers=(1, 1, 1),
            dropout=0.1,
        ).to(self.device)

    def test_model_output_shape(self):
        """Verify model accepts (B, 5, 128, 128) and outputs one logit per candidate (B,)."""
        for batch_size in [1, 2, 4]:
            x = torch.randn(batch_size, 5, 128, 128, device=self.device)
            logits = self.model(x, squeeze=True)
            self.assertEqual(logits.shape, (batch_size,))
            self.assertEqual(logits.dtype, torch.float32)

            # Test unsqueezed output shape (B, 1)
            logits_2d = self.model(x, squeeze=False)
            self.assertEqual(logits_2d.shape, (batch_size, 1))

    def test_predict_proba_range(self):
        """Verify predict_proba returns sigmoid probabilities strictly in [0, 1]."""
        x = torch.randn(4, 5, 128, 128, device=self.device)
        probs = self.model.predict_proba(x)
        self.assertEqual(probs.shape, (4,))
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_invalid_input_dimensions_raise_error(self):
        """Verify model validates channel count and spatial dimensions."""
        # 3 channels instead of 5
        x_3ch = torch.randn(2, 3, 128, 128, device=self.device)
        with self.assertRaises(ValueError) as ctx:
            self.model(x_3ch)
        self.assertIn("Expected 5 channels", str(ctx.exception))

        # 3D tensor instead of 4D
        x_3d = torch.randn(5, 128, 128, device=self.device)
        with self.assertRaises(ValueError) as ctx:
            self.model(x_3d)
        self.assertIn("Expected 4D input tensor", str(ctx.exception))

    def test_finite_loss_with_class_weighting(self):
        """Verify binary classification loss is finite and non-negative."""
        x = torch.randn(4, 5, 128, 128, device=self.device)
        y = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)  # Imbalanced batch

        logits = self.model(x)

        # 1. Unweighted BCE loss
        criterion_unweighted = nn.BCEWithLogitsLoss()
        loss_unweighted = criterion_unweighted(logits, y)
        self.assertTrue(torch.isfinite(loss_unweighted))
        self.assertGreater(loss_unweighted.item(), 0.0)

        # 2. Class-weighted BCE loss (pos_weight = 25.0 as in pilot training split)
        pos_weight = torch.tensor([25.0], device=self.device)
        criterion_weighted = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss_weighted = criterion_weighted(logits, y)
        self.assertTrue(torch.isfinite(loss_weighted))
        self.assertGreater(loss_weighted.item(), 0.0)

    def test_minimal_training_step(self):
        """Verify loss backward pass computes gradients and optimizer updates weights."""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        x = torch.randn(4, 5, 128, 128, device=self.device)
        y = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        # Save initial weights of stem convolution
        initial_conv_weight = self.model.stem[0].weight.clone().detach()

        # Step 1: Forward
        self.model.train()
        logits = self.model(x)
        loss = criterion(logits, y)

        # Step 2: Backward
        optimizer.zero_grad()
        loss.backward()

        # Check that gradients were computed and are finite
        self.assertIsNotNone(self.model.stem[0].weight.grad)
        self.assertTrue(torch.isfinite(self.model.stem[0].weight.grad).all())
        self.assertGreater(float(self.model.stem[0].weight.grad.abs().sum()), 0.0)

        # Step 3: Optimizer step
        optimizer.step()

        # Verify weights have changed
        updated_conv_weight = self.model.stem[0].weight.detach()
        self.assertFalse(
            torch.allclose(initial_conv_weight, updated_conv_weight),
            "Weights should be updated by optimizer step.",
        )

    def test_checkpoint_saving_and_loading(self):
        """Verify model weights and configuration roundtrip through checkpoint dictionary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_model.pt"

            self.model.eval()
            x = torch.randn(2, 5, 128, 128, device=self.device)
            initial_logits = self.model(x).detach()

            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "model_config": self.model.get_config(),
                "normalizer_params": {"test": 123},
            }
            torch.save(checkpoint, ckpt_path)
            self.assertTrue(ckpt_path.exists())

            # Load into fresh model
            fresh_model = build_cnn_baseline(
                in_channels=5,
                base_channels=16,
                layers=(1, 1, 1),
                dropout=0.1,
            ).to(self.device)
            loaded_ckpt = torch.load(ckpt_path, weights_only=False)
            fresh_model.load_state_dict(loaded_ckpt["model_state_dict"])
            fresh_model.eval()

            loaded_logits = fresh_model(x).detach()
            torch.testing.assert_close(initial_logits, loaded_logits)


    def test_compute_metrics_accuracy_and_bounds(self):
        """Verify binary evaluation metrics computation with confusion matrix and scores."""
        y_true = np.array([0, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.4, 0.9])

        metrics = compute_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 3)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
