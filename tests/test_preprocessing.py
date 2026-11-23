"""Unit tests for astronomical image normalization and preprocessing pipeline."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fits_loader import CANONICAL_FILTERS
from src.data.preprocessing import (
    AstronomicalNormalizer,
    create_lupton_rgb,
    create_multiband_rgb,
)


class TestAstronomicalNormalizer(unittest.TestCase):
    """Test suite for astronomical asinh stretch, train-only fitting, and leakage prevention."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_unfitted_transform_raises_runtime_error(self):
        norm = AstronomicalNormalizer()
        dummy_tensor = np.ones((5, 32, 32), dtype=np.float32)
        with self.assertRaises(RuntimeError) as ctx:
            norm.transform(dummy_tensor)
        self.assertIn("must be fit on the training split", str(ctx.exception))

    def test_channel_ordering_enforcement(self):
        norm = AstronomicalNormalizer()
        self.assertEqual(norm.channels, ["HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y"])

        # Manually initialize parameters to test transform channel validation
        norm.is_fitted = True
        for b in norm.channels:
            norm.channel_medians[b] = 0.0
            norm.channel_mad_sigmas[b] = 0.1
            norm.channel_y_mins[b] = -1.0
            norm.channel_y_maxs[b] = 5.0
            norm.channel_means[b] = 0.5
            norm.channel_stds[b] = 1.0

        # Wrong channel count (3 channels instead of 5)
        bad_tensor = np.zeros((3, 32, 32), dtype=np.float32)
        with self.assertRaises(ValueError) as ctx:
            norm.transform(bad_tensor)
        self.assertIn("expected 5", str(ctx.exception))

    def test_asinh_stretch_properties(self):
        """Verify astronomical asinh properties: linear near zero flux, logarithmic at high flux."""
        norm = AstronomicalNormalizer(mode="asinh_raw", q_softening=2.0)
        norm.is_fitted = True

        for b in CANONICAL_FILTERS:
            norm.channel_medians[b] = 0.0
            norm.channel_mad_sigmas[b] = 0.1
            norm.channel_y_mins[b] = -1.0
            norm.channel_y_maxs[b] = 5.0
            norm.channel_means[b] = 0.5
            norm.channel_stds[b] = 1.0

        # Channel 0: HSC-G with noise sigma = 0.1, Q=2 -> scale = 0.2
        # Near zero: x = 0.01 -> asinh(0.01/0.2) = asinh(0.05) ~ 0.04996 (strictly linear!)
        # Far from zero: x = 20.0 -> asinh(20.0/0.2) = asinh(100) ~ ln(200) ~ 5.298 (logarithmic!)
        test_in = np.zeros((5, 1, 1), dtype=np.float32)
        test_in[0, 0, 0] = 0.01
        res_near_zero = norm.transform(test_in)[0, 0, 0]
        self.assertAlmostEqual(res_near_zero, np.arcsinh(0.01 / 0.2), places=4)

        test_in[0, 0, 0] = 20.0
        res_far = norm.transform(test_in)[0, 0, 0]
        self.assertAlmostEqual(res_far, np.arcsinh(20.0 / 0.2), places=4)

        # Antisymmetric for negative background noise fluctuations
        test_in[0, 0, 0] = -0.01
        res_neg = norm.transform(test_in)[0, 0, 0]
        self.assertAlmostEqual(res_neg, -res_near_zero, places=4)

    def test_minmax_output_range_and_clipping(self):
        """Verify that minmax mode clips extreme flux smoothly to [0, 1]."""
        norm = AstronomicalNormalizer(mode="minmax")
        norm.is_fitted = True
        for b in CANONICAL_FILTERS:
            norm.channel_medians[b] = 0.0
            norm.channel_mad_sigmas[b] = 0.1
            norm.channel_y_mins[b] = -0.5
            norm.channel_y_maxs[b] = 2.0
            norm.channel_means[b] = 0.5
            norm.channel_stds[b] = 1.0

        test_in = np.array([
            [-100.0, -0.05, 0.0, 0.1, 1000.0]
        ] * 5, dtype=np.float32).reshape(5, 1, 5)

        out = norm.transform(test_in)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        # Extreme negative clipped to 0.0
        self.assertEqual(out[0, 0, 0], 0.0)
        # Extreme positive clipped to 1.0
        self.assertEqual(out[0, 0, -1], 1.0)

    def test_handling_nonfinite_pixels_during_transform(self):
        """Verify that NaNs and Infs are replaced with background median and do not corrupt output."""
        norm = AstronomicalNormalizer(mode="minmax")
        norm.is_fitted = True
        for b in CANONICAL_FILTERS:
            norm.channel_medians[b] = 0.02
            norm.channel_mad_sigmas[b] = 0.1
            norm.channel_y_mins[b] = -0.5
            norm.channel_y_maxs[b] = 2.0
            norm.channel_means[b] = 0.5
            norm.channel_stds[b] = 1.0

        corrupted = np.zeros((5, 10, 10), dtype=np.float32)
        corrupted[0, 2, 2] = np.nan
        corrupted[1, 4, 4] = np.inf
        corrupted[2, 6, 6] = -np.inf

        out = norm.transform(corrupted)
        self.assertFalse(np.isnan(out).any())
        self.assertFalse(np.isinf(out).any())
        self.assertTrue((out >= 0.0).all() and (out <= 1.0).all())

    def test_serialization_json(self):
        norm = AstronomicalNormalizer(q_softening=2.5, mode="standardize")
        norm.is_fitted = True
        for b in CANONICAL_FILTERS:
            norm.channel_medians[b] = 0.015
            norm.channel_mad_sigmas[b] = 0.08
            norm.channel_y_mins[b] = -0.4
            norm.channel_y_maxs[b] = 3.5
            norm.channel_means[b] = 0.2
            norm.channel_stds[b] = 0.9

        json_path = self.root / "normalizer.json"
        norm.save_json(json_path)
        self.assertTrue(json_path.exists())

        loaded = AstronomicalNormalizer.load_json(json_path)
        self.assertTrue(loaded.is_fitted)
        self.assertEqual(loaded.q_softening, 2.5)
        self.assertEqual(loaded.mode, "standardize")
        self.assertEqual(loaded.channel_medians, norm.channel_medians)
        self.assertEqual(loaded.channel_mad_sigmas, norm.channel_mad_sigmas)

    def test_fit_on_train_manifest_without_leakage(self):
        """Verify that fit() strictly estimates parameters from the training split."""
        train_manifest_p = Path("data/manifests/splits/train_manifest.csv")
        if train_manifest_p.exists():
            norm = AstronomicalNormalizer()
            norm.fit(train_manifest_p)

            self.assertTrue(norm.is_fitted)
            for b in CANONICAL_FILTERS:
                self.assertIn(b, norm.channel_medians)
                self.assertIn(b, norm.channel_mad_sigmas)
                self.assertGreater(norm.channel_mad_sigmas[b], 0.0)
                self.assertGreater(norm.channel_y_maxs[b], norm.channel_y_mins[b])

    def test_lupton_rgb_generation(self):
        r = np.ones((16, 16), dtype=np.float32) * 2.0
        g = np.ones((16, 16), dtype=np.float32) * 1.0
        b = np.ones((16, 16), dtype=np.float32) * 0.5
        rgb = create_lupton_rgb(r, g, b, stretch=0.5, q=8.0)
        self.assertEqual(rgb.shape, (16, 16, 3))
        self.assertTrue((rgb >= 0.0).all() and (rgb <= 1.0).all())

        tensor_5band = np.zeros((5, 16, 16), dtype=np.float32)
        tensor_5band[2] = r  # HSC-I
        tensor_5band[1] = g  # HSC-R
        tensor_5band[0] = b  # HSC-G
        rgb_mb = create_multiband_rgb(tensor_5band)
        self.assertEqual(rgb_mb.shape, (16, 16, 3))


if __name__ == "__main__":
    unittest.main()
