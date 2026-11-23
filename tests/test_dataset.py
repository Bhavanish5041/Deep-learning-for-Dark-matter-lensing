"""Unit tests for PyTorch StrongLensDataset and DataLoader interface."""

import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import StrongLensDataset, get_lens_dataloaders
from src.data.fits_loader import CANONICAL_FILTERS
from src.data.preprocessing import AstronomicalNormalizer


class TestStrongLensDataset(unittest.TestCase):
    """Test suite for PyTorch Dataset, tensor shape, channel ordering, and batching."""

    @classmethod
    def setUpClass(cls):
        cls.manifest_path = Path("data/manifests/dataset_manifest.csv")
        cls.train_manifest = Path("data/manifests/splits/train_manifest.csv")
        cls.val_manifest = Path("data/manifests/splits/val_manifest.csv")
        cls.test_manifest = Path("data/manifests/splits/test_manifest.csv")

    def test_dataset_tensor_shape_and_types(self):
        """Verify candidate tensor has shape (5, 128, 128) and dtype float32."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        ds = StrongLensDataset(
            manifest=self.manifest_path,
            split="train",
            target_shape=(128, 128),
        )
        self.assertGreater(len(ds), 0)

        img, label = ds[0]
        self.assertIsInstance(img, torch.Tensor)
        self.assertIsInstance(label, torch.Tensor)
        self.assertEqual(img.shape, (5, 128, 128))
        self.assertEqual(img.dtype, torch.float32)
        self.assertEqual(label.dtype, torch.int64)
        self.assertIn(label.item(), [0, 1])

    def test_candidate_counts_per_split(self):
        """Verify that dataset splits match candidate counts exactly."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        train_ds = StrongLensDataset(manifest=self.manifest_path, split="train")
        val_ds = StrongLensDataset(manifest=self.manifest_path, split="val")
        test_ds = StrongLensDataset(manifest=self.manifest_path, split="test")

        self.assertEqual(len(train_ds), 182)
        self.assertEqual(len(val_ds), 40)
        self.assertEqual(len(test_ds), 38)
        self.assertEqual(len(train_ds) + len(val_ds) + len(test_ds), 260)

    def test_channel_ordering_in_dataset(self):
        """Verify that dataset channels follow canonical HSC filter ordering."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        ds = StrongLensDataset(manifest=self.manifest_path, split="train")
        self.assertEqual(ds.channels, CANONICAL_FILTERS)

    def test_metadata_return(self):
        """Verify return_metadata=True includes candidate metadata dictionary."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        ds = StrongLensDataset(
            manifest=self.manifest_path,
            split="train",
            return_metadata=True,
        )
        img, label, meta = ds[0]
        self.assertIsInstance(meta, dict)
        self.assertIn("candidate_id", meta)
        self.assertIn("tract", meta)
        self.assertIn("label", meta)
        self.assertEqual(meta["label"], label.item())

    def test_dataset_with_fitted_normalizer(self):
        """Verify dataset integration with AstronomicalNormalizer."""
        if not self.train_manifest.exists():
            self.skipTest("train_manifest.csv not found")

        norm = AstronomicalNormalizer(mode="minmax")
        norm.fit(self.train_manifest)

        ds = StrongLensDataset(
            manifest=self.train_manifest,
            normalizer=norm,
            target_shape=(128, 128),
        )
        img, label = ds[0]
        self.assertEqual(img.shape, (5, 128, 128))
        self.assertGreaterEqual(float(img.min()), 0.0)
        self.assertLessEqual(float(img.max()), 1.0)

    def test_dataloader_batching(self):
        """Verify standard PyTorch DataLoader batching and collate."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        ds = StrongLensDataset(manifest=self.manifest_path, split="train")
        loader = DataLoader(ds, batch_size=4, shuffle=False)

        batch_imgs, batch_lbls = next(iter(loader))
        self.assertEqual(batch_imgs.shape, (4, 5, 128, 128))
        self.assertEqual(batch_lbls.shape, (4,))
        self.assertEqual(batch_imgs.dtype, torch.float32)
        self.assertEqual(batch_lbls.dtype, torch.int64)

    def test_get_lens_dataloaders_convenience(self):
        """Verify get_lens_dataloaders helper creates train, val, and test loaders."""
        if not self.manifest_path.exists():
            self.skipTest("dataset_manifest.csv not found")

        train_l, val_l, test_l, fitted_norm = get_lens_dataloaders(
            manifest_path=self.manifest_path,
            batch_size=8,
            fit_normalizer=True,
        )
        self.assertIsNotNone(fitted_norm)
        self.assertTrue(fitted_norm.is_fitted)

        # Check train loader
        imgs, lbls = next(iter(train_l))
        self.assertEqual(imgs.shape, (8, 5, 128, 128))
        self.assertEqual(lbls.shape, (8,))

        # Check val loader
        v_imgs, v_lbls = next(iter(val_l))
        self.assertEqual(v_imgs.shape, (8, 5, 128, 128))

        # Check test loader
        t_imgs, t_lbls = next(iter(test_l))
        self.assertEqual(t_imgs.shape, (8, 5, 128, 128))


if __name__ == "__main__":
    unittest.main()
