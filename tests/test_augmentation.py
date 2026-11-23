"""Unit tests for D4 dihedral group data augmentation and dataset integration."""

import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.augmentation import (
    D4_TRANSFORM_NAMES,
    D4Transform,
    apply_d4_transform,
    get_all_d4_transforms,
)
from src.data.dataset import StrongLensDataset, get_lens_dataloaders


class TestD4Augmentation(unittest.TestCase):
    """Test suite for D4 dihedral transformations and their integration with StrongLensDataset."""

    @classmethod
    def setUpClass(cls):
        cls.train_manifest = Path("data/manifests/splits/train_manifest.csv")
        cls.val_manifest = Path("data/manifests/splits/val_manifest.csv")
        cls.test_manifest = Path("data/manifests/splits/test_manifest.csv")
        cls.dataset_manifest = Path("data/manifests/dataset_manifest.csv")

    def test_d4_transform_names_and_count(self):
        """Verify that exactly 8 transformations are defined with clear descriptors."""
        self.assertEqual(len(D4_TRANSFORM_NAMES), 8)
        self.assertEqual(list(D4_TRANSFORM_NAMES.keys()), list(range(8)))
        for idx in range(8):
            self.assertIsInstance(D4_TRANSFORM_NAMES[idx], str)
            self.assertGreater(len(D4_TRANSFORM_NAMES[idx]), 0)

    def test_output_shapes_2d_3d_4d_torch_and_numpy(self):
        """Verify output tensor shapes are strictly preserved across 2D, 3D, and 4D inputs."""
        shapes = [(128, 128), (5, 128, 128), (2, 5, 128, 128)]

        for shape in shapes:
            # PyTorch tensor
            t_torch = torch.randn(*shape, dtype=torch.float32)
            for idx in range(8):
                out = apply_d4_transform(t_torch, idx)
                self.assertIsInstance(out, torch.Tensor)
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, torch.float32)

            # NumPy ndarray
            t_np = np.random.randn(*shape).astype(np.float32)
            for idx in range(8):
                out_np = apply_d4_transform(t_np, idx)
                self.assertIsInstance(out_np, np.ndarray)
                self.assertEqual(out_np.shape, shape)
                self.assertEqual(out_np.dtype, np.float32)

    def test_all_channels_receive_identical_spatial_transformation(self):
        """Verify that all five channels in (5, H, W) undergo the exact same spatial transformation."""
        h, w = 128, 128
        # Create distinct patterns in each channel
        c0 = torch.arange(h * w, dtype=torch.float32).reshape(h, w)
        c1 = torch.arange(h * w, dtype=torch.float32).reshape(h, w).T
        c2 = torch.zeros(h, w, dtype=torch.float32)
        c2[25, 45] = 999.0  # Asymmetric hot pixel
        c3 = torch.randn(h, w, dtype=torch.float32)
        c4 = torch.sin(c0 / 10.0)

        tensor_5ch = torch.stack([c0, c1, c2, c3, c4], dim=0)
        self.assertEqual(tensor_5ch.shape, (5, h, w))

        for idx in range(8):
            transformed_5ch = apply_d4_transform(tensor_5ch, idx)
            self.assertEqual(transformed_5ch.shape, (5, h, w))

            # Channel-by-channel verification: each channel slice must match single-channel transform
            for c in range(5):
                single_channel_trans = apply_d4_transform(tensor_5ch[c], idx)
                self.assertTrue(
                    torch.equal(transformed_5ch[c], single_channel_trans),
                    f"Channel {c} diverged for transformation index {idx} ({D4_TRANSFORM_NAMES[idx]}).",
                )

            # Check that the hot pixel in channel 2 appears at the exact same location
            hot_coord = (transformed_5ch[2] == 999.0).nonzero(as_tuple=False)
            self.assertEqual(len(hot_coord), 1)

    def test_transformations_preserve_pixel_values(self):
        """Verify that transformations strictly permute pixel locations without altering flux values."""
        tensor = torch.randn(5, 64, 64, dtype=torch.float32)

        for idx in range(8):
            out = apply_d4_transform(tensor, idx)

            for c in range(5):
                orig_sorted, _ = torch.sort(tensor[c].flatten())
                trans_sorted, _ = torch.sort(out[c].flatten())
                # Exact value equality (no interpolation, no blurring, no intensity change)
                self.assertTrue(
                    torch.equal(orig_sorted, trans_sorted),
                    f"Pixel values altered for transform {idx} in channel {c}.",
                )
                self.assertAlmostEqual(float(out[c].mean()), float(tensor[c].mean()), places=5)
                self.assertAlmostEqual(float(out[c].std()), float(tensor[c].std()), places=5)

    def test_d4_group_distinctness_and_inverses(self):
        """Verify all 8 D4 transformations are mutually distinct and group axioms hold."""
        # Highly asymmetric 2D array
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        x[0, 1] = 100.0
        x[1, 2] = 200.0

        all_transforms = get_all_d4_transforms(x)
        self.assertEqual(len(all_transforms), 8)

        # Check distinctness
        for i in range(8):
            for j in range(i + 1, 8):
                self.assertFalse(
                    torch.equal(all_transforms[i], all_transforms[j]),
                    f"Transformations {i} and {j} collided: {D4_TRANSFORM_NAMES[i]} vs {D4_TRANSFORM_NAMES[j]}.",
                )

        # Verify group relations:
        # r: 90° CCW (idx 1), s: horizontal reflection (idx 4)
        r = lambda t: apply_d4_transform(t, 1)
        s = lambda t: apply_d4_transform(t, 4)

        # r^4 == Identity
        self.assertTrue(torch.equal(r(r(r(r(x)))), x))
        # s^2 == Identity
        self.assertTrue(torch.equal(s(s(x)), x))
        # s r s == r^3 (idx 3)
        self.assertTrue(torch.equal(s(r(s(x))), r(r(r(x)))))

    def test_reproducibility_with_fixed_seed(self):
        """Verify that D4Transform produces identical transformation sequences with fixed seeds."""
        tensor = torch.randn(5, 32, 32)

        t1 = D4Transform(seed=12345)
        t2 = D4Transform(seed=12345)

        outputs1 = [t1(tensor) for _ in range(25)]
        outputs2 = [t2(tensor) for _ in range(25)]

        for i, (o1, o2) in enumerate(zip(outputs1, outputs2)):
            self.assertTrue(
                torch.equal(o1, o2),
                f"Step {i} diverged between two identically seeded D4Transform instances.",
            )

        # Test set_seed resets the sequence
        t1.set_seed(12345)
        reset_outputs = [t1(tensor) for _ in range(25)]
        for i, (o1, r_out) in enumerate(zip(outputs1, reset_outputs)):
            self.assertTrue(
                torch.equal(o1, r_out),
                f"Step {i} diverged after calling set_seed(12345).",
            )

    def test_dataset_integration_labels_and_metadata_preserved(self):
        """Verify StrongLensDataset with D4 augmentation preserves labels and metadata."""
        if not self.train_manifest.exists():
            self.skipTest("train_manifest.csv not found")

        # Unaugmented reference
        ds_unaug = StrongLensDataset(
            manifest=self.train_manifest,
            augment_d4=False,
            return_metadata=True,
        )
        # Augmented dataset
        ds_aug = StrongLensDataset(
            manifest=self.train_manifest,
            augment_d4=True,
            augment_seed=42,
            return_metadata=True,
        )

        self.assertEqual(len(ds_aug), len(ds_unaug))

        for idx in range(min(15, len(ds_aug))):
            img_u, lbl_u, meta_u = ds_unaug[idx]
            img_a, lbl_a, meta_a = ds_aug[idx]

            # Shape and type checks
            self.assertEqual(img_a.shape, (5, 128, 128))
            self.assertEqual(img_a.dtype, torch.float32)

            # Labels must be strictly identical
            self.assertEqual(lbl_a.item(), lbl_u.item())

            # Metadata must be strictly identical
            self.assertEqual(meta_a["candidate_id"], meta_u["candidate_id"])
            self.assertEqual(meta_a["label"], meta_u["label"])
            self.assertEqual(meta_a["tract"], meta_u["tract"])
            self.assertEqual(meta_a["ra"], meta_u["ra"])
            self.assertEqual(meta_a["dec"], meta_u["dec"])

    def test_validation_and_test_data_never_augmented(self):
        """Verify that validation and test datasets strictly reject augmentation."""
        if not self.val_manifest.exists() or not self.test_manifest.exists():
            self.skipTest("Validation or test manifest not found")

        # 1. Validation split rejection
        with self.assertRaises(ValueError) as ctx_val:
            StrongLensDataset(
                manifest=self.val_manifest,
                split="val",
                augment_d4=True,
            )
        self.assertIn("strictly prohibited", str(ctx_val.exception))

        # 2. Test split rejection
        with self.assertRaises(ValueError) as ctx_test:
            StrongLensDataset(
                manifest=self.test_manifest,
                split="test",
                augment_d4=True,
            )
        self.assertIn("strictly prohibited", str(ctx_test.exception))

        # 3. Explicit transform rejection on validation
        with self.assertRaises(ValueError) as ctx_t:
            StrongLensDataset(
                manifest=self.val_manifest,
                split="val",
                transform=D4Transform(),
            )
        self.assertIn("strictly prohibited", str(ctx_t.exception))

        # 4. Inherent split detected from manifest records
        with self.assertRaises(ValueError):
            StrongLensDataset(
                manifest=self.val_manifest,  # all rows have split=='val'
                augment_d4=True,
            )

    def test_get_lens_dataloaders_augmentation_isolation(self):
        """Verify get_lens_dataloaders isolates augmentation strictly to the training loader."""
        if not self.dataset_manifest.exists():
            self.skipTest("dataset_manifest.csv not found")

        train_l, val_l, test_l, _ = get_lens_dataloaders(
            manifest_path=self.dataset_manifest,
            batch_size=4,
            fit_normalizer=True,
            augment_train=True,
            augment_seed=42,
        )

        # Training dataset must have D4 transform enabled
        self.assertTrue(train_l.dataset.augment_d4)
        self.assertIsNotNone(train_l.dataset.transform)

        # Validation and test datasets MUST NOT have transforms or augmentation
        self.assertFalse(val_l.dataset.augment_d4)
        self.assertIsNone(val_l.dataset.transform)

        self.assertFalse(test_l.dataset.augment_d4)
        self.assertIsNone(test_l.dataset.transform)

    def test_error_handling_on_invalid_arguments(self):
        """Verify error handling on invalid transformation indices and probabilities."""
        t = torch.randn(5, 32, 32)
        with self.assertRaises(ValueError):
            apply_d4_transform(t, -1)
        with self.assertRaises(ValueError):
            apply_d4_transform(t, 8)
        with self.assertRaises(ValueError):
            apply_d4_transform(torch.tensor([1.0, 2.0]), 1)  # 1D tensor

        with self.assertRaises(ValueError):
            D4Transform(p=-0.1)
        with self.assertRaises(ValueError):
            D4Transform(p=1.5)


if __name__ == "__main__":
    unittest.main()
