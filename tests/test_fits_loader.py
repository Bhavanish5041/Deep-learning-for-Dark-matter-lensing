"""Unit tests for FITS cutout loader, HDU selection, and dimension handling."""

import tempfile
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.io import fits

from src.data.fits_loader import (
    CANONICAL_FILTERS,
    load_multiband_cutout,
    load_science_image_from_fits,
    pad_to_target_shape,
)


class TestFITSLoader(unittest.TestCase):
    """Test suite for FITS science HDU selection, dimension padding, and non-finite handling."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_fits_with_hdus(
        self,
        path: Path,
        hdu0_data: Optional[np.ndarray],
        hdu1_data: Optional[np.ndarray],
        hdu0_header: Optional[dict] = None,
        hdu1_header: Optional[dict] = None,
        hdu1_exttype: str = "IMAGE",
    ):
        """Create a multi-extension FITS file mimicking HSC survey conventions."""
        path.parent.mkdir(parents=True, exist_ok=True)
        hdus = []

        # Primary HDU
        primary = fits.PrimaryHDU(data=hdu0_data)
        if hdu0_header:
            for k, v in hdu0_header.items():
                primary.header[k] = v
        hdus.append(primary)

        # Extension HDU
        if hdu1_data is not None:
            ext = fits.ImageHDU(data=hdu1_data)
            ext.header["EXTTYPE"] = hdu1_exttype
            if hdu1_header:
                for k, v in hdu1_header.items():
                    ext.header[k] = v
            hdus.append(ext)

        hdul = fits.HDUList(hdus)
        hdul.writeto(path, overwrite=True)

    def test_science_hdu_selection_empty_primary(self):
        """Verify that when HDU 0 has no data, HDU 1 with 2D array is selected."""
        p = self.root / "empty_primary.fits"
        expected_data = np.arange(100, dtype=np.float32).reshape(10, 10)
        self._create_fits_with_hdus(
            p,
            hdu0_data=None,  # Empty PRIMARY header!
            hdu1_data=expected_data,
            hdu0_header={"FILTER": "HSC-I"},
            hdu1_exttype="IMAGE",
        )

        data, mask, meta = load_science_image_from_fits(p, target_shape=None)
        self.assertEqual(meta["science_hdu_index"], 1)
        self.assertEqual(meta["original_shape"], (10, 10))
        np.testing.assert_allclose(data, expected_data)
        self.assertFalse(mask.any(), "No invalid pixels expected.")

    def test_science_hdu_selection_explicit_exttype(self):
        """Verify that HDU with EXTTYPE=='IMAGE' is chosen over other extensions."""
        p = self.root / "three_hdus.fits"
        mask_arr = np.zeros((10, 10), dtype=np.int32)
        sci_arr = np.ones((10, 10), dtype=np.float32) * 5.0

        hdus = [
            fits.PrimaryHDU(),
            fits.ImageHDU(data=mask_arr),  # HDU 1 is mask
            fits.ImageHDU(data=sci_arr),   # HDU 2 is science image
        ]
        hdus[1].header["EXTTYPE"] = "MASK"
        hdus[2].header["EXTTYPE"] = "IMAGE"

        fits.HDUList(hdus).writeto(p, overwrite=True)

        data, _, meta = load_science_image_from_fits(p, target_shape=None)
        self.assertEqual(meta["science_hdu_index"], 2)
        np.testing.assert_allclose(data, sci_arr)

    def test_missing_2d_science_array_raises_error(self):
        p = self.root / "no_data.fits"
        fits.HDUList([fits.PrimaryHDU()]).writeto(p, overwrite=True)

        with self.assertRaises(ValueError) as ctx:
            load_science_image_from_fits(p)
        self.assertIn("No 2D science image array found", str(ctx.exception))

    def test_center_padding_preserves_pixels_without_stretching(self):
        """Verify that variable cutout dimensions are center-padded with zero stretching or discard."""
        shapes_to_test = [
            ((120, 120), (4, 4, 4, 4)),
            ((121, 121), (3, 4, 3, 4)),
            ((122, 121), (3, 3, 3, 4)),
            ((121, 120), (3, 4, 4, 4)),
            ((121, 122), (3, 4, 3, 3)),
        ]
        target_shape = (128, 128)

        for (in_h, in_w), (exp_top, exp_bot, exp_left, exp_right) in shapes_to_test:
            raw_img = np.random.RandomState(42).randn(in_h, in_w).astype(np.float32)
            padded, (top, bot, left, right) = pad_to_target_shape(raw_img, target_shape=target_shape)

            self.assertEqual(padded.shape, target_shape)
            self.assertEqual((top, bot, left, right), (exp_top, exp_bot, exp_left, exp_right))

            # Inner pixels must be exact match to raw input (zero stretching, zero interpolation!)
            unpadded = padded[top : target_shape[0] - bot, left : target_shape[1] - right]
            np.testing.assert_allclose(unpadded, raw_img)

            # Border margin pixels must equal pad_value (0.0)
            if top > 0:
                self.assertTrue((padded[:top, :] == 0.0).all())
            if bot > 0:
                self.assertTrue((padded[-bot:, :] == 0.0).all())
            if left > 0:
                self.assertTrue((padded[:, :left] == 0.0).all())
            if right > 0:
                self.assertTrue((padded[:, -right:] == 0.0).all())

    def test_oversized_cutout_raises_value_error(self):
        """Verify that exceeding target shape raises error instead of discarding pixels."""
        large_img = np.zeros((130, 130), dtype=np.float32)
        with self.assertRaises(ValueError) as ctx:
            pad_to_target_shape(large_img, target_shape=(128, 128))
        self.assertIn("exceed target dimensions", str(ctx.exception))

    def test_nonfinite_pixels_handled_and_masked(self):
        """Verify NaN/Inf pixels are cleanly detected, masked, and replaced."""
        raw_img = np.ones((10, 10), dtype=np.float32)
        raw_img[2, 3] = np.nan
        raw_img[5, 5] = np.inf
        raw_img[7, 8] = -np.inf

        p = self.root / "corrupted_pixels.fits"
        self._create_fits_with_hdus(p, hdu0_data=None, hdu1_data=raw_img)

        data, mask, meta = load_science_image_from_fits(
            p,
            target_shape=None,
            replace_nonfinite=True,
            nonfinite_fill_value=-999.0,
        )

        self.assertEqual(meta["finite_pixels"], 97)
        self.assertEqual(meta["total_pixels"], 100)
        self.assertAlmostEqual(meta["finite_fraction"], 0.97)

        # Check that NaNs/Infs are replaced and not present in clean data
        self.assertFalse(np.isnan(data).any())
        self.assertFalse(np.isinf(data).any())
        self.assertEqual(data[2, 3], -999.0)
        self.assertEqual(data[5, 5], -999.0)
        self.assertEqual(data[7, 8], -999.0)

        # Mask must identify the non-finite locations
        self.assertTrue(mask[2, 3])
        self.assertTrue(mask[5, 5])
        self.assertTrue(mask[7, 8])
        self.assertFalse(mask[0, 0])

    def test_load_actual_positive_and_negative_cutouts(self):
        """Verify loader on real project FITS files."""
        pos_path = Path("data/images/positive/lens_9226_0.08681_-0.347502_HSC-G.fits")
        neg_path = Path("data/images/negative/negative_40576377111447944_HSC-G.fits")

        if pos_path.exists():
            data, mask, meta = load_science_image_from_fits(pos_path, target_shape=(128, 128))
            self.assertEqual(data.shape, (128, 128))
            self.assertEqual(meta["original_shape"], (120, 120))
            self.assertEqual(meta["science_hdu_index"], 1)
            self.assertTrue(meta["has_mask_hdu"])
            self.assertTrue(meta["has_variance_hdu"])

        if neg_path.exists():
            data, mask, meta = load_science_image_from_fits(neg_path, target_shape=(128, 128))
            self.assertEqual(data.shape, (128, 128))
            self.assertEqual(meta["original_shape"], (121, 121))
            self.assertEqual(meta["science_hdu_index"], 1)


if __name__ == "__main__":
    unittest.main()
