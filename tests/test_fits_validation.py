import tempfile
import unittest
from pathlib import Path
import numpy as np
from astropy.io import fits
from src.data.validate_fits import validate_single_fits


class TestFitsValidation(unittest.TestCase):
    """Test suite for FITS cutout integrity validation."""

    def test_real_pilot_fits_file(self):
        real_fits = Path("data/images/positive/lens_9226_0.08681_-0.347502_HSC-G.fits")
        self.assertTrue(real_fits.exists())
        res = validate_single_fits(real_fits)
        self.assertTrue(res["readable"])
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["ndim"], 2)
        self.assertEqual((res["naxis2"], res["naxis1"]), (120, 120))
        self.assertEqual(res["finite_fraction"], 1.0)
        self.assertEqual(res["filter_header"], "g")
        self.assertEqual(res["failure_reasons"], "NONE")

    def test_nonexistent_file(self):
        res = validate_single_fits("data/images/positive/non_existent.fits")
        self.assertFalse(res["readable"])
        self.assertFalse(res["is_valid"])
        self.assertEqual(res["failure_reasons"], "file_not_found")

    def test_synthetic_valid_fits(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()
            hdu_pri.header["FILTER"] = "r"
            data = np.random.normal(10.0, 2.0, (64, 64)).astype(np.float32)
            hdu_img = fits.ImageHDU(data=data)
            hdu_img.header["EXTTYPE"] = "IMAGE"
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertTrue(res["readable"])
            self.assertTrue(res["is_valid"])
            self.assertEqual((res["naxis2"], res["naxis1"]), (64, 64))
            self.assertEqual(res["filter_header"], "r")
            self.assertEqual(res["finite_fraction"], 1.0)

    def test_non_2d_science_image_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()
            hdu_pri.header["FILTER"] = "g"
            # 1D array
            hdu_img = fits.ImageHDU(data=np.arange(10, dtype=np.float32))
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertFalse(res["is_valid"])
            self.assertIn("no_2d_science_image", res["failure_reasons"])

    def test_all_zeros_image_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()
            hdu_pri.header["FILTER"] = "g"
            hdu_img = fits.ImageHDU(data=np.zeros((32, 32), dtype=np.float32))
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertFalse(res["is_valid"])
            self.assertIn("all_pixels_zero", res["failure_reasons"])

    def test_zero_variance_flat_data_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()
            hdu_pri.header["FILTER"] = "g"
            # Non-zero constant value
            hdu_img = fits.ImageHDU(data=np.full((32, 32), 42.0, dtype=np.float32))
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertFalse(res["is_valid"])
            self.assertIn("zero_variance_flat_data", res["failure_reasons"])

    def test_nan_corrupted_image_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()
            hdu_pri.header["FILTER"] = "g"
            data = np.full((32, 32), np.nan, dtype=np.float32)
            hdu_img = fits.ImageHDU(data=data)
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertFalse(res["is_valid"])
            self.assertTrue(
                "low_finite_fraction" in res["failure_reasons"]
                or "no_finite_pixels" in res["failure_reasons"]
            )

    def test_missing_filter_header_fails(self):
        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            hdu_pri = fits.PrimaryHDU()  # No FILTER header card
            data = np.random.normal(5.0, 1.0, (32, 32)).astype(np.float32)
            hdu_img = fits.ImageHDU(data=data)
            hdul = fits.HDUList([hdu_pri, hdu_img])
            hdul.writeto(tmp.name, overwrite=True)

            res = validate_single_fits(tmp.name)
            self.assertFalse(res["is_valid"])
            self.assertIn("missing_filter_header", res["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
