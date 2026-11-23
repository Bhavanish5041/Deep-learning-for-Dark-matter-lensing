"""Unit tests for HSC PDR3 negative galaxy cutout downloading and validation.

Tests:
1. Filename generation and normalization (no double .fits extensions).
2. FITS validation (shape 121x121, finite pixels, non-zero variance, Astropy readability).
3. Resume and skip behavior (skipping existing valid files, partial resume, invalid file re-download).
4. Failure handling (subprocess failure, timeouts, missing script, missing files, corrupt files).
5. Dry run mode and limit constraints.
6. End-to-end download flow with mock downloader script.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from astropy.io import fits

from src.data.download_negative_cutouts import (
    HSC_OPTICAL_FILTERS,
    EXPECTED_CUTOUT_SHAPE,
    normalize_filter_name,
    get_negative_fits_filename,
    validate_downloaded_fits,
    download_cutouts_for_object,
    download_negative_cutouts,
    resolve_credentials,
)
from unittest.mock import patch


def create_synthetic_fits(
    filepath: Path,
    shape: Tuple[int, int] = (121, 121),
    filter_name: str = "HSC-G",
    nan_fraction: float = 0.0,
    all_zeros: bool = False,
    flat_value: float = None,
) -> Path:
    """Create a synthetic HSC-like FITS cutout file for testing."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    hdu_pri = fits.PrimaryHDU()
    hdu_pri.header["TELESCOP"] = "Subaru"
    hdu_pri.header["INSTRUME"] = "HSC"

    if all_zeros:
        data = np.zeros(shape, dtype=np.float32)
    elif flat_value is not None:
        data = np.full(shape, flat_value, dtype=np.float32)
    else:
        # Realistic noisy galaxy background
        rng = np.random.default_rng(42)
        data = rng.normal(loc=10.0, scale=2.5, size=shape).astype(np.float32)
        if nan_fraction > 0.0:
            nan_mask = rng.uniform(0.0, 1.0, size=shape) < nan_fraction
            data[nan_mask] = np.nan

    hdu_img = fits.ImageHDU(data=data)
    hdu_img.header["EXTTYPE"] = "IMAGE"
    hdu_img.header["FILTER"] = filter_name

    hdul = fits.HDUList([hdu_pri, hdu_img])
    hdul.writeto(str(filepath), overwrite=True)
    return filepath


class TestFilenameGeneration(unittest.TestCase):
    """Test suite for deterministic filename generation and filter normalization."""

    def test_deterministic_filename_standard(self):
        obj_id = 40576377111447944
        expected = "negative_40576377111447944_HSC-G.fits"
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-G"), expected)
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-R"), "negative_40576377111447944_HSC-R.fits")
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-I"), "negative_40576377111447944_HSC-I.fits")
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-Z"), "negative_40576377111447944_HSC-Z.fits")
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-Y"), "negative_40576377111447944_HSC-Y.fits")

    def test_filter_normalization(self):
        self.assertEqual(normalize_filter_name("g"), "HSC-G")
        self.assertEqual(normalize_filter_name("R"), "HSC-R")
        self.assertEqual(normalize_filter_name("i"), "HSC-I")
        self.assertEqual(normalize_filter_name("Z"), "HSC-Z")
        self.assertEqual(normalize_filter_name("y"), "HSC-Y")
        self.assertEqual(normalize_filter_name("hsc-g"), "HSC-G")
        self.assertEqual(normalize_filter_name("HSC-R"), "HSC-R")

    def test_avoid_double_fits_extension(self):
        obj_id = "test_obj_123"
        # Trailing .fits on filter name
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-G.fits"), "negative_test_obj_123_HSC-G.fits")
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-G.FITS"), "negative_test_obj_123_HSC-G.fits")
        # Trailing .fits.fits
        self.assertEqual(get_negative_fits_filename(obj_id, "HSC-G.fits.fits"), "negative_test_obj_123_HSC-G.fits")
        # Single .fits guarantee
        fn = get_negative_fits_filename(obj_id, "g")
        self.assertFalse(fn.endswith(".fits.fits"))
        self.assertTrue(fn.endswith(".fits"))
        self.assertEqual(fn.count(".fits"), 1)


class TestFitsValidation(unittest.TestCase):
    """Test suite for Astropy validation of negative cutouts."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.test_dir.name)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_valid_synthetic_fits_121_121(self):
        path = self.dir_path / "valid_121_121.fits"
        create_synthetic_fits(path, shape=(121, 121))
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertTrue(is_valid)
        self.assertEqual(dims, (121, 121))
        self.assertEqual(err, "")

    def test_valid_synthetic_fits_121_122(self):
        path = self.dir_path / "valid_121_122.fits"
        create_synthetic_fits(path, shape=(121, 122))
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertTrue(is_valid)
        self.assertEqual(dims, (121, 122))
        self.assertEqual(err, "")

    def test_valid_synthetic_fits_122_121(self):
        path = self.dir_path / "valid_122_121.fits"
        create_synthetic_fits(path, shape=(122, 121))
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertTrue(is_valid)
        self.assertEqual(dims, (122, 121))
        self.assertEqual(err, "")

    def test_rejected_out_of_range_shape_121_130(self):
        path = self.dir_path / "rejected_121_130.fits"
        create_synthetic_fits(path, shape=(121, 130))
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertEqual(dims, (121, 130))
        self.assertIn("Dimension out of acceptable range", err)

    def test_rejected_out_of_range_shape_119_121(self):
        path = self.dir_path / "rejected_119_121.fits"
        create_synthetic_fits(path, shape=(119, 121))
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertEqual(dims, (119, 121))
        self.assertIn("Dimension out of acceptable range", err)

    def test_explicit_expected_shape_enforcement(self):
        path = self.dir_path / "explicit_mismatch.fits"
        create_synthetic_fits(path, shape=(120, 120))
        is_valid, dims, err = validate_downloaded_fits(path, expected_shape=(121, 121))
        self.assertFalse(is_valid)
        self.assertEqual(dims, (120, 120))
        self.assertIn("Dimension mismatch", err)

    def test_nonexistent_file(self):
        path = self.dir_path / "nonexistent.fits"
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertIsNone(dims)
        self.assertIn("does not exist", err.lower())

    def test_empty_zero_byte_file(self):
        path = self.dir_path / "empty.fits"
        path.write_bytes(b"")
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertIsNone(dims)
        self.assertIn("empty", err.lower())

    def test_all_zeros_fails(self):
        path = self.dir_path / "all_zeros.fits"
        create_synthetic_fits(path, shape=(121, 121), all_zeros=True)
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertEqual(dims, (121, 121))
        self.assertIn("All finite pixels are zero", err)

    def test_zero_variance_flat_data_fails(self):
        path = self.dir_path / "flat.fits"
        create_synthetic_fits(path, shape=(121, 121), flat_value=42.0)
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertEqual(dims, (121, 121))
        self.assertIn("Zero-variance", err)

    def test_high_nan_fraction_fails(self):
        path = self.dir_path / "high_nan.fits"
        create_synthetic_fits(path, shape=(121, 121), nan_fraction=0.15)
        is_valid, dims, err = validate_downloaded_fits(path, min_finite_fraction=0.95)
        self.assertFalse(is_valid)
        self.assertEqual(dims, (121, 121))
        self.assertIn("Insufficient finite pixels", err)

    def test_corrupt_non_fits_bytes(self):
        path = self.dir_path / "corrupt.fits"
        path.write_bytes(b"NOT A FITS FILE GARBAGE DATA 12345")
        is_valid, dims, err = validate_downloaded_fits(path)
        self.assertFalse(is_valid)
        self.assertIsNone(dims)
        self.assertIn("Astropy read error", err)


class TestResumeSkipBehavior(unittest.TestCase):
    """Test suite for resume and skip functionality."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.test_dir.name) / "negative_images"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_skip_when_all_valid_exist(self):
        obj_id = "test_skip_all"
        # Pre-populate all 5 valid FITS cutouts
        for filt in HSC_OPTICAL_FILTERS:
            path = self.output_dir / get_negative_fits_filename(obj_id, filt)
            create_synthetic_fits(path, shape=(121, 121), filter_name=filt)

        # Calling download_cutouts_for_object with resume=True should skip all without calling downloader
        results = download_cutouts_for_object(
            object_id=obj_id,
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            resume=True,
            download_script=Path("/nonexistent/script.py"),  # Should never be called
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "skipped_existing")
            self.assertEqual(r["dimensions"], "121x121")
            self.assertEqual(r["error_message"], "")

    def test_partial_resume_skips_only_valid_bands(self):
        obj_id = "test_partial"
        # Pre-populate only HSC-G and HSC-R
        create_synthetic_fits(self.output_dir / get_negative_fits_filename(obj_id, "HSC-G"), (121, 121))
        create_synthetic_fits(self.output_dir / get_negative_fits_filename(obj_id, "HSC-R"), (121, 121))

        # In dry run mode: HSC-G and HSC-R should be skipped_existing, others should be dry_run
        results = download_cutouts_for_object(
            object_id=obj_id,
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            resume=True,
            dry_run=True,
        )
        self.assertEqual(len(results), 5)
        status_map = {r["filter"]: r["status"] for r in results}
        self.assertEqual(status_map["HSC-G"], "skipped_existing")
        self.assertEqual(status_map["HSC-R"], "skipped_existing")
        self.assertEqual(status_map["HSC-I"], "dry_run")
        self.assertEqual(status_map["HSC-Z"], "dry_run")
        self.assertEqual(status_map["HSC-Y"], "dry_run")

    def test_invalid_existing_file_is_not_skipped(self):
        obj_id = "test_invalid_existing"
        bad_path = self.output_dir / get_negative_fits_filename(obj_id, "HSC-G")
        bad_path.write_bytes(b"")  # 0-byte corrupt file

        # In dry run mode: invalid existing file must not be marked skipped_existing
        results = download_cutouts_for_object(
            object_id=obj_id,
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            resume=True,
            dry_run=True,
        )
        status_map = {r["filter"]: r["status"] for r in results}
        self.assertEqual(status_map["HSC-G"], "dry_run")

    def test_skip_when_existing_file_has_121_122_shape(self):
        obj_id = "test_shape_121_122"
        # Pre-populate with valid 121x122 FITS cutouts (like candidate 40576377111460885)
        for filt in HSC_OPTICAL_FILTERS:
            path = self.output_dir / get_negative_fits_filename(obj_id, filt)
            create_synthetic_fits(path, shape=(121, 122), filter_name=filt)

        results = download_cutouts_for_object(
            object_id=obj_id,
            ra=0.733,
            dec=-1.426,
            tract=9226,
            output_dir=self.output_dir,
            resume=True,
            download_script=Path("/nonexistent/script.py"),  # Must not be called
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "skipped_existing")
            self.assertEqual(r["dimensions"], "121x122")
            self.assertEqual(r["error_message"], "")


class TestFailureHandling(unittest.TestCase):
    """Test suite for downloader failure modes and safe continuation."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.test_dir.name) / "negative_images"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir = Path(self.test_dir.name) / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_missing_downloader_script(self):
        results = download_cutouts_for_object(
            object_id="fail_no_script",
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            download_script=Path(self.test_dir.name) / "missing_downloader.py",
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "failed")
            self.assertIn("not found", r["error_message"].lower())

    def test_downloader_nonzero_exit_code(self):
        # Create a mock script that exits with an error
        fail_script = self.bin_dir / "mock_fail.py"
        fail_script.write_text(
            "import sys\nsys.stderr.write('HTTP 500: HSC server temporary failure\\n')\nsys.exit(1)\n"
        )
        results = download_cutouts_for_object(
            object_id="fail_proc",
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            download_script=fail_script,
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "failed")
            self.assertIn("HSC server temporary failure", r["error_message"])

    def test_downloader_timeout(self):
        # Create a mock script that sleeps
        sleep_script = self.bin_dir / "mock_sleep.py"
        sleep_script.write_text("import time\ntime.sleep(10)\n")
        results = download_cutouts_for_object(
            object_id="fail_timeout",
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            download_script=sleep_script,
            timeout=1,
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "failed")
            self.assertIn("timed out", r["error_message"])

    def test_missing_expected_fits_file_in_output(self):
        # Mock script exits 0 but creates no files
        noop_script = self.bin_dir / "mock_noop.py"
        noop_script.write_text("import sys\nsys.exit(0)\n")
        results = download_cutouts_for_object(
            object_id="fail_missing_fits",
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            download_script=noop_script,
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "failed")
            self.assertIn("not found", r["error_message"].lower())

    def test_corrupt_fits_quarantined_and_not_saved(self):
        # Mock script creates corrupt 0-byte FITS in temp dir
        corrupt_script = self.bin_dir / "mock_corrupt.py"
        corrupt_script.write_text(
            "import sys\n"
            "for filt in ['HSC-G', 'HSC-R', 'HSC-I', 'HSC-Z', 'HSC-Y']:\n"
            "    open(f'temp_{filt}.fits', 'wb').close()\n"
        )
        results = download_cutouts_for_object(
            object_id="fail_corrupt",
            ra=0.700,
            dec=-1.450,
            tract=9226,
            output_dir=self.output_dir,
            download_script=corrupt_script,
        )
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertEqual(r["status"], "failed")
            self.assertIn("validation failed", r["error_message"].lower())
            # Output directory must remain clean of corrupt files
            self.assertFalse(Path(r["output_path"]).exists())


class TestDryRunAndLimit(unittest.TestCase):
    """Test suite for dry run mode and candidate limit controls."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.test_dir.name)
        self.output_dir = self.base_dir / "images"
        self.manifest_out = self.base_dir / "manifest.csv"

        # Create a small dummy candidate catalogue CSV
        self.csv_path = self.base_dir / "candidates.csv"
        df = pd.DataFrame([
            {"object_id": 1001, "ra": 0.50, "dec": -1.20, "tract": 9226, "is_candidate_negative": True},
            {"object_id": 1002, "ra": 0.60, "dec": -1.30, "tract": 9226, "is_candidate_negative": True},
            {"object_id": 1003, "ra": 0.70, "dec": -1.40, "tract": 9226, "is_candidate_negative": True},
        ])
        df.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_dry_run_creates_manifest_without_files(self):
        df_manifest = download_negative_cutouts(
            input_csv=self.csv_path,
            output_dir=self.output_dir,
            manifest_out=self.manifest_out,
            limit=2,
            dry_run=True,
        )
        # 2 objects * 5 filters = 10 rows
        self.assertEqual(len(df_manifest), 10)
        self.assertTrue((df_manifest["status"] == "dry_run").all())
        self.assertEqual(set(df_manifest["filter"].unique()), set(HSC_OPTICAL_FILTERS))
        self.assertTrue(self.manifest_out.exists())

        # Verify no FITS files were created
        fits_files = list(self.output_dir.glob("*.fits"))
        self.assertEqual(len(fits_files), 0)

    def test_limit_one_processes_exactly_one_candidate(self):
        df_manifest = download_negative_cutouts(
            input_csv=self.csv_path,
            output_dir=self.output_dir,
            manifest_out=self.manifest_out,
            limit=1,
            dry_run=True,
        )
        # Exactly 1 object * 5 filters = 5 rows
        self.assertEqual(len(df_manifest), 5)
        self.assertEqual(df_manifest["object_id"].nunique(), 1)
        self.assertEqual(df_manifest["object_id"].iloc[0], 1001)


class TestMockDownloaderEndToEnd(unittest.TestCase):
    """End-to-end integration test using a mock HSC cutout downloader."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.test_dir.name)
        self.output_dir = self.base_dir / "negative_images"
        self.manifest_out = self.base_dir / "manifest.csv"
        self.bin_dir = self.base_dir / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)

        # Mock download script that creates valid 121x121 cutouts
        self.mock_script = self.bin_dir / "mock_downloader.py"
        script_code = (
            "import os, sys, argparse\n"
            "import numpy as np\n"
            "from astropy.io import fits\n"
            "\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--ra')\n"
            "parser.add_argument('--dec')\n"
            "parser.add_argument('--sw')\n"
            "parser.add_argument('--sh')\n"
            "parser.add_argument('--rerun')\n"
            "parser.add_argument('--type')\n"
            "parser.add_argument('--image')\n"
            "parser.add_argument('--variance')\n"
            "parser.add_argument('--mask')\n"
            "parser.add_argument('--list')\n"
            "parser.add_argument('--name')\n"
            "parser.add_argument('--user')\n"
            "parser.add_argument('--password-env')\n"
            "parser.add_argument('--semaphore')\n"
            "parser.add_argument('--max-connections')\n"
            "parser.add_argument('--tract')\n"
            "args, _ = parser.parse_known_args()\n"
            "\n"
            "filters = ['HSC-G', 'HSC-R', 'HSC-I', 'HSC-Z', 'HSC-Y']\n"
            "if args.list and os.path.exists(args.list):\n"
            "    with open(args.list) as f:\n"
            "        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]\n"
            "    if lines:\n"
            "        filters = lines\n"
            "\n"
            "for filt in filters:\n"
            "    fname = f'temp_{filt}.fits'\n"
            "    pri = fits.PrimaryHDU()\n"
            "    rng = np.random.default_rng(123)\n"
            "    data = rng.normal(15.0, 3.0, (121, 121)).astype(np.float32)\n"
            "    img = fits.ImageHDU(data=data)\n"
            "    img.header['EXTTYPE'] = 'IMAGE'\n"
            "    img.header['FILTER'] = filt\n"
            "    hdul = fits.HDUList([pri, img])\n"
            "    hdul.writeto(fname, overwrite=True)\n"
        )
        self.mock_script.write_text(script_code)

        # Candidates CSV
        self.csv_path = self.base_dir / "candidates.csv"
        df = pd.DataFrame([
            {"object_id": 9901, "ra": 0.7008, "dec": -1.4798, "tract": 9226, "is_candidate_negative": True},
        ])
        df.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_end_to_end_download_and_resume(self):
        # 1. First run: download all 5 filters for object 9901
        df_manifest = download_negative_cutouts(
            input_csv=self.csv_path,
            output_dir=self.output_dir,
            manifest_out=self.manifest_out,
            limit=1,
            resume=True,
            dry_run=False,
            download_script=self.mock_script,
        )
        self.assertEqual(len(df_manifest), 5)
        self.assertTrue((df_manifest["status"] == "downloaded").all())
        self.assertTrue((df_manifest["dimensions"] == "121x121").all())

        # Verify all 5 files exist with correct naming
        for filt in HSC_OPTICAL_FILTERS:
            expected_fn = f"negative_9901_{filt}.fits"
            p = self.output_dir / expected_fn
            self.assertTrue(p.exists(), f"File {expected_fn} does not exist")
            is_valid, dims, _ = validate_downloaded_fits(p)
            self.assertTrue(is_valid)
            self.assertEqual(dims, (121, 121))

        # 2. Second run: resume should skip all 5 existing files
        df_resume = download_negative_cutouts(
            input_csv=self.csv_path,
            output_dir=self.output_dir,
            manifest_out=self.manifest_out,
            limit=1,
            resume=True,
            dry_run=False,
            download_script=self.mock_script,
        )
        self.assertEqual(len(df_resume), 5)
        self.assertTrue((df_resume["status"] == "skipped_existing").all())


class TestAuthenticationHandling(unittest.TestCase):
    """Test suite for credential resolution and interactive getpass authentication."""

    def test_resolve_credentials_from_environment(self):
        with patch.dict(os.environ, {"HSC_USER": "env_user", "HSC_SSP_CAS_PASSWORD": "env_password"}):
            user, pw = resolve_credentials()
            self.assertEqual(user, "env_user")
            self.assertEqual(pw, "env_password")

    def test_resolve_credentials_cli_override(self):
        with patch.dict(os.environ, {"HSC_USER": "env_user", "HSC_SSP_CAS_PASSWORD": "env_password"}):
            user, pw = resolve_credentials(username="cli_override_user")
            self.assertEqual(user, "cli_override_user")
            self.assertEqual(pw, "env_password")

    @patch("getpass.getpass", return_value="interactive_secret_pw")
    def test_resolve_credentials_prompts_for_missing_password(self, mock_getpass):
        with patch.dict(os.environ, {}, clear=True):
            user, pw = resolve_credentials(username="thop", allow_prompt=True)
            self.assertEqual(user, "thop")
            self.assertEqual(pw, "interactive_secret_pw")
            mock_getpass.assert_called_once_with(prompt="password? ")

    @patch("builtins.input", return_value="thop")
    @patch("getpass.getpass", return_value="interactive_secret_pw")
    def test_resolve_credentials_prompts_both_user_and_password(self, mock_getpass, mock_input):
        with patch.dict(os.environ, {}, clear=True):
            user, pw = resolve_credentials(username=None, allow_prompt=True)
            self.assertEqual(user, "thop")
            self.assertEqual(pw, "interactive_secret_pw")
            mock_input.assert_called_once_with("username? ")
            mock_getpass.assert_called_once_with(prompt="password? ")

    def test_resolve_credentials_no_prompt_raises_when_password_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                resolve_credentials(username="thop", allow_prompt=False)
            self.assertIn("HSC password is required", str(ctx.exception))

    def test_resolve_credentials_no_prompt_raises_when_username_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                resolve_credentials(username=None, allow_prompt=False)
            self.assertIn("HSC username is required", str(ctx.exception))

    @patch("getpass.getpass", return_value="")
    def test_resolve_credentials_empty_interactive_password_raises(self, mock_getpass):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                resolve_credentials(username="thop", allow_prompt=True)
            self.assertIn("HSC password is required", str(ctx.exception))

    @patch("getpass.getpass", side_effect=EOFError)
    def test_resolve_credentials_eof_raises(self, mock_getpass):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                resolve_credentials(username="thop", allow_prompt=True)
            self.assertIn("HSC password is required", str(ctx.exception))

    def test_password_never_passed_in_subprocess_cli_args(self):
        # Create a mock script that logs received argv to a file
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            argv_log = tmp_path / "argv_log.txt"
            mock_downloader = tmp_path / "spy_downloader.py"
            mock_downloader.write_text(
                "import os, sys\n"
                f"with open(r'{argv_log}', 'w') as f:\n"
                "    f.write('\\n'.join(sys.argv))\n"
                "pw = os.environ.get('HSC_SSP_CAS_PASSWORD', '')\n"
                "assert pw == 'super_secret_test_password'\n"
                "sys.exit(0)\n"
            )

            out_dir = tmp_path / "negative_images"
            out_dir.mkdir(parents=True, exist_ok=True)

            download_cutouts_for_object(
                object_id="sec_test",
                ra=0.700,
                dec=-1.450,
                tract=9226,
                output_dir=out_dir,
                username="thop",
                password="super_secret_test_password",
                download_script=mock_downloader,
            )

            self.assertTrue(argv_log.exists())
            logged_args = argv_log.read_text()
            self.assertNotIn("super_secret_test_password", logged_args)
            self.assertIn("--user=thop", logged_args)
            self.assertIn("--password-env=HSC_SSP_CAS_PASSWORD", logged_args)


if __name__ == "__main__":
    unittest.main()
