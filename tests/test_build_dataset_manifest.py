"""Unit tests for unified dataset manifest and candidate-level split pipeline."""

import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from astropy.io import fits

from src.data.build_dataset_manifest import (
    CANONICAL_FILTERS,
    DEFAULT_RANDOM_STATE,
    NEGATIVE_CAVEAT_TEXT,
    build_dataset_manifest,
    compute_split_summary,
    format_split_summary_table,
    generate_candidate_splits,
    get_fits_dimensions,
    load_negative_records,
    load_positive_records,
    normalize_filter_name,
    verify_manifest_integrity,
)


class TestFilterMapping(unittest.TestCase):
    """Test suite for HSC filter name normalization and validation."""

    def test_canonical_filters_identity(self):
        for f in CANONICAL_FILTERS:
            self.assertEqual(normalize_filter_name(f), f)

    def test_single_letter_bands(self):
        expected = {
            "G": "HSC-G",
            "R": "HSC-R",
            "I": "HSC-I",
            "Z": "HSC-Z",
            "Y": "HSC-Y",
        }
        for raw, canon in expected.items():
            self.assertEqual(normalize_filter_name(raw), canon)
            self.assertEqual(normalize_filter_name(raw.lower()), canon)

    def test_extended_hsc_filter_variations(self):
        # HSC instrument header cards and band names
        self.assertEqual(normalize_filter_name("r2"), "HSC-R")
        self.assertEqual(normalize_filter_name("i2"), "HSC-I")
        self.assertEqual(normalize_filter_name("R2"), "HSC-R")
        self.assertEqual(normalize_filter_name("I2"), "HSC-I")
        self.assertEqual(normalize_filter_name("HSC-R2"), "HSC-R")
        self.assertEqual(normalize_filter_name("HSC-I2"), "HSC-I")
        self.assertEqual(normalize_filter_name("HSC_G"), "HSC-G")
        self.assertEqual(normalize_filter_name("HSC-Z.fits"), "HSC-Z")

    def test_invalid_filter_raises_value_error(self):
        invalid_names = ["HSC-U", "V_BAND", "F814W", "UNKNOWN", ""]
        for inv in invalid_names:
            with self.assertRaises(ValueError, msg=f"Should raise for '{inv}'"):
                normalize_filter_name(inv)


class TestManifestIntegrityAndValidation(unittest.TestCase):
    """Test suite for duplicate detection, missing files, and integrity verification."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_dummy_fits(self, path: Path, shape=(120, 120)):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = np.ones(shape, dtype=np.float32)
        hdu = fits.PrimaryHDU(data=data)
        hdu.header["FILTER"] = "HSC-I"
        hdu.writeto(path, overwrite=True)

    def test_missing_mandatory_columns(self):
        bad_df = pd.DataFrame({
            "candidate_id": ["cand_01"],
            "label": [1],
            # missing filter, image_path, ra, dec, tract, dimensions
        })
        with self.assertRaises(KeyError):
            verify_manifest_integrity(bad_df, raise_on_error=True)

        res = verify_manifest_integrity(bad_df, raise_on_error=False)
        self.assertFalse(res["is_valid"])
        self.assertIn("Missing mandatory manifest column", res["failure_reason"])

    def test_duplicate_detection(self):
        # Two rows with identical (candidate_id, filter)
        p1 = self.root / "img1.fits"
        p2 = self.root / "img2.fits"
        self._create_dummy_fits(p1)
        self._create_dummy_fits(p2)

        dup_df = pd.DataFrame([
            {
                "candidate_id": "cand_01",
                "label": 1,
                "filter": "HSC-G",
                "image_path": str(p1),
                "ra": 10.0,
                "dec": 1.0,
                "tract": 9226,
                "dimensions": "120x120",
            },
            {
                "candidate_id": "cand_01",
                "label": 1,
                "filter": "HSC-G",  # Duplicate filter for same candidate!
                "image_path": str(p2),
                "ra": 10.0,
                "dec": 1.0,
                "tract": 9226,
                "dimensions": "120x120",
            },
        ])

        with self.assertRaises(ValueError) as ctx:
            verify_manifest_integrity(dup_df, raise_on_error=True)
        self.assertIn("Duplicate candidate-filter pairs", str(ctx.exception))

        res = verify_manifest_integrity(dup_df, raise_on_error=False)
        self.assertFalse(res["is_valid"])
        self.assertEqual(len(res["duplicate_records"]), 2)

    def test_missing_files_detection(self):
        non_existent = self.root / "does_not_exist.fits"
        df = pd.DataFrame([
            {
                "candidate_id": "cand_01",
                "label": 1,
                "filter": "HSC-G",
                "image_path": str(non_existent),
                "ra": 10.0,
                "dec": 1.0,
                "tract": 9226,
                "dimensions": "120x120",
            }
        ])

        with self.assertRaises(FileNotFoundError) as ctx:
            verify_manifest_integrity(df, check_files_exist=True, raise_on_error=True)
        self.assertIn("Missing 1 image files on disk", str(ctx.exception))

        res = verify_manifest_integrity(df, check_files_exist=True, raise_on_error=False)
        self.assertFalse(res["is_valid"])
        self.assertEqual(len(res["missing_files"]), 1)

    def test_invalid_filter_detection(self):
        p = self.root / "img.fits"
        self._create_dummy_fits(p)
        df = pd.DataFrame([
            {
                "candidate_id": "cand_01",
                "label": 1,
                "filter": "INVALID_FILTER",
                "image_path": str(p),
                "ra": 10.0,
                "dec": 1.0,
                "tract": 9226,
                "dimensions": "120x120",
            }
        ])
        with self.assertRaises(ValueError) as ctx:
            verify_manifest_integrity(df, check_files_exist=False, raise_on_error=True)
        self.assertIn("Invalid/unmapped filters found", str(ctx.exception))


class TestCandidateLevelSplits(unittest.TestCase):
    """Test suite for candidate-level split isolation, zero leakage, and stratification."""

    def _generate_synthetic_manifest(
        self,
        n_pos_cands: int = 10,
        n_neg_cands: int = 100,
        bands: List[str] = CANONICAL_FILTERS,
    ) -> pd.DataFrame:
        rows = []
        for i in range(n_pos_cands):
            cid = f"pos_cand_{i:03d}"
            for b in bands:
                rows.append({
                    "candidate_id": cid,
                    "label": 1,
                    "filter": b,
                    "image_path": f"data/images/positive/{cid}_{b}.fits",
                    "ra": 10.0 + i * 0.01,
                    "dec": 0.0 + i * 0.01,
                    "tract": 9226,
                    "dimensions": "120x120",
                })
        for j in range(n_neg_cands):
            cid = f"neg_cand_{j:04d}"
            for b in bands:
                rows.append({
                    "candidate_id": cid,
                    "label": 0,
                    "filter": b,
                    "image_path": f"data/images/negative/{cid}_{b}.fits",
                    "ra": 20.0 + j * 0.01,
                    "dec": -1.0 + j * 0.01,
                    "tract": 9469,
                    "dimensions": "121x121",
                })
        return pd.DataFrame(rows)

    def test_zero_candidate_leakage(self):
        df = self._generate_synthetic_manifest(n_pos_cands=10, n_neg_cands=100)
        split_df = generate_candidate_splits(
            df,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_state=DEFAULT_RANDOM_STATE,
        )

        self.assertIn("split", split_df.columns)
        self.assertFalse(split_df["split"].isna().any())

        # Crucial candidate-level isolation test:
        # Every candidate must have all its rows in the exact same split!
        cand_splits = split_df.groupby("candidate_id")["split"].nunique()
        self.assertTrue((cand_splits == 1).all(), "Every candidate must map to exactly one split.")

        # Overlap checks across splits
        train_c = set(split_df[split_df["split"] == "train"]["candidate_id"].unique())
        val_c = set(split_df[split_df["split"] == "val"]["candidate_id"].unique())
        test_c = set(split_df[split_df["split"] == "test"]["candidate_id"].unique())

        self.assertEqual(len(train_c & val_c), 0, "Zero leakage between train and val")
        self.assertEqual(len(train_c & test_c), 0, "Zero leakage between train and test")
        self.assertEqual(len(val_c & test_c), 0, "Zero leakage between val and test")

    def test_stratification_and_ratios(self):
        df = self._generate_synthetic_manifest(n_pos_cands=10, n_neg_cands=100)
        split_df = generate_candidate_splits(
            df,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_state=DEFAULT_RANDOM_STATE,
            stratify=True,
        )
        summary = compute_split_summary(split_df)

        c_m = summary["by_candidate"]
        # Positives (10 total): 7 train, 2 val, 1 test (or 1 val, 2 test)
        self.assertEqual(c_m["train"]["positive"], 7)
        self.assertGreater(c_m["val"]["positive"], 0)
        self.assertGreater(c_m["test"]["positive"], 0)
        self.assertEqual(
            c_m["train"]["positive"] + c_m["val"]["positive"] + c_m["test"]["positive"],
            10,
        )

        # Negatives (100 total): 70 train, 15 val, 15 test
        self.assertEqual(c_m["train"]["negative"], 70)
        self.assertEqual(c_m["val"]["negative"], 15)
        self.assertEqual(c_m["test"]["negative"], 15)

        # Image counts must be strictly 5x candidate counts
        i_m = summary["by_image"]
        for sp in ["train", "val", "test", "total"]:
            self.assertEqual(i_m[sp]["positive"], c_m[sp]["positive"] * 5)
            self.assertEqual(i_m[sp]["negative"], c_m[sp]["negative"] * 5)

        self.assertEqual(summary["leakage_count"], 0)

    def test_reproducibility_with_seed(self):
        df = self._generate_synthetic_manifest(n_pos_cands=10, n_neg_cands=50)
        split1 = generate_candidate_splits(df, random_state=42)
        split2 = generate_candidate_splits(df, random_state=42)
        split3 = generate_candidate_splits(df, random_state=999)

        pd.testing.assert_series_equal(split1["split"], split2["split"])
        # Different seed should yield a different assignment
        self.assertFalse(split1["split"].equals(split3["split"]))

    def test_invalid_ratios_raise_value_error(self):
        df = self._generate_synthetic_manifest(n_pos_cands=5, n_neg_cands=10)
        with self.assertRaises(ValueError):
            generate_candidate_splits(df, train_ratio=0.8, val_ratio=0.2, test_ratio=0.1)

    def test_conflicting_candidate_labels_raise_value_error(self):
        # A candidate cannot have label=1 in one row and label=0 in another
        conflict_df = pd.DataFrame([
            {"candidate_id": "c1", "label": 1, "filter": "HSC-G"},
            {"candidate_id": "c1", "label": 0, "filter": "HSC-R"},
        ])
        with self.assertRaises(ValueError) as ctx:
            generate_candidate_splits(conflict_df)
        self.assertIn("conflicting labels", str(ctx.exception))


class TestManifestDataLoadingAndCaveats(unittest.TestCase):
    """Test suite for positive/negative loading, caveat documentation, and project integration."""

    def test_negative_caveat_documentation(self):
        neg_df = load_negative_records(
            negative_download_manifest_path="data/manifests/negative_download_manifest.csv",
            negative_catalog_path="data/manifests/pilot_negatives_crossmatched.csv",
        )
        self.assertEqual(len(neg_df), 1250)
        self.assertEqual(neg_df["candidate_id"].nunique(), 250)
        self.assertTrue((neg_df["label"] == 0).all())
        self.assertTrue((neg_df["is_candidate_negative"] == True).all())

        # Ensure caveat text is present for all negatives
        self.assertTrue((neg_df["negative_caveat"] == NEGATIVE_CAVEAT_TEXT).all())
        # Ensure label_source documents crossmatched nature
        for s in neg_df["label_source"]:
            self.assertIn("SuGOHI excluded", s)

    def test_positive_candidate_expansion(self):
        pos_df = load_positive_records(
            positive_manifest_path="data/manifests/positive_manifest.csv",
            fits_validation_path="data/manifests/fits_validation.csv",
        )
        self.assertEqual(len(pos_df), 50)
        self.assertEqual(pos_df["candidate_id"].nunique(), 10)
        self.assertTrue((pos_df["label"] == 1).all())
        self.assertTrue((pos_df["is_candidate_negative"] == False).all())
        self.assertTrue((pos_df["negative_caveat"] == "").all())

        # Each positive candidate has all 5 canonical filters
        for cid, group in pos_df.groupby("candidate_id"):
            self.assertEqual(sorted(group["filter"].tolist()), sorted(CANONICAL_FILTERS))

    def test_end_to_end_build_dataset_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_manifest = Path(tmpdir) / "dataset_manifest.csv"
            splits_dir = Path(tmpdir) / "splits"

            df, summary = build_dataset_manifest(
                positive_manifest_path="data/manifests/positive_manifest.csv",
                negative_download_manifest_path="data/manifests/negative_download_manifest.csv",
                negative_catalog_path="data/manifests/pilot_negatives_crossmatched.csv",
                fits_validation_path="data/manifests/fits_validation.csv",
                output_manifest_path=out_manifest,
                splits_dir=splits_dir,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                random_state=42,
                verify=True,
            )

            self.assertTrue(out_manifest.exists())
            self.assertEqual(len(df), 1300)
            self.assertEqual(df["candidate_id"].nunique(), 260)
            self.assertEqual(summary["leakage_count"], 0)

            # Check split output files
            for sp in ["train", "val", "test"]:
                p = splits_dir / f"{sp}_manifest.csv"
                self.assertTrue(p.exists())
                sp_df = pd.read_csv(p)
                self.assertGreater(len(sp_df), 0)
                self.assertTrue((sp_df["split"] == sp).all())

            cand_sp_path = splits_dir / "candidate_splits.csv"
            self.assertTrue(cand_sp_path.exists())
            cand_df = pd.read_csv(cand_sp_path)
            self.assertEqual(len(cand_df), 260)

            # Format summary table check
            table_str = format_split_summary_table(summary)
            self.assertIn("Candidate Leakage Across Splits: 0 candidates", table_str)


if __name__ == "__main__":
    unittest.main()
