import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.data.build_manifest import build_positive_manifest


class TestMissingFilters(unittest.TestCase):
    """Test suite for detecting and flagging missing filter bands."""

    def test_complete_gri_in_pilot_manifest(self):
        # In the project positive cutouts, all 10 candidates have G, R, and I
        df = pd.read_csv("data/manifests/positive_manifest.csv")
        self.assertEqual(len(df), 10)
        self.assertTrue(df["is_complete_gri"].all(), "Expected all objects to have complete G, R, and I bands")
        self.assertTrue(df["is_complete_5band"].all(), "Expected all pilot objects to have all 5 bands (G,R,I,Z,Y)")

    def test_missing_band_detection(self):
        # Create a temporary directory with an object missing 'R' band
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            cat_csv = tmp_p / "cat.csv"
            pd.DataFrame([{
                "name": "TEST_OBJ", "ra": 1.0, "dec": 1.0, "grade": "B",
                "label": 1, "label_source": "test"
            }]).to_csv(cat_csv, index=False)

            # Create G and I cutouts, but deliberately omit R
            (tmp_p / "lens_100_1.0_1.0_HSC-G.fits").touch()
            (tmp_p / "lens_100_1.0_1.0_HSC-I.fits").touch()

            out_csv = tmp_p / "manifest.csv"
            manifest = build_positive_manifest(
                images_dir=tmp_p,
                catalog_path=cat_csv,
                output_manifest_path=out_csv,
            )

            self.assertEqual(len(manifest), 1)
            row = manifest.iloc[0]
            self.assertFalse(row["is_complete_gri"])
            self.assertFalse(row["is_complete_5band"])
            self.assertEqual(row["path_R"], "")
            self.assertNotEqual(row["path_G"], "")
            self.assertNotEqual(row["path_I"], "")
            self.assertEqual(row["available_bands"], "G,I")


if __name__ == "__main__":
    unittest.main()
