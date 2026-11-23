import unittest
import pandas as pd
from src.data.crossmatch_negatives import validate_negative_raw_data


class TestDuplicateHandling(unittest.TestCase):
    """Test suite for duplicate coordinate and duplicate ID validation."""

    def test_raw_negative_catalog_duplicates(self):
        df_neg = pd.read_csv("data/raw/1067711.csv.gz")
        stats = validate_negative_raw_data(df_neg)
        self.assertEqual(stats["total_rows"], 1000)
        self.assertEqual(stats["unique_ids"], 1000)
        self.assertEqual(stats["duplicate_ids"], 0, "No duplicate IDs expected in raw catalog")
        self.assertEqual(stats["duplicate_coords"], 0, "No duplicate coordinates expected in raw catalog")
        self.assertEqual(stats["null_values_total"], 0, "No missing values expected in raw catalog")

    def test_synthetic_duplicate_detection(self):
        # Create DataFrame with intentional duplicate coordinates and duplicate IDs
        df_synthetic = pd.DataFrame([
            {"# object_id": 101, "ra": 20.0, "dec": 10.0},
            {"# object_id": 102, "ra": 20.0, "dec": 10.0},  # Duplicate coords
            {"# object_id": 101, "ra": 25.0, "dec": 15.0},  # Duplicate ID
        ])
        stats = validate_negative_raw_data(df_synthetic)
        self.assertEqual(stats["total_rows"], 3)
        self.assertEqual(stats["unique_ids"], 2)
        self.assertEqual(stats["duplicate_ids"], 1)
        self.assertEqual(stats["duplicate_coords"], 2)


if __name__ == "__main__":
    unittest.main()
