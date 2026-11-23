import unittest
import numpy as np
import pandas as pd
from src.data.build_manifest import (
    compute_angular_separation_arcsec,
    match_coordinate_to_catalogue,
)


class TestCatalogueMatching(unittest.TestCase):
    """Test suite for astronomical spherical cross-matching and ambiguity rejection."""

    def setUp(self):
        self.sample_catalog = pd.DataFrame([
            {"name": "LENS_A", "ra": 10.000000, "dec": 20.000000, "grade": "A"},
            {"name": "LENS_B", "ra": 10.500000, "dec": -15.000000, "grade": "B"},
            {"name": "LENS_C1", "ra": 30.000000, "dec": 0.000000, "grade": "A"},
            {"name": "LENS_C2", "ra": 30.000050, "dec": 0.000000, "grade": "B"},  # ~0.18 arcsec from C1
        ])

    def test_haversine_angular_separation(self):
        # 1 arcsec in RA at equator is 1/3600 deg ~ 0.00027778 deg
        ra1, dec1 = 0.0, 0.0
        ra2, dec2 = np.array([1.0 / 3600.0]), np.array([0.0])
        sep = compute_angular_separation_arcsec(ra1, dec1, ra2, dec2)
        self.assertAlmostEqual(sep[0], 1.0, places=4)

        # Same point separation is 0.0
        sep_zero = compute_angular_separation_arcsec(15.2, -3.4, np.array([15.2]), np.array([-3.4]))
        self.assertAlmostEqual(sep_zero[0], 0.0, places=6)

    def test_exact_match(self):
        row, sep, status = match_coordinate_to_catalogue(
            10.000000, 20.000000, self.sample_catalog, max_sep_arcsec=2.0
        )
        self.assertEqual(status, "MATCH")
        self.assertIsNotNone(row)
        self.assertEqual(row["name"], "LENS_A")
        self.assertAlmostEqual(sep, 0.0, places=4)

    def test_near_match_within_threshold(self):
        # 0.5 arcsec offset in Dec
        file_ra = 10.500000
        file_dec = -15.000000 + (0.5 / 3600.0)
        row, sep, status = match_coordinate_to_catalogue(
            file_ra, file_dec, self.sample_catalog, max_sep_arcsec=2.0
        )
        self.assertEqual(status, "MATCH")
        self.assertEqual(row["name"], "LENS_B")
        self.assertAlmostEqual(sep, 0.5, places=3)

    def test_unmatched_exceeds_threshold(self):
        # 10 arcsec offset in Declination from LENS_A
        file_ra = 10.000000
        file_dec = 20.000000 + (10.0 / 3600.0)
        row, sep, status = match_coordinate_to_catalogue(
            file_ra, file_dec, self.sample_catalog, max_sep_arcsec=2.0
        )
        self.assertIsNone(row)
        self.assertTrue(status.startswith("UNMATCHED_EXCEEDS_THRESHOLD"))
        self.assertAlmostEqual(sep, 10.0, places=3)

    def test_ambiguous_match_detection(self):
        # Near both C1 and C2 (competing candidates within threshold)
        file_ra = 30.000025
        file_dec = 0.000000
        row, sep, status = match_coordinate_to_catalogue(
            file_ra, file_dec, self.sample_catalog, max_sep_arcsec=2.0, ambiguity_margin_arcsec=0.5
        )
        self.assertIsNone(row)
        self.assertTrue(status.startswith("AMBIGUOUS_MATCH"))


if __name__ == "__main__":
    unittest.main()
