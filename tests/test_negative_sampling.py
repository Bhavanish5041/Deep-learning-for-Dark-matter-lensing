import unittest
import numpy as np
import pandas as pd
from src.data.sample_negatives import (
    assign_sky_field,
    filter_candidate_negatives,
    assign_spatial_splits,
    get_pilot_negative_sql_query,
)


class TestNegativeSampling(unittest.TestCase):
    """Test suite for negative sampling, spatial buffer zones, and spatial block splits."""

    def test_assign_sky_field(self):
        # Spring Equatorial (GAMA/WIDE12H)
        self.assertEqual(assign_sky_field(150.0, 1.0), "SPRING_EQUATORIAL_GAMA")
        # Fall Equatorial (SXDS/Strip 82)
        self.assertEqual(assign_sky_field(1.5, 0.5), "FALL_EQUATORIAL_SXDS_S82")
        self.assertEqual(assign_sky_field(355.0, 0.0), "FALL_EQUATORIAL_SXDS_S82")
        # Fall Equatorial (XMM-LSS)
        self.assertEqual(assign_sky_field(30.5, -6.5), "FALL_EQUATORIAL_XMMLSS")
        # Fall Equatorial (VVDS)
        self.assertEqual(assign_sky_field(340.0, 1.0), "FALL_EQUATORIAL_VVDS")
        # Northern (HECTOMAP)
        self.assertEqual(assign_sky_field(215.0, 43.0), "NORTHERN_HECTOMAP")

    def test_filter_candidate_negatives_exclusions(self):
        sugohi_sample = pd.DataFrame([
            {"name": "LENS_1", "ra": 10.000000, "dec": 0.000000, "grade": "A"}
        ])

        proposed_negs = pd.DataFrame([
            {"object_id": 1, "ra": 10.000000, "dec": (0.5 / 3600.0)},   # 0.5 arcsec: Lens match
            {"object_id": 2, "ra": 10.000000, "dec": (15.0 / 3600.0)},  # 15 arcsec: Cutout buffer overlap
            {"object_id": 3, "ra": 10.000000, "dec": (120.0 / 3600.0)}, # 120 arcsec: Clean candidate negative
        ])

        df_clean, df_lenses, df_buffer, stats = filter_candidate_negatives(
            proposed_neg_df=proposed_negs,
            sugohi_df=sugohi_sample,
            lens_exclusion_arcsec=2.0,
            cutout_overlap_buffer_arcsec=30.0,
        )

        self.assertEqual(len(df_lenses), 1)
        self.assertEqual(df_lenses.iloc[0]["object_id"], 1)

        self.assertEqual(len(df_buffer), 1)
        self.assertEqual(df_buffer.iloc[0]["object_id"], 2)

        self.assertEqual(len(df_clean), 1)
        self.assertEqual(df_clean.iloc[0]["object_id"], 3)
        self.assertTrue(df_clean.iloc[0]["is_candidate_negative"])
        self.assertEqual(df_clean.iloc[0]["label"], 0)

    def test_spatial_field_splits_no_overlap(self):
        sample_df = pd.DataFrame([
            {"object_id": 1, "ra": 150.0, "dec": 0.0}, # Spring
            {"object_id": 2, "ra": 31.0, "dec": -6.0},  # XMM-LSS
            {"object_id": 3, "ra": 1.0, "dec": 0.5},   # SXDS
            {"object_id": 4, "ra": 215.0, "dec": 43.0}, # HECTOMAP
        ])

        split_df = assign_spatial_splits(sample_df, split_strategy="field")
        train_objs = split_df[split_df["split"] == "train"]["object_id"].tolist()
        val_objs = split_df[split_df["split"] == "val"]["object_id"].tolist()
        test_objs = split_df[split_df["split"] == "test"]["object_id"].tolist()

        # Check disjoint sets
        self.assertEqual(len(set(train_objs).intersection(set(val_objs))), 0)
        self.assertEqual(len(set(train_objs).intersection(set(test_objs))), 0)
        self.assertEqual(len(set(val_objs).intersection(set(test_objs))), 0)

        # Spring should be in train
        self.assertIn(1, train_objs)
        # XMM-LSS should be in val
        self.assertIn(2, val_objs)
        # SXDS and HECTOMAP should be in test
        self.assertIn(3, test_objs)
        self.assertIn(4, test_objs)

    def test_pilot_tract_splits(self):
        pilot_df = pd.DataFrame([
            {"object_id": 1, "tract": 9469},
            {"object_id": 2, "tract": 9470},
            {"object_id": 3, "tract": 9226},
            {"object_id": 4, "tract": 9227},
            {"object_id": 5, "tract": 9713},
        ])

        split_df = assign_spatial_splits(pilot_df, split_strategy="tract")
        train_tracts = split_df[split_df["split"] == "train"]["tract"].unique()
        val_tracts = split_df[split_df["split"] == "val"]["tract"].unique()
        test_tracts = split_df[split_df["split"] == "test"]["tract"].unique()

        self.assertTrue(set(train_tracts).issubset({9469, 9470}))
        self.assertTrue(set(val_tracts).issubset({9226, 9227}))
        self.assertTrue(set(test_tracts).issubset({9713}))

    def test_sql_query_generation(self):
        sql = get_pilot_negative_sql_query(limit=250, mag_min=17.5, mag_max=21.0)
        self.assertIn("pdr3_wide.forced", sql)
        self.assertIn("9226, 9227, 9469, 9470, 9713", sql)
        self.assertIn("BETWEEN 17.5 AND 21.0", sql)
        self.assertIn("LIMIT 250", sql)

    def test_stratified_sample_per_tract(self):
        from src.data.sample_negatives import stratified_sample_per_tract
        # Create 10 items per tract across 3 tracts
        rows = []
        for t in [9226, 9469, 9713]:
            for i in range(20):
                rows.append({"object_id": t * 100 + i, "tract": t})
        df_mock = pd.DataFrame(rows)

        sampled = stratified_sample_per_tract(df_mock, n_per_tract=5, random_seed=42)
        self.assertEqual(len(sampled), 15)
        counts = sampled["tract"].value_counts().to_dict()
        self.assertEqual(counts, {9226: 5, 9469: 5, 9713: 5})

        # Test reproducibility with same seed
        sampled2 = stratified_sample_per_tract(df_mock, n_per_tract=5, random_seed=42)
        pd.testing.assert_frame_equal(sampled, sampled2)

    def test_compute_metric_confidence_interval(self):
        from src.data.sample_negatives import compute_metric_confidence_interval
        se, margin, (ci_lo, ci_hi) = compute_metric_confidence_interval(p=0.85, n=100)
        self.assertAlmostEqual(se, 0.0357, places=3)
        self.assertAlmostEqual(margin, 0.0700, places=3)
        self.assertAlmostEqual(ci_lo, 0.78, places=2)
        self.assertAlmostEqual(ci_hi, 0.92, places=2)


if __name__ == "__main__":
    unittest.main()
