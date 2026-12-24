"""Tests for Legacy Survey and Euclid ECLIPSE manifest and spatial split integrity."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.build_survey_manifests import assign_group_splits, assign_spatial_block


def test_assign_spatial_block_deterministic():
    b1 = assign_spatial_block(10.1, -2.2, block_deg=0.5)
    b2 = assign_spatial_block(10.2, -2.1, block_deg=0.5)
    b3 = assign_spatial_block(11.0, -2.1, block_deg=0.5)
    assert b1 == b2
    assert b1 != b3


def test_assign_group_splits_no_group_leakage():
    rows = []
    for g in range(20):
        label = 1 if g < 10 else 0
        for i in range(3):
            rows.append({"candidate_id": f"c_{g}_{i}", "group": f"g_{g}", "label": label})
    df = pd.DataFrame(rows)
    out = assign_group_splits(df, group_col="group", seed=42)

    train_g = set(out[out["split"] == "train"]["group"])
    val_g = set(out[out["split"] == "val"]["group"])
    test_g = set(out[out["split"] == "test"]["group"])
    assert len(train_g & val_g) == 0
    assert len(train_g & test_g) == 0
    assert len(val_g & test_g) == 0
    assert set(out["split"].unique()) == {"train", "val", "test"}


def test_generated_legacy_and_eclipse_manifests_zero_leakage():
    legacy_path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv")
    eclipse_path = Path("data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv")
    if not legacy_path.exists() or not eclipse_path.exists():
        pytest.skip("Generated survey manifests not present")

    leg = pd.read_csv(legacy_path)
    assert len(leg) == 2412
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        g1 = set(leg[leg["split"] == s1]["spatial_block"])
        g2 = set(leg[leg["split"] == s2]["spatial_block"])
        assert len(g1 & g2) == 0

    ecl = pd.read_csv(eclipse_path)
    assert len(ecl) == 17652
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        g1 = set(ecl[ecl["split"] == s1]["tile_group"])
        g2 = set(ecl[ecl["split"] == s2]["tile_group"])
        assert len(g1 & g2) == 0
