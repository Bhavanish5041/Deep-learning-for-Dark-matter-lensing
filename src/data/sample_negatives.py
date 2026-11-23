"""Negative sampling, spatial grouping, and cross-matching strategy module.

Solves field-selection bias, observing condition mismatch, and spatial data leakage
by co-locating candidate negative galaxies with positive lens candidates, matching
the deflector magnitude distribution, enforcing spatial exclusion buffer zones around
positive cutouts, and implementing spatial block cross-validation splits.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def assign_sky_field(ra: float, dec: float) -> str:
    """Classify celestial coordinates into distinct, audited HSC-SSP survey fields.

    Accounts for the full 1,206 SuGOHI candidates across:
    - Spring Equatorial (WIDE12H / GAMA)
    - Fall Equatorial (WIDE01H / Stripe 82 / VVDS / SXDS / XMM-LSS)
    - Northern Fields (HECTOMAP / AEGIS / High-Dec)

    Args:
        ra: Right ascension in degrees [0, 360].
        dec: Declination in degrees [-90, 90].

    Returns:
        Field identifier string.
    """
    ra_mod = ra % 360.0

    # Spring Equatorial: WIDE12H, GAMA09H, GAMA15H (649 candidates)
    if (125.0 <= ra_mod <= 227.0) and (-5.0 <= dec <= 7.0):
        return "SPRING_EQUATORIAL_GAMA"

    # Northern Fields: HECTOMAP (104 candidates)
    elif (200.0 <= ra_mod <= 255.0) and (40.0 <= dec <= 46.0):
        return "NORTHERN_HECTOMAP"

    # Deep AEGIS field (3 candidates)
    elif (210.0 <= ra_mod <= 220.0) and (50.0 <= dec <= 55.0):
        return "DEEP_AEGIS"

    # High-Declination Northern Outliers (2 candidates)
    elif (240.0 <= ra_mod <= 255.0) and (50.0 <= dec <= 56.0):
        return "NORTHERN_HIGH_DEC"

    # Fall Equatorial Fields: WIDE01H (448 candidates)
    elif ((330.0 <= ra_mod <= 360.0) or (0.0 <= ra_mod <= 40.5)) and (-8.0 <= dec <= 7.0):
        if 330.0 <= ra_mod <= 350.0:
            return "FALL_EQUATORIAL_VVDS"
        elif (350.0 <= ra_mod <= 360.0) or (0.0 <= ra_mod <= 28.0):
            return "FALL_EQUATORIAL_SXDS_S82"
        else:
            return "FALL_EQUATORIAL_XMMLSS"

    else:
        return "OTHER_WIDE"


def compute_angular_separation_matrix(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    """Compute pairwise spherical distance matrix in arcseconds via Haversine formula."""
    ra1_rad = np.radians(ra1[:, None])
    dec1_rad = np.radians(dec1[:, None])
    ra2_rad = np.radians(ra2[None, :])
    dec2_rad = np.radians(dec2[None, :])

    d_ra = ra2_rad - ra1_rad
    d_dec = dec2_rad - dec1_rad

    a = (
        np.sin(d_dec / 2.0) ** 2
        + np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin(d_ra / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return np.degrees(c) * 3600.0


def filter_candidate_negatives(
    proposed_neg_df: pd.DataFrame,
    sugohi_df: pd.DataFrame,
    lens_exclusion_arcsec: float = 2.0,
    cutout_overlap_buffer_arcsec: float = 30.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Filter proposed negatives by cross-matching against SuGOHI candidates.

    Excludes:
    1. Direct lens candidate matches (sep <= lens_exclusion_arcsec)
    2. Cutout overlap buffer contaminants (sep <= cutout_overlap_buffer_arcsec)

    Labels survivors strictly as candidate negatives (unlabeled field galaxies).

    Args:
        proposed_neg_df: DataFrame of proposed negative galaxies with 'ra' and 'dec'.
        sugohi_df: Full SuGOHI candidate catalogue with 'ra' and 'dec'.
        lens_exclusion_arcsec: Radius in arcsec to declare a candidate lens match.
        cutout_overlap_buffer_arcsec: Radius in arcsec to prevent cutout stamp overlap.

    Returns:
        Tuple of (clean_negatives_df, excluded_lenses_df, excluded_buffer_df, stats_dict).
    """
    neg_df = proposed_neg_df.copy()
    sug_df = sugohi_df.copy()

    # Standardize column names
    neg_df = neg_df.rename(columns={c: c.strip().lstrip("# ") for c in neg_df.columns})
    sug_df = sug_df.rename(columns={c: c.strip().lstrip("# ") for c in sug_df.columns})

    ra_neg = neg_df["ra"].values
    dec_neg = neg_df["dec"].values
    ra_sug = sug_df["ra"].values
    dec_sug = sug_df["dec"].values

    dist_matrix = compute_angular_separation_matrix(ra_neg, dec_neg, ra_sug, dec_sug)
    min_dist_arcsec = dist_matrix.min(axis=1)
    closest_sug_idx = dist_matrix.argmin(axis=1)

    neg_df["min_sep_sugohi_arcsec"] = min_dist_arcsec
    neg_df["closest_sugohi_name"] = sug_df["name"].iloc[closest_sug_idx].values
    neg_df["closest_sugohi_grade"] = sug_df["grade"].iloc[closest_sug_idx].values

    # Assign field classification
    neg_df["sky_field"] = [assign_sky_field(r, d) for r, d in zip(ra_neg, dec_neg)]

    # Partition by exclusion radii
    is_lens = min_dist_arcsec <= lens_exclusion_arcsec
    is_buffer_overlap = (min_dist_arcsec > lens_exclusion_arcsec) & (min_dist_arcsec <= cutout_overlap_buffer_arcsec)
    is_clean = min_dist_arcsec > cutout_overlap_buffer_arcsec

    df_lenses = neg_df[is_lens].copy()
    df_buffer = neg_df[is_buffer_overlap].copy()
    df_clean = neg_df[is_clean].copy()

    # Provenance tagging for clean candidate negatives
    df_clean["label"] = 0
    df_clean["is_candidate_negative"] = True
    df_clean["label_source"] = "HSC-SSP field galaxies (SuGOHI excluded & spatial buffer enforced)"

    stats = {
        "total_proposed": len(neg_df),
        "excluded_known_lenses": len(df_lenses),
        "excluded_cutout_buffer_overlaps": len(df_buffer),
        "clean_candidate_negatives": len(df_clean),
        "lens_exclusion_threshold_arcsec": lens_exclusion_arcsec,
        "cutout_buffer_threshold_arcsec": cutout_overlap_buffer_arcsec,
        "closest_clean_sep_arcsec": float(df_clean["min_sep_sugohi_arcsec"].min()) if not df_clean.empty else np.nan,
    }

    return df_clean, df_lenses, df_buffer, stats


def stratified_sample_per_tract(
    df: pd.DataFrame,
    n_per_tract: int = 30,
    tract_col: str = "tract",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Perform deterministic, balanced sampling across tracts with a fixed random seed.

    Args:
        df: Input DataFrame with a tract column.
        n_per_tract: Target number of samples per tract.
        tract_col: Name of the tract column.
        random_seed: Fixed random seed for reproducibility.

    Returns:
        Balanced sampled DataFrame.
    """
    if tract_col not in df.columns:
        raise KeyError(f"Tract column '{tract_col}' not found in DataFrame.")

    sampled_groups = []
    rng = np.random.RandomState(random_seed)

    for tract_id, group in sorted(df.groupby(tract_col)):
        count = len(group)
        if count <= n_per_tract:
            sampled_groups.append(group)
        else:
            chosen_indices = rng.choice(group.index, size=n_per_tract, replace=False)
            sampled_groups.append(group.loc[chosen_indices])

    if not sampled_groups:
        return df.iloc[0:0]

    res = pd.concat(sampled_groups, ignore_index=True)
    return res


def compute_metric_confidence_interval(
    p: float = 0.85,
    n: int = 10,
    confidence: float = 0.95,
) -> Tuple[float, float, Tuple[float, float]]:
    """Compute standard error and Wald / Wilson confidence interval for a metric proportion.

    Args:
        p: Estimated metric value (e.g. Recall = 0.85).
        n: Evaluation sample size (number of positive examples).
        confidence: Confidence level (default 0.95 for 1.96 z-score).

    Returns:
        Tuple of (standard_error, margin_of_error, (ci_lower, ci_upper)).
    """
    if n <= 0:
        raise ValueError("Sample size n must be > 0")

    z = 1.96 if confidence == 0.95 else 2.576
    se = float(np.sqrt(p * (1.0 - p) / n))
    margin = float(z * se)
    ci_lower = max(0.0, float(p - margin))
    ci_upper = min(1.0, float(p + margin))

    return se, margin, (ci_lower, ci_upper)


def assign_spatial_splits(
    df: pd.DataFrame,
    group_col: str = "sky_field",
    split_strategy: str = "field",
) -> pd.DataFrame:
    """Assign train/val/test splits grouped strictly by contiguous sky region or tract."""
    res = df.copy()

    if split_strategy == "field":
        # Train: Spring Equatorial (GAMA/WIDE12H) - largest contiguous region (649 candidates, 53.8%)
        # Val: Fall Equatorial XMM-LSS & VVDS (185 + 144 = 329 candidates, 27.3%)
        # Test: Fall SXDS & Northern HECTOMAP (119 + 104 + 5 = 228 candidates, 18.9%)
        train_fields = {"SPRING_EQUATORIAL_GAMA"}
        val_fields = {"FALL_EQUATORIAL_XMMLSS", "FALL_EQUATORIAL_VVDS"}
        test_fields = {
            "FALL_EQUATORIAL_SXDS_S82",
            "NORTHERN_HECTOMAP",
            "DEEP_AEGIS",
            "NORTHERN_HIGH_DEC",
            "OTHER_WIDE",
        }

        def map_field(f):
            if f in train_fields:
                return "train"
            elif f in val_fields:
                return "val"
            else:
                return "test"

        if "sky_field" not in res.columns:
            res["sky_field"] = [assign_sky_field(r, d) for r, d in zip(res["ra"], res["dec"])]

        res["split"] = res["sky_field"].apply(map_field)

    elif split_strategy == "tract":
        # Pilot local tract allocation:
        # Train: Tracts 9469, 9470 (6 candidates: 60%)
        # Val: Tracts 9226, 9227 (2 candidates: 20%)
        # Test: Tract 9713 (2 candidates: 20%)
        train_tracts = {9469, 9470}
        val_tracts = {9226, 9227}
        test_tracts = {9713}

        def map_tract(t):
            if t in train_tracts:
                return "train"
            elif t in val_tracts:
                return "val"
            else:
                return "test"

        if "tract" not in res.columns:
            raise KeyError("Column 'tract' required for tract-based spatial splitting.")

        res["split"] = res["tract"].astype(int).apply(map_tract)

    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")

    return res


def get_pilot_negative_sql_query(
    limit: int = 250,
    mag_min: float = 17.5,
    mag_max: float = 21.0,
) -> str:
    """Generate SQL query for downloading co-located negatives in pilot tracts."""
    sql = f"""SELECT
    object_id,
    ra,
    dec,
    g_cmodel_mag,
    r_cmodel_mag,
    i_cmodel_mag,
    z_cmodel_mag,
    y_cmodel_mag,
    g_cmodel_flag,
    r_cmodel_flag,
    i_cmodel_flag,
    i_extendedness_value,
    tract,
    patch
FROM
    pdr3_wide.forced
WHERE
    isprimary = True
    AND boxSearch(coord, 0.0, 2.5, -0.6, 2.5)
    AND tract IN (9226, 9227, 9469, 9470, 9713)
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_cmodel_mag BETWEEN {mag_min} AND {mag_max}
ORDER BY
    random()
LIMIT {limit};"""
    return sql


def main():
    parser = argparse.ArgumentParser(description="Analyze negative sampling, field distribution and statistical power")
    parser.add_argument("--sugohi", type=str, default="data/raw/sugohi_grade_A_B_candidates.csv", help="SuGOHI CSV")
    parser.add_argument("--audit-fields", action="store_true", help="Audit all 1,206 SuGOHI candidates across fields")
    args = parser.parse_args()

    sug_df = pd.read_csv(args.sugohi)
    sug_df = sug_df.rename(columns={c: c.strip().lstrip("# ") for c in sug_df.columns})
    sug_df["sky_field"] = [assign_sky_field(r, d) for r, d in zip(sug_df["ra"], sug_df["dec"])]

    print(f"Total SuGOHI candidates: {len(sug_df)}")
    print("\nAudited breakdown across all survey fields:")
    print(sug_df["sky_field"].value_counts().to_string())

    sug_split = assign_spatial_splits(sug_df, split_strategy="field")
    print("\nSpatial split distribution for SuGOHI candidates:")
    print(sug_split["split"].value_counts().to_string())

    print("\nMetric-Specific Statistical Confidence Intervals (Recall = 0.85):")
    for n, label in [
        (10, "Pilot Positives (n=10)"),
        (155, "Grade A Positives (n=155)"),
        (228, "Option B Test Partition (n=228)"),
        (1206, "Full Positives (n=1206)"),
    ]:
        se, margin, ci = compute_metric_confidence_interval(p=0.85, n=n, confidence=0.95)
        print(f"  {label}: SE = {se:.4f}, Margin = +/-{margin*100:.2f}%, 95% CI = [{ci[0]:.2f}, {ci[1]:.2f}]")


if __name__ == "__main__":
    main()
