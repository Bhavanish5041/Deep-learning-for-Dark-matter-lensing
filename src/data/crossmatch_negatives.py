"""Cross-matching and validation module for the negative candidate catalog.

Inspects data/raw/1067711.csv.gz, validates object IDs, RA/Dec coordinates,
missing values, and duplicates, then cross-matches against the full SuGOHI
catalogue using rigorous spherical coordinate geometry.

Excludes confirmed/candidate lenses from the negative pool and saves the
cleaned candidate negative pool to data/manifests/negative_candidates.csv.
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd


def compute_angular_separation_arcsec(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    """Compute great-circle angular separation in arcseconds using Haversine formula.

    Supports broadcasting across arrays.

    Args:
        ra1: Right ascension in degrees.
        dec1: Declination in degrees.
        ra2: Right ascension in degrees.
        dec2: Declination in degrees.

    Returns:
        Angular separation in arcseconds.
    """
    ra1_rad = np.radians(ra1)
    dec1_rad = np.radians(dec1)
    ra2_rad = np.radians(ra2)
    dec2_rad = np.radians(dec2)

    d_ra = ra2_rad - ra1_rad
    d_dec = dec2_rad - dec1_rad

    a = (
        np.sin(d_dec / 2.0) ** 2
        + np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin(d_ra / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return np.degrees(c) * 3600.0


def validate_negative_raw_data(df: pd.DataFrame) -> Dict[str, Union[int, float, bool]]:
    """Validate raw negative catalog for IDs, coordinates, nulls, and duplicates."""
    id_col = [c for c in df.columns if "object" in c.lower()][0]
    ra_col = [c for c in df.columns if c.strip() == "ra"][0]
    dec_col = [c for c in df.columns if c.strip() == "dec"][0]

    total_rows = len(df)
    unique_ids = int(df[id_col].nunique())
    null_counts = int(df.isnull().sum().sum())
    duplicate_coords = int(df.duplicated(subset=[ra_col, dec_col], keep=False).sum())
    duplicate_ids = total_rows - unique_ids

    ra_min, ra_max = float(df[ra_col].min()), float(df[ra_col].max())
    dec_min, dec_max = float(df[dec_col].min()), float(df[dec_col].max())

    valid_coords = (
        (ra_min >= 0.0)
        and (ra_max <= 360.0)
        and (dec_min >= -90.0)
        and (dec_max <= 90.0)
    )

    return {
        "total_rows": total_rows,
        "unique_ids": unique_ids,
        "duplicate_ids": duplicate_ids,
        "duplicate_coords": duplicate_coords,
        "null_values_total": null_counts,
        "ra_min": ra_min,
        "ra_max": ra_max,
        "dec_min": dec_min,
        "dec_max": dec_max,
        "valid_coords": valid_coords,
    }


def crossmatch_and_filter_negatives(
    neg_csv_path: Union[str, Path] = Path("data/raw/1067711.csv.gz"),
    sugohi_csv_path: Union[str, Path] = Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    output_manifest_path: Union[str, Path] = Path("data/manifests/negative_candidates.csv"),
    match_threshold_arcsec: float = 2.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Cross-match negative pool with SuGOHI and exclude known lenses.

    Args:
        neg_csv_path: Path to raw non-lens CSV or CSV.GZ.
        sugohi_csv_path: Path to SuGOHI candidate catalog.
        output_manifest_path: Path to save filtered negative manifest.
        match_threshold_arcsec: Angular separation threshold in arcsec to declare a match.

    Returns:
        Tuple of (clean_negatives_df, excluded_lenses_df, stats_dict).
    """
    neg_path = Path(neg_csv_path)
    sugohi_path = Path(sugohi_csv_path)

    print(f"Loading raw negative pool from {neg_path}...")
    df_neg = pd.read_csv(neg_path)
    # Standardize column names
    df_neg = df_neg.rename(columns={c: c.strip().lstrip("# ") for c in df_neg.columns})

    print(f"Loading SuGOHI candidates from {sugohi_path}...")
    df_sugohi = pd.read_csv(sugohi_path)
    df_sugohi = df_sugohi.rename(columns={c: c.strip().lstrip("# ") for c in df_sugohi.columns})

    # Validate raw data
    raw_stats = validate_negative_raw_data(df_neg)
    print("\n--- Raw Negative Pool Validation ---")
    for k, v in raw_stats.items():
        print(f"  {k}: {v}")

    # Compute distances from all negative candidates to all SuGOHI objects
    # Broadcast (N_neg, 1) vs (1, N_sugohi)
    ra_neg = df_neg["ra"].values[:, None]
    dec_neg = df_neg["dec"].values[:, None]
    ra_sug = df_sugohi["ra"].values[None, :]
    dec_sug = df_sugohi["dec"].values[None, :]

    dist_matrix_arcsec = compute_angular_separation_arcsec(
        ra_neg, dec_neg, ra_sug, dec_sug
    )

    min_dist_arcsec = dist_matrix_arcsec.min(axis=1)
    closest_sug_idx = dist_matrix_arcsec.argmin(axis=1)

    df_neg["min_sep_sugohi_arcsec"] = min_dist_arcsec
    df_neg["closest_sugohi_name"] = df_sugohi["name"].iloc[closest_sug_idx].values
    df_neg["closest_sugohi_grade"] = df_sugohi["grade"].iloc[closest_sug_idx].values
    df_neg["closest_sugohi_ra"] = df_sugohi["ra"].iloc[closest_sug_idx].values
    df_neg["closest_sugohi_dec"] = df_sugohi["dec"].iloc[closest_sug_idx].values

    # Identify matches within the threshold
    is_lens_match = min_dist_arcsec <= match_threshold_arcsec
    df_excluded = df_neg[is_lens_match].copy()
    df_clean = df_neg[~is_lens_match].copy()

    # Assign negative pool metadata
    df_clean["label"] = 0
    df_clean["label_source"] = "HSC-SSP field galaxies (SuGOHI excluded)"
    df_clean["is_candidate_negative"] = True

    stats = {
        "negative_candidates_before": len(df_neg),
        "excluded_known_lenses": len(df_excluded),
        "negative_candidates_after": len(df_clean),
        "match_threshold_arcsec": match_threshold_arcsec,
        "closest_non_match_sep_arcsec": float(df_clean["min_sep_sugohi_arcsec"].min()),
    }

    print("\n--- Cross-match Results ---")
    print(f"Threshold: {match_threshold_arcsec} arcsec")
    print(f"Objects before cross-match: {stats['negative_candidates_before']}")
    print(f"Matched & excluded lenses: {stats['excluded_known_lenses']}")
    print(f"Clean candidate negatives: {stats['negative_candidates_after']}")
    print(f"Closest remaining candidate separation: {stats['closest_non_match_sep_arcsec']:.2f} arcsec")

    if not df_excluded.empty:
        print("\nExcluded lens candidate(s):")
        for _, row in df_excluded.iterrows():
            print(
                f"  - object_id={row['object_id']}, coords=({row['ra']:.6f}, {row['dec']:.6f}), "
                f"matched SuGOHI '{row['closest_sugohi_name']}' (Grade {row['closest_sugohi_grade']}) "
                f"at sep={row['min_sep_sugohi_arcsec']:.4f} arcsec"
            )

    # Save output
    out_p = Path(output_manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_p, index=False)
    print(f"\nWrote cleaned negative manifest to {out_p}")

    return df_clean, df_excluded, stats


def main():
    parser = argparse.ArgumentParser(description="Cross-match negative pool with SuGOHI catalog")
    parser.add_argument("--neg-csv", type=str, default="data/raw/1067711.csv.gz", help="Path to negative catalog")
    parser.add_argument("--sugohi-csv", type=str, default="data/raw/sugohi_grade_A_B_candidates.csv", help="SuGOHI CSV")
    parser.add_argument("--out", type=str, default="data/manifests/negative_candidates.csv", help="Output manifest CSV")
    parser.add_argument("--threshold", type=float, default=2.0, help="Separation threshold in arcsec")
    args = parser.parse_args()

    crossmatch_and_filter_negatives(
        neg_csv_path=args.neg_csv,
        sugohi_csv_path=args.sugohi_csv,
        output_manifest_path=args.out,
        match_threshold_arcsec=args.threshold,
    )


if __name__ == "__main__":
    main()
