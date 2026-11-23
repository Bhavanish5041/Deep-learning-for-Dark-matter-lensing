"""Manifest builder for strong lensing candidates.

Constructs an enriched, one-row-per-object manifest linking FITS image cutouts
with catalogue annotations from SuGOHI.

Features:
- Robust coordinate extraction from filenames
- Great-circle angular separation calculation using spherical trigonometry
- Explicit match threshold (default 2.0 arcsec) to avoid ambiguous nearest-neighbour matches
- Detection and reporting of unmatched or duplicate catalogue records
- Full preservation of catalogue grades, redshifts, and label provenance
- Verification of required filters (G, R, I) and optional filters (Z, Y)
- Deterministic, stable relative paths
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def parse_cutout_filename(
    filename: str,
) -> Optional[Dict[str, Union[str, int, float]]]:
    """Parse cutout filename into tract, RA, Dec, and band.

    Supports pattern: lens_<tract>_<ra>_<dec>_HSC-<band>.fits
    E.g.: lens_9226_0.08681_-0.347502_HSC-G.fits
    """
    pattern = r"^lens_(\d+)_([0-9.]+)_([-0-9.]+)_HSC-([A-Za-z0-9]+)\.fits$"
    match = re.match(pattern, filename)
    if not match:
        return None

    tract_str, ra_str, dec_str, band = match.groups()
    try:
        ra_val = float(ra_str)
        dec_val = float(dec_str)
        tract_val = int(tract_str)
    except ValueError:
        return None

    prefix = f"lens_{tract_str}_{ra_str}_{dec_str}_"
    return {
        "prefix": prefix,
        "tract": tract_val,
        "ra_str": ra_str,
        "dec_str": dec_str,
        "file_ra": ra_val,
        "file_dec": dec_val,
        "band": band.upper(),
    }


def compute_angular_separation_arcsec(
    ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    """Compute spherical angular separation in arcseconds using Haversine formula."""
    ra1_rad, dec1_rad = np.radians(ra1), np.radians(dec1)
    ra2_rad, dec2_rad = np.radians(ra2), np.radians(dec2)

    d_ra = ra2_rad - ra1_rad
    d_dec = dec2_rad - dec1_rad

    a = (
        np.sin(d_dec / 2.0) ** 2
        + np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin(d_ra / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return np.degrees(c) * 3600.0


def match_coordinate_to_catalogue(
    file_ra: float,
    file_dec: float,
    cat_df: pd.DataFrame,
    max_sep_arcsec: float = 2.0,
    ambiguity_margin_arcsec: float = 0.5,
) -> Tuple[Optional[pd.Series], float, str]:
    """Match sky coordinates to catalogue avoiding ambiguous nearest-neighbours.

    Args:
        file_ra: RA in degrees from cutout.
        file_dec: Dec in degrees from cutout.
        cat_df: Candidate catalogue DataFrame with 'ra' and 'dec' columns.
        max_sep_arcsec: Maximum allowed angular separation in arcseconds.
        ambiguity_margin_arcsec: Margin to detect competing matches.

    Returns:
        Tuple of (matched_catalogue_row, separation_arcsec, match_status).
        match_status can be: 'MATCH', 'UNMATCHED_EXCEEDS_THRESHOLD', 'AMBIGUOUS_MATCH'.
    """
    if cat_df.empty:
        return None, np.nan, "EMPTY_CATALOGUE"

    seps = compute_angular_separation_arcsec(
        file_ra, file_dec, cat_df["ra"].values, cat_df["dec"].values
    )

    sorted_indices = np.argsort(seps)
    best_idx = sorted_indices[0]
    best_sep = float(seps[best_idx])

    if best_sep > max_sep_arcsec:
        return None, best_sep, f"UNMATCHED_EXCEEDS_THRESHOLD_{best_sep:.2f}s"

    # Check for ambiguity if a second candidate is also close
    if len(sorted_indices) > 1:
        second_idx = sorted_indices[1]
        second_sep = float(seps[second_idx])
        if second_sep <= max_sep_arcsec and (second_sep - best_sep) < ambiguity_margin_arcsec:
            return None, best_sep, f"AMBIGUOUS_MATCH_WITH_{cat_df.iloc[second_idx].get('name', second_idx)}"

    return cat_df.iloc[best_idx], best_sep, "MATCH"


def build_positive_manifest(
    images_dir: Union[str, Path] = Path("data/images/positive"),
    catalog_path: Union[str, Path] = Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    output_manifest_path: Union[str, Path] = Path("data/manifests/positive_manifest.csv"),
    secondary_outputs: Optional[List[Union[str, Path]]] = None,
    max_sep_arcsec: float = 2.0,
) -> pd.DataFrame:
    """Build unified positive lens candidate manifest.

    Args:
        images_dir: Directory containing cutout FITS files.
        catalog_path: Path to SuGOHI candidate catalog.
        output_manifest_path: Primary manifest CSV path.
        secondary_outputs: Additional paths to save synchronized copies.
        max_sep_arcsec: Maximum separation allowed for catalogue cross-matching.

    Returns:
        DataFrame with one row per candidate object.
    """
    images_p = Path(images_dir)
    cat_p = Path(catalog_path)

    if not images_p.exists():
        raise FileNotFoundError(f"Images directory does not exist: {images_p}")
    if not cat_p.exists():
        raise FileNotFoundError(f"Catalogue file does not exist: {cat_p}")

    print(f"Loading candidate catalogue from {cat_p}...")
    cat_df = pd.read_csv(cat_p)
    cat_df = cat_df.rename(columns={c: c.strip().lstrip("# ") for c in cat_df.columns})

    # Group all available FITS files by object prefix
    fits_files = sorted(images_p.glob("*.fits"))
    print(f"Found {len(fits_files)} FITS files in {images_p}.")

    prefix_groups: Dict[str, Dict] = {}
    for f in fits_files:
        parsed = parse_cutout_filename(f.name)
        if parsed is None:
            print(f"Skipping non-conforming file: {f.name}", file=sys.stderr)
            continue

        pfx = parsed["prefix"]
        if pfx not in prefix_groups:
            prefix_groups[pfx] = {
                "tract": parsed["tract"],
                "file_ra": parsed["file_ra"],
                "file_dec": parsed["file_dec"],
                "bands": {},
            }
        prefix_groups[pfx]["bands"][parsed["band"]] = f

    print(f"Discovered {len(prefix_groups)} unique object cutouts.")

    records: List[Dict] = []
    unmatched_records: List[Dict] = []
    matched_catalogue_names: Dict[str, str] = {}

    def clean_val(val):
        if pd.isna(val) or val == -99.0 or val == -99:
            return None
        return val

    for prefix, info in sorted(prefix_groups.items()):
        file_ra = info["file_ra"]
        file_dec = info["file_dec"]
        tract = info["tract"]
        bands_dict = info["bands"]

        # Cross-match against catalogue
        match_row, sep_arcsec, status = match_coordinate_to_catalogue(
            file_ra, file_dec, cat_df, max_sep_arcsec=max_sep_arcsec
        )

        if match_row is None:
            unmatched_records.append({
                "prefix": prefix,
                "file_ra": file_ra,
                "file_dec": file_dec,
                "status": status,
            })
            print(f"[UNMATCHED] {prefix} ({file_ra}, {file_dec}): {status}", file=sys.stderr)
            continue

        cand_name = str(match_row["name"])

        # Check for duplicate matches to the same catalogue candidate
        if cand_name in matched_catalogue_names:
            prev_pfx = matched_catalogue_names[cand_name]
            print(
                f"[DUPLICATE MATCH] Object '{cand_name}' already matched to {prev_pfx}, also matches {prefix}",
                file=sys.stderr,
            )
        matched_catalogue_names[cand_name] = prefix

        # Stable relative filepaths
        all_bands = ["G", "R", "I", "Z", "Y"]
        available_bands = [b for b in all_bands if b in bands_dict]
        band_paths = {}
        for b in all_bands:
            f_path = bands_dict.get(b)
            # Use stable relative path with forward slashes
            band_paths[f"path_{b}"] = str(f_path).replace("\\", "/") if f_path else ""

        is_complete_gri = all(b in available_bands for b in ["G", "R", "I"])
        is_complete_5band = all(b in available_bands for b in all_bands)

        rec = {
            "prefix": prefix,
            "candidate_name": cand_name,
            "grade": str(match_row["grade"]),
            "file_ra": round(file_ra, 6),
            "file_dec": round(file_dec, 6),
            "cat_ra": round(float(match_row["ra"]), 6),
            "cat_dec": round(float(match_row["dec"]), 6),
            "sep_arcsec": round(sep_arcsec, 4),
            "tract": tract,
            "z_lens": clean_val(match_row.get("z_lens")),
            "z_source": clean_val(match_row.get("z_source")),
            "zl_phot": clean_val(match_row.get("zl_phot")),
            "zs_phot": clean_val(match_row.get("zs_phot")),
            "Rein_arcsec": clean_val(match_row.get("Rein")),
            "lens_mag_i": clean_val(match_row.get("lens_mag_i")),
            "source_mag_i": clean_val(match_row.get("source_mag_i")),
            "morphology_type": clean_val(match_row.get("type")) or "",
            "discovery": clean_val(match_row.get("discovery")) or "",
            "reference": clean_val(match_row.get("Reference")) or "",
            "label": int(match_row.get("label", 1)),
            "label_source": str(match_row.get("label_source", "SuGOHI grade A/B candidate")),
            "is_complete_gri": is_complete_gri,
            "is_complete_5band": is_complete_5band,
            "available_bands": ",".join(available_bands),
            **band_paths,
        }
        records.append(rec)

    manifest_df = pd.DataFrame(records)

    if unmatched_records:
        print(f"Warning: {len(unmatched_records)} cutout prefixes could not be matched to catalogue.", file=sys.stderr)

    # Save to primary output
    out_p = Path(output_manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(out_p, index=False)
    print(f"Saved primary positive manifest ({len(manifest_df)} objects) to {out_p}")

    # Save secondary copies if requested
    if secondary_outputs:
        for sec in secondary_outputs:
            sec_p = Path(sec)
            sec_p.parent.mkdir(parents=True, exist_ok=True)
            manifest_df.to_csv(sec_p, index=False)
            print(f"Saved synchronized manifest copy to {sec_p}")

    # Summary
    complete_gri_count = manifest_df["is_complete_gri"].sum() if not manifest_df.empty else 0
    print(f"Manifest build summary: {len(manifest_df)} objects total, {complete_gri_count} complete in G/R/I.")

    return manifest_df


def main():
    parser = argparse.ArgumentParser(description="Build clean, enriched positive lens manifest")
    parser.add_argument("--images-dir", type=str, default="data/images/positive", help="Cutout directory")
    parser.add_argument("--catalog", type=str, default="data/raw/sugohi_grade_A_B_candidates.csv", help="SuGOHI catalog")
    parser.add_argument("--out", type=str, default="data/manifests/positive_manifest.csv", help="Primary output CSV")
    parser.add_argument("--max-sep", type=float, default=2.0, help="Max match separation in arcsec")
    args = parser.parse_args()

    secondary = [
        Path("data/positive_metadata.csv"),
        Path("data/images/positive/manifest.csv"),
    ]

    build_positive_manifest(
        images_dir=args.images_dir,
        catalog_path=args.catalog,
        output_manifest_path=args.out,
        secondary_outputs=secondary,
        max_sep_arcsec=args.max_sep,
    )


if __name__ == "__main__":
    main()
