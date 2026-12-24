"""Query NOIRLab Astro Data Lab TAP for a 50k+ stratified Legacy DR10 field-galaxy catalog.

Samples non-PSF galaxies (`type != 'PSF'`, `nobs_g,r,z >= 1`) across 5 r-band magnitude
bins ([17.5, 22.5]) and randomized `random_id` windows to cover diverse sky regions,
depths, and morphologies. Cross-matches against SuGOHI and existing Legacy splits to
exclude any object within 30.0 arcsec.
"""

from __future__ import annotations

import argparse
import io
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

NOIRLAB_TAP_URL = "https://datalab.noirlab.edu/tap/sync"


def _query_tap_csv(adql: str, timeout: float = 90.0) -> pd.DataFrame:
    params = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    url = f"{NOIRLAB_TAP_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepLense-FieldQuery/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    return pd.read_csv(io.StringIO(text))


def _angular_sep_arcsec(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    """Fast vectorized Haversine angular separation in arcsec (N x M)."""
    r1 = np.radians(ra1)[:, None]
    d1 = np.radians(dec1)[:, None]
    r2 = np.radians(ra2)[None, :]
    d2 = np.radians(dec2)[None, :]
    a = np.sin((d2 - d1) / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return np.degrees(2.0 * np.arcsin(np.sqrt(a))) * 3600.0


def filter_exclusion_radius(
    df: pd.DataFrame,
    ref_ra: np.ndarray,
    ref_dec: np.ndarray,
    buffer_arcsec: float = 30.0,
    chunk_size: int = 2000,
) -> pd.DataFrame:
    """Exclude any candidate within `buffer_arcsec` of reference coordinates."""
    keep_mask = np.ones(len(df), dtype=bool)
    cand_ra = df["ra"].to_numpy(dtype=np.float64)
    cand_dec = df["dec"].to_numpy(dtype=np.float64)

    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        seps = _angular_sep_arcsec(cand_ra[start:end], cand_dec[start:end], ref_ra, ref_dec)
        min_sep = seps.min(axis=1)
        keep_mask[start:end] = min_sep >= buffer_arcsec
    return df[keep_mask].copy()


def build_field_catalog(
    target_total: int = 50000,
    out_csv: Path = Path("data/legacy_survey/manifests/legacy_field_50k_catalog.csv"),
    sugohi_csv: Path = Path("data/raw/sugohi_full_public.csv"),
    legacy_manifest_csv: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    seed: int = 42,
) -> pd.DataFrame:
    mag_bins: List[Tuple[float, float]] = [
        (17.5, 18.5),
        (18.5, 19.5),
        (19.5, 20.5),
        (20.5, 21.5),
        (21.5, 22.5),
    ]
    per_bin_fetch = int(np.ceil((target_total * 1.15) / len(mag_bins)))

    frames: List[pd.DataFrame] = []
    for idx, (m_lo, m_hi) in enumerate(mag_bins):
        # Sample across 2 disjoint random_id windows per bin to diversify sky & mag distribution
        half_n = per_bin_fetch // 2 + 100
        for w_idx, (r_lo, r_hi) in enumerate(((1.0, 25.0), (50.0, 75.0))):
            adql = (
                f"SELECT TOP {half_n} ls_id, ra, dec, type, "
                f"dered_mag_g, dered_mag_r, dered_mag_z, nobs_g, nobs_r, nobs_z, brickname "
                f"FROM ls_dr10.tractor "
                f"WHERE type != 'PSF' AND nobs_g >= 1 AND nobs_r >= 1 AND nobs_z >= 1 "
                f"AND dered_mag_r BETWEEN {m_lo + 0.15 * w_idx} AND {m_hi} "
                f"AND random_id BETWEEN {r_lo} AND {r_hi}"
            )
            print(f"Querying bin [{m_lo}, {m_hi}] window {w_idx+1}/2...")
            part = _query_tap_csv(adql)
            part["mag_bin"] = f"{m_lo:.1f}-{m_hi:.1f}"
            frames.append(part)

    raw = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ls_id"])
    print(f"Fetched {len(raw)} unique non-PSF galaxies from ls_dr10.tractor.")

    # Exclude known SuGOHI lenses + existing Legacy DR10 dataset objects (30" buffer)
    ref_ras, ref_decs = [], []
    if sugohi_csv.exists():
        sug = pd.read_csv(
            sugohi_csv,
            header=None,
            names=[
                "name", "ra", "dec", "z_lens", "z_source", "zl_phot", "zs_phot",
                "Rein", "lens_mag_i", "source_mag_i", "type", "discovery", "grade", "Reference",
            ],
        )
        ref_ras.append(sug["ra"].to_numpy(dtype=np.float64))
        ref_decs.append(sug["dec"].to_numpy(dtype=np.float64))
    if legacy_manifest_csv.exists():
        leg = pd.read_csv(legacy_manifest_csv)
        ref_ras.append(leg["ra"].to_numpy(dtype=np.float64))
        ref_decs.append(leg["dec"].to_numpy(dtype=np.float64))

    if ref_ras:
        all_ra = np.concatenate(ref_ras)
        all_dec = np.concatenate(ref_decs)
        cleaned = filter_exclusion_radius(raw, all_ra, all_dec, buffer_arcsec=30.0)
        print(f"After 30\" exclusion buffer: {len(cleaned)} galaxies remaining.")
    else:
        cleaned = raw

    if len(cleaned) > target_total:
        cleaned = cleaned.sample(n=target_total, random_state=seed).reset_index(drop=True)
    else:
        cleaned = cleaned.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    cleaned["candidate_id"] = cleaned["ls_id"].astype(str)
    cleaned["label_status"] = "unlabelled_field_galaxy"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out_csv, index=False)
    print(f"Saved {len(cleaned)} field galaxies to {out_csv}")
    print("Morphology counts:\n", cleaned["type"].value_counts().to_string())
    print("Magnitude bin counts:\n", cleaned["mag_bin"].value_counts().sort_index().to_string())
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 50k+ Legacy DR10 field-galaxy catalog.")
    parser.add_argument("--target-total", type=int, default=50000)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/legacy_survey/manifests/legacy_field_50k_catalog.csv"),
    )
    args = parser.parse_args()
    build_field_catalog(target_total=args.target_total, out_csv=args.out_csv)


if __name__ == "__main__":
    main()
