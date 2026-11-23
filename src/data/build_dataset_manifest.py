"""Unified Dataset Manifest and Candidate-Level Split Preparation.

Constructs an auditable, combined manifest for strong gravitational lens finding,
merging positive candidates (SuGOHI Grade B) and candidate negatives (HSC-SSP field
galaxies) into a unified dataset with reproducible candidate-level train/val/test splits.

Astronomical & Methodological Caveat:
    Catalogue-selected negatives (label=0) are HSC-SSP field galaxies selected via
    spatial cross-matching and exclusion criteria (minimum separation buffer > 10 arcmin
    from known SuGOHI lenses). They are candidate negatives, NOT spectroscopically or
    morphologically confirmed non-lenses. Downstream evaluations must acknowledge
    this distinction.

Statistical Robustness Notice:
    With only 10 positive lens candidates in the pilot dataset, stratified candidate-level
    splitting assigns very few positive instances to validation (e.g. 1-2) and test (e.g. 1-2).
    This candidate split is NOT statistically robust; evaluation metrics will exhibit high
    variance and wide binomial confidence intervals. This pipeline establishes auditable,
    zero-leakage data infrastructure rather than benchmark-grade generalization claims.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from astropy.io import fits

logger = logging.getLogger(__name__)

CANONICAL_FILTERS: List[str] = ["HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y"]

FILTER_SYNONYMS: Dict[str, str] = {
    "G": "HSC-G",
    "R": "HSC-R",
    "I": "HSC-I",
    "Z": "HSC-Z",
    "Y": "HSC-Y",
    "HSC-G": "HSC-G",
    "HSC-R": "HSC-R",
    "HSC-I": "HSC-I",
    "HSC-Z": "HSC-Z",
    "HSC-Y": "HSC-Y",
    "G_BAND": "HSC-G",
    "R_BAND": "HSC-R",
    "I_BAND": "HSC-I",
    "Z_BAND": "HSC-Z",
    "Y_BAND": "HSC-Y",
    "HSC_G": "HSC-G",
    "HSC_R": "HSC-R",
    "HSC_I": "HSC-I",
    "HSC_Z": "HSC-Z",
    "HSC_Y": "HSC-Y",
    "G2": "HSC-G",
    "R2": "HSC-R",
    "I2": "HSC-I",
    "HSC-R2": "HSC-R",
    "HSC-I2": "HSC-I",
}

DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.15
DEFAULT_TEST_RATIO: float = 0.15
DEFAULT_RANDOM_STATE: int = 42
SMALL_SAMPLE_THRESHOLD: int = 30

NEGATIVE_CAVEAT_TEXT: str = (
    "Candidate negative selected by cross-matching and separation criteria; "
    "unconfirmed non-lens."
)


def normalize_filter_name(filter_name: str) -> str:
    """Normalize filter name to canonical HSC format (e.g. 'G', 'g', 'r2', 'HSC-G' -> 'HSC-G').

    Args:
        filter_name: Raw filter string from filenames, manifests, or FITS headers.

    Returns:
        Canonical filter string (one of HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y).

    Raises:
        ValueError: If the filter name cannot be mapped to a known HSC filter.
    """
    filt = str(filter_name).strip()
    while filt.lower().endswith(".fits"):
        filt = filt[:-5].strip()

    clean_filt = filt.upper().replace(" ", "")
    if clean_filt in FILTER_SYNONYMS:
        return FILTER_SYNONYMS[clean_filt]

    if clean_filt.startswith("HSC-") and clean_filt[4:] in ("G", "R", "I", "Z", "Y"):
        return clean_filt

    # Header card style: e.g. "g", "r", "r2", "i", "i2", "z", "y"
    lower_filt = filt.lower()
    header_map = {
        "g": "HSC-G",
        "r": "HSC-R",
        "r2": "HSC-R",
        "i": "HSC-I",
        "i2": "HSC-I",
        "z": "HSC-Z",
        "y": "HSC-Y",
    }
    if lower_filt in header_map:
        return header_map[lower_filt]

    raise ValueError(
        f"Unrecognized or unmapped filter '{filter_name}'. "
        f"Allowed canonical filters are: {CANONICAL_FILTERS}"
    )


def get_fits_dimensions(filepath: Union[str, Path]) -> str:
    """Retrieve the 2D science array dimensions from a FITS file.

    Format returned: '{height}x{width}' matching numpy (shape[0] x shape[1]).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"FITS file not found: {path}")

    with fits.open(path) as hdul:
        for hdu in hdul:
            exttype = hdu.header.get("EXTTYPE", "").upper()
            if exttype == "IMAGE" and hdu.data is not None and hdu.data.ndim == 2:
                return f"{hdu.data.shape[0]}x{hdu.data.shape[1]}"
            if hdu.data is not None and hdu.data.ndim == 2:
                return f"{hdu.data.shape[0]}x{hdu.data.shape[1]}"

    raise ValueError(f"No 2D image array found in FITS HDUs for {filepath}")


def load_positive_records(
    positive_manifest_path: Union[str, Path] = Path("data/manifests/positive_manifest.csv"),
    fits_validation_path: Optional[Union[str, Path]] = Path("data/manifests/fits_validation.csv"),
    base_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load and expand positive lens candidate manifest into individual image cutout records.

    Args:
        positive_manifest_path: Path to positive manifest CSV.
        fits_validation_path: Path to FITS validation CSV (for cached dimensions lookup).
        base_dir: Project root directory for path resolution.

    Returns:
        DataFrame containing one row per candidate image cutout (label=1).
    """
    pos_path = Path(positive_manifest_path)
    if not pos_path.exists():
        raise FileNotFoundError(f"Positive manifest not found: {pos_path}")

    pos_df = pd.read_csv(pos_path)

    # Pre-populate dimensions cache from fits_validation if available
    dims_cache: Dict[str, str] = {}
    if fits_validation_path:
        fv_p = Path(fits_validation_path)
        if fv_p.exists():
            try:
                fv_df = pd.read_csv(fv_p)
                for _, r in fv_df.iterrows():
                    p_str = str(r["filepath"]).replace("\\", "/")
                    if "naxis2" in r and "naxis1" in r and pd.notna(r["naxis2"]) and pd.notna(r["naxis1"]):
                        dims_cache[p_str] = f"{int(r['naxis2'])}x{int(r['naxis1'])}"
                    elif "dimensions" in r and pd.notna(r["dimensions"]):
                        dims_cache[p_str] = str(r["dimensions"])
            except Exception as e:
                logger.warning(f"Could not load dimensions from fits_validation.csv: {e}")

    records: List[Dict[str, Any]] = []
    bands = ["G", "R", "I", "Z", "Y"]

    for _, r in pos_df.iterrows():
        # Prefer candidate_name (e.g. SuGOHI name 000020-002051), fallback to prefix
        cand_name = str(r["candidate_name"]) if "candidate_name" in r and pd.notna(r["candidate_name"]) else ""
        if not cand_name and "prefix" in r and pd.notna(r["prefix"]):
            cand_name = str(r["prefix"]).rstrip("_")

        candidate_id = cand_name

        ra = (
            float(r["file_ra"])
            if "file_ra" in r and pd.notna(r["file_ra"])
            else float(r["cat_ra"])
        )
        dec = (
            float(r["file_dec"])
            if "file_dec" in r and pd.notna(r["file_dec"])
            else float(r["cat_dec"])
        )
        tract = int(r["tract"])

        grade = str(r.get("grade", "B")) if pd.notna(r.get("grade")) else "B"
        morph = str(r.get("morphology_type", "")) if pd.notna(r.get("morphology_type")) else ""
        disc = str(r.get("discovery", "")) if pd.notna(r.get("discovery")) else ""
        ref = str(r.get("reference", "")) if pd.notna(r.get("reference")) else ""
        lbl_source = (
            str(r.get("label_source", "SuGOHI grade A/B candidate"))
            if pd.notna(r.get("label_source"))
            else "SuGOHI grade A/B candidate"
        )

        for b in bands:
            col = f"path_{b}"
            if col not in r or pd.isna(r[col]) or not str(r[col]).strip():
                continue

            rel_path = str(r[col]).replace("\\", "/").strip()
            full_path = (Path(base_dir) / rel_path) if base_dir else Path(rel_path)

            dims = dims_cache.get(rel_path)
            if not dims and full_path.exists():
                dims = get_fits_dimensions(full_path)
                dims_cache[rel_path] = dims

            canon_filter = normalize_filter_name(b)

            rec = {
                "candidate_id": candidate_id,
                "label": 1,
                "filter": canon_filter,
                "image_path": rel_path,
                "ra": ra,
                "dec": dec,
                "tract": tract,
                "dimensions": dims or "",
                "source": "SuGOHI",
                "label_source": lbl_source,
                "is_candidate_negative": False,
                "negative_caveat": "",
                "grade": grade,
                "morphology_type": morph,
                "discovery": disc,
                "reference": ref,
                "min_sep_sugohi_arcsec": np.nan,
                "closest_sugohi_name": "",
                "closest_sugohi_grade": "",
            }
            records.append(rec)

    df = pd.DataFrame(records)
    logger.info("Loaded %d positive image cutout records across %d candidates", len(df), df["candidate_id"].nunique())
    return df


def load_negative_records(
    negative_download_manifest_path: Union[str, Path] = Path("data/manifests/negative_download_manifest.csv"),
    negative_catalog_path: Optional[Union[str, Path]] = Path("data/manifests/pilot_negatives_crossmatched.csv"),
    base_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load negative candidate cutout records and enrich with crossmatched catalogue metadata.

    Args:
        negative_download_manifest_path: Path to negative download manifest CSV.
        negative_catalog_path: Optional path to crossmatched catalogue metadata.
        base_dir: Project root directory for path resolution.

    Returns:
        DataFrame containing one row per candidate negative image cutout (label=0).
    """
    neg_p = Path(negative_download_manifest_path)
    if not neg_p.exists():
        raise FileNotFoundError(f"Negative download manifest not found: {neg_p}")

    neg_df = pd.read_csv(neg_p)

    cat_meta: Dict[int, Dict[str, Any]] = {}
    if negative_catalog_path:
        cat_p = Path(negative_catalog_path)
        if cat_p.exists():
            try:
                cat_df = pd.read_csv(cat_p)
                for _, r in cat_df.iterrows():
                    cat_meta[int(r["object_id"])] = r.to_dict()
            except Exception as e:
                logger.warning(f"Could not load negative catalogue metadata from {cat_p}: {e}")

    records: List[Dict[str, Any]] = []

    for _, r in neg_df.iterrows():
        oid = int(r["object_id"])
        cand_id = str(oid)
        ra = float(r["ra"])
        dec = float(r["dec"])
        tract = int(r["tract"])

        canon_filter = normalize_filter_name(str(r["filter"]))
        rel_path = str(r["output_path"]).replace("\\", "/").strip()
        dims = str(r["dimensions"]) if "dimensions" in r and pd.notna(r["dimensions"]) else ""

        full_path = (Path(base_dir) / rel_path) if base_dir else Path(rel_path)
        if not dims and full_path.exists():
            dims = get_fits_dimensions(full_path)

        meta = cat_meta.get(oid, {})
        label_source = str(
            meta.get(
                "label_source",
                "HSC-SSP field galaxies (candidate negative: SuGOHI excluded & spatial buffer enforced)",
            )
        )
        min_sep = (
            float(meta.get("min_sep_sugohi_arcsec", np.nan))
            if "min_sep_sugohi_arcsec" in meta and pd.notna(meta.get("min_sep_sugohi_arcsec"))
            else np.nan
        )
        closest_name = (
            str(meta.get("closest_sugohi_name", ""))
            if "closest_sugohi_name" in meta and pd.notna(meta.get("closest_sugohi_name"))
            else ""
        )
        closest_grade = (
            str(meta.get("closest_sugohi_grade", ""))
            if "closest_sugohi_grade" in meta and pd.notna(meta.get("closest_sugohi_grade"))
            else ""
        )

        rec = {
            "candidate_id": cand_id,
            "label": 0,
            "filter": canon_filter,
            "image_path": rel_path,
            "ra": ra,
            "dec": dec,
            "tract": tract,
            "dimensions": dims,
            "source": "HSC-SSP PDR3",
            "label_source": label_source,
            "is_candidate_negative": True,
            "negative_caveat": NEGATIVE_CAVEAT_TEXT,
            "grade": "",
            "morphology_type": "",
            "discovery": "",
            "reference": "",
            "min_sep_sugohi_arcsec": min_sep,
            "closest_sugohi_name": closest_name,
            "closest_sugohi_grade": closest_grade,
        }
        records.append(rec)

    df = pd.DataFrame(records)
    logger.info("Loaded %d negative image cutout records across %d candidates", len(df), df["candidate_id"].nunique())
    return df


def generate_candidate_splits(
    df: pd.DataFrame,
    candidate_col: str = "candidate_id",
    label_col: str = "label",
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
    stratify: bool = True,
) -> pd.DataFrame:
    """Assign reproducible candidate-level train/validation/test splits.

    Crucially guarantees:
    - ALL images belonging to the same candidate_id are strictly assigned to the same split.
    - Zero candidate data leakage between train, val, and test.
    - Class stratification where feasible across positive and negative candidates.
    - Emits explicit statistical limitation warning when positive candidate count is small.

    Args:
        df: Manifest DataFrame containing candidate_col and label_col.
        candidate_col: Column identifying unique astronomical candidates.
        label_col: Binary label column (1=positive, 0=negative).
        train_ratio: Fraction of candidates for training (e.g. 0.70).
        val_ratio: Fraction of candidates for validation (e.g. 0.15).
        test_ratio: Fraction of candidates for test (e.g. 0.15).
        random_state: Integer seed for reproducible random permutation.
        stratify: Whether to balance classes within each split.

    Returns:
        DataFrame with an added 'split' column ('train', 'val', or 'test').
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-5:
        raise ValueError(
            f"Split ratios must sum to 1.0, got train={train_ratio}, val={val_ratio}, test={test_ratio} (sum={total_ratio})"
        )

    if candidate_col not in df.columns:
        raise KeyError(f"Candidate column '{candidate_col}' not found in DataFrame.")
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame.")

    # Check for ambiguous candidate labels (a candidate should not have multiple different labels)
    cand_labels = df.groupby(candidate_col)[label_col].unique()
    ambiguous = cand_labels[cand_labels.apply(len) > 1]
    if not ambiguous.empty:
        raise ValueError(f"Candidate(s) with conflicting labels detected: {ambiguous.to_dict()}")

    cand_label_map = df.groupby(candidate_col)[label_col].first()
    unique_candidates = sorted(cand_label_map.index)
    n_total_cands = len(unique_candidates)

    if n_total_cands == 0:
        res = df.copy()
        res["split"] = []
        return res

    rng = np.random.RandomState(random_state)
    cand_to_split: Dict[str, str] = {}

    if stratify:
        for lbl in sorted(cand_label_map.unique()):
            lbl_cands = sorted(cand_label_map[cand_label_map == lbl].index)
            n_lbl = len(lbl_cands)
            perm = rng.permutation(lbl_cands)

            n_train = int(np.round(n_lbl * train_ratio))
            rem = n_lbl - n_train
            val_denom = val_ratio + test_ratio
            val_weight = (val_ratio / val_denom) if val_denom > 0 else 0.5
            n_val = int(np.round(rem * val_weight))

            # Guarantee representation in val and test if possible when splits are requested
            if n_lbl >= 3 and val_ratio > 0 and test_ratio > 0:
                if n_val == 0 and rem >= 2:
                    n_val = 1
                if rem - n_val == 0 and rem >= 2:
                    n_val = rem - 1

            n_test = rem - n_val

            train_cands = perm[:n_train]
            val_cands = perm[n_train:n_train + n_val]
            test_cands = perm[n_train + n_val:]

            for c in train_cands:
                cand_to_split[c] = "train"
            for c in val_cands:
                cand_to_split[c] = "val"
            for c in test_cands:
                cand_to_split[c] = "test"
    else:
        perm = rng.permutation(unique_candidates)
        n_train = int(np.round(n_total_cands * train_ratio))
        rem = n_total_cands - n_train
        val_denom = val_ratio + test_ratio
        val_weight = (val_ratio / val_denom) if val_denom > 0 else 0.5
        n_val = int(np.round(rem * val_weight))
        for c in perm[:n_train]:
            cand_to_split[c] = "train"
        for c in perm[n_train:n_train + n_val]:
            cand_to_split[c] = "val"
        for c in perm[n_train + n_val:]:
            cand_to_split[c] = "test"

    res = df.copy()
    res["split"] = res[candidate_col].map(cand_to_split)

    # Statistical limitation warning for small positive candidate sample size
    pos_mask = cand_label_map == 1
    n_pos_cands = int(pos_mask.sum())
    if n_pos_cands <= SMALL_SAMPLE_THRESHOLD and n_pos_cands > 0:
        val_pos = sum(1 for c in cand_label_map[pos_mask].index if cand_to_split.get(c) == "val")
        test_pos = sum(1 for c in cand_label_map[pos_mask].index if cand_to_split.get(c) == "test")
        warn_msg = (
            f"[WARNING] Small positive candidate sample size (N={n_pos_cands} candidates).\n"
            f"Validation set contains {val_pos} positive candidate(s); Test set contains {test_pos} positive candidate(s).\n"
            f"This candidate-level split is NOT statistically robust due to small positive sample size.\n"
            f"Evaluation metrics on validation/test splits will exhibit high variance and wide confidence intervals.\n"
            f"Avoid claiming that resulting performance numbers constitute statistically robust benchmarks."
        )
        print("\n" + warn_msg + "\n")

    # Verify zero candidate leakage across splits
    train_c = set(res[res["split"] == "train"][candidate_col].unique())
    val_c = set(res[res["split"] == "val"][candidate_col].unique())
    test_c = set(res[res["split"] == "test"][candidate_col].unique())

    leakage_train_val = train_c & val_c
    leakage_train_test = train_c & test_c
    leakage_val_test = val_c & test_c

    if leakage_train_val or leakage_train_test or leakage_val_test:
        raise ValueError(
            f"Candidate split leakage detected! "
            f"Train/Val: {len(leakage_train_val)}, "
            f"Train/Test: {len(leakage_train_test)}, "
            f"Val/Test: {len(leakage_val_test)}"
        )

    return res


def compute_split_summary(
    df: pd.DataFrame,
    candidate_col: str = "candidate_id",
    label_col: str = "label",
    split_col: str = "split",
) -> Dict[str, Any]:
    """Compute comprehensive split distribution metrics by unique candidate and by image.

    Args:
        df: Manifest DataFrame with candidate_id, label, and split columns.
        candidate_col: Column name for candidate ID.
        label_col: Column name for label (0 or 1).
        split_col: Column name for split ('train', 'val', 'test').

    Returns:
        Dictionary containing counts and percentages by candidate and by image.
    """
    splits = ["train", "val", "test"]
    cand_metrics: Dict[str, Dict[str, Union[int, float]]] = {}
    img_metrics: Dict[str, Dict[str, Union[int, float]]] = {}

    total_cands = df[candidate_col].nunique()
    total_imgs = len(df)

    cand_grouped = df.groupby([split_col, candidate_col])[label_col].first().reset_index()

    total_pos_cands = int((cand_grouped[label_col] == 1).sum())
    total_neg_cands = int((cand_grouped[label_col] == 0).sum())
    total_pos_imgs = int((df[label_col] == 1).sum())
    total_neg_imgs = int((df[label_col] == 0).sum())

    for sp in splits:
        sp_cands = cand_grouped[cand_grouped[split_col] == sp]
        pos_c = int((sp_cands[label_col] == 1).sum())
        neg_c = int((sp_cands[label_col] == 0).sum())
        tot_c = pos_c + neg_c
        cand_metrics[sp] = {
            "positive": pos_c,
            "negative": neg_c,
            "total": tot_c,
            "fraction": round(tot_c / total_cands, 4) if total_cands > 0 else 0.0,
        }

        sp_imgs = df[df[split_col] == sp]
        pos_i = int((sp_imgs[label_col] == 1).sum())
        neg_i = int((sp_imgs[label_col] == 0).sum())
        tot_i = pos_i + neg_i
        img_metrics[sp] = {
            "positive": pos_i,
            "negative": neg_i,
            "total": tot_i,
            "fraction": round(tot_i / total_imgs, 4) if total_imgs > 0 else 0.0,
        }

    cand_metrics["total"] = {
        "positive": total_pos_cands,
        "negative": total_neg_cands,
        "total": total_cands,
        "fraction": 1.0,
    }
    img_metrics["total"] = {
        "positive": total_pos_imgs,
        "negative": total_neg_imgs,
        "total": total_imgs,
        "fraction": 1.0,
    }

    # Verify zero candidate leakage
    c_train = set(df[df[split_col] == "train"][candidate_col].unique())
    c_val = set(df[df[split_col] == "val"][candidate_col].unique())
    c_test = set(df[df[split_col] == "test"][candidate_col].unique())
    leakage_count = len(c_train & c_val) + len(c_train & c_test) + len(c_val & c_test)

    return {
        "by_candidate": cand_metrics,
        "by_image": img_metrics,
        "leakage_count": leakage_count,
        "total_candidates": total_cands,
        "total_images": total_imgs,
    }


def format_split_summary_table(summary: Dict[str, Any]) -> str:
    """Format split distribution metrics as an aligned ASCII summary table."""
    c_m = summary["by_candidate"]
    i_m = summary["by_image"]

    lines = [
        "=" * 84,
        "Dataset Split Summary (Candidate-Level Grouped Stratification)",
        "=" * 84,
        f"{'Split':<8} {'Pos Cands':>10} {'Neg Cands':>10} {'Tot Cands':>10} {'Pos Imgs':>10} {'Neg Imgs':>10} {'Tot Imgs':>10} {'Split %':>9}",
        "-" * 84,
    ]

    for sp in ["train", "val", "test"]:
        lines.append(
            f"{sp:<8} "
            f"{c_m[sp]['positive']:>10d} "
            f"{c_m[sp]['negative']:>10d} "
            f"{c_m[sp]['total']:>10d} "
            f"{i_m[sp]['positive']:>10d} "
            f"{i_m[sp]['negative']:>10d} "
            f"{i_m[sp]['total']:>10d} "
            f"{c_m[sp]['fraction'] * 100.0:>8.1f}%"
        )

    lines.append("-" * 84)
    lines.append(
        f"{'Total':<8} "
        f"{c_m['total']['positive']:>10d} "
        f"{c_m['total']['negative']:>10d} "
        f"{c_m['total']['total']:>10d} "
        f"{i_m['total']['positive']:>10d} "
        f"{i_m['total']['negative']:>10d} "
        f"{i_m['total']['total']:>10d} "
        f"{'100.0%':>9}"
    )
    lines.append("=" * 84)
    lines.append(f"Candidate Leakage Across Splits: {summary['leakage_count']} candidates (ZERO leakage verified).")
    return "\n".join(lines)


def verify_manifest_integrity(
    manifest_df: pd.DataFrame,
    base_dir: Optional[Union[str, Path]] = None,
    check_files_exist: bool = True,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Verify manifest records against all integrity constraints.

    Verifications:
    1. Mandatory columns present: candidate_id, label, filter, image_path, ra, dec, tract, dimensions.
    2. Zero missing files on filesystem.
    3. Each candidate has at most one image per filter (zero duplicate images per candidate-filter pair).
    4. Filters strictly mapped to canonical HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y.
    5. Zero candidate split leakage (if 'split' column present).
    6. Labels are strictly binary (0 or 1).
    7. Full 5-band filter completeness reported per candidate.

    Args:
        manifest_df: Dataset manifest DataFrame.
        base_dir: Base directory for resolving relative image paths.
        check_files_exist: Whether to verify image file existence on disk.
        raise_on_error: If True, raises descriptive exceptions upon validation failure.

    Returns:
        Report dictionary with integrity metrics, status, and failure details.
    """
    required_cols = [
        "candidate_id",
        "label",
        "filter",
        "image_path",
        "ra",
        "dec",
        "tract",
        "dimensions",
    ]
    missing_cols = [c for c in required_cols if c not in manifest_df.columns]
    if missing_cols:
        msg = f"Missing mandatory manifest column(s): {missing_cols}"
        if raise_on_error:
            raise KeyError(msg)
        return {"is_valid": False, "failure_reason": msg}

    failures: List[str] = []

    # 1. Duplicate detection: candidate_id + filter
    dups = manifest_df[manifest_df.duplicated(subset=["candidate_id", "filter"], keep=False)]
    duplicate_records = dups[["candidate_id", "filter", "image_path"]].to_dict(orient="records") if not dups.empty else []
    if duplicate_records:
        msg = f"Duplicate candidate-filter pairs detected ({len(dups)} rows affected)"
        failures.append(msg)
        if raise_on_error:
            raise ValueError(f"{msg}: {duplicate_records[:5]}")

    # 2. Filter mapping validation
    invalid_filters = manifest_df[~manifest_df["filter"].isin(CANONICAL_FILTERS)]["filter"].unique().tolist()
    if invalid_filters:
        msg = f"Invalid/unmapped filters found: {invalid_filters}. Expected only: {CANONICAL_FILTERS}"
        failures.append(msg)
        if raise_on_error:
            raise ValueError(msg)

    # 3. Label validity
    invalid_labels = manifest_df[~manifest_df["label"].isin([0, 1])]["label"].unique().tolist()
    if invalid_labels:
        msg = f"Invalid labels found: {invalid_labels}. Allowed values are: [0, 1]"
        failures.append(msg)
        if raise_on_error:
            raise ValueError(msg)

    # 4. Check image file existence
    missing_files: List[str] = []
    if check_files_exist:
        for p_str in manifest_df["image_path"]:
            p = (Path(base_dir) / p_str) if base_dir else Path(p_str)
            if not p.exists():
                missing_files.append(str(p))
        if missing_files:
            msg = f"Missing {len(missing_files)} image files on disk"
            failures.append(msg)
            if raise_on_error:
                raise FileNotFoundError(f"{msg}. First missing: {missing_files[0]}")

    # 5. Check candidate-level split leakage if 'split' is present
    leakage_count = 0
    if "split" in manifest_df.columns:
        train_c = set(manifest_df[manifest_df["split"] == "train"]["candidate_id"].unique())
        val_c = set(manifest_df[manifest_df["split"] == "val"]["candidate_id"].unique())
        test_c = set(manifest_df[manifest_df["split"] == "test"]["candidate_id"].unique())
        leakage_count = len(train_c & val_c) + len(train_c & test_c) + len(val_c & test_c)
        if leakage_count > 0:
            msg = f"Candidate split leakage detected: {leakage_count} candidate overlaps across splits"
            failures.append(msg)
            if raise_on_error:
                raise ValueError(msg)

    # 6. Candidate 5-band completeness check
    candidate_band_counts = manifest_df.groupby("candidate_id")["filter"].nunique()
    incomplete_candidates = candidate_band_counts[candidate_band_counts < len(CANONICAL_FILTERS)].index.tolist()

    is_valid = len(failures) == 0
    return {
        "is_valid": is_valid,
        "total_records": len(manifest_df),
        "unique_candidates": manifest_df["candidate_id"].nunique(),
        "duplicate_records": duplicate_records,
        "invalid_filters": invalid_filters,
        "missing_files": missing_files,
        "leakage_count": leakage_count,
        "incomplete_candidates": incomplete_candidates,
        "failures": failures,
    }


def build_dataset_manifest(
    positive_manifest_path: Union[str, Path] = Path("data/manifests/positive_manifest.csv"),
    negative_download_manifest_path: Union[str, Path] = Path("data/manifests/negative_download_manifest.csv"),
    negative_catalog_path: Optional[Union[str, Path]] = Path("data/manifests/pilot_negatives_crossmatched.csv"),
    fits_validation_path: Optional[Union[str, Path]] = Path("data/manifests/fits_validation.csv"),
    output_manifest_path: Union[str, Path] = Path("data/manifests/dataset_manifest.csv"),
    splits_dir: Optional[Union[str, Path]] = Path("data/manifests/splits"),
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
    stratify: bool = True,
    verify: bool = True,
    base_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build unified dataset manifest combining positive and negative candidate cutouts.

    Loads both classes, standardizes filters and metadata, validates integrity,
    applies reproducible candidate-level splits, exports manifest, and prints summary.

    Args:
        positive_manifest_path: Path to positive manifest CSV.
        negative_download_manifest_path: Path to negative download manifest CSV.
        negative_catalog_path: Path to crossmatched catalogue metadata for negatives.
        fits_validation_path: Path to FITS validation report (for dimensions cache).
        output_manifest_path: Path to output unified dataset_manifest.csv.
        splits_dir: Optional directory to save separate split manifests.
        train_ratio: Fraction for training split (0.70).
        val_ratio: Fraction for validation split (0.15).
        test_ratio: Fraction for test split (0.15).
        random_state: Random state for deterministic permutation (42).
        stratify: Balance positive/negative candidate ratios across splits.
        verify: Run full integrity verification before returning.
        base_dir: Root directory for relative file paths.

    Returns:
        Tuple of (combined_manifest_df, split_summary_dict).
    """
    print(f"Loading positive candidate records from {positive_manifest_path}...")
    pos_df = load_positive_records(
        positive_manifest_path=positive_manifest_path,
        fits_validation_path=fits_validation_path,
        base_dir=base_dir,
    )

    print(f"Loading negative candidate records from {negative_download_manifest_path}...")
    neg_df = load_negative_records(
        negative_download_manifest_path=negative_download_manifest_path,
        negative_catalog_path=negative_catalog_path,
        base_dir=base_dir,
    )

    # Combine into unified dataset DataFrame
    combined_df = pd.concat([pos_df, neg_df], ignore_index=True)

    # Enforce standard column ordering
    core_columns = [
        "candidate_id",
        "label",
        "filter",
        "image_path",
        "ra",
        "dec",
        "tract",
        "dimensions",
        "source",
        "label_source",
        "is_candidate_negative",
        "negative_caveat",
        "grade",
        "morphology_type",
        "discovery",
        "reference",
        "min_sep_sugohi_arcsec",
        "closest_sugohi_name",
        "closest_sugohi_grade",
    ]
    all_cols = [c for c in core_columns if c in combined_df.columns] + [
        c for c in combined_df.columns if c not in core_columns
    ]
    combined_df = combined_df[all_cols]

    # Generate candidate-level splits
    print(f"Generating reproducible candidate-level splits ({train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}, seed={random_state})...")
    manifest_with_splits = generate_candidate_splits(
        combined_df,
        candidate_col="candidate_id",
        label_col="label",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
        stratify=stratify,
    )

    # Reorder columns so 'split' follows dimensions
    cols = list(manifest_with_splits.columns)
    if "split" in cols:
        cols.remove("split")
        dim_idx = cols.index("dimensions") if "dimensions" in cols else 7
        cols.insert(dim_idx + 1, "split")
        manifest_with_splits = manifest_with_splits[cols]

    # Run verification if requested
    if verify:
        print("Verifying manifest integrity, file existence, and split isolation...")
        report = verify_manifest_integrity(
            manifest_with_splits,
            base_dir=base_dir,
            check_files_exist=True,
            raise_on_error=True,
        )
        print("Integrity verification passed successfully.")

    # Compute and report split summary metrics
    summary = compute_split_summary(manifest_with_splits)
    summary_table = format_split_summary_table(summary)
    print("\n" + summary_table + "\n")

    # Document candidate negative caveat
    caveat_doc = (
        f"[ASTRONOMICAL CAVEAT]\n"
        f"Catalogue-selected negatives ({summary['by_candidate']['total']['negative']} candidates, "
        f"{summary['by_image']['total']['negative']} cutouts) are HSC-SSP field galaxies selected via\n"
        f"spatial cross-matching and minimum separation criteria (SuGOHI excluded).\n"
        f"They are candidate negatives, NOT confirmed non-lenses.\n"
    )
    print(caveat_doc)

    # Save to primary destination
    out_path = Path(output_manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_with_splits.to_csv(out_path, index=False)
    print(f"Saved unified dataset manifest ({len(manifest_with_splits)} rows) to: {out_path}")

    # Optionally save split subsets
    if splits_dir:
        sp_dir = Path(splits_dir)
        sp_dir.mkdir(parents=True, exist_ok=True)
        for sp in ["train", "val", "test"]:
            sp_df = manifest_with_splits[manifest_with_splits["split"] == sp]
            sp_path = sp_dir / f"{sp}_manifest.csv"
            sp_df.to_csv(sp_path, index=False)
            print(f"Saved {sp} manifest ({len(sp_df)} rows) to: {sp_path}")

        # Save unique candidate split mapping
        cand_sp = (
            manifest_with_splits.groupby("candidate_id")
            .agg({
                "label": "first",
                "split": "first",
                "tract": "first",
                "ra": "first",
                "dec": "first",
                "source": "first",
                "is_candidate_negative": "first",
            })
            .reset_index()
        )
        cand_sp_path = sp_dir / "candidate_splits.csv"
        cand_sp.to_csv(cand_sp_path, index=False)
        print(f"Saved unique candidate split table ({len(cand_sp)} candidates) to: {cand_sp_path}")

    return manifest_with_splits, summary


def main():
    parser = argparse.ArgumentParser(
        description="Build unified strong lens dataset manifest and candidate-level splits"
    )
    parser.add_argument(
        "--pos-manifest",
        type=str,
        default="data/manifests/positive_manifest.csv",
        help="Path to positive candidate manifest",
    )
    parser.add_argument(
        "--neg-manifest",
        type=str,
        default="data/manifests/negative_download_manifest.csv",
        help="Path to negative cutout download manifest",
    )
    parser.add_argument(
        "--neg-catalog",
        type=str,
        default="data/manifests/pilot_negatives_crossmatched.csv",
        help="Path to crossmatched negative catalogue metadata",
    )
    parser.add_argument(
        "--fits-validation",
        type=str,
        default="data/manifests/fits_validation.csv",
        help="Path to FITS validation CSV",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/manifests/dataset_manifest.csv",
        help="Path to output unified dataset manifest",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default="data/manifests/splits",
        help="Directory to export individual split manifests (set empty to skip)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Train split ratio (default: 0.70)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Validation split ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="Test split ratio (default: 0.15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for reproducible permutation (default: 42)",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable class stratification across splits",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip integrity and file existence verification",
    )
    args = parser.parse_args()

    splits_d = args.splits_dir.strip() if args.splits_dir else None

    build_dataset_manifest(
        positive_manifest_path=args.pos_manifest,
        negative_download_manifest_path=args.neg_manifest,
        negative_catalog_path=args.neg_catalog,
        fits_validation_path=args.fits_validation,
        output_manifest_path=args.out,
        splits_dir=splits_d,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.seed,
        stratify=not args.no_stratify,
        verify=not args.skip_verify,
    )


if __name__ == "__main__":
    main()
