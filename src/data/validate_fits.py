"""FITS image validation module using Astropy.

Validates project FITS cutouts for:
- File readability and header integrity
- Science image dimensionality (2D)
- Finite-pixel fraction (no NaN/Inf corruption)
- Empty or invalid data (all zeros, zero variance)
- Available filter metadata (FILTER / FILTER01 cards)

Validation results are recorded to data/manifests/fits_validation.csv.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from astropy.io import fits


def validate_single_fits(
    filepath: Union[str, Path],
    min_finite_fraction: float = 0.95,
    expected_bands: Optional[List[str]] = None,
) -> Dict[str, Union[str, int, float, bool]]:
    """Validate a single FITS file using Astropy.

    Args:
        filepath: Path to the FITS file.
        min_finite_fraction: Minimum required fraction of finite (non-NaN/Inf) pixels.
        expected_bands: Optional list of acceptable filter names.

    Returns:
        Dictionary containing validation metrics, status, and failure reasons.
    """
    path = Path(filepath)
    rel_path = str(path)
    result: Dict[str, Union[str, int, float, bool]] = {
        "filepath": rel_path,
        "filename": path.name,
        "readable": False,
        "is_valid": False,
        "ndim": 0,
        "naxis1": 0,
        "naxis2": 0,
        "total_pixels": 0,
        "finite_pixels": 0,
        "finite_fraction": 0.0,
        "min_val": np.nan,
        "max_val": np.nan,
        "mean_val": np.nan,
        "std_val": np.nan,
        "filter_header": "",
        "failure_reasons": "",
    }

    if not path.exists():
        result["failure_reasons"] = "file_not_found"
        return result

    failures: List[str] = []

    try:
        with fits.open(path) as hdul:
            result["readable"] = True

            # Extract filter metadata from headers
            primary_hdr = hdul[0].header if len(hdul) > 0 else {}
            filter_name = (
                primary_hdr.get("FILTER")
                or primary_hdr.get("FILTER01")
                or primary_hdr.get("FILTER02")
                or ""
            )

            # Search HDUs for the 2D science image
            sci_data: Optional[np.ndarray] = None
            sci_hdr = None
            for hdu in hdul:
                exttype = hdu.header.get("EXTTYPE", "").upper()
                if exttype == "IMAGE" and hdu.data is not None and hdu.data.ndim == 2:
                    sci_data = np.asarray(hdu.data, dtype=float)
                    sci_hdr = hdu.header
                    break
                if sci_data is None and hdu.data is not None and hdu.data.ndim == 2:
                    sci_data = np.asarray(hdu.data, dtype=float)
                    sci_hdr = hdu.header

            if sci_hdr is not None and not filter_name:
                filter_name = (
                    sci_hdr.get("FILTER")
                    or sci_hdr.get("FILTER01")
                    or sci_hdr.get("FILTER02")
                    or ""
                )

            result["filter_header"] = str(filter_name).strip()
            if not result["filter_header"]:
                failures.append("missing_filter_header")

            if sci_data is None:
                failures.append("no_2d_science_image")
                result["failure_reasons"] = "; ".join(failures)
                return result

            # Validate dimensions
            result["ndim"] = sci_data.ndim
            result["naxis2"], result["naxis1"] = sci_data.shape
            total_pix = sci_data.size
            result["total_pixels"] = total_pix

            if result["naxis1"] <= 0 or result["naxis2"] <= 0:
                failures.append("invalid_dimensions")

            if total_pix == 0:
                failures.append("empty_image_data")
                result["failure_reasons"] = "; ".join(failures)
                return result

            # Validate finite-pixel fraction
            finite_mask = np.isfinite(sci_data)
            finite_count = int(np.sum(finite_mask))
            finite_frac = float(finite_count / total_pix) if total_pix > 0 else 0.0

            result["finite_pixels"] = finite_count
            result["finite_fraction"] = round(finite_frac, 6)

            if finite_frac < min_finite_fraction:
                failures.append(f"low_finite_fraction_{finite_frac:.4f}")

            if finite_count > 0:
                valid_vals = sci_data[finite_mask]
                result["min_val"] = float(np.min(valid_vals))
                result["max_val"] = float(np.max(valid_vals))
                result["mean_val"] = float(np.mean(valid_vals))
                result["std_val"] = float(np.std(valid_vals))

                # Check for all-zeros or degenerate zero-variance data
                if np.all(valid_vals == 0.0):
                    failures.append("all_pixels_zero")
                elif result["std_val"] == 0.0:
                    failures.append("zero_variance_flat_data")
            else:
                failures.append("no_finite_pixels")

    except Exception as exc:
        failures.append(f"read_error: {type(exc).__name__}: {exc}")

    result["is_valid"] = len(failures) == 0
    result["failure_reasons"] = "; ".join(failures) if failures else "NONE"
    return result


def validate_fits_directory(
    directory: Union[str, Path] = Path("data/images/positive"),
    output_csv: Optional[Union[str, Path]] = Path("data/manifests/fits_validation.csv"),
    pattern: str = "*.fits",
    min_finite_fraction: float = 0.95,
) -> pd.DataFrame:
    """Validate all FITS files in a directory and write results to CSV.

    Args:
        directory: Directory containing FITS files.
        output_csv: Path to output CSV file (optional).
        pattern: Glob pattern to select files.
        min_finite_fraction: Minimum required fraction of finite pixels.

    Returns:
        DataFrame with validation metrics for all inspected files.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    files = sorted(dir_path.glob(pattern))
    print(f"Validating {len(files)} FITS files in {dir_path} matching '{pattern}'...")

    results: List[Dict[str, Union[str, int, float, bool]]] = []
    failures_found: List[Dict[str, Union[str, int, float, bool]]] = []

    for p in files:
        res = validate_single_fits(p, min_finite_fraction=min_finite_fraction)
        results.append(res)
        if not res["is_valid"]:
            failures_found.append(res)
            print(f"[FAIL] {res['filename']}: {res['failure_reasons']}", file=sys.stderr)

    df = pd.DataFrame(results)

    if output_csv is not None:
        out_p = Path(output_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
        print(f"Wrote FITS validation report ({len(df)} files) to {out_p}")

    valid_count = int(df["is_valid"].sum()) if not df.empty else 0
    invalid_count = len(df) - valid_count
    print(f"Validation summary: {valid_count} valid, {invalid_count} invalid out of {len(df)} total files.")

    if failures_found:
        print(f"\nWARNING: {len(failures_found)} FITS files failed validation!", file=sys.stderr)
        for fail in failures_found:
            print(f"  - {fail['filename']}: {fail['failure_reasons']}", file=sys.stderr)
    else:
        print("All examined FITS files passed validation with zero defects.")

    return df


def main():
    parser = argparse.ArgumentParser(description="Validate astronomical FITS cutouts using Astropy")
    parser.add_argument("--dir", type=str, default="data/images/positive", help="Directory of FITS images")
    parser.add_argument("--out", type=str, default="data/manifests/fits_validation.csv", help="Output CSV path")
    parser.add_argument("--pattern", type=str, default="*.fits", help="Filename pattern to match")
    parser.add_argument("--min-finite", type=float, default=0.95, help="Minimum finite pixel fraction")
    args = parser.parse_args()

    df = validate_fits_directory(
        directory=args.dir,
        output_csv=args.out,
        pattern=args.pattern,
        min_finite_fraction=args.min_finite,
    )

    invalid_count = len(df) - int(df["is_valid"].sum())
    if invalid_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
