"""HSC PDR3 negative galaxy cutout downloader and validator.

Downloads 5-band (HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y) coadd FITS cutouts for ordinary-galaxy
candidate negatives from the HSC PDR3 DAS service using:
  data-access-tools/pdr3/downloadCutout/downloadCutout.py

Key requirements:
1. Reads candidate coordinates, tracts, and object IDs from data/manifests/pilot_negatives_crossmatched.csv.
2. Downloads all 5 broad optical filters: HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y.
3. Uses --rerun=pdr3_wide, --type=coadd, --image=true, --variance=true, --mask=false,
   --sw=0.0028, and --sh=0.0028 (expected cutout dimensions: 121x121 pixels).
4. Saves outputs only under data/images/negative/ using deterministic filenames:
   negative_<object_id>_<filter>.fits (strictly avoiding '.fits.fits').
5. Downloads to an isolated temporary directory and moves outputs only after Astropy validation.
6. Supports --limit, --resume (default: skip valid existing FITS), and --dry-run.
7. Uses a shared semaphore and --max-connections=1 to avoid overloading the HSC server.
8. Validates each downloaded FITS with Astropy (2D science array, 121x121 dimensions, finite pixels, non-zero variance).
9. Writes a comprehensive download manifest CSV tracking object ID, coordinates, filter, output path,
   dimensions, status, and error message.
"""

import argparse
import getpass
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from astropy.io import fits

from src.data.query_hsc_cas import get_configured_credentials, validate_credentials

# Broad optical filters in HSC-SSP PDR3
HSC_OPTICAL_FILTERS: List[str] = ["HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y"]
MIN_CUTOUT_DIM: int = 120
MAX_CUTOUT_DIM: int = 122
EXPECTED_CUTOUT_SHAPE: Tuple[int, int] = (121, 121)
DEFAULT_DOWNLOAD_SCRIPT: Path = Path("data-access-tools/pdr3/downloadCutout/downloadCutout.py")


def resolve_credentials(
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
    allow_prompt: bool = True,
) -> Tuple[str, str]:
    """Resolve HSC credentials from CLI, environment, ~/.netrc, .env, or secure interactive prompt.

    Reuses get_configured_credentials() for non-interactive sources.
    If username or password is missing and allow_prompt is True, securely prompts
    interactively using builtins.input / getpass.getpass, matching downloadCutout.py.

    Never prints, logs, or discloses passwords.
    """
    user, password = get_configured_credentials(username=username, password_env=password_env)

    if not user:
        if allow_prompt:
            try:
                user = input("username? ").strip()
            except (EOFError, KeyboardInterrupt):
                user = None
        if not user:
            raise ValueError(
                "HSC username is required. Provide it via --user, HSC_USER environment variable, "
                "~/.netrc, or the interactive prompt."
            )

    if not password:
        if allow_prompt:
            try:
                password = getpass.getpass(prompt="password? ")
            except (EOFError, KeyboardInterrupt):
                password = None
        if not password:
            raise ValueError(
                f"HSC password is required for user '{user}'. Set {password_env} environment variable, "
                "configure ~/.netrc securely, or enter it at the interactive prompt."
            )

    return user, password


def normalize_filter_name(filter_name: str) -> str:
    """Normalize filter name to canonical HSC format (e.g. 'G' or 'HSC-G' -> 'HSC-G')."""
    filt = str(filter_name).strip()
    while filt.lower().endswith(".fits"):
        filt = filt[:-5].strip()
    filt_upper = filt.upper()
    if filt_upper in ("G", "R", "I", "Z", "Y"):
        return f"HSC-{filt_upper}"
    if filt_upper.startswith("HSC-"):
        parts = filt_upper.split("-", 1)
        return f"HSC-{parts[1].upper()}"
    return filt_upper


def get_negative_fits_filename(object_id: Union[int, str], filter_name: str) -> str:
    """Generate deterministic filename for negative cutout.

    Example: negative_40576377111447944_HSC-G.fits
    Guarantees exactly one '.fits' extension (avoids '.fits.fits').
    """
    canon_filter = normalize_filter_name(filter_name)
    base = f"negative_{object_id}_{canon_filter}"
    while base.lower().endswith(".fits"):
        base = base[:-5]
    return f"{base}.fits"


def validate_downloaded_fits(
    filepath: Union[str, Path],
    min_dim: int = MIN_CUTOUT_DIM,
    max_dim: int = MAX_CUTOUT_DIM,
    expected_shape: Optional[Tuple[int, int]] = None,
    min_finite_fraction: float = 0.95,
) -> Tuple[bool, Optional[Tuple[int, int]], str]:
    """Validate downloaded FITS cutout using Astropy.

    Checks:
    1. File exists, is readable, and is non-empty (>0 bytes).
    2. Contains a valid 2D science image array in HDU data.
    3. Science array dimensions are each between min_dim and max_dim (inclusive: 120-122 px),
       or match expected_shape if explicitly specified. Does not crop or resize.
    4. Array is non-empty and has finite pixel fraction >= min_finite_fraction.
    5. Pixels are not all zero and variance is non-zero.

    Returns:
        (is_valid: bool, dimensions: Optional[Tuple[int, int]], error_message: str)
    """
    path = Path(filepath)
    if not path.exists():
        return False, None, "File does not exist."

    if path.stat().st_size == 0:
        return False, None, "File is empty (0 bytes)."

    try:
        with fits.open(path) as hdul:
            if len(hdul) == 0:
                return False, None, "FITS file has no HDUs."

            sci_data: Optional[np.ndarray] = None
            for hdu in hdul:
                exttype = hdu.header.get("EXTTYPE", "").upper()
                if exttype == "IMAGE" and hdu.data is not None and hdu.data.ndim == 2:
                    sci_data = np.asarray(hdu.data, dtype=float)
                    break
                if sci_data is None and hdu.data is not None and hdu.data.ndim == 2:
                    sci_data = np.asarray(hdu.data, dtype=float)

            if sci_data is None:
                return False, None, "No 2D science image array found in HDUs."

            actual_shape = (int(sci_data.shape[0]), int(sci_data.shape[1]))

            if expected_shape is not None:
                if actual_shape != expected_shape:
                    return False, actual_shape, f"Dimension mismatch: expected {expected_shape}, got {actual_shape}."
            else:
                if not (min_dim <= actual_shape[0] <= max_dim and min_dim <= actual_shape[1] <= max_dim):
                    return (
                        False,
                        actual_shape,
                        f"Dimension out of acceptable range [{min_dim}, {max_dim}]: got {actual_shape}.",
                    )

            if sci_data.size == 0:
                return False, actual_shape, "Image array has zero pixels."

            finite_mask = np.isfinite(sci_data)
            finite_count = int(np.sum(finite_mask))
            finite_fraction = finite_count / sci_data.size

            if finite_fraction < min_finite_fraction:
                return (
                    False,
                    actual_shape,
                    f"Insufficient finite pixels: {finite_fraction:.4f} < {min_finite_fraction}.",
                )

            if finite_count > 0:
                valid_vals = sci_data[finite_mask]
                if np.all(valid_vals == 0.0):
                    return False, actual_shape, "All finite pixels are zero."
                if float(np.std(valid_vals)) == 0.0:
                    return False, actual_shape, "Zero-variance flat image data."
            else:
                return False, actual_shape, "No finite pixels in image."

            return True, actual_shape, ""

    except Exception as exc:
        return False, None, f"Astropy read error: {type(exc).__name__}: {exc}"


def download_cutouts_for_object(
    object_id: Union[int, str],
    ra: float,
    dec: float,
    tract: Optional[int],
    output_dir: Path,
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
    password: Optional[str] = None,
    semaphore_path: str = "",
    sw: float = 0.0028,
    sh: float = 0.0028,
    rerun: str = "pdr3_wide",
    download_script: Optional[Path] = None,
    resume: bool = True,
    dry_run: bool = False,
    timeout: int = 180,
) -> List[Dict[str, Union[str, int, float]]]:
    """Process cutout retrieval for a single candidate object across all 5 bands.

    Handles resume/skip checking, dry-run reporting, temporary directory download,
    per-file Astropy validation, and atomic moving to output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Union[str, int, float]]] = []

    # Check existing valid files for resume
    needed_filters: List[str] = []
    for filt in HSC_OPTICAL_FILTERS:
        dest_filename = get_negative_fits_filename(object_id, filt)
        dest_path = output_dir / dest_filename
        if resume and dest_path.exists():
            is_valid, dims, err = validate_downloaded_fits(dest_path)
            if is_valid:
                results.append({
                    "object_id": object_id,
                    "ra": ra,
                    "dec": dec,
                    "tract": tract if tract is not None and not pd.isna(tract) else "",
                    "filter": filt,
                    "output_path": str(dest_path),
                    "dimensions": f"{dims[0]}x{dims[1]}" if dims else "",
                    "status": "skipped_existing",
                    "error_message": "",
                })
                continue
        needed_filters.append(filt)

    if not needed_filters:
        # All 5 filters already exist and are valid
        return results

    if dry_run:
        for filt in needed_filters:
            dest_filename = get_negative_fits_filename(object_id, filt)
            dest_path = output_dir / dest_filename
            results.append({
                "object_id": object_id,
                "ra": ra,
                "dec": dec,
                "tract": tract if tract is not None and not pd.isna(tract) else "",
                "filter": filt,
                "output_path": str(dest_path),
                "dimensions": f"{EXPECTED_CUTOUT_SHAPE[0]}x{EXPECTED_CUTOUT_SHAPE[1]}",
                "status": "dry_run",
                "error_message": "",
            })
        return results

    # Live download execution: use an isolated temporary directory
    if download_script is None:
        download_script = DEFAULT_DOWNLOAD_SCRIPT
    if not download_script.exists():
        err_msg = f"Downloader script not found at {download_script}"
        for filt in needed_filters:
            dest_path = output_dir / get_negative_fits_filename(object_id, filt)
            results.append({
                "object_id": object_id,
                "ra": ra,
                "dec": dec,
                "tract": tract if tract is not None and not pd.isna(tract) else "",
                "filter": filt,
                "output_path": str(dest_path),
                "dimensions": "",
                "status": "failed",
                "error_message": err_msg,
            })
        return results

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        filter_list_file = tmp_dir / "filter_list.txt"
        with open(filter_list_file, "w", encoding="utf-8") as f:
            f.write("#? filter\n" + "\n".join(needed_filters) + "\n")

        cmd = [
            sys.executable,
            str(download_script.resolve()),
            f"--ra={ra}",
            f"--dec={dec}",
            f"--sw={sw}",
            f"--sh={sh}",
            f"--rerun={rerun}",
            "--type=coadd",
            "--image=true",
            "--variance=true",
            "--mask=false",
            f"--list={filter_list_file}",
            "--name=temp_{filter}",
            "--max-connections=1",
        ]
        if username:
            cmd.append(f"--user={username}")
        if password_env:
            cmd.append(f"--password-env={password_env}")
        if semaphore_path:
            cmd.append(f"--semaphore={semaphore_path}")
        if tract is not None and not pd.isna(tract):
            cmd.append(f"--tract={int(tract)}")

        env = os.environ.copy()
        if password:
            env[password_env] = password
        if username:
            env["HSC_USER"] = username

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_dir),
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )
            download_success = proc.returncode == 0
            download_err = proc.stderr.strip() if proc.stderr else proc.stdout.strip()
        except subprocess.TimeoutExpired:
            download_success = False
            download_err = f"downloadCutout.py timed out after {timeout}s"
        except Exception as exc:
            download_success = False
            download_err = f"Process launch error: {type(exc).__name__}: {exc}"

        if not download_success:
            for filt in needed_filters:
                dest_path = output_dir / get_negative_fits_filename(object_id, filt)
                results.append({
                    "object_id": object_id,
                    "ra": ra,
                    "dec": dec,
                    "tract": tract if tract is not None and not pd.isna(tract) else "",
                    "filter": filt,
                    "output_path": str(dest_path),
                    "dimensions": "",
                    "status": "failed",
                    "error_message": f"Download failed: {download_err}",
                })
            return results

        # Validate downloaded FITS files in temp directory
        for filt in needed_filters:
            dest_filename = get_negative_fits_filename(object_id, filt)
            dest_path = output_dir / dest_filename

            # Find matching file in temp directory
            expected_tmp = tmp_dir / f"temp_{filt}.fits"
            if not expected_tmp.exists():
                if (tmp_dir / dest_filename).exists():
                    expected_tmp = tmp_dir / dest_filename
                else:
                    candidates = list(tmp_dir.glob(f"*{filt}*.fits"))
                    if not candidates:
                        candidates = list(tmp_dir.glob(f"*{filt.replace('HSC-', '')}*.fits"))
                    if candidates:
                        expected_tmp = candidates[0]

            if not expected_tmp.exists():
                results.append({
                    "object_id": object_id,
                    "ra": ra,
                    "dec": dec,
                    "tract": tract if tract is not None and not pd.isna(tract) else "",
                    "filter": filt,
                    "output_path": str(dest_path),
                    "dimensions": "",
                    "status": "failed",
                    "error_message": f"Expected cutout file {expected_tmp.name} not found in download output.",
                })
                continue

            # Astropy validation before copying
            is_valid, dims, val_err = validate_downloaded_fits(expected_tmp)
            if not is_valid:
                results.append({
                    "object_id": object_id,
                    "ra": ra,
                    "dec": dec,
                    "tract": tract if tract is not None and not pd.isna(tract) else "",
                    "filter": filt,
                    "output_path": str(dest_path),
                    "dimensions": f"{dims[0]}x{dims[1]}" if dims else "",
                    "status": "failed",
                    "error_message": f"FITS validation failed: {val_err}",
                })
                continue

            # Atomically move verified FITS file to destination
            shutil.move(str(expected_tmp), str(dest_path))
            results.append({
                "object_id": object_id,
                "ra": ra,
                "dec": dec,
                "tract": tract if tract is not None and not pd.isna(tract) else "",
                "filter": filt,
                "output_path": str(dest_path),
                "dimensions": f"{dims[0]}x{dims[1]}" if dims else "",
                "status": "downloaded",
                "error_message": "",
            })

    return results


def download_negative_cutouts(
    input_csv: Union[str, Path] = Path("data/manifests/pilot_negatives_crossmatched.csv"),
    output_dir: Union[str, Path] = Path("data/images/negative"),
    manifest_out: Union[str, Path] = Path("data/manifests/negative_download_manifest.csv"),
    limit: int = 0,
    resume: bool = True,
    dry_run: bool = False,
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
    semaphore_path: str = "",
    sw: float = 0.0028,
    sh: float = 0.0028,
    rerun: str = "pdr3_wide",
    download_script: Optional[Path] = None,
    allow_prompt: bool = True,
) -> pd.DataFrame:
    """Download and validate negative cutouts for catalogue candidates."""
    in_path = Path(input_csv)
    if not in_path.exists():
        raise FileNotFoundError(f"Input catalogue manifest not found: {in_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    df_candidates = pd.read_csv(in_path)
    df_candidates = df_candidates.rename(columns={c: c.strip().lstrip("# ") for c in df_candidates.columns})

    required_cols = ["object_id", "ra", "dec"]
    for col in required_cols:
        if col not in df_candidates.columns:
            raise KeyError(f"Required column '{col}' missing from {in_path}")

    if "is_candidate_negative" in df_candidates.columns:
        mask = df_candidates["is_candidate_negative"].astype(str).str.lower().isin(["true", "1"])
        if mask.any():
            df_candidates = df_candidates[mask]

    total_candidates = len(df_candidates)
    if limit > 0:
        df_candidates = df_candidates.iloc[:limit]
        print(f"Limiting download to first {limit} of {total_candidates} candidates.")
    else:
        print(f"Processing all {total_candidates} candidates.")

    # Credentials resolution (only mandatory when dry_run is False)
    user = username
    password = None
    if not dry_run:
        if download_script is None or download_script == DEFAULT_DOWNLOAD_SCRIPT:
            user, password = resolve_credentials(
                username=username,
                password_env=password_env,
                allow_prompt=allow_prompt,
            )
        else:
            # Mock downloader in tests: resolve credentials without prompting if available
            user, password = get_configured_credentials(username=username, password_env=password_env)
            if not user:
                user = username or "test_user"

    sem_path = semaphore_path
    if not sem_path and not dry_run:
        user_str = user if user else getpass.getuser()
        sem_path = f"/tmp/{user_str}-downloadCutout.semaphore"

    manifest_rows: List[Dict[str, Union[str, int, float]]] = []

    for idx, (_, row) in enumerate(df_candidates.iterrows(), start=1):
        obj_id = row["object_id"]
        ra = float(row["ra"])
        dec = float(row["dec"])
        tract = int(row["tract"]) if "tract" in row and not pd.isna(row["tract"]) else None

        mode_str = "[DRY-RUN] " if dry_run else ""
        print(f"{mode_str}[{idx}/{len(df_candidates)}] Candidate object_id={obj_id} (RA={ra:.5f}, Dec={dec:+.5f}, tract={tract})")

        obj_results = download_cutouts_for_object(
            object_id=obj_id,
            ra=ra,
            dec=dec,
            tract=tract,
            output_dir=out_dir,
            username=user,
            password=password,
            password_env=password_env,
            semaphore_path=sem_path,
            sw=sw,
            sh=sh,
            rerun=rerun,
            download_script=download_script,
            resume=resume,
            dry_run=dry_run,
        )
        manifest_rows.extend(obj_results)

    df_manifest = pd.DataFrame(manifest_rows)

    # If resume is active and a previous manifest exists, merge records
    if resume and manifest_path.exists() and not dry_run:
        try:
            df_old = pd.read_csv(manifest_path)
            df_manifest = pd.concat([df_old, df_manifest], ignore_index=True)
            df_manifest = df_manifest.drop_duplicates(subset=["object_id", "filter"], keep="last")
        except Exception:
            pass

    df_manifest.to_csv(manifest_path, index=False)
    print(f"\nUpdated download manifest saved to: {manifest_path}")

    # Summary report
    status_counts = df_manifest["status"].value_counts().to_dict()
    print("Download Summary:")
    for status, count in status_counts.items():
        print(f"  {status}: {count} filter cutouts")

    return df_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Download 5-band HSC PDR3 negative galaxy cutouts")
    parser.add_argument(
        "--input-csv",
        type=str,
        default="data/manifests/pilot_negatives_crossmatched.csv",
        help="Path to crossmatched negative catalogue CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/images/negative",
        help="Target directory for negative cutouts",
    )
    parser.add_argument(
        "--manifest-out",
        type=str,
        default="data/manifests/negative_download_manifest.csv",
        help="Output path for download manifest CSV",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of candidates to process (0 = all)",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Skip downloading candidate cutouts that already exist and pass validation (default)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Do not skip existing files; attempt re-download",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate the download without making network requests",
    )
    parser.add_argument(
        "--user",
        type=str,
        default="",
        help="HSC account username (defaults to HSC_USER / ~/.netrc)",
    )
    parser.add_argument(
        "--password-env",
        type=str,
        default="HSC_SSP_CAS_PASSWORD",
        help="Environment variable name for password",
    )
    parser.add_argument(
        "--semaphore",
        type=str,
        default="",
        help="Path to shared semaphore lock file",
    )
    parser.add_argument(
        "--sw",
        type=float,
        default=0.0028,
        help="Cutout semi-width in degrees (default: 0.0028 -> 121 px)",
    )
    parser.add_argument(
        "--sh",
        type=float,
        default=0.0028,
        help="Cutout semi-height in degrees (default: 0.0028 -> 121 px)",
    )
    parser.add_argument(
        "--rerun",
        type=str,
        default="pdr3_wide",
        help="HSC data release rerun (default: pdr3_wide)",
    )
    parser.add_argument(
        "--no-prompt",
        dest="allow_prompt",
        action="store_false",
        default=True,
        help="Disable interactive prompt when credentials are missing",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    download_negative_cutouts(
        input_csv=Path(args.input_csv),
        output_dir=Path(args.output_dir),
        manifest_out=Path(args.manifest_out),
        limit=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
        username=args.user if args.user else None,
        password_env=args.password_env,
        semaphore_path=args.semaphore,
        sw=args.sw,
        sh=args.sh,
        rerun=args.rerun,
        allow_prompt=args.allow_prompt,
    )


if __name__ == "__main__":
    main()
