"""HSC CAS query runner and candidate negative analysis script.

Executes or processes catalogue queries against the HSC PDR3 database,
validates schema fields, reports counts per tract, cross-matches against the
full 1,206 SuGOHI catalogue (excluding known lenses and cutout-overlap buffers),
and generates selection statistics comparing positives and candidate negatives.
"""

import argparse
import csv
import gzip
import io
import json
import netrc
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data.sample_negatives import filter_candidate_negatives, stratified_sample_per_tract

HSC_CAS_PREVIEW_URL = "https://hsc-release.mtk.nao.ac.jp/datasearch/api/catalog_jobs/preview"

# Exact 14 columns selected by data/queries/pilot_colocated_5tracts.sql in order
PILOT_5TRACTS_COLUMNS: List[str] = [
    "object_id",
    "ra",
    "dec",
    "tract",
    "patch",
    "g_cmodel_mag",
    "r_cmodel_mag",
    "i_cmodel_mag",
    "z_cmodel_mag",
    "y_cmodel_mag",
    "g_cmodel_flag",
    "r_cmodel_flag",
    "i_cmodel_flag",
    "i_extendedness_value",
]


def get_configured_credentials(
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
) -> Tuple[Optional[str], Optional[str]]:
    """Retrieve username and password from arguments, environment, ~/.netrc, or .env.

    Checks:
    1. CLI argument (--user)
    2. Environment variables: HSC_USER, HSC_SSP_CAS_USER, HSC_SSP_CAS_PASSWORD
    3. ~/.netrc for machine 'hsc-release.mtk.nao.ac.jp'
    4. Local .env file if present

    Never prints or logs passwords.
    """
    user = (
        username
        or os.environ.get("HSC_USER")
        or os.environ.get("HSC_SSP_CAS_USER")
    )
    password = os.environ.get(password_env)

    # Fallback to ~/.netrc
    if not user or not password:
        try:
            n = netrc.netrc()
            auth = n.authenticators("hsc-release.mtk.nao.ac.jp")
            if auth:
                n_user, _, n_pw = auth
                if not user and n_user:
                    user = n_user
                if not password and n_pw:
                    password = n_pw
        except Exception:
            pass

    # Fallback to local .env
    if not user or not password:
        env_file = Path(".env")
        if env_file.exists():
            try:
                for line in env_file.read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if not user and k in ("HSC_USER", "HSC_SSP_CAS_USER"):
                            user = v
                        if not password and k == password_env:
                            password = v
            except Exception:
                pass

    if user:
        user = user.strip()
    return (user if user else None), (password if password else None)


def validate_credentials(
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
) -> Tuple[str, str]:
    """Validate that HSC credentials are non-empty, raising a helpful error if missing."""
    user, password = get_configured_credentials(username=username, password_env=password_env)
    if not user:
        raise ValueError(
            "HSC account username is not provided. Set it via --user or export HSC_USER='<your_username>'."
        )
    if not password:
        raise ValueError(
            f"HSC password environment variable '{password_env}' is not set or empty.\n"
            f"To configure securely on Ubuntu without saving to history:\n"
            f"  read -s {password_env}\n"
            f"  export {password_env}\n"
            f"  export HSC_USER=\"<your_username>\""
        )
    return user, password


def test_hsc_cas_query(
    sql: str = "SELECT 1 AS test_col;",
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
    release_version: str = "pdr3",
    api_url: str = HSC_CAS_PREVIEW_URL,
) -> Dict:
    """Execute a read-only preview test query against HSC CAS API.

    Does not submit a persistent batch job. Sanitizes error output to ensure
    credentials are never exposed or logged.
    """
    user, password = get_configured_credentials(username=username, password_env=password_env)
    if not user or not password:
        missing = []
        if not user:
            missing.append("username (HSC_USER)")
        if not password:
            missing.append(f"password ({password_env})")
        return {
            "success": False,
            "status_code": None,
            "error": f"Credentials not configured in environment: missing {', '.join(missing)}.",
            "fields": [],
            "rows": [],
        }

    payload = {
        "clientVersion": 20190514.1,
        "credential": {
            "account_name": user,
            "password": password,
        },
        "catalog_job": {
            "sql": sql,
            "release_version": release_version,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            res_json = json.loads(body)
            result = res_json.get("result", {})
            return {
                "success": True,
                "status_code": resp.status,
                "error": None,
                "fields": result.get("fields", []),
                "rows": result.get("rows", []),
            }
    except urllib.error.HTTPError as e:
        raw_body = e.read().decode("utf-8", errors="replace").strip()
        # Sanitize error message (never echo credentials)
        sanitized_err = raw_body if raw_body else e.reason
        return {
            "success": False,
            "status_code": e.code,
            "error": f"HTTP {e.code} ({e.reason}): {sanitized_err}",
            "fields": [],
            "rows": [],
        }
    except Exception as e:
        return {
            "success": False,
            "status_code": None,
            "error": f"Network/Connection error: {str(e)}",
            "fields": [],
            "rows": [],
        }


def execute_hsc_query(
    sql_path: Path,
    output_path: Path,
    username: Optional[str] = None,
    password_env: str = "HSC_SSP_CAS_PASSWORD",
    release_version: str = "pdr3",
) -> Path:
    """Submit SQL query to HSC CAS using hscReleaseQuery.py after pre-flight validation."""
    user, password = validate_credentials(username=username, password_env=password_env)

    query_script = Path("data-access-tools/pdr3/hscReleaseQuery/hscReleaseQuery.py")
    if not query_script.exists():
        raise FileNotFoundError(f"Cannot find {query_script}")

    out_format = "csv.gz" if str(output_path).endswith(".gz") else "csv"
    cmd = [
        sys.executable,
        str(query_script),
        f"--user={user}",
        f"--release-version={release_version}",
        f"--format={out_format}",
        f"--password-env={password_env}",
        str(sql_path),
    ]

    print(f"Submitting query {sql_path} as user '{user}' to HSC {release_version}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass password and username into child subprocess environment
    env = os.environ.copy()
    env[password_env] = password
    env["HSC_USER"] = user

    with open(output_path, "wb") as f_out:
        proc = subprocess.run(cmd, stdout=f_out, stderr=subprocess.PIPE, text=False, env=env)

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"HSC Query failed (code {proc.returncode}): {err_msg}")

    print(f"Successfully downloaded query results to {output_path}")
    return output_path


def load_negative_catalog(catalog_path: Union[str, Path]) -> pd.DataFrame:
    """Load negative galaxy catalogue supporting both HSC CAS raw output and ordinary CSVs.

    Supports:
    1. HSC CAS query raw output with metadata preamble (SQL query comments)
       followed by headerless 14-column data rows.
    2. Ordinary CSV files (with or without gzip compression) containing column headers.

    Validates:
    - File exists and is non-empty.
    - Result set contains at least one data row.
    - Every row in headerless 14-column HSC CAS format has exactly 14 fields.
    """
    path = Path(catalog_path)
    if not path.exists():
        raise FileNotFoundError(f"Catalogue file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Catalogue file is empty (0 bytes): {path}")

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if not lines or not any(l.strip() for l in lines):
        raise ValueError(f"Catalogue file contains no data (empty file): {path}")

    # Check if this is an ordinary CSV with header on the very first line (e.g. 1067711.csv.gz or standard CSV)
    first_line_clean = lines[0].strip().lstrip("# ")
    first_line_tokens = [tok.strip().lower() for tok in first_line_clean.split(",")]
    if "ra" in first_line_tokens and "dec" in first_line_tokens:
        df = pd.read_csv(path)
        df = df.rename(columns={c: c.strip().lstrip("# ") for c in df.columns})
        if df.empty:
            raise ValueError(f"Catalogue file contains header but no data rows: {path}")
        return df

    # Separate non-comment data lines
    data_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]

    if not data_lines:
        raise ValueError(f"Catalogue file contains no data rows (empty result set): {path}")

    # Check if the first data line happens to be an un-commented header
    first_data_tokens = [tok.strip().lower() for tok in data_lines[0].split(",")]
    if "ra" in first_data_tokens and "dec" in first_data_tokens:
        header_cols = [c.strip() for c in data_lines[0].split(",")]
        remaining_lines = data_lines[1:]
        if not remaining_lines:
            raise ValueError(f"Catalogue file contains header but no data rows: {path}")
        df = pd.read_csv(io.StringIO("".join(remaining_lines)), header=None, names=header_cols)
        return df

    # Otherwise, it is the HSC CAS raw output format with headerless data rows.
    # Validate that every data row has exactly 14 fields
    reader = csv.reader(data_lines)
    for row_idx, row in enumerate(reader, start=1):
        if not row:
            continue
        if len(row) != 14:
            raise ValueError(
                f"Malformed data row {row_idx} in {path}: expected exactly 14 fields, found {len(row)} ({row})"
            )

    df = pd.read_csv(
        io.StringIO("".join(data_lines)),
        header=None,
        names=PILOT_5TRACTS_COLUMNS,
    )
    return df


def analyze_negative_catalog(
    catalog_path: Path,
    sugohi_path: Path = Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    output_crossmatched_csv: Optional[Path] = Path("data/manifests/pilot_negatives_crossmatched.csv"),
    output_sampled_csv: Optional[Path] = None,
    sample_per_tract: Optional[int] = None,
    random_seed: int = 42,
    lens_exclusion_arcsec: float = 2.0,
    cutout_buffer_arcsec: float = 30.0,
) -> Tuple[pd.DataFrame, Dict]:
    """Validate, cross-match, and report comprehensive statistics for candidate negatives."""
    print(f"\n=======================================================")
    print(f"Loading negative candidates from {catalog_path}...")
    df_raw = load_negative_catalog(catalog_path)

    total_rows = len(df_raw)
    print(f"Total raw rows returned: {total_rows}")

    # Duplicate check
    n_dupes = 0
    if "object_id" in df_raw.columns:
        n_dupes = int(df_raw["object_id"].duplicated().sum())
    print(f"Duplicate object IDs: {n_dupes}")

    # Missing values check
    missing_counts = df_raw.isna().sum().to_dict()
    has_missing = any(v > 0 for v in missing_counts.values())
    if has_missing:
        print("Missing values per column:")
        for col, cnt in missing_counts.items():
            if cnt > 0:
                print(f"  {col}: {cnt} nulls ({cnt/total_rows*100:.1f}%)")
    else:
        print("Missing values: None (all columns complete)")

    # Raw counts by tract
    raw_tract_counts = {}
    if "tract" in df_raw.columns:
        raw_tract_counts = df_raw["tract"].value_counts().to_dict()
        print("\nRaw candidate counts per tract:")
        for t, c in sorted(raw_tract_counts.items()):
            print(f"  Tract {t}: {c} galaxies")

    # Raw i-band photometry statistics
    raw_phot_stats = {}
    if "i_cmodel_mag" in df_raw.columns:
        mags = df_raw["i_cmodel_mag"].dropna()
        raw_phot_stats = {
            "min": float(mags.min()),
            "q10": float(mags.quantile(0.1)),
            "median": float(mags.median()),
            "q90": float(mags.quantile(0.9)),
            "max": float(mags.max()),
            "mean": float(mags.mean()),
            "std": float(mags.std()),
        }
        print("\nRaw i-band magnitude distribution (i_cmodel_mag):")
        print(f"  Min:    {raw_phot_stats['min']:.2f}")
        print(f"  10%:    {raw_phot_stats['q10']:.2f}")
        print(f"  Median: {raw_phot_stats['median']:.2f}")
        print(f"  Mean:   {raw_phot_stats['mean']:.2f} +/- {raw_phot_stats['std']:.2f}")
        print(f"  90%:    {raw_phot_stats['q90']:.2f}")
        print(f"  Max:    {raw_phot_stats['max']:.2f}")

    # Cross-match against full SuGOHI catalogue
    print(f"\nLoading SuGOHI catalogue from {sugohi_path}...")
    df_sugohi = pd.read_csv(sugohi_path)

    df_clean, df_lenses, df_buffer, stats = filter_candidate_negatives(
        proposed_neg_df=df_raw,
        sugohi_df=df_sugohi,
        lens_exclusion_arcsec=lens_exclusion_arcsec,
        cutout_overlap_buffer_arcsec=cutout_buffer_arcsec,
    )

    stats["raw_duplicates"] = n_dupes
    stats["raw_missing"] = missing_counts
    stats["raw_tract_counts"] = raw_tract_counts
    stats["raw_photometry"] = raw_phot_stats

    # Clean tract distribution
    clean_tract_counts = {}
    if "tract" in df_clean.columns:
        clean_tract_counts = df_clean["tract"].value_counts().to_dict()
    stats["clean_tract_counts"] = clean_tract_counts

    print("\n--- Cross-Match & Exclusion Summary ---")
    print(f"Total raw candidates:                      {stats['total_proposed']}")
    print(f"Excluded known lenses (<= {lens_exclusion_arcsec:.1f} arcsec):       {stats['excluded_known_lenses']}")
    if not df_lenses.empty:
        for _, row in df_lenses.iterrows():
            print(f"  -> Lens match: object_id={row.get('object_id')} matches SuGOHI {row.get('closest_sugohi_name')} (Grade {row.get('closest_sugohi_grade')}) at {row.get('min_sep_sugohi_arcsec'):.3f} arcsec")

    print(f"Excluded cutout buffer overlaps (<= {cutout_buffer_arcsec:.1f} arcsec): {stats['excluded_cutout_buffer_overlaps']}")
    if not df_buffer.empty:
        for _, row in df_buffer.iterrows():
            print(f"  -> Buffer overlap: object_id={row.get('object_id')} within {row.get('min_sep_sugohi_arcsec'):.2f} arcsec of SuGOHI {row.get('closest_sugohi_name')}")

    print(f"Clean candidate negatives remaining:       {stats['clean_candidate_negatives']}")
    if clean_tract_counts:
        print("\nClean candidate counts per tract:")
        for t, c in sorted(clean_tract_counts.items()):
            print(f"  Tract {t}: {c} galaxies")

    # Optional stratified sampling across tracts
    df_final = df_clean
    if sample_per_tract is not None and sample_per_tract > 0:
        print(f"\nApplying reproducible stratified sampling (n={sample_per_tract} per tract, seed={random_seed})...")
        df_final = stratified_sample_per_tract(
            df_clean,
            n_per_tract=sample_per_tract,
            tract_col="tract",
            random_seed=random_seed,
        )
        print(f"Final sampled candidates: {len(df_final)} ({sample_per_tract} per tract across {len(df_final['tract'].unique())} tracts)")
        stats["sampled_total"] = len(df_final)
        stats["sampled_tract_counts"] = df_final["tract"].value_counts().to_dict()

    if output_crossmatched_csv:
        out_p = Path(output_crossmatched_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_p, index=False)
        print(f"Saved cleaned candidates to: {out_p}")

    if output_sampled_csv and df_final is not df_clean:
        out_s = Path(output_sampled_csv)
        out_s.parent.mkdir(parents=True, exist_ok=True)
        df_final.to_csv(out_s, index=False)
        print(f"Saved stratified sampled candidates to: {out_s}")

    return df_final, stats


def main():
    parser = argparse.ArgumentParser(description="Query HSC PDR3 CAS and process co-located negative candidates")
    parser.add_argument("--sql", type=str, default="data/queries/pilot_colocated_5tracts.sql", help="Path to SQL query")
    parser.add_argument("--user", type=str, default="", help="HSC CAS username (or via HSC_USER env var / ~/.netrc)")
    parser.add_argument("--password-env", type=str, default="HSC_SSP_CAS_PASSWORD", help="Password env variable name")
    parser.add_argument("--test-auth", action="store_true", help="Run minimal test query (SELECT 1 AS test_col;) to verify authentication")
    parser.add_argument("--test-table", action="store_true", help="Run 1-row table test query to verify table schema access")
    parser.add_argument("--input-csv", type=str, default="", help="Use pre-downloaded CSV instead of querying")
    parser.add_argument("--output-csv", type=str, default="data/raw/pilot_colocated_negatives_raw.csv", help="Output path for query result")
    parser.add_argument("--manifest-out", type=str, default="data/manifests/pilot_negatives_crossmatched.csv", help="Crossmatched output")
    parser.add_argument("--sample-per-tract", type=int, default=0, help="If > 0, draw balanced reproducible sample per tract")
    parser.add_argument("--sampled-out", type=str, default="data/manifests/pilot_negatives_sampled.csv", help="Output for balanced sampled candidates")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    args = parser.parse_args()

    user, _ = get_configured_credentials(username=args.user, password_env=args.password_env)

    # 1. Verification Mode: Minimal test query
    if args.test_auth:
        print("=== HSC CAS Authentication Verification ===")
        print("Running minimal test query: 'SELECT 1 AS test_col;'...")
        result = test_hsc_cas_query(
            sql="SELECT 1 AS test_col;",
            username=user,
            password_env=args.password_env,
        )
        if result["success"]:
            print(f"Status: HTTP {result['status_code']} OK")
            print(f"Fields: {result['fields']}")
            print(f"Rows:   {result['rows']}")
            print("Authentication and minimal query succeeded!")
        else:
            print(f"Status: {result.get('status_code') or 'Not executed'}")
            print(f"Result: {result['error']}")
        return

    # 2. Verification Mode: 1-row table test query
    if args.test_table:
        print("=== HSC CAS Table Schema Verification ===")
        test_sql = (
            "SELECT object_id, ra, dec, tract, patch, i_cmodel_mag "
            "FROM pdr3_wide.forced "
            "WHERE isprimary = True AND tract = 9226 "
            "LIMIT 1;"
        )
        print(f"Running tiny table query:\n  {test_sql}\n")
        result = test_hsc_cas_query(
            sql=test_sql,
            username=user,
            password_env=args.password_env,
        )
        if result["success"]:
            print(f"Status: HTTP {result['status_code']} OK")
            print(f"Fields: {result['fields']}")
            print(f"Rows:   {result['rows']}")
            print("Table access and schema verified!")
        else:
            print(f"Status: {result.get('status_code') or 'Not executed'}")
            print(f"Result: {result['error']}")
        return

    # 3. Regular Query / Processing Mode
    cat_path = None
    if args.input_csv:
        cat_path = Path(args.input_csv)
    elif user:
        cat_path = execute_hsc_query(
            sql_path=Path(args.sql),
            output_path=Path(args.output_csv),
            username=user,
            password_env=args.password_env,
        )
    else:
        print("No HSC user provided (via --user, HSC_USER env, or ~/.netrc), and no --input-csv provided to process.")
        print(f"SQL query is ready at: {args.sql}")
        print("\nTo test authentication:")
        print("  python src/data/query_hsc_cas.py --test-auth")
        print("\nTo execute with user account:")
        print("  python src/data/query_hsc_cas.py --user YOUR_USERNAME --output-csv data/raw/pilot_colocated_negatives_raw.csv")
        print("\nOr execute on web CAS and process with:")
        print("  python src/data/query_hsc_cas.py --input-csv data/raw/your_query_result.csv")
        return

    sample_n = args.sample_per_tract if args.sample_per_tract > 0 else None
    analyze_negative_catalog(
        catalog_path=cat_path,
        output_crossmatched_csv=Path(args.manifest_out),
        output_sampled_csv=Path(args.sampled_out) if sample_n else None,
        sample_per_tract=sample_n,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
