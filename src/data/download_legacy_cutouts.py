"""DESI Legacy Imaging Surveys (DR10) FITS cutout downloader and manifest builder.

Downloads multi-band (g, r, z) FITS cutouts from the public DESI Legacy Survey
cutout service (`https://www.legacysurvey.org/viewer/cutout.fits`) for:
  - Positive strong lens candidates (e.g., SuGOHI Grade A/B catalog)
  - Candidate negative field galaxies (e.g., co-located HSC/SuGOHI-excluded pool)

Organizes outputs deterministically under:
  data/legacy_survey/images/positive/legacy_<name>_grz.fits
  data/legacy_survey/images/negative/legacy_<object_id>_grz.fits
  data/legacy_survey/manifests/legacy_download_manifest.csv

Requires no authentication and works with Python 3 standard library only
(uses `astropy.io.fits` if available, otherwise validates FITS headers directly).
"""

import argparse
import concurrent.futures
import csv
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.fits"
DEFAULT_LAYER = "ls-dr10"
DEFAULT_PIXSCALE = 0.262
DEFAULT_SIZE = 128
DEFAULT_BANDS = "grz"


def parse_fits_header_basic(fits_path: Path) -> Tuple[bool, Optional[Tuple[int, ...]], str]:
    """Validate basic FITS structure and extract NAXIS dimensions without external deps."""
    try:
        with open(fits_path, "rb") as f:
            header_bytes = f.read(2880 * 4)
        if len(header_bytes) < 2880 or not header_bytes.startswith(b"SIMPLE  ="):
            return False, None, "Missing FITS SIMPLE header"

        cards: Dict[str, str] = {}
        for i in range(0, len(header_bytes), 80):
            card = header_bytes[i : i + 80].decode("ascii", errors="ignore")
            if card.startswith("END"):
                break
            if "=" in card[:10]:
                key = card[:8].strip()
                val = card[10:].split("/")[0].strip()
                cards[key] = val

        naxis = int(cards.get("NAXIS", "0"))
        if naxis < 2:
            return False, None, f"Invalid NAXIS={naxis}"

        dims = tuple(int(cards[f"NAXIS{k}"]) for k in range(1, naxis + 1))
        if any(d <= 0 for d in dims):
            return False, None, f"Non-positive FITS dimensions {dims}"

        # Check file is not empty beyond header
        if fits_path.stat().st_size <= 2880:
            return False, dims, "FITS file contains no image payload"

        return True, dims, "OK"
    except Exception as exc:
        return False, None, f"FITS parse error: {exc}"


def load_candidates_csv(
    csv_path: Path,
    id_col: str,
    ra_col: str = "ra",
    dec_col: str = "dec",
    grade_filter: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Load candidate coordinates from a CSV file (ignoring '#' comment prefix on header)."""
    records: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        lines = (line for line in f if line.strip())
        first_line = next(lines, None)
        if first_line is None:
            return records
        if first_line.startswith("#"):
            first_line = first_line[1:]

        def _iter_lines():
            yield first_line
            yield from lines

        reader = csv.DictReader(_iter_lines())
        for row in reader:
            if grade_filter and "grade" in row:
                if row["grade"].strip() not in grade_filter:
                    continue
            cid = str(row.get(id_col, "")).strip()
            ra = str(row.get(ra_col, "")).strip()
            dec = str(row.get(dec_col, "")).strip()
            if not cid or not ra or not dec:
                continue
            records.append(
                {
                    "candidate_id": cid,
                    "ra": ra,
                    "dec": dec,
                    "grade": str(row.get("grade", "")).strip(),
                }
            )
            if limit is not None and len(records) >= limit:
                break
    return records


def download_single_cutout(
    candidate: Dict[str, str],
    label: int,
    out_dir: Path,
    layer: str = DEFAULT_LAYER,
    pixscale: float = DEFAULT_PIXSCALE,
    size: int = DEFAULT_SIZE,
    bands: str = DEFAULT_BANDS,
    resume: bool = True,
    timeout: float = 30.0,
) -> Dict[str, object]:
    """Download and validate a single Legacy Survey FITS cutout."""
    cid = candidate["candidate_id"]
    safe_cid = cid.replace("/", "_").replace(" ", "_")
    cls_name = "positive" if label == 1 else "negative"
    out_path = out_dir / cls_name / f"legacy_{safe_cid}_{bands}.fits"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    url = (
        f"{LEGACY_CUTOUT_URL}?ra={candidate['ra']}&dec={candidate['dec']}"
        f"&layer={layer}&pixscale={pixscale}&size={size}&bands={bands}"
    )

    if resume and out_path.exists():
        valid, dims, msg = parse_fits_header_basic(out_path)
        if valid:
            return {
                "candidate_id": cid,
                "label": label,
                "ra": candidate["ra"],
                "dec": candidate["dec"],
                "grade": candidate["grade"],
                "layer": layer,
                "bands": bands,
                "fits_path": str(out_path),
                "shape": str(dims),
                "status": "skipped_existing",
                "error": "",
            }

    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DeepLense-SurveyDownloader/1.0"},
            )
            with tempfile.NamedTemporaryFile(delete=False, suffix=".fits") as tmp:
                tmp_path = Path(tmp.name)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    shutil.copyfileobj(resp, tmp)

            valid, dims, msg = parse_fits_header_basic(tmp_path)
            if not valid:
                tmp_path.unlink(missing_ok=True)
                return {
                    "candidate_id": cid,
                    "label": label,
                    "ra": candidate["ra"],
                    "dec": candidate["dec"],
                    "grade": candidate["grade"],
                    "layer": layer,
                    "bands": bands,
                    "fits_path": "",
                    "shape": "",
                    "status": "outside_footprint_or_invalid",
                    "error": msg,
                }

            shutil.move(str(tmp_path), str(out_path))
            return {
                "candidate_id": cid,
                "label": label,
                "ra": candidate["ra"],
                "dec": candidate["dec"],
                "grade": candidate["grade"],
                "layer": layer,
                "bands": bands,
                "fits_path": str(out_path),
                "shape": str(dims),
                "status": "downloaded",
                "error": "",
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_err = str(exc)
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404, 500):
                # 500/404 from cutout service often means coordinates outside survey footprint
                break
            time.sleep(1.0 * (attempt + 1))

    return {
        "candidate_id": cid,
        "label": label,
        "ra": candidate["ra"],
        "dec": candidate["dec"],
        "grade": candidate["grade"],
        "layer": layer,
        "bands": bands,
        "fits_path": "",
        "shape": "",
        "status": "failed",
        "error": last_err,
    }


def run_download(
    pos_csv: Path,
    neg_csv: Path,
    out_dir: Path,
    manifest_out: Path,
    pos_grades: Optional[List[str]] = None,
    pos_limit: Optional[int] = None,
    neg_limit: Optional[int] = None,
    workers: int = 4,
    layer: str = DEFAULT_LAYER,
    pixscale: float = DEFAULT_PIXSCALE,
    size: int = DEFAULT_SIZE,
    bands: str = DEFAULT_BANDS,
    resume: bool = True,
) -> List[Dict[str, object]]:
    """Download positive and negative Legacy Survey cutouts concurrently and save manifest."""
    tasks: List[Tuple[Dict[str, str], int]] = []

    if pos_csv.exists():
        pos_records = load_candidates_csv(
            pos_csv, id_col="name", grade_filter=pos_grades, limit=pos_limit
        )
        tasks.extend((rec, 1) for rec in pos_records)

    if neg_csv.exists():
        neg_records = load_candidates_csv(
            neg_csv, id_col="object_id", limit=neg_limit
        )
        tasks.extend((rec, 0) for rec in neg_records)

    results: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                download_single_cutout,
                rec,
                label,
                out_dir,
                layer,
                pixscale,
                size,
                bands,
                resume,
            )
            for rec, label in tasks
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: (-int(r["label"]), str(r["candidate_id"])))
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_id",
        "label",
        "ra",
        "dec",
        "grade",
        "layer",
        "bands",
        "fits_path",
        "shape",
        "status",
        "error",
    ]
    with open(manifest_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download DESI Legacy Survey DR10 FITS cutouts for strong lens cross-survey evaluation."
    )
    parser.add_argument(
        "--pos-csv",
        type=Path,
        default=Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    )
    parser.add_argument(
        "--neg-csv",
        type=Path,
        default=Path("data/manifests/pilot_negatives_crossmatched.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/legacy_survey/images"),
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("data/legacy_survey/manifests/legacy_download_manifest.csv"),
    )
    parser.add_argument("--pos-grades", nargs="+", default=["A", "B"])
    parser.add_argument("--pos-limit", type=int, default=None)
    parser.add_argument("--neg-limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--layer", type=str, default=DEFAULT_LAYER)
    parser.add_argument("--pixscale", type=float, default=DEFAULT_PIXSCALE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--bands", type=str, default=DEFAULT_BANDS)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    results = run_download(
        pos_csv=args.pos_csv,
        neg_csv=args.neg_csv,
        out_dir=args.out_dir,
        manifest_out=args.manifest_out,
        pos_grades=args.pos_grades,
        pos_limit=args.pos_limit,
        neg_limit=args.neg_limit,
        workers=args.workers,
        layer=args.layer,
        pixscale=args.pixscale,
        size=args.size,
        bands=args.bands,
        resume=not args.no_resume,
    )

    counts: Dict[str, int] = {}
    for r in results:
        s = str(r["status"])
        counts[s] = counts.get(s, 0) + 1
    print(f"Total processed: {len(results)} | Summary: {counts}")
    print(f"Manifest written to: {args.manifest_out}")


if __name__ == "__main__":
    main()
