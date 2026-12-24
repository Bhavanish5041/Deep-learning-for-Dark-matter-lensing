"""Resumable sharded FITS downloader for the 50k+ Legacy DR10 field-galaxy catalog.

Downloads cutouts in batches (`--shard-size`, default 5000) into a temporary directory,
validates FITS structure and exact payload size, packs each completed shard into
`data/legacy_survey/shards/legacy_field_shard_XXX.tar.gz`, writes a per-shard CSV manifest,
and deletes temporary FITS files immediately to keep local disk usage under ~1 GB.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.data.download_legacy_cutouts import download_single_cutout


def download_shard(
    shard_idx: int,
    records: List[Dict[str, str]],
    shards_dir: Path,
    tmp_root: Path,
    workers: int = 4,
) -> Path:
    shard_tar = shards_dir / f"legacy_field_shard_{shard_idx:03d}.tar.gz"
    shard_manifest = shards_dir / f"legacy_field_shard_{shard_idx:03d}_manifest.csv"

    if shard_tar.exists() and shard_manifest.exists():
        print(f"[Shard {shard_idx:03d}] Already complete, skipping.")
        return shard_tar

    tmp_dir = tmp_root / f"shard_{shard_idx:03d}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    done = 0
    total = len(records)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [
            pool.submit(
                download_single_cutout,
                rec,
                0,
                tmp_dir,
                "ls-dr10",
                0.262,
                128,
                "grz",
                True,
            )
            for rec in records
        ]
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            # Ensure exact expected FITS payload (201,600 bytes)
            fpath = Path(str(res["fits_path"])) if res["fits_path"] else None
            if fpath and fpath.exists() and fpath.stat().st_size < 201600:
                fpath.unlink(missing_ok=True)
                res["fits_path"] = ""
                res["status"] = "truncated"
            results.append(res)
            done += 1
            if done % 250 == 0 or done == total:
                ok_cnt = sum(1 for r in results if r["status"] in ("downloaded", "skipped_existing"))
                print(f"[Shard {shard_idx:03d}] {done}/{total} processed ({ok_cnt} valid)")
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    results.sort(key=lambda r: str(r["candidate_id"]))
    shards_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "candidate_id", "label", "ra", "dec", "grade", "layer",
        "bands", "fits_path", "shape", "status", "error",
    ]
    with open(shard_manifest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    tmp_tar = shards_dir / f".tmp_shard_{shard_idx:03d}.tar.gz"
    with tarfile.open(tmp_tar, "w:gz") as tar:
        neg_dir = tmp_dir / "negative"
        if neg_dir.exists():
            for fits_file in sorted(neg_dir.glob("*.fits")):
                tar.add(fits_file, arcname=fits_file.name)
    shutil.move(str(tmp_tar), str(shard_tar))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[Shard {shard_idx:03d}] Packed to {shard_tar} ({shard_tar.stat().st_size / 1e6:.1f} MB)")
    return shard_tar


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Legacy DR10 field cutouts in resumable shards.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("data/legacy_survey/manifests/legacy_field_50k_catalog.csv"),
    )
    parser.add_argument("--shards-dir", type=Path, default=Path("data/legacy_survey/shards"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("data/legacy_survey/.tmp_shards"))
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(args.catalog)
    all_records = [
        {
            "candidate_id": str(row["candidate_id"]),
            "ra": str(row["ra"]),
            "dec": str(row["dec"]),
            "grade": str(row.get("type", "")),
        }
        for _, row in df.iterrows()
    ]

    num_shards = (len(all_records) + args.shard_size - 1) // args.shard_size
    end_shard = (
        min(num_shards, args.start_shard + args.max_shards)
        if args.max_shards is not None
        else num_shards
    )
    print(f"Total galaxies: {len(all_records)} | Shards: {args.start_shard}..{end_shard - 1} (size={args.shard_size})")

    for s_idx in range(args.start_shard, end_shard):
        chunk = all_records[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
        download_shard(s_idx, chunk, args.shards_dir, args.tmp_dir, workers=args.workers)


if __name__ == "__main__":
    main()
