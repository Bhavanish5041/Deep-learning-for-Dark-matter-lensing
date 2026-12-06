"""Pillar 3: Independent External Validation on KiDS DR4, KiDS 2026, and DESI Single Fiber.

1. Cross-matches external lens catalogs against the existing Legacy DR10 dataset
   (30" exclusion buffer) to ensure zero overlap with training/val/test samples.
2. Downloads Legacy DR10 grz FITS cutouts for unseen external candidates.
3. Evaluates trained Legacy models (CompactResNet+D4, D4EquivariantResNet, LensViT+D4)
   and reports per-catalog recovery rates (recall) at tau=0.50 and tau=0.25.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from astropy.table import Table

from src.data.download_legacy_cutouts import download_single_cutout
from src.data.query_legacy_field_catalog import filter_exclusion_radius
from src.data.survey_dataset import get_survey_dataloaders, load_fits_cube
from src.models import build_cnn_baseline, build_equivariant_cnn, build_lens_vit


def _load_external_candidates(limit_per_cat: int = 80, seed: int = 42) -> Dict[str, pd.DataFrame]:
    leg = pd.read_csv("data/legacy_survey/manifests/legacy_dataset_manifest.csv")
    ref_ra = leg["ra"].to_numpy(dtype=np.float64)
    ref_dec = leg["dec"].to_numpy(dtype=np.float64)

    # 1. KiDS DR4 high-quality catalog (Petrillo+19 / Li+20/21)
    k4 = pd.read_csv("data/raw/kids_lens_catalog.csv").rename(
        columns={"KIDS_ID": "candidate_id", "RAJ2000": "ra", "DECJ2000": "dec"}
    )
    k4_unseen = filter_exclusion_radius(k4, ref_ra, ref_dec, buffer_arcsec=30.0)
    k4_unseen = k4_unseen.sample(n=min(limit_per_cat, len(k4_unseen)), random_state=seed).reset_index(drop=True)

    # 2. KiDS 2026 Grade A & B (Zenodo 21516602)
    k26 = pd.read_csv("data/raw/kids_2026_sgl_candidates.csv").rename(
        columns={"KiDS_ID": "candidate_id", "RA": "ra", "DEC": "dec"}
    )
    k26_ab = k26[k26["Grade"].isin(["A", "B"])].copy()
    k26_unseen = filter_exclusion_radius(k26_ab, ref_ra, ref_dec, buffer_arcsec=30.0)
    k26_unseen = k26_unseen.sample(n=min(limit_per_cat, len(k26_unseen)), random_state=seed).reset_index(drop=True)

    # 3. DESI Single Fiber Spectroscopic Lens Candidates (Zenodo 20616755)
    tbl = Table.read("data/raw/desi_single_fiber_strong_lens_vac_unique.fits")
    sf_df = pd.DataFrame(
        {
            "candidate_id": [str(x).strip() for x in tbl["NAME"]],
            "ra": np.asarray(tbl["TARGET_RA"], dtype=np.float64),
            "dec": np.asarray(tbl["TARGET_DEC"], dtype=np.float64),
            "doublet_snr": np.asarray(tbl["DOUBLET_SNR"], dtype=np.float64),
            "einstein_rad": np.asarray(tbl["EINSTEIN_RAD"], dtype=np.float64),
        }
    )
    sf_unseen = filter_exclusion_radius(sf_df, ref_ra, ref_dec, buffer_arcsec=30.0)
    # Prioritize higher spectroscopic SNR candidates for cleaner signal
    sf_unseen = sf_unseen.sort_values("doublet_snr", ascending=False).head(limit_per_cat).reset_index(drop=True)

    return {
        "kids_dr4_hq": k4_unseen,
        "kids_2026_grade_AB": k26_unseen,
        "desi_single_fiber": sf_unseen,
    }


def _download_catalog_cutouts(
    cat_name: str,
    df: pd.DataFrame,
    base_dir: Path,
    workers: int = 4,
) -> pd.DataFrame:
    out_dir = base_dir / cat_name
    records = [
        {"candidate_id": str(r["candidate_id"]), "ra": str(r["ra"]), "dec": str(r["dec"]), "grade": cat_name}
        for _, r in df.iterrows()
    ]
    valid_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(download_single_cutout, rec, 1, out_dir, "ls-dr10", 0.262, 128, "grz", True)
            for rec in records
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            fp = Path(str(res["fits_path"])) if res["fits_path"] else None
            if fp and fp.exists() and fp.stat().st_size >= 201600:
                valid_rows.append(
                    {
                        "candidate_id": res["candidate_id"],
                        "ra": float(res["ra"]),
                        "dec": float(res["dec"]),
                        "fits_path": str(fp),
                    }
                )
    return pd.DataFrame(valid_rows)


@torch.no_grad()
def run_external_validation(
    limit_per_cat: int = 80,
    workers: int = 4,
    out_json: Path = Path("reports/external_validation_results.json"),
) -> Dict[str, object]:
    base_dir = Path("data/legacy_survey/external_validation")
    catalogs = _load_external_candidates(limit_per_cat=limit_per_cat)

    # Fit exact train normalizer from Legacy DR10 train split
    loaders = get_survey_dataloaders(
        manifest=Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
        batch_size=32,
        use_normalizer=True,
        augment_d4=False,
        seed=42,
    )
    normalizer = loaders["normalizer"]

    device = torch.device("cpu")
    models_cfg = [
        ("CompactResNet+D4", build_cnn_baseline(3), Path("models/legacy_compact_resnet_d4.pt")),
        ("D4EquivariantResNet", build_equivariant_cnn(3, base_channels=8), Path("models/legacy_d4_equivariant.pt")),
        ("LensViT+D4", build_lens_vit(3), Path("models/legacy_lens_vit_d4.pt")),
    ]
    loaded_models = []
    for name, m, ckpt in models_cfg:
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.to(device).eval()
            loaded_models.append((name, m))

    results: Dict[str, object] = {}
    for cat_name, cdf in catalogs.items():
        print(f"\nDownloading/validating {len(cdf)} unseen candidates for {cat_name}...")
        dl_df = _download_catalog_cutouts(cat_name, cdf, base_dir=base_dir, workers=workers)
        print(f"  Valid Legacy DR10 cutouts retrieved: {len(dl_df)} / {len(cdf)}")
        if dl_df.empty:
            results[cat_name] = {"retrieved": 0}
            continue

        tensors = [
            torch.from_numpy(np.ascontiguousarray(normalizer.transform(load_fits_cube(p)), dtype=np.float32))
            for p in dl_df["fits_path"]
        ]
        X = torch.stack(tensors, dim=0)

        cat_res: Dict[str, object] = {"unseen_queried": int(len(cdf)), "valid_cutouts": int(len(dl_df)), "models": {}}
        for mname, model in loaded_models:
            probs = []
            for s in range(0, len(X), 64):
                probs.extend(torch.sigmoid(model(X[s : s + 64])).cpu().numpy().tolist())
            p_arr = np.array(probs)
            cat_res["models"][mname] = {
                "recall_at_0_50": round(float((p_arr >= 0.50).mean()), 4),
                "recall_at_0_25": round(float((p_arr >= 0.25).mean()), 4),
                "median_prob": round(float(np.median(p_arr)), 4),
                "mean_prob": round(float(np.mean(p_arr)), 4),
            }
            print(
                f"  {mname:22s}: recall@0.50={cat_res['models'][mname]['recall_at_0_50']:.3f} | "
                f"recall@0.25={cat_res['models'][mname]['recall_at_0_25']:.3f} | "
                f"median_p={cat_res['models'][mname]['median_prob']:.4f}"
            )
        results[cat_name] = cat_res

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved external validation results to {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar 3 independent external catalog validation.")
    parser.add_argument("--limit-per-cat", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_external_validation(limit_per_cat=args.limit_per_cat, workers=args.workers)


if __name__ == "__main__":
    main()
