"""Pillar 1: Stream-evaluate Legacy DR10 models on sharded 50k field galaxies.

Reads FITS cubes directly from `.tar.gz` shards in memory (zero disk unpacking),
computes true survey False Positive Rate (FPR) across thresholds, breaks down FPR
by galaxy morphology and magnitude bin, and computes Bayes-adjusted discovery
precision at 0.1% and 0.01% lens prevalence.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from astropy.io import fits

from src.data.survey_dataset import get_survey_dataloaders
from src.models import build_cnn_baseline, build_equivariant_cnn, build_lens_vit


def bayes_discovery_precision(tpr: float, fpr: float, prevalence: float) -> float:
    """Compute expected real-survey precision via Bayes' theorem."""
    num = tpr * prevalence
    den = num + fpr * (1.0 - prevalence)
    return float(num / den) if den > 0.0 else 0.0


def iter_fits_from_tar_shard(
    tar_path: Path, batch_size: int = 64
):
    """Yield batches of (candidate_ids, raw_cubes) directly from a .tar.gz shard."""
    ids: List[str] = []
    cubes: List[np.ndarray] = []

    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".fits"):
                continue
            m = re.search(r"legacy_(.+)_grz\.fits$", member.name)
            cid = m.group(1) if m else Path(member.name).stem
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            try:
                with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
                    data = np.asarray(hdul[0].data, dtype=np.float32)
                if data.shape != (3, 128, 128):
                    continue
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                continue

            ids.append(cid)
            cubes.append(data)
            if len(ids) >= batch_size:
                yield ids, cubes
                ids, cubes = [], []

    if ids:
        yield ids, cubes


@torch.no_grad()
def evaluate_shards(
    shards_dir: Path = Path("data/legacy_survey/shards"),
    catalog_csv: Path = Path("data/legacy_survey/manifests/legacy_field_50k_catalog.csv"),
    legacy_manifest: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    out_json: Path = Path("reports/legacy_field_evaluation.json"),
    out_top_csv: Path = Path("reports/legacy_field_top_candidates.csv"),
    batch_size: int = 64,
    max_shards: int | None = None,
) -> Dict[str, object]:
    shard_paths = sorted(shards_dir.glob("legacy_field_shard_*.tar.gz"))
    if max_shards is not None:
        shard_paths = shard_paths[:max_shards]
    if not shard_paths:
        raise FileNotFoundError(f"No shard archives found in {shards_dir}")

    loaders = get_survey_dataloaders(
        manifest=legacy_manifest,
        batch_size=64,
        use_normalizer=True,
        augment_d4=False,
        seed=42,
    )
    normalizer = loaders["normalizer"]
    test_loader = loaders["test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_cfg = [
        ("CompactResNet+D4", build_cnn_baseline(3), Path("models/legacy_compact_resnet_d4.pt")),
        ("D4EquivariantResNet", build_equivariant_cnn(3, base_channels=8), Path("models/legacy_d4_equivariant.pt")),
        ("LensViT+D4", build_lens_vit(3), Path("models/legacy_lens_vit_d4.pt")),
    ]
    loaded: List[Tuple[str, torch.nn.Module]] = []
    for name, m, ckpt in models_cfg:
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.to(device).eval()
            loaded.append((name, m))

    # Measure TPR on held-out Legacy DR10 test positives across thresholds
    thresholds = [0.50, 0.75, 0.85, 0.90, 0.95]
    pos_probs: Dict[str, List[float]] = {name: [] for name, _ in loaded}
    for x, y in test_loader:
        pos_mask = y == 1
        if not pos_mask.any():
            continue
        xp = x[pos_mask].to(device)
        for name, model in loaded:
            pos_probs[name].extend(torch.sigmoid(model(xp)).cpu().numpy().tolist())
    pos_probs_arr = {k: np.array(v) for k, v in pos_probs.items()}

    # Stream shards once across all models
    all_ids: List[str] = []
    field_probs: Dict[str, List[float]] = {name: [] for name, _ in loaded}

    for spath in shard_paths:
        print(f"Streaming {spath.name}...")
        for ids, cubes in iter_fits_from_tar_shard(spath, batch_size=batch_size):
            normed = [np.ascontiguousarray(normalizer.transform(c), dtype=np.float32) for c in cubes]
            x = torch.from_numpy(np.stack(normed, axis=0)).to(device)
            all_ids.extend(ids)
            for name, model in loaded:
                field_probs[name].extend(torch.sigmoid(model(x)).cpu().numpy().tolist())

    res_df = pd.DataFrame({"candidate_id": all_ids})
    for name, _ in loaded:
        res_df[f"prob_{name}"] = field_probs[name]

    if catalog_csv.exists():
        cat = pd.read_csv(
            catalog_csv,
            usecols=["candidate_id", "ra", "dec", "type", "dered_mag_r", "mag_bin"],
            dtype={"candidate_id": str},
        )
        res_df = res_df.merge(cat, on="candidate_id", how="left")

    summary: Dict[str, object] = {
        "shards_evaluated": len(shard_paths),
        "total_field_galaxies": int(len(res_df)),
        "models": {},
    }

    for name, _ in loaded:
        p_field = res_df[f"prob_{name}"].to_numpy()
        p_pos = pos_probs_arr[name]
        sweep = []
        for tau in thresholds:
            tpr = float((p_pos >= tau).mean())
            fpr = float((p_field >= tau).mean())
            fp_count = int((p_field >= tau).sum())
            sweep.append(
                {
                    "threshold": tau,
                    "tpr_test_pos": round(tpr, 4),
                    "fpr_field": round(fpr, 6),
                    "fp_count": fp_count,
                    "bayes_prec_0_1pct": round(bayes_discovery_precision(tpr, fpr, 0.001), 4),
                    "bayes_prec_0_01pct": round(bayes_discovery_precision(tpr, fpr, 0.0001), 4),
                }
            )

        by_morph = {}
        if "type" in res_df.columns:
            for mtype, sub in res_df.groupby("type"):
                by_morph[str(mtype)] = {
                    "count": int(len(sub)),
                    "fpr_at_0_50": round(float((sub[f"prob_{name}"] >= 0.50).mean()), 5),
                    "fpr_at_0_90": round(float((sub[f"prob_{name}"] >= 0.90).mean()), 5),
                }

        by_mag = {}
        if "mag_bin" in res_df.columns:
            for mbin, sub in res_df.groupby("mag_bin"):
                by_mag[str(mbin)] = {
                    "count": int(len(sub)),
                    "fpr_at_0_50": round(float((sub[f"prob_{name}"] >= 0.50).mean()), 5),
                    "fpr_at_0_90": round(float((sub[f"prob_{name}"] >= 0.90).mean()), 5),
                }

        summary["models"][name] = {
            "threshold_sweep": sweep,
            "fpr_by_morphology": by_morph,
            "fpr_by_mag_bin": by_mag,
        }

    # Save top 200 highest-scoring field candidates (using D4EquivariantResNet if present)
    sort_col = "prob_D4EquivariantResNet" if "prob_D4EquivariantResNet" in res_df.columns else f"prob_{loaded[0][0]}"
    out_top_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.sort_values(sort_col, ascending=False).head(200).to_csv(out_top_csv, index=False)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Legacy models on sharded 50k field galaxies.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/legacy_survey/shards"))
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    evaluate_shards(shards_dir=args.shards_dir, max_shards=args.max_shards, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
