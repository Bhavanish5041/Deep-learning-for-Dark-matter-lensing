"""Evaluate the field-negative-retrained model on Pillar 2 (synthetic completeness) and Pillar 3 (external catalogs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.survey_dataset import ChannelAsinhNormalizer, load_fits_cube
from src.models import build_cnn_baseline
from src.simulation.lens_injector import (
    inject_into_cutout,
    render_lensed_arcs,
    sample_random_lens_config,
)
from src.training.train_legacy_with_field_negatives import _load_shard_cubes


def fit_field_retrain_normalizer(
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    shards_dir: Path = Path("data/legacy_survey/shards"),
    seed: int = 42,
) -> ChannelAsinhNormalizer:
    """Reproduce the exact normalizer fitted in train_legacy_with_field_negatives.py."""
    df = pd.read_csv(manifest_path)
    pos_train = [load_fits_cube(p) for p in df[(df["split"] == "train") & (df["label"] == 1)]["fits_path"]]
    neg_train = _load_shard_cubes(shards_dir / "legacy_field_shard_000.tar.gz", limit=3500)
    rng = np.random.default_rng(seed)
    all_train_raw = pos_train + neg_train
    fit_idx = rng.choice(len(all_train_raw), size=min(600, len(all_train_raw)), replace=False)
    normalizer = ChannelAsinhNormalizer(mode="minmax", q_softening=2.0)
    normalizer.fit([all_train_raw[int(i)] for i in fit_idx])
    return normalizer


@torch.no_grad()
def evaluate_pillar2_synthetic(
    model: torch.nn.Module,
    normalizer: ChannelAsinhNormalizer,
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    n_per_bin: int = 100,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    df = pd.read_csv(manifest_path)
    test_negs = df[(df["split"] == "test") & (df["label"] == 0)].reset_index(drop=True)
    host_cubes = [load_fits_cube(p) for p in test_negs["fits_path"]]

    theta_bins: List[Tuple[str, float, float]] = [
        ("0.3-0.6\"", 0.3, 0.6),
        ("0.6-0.9\"", 0.6, 0.9),
        ("0.9-1.2\"", 0.9, 1.2),
        ("1.2-1.6\"", 1.2, 1.6),
        ("1.6-2.5\"", 1.6, 2.5),
    ]

    injected_tensors: List[torch.Tensor] = []
    meta_rows: List[Dict[str, object]] = []
    for bin_lbl, lo, hi in theta_bins:
        for _ in range(n_per_bin):
            host = host_cubes[int(rng.integers(0, len(host_cubes)))]
            theta_e = float(rng.uniform(lo, hi))
            flux_scale = float(rng.choice([0.6, 1.0, 1.5]))
            physics, source = sample_random_lens_config(
                theta_e=theta_e, rng=rng, arc_flux_scale=flux_scale
            )
            arcs = render_lensed_arcs(
                physics, source, shape=(128, 128), pixel_scale=0.262, psf_fwhm_arcsec=(1.30, 1.20, 1.15)
            )
            inj_raw = inject_into_cutout(host, arcs, rng=rng, add_noise=True)
            normed = normalizer.transform(inj_raw)
            injected_tensors.append(torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float32)))
            meta_rows.append({"bin": bin_lbl, "theta_e": theta_e, "flux_scale": flux_scale})

    all_x = torch.stack(injected_tensors, dim=0)
    probs: List[float] = []
    for start in range(0, len(all_x), 64):
        probs.extend(torch.sigmoid(model(all_x[start : start + 64])).cpu().numpy().tolist())

    mdf = pd.DataFrame(meta_rows)
    mdf["prob"] = probs

    by_bin = []
    for bin_lbl, _, _ in theta_bins:
        sub = mdf[mdf["bin"] == bin_lbl]
        by_bin.append(
            {
                "bin": bin_lbl,
                "count": int(len(sub)),
                "completeness_at_0_5": round(float((sub["prob"] >= 0.50).mean()), 4),
                "completeness_at_0_75": round(float((sub["prob"] >= 0.75).mean()), 4),
                "median_prob": round(float(sub["prob"].median()), 4),
            }
        )

    by_flux = []
    for fs in (0.6, 1.0, 1.5):
        fsub = mdf[mdf["flux_scale"] == fs]
        by_flux.append(
            {
                "flux_scale": fs,
                "completeness_at_0_5": round(float((fsub["prob"] >= 0.50).mean()), 4),
                "completeness_at_0_75": round(float((fsub["prob"] >= 0.75).mean()), 4),
            }
        )

    return {
        "n_per_bin": n_per_bin,
        "total_injected": len(all_x),
        "overall_completeness_0_5": round(float((mdf["prob"] >= 0.50).mean()), 4),
        "overall_completeness_0_75": round(float((mdf["prob"] >= 0.75).mean()), 4),
        "by_theta_e": by_bin,
        "by_flux_scale": by_flux,
    }


@torch.no_grad()
def evaluate_pillar3_external(
    model: torch.nn.Module,
    normalizer: ChannelAsinhNormalizer,
    ext_dir: Path = Path("data/legacy_survey/external_validation"),
) -> Dict[str, object]:
    results: Dict[str, object] = {}
    for cat_name in ("kids_dr4_hq", "kids_2026_grade_AB", "desi_single_fiber"):
        cat_path = ext_dir / cat_name
        fits_files = sorted(p for p in cat_path.rglob("*.fits") if p.stat().st_size >= 201600)
        if not fits_files:
            results[cat_name] = {"valid_cutouts": 0}
            continue
        tensors = [
            torch.from_numpy(np.ascontiguousarray(normalizer.transform(load_fits_cube(p)), dtype=np.float32))
            for p in fits_files
        ]
        X = torch.stack(tensors, dim=0)
        probs: List[float] = []
        for s in range(0, len(X), 64):
            probs.extend(torch.sigmoid(model(X[s : s + 64])).cpu().numpy().tolist())
        p_arr = np.array(probs)
        results[cat_name] = {
            "valid_cutouts": int(len(fits_files)),
            "recall_at_0_50": round(float((p_arr >= 0.50).mean()), 4),
            "recall_at_0_25": round(float((p_arr >= 0.25).mean()), 4),
            "recall_at_0_75": round(float((p_arr >= 0.75).mean()), 4),
            "median_prob": round(float(np.median(p_arr)), 4),
            "mean_prob": round(float(np.mean(p_arr)), 4),
        }
    return results


def main() -> None:
    device = torch.device("cpu")
    ckpt = Path("models/legacy_compact_field_trained.pt")
    model = build_cnn_baseline(in_channels=3, dropout=0.3)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    normalizer = fit_field_retrain_normalizer()
    p2 = evaluate_pillar2_synthetic(model, normalizer)
    p3 = evaluate_pillar3_external(model, normalizer)

    out = {"model": "CompactResNet+D4 (field-negative retrained)", "checkpoint": str(ckpt), "pillar2_synthetic_completeness": p2, "pillar3_external_validation": p3}
    out_path = Path("reports/legacy_field_trained_pillars.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
