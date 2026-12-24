"""Phase 4: Evaluate ground-based completeness C(theta_E) via synthetic injection into real Legacy DR10 galaxies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.survey_dataset import get_survey_dataloaders, load_fits_cube
from src.models.cnn_baseline import build_cnn_baseline
from src.models.equivariant_cnn import build_equivariant_cnn
from src.models.lens_vit import build_lens_vit
from src.simulation.lens_injector import (
    inject_into_cutout,
    render_lensed_arcs,
    sample_random_lens_config,
)


def _stretch_rgb(cube: np.ndarray) -> np.ndarray:
    rgb = np.stack([cube[2], cube[1], cube[0]], axis=-1).astype(np.float32)
    rgb = np.arcsinh(rgb * 10.0)
    lo, hi = np.percentile(rgb, 1.0), np.percentile(rgb, 99.5)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


@torch.no_grad()
def evaluate_completeness(
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    n_per_bin: int = 100,
    seed: int = 42,
    out_json: Path = Path("reports/legacy_synthetic_completeness.json"),
    out_fig: Path = Path("reports/figures/legacy_completeness_vs_theta_e.png"),
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")

    # Fit exact train normalizer from Legacy DR10 train split
    loaders = get_survey_dataloaders(
        manifest=manifest_path,
        batch_size=32,
        target_shape=(128, 128),
        use_normalizer=True,
        augment_d4=False,
        seed=seed,
    )
    normalizer = loaders["normalizer"]

    # Held-out test negatives ONLY (never seen during training)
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

    # Generate injected dataset once so all 3 models are evaluated on identical injections
    injected_tensors: List[torch.Tensor] = []
    meta_rows: List[Dict[str, object]] = []
    example_vis: List[Tuple[str, np.ndarray]] = []

    for bin_lbl, lo, hi in theta_bins:
        for i in range(n_per_bin):
            host = host_cubes[int(rng.integers(0, len(host_cubes)))]
            theta_e = float(rng.uniform(lo, hi))
            flux_scale = float(rng.choice([0.6, 1.0, 1.5]))  # vary source brightness
            physics, source = sample_random_lens_config(
                theta_e=theta_e, rng=rng, arc_flux_scale=flux_scale
            )
            arcs = render_lensed_arcs(
                physics, source, shape=(128, 128), pixel_scale=0.262, psf_fwhm_arcsec=(1.30, 1.20, 1.15)
            )
            inj_raw = inject_into_cutout(host, arcs, rng=rng, add_noise=True)
            normed = normalizer.transform(inj_raw)
            injected_tensors.append(torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float32)))
            meta_rows.append(
                {
                    "bin": bin_lbl,
                    "theta_e": theta_e,
                    "flux_scale": flux_scale,
                    "r_flux": float(source.band_fluxes[1]),
                }
            )
            if i == 0 and len(example_vis) < 4 and lo >= 0.6:
                example_vis.append((f"θ_E={theta_e:.2f}\"", inj_raw))

    all_x = torch.stack(injected_tensors, dim=0)
    meta_df = pd.DataFrame(meta_rows)

    models_cfg = [
        ("CompactResNet+D4", build_cnn_baseline(in_channels=3, dropout=0.3), Path("models/legacy_compact_resnet_d4.pt")),
        ("D4EquivariantResNet", build_equivariant_cnn(in_channels=3, base_channels=8, dropout=0.3), Path("models/legacy_d4_equivariant.pt")),
        ("LensViT+D4", build_lens_vit(in_channels=3, dropout=0.2), Path("models/legacy_lens_vit_d4.pt")),
    ]

    results: Dict[str, object] = {"n_per_bin": n_per_bin, "total_injected": len(all_x), "models": {}}

    for name, model, ckpt in models_cfg:
        if not ckpt.exists():
            continue
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device).eval()

        probs: List[float] = []
        for start in range(0, len(all_x), 64):
            logits = model(all_x[start : start + 64].to(device))
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())

        mdf = meta_df.copy()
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

        results["models"][name] = {
            "overall_completeness_0_5": round(float((mdf["prob"] >= 0.50).mean()), 4),
            "overall_completeness_0_75": round(float((mdf["prob"] >= 0.75).mean()), 4),
            "by_theta_e": by_bin,
            "by_flux_scale": by_flux,
        }

    # Plot C(theta_E) curves + 4 injected examples
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.3, 1.0])

    ax1 = fig.add_subplot(gs[0, :])
    xs = np.arange(len(theta_bins))
    colors = {"CompactResNet+D4": "#38bdf8", "D4EquivariantResNet": "#10b981", "LensViT+D4": "#d4af37"}
    for name, mdata in results["models"].items():
        ys = [b["completeness_at_0_5"] for b in mdata["by_theta_e"]]
        ax1.plot(xs, ys, "o-", linewidth=2, label=f"{name} (τ=0.50)", color=colors.get(name))
    ax1.set_xticks(xs)
    ax1.set_xticklabels([b[0] for b in theta_bins])
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Injected Einstein Radius θ_E (arcsec)")
    ax1.set_ylabel("Recovery Completeness C(θ_E)")
    ax1.set_title("Legacy Survey DR10 Synthetic Injection Completeness vs. Einstein Radius (n=500)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    for idx, (lbl, cube) in enumerate(example_vis[:4]):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(_stretch_rgb(cube), origin="lower")
        ax.set_title(f"Injected {lbl}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    evaluate_completeness()
