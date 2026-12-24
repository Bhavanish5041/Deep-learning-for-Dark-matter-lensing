"""Audit Legacy Survey models for magnitude/field bias and inspect top false positives.

Evaluates trained checkpoints (`CompactResNet` and `ResNet18Baseline`) on:
  1. Full held-out Legacy Survey test split
  2. Co-located SXDS-only negatives (excluding XMM-LSS negatives)
  3. Magnitude-matched subset (17.0 <= mag_i <= 21.5)
Also computes correlation between predicted probability and `mag_i`, and saves
a visual montage of the top false positives and false negatives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.survey_dataset import get_survey_dataloaders, load_fits_cube
from src.models.cnn_baseline import build_cnn_baseline
from src.models.resnet18_baseline import build_resnet18_baseline
from src.training.train_legacy_baseline import compute_metrics


@torch.no_grad()
def predict_test_split(
    manifest_path: Path,
    arch: str,
    checkpoint_path: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Run inference on the held-out test split and return per-candidate predictions."""
    device = torch.device("cpu")
    loaders = get_survey_dataloaders(
        manifest=manifest_path,
        batch_size=32,
        target_shape=(128, 128),
        use_normalizer=True,
        augment_d4=False,
        seed=seed,
    )
    test_loader = loaders["test"]

    if arch == "compact":
        model = build_cnn_baseline(in_channels=3, dropout=0.3).to(device)
    elif arch == "resnet18":
        model = build_resnet18_baseline(in_channels=3, dropout=0.3).to(device)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    probs: List[float] = []
    for x, _ in test_loader:
        logits = model(x.to(device))
        probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True).copy()
    test_df["pred_prob"] = probs
    return test_df


def _stretch_grz_rgb(cube: np.ndarray) -> np.ndarray:
    """Convert (3, H, W) [g, r, z] FITS cube into displayable RGB [z, r, g] in [0, 1]."""
    rgb = np.stack([cube[2], cube[1], cube[0]], axis=-1).astype(np.float32)
    rgb = np.arcsinh(rgb * 10.0)
    lo = np.percentile(rgb, 1.0)
    hi = np.percentile(rgb, 99.5)
    if hi <= lo:
        return np.zeros_like(rgb)
    return np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)


def plot_error_montage(
    pred_df: pd.DataFrame,
    out_path: Path,
    title: str = "Legacy Survey DR10: Top False Positives & False Negatives",
) -> None:
    """Plot top false positives (label=0, high prob) and false negatives (label=1, low prob)."""
    fps = pred_df[pred_df["label"] == 0].sort_values("pred_prob", ascending=False).head(4)
    fns = pred_df[pred_df["label"] == 1].sort_values("pred_prob", ascending=True).head(4)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for col_idx in range(4):
        ax_fp = axes[0, col_idx]
        if col_idx < len(fps):
            row = fps.iloc[col_idx]
            cube = load_fits_cube(row["fits_path"])
            ax_fp.imshow(_stretch_grz_rgb(cube), origin="lower")
            ax_fp.set_title(
                f"FP: {row['candidate_id']}\nP={row['pred_prob']:.3f} | i={row['mag_i']:.2f}",
                fontsize=9,
            )
        ax_fp.axis("off")

        ax_fn = axes[1, col_idx]
        if col_idx < len(fns):
            row = fns.iloc[col_idx]
            cube = load_fits_cube(row["fits_path"])
            ax_fn.imshow(_stretch_grz_rgb(cube), origin="lower")
            ax_fn.set_title(
                f"FN: {row['candidate_id']}\nP={row['pred_prob']:.3f} | i={row['mag_i']:.2f}",
                fontsize=9,
            )
        ax_fn.axis("off")

    axes[0, 0].set_ylabel("Top False Positives", fontsize=10)
    axes[1, 0].set_ylabel("Top False Negatives", fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_audit(
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    colocated_neg_csv: Path = Path("data/manifests/pilot_negatives_crossmatched.csv"),
    out_json: Path = Path("reports/legacy_bias_audit.json"),
    out_fig: Path = Path("reports/figures/legacy_false_positives_audit.png"),
) -> Dict[str, object]:
    coloc_ids = set(pd.read_csv(colocated_neg_csv)["object_id"].astype(str))

    models_to_audit = [
        ("compact_d4", "compact", Path("models/legacy_compact_resnet_d4.pt")),
        ("resnet18_d4", "resnet18", Path("models/legacy_resnet18_d4.pt")),
    ]

    report: Dict[str, object] = {}
    best_df_for_plot = None

    for name, arch, ckpt in models_to_audit:
        if not ckpt.exists():
            continue
        df = predict_test_split(manifest_path, arch=arch, checkpoint_path=ckpt)
        df["is_colocated_neg"] = (df["label"] == 0) & (df["candidate_id"].astype(str).isin(coloc_ids))

        full_m = compute_metrics(df["label"].values, df["pred_prob"].values)

        # Subset 1: Co-located SXDS negatives + all test positives
        coloc_sub = df[(df["label"] == 1) | (df["is_colocated_neg"])]
        coloc_m = (
            compute_metrics(coloc_sub["label"].values, coloc_sub["pred_prob"].values)
            if (coloc_sub["label"] == 0).sum() > 0
            else {"note": "No co-located negatives in test split"}
        )

        # Subset 2: Magnitude-matched (17.0 <= mag_i <= 21.5)
        mag_sub = df[(df["mag_i"] >= 17.0) & (df["mag_i"] <= 21.5)]
        mag_m = (
            compute_metrics(mag_sub["label"].values, mag_sub["pred_prob"].values)
            if len(mag_sub["label"].unique()) > 1
            else {"note": "Insufficient class diversity in mag-matched subset"}
        )

        # Correlation between mag_i and pred_prob among valid magnitudes
        valid_mag = df[df["mag_i"] > 0]
        corr_all = float(valid_mag["mag_i"].corr(valid_mag["pred_prob"])) if len(valid_mag) > 2 else 0.0
        neg_mag = valid_mag[valid_mag["label"] == 0]
        corr_neg = float(neg_mag["mag_i"].corr(neg_mag["pred_prob"])) if len(neg_mag) > 2 else 0.0

        report[name] = {
            "full_test": full_m,
            "colocated_sxds_neg_count": int(df["is_colocated_neg"].sum()),
            "colocated_sxds_only": coloc_m,
            "mag_matched_17_to_21_5_count": int(len(mag_sub)),
            "mag_matched_metrics": mag_m,
            "corr_mag_i_vs_prob_all": round(corr_all, 4),
            "corr_mag_i_vs_prob_negatives": round(corr_neg, 4),
            "mean_mag_i_pos": round(float(valid_mag[valid_mag["label"] == 1]["mag_i"].mean()), 3),
            "mean_mag_i_neg": round(float(neg_mag["mag_i"].mean()), 3),
        }
        best_df_for_plot = df

    if best_df_for_plot is not None:
        plot_error_montage(best_df_for_plot, out_fig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Saved montage to {out_fig}")
    return report


if __name__ == "__main__":
    run_audit()
