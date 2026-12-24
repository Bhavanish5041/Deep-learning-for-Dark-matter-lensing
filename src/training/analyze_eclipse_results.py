"""Scientific analysis of ECLIPSE DR1 predictions: thresholds, completeness vs. physics, and Grade X contaminants."""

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
from PIL import Image

from src.data.survey_dataset import get_survey_dataloaders
from src.models.equivariant_cnn import build_equivariant_cnn
from src.training.train_legacy_baseline import compute_metrics


@torch.no_grad()
def run_eclipse_inference(
    manifest_path: Path,
    checkpoint_path: Path,
    base_channels: int = 16,
    batch_size: int = 64,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_survey_dataloaders(
        manifest=manifest_path,
        batch_size=batch_size,
        target_shape=(128, 128),
        use_normalizer=False,
        augment_d4=False,
    )
    model = build_equivariant_cnn(
        in_channels=3, base_channels=base_channels, dropout=0.3
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    probs: List[float] = []
    for x, _ in loaders["test"]:
        logits = model(x.to(device))
        probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True).copy()
    test_df["pred_prob"] = probs
    return test_df


def analyze_eclipse(
    manifest_path: Path = Path("data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv"),
    checkpoint_path: Path = Path("models/eclipse_d4_equivariant.pt"),
    lens_models_csv: Path = Path(
        "data/euclid_eclipse/catalogues/ECLIPSE_lens_models/catalogue_csvs/dr1_catalogue_v5_full/csv/dr1_catalogue_15072_master.csv"
    ),
    sed_csv: Path = Path(
        "data/euclid_eclipse/catalogues/ECLIPSE_D_dr1_redshifts_and_physical_properties/eclipse_dr1_catalogue_key_v20261103.csv"
    ),
    out_json: Path = Path("reports/eclipse_scientific_analysis.json"),
    out_fig: Path = Path("reports/figures/eclipse_contaminant_and_completeness.png"),
) -> Dict[str, object]:
    test_df = run_eclipse_inference(manifest_path, checkpoint_path)

    # Join with PyAutoLens Einstein radius & ECLIPSE-D photo-z / stellar mass
    lm = pd.read_csv(lens_models_csv, usecols=["unique_identifier", "mass_einstein_radius"])
    sed = pd.read_csv(
        sed_csv,
        usecols=["unique_identifier", "eclipse_median_phz", "eclipse_log_survived_mass_med"],
    )
    merged = test_df.merge(lm, left_on="candidate_id", right_on="unique_identifier", how="left")
    merged = merged.merge(sed, left_on="candidate_id", right_on="unique_identifier", how="left")

    # 1. Threshold sweep
    thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]
    sweep = []
    for tau in thresholds:
        m = compute_metrics(merged["label"].values, merged["pred_prob"].values, threshold=tau)
        fpr = float(m["fp"] / max(m["fp"] + m["tn"], 1))
        sweep.append(
            {
                "threshold": tau,
                "tpr_recall": round(float(m["recall"]), 4),
                "fpr_grade_x": round(fpr, 4),
                "precision": round(float(m["precision"]), 4),
                "f1": round(float(m["f1"]), 4),
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }
        )

    # 2. Completeness by Expert Grade (A vs B) & Disc Deflector at tau=0.75 and tau=0.50
    grade_breakdown = {}
    for grade in ("A", "B"):
        sub = merged[merged["Expert_Grade"] == grade]
        grade_breakdown[f"grade_{grade}"] = {
            "count": int(len(sub)),
            "recall_at_0_5": round(float((sub["pred_prob"] >= 0.5).mean()), 4),
            "recall_at_0_75": round(float((sub["pred_prob"] >= 0.75).mean()), 4),
            "median_prob": round(float(sub["pred_prob"].median()), 4),
        }

    disc_sub = merged[(merged["label"] == 1) & (merged["disc_deflector"] == True)]
    nondisc_sub = merged[(merged["label"] == 1) & (merged["disc_deflector"] == False)]
    disc_breakdown = {
        "disc_deflector_true": {
            "count": int(len(disc_sub)),
            "recall_at_0_5": round(float((disc_sub["pred_prob"] >= 0.5).mean()), 4),
            "recall_at_0_75": round(float((disc_sub["pred_prob"] >= 0.75).mean()), 4),
        },
        "disc_deflector_false": {
            "count": int(len(nondisc_sub)),
            "recall_at_0_5": round(float((nondisc_sub["pred_prob"] >= 0.5).mean()), 4),
            "recall_at_0_75": round(float((nondisc_sub["pred_prob"] >= 0.75).mean()), 4),
        },
    }

    # 3. Completeness vs. Einstein Radius (theta_E)
    pos_with_re = merged[(merged["label"] == 1) & (merged["mass_einstein_radius"].notna())].copy()
    bins = [0.0, 0.6, 0.9, 1.2, 1.6, 10.0]
    bin_labels = ["<0.6\"", "0.6-0.9\"", "0.9-1.2\"", "1.2-1.6\"", ">1.6\""]
    pos_with_re["re_bin"] = pd.cut(pos_with_re["mass_einstein_radius"], bins=bins, labels=bin_labels)
    theta_e_bins = []
    for lbl in bin_labels:
        bsub = pos_with_re[pos_with_re["re_bin"] == lbl]
        if len(bsub) == 0:
            continue
        theta_e_bins.append(
            {
                "bin": lbl,
                "count": int(len(bsub)),
                "recall_at_0_5": round(float((bsub["pred_prob"] >= 0.5).mean()), 4),
                "recall_at_0_75": round(float((bsub["pred_prob"] >= 0.75).mean()), 4),
                "median_prob": round(float(bsub["pred_prob"].median()), 4),
            }
        )

    # 4. Completeness vs. Deflector Photo-z
    pos_with_z = merged[(merged["label"] == 1) & (merged["eclipse_median_phz"].notna())].copy()
    z_bins = [0.0, 0.3, 0.5, 0.7, 1.0, 5.0]
    z_labels = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0", ">1.0"]
    pos_with_z["z_bin"] = pd.cut(pos_with_z["eclipse_median_phz"], bins=z_bins, labels=z_labels)
    z_breakdown = []
    for lbl in z_labels:
        zsub = pos_with_z[pos_with_z["z_bin"] == lbl]
        if len(zsub) == 0:
            continue
        z_breakdown.append(
            {
                "z_bin": lbl,
                "count": int(len(zsub)),
                "recall_at_0_5": round(float((zsub["pred_prob"] >= 0.5).mean()), 4),
                "recall_at_0_75": round(float((zsub["pred_prob"] >= 0.75).mean()), 4),
            }
        )

    # 5. Plot Completeness vs theta_E + Top 4 Grade X False Positives
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot([d["fpr_grade_x"] for d in sweep], [d["tpr_recall"] for d in sweep], "o-", color="#38bdf8")
    for d in sweep:
        ax1.annotate(f"τ={d['threshold']:.2f}", (d["fpr_grade_x"], d["tpr_recall"]), textcoords="offset points", xytext=(5, -5), fontsize=8)
    ax1.set_title("ECLIPSE D4EquivariantResNet: Operating Points (TPR vs Grade X FPR)")
    ax1.set_xlabel("Grade X False Positive Rate (FPR)")
    ax1.set_ylabel("Grade A/B Recall (TPR)")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 2:])
    xs = np.arange(len(theta_e_bins))
    ax2.bar(xs - 0.18, [b["recall_at_0_5"] for b in theta_e_bins], width=0.36, label="τ=0.50", color="#d4af37")
    ax2.bar(xs + 0.18, [b["recall_at_0_75"] for b in theta_e_bins], width=0.36, label="τ=0.75", color="#10b981")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{b['bin']}\n(n={b['count']})" for b in theta_e_bins], fontsize=8)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("Recall vs. PyAutoLens Einstein Radius (θ_E)")
    ax2.set_ylabel("Recall")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.3)

    top_fps = merged[merged["label"] == 0].sort_values("pred_prob", ascending=False).head(4)
    for idx in range(4):
        ax = fig.add_subplot(gs[1, idx])
        if idx < len(top_fps):
            row = top_fps.iloc[idx]
            img = Image.open(row["image_path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(
                f"Grade X FP: {row['candidate_id']}\nP={row['pred_prob']:.3f} | SWC={row['SWC_score']:.2f}",
                fontsize=8,
            )
        ax.axis("off")

    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_test_candidates": int(len(merged)),
        "threshold_sweep": sweep,
        "grade_breakdown": grade_breakdown,
        "disc_deflector_breakdown": disc_breakdown,
        "completeness_vs_theta_e": theta_e_bins,
        "completeness_vs_photo_z": z_breakdown,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    analyze_eclipse()
