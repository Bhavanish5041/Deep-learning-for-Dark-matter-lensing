"""Score and rank the 9,010 unconfirmed ECLIPSE Grade C ('possible lens') systems using D4EquivariantResNet."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.survey_dataset import SurveyCutoutDataset
from src.models.equivariant_cnn import build_equivariant_cnn


def build_grade_c_manifest(
    catalogue_csv: Path = Path(
        "data/euclid_eclipse/catalogues/ECLIPSE_object_catalogue/ECLIPSE_object_catalogue.csv"
    ),
    grade_c_dir: Path = Path("data/euclid_eclipse/images/colour_images/grade_C"),
) -> pd.DataFrame:
    cat = pd.read_csv(catalogue_csv)
    id_to_img: Dict[str, str] = {}
    for p in grade_c_dir.glob("*.jpg"):
        m = re.match(r"^\d+_(EUCL-DR1-[A-Z0-9]+)$", p.stem)
        if m:
            id_to_img[m.group(1)] = str(p)

    sub = cat[cat["Expert_Grade"] == "C"].copy()
    sub["image_path"] = sub["Unique_Identifier"].map(id_to_img)
    sub = sub[sub["image_path"].notna()].copy()
    sub["candidate_id"] = sub["Unique_Identifier"]
    sub["label"] = 0  # placeholder for Dataset compatibility
    sub["ra"] = sub["RA_obj"]
    sub["dec"] = sub["DEC_obj"]
    sub["survey"] = "euclid_eclipse_grade_C"
    return sub.reset_index(drop=True)


@torch.no_grad()
def score_grade_c(
    checkpoint_path: Path = Path("models/eclipse_d4_equivariant.pt"),
    out_csv: Path = Path("reports/eclipse_grade_c_ranked.csv"),
    out_json: Path = Path("reports/eclipse_grade_c_summary.json"),
    out_fig: Path = Path("reports/figures/eclipse_top_grade_c_candidates.png"),
    batch_size: int = 128,
) -> Dict[str, object]:
    df = build_grade_c_manifest()
    ds = SurveyCutoutDataset(
        df, split=None, target_shape=(128, 128), normalizer=None, augment_d4=False
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_equivariant_cnn(in_channels=3, base_channels=16, dropout=0.3).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    probs: List[float] = []
    for x, _ in loader:
        logits = model(x.to(device))
        probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    df["pred_prob"] = probs
    keep_cols = [
        "candidate_id",
        "ra",
        "dec",
        "pred_prob",
        "Expert_Score",
        "Ensemble_score",
        "SWC_score",
        "SWR_score",
        "disc_deflector",
        "desi_deflector_specz",
        "image_path",
    ]
    ranked = df[keep_cols].sort_values("pred_prob", ascending=False).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_csv, index=False)

    # Plot top 8 Grade C candidates
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(
        "Top 8 ECLIPSE Grade C Candidates Ranked by D4EquivariantResNet",
        fontsize=13,
        fontweight="bold",
    )
    for i, ax in enumerate(axes.flat):
        if i < len(ranked):
            r = ranked.iloc[i]
            img = Image.open(r["image_path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(
                f"#{i+1} {r['candidate_id']}\nP={r['pred_prob']:.4f} | Ens={r['Ensemble_score']:.2f} | SWC={r['SWC_score']:.2f}",
                fontsize=8,
            )
        ax.axis("off")
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_grade_c_scored": int(len(ranked)),
        "count_ge_0_90": int((ranked["pred_prob"] >= 0.90).sum()),
        "count_ge_0_75": int((ranked["pred_prob"] >= 0.75).sum()),
        "count_ge_0_50": int((ranked["pred_prob"] >= 0.50).sum()),
        "median_prob": round(float(ranked["pred_prob"].median()), 4),
        "corr_with_expert_score": round(float(ranked["pred_prob"].corr(ranked["Expert_Score"])), 4),
        "corr_with_ensemble_score": round(float(ranked["pred_prob"].corr(ranked["Ensemble_score"])), 4),
        "top_10_candidates": ranked[
            ["candidate_id", "ra", "dec", "pred_prob", "Expert_Score", "Ensemble_score", "SWC_score"]
        ].head(10).to_dict(orient="records"),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    score_grade_c()
