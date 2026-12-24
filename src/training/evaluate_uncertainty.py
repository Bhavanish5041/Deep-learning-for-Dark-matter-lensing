"""Evaluate MC-Dropout epistemic uncertainty on LensViT across Legacy DR10 and ECLIPSE DR1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.data.survey_dataset import get_survey_dataloaders
from src.models.lens_vit import build_lens_vit


@torch.no_grad()
def eval_mc_dropout(
    manifest_path: Path,
    checkpoint_path: Path,
    use_normalizer: bool,
    n_samples: int = 10,
    batch_size: int = 64,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_survey_dataloaders(
        manifest=manifest_path,
        batch_size=batch_size,
        target_shape=(128, 128),
        use_normalizer=use_normalizer,
        augment_d4=False,
        seed=42,
    )
    model = build_lens_vit(in_channels=3, dropout=0.2).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    ys, means, stds = [], [], []
    for x, y in loaders["test"]:
        m, s = model.predict_with_uncertainty(x.to(device), n_samples=n_samples)
        means.append(m.cpu().numpy())
        stds.append(s.cpu().numpy())
        ys.append(y.numpy())

    y_true = np.concatenate(ys)
    mean_p = np.concatenate(means)
    std_p = np.concatenate(stds)
    y_pred = (mean_p >= 0.5).astype(int)

    tp_mask = (y_true == 1) & (y_pred == 1)
    tn_mask = (y_true == 0) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    correct_mask = tp_mask | tn_mask
    error_mask = fp_mask | fn_mask

    def _mean_std(mask: np.ndarray) -> float:
        return round(float(std_p[mask].mean()), 5) if mask.any() else 0.0

    # Selective prediction: keep lowest-uncertainty 80% of candidates
    q80 = np.quantile(std_p, 0.80)
    kept = std_p <= q80
    acc_all = float(correct_mask.mean())
    acc_80 = float(correct_mask[kept].mean())

    return {
        "total": int(len(y_true)),
        "mean_epistemic_std_correct": _mean_std(correct_mask),
        "mean_epistemic_std_errors": _mean_std(error_mask),
        "mean_epistemic_std_tp": _mean_std(tp_mask),
        "mean_epistemic_std_tn": _mean_std(tn_mask),
        "mean_epistemic_std_fp": _mean_std(fp_mask),
        "mean_epistemic_std_fn": _mean_std(fn_mask),
        "accuracy_100pct": round(acc_all, 4),
        "accuracy_confident_80pct": round(acc_80, 4),
        "selective_gain": round(acc_80 - acc_all, 4),
    }


def main() -> None:
    results = {
        "legacy_lens_vit_d4": eval_mc_dropout(
            Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
            Path("models/legacy_lens_vit_d4.pt"),
            use_normalizer=True,
        ),
        "eclipse_lens_vit_d4": eval_mc_dropout(
            Path("data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv"),
            Path("models/eclipse_lens_vit_d4.pt"),
            use_normalizer=False,
        ),
    }
    out_path = Path("reports/mc_dropout_uncertainty.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
