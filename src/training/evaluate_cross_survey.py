"""Zero-shot cross-survey transfer evaluation: DESI Legacy Survey DR10 <-> Euclid ECLIPSE DR1.

Evaluates:
  1. Ground -> Space: Legacy-trained models tested on Euclid ECLIPSE DR1 test split (n=2,649)
  2. Space -> Ground: ECLIPSE-trained models tested on Legacy Survey DR10 test split (n=363)

Aligns channel ordering between Legacy [g, r, z] and ECLIPSE [R, G, B] (i.e. [z, r, g]).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.survey_dataset import get_survey_dataloaders
from src.models.cnn_baseline import build_cnn_baseline
from src.models.equivariant_cnn import build_equivariant_cnn
from src.models.resnet18_baseline import build_resnet18_baseline
from src.training.train_legacy_baseline import compute_metrics


def _build_model(arch: str, base_channels: int, ckpt: Path, device: torch.device):
    if arch == "compact":
        model = build_cnn_baseline(in_channels=3, dropout=0.3)
    elif arch == "resnet18":
        model = build_resnet18_baseline(in_channels=3, dropout=0.3)
    elif arch == "equivariant":
        model = build_equivariant_cnn(in_channels=3, base_channels=base_channels, dropout=0.3)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    return model


@torch.no_grad()
def _eval_loader(model, loader, device: torch.device, flip_channels: bool = False) -> Dict[str, object]:
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for x, y in loader:
        if flip_channels:
            x = x[:, [2, 1, 0], :, :]
        logits = model(x.to(device))
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(ps)
    return compute_metrics(y_true, y_prob, threshold=0.5)


def run_cross_survey_benchmark(
    legacy_manifest: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    eclipse_manifest: Path = Path("data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv"),
    out_json: Path = Path("reports/cross_survey_transfer_metrics.json"),
    out_fig: Path = Path("reports/figures/cross_survey_transfer.png"),
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    legacy_loaders = get_survey_dataloaders(
        manifest=legacy_manifest,
        batch_size=64,
        target_shape=(128, 128),
        use_normalizer=True,
        augment_d4=False,
        seed=42,
    )
    eclipse_loaders = get_survey_dataloaders(
        manifest=eclipse_manifest,
        batch_size=64,
        target_shape=(128, 128),
        use_normalizer=False,
        augment_d4=False,
        seed=42,
    )

    legacy_models = [
        ("CompactResNet+D4", "compact", 32, Path("models/legacy_compact_resnet_d4.pt")),
        ("ResNet18+D4", "resnet18", 64, Path("models/legacy_resnet18_d4.pt")),
        ("D4EquivariantResNet", "equivariant", 8, Path("models/legacy_d4_equivariant.pt")),
    ]
    eclipse_models = [
        ("CompactResNet+D4", "compact", 32, Path("models/eclipse_compact_resnet_d4.pt")),
        ("ResNet18+D4", "resnet18", 64, Path("models/eclipse_resnet18_d4.pt")),
        ("D4EquivariantResNet", "equivariant", 16, Path("models/eclipse_d4_equivariant.pt")),
    ]

    results: Dict[str, Dict[str, object]] = {
        "ground_to_space_legacy_to_eclipse": {},
        "space_to_ground_eclipse_to_legacy": {},
    }

    print("=== Direction 1: Ground -> Space (Legacy-trained -> ECLIPSE test, n=2649) ===")
    for name, arch, bc, ckpt in legacy_models:
        if not ckpt.exists():
            continue
        model = _build_model(arch, bc, ckpt, device)
        # Flip ECLIPSE [R, G, B] -> [B, G, R] to align with Legacy [g, r, z]
        m = _eval_loader(model, eclipse_loaders["test"], device, flip_channels=True)
        results["ground_to_space_legacy_to_eclipse"][name] = m
        print(f"  {name:22s}: ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | F1={m['f1']:.4f}")

    print("\n=== Direction 2: Space -> Ground (ECLIPSE-trained -> Legacy test, n=363) ===")
    for name, arch, bc, ckpt in eclipse_models:
        if not ckpt.exists():
            continue
        model = _build_model(arch, bc, ckpt, device)
        # Flip Legacy [g, r, z] -> [z, r, g] to align with ECLIPSE [R, G, B]
        m = _eval_loader(model, legacy_loaders["test"], device, flip_channels=True)
        results["space_to_ground_eclipse_to_legacy"][name] = m
        print(f"  {name:22s}: ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | F1={m['f1']:.4f}")

    # Plot comparison bar chart
    names = ["CompactResNet+D4", "ResNet18+D4", "D4EquivariantResNet"]
    in_domain_leg = [0.9459, 0.9467, 0.9008]
    in_domain_ecl = [0.7726, 0.8128, 0.8981]
    g2s = [results["ground_to_space_legacy_to_eclipse"][n]["roc_auc"] for n in names]
    s2g = [results["space_to_ground_eclipse_to_legacy"][n]["roc_auc"] for n in names]

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 1.5 * w, in_domain_leg, width=w, label="In-Domain: Legacy -> Legacy", color="#38bdf8")
    ax.bar(x - 0.5 * w, s2g, width=w, label="Cross-Survey: ECLIPSE -> Legacy", color="#f59e0b")
    ax.bar(x + 0.5 * w, in_domain_ecl, width=w, label="In-Domain: ECLIPSE -> ECLIPSE", color="#10b981")
    ax.bar(x + 1.5 * w, g2s, width=w, label="Cross-Survey: Legacy -> ECLIPSE", color="#ef4444")
    ax.axhline(0.5, linestyle="--", color="gray", alpha=0.6, label="Random (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Zero-Shot Cross-Survey Transfer: DESI Legacy DR10 <-> Euclid ECLIPSE DR1")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    run_cross_survey_benchmark()
