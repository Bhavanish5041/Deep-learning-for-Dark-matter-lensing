"""Cross-survey Unsupervised Domain Adaptation (DANN + MMD) with angular-scale alignment.

Evaluates:
  1. Angular-scale FOV alignment (matching 10"x10" FOV: Legacy center 38x38 -> 96x96;
     ECLIPSE center 100x100 -> 96x96 without 14px black border) + per-cutout z-score norm
  2. Unsupervised Domain Adaptation (DANN Gradient Reversal + Multi-Kernel RBF MMD)
     using unlabeled target-domain training images.

Tests both directions:
  - Ground -> Space: Legacy DR10 (source) -> Euclid ECLIPSE DR1 (target)
  - Space -> Ground: Euclid ECLIPSE DR1 (source) -> Legacy DR10 (target)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.survey_dataset import get_survey_dataloaders
from src.models.cnn_baseline import build_cnn_baseline
from src.models.domain_adaptation import DomainAdaptiveClassifier, mmd_rbf_loss
from src.training.train_legacy_baseline import compute_metrics, set_seed


def align_survey_batch(
    x: torch.Tensor,
    survey: str,
    out_size: int = 96,
) -> torch.Tensor:
    """Align FOV to 10\"x10\", align [R, G, B] ordering, and apply per-image z-score norm."""
    if survey == "legacy":
        # Legacy (3, 128, 128) at 0.262"/px -> center 38x38 is ~10"x10"
        c = 128 // 2
        half = 19
        x = x[:, :, c - half : c + half, c - half : c + half]
        # [g, r, z] -> [z, r, g] to align with RGB
        x = x[:, [2, 1, 0], :, :]
    elif survey == "eclipse":
        # ECLIPSE (3, 128, 128) padded from 100x100 -> crop out 14px black border
        x = x[:, :, 14:114, 14:114]
    else:
        raise ValueError(f"Unknown survey: {survey}")

    x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    return (x - mean) / std


@torch.no_grad()
def evaluate_target(
    model: DomainAdaptiveClassifier,
    loader: DataLoader,
    survey: str,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for x, y in loader:
        x_al = align_survey_batch(x.to(device), survey=survey)
        logits, _, _ = model(x_al, grl_alpha=0.0)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(ps)
    return compute_metrics(y_true, y_prob, threshold=0.5)


def train_uda_experiment(
    source_survey: str,
    target_survey: str,
    source_loaders: Dict[str, DataLoader],
    target_loaders: Dict[str, DataLoader],
    epochs: int = 8,
    lr: float = 5e-4,
    lambda_dann: float = 0.3,
    lambda_mmd: float = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = build_cnn_baseline(in_channels=3, dropout=0.3)
    model = DomainAdaptiveClassifier(backbone, arch="compact").to(device)

    train_labels = np.array([r["label"] for r in source_loaders["train"].dataset.records])
    n_pos = int((train_labels == 1).sum())
    n_neg = int((train_labels == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)

    cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dom_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    use_uda = (lambda_dann > 0.0) or (lambda_mmd > 0.0)
    best_src_auc = -1.0
    best_state = None
    t0 = time.time()

    src_loader = source_loaders["train"]
    tgt_loader = target_loaders["train"]
    max_steps = min(len(src_loader), len(tgt_loader)) if source_survey == "eclipse" else len(src_loader)

    for epoch in range(1, epochs + 1):
        model.train()
        p = epoch / max(epochs, 1)
        grl_alpha = float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0) if use_uda else 0.0

        tgt_iter = iter(tgt_loader)
        total_cls, total_dom, total_mmd, steps = 0.0, 0.0, 0.0, 0

        for step_idx, (xs, ys) in enumerate(src_loader):
            if step_idx >= max_steps:
                break
            try:
                xt, _ = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader)
                xt, _ = next(tgt_iter)

            xs = align_survey_batch(xs.to(device), survey=source_survey)
            ys = ys.to(device)
            xt = align_survey_batch(xt.to(device), survey=target_survey)

            optimizer.zero_grad()
            src_logits, src_dom, src_feats = model(xs, grl_alpha=grl_alpha)
            loss_cls = cls_criterion(src_logits, ys)

            loss = loss_cls
            l_dom_val, l_mmd_val = 0.0, 0.0
            if use_uda:
                _, tgt_dom, tgt_feats = model(xt, grl_alpha=grl_alpha)
                dom_logits = torch.cat([src_dom, tgt_dom], dim=0)
                dom_labels = torch.cat(
                    [
                        torch.zeros(xs.size(0), device=device),
                        torch.ones(xt.size(0), device=device),
                    ],
                    dim=0,
                )
                loss_dom = dom_criterion(dom_logits, dom_labels)
                loss_mmd = mmd_rbf_loss(src_feats, tgt_feats)
                loss = loss_cls + lambda_dann * loss_dom + lambda_mmd * loss_mmd
                l_dom_val = float(loss_dom.item())
                l_mmd_val = float(loss_mmd.item())

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_cls += float(loss_cls.item())
            total_dom += l_dom_val
            total_mmd += l_mmd_val
            steps += 1

        src_val = evaluate_target(model, source_loaders["val"], source_survey, device)
        tgt_val = evaluate_target(model, target_loaders["val"], target_survey, device)
        if float(src_val["roc_auc"]) > best_src_auc:
            best_src_auc = float(src_val["roc_auc"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  [{source_survey}->{target_survey} | UDA={use_uda}] Ep {epoch:02d}/{epochs} | "
            f"cls={total_cls/steps:.4f} dom={total_dom/steps:.4f} mmd={total_mmd/steps:.4f} | "
            f"src_val_auc={src_val['roc_auc']:.4f} | tgt_val_auc={tgt_val['roc_auc']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    src_test = evaluate_target(model, source_loaders["test"], source_survey, device)
    tgt_test = evaluate_target(model, target_loaders["test"], target_survey, device)
    return {
        "source_survey": source_survey,
        "target_survey": target_survey,
        "use_uda": use_uda,
        "lambda_dann": lambda_dann,
        "lambda_mmd": lambda_mmd,
        "runtime_seconds": round(time.time() - t0, 2),
        "source_test": src_test,
        "target_test": tgt_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FOV-aligned + UDA cross-survey experiments.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-json", type=Path, default=Path("reports/domain_adaptation_results.json"))
    args = parser.parse_args()

    legacy_loaders = get_survey_dataloaders(
        manifest=Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
        batch_size=args.batch_size,
        target_shape=(128, 128),
        use_normalizer=True,
        augment_d4=True,
        seed=42,
    )
    eclipse_loaders = get_survey_dataloaders(
        manifest=Path("data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv"),
        batch_size=args.batch_size,
        target_shape=(128, 128),
        use_normalizer=False,
        augment_d4=True,
        seed=42,
    )

    results = {}
    for src_name, tgt_name, src_l, tgt_l in (
        ("legacy", "eclipse", legacy_loaders, eclipse_loaders),
        ("eclipse", "legacy", eclipse_loaders, legacy_loaders),
    ):
        print(f"\n=== {src_name.upper()} -> {tgt_name.upper()}: FOV Alignment Only ===")
        res_fov = train_uda_experiment(
            src_name, tgt_name, src_l, tgt_l,
            epochs=args.epochs, lambda_dann=0.0, lambda_mmd=0.0,
        )
        print(f"\n=== {src_name.upper()} -> {tgt_name.upper()}: FOV Alignment + UDA (DANN+MMD) ===")
        res_uda = train_uda_experiment(
            src_name, tgt_name, src_l, tgt_l,
            epochs=args.epochs, lambda_dann=0.3, lambda_mmd=0.5,
        )
        results[f"{src_name}_to_{tgt_name}"] = {
            "fov_aligned_only": res_fov,
            "fov_aligned_plus_uda": res_uda,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved domain adaptation results to {args.out_json}")


if __name__ == "__main__":
    main()
