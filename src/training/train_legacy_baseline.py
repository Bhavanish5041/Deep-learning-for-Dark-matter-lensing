"""Train and evaluate CompactResNet or ResNet18Baseline on multi-survey cutouts.

Supports DESI Legacy Survey DR10 (`data/legacy_survey/manifests/legacy_dataset_manifest.csv`)
and Euclid ECLIPSE DR1 (`data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv`).
Computes ROC-AUC, PR-AUC, F1, Precision, Recall, Confusion Matrix, and logs the
highest-confidence false positives for contaminant analysis.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.survey_dataset import get_survey_dataloaders
from src.models.cnn_baseline import build_cnn_baseline
from src.models.equivariant_cnn import build_equivariant_cnn
from src.models.lens_vit import build_lens_vit
from src.models.resnet18_baseline import build_resnet18_baseline


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float((tp + tn) / max(len(y_true), 1)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": threshold,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_y.append(y.cpu().numpy())
        all_p.append(probs)
    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)
    return total_loss / max(len(y_true), 1), y_true, y_prob


def train_survey_model(
    manifest_path: Path,
    arch: str = "compact",
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 5e-4,
    patience: int = 4,
    augment_d4: bool = True,
    use_normalizer: bool = True,
    base_channels: int = 8,
    seed: int = 42,
    checkpoint_path: Path = Path("models/legacy_compact_resnet_d4.pt"),
    history_path: Path = Path("reports/legacy_compact_resnet_d4_history.csv"),
    metrics_path: Path = Path("reports/legacy_compact_resnet_d4_metrics.json"),
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders = get_survey_dataloaders(
        manifest=manifest_path,
        batch_size=batch_size,
        target_shape=(128, 128),
        use_normalizer=use_normalizer,
        augment_d4=augment_d4,
        seed=seed,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    train_labels = np.array([r["label"] for r in train_loader.dataset.records])
    n_pos = int((train_labels == 1).sum())
    n_neg = int((train_labels == 0).sum())
    pos_weight_val = float(n_neg / max(n_pos, 1))

    if arch == "compact":
        model = build_cnn_baseline(in_channels=3, dropout=0.3).to(device)
    elif arch == "resnet18":
        model = build_resnet18_baseline(in_channels=3, dropout=0.3).to(device)
    elif arch == "equivariant":
        model = build_equivariant_cnn(in_channels=3, base_channels=base_channels, dropout=0.3).to(device)
    elif arch == "vit":
        model = build_lens_vit(in_channels=3, dropout=0.2).to(device)
    else:
        raise ValueError(f"Unsupported arch '{arch}'. Choose 'compact', 'resnet18', 'equivariant', or 'vit'.")

    train_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    eval_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, object]] = []
    t0 = time.time()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = train_criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        train_loss = running_loss / max(n_seen, 1)
        val_loss, val_y, val_p = evaluate(model, val_loader, eval_criterion, device)
        val_m = compute_metrics(val_y, val_p)
        scheduler.step(val_loss)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_roc_auc": round(float(val_m["roc_auc"]), 5),
            "val_pr_auc": round(float(val_m["pr_auc"]), 5),
            "val_f1": round(float(val_m["f1"]), 5),
            "is_best": is_best,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_roc_auc={val_m['roc_auc']:.4f} | "
            f"val_pr_auc={val_m['pr_auc']:.4f} | val_f1={val_m['f1']:.4f}"
        )
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    runtime = round(time.time() - t0, 2)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_y, test_p = evaluate(model, test_loader, eval_criterion, device)
    test_m = compute_metrics(test_y, test_p)

    # Identify top false positives in test set for contaminant analysis
    test_records = test_loader.dataset.records
    fp_list = []
    for rec, yt, yp in zip(test_records, test_y, test_p):
        if int(yt) == 0:
            fp_list.append(
                {
                    "candidate_id": rec["candidate_id"],
                    "ra": rec["ra"],
                    "dec": rec["dec"],
                    "predicted_prob": round(float(yp), 5),
                }
            )
    fp_list.sort(key=lambda d: -d["predicted_prob"])

    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)

    summary = {
        "arch": arch,
        "manifest": str(manifest_path),
        "device": str(device),
        "augment_d4": augment_d4,
        "pos_weight": round(pos_weight_val, 4),
        "train_counts": {"total": len(train_labels), "pos": n_pos, "neg": n_neg},
        "val_count": len(val_loader.dataset),
        "test_counts": {
            "total": len(test_y),
            "pos": int((test_y == 1).sum()),
            "neg": int((test_y == 0).sum()),
        },
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "test_loss": round(test_loss, 5),
        "test_metrics": test_m,
        "top_false_positives": fp_list[:15],
        "runtime_seconds": runtime,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nTest Results ({arch}): ROC-AUC={test_m['roc_auc']:.4f}, "
        f"PR-AUC={test_m['pr_auc']:.4f}, F1={test_m['f1']:.4f}, "
        f"TP={test_m['tp']}, FP={test_m['fp']}, FN={test_m['fn']}, TN={test_m['tn']}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline CNN on Legacy Survey or ECLIPSE.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    )
    parser.add_argument("--arch", choices=["compact", "resnet18", "equivariant", "vit"], default="compact")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--no-d4", action="store_true")
    parser.add_argument("--no-normalizer", action="store_true")
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/legacy_compact_resnet_d4.pt"))
    parser.add_argument("--history", type=Path, default=Path("reports/legacy_compact_resnet_d4_history.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/legacy_compact_resnet_d4_metrics.json"))
    args = parser.parse_args()

    train_survey_model(
        manifest_path=args.manifest,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        augment_d4=not args.no_d4,
        use_normalizer=not args.no_normalizer,
        base_channels=args.base_channels,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        history_path=args.history,
        metrics_path=args.metrics,
    )


if __name__ == "__main__":
    main()
