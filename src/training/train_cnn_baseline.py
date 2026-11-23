"""Training script for CNN baseline on multi-band strong gravitational lensing candidates.

Features:
- Reproducible execution with fixed random seeds.
- GPU acceleration when available, with automatic CPU fallback.
- Binary cross-entropy with logits (BCEWithLogitsLoss).
- Class imbalance handling (7 positive vs 175 negative training candidates, a 1:25 ratio):
  Supported strategies:
  1. 'class_weighted' (default): pos_weight = N_neg / N_pos = 25.0.
  2. 'weighted_sampler': WeightedRandomSampler for training batches.
  Strictly avoids resampling or altering validation/test sets to preserve natural class priors.
- Validation loss tracking with early stopping.
- Comprehensive checkpointing saving model state, configuration, and fitted normalization parameters.
- Training history logging to CSV and loss-curve visualization.
- One-time test set evaluation with confusion matrix, precision, recall, F1, PR-AUC, and ROC-AUC.
- Statistical uncertainty notice for the test split (N_pos = 1 candidate).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import StrongLensDataset
from src.data.fits_loader import CANONICAL_FILTERS
from src.data.preprocessing import AstronomicalNormalizer
from src.models.cnn_baseline import CompactResNet, build_cnn_baseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute standard binary classification evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0.0
    )

    # ROC-AUC and PR-AUC require at least one positive and one negative sample
    has_both_classes = len(np.unique(y_true)) > 1
    if has_both_classes:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": threshold,
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip_grad_norm: float = 1.0,
) -> float:
    """Run one training epoch and return average training loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device).float()

        optimizer.zero_grad()
        logits = model(images, squeeze=True)
        loss = criterion(logits, labels)

        loss.backward()
        if clip_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate model on a dataset and return loss, metrics, true labels, and predicted probabilities."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    all_targets = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device).float()

        logits = model(images, squeeze=True)
        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits)

        total_loss += loss.item()
        num_batches += 1

        all_targets.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / max(num_batches, 1)
    y_true = np.concatenate(all_targets) if all_targets else np.array([])
    y_prob = np.concatenate(all_probs) if all_probs else np.array([])

    metrics = compute_metrics(y_true, y_prob)
    return avg_loss, metrics, y_true, y_prob


def plot_loss_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    output_path: Union[str, Path] = "reports/figures/cnn_baseline_loss_curve.png",
) -> Path:
    """Plot and save training and validation loss curves across epochs."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0e1117")
    ax.set_facecolor("#161b22")

    epochs = history_df["epoch"]
    ax.plot(epochs, history_df["train_loss"], label="Train Loss (Weighted)", color="#29b6f6", linewidth=2.0)
    ax.plot(epochs, history_df["val_loss"], label="Val Loss (Standard)", color="#00e676", linewidth=2.0)

    # Highlight best early stopping checkpoint epoch
    best_row = history_df[history_df["epoch"] == best_epoch]
    if not best_row.empty:
        best_val = best_row["val_loss"].iloc[0]
        ax.axvline(best_epoch, color="#ffcc00", linestyle="--", alpha=0.8, label=f"Best Checkpoint (Epoch {best_epoch})")
        ax.scatter([best_epoch], [best_val], color="#ffcc00", s=80, zorder=5)

    ax.set_title("CNN Baseline Training & Validation Loss Curves", color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", color="white")
    ax.set_ylabel("Loss (BCE with Logits)", color="white")
    ax.tick_params(colors="white")
    ax.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    ax.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

    plt.tight_layout()
    plt.savefig(out_p, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved loss curve figure to {out_p}")
    return out_p


def plot_test_evaluation(
    cm: List[List[int]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metrics: Dict[str, Any],
    output_path: Union[str, Path] = "reports/figures/cnn_baseline_test_evaluation.png",
) -> Path:
    """Plot test set confusion matrix and predicted probability distribution."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0e1117")
    ax1.set_facecolor("#161b22")
    ax2.set_facecolor("#161b22")

    # 1. Confusion Matrix
    cm_arr = np.array(cm)
    im = ax1.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    ax1.set_title("Test Confusion Matrix (Threshold = 0.5)", color="white", fontsize=11, fontweight="bold")
    tick_marks = [0, 1]
    ax1.set_xticks(tick_marks)
    ax1.set_yticks(tick_marks)
    ax1.set_xticklabels(["Pred Neg (0)", "Pred Pos (1)"], color="white")
    ax1.set_yticklabels(["True Neg (0)", "True Pos (1)"], color="white")

    for i in range(2):
        for j in range(2):
            val = cm_arr[i, j]
            text_color = "white" if val > cm_arr.max() / 2 else "black"
            ax1.text(j, i, format(val, "d"), ha="center", va="center", color=text_color, fontsize=14, fontweight="bold")

    ax1.tick_params(colors="white")

    # 2. Predicted Probabilities Scatter / Histogram
    pos_probs = y_prob[y_true == 1]
    neg_probs = y_prob[y_true == 0]

    ax2.scatter(
        np.zeros_like(neg_probs) + 0.05 * np.random.randn(len(neg_probs)),
        neg_probs,
        color="#40c4ff",
        alpha=0.7,
        label=f"Negatives (N={len(neg_probs)})",
        s=40,
    )
    ax2.scatter(
        np.ones_like(pos_probs),
        pos_probs,
        color="#00e676",
        s=120,
        marker="*",
        label=f"Positives (N={len(pos_probs)})",
        zorder=5,
    )
    ax2.axhline(0.5, color="#ffcc00", linestyle="--", label="Decision Threshold (0.5)")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Candidate Negatives (0)", "Positive Lenses (1)"], color="white")
    ax2.set_ylabel("Predicted Probability P(lens)", color="white")
    ax2.set_title("Test Set Candidate Predictions", color="white", fontsize=11, fontweight="bold")
    ax2.set_ylim(-0.05, 1.05)
    ax2.tick_params(colors="white")
    ax2.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white", loc="upper left")

    plt.suptitle(
        f"Test Evaluation Summary (N=38 candidates: 1 Positive, 37 Negatives)\n"
        f"Recall: {metrics['recall']:.2f} | Precision: {metrics['precision']:.2f} | ROC-AUC: {metrics['roc_auc']:.2f}",
        fontsize=12,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(out_p, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved test evaluation figure to {out_p}")
    return out_p


def train_cnn_baseline(
    train_manifest: Union[str, Path] = "data/manifests/splits/train_manifest.csv",
    val_manifest: Union[str, Path] = "data/manifests/splits/val_manifest.csv",
    test_manifest: Union[str, Path] = "data/manifests/splits/test_manifest.csv",
    output_model_path: Union[str, Path] = "models/cnn_baseline_best.pt",
    history_csv_path: Union[str, Path] = "reports/cnn_baseline_training_history.csv",
    test_metrics_path: Union[str, Path] = "reports/cnn_baseline_test_metrics.json",
    loss_curve_path: Union[str, Path] = "reports/figures/cnn_baseline_loss_curve.png",
    test_eval_plot_path: Union[str, Path] = "reports/figures/cnn_baseline_test_evaluation.png",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    min_delta: float = 1e-4,
    imbalance_strategy: str = "class_weighted",
    base_channels: int = 32,
    dropout: float = 0.3,
    target_shape: Tuple[int, int] = (128, 128),
    augment_d4: bool = False,
    seed: int = 42,
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Train the CNN baseline with early stopping and evaluate once on the test split.

    Args:
        train_manifest: Path to train_manifest.csv.
        val_manifest: Path to val_manifest.csv.
        test_manifest: Path to test_manifest.csv.
        output_model_path: Destination for best model checkpoint.
        history_csv_path: Destination for training history CSV.
        test_metrics_path: Destination for test evaluation metrics JSON.
        loss_curve_path: Destination for loss-curve plot.
        test_eval_plot_path: Destination for test evaluation figure.
        epochs: Maximum number of training epochs.
        batch_size: DataLoader batch size.
        lr: AdamW initial learning rate.
        weight_decay: L2 regularization penalty.
        patience: Early stopping patience epochs.
        min_delta: Minimum validation loss improvement to reset patience.
        imbalance_strategy: 'class_weighted' (pos_weight), 'weighted_sampler', or 'none'.
        base_channels: Initial channel width for CompactResNet.
        dropout: Head dropout probability.
        target_shape: Cutout spatial dimensions (height, width).
        augment_d4: Enable on-the-fly D4 dihedral data augmentation for training split.
        seed: Random seed.
        base_dir: Base directory for relative file paths.

    Returns:
        Dictionary containing training summary, best validation metrics, and test evaluation.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Executing CNN baseline on device: {device} (seed={seed})")

    # 1. Fit AstronomicalNormalizer exclusively on training split (ZERO test/val leakage)
    logger.info("Fitting AstronomicalNormalizer strictly on training split...")
    normalizer = AstronomicalNormalizer(mode="minmax")
    normalizer.fit(train_manifest, base_dir=base_dir)

    # 2. Build Datasets
    if augment_d4:
        logger.info(f"D4 dihedral data augmentation ENABLED for training split (seed={seed}).")
    else:
        logger.info("D4 dihedral data augmentation DISABLED.")

    train_dataset = StrongLensDataset(
        manifest=train_manifest,
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=augment_d4,
        augment_seed=seed,
        base_dir=base_dir,
    )
    val_dataset = StrongLensDataset(
        manifest=val_manifest,
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=False,
        base_dir=base_dir,
    )
    test_dataset = StrongLensDataset(
        manifest=test_manifest,
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=False,
        base_dir=base_dir,
    )

    n_train = len(train_dataset)
    train_labels = [c["label"] for c in train_dataset.candidates]
    n_pos = sum(train_labels)
    n_neg = n_train - n_pos

    logger.info(f"Dataset split sizes (candidates): Train={n_train} ({n_pos} pos, {n_neg} neg), Val={len(val_dataset)}, Test={len(test_dataset)}")

    # 3. Setup Class Imbalance Handling
    pos_weight_val = float(n_neg / max(n_pos, 1))
    logger.info(f"Class imbalance ratio N_neg/N_pos = {n_neg}/{n_pos} = {pos_weight_val:.2f}:1")

    train_sampler = None
    if imbalance_strategy == "weighted_sampler":
        class_sample_counts = [n_neg, n_pos]
        weights = [1.0 / class_sample_counts[lbl] for lbl in train_labels]
        train_sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
        )
        train_criterion = nn.BCEWithLogitsLoss()
        logger.info("Using WeightedRandomSampler for training batches (unweighted BCE loss).")
    elif imbalance_strategy == "class_weighted":
        pos_weight_tensor = torch.tensor([pos_weight_val], device=device)
        train_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        logger.info(f"Using class-weighted loss with pos_weight={pos_weight_val:.2f}.")
    else:
        train_criterion = nn.BCEWithLogitsLoss()
        logger.info("Using standard unweighted BCEWithLogitsLoss.")

    # Validation criterion is always standard unweighted BCE to track true likelihood without artificial scaling
    val_criterion = nn.BCEWithLogitsLoss()

    # 4. Build DataLoaders
    # Note: Validation and Test loaders MUST NEVER be resampled or oversampled!
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 5. Build Model
    model = build_cnn_baseline(
        in_channels=len(CANONICAL_FILTERS),
        base_channels=base_channels,
        layers=(2, 2, 2),
        dropout=dropout,
    ).to(device)

    model_config = model.get_config()
    logger.info(f"Initialized {model_config['model_type']} ({model_config['total_parameters']:,} parameters).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # 6. Training Loop with Early Stopping
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    out_model_p = Path(output_model_path)
    out_model_p.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"{'Epoch':<6} {'Train Loss':>12} {'Val Loss':>12} {'Val PR-AUC':>12} {'Val F1':>10} {'LR':>10} {'Patience':>8}")
    print("-" * 78)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=train_criterion,
            device=device,
        )

        val_loss, val_metrics, _, _ = evaluate_dataset(
            model=model,
            dataloader=val_loader,
            criterion=val_criterion,
            device=device,
        )

        curr_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        # Check early stopping condition
        is_best = val_loss < (best_val_loss - min_delta)
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            # Save full checkpoint with model config and fitted normalizer parameters
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "model_config": model_config,
                "normalizer_params": normalizer.to_dict(),
                "seed": seed,
                "imbalance_strategy": imbalance_strategy,
                "pos_weight": pos_weight_val,
                "target_shape": target_shape,
                "augment_d4": augment_d4,
            }
            torch.save(checkpoint, out_model_p)
        else:
            patience_counter += 1

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_pr_auc": round(val_metrics["pr_auc"], 4) if pd.notna(val_metrics["pr_auc"]) else None,
            "val_roc_auc": round(val_metrics["roc_auc"], 4) if pd.notna(val_metrics["roc_auc"]) else None,
            "val_precision": round(val_metrics["precision"], 4),
            "val_recall": round(val_metrics["recall"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "lr": f"{curr_lr:.1e}",
            "is_best": is_best,
            "patience": f"{patience_counter}/{patience}",
        })

        pr_auc_str = f"{val_metrics['pr_auc']:.4f}" if pd.notna(val_metrics['pr_auc']) else "N/A"
        marker = " *" if is_best else ""
        print(f"{epoch:<6d} {train_loss:>12.5f} {val_loss:>12.5f} {pr_auc_str:>12} {val_metrics['f1']:>10.4f} {curr_lr:>10.1e} {patience_counter:>5d}/{patience}{marker}")

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch} epochs (best validation loss at epoch {best_epoch}: {best_val_loss:.5f}).")
            break

    print("=" * 78 + "\n")

    # 7. Save Training History CSV & Loss Curves
    history_df = pd.DataFrame(history)
    hist_p = Path(history_csv_path)
    hist_p.parent.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(hist_p, index=False)
    logger.info(f"Saved training history to {hist_p}")

    plot_loss_curves(history_df, best_epoch=best_epoch, output_path=loss_curve_path)

    # 8. Load Best Checkpoint for One-Time Test Evaluation
    logger.info(f"Loading best checkpoint from epoch {best_epoch} for test set evaluation...")
    best_ckpt = torch.load(out_model_p, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_metrics, test_y_true, test_y_prob = evaluate_dataset(
        model=model,
        dataloader=test_loader,
        criterion=val_criterion,
        device=device,
    )

    # 9. Test Metrics & Statistical Uncertainty Reporting
    warning_text = (
        "CRITICAL TEST STATISTICAL UNCERTAINTY NOTICE:\n"
        "  The test set contains ONLY 1 positive lens candidate (and 37 candidate negatives).\n"
        "  Because N_pos = 1, recall can only be 0.0 or 1.0 (a single error changes recall by 100%).\n"
        "  ROC-AUC and PR-AUC depend entirely on the relative ranking of this single positive.\n"
        "  These test results serve strictly to verify pipeline correctness and must NOT be\n"
        "  interpreted as a statistically robust or scientifically meaningful performance benchmark."
    )
    print("\n" + "!" * 80)
    print(warning_text)
    print("!" * 80 + "\n")

    test_report = {
        "dataset_summary": {
            "train_candidates": n_train,
            "train_positives": n_pos,
            "train_negatives": n_neg,
            "val_candidates": len(val_dataset),
            "test_candidates": len(test_dataset),
            "test_positives": int((test_y_true == 1).sum()),
            "test_negatives": int((test_y_true == 0).sum()),
        },
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "statistical_limitation_warning": warning_text,
    }

    test_metrics_p = Path(test_metrics_path)
    test_metrics_p.parent.mkdir(parents=True, exist_ok=True)
    with open(test_metrics_p, "w") as f:
        json.dump(test_report, f, indent=2)
    logger.info(f"Saved test metrics report to {test_metrics_p}")

    plot_test_evaluation(
        cm=test_metrics["confusion_matrix"],
        y_true=test_y_true,
        y_prob=test_y_prob,
        metrics=test_metrics,
        output_path=test_eval_plot_path,
    )

    print("Test Evaluation Summary:")
    print(f"  Confusion Matrix: {test_metrics['confusion_matrix']} [TN={test_metrics['tn']}, FP={test_metrics['fp']}, FN={test_metrics['fn']}, TP={test_metrics['tp']}]")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}" if pd.notna(test_metrics['roc_auc']) else "  ROC-AUC:   N/A")
    print(f"  PR-AUC:    {test_metrics['pr_auc']:.4f}" if pd.notna(test_metrics['pr_auc']) else "  PR-AUC:    N/A")

    return test_report


def main():
    parser = argparse.ArgumentParser(description="Train CNN baseline on multi-band strong lens finding dataset")
    parser.add_argument("--train-manifest", type=str, default="data/manifests/splits/train_manifest.csv")
    parser.add_argument("--val-manifest", type=str, default="data/manifests/splits/val_manifest.csv")
    parser.add_argument("--test-manifest", type=str, default="data/manifests/splits/test_manifest.csv")
    parser.add_argument("--model-out", type=str, default="models/cnn_baseline_best.pt")
    parser.add_argument("--history-out", type=str, default="reports/cnn_baseline_training_history.csv")
    parser.add_argument("--metrics-out", type=str, default="reports/cnn_baseline_test_metrics.json")
    parser.add_argument("--loss-plot", type=str, default="reports/figures/cnn_baseline_loss_curve.png")
    parser.add_argument("--test-plot", type=str, default="reports/figures/cnn_baseline_test_evaluation.png")
    parser.add_argument("--epochs", type=int, default=10, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--imbalance-strategy", type=str, default="class_weighted", choices=["class_weighted", "weighted_sampler", "none"])
    parser.add_argument("--augment-d4", action="store_true", help="Enable on-the-fly D4 dihedral data augmentation for training split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_cnn_baseline(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        output_model_path=args.model_out,
        history_csv_path=args.history_out,
        test_metrics_path=args.metrics_out,
        loss_curve_path=args.loss_plot,
        test_eval_plot_path=args.test_plot,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        imbalance_strategy=args.imbalance_strategy,
        augment_d4=args.augment_d4,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
