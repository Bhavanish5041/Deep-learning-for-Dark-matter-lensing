"""Retrain CompactResNet+D4 using all-sky Legacy DR10 field galaxies (Shards 000/001) as negatives.

Tests whether training with realistic all-sky DEV/SER/EXP/REX field negatives
eliminates the 'bright elliptical = lens' shortcut and drastically reduces
false-positive rates on unseen Shards 002+003 (~9,800 field galaxies).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.augmentation import D4Transform
from src.data.survey_dataset import ChannelAsinhNormalizer, load_fits_cube
from src.models import build_cnn_baseline
from src.training.evaluate_field_shards import bayes_discovery_precision, iter_fits_from_tar_shard
from src.training.train_legacy_baseline import compute_metrics, set_seed


def _load_shard_cubes(tar_path: Path, limit: int) -> List[np.ndarray]:
    cubes: List[np.ndarray] = []
    for _, batch_cubes in iter_fits_from_tar_shard(tar_path, batch_size=128):
        cubes.extend(batch_cubes)
        if len(cubes) >= limit:
            break
    return cubes[:limit]


class D4TensorDataset(torch.utils.data.Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, augment: bool = False, seed: int = 42):
        self.x = x
        self.y = y
        self.d4 = D4Transform(seed=seed) if augment else None

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        xi = self.x[idx]
        if self.d4 is not None:
            xi = self.d4(xi)
        return xi, self.y[idx]


def run_field_retrain(
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    shards_dir: Path = Path("data/legacy_survey/shards"),
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 5e-4,
    seed: int = 42,
    ckpt_out: Path = Path("models/legacy_compact_field_trained.pt"),
    metrics_out: Path = Path("reports/legacy_field_retrained_metrics.json"),
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(manifest_path)
    pos_train = [load_fits_cube(p) for p in df[(df["split"] == "train") & (df["label"] == 1)]["fits_path"]]
    pos_val = [load_fits_cube(p) for p in df[(df["split"] == "val") & (df["label"] == 1)]["fits_path"]]
    pos_test = [load_fits_cube(p) for p in df[(df["split"] == "test") & (df["label"] == 1)]["fits_path"]]

    # Realistic all-sky field negatives from Shard 000 (train) & Shard 001 (val)
    neg_train = _load_shard_cubes(shards_dir / "legacy_field_shard_000.tar.gz", limit=3500)
    neg_val = _load_shard_cubes(shards_dir / "legacy_field_shard_001.tar.gz", limit=1000)

    # Fit normalizer across random sample of train positives + train all-sky negatives
    rng = np.random.default_rng(seed)
    all_train_raw = pos_train + neg_train
    fit_idx = rng.choice(len(all_train_raw), size=min(600, len(all_train_raw)), replace=False)
    normalizer = ChannelAsinhNormalizer(mode="minmax", q_softening=2.0)
    normalizer.fit([all_train_raw[int(i)] for i in fit_idx])

    def _to_tensor(cubes: List[np.ndarray]) -> torch.Tensor:
        arrs = [np.ascontiguousarray(normalizer.transform(c), dtype=np.float32) for c in cubes]
        return torch.from_numpy(np.stack(arrs, axis=0))

    x_train = torch.cat([_to_tensor(pos_train), _to_tensor(neg_train)], dim=0)
    y_train = torch.cat([torch.ones(len(pos_train)), torch.zeros(len(neg_train))], dim=0)

    x_val = torch.cat([_to_tensor(pos_val), _to_tensor(neg_val)], dim=0)
    y_val = torch.cat([torch.ones(len(pos_val)), torch.zeros(len(neg_val))], dim=0)

    train_loader = DataLoader(D4TensorDataset(x_train, y_train, augment=True, seed=seed), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False)

    pos_weight = torch.tensor([len(neg_train) / max(len(pos_train), 1)], dtype=torch.float32, device=device)
    train_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    eval_crit = nn.BCEWithLogitsLoss()

    model = build_cnn_baseline(in_channels=3, dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_auc = -1.0
    best_epoch = 0
    t0 = time.time()
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = train_crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)

        model.eval()
        vl_loss, vys, vps = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl_loss += float(eval_crit(logits, yb).item()) * len(yb)
                vys.append(yb.cpu().numpy())
                vps.append(torch.sigmoid(logits).cpu().numpy())
        vy = np.concatenate(vys)
        vp = np.concatenate(vps)
        vm = compute_metrics(vy, vp)
        scheduler.step(vl_loss / len(vy))

        if float(vm["roc_auc"]) > best_val_auc:
            best_val_auc = float(vm["roc_auc"])
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_out)

        print(
            f"Epoch {epoch:02d}/{epochs} | tr_loss={tr_loss/len(y_train):.4f} | "
            f"val_loss={vl_loss/len(vy):.4f} | val_roc_auc={vm['roc_auc']:.4f} | "
            f"val_pr_auc={vm['pr_auc']:.4f} | val_f1={vm['f1']:.4f}"
        )

    # Load best checkpoint and evaluate on UNSEEN test positives + UNSEEN Shards 002 & 003
    model.load_state_dict(torch.load(ckpt_out, map_location=device))
    model.eval()

    x_pos_test = _to_tensor(pos_test)
    pos_probs = []
    with torch.no_grad():
        for s in range(0, len(x_pos_test), 64):
            pos_probs.extend(torch.sigmoid(model(x_pos_test[s : s + 64].to(device))).cpu().numpy().tolist())
    p_pos = np.array(pos_probs)

    field_probs: List[float] = []
    for shard_name in ("legacy_field_shard_002.tar.gz", "legacy_field_shard_003.tar.gz"):
        sp = shards_dir / shard_name
        if not sp.exists():
            continue
        print(f"Evaluating unseen {shard_name}...")
        with torch.no_grad():
            for _, cubes in iter_fits_from_tar_shard(sp, batch_size=64):
                xb = _to_tensor(cubes).to(device)
                field_probs.extend(torch.sigmoid(model(xb)).cpu().numpy().tolist())
    p_field = np.array(field_probs)

    y_all = np.concatenate([np.ones(len(p_pos)), np.zeros(len(p_field))])
    p_all = np.concatenate([p_pos, p_field])

    sweep = []
    for tau in (0.50, 0.75, 0.85, 0.90, 0.95):
        tpr = float((p_pos >= tau).mean())
        fpr = float((p_field >= tau).mean())
        sweep.append(
            {
                "threshold": tau,
                "tpr_test_pos": round(tpr, 4),
                "fpr_unseen_field": round(fpr, 6),
                "fp_count": int((p_field >= tau).sum()),
                "bayes_prec_0_1pct": round(bayes_discovery_precision(tpr, fpr, 0.001), 4),
                "bayes_prec_0_01pct": round(bayes_discovery_precision(tpr, fpr, 0.0001), 4),
            }
        )

    overall_m = compute_metrics(y_all, p_all, threshold=0.5)
    summary = {
        "train_pos": len(pos_train),
        "train_field_neg": len(neg_train),
        "val_pos": len(pos_val),
        "val_field_neg": len(neg_val),
        "test_pos": len(p_pos),
        "test_unseen_field_neg": len(p_field),
        "best_epoch": best_epoch,
        "best_val_roc_auc": round(best_val_auc, 4),
        "overall_roc_auc": round(float(overall_m["roc_auc"]), 4),
        "overall_pr_auc": round(float(overall_m["pr_auc"]), 4),
        "threshold_sweep": sweep,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_field_retrain()
