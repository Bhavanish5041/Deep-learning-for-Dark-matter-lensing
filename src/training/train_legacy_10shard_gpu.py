"""Colab GPU training script for 10-shard Legacy DR10 wide-field lens finding.

Trains D4EquivariantResNet (base=16), LensViT+D4, or CompactResNet+D4 on:
  - Real SuGOHI train positives (n=835) + ray-traced SIE synthetic positives
  - All-sky Legacy DR10 field negatives from Shards 000..006 (~34,500 galaxies)
Validates on:
  - Real SuGOHI val positives (n=162) + synthetic val positives + Shard 007 (~4,900 galaxies)
Tests on strictly held-out:
  - Real SuGOHI test positives (n=175) + Shards 008..009 (~9,800 unseen galaxies)

Uses float16 CPU tensor storage (~3.5 GB RAM for 35k cutouts) and Focal Loss
so it fits comfortably within free-tier Google Colab T4 system RAM (12.7 GB).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import D4Transform
from src.data.survey_dataset import ChannelAsinhNormalizer, load_fits_cube
from src.models import build_cnn_baseline, build_equivariant_cnn, build_lens_vit
from src.simulation.lens_injector import (
    inject_into_cutout,
    render_lensed_arcs,
    sample_random_lens_config,
)
from src.training.evaluate_field_shards import bayes_discovery_precision, iter_fits_from_tar_shard
from src.training.train_legacy_baseline import compute_metrics, set_seed


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary Focal Loss on logits for extreme class-imbalance wide-field training."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, pos_weight: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        pw = targets * self.pos_weight + (1.0 - targets) * 1.0
        loss = alpha_t * pw * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        return loss.mean()


class HalfTensorDataset(Dataset):
    """Stores normalized cutouts in float16 (~2x smaller RAM) and casts to float32 per item."""

    def __init__(self, x_fp16: torch.Tensor, y: torch.Tensor, augment_d4: bool = False, seed: int = 42):
        self.x = x_fp16
        self.y = y
        self.d4 = D4Transform(seed=seed) if augment_d4 else None

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xi = self.x[idx].to(torch.float32)
        if self.d4 is not None:
            xi = self.d4(xi)
        return xi, self.y[idx]


def load_shards_cubes(shards_dir: Path, shard_ids: Sequence[int], max_per_shard: int | None = None) -> List[np.ndarray]:
    """Stream FITS cubes from one or more .tar.gz shards."""
    cubes: List[np.ndarray] = []
    for sid in shard_ids:
        tar_path = shards_dir / f"legacy_field_shard_{sid:03d}.tar.gz"
        if not tar_path.exists():
            raise FileNotFoundError(f"Missing shard: {tar_path}")
        count = 0
        for _, batch_cubes in iter_fits_from_tar_shard(tar_path, batch_size=256):
            cubes.extend(batch_cubes)
            count += len(batch_cubes)
            if max_per_shard is not None and count >= max_per_shard:
                cubes = cubes[: len(cubes) - (count - max_per_shard)]
                break
        print(f"  Loaded shard {sid:03d} (running total={len(cubes)})")
    return cubes


def generate_synthetic_positives(
    host_cubes: Sequence[np.ndarray],
    n_samples: int,
    seed: int = 42,
) -> List[np.ndarray]:
    """Inject ray-traced SIE arcs into real field host galaxies."""
    if n_samples <= 0 or not host_cubes:
        return []
    rng = np.random.default_rng(seed)
    out: List[np.ndarray] = []
    for _ in range(n_samples):
        host = host_cubes[int(rng.integers(0, len(host_cubes)))]
        theta_e = float(rng.uniform(0.45, 2.2))
        flux_scale = float(rng.choice([0.8, 1.0, 1.5, 2.0]))
        physics, source = sample_random_lens_config(theta_e=theta_e, rng=rng, arc_flux_scale=flux_scale)
        arcs = render_lensed_arcs(
            physics, source, shape=(128, 128), pixel_scale=0.262, psf_fwhm_arcsec=(1.30, 1.20, 1.15)
        )
        out.append(inject_into_cutout(host, arcs, rng=rng, add_noise=True))
    return out


def cubes_to_fp16_tensor(cubes: Sequence[np.ndarray], normalizer: ChannelAsinhNormalizer) -> torch.Tensor:
    """Normalize raw cubes and pack into float16 tensor to conserve Colab RAM."""
    arr = np.empty((len(cubes), 3, 128, 128), dtype=np.float16)
    for i, c in enumerate(cubes):
        arr[i] = normalizer.transform(c).astype(np.float16)
    return torch.from_numpy(arr)


def build_model(arch: str) -> Tuple[nn.Module, bool]:
    """Return (model, use_d4_augmentation)."""
    if arch == "equivariant":
        return build_equivariant_cnn(in_channels=3, base_channels=16, dropout=0.3), False
    if arch == "vit":
        return build_lens_vit(in_channels=3, dropout=0.2), True
    if arch == "compact":
        return build_cnn_baseline(in_channels=3, dropout=0.3), True
    raise ValueError(f"Unknown arch: {arch}")


def train_and_evaluate(
    arch: str = "equivariant",
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    shards_dir: Path = Path("data/legacy_survey/shards"),
    train_shards: Sequence[int] = (0, 1, 2, 3, 4, 5, 6),
    val_shards: Sequence[int] = (7,),
    test_shards: Sequence[int] = (8, 9),
    n_synth_train: int = 1600,
    n_synth_val: int = 200,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 5e-4,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    pos_weight_cap: float = 6.0,
    max_per_shard: int | None = None,
    seed: int = 42,
    out_dir: Path = Path("reports"),
    models_dir: Path = Path("models"),
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Arch: {arch}")

    df = pd.read_csv(manifest_path)
    pos_train = [load_fits_cube(p) for p in df[(df["split"] == "train") & (df["label"] == 1)]["fits_path"]]
    pos_val = [load_fits_cube(p) for p in df[(df["split"] == "val") & (df["label"] == 1)]["fits_path"]]
    pos_test = [load_fits_cube(p) for p in df[(df["split"] == "test") & (df["label"] == 1)]["fits_path"]]

    print("Loading train field shards...")
    neg_train = load_shards_cubes(shards_dir, train_shards, max_per_shard=max_per_shard)
    print("Loading val field shards...")
    neg_val = load_shards_cubes(shards_dir, val_shards, max_per_shard=max_per_shard)

    print(f"Generating synthetic SIE positives (train={n_synth_train}, val={n_synth_val})...")
    synth_train = generate_synthetic_positives(neg_train[:1000], n_synth_train, seed=seed)
    synth_val = generate_synthetic_positives(neg_val[:500], n_synth_val, seed=seed + 1)

    all_pos_train = pos_train + synth_train
    all_pos_val = pos_val + synth_val

    # Fit ChannelAsinhNormalizer strictly on train split (real+synth pos + field neg)
    rng = np.random.default_rng(seed)
    fit_pool = pos_train + neg_train
    fit_idx = rng.choice(len(fit_pool), size=min(800, len(fit_pool)), replace=False)
    normalizer = ChannelAsinhNormalizer(mode="minmax", q_softening=2.0)
    normalizer.fit([fit_pool[int(i)] for i in fit_idx])

    print("Normalizing train/val tensors to float16...")
    x_train = torch.cat([cubes_to_fp16_tensor(all_pos_train, normalizer), cubes_to_fp16_tensor(neg_train, normalizer)], dim=0)
    y_train = torch.cat([torch.ones(len(all_pos_train)), torch.zeros(len(neg_train))], dim=0)

    x_val = torch.cat([cubes_to_fp16_tensor(all_pos_val, normalizer), cubes_to_fp16_tensor(neg_val, normalizer)], dim=0)
    y_val = torch.cat([torch.ones(len(all_pos_val)), torch.zeros(len(neg_val))], dim=0)

    n_pos_tr, n_neg_tr = len(all_pos_train), len(neg_train)
    del pos_train, pos_val, neg_train, neg_val, synth_train, synth_val, all_pos_train, all_pos_val, fit_pool
    gc.collect()

    model, use_d4 = build_model(arch)
    model = model.to(device)
    train_loader = DataLoader(HalfTensorDataset(x_train, y_train, augment_d4=use_d4, seed=seed), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(HalfTensorDataset(x_val, y_val, augment_d4=False), batch_size=batch_size, shuffle=False, num_workers=2)

    pw = min(n_neg_tr / max(n_pos_tr, 1), pos_weight_cap)
    criterion = FocalBCEWithLogitsLoss(alpha=focal_alpha, gamma=focal_gamma, pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_out = models_dir / f"legacy_10shard_{arch}.pt"
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    best_val_auc = -1.0
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(yb)
        scheduler.step()

        model.eval()
        vys, vps = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    probs = torch.sigmoid(model(xb))
                vys.append(yb.numpy())
                vps.append(probs.cpu().numpy())
        vy = np.concatenate(vys)
        vp = np.concatenate(vps)
        vm = compute_metrics(vy, vp)
        val_auc = float(vm["roc_auc"])
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "normalizer_state": normalizer.state_dict() if hasattr(normalizer, "state_dict") else None,
                },
                ckpt_out,
            )
        print(f"Epoch {epoch:02d}/{epochs} | tr_loss={tr_loss/n_pos_tr:.4f} | val_roc_auc={val_auc:.4f} | val_pr_auc={vm['pr_auc']:.4f}")

    # Free train/val tensors before loading held-out test shards
    del x_train, y_train, x_val, y_val, train_loader, val_loader
    gc.collect()

    print("Loading held-out test shards...")
    neg_test = load_shards_cubes(shards_dir, test_shards, max_per_shard=max_per_shard)
    x_test = torch.cat([cubes_to_fp16_tensor(pos_test, normalizer), cubes_to_fp16_tensor(neg_test, normalizer)], dim=0)
    y_test = np.concatenate([np.ones(len(pos_test)), np.zeros(len(neg_test))])
    test_loader = DataLoader(HalfTensorDataset(x_test, torch.from_numpy(y_test).float(), augment_d4=False), batch_size=128, shuffle=False)

    ckpt_obj = torch.load(ckpt_out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_obj["model_state_dict"])
    model.eval()

    tps = []
    with torch.no_grad():
        for xb, _ in test_loader:
            tps.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    tp = np.concatenate(tps)

    n_pos_te = len(pos_test)
    pos_p, neg_p = tp[:n_pos_te], tp[n_pos_te:]
    overall = compute_metrics(y_test, tp)

    sweep = []
    for tau in (0.50, 0.75, 0.85, 0.90, 0.95):
        tpr = float((pos_p >= tau).mean())
        fpr = float((neg_p >= tau).mean())
        sweep.append(
            {
                "tau": tau,
                "tpr_test_pos": round(tpr, 4),
                "fpr_unseen_field": round(fpr, 6),
                "fp_count": int((neg_p >= tau).sum()),
                "bayes_prec_0_1pct": round(bayes_discovery_precision(tpr, fpr, 0.001), 4),
            }
        )

    results = {
        "arch": arch,
        "checkpoint": str(ckpt_out),
        "train_pos": n_pos_tr,
        "train_neg": n_neg_tr,
        "test_pos": int(n_pos_te),
        "test_neg_unseen_field": int(len(neg_test)),
        "best_epoch": best_epoch,
        "best_val_roc_auc": round(best_val_auc, 4),
        "overall_test_roc_auc": round(float(overall["roc_auc"]), 4),
        "overall_test_pr_auc": round(float(overall["pr_auc"]), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "threshold_sweep": sweep,
    }

    out_json = out_dir / f"legacy_10shard_{arch}_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Legacy DR10 models on 10-shard field negatives + synthetic positives.")
    parser.add_argument("--arch", choices=["equivariant", "vit", "compact"], default="equivariant")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-synth-train", type=int, default=1600)
    parser.add_argument("--n-synth-val", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_synth_train=args.n_synth_train,
        n_synth_val=args.n_synth_val,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
