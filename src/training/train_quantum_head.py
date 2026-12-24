"""Hybrid quantum-classical lens finding: quantum heads on frozen CNN features.

Experiment
----------
1. Load a trained backbone (CompactResNet or D4EquivariantResNet) and freeze it.
2. Extract features for the train/val/test splits of a manifest (e.g. Euclid ECLIPSE).
3. Train small heads on the frozen features, several seeds each:
     logreg        linear classifier (classical floor)
     mlp_matched   classical MLP with the same parameter count as qnn_generic
     qnn_generic   8-qubit data re-uploading circuit (GenericQuantumHead)
   and, for the equivariant backbone only:
     mlp_d4        classical shared-per-orientation MLP, parameter-matched to qnn_d4
     qnn_d4        8-qubit permutation-invariant circuit on the 8 D4 orientations
4. Report ROC-AUC, PR-AUC, F1, false positives and parameters (mean +/- std over seeds),
   robustness of the quantum heads to finite shots and depolarizing noise, and an
   end-to-end check that the D4 heads are invariant when the *image* is rotated/flipped.

Example (Colab, after training the ECLIPSE checkpoints):
    PYTHONPATH=. python3 src/training/train_quantum_head.py \
      --manifest data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv \
      --backbone equivariant --base-channels 16 --checkpoint models/eclipse_d4_equivariant.pt \
      --no-normalizer --out reports/eclipse_quantum_head_metrics.json
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.data.survey_dataset import get_survey_dataloaders
from src.models.cnn_baseline import build_cnn_baseline
from src.models.equivariant_cnn import apply_d4_to_tensor, build_equivariant_cnn
from src.models.quantum_layers import (
    D4InvariantMLPHead, D4OrbitQuantumHead, GenericQuantumHead, MLPHead, count_params, matched_hidden,
)


# ---------------------------------------------------------------- features
def load_backbone(kind: str, checkpoint: Path, base_channels: int, device):
    if kind == "compact":
        model = build_cnn_baseline(in_channels=3, dropout=0.3)
    elif kind == "equivariant":
        model = build_equivariant_cnn(in_channels=3, base_channels=base_channels, dropout=0.3)
    else:
        raise ValueError(kind)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def backbone_features(model, kind: str, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Returns 'flat' (B, F) features for every backbone, plus 'orient' (B, C, 8) for the equivariant one."""
    if kind == "compact":
        out = model.stage3(model.stage2(model.stage1(model.stem(x))))
        return {"flat": torch.flatten(model.avgpool(out), 1), "logit": model(x)}
    out = model.pool2(model.pool1(model.stem(x)))
    out = model.pool1(model.stage1(out))
    out = model.pool1(model.stage2(out))
    out = model.stage3(out)                                   # (B, C, 8, H, W)
    orient = out.mean(dim=(3, 4))                             # spatial mean per orientation -> (B, C, 8)
    flat = out.max(dim=2).values.mean(dim=(2, 3))             # the backbone's own invariant features (B, C)
    return {"flat": flat, "orient": orient, "logit": model(x)}


@torch.no_grad()
def extract(model, kind: str, loader, device) -> Dict[str, np.ndarray]:
    acc: Dict[str, list] = {}
    for x, y in loader:
        f = backbone_features(model, kind, x.to(device))
        f["label"] = y
        for k, v in f.items():
            acc.setdefault(k, []).append(v.detach().cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


def standardize(splits: Dict[str, Dict[str, np.ndarray]], key: str) -> None:
    """Train-only standardization. For 'orient' the statistics are shared across the
    8 orientations so that permuting orientations still permutes the inputs exactly."""
    tr = splits["train"][key]
    axes = (0, 2) if key == "orient" else (0,)
    mu, sd = tr.mean(axis=axes, keepdims=True), tr.std(axis=axes, keepdims=True) + 1e-6
    for s in splits.values():
        s[key] = ((s[key] - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------- training
def metrics(y: np.ndarray, logit: np.ndarray) -> Dict[str, float]:
    p = 1 / (1 + np.exp(-logit))
    pred = (p >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred)), "accuracy": float((pred == y).mean()),
        "false_positives": int(((pred == 1) & (y == 0)).sum()), "false_negatives": int(((pred == 0) & (y == 1)).sum()),
    }


def predict(head, X: torch.Tensor, batch: int = 1024) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        return torch.cat([head(X[i:i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


def train_head(head, Xtr, ytr, Xva, yva, epochs: int, lr: float, batch: int, patience: int, seed: int):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    pos = float(ytr.sum()); neg = float(len(ytr) - pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0), device=Xtr.device))
    best, best_state, wait, hist = float("inf"), None, 0, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xtr), generator=g).to(Xtr.device)
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(head(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(loss_fn(head(Xva), yva))
        hist.append(vl)
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(head.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    head.load_state_dict(best_state)
    return {"best_val_loss": best, "epochs_run": len(hist)}


def summarize(runs):
    out = {}
    for k in runs[0]:
        vals = [r[k] for r in runs if isinstance(r[k], (int, float))]
        if len(vals) == len(runs):
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--backbone", choices=["compact", "equivariant"], default="equivariant")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--base-channels", type=int, default=16)
    ap.add_argument("--no-normalizer", action="store_true", help="use for Euclid ECLIPSE RGB cutouts")
    ap.add_argument("--features-cache", type=Path, default=None)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--shots", type=int, nargs="*", default=[100, 1000, 10000])
    ap.add_argument("--depol", type=float, nargs="*", default=[0.001, 0.01, 0.05])
    ap.add_argument("--out", type=Path, default=Path("reports/quantum_head_metrics.json"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = load_backbone(args.backbone, args.checkpoint, args.base_channels, dev)
    cache = args.features_cache or Path(f"reports/{args.checkpoint.stem}_features.npz")
    loaders = get_survey_dataloaders(args.manifest, batch_size=64, use_normalizer=not args.no_normalizer, augment_d4=False)
    if cache.exists():
        z = np.load(cache)
        splits = {s: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(s + "__")} for s in ("train", "val", "test")}
        print(f"Loaded cached features from {cache}")
    else:
        splits = {s: extract(model, args.backbone, loaders[s], dev) for s in ("train", "val", "test")}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{f"{s}__{k}": v for s, d in splits.items() for k, v in d.items()})
        print(f"Extracted features in {time.time() - t0:.0f}s -> {cache}")

    keys = ["flat"] + (["orient"] if args.backbone == "equivariant" else [])
    for k in keys:
        standardize(splits, k)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    y = {s: T(splits[s]["label"]) for s in splits}
    yte = splits["test"]["label"].astype(int)
    F = splits["train"]["flat"].shape[1]

    report = {"backbone": args.backbone, "checkpoint": str(args.checkpoint), "n": {s: int(len(splits[s]["label"])) for s in splits},
              "qubits": args.qubits, "layers": args.layers, "seeds": args.seeds,
              "backbone_fc_test": metrics(yte, splits["test"]["logit"]), "heads": {}}

    probe = GenericQuantumHead(F, args.qubits, args.layers)
    specs = {
        "logreg": ("flat", lambda: nn.Sequential(nn.Linear(F, 1), nn.Flatten(0))),
        "mlp_matched": ("flat", lambda: MLPHead(F, matched_hidden(F, count_params(probe)))),
        "qnn_generic": ("flat", lambda: GenericQuantumHead(F, args.qubits, args.layers)),
    }
    if args.backbone == "equivariant":
        C = splits["train"]["orient"].shape[1]
        qd4 = D4OrbitQuantumHead(C, args.layers)
        h = max(1, round((count_params(qd4) - 1) / (C + 2)))
        specs["mlp_d4"] = ("orient", lambda: D4InvariantMLPHead(C, h))
        specs["qnn_d4"] = ("orient", lambda: D4OrbitQuantumHead(C, args.layers))

    for name, (key, make) in specs.items():
        Xtr, Xva, Xte = T(splits["train"][key]), T(splits["val"][key]), T(splits["test"][key])
        runs, last = [], None
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            head = make().to(dev)
            ts = time.time()
            info = train_head(head, Xtr, y["train"], Xva, y["val"], args.epochs, args.lr, args.batch_size, args.patience, seed)
            m = metrics(yte, predict(head, Xte))
            m.update(info, train_seconds=time.time() - ts)
            runs.append(m); last = head
        entry = {"params": count_params(last), "test": summarize(runs), "runs": runs}
        # robustness of quantum heads to finite shots and depolarizing noise (last seed's head)
        if name.startswith("qnn"):
            rob = {}
            for s in args.shots:
                last.noise = {"shots": s, "depol": 0.0}; rob[f"shots_{s}"] = metrics(yte, predict(last, Xte))["roc_auc"]
            for p in args.depol:
                last.noise = {"shots": 0, "depol": p}; rob[f"depol_{p}"] = metrics(yte, predict(last, Xte))["roc_auc"]
            last.noise = {"shots": 0, "depol": 0.0}
            entry["robustness_roc_auc"] = rob
        # end-to-end invariance: rotate/flip real test images, recompute backbone features and head output
        if key == "orient":
            x, _ = next(iter(loaders["test"]))
            x = x[:32].to(dev)
            base, worst = None, 0.0
            stats = orient_stats(cache)  # same train statistics standardize() applied
            for g in range(8):
                o = backbone_features(model, "equivariant", apply_d4_to_tensor(x, g))["orient"]
                o = (o - stats[0]) / stats[1]
                with torch.no_grad():
                    out = last(o.float())
                base = out if base is None else base
                worst = max(worst, float((out - base).abs().max()))
            entry["max_logit_change_under_d4"] = worst
        report["heads"][name] = entry
        s = entry["test"]
        print(f"{name:12s} params={entry['params']:6d}  ROC-AUC {s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f}  "
              f"PR-AUC {s['pr_auc']['mean']:.4f}  F1 {s['f1']['mean']:.4f}  FP {s['false_positives']['mean']:.0f}")

    report["total_seconds"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Saved {args.out}")


def orient_stats(cache: Path):
    """Train statistics used by standardize() for 'orient', recomputed from the raw cache."""
    z = np.load(cache)
    tr = z["train__orient"]
    mu = tr.mean(axis=(0, 2), keepdims=True)[0]
    sd = tr.std(axis=(0, 2), keepdims=True)[0] + 1e-6
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.as_tensor(mu, device=dev), torch.as_tensor(sd, device=dev)


if __name__ == "__main__":
    main()
