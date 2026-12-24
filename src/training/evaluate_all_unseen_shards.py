"""Option 1: Stream-evaluate legacy_compact_field_trained.pt across all unseen Shards 002..009 (~39k galaxies)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.data.survey_dataset import load_fits_cube
from src.models import build_cnn_baseline
from src.training.evaluate_field_shards import bayes_discovery_precision, iter_fits_from_tar_shard
from src.training.evaluate_field_trained_pillars import fit_field_retrain_normalizer
from src.training.train_legacy_baseline import compute_metrics


@torch.no_grad()
def evaluate_unseen_shards(
    shards: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9),
    manifest_path: Path = Path("data/legacy_survey/manifests/legacy_dataset_manifest.csv"),
    shards_dir: Path = Path("data/legacy_survey/shards"),
    ckpt_path: Path = Path("models/legacy_compact_field_trained.pt"),
    out_json: Path = Path("reports/legacy_all_unseen_shards_eval.json"),
    out_csv: Path = Path("reports/legacy_all_unseen_top50_candidates.csv"),
) -> Dict[str, object]:
    t0 = time.time()
    device = torch.device("cpu")
    model = build_cnn_baseline(in_channels=3, dropout=0.3)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()

    normalizer = fit_field_retrain_normalizer(manifest_path=manifest_path, shards_dir=shards_dir, seed=42)

    # Unseen SuGOHI test positives
    df = pd.read_csv(manifest_path)
    pos_test = [load_fits_cube(p) for p in df[(df["split"] == "test") & (df["label"] == 1)]["fits_path"]]
    x_pos = torch.from_numpy(
        np.stack([np.ascontiguousarray(normalizer.transform(c), dtype=np.float32) for c in pos_test], axis=0)
    )
    pos_probs = torch.sigmoid(model(x_pos)).cpu().numpy()

    all_neg_probs: List[float] = []
    candidate_records: List[Dict[str, object]] = []
    per_shard: List[Dict[str, object]] = []

    for sid in shards:
        tar_path = shards_dir / f"legacy_field_shard_{sid:03d}.tar.gz"
        man_path = shards_dir / f"legacy_field_shard_{sid:03d}_manifest.csv"
        man_df = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame()
        meta_map = {}
        if not man_df.empty and "fits_name" in man_df.columns:
            man_df = man_df.dropna(subset=["fits_name"]).drop_duplicates(subset=["fits_name"])
            meta_map = man_df.set_index("fits_name").to_dict(orient="index")
        elif not man_df.empty and "fits_path" in man_df.columns:
            man_df = man_df.dropna(subset=["fits_path"]).copy()
            man_df["fname"] = man_df["fits_path"].map(lambda x: Path(str(x)).name)
            man_df = man_df.drop_duplicates(subset=["fname"])
            meta_map = man_df.set_index("fname").to_dict(orient="index")

        shard_probs: List[float] = []
        for names, batch_cubes in iter_fits_from_tar_shard(tar_path, batch_size=128):
            arr = np.stack([np.ascontiguousarray(normalizer.transform(c), dtype=np.float32) for c in batch_cubes], axis=0)
            probs = torch.sigmoid(model(torch.from_numpy(arr))).cpu().numpy()
            shard_probs.extend(probs.tolist())
            for nm, pr in zip(names, probs.tolist()):
                if pr >= 0.90:
                    fname = Path(nm).name
                    info = meta_map.get(fname, {})
                    candidate_records.append(
                        {
                            "shard": sid,
                            "fits_name": fname,
                            "prob": round(float(pr), 6),
                            "ra": info.get("ra"),
                            "dec": info.get("dec"),
                            "mag_r": info.get("mag_r"),
                            "type": info.get("type"),
                        }
                    )

        sp = np.array(shard_probs)
        all_neg_probs.extend(shard_probs)
        per_shard.append(
            {
                "shard": sid,
                "count": int(len(sp)),
                "fpr_0_50": round(float((sp >= 0.50).mean()), 4),
                "fpr_0_90": round(float((sp >= 0.90).mean()), 4),
                "fpr_0_95": round(float((sp >= 0.95).mean()), 4),
            }
        )
        print(
            f"[Shard {sid:03d}] n={len(sp)} | FPR@0.50={(sp>=0.50).mean():.4f} | "
            f"FPR@0.90={(sp>=0.90).mean():.4f} | FPR@0.95={(sp>=0.95).mean():.4f}"
        )

    neg_probs = np.array(all_neg_probs, dtype=np.float64)
    y_true = np.concatenate([np.ones(len(pos_probs)), np.zeros(len(neg_probs))])
    y_prob = np.concatenate([pos_probs, neg_probs])
    overall = compute_metrics(y_true, y_prob)

    sweep = []
    for tau in (0.50, 0.75, 0.85, 0.90, 0.95):
        tpr = float((pos_probs >= tau).mean())
        fpr = float((neg_probs >= tau).mean())
        sweep.append(
            {
                "tau": tau,
                "tpr_test_pos": round(tpr, 4),
                "fpr_unseen_field": round(fpr, 6),
                "fp_count": int((neg_probs >= tau).sum()),
                "bayes_prec_0_1pct": round(bayes_discovery_precision(tpr, fpr, 0.001), 4),
            }
        )

    top_df = pd.DataFrame(candidate_records).sort_values("prob", ascending=False).head(50)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    top_df.to_csv(out_csv, index=False)

    results = {
        "model": "CompactResNet+D4 (field-negative retrained on Shard 000)",
        "checkpoint": str(ckpt_path),
        "unseen_shards": list(shards),
        "test_pos": int(len(pos_probs)),
        "total_unseen_field_galaxies": int(len(neg_probs)),
        "overall_roc_auc": round(float(overall["roc_auc"]), 4),
        "overall_pr_auc": round(float(overall["pr_auc"]), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "threshold_sweep": sweep,
        "per_shard": per_shard,
        "top50_csv": str(out_csv),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    evaluate_unseen_shards()
