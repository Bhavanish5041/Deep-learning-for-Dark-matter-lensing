"""Unified manifest and spatially grouped split builder for Legacy Survey and Euclid ECLIPSE.

Generates leakage-free train/val/test splits grouped by sky region:
  - DESI Legacy Survey DR10: grouped by 0.5-deg x 0.5-deg RA/Dec spatial blocks
    so nearby galaxies never leak across splits while preserving pos/neg balance.
  - Euclid DR1 ECLIPSE: grouped by Euclid `tile` (Grade A/B = positive, Grade X = negative).

Outputs:
  data/legacy_survey/manifests/legacy_dataset_manifest.csv
  data/legacy_survey/manifests/splits/{train,val,test}_manifest.csv
  data/euclid_eclipse/manifests/eclipse_dataset_manifest.csv
  data/euclid_eclipse/manifests/splits/{train,val,test}_manifest.csv
"""

import argparse
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def assign_spatial_block(ra: float, dec: float, block_deg: float = 0.5) -> str:
    """Assign a deterministic RA/Dec grid cell ID for spatial block splitting."""
    ra_bin = int(np.floor((float(ra) % 360.0) / block_deg))
    dec_bin = int(np.floor((float(dec) + 90.0) / block_deg))
    return f"blk_{ra_bin:04d}_{dec_bin:04d}"


def assign_group_splits(
    df: pd.DataFrame,
    group_col: str,
    label_col: str = "label",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically assign train/val/test splits at the group level.

    Balances total object counts (~70/15/15) separately across positive-containing
    groups and negative-only groups so each split preserves class proportions
    with zero spatial/group leakage.
    """
    out = df.copy()
    rng = np.random.default_rng(seed)
    test_frac = max(1e-6, 1.0 - train_frac - val_frac)
    fracs = {"train": train_frac, "val": val_frac, "test": test_frac}

    group_stats = out.groupby(group_col)[label_col].agg(["max", "count"]).reset_index()
    pos_groups = group_stats[group_stats["max"] == 1][[group_col, "count"]].values.tolist()
    neg_only_groups = group_stats[group_stats["max"] == 0][[group_col, "count"]].values.tolist()

    group_to_split: Dict[object, str] = {}
    for g_list in (pos_groups, neg_only_groups):
        if not g_list:
            continue
        indices = np.arange(len(g_list))
        rng.shuffle(indices)
        shuffled = [g_list[i] for i in indices]
        # Sort largest groups first after shuffle tie-breaking for balanced packing
        shuffled.sort(key=lambda x: -int(x[1]))

        total_obj = sum(int(x[1]) for x in shuffled)
        targets = {s: max(1.0, fracs[s] * total_obj) for s in ("train", "val", "test")}
        counts = {"train": 0, "val": 0, "test": 0}

        for g, cnt in shuffled:
            # Choose split with largest relative deficit
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - counts[s]) / targets[s],
            )
            group_to_split[g] = best_split
            counts[best_split] += int(cnt)

    out["split"] = out[group_col].map(group_to_split)
    return out


def _read_sugohi_catalog(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    if header.startswith("#"):
        df = pd.read_csv(path, comment=None)
        df.columns = [c.lstrip("#") for c in df.columns]
        return df
    return pd.read_csv(path)


def build_legacy_manifests(
    images_dir: Path = Path("data/legacy_survey/images"),
    pos_catalog: Path = Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    neg_catalogs: Tuple[Path, ...] = (
        Path("data/manifests/pilot_negatives_crossmatched.csv"),
        Path("data/manifests/negative_candidates.csv"),
    ),
    out_dir: Path = Path("data/legacy_survey/manifests"),
    block_deg: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Scan downloaded Legacy Survey FITS cutouts, join metadata, and build spatial splits."""
    pos_df = _read_sugohi_catalog(pos_catalog)
    pos_lookup = {
        str(row["name"]).strip().replace("/", "_").replace(" ", "_"): row
        for _, row in pos_df.iterrows()
    }

    neg_frames = [pd.read_csv(p) for p in neg_catalogs if p.exists()]
    neg_df = pd.concat(neg_frames, ignore_index=True).drop_duplicates(subset=["object_id"])
    neg_lookup = {str(row["object_id"]).strip(): row for _, row in neg_df.iterrows()}

    records: List[Dict[str, object]] = []
    for cls_name, label in (("positive", 1), ("negative", 0)):
        cls_dir = images_dir / cls_name
        if not cls_dir.exists():
            continue
        for fits_path in sorted(cls_dir.glob("legacy_*_grz.fits")):
            stem = fits_path.stem  # legacy_<id>_grz
            cid = stem[len("legacy_") : -len("_grz")]
            if label == 1:
                meta = pos_lookup.get(cid)
                if meta is None:
                    continue
                ra = float(meta["ra"])
                dec = float(meta["dec"])
                grade = str(meta.get("grade", ""))
                rein = float(meta.get("Rein", -99.0))
                z_lens = float(meta.get("z_lens", -99.0))
                mag_i = float(meta.get("lens_mag_i", -99.0))
            else:
                meta = neg_lookup.get(cid)
                if meta is None:
                    continue
                ra = float(meta["ra"])
                dec = float(meta["dec"])
                grade = "NEG"
                rein = -99.0
                z_lens = -99.0
                mag_i = float(meta.get("i_cmodel_mag", -99.0))

            records.append(
                {
                    "candidate_id": cid,
                    "label": label,
                    "ra": ra,
                    "dec": dec,
                    "grade": grade,
                    "rein_arcsec": rein,
                    "z_lens": z_lens,
                    "mag_i": mag_i,
                    "spatial_block": assign_spatial_block(ra, dec, block_deg=block_deg),
                    "fits_path": str(fits_path),
                    "survey": "legacy_dr10",
                }
            )

    manifest = pd.DataFrame(records)
    manifest = assign_group_splits(manifest, group_col="spatial_block", seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(out_dir / "legacy_dataset_manifest.csv", index=False)
    for split_name in ("train", "val", "test"):
        manifest[manifest["split"] == split_name].to_csv(
            splits_dir / f"{split_name}_manifest.csv", index=False
        )

    return manifest


def build_eclipse_manifests(
    catalogue_csv: Path = Path(
        "data/euclid_eclipse/catalogues/ECLIPSE_object_catalogue/ECLIPSE_object_catalogue.csv"
    ),
    colour_images_dir: Path = Path("data/euclid_eclipse/images/colour_images"),
    out_dir: Path = Path("data/euclid_eclipse/manifests"),
    seed: int = 42,
) -> pd.DataFrame:
    """Build Euclid ECLIPSE manifest (Grade A/B = 1, Grade X = 0) with tile-grouped splits."""
    cat = pd.read_csv(catalogue_csv)

    # Index all available colour JPEGs by Unique_Identifier
    # Filename format: <rank>_<Unique_Identifier>.jpg (e.g. 0001_EUCL-DR1-L023426.jpg)
    id_to_image: Dict[str, str] = {}
    for grade_dir in ("grade_A", "grade_B", "grade_X"):
        gdir = colour_images_dir / grade_dir
        if not gdir.exists():
            continue
        for img_path in gdir.glob("*.jpg"):
            m = re.match(r"^\d+_(EUCL-DR1-[A-Z0-9]+)$", img_path.stem)
            if m:
                id_to_image[m.group(1)] = str(img_path)

    sub = cat[cat["Expert_Grade"].isin(["A", "B", "X"])].copy()
    sub["image_path"] = sub["Unique_Identifier"].map(id_to_image)
    sub = sub[sub["image_path"].notna()].copy()
    sub["label"] = sub["Expert_Grade"].isin(["A", "B"]).astype(int)
    sub["candidate_id"] = sub["Unique_Identifier"]
    sub["tile_group"] = sub["tile"].fillna(-1).astype(str)

    keep_cols = [
        "candidate_id",
        "label",
        "RA_obj",
        "DEC_obj",
        "Expert_Grade",
        "Expert_Score",
        "Ensemble_score",
        "SWC_score",
        "SWR_score",
        "desi_deflector_specz",
        "disc_deflector",
        "large_system_warning",
        "tile_group",
        "image_path",
    ]
    manifest = sub[keep_cols].rename(columns={"RA_obj": "ra", "DEC_obj": "dec"}).copy()
    manifest["survey"] = "euclid_eclipse_dr1"
    manifest = assign_group_splits(manifest, group_col="tile_group", seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(out_dir / "eclipse_dataset_manifest.csv", index=False)
    for split_name in ("train", "val", "test"):
        manifest[manifest["split"] == split_name].to_csv(
            splits_dir / f"{split_name}_manifest.csv", index=False
        )

    return manifest


def _print_summary(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name} (total={len(df)}) ===")
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        n_pos = int((sub["label"] == 1).sum())
        n_neg = int((sub["label"] == 0).sum())
        print(f"  {split_name:5s}: total={len(sub):5d} | pos={n_pos:5d} | neg={n_neg:5d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build spatially grouped train/val/test manifests for Legacy Survey and Euclid ECLIPSE."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-deg", type=float, default=0.5)
    args = parser.parse_args()

    legacy_df = build_legacy_manifests(block_deg=args.block_deg, seed=args.seed)
    _print_summary("DESI Legacy Survey DR10", legacy_df)

    eclipse_df = build_eclipse_manifests(seed=args.seed)
    _print_summary("Euclid ECLIPSE DR1 (A/B vs X)", eclipse_df)


if __name__ == "__main__":
    main()
