"""Unified PyTorch Dataset and DataLoader for multi-survey strong lens cutouts.

Supports single-file-per-candidate survey formats:
  1. Multi-band FITS cubes (e.g. DESI Legacy Survey DR10 `(3, H, W)` grz cubes)
  2. RGB JPEG/PNG cutouts (e.g. Euclid ECLIPSE DR1 `(H, W, 3)` colour cutouts)

Enforces:
  - Symmetric center-padding to `target_shape` without stretching physical pixels
  - Train-only normalization fitting (AstronomicalNormalizer for FITS flux cubes)
  - Strict prohibition of D4 / stochastic transforms on `val` and `test` splits
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.fits_loader import pad_to_target_shape


class ChannelAsinhNormalizer:
    """Per-channel MAD-asinh + percentile min-max normalizer fit strictly on training arrays."""

    def __init__(
        self,
        mode: str = "minmax",
        q_softening: float = 2.0,
        clip_percentiles: Tuple[float, float] = (1.0, 99.0),
    ):
        self.mode = mode
        self.q_softening = float(q_softening)
        self.clip_percentiles = clip_percentiles
        self.medians: Optional[np.ndarray] = None
        self.mad_sigmas: Optional[np.ndarray] = None
        self.y_mins: Optional[np.ndarray] = None
        self.y_maxs: Optional[np.ndarray] = None

    def fit(self, arrays: List[np.ndarray]) -> "ChannelAsinhNormalizer":
        stacked = np.stack(arrays, axis=0)  # (N, C, H, W)
        n_ch = stacked.shape[1]
        self.medians = np.zeros(n_ch, dtype=np.float32)
        self.mad_sigmas = np.ones(n_ch, dtype=np.float32)
        self.y_mins = np.zeros(n_ch, dtype=np.float32)
        self.y_maxs = np.ones(n_ch, dtype=np.float32)

        for c in range(n_ch):
            vals = stacked[:, c].ravel()
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            sigma = max(1.4826 * mad, 1e-6)
            y = np.arcsinh(self.q_softening * (vals - med) / sigma)
            lo, hi = np.percentile(y, self.clip_percentiles)
            self.medians[c] = med
            self.mad_sigmas[c] = sigma
            self.y_mins[c] = float(lo)
            self.y_maxs[c] = float(hi) if hi > lo else float(lo + 1.0)
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        if self.medians is None or self.mad_sigmas is None or self.y_mins is None or self.y_maxs is None:
            raise RuntimeError("ChannelAsinhNormalizer must be fit before transform().")
        out = np.empty_like(arr, dtype=np.float32)
        for c in range(arr.shape[0]):
            y = np.arcsinh(self.q_softening * (arr[c] - self.medians[c]) / self.mad_sigmas[c])
            if self.mode == "minmax":
                out[c] = np.clip((y - self.y_mins[c]) / (self.y_maxs[c] - self.y_mins[c]), 0.0, 1.0)
            else:
                out[c] = y
        return out


def load_fits_cube(fits_path: Union[str, Path]) -> np.ndarray:
    """Load a 2D or 3D FITS image/cube into float32 (C, H, W) array."""
    with fits.open(fits_path, memmap=False) as hdul:
        data = None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim in (2, 3):
                data = np.asarray(hdu.data, dtype=np.float32)
                break
        if data is None:
            raise ValueError(f"No 2D/3D image HDU found in {fits_path}")

    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    elif data.ndim == 3 and data.shape[0] not in (1, 3, 4, 5) and data.shape[-1] in (1, 3, 4, 5):
        data = np.transpose(data, (2, 0, 1))

    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def load_rgb_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load an RGB JPEG/PNG image into float32 (3, H, W) array scaled to [0, 1]."""
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


class SurveyCutoutDataset(Dataset):
    """Unified PyTorch Dataset for single-file multi-band FITS or RGB survey cutouts."""

    def __init__(
        self,
        manifest: Union[str, Path, pd.DataFrame],
        split: Optional[str] = None,
        target_shape: Tuple[int, int] = (128, 128),
        normalizer: Optional[ChannelAsinhNormalizer] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        augment_d4: bool = False,
        augment_seed: Optional[int] = None,
        return_metadata: bool = False,
    ):
        self.target_shape = target_shape
        self.normalizer = normalizer
        self.transform = transform
        self.augment_d4 = augment_d4
        self.augment_seed = augment_seed
        self.return_metadata = return_metadata

        df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()
        if split is not None and "split" in df.columns:
            df = df[df["split"] == split].copy()
        if df.empty:
            raise ValueError(f"Manifest has zero rows for split '{split}'.")

        effective_split = split
        if effective_split is None and "split" in df.columns:
            uniq = df["split"].dropna().unique()
            if len(uniq) == 1:
                effective_split = str(uniq[0])

        if self.augment_d4:
            if effective_split in ("val", "test"):
                raise ValueError(
                    f"Data augmentation (augment_d4=True) is prohibited on split '{effective_split}'."
                )
            if self.transform is None:
                from src.data.augmentation import D4Transform
                self.transform = D4Transform(seed=self.augment_seed)
        elif self.transform is not None and effective_split in ("val", "test"):
            raise ValueError(
                f"Data augmentation is prohibited on split '{effective_split}'."
            )

        path_col = "fits_path" if "fits_path" in df.columns else "image_path"
        if path_col not in df.columns:
            raise ValueError("Manifest must contain either 'fits_path' or 'image_path'.")
        self.is_fits = path_col == "fits_path"

        self.records: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            self.records.append(
                {
                    "candidate_id": str(row["candidate_id"]),
                    "label": int(row["label"]),
                    "path": Path(str(row[path_col])),
                    "ra": float(row["ra"]) if "ra" in row and pd.notna(row["ra"]) else None,
                    "dec": float(row["dec"]) if "dec" in row and pd.notna(row["dec"]) else None,
                    "survey": str(row.get("survey", "unknown")),
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def _load_raw_array(self, path: Path) -> np.ndarray:
        arr = load_fits_cube(path) if self.is_fits else load_rgb_image(path)
        padded = np.stack(
            [pad_to_target_shape(arr[c], target_shape=self.target_shape)[0] for c in range(arr.shape[0])],
            axis=0,
        )
        return padded.astype(np.float32)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        arr = self._load_raw_array(rec["path"])

        if self.normalizer is not None:
            arr = self.normalizer.transform(arr)

        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if self.transform is not None:
            tensor = self.transform(tensor)

        label_tensor = torch.tensor(float(rec["label"]), dtype=torch.float32)
        if self.return_metadata:
            return tensor, label_tensor, {
                "candidate_id": rec["candidate_id"],
                "ra": rec["ra"],
                "dec": rec["dec"],
                "survey": rec["survey"],
            }
        return tensor, label_tensor


def get_survey_dataloaders(
    manifest: Union[str, Path, pd.DataFrame],
    batch_size: int = 32,
    target_shape: Tuple[int, int] = (128, 128),
    num_workers: int = 0,
    norm_strategy: str = "minmax",
    use_normalizer: bool = True,
    augment_d4: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Create train/val/test DataLoaders with train-only normalization fitting."""
    df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()

    normalizer: Optional[ChannelAsinhNormalizer] = None
    if use_normalizer:
        train_probe = SurveyCutoutDataset(
            df, split="train", target_shape=target_shape, normalizer=None, augment_d4=False
        )
        # Randomly sample up to 500 training cubes across all classes to fit normalizer statistics
        n_fit = min(len(train_probe), 500)
        rng = np.random.default_rng(seed)
        fit_indices = rng.choice(len(train_probe), size=n_fit, replace=False)
        fit_arrays = [train_probe._load_raw_array(train_probe.records[int(i)]["path"]) for i in fit_indices]
        normalizer = ChannelAsinhNormalizer(mode=norm_strategy, q_softening=2.0)
        normalizer.fit(fit_arrays)

    train_ds = SurveyCutoutDataset(
        df,
        split="train",
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=augment_d4,
        augment_seed=seed,
    )
    val_ds = SurveyCutoutDataset(
        df, split="val", target_shape=target_shape, normalizer=normalizer, augment_d4=False
    )
    test_ds = SurveyCutoutDataset(
        df, split="test", target_shape=target_shape, normalizer=normalizer, augment_d4=False
    )

    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "normalizer": normalizer,
    }
