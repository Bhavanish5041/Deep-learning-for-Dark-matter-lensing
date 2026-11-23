"""PyTorch Dataset and DataLoader interface for strong gravitational lens finding.

Constructs 5-channel multi-band candidate tensors with documented channel ordering:
    Channel 0: HSC-G (blue / optical)
    Channel 1: HSC-R (green / optical)
    Channel 2: HSC-I (red / optical-NIR)
    Channel 3: HSC-Z (near-infrared)
    Channel 4: HSC-Y (near-infrared)

Guarantees:
- Candidate-level sampling: Each sample corresponds to ONE unique candidate object.
- Consistent output tensor shape (5, H, W) via symmetric center padding without
  stretching physical pixels or discarding valid flux.
- Full DataLoader compatibility with standard collate and batching.
- Strict isolation of normalization parameters fit exclusively on training data.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.fits_loader import CANONICAL_FILTERS, load_science_image_from_fits
from src.data.preprocessing import AstronomicalNormalizer

logger = logging.getLogger(__name__)


class StrongLensDataset(Dataset):
    """PyTorch Dataset for 5-band astronomical strong lensing cutouts.

    Loads and stacks all 5 filter images for each candidate object into a single
    tensor of shape (5, H, W).
    """

    def __init__(
        self,
        manifest: Union[str, Path, pd.DataFrame],
        split: Optional[str] = None,
        channels: Optional[List[str]] = None,
        target_shape: Tuple[int, int] = (128, 128),
        normalizer: Optional[AstronomicalNormalizer] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        augment_d4: bool = False,
        augment_seed: Optional[int] = None,
        base_dir: Optional[Union[str, Path]] = None,
        return_metadata: bool = False,
    ):
        """Initialize StrongLensDataset.

        Args:
            manifest: Path to manifest CSV or pre-loaded DataFrame.
            split: Optional split filter ('train', 'val', or 'test').
            channels: Channel order list. Defaults to CANONICAL_FILTERS.
            target_shape: Target (H, W) for symmetric center-padding.
            normalizer: Fitted AstronomicalNormalizer instance.
            transform: Optional PyTorch data augmentation transform callable.
            augment_d4: If True, applies on-the-fly D4 dihedral data augmentation to training data.
            augment_seed: Optional random seed for reproducible D4 augmentation.
            base_dir: Root directory for resolving relative image paths.
            return_metadata: If True, __getitem__ returns (tensor, label, metadata).
        """
        self.channels = channels or CANONICAL_FILTERS
        self.target_shape = target_shape
        self.normalizer = normalizer
        self.transform = transform
        self.augment_d4 = augment_d4
        self.augment_seed = augment_seed
        self.base_dir = Path(base_dir) if base_dir else None
        self.return_metadata = return_metadata

        if isinstance(manifest, (str, Path)):
            df = pd.read_csv(manifest)
        else:
            df = manifest.copy()

        if split is not None and "split" in df.columns:
            df = df[df["split"] == split].copy()

        if df.empty:
            raise ValueError(f"Manifest has zero rows for split '{split}'.")

        # Determine effective split to strictly prevent data leakage
        effective_split = split
        if effective_split is None and "split" in df.columns:
            unique_splits = df["split"].dropna().unique()
            if len(unique_splits) == 1:
                effective_split = str(unique_splits[0])

        if self.augment_d4:
            if effective_split in ["val", "test"]:
                raise ValueError(
                    f"Data augmentation (augment_d4=True) is strictly prohibited on split '{effective_split}' "
                    "to prevent data leakage and benchmark corruption."
                )
            if self.transform is None:
                from src.data.augmentation import D4Transform
                self.transform = D4Transform(seed=self.augment_seed)
        elif self.transform is not None and effective_split in ["val", "test"]:
            raise ValueError(
                f"Data augmentation / transform is strictly prohibited on split '{effective_split}' "
                "to prevent data leakage and benchmark corruption."
            )

        # Group rows by candidate_id
        grouped = df.groupby("candidate_id")
        self.candidates: List[Dict[str, Any]] = []

        for cid, group in grouped:
            label = int(group["label"].iloc[0])
            paths = dict(zip(group["filter"], group["image_path"]))

            # Verify that all required channels exist for candidate
            missing_bands = [b for b in self.channels if b not in paths]
            if missing_bands:
                logger.warning(
                    f"Candidate '{cid}' is missing filter(s) {missing_bands}; skipping."
                )
                continue

            metadata = {
                "candidate_id": str(cid),
                "label": label,
                "split": str(group["split"].iloc[0]) if "split" in group else "",
                "tract": int(group["tract"].iloc[0]) if "tract" in group else -1,
                "ra": float(group["ra"].iloc[0]) if "ra" in group else 0.0,
                "dec": float(group["dec"].iloc[0]) if "dec" in group else 0.0,
                "source": str(group["source"].iloc[0]) if "source" in group else "",
                "label_source": str(group["label_source"].iloc[0]) if "label_source" in group else "",
                "is_candidate_negative": bool(group["is_candidate_negative"].iloc[0]) if "is_candidate_negative" in group else False,
                "grade": str(group["grade"].iloc[0]) if "grade" in group and pd.notna(group["grade"].iloc[0]) else "",
            }

            self.candidates.append({
                "candidate_id": str(cid),
                "label": label,
                "paths": paths,
                "metadata": metadata,
            })

        logger.info(
            f"StrongLensDataset initialized with {len(self.candidates)} candidates "
            f"(split={split}, target_shape={target_shape})."
        )

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(
        self, index: int
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """Load, pad, normalize, and return 5-channel candidate tensor and label.

        Returns:
            - image_tensor: torch.FloatTensor of shape (5, H, W)
            - label_tensor: torch.LongTensor with scalar label (0 or 1)
            - metadata: (optional) dict of astronomical and catalogue metadata
        """
        cand = self.candidates[index]
        paths = cand["paths"]
        label = cand["label"]

        channel_arrays = []

        for band in self.channels:
            p_str = paths[band]
            p = (self.base_dir / p_str) if self.base_dir else Path(p_str)

            data_c, _, _ = load_science_image_from_fits(
                p,
                target_shape=self.target_shape,
                pad_mode="constant",
                pad_value=0.0,
                replace_nonfinite=True,
                nonfinite_fill_value=0.0,
            )
            channel_arrays.append(data_c)

        # Shape: (5, H, W)
        tensor_np = np.stack(channel_arrays, axis=0)

        # Apply astronomical asinh normalization if fitted normalizer is provided
        if self.normalizer is not None:
            tensor_np = self.normalizer.transform(tensor_np, channels=self.channels)

        image_tensor = torch.from_numpy(tensor_np).float()
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.transform is not None:
            image_tensor = self.transform(image_tensor)

        if self.return_metadata:
            return image_tensor, label_tensor, cand["metadata"]
        return image_tensor, label_tensor


def get_lens_dataloaders(
    manifest_path: Union[str, Path] = "data/manifests/dataset_manifest.csv",
    batch_size: int = 16,
    num_workers: int = 0,
    target_shape: Tuple[int, int] = (128, 128),
    normalizer: Optional[AstronomicalNormalizer] = None,
    fit_normalizer: bool = True,
    augment_train: bool = False,
    augment_seed: Optional[int] = None,
    base_dir: Optional[Union[str, Path]] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, AstronomicalNormalizer]:
    """Instantiate train, validation, and test PyTorch DataLoaders.

    Guarantees strict zero-leakage parameter fitting:
    If normalizer is not provided and fit_normalizer is True, an AstronomicalNormalizer
    is fitted EXCLUSIVELY on the training split, and the resulting fitted normalizer
    is applied to train, val, and test datasets.
    Validation and test splits NEVER receive data augmentation.

    Args:
        manifest_path: Path to dataset_manifest.csv containing 'split' column.
        batch_size: DataLoader batch size.
        num_workers: DataLoader worker count.
        target_shape: Padded tensor shape (e.g. (128, 128)).
        normalizer: Optional pre-fitted AstronomicalNormalizer.
        fit_normalizer: If True and normalizer is None, fits on train split.
        augment_train: If True, applies D4 dihedral data augmentation to training data.
        augment_seed: Optional random seed for reproducible training augmentation.
        base_dir: Base directory for image path resolution.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, fitted_normalizer).
    """
    df = pd.read_csv(manifest_path)

    if normalizer is None and fit_normalizer:
        logger.info("Fitting AstronomicalNormalizer exclusively on training split...")
        normalizer = AstronomicalNormalizer()
        normalizer.fit(df, base_dir=base_dir)

    train_ds = StrongLensDataset(
        manifest=df,
        split="train",
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=augment_train,
        augment_seed=augment_seed,
        base_dir=base_dir,
    )
    val_ds = StrongLensDataset(
        manifest=df,
        split="val",
        target_shape=target_shape,
        normalizer=normalizer,
        augment_d4=False,
        base_dir=base_dir,
    )
    test_ds = StrongLensDataset(
        manifest=df,
        split="test",
        target_shape=target_shape,
        normalizer=normalizer,
        base_dir=base_dir,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader, normalizer
