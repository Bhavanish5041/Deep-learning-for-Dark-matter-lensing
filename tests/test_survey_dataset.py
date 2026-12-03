"""Tests for unified SurveyCutoutDataset (FITS cubes and RGB JPEGs)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from astropy.io import fits
from PIL import Image

from src.data.survey_dataset import SurveyCutoutDataset, get_survey_dataloaders


def test_survey_dataset_fits_cube_and_no_val_augmentation(tmp_path: Path):
    rows = []
    for i, split in enumerate(["train", "train", "val", "test"]):
        p = tmp_path / f"obj_{i}.fits"
        cube = np.random.RandomState(i).randn(3, 128, 128).astype(np.float32)
        fits.PrimaryHDU(cube).writeto(p)
        rows.append({"candidate_id": f"c_{i}", "label": i % 2, "fits_path": str(p), "split": split})

    df = pd.DataFrame(rows)
    loaders = get_survey_dataloaders(df, batch_size=2, augment_d4=True, seed=42)
    x, y = next(iter(loaders["train"]))
    assert x.shape == (2, 3, 128, 128)
    assert y.shape == (2,)
    assert torch.isfinite(x).all()

    with pytest.raises(ValueError, match="prohibited"):
        SurveyCutoutDataset(df, split="val", augment_d4=True)


def test_survey_dataset_rgb_jpeg_padding(tmp_path: Path):
    p = tmp_path / "eclipse_0.jpg"
    img = Image.fromarray(np.full((100, 100, 3), 128, dtype=np.uint8))
    img.save(p)

    df = pd.DataFrame([{"candidate_id": "e_0", "label": 1, "image_path": str(p), "split": "train"}])
    ds = SurveyCutoutDataset(df, split="train", target_shape=(128, 128), normalizer=None)
    x, y = ds[0]
    assert x.shape == (3, 128, 128)
    assert float(y.item()) == 1.0
    assert torch.isfinite(x).all()
