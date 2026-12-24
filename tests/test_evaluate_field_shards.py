"""Tests for in-memory shard FITS streaming and Bayes discovery precision."""

import tarfile
from pathlib import Path
import numpy as np
from astropy.io import fits

from src.training.evaluate_field_shards import bayes_discovery_precision, iter_fits_from_tar_shard


def test_bayes_discovery_precision_matches_formula():
    # TPR=0.90, FPR=0.01, P(L)=0.001 -> 0.0009 / (0.0009 + 0.00999) = 0.08264
    prec = bayes_discovery_precision(tpr=0.90, fpr=0.01, prevalence=0.001)
    assert np.isclose(prec, 0.0826446, atol=1e-4)


def test_iter_fits_from_tar_shard_reads_in_memory(tmp_path: Path):
    fits_path = tmp_path / "legacy_12345_grz.fits"
    fits.PrimaryHDU(np.ones((3, 128, 128), dtype=np.float32)).writeto(fits_path)

    tar_path = tmp_path / "legacy_field_shard_000.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(fits_path, arcname=fits_path.name)

    batches = list(iter_fits_from_tar_shard(tar_path, batch_size=4))
    assert len(batches) == 1
    ids, cubes = batches[0]
    assert ids == ["12345"]
    assert cubes[0].shape == (3, 128, 128)
