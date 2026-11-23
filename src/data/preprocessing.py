"""Astronomical multi-band image preprocessing and normalization.

Implements a leak-free, reproducible preprocessing pipeline:
1. Strict five-channel ordering: HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y.
2. Robust astronomical inverse hyperbolic sine (asinh) stretch:
   - Linear around zero background noise, preserving faint lensing arc flux.
   - Logarithmic at high fluxes, preventing bright galactic cores and stars from saturating.
   - Anti-symmetric across negative sky fluctuations.
3. Train-split-only parameter fitting:
   - Channel background medians, MAD noise scales, and scaling percentiles are fit
     exclusively on the training split manifest.
   - Validation and test splits are transformed using the fitted training parameters,
     guaranteeing zero data leakage.
4. Explicit NaN/Inf handling and masked pixel management.
5. Lupton RGB composite generation for astronomical visualization.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.visualization import make_lupton_rgb

from src.data.fits_loader import CANONICAL_FILTERS, load_science_image_from_fits

logger = logging.getLogger(__name__)


class AstronomicalNormalizer:
    """Astronomical multi-band image normalizer with inverse hyperbolic sine (asinh) stretch.

    Mathematical formulation for channel c:
        1. Replace non-finite pixels with channel background median mu_c.
        2. Background subtraction:
               x_centered = x - mu_c
        3. Noise-scaled asinh stretch (Lupton et al. 1999, 2004):
               y = asinh( x_centered / (Q * sigma_mad_c) )
           where sigma_mad_c = 1.4826 * MAD(x_train_c) is the robust noise level,
           and Q is a softening parameter (default Q=2.0).
        4. Min-max percentile scaling:
               z = clip( (y - y_min_c) / (y_max_c - y_min_c), 0.0, 1.0 )
           where y_min_c and y_max_c are robust percentiles (p1 and p99) computed
           exclusively on the training split.

    Data Leakage Prevention:
        All parameters (mu_c, sigma_mad_c, y_min_c, y_max_c) are estimated solely
        from the training split. Validation and test sets are transformed deterministically
        without re-estimating or updating parameters.
    """

    def __init__(
        self,
        channels: Optional[List[str]] = None,
        q_softening: float = 2.0,
        clip_percentiles: Tuple[float, float] = (1.0, 99.0),
        mode: str = "minmax",  # 'minmax', 'standardize', or 'asinh_raw'
    ):
        self.channels = channels or CANONICAL_FILTERS
        self.q_softening = float(q_softening)
        self.clip_percentiles = clip_percentiles
        self.mode = mode

        # Fitted parameters per channel
        self.channel_medians: Dict[str, float] = {}
        self.channel_mad_sigmas: Dict[str, float] = {}
        self.channel_y_mins: Dict[str, float] = {}
        self.channel_y_maxs: Dict[str, float] = {}
        self.channel_means: Dict[str, float] = {}
        self.channel_stds: Dict[str, float] = {}

        self.is_fitted: bool = False

    def fit(
        self,
        train_manifest: Union[str, Path, pd.DataFrame],
        base_dir: Optional[Union[str, Path]] = None,
        subsample_pixels: int = 50000,
        random_state: int = 42,
    ) -> AstronomicalNormalizer:
        """Fit normalization parameters strictly on the training split.

        Args:
            train_manifest: DataFrame or CSV path for the training split manifest.
            base_dir: Base directory for resolving relative image paths.
            subsample_pixels: Number of pixels to subsample per cutout for fast, robust statistics.
            random_state: Random state for deterministic subsampling.

        Returns:
            self: The fitted AstronomicalNormalizer instance.
        """
        if isinstance(train_manifest, (str, Path)):
            manifest_df = pd.read_csv(train_manifest)
        else:
            manifest_df = train_manifest.copy()

        if "split" in manifest_df.columns:
            # Enforce that only training split records are used for parameter estimation!
            train_records = manifest_df[manifest_df["split"] == "train"]
            if train_records.empty:
                raise ValueError("No records with split=='train' found in training manifest.")
            manifest_df = train_records

        rng = np.random.RandomState(random_state)
        logger.info(f"Fitting AstronomicalNormalizer on {len(manifest_df)} training cutouts across {len(self.channels)} channels...")

        for c_idx, band in enumerate(self.channels):
            band_rows = manifest_df[manifest_df["filter"] == band]
            if band_rows.empty:
                raise ValueError(f"No training records found for channel '{band}'.")

            sampled_pixels = []

            for _, row in band_rows.iterrows():
                p_str = str(row["image_path"])
                p = (Path(base_dir) / p_str) if base_dir else Path(p_str)
                with fits.open(p) as hdul:
                    # Select 2D science HDU (usually HDU 1)
                    sci_data = None
                    for hdu in hdul:
                        if hdu.data is not None and hdu.data.ndim == 2:
                            sci_data = hdu.data.astype(np.float64)
                            break
                    if sci_data is None:
                        continue

                    finite_pix = sci_data[np.isfinite(sci_data)]
                    if finite_pix.size > 0:
                        if finite_pix.size > subsample_pixels:
                            finite_pix = rng.choice(finite_pix, size=subsample_pixels, replace=False)
                        sampled_pixels.append(finite_pix)

            if not sampled_pixels:
                raise ValueError(f"No finite pixels found in training cutouts for channel '{band}'.")

            all_pix = np.concatenate(sampled_pixels)

            # Robust location (median) and scale (MAD-based sigma)
            med = float(np.median(all_pix))
            mad = float(np.median(np.abs(all_pix - med)))
            sigma_mad = float(1.4826 * mad)
            if sigma_mad <= 0.0:
                sigma_mad = float(np.std(all_pix)) or 1.0

            # Compute asinh stretched values on training sample
            centered = all_pix - med
            scale = self.q_softening * sigma_mad
            asinh_vals = np.arcsinh(centered / scale)

            p_lo, p_hi = self.clip_percentiles
            y_min = float(np.percentile(asinh_vals, p_lo))
            y_max = float(np.percentile(asinh_vals, p_hi))
            if y_max <= y_min:
                y_max = y_min + 1.0

            self.channel_medians[band] = med
            self.channel_mad_sigmas[band] = sigma_mad
            self.channel_y_mins[band] = y_min
            self.channel_y_maxs[band] = y_max
            self.channel_means[band] = float(np.mean(asinh_vals))
            self.channel_stds[band] = float(np.std(asinh_vals)) or 1.0

        self.is_fitted = True
        logger.info("AstronomicalNormalizer successfully fit on training split.")
        return self

    def transform(
        self,
        image_tensor: np.ndarray,
        channels: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Apply fitted astronomical asinh normalization to a multi-channel tensor.

        Args:
            image_tensor: Array of shape (C, H, W) or (B, C, H, W).
            channels: Optional list of channel names matching the tensor channels.
                      Defaults to self.channels.

        Returns:
            Normalized float32 numpy array of identical shape.
        """
        if not self.is_fitted:
            raise RuntimeError("AstronomicalNormalizer must be fit on the training split before transforming data.")

        target_channels = channels or self.channels
        orig_ndim = image_tensor.ndim

        if orig_ndim == 3:
            # (C, H, W) -> add batch dimension (1, C, H, W)
            tensor = np.expand_dims(image_tensor, axis=0)
        elif orig_ndim == 4:
            tensor = image_tensor
        else:
            raise ValueError(f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got shape {image_tensor.shape}")

        b, c, h, w = tensor.shape
        if c != len(target_channels):
            raise ValueError(f"Tensor has {c} channels but expected {len(target_channels)} ({target_channels}).")

        out = np.zeros_like(tensor, dtype=np.float32)

        for c_idx, band in enumerate(target_channels):
            if band not in self.channel_medians:
                raise KeyError(f"Channel '{band}' not in fitted normalizer parameters.")

            med = self.channel_medians[band]
            sigma_mad = self.channel_mad_sigmas[band]
            y_min = self.channel_y_mins[band]
            y_max = self.channel_y_maxs[band]

            channel_slice = tensor[:, c_idx, :, :]

            # 1. Handle non-finite values (replace with training median background)
            clean_slice = np.where(np.isfinite(channel_slice), channel_slice, med)

            # 2. Subtract background
            centered = clean_slice - med

            # 3. asinh stretch
            scale = self.q_softening * sigma_mad
            asinh_val = np.arcsinh(centered / scale)

            # 4. Scaling
            if self.mode == "minmax":
                norm = (asinh_val - y_min) / (y_max - y_min)
                norm = np.clip(norm, 0.0, 1.0)
            elif self.mode == "standardize":
                mean_val = self.channel_means[band]
                std_val = self.channel_stds[band]
                norm = (asinh_val - mean_val) / std_val
            elif self.mode == "asinh_raw":
                norm = asinh_val
            else:
                raise ValueError(f"Unknown normalization mode '{self.mode}'")

            out[:, c_idx, :, :] = norm.astype(np.float32)

        if orig_ndim == 3:
            return out[0]
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Serialize fitted parameters to dictionary."""
        return {
            "channels": self.channels,
            "q_softening": self.q_softening,
            "clip_percentiles": list(self.clip_percentiles),
            "mode": self.mode,
            "is_fitted": self.is_fitted,
            "channel_medians": self.channel_medians,
            "channel_mad_sigmas": self.channel_mad_sigmas,
            "channel_y_mins": self.channel_y_mins,
            "channel_y_maxs": self.channel_y_maxs,
            "channel_means": self.channel_means,
            "channel_stds": self.channel_stds,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AstronomicalNormalizer:
        """Instantiate an AstronomicalNormalizer from a parameter dictionary."""
        inst = cls(
            channels=data["channels"],
            q_softening=data["q_softening"],
            clip_percentiles=tuple(data["clip_percentiles"]),
            mode=data["mode"],
        )
        inst.channel_medians = {k: float(v) for k, v in data["channel_medians"].items()}
        inst.channel_mad_sigmas = {k: float(v) for k, v in data["channel_mad_sigmas"].items()}
        inst.channel_y_mins = {k: float(v) for k, v in data["channel_y_mins"].items()}
        inst.channel_y_maxs = {k: float(v) for k, v in data["channel_y_maxs"].items()}
        inst.channel_means = {k: float(v) for k, v in data.get("channel_means", {}).items()}
        inst.channel_stds = {k: float(v) for k, v in data.get("channel_stds", {}).items()}
        inst.is_fitted = bool(data["is_fitted"])
        return inst

    def save_json(self, path: Union[str, Path]) -> None:
        """Save fitted normalizer configuration and parameters to a JSON file."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved AstronomicalNormalizer parameters to {out_p}")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> AstronomicalNormalizer:
        """Load fitted normalizer configuration and parameters from a JSON file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Normalizer config not found: {p}")
        with open(p, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


def create_lupton_rgb(
    r_img: np.ndarray,
    g_img: np.ndarray,
    b_img: np.ndarray,
    stretch: float = 0.5,
    q: float = 8.0,
    minimum: Optional[float] = None,
) -> np.ndarray:
    """Generate Lupton et al. (2004) RGB composite for astronomical visualization.

    Args:
        r_img: Red channel image (e.g. HSC-I or HSC-Z).
        g_img: Green channel image (e.g. HSC-R).
        b_img: Blue channel image (e.g. HSC-G).
        stretch: Linear stretch parameter.
        q: Asinh softening parameter.
        minimum: Floor value for background sky subtraction.

    Returns:
        RGB image array with shape (H, W, 3) in [0, 1] range.
    """
    # Clean non-finite pixels
    def clean(x):
        arr = np.asarray(x, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        fill = float(np.median(finite)) if finite.size > 0 else 0.0
        return np.where(np.isfinite(arr), arr, fill)

    r_clean = clean(r_img)
    g_clean = clean(g_img)
    b_clean = clean(b_img)

    if minimum is None:
        min_r = float(np.percentile(r_clean, 5))
        min_g = float(np.percentile(g_clean, 5))
        min_b = float(np.percentile(b_clean, 5))
        minimum = float(np.median([min_r, min_g, min_b]))

    try:
        rgb = make_lupton_rgb(r_clean, g_clean, b_clean, minimum=minimum, stretch=stretch, Q=q)
        return np.clip(rgb / 255.0, 0.0, 1.0)
    except Exception:
        # Fallback to robust percentile scaling
        def scale(img):
            lo, hi = np.percentile(img, [5, 99.5])
            if hi <= lo:
                hi = lo + 1e-5
            return np.clip((img - lo) / (hi - lo), 0.0, 1.0)

        r_s = scale(r_clean)
        g_s = scale(g_clean)
        b_s = scale(b_clean)
        return np.stack([r_s, g_s, b_s], axis=-1)


def create_multiband_rgb(
    five_band_tensor: np.ndarray,
    channels: Optional[List[str]] = None,
    r_band: str = "HSC-I",
    g_band: str = "HSC-R",
    b_band: str = "HSC-G",
    stretch: float = 0.5,
    q: float = 8.0,
) -> np.ndarray:
    """Create an RGB composite from a 5-channel astronomical tensor.

    Standard convention for optical strong lensing:
    - Red channel: HSC-I (highlights red elliptical lens galaxy cores)
    - Green channel: HSC-R (intermediate stellar populations)
    - Blue channel: HSC-G (highlights blue, star-forming lensed source arcs)
    """
    ch_list = channels or CANONICAL_FILTERS
    r_idx = ch_list.index(r_band)
    g_idx = ch_list.index(g_band)
    b_idx = ch_list.index(b_band)

    r_img = five_band_tensor[r_idx]
    g_img = five_band_tensor[g_idx]
    b_img = five_band_tensor[b_idx]

    return create_lupton_rgb(r_img, g_img, b_img, stretch=stretch, q=q)
