"""Robust FITS cutout loading and dimension handling for astronomical imaging.

Selects the correct 2D science-image HDU, validates pixel data, replaces
non-finite (NaN/Inf) pixels explicitly, and handles actual dimension variations
(120x120, 121x121, 122x121, etc.) via symmetric center padding without
stretching, resampling, or discarding physical pixels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from astropy.io import fits

logger = logging.getLogger(__name__)

CANONICAL_FILTERS: List[str] = ["HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y"]


def pad_to_target_shape(
    image: np.ndarray,
    target_shape: Tuple[int, int] = (128, 128),
    pad_mode: str = "constant",
    pad_value: float = 0.0,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Center-pad 2D or 3D image array to target shape without stretching or discarding pixels.

    Args:
        image: Numpy array of shape (H, W) or (C, H, W).
        target_shape: Desired (target_height, target_width). Default is (128, 128).
        pad_mode: Padding mode supported by np.pad (default 'constant').
        pad_value: Fill value for padded borders (default 0.0).

    Returns:
        Tuple of (padded_image, (pad_top, pad_bottom, pad_left, pad_right)).

    Raises:
        ValueError: If input dimensions exceed target dimensions.
    """
    h, w = image.shape[-2], image.shape[-1]
    target_h, target_w = target_shape

    if h > target_h or w > target_w:
        raise ValueError(
            f"Input cutout dimensions ({h}, {w}) exceed target dimensions {target_shape}. "
            "To avoid discarding physical pixels, increase target_shape."
        )

    pad_y = target_h - h
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top

    pad_x = target_w - w
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left

    if image.ndim == 2:
        padded = np.pad(
            image,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode=pad_mode,
            constant_values=pad_value,
        )
    elif image.ndim == 3:
        padded = np.pad(
            image,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
            mode=pad_mode,
            constant_values=pad_value,
        )
    else:
        raise ValueError(f"Unsupported array ndim={image.ndim}; expected 2 or 3.")

    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def load_science_image_from_fits(
    filepath: Union[str, Path],
    target_shape: Optional[Tuple[int, int]] = (128, 128),
    pad_mode: str = "constant",
    pad_value: float = 0.0,
    replace_nonfinite: bool = True,
    nonfinite_fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load and validate the 2D science image from a FITS file.

    Carefully searches HDUs for the science image array rather than assuming
    HDU 0 contains the image data (in HSC FITS, HDU 0 is typically an empty
    PRIMARY header, while HDU 1 contains the 2D science image array).

    Handles:
    - HDU selection via EXTTYPE=='IMAGE' or first valid 2D array.
    - Identification of non-finite (NaN / Inf) values and explicit masking.
    - Padding variable dimensions (120x120, 121x121, 122x121) to target shape.

    Args:
        filepath: Path to the FITS file.
        target_shape: Optional (height, width) to center-pad to (e.g. (128, 128)).
                      If None, returns raw cutout dimensions.
        pad_mode: Padding mode (default 'constant').
        pad_value: Fill value for padded margin pixels (default 0.0).
        replace_nonfinite: If True, replaces NaN/Inf with nonfinite_fill_value.
        nonfinite_fill_value: Value to replace non-finite pixels with (default 0.0).

    Returns:
        Tuple of:
            - image_data: float32 numpy array of shape target_shape (or raw shape).
            - invalid_mask: boolean numpy array where True indicates non-finite or padded pixels.
            - metadata: dictionary containing header cards, original shape, filter, and HDU details.

    Raises:
        FileNotFoundError: If filepath does not exist.
        ValueError: If no 2D science image array exists in any HDU.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"FITS file not found: {path}")

    with fits.open(path) as hdul:
        sci_hdu = None
        sci_idx = -1
        mask_hdu_idx = None
        var_hdu_idx = None

        primary_hdr = hdul[0].header if len(hdul) > 0 else {}
        filter_header = (
            primary_hdr.get("FILTER")
            or primary_hdr.get("FILTER01")
            or primary_hdr.get("FILTER02")
            or ""
        )

        # 1. Search for explicit EXTTYPE == 'IMAGE' HDU with 2D data
        for i, hdu in enumerate(hdul):
            exttype = hdu.header.get("EXTTYPE", "").strip().upper()
            extname = hdu.header.get("EXTNAME", "").strip().upper()

            if exttype == "IMAGE" and hdu.data is not None and hdu.data.ndim == 2:
                sci_hdu = hdu
                sci_idx = i
            elif extname == "IMAGE" and hdu.data is not None and hdu.data.ndim == 2:
                if sci_hdu is None:
                    sci_hdu = hdu
                    sci_idx = i

            if exttype == "MASK" and hdu.data is not None:
                mask_hdu_idx = i
            elif exttype == "VARIANCE" and hdu.data is not None:
                var_hdu_idx = i

        # 2. Fallback: Search all HDUs for first 2D array if no explicit EXTTYPE
        if sci_hdu is None:
            for i, hdu in enumerate(hdul):
                if hdu.data is not None and hdu.data.ndim == 2:
                    sci_hdu = hdu
                    sci_idx = i
                    break

        if sci_hdu is None:
            raise ValueError(f"No 2D science image array found in any HDU of {path}")

        # Check secondary header for filter if missing in primary
        if not filter_header and sci_hdu.header is not None:
            filter_header = (
                sci_hdu.header.get("FILTER")
                or sci_hdu.header.get("FILTER01")
                or sci_hdu.header.get("FILTER02")
                or ""
            )

        raw_data = np.asarray(sci_hdu.data, dtype=np.float32)
        orig_shape = (int(raw_data.shape[0]), int(raw_data.shape[1]))

    # Analyze non-finite pixels
    nonfinite_mask = ~np.isfinite(raw_data)
    finite_count = int(np.sum(~nonfinite_mask))
    total_pixels = raw_data.size
    finite_fraction = float(finite_count / total_pixels) if total_pixels > 0 else 0.0

    clean_data = raw_data.copy()
    if replace_nonfinite and np.any(nonfinite_mask):
        clean_data[nonfinite_mask] = nonfinite_fill_value

    invalid_mask = nonfinite_mask.copy()

    # Center-pad if target_shape is specified
    if target_shape is not None and orig_shape != target_shape:
        final_data, padding = pad_to_target_shape(
            clean_data,
            target_shape=target_shape,
            pad_mode=pad_mode,
            pad_value=pad_value,
        )
        pad_top, pad_bottom, pad_left, pad_right = padding
        # Pad the invalid mask (padded borders are marked as invalid / padded)
        padded_invalid = np.pad(
            invalid_mask,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=True,
        )
    else:
        final_data = clean_data
        padded_invalid = invalid_mask
        padding = (0, 0, 0, 0)

    metadata: Dict[str, Any] = {
        "filepath": str(path),
        "filename": path.name,
        "original_shape": orig_shape,
        "output_shape": final_data.shape,
        "padding": padding,
        "filter_header": str(filter_header).strip(),
        "science_hdu_index": sci_idx,
        "has_mask_hdu": mask_hdu_idx is not None,
        "has_variance_hdu": var_hdu_idx is not None,
        "total_pixels": total_pixels,
        "finite_pixels": finite_count,
        "finite_fraction": finite_fraction,
    }

    return final_data, padded_invalid, metadata


def load_multiband_cutout(
    band_paths: Dict[str, Union[str, Path]],
    bands: Optional[List[str]] = None,
    target_shape: Optional[Tuple[int, int]] = (128, 128),
    pad_mode: str = "constant",
    pad_value: float = 0.0,
    replace_nonfinite: bool = True,
    nonfinite_fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load multiple filter cutouts and stack into a multi-channel tensor (C, H, W).

    Args:
        band_paths: Dictionary mapping canonical filter names (e.g. 'HSC-G') to filepaths.
        bands: List of bands in desired channel order. Defaults to CANONICAL_FILTERS.
        target_shape: Target (H, W) dimensions for center padding.
        pad_mode: Padding mode for numpy.pad.
        pad_value: Value for padding margin.
        replace_nonfinite: Whether to replace NaN/Inf.
        nonfinite_fill_value: Value for NaN/Inf replacement.

    Returns:
        Tuple of:
            - stacked_data: numpy array of shape (len(bands), H, W)
            - stacked_mask: boolean numpy array of shape (len(bands), H, W)
            - metadata: dictionary containing per-channel metadata
    """
    if bands is None:
        bands = CANONICAL_FILTERS

    channels = []
    masks = []
    meta = {}

    for b in bands:
        if b not in band_paths:
            raise KeyError(f"Missing required band '{b}' in band_paths: {list(band_paths.keys())}")

        p = band_paths[b]
        data_c, mask_c, meta_c = load_science_image_from_fits(
            p,
            target_shape=target_shape,
            pad_mode=pad_mode,
            pad_value=pad_value,
            replace_nonfinite=replace_nonfinite,
            nonfinite_fill_value=nonfinite_fill_value,
        )
        channels.append(data_c)
        masks.append(mask_c)
        meta[b] = meta_c

    stacked_data = np.stack(channels, axis=0)
    stacked_mask = np.stack(masks, axis=0)
    return stacked_data, stacked_mask, {"channels": bands, "per_band": meta}
