"""Phases 2-3 Synthetic Gravitational Lens Injection Engine.

Builds on Phase 1 (`LensPhysicsModel`: SIE + external shear) to:
  1. Model multi-component background source galaxies (Sérsic host + optional star-forming clumps)
  2. Ray-trace lensed source surface brightness onto the observed image plane
  3. Convolve per-band lensed arcs with survey-matched Gaussian PSFs
  4. Add realistic shot/sky noise and inject into real non-lens survey cutouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.Util import param_util
from scipy.ndimage import gaussian_filter

from src.simulation.lens_physics import LensPhysicsModel, SIEConfig, ShearConfig


@dataclass
class SourceClump:
    """Compact star-forming knot embedded in the background source galaxy."""

    offset_x_arcsec: float
    offset_y_arcsec: float
    r_eff_arcsec: float = 0.05
    flux_fraction: float = 0.15


@dataclass
class SourceConfig:
    """Background source galaxy parameters in arcseconds and survey flux units."""

    center_x_arcsec: float
    center_y_arcsec: float
    r_eff_arcsec: float = 0.22
    sersic_index: float = 1.2
    axis_ratio: float = 0.65
    phi_rad: float = 0.0
    band_fluxes: Tuple[float, ...] = (2.5, 3.2, 2.8)  # e.g. [g, r, z] nanomaggies
    clumps: List[SourceClump] = field(default_factory=list)

    def to_lenstronomy_kwargs(self, amp: float) -> Dict[str, float]:
        e1, e2 = param_util.phi_q2_ellipticity(self.phi_rad, self.axis_ratio)
        return {
            "amp": float(amp),
            "R_sersic": float(self.r_eff_arcsec),
            "n_sersic": float(self.sersic_index),
            "e1": float(e1),
            "e2": float(e2),
            "center_x": float(self.center_x_arcsec),
            "center_y": float(self.center_y_arcsec),
        }


def make_arcsec_grid(shape: Tuple[int, int], pixel_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Create 2D (theta_x, theta_y) angular coordinate grids centered at (0, 0) in arcseconds."""
    h, w = shape
    xs = (np.arange(w, dtype=np.float64) - (w - 1) / 2.0) * pixel_scale
    ys = (np.arange(h, dtype=np.float64) - (h - 1) / 2.0) * pixel_scale
    return np.meshgrid(xs, ys)


def render_lensed_arcs(
    physics: LensPhysicsModel,
    source: SourceConfig,
    shape: Tuple[int, int] = (128, 128),
    pixel_scale: float = 0.262,
    psf_fwhm_arcsec: Tuple[float, ...] = (1.30, 1.20, 1.15),
    oversample: int = 2,
) -> np.ndarray:
    """Ray-trace and PSF-convolve a multi-band lensed source onto a (C, H, W) array."""
    n_bands = len(source.band_fluxes)
    if len(psf_fwhm_arcsec) != n_bands:
        raise ValueError("psf_fwhm_arcsec length must match source.band_fluxes length.")

    h, w = shape
    sub_scale = pixel_scale / oversample
    tx, ty = make_arcsec_grid((h * oversample, w * oversample), sub_scale)
    ax, ay = physics.deflection_angles(tx, ty)
    bx, by = tx - ax, ty - ay

    # Unit-amplitude Sérsic profile evaluated once in source plane, then scaled per band
    light_models = ["SERSIC_ELLIPSE"] + ["SERSIC"] * len(source.clumps)
    lm = LightModel(light_model_list=light_models)

    kwargs_light = [source.to_lenstronomy_kwargs(amp=1.0)]
    for cl in source.clumps:
        kwargs_light.append(
            {
                "amp": float(cl.flux_fraction),
                "R_sersic": float(cl.r_eff_arcsec),
                "n_sersic": 1.0,
                "center_x": float(source.center_x_arcsec + cl.offset_x_arcsec),
                "center_y": float(source.center_y_arcsec + cl.offset_y_arcsec),
            }
        )

    # Normalize by UNLENSED source flux so gravitational magnification mu (>1) is preserved
    sb_unlensed_sub = lm.surface_brightness(tx, ty, kwargs_light)
    sb_unlensed_sum = float(np.sum(sb_unlensed_sub.reshape(h, oversample, w, oversample).mean(axis=(1, 3))))

    sb_sub = lm.surface_brightness(bx, by, kwargs_light)
    # Bin oversampled grid back to native pixels (flux-conserving mean)
    sb_native = sb_sub.reshape(h, oversample, w, oversample).mean(axis=(1, 3))
    sb_unit = sb_native / max(sb_unlensed_sum, 1e-12)

    arcs = np.zeros((n_bands, h, w), dtype=np.float32)
    for b in range(n_bands):
        band_img = sb_unit * float(source.band_fluxes[b])
        sigma_pix = (float(psf_fwhm_arcsec[b]) / 2.35482) / pixel_scale
        if sigma_pix > 0.05:
            band_img = gaussian_filter(band_img, sigma=sigma_pix, mode="constant")
        arcs[b] = band_img.astype(np.float32)
    return arcs


def inject_into_cutout(
    host_cube: np.ndarray,
    arcs_cube: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    add_noise: bool = True,
) -> np.ndarray:
    """Inject PSF-convolved lensed arcs into a real (C, H, W) cutout with realistic noise."""
    if host_cube.shape != arcs_cube.shape:
        raise ValueError(f"Shape mismatch: host {host_cube.shape} vs arcs {arcs_cube.shape}")

    out = host_cube.astype(np.float32).copy() + arcs_cube.astype(np.float32)
    if add_noise:
        rng = rng or np.random.default_rng(42)
        for c in range(host_cube.shape[0]):
            # Estimate sky noise from outer 12-pixel border of real cutout
            border = np.concatenate(
                [
                    host_cube[c, :12, :].ravel(),
                    host_cube[c, -12:, :].ravel(),
                    host_cube[c, :, :12].ravel(),
                    host_cube[c, :, -12:].ravel(),
                ]
            )
            med = float(np.median(border))
            mad = float(np.median(np.abs(border - med)))
            sky_sigma = max(1.4826 * mad, 1e-5)
            # Poisson-like shot noise proportional to positive arc flux relative to sky
            arc_pos = np.clip(arcs_cube[c], 0.0, None)
            shot_sigma = np.sqrt(np.clip(arc_pos * sky_sigma * 0.25, 0.0, None))
            out[c] += rng.normal(0.0, shot_sigma).astype(np.float32)
    return out


def sample_random_lens_config(
    theta_e: float,
    rng: np.random.Generator,
    arc_flux_scale: float = 1.0,
) -> Tuple[LensPhysicsModel, SourceConfig]:
    """Sample physically motivated SIE + external shear + clumpy Sérsic source."""
    q_lens = float(np.clip(rng.normal(0.76, 0.12), 0.50, 0.95))
    phi_lens = float(rng.uniform(0.0, np.pi))
    dx = float(np.clip(rng.normal(0.0, 0.06), -0.2, 0.2))
    dy = float(np.clip(rng.normal(0.0, 0.06), -0.2, 0.2))
    sie = SIEConfig(theta_E=float(theta_e), q=q_lens, phi=phi_lens, center_x=dx, center_y=dy)

    gamma = float(np.clip(abs(rng.normal(0.0, 0.04)), 0.0, 0.12))
    phi_ext = float(rng.uniform(0.0, np.pi))
    shear = ShearConfig(gamma=gamma, phi=phi_ext)
    physics = LensPhysicsModel(sie_config=sie, shear_config=shear)

    # Place source inside/near the tangential caustic (0.05 to 0.45 * theta_E) to form strong arcs
    src_r = float(rng.uniform(0.05, 0.42) * theta_e)
    src_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    sx = dx + src_r * np.cos(src_ang)
    sy = dy + src_r * np.sin(src_ang)

    # Total unlensed source flux in nanomaggies (~mag 21.5 - 23.0 -> ~1.5 - 4.0 nanomaggies, blue star-forming)
    base_r = float(rng.uniform(1.8, 4.2)) * arc_flux_scale
    g_flux = base_r * float(rng.uniform(0.75, 1.05))
    z_flux = base_r * float(rng.uniform(0.85, 1.25))

    n_clumps = int(rng.integers(1, 4))
    clumps = [
        SourceClump(
            offset_x_arcsec=float(rng.normal(0.0, 0.08)),
            offset_y_arcsec=float(rng.normal(0.0, 0.08)),
            r_eff_arcsec=float(rng.uniform(0.03, 0.07)),
            flux_fraction=float(rng.uniform(0.10, 0.25)),
        )
        for _ in range(n_clumps)
    ]

    source = SourceConfig(
        center_x_arcsec=float(sx),
        center_y_arcsec=float(sy),
        r_eff_arcsec=float(np.clip(rng.normal(0.22, 0.06), 0.12, 0.40)),
        sersic_index=float(np.clip(rng.normal(1.2, 0.25), 0.8, 2.2)),
        axis_ratio=float(rng.uniform(0.35, 0.90)),
        phi_rad=float(rng.uniform(0.0, np.pi)),
        band_fluxes=(g_flux, base_r, z_flux),
        clumps=clumps,
    )
    return physics, source
