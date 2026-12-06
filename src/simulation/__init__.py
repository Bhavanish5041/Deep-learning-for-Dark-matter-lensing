"""Simulation package for strong gravitational lens injection.

Provides physically motivated gravitational lensing simulation components,
including Singular Isothermal Ellipsoid (SIE) deflectors, external shear,
source profile modeling, and empirical PSF convolution.
"""

from src.simulation.lens_physics import LensPhysicsModel, SIEConfig, ShearConfig
from src.simulation.lens_injector import (
    SourceClump,
    SourceConfig,
    inject_into_cutout,
    render_lensed_arcs,
    sample_random_lens_config,
)

__all__ = [
    "SIEConfig",
    "ShearConfig",
    "LensPhysicsModel",
    "SourceClump",
    "SourceConfig",
    "render_lensed_arcs",
    "inject_into_cutout",
    "sample_random_lens_config",
]
