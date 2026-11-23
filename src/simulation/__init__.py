"""Simulation package for strong gravitational lens injection.

Provides physically motivated gravitational lensing simulation components,
including Singular Isothermal Ellipsoid (SIE) deflectors, external shear,
source profile modeling, and empirical PSF convolution.
"""

from src.simulation.lens_physics import LensPhysicsModel, SIEConfig, ShearConfig

__all__ = [
    "SIEConfig",
    "ShearConfig",
    "LensPhysicsModel",
]
