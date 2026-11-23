"""Physical lens modeling module for gravitational lens simulation.

Implements the Singular Isothermal Ellipsoid (SIE) deflector model with optional
external tidal shear using lenstronomy as the underlying computational engine.
All coordinates and angular scales are defined and handled strictly in arcseconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.Util import param_util


@dataclass(frozen=True)
class SIEConfig:
    """Configuration parameters for a Singular Isothermal Ellipsoid (SIE) deflector.

    All angular parameters are specified in arcseconds. The position angle is
    measured counter-clockwise from the +x axis (East of North in standard
    astronomical coordinates when x is East and y is North).

    Attributes:
        theta_E: Circularized (area-equivalent) Einstein radius in arcseconds (> 0).
        q: Axis ratio of the elliptical mass distribution (minor axis / major axis),
            satisfying 0 < q <= 1.0.
        phi: Position angle of the major axis in radians, measured counter-clockwise
            from the +x axis.
        center_x: Coordinate centroid along x in arcseconds (default: 0.0).
        center_y: Coordinate centroid along y in arcseconds (default: 0.0).
    """

    theta_E: float
    q: float
    phi: float
    center_x: float = 0.0
    center_y: float = 0.0

    def __post_init__(self) -> None:
        """Validate parameter values for physical consistency."""
        self.validate()

    def validate(self) -> None:
        """Check that all parameters fall within physically valid domains.

        Raises:
            ValueError: If theta_E <= 0, q <= 0, q > 1, or if any value is NaN/infinite.
        """
        for name, val in [
            ("theta_E", self.theta_E),
            ("q", self.q),
            ("phi", self.phi),
            ("center_x", self.center_x),
            ("center_y", self.center_y),
        ]:
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(
                    f"Parameter '{name}' must be a finite float, got {val!r} (type {type(val).__name__})."
                )

        if self.theta_E <= 0:
            raise ValueError(
                f"Einstein radius 'theta_E' must be strictly positive, got {self.theta_E} arcsec."
            )

        if self.q <= 0 or self.q > 1.0:
            raise ValueError(
                f"Axis ratio 'q' must be in the interval (0, 1.0], got {self.q}."
            )

    @classmethod
    def from_degrees(
        cls,
        theta_E: float,
        q: float,
        phi_deg: float,
        center_x: float = 0.0,
        center_y: float = 0.0,
    ) -> SIEConfig:
        """Construct an SIE configuration with position angle in degrees.

        Args:
            theta_E: Circularized Einstein radius in arcseconds.
            q: Minor-to-major axis ratio (0 < q <= 1.0).
            phi_deg: Position angle of the major axis in degrees.
            center_x: Centroid x in arcseconds.
            center_y: Centroid y in arcseconds.

        Returns:
            An initialized and validated SIEConfig instance.
        """
        phi_rad = math.radians(phi_deg)
        return cls(
            theta_E=float(theta_E),
            q=float(q),
            phi=phi_rad,
            center_x=float(center_x),
            center_y=float(center_y),
        )

    def to_ellipticity(self) -> Tuple[float, float]:
        """Convert axis ratio and position angle to complex ellipticity moduli (e1, e2).

        In lenstronomy convention:
            e1 = (1 - q) / (1 + q) * cos(2 * phi)
            e2 = (1 - q) / (1 + q) * sin(2 * phi)

        Returns:
            Tuple of (e1, e2).
        """
        e1, e2 = param_util.phi_q2_ellipticity(self.phi, self.q)
        return float(e1), float(e2)

    def to_lenstronomy_kwargs(self) -> Dict[str, float]:
        """Format parameters into the kwargs dictionary expected by lenstronomy's SIE profile.

        Returns:
            Dictionary with keys: 'theta_E', 'e1', 'e2', 'center_x', 'center_y'.
        """
        e1, e2 = self.to_ellipticity()
        return {
            "theta_E": float(self.theta_E),
            "e1": e1,
            "e2": e2,
            "center_x": float(self.center_x),
            "center_y": float(self.center_y),
        }

    @property
    def major_axis_einstein_radius(self) -> float:
        """Semi-major axis of the critical ellipse in arcseconds: theta_E / sqrt(q)."""
        return float(self.theta_E / math.sqrt(self.q))

    @property
    def minor_axis_einstein_radius(self) -> float:
        """Semi-minor axis of the critical ellipse in arcseconds: theta_E * sqrt(q)."""
        return float(self.theta_E * math.sqrt(self.q))


@dataclass(frozen=True)
class ShearConfig:
    """Configuration parameters for an external tidal gravitational shear.

    Attributes:
        gamma: Dimensionless shear magnitude (>= 0).
        phi: Shear orientation angle in radians.
        ra_0: Reference coordinate origin along x in arcseconds (default: 0.0).
        dec_0: Reference coordinate origin along y in arcseconds (default: 0.0).
    """

    gamma: float
    phi: float
    ra_0: float = 0.0
    dec_0: float = 0.0

    def __post_init__(self) -> None:
        """Validate parameter values for physical consistency."""
        self.validate()

    def validate(self) -> None:
        """Check that all parameters fall within physically valid domains.

        Raises:
            ValueError: If gamma < 0 or if any value is NaN/infinite.
        """
        for name, val in [
            ("gamma", self.gamma),
            ("phi", self.phi),
            ("ra_0", self.ra_0),
            ("dec_0", self.dec_0),
        ]:
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(
                    f"Parameter '{name}' must be a finite float, got {val!r} (type {type(val).__name__})."
                )

        if self.gamma < 0:
            raise ValueError(
                f"Shear magnitude 'gamma' must be non-negative, got {self.gamma}."
            )

    @classmethod
    def from_degrees(
        cls,
        gamma: float,
        phi_deg: float,
        ra_0: float = 0.0,
        dec_0: float = 0.0,
    ) -> ShearConfig:
        """Construct a Shear configuration with shear angle in degrees.

        Args:
            gamma: Dimensionless shear magnitude (>= 0).
            phi_deg: Shear angle in degrees.
            ra_0: Reference origin x in arcseconds.
            dec_0: Reference origin y in arcseconds.

        Returns:
            An initialized and validated ShearConfig instance.
        """
        phi_rad = math.radians(phi_deg)
        return cls(
            gamma=float(gamma),
            phi=phi_rad,
            ra_0=float(ra_0),
            dec_0=float(dec_0),
        )

    def to_cartesian(self) -> Tuple[float, float]:
        """Convert shear magnitude and angle to Cartesian shear components (gamma1, gamma2).

        In lenstronomy convention:
            gamma1 = gamma * cos(2 * phi)
            gamma2 = gamma * sin(2 * phi)

        Returns:
            Tuple of (gamma1, gamma2).
        """
        g1, g2 = param_util.shear_polar2cartesian(self.phi, self.gamma)
        return float(g1), float(g2)

    def to_lenstronomy_kwargs(self) -> Dict[str, float]:
        """Format parameters into the kwargs dictionary expected by lenstronomy's SHEAR profile.

        Returns:
            Dictionary with keys: 'gamma1', 'gamma2', 'ra_0', 'dec_0'.
        """
        g1, g2 = self.to_cartesian()
        return {
            "gamma1": g1,
            "gamma2": g2,
            "ra_0": float(self.ra_0),
            "dec_0": float(self.dec_0),
        }


class LensPhysicsModel:
    """Physical lens model combining an SIE deflector and optional external shear.

    Wraps lenstronomy's core LensModel engine while enforcing strict arcsecond unit
    conventions, full parameter validation, and consistent mapping between image
    and source planes.

    The lens equation is:
        beta = theta - alpha(theta)
    where:
        theta = (theta_x, theta_y) are image-plane angular coordinates (arcsec),
        alpha = (alpha_x, alpha_y) is the deflection-angle vector (arcsec),
        beta = (beta_x, beta_y) are unlensed source-plane angular coordinates (arcsec).
    """

    def __init__(
        self,
        sie_config: SIEConfig,
        shear_config: Optional[ShearConfig] = None,
    ) -> None:
        """Initialize the lens physics model.

        Args:
            sie_config: Validated configuration for the SIE mass profile.
            shear_config: Optional validated configuration for external tidal shear.
        """
        if not isinstance(sie_config, SIEConfig):
            raise TypeError(
                f"sie_config must be an instance of SIEConfig, got {type(sie_config).__name__}."
            )
        sie_config.validate()
        self._sie = sie_config

        if shear_config is not None:
            if not isinstance(shear_config, ShearConfig):
                raise TypeError(
                    f"shear_config must be an instance of ShearConfig, got {type(shear_config).__name__}."
                )
            shear_config.validate()
        self._shear = shear_config

        # Build lenstronomy lens model specification
        if self._shear is not None:
            self._lens_model_list = ["SIE", "SHEAR"]
            self._kwargs_lens = [
                self._sie.to_lenstronomy_kwargs(),
                self._shear.to_lenstronomy_kwargs(),
            ]
        else:
            self._lens_model_list = ["SIE"]
            self._kwargs_lens = [self._sie.to_lenstronomy_kwargs()]

        self._lens_model = LensModel(lens_model_list=self._lens_model_list)

    @property
    def sie(self) -> SIEConfig:
        """Return the SIE deflector configuration."""
        return self._sie

    @property
    def shear(self) -> Optional[ShearConfig]:
        """Return the external shear configuration, or None if not configured."""
        return self._shear

    @property
    def has_shear(self) -> bool:
        """Return True if external shear is active."""
        return self._shear is not None

    @property
    def lens_model_list(self) -> List[str]:
        """Return the active lenstronomy model name list."""
        return list(self._lens_model_list)

    @property
    def kwargs_lens(self) -> List[Dict[str, float]]:
        """Return the lens model parameter dictionaries passed to lenstronomy."""
        return [dict(k) for k in self._kwargs_lens]

    @property
    def raw_lens_model(self) -> LensModel:
        """Return the underlying lenstronomy LensModel instance."""
        return self._lens_model

    def deflection_angles(
        self,
        theta_x: Union[float, int, np.ndarray],
        theta_y: Union[float, int, np.ndarray],
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Calculate the 2D deflection-angle vector alpha(theta) at image positions.

        Args:
            theta_x: Angular coordinate(s) along x in arcseconds. Can be float, 1D or 2D array.
            theta_y: Angular coordinate(s) along y in arcseconds. Matching shape of theta_x.

        Returns:
            Tuple of (alpha_x, alpha_y) deflection angles in arcseconds.
        """
        x_arr = np.asarray(theta_x)
        y_arr = np.asarray(theta_y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch between theta_x {x_arr.shape} and theta_y {y_arr.shape}."
            )

        alpha_x, alpha_y = self._lens_model.alpha(x_arr, y_arr, self._kwargs_lens)

        if np.isscalar(theta_x) and np.isscalar(theta_y):
            return float(alpha_x), float(alpha_y)
        return alpha_x, alpha_y

    def ray_shooting(
        self,
        theta_x: Union[float, int, np.ndarray],
        theta_y: Union[float, int, np.ndarray],
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Map image-plane coordinates (theta_x, theta_y) to source-plane coordinates (beta_x, beta_y).

        Applies the standard gravitational lens equation:
            beta_x = theta_x - alpha_x(theta_x, theta_y)
            beta_y = theta_y - alpha_y(theta_x, theta_y)

        Args:
            theta_x: Angular coordinate(s) along x in arcseconds.
            theta_y: Angular coordinate(s) along y in arcseconds.

        Returns:
            Tuple of (beta_x, beta_y) source-plane coordinates in arcseconds.
        """
        x_arr = np.asarray(theta_x)
        y_arr = np.asarray(theta_y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch between theta_x {x_arr.shape} and theta_y {y_arr.shape}."
            )

        beta_x, beta_y = self._lens_model.ray_shooting(x_arr, y_arr, self._kwargs_lens)

        if np.isscalar(theta_x) and np.isscalar(theta_y):
            return float(beta_x), float(beta_y)
        return beta_x, beta_y

    def convergence(
        self,
        theta_x: Union[float, int, np.ndarray],
        theta_y: Union[float, int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Compute the dimensionless surface mass density / convergence kappa(theta).

        Args:
            theta_x: Angular coordinate(s) along x in arcseconds.
            theta_y: Angular coordinate(s) along y in arcseconds.

        Returns:
            Convergence value(s) kappa (dimensionless).
        """
        x_arr = np.asarray(theta_x)
        y_arr = np.asarray(theta_y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch between theta_x {x_arr.shape} and theta_y {y_arr.shape}."
            )

        kappa = self._lens_model.kappa(x_arr, y_arr, self._kwargs_lens)
        if np.isscalar(theta_x) and np.isscalar(theta_y):
            return float(kappa)
        return kappa

    def potential(
        self,
        theta_x: Union[float, int, np.ndarray],
        theta_y: Union[float, int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Compute the 2D gravitational lensing potential psi(theta) in arcsec^2.

        Args:
            theta_x: Angular coordinate(s) along x in arcseconds.
            theta_y: Angular coordinate(s) along y in arcseconds.

        Returns:
            Lensing potential value(s) in arcsec^2.
        """
        x_arr = np.asarray(theta_x)
        y_arr = np.asarray(theta_y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch between theta_x {x_arr.shape} and theta_y {y_arr.shape}."
            )

        psi = self._lens_model.potential(x_arr, y_arr, self._kwargs_lens)
        if np.isscalar(theta_x) and np.isscalar(theta_y):
            return float(psi)
        return psi

    def magnification(
        self,
        theta_x: Union[float, int, np.ndarray],
        theta_y: Union[float, int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Compute the gravitational magnification mu(theta) at image positions.

        Args:
            theta_x: Angular coordinate(s) along x in arcseconds.
            theta_y: Angular coordinate(s) along y in arcseconds.

        Returns:
            Signed magnification value(s).
        """
        x_arr = np.asarray(theta_x)
        y_arr = np.asarray(theta_y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch between theta_x {x_arr.shape} and theta_y {y_arr.shape}."
            )

        mu = self._lens_model.magnification(x_arr, y_arr, self._kwargs_lens)
        if np.isscalar(theta_x) and np.isscalar(theta_y):
            return float(mu)
        return mu
