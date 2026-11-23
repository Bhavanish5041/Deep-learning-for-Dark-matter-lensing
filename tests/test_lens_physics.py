"""Unit and numerical verification tests for lens physics simulation module.

Tests Singular Isothermal Ellipsoid (SIE) deflector physics, external shear,
coordinate mapping, symmetry, rotation invariance, numerical stability,
and exact agreement with lenstronomy's native LensModel API.
"""

import math
import numpy as np
import pytest
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.Util import param_util

from src.simulation.lens_physics import LensPhysicsModel, SIEConfig, ShearConfig


class TestLensParameterValidation:
    """Tests for parameter validation in SIEConfig and ShearConfig."""

    def test_valid_sie_config(self):
        config = SIEConfig(theta_E=1.5, q=0.75, phi=0.3, center_x=0.1, center_y=-0.2)
        assert config.theta_E == 1.5
        assert config.q == 0.75
        assert config.phi == 0.3
        assert config.center_x == 0.1
        assert config.center_y == -0.2

    def test_sie_invalid_theta_e(self):
        with pytest.raises(ValueError, match="strictly positive"):
            SIEConfig(theta_E=0.0, q=0.8, phi=0.0)
        with pytest.raises(ValueError, match="strictly positive"):
            SIEConfig(theta_E=-1.2, q=0.8, phi=0.0)

    def test_sie_invalid_axis_ratio(self):
        with pytest.raises(ValueError, match="interval \\(0, 1.0\\]"):
            SIEConfig(theta_E=1.0, q=0.0, phi=0.0)
        with pytest.raises(ValueError, match="interval \\(0, 1.0\\]"):
            SIEConfig(theta_E=1.0, q=-0.5, phi=0.0)
        with pytest.raises(ValueError, match="interval \\(0, 1.0\\]"):
            SIEConfig(theta_E=1.0, q=1.05, phi=0.0)

    def test_sie_non_finite_parameters(self):
        with pytest.raises(ValueError, match="finite float"):
            SIEConfig(theta_E=float("nan"), q=0.8, phi=0.0)
        with pytest.raises(ValueError, match="finite float"):
            SIEConfig(theta_E=1.0, q=float("inf"), phi=0.0)
        with pytest.raises(ValueError, match="finite float"):
            SIEConfig(theta_E=1.0, q=0.8, phi=float("nan"))

    def test_sie_from_degrees(self):
        config = SIEConfig.from_degrees(theta_E=1.2, q=0.7, phi_deg=45.0)
        assert pytest.approx(config.phi, abs=1e-12) == math.pi / 4.0

    def test_sie_radii_properties(self):
        config = SIEConfig(theta_E=1.2, q=0.64, phi=0.0)
        # major axis = theta_E / sqrt(q) = 1.2 / 0.8 = 1.5
        assert pytest.approx(config.major_axis_einstein_radius, rel=1e-9) == 1.5
        # minor axis = theta_E * sqrt(q) = 1.2 * 0.8 = 0.96
        assert pytest.approx(config.minor_axis_einstein_radius, rel=1e-9) == 0.96

    def test_valid_shear_config(self):
        shear = ShearConfig(gamma=0.05, phi=0.2, ra_0=0.1, dec_0=-0.1)
        assert shear.gamma == 0.05
        assert shear.phi == 0.2
        assert shear.ra_0 == 0.1
        assert shear.dec_0 == -0.1

    def test_shear_invalid_gamma(self):
        with pytest.raises(ValueError, match="non-negative"):
            ShearConfig(gamma=-0.01, phi=0.0)

    def test_shear_from_degrees(self):
        shear = ShearConfig.from_degrees(gamma=0.08, phi_deg=90.0)
        assert pytest.approx(shear.phi, abs=1e-12) == math.pi / 2.0

    def test_model_type_checking(self):
        with pytest.raises(TypeError, match="instance of SIEConfig"):
            LensPhysicsModel(sie_config="not_a_config")  # type: ignore

        sie = SIEConfig(theta_E=1.0, q=0.8, phi=0.0)
        with pytest.raises(TypeError, match="instance of ShearConfig"):
            LensPhysicsModel(sie_config=sie, shear_config="not_a_shear")  # type: ignore


class TestNumericalVerification:
    """Numerical verification suite for the lens physics calculations."""

    @pytest.fixture
    def standard_sie(self):
        return SIEConfig(theta_E=1.35, q=0.72, phi=0.45, center_x=0.05, center_y=-0.08)

    @pytest.fixture
    def standard_shear(self):
        return ShearConfig(gamma=0.04, phi=0.85, ra_0=0.05, dec_0=-0.08)

    def test_sis_circular_limit(self):
        """Verify that as q -> 1.0, SIE deflection converges to the analytic SIS limit."""
        theta_E = 1.5
        # Set q extremely close to 1
        sie_near_sis = SIEConfig(theta_E=theta_E, q=0.999999, phi=0.0, center_x=0.0, center_y=0.0)
        model = LensPhysicsModel(sie_near_sis)

        x = np.array([1.2, -0.8, 0.0, 2.5, -1.5])
        y = np.array([0.5, 1.4, -1.0, -0.5, -2.0])
        r = np.sqrt(x**2 + y**2)

        alpha_x, alpha_y = model.deflection_angles(x, y)

        # Analytic SIS deflection: alpha_x = theta_E * x / r, alpha_y = theta_E * y / r
        alpha_x_expected = theta_E * x / r
        alpha_y_expected = theta_E * y / r

        np.testing.assert_allclose(alpha_x, alpha_x_expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(alpha_y, alpha_y_expected, rtol=1e-5, atol=1e-5)

        # Compare convergence kappa against SIS: kappa_sis = theta_E / (2 * r)
        kappa = model.convergence(x, y)
        kappa_expected = theta_E / (2.0 * r)
        np.testing.assert_allclose(kappa, kappa_expected, rtol=1e-5, atol=1e-5)

    def test_zero_shear_behaviour(self, standard_sie):
        """Verify that shear=None produces identical results to zero-magnitude shear."""
        model_none = LensPhysicsModel(standard_sie, shear_config=None)
        model_zero = LensPhysicsModel(standard_sie, shear_config=ShearConfig(gamma=0.0, phi=0.3))

        x = np.linspace(-2.0, 2.0, 15)
        y = np.linspace(-2.0, 2.0, 15)
        xx, yy = np.meshgrid(x, y)

        ax_none, ay_none = model_none.deflection_angles(xx, yy)
        ax_zero, ay_zero = model_zero.deflection_angles(xx, yy)

        np.testing.assert_array_equal(ax_none, ax_zero)
        np.testing.assert_array_equal(ay_none, ay_zero)

        bx_none, by_none = model_none.ray_shooting(xx, yy)
        bx_zero, by_zero = model_zero.ray_shooting(xx, yy)

        np.testing.assert_array_equal(bx_none, bx_zero)
        np.testing.assert_array_equal(by_none, by_zero)

    def test_shear_deflection_additive(self, standard_sie, standard_shear):
        """Verify that total deflection is the sum of pure SIE and linear shear."""
        model_combined = LensPhysicsModel(standard_sie, standard_shear)
        model_pure_sie = LensPhysicsModel(standard_sie, shear_config=None)

        x = np.array([0.5, -1.2, 1.8])
        y = np.array([0.8, 0.4, -1.5])

        ax_comb, ay_comb = model_combined.deflection_angles(x, y)
        ax_sie, ay_sie = model_pure_sie.deflection_angles(x, y)

        # Expected shear contribution:
        # gamma1 = gamma * cos(2*phi), gamma2 = gamma * sin(2*phi)
        g1, g2 = standard_shear.to_cartesian()
        dx = x - standard_shear.ra_0
        dy = y - standard_shear.dec_0
        delta_ax_expected = g1 * dx + g2 * dy
        delta_ay_expected = g2 * dx - g1 * dy

        np.testing.assert_allclose(ax_comb - ax_sie, delta_ax_expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(ay_comb - ay_sie, delta_ay_expected, rtol=1e-12, atol=1e-14)

    def test_deflection_angle_symmetry(self):
        """Verify point-reflection anti-symmetry: alpha(-theta) = -alpha(theta)."""
        sie = SIEConfig(theta_E=1.2, q=0.68, phi=0.35, center_x=0.0, center_y=0.0)
        shear = ShearConfig(gamma=0.05, phi=0.2, ra_0=0.0, dec_0=0.0)
        model = LensPhysicsModel(sie, shear)

        x = np.array([0.3, -1.1, 2.0, -0.7])
        y = np.array([0.9, 0.4, -1.2, -1.8])

        ax_pos, ay_pos = model.deflection_angles(x, y)
        ax_neg, ay_neg = model.deflection_angles(-x, -y)

        # Point anti-symmetry: alpha(-theta) = -alpha(theta)
        np.testing.assert_allclose(ax_pos, -ax_neg, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(ay_pos, -ay_neg, rtol=1e-14, atol=1e-15)

        # Potential is symmetric: psi(-theta) = psi(theta)
        psi_pos = model.potential(x, y)
        psi_neg = model.potential(-x, -y)
        np.testing.assert_allclose(psi_pos, psi_neg, rtol=1e-14, atol=1e-15)

        # Convergence is symmetric: kappa(-theta) = kappa(theta)
        # Note: lenstronomy computes kappa via forward finite-differencing on derivatives with step h=1e-5,
        # so point reflection difference has O(h) truncation error ~ 1e-5.
        kappa_pos = model.convergence(x, y)
        kappa_neg = model.convergence(-x, -y)
        np.testing.assert_allclose(kappa_pos, kappa_neg, rtol=1e-4, atol=1e-5)

    def test_rotation_of_lens_position_angle(self):
        """Verify coordinate rotation invariance under rotation of the lens position angle."""
        theta_E = 1.3
        q = 0.65
        phi0 = 0.2
        dphi = 0.75  # rotation in radians

        sie_orig = SIEConfig(theta_E=theta_E, q=q, phi=phi0, center_x=0.0, center_y=0.0)
        sie_rot = SIEConfig(theta_E=theta_E, q=q, phi=phi0 + dphi, center_x=0.0, center_y=0.0)

        model_orig = LensPhysicsModel(sie_orig)
        model_rot = LensPhysicsModel(sie_rot)

        x = np.array([0.8, -1.2, 0.4, -0.6])
        y = np.array([0.5, 0.7, -1.1, -1.5])

        # Rotate coordinates by dphi: [x', y'] = R(dphi) [x, y]
        cos_d = math.cos(dphi)
        sin_d = math.sin(dphi)
        x_rot = cos_d * x - sin_d * y
        y_rot = sin_d * x + cos_d * y

        # Deflections for original model
        ax_orig, ay_orig = model_orig.deflection_angles(x, y)
        # Expected rotated deflections
        ax_rot_expected = cos_d * ax_orig - sin_d * ay_orig
        ay_rot_expected = sin_d * ax_orig + cos_d * ay_orig

        ax_rot, ay_rot = model_rot.deflection_angles(x_rot, y_rot)

        np.testing.assert_allclose(ax_rot, ax_rot_expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(ay_rot, ay_rot_expected, rtol=1e-12, atol=1e-14)

    def test_finite_values_near_centre(self):
        """Verify that deflection angles, potential, and ray-shooting remain finite near and at center."""
        sie = SIEConfig(theta_E=1.5, q=0.7, phi=0.3, center_x=0.0, center_y=0.0)
        model = LensPhysicsModel(sie)

        # Exact center (0, 0)
        ax0, ay0 = model.deflection_angles(0.0, 0.0)
        assert math.isfinite(ax0)
        assert math.isfinite(ay0)
        bx0, by0 = model.ray_shooting(0.0, 0.0)
        assert math.isfinite(bx0)
        assert math.isfinite(by0)

        # Deflection at exact center regularizes to 0 by symmetry
        assert ax0 == 0.0
        assert ay0 == 0.0

        # Extremely close to center (1e-6, 1e-9, 1e-12 arcsec)
        radii = [1e-6, 1e-9, 1e-12]
        for eps in radii:
            ax, ay = model.deflection_angles(eps, eps)
            assert math.isfinite(ax)
            assert math.isfinite(ay)
            # Magnitude must be bounded by major-axis limit: theta_E / sqrt(q)
            bound = sie.major_axis_einstein_radius * 1.05
            assert math.sqrt(ax**2 + ay**2) <= bound

    def test_coordinate_convention_offset_centre(self):
        """Verify that shifting the lens center translates the deflection field consistently."""
        cx, cy = 0.45, -0.35
        sie_centered = SIEConfig(theta_E=1.2, q=0.75, phi=0.2, center_x=0.0, center_y=0.0)
        sie_offset = SIEConfig(theta_E=1.2, q=0.75, phi=0.2, center_x=cx, center_y=cy)

        model_centered = LensPhysicsModel(sie_centered)
        model_offset = LensPhysicsModel(sie_offset)

        dx = np.array([0.5, -0.8, 1.2])
        dy = np.array([0.3, 0.9, -0.6])

        ax_c, ay_c = model_centered.deflection_angles(dx, dy)
        ax_off, ay_off = model_offset.deflection_angles(dx + cx, dy + cy)

        np.testing.assert_allclose(ax_off, ax_c, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(ay_off, ay_c, rtol=1e-14, atol=1e-14)

    def test_lens_equation_exact_consistency(self, standard_sie, standard_shear):
        """Verify that beta = theta - alpha holds exactly for scalars and arrays."""
        model = LensPhysicsModel(standard_sie, standard_shear)

        # 1. Scalar floats
        tx, ty = 1.25, -0.85
        ax, ay = model.deflection_angles(tx, ty)
        bx, by = model.ray_shooting(tx, ty)
        assert pytest.approx(bx, abs=1e-15) == tx - ax
        assert pytest.approx(by, abs=1e-15) == ty - ay

        # 2. 2D Meshgrid
        gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, 10), np.linspace(-2.0, 2.0, 10))
        gax, gay = model.deflection_angles(gx, gy)
        gbx, gby = model.ray_shooting(gx, gy)
        np.testing.assert_array_equal(gbx, gx - gax)
        np.testing.assert_array_equal(gby, gy - gay)

    def test_deterministic_results(self, standard_sie, standard_shear):
        """Verify that repeated evaluations yield bitwise identical outputs."""
        model = LensPhysicsModel(standard_sie, standard_shear)
        x = np.linspace(-1.5, 1.5, 20)
        y = np.linspace(-1.5, 1.5, 20)

        ax1, ay1 = model.deflection_angles(x, y)
        ax2, ay2 = model.deflection_angles(x, y)
        np.testing.assert_array_equal(ax1, ax2)
        np.testing.assert_array_equal(ay1, ay2)

        bx1, by1 = model.ray_shooting(x, y)
        bx2, by2 = model.ray_shooting(x, y)
        np.testing.assert_array_equal(bx1, bx2)
        np.testing.assert_array_equal(by1, by2)

    def test_direct_comparison_against_lenstronomy_api(self, standard_sie, standard_shear):
        """Verify bitwise/floating-point parity against raw lenstronomy LensModel API."""
        wrapper_model = LensPhysicsModel(standard_sie, standard_shear)

        raw_lens_model = LensModel(lens_model_list=["SIE", "SHEAR"])
        kwargs_lens = [
            standard_sie.to_lenstronomy_kwargs(),
            standard_shear.to_lenstronomy_kwargs(),
        ]

        x = np.array([-1.8, -0.5, 0.3, 1.4, 2.1])
        y = np.array([1.2, -1.1, 0.7, -0.4, 1.9])

        # 1. Deflection angles
        wrap_ax, wrap_ay = wrapper_model.deflection_angles(x, y)
        raw_ax, raw_ay = raw_lens_model.alpha(x, y, kwargs_lens)
        np.testing.assert_array_equal(wrap_ax, raw_ax)
        np.testing.assert_array_equal(wrap_ay, raw_ay)

        # 2. Ray shooting
        wrap_bx, wrap_by = wrapper_model.ray_shooting(x, y)
        raw_bx, raw_by = raw_lens_model.ray_shooting(x, y, kwargs_lens)
        np.testing.assert_array_equal(wrap_bx, raw_bx)
        np.testing.assert_array_equal(wrap_by, raw_by)

        # 3. Convergence (kappa)
        wrap_k = wrapper_model.convergence(x, y)
        raw_k = raw_lens_model.kappa(x, y, kwargs_lens)
        np.testing.assert_array_equal(wrap_k, raw_k)

        # 4. Potential (psi)
        wrap_psi = wrapper_model.potential(x, y)
        raw_psi = raw_lens_model.potential(x, y, kwargs_lens)
        np.testing.assert_array_equal(wrap_psi, raw_psi)

        # 5. Magnification (mu)
        wrap_mu = wrapper_model.magnification(x, y)
        raw_mu = raw_lens_model.magnification(x, y, kwargs_lens)
        np.testing.assert_array_equal(wrap_mu, raw_mu)
