# -*- coding: utf-8 -*-
r'''Tests for evaluation/physical_balance/physics.py.

Analytic checks of the hypsometric equation, the ln p trapezoid and its
direction, geopotential against height, the validity of levels over
high terrain, the geostrophic wind and force residual on the 5.625 deg
model grid, f, the periodic longitude, the polar rows and the second
order convergence of the centred differences.
'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.physical_balance import physics


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
LEVELS = np.array([850.0, 700.0, 600.0, 500.0])
T0 = 250.0
U0 = 10.0
# Centred differences over two cells of h: d/dx sin(x) = cos(x) sinc.
H = np.deg2rad(5.625)
SINC = np.sin(H) / H


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_grid(resolution: float) -> tuple[np.ndarray, np.ndarray]:
    r'''Latitude and longitude of a global grid of cell centres.'''
    n_lat = int(round(180.0 / resolution))
    n_lon = int(round(360.0 / resolution))
    latitude = -90.0 + resolution * (np.arange(n_lat) + 0.5)
    return latitude, resolution * np.arange(n_lon)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestHydrostaticUnittest:
    r'''Thickness from geopotential and from temperature.'''

    def test_isothermal_thickness_matches_hypsometric_equation(
            self,
    ) -> None:
        r'''H_T = H_Z = (R_d T0 / g0) ln(850 / 500) for T = T0.'''
        geopotential = -physics.R_DRY * T0 * np.log(LEVELS / 1000.0)
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)

        h_t = physics.thickness_from_temperature(
            np.full(4, T0), LEVELS, 850.0, 500.0,
        )
        h_z = physics.thickness_from_geopotential(
            geopotential[3], geopotential[0],
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)
        assert float(h_z) == pytest.approx(expected, rel=1e-12)
        assert expected == pytest.approx(3883.0, abs=1.0)

    def test_linear_temperature_in_ln_p_is_exact(self) -> None:
        r'''The trapezoid integrates T linear in ln p exactly.'''
        temperature = 250.0 + 20.0 * np.log(LEVELS / 500.0)
        span = np.log(850.0 / 500.0)
        expected = (physics.R_DRY / physics.G0
                    * (250.0 * span + 10.0 * span ** 2))

        h_t = physics.thickness_from_temperature(
            temperature, LEVELS, 850.0, 500.0,
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)

    def test_bound_between_levels_is_interpolated_in_ln_p(self) -> None:
        r'''A bottom at 800 hPa is interpolated between 850 and 700.'''
        temperature = 250.0 + 20.0 * np.log(LEVELS / 500.0)
        span = np.log(800.0 / 500.0)
        expected = (physics.R_DRY / physics.G0
                    * (250.0 * span + 10.0 * span ** 2))

        h_t = physics.thickness_from_temperature(
            temperature, LEVELS, 800.0, 500.0,
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)
        assert physics.layer_pressures(LEVELS, 800.0, 500.0).tolist() == [
            500.0, 600.0, 700.0, 800.0,
        ]

    def test_level_order_keeps_a_positive_thickness(self) -> None:
        r'''Reversed levels give the same positive H_T, in m.'''
        temperature = np.array([280.0, 270.0, 262.0, 255.0])

        forward = physics.thickness_from_temperature(
            temperature, LEVELS, 850.0, 500.0,
        )
        backward = physics.thickness_from_temperature(
            temperature[::-1], LEVELS[::-1], 850.0, 500.0,
        )

        assert float(forward) > 3000.0
        assert float(backward) == pytest.approx(float(forward), rel=1e-14)

    def test_thickness_along_the_level_axis_of_fields(self) -> None:
        r'''Fields (time, level, lat, lon) give H_T (time, lat, lon).'''
        fields = np.full((2, 4, 3, 5), T0)
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)

        h_t = physics.thickness_from_temperature(
            fields, LEVELS, 850.0, 500.0, axis=1,
        )

        assert h_t.shape == (2, 3, 5)
        np.testing.assert_allclose(h_t, expected, rtol=1e-12)

    def test_geopotential_and_height_give_one_thickness(self) -> None:
        r'''Phi is divided by g0 once; height is not divided again.'''
        from_phi = physics.thickness_from_geopotential(
            physics.G0 * 5500.0, physics.G0 * 1500.0, "geopotential",
        )
        from_height = physics.thickness_from_geopotential(
            5500.0, 1500.0, "gpm",
        )

        assert float(from_phi) == pytest.approx(4000.0, rel=1e-12)
        assert float(from_height) == 4000.0

    def test_virtual_temperature_adds_the_humidity_term(self) -> None:
        r'''T_v = T (1 + 0.61 q); without q it is T.'''
        virtual = physics.virtual_temperature(np.array(300.0),
                                              np.array(0.01))
        dry = physics.virtual_temperature(np.array(300.0))

        assert float(virtual) == pytest.approx(301.83, rel=1e-12)
        assert float(dry) == 300.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHydrostaticErrors:
    r'''Layers beyond the levels and unknown units are refused.'''

    def test_layer_beyond_the_levels_is_not_extrapolated(self) -> None:
        r'''A bottom at 1000 hPa needs levels down to 1000 hPa.'''
        with pytest.raises(ValueError, match="extrapolated"):
            physics.thickness_from_temperature(
                np.full(4, T0), LEVELS, 1000.0, 500.0,
            )

    def test_top_must_have_the_smaller_pressure(self) -> None:
        r'''A layer written top first is refused.'''
        with pytest.raises(ValueError, match="smaller pressure"):
            physics.layer_pressures(LEVELS, 500.0, 850.0)

    def test_unknown_geopotential_units(self) -> None:
        r'''Only geopotential and gpm are known.'''
        with pytest.raises(ValueError, match="units"):
            physics.thickness_from_geopotential(1.0, 0.0, "dam")


class TestGeostrophicUnittest:
    r'''f, derivatives, geostrophic wind, residuals and validity.'''

    def test_coriolis_value_and_equator_band(self) -> None:
        r'''f(45 N) = 1.0313e-4 s-1, negative south, NaN near 0.'''
        assert float(physics.coriolis(np.array(45.0))) == pytest.approx(
            1.0313e-4, rel=1e-4,
        )
        assert float(physics.coriolis(np.array(-45.0))) < 0.0
        assert np.isnan(physics.coriolis(np.array([5.0, -9.9]))).all()

    def test_uniform_westerly_from_cosine_geopotential(self) -> None:
        r'''Phi = 2 Omega a U0 cos(phi) gives U_g = U0 sinc, V_g = 0.'''
        profile = (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0
                   * np.cos(np.deg2rad(LATITUDE)))
        field = np.repeat(profile[:, None], LONGITUDE.size, axis=1)

        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)

        rows = np.abs(LATITUDE[1:-1]) >= 10.0
        np.testing.assert_allclose(u_g[1:-1][rows], U0 * SINC, rtol=1e-10)
        assert float(np.nanmax(np.abs(v_g))) == 0.0
        assert 1.0 - SINC == pytest.approx(H ** 2 / 6.0, rel=1e-2)

    def test_meridional_wind_from_a_longitude_wave(self) -> None:
        r'''Phi = A sin(lambda) gives the analytic V_g, U_g = 0.'''
        amplitude = 1.0e4
        lam = np.deg2rad(LONGITUDE)
        phi = np.deg2rad(LATITUDE)
        field = amplitude * np.tile(np.sin(lam), (LATITUDE.size, 1))
        f = 2.0 * physics.OMEGA * np.sin(phi)
        expected = (amplitude * np.cos(lam)[None, :] * SINC
                    / (f * physics.EARTH_RADIUS * np.cos(phi))[:, None])

        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)

        rows = np.abs(LATITUDE) >= 10.0
        np.testing.assert_allclose(v_g[rows], expected[rows], rtol=1e-10,
                                   atol=1e-12)
        inner = rows[1:-1]
        np.testing.assert_allclose(u_g[1:-1][inner], 0.0, atol=1e-12)

    def test_force_residual_identity_and_balanced_zero(self) -> None:
        r'''R_x = f V_a, R_y = -f U_a; a geostrophic wind gives 0.'''
        rng = np.random.default_rng(seed=19921225)
        lam = np.deg2rad(LONGITUDE)
        field = 5.0e4 + 1.0e4 * np.outer(np.cos(np.deg2rad(LATITUDE)),
                                         np.sin(2.0 * lam))
        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)
        u = u_g + rng.normal(size=u_g.shape)
        v = v_g + rng.normal(size=v_g.shape)
        f = physics.coriolis(LATITUDE)[:, None]

        r_x, r_y, pgf = physics.force_residual(field, u, v, LATITUDE,
                                               LONGITUDE)
        balanced = physics.force_residual(field, u_g, v_g, LATITUDE,
                                          LONGITUDE)

        np.testing.assert_allclose(r_x, f * (v - v_g), rtol=1e-9,
                                   atol=1e-15)
        np.testing.assert_allclose(r_y, -f * (u - u_g), rtol=1e-9,
                                   atol=1e-15)
        rows = np.abs(LATITUDE) >= 10.0
        np.testing.assert_allclose(
            pgf[rows], (np.abs(f) * np.hypot(u_g, v_g))[rows], rtol=1e-9,
        )
        assert float(np.nanmax(np.abs(balanced[0]))) < 1e-15
        assert float(np.nanmax(np.abs(balanced[1]))) < 1e-15

    def test_ageostrophic_wind_is_the_difference(self) -> None:
        r'''U = U_g + 1 gives U_a = 1; the speed is the vector norm.'''
        u_a, v_a, speed = physics.ageostrophic_wind(
            np.array([11.0]), np.array([3.0]), np.array([10.0]),
            np.array([7.0]),
        )

        assert u_a.tolist() == [1.0]
        assert v_a.tolist() == [-4.0]
        assert speed[0] == pytest.approx(np.sqrt(17.0))

    def test_wind_angle_masks_slow_winds(self) -> None:
        r'''Perpendicular winds are 90 deg apart; slow ones are NaN.'''
        angle = physics.wind_angle(
            np.array([10.0, 1.0]), np.array([0.0, 0.0]),
            np.array([0.0, 1.0]), np.array([10.0, 0.0]), 5.0,
        )

        assert angle[0] == pytest.approx(90.0)
        assert np.isnan(angle[1])

    def test_high_terrain_invalidates_850_and_its_stencil(self) -> None:
        r'''sp = 840 hPa: 850 hPa invalid there and for its neighbours.'''
        surface = np.full((5, 6), 101000.0)
        surface[2, 3] = 84000.0
        expected = np.ones((5, 6), dtype=bool)
        expected[[0, -1]] = False
        for row, column in ((2, 3), (1, 3), (3, 3), (2, 2), (2, 4)):
            expected[row, column] = False

        valid_850 = physics.level_valid(850.0, surface)
        valid_700 = physics.level_valid(700.0, surface)

        assert not valid_850[2, 3]
        assert valid_700.all()
        np.testing.assert_array_equal(physics.stencil_valid(valid_850),
                                      expected)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestGeostrophicEdgeCases:
    r'''Periodic longitude, polar rows and the order of accuracy.'''

    def test_periodic_longitude_wraps_at_zero(self) -> None:
        r'''The 0 E column uses 354.375 E: d sin / d lambda = sinc.'''
        lam = np.deg2rad(LONGITUDE)
        field = np.tile(np.sin(lam), (LATITUDE.size, 1))

        _, d_lambda = physics.spherical_gradients(field, LATITUDE,
                                                  LONGITUDE)

        np.testing.assert_allclose(d_lambda[10], np.cos(lam) * SINC,
                                   atol=1e-12)
        assert d_lambda[10, 0] == pytest.approx(SINC, rel=1e-12)

    def test_polar_rows_have_no_meridional_derivative(self) -> None:
        r'''The first and last latitude are NaN, the next ones not.'''
        field = np.tile(np.cos(np.deg2rad(LATITUDE))[:, None], (1, 64))

        d_phi, _ = physics.spherical_gradients(field, LATITUDE, LONGITUDE)

        assert np.isnan(d_phi[[0, -1]]).all()
        assert np.isfinite(d_phi[1:-1]).all()

    def test_centred_differences_are_second_order(self) -> None:
        r'''Four times finer gives about sixteen times smaller errors.'''
        errors = []
        for resolution in (5.625, 1.40625):
            latitude, longitude = _make_grid(resolution)
            lam = np.deg2rad(longitude)
            field = np.tile(np.sin(3.0 * lam), (latitude.size, 1))
            _, d_lambda = physics.spherical_gradients(field, latitude,
                                                      longitude)
            errors.append(np.max(np.abs(d_lambda[0]
                                        - 3.0 * np.cos(3.0 * lam))))

        assert errors[0] / errors[1] == pytest.approx(16.0, rel=0.05)

    def test_wider_stencil_halves_the_resolution(self) -> None:
        r'''step=2 differences over 4 cells; the two polar rows twice.'''
        lam = np.deg2rad(LONGITUDE)
        field = np.tile(np.sin(lam), (LATITUDE.size, 1))

        d_phi, d_lambda = physics.spherical_gradients(
            field, LATITUDE, LONGITUDE, step=2,
        )

        sinc_2 = np.sin(2.0 * H) / (2.0 * H)
        np.testing.assert_allclose(d_lambda[10], np.cos(lam) * sinc_2,
                                   atol=1e-12)
        assert np.isnan(d_phi[[0, 1, -2, -1]]).all()


class TestGeostrophicErrors:
    r'''Grids the derivatives cannot use are refused.'''

    def test_descending_latitude_is_refused(self) -> None:
        r'''Latitude must run south to north.'''
        with pytest.raises(ValueError, match="south to north"):
            physics.spherical_gradients(np.zeros((32, 64)),
                                        LATITUDE[::-1], LONGITUDE)

    def test_partial_longitude_circle_is_refused(self) -> None:
        r'''Periodic differences need the full circle.'''
        with pytest.raises(ValueError, match="full circle"):
            physics.spherical_gradients(np.zeros((32, 10)), LATITUDE,
                                        LONGITUDE[:10])
