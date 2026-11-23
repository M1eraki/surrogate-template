# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/spherical_diagnostics.py.

Covers the derivatives of a constant field, the analytic vorticity and
divergence of a solid-body zonal wind, the second-order convergence of
the longitude and mixed derivatives, the periodic longitude boundary,
the latitude order, irregular latitudes, the boundary choices, poles
and invalid points, the gradients, Coriolis parameter and flux
divergence, the area weights and statistics, and the refused inputs.
'''

# System modules
import math

# External modules
import numpy as np
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import spherical_diagnostics as spherical


A = spherical.EARTH_RADIUS
U0 = 20.0
CONSTANT = 5500.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_grid(
        n_lat: int,
        n_lon: int,
        poles: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Cell-centre (or pole-to-pole) latitudes and regular longitudes.'''
    if poles:
        lat = np.linspace(-90.0, 90.0, n_lat)
    else:
        lat = -90.0 + 180.0 / n_lat * (np.arange(n_lat) + 0.5)
    return lat, np.arange(n_lon) * 360.0 / n_lon


def _make_field(
        function: object,
        lat: np.ndarray,
        lon: np.ndarray,
        units: str = "",
) -> xr.DataArray:
    r'''``function(phi, lambda)`` with a leading time dim of two steps.'''
    phi, lam = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    values = np.stack([function(phi, lam)] * 2).astype(np.float64)
    return xr.DataArray(
        values, dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lat, "longitude": lon},
        attrs={"units": units} if units else {},
    )


def _make_wind(
        n_lat: int,
        n_lon: int,
) -> tuple[xr.DataArray, xr.DataArray]:
    r'''Solid-body zonal wind ``U0 cos(phi)`` and no meridional wind.'''
    lat, lon = _make_grid(n_lat, n_lon)
    u = _make_field(lambda phi, lam: U0 * np.cos(phi) + 0.0 * lam,
                    lat, lon, "m s-1")
    return u, xr.zeros_like(u)


def _order(errors: list[float]) -> np.ndarray:
    r'''Observed orders of accuracy between successive halvings.'''
    errors = np.asarray(errors, dtype=float)
    return np.log2(errors[:-1] / errors[1:])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSphericalDiagnosticsFunctional:
    r'''Analytic fields, convergence and boundaries.'''

    def test_constant_field_has_zero_derivatives(self) -> None:
        r'''Every derivative and gradient of a constant field is zero.'''
        lat, lon = _make_grid(32, 64)
        field = _make_field(lambda phi, lam: np.full(phi.shape, CONSTANT),
                            lat, lon, "m")

        results = [
            spherical.d_dlambda(field),
            spherical.d_dphi(field, "one-sided"),
            spherical.d2_dlambda2(field),
            spherical.d2_dphi2(field, "one-sided"),
            spherical.d2_dlambda_dphi(field, "one-sided"),
            spherical.grad_x(field),
            spherical.grad_y(field, "one-sided"),
        ]

        for result in results:
            assert np.isfinite(result.values).all()
            np.testing.assert_allclose(result.values, 0.0, atol=1.0e-8)

    def test_solid_body_wind_vorticity_matches_analytic(self) -> None:
        r'''zeta of u = U0 cos(phi), v = 0 is 2 U0 sin(phi) / a.'''
        u, v = _make_wind(360, 360)
        lat = np.radians(u["latitude"].values)

        vort = spherical.zeta(u, v)

        exact = 2.0 * U0 * np.sin(lat) / A
        np.testing.assert_allclose(
            vort.values[:, 1:-1], np.broadcast_to(
                exact[1:-1, None], vort.values[:, 1:-1].shape),
            rtol=1.0e-4, atol=1.0e-15,
        )
        assert vort.attrs["units"] == "s-1"

    def test_solid_body_wind_is_non_divergent(self) -> None:
        r'''The divergence of u = U0 cos(phi), v = 0 is zero.'''
        u, v = _make_wind(90, 180)

        divergence = spherical.div_h(u, v)

        assert np.nanmax(np.abs(divergence.values)) <= 1.0e-18
        assert divergence.attrs["units"] == "s-1"

    def test_longitude_derivatives_converge_at_second_order(self) -> None:
        r'''Errors of d/dlambda and d2/dlambda2 of sin(3 lambda) fall 4x.'''
        first, second = [], []
        for n_lon in (32, 64, 128):
            lat, lon = _make_grid(4, n_lon)
            field = _make_field(lambda phi, lam: np.sin(3.0 * lam) + 0 * phi,
                                lat, lon)
            lam = np.radians(lon)
            first.append(np.abs(spherical.d_dlambda(field).values
                                - 3.0 * np.cos(3.0 * lam)).max())
            second.append(np.abs(spherical.d2_dlambda2(field).values
                                 + 9.0 * np.sin(3.0 * lam)).max())

        for order in (*_order(first), *_order(second)):
            assert 1.9 < order < 2.1

    def test_longitude_boundary_is_periodic(self) -> None:
        r'''0 and 354 degrees are neighbours; any start gives the same.'''
        lat = np.array([-30.0, 0.0, 30.0])
        lon = np.arange(60) * 6.0
        step = math.radians(6.0)
        field = _make_field(lambda phi, lam: np.sin(lam) + 0.0 * phi,
                            lat, lon)
        shifted = _make_field(lambda phi, lam: np.sin(lam) + 0.0 * phi,
                              lat, lon - 180.0)

        slope = spherical.d_dlambda(field)
        other = spherical.d_dlambda(spherical.standardize_grid(shifted))

        expected = np.cos(np.radians(lon)) * math.sin(step) / step
        np.testing.assert_allclose(slope.values[0, 1], expected,
                                   rtol=1.0e-10, atol=1.0e-12)
        np.testing.assert_allclose(other.values, slope.values,
                                   rtol=1.0e-10, atol=1.0e-12)

    def test_north_to_south_input_is_refused_or_standardized(self) -> None:
        r'''Descending latitude raises; standardize_grid makes it usable.'''
        lat, lon = _make_grid(18, 36)
        function = lambda phi, lam: np.sin(2.0 * phi) * np.cos(lam)  # noqa
        ascending = _make_field(function, lat, lon)
        descending = _make_field(function, lat[::-1], lon)

        with pytest.raises(spherical.GridError, match="south to north"):
            spherical.d_dphi(descending)

        np.testing.assert_allclose(
            spherical.d_dphi(spherical.standardize_grid(descending)).values,
            spherical.d_dphi(ascending).values, equal_nan=True,
        )

    def test_mixed_derivative_is_correct_and_order_free(self) -> None:
        r'''The mixed derivative converges and both orders agree.'''
        errors = []
        for n_lat in (18, 36, 72):
            lat, lon = _make_grid(n_lat, 2 * n_lat)
            field = _make_field(
                lambda phi, lam: np.sin(2.0 * phi) * np.cos(lam), lat, lon,
            )
            phi, lam = np.meshgrid(np.radians(lat), np.radians(lon),
                                   indexing="ij")
            mixed = spherical.d2_dlambda_dphi(field)
            exact = -2.0 * np.cos(2.0 * phi) * np.sin(lam)
            errors.append(np.abs(mixed.values[:, 1:-1]
                                 - exact[1:-1]).max())
            reverse = spherical.d_dphi(spherical.d_dlambda(field))
            np.testing.assert_allclose(reverse.values[:, 1:-1],
                                       mixed.values[:, 1:-1],
                                       rtol=1.0e-12, atol=1.0e-12)
            assert mixed.attrs["reverse_order_max_abs_difference"] <= 1e-12

        for order in _order(errors):
            assert 1.8 < order < 2.2

    def test_poles_and_invalid_points_give_no_infinite_values(self) -> None:
        r'''Poles and bad points give NaN where needed, never infinity.'''
        lat, lon = _make_grid(37, 72, poles=True)
        u = _make_field(lambda phi, lam: U0 * np.cos(phi) + 0.0 * lam,
                        lat, lon, "m s-1")
        v = _make_field(lambda phi, lam: np.cos(phi) * np.sin(lam),
                        lat, lon, "m s-1")
        u.values[0, 10, 5] = np.nan
        v.values[0, 20, 30] = np.inf

        results = [
            spherical.zeta(u, v, "one-sided"),
            spherical.div_h(u, v, "one-sided"),
            spherical.grad_x(u),
            spherical.grad_y(v, "one-sided"),
            spherical.absolute_vorticity(u, v, "one-sided"),
            spherical.d2_dlambda_dphi(v, "one-sided"),
        ]

        for result in results:
            assert not np.isinf(result.values).any()
        for result in results[:3]:
            assert np.isnan(result.values[:, [0, -1]]).all()
        vort = results[0]
        assert np.isnan(vort.values[0, 9:12, 5]).all()
        assert np.isnan(vort.values[0, 20, [29, 31]]).all()
        assert np.isfinite(vort.values[0, 10, 7])
        assert np.isfinite(vort.values[1, 1:-1]).all()
        masked = spherical.mask_latitudes(vort, 80.0)
        assert np.isnan(masked.values[:, np.abs(lat) > 80.0]).all()
        assert masked.attrs["masked_poleward_of_deg"] == 80.0


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSphericalDiagnosticsUnittest:
    r'''Irregular latitudes, gradients, Coriolis and area statistics.'''

    def test_irregular_latitudes_use_actual_spacing(self) -> None:
        r'''phi^2 and phi^3 derive exactly on an irregular latitude axis.'''
        lat = np.array([-80.0, -70.0, -55.0, -45.0, -20.0, -10.0, 5.0,
                        30.0, 40.0, 60.0, 75.0, 85.0])
        lon = np.arange(8) * 45.0
        phi = np.radians(lat)
        square = _make_field(lambda p, lam: p ** 2 + 0.0 * lam, lat, lon)
        cube = _make_field(lambda p, lam: p ** 3 + 0.0 * lam, lat, lon)

        slope = spherical.d_dphi(square, "one-sided")
        curve = spherical.d2_dphi2(square, "one-sided")
        edges = spherical.d2_dphi2(cube, "one-sided")

        np.testing.assert_allclose(slope.values[0, :, 0], 2.0 * phi,
                                   rtol=1.0e-10, atol=1.0e-12)
        np.testing.assert_allclose(curve.values[0, :, 0], 2.0, rtol=1.0e-9)
        np.testing.assert_allclose(edges.values[0, [0, -1], 0],
                                   6.0 * phi[[0, -1]], rtol=1.0e-9)
        regular = ((phi[2:] ** 2 - phi[:-2] ** 2)
                   / (2.0 * np.mean(np.diff(phi))))
        assert not np.allclose(regular, 2.0 * phi[1:-1], rtol=1.0e-2)

    def test_latitude_boundary_choice_is_applied_and_recorded(self) -> None:
        r'''"nan" leaves the edges invalid, "one-sided" fills them.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: np.sin(phi) + 0.0 * lam,
                            lat, lon)

        invalid = spherical.d_dphi(field)
        filled = spherical.d_dphi(field, "one-sided")

        assert invalid.attrs["latitude_boundary"] == "nan"
        assert np.isnan(invalid.values[:, [0, -1]]).all()
        assert filled.attrs["latitude_boundary"] == "one-sided"
        assert np.isfinite(filled.values).all()
        np.testing.assert_allclose(filled.values[0, :, 0],
                                   np.cos(np.radians(lat)), atol=6.0e-3)

    def test_gradients_scale_by_radius_and_cosine(self) -> None:
        r'''grad_x divides by a cos(phi), grad_y by a; units per metre.'''
        lat, lon = _make_grid(18, 36)
        step = math.radians(10.0)
        wave = _make_field(lambda phi, lam: np.sin(lam) + 0.0 * phi,
                           lat, lon, "m")
        ramp = _make_field(lambda phi, lam: A * phi + 0.0 * lam, lat, lon,
                           "m")

        east = spherical.grad_x(wave)
        north = spherical.grad_y(ramp, "one-sided")

        expected = (np.cos(np.radians(lon))[None, :] * math.sin(step) / step
                    / (A * np.cos(np.radians(lat))[:, None]))
        np.testing.assert_allclose(east.values[0], expected, rtol=1.0e-9,
                                   atol=1.0e-20)
        np.testing.assert_allclose(north.values, 1.0, rtol=1.0e-9)
        assert east.attrs["units"] == "1"
        wave.attrs["units"] = "K"
        assert spherical.grad_x(wave).attrs["units"] == "K m-1"

    def test_coriolis_and_absolute_vorticity(self) -> None:
        r'''f = 2 Omega sin(phi) and eta = zeta + f.'''
        u, v = _make_wind(36, 72)
        lat = u["latitude"].values

        f = spherical.coriolis(np.array([-30.0, 30.0, 90.0]))
        eta = spherical.absolute_vorticity(u, v)

        omega = spherical.OMEGA
        np.testing.assert_allclose(f.values, [-omega, omega, 2.0 * omega])
        expected = (spherical.zeta(u, v)
                    + spherical.coriolis(lat)).transpose(*u.dims)
        np.testing.assert_allclose(eta.values, expected.values,
                                   equal_nan=True)
        assert eta.dims == u.dims
        assert eta.attrs["units"] == "s-1"

    def test_flux_divergence_of_meridional_flux_matches_analytic(
            self,
    ) -> None:
        r'''div of (0, cos(phi)) is -2 sin(phi) / a; zonal flux gives 0.'''
        lat, lon = _make_grid(90, 180)
        zonal = _make_field(lambda phi, lam: np.cos(phi) ** 2 + 0.0 * lam,
                            lat, lon, "m2 s-2")
        meridional = _make_field(lambda phi, lam: np.cos(phi) + 0.0 * lam,
                                 lat, lon, "m2 s-2")

        none = spherical.div_flux(zonal, xr.zeros_like(zonal))
        some = spherical.div_flux(xr.zeros_like(meridional), meridional)

        assert np.nanmax(np.abs(none.values)) == 0.0
        exact = -2.0 * np.sin(np.radians(lat)) / A
        np.testing.assert_allclose(some.values[0, 1:-1, 0], exact[1:-1],
                                   rtol=1.0e-3, atol=1.0e-15)
        assert some.attrs["units"] == "m s-2"

    def test_area_weights_sum_to_two_on_global_grids(self) -> None:
        r'''Cell-centre and pole-to-pole grids both cover the sphere.'''
        for poles in (False, True):
            lat, _ = _make_grid(37, 4, poles=poles)

            weights = spherical.cell_area_weights(lat)

            assert float(weights.sum()) == pytest.approx(2.0, rel=1e-12)
            assert (weights.values > 0.0).all()

    def test_area_mean_skips_nan_and_reports_valid_shares(self) -> None:
        r'''A missing row leaves the mean, lowers both valid shares.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: 4.0 + 0.0 * phi * lam,
                            lat, lon)
        field.values[0, 3, :] = np.nan
        weights = spherical.cell_area_weights(lat).values

        stats = spherical.area_mean(field)

        np.testing.assert_allclose(stats["mean"].values, [4.0, 4.0])
        np.testing.assert_allclose(stats["valid_point_fraction"].values,
                                   [17.0 / 18.0, 1.0])
        np.testing.assert_allclose(stats["valid_area_fraction"].values,
                                   [1.0 - weights[3] / weights.sum(), 1.0])

    def test_area_rms_of_alternating_values(self) -> None:
        r'''The RMS of +2 and -2 is 2, with or without missing points.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(
            lambda phi, lam: 2.0 * np.where(np.sin(4.0 * lam) > 0, 1, -1)
            + 0.0 * phi, lat, lon,
        )
        field.values[1, 5, 7] = np.nan

        stats = spherical.area_rms(field)

        np.testing.assert_allclose(stats["rms"].values, [2.0, 2.0])
        assert float(stats["valid_point_fraction"][1]) < 1.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSphericalDiagnosticsErrors:
    r'''Grids, options and inputs the module refuses.'''

    def test_unknown_boundary_is_refused(self) -> None:
        r'''A latitude boundary other than nan or one-sided is refused.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: phi + lam, lat, lon)

        with pytest.raises(ValueError, match="boundary"):
            spherical.d_dphi(field, "periodic")

    def test_components_on_other_grids_or_units_are_refused(self) -> None:
        r'''Winds on different grids or in different units are refused.'''
        u, v = _make_wind(18, 36)
        lat, lon = _make_grid(20, 36)
        other = _make_field(lambda phi, lam: phi + lam, lat, lon, "m s-1")
        slow = v.copy()
        slow.attrs["units"] = "km h-1"

        with pytest.raises(spherical.GridError, match="differ"):
            spherical.zeta(u, other)
        with pytest.raises(spherical.GridError, match="are in"):
            spherical.div_h(u, slow)

    def test_regional_longitude_is_refused(self) -> None:
        r'''A longitude axis that is not global and regular is refused.'''
        lat = np.array([-10.0, 0.0, 10.0])
        lon = np.arange(19) * 10.0
        field = _make_field(lambda phi, lam: phi + lam, lat, lon)

        with pytest.raises(spherical.GridError, match="global"):
            spherical.d_dlambda(field)

    def test_dims_must_end_with_latitude_longitude(self) -> None:
        r'''Fields whose last dims are not (latitude, longitude) fail.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: phi + lam, lat, lon)

        with pytest.raises(spherical.GridError, match="last dims"):
            spherical.grad_x(field.transpose("latitude", "longitude",
                                             "time"))

    def test_non_dataarray_input_is_refused(self) -> None:
        r'''A bare numpy array is refused.'''
        with pytest.raises(TypeError, match="DataArray"):
            spherical.d_dlambda(np.zeros((3, 4)))

    def test_mixed_derivative_order_dependence_raises(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Orders that disagree stop the mixed derivative.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: np.sin(phi) * np.sin(lam),
                            lat, lon)
        monkeypatch.setattr(spherical, "_lon_derivative",
                            lambda values, step, order: values ** 2)

        with pytest.raises(ArithmeticError, match="order"):
            spherical.d2_dlambda_dphi(field)

    def test_weights_on_other_latitudes_are_refused(self) -> None:
        r'''Area weights of another latitude axis are refused.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: phi + lam, lat, lon)
        weights = spherical.cell_area_weights(_make_grid(20, 4)[0])

        with pytest.raises(spherical.GridError, match="other latitudes"):
            spherical.area_mean(field, weights)

    def test_too_few_latitudes_for_one_sided_second_derivative(
            self,
    ) -> None:
        r'''Three latitudes cannot hold the four-point boundary stencil.'''
        lat = np.array([-10.0, 0.0, 10.0])
        lon = np.arange(36) * 10.0
        field = _make_field(lambda phi, lam: phi + lam, lat, lon)

        with pytest.raises(spherical.GridError, match="too few"):
            spherical.d2_dphi2(field, "one-sided")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSphericalDiagnosticsEdgeCases:
    r'''Grid standardization and empty statistics.'''

    def test_standardize_grid_renames_and_moves_axes_last(self) -> None:
        r'''lat and lon become latitude and longitude, placed last.'''
        field = xr.DataArray(
            np.zeros((3, 2, 4)), dims=("lat", "time", "lon"),
            coords={"lat": [40.0, 0.0, -40.0], "time": [0, 1],
                    "lon": [-90.0, 0.0, 90.0, 180.0]},
        )

        result = spherical.standardize_grid(field)

        assert result.dims == ("time", "latitude", "longitude")
        assert result["latitude"].values.tolist() == [-40.0, 0.0, 40.0]
        assert result["longitude"].values.tolist() == [0.0, 90.0, 180.0,
                                                       270.0]

    def test_standardize_grid_refuses_coinciding_longitudes(self) -> None:
        r'''0 and 360 degrees wrap onto the same longitude.'''
        field = xr.DataArray(np.zeros((2, 2)), dims=("lat", "lon"),
                             coords={"lat": [0.0, 10.0],
                                     "lon": [0.0, 360.0]})

        with pytest.raises(spherical.GridError, match="coincide"):
            spherical.standardize_grid(field)

    def test_area_mean_of_missing_field_is_nan(self) -> None:
        r'''A field without valid point has a NaN mean and no share.'''
        lat, lon = _make_grid(18, 36)
        field = _make_field(lambda phi, lam: np.nan + phi + lam, lat, lon)

        stats = spherical.area_mean(field)

        assert np.isnan(stats["mean"].values).all()
        np.testing.assert_allclose(stats["valid_area_fraction"].values, 0.0)
