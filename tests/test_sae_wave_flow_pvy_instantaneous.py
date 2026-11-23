# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/plot_pvy_instantaneous_maps.py.

The grid-point PVy = beta - d2U/dy2 + U / R_d^2 and its terms, the
steered-minus-original response, the lead-0 check, the daily means (the
export, then jet_fields.nc beyond it), the gamma drawn, the colour
scales and the maps.
'''

# System modules
import argparse
from pathlib import Path

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae.wave_flow import analyze_background_pvy_persistence as bg
from evaluation.sae.wave_flow import analyze_pvy_persistence as pvy
from evaluation.sae.wave_flow import common
from evaluation.sae.wave_flow import plot_pvy_instantaneous_maps as maps


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
INIT = pd.Timestamp("2021-03-17")
N_STATES = 29
STEERED = ["swap,gamma=0.01", "swap,gamma=0.1"]
GAMMAS = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}
SOURCES = [maps.ANALYSIS, maps.ORIGINAL, *STEERED]
REGION = (-80.0, 120.0, 20.0, 80.0)
EXPORT_DAYS = [1, 3, 5, 6]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_u500(uniform: bool = False) -> xr.DataArray:
    r'''U500 of ERA5, the original and two steered forecasts.

    A jet at 45 N with a zonal wave 1; the steered forecasts add 3 and
    6 m/s growing from 0 at lead 0, as a bump at 60 N or uniformly.
    '''
    leads = np.arange(N_STATES) * 6
    lat = LATITUDE[:, None]
    lon = np.deg2rad(LONGITUDE)[None, :]
    jet = 30.0 * np.exp(-((lat - 45.0) / 10.0) ** 2) + 5.0 * np.cos(lon)
    shape = (np.ones_like(lat) if uniform
             else np.exp(-((lat - 60.0) / 8.0) ** 2)) * np.ones_like(lon)
    ramp = (leads / leads[-1])[:, None, None]
    original = np.broadcast_to(jet, (N_STATES, *jet.shape))
    forecasts = [original + 1.0, original]
    forecasts += [original + 3.0 * factor * ramp * shape
                  for factor in (1.0, 2.0)]
    return xr.DataArray(
        np.stack(forecasts)[None],
        dims=("init", "source", "time", "latitude", "longitude"),
        coords={"init": [INIT], "source": SOURCES,
                "time": pd.to_timedelta(leads, unit="h"),
                "latitude": LATITUDE, "longitude": LONGITUDE,
                "lead_hours": ("time", leads)},
        name="u500", attrs={"units": "m s-1"},
    )


def _make_args(**overrides: object) -> argparse.Namespace:
    r'''Map options of ``plot_maps``.'''
    values = {"init_group": "blocking", "map_days": list(EXPORT_DAYS),
              "map_region": list(REGION), "box": [0.0, 60.0, 50.0, 75.0],
              "deformation_radius_km": 1000.0, "daily_tolerance": 0.1,
              "dpi": 20}
    values.update(overrides)
    return argparse.Namespace(**values)


def _create_jet_fields(
        u500: xr.DataArray,
        path: Path,
        offset: float = 0.0,
) -> Path:
    r'''A jet_fields.nc with daily U500 of lead days 0-7.

    Lead days 0-6 are the daily means of the export plus ``offset``;
    lead day 7 repeats lead day 6 plus 1 m/s.
    '''
    daily = pvy.daily_sample(u500, "daily-mean") + offset
    last = daily.sel(lead_day=6).expand_dims(lead_day=[7]) + 1.0
    series = xr.concat([daily, last], dim="lead_day").rename(
        lead_day="lead").transpose("init", "source", "lead", "latitude",
                                   "longitude")
    series = series.reset_coords(drop=True)
    data = xr.Dataset({"u_series": series, "v_series": 0.0 * series},
                      attrs={"series_level_requested": 500.0,
                             "level_hpa": 250.0})
    bg._write_netcdf(data, path, dict(data.attrs))
    return path


def _make_daily(
        u500: xr.DataArray,
        days: list[int] = EXPORT_DAYS,
) -> tuple[xr.Dataset, xr.Dataset]:
    r'''Daily PVy and its response from the export's daily means.'''
    u_daily, _ = maps.daily_u500(u500, "daily-mean", days,
                                 Path("absent_jet_fields.nc"), GAMMAS)
    daily = maps.instantaneous_pvy(u_daily, 1000.0)
    return daily, maps.pvy_response(daily, STEERED)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPvyMapsFunctional:
    r'''End-to-end behaviour of the grid-point PVy and its maps.'''

    def test_pvy_is_beta_plus_curvature_plus_stretching(self) -> None:
        r'''PVy = beta - d2U/dy2 + U / R_d^2 at every point and state.'''
        data = maps.instantaneous_pvy(_make_u500(), 1000.0)

        total = (data["beta"] + data["curvature"]
                 + data["stretching"]).transpose(*data["pvy"].dims)

        np.testing.assert_allclose(data["pvy"].values, total.values,
                                   rtol=1e-12, atol=1e-12)
        assert data["pvy"].dims == ("init", "source", "time", "latitude",
                                    "longitude")
        assert data["beta"].dims == ("latitude",)

    def test_terms_follow_the_formula(self) -> None:
        r'''beta = 2 Omega cos(phi) / a and stretching = U / R_d^2.'''
        u500 = _make_u500()

        data = maps.instantaneous_pvy(u500, 1000.0)

        inner = slice(1, -1)
        phi = np.deg2rad(LATITUDE[inner])
        beta = 2.0 * common.OMEGA * np.cos(phi) / common.EARTH_RADIUS
        np.testing.assert_allclose(data["beta"].values[inner],
                                   beta / maps.PVY_SCALE, rtol=1e-12)
        stretching = u500.isel(latitude=inner).values / 1.0e12
        np.testing.assert_allclose(
            data["stretching"].isel(latitude=inner).values,
            stretching / maps.PVY_SCALE, rtol=1e-12)

    def test_curvature_is_minus_the_second_derivative_in_y(self) -> None:
        r'''-d2U/dy2 of U0 sin(2 phi) is 4 U0 sin(2 phi) / a^2.'''
        phi = np.deg2rad(LATITUDE)
        u = xr.DataArray(20.0 * np.sin(2.0 * phi)[:, None]
                         * np.ones(LONGITUDE.size),
                         dims=("latitude", "longitude"),
                         coords={"latitude": LATITUDE,
                                 "longitude": LONGITUDE})

        data = maps.instantaneous_pvy(u, 1000.0)

        exact = (80.0 * np.sin(2.0 * phi) / common.EARTH_RADIUS ** 2
                 / maps.PVY_SCALE)
        inside = (LATITUDE > 20.0) & (LATITUDE < 80.0)
        np.testing.assert_allclose(
            data["curvature"].values[inside, 0], exact[inside],
            rtol=1e-2, atol=1e-2 * np.abs(exact).max())

    def test_uniform_shift_changes_stretching_only(self) -> None:
        r'''A uniform delta U of 3 m/s gives delta PVy = 3 / R_d^2.'''
        data = maps.instantaneous_pvy(_make_u500(uniform=True), 1000.0)
        delta = maps.pvy_response(data, STEERED)

        last = delta.sel(steered=STEERED[0]).isel(
            time=-1, latitude=slice(1, -1))

        np.testing.assert_allclose(last["delta_curvature"].values, 0.0,
                                   atol=1e-9)
        np.testing.assert_allclose(last["delta_stretching"].values, 0.3,
                                   rtol=1e-9)
        np.testing.assert_allclose(last["delta_pvy"].values, 0.3,
                                   rtol=1e-9)

    def test_check_initial_passes_on_a_common_start(self) -> None:
        r'''The 6-hourly response vanishes at lead 0.'''
        data = maps.instantaneous_pvy(_make_u500(), 1000.0)

        report = maps.check_initial(maps.pvy_response(data, STEERED))

        assert report["max_abs_delta_pvy"] == 0.0

    def test_daily_mean_of_pvy_is_pvy_of_daily_u(self) -> None:
        r'''Daily mean of PVy equals the PVy of the daily-mean U.'''
        u500 = _make_u500()
        six = maps.instantaneous_pvy(u500, 1000.0)
        daily, _ = _make_daily(u500)

        report = maps._check_linearity(six, daily, "daily-mean")

        assert report["relative_difference"] <= 1e-10
        assert report["lead_days"] == list(range(7))

    def test_daily_u500_takes_day_7_from_jet_fields(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Lead day 7 comes from jet_fields.nc after the check.'''
        u500 = _make_u500()
        path = _create_jet_fields(u500, tmp_path / "jet_fields.nc")

        daily, report = maps.daily_u500(u500, "daily-mean", [1, 3, 5, 7],
                                        path, GAMMAS)

        assert daily["lead_day"].values.tolist() == list(range(8))
        assert report["lead_days_from_daily_input"] == [7]
        assert report["max_abs_u_difference_m_s-1"] < 1e-5
        np.testing.assert_allclose(
            daily.sel(lead_day=7).values,
            daily.sel(lead_day=6).values + 1.0, rtol=1e-5)

    def test_plot_maps_writes_png_and_pdf(self, tmp_path: Path) -> None:
        r'''Three rows of four maps and two colour bars are written.'''
        daily, delta = _make_daily(_make_u500())
        limits = maps.map_limits(daily, delta, STEERED[1], EXPORT_DAYS,
                                 REGION)
        path = tmp_path / "maps_gamma0.1"

        figure = maps.plot_maps(daily.sel(init=INIT), delta.sel(init=INIT),
                                STEERED[1], 0.1, limits, INIT,
                                "daily-mean", _make_args(), path)

        assert (tmp_path / "maps_gamma0.1.png").is_file()
        assert (tmp_path / "maps_gamma0.1.pdf").is_file()
        assert len(figure.axes) == 3 * 4 + 2
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPvyMapsUnittest:
    r'''Isolated logic of the helpers.'''

    def test_daily_u500_within_the_export_needs_no_file(self) -> None:
        r'''Lead days 0-6 come from the export alone.'''
        daily, report = maps.daily_u500(_make_u500(), "daily-mean",
                                        EXPORT_DAYS,
                                        Path("absent_jet_fields.nc"),
                                        GAMMAS)

        assert daily.dims == maps.DAILY_DIMS
        assert report["lead_days_from_daily_input"] == []
        assert report["lead_days_from_export"] == list(range(7))

    def test_choose_source_takes_the_largest_gamma(self) -> None:
        r'''Without --gamma the largest gamma is drawn.'''
        assert maps.choose_source(GAMMAS) == ("swap,gamma=0.1", 0.1)

    def test_choose_source_takes_the_gamma_asked(self) -> None:
        r'''--gamma picks that steered forecast.'''
        assert maps.choose_source(GAMMAS, 0.01) == ("swap,gamma=0.01", 0.01)

    def test_map_limits_are_positive(self) -> None:
        r'''Both colour scales are positive numbers.'''
        daily, delta = _make_daily(_make_u500())

        limits = maps.map_limits(daily, delta, STEERED[1], EXPORT_DAYS,
                                 REGION)

        assert limits["pvy"] > 0.0 and limits["delta_pvy"] > 0.0

    def test_map_grid_bars_are_equally_wide(self) -> None:
        r'''The colour bars of rows 1-2 and of row 3 share their width.'''
        figure, axes, bars = maps._map_grid(3, 4, REGION)

        tall = bars["pvy"].get_position()
        short = bars["delta_pvy"].get_position()
        assert tall.width == pytest.approx(short.width)
        assert tall.x0 == pytest.approx(short.x0)
        assert axes.shape == (3, 4)
        plt.close(figure)

    def test_parser_defaults(self) -> None:
        r'''Lead days 1, 3, 5, 7, R_d 1000 km, largest gamma, 300 dpi.'''
        args = maps.build_parser().parse_args([])

        assert args.map_days == [1, 3, 5, 7]
        assert args.deformation_radius_km == 1000.0
        assert args.gamma is None and args.dpi == 300
        assert args.daily_tolerance == 0.1


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPvyMapsErrors:
    r'''Error conditions of the checks, inputs and options.'''

    def test_check_initial_raises_on_a_lead0_response(self) -> None:
        r'''A response at lead 0 raises ValueError.'''
        data = maps.instantaneous_pvy(_make_u500(), 1000.0)
        delta = maps.pvy_response(data, STEERED)
        delta["delta_pvy"] = delta["delta_pvy"] + 1.0

        with pytest.raises(ValueError, match="lead 0"):
            maps.check_initial(delta)

    def test_daily_u500_raises_without_jet_fields_for_day_7(self) -> None:
        r'''Lead day 7 without jet_fields.nc raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="beyond"):
            maps.daily_u500(_make_u500(), "daily-mean", [1, 7],
                            Path("absent_jet_fields.nc"), GAMMAS)

    def test_daily_u500_raises_on_a_different_rollout(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A jet_fields.nc 1 m/s off the export raises ValueError.'''
        u500 = _make_u500()
        path = _create_jet_fields(u500, tmp_path / "jet_fields.nc",
                                  offset=1.0)

        with pytest.raises(ValueError, match="daily-tolerance"):
            maps.daily_u500(u500, "daily-mean", [7], path, GAMMAS)

    def test_choose_source_raises_on_an_unknown_gamma(self) -> None:
        r'''A gamma not in the run raises ValueError.'''
        with pytest.raises(ValueError, match="not in the run"):
            maps.choose_source(GAMMAS, 0.5)

    def test_validate_args_rejects_a_reversed_region(self) -> None:
        r'''LON_MIN > LON_MAX raises ValueError.'''
        args = _make_args(map_region=[120.0, -80.0, 20.0, 80.0])

        with pytest.raises(ValueError, match="map-region"):
            maps._validate_args(args)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestPvyMapsEdgeCases:
    r'''Boundary values.'''

    def test_infinite_radius_drops_the_stretching_term(self) -> None:
        r'''R_d = inf gives PVy = beta - d2U/dy2.'''
        data = maps.instantaneous_pvy(_make_u500(), np.inf)

        inner = data.isel(latitude=slice(1, -1))
        np.testing.assert_allclose(inner["stretching"].values, 0.0)

    def test_first_and_last_latitude_are_missing(self) -> None:
        r'''The three-point derivative leaves the grid ends NaN.'''
        data = maps.instantaneous_pvy(_make_u500(), 1000.0)

        assert np.isnan(data["pvy"].isel(latitude=0).values).all()
        assert np.isnan(data["pvy"].isel(latitude=-1).values).all()
