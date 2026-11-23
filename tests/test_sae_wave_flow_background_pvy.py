# -*- coding: utf-8 -*-
r'''Tests for the background-flow PVy analysis and figures.

evaluation/sae/wave_flow/analyze_background_pvy_persistence.py and
evaluation/sae/wave_flow/plot_background_pvy_persistence.py: the sector
mean, latitude smoothing, background PVy and G_sph, the responses, band
and daily series, the checks, the tables and the figures.
'''

# System modules
from pathlib import Path

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae.wave_flow import analyze_background_pvy_persistence as bg
from evaluation.sae.wave_flow import common
from evaluation.sae.wave_flow import plot_background_pvy_persistence as pl


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
INIT = pd.Timestamp("2021-03-17")
N_STATES = 29
STEERED = ["swap,gamma=0.01", "swap,gamma=0.1"]
GAMMAS = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}
SOURCES = [bg.ANALYSIS, bg.ORIGINAL, *STEERED]
MAIN = {"sector": "euro_atlantic", "time_filter": "none",
        "sigma_lat": 1.0, "deformation_radius_km": 1000.0}
BOX = (0.0, 60.0, 50.0, 75.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_u500(response: float = 3.0, uniform: bool = False) -> xr.DataArray:
    r'''U500 of ERA5, the original and two steered forecasts.

    A westerly jet at 45 N with a zonal wave 1; the steered forecasts
    add ``response`` (times 1 and 2) growing from 0 at lead 0, as a
    bump at 60 N or uniform in latitude.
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
    forecasts += [original + response * factor * ramp * shape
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


def _make_diagnostics() -> pd.DataFrame:
    r'''TM rows: gamma 0.1 loses blocking from lead day 3.'''
    flags = {bg.ANALYSIS: [0, 1, 1, 1, 1, 1, 0, 0],
             bg.ORIGINAL: [0, 1, 1, 1, 1, 1, 0, 0],
             STEERED[0]: [0, 1, 1, 1, 1, 1, 0, 0],
             STEERED[1]: [0, 1, 1, 0, 0, 0, 0, 0]}
    rows = []
    for source, days in flags.items():
        for lead, flag in enumerate(days):
            rows.append({
                "init_date": INIT, "source": source, "lead_days": lead,
                "valid_date": INIT + pd.Timedelta(days=lead),
                "finite": True, "european_blocking_day": bool(flag),
                "max_contiguous_blocked_cells": 3 * flag,
                "blocking_intensity_gpm": 100.0 + 40.0 * flag,
            })
    return pd.DataFrame(rows)


def _make_config() -> dict:
    r'''The default configuration of the analysis.'''
    return bg.configuration(bg.build_parser().parse_args([]))


def _make_fields(u500: xr.DataArray) -> tuple[xr.Dataset, xr.Dataset]:
    r'''Background fields and responses of every configuration.'''
    config = _make_config()
    fields = bg.background_fields(u500, bg.SECTORS, config["sigmas"],
                                  config["radii_km"], [40.0, 75.0])
    return fields, bg.background_response(fields, STEERED)


def _build_results() -> dict:
    r'''Every product of the analysis on the synthetic run.'''
    u500 = _make_u500()
    config = _make_config()
    fields, delta = _make_fields(u500)
    bands_6h = bg.band_series(xr.merge([fields, delta]), config["bands"])
    bands_daily = bg.daily_series(bands_6h, "daily-mean")
    local, origin = bg.load_local_pvy(Path("absent_local_pvy.nc"), u500,
                                      "daily-mean", 1000.0, BOX, STEERED)
    diagnostics = _make_diagnostics()
    first = bg.first_change_days(diagnostics, [INIT], STEERED)
    table = bg.sensitivity_table(bands_6h, bands_daily, first, GAMMAS)
    summary = bg.paired_summary(table, bands_daily, local, diagnostics,
                                GAMMAS, "blocking", config)
    renamed = bands_daily.rename({name: f"{name}_daily"
                                  for name in bands_daily.data_vars})
    return {
        "u500": u500, "config": config, "fields": fields, "delta": delta,
        "bands_6h": bands_6h, "bands_daily": bands_daily, "local": local,
        "origin": origin, "diagnostics": diagnostics, "first": first,
        "table": table, "summary": summary,
        "bands": xr.merge([bands_6h, renamed, local]),
    }


@pytest.fixture(scope="module")
def results() -> dict:
    r'''Products of the analysis, computed once for the module.'''
    return _build_results()


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBackgroundPvyFunctional:
    r'''End-to-end behaviour of the background PVy analysis.'''

    def test_background_fields_keep_configurations_and_latitudes(
            self,
            results: dict,
    ) -> None:
        r'''Fields hold every configuration and only 40-75 N.'''
        fields = results["fields"]

        assert set(fields["background_pvy"].dims) == {
            "sector", "time_filter", "sigma_lat", "deformation_radius_km",
            "init", "source", "time", "latitude"}
        assert "deformation_radius_km" not in fields[
            "background_curvature"].dims
        assert fields["beta"].dims == ("latitude",)
        lat = fields["latitude"].values
        assert lat.min() >= 40.0 and lat.max() <= 75.0 and lat.size == 6

    def test_checks_pass_on_consistent_fields(self, results: dict) -> None:
        r'''Sums, lead 0, derivatives and daily means all pass.'''
        decomposition = bg.decomposition_checks(results["fields"],
                                                results["delta"])
        initial = bg.initial_state_check(results["delta"])
        derivatives = bg.derivative_checks(LATITUDE)
        linearity = bg.daily_linearity_check(results["u500"],
                                             (-60.0, 60.0), 1.0, 1000.0,
                                             "daily-mean")

        assert decomposition["pvy_minus_terms_relative"] <= 1e-10
        assert initial["max_abs_response"]["delta_background_pvy"] == 0.0
        assert derivatives["curvature_relative_error"] < 1e-2
        assert derivatives["G_sph_relative_error"] < 1e-2
        assert linearity["relative_difference"] <= 1e-10

    def test_uniform_shift_changes_stretching_and_g_sph_only(self) -> None:
        r'''A uniform delta U changes U/R_d^2, not the curvature.'''
        fields, delta = _make_fields(_make_u500(uniform=True))

        part = delta.sel(sector="euro_atlantic", time_filter="none",
                         sigma_lat=1.0, steered=STEERED[0]).isel(time=-1)
        np.testing.assert_allclose(
            part["delta_background_curvature"].values, 0.0, atol=1e-9)
        np.testing.assert_allclose(
            part["delta_background_stretching"].sel(
                deformation_radius_km=1000.0).values, 0.3, rtol=1e-9)
        np.testing.assert_allclose(
            part["delta_background_pvy"].sel(
                deformation_radius_km=np.inf).values, 0.0, atol=1e-9)
        # G_sph of a constant: 3 sec^2(phi) / a^2.  Two centred first
        # differences of tan(phi) err by (h^2/3)(3 tan^2 + 1): compare
        # south of 55 N, where that is below 2 %.
        lat = part["latitude"].values
        low = lat < 55.0
        sec2 = 1.0 / np.cos(np.deg2rad(lat[low])) ** 2
        exact = 3.0 * sec2 / common.EARTH_RADIUS ** 2 / bg.PVY_SCALE
        np.testing.assert_allclose(part["delta_G_sph"].values[..., low],
                                   np.broadcast_to(exact, part[
                                       "delta_G_sph"].values[..., low].shape),
                                   rtol=3e-2)

    def test_sensitivity_table_has_every_configuration(
            self,
            results: dict,
    ) -> None:
        r'''One row per band, configuration and gamma.'''
        table = results["table"]

        assert len(table) == 3 * 3 * 2 * 3 * 2 * 2
        assert list(table.columns[:8]) == list(bg.CONFIG_COLUMNS)

    def test_value_before_change_is_the_previous_lead_day(
            self,
            results: dict,
    ) -> None:
        r'''Delta PVy_bg before the TM change is that of lead day 2.'''
        table = results["table"]
        chosen = table[bg._at_config(table, MAIN)
                       & (table["band"] == "50-75N").to_numpy()
                       & (table["source"] == STEERED[1]).to_numpy()]

        expected = results["bands_daily"]["delta_background_pvy"].sel(
            **MAIN, band="50-75N", init=INIT, steered=STEERED[1],
            lead_day=2)
        np.testing.assert_allclose(
            chosen["delta_background_pvy_before_change"].to_numpy(float),
            float(expected))
        unchanged = table[(table["source"] == STEERED[0]).to_numpy()]
        assert unchanged["delta_background_pvy_before_change"].isna().all()

    def test_paired_summary_compares_local_on_the_main_band(
            self,
            results: dict,
    ) -> None:
        r'''Local PVy is compared on the main band only.'''
        summary = results["summary"]

        assert len(summary) == 3 * len(STEERED)
        assert list(summary.columns) == list(bg.SUMMARY_COLUMNS)
        main = summary[summary["main_band"]]
        assert np.isfinite(main["delta_local_pvy_mean"]).all()
        other = summary[~summary["main_band"]]
        assert other["delta_local_pvy_mean"].isna().all()
        unchanged = summary[summary["source"] == STEERED[0]]
        assert set(unchanged["background_timing"]) == {"no TM change"}
        assert set(unchanged["luo_consistency"]) == {"no TM change"}

    def test_reported_checks_count_the_main_band(self,
                                                 results: dict) -> None:
        r'''Reported checks count the rows of the main band.'''
        report = bg.reported_checks(results["summary"])

        assert report["smoothing_stability"]["rows"] == len(STEERED)
        assert sum(report["timing_main_band"].values()) == len(STEERED)

    def test_load_local_pvy_reads_a_matching_file(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''A pvy_paired_daily.nc of the same settings is read.'''
        local = results["local"]
        stored = xr.Dataset({"pvy_box": local["local_pvy_box"],
                             "delta_pvy_box": local["delta_local_pvy_box"]},
                            attrs={"deformation_radius_km": 1000.0,
                                   "box": list(BOX),
                                   "lead_sampling": "daily-mean"})
        path = tmp_path / "pvy_paired_daily.nc"
        stored.to_netcdf(path)

        read, origin = bg.load_local_pvy(path, results["u500"],
                                         "daily-mean", 1000.0, BOX, STEERED)

        assert origin.startswith("read from")
        np.testing.assert_allclose(read["delta_local_pvy_box"].values,
                                   local["delta_local_pvy_box"].values)


class TestBackgroundPvyFiguresFunctional:
    r'''Every figure is drawn and written as PNG and PDF.'''

    def test_plot_hovmoller_writes_png_and_pdf(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''The Hovmoller of one gamma is written in both formats.'''
        stored = xr.merge([results["fields"], results["delta"]])
        case = pl._select(stored, MAIN).sel(init=INIT)
        rows = {name: pl._tm_rows(results["diagnostics"], INIT, name)
                for name in SOURCES}
        path = tmp_path / "hov_gamma0.1"

        figure = pl.plot_hovmoller(case, STEERED[1], 0.1,
                                   pl.hovmoller_limits(case, STEERED), INIT,
                                   3.0, rows, common.source_colors(SOURCES),
                                   "text", path, 30)

        assert (tmp_path / "hov_gamma0.1.png").is_file()
        assert (tmp_path / "hov_gamma0.1.pdf").is_file()
        plt.close(figure)

    def test_plot_blocking_evolution_writes_png(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''The PVy and blocking panels are written.'''
        case = pl._select(results["bands"], MAIN).sel(band="50-75N",
                                                      init=INIT)
        rows = {name: pl._tm_rows(results["diagnostics"], INIT, name)
                for name in SOURCES}
        ghgs = xr.DataArray(np.linspace(-5.0, 5.0, 4 * 8).reshape(4, 8),
                            dims=("source", "lead"),
                            coords={"source": SOURCES,
                                    "lead": np.arange(8)})

        figure = pl.plot_blocking_evolution(
            case, rows, ghgs, GAMMAS, INIT, {STEERED[0]: np.nan,
                                             STEERED[1]: 3.0},
            "daily-mean", 120.0, "text", tmp_path / "evolution", 30)

        assert (tmp_path / "evolution.png").is_file()
        assert len(figure.axes) == 6
        plt.close(figure)

    def test_plot_local_background_writes_png(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''Local against background PVy is written, a column per gamma.'''
        case = pl._select(results["bands"], MAIN).sel(band="50-75N",
                                                      init=INIT)

        figure = pl.plot_local_background(
            case, GAMMAS, INIT, {STEERED[0]: np.nan, STEERED[1]: 3.0},
            "text", "box", tmp_path / "local", 30)

        assert (tmp_path / "local.pdf").is_file()
        assert len(figure.axes) == 3 * len(STEERED)
        plt.close(figure)

    def test_plot_summary_and_sensitivity_write_png(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''The run-wide figures are written.'''
        first = pl.plot_summary(results["summary"], GAMMAS, "50-75N",
                                tmp_path / "summary", 30)
        second = pl.plot_sensitivity(bg._dated(results["table"]), GAMMAS,
                                     "50-75N", MAIN,
                                     tmp_path / "sensitivity", 30)

        assert (tmp_path / "summary.png").is_file()
        assert (tmp_path / "sensitivity.png").is_file()
        plt.close(first)
        plt.close(second)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBackgroundPvyUnittest:
    r'''Isolated logic of the helpers.'''

    def test_sector_mean_wraps_the_greenwich_meridian(self) -> None:
        r'''60 W-60 E takes 300 and 350 E with 0 E.'''
        field = xr.DataArray([[1.0, 2.0, 3.0, 4.0]],
                             dims=("latitude", "longitude"),
                             coords={"latitude": [50.0],
                                     "longitude": [0.0, 90.0, 300.0,
                                                   350.0]})

        mean = bg.sector_mean(field, -60.0, 60.0)

        assert float(mean[0]) == pytest.approx(8.0 / 3.0)

    def test_smooth_latitude_zero_sigma_is_a_copy(self) -> None:
        r'''Sigma 0 leaves the field unchanged.'''
        field = xr.DataArray(np.arange(6.0), dims="latitude",
                             coords={"latitude": np.arange(6.0)})

        smoothed = bg.smooth_latitude(field, 0.0)

        np.testing.assert_array_equal(smoothed.values, field.values)

    def test_smooth_latitude_conserves_an_interior_spike(self) -> None:
        r'''An interior spike keeps its sum and spreads out.'''
        values = np.zeros(21)
        values[10] = 1.0
        field = xr.DataArray(values, dims="latitude",
                             coords={"latitude": np.arange(21.0)})

        smoothed = bg.smooth_latitude(field, 1.0).values

        assert smoothed.sum() == pytest.approx(1.0)
        assert smoothed[10] == pytest.approx(1.0 / np.sqrt(2.0 * np.pi),
                                             rel=1e-3)

    def test_spherical_gradient_of_solid_body_rotation(self) -> None:
        r'''G_sph of U0 cos(phi) is (2 Omega + 2 U0 / a) cos(phi) / a.'''
        phi = np.deg2rad(LATITUDE)
        u = xr.DataArray(15.0 * np.cos(phi), dims="latitude",
                         coords={"latitude": LATITUDE})

        values = bg.spherical_vorticity_gradient(u).values

        exact = ((2.0 * common.OMEGA + 30.0 / common.EARTH_RADIUS)
                 * np.cos(phi) / common.EARTH_RADIUS)
        inside = (LATITUDE > 20.0) & (LATITUDE < 80.0)
        np.testing.assert_allclose(values[inside], exact[inside],
                                   rtol=1e-2)

    def test_band_series_keeps_band_edges(self) -> None:
        r'''Band means of a uniform field carry the band edges.'''
        data = xr.Dataset({"x": ("latitude", np.full(4, 2.0))},
                          coords={"latitude": [42.0, 53.0, 64.0, 70.0]})

        bands = bg.band_series(data, {"40-60N": (40.0, 60.0),
                                      "60-75N": (60.0, 75.0)})

        np.testing.assert_allclose(bands["x"].values, [2.0, 2.0])
        assert bands["band_south"].values.tolist() == [40.0, 60.0]

    def test_daily_series_masks_incomplete_days(self) -> None:
        r'''A day with a missing state is NaN.'''
        values = np.arange(9.0)
        values[:2] = np.nan
        data = xr.Dataset({"x": ("time", values)},
                          coords={"lead_hours": ("time",
                                                 np.arange(9) * 6)})

        daily = bg.daily_series(data, "daily-mean")["x"].values

        assert np.isnan(daily[0]) and daily[1] == 5.5

    def test_signal_lead_and_timing_labels(self) -> None:
        r'''Half-peak lead, floor and the timing labels.'''
        hours = np.array([0, 6, 12, 18, 24, 30])
        series = np.array([0.0, 0.1, 0.2, 0.6, 1.0, 0.8])

        lead = bg.signal_lead(series, hours)

        assert lead == 18.0
        assert np.isnan(bg.signal_lead(series * 0.01, hours))
        assert bg._timing_label(lead, 1.0) == "background first"
        assert bg._timing_label(lead, 0.5) == "TM change first or same day"
        assert bg._timing_label(np.nan, 2.0) == "no background signal"

    def test_agreement_and_sign_labels(self) -> None:
        r'''Shares of agreeing signs and the sign labels.'''
        assert bg._agreement(np.array([1.0, -1.0, 2.0, 0.0]),
                             3.0) == pytest.approx(2.0 / 3.0)
        assert bg._sign_label(-1.0, -0.5) == "same"
        assert bg._sign_label(1.0, -0.5) == "opposite"

    def test_configuration_defaults(self) -> None:
        r'''Main band first, R_d and inf, every smoothing.'''
        config = _make_config()

        assert list(config["bands"]) == ["50-75N", "40-60N", "60-75N"]
        assert config["radii_km"] == [1000.0, np.inf]
        assert config["sigmas"] == [0.0, 1.0, 2.0]
        assert config["main"] == MAIN

    def test_choose_config_takes_the_main_one(self, results: dict) -> None:
        r'''Without options the figures draw the main configuration.'''
        parameters = {"configuration": {"main": MAIN,
                                        "main_band": "50-75N"}}

        config, band = pl.choose_config(
            parameters, pl.build_parser().parse_args([]), results["bands"])

        assert config == MAIN and band == "50-75N"


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBackgroundPvyErrors:
    r'''Failing checks and invalid options.'''

    def test_decomposition_check_raises_on_a_wrong_sum(
            self,
            results: dict,
    ) -> None:
        r'''PVy not equal to the sum of its terms raises.'''
        fields = results["fields"].copy()
        fields["background_pvy"] = fields["background_pvy"] + 1.0

        with pytest.raises(bg.BackgroundCheckError, match="sum"):
            bg.decomposition_checks(fields, results["delta"])

    def test_initial_state_check_raises_on_a_lead0_response(
            self,
            results: dict,
    ) -> None:
        r'''A steered background differing at lead 0 raises.'''
        delta = results["delta"].copy(deep=True)
        delta["delta_background_u500"] = delta[
            "delta_background_u500"] + 1.0

        with pytest.raises(bg.BackgroundCheckError, match="lead 0"):
            bg.initial_state_check(delta)

    def test_derivative_check_raises_below_the_truncation_error(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A tolerance below the truncation error raises.'''
        monkeypatch.setattr(bg, "DERIVATIVE_TOLERANCE", 1e-12)

        with pytest.raises(bg.BackgroundCheckError, match="derivative"):
            bg.derivative_checks(LATITUDE)

    def test_validate_args_rejects_a_negative_sigma(self) -> None:
        r'''A negative smoothing raises ValueError.'''
        args = bg.build_parser().parse_args(["--sigma-lats", "-1", "1"])

        with pytest.raises(ValueError, match="sigma"):
            bg._validate_args(args)

    def test_validate_args_rejects_a_band_outside_the_latitudes(
            self,
    ) -> None:
        r'''A band beyond --lat-range raises ValueError.'''
        args = bg.build_parser().parse_args(["--lat-range", "55", "75"])

        with pytest.raises(ValueError, match="outside"):
            bg._validate_args(args)

    def test_choose_config_rejects_an_uncomputed_value(
            self,
            results: dict,
    ) -> None:
        r'''A smoothing that was not computed raises ValueError.'''
        parameters = {"configuration": {"main": MAIN,
                                        "main_band": "50-75N"}}
        args = pl.build_parser().parse_args(["--sigma-lat", "5"])

        with pytest.raises(ValueError, match="not computed"):
            pl.choose_config(parameters, args, results["bands"])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestBackgroundPvyEdgeCases:
    r'''Boundary values of the helpers.'''

    def test_sector_mean_raises_without_longitude(self) -> None:
        r'''A sector between two grid longitudes raises ValueError.'''
        field = xr.DataArray(np.zeros((1, 64)),
                             dims=("latitude", "longitude"),
                             coords={"latitude": [50.0],
                                     "longitude": LONGITUDE})

        with pytest.raises(ValueError, match="No longitude"):
            bg.sector_mean(field, 1.0, 2.0)

    def test_smooth_latitude_wide_kernel_keeps_a_constant(self) -> None:
        r'''A kernel wider than the grid still keeps a constant.'''
        field = xr.DataArray(np.full(6, 4.0), dims="latitude",
                             coords={"latitude": np.arange(6.0)})

        np.testing.assert_allclose(bg.smooth_latitude(field, 10.0).values,
                                   4.0)

    def test_smooth_latitude_rejects_negative_sigma(self) -> None:
        r'''A negative sigma raises ValueError.'''
        field = xr.DataArray(np.zeros(3), dims="latitude",
                             coords={"latitude": np.arange(3.0)})

        with pytest.raises(ValueError, match="sigma"):
            bg.smooth_latitude(field, -1.0)

    def test_write_netcdf_round_trips_text_coordinates(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''Fields with pd.Index text coordinates are written and read.'''
        path = tmp_path / "fields.nc"

        bg._write_netcdf(xr.merge([results["fields"], results["delta"]]),
                         path, {"title": "test"})

        with xr.open_dataset(path, decode_timedelta=True) as stored:
            assert [str(name) for name in stored["sector"].values] == list(
                bg.SECTORS)
            assert "delta_background_pvy" in stored
        assert not (tmp_path / "fields.partial.nc").exists()

    def test_plain_turns_infinities_and_paths_into_text(self) -> None:
        r'''inf becomes "inf" and paths become text for JSON.'''
        assert bg._plain({"r": [1000.0, np.inf], "p": Path("a")}) == {
            "r": [1000.0, "inf"], "p": "a"}

    def test_load_local_pvy_recomputes_for_another_radius(
            self,
            results: dict,
            tmp_path: Path,
    ) -> None:
        r'''A file made with another R_d is not used.'''
        local = results["local"]
        stored = xr.Dataset({"pvy_box": local["local_pvy_box"],
                             "delta_pvy_box": local["delta_local_pvy_box"]},
                            attrs={"deformation_radius_km": 500.0,
                                   "box": list(BOX),
                                   "lead_sampling": "daily-mean"})
        path = tmp_path / "pvy_paired_daily.nc"
        stored.to_netcdf(path)

        _, origin = bg.load_local_pvy(path, results["u500"], "daily-mean",
                                      1000.0, BOX, STEERED)

        assert "R_d 500" in origin and "recomputed" in origin

    def test_radius_and_config_texts(self) -> None:
        r'''R_d inf reads as no R_d; the main configuration in words.'''
        assert pl._radius_text(np.inf) == "no R_d"
        assert pl._config_text(MAIN, "50-75N") == (
            "Euro-Atlantic 60W-60E mean, σ = 1, R_d = 1000 km, 50-75N")
