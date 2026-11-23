# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_era5_lowpass_tn_waf.py.

The zero-phase 8-day low-pass filter and its checks, the joined ERA5
series, the 6-hourly and low-pass TN flux of a case, the regional means
and the comparison with the swap files.
'''

# System modules
import argparse
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_era5_lowpass_tn_waf as lowpass_waf
from evaluation.sae import analyze_sae_tn_waf as waf


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2021-05-29")
SAMPLES_PER_DAY = 4.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_times(start: str, days: int) -> pd.DatetimeIndex:
    r'''6-hourly valid times over ``days`` days.'''
    return pd.date_range(start, periods=int(days * 4), freq="6h")


def _make_z500(
        times: pd.DatetimeIndex,
        amplitude: float = 80.0,
) -> xr.DataArray:
    r'''Flat 5600 gpm plus a steady zonal wavenumber-3 wave.'''
    phi, lam = np.meshgrid(np.radians(LATITUDE), np.radians(LONGITUDE),
                           indexing="ij")
    field = 5600.0 + amplitude * np.cos(3.0 * lam) * np.cos(phi) ** 2
    values = np.broadcast_to(field, (times.size, *field.shape)).copy()
    return xr.DataArray(
        values, dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": LATITUDE,
                "longitude": LONGITUDE},
        name="z500", attrs={"units": "gpm"},
    )


def _make_clim() -> xr.Dataset:
    r'''Calendar-day climatology: flat Z500 and a 15 m/s westerly.'''
    days = np.arange(1, 367)
    dims = ("dayofyear", "latitude", "longitude")
    coords = {"dayofyear": days, "latitude": LATITUDE,
              "longitude": LONGITUDE}
    shape = (days.size, LATITUDE.size, LONGITUDE.size)
    return xr.Dataset({
        name: xr.DataArray(np.full(shape, value), dims=dims, coords=coords)
        for name, value in (("z500_clim", 5600.0), ("u500_clim", 15.0),
                            ("v500_clim", 0.0))
    })


def _make_args() -> argparse.Namespace:
    r'''Window, band and boundary of ``case_fields``.'''
    return argparse.Namespace(window_days=[-10, 15], band_lats=[20.0, 80.0],
                              boundary="nan")


def _make_sos() -> np.ndarray:
    r'''The default 8-day, six-pole filter at 6-hourly steps.'''
    return lowpass_waf.lowpass_sos(8.0, 6, SAMPLES_PER_DAY)


def _make_case() -> tuple[xr.DataArray, xr.Dataset]:
    r'''A 200-day steady series and the fields of the case about INIT.'''
    z500 = _make_z500(_make_times("2021-03-01", 200))
    case = lowpass_waf.case_fields(z500, _make_clim(), INIT, _make_args(),
                                   _make_sos())
    return z500, case


def _make_stored(z500: xr.DataArray) -> xr.Dataset:
    r'''A dynamics_6hourly.nc holding the ERA5 Z500 of Day 0 ... +7.'''
    valid = pd.date_range(INIT, periods=29, freq="6h")
    dims = ("init", "source", "time", "latitude", "longitude")
    return xr.Dataset(
        {"z500": (dims, z500.sel(time=valid).values[None, None])},
        coords={"init": [INIT], "source": [lowpass_waf.ANALYSIS],
                "time": pd.to_timedelta(np.arange(29) * 6, unit="h"),
                "latitude": LATITUDE, "longitude": LONGITUDE,
                "valid_time": (("init", "time"), valid.values[None])},
    )


def _create_tn_file(case: xr.Dataset, path: Path) -> Path:
    r'''A tn_waf_500hpa.nc holding the 6-hourly ERA5 flux of Day 0 ... +7.'''
    part = case[["waf_x", "waf_y"]].isel(lead_hours=slice(40, 69))
    dims = ("init", "source", "time", "latitude", "longitude")
    valid = pd.DatetimeIndex(part["valid_time"].values)
    stored = xr.Dataset(
        {name: (dims, part[name].values[None, None])
         for name in ("waf_x", "waf_y")},
        coords={"init": [INIT], "source": [lowpass_waf.ANALYSIS],
                "time": pd.to_timedelta(np.arange(29) * 6, unit="h"),
                "latitude": LATITUDE, "longitude": LONGITUDE,
                "valid_time": (("init", "time"), valid.values[None])},
        attrs={"stencil": waf.DEFAULT_STENCIL,
               "min_westerly_m_s-1": waf._westerly_text(
                   waf.DEFAULT_MIN_WESTERLY),
               "anomaly_filter": "none"},
    )
    stored.to_netcdf(path)
    return path


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestEra5LowpassTnWafFunctional:
    r'''End-to-end behaviour of the filter and the case fields.'''

    def test_lowpass_keeps_slow_and_removes_fast_cosines(self) -> None:
        r'''A 30-day cosine passes and a 4-day cosine is removed.'''
        days = np.arange(int(400 * SAMPLES_PER_DAY)) / SAMPLES_PER_DAY
        slow = np.cos(2.0 * np.pi * days / 30.0)
        fast = np.cos(2.0 * np.pi * days / 4.0)
        series = xr.DataArray(slow + fast, dims="time")

        filtered = lowpass_waf.lowpass(series, _make_sos()).values

        inner = slice(400, -400)
        np.testing.assert_allclose(filtered[inner], slow[inner], atol=5e-3)

    def test_filter_checks_pass_for_the_default_filter(self) -> None:
        r'''Half power at 8 days, cosine gains and edge reach all pass.'''
        report = lowpass_waf.filter_checks(_make_sos(), 8.0,
                                           SAMPLES_PER_DAY, 30)

        assert report["half_power"]["two_pass_power"] == pytest.approx(
            0.5, abs=1e-6)
        assert set(report["cosine_gains"]) == {"4", "8", "30"}
        assert report["edge"]["leakage"] <= lowpass_waf.EDGE_LEAKAGE

    def test_case_fields_leave_a_steady_anomaly_unchanged(self) -> None:
        r'''A steady anomaly and its flux are the same after the filter.'''
        _, case = _make_case()

        assert case.sizes["lead_hours"] == 101
        assert case["lead_hours"].values[0] == -240
        assert case["lead_hours"].values[-1] == 360
        np.testing.assert_allclose(case["z500_prime_lowpass"].values,
                                   case["z500_prime"].values, atol=1e-6)
        np.testing.assert_allclose(case["waf_x_lowpass"].values,
                                   case["waf_x"].values, rtol=1e-6,
                                   atol=1e-9)

    def test_regional_table_holds_every_region_filter_and_lead(
            self,
    ) -> None:
        r'''One row per region, time filter and lead of the case.'''
        _, case = _make_case()

        table = lowpass_waf.regional_table(case.expand_dims(init=[INIT]))

        assert set(table["region"]) == set(waf.REGIONS)
        assert set(table["time_filter"]) == {"none", "lowpass"}
        assert len(table) == len(waf.REGIONS) * 2 * 101
        raw = table[table["time_filter"] == "none"]
        low = table[table["time_filter"] == "lowpass"]
        np.testing.assert_allclose(low["mean_z500_prime"].to_numpy(),
                                   raw["mean_z500_prime"].to_numpy(),
                                   atol=1e-6)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestEra5LowpassTnWafUnittest:
    r'''Isolated tests of the filter design and the helpers.'''

    def test_design_cutoff_moves_the_period_below_the_cutoff(self) -> None:
        r'''Two passes need a slightly shorter design period than 8 days.'''
        design = lowpass_waf.design_cutoff(8.0, 6, SAMPLES_PER_DAY)

        assert 7.4 < 1.0 / design < 7.5

    def test_two_pass_gain_is_root_half_at_the_cutoff(self) -> None:
        r'''Gain sqrt(1/2) at 8 days, about 1 at 30 days, ~0 at 4 days.'''
        gain = lowpass_waf.two_pass_gain(_make_sos(), [8.0, 30.0, 4.0],
                                         SAMPLES_PER_DAY)

        assert gain[0] == pytest.approx(np.sqrt(0.5), abs=1e-9)
        assert gain[1] > 0.999
        assert gain[2] < 0.01

    def test_load_era5_z500_joins_stores_and_keeps_shared_times_once(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Overlapping stores give one continuous, increasing series.'''
        stores = {"early.zarr": _make_z500(_make_times("2021-01-01", 10)),
                  "late.zarr": _make_z500(_make_times("2021-01-08", 10))}

        def _fake_load(path: Path, variable: str, level: float, units: str,
                       start: pd.Timestamp,
                       end: pd.Timestamp) -> xr.DataArray:
            return stores[Path(path).name].sel(time=slice(start, end))

        monkeypatch.setattr(lowpass_waf.blocking, "load_z500", _fake_load)
        run_args = argparse.Namespace(variable="geopotential", level=500.0,
                                      z500_units="auto")

        joined = lowpass_waf.load_era5_z500(
            [Path("late.zarr"), Path("early.zarr")], run_args,
            pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-31"),
        )

        assert joined.sizes["time"] == 17 * 4
        assert lowpass_waf._step_hours(joined) == 6.0

    def test_margins_count_days_beyond_the_window(self) -> None:
        r'''Days of data before and after the window of a case.'''
        times = _make_times("2021-04-01", 120)

        before, after = lowpass_waf._margins(times.values, INIT, [-10, 15])

        assert before == pytest.approx(48.0)
        assert after == pytest.approx(46.75)

    def test_check_export_matches_the_swap_files(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The store Z500 and the 6-hourly flux equal the swap files.'''
        z500, case = _make_case()
        tn_path = _create_tn_file(case, tmp_path / "tn.nc")

        report = lowpass_waf.check_export(case, z500, _make_stored(z500),
                                          tn_path, INIT)

        assert report["z500_vs_dynamics_6hourly_max_abs_m"] == 0.0
        flux = report["flux_vs_tn_waf_500hpa"]
        assert flux["n_times"] == 29
        assert flux["waf_x_max_relative_difference"] <= 1e-12
        assert flux["waf_y_max_relative_difference"] <= 1e-12

    def test_check_export_notes_absent_files(self, tmp_path: Path) -> None:
        r'''Without the swap files nothing is compared, and it is said.'''
        z500, case = _make_case()

        without_export = lowpass_waf.check_export(case, z500, None,
                                                  tmp_path / "tn.nc", INIT)
        without_flux = lowpass_waf.check_export(
            case, z500, _make_stored(z500), tmp_path / "tn.nc", INIT)

        assert "absent" in without_export["z500_vs_dynamics_6hourly"]
        assert "absent" in without_flux["flux_vs_tn_waf_500hpa"]

    def test_contour_levels_cover_the_magnitudes_without_zero(self) -> None:
        r'''Contours at non-zero multiples of the interval.'''
        levels = lowpass_waf._contour_levels(np.array([-120.0, 30.0]), 50.0)

        assert levels == [-150.0, -100.0, -50.0, 50.0, 100.0, 150.0]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestEra5LowpassTnWafErrors:
    r'''Error conditions of the filter, the series and the options.'''

    def test_design_cutoff_rejects_a_cutoff_above_nyquist(self) -> None:
        r'''A 0.4-day cutoff cannot be resolved by 4 samples a day.'''
        with pytest.raises(ValueError, match="Nyquist"):
            lowpass_waf.design_cutoff(0.4, 6, SAMPLES_PER_DAY)

    def test_step_hours_rejects_a_gap(self) -> None:
        r'''A missing analysis makes the series not continuous.'''
        times = _make_times("2021-01-01", 3).delete(5)
        data = xr.DataArray(np.zeros(times.size), dims="time",
                            coords={"time": times})

        with pytest.raises(ValueError, match="not continuous"):
            lowpass_waf._step_hours(data)

    def test_filter_checks_reject_a_short_edge(self) -> None:
        r'''Two days cannot keep an 8-day filter away from the ends.'''
        with pytest.raises(lowpass_waf.FilterCheckError, match="edge-days"):
            lowpass_waf.filter_checks(_make_sos(), 8.0, SAMPLES_PER_DAY, 2)

    def test_validate_args_rejects_an_edge_beyond_the_pad(self) -> None:
        r'''The edge cannot exceed the days read beyond the window.'''
        args = lowpass_waf.build_parser().parse_args(
            ["--pad-days", "10", "--edge-days", "20"])

        with pytest.raises(ValueError, match="edge-days"):
            lowpass_waf._validate_args(args)

    def test_check_export_rejects_a_different_store(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A store unlike the exported ERA5 Z500 stops the analysis.'''
        z500, case = _make_case()

        with pytest.raises(lowpass_waf.FilterCheckError, match="Z500"):
            lowpass_waf.check_export(case, z500, _make_stored(z500 + 1.0),
                                     tmp_path / "tn.nc", INIT)

    def test_lowpass_rejects_missing_values(self) -> None:
        r'''A NaN would spread through the recursive filter.'''
        series = xr.DataArray(np.r_[np.ones(100), np.nan, np.ones(100)],
                              dims="time")

        with pytest.raises(ValueError, match="finite"):
            lowpass_waf.lowpass(series, _make_sos())

    def test_load_era5_z500_rejects_disagreeing_stores(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Two stores with other values at a shared time are refused.'''
        stores = {"a.zarr": _make_z500(_make_times("2021-01-01", 10)),
                  "b.zarr": _make_z500(_make_times("2021-01-08", 10),
                                       amplitude=90.0)}

        def _fake_load(path: Path, variable: str, level: float, units: str,
                       start: pd.Timestamp,
                       end: pd.Timestamp) -> xr.DataArray:
            return stores[Path(path).name].sel(time=slice(start, end))

        monkeypatch.setattr(lowpass_waf.blocking, "load_z500", _fake_load)
        run_args = argparse.Namespace(variable="geopotential", level=500.0,
                                      z500_units="auto")

        with pytest.raises(ValueError, match="disagree"):
            lowpass_waf.load_era5_z500(
                [Path("a.zarr"), Path("b.zarr")], run_args,
                pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-31"),
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestEra5LowpassTnWafEdgeCases:
    r'''Boundary values of the filter, the labels and the options.'''

    def test_lowpass_keeps_a_constant_series(self) -> None:
        r'''A constant passes the zero-phase filter unchanged.'''
        series = xr.DataArray(np.full(300, 5600.0), dims="time")

        filtered = lowpass_waf.lowpass(series, _make_sos())

        np.testing.assert_allclose(filtered.values, 5600.0, rtol=1e-12)

    def test_day_label_uses_a_true_minus_sign(self) -> None:
        r'''Day 0 has no sign; negative days a true minus.'''
        assert lowpass_waf._day_label(0) == "Day 0"
        assert lowpass_waf._day_label(-2) == "Day −2"
        assert lowpass_waf._day_label(7) == "Day +7"

    def test_margins_are_negative_when_the_window_is_not_covered(
            self,
    ) -> None:
        r'''A series ending inside the window gives a negative margin.'''
        times = _make_times("2021-05-01", 30)

        _, after = lowpass_waf._margins(times.values, INIT, [-10, 15])

        assert after < 0.0

    def test_parser_defaults_follow_the_literature_filter(self) -> None:
        r'''8 days, six poles, a 30-day edge and the store of the run.'''
        args = lowpass_waf.build_parser().parse_args([])

        assert args.cutoff_days == 8.0
        assert args.order == 6
        assert args.map_days == [-2, 0, 1, 3, 5, 7]
        assert args.era5_input is None
        lowpass_waf._validate_args(args)
