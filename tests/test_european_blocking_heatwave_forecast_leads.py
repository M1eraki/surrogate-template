# -*- coding: utf-8 -*-
r'''Tests for plot_european_blocking_heatwave_forecast_leads.py.

Covers coordinate handling, daily means, the Tibaldi-Molteni criterion,
the European sector and event logic, the leap-year-safe climatology, the
15 x 10 deg blocking intensity, the forecast rollout and the lead figure.
'''

# System modules
from types import SimpleNamespace

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import (
    plot_european_blocking_heatwave_forecast_leads as blocking,
)


LAT = -87.1875 + 5.625 * np.arange(32)
LON = 5.625 * np.arange(64)


# -----------------------------------------------------------
# Helpers
# -----------------------------------------------------------

def _field(values: np.ndarray, times: object) -> xr.DataArray:
    r'''DataArray ``(time, latitude, longitude)`` on the native grid.'''
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.DatetimeIndex(times).values,
            "latitude": LAT,
            "longitude": LON,
        },
    )


def _kinked_profile() -> np.ndarray:
    r'''Z500 rising 2 m/deg up to 59.0625 N, then falling 20 m/deg.'''
    kink = LAT[26]
    return np.where(
        LAT <= kink, 5600.0 + 2.0 * (LAT - kink),
        5600.0 - 20.0 * (LAT - kink),
    )


def _args(**overrides: object) -> SimpleNamespace:
    r'''Default command-line settings.'''
    args = blocking.build_parser().parse_args(["--skip-forecast-leads"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class _ForecastStub(torch.nn.Module):
    r'''Adds 1 to the packed state at every step.'''

    state_key = "truth"

    def forward(self, truth: torch.Tensor) -> tuple[torch.Tensor]:
        return (truth + 1.0,)


# -----------------------------------------------------------
# Loading and preparation
# -----------------------------------------------------------

def test_normalize_coordinates_sorts_and_wraps() -> None:
    lon = np.concatenate([LON[32:] - 360.0, LON[:32]])
    values = np.broadcast_to(lon, (1, 32, 64)) + LAT[::-1, None] * 0.0
    data = xr.DataArray(
        values.copy(),
        dims=("time", "lat", "lon"),
        coords={
            "time": [np.datetime64("2020-01-01")],
            "lat": LAT[::-1],
            "lon": lon,
        },
    )
    result = blocking.normalize_coordinates(data)
    assert result.dims == ("time", "latitude", "longitude")
    np.testing.assert_allclose(result["latitude"], LAT)
    np.testing.assert_allclose(result["longitude"], LON)
    # Values travel with their coordinates: -5.625 E is now 354.375 E.
    assert float(result.sel(longitude=354.375)[0, 0]) == -5.625


def test_normalize_coordinates_rejects_missing_dims() -> None:
    with pytest.raises(ValueError, match="Expected time"):
        blocking.normalize_coordinates(xr.DataArray(np.zeros((2, 2))))


def test_resolve_units_from_attribute_and_magnitude() -> None:
    geo = xr.DataArray([54000.0], attrs={"units": "m**2 s**-2"})
    assert blocking.resolve_z500_units(geo, "auto") == "geopotential"
    assert blocking.resolve_z500_units(
        xr.DataArray([5500.0]), "auto",
    ) == "gpm"
    with pytest.raises(ValueError, match="looks like geopotential"):
        blocking.resolve_z500_units(xr.DataArray([54000.0]), "gpm")
    with pytest.raises(ValueError, match="Cannot infer"):
        blocking.resolve_z500_units(xr.DataArray([1.0]), "auto")


def test_convert_to_daily_mean_averages_each_day() -> None:
    times = pd.date_range("2020-01-01", periods=8, freq="6h")
    values = np.arange(8.0)[:, None, None] * np.ones((8, 32, 64))
    daily = blocking.convert_to_daily_mean(_field(values, times))
    assert list(pd.DatetimeIndex(daily["time"].values)) == list(
        pd.date_range("2020-01-01", periods=2, freq="D")
    )
    np.testing.assert_allclose(daily[:, 0, 0], [1.5, 5.5])


def test_convert_to_daily_mean_incomplete_days() -> None:
    times = pd.date_range("2020-01-01", periods=7, freq="6h")
    data = _field(np.zeros((7, 32, 64)), times)
    with pytest.raises(ValueError, match="fewer than 4"):
        blocking.convert_to_daily_mean(data)
    daily = blocking.convert_to_daily_mean(data, "drop")
    assert daily.sizes["time"] == 1


def test_convert_to_daily_mean_keeps_daily_input() -> None:
    times = pd.date_range("2020-01-01T12", periods=3, freq="D")
    daily = blocking.convert_to_daily_mean(
        _field(np.zeros((3, 32, 64)), times),
    )
    assert pd.Timestamp(daily["time"].values[0]) == pd.Timestamp(
        "2020-01-01",
    )


def test_load_z500_from_netcdf(tmp_path: object) -> None:
    lon = np.concatenate([LON[32:] - 360.0, LON[:32]])
    times = pd.date_range("2020-01-01", periods=2, freq="D")
    data = xr.DataArray(
        np.full((2, 2, 32, 64), 5500.0 * blocking.STANDARD_GRAVITY),
        dims=("time", "level", "lat", "lon"),
        coords={"time": times, "level": [300, 500], "lat": LAT[::-1],
                "lon": lon},
        attrs={"units": "m**2 s**-2"},
        name="z",
    )
    path = tmp_path / "z.nc"
    data.to_dataset().to_netcdf(path)
    z500 = blocking.load_z500(path, "z", 500.0, "auto")
    assert z500.attrs["source_units"] == "geopotential"
    np.testing.assert_allclose(z500, 5500.0)
    np.testing.assert_allclose(z500["longitude"], LON)


# -----------------------------------------------------------
# PART 1: TM blocking
# -----------------------------------------------------------

def test_tm_gradients_of_linear_profile_are_exact() -> None:
    values = np.broadcast_to(
        (5800.0 - 15.0 * LAT)[None, :, None], (1, 32, 64),
    )
    gradients = blocking.calculate_tm_gradients(
        blocking.interpolate_tm_latitudes(_field(values.copy(), ["2020"]))
    )
    np.testing.assert_allclose(gradients["ghgs"], -15.0)
    np.testing.assert_allclose(gradients["ghgn"], -15.0)
    assert not bool(blocking.detect_blocked_longitudes(gradients).any())


def test_reversed_gradient_is_blocked() -> None:
    values = np.broadcast_to(
        _kinked_profile()[None, :, None], (1, 32, 64),
    )
    gradients = blocking.calculate_tm_gradients(
        blocking.interpolate_tm_latitudes(_field(values.copy(), ["2020"]))
    )
    centre = gradients.sel(delta=0.0)
    assert float(centre["ghgs"][0, 0]) > 0.0
    assert float(centre["ghgn"][0, 0]) < -10.0
    assert bool(blocking.detect_blocked_longitudes(gradients).all())


def test_interpolation_requires_85n() -> None:
    data = _field(np.zeros((1, 32, 64)), ["2020"]).isel(
        latitude=slice(0, 31),
    )
    with pytest.raises(ValueError, match="85 N"):
        blocking.interpolate_tm_latitudes(data)


def _blocked(columns: list[int]) -> xr.DataArray:
    r'''One-day blocked mask with the given longitude indices set.'''
    mask = np.zeros((1, 64), dtype=bool)
    mask[0, columns] = True
    return xr.DataArray(
        mask, dims=("time", "longitude"),
        coords={"time": [np.datetime64("2020-01-01")], "longitude": LON},
    )


def test_european_day_needs_two_contiguous_cells() -> None:
    day = blocking.detect_european_blocking_days(_blocked([2, 3, 4]))
    assert bool(day["european_blocking_day"][0])
    assert int(day["max_contiguous_blocked_cells"][0]) == 3
    assert float(day["max_blocked_zonal_width_deg"][0]) == 3 * 5.625
    assert float(day["blocked_run_west_lon"][0]) == 11.25
    centres = blocking.detect_european_blocking_days(
        _blocked([2, 3, 4]), zonal_width="centers",
    )
    assert float(centres["max_blocked_zonal_width_deg"][0]) == 11.25
    pair = blocking.detect_european_blocking_days(_blocked([2, 3, 5]))
    assert bool(pair["european_blocking_day"][0])
    single = blocking.detect_european_blocking_days(_blocked([2, 4, 6]))
    assert not bool(single["european_blocking_day"][0])
    strict = blocking.detect_european_blocking_days(
        _blocked([2, 3, 5]), min_cells=3,
    )
    assert not bool(strict["european_blocking_day"][0])


def test_european_sector_has_no_wraparound() -> None:
    # 354.375, 0 and 5.625 E: only two of them lie inside 0-60 E.
    west = blocking.detect_european_blocking_days(_blocked([63, 0, 1]))
    assert int(west["max_contiguous_blocked_cells"][0]) == 2
    # 56.25, 61.875 and 67.5 E: only 56.25 E is inside.
    east = blocking.detect_european_blocking_days(_blocked([10, 11, 12]))
    assert int(east["max_contiguous_blocked_cells"][0]) == 1
    assert not bool(east["european_blocking_day"][0])


def test_blocking_events_need_three_consecutive_days() -> None:
    times = pd.to_datetime([
        "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
        "2020-01-05", "2020-01-06", "2020-01-08", "2020-01-09",
    ])
    flags = [True, True, True, False, True, True, True, True]
    day = xr.DataArray(flags, dims="time", coords={"time": times})
    events = blocking.detect_blocking_events(day, 3)
    # The gap between 01-06 and 01-08 splits the second run.
    assert events["blocking_event_id"].values.tolist() == [
        1, 1, 1, 0, 0, 0, 0, 0,
    ]
    assert events["european_blocking_event_day"].values.sum() == 3
    # Default: no persistence, every run of blocking days is an event.
    every = blocking.detect_blocking_events(day)
    assert every["blocking_event_id"].values.tolist() == [
        1, 1, 1, 0, 2, 2, 3, 3,
    ]
    assert np.array_equal(
        every["european_blocking_event_day"].values, np.asarray(flags),
    )


# -----------------------------------------------------------
# PART 2: climatology and blocking intensity
# -----------------------------------------------------------

def _write_climatology(
    path: object,
    profile: np.ndarray,
    hour_offset: float = 0.0,
) -> object:
    r'''Packed hour/day-of-year store shaped like ``CLIM_DATA_PATH``.

    Z500 (in geopotential) is ``profile(lat) + dayofyear + hour_offset *
    hour`` at every longitude, stored ``(var_name, hour, dayofyear,
    level, longitude, latitude)`` with 500 hPa at index 1.
    '''
    hours = np.array([0, 6, 12, 18])
    days = np.arange(1, 367)
    gpm = (
        profile[None, None, None, :]
        + days[None, :, None, None]
        + hour_offset * hours[:, None, None, None]
    ) * np.ones((1, 1, 64, 1))
    values = np.stack([np.zeros_like(gpm), gpm], axis=2)[None]
    xr.Dataset(
        {
            "climatology": (
                ("var_name", "hour", "dayofyear", "level", "longitude",
                 "latitude"),
                (values * blocking.STANDARD_GRAVITY).astype(np.float32),
            ),
        },
        coords={
            "var_name": ["geopotential"], "hour": hours,
            "dayofyear": days, "level": [300, 500],
            "longitude": LON, "latitude": LAT,
        },
    ).to_zarr(path, consolidated=False)
    return path


def test_climatology_from_packed_store(tmp_path: object) -> None:
    path = _write_climatology(
        tmp_path / "clim.zarr", np.full(32, 5500.0), hour_offset=1.0,
    )
    climatology = blocking.calculate_z500_climatology(path)
    assert climatology.dims == ("dayofyear", "latitude", "longitude")
    # Mean over hours 0, 6, 12 and 18 adds 9 m.
    np.testing.assert_allclose(
        climatology[:, 3, 5], 5509.0 + np.arange(1, 367), rtol=1e-6,
    )
    midnight = blocking.calculate_z500_climatology(path, hours=(0,))
    np.testing.assert_allclose(midnight[0, 0, 0], 5501.0, rtol=1e-6)
    smooth = blocking.calculate_z500_climatology(path, window_days=1)
    # Day 1 averages days 366, 1 and 2 circularly.
    np.testing.assert_allclose(
        smooth[0, 0, 0], 5509.0 + (366 + 1 + 2) / 3, rtol=1e-6,
    )
    with pytest.raises(ValueError, match="lacks hour"):
        blocking.calculate_z500_climatology(path, hours=(3,))


def test_anomaly_uses_pandas_dayofyear(tmp_path: object) -> None:
    path = _write_climatology(tmp_path / "clim.zarr", np.full(32, 5500.0))
    climatology = blocking.calculate_z500_climatology(path)
    # 1 March is day 60 in 2019 and day 61 in 2020; 29 February is 60.
    times = pd.to_datetime(["2019-03-01", "2020-02-29", "2020-03-01"])
    days = np.array([60.0, 60.0, 61.0])
    data = _field(
        (5500.0 + days)[:, None, None] * np.ones((3, 32, 64)), times,
    )
    np.testing.assert_allclose(
        blocking.calculate_z500_anomaly(data, climatology), 0.0,
        atol=1e-3,
    )


def test_blocking_intensity_finds_strongest_window() -> None:
    lon_term = 2.0 * LON[None, :]
    lat_term = 3.0 * LAT[:, None]
    anomaly = _field((lon_term + lat_term)[None], ["2020-01-01"])
    result = blocking.calculate_blocking_intensity(anomaly)
    assert float(result["blocking_intensity_center_lon"][0]) == 42.5
    assert float(result["blocking_intensity_center_lat"][0]) == 75.0
    assert float(result["blocking_intensity_window_lon_min"][0]) == 35.0
    assert float(result["blocking_intensity_window_lat_max"][0]) == 80.0
    # Default 2.5 deg cells: the top window spans 70-80 N in 4 rows.
    lat = 71.25 + 2.5 * np.arange(4.0)
    rad = np.deg2rad(lat)
    half = np.deg2rad(1.25)
    weight = np.sin(rad + half) - np.sin(rad - half)
    expected = 2.0 * 42.5 + 3.0 * np.sum(weight * lat) / np.sum(weight)
    np.testing.assert_allclose(
        result["blocking_intensity_gpm"][0], expected, rtol=1e-10,
    )


def test_blocking_intensity_rejects_non_integer_window() -> None:
    anomaly = _field(np.zeros((1, 32, 64)), ["2020-01-01"])
    with pytest.raises(ValueError, match="multiple"):
        blocking.calculate_blocking_intensity(anomaly, resolution=4.0)


def test_threshold_periods() -> None:
    times = pd.date_range("2020-01-01", periods=6, freq="D")
    above = xr.DataArray(
        [False, True, True, False, True, False], dims="time",
        coords={"time": times},
    )
    period_id, periods = blocking.detect_threshold_periods(above, 2)
    assert period_id.tolist() == [0, 1, 1, 0, 0, 0]
    assert periods.iloc[0]["duration_days"] == 2


def test_summarize_blocking_events() -> None:
    times = pd.date_range("2020-01-01", periods=4, freq="D")
    diagnostics = xr.Dataset(
        {
            "blocking_event_id": ("time", [0, 1, 1, 1]),
            "max_contiguous_blocked_cells": ("time", [0, 3, 5, 4]),
            "max_blocked_zonal_width_deg": (
                "time", [0.0, 16.875, 28.125, 22.5],
            ),
            "blocking_intensity_gpm": ("time", [10.0, 50.0, 90.0, 200.0]),
        },
        coords={"time": times},
    )
    row = blocking.summarize_blocking_events(diagnostics).iloc[0]
    assert row["start_date"] == "2020-01-02"
    assert row["duration_days"] == 3
    assert row["max_blocked_zonal_width_date"] == "2020-01-03"
    assert row["max_blocking_intensity_date"] == "2020-01-04"
    assert row["onset_blocking_intensity_gpm"] == 50.0
    assert row["end_blocking_intensity_gpm"] == 200.0
    np.testing.assert_allclose(row["mean_blocking_intensity_gpm"], 340 / 3)


# -----------------------------------------------------------
# End to end and forecast leads
# -----------------------------------------------------------

def test_main_writes_outputs(tmp_path: object, monkeypatch: object) -> None:
    monkeypatch.setattr(blocking, "HAS_CARTOPY", False)
    times = pd.date_range("2019-01-01", "2020-12-31", freq="D")
    rng = np.random.default_rng(0)
    profile = np.where(
        (times >= "2020-03-01") & (times <= "2020-03-05"), 1.0, 0.0,
    )
    base = 5800.0 - 15.0 * LAT
    values = (
        (1.0 - profile)[:, None, None] * base[None, :, None]
        + profile[:, None, None] * _kinked_profile()[None, :, None]
        + rng.normal(0.0, 0.1, (times.size, 32, 64))
    )
    data = _field(values * blocking.STANDARD_GRAVITY, times)
    data.attrs["units"] = "m**2 s**-2"
    path = tmp_path / "z500.nc"
    data.rename("z").to_dataset().to_netcdf(path)
    clim = _write_climatology(tmp_path / "clim.zarr", base)
    out = tmp_path / "out"
    blocking.main([
        "--input", str(path), "--variable", "z",
        "--climatology-input", str(clim), "--clim-variable", "geopotential",
        "--output-dir", str(out),
        "--start-date", "2020-01-01", "--skip-forecast-leads",
    ])
    events = pd.read_csv(out / "european_blocking_events.csv")
    assert events[["start_date", "end_date"]].values.tolist() == [
        ["2020-03-01", "2020-03-05"],
    ]
    daily = xr.open_dataset(out / "european_blocking_daily_diagnostics.nc")
    for name in (
        "Z500_daily", "blocked_longitude", "european_blocking_day",
        "european_blocking_event_day", "blocking_event_id",
        "max_contiguous_blocked_cells", "max_blocked_zonal_width_deg",
        "Z500_anomaly", "blocking_intensity_gpm",
        "blocking_intensity_center_lon", "blocking_intensity_center_lat",
        "blocking_intensity_above_120",
    ):
        assert name in daily
    daily.close()
    assert (out / "european_blocking_intensity.png").exists()


def test_rollout_states_feeds_output_back() -> None:
    model = SimpleNamespace(module=_ForecastStub(), device="cpu")
    states = blocking.rollout_states(model, np.zeros((2, 1, 4, 4)), 3)
    assert [float(state[0, 0, 0, 0]) for state in states] == [
        0.0, 1.0, 2.0, 3.0,
    ]


def test_sample_lead_days() -> None:
    times = pd.date_range("2020-07-05", periods=12, freq="6h")
    values = np.arange(12.0)[:, None, None] * np.ones((12, 32, 64))
    data = _field(values, times)
    start = pd.Timestamp("2020-07-05")
    daily = blocking.sample_lead_days(data, start, 2, "daily-mean")
    np.testing.assert_allclose(daily[:, 0, 0], [1.5, 5.5, 9.5])
    instant = blocking.sample_lead_days(data, start, 2, "instant")
    np.testing.assert_allclose(instant[:, 0, 0], [0.0, 4.0, 8.0])
    with pytest.raises(KeyError):
        blocking.sample_lead_days(data, start, 3, "instant")


def test_lead_figure_fills_blocking_days(tmp_path: object) -> None:
    rows = []
    for event_id in (1, 2, 3):
        for source in ("forecast", "truth"):
            for lead in range(8):
                rows.append({
                    "event_id": event_id,
                    "init_date": "2020-07-05",
                    "source": source,
                    "lead_days": lead,
                    "valid_date": f"2020-07-{5 + lead:02d}",
                    "blocking_intensity_gpm": 20.0 * lead,
                    "european_blocking_day": lead % 2 == 0,
                })
    path = tmp_path / "leads.png"
    figure = blocking.plot_forecast_lead_blocking(
        pd.DataFrame(rows), _args(), path,
    )
    assert path.exists()
    axes = figure.axes
    assert len(axes) == 3
    bars = axes[0].patches
    assert len(bars) == 16
    # Lead 0 is a blocking day (filled), lead 1 is not (hollow).
    assert bars[0].get_facecolor()[:3] != (1.0, 1.0, 1.0)
    assert bars[1].get_facecolor()[:3] == (1.0, 1.0, 1.0)
    plt.close(figure)
