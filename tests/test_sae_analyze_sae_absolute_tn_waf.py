#!/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from evaluation.sae import analyze_sae_absolute_tn_waf as absolute


LATITUDE = np.linspace(87.1875, -87.1875, 32)
LONGITUDE = np.arange(64) * 5.625 - 180.0


def _field(value: float = 0.0, samples: int = 1) -> xr.DataArray:
    values = np.full((samples, LATITUDE.size, LONGITUDE.size), value)
    return xr.DataArray(
        values,
        dims=("sample", "latitude", "longitude"),
        coords={"sample": np.arange(samples), "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


def test_parser_defaults_to_top10() -> None:
    args = absolute.build_parser().parse_args(["--init-group",
                                                "non_blocking"])

    assert args.n_top == 10
    assert args.dynamics_dir is None
    assert args.climatology is None
    assert args.output_dir is None
    assert not args.overwrite


def test_circular_31_day_mean_wraps_calendar_edges() -> None:
    field = xr.DataArray(
        np.arange(1.0, 367.0), dims="dayofyear",
        coords={"dayofyear": np.arange(1, 367)},
    )

    smoothed = absolute.circular_day_mean(field, half_window=15)

    expected = np.mean(np.r_[np.arange(352.0, 367.0),
                             np.arange(1.0, 17.0)])
    assert float(smoothed.sel(dayofyear=1)) == pytest.approx(expected)
    assert float(smoothed.sel(dayofyear=200)) == pytest.approx(200.0)
    assert smoothed.attrs["calendar_window_days"] == 31


def test_circular_mean_requires_every_calendar_day() -> None:
    field = xr.DataArray(np.arange(365.0), dims="dayofyear",
                         coords={"dayofyear": np.arange(1, 366)})

    with pytest.raises(ValueError, match="1-366"):
        absolute.circular_day_mean(field)


def test_standardize_grid_orders_longitude_and_latitude() -> None:
    field = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("latitude", "longitude"),
        coords={"latitude": [-30.0, 0.0, 30.0],
                "longitude": [0.0, 90.0, 180.0, 270.0]},
    )

    result = absolute.standardize_grid(field)

    assert result["latitude"].values.tolist() == [30.0, 0.0, -30.0]
    assert result["longitude"].values.tolist() == [-180.0, -90.0,
                                                    0.0, 90.0]
    assert float(result.sel(latitude=30.0, longitude=-90.0)) == 11.0


def test_streamfunction_preserves_arbitrary_leading_dimensions(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    class VectorWindStub:
        settings = []

        def __init__(self, u: np.ndarray, v: np.ndarray, *,
                     gridtype: str, rsphere: float) -> None:
            self.u, self.v = u, v
            self.settings.append((gridtype, rsphere))

        def streamfunction(self, truncation=None) -> np.ndarray:
            assert truncation is None
            return self.u + 2.0 * self.v

    monkeypatch.setattr(absolute, "VectorWind", VectorWindStub)
    u = _field(3.0, samples=2).rename(sample="time")
    v = _field(4.0, samples=2).rename(sample="time")

    psi = absolute.streamfunction(u, v)

    assert psi.dims == u.dims
    np.testing.assert_allclose(psi, 11.0)
    assert psi.attrs["units"] == "m2 s-1"
    assert VectorWindStub.settings == [("regular", absolute.EARTH_RADIUS_M)]


def test_raw_flux_uses_spectral_gradients_and_flux_divergence(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingVectorWind:
        instances = []

        def __init__(self, u, v, *, gridtype, rsphere):
            self.u = np.asarray(u)
            self.v = np.asarray(v)
            self.gradient_inputs = []
            self.divergence_calls = []
            self.settings = (gridtype, rsphere)
            self.instances.append(self)

        def gradient(self, scalar, truncation=None):
            assert truncation is None
            scalar = np.asarray(scalar)
            self.gradient_inputs.append(scalar.copy())
            return scalar + 1.0, scalar + 2.0

        def divergence(self, truncation=None):
            assert truncation is None
            self.divergence_calls.append(True)
            return self.u + self.v

    monkeypatch.setattr(absolute, "VectorWind", RecordingVectorWind)
    u = _field(3.0)
    v = _field(4.0)
    psi = _field(2.0)

    result = absolute.raw_tn_flux(u, v, psi)

    assert len(RecordingVectorWind.instances) == 2
    derivative_wind, flux_wind = RecordingVectorWind.instances
    assert len(derivative_wind.gradient_inputs) == 3
    assert derivative_wind.divergence_calls == []
    assert flux_wind.gradient_inputs == []
    assert flux_wind.divergence_calls == [True]
    assert derivative_wind.settings == ("regular", absolute.EARTH_RADIUS_M)
    assert flux_wind.settings == ("regular", absolute.EARTH_RADIUS_M)
    np.testing.assert_allclose(
        np.asarray(result["waf_divergence"]),
        np.asarray(result["waf_x"] + result["waf_y"]),
    )


def test_absolute_waf_has_no_finite_difference_derivative_path() -> None:
    assert not hasattr(absolute, "_d_dlon")
    assert not hasattr(absolute, "_d_dlat")


def test_raw_flux_is_finite_before_final_mask() -> None:
    u = _field(20.0)
    v = _field(0.0)
    weak_lat = float(LATITUDE[np.argmin(np.abs(LATITUDE - 45.0))])
    u.loc[{"latitude": weak_lat, "longitude": LONGITUDE[10]}] = 0.0
    lon2d, lat2d = np.meshgrid(np.deg2rad(LONGITUDE),
                               np.deg2rad(LATITUDE))
    psi = u.copy(data=(2.0e7 * np.cos(lat2d)
                       * np.sin(3.0 * lon2d))[None])

    raw = absolute.raw_tn_flux(u, v, psi)

    assert bool(np.isfinite(raw.to_array()).all())


def test_raw_flux_rejects_nonfinite_values_before_final_mask() -> None:
    u = _field(20.0)
    v = _field(0.0)
    psi = _field(0.0)
    psi.loc[{"latitude": LATITUDE[10], "longitude": LONGITUDE[10]}] = np.nan

    with pytest.raises(absolute.AbsoluteTnWafError, match="before mask"):
        absolute.raw_tn_flux(u, v, psi)


def test_common_background_broadcasts_over_source() -> None:
    u = _field(20.0).rename(sample="time")
    v = _field(0.0).rename(sample="time")
    psi = xr.concat([_field(0.0), _field(1.0e7)],
                    dim=pd.Index(["analysis", "original"], name="source"))
    psi = psi.rename(sample="time").transpose(
        "source", "time", "latitude", "longitude")

    result = absolute.raw_tn_flux(u, v, psi)

    assert result["waf_x"].dims == psi.dims
    assert result.sizes["source"] == 2


def test_background_is_standardized_before_matching_dynamics(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    latitude = np.array([-60.0, 0.0, 60.0])
    longitude = np.array([0.0, 90.0, 180.0, 270.0])
    climatology = xr.Dataset({
        name: (("dayofyear", "latitude", "longitude"),
               np.zeros((366, latitude.size, longitude.size)))
        for name in ("u250_clim", "v250_clim")
    }, coords={"dayofyear": np.arange(1, 367),
               "latitude": latitude, "longitude": longitude})
    raw_background = xr.Dataset({
        name: (("init", "time", "latitude", "longitude"),
               np.zeros((1, 1, latitude.size, longitude.size)))
        for name in ("u250_clim", "v250_clim")
    }, coords={"init": [pd.Timestamp("2021-01-01")], "time": [0],
               "latitude": latitude, "longitude": longitude})
    dynamics = xr.Dataset(coords={
        "init": [pd.Timestamp("2021-01-01")], "time": [0],
        "valid_time": (("init", "time"),
                       [[np.datetime64("2021-01-01")]]),
        "latitude": latitude[::-1],
        "longitude": [-180.0, -90.0, 0.0, 90.0],
    })
    monkeypatch.setattr(absolute.legacy_waf, "load_background",
                        lambda *args, **kwargs: climatology)
    monkeypatch.setattr(absolute.legacy_waf, "background_at",
                        lambda *args, **kwargs: raw_background)
    context = {"climatology": Path("clim.zarr"),
               "run_args": argparse.Namespace(z500_units="auto")}

    result = absolute.load_smoothed_background(context, dynamics)

    np.testing.assert_array_equal(result["latitude"], dynamics["latitude"])
    np.testing.assert_array_equal(result["longitude"], dynamics["longitude"])


def test_final_mask_is_applied_after_divergence() -> None:
    u = _field(20.0)
    v = _field(0.0)
    weak_lat = float(LATITUDE[np.argmin(np.abs(LATITUDE - 45.0))])
    weak_lon = float(LONGITUDE[10])
    u.loc[{"latitude": weak_lat, "longitude": weak_lon}] = 0.0
    psi = _field(0.0)
    raw = absolute.raw_tn_flux(u, v, psi)

    result = absolute.apply_physical_mask(raw, u, v)

    assert np.isnan(result["waf_divergence"].sel(
        latitude=weak_lat, longitude=weak_lon)).all()
    assert np.isnan(result["waf_divergence"].sel(
        latitude=LATITUDE[LATITUDE < 15.0])).all()
    neighbor = result["waf_divergence"].sel(
        latitude=weak_lat, longitude=LONGITUDE[11])
    assert bool(np.isfinite(neighbor).all())
    assert result["valid_mask"].dtype == bool


def test_real_windspharm_spectral_flux_is_finite_on_production_grid() -> None:
    absolute.require_windspharm()
    u = _field(20.0)
    v = _field(0.0)
    lon2d, lat2d = np.meshgrid(
        np.deg2rad(LONGITUDE), np.deg2rad(LATITUDE)
    )
    psi = u.copy(data=(
        2.0e7 * np.cos(lat2d) * np.sin(6.0 * lon2d)
    )[None])

    raw = absolute.raw_tn_flux(u, v, psi)

    assert raw["waf_x"].dims == psi.dims
    assert bool(np.isfinite(raw.to_array()).all())
    assert float(abs(raw["waf_divergence"]).max()) > 0.0


def _daily_fields() -> xr.Dataset:
    lead_hours = np.arange(32) * 6
    shape = (1, 2, lead_hours.size, 2, 2)
    values = np.broadcast_to(lead_hours[None, None, :, None, None],
                             shape).astype(float)
    valid = np.ones((1, lead_hours.size, 2, 2), dtype=bool)
    dataset = xr.Dataset(
        {name: (("init", "source", "time", "latitude", "longitude"),
                values.copy())
         for name in ("waf_x", "waf_y", "waf_divergence")},
        coords={"init": [pd.Timestamp("2021-05-29")],
                "source": ["analysis", "original"],
                "time": pd.to_timedelta(lead_hours, unit="h"),
                "lead_hours": ("time", lead_hours),
                "latitude": [30.0, 60.0], "longitude": [0.0, 10.0]},
    ).assign(valid_mask=(("init", "time", "latitude", "longitude"),
                         valid))
    valid_time = (pd.Timestamp("2021-05-29")
                  + pd.to_timedelta(lead_hours, unit="h"))
    return dataset.assign_coords(
        valid_time=(("init", "time"), valid_time.values[None, :]))


def test_daily_means_use_four_exact_times() -> None:
    daily = absolute.daily_flux_means(_daily_fields())

    assert daily["lead_day"].values.tolist() == list(range(1, 8))
    assert float(daily["waf_x"].sel(lead_day=1).mean()) == pytest.approx(33.0)
    assert float(daily["waf_x"].sel(lead_day=7).mean()) == pytest.approx(177.0)
    assert int(daily["valid_sample_count"].sel(lead_day=7).min()) == 4
    assert pd.Timestamp(daily["valid_time"].sel(
        init="2021-05-29", lead_day=7).item()) == pd.Timestamp("2021-06-05")


def test_daily_means_reject_a_missing_hour() -> None:
    fields = _daily_fields().isel(time=np.arange(32) != 30)

    with pytest.raises(ValueError, match="180"):
        absolute.daily_flux_means(fields)


def test_write_outputs_records_contract_and_respects_overwrite(
        tmp_path: Path,
) -> None:
    dynamics_path = tmp_path / "dynamics_6hourly.nc"
    dynamics_path.write_bytes(b"input checksum")
    context = {
        "run_dir": tmp_path,
        "input_path": dynamics_path,
        "climatology": tmp_path / "climatology.zarr",
        "output_dir": tmp_path / "absolute",
        "sources": ["analysis", "original"],
        "steered": {},
        "parameters": {"arguments": {"init_group": "blocking"}},
    }
    six_hourly = _daily_fields()
    daily = absolute.daily_flux_means(six_hourly)

    paths = absolute.write_outputs(six_hourly, daily, context)

    assert all(path.is_file() for path in paths)
    with xr.open_dataset(paths[1]) as stored:
        assert stored.attrs["climatology_window_days"] == 31
        assert stored.attrs["pressure_level_hpa"] == 250.0
        assert stored.attrs["mask"] == (
            "background speed >= 5 m s-1; latitude >= 15 N")
    with xr.open_dataset(paths[0]) as stored:
        assert "spherical-harmonic" in stored.attrs["derivatives"]
        assert stored.attrs["spectral_gridtype"] == "regular"
        assert stored.attrs["spectral_truncation"] == "none"
        assert stored.attrs["spectral_rsphere_m"] == pytest.approx(
            absolute.EARTH_RADIUS_M
        )
    with pytest.raises(FileExistsError, match="overwrite"):
        absolute.write_outputs(six_hourly, daily, context)


def test_windspharm_is_importable() -> None:
    absolute.require_windspharm()

