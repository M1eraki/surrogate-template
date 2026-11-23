# -*- coding: utf-8 -*-
"""Unit tests for the raw T/U/V/Z500 SAE-PV field exporter."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from evaluation.sae import export_pv_fields as export


G = 9.80665
VAR_NAMES = [
    "v_component_of_wind",
    "temperature",
    "geopotential",
    "u_component_of_wind",
]
LEVELS_HPA = np.array([100.0, 500.0, 850.0])
LONGITUDE = np.array([180.0, 0.0, 90.0])
LATITUDE = np.array([45.0, -45.0])
TIMES = pd.date_range("2021-05-29", periods=3, freq="6h")


def _states(offset: float = 0.0) -> list[np.ndarray]:
    """Three packed states in (variable, pressure, longitude, latitude)."""
    answer = []
    for step in range(TIMES.size):
        applied_offset = offset if step > 0 else 0.0
        state = np.empty(
            (len(VAR_NAMES), LEVELS_HPA.size, LONGITUDE.size, LATITUDE.size),
            dtype=np.float32,
        )
        state[0] = -3.0 + step + applied_offset
        state[1] = (
            210.0 + LEVELS_HPA[:, None, None] / 10.0 + step + applied_offset
        )
        state[2] = G * (
            5500.0 + step + applied_offset
            + np.zeros((LEVELS_HPA.size, LONGITUDE.size, LATITUDE.size))
        )
        state[3] = 8.0 + step + applied_offset
        answer.append(state)
    return answer


def test_parser_uses_top_ten_and_both_init_groups() -> None:
    blocking = export.build_parser().parse_args([])
    non_blocking = export.build_parser().parse_args(
        ["--init-group", "non_blocking"],
    )
    assert blocking.init_group == "blocking"
    assert blocking.n_top == 10
    assert non_blocking.init_group == "non_blocking"
    assert non_blocking.n_top == 10


def test_extract_fields_keeps_every_pressure_level_and_converts_units() -> None:
    fields = export.extract_fields(
        _states(), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
        geopotential_units="geopotential",
    )

    assert fields["temperature"].dims == (
        "time", "pressure", "latitude", "longitude",
    )
    assert fields["u"].dims == fields["temperature"].dims
    assert fields["v"].dims == fields["temperature"].dims
    assert fields["z500"].dims == ("time", "latitude", "longitude")
    np.testing.assert_array_equal(fields.pressure, LEVELS_HPA * 100.0)
    np.testing.assert_array_equal(fields.latitude, [-45.0, 45.0])
    np.testing.assert_array_equal(fields.longitude, [0.0, 90.0, 180.0])
    assert fields.temperature.attrs["units"] == "K"
    assert fields.u.attrs["units"] == "m s-1"
    assert fields.v.attrs["units"] == "m s-1"
    assert fields.z500.attrs["units"] == "m"
    assert fields.pressure.attrs["units"] == "Pa"
    expected = np.broadcast_to(
        5500.0 + np.arange(3)[:, None, None], fields.z500.shape,
    )
    np.testing.assert_allclose(fields.z500, expected)


def test_build_triplet_has_required_sources_dims_times_and_metadata() -> None:
    source_fields = {
        "analysis": export.extract_fields(
            _states(0.0), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
            "geopotential",
        ),
        "original": export.extract_fields(
            _states(1.0), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
            "geopotential",
        ),
        "swap,gamma=0.01": export.extract_fields(
            _states(2.0), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
            "geopotential",
        ),
    }
    context = {
        "init_group": "blocking",
        "run_dir": "/run",
        "run_args": argparse.Namespace(
            step_hours=6,
            layer_index=7,
            token_region=[0.0, 60.0, 35.0, 85.0],
            input="/analysis.zarr",
            lead_sampling="daily-mean",
            scope="region",
        ),
        "parameters": {
            "amplified": {"colour": "blue", "features": list(range(10))},
            "zeroed": {"colour": "red", "features": list(range(10, 20))},
        },
    }

    result = export.build_triplet(
        source_fields, "swap,gamma=0.01", 0.01, TIMES[0], context,
        hook_summary={"n_forced_token_steps": 930},
    )

    assert result.temperature.dims == (
        "source", "time", "pressure", "latitude", "longitude",
    )
    assert result.z500.dims == (
        "source", "time", "latitude", "longitude",
    )
    assert result.source.values.tolist() == ["ERA5", "Original", "Steered"]
    np.testing.assert_array_equal(result.lead_hours, [0, 6, 12])
    np.testing.assert_array_equal(result.time, TIMES.values)
    assert result.attrs["initialization_time_utc"].startswith("2021-05-29")
    assert result.attrs["steering_gamma"] == 0.01
    assert result.attrs["intervention_every_forecast_step"] == "true"
    assert result.attrs["spatial_regridding"] == (
        "none: ERA5 packed analysis and forecasts already share the model grid"
    )
    assert not any("pv" in name.lower() for name in result.data_vars)


def test_case_path_is_unique_per_event_and_gamma(tmp_path) -> None:
    first = export.case_path(tmp_path, pd.Timestamp("2021-05-29"), 0.01)
    second = export.case_path(tmp_path, pd.Timestamp("2021-05-29"), 0.05)
    third = export.case_path(tmp_path, pd.Timestamp("2021-06-16"), 0.01)
    assert len({first, second, third}) == 3
    assert first.name == "pv_fields.nc"
    assert "2021-05-29" in str(first)
    assert "gamma_0p01" in str(first)


def test_output_contract_rejects_non_kelvin_temperature() -> None:
    fields = export.extract_fields(
        _states(), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
        geopotential_units="geopotential",
    )
    fields.temperature.attrs["units"] = "degC"
    with np.testing.assert_raises_regex(ValueError, "temperature units"):
        export.validate_fields(fields)


def test_write_case_round_trip(tmp_path) -> None:
    fields = export.extract_fields(
        _states(), VAR_NAMES, LEVELS_HPA, TIMES, LONGITUDE, LATITUDE,
        geopotential_units="geopotential",
    )
    triplet = xr.concat(
        [fields, fields, fields],
        dim=pd.Index(["ERA5", "Original", "Steered"], name="source"),
    ).assign_coords(lead_hours=("time", [0, 6, 12]))
    path = tmp_path / "pv_fields.nc"
    export.write_case(triplet, path)
    with xr.open_dataset(path) as written:
        assert written.temperature.dims == (
            "source", "time", "pressure", "latitude", "longitude",
        )
        assert written.source.values.tolist() == ["ERA5", "Original", "Steered"]
