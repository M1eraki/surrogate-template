# -*- coding: utf-8 -*-
"""Analytic and interface tests for plot_pv_comparison.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import json

from evaluation.sae import plot_pv_comparison as plot


def _temperature_from_theta(theta: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    shape = (1,) * (theta.ndim - 3) + (pressure.size, 1, 1)
    return theta * (pressure.reshape(shape) / plot.P0) ** plot.KAPPA


def test_resting_stable_atmosphere_has_positive_northern_pv() -> None:
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0])
    latitude = np.array([30.0, 45.0, 60.0])
    longitude = np.arange(0.0, 360.0, 45.0)
    alpha = 1.0e-3
    theta_profile = 330.0 - alpha * (pressure - 30000.0)
    theta = np.broadcast_to(
        theta_profile[None, :, None, None],
        (2, pressure.size, latitude.size, longitude.size),
    )
    temperature = _temperature_from_theta(theta, pressure)
    zero = np.zeros_like(theta)

    result = plot.compute_pressure_pv(
        temperature, zero, zero, pressure, latitude, longitude,
    )
    f = 2.0 * plot.OMEGA * np.sin(np.deg2rad(latitude))
    expected = plot.GRAVITY * f * alpha * 1.0e6
    expected = np.broadcast_to(
        expected[None, None, :, None], result["pv"].shape,
    )
    np.testing.assert_allclose(
        result["pv"], expected, rtol=2.0e-11,
    )
    assert np.all(result["pv"] > 0.0)


def test_complete_pv_retains_vertical_wind_shear_term() -> None:
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0])
    latitude = np.array([30.0, 45.0, 60.0])
    longitude = np.arange(0.0, 360.0, 45.0)
    phi = np.deg2rad(latitude)
    alpha = 1.0e-3
    beta = 1.0e-5
    shear = 1.0e-3
    theta = (
        330.0
        + beta * plot.EARTH_RADIUS * phi[None, None, :, None]
        - alpha * (pressure[None, :, None, None] - 30000.0)
        + np.zeros((1, pressure.size, latitude.size, longitude.size))
    )
    temperature = _temperature_from_theta(theta, pressure)
    u = shear * (pressure[None, :, None, None] - 30000.0) + np.zeros_like(theta)
    v = np.zeros_like(theta)

    result = plot.compute_pressure_pv(
        temperature, u, v, pressure, latitude, longitude,
    )
    f = 2.0 * plot.OMEGA * np.sin(phi)
    zeta = u[0, :, :, 0] * np.tan(phi)[None, :] / plot.EARTH_RADIUS
    expected = -plot.GRAVITY * (
        (zeta + f[None, :]) * (-alpha) + shear * beta
    ) * 1.0e6
    np.testing.assert_allclose(
        result["pv"][0, :, :, 0], expected, rtol=2.0e-3, atol=2.0e-3,
    )
    assert np.nanmax(np.abs(result["shear_u_contribution_pvu"])) > 0.01


def test_isentropic_interpolation_requires_one_adjacent_crossing() -> None:
    pressure = np.array([10000.0, 20000.0, 30000.0, 40000.0])
    profiles = np.array([
        [350.0, 340.0, 330.0, 320.0],  # one exact crossing
        [350.0, 335.0, 325.0, 315.0],  # one bracket crossing
        [320.0, 340.0, 320.0, 340.0],  # three crossings
        [350.0, 330.0, 330.0, 310.0],  # plateau
        [350.0, np.nan, 320.0, 310.0],  # no bridging across missing layer
    ])
    theta = profiles.T[None, :, None, :]
    base = np.broadcast_to(
        (pressure / 10000.0)[None, :, None, None], theta.shape,
    )
    result = plot.interpolate_to_isentrope(
        theta, {"pv": base, "u": base + 10.0, "v": -base},
        pressure, 330.0,
    )

    assert result["valid"].tolist() == [[[True, True, False, False, False]]]
    np.testing.assert_allclose(result["pressure"][0, 0, :2], [30000.0, 25000.0])
    np.testing.assert_allclose(result["pv"][0, 0, :2], [3.0, 2.5])
    assert result["crossing_count"][0, 0, 2] == 3
    assert np.isnan(result["pv"][0, 0, 2:]).all()


def test_requested_leads_must_exist_exactly() -> None:
    available = np.array([0, 6, 12, 24, 72])
    np.testing.assert_array_equal(
        plot.select_lead_indices(available, [24, 72]), [3, 4],
    )
    with pytest.raises(ValueError, match=r"Requested lead hours.*120.*Available"):
        plot.select_lead_indices(available, [24, 120])


def test_pv_colour_limit_is_positive_and_symmetric() -> None:
    limit = plot.symmetric_pv_limit([-4.1, -1.0, 0.0, 3.2])
    assert limit > 0.0
    assert [-limit, limit] == [-abs(limit), abs(limit)]
    assert plot.symmetric_pv_limit([1.0], requested=6.0) == 6.0
    with pytest.raises(ValueError, match="positive finite"):
        plot.symmetric_pv_limit([1.0], requested=0.0)


def test_compute_output_has_three_matched_sources_and_si_units() -> None:
    source = ["ERA5", "Original", "Steered"]
    time = pd.date_range("2021-05-29", periods=4, freq="6h")
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0])
    latitude = np.array([30.0, 45.0, 60.0])
    longitude = np.arange(0.0, 360.0, 45.0)
    theta_profile = 330.0 - 1.0e-3 * (pressure - 35000.0)
    shape = (3, 4, pressure.size, latitude.size, longitude.size)
    theta = np.broadcast_to(theta_profile[None, None, :, None, None], shape)
    temperature = _temperature_from_theta(theta, pressure)
    zero = np.zeros(shape)
    data = xr.Dataset(
        {
            "temperature": (("source", "time", "pressure", "latitude", "longitude"), temperature, {"units": "K"}),
            "u": (("source", "time", "pressure", "latitude", "longitude"), zero, {"units": "m s-1"}),
            "v": (("source", "time", "pressure", "latitude", "longitude"), zero, {"units": "m s-1"}),
        },
        coords={
            "source": source, "time": time, "pressure": pressure,
            "latitude": latitude, "longitude": longitude,
            "lead_hours": ("time", [0, 6, 12, 18]),
        },
        attrs={"initialization_time_utc": "2021-05-29T00:00:00"},
    )
    data.pressure.attrs["units"] = "Pa"

    result, diagnostics = plot.compute_isentropic_dataset(data, 330.0, "input.nc")

    assert result.pv.dims == ("source", "time", "latitude", "longitude")
    assert result.source.values.tolist() == source
    assert result.pv.attrs["units"] == "PVU"
    assert result.pressure.attrs["units"] == "Pa"
    np.testing.assert_allclose(result.pressure, 35000.0)
    assert diagnostics["theta_k"] == 330.0
    assert diagnostics["valid_fraction"]["ERA5"] == 1.0


def test_input_rejects_wrong_source_or_units() -> None:
    dims = ("source", "time", "pressure", "latitude", "longitude")
    shape = (3, 1, 3, 3, 4)
    data = xr.Dataset(
        {
            "temperature": (dims, np.ones(shape), {"units": "degC"}),
            "u": (dims, np.ones(shape), {"units": "m s-1"}),
            "v": (dims, np.ones(shape), {"units": "m s-1"}),
        },
        coords={
            "source": ["ERA5", "Original", "Wrong"],
            "time": [np.datetime64("2021-01-01")],
            "pressure": [20000.0, 30000.0, 40000.0],
            "latitude": [30.0, 45.0, 60.0],
            "longitude": [0.0, 90.0, 180.0, 270.0],
            "lead_hours": ("time", [0]),
        },
    )
    data.pressure.attrs["units"] = "Pa"
    with pytest.raises(ValueError, match="source coordinate"):
        plot.validate_input(data)
    data = data.assign_coords(source=["ERA5", "Original", "Steered"])
    with pytest.raises(ValueError, match="temperature units"):
        plot.validate_input(data)


def _make_batch_run(tmp_path, group: str = "blocking"):
    run_name = plot.RUN_NAMES[group]
    run = tmp_path / run_name
    run.mkdir()
    inits = ["2021-05-29", "2021-06-16"]
    gammas = [0.01, 0.05]
    (run / "run_parameters.json").write_text(json.dumps({
        "inits": inits,
        "settings": [
            {"source": f"swap,gamma={gamma:g}", "gamma": gamma, "zeroed": True}
            for gamma in gammas
        ],
        "arguments": {"init_group": group, "n_top": 10, "lifecycle": True},
    }))
    for init in inits:
        for gamma in gammas:
            path = run / "pv_fields" / init / f"gamma_{plot.gamma_tag(gamma)}" / "pv_fields.nc"
            path.parent.mkdir(parents=True)
            path.touch()
    return run, inits, gammas


def test_parser_accepts_mutually_exclusive_single_and_group_modes() -> None:
    single = plot.build_parser().parse_args(["--input", "one.nc"])
    batch = plot.build_parser().parse_args(["--init-group", "non_blocking"])
    assert single.input.name == "one.nc" and single.init_group is None
    assert batch.input is None and batch.init_group == "non_blocking"
    assert batch.lead_hours == [24, 48, 72, 96, 120, 144, 168]
    with pytest.raises(SystemExit):
        plot.build_parser().parse_args([
            "--input", "one.nc", "--init-group", "blocking",
        ])


def test_batch_group_resolves_every_event_and_gamma(tmp_path) -> None:
    run, inits, gammas = _make_batch_run(tmp_path)
    args = plot.build_parser().parse_args([
        "--init-group", "blocking", "--swap-dir", str(tmp_path),
    ])
    jobs = plot.resolve_input_jobs(args)
    assert len(jobs) == len(inits)
    assert {job["init"] for job in jobs} == set(inits)
    assert all([item["gamma"] for item in job["inputs"]] == gammas for job in jobs)
    assert all(all(item["input"].is_file() for item in job["inputs"])
               for job in jobs)
    assert all(job["output_dir"] == run / "pv_fields" / job["init"]
               for job in jobs)


def test_batch_filters_inits_gammas_and_preserves_output_hierarchy(tmp_path) -> None:
    _, _, _ = _make_batch_run(tmp_path)
    output = tmp_path / "plots"
    args = plot.build_parser().parse_args([
        "--init-group", "blocking", "--swap-dir", str(tmp_path),
        "--inits", "2021-06-16", "--gammas", "0.05",
        "--output-dir", str(output),
    ])
    jobs = plot.resolve_input_jobs(args)
    assert len(jobs) == 1
    assert jobs[0]["init"] == "2021-06-16"
    assert [item["gamma"] for item in jobs[0]["inputs"]] == [0.05]
    assert jobs[0]["output_dir"] == output / "2021-06-16"


def test_batch_reports_all_missing_exports_before_plotting(tmp_path) -> None:
    run, _, _ = _make_batch_run(tmp_path)
    missing = run / "pv_fields" / "2021-06-16" / "gamma_0p05" / "pv_fields.nc"
    missing.unlink()
    args = plot.build_parser().parse_args([
        "--init-group", "blocking", "--swap-dir", str(tmp_path),
    ])
    with pytest.raises(FileNotFoundError, match=r"Missing exported pv_fields.nc.*export_pv_fields"):
        plot.resolve_input_jobs(args)


def test_combine_gamma_results_makes_reference_style_rows() -> None:
    time = pd.date_range("2021-05-29", periods=2, freq="24h")
    latitude = [30.0, 60.0]
    longitude = [0.0, 60.0]

    def one(offset: float) -> xr.Dataset:
        shape = (3, 2, 2, 2)
        values = np.arange(np.prod(shape), dtype=float).reshape(shape) + offset
        return xr.Dataset(
            {
                "pv": (("source", "time", "latitude", "longitude"), values, {"units": "PVU"}),
                "u": (("source", "time", "latitude", "longitude"), values, {"units": "m s-1"}),
                "v": (("source", "time", "latitude", "longitude"), values, {"units": "m s-1"}),
                "pressure": (("source", "time", "latitude", "longitude"), values + 30000.0, {"units": "Pa"}),
                "valid_theta": (("source", "time", "latitude", "longitude"), np.ones(shape, dtype=np.int8)),
                "crossing_count": (("source", "time", "latitude", "longitude"), np.ones(shape, dtype=np.int16)),
            },
            coords={
                "source": ["ERA5", "Original", "Steered"], "time": time,
                "latitude": latitude, "longitude": longitude,
                "lead_hours": ("time", [24, 48]),
            },
            attrs={"theta_K": 330.0, "initialization_time_utc": "2021-05-29T00:00:00"},
        )

    first = one(0.0)
    second = one(0.0)
    second["pv"].loc[{"source": "Steered"}] += 10.0
    combined = plot.combine_gamma_results([
        {"gamma": 0.01, "data": first},
        {"gamma": 0.05, "data": second},
    ])
    assert combined.source.values.tolist() == [
        "ERA5", "Original", "gamma_0p01", "gamma_0p05",
    ]
    assert combined.row_label.values.tolist() == [
        "ERA5", "Original", "γ = 0.01", "γ = 0.05",
    ]
    np.testing.assert_allclose(
        combined.pv.sel(source="gamma_0p05"),
        second.pv.sel(source="Steered"),
    )
