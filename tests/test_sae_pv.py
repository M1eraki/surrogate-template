# -*- coding: utf-8 -*-
r'''Analytic contracts for the SAE isentropic-PV workflow.'''

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from evaluation.sae import pv_utils as pv


PREPARE_PATH = (
    Path(__file__).parents[1] / "evaluation" / "sae" /
    "01_prepare_inputs.py"
)
COMPUTE_PATH = (
    Path(__file__).parents[1] / "evaluation" / "sae" /
    "02_compute_pv.py"
)


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location("sae_pv_prepare", PREPARE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_compute_module():
    spec = importlib.util.spec_from_file_location("sae_pv_compute", COMPUTE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _global_grid(step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    latitude = np.arange(-80.0, 80.0 + step, step)
    longitude = np.arange(0.0, 360.0, step)
    return latitude, longitude


def _temperature_from_theta(
    theta: np.ndarray,
    pressure_pa: np.ndarray,
) -> np.ndarray:
    shape = (1, pressure_pa.size, 1, 1)
    return theta * (pressure_pa.reshape(shape) / pv.P0) ** pv.KAPPA


def test_explicit_unit_conversions_do_not_guess_from_magnitude() -> None:
    np.testing.assert_allclose(
        pv.pressure_to_pa(np.array([300.0, 500.0]), "hPa"),
        [30000.0, 50000.0],
    )
    np.testing.assert_allclose(
        pv.pressure_to_pa(np.array([30000.0, 50000.0]), "Pa"),
        [30000.0, 50000.0],
    )
    np.testing.assert_allclose(
        pv.temperature_to_k(np.array([0.0, 20.0]), "degC"),
        [273.15, 293.15],
    )
    np.testing.assert_allclose(
        pv.temperature_to_k(np.array([250.0, 280.0]), "K"),
        [250.0, 280.0],
    )
    with pytest.raises(ValueError, match="pressure units"):
        pv.pressure_to_pa(np.array([300.0]), "")
    with pytest.raises(ValueError, match="temperature units"):
        pv.temperature_to_k(np.array([250.0]), None)


def test_spherical_vorticity_of_u0_cosine_latitude() -> None:
    latitude, longitude = _global_grid()
    phi = np.deg2rad(latitude)
    u0 = 30.0
    u = np.broadcast_to(
        (u0 * np.cos(phi))[None, :, None],
        (1, latitude.size, longitude.size),
    ).copy()
    v = np.zeros_like(u)

    result = pv.spherical_vorticity(
        u, v, latitude, longitude, periodic_longitude=True,
    )[0]
    expected = 2.0 * u0 * np.sin(phi) / pv.EARTH_RADIUS
    use = (np.abs(latitude) <= 70.0) & (np.abs(latitude) >= 6.0)
    error = result[use] - expected[use, None]
    relative_rms = np.sqrt(np.nanmean(error ** 2)) / np.sqrt(
        np.nanmean(expected[use] ** 2)
    )

    assert relative_rms < 0.01


def test_resting_stable_atmosphere_has_positive_northern_pv() -> None:
    latitude, longitude = _global_grid(10.0)
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0, 60000.0])
    alpha = 1.0e-3
    theta_profile = 330.0 - alpha * (pressure - 30000.0)
    theta = np.broadcast_to(
        theta_profile[None, :, None, None],
        (1, pressure.size, latitude.size, longitude.size),
    ).copy()
    temperature = _temperature_from_theta(theta, pressure)
    u = np.zeros_like(temperature)
    v = np.zeros_like(temperature)

    result = pv.ertel_pv_pressure(
        temperature, u, v, pressure, latitude, longitude,
        periodic_longitude=True,
    )
    f = 2.0 * pv.OMEGA * np.sin(np.deg2rad(latitude))
    expected = pv.GRAVITY * f * alpha * 1.0e6

    np.testing.assert_allclose(
        result["q_pvu"][0, 1:-1, 2:-2, 0],
        np.broadcast_to(expected[2:-2],
                        result["q_pvu"][0, 1:-1, 2:-2, 0].shape),
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert np.nanmin(result["q_pvu"][:, :, latitude > 0.0]) > 0.0


def test_complete_pv_retains_vertical_shear_term() -> None:
    latitude, longitude = _global_grid()
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0, 60000.0])
    phi = np.deg2rad(latitude)
    alpha = 1.0e-3
    beta = 1.0e-5
    shear = 1.0e-3
    theta = (
        330.0
        + beta * pv.EARTH_RADIUS * phi[None, None, :, None]
        - alpha * (pressure[None, :, None, None] - 30000.0)
        + np.zeros((1, pressure.size, latitude.size, longitude.size))
    )
    temperature = _temperature_from_theta(theta, pressure)
    u = (
        shear * (pressure[None, :, None, None] - 30000.0)
        + np.zeros_like(theta)
    )
    v = np.zeros_like(theta)

    result = pv.ertel_pv_pressure(
        temperature, u, v, pressure, latitude, longitude,
        periodic_longitude=True,
    )
    zeta = (
        u * np.tan(phi)[None, None, :, None] / pv.EARTH_RADIUS
    )
    f = 2.0 * pv.OMEGA * np.sin(phi)[None, None, :, None]
    expected = -pv.GRAVITY * (
        (zeta + f) * (-alpha) + shear * beta
    ) * 1.0e6
    selection = (slice(None), slice(1, -1), slice(3, -3), slice(None))

    np.testing.assert_allclose(
        result["shear_u_term"][selection],
        shear * beta,
        rtol=2.0e-3,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        result["q_pvu"][selection], expected[selection],
        rtol=8.0e-3,
        atol=2.0e-3,
    )
    without_shear = -pv.GRAVITY * (
        (zeta + f) * (-alpha)
    ) * 1.0e6
    assert np.nanmax(np.abs(result["q_pvu"] - without_shear)) > 0.05


def test_isentropic_interpolation_handles_crossing_edge_cases() -> None:
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0])
    profiles = np.array([
        [320.0, 325.0, 335.0, 345.0],  # unique bracket
        [320.0, 330.0, 340.0, 350.0],  # exact shared-layer hit
        [320.0, 340.0, 320.0, 340.0],  # three crossings
        [310.0, 315.0, 320.0, 325.0],  # no crossing
        [320.0, 330.0, 330.0, 340.0],  # theta platform
        [320.0, np.nan, 340.0, 350.0], # do not bridge missing layer
        [335.0, 340.0, 345.0, 350.0],  # no extrapolation
    ]).T
    theta = profiles[None, :, None, :]
    base = np.broadcast_to(
        (pressure / 10000.0)[None, :, None, None], theta.shape,
    ).copy()
    base[:, :, :, 5] = np.where(
        np.isfinite(theta[:, :, :, 5]), base[:, :, :, 5], np.nan,
    )

    result = pv.interpolate_isentrope(
        theta,
        {"q": base, "u": base + 10.0, "v": base - 10.0},
        pressure,
        330.0,
    )

    assert result["valid_theta"].tolist() == [[[True, True, False,
                                                  False, False, False,
                                                  False]]]
    np.testing.assert_allclose(result["p_theta"][0, 0, :2],
                               [35000.0, 30000.0])
    np.testing.assert_allclose(result["q_theta"][0, 0, :2], [3.5, 3.0])
    assert result["crossing_count"][0, 0, 0] == 1
    assert result["crossing_count"][0, 0, 1] == 1
    assert result["crossing_count"][0, 0, 2] == 3
    assert result["crossing_count"][0, 0, 4] >= 2
    assert np.isnan(result["q_theta"][0, 0, 2:]).all()


def test_input_inspection_reports_missing_temperature_and_levels() -> None:
    prepare = _load_prepare_module()
    data = xr.Dataset(
        {
            name: (("init", "source", "time", "latitude", "longitude"),
                   np.ones((1, 2, 2, 2, 2)))
            for name in ("u300", "u500", "v300", "v500")
        },
        coords={
            "init": [np.datetime64("2020-01-01")],
            "source": ["original", "swap,gamma=0.1"],
            "time": np.array([0, 6], dtype="timedelta64[h]"),
            "valid_time": (("init", "time"), [[
                np.datetime64("2020-01-01T00"),
                np.datetime64("2020-01-01T06"),
            ]]),
            "latitude": [-10.0, 10.0],
            "longitude": [0.0, 180.0],
        },
    )
    config = {
        "layout": "split_levels",
        "variables": {
            "temperature": {},
            "u": {"300": "u300", "500": "u500"},
            "v": {"300": "v300", "500": "v500"},
        },
        "coordinates": {
            "case": "init", "source": "source", "time": "valid_time",
            "lead_time": "time", "latitude": "latitude",
            "longitude": "longitude", "pressure": "pressure",
        },
    }

    report = prepare.inspect_dataset(data, config)

    assert report["ready"] is False
    assert report["available_pressure_levels_hpa"] == [300.0, 500.0]
    assert any("temperature" in message for message in report["missing"])
    assert any("at least 3" in message for message in report["missing"])


def test_canonical_input_is_standardized_without_silent_alignment() -> None:
    prepare = _load_prepare_module()
    init = np.datetime64("2020-01-01T00")
    pressure = np.array([500.0, 300.0, 200.0])
    latitude = np.array([30.0, 0.0, -30.0])
    longitude = np.array([180.0, 0.0, 270.0, 90.0])
    times = np.array([init, init + np.timedelta64(6, "h")])
    shape = (1, 2, 2, 3, 3, 4)
    base = np.arange(np.prod(shape), dtype=float).reshape(shape)
    data = xr.Dataset(
        {
            "temperature": (("init", "source", "time", "pressure",
                             "latitude", "longitude"), 250.0 + base),
            "u": (("init", "source", "time", "pressure", "latitude",
                   "longitude"), base),
            "v": (("init", "source", "time", "pressure", "latitude",
                   "longitude"), -base),
        },
        coords={
            "init": [init], "source": ["original", "swap,gamma=0.1"],
            "time": np.array([0, 6], dtype="timedelta64[h]"),
            "valid_time": (("init", "time"), times[None, :]),
            "pressure": pressure, "latitude": latitude,
            "longitude": longitude,
        },
    )
    config = {
        "layout": "pressure_dimension",
        "variables": {"temperature": "temperature", "u": "u", "v": "v"},
        "coordinates": {
            "case": "init", "source": "source", "time": "valid_time",
            "lead_time": "time", "pressure": "pressure",
            "latitude": "latitude", "longitude": "longitude",
        },
        "units": {"temperature": "K", "u": "m s-1", "v": "m s-1",
                  "pressure": "hPa"},
    }

    result, provenance = prepare.standardize_source(
        data, config, "2020-01-01", "original", expected_step_hours=6,
    )

    assert result["temperature"].dims == (
        "time", "pressure", "latitude", "longitude",
    )
    assert result["temperature"].dtype == np.float64
    assert result["pressure"].values.tolist() == [20000.0, 30000.0, 50000.0]
    assert result["latitude"].values.tolist() == [-30.0, 0.0, 30.0]
    assert result["longitude"].values.tolist() == [0.0, 90.0, 180.0, 270.0]
    assert result["time"].values.tolist() == times.tolist()
    assert result["lead_hours"].values.tolist() == [0, 6]
    assert provenance["unit_conversions"]["pressure"]["to"] == "Pa"


def test_original_theta_selection_uses_documented_tie_break() -> None:
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0])
    latitude = np.array([40.0, 60.0, 80.0])
    longitude = np.array([0.0, 30.0, 60.0])
    theta_profile = np.array([315.0, 325.0, 335.0, 345.0])
    theta = np.broadcast_to(
        theta_profile[None, :, None, None], (2, 4, 3, 3),
    ).copy()
    field = np.ones_like(theta)

    selection = pv.select_original_isentrope(
        theta, {"q": field, "u": field, "v": field}, pressure,
        latitude, longitude, [325.0, 335.0], [0.0, 60.0, 40.0, 80.0],
    )

    assert selection["scores"] == {"325.0": 1.0, "335.0": 1.0}
    assert selection["selected_theta_k"] == 325.0


def test_compute_stage_writes_complete_pv_on_fixed_isentrope() -> None:
    compute = _load_compute_module()
    pressure = np.array([20000.0, 30000.0, 40000.0, 50000.0, 60000.0])
    latitude = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
    longitude = np.array([0.0, 90.0, 180.0, 270.0])
    theta_profile = np.array([350.0, 340.0, 330.0, 320.0, 310.0])
    theta = np.broadcast_to(
        theta_profile[None, :, None, None], (2, 5, 5, 4),
    ).copy()
    temperature = _temperature_from_theta(theta, pressure)
    zeros = np.zeros_like(temperature)
    data = xr.Dataset(
        {
            "temperature": (("time", "pressure", "latitude", "longitude"),
                            temperature),
            "u": (("time", "pressure", "latitude", "longitude"), zeros),
            "v": (("time", "pressure", "latitude", "longitude"), zeros),
        },
        coords={
            "time": np.array(["2020-01-01T00", "2020-01-01T06"],
                             dtype="datetime64[h]"),
            "lead_hours": ("time", [0, 6]),
            "pressure": pressure, "latitude": latitude,
            "longitude": longitude,
        },
    )
    for name, unit in (("temperature", "K"), ("u", "m s-1"),
                       ("v", "m s-1")):
        data[name].attrs["units"] = unit
    data["pressure"].attrs["units"] = "Pa"

    result, checks = compute.compute_isentropic_dataset(data, 330.0)

    assert set(result.data_vars) == {
        "q_theta", "u_theta", "v_theta", "p_theta", "valid_theta",
        "crossing_count",
    }
    assert result["q_theta"].dims == ("time", "latitude", "longitude")
    np.testing.assert_allclose(result["p_theta"], 40000.0)
    assert result["q_theta"].attrs["units"] == "PVU"
    assert checks["theta0_k"] == 330.0
    assert checks["valid_fraction"] == 1.0
    assert len(checks["pv_terms"]) == 3
