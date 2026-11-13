# -*- coding: utf-8 -*-
r'''Regression tests for the 500 hPa Takaya-Nakamura WAF analysis.'''

# System modules
import argparse

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_sae_tn_waf as waf
from evaluation.sae import validate_sae_dynamics as validation


def test_analysis_contract_is_500hpa_only() -> None:
    r'''Inputs, outputs and the pressure factor describe only 500 hPa.'''
    assert waf.LEVEL_HPA == 500.0
    assert waf.INPUT_FIELDS == {"z500": "z", "u500": "u", "v500": "v"}
    assert waf.OUTPUT_FILE == "tn_waf_500hpa.nc"
    assert waf.SMOOTH_FILE == "tn_waf_500hpa_smooth24h.nc"
    assert waf.REGIONAL_FILE == "tn_waf_500hpa_regional.csv"
    assert waf.CHECK_FILE == "tn_waf_500hpa_checks.json"


def _weak_wind_wave() -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    r'''A non-constant wave and a non-zero 3 m/s background wind.'''
    latitude = np.arange(20.0, 61.0, 10.0)
    longitude = np.arange(0.0, 360.0, 45.0)
    phi, lam = np.meshgrid(np.radians(latitude), np.radians(longitude),
                           indexing="ij")
    grid = {"dims": ("latitude", "longitude"),
            "coords": {"latitude": latitude, "longitude": longitude}}
    psi = xr.DataArray(1.0e7 * np.cos(2.0 * lam + phi), **grid)
    return psi, xr.full_like(psi, 3.0), xr.zeros_like(psi)


def test_nonzero_background_below_five_metres_per_second_is_not_masked(
) -> None:
    r'''Every non-zero background speed remains in the TN-WAF calculation.'''
    psi, ubar, vbar = _weak_wind_wave()

    flux = waf.tn_waf(psi, ubar, vbar)

    assert not bool(flux["weak_background_wind"].any())
    assert bool(np.isfinite(flux["waf_x"].isel(latitude=slice(1, -1))).all())


def test_reference_keeps_nonzero_background_below_five_metres_per_second(
) -> None:
    r'''The independent NumPy implementation uses the same zero-only mask.'''
    psi, ubar, vbar = _weak_wind_wave()

    fx, fy = waf.reference_waf(
        psi.values, ubar.values, vbar.values,
        psi["latitude"].values, psi["longitude"].values,
    )

    assert np.isfinite(fx[1:-1]).all()
    assert np.isfinite(fy[1:-1]).all()


def test_min_wind_cli_is_retained_only_as_zero_compatibility_option() -> None:
    r'''The default is unmasked and a positive threshold is rejected.'''
    args = waf.build_parser().parse_args([])
    assert args.min_wind == 0.0
    args.min_wind = 5.0
    with pytest.raises(ValueError, match="must be 0"):
        waf._validate_args(args)


def test_tn_waf_rejects_a_positive_legacy_threshold() -> None:
    r'''Direct callers cannot silently restore the removed weak-wind mask.'''
    psi, ubar, vbar = _weak_wind_wave()

    with pytest.raises(ValueError, match="min_wind must be 0"):
        waf.tn_waf(psi, ubar, vbar, min_wind=5.0)


def _synthetic_fields() -> tuple[xr.DataArray, xr.Dataset,
                                 argparse.Namespace]:
    r'''A non-equatorial wave, common background and analysis options.'''
    latitude = np.array([20.0, 30.0, 40.0, 50.0, 60.0])
    longitude = np.array([0.0, 90.0, 180.0, 270.0])
    sources = ["analysis", "original", "swap,gamma=0.1"]
    phi, lam = np.meshgrid(np.radians(latitude), np.radians(longitude),
                           indexing="ij")
    wave = 80.0 * np.cos(2.0 * lam + phi)
    values = np.stack([wave, wave + 5.0, 1.2 * wave + 8.0])[None, :, None]
    z500 = xr.DataArray(
        values,
        dims=("init", "source", "time", "latitude", "longitude"),
        coords={"init": pd.DatetimeIndex(["2020-01-01"]),
                "source": sources, "time": [0], "latitude": latitude,
                "longitude": longitude},
    )
    template = z500.isel(source=0, drop=True)
    background = xr.Dataset({
        "z500_clim": xr.full_like(template, 5600.0),
        "u500_clim": xr.full_like(template, 15.0),
        "v500_clim": xr.full_like(template, 5.0),
    })
    args = argparse.Namespace(min_wind=0.0, band_lats=[20.0, 80.0],
                              boundary="nan")
    return z500, background, args


def test_compute_fields_stores_pointwise_divergence_response() -> None:
    r'''The response is the difference of complete 500 hPa divergences.'''
    z500, background, args = _synthetic_fields()

    fields = waf.compute_waf_fields(z500, background, args)

    assert "z500_prime" in fields
    assert "delta_z500" in fields
    assert "delta_waf_divergence" in fields
    expected = (
        fields["waf_divergence"].sel(source="swap,gamma=0.1", drop=True)
        - fields["waf_divergence"].sel(source="original", drop=True)
    )
    xr.testing.assert_allclose(
        fields["delta_waf_divergence"].sel(source="swap,gamma=0.1", drop=True),
        expected,
    )


def test_validator_plane_wave_matches_500hpa_analysis() -> None:
    r'''The independent analytic flux uses the same 500 hPa pressure factor.'''
    latitude, longitude = validation._regular_grid(1.0)

    error = validation._plane_wave_error((latitude, longitude), 3, 2)

    assert error < 0.01
