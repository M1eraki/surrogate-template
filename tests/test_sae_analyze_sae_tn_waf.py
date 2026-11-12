# -*- coding: utf-8 -*-
r'''Regression tests for the 500 hPa Takaya-Nakamura WAF analysis.'''

# System modules
import argparse

# External modules
import numpy as np
import pandas as pd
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
    args = argparse.Namespace(min_wind=5.0, band_lats=[20.0, 80.0],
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
