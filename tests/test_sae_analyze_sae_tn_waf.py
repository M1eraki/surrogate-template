# -*- coding: utf-8 -*-
r'''Regression tests for the 500 hPa Takaya-Nakamura WAF analysis.'''

# System modules
import argparse
import pathlib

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


def test_westerly_background_of_three_metres_per_second_is_not_masked(
) -> None:
    r'''A 3 m/s westerly background stays in the TN-WAF calculation.'''
    psi, ubar, vbar = _weak_wind_wave()

    flux = waf.tn_waf(psi, ubar, vbar)

    assert not bool(flux["invalid_background"].any())
    assert not bool(flux["weak_background_wind"].any())
    # Nested second derivatives leave two rows NaN at each end.
    assert bool(np.isfinite(flux["waf_x"].isel(latitude=slice(2, -2))).all())


def test_reference_keeps_a_westerly_background_of_three_metres() -> None:
    r'''The independent NumPy implementation uses the same mask.'''
    psi, ubar, vbar = _weak_wind_wave()

    fx, fy = waf.reference_waf(
        psi.values, ubar.values, vbar.values,
        psi["latitude"].values, psi["longitude"].values,
    )

    assert np.isfinite(fx[1:-1]).all()
    assert np.isfinite(fy[1:-1]).all()


def test_min_westerly_cli_defaults_and_sensitivity() -> None:
    r'''--min-westerly is 0, the sensitivity 0 1 3 5, -inf accepted.'''
    args = waf.build_parser().parse_args([])
    assert args.min_westerly == 0.0
    assert args.westerly_sensitivity == [0.0, 1.0, 3.0, 5.0]
    legacy = waf.build_parser().parse_args(["--min-westerly=-inf"])
    assert legacy.min_westerly == -np.inf
    waf._validate_args(legacy)


def test_easterly_and_weak_westerly_backgrounds_are_masked() -> None:
    r'''Ubar = -5 and Ubar = 0.5 with min_westerly 1 give NaN flux.'''
    psi, ubar, _ = _weak_wind_wave()
    calm = xr.zeros_like(ubar)

    easterly = waf.tn_waf(psi, xr.full_like(ubar, -5.0), calm)
    weak = waf.tn_waf(psi, xr.full_like(ubar, 0.5), calm, min_westerly=1.0)

    for flux in (easterly, weak):
        assert bool(flux["invalid_background"].all())
        assert not np.isfinite(flux["waf_x"].values).any()


def test_minus_infinity_keeps_the_zero_speed_rule_alone() -> None:
    r'''min_westerly = -inf masks M = 0 only, easterlies kept.'''
    psi, ubar, _ = _weak_wind_wave()
    calm = xr.zeros_like(ubar)

    easterly = waf.tn_waf(psi, xr.full_like(ubar, -5.0), calm,
                          min_westerly=-np.inf)
    still = waf.tn_waf(psi, calm, calm, min_westerly=-np.inf)

    assert not bool(easterly["invalid_background"].any())
    assert bool(still["invalid_background"].all())


def test_invalid_background_rule() -> None:
    r'''Invalid where M = 0 or Ubar <= min_westerly.'''
    u = np.array([-5.0, 0.0, 0.5, 3.0])

    assert waf.invalid_background(u, 0.0 * u).tolist() == [
        True, True, False, False]
    assert waf.invalid_background(u, 0.0 * u, 1.0).tolist() == [
        True, True, True, False]
    assert waf.invalid_background(u, 0.0 * u, -np.inf).tolist() == [
        False, True, False, False]


def test_deprecated_alias_has_the_same_values() -> None:
    r'''weak_background_wind equals invalid_background, marked deprecated.'''
    psi, ubar, _ = _weak_wind_wave()
    ubar = ubar.copy()
    ubar.values[2, 3] = -1.0

    flux = waf.tn_waf(psi, ubar, xr.zeros_like(ubar))

    np.testing.assert_array_equal(flux["weak_background_wind"].values,
                                  flux["invalid_background"].values)
    assert "deprecated" in flux["weak_background_wind"].attrs
    assert "Ubar <= 0" in flux["invalid_background"].attrs["long_name"]


def _synthetic_fields() -> tuple[xr.DataArray, xr.Dataset,
                                 argparse.Namespace]:
    r'''A non-equatorial wave, common background and analysis options.

    Eight longitudes: on four, wave 2 sits at the Nyquist wavenumber,
    the centred difference D1l of it is zero and so is Wx.
    '''
    latitude = np.array([20.0, 30.0, 40.0, 50.0, 60.0])
    longitude = np.arange(8) * 45.0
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


# -----------------------------------------------------------
# 500-700 hPa mean flux
# -----------------------------------------------------------

LAYER_SCALES = {500.0: 1.0, 600.0: 0.8, 700.0: 0.6}
LAYER_WINDS = {500.0: (15.0, 5.0), 600.0: (12.0, 4.0), 700.0: (9.0, -3.0)}


def _synthetic_layer(
        scales: dict[float, float] | None = None,
        winds: dict[float, tuple[float, float]] | None = None,
) -> tuple[xr.Dataset, xr.Dataset, argparse.Namespace]:
    r'''Z at 500, 600 and 700 hPa, a background per level and options.

    Z(p) and Z_clim(p) are ``scales[p]`` times those of
    ``_synthetic_fields``; each level has its own uniform wind.
    '''
    z500, background, args = _synthetic_fields()
    scales = LAYER_SCALES if scales is None else scales
    winds = LAYER_WINDS if winds is None else winds
    template = background["z500_clim"]
    data, clim = {}, {}
    for level, scale in scales.items():
        z_name, u_name, v_name = waf.level_fields(level)
        data[z_name] = scale * z500
        clim[f"{z_name}_clim"] = scale * template
        clim[f"{u_name}_clim"] = xr.full_like(template, winds[level][0])
        clim[f"{v_name}_clim"] = xr.full_like(template, winds[level][1])
    return xr.Dataset(data), xr.Dataset(clim), args


def test_level_fields_name_the_export_fields_of_a_level() -> None:
    r'''Every level has its z, u and v; 500 hPa gives INPUT_FIELDS.'''
    assert waf.level_fields(700.0) == {"z700": "z", "u700": "u",
                                       "v700": "v"}
    assert waf.level_fields(500.0) == waf.INPUT_FIELDS
    assert waf.LAYER_LEVELS_HPA == (500.0, 600.0, 700.0)
    assert waf.LAYER_OUTPUT_FILE == "tn_waf_500_700hpa.nc"


def test_layer_flux_weights_each_level_by_its_own_pressure() -> None:
    r'''Three identical levels give (0.5 + 0.6 + 0.7) / 3 / 0.5 of W500.'''
    same = {level: 1.0 for level in LAYER_SCALES}
    wind = {level: (15.0, 5.0) for level in LAYER_SCALES}
    data, background, args = _synthetic_layer(same, wind)

    flux = waf.layer_flux(data, background, args)

    single = waf.tn_waf(
        waf._streamfunction(data["z500"] - background["z500_clim"]),
        background["u500_clim"], background["v500_clim"],
    )
    for name in ("waf_x", "waf_y"):
        xr.testing.assert_allclose(flux[name], 1.2 * single[name])


def test_layer_flux_is_the_equal_weight_mean_of_the_levels() -> None:
    r'''The layer flux is the plain mean of the three level fluxes.'''
    data, background, args = _synthetic_layer()

    flux = waf.layer_flux(data, background, args)

    parts = []
    for level in waf.LAYER_LEVELS_HPA:
        z_name, u_name, v_name = waf.level_fields(level)
        psi = waf._streamfunction(data[z_name]
                                  - background[f"{z_name}_clim"])
        parts.append(waf.tn_waf(psi, background[f"{u_name}_clim"],
                                background[f"{v_name}_clim"], level))
    for name in ("waf_x", "waf_y"):
        expected = (parts[0][name] + parts[1][name] + parts[2][name]) / 3.0
        xr.testing.assert_allclose(flux[name], expected)


def test_layer_flux_is_nan_where_one_level_has_zero_wind() -> None:
    r'''M = 0 at 700 hPa alone masks the layer flux at that point.'''
    data, background, args = _synthetic_layer()
    background["u700_clim"].values[..., 2, 1] = 0.0
    background["v700_clim"].values[..., 2, 1] = 0.0

    flux = waf.layer_flux(data, background, args)

    weak = flux["weak_background_wind"]
    assert bool(weak.values[..., 2, 1].all())
    assert int(weak.sum()) == weak.values[..., 2, 1].size
    assert np.isnan(flux["waf_x"].values[..., 2, 1]).all()
    assert np.isfinite(flux["waf_x"].values[..., 2, 0]).all()


def test_layer_fields_pass_the_reference_check() -> None:
    r'''The layer mean matches the reference mean; responses are exact.'''
    data, background, args = _synthetic_layer()
    steered = "swap,gamma=0.1"

    layer = waf.compute_layer_fields(data, background, args)
    report = waf._check_layer(layer, data, background, args)

    assert set(waf.LAYER_FIELD_ATTRS) <= set(layer.data_vars)
    np.testing.assert_allclose(report["weights"], [1.0 / 3.0] * 3)
    for name in ("waf_x", "waf_y"):
        part = report["reference_same_stencils"][name]
        assert part["n_points"] > 0
        assert part["max_abs_difference_relative"] <= (
            waf.SAME_STENCIL_TOLERANCE)
    xr.testing.assert_allclose(
        layer["delta_waf_divergence"].sel(source=steered, drop=True),
        layer["waf_divergence"].sel(source=steered, drop=True)
        - layer["waf_divergence"].sel(source="original", drop=True),
    )
    xr.testing.assert_allclose(layer["z500_prime"],
                               data["z500"] - background["z500_clim"])


def test_check_layer_rejects_a_flux_off_the_equal_weight_mean() -> None:
    r'''A layer flux 1 % off the mean of the levels stops the run.'''
    data, background, args = _synthetic_layer()
    layer = waf.compute_layer_fields(data, background, args)
    layer["waf_x"] = layer["waf_x"] * 1.01

    with pytest.raises(waf.WafCheckError, match="reference fluxes"):
        waf._check_layer(layer, data, background, args)


def test_load_dynamics_names_the_missing_layer_fields(
        tmp_path: pathlib.Path,
) -> None:
    r'''An export without 600 hPa is refused, pointing to --no-layer.'''
    z500, _, _ = _synthetic_fields()
    path = tmp_path / "dynamics_6hourly.nc"
    xr.Dataset({"z500": z500, "u500": z500, "v500": z500}).to_netcdf(path)

    with pytest.raises(ValueError, match=r"lacks \['z600'\].*--no-layer"):
        waf.load_dynamics(path, [pd.Timestamp("2020-01-01")],
                          ["analysis", "original"], ["z500", "z600"])


def test_geopotential_units_are_resolved_at_500_hpa() -> None:
    r'''700 hPa heights, outside the Z500 ranges, take the 500 hPa units.'''
    selected = xr.DataArray(
        np.stack([np.full((2, 3), 5500.0), np.full((2, 3), 3000.0)]),
        dims=("level", "latitude", "longitude"),
        coords={"level": [500.0, 700.0]},
    )

    units = waf._resolve_z_units(selected, "level", "auto")

    assert units["resolved"] == "gpm"
    assert "at 500 hPa" in units["units_source"]


def test_layer_attrs_name_the_three_levels() -> None:
    r'''The layer file lists its levels and pressure factors.'''
    attrs = waf._layer_attrs({"title": "500 hPa", "pressure_level_hpa": 500.0,
                              "pressure_normalised_p": 0.5,
                              "Conventions": "CF-1.8"})

    assert "pressure_level_hpa" not in attrs
    np.testing.assert_allclose(attrs["pressure_levels_hpa"],
                               [500.0, 600.0, 700.0])
    np.testing.assert_allclose(attrs["pressure_normalised_p"],
                               [0.5, 0.6, 0.7])
    assert "equal-weight" in attrs["layer_mean"]
    assert attrs["Conventions"] == "CF-1.8"


def test_no_layer_option_defaults_to_the_layer() -> None:
    r'''The layer is computed unless --no-layer is given.'''
    assert not waf.build_parser().parse_args([]).no_layer
    assert waf.build_parser().parse_args(["--no-layer"]).no_layer


def test_layer_rejects_repeated_levels() -> None:
    r'''A layer with a repeated level is refused.'''
    data, background, args = _synthetic_layer()

    with pytest.raises(ValueError, match="distinct levels"):
        waf.layer_flux(data, background, args, (500.0, 500.0))


# -----------------------------------------------------------
# Stencils, anomaly filter and region statistics
# -----------------------------------------------------------

MODEL_LAT = -87.1875 + 5.625 * np.arange(32)
MODEL_LON = 5.625 * np.arange(64)


def _model_fields(
        **options: object,
) -> tuple[xr.Dataset, xr.Dataset, argparse.Namespace]:
    r'''Z500 of three sources on the model grid, background and options.

    A wave 3 anomaly; the steered forecast adds a wave 5 at 60 N.
    '''
    phi, lam = np.meshgrid(np.radians(MODEL_LAT), np.radians(MODEL_LON),
                           indexing="ij")
    wave = 80.0 * np.cos(phi) ** 2 * np.cos(3.0 * lam)
    extra = 30.0 * np.exp(-((MODEL_LAT[:, None] - 60.0) / 10.0) ** 2) \
        * np.cos(5.0 * lam)
    states = np.stack([wave + 2.0, wave, wave + extra]) + 5600.0
    times = pd.to_timedelta([0, 6], unit="h")
    z500 = xr.DataArray(
        np.broadcast_to(states[None, :, None], (1, 3, 2, 32, 64)).copy(),
        dims=("init", "source", "time", "latitude", "longitude"),
        coords={"init": pd.DatetimeIndex(["2021-03-17"]),
                "source": ["analysis", "original", "swap,gamma=0.1"],
                "time": times, "latitude": MODEL_LAT,
                "longitude": MODEL_LON,
                "lead_hours": ("time", [0, 6]),
                "gamma": ("source", [np.nan, np.nan, 0.1])},
    )
    template = z500.isel(source=0, drop=True).reset_coords(drop=True)
    background = xr.Dataset({
        "z500_clim": xr.full_like(template, 5600.0),
        "u500_clim": xr.full_like(template, 15.0),
        "v500_clim": xr.full_like(template, 5.0),
    })
    values = {"min_westerly": 0.0, "stencil": "nested",
              "anomaly_filter": "sh", "sh_truncation": 7, "zonal_kmax": 5,
              "band_lats": [20.0, 80.0], "boundary": "nan",
              "reliable_fraction": 0.7, "westerly_sensitivity": [0.0, 3.0],
              "stencil_sensitivity": False, "no_layer": True}
    values.update(options)
    return (xr.Dataset({"z500": z500}), background,
            argparse.Namespace(**values))


def test_nested_stencils_make_a_b_c_phase_independent() -> None:
    r'''On the model grid the nested A, B, C spread stays below 1e-9.'''
    report = waf.phase_checks("nested")

    assert report["tested"]
    assert report["largest_spread"] < waf.PHASE_TOLERANCE


def test_compact_stencils_ripple_at_wavenumber_eight() -> None:
    r'''Compact second differences leave a phase ripple of over 5 %.'''
    report = waf.phase_checks("compact", strict=False)

    assert not report["tested"]
    assert report["largest_spread_by_k"]["k8"] > 0.05
    assert report["largest_spread_by_k"]["k3"] < (
        report["largest_spread_by_k"]["k8"])


def test_self_checks_pass_and_name_the_same_reference_branch() -> None:
    r'''Nested stencils pass and are compared with the ncl branch.'''
    report = waf.self_checks()

    assert report["reference_synthetic"]["same_stencils"] == "ncl"
    assert report["phase_independence"]["nested"]["tested"]
    assert report["background_wind"]["easterly_-5_m_s-1"] == "masked"


def test_filter_checks_pass_for_the_defaults() -> None:
    r'''SH7 keeps a degree-3 field and removes degree 10; zonal is exact.'''
    report = waf.filter_checks()

    assert report["sh"]["relative_error"] < waf.SH_CHECK_TOLERANCE
    assert report["zonal"]["error"] <= waf.ZONAL_CHECK_TOLERANCE
    assert report["sh"]["backend"] in ("pyspharm", "numpy")


def test_sh_truncation_removes_a_sectoral_wave_eight() -> None:
    r'''cos^8(phi) cos(8 lambda) (n = m = 8) vanishes at N = 7.'''
    phi, lam = np.meshgrid(np.radians(MODEL_LAT), np.radians(MODEL_LON),
                           indexing="ij")
    field = np.cos(phi) ** 8 * np.cos(8.0 * lam)

    out = waf.sh_truncate(field, MODEL_LAT, 7)

    assert np.abs(out).max() < 1e-2 * np.abs(field).max()


def test_sh_truncation_keeps_missing_states_missing() -> None:
    r'''A state with a NaN stays NaN; the others are filtered.'''
    values = np.ones((2, 32, 64))
    values[1, 3, 4] = np.nan

    out = waf.sh_truncate(values, MODEL_LAT, 7)

    np.testing.assert_allclose(out[0], 1.0, atol=1e-6)
    assert np.isnan(out[1]).all()


def test_sh_truncation_rejects_a_degree_beyond_the_grid() -> None:
    r'''N must stay below the resolution of the grid.'''
    with pytest.raises(ValueError, match="SH truncation"):
        waf.sh_truncate(np.ones((32, 64)), MODEL_LAT, 40)


def test_zonal_filter_keeps_low_wavenumbers() -> None:
    r'''The zonal filter keeps 0 ... K exactly.'''
    lam = np.radians(MODEL_LON)
    values = np.cos(2.0 * lam) + np.cos(9.0 * lam)

    np.testing.assert_allclose(waf.zonal_truncate(values, 5),
                               np.cos(2.0 * lam), atol=1e-12)


def test_output_names_carry_the_filter() -> None:
    r'''sh7 and zonal5 add suffixes; none keeps the plain names.'''
    assert waf.output_names("sh", 7)["flux"] == "tn_waf_500hpa_sh7.nc"
    assert waf.output_names("sh", 7)["layer"] == "tn_waf_500_700hpa_sh7.nc"
    assert waf.output_names("none")["flux"] == waf.OUTPUT_FILE
    assert waf.output_names_for(argparse.Namespace())["regional"] == (
        waf.REGIONAL_FILE)


def test_weighted_median_takes_the_lower_median() -> None:
    r'''Weights move the median; NaN is skipped.'''
    assert waf.weighted_median(np.array([1.0, 2.0, 10.0]),
                               np.ones(3)) == 2.0
    assert waf.weighted_median(np.array([1.0, 5.0, np.nan]),
                               np.array([3.0, 1.0, 1.0])) == 1.0
    assert np.isnan(waf.weighted_median(np.array([np.nan]), np.ones(1)))


def test_weighted_median_broadcasts_a_weight_plane() -> None:
    r'''Weights of one row apply to every row of a 2-D map.'''
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    median = waf.weighted_median(values, np.array([0.0, 0.0, 1.0]))

    assert median == 3.0


def test_compute_fields_store_the_filtered_anomaly_and_settings() -> None:
    r'''z500_prime stays raw; psi comes from the filtered anomaly.'''
    data, background, args = _model_fields()

    fields = waf.compute_waf_fields(data["z500"], background, args)

    raw = data["z500"] - background["z500_clim"]
    xr.testing.assert_allclose(fields["z500_prime"], raw)
    assert not np.allclose(fields["z500_prime_filtered"].values, raw.values)
    assert fields.attrs["anomaly_filter"] == "sh7"
    assert fields.attrs["stencil"] == "nested"


def test_regional_table_has_medians_shares_and_drift() -> None:
    r'''New columns: medians, mask shares, drift on the original only.'''
    data, background, args = _model_fields()
    fields = waf.compute_waf_fields(data["z500"], background, args)

    table = waf.regional_table(fields)

    for column in ("median_waf_x", "delta_median_waf_convergence",
                   "area_fraction_speed_below_3",
                   "area_fraction_invalid_background", "mean_drift_z500",
                   "min_westerly", "anomaly_filter", "stencil"):
        assert column in table.columns
    original = table[table["source"] == "original"]
    others = table[table["source"] != "original"]
    np.testing.assert_allclose(original["mean_drift_z500"], -2.0)
    assert others["mean_drift_z500"].isna().all()
    np.testing.assert_allclose(table["area_fraction_speed_below_3"], 0.0)
    assert set(table["anomaly_filter"]) == {"sh7"}


def test_sensitivity_and_settings_comparison_tables() -> None:
    r'''One row per threshold, filter, region and gamma; two settings.'''
    data, background, args = _model_fields()

    sensitivity = waf.sensitivity_table(data, background, args)
    comparison = waf.settings_comparison(data, background, args)

    assert len(sensitivity) == 2 * 2 * len(waf.REGIONS)
    assert set(sensitivity["anomaly_filter"]) == {"none", "sh7"}
    for column in ("mean_delta_waf_x", "median_delta_waf_y",
                   "count_delta_waf_convergence"):
        assert column in sensitivity.columns
    assert set(comparison["setting"]) == set(waf.SETTINGS)
    previous = comparison[comparison["setting"] == "previous"]
    assert set(previous["stencil"]) == {"compact"}
