# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_absolute_geostrophic_residual.py.

Covers the geostrophic wind of both differencing schemes, the residual
and its change, which vanishes when the steered forecast equals the
original, the cos(latitude) region statistics, the TM-band integral
against the direct TM gradients of every state, the band statistics and
an end-to-end run on a synthetic swap run with saved 500 hPa fields.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_blocking_meridional_gradient as gradient
from evaluation.sae import analyze_sae_absolute_geostrophic_residual as res
from evaluation.sae import analyze_sae_u500_geostrophic_consistency as geo


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2021-06-30")
STEERED = "swap,gamma=0.1"
SOURCES = ("analysis", "original", STEERED)
N_LEADS = 3
TM_SETTINGS = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
               "sector_lon_min": 0.0, "sector_lon_max": 60.0,
               "min_blocked_cells": 2, "zonal_width": "cells"}
DIMS = ("init", "source", "lead", "latitude", "longitude")
# Ageostrophic westerly added to the steered U500 at 60-80 N, 0-60 E.
EXTRA_WIND = 3.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_z500() -> xr.DataArray:
    r'''Z500 falling poleward with a 60 N ridge; the steered one varies.'''
    lat = LATITUDE[:, None]
    lon = np.radians(LONGITUDE)[None, :]
    ridge = 400.0 * np.exp(-((lat - 60.0) / 10.0) ** 2)
    base = 5900.0 - 6.0 * lat + ridge + 0.0 * lon
    z = np.array(np.broadcast_to(
        base, (1, len(SOURCES), N_LEADS, *base.shape)), dtype=float)
    z[0, 0] += 5.0 * np.cos(lon)
    for lead in range(N_LEADS):
        z[0, 2, lead] += 60.0 * (lead + 1) * np.sin(lon) * np.exp(
            -((lat - 55.0) / 12.0) ** 2)
    return xr.DataArray(z, dims=DIMS, coords={
        "init": [INIT], "source": list(SOURCES), "lead": np.arange(N_LEADS),
        "latitude": LATITUDE, "longitude": LONGITUDE,
    })


def _make_fields(extra: float = EXTRA_WIND) -> xr.Dataset:
    r'''Z500 with U500 geostrophic plus a westerly in the steered north.'''
    z500 = _make_z500()
    u500 = geo.geostrophic_u(z500)
    north = ((LATITUDE[:, None] >= 60.0) & (LATITUDE[:, None] <= 80.0)
             & (LONGITUDE[None, :] <= 60.0))
    u500[0, 2] = u500[0, 2] + extra * north
    fields = xr.Dataset({"z500": z500, "u": u500, "v": 0.0 * u500})
    fields.attrs.update({"level_hpa": 500.0, "level_label": "500 hPa"})
    return fields


def _stored_rows() -> pd.DataFrame:
    r'''Lead diagnostics with the TM classification of the Z500.'''
    z500 = _make_z500()
    tm = argparse.Namespace(**TM_SETTINGS)
    rows = []
    for source in SOURCES:
        case = gradient.tm_diagnostics(z500.sel(init=INIT, source=source),
                                       INIT, tm)
        for lead in range(N_LEADS):
            rows.append({
                "init_date": INIT, "source": source, "lead_days": lead,
                "valid_date": INIT + pd.Timedelta(days=lead),
                "finite": True,
                "european_blocking_day": bool(
                    case["european_blocking_day"].sel(lead=lead)),
                "max_contiguous_blocked_cells": int(
                    case["max_contiguous_blocked_cells"].sel(lead=lead)),
                "blocking_intensity_gpm": 150.0,
            })
    return pd.DataFrame(rows)


def _create_run(tmp_path: pathlib.Path) -> pathlib.Path:
    r'''A swap run directory and its saved 500 hPa fields.'''
    directory = tmp_path / "run"
    directory.mkdir(parents=True)
    _make_z500().to_dataset("source").astype(np.float32).to_netcdf(
        directory / "daily_z500.nc")
    _stored_rows().to_csv(directory / "lead_diagnostics.csv", index=False)
    (directory / "run_parameters.json").write_text(json.dumps({
        "settings": [{"source": STEERED, "gamma": 0.1, "zeroed": True}],
        "amplified": {"colour": "blue", "features": [1]},
        "zeroed": {"colour": "red", "features": [2]},
        "arguments": {**TM_SETTINGS, "init_group": "blocking", "lead": 1,
                      "n_top": 1},
    }))
    saved = tmp_path / "fields" / "run"
    saved.mkdir(parents=True)
    _make_fields().to_netcdf(saved / geo.FIELD_FILE)
    return directory


def _main(tmp_path: pathlib.Path, *extra: str) -> pd.DataFrame:
    r'''Run main on the synthetic run.'''
    return res.main(["--run-dir", str(_create_run(tmp_path)),
                     "--fields-dir", str(tmp_path / "fields"),
                     "--output-dir", str(tmp_path / "out"), "--dpi", "30",
                     "--map-days", "1", "2", *extra])


def _residuals(fields: xr.Dataset) -> xr.Dataset:
    r'''Residual dataset of synthetic fields.'''
    return res.residual_dataset(fields["z500"], fields["u"], [STEERED])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestAbsoluteResidualFunctional:
    r'''End-to-end run on a synthetic swap run.'''

    def test_main_writes_outputs_and_reports(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''main saves the dataset, both tables and every figure.'''
        table = _main(tmp_path)

        output = tmp_path / "out" / "run"
        for name in (*res.OUTPUT_NAMES.values(), *res.FIGURE_NAMES.values()):
            assert (output / name).is_file()
        assert (output / "2021-06-30" / res.FIGURE_NAMES["maps"]).is_file()
        pooled = table[(table["init_date"] == "all")
                       & (table["scheme"] == "centered2")
                       & (table["source"] == STEERED)]
        north = pooled[pooled["region"] == "northern"]
        south = pooled[pooled["region"] == "southern"]
        assert (north["delta_rms_vs_original"] > 1.0).all()
        np.testing.assert_allclose(north["dru_mean"], EXTRA_WIND)
        assert south["delta_rms_vs_original"].abs().max() < 1.0e-9
        printed = capsys.readouterr().out
        assert "TM blocking days of the rerun Z500 match" in printed
        assert "northern TM band residual" in printed


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestAbsoluteResidualUnittest:
    r'''Schemes, residuals, regions and bands.'''

    def test_identical_steered_forecast_adds_no_residual(self) -> None:
        r'''A steered forecast equal to the original changes nothing.'''
        fields = _make_fields(extra=0.0)
        same = fields.copy(deep=True)
        same["z500"].loc[{"source": STEERED}] = fields["z500"].sel(
            source="original").values
        same["u"].loc[{"source": STEERED}] = fields["u"].sel(
            source="original").values
        data = _residuals(same)

        table = res.region_stats(data, {STEERED: 0.1}, (0.0, 60.0))
        bands = res.band_dataset(same["z500"], same["u"], [STEERED],
                                 argparse.Namespace(**TM_SETTINGS))

        staggered = res.staggered_dataset(same["z500"], same["u"],
                                          [STEERED])

        assert np.nanmax(np.abs(data["dru"].values)) == 0.0
        assert np.nanmax(np.abs(staggered["dru"].values)) == 0.0
        steered = table[table["source"] == STEERED]
        assert (steered["delta_rms_vs_original"] == 0.0).all()
        assert (steered["dru_rms"] == 0.0).all()
        assert np.nanmax(np.abs(bands["band_residual_change"].values)) == 0.0

    def test_integral_matches_direct_gradient_for_every_state(self) -> None:
        r'''ERA5, original and steered: integral equals the TM gradient.'''
        fields = _make_fields()

        bands = res.band_dataset(fields["z500"], fields["u"], [STEERED],
                                 argparse.Namespace(**TM_SETTINGS))

        assert set(bands["source"].values) == set(SOURCES)
        gap = np.abs(bands["band_grad_numerical"] - bands["band_grad_z500"])
        assert float(gap.max()) < res.NUMERICAL_TOLERANCE
        assert res.check_numerical(bands) < res.NUMERICAL_TOLERANCE

    def test_fourth_order_scheme_is_more_accurate(self) -> None:
        r'''On a 5.625 deg grid the fourth-order wind errs less.'''
        lat = LATITUDE
        exact = 20.0 * np.exp(-((lat - 50.0) / 12.0) ** 2)
        f = geo.coriolis(lat)
        # Z of a jet: dZ/dphi = -(f a / g) u, integrated on a fine grid.
        fine = np.linspace(lat[0], lat[-1], 20001)
        slope = -(geo.coriolis(fine) * geo.EARTH_RADIUS_M / geo.GRAVITY
                  * 20.0 * np.exp(-((fine - 50.0) / 12.0) ** 2))
        height = 5500.0 + np.concatenate([[0.0], np.cumsum(
            0.5 * (slope[1:] + slope[:-1]) * np.diff(np.radians(fine)))])
        z = xr.DataArray(np.interp(lat, fine, height), dims="latitude",
                         coords={"latitude": lat})
        inside = (lat > 30.0) & (lat < 75.0) & np.isfinite(f)

        second = res.geostrophic_wind(z, "centered2").values
        fourth = res.geostrophic_wind(z, "centered4").values

        assert (np.abs(fourth - exact)[inside].max()
                < np.abs(second - exact)[inside].max())

    def test_staggered_scheme_sees_two_interval_waves(self) -> None:
        r'''A Z500 wave two rows long is invisible to centred differences.

        The staggered wind sees it, at the mid latitudes.
        '''
        lat = np.arange(30.0, 81.0, 5.0)
        wave = 5500.0 + 20.0 * (-1.0) ** np.arange(lat.size)
        z = xr.DataArray(wave, dims="latitude", coords={"latitude": lat})

        centred = res.geostrophic_wind(z, "centered2").values[1:-1]
        between = res._staggered_wind(z)

        np.testing.assert_allclose(centred, 0.0, atol=1e-9)
        assert np.abs(between.values).min() > 4.0
        assert (np.sign(between.values[1:])
                == -np.sign(between.values[:-1])).all()
        np.testing.assert_allclose(between["latitude"],
                                   0.5 * (lat[:-1] + lat[1:]))

    def test_staggered_dataset_on_mid_latitudes(self) -> None:
        r'''The staggered residuals sit between rows, one scheme.'''
        fields = _make_fields()

        data = res.staggered_dataset(fields["z500"], fields["u"],
                                     [STEERED])
        table = res.region_stats(data, {STEERED: 0.1}, (0.0, 60.0))

        assert data["ru"].sizes["latitude"] == LATITUDE.size - 1
        assert data["scheme"].values.tolist() == [res.STAGGERED]
        north = table[(table["region"] == "northern")
                      & (table["source"] == STEERED)
                      & (table["init_date"] == "all")]
        assert (north["dru_mean"] > 0.0).all()

    def test_residual_is_wind_minus_own_geostrophic_wind(self) -> None:
        r'''R_u is U500 minus the u_g of the same source and scheme.'''
        fields = _make_fields()

        data = _residuals(fields)

        valid = np.abs(LATITUDE) >= geo.GEOSTROPHIC_MIN_LAT
        np.testing.assert_allclose(
            data["ru"].sel(scheme="centered2", source="original",
                           latitude=LATITUDE[valid]).values,
            0.0, atol=1e-10,
        )
        np.testing.assert_allclose(
            data["ru_minus_era5"].sel(source="analysis",
                                      latitude=LATITUDE[valid]).values,
            0.0, atol=1e-12,
        )
        assert "scheme" in data["ru"].dims

    def test_region_rms_of_a_uniform_residual(self) -> None:
        r'''A uniform residual has its value as RMS and mean anywhere.'''
        fields = _make_fields(extra=0.0)
        fields["u"] = fields["u"] * 0.0
        data = _residuals(fields)
        data["ru"] = data["ru"] * 0.0 + 2.0
        data["ru_minus_era5"] = data["ru"] * 0.0
        data["dru"] = data["dru"] * 0.0

        table = res.region_stats(data, {STEERED: 0.1}, (0.0, 60.0))

        np.testing.assert_allclose(table["rms_ru"], 2.0)
        np.testing.assert_allclose(table["mean_ru"], 2.0)
        assert set(table["region"]) == set(res.REGIONS)
        assert set(table["init_date"]) == {"2021-06-30", "all"}

    def test_region_weights_follow_cos_latitude(self) -> None:
        r'''Weights are cos(latitude) inside the region, 0 outside.'''
        weights = res.region_weights(LATITUDE, LONGITUDE, (60.0, 80.0),
                                     (0.0, 60.0))

        inside = weights.values > 0
        rows = np.flatnonzero(inside.any(axis=1))
        np.testing.assert_allclose(LATITUDE[rows],
                                   [64.6875, 70.3125, 75.9375])
        assert inside.sum(axis=1).max() == 11
        np.testing.assert_allclose(
            weights.values[rows[0], 0], np.cos(np.radians(64.6875)))

    def test_band_stats_pool_cases_and_report_changes(self) -> None:
        r'''Band statistics for every delta, with steered changes.'''
        fields = _make_fields()
        bands = res.band_dataset(fields["z500"], fields["u"], [STEERED],
                                 argparse.Namespace(**TM_SETTINGS))

        table = res.band_stats(bands, {STEERED: 0.1}, (0.0, 60.0))

        assert set(table["delta"]) == set(geo.DELTA_LABELS)
        north = table[(table["band"] == "northern")
                      & (table["source"] == STEERED)
                      & (table["delta"] == "0")]
        # A westerly lowers the U500-implied gradient: negative change.
        assert (north["change_mean"] < 0.0).all()
        assert table.loc[table["source"] == "original",
                         "change_mean"].isna().all()


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestAbsoluteResidualErrors:
    r'''Schemes, grids and missing fields.'''

    def test_unknown_scheme_is_refused(self) -> None:
        r'''Only centered2 and centered4 exist.'''
        with pytest.raises(ValueError, match="Unknown scheme"):
            res.geostrophic_wind(_make_z500(), "spectral")

    def test_fourth_order_needs_a_uniform_grid(self) -> None:
        r'''Irregular latitudes are refused by centered4.'''
        z = xr.DataArray(np.arange(6.0), dims="latitude",
                         coords={"latitude": [20, 30, 35, 50, 60, 80]})

        with pytest.raises(ValueError, match="uniformly"):
            res.geostrophic_wind(z, "centered4")

    def test_missing_fields_need_rollout(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without saved fields or --rollout, FileNotFoundError.'''
        run_dir = _create_run(tmp_path)

        with pytest.raises(FileNotFoundError, match="--rollout"):
            res.main(["--run-dir", str(run_dir), "--fields-dir",
                      str(tmp_path / "none"), "--output-dir",
                      str(tmp_path / "out")])

    @pytest.mark.parametrize("extra, match",
                             [(["--dpi", "0"], "dpi"),
                              (["--z500-tolerance", "-1"], "tolerance")])
    def test_validate_args_rejects_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid resolutions and tolerances raise.'''
        with pytest.raises(ValueError, match=match):
            res._validate_args(res.build_parser().parse_args(extra))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestAbsoluteResidualEdgeCases:
    r'''Rollout fallback and the equator.'''

    def test_rollout_fills_missing_fields(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--rollout rolls out and saves the fields when none exist.'''
        run_dir = _create_run(tmp_path)
        monkeypatch.setattr(geo, "rollout_fields",
                            lambda *args, **kwargs: _make_fields())

        res.main(["--run-dir", str(run_dir), "--fields-dir",
                  str(tmp_path / "new"), "--output-dir",
                  str(tmp_path / "out"), "--dpi", "30", "--map-days", "1",
                  "--rollout"])

        assert (tmp_path / "new" / "run" / geo.FIELD_FILE).is_file()

    def test_both_schemes_leave_the_equator_empty(self) -> None:
        r'''No geostrophic wind within GEOSTROPHIC_MIN_LAT of 0 N.'''
        for scheme in res.SCHEMES:
            wind = res.geostrophic_wind(_make_z500(), scheme)
            near = np.abs(LATITUDE) < geo.GEOSTROPHIC_MIN_LAT
            assert np.isnan(wind.sel(latitude=LATITUDE[near])).all()
