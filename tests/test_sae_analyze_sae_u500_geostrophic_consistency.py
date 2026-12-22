# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_u500_geostrophic_consistency.py.

Covers the level check, the geostrophic wind, the band integrals of a
wind and of a height field, the band means, the agreement statistics,
the unit, grid and gradient checks, the consistency dataset at fixed
deltas and at the TM shift, and end-to-end runs on a synthetic swap run
whose U500 is the geostrophic wind of its Z500, then redrawn with
--replot.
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


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_z500() -> xr.DataArray:
    r'''Z500 falling poleward with a 60 N ridge; the steered one varies.'''
    lat = LATITUDE[:, None]
    lon = np.radians(LONGITUDE)[None, :]
    ridge = 400.0 * np.exp(-((lat - 60.0) / 10.0) ** 2)
    base = 5900.0 - 6.0 * lat + ridge + 0.0 * lon
    z = np.broadcast_to(base, (1, len(SOURCES), N_LEADS, *base.shape))
    z = np.array(z, dtype=float)
    for lead in range(N_LEADS):
        z[0, 2, lead] += 60.0 * (lead + 1) * np.sin(lon) * np.exp(
            -((lat - 55.0) / 12.0) ** 2)
    return xr.DataArray(z, dims=DIMS, coords={
        "init": [INIT], "source": list(SOURCES), "lead": np.arange(N_LEADS),
        "latitude": LATITUDE, "longitude": LONGITUDE,
    })


def _make_fields() -> xr.Dataset:
    r'''Rerun fields: Z500 and its geostrophic U500, no V500.'''
    z500 = _make_z500()
    u500 = geo.geostrophic_u(z500)
    fields = xr.Dataset({"z500": z500, "u": u500, "v": 0.0 * u500})
    fields.attrs.update({"level_hpa": 500.0, "level_label": "500 hPa",
                         "token_region": [0.0, 60.0, 35.0, 85.0]})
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


def _create_run(
        directory: pathlib.Path,
        stored: pd.DataFrame | None = None,
) -> pathlib.Path:
    r'''A swap run directory whose stored Z500 the fields reproduce.'''
    directory.mkdir(parents=True, exist_ok=True)
    _make_z500().to_dataset("source").astype(np.float32).to_netcdf(
        directory / "daily_z500.nc")
    (_stored_rows() if stored is None else stored).to_csv(
        directory / "lead_diagnostics.csv", index=False)
    (directory / "run_parameters.json").write_text(json.dumps({
        "settings": [{"source": STEERED, "gamma": 0.1, "zeroed": True}],
        "amplified": {"colour": "blue", "features": [1]},
        "zeroed": {"colour": "red", "features": [2]},
        "arguments": {**TM_SETTINGS, "init_group": "blocking", "lead": 1,
                      "n_top": 1},
    }))
    return directory


def _main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
) -> pd.DataFrame:
    r'''Run main on the synthetic run, the rollouts replaced.'''
    run_dir = _create_run(tmp_path / "run")
    monkeypatch.setattr(geo, "rollout_fields",
                        lambda *args, **kwargs: _make_fields())
    return geo.main(["--run-dir", str(run_dir), "--output-dir",
                     str(tmp_path / "out"), "--gradient-dir",
                     str(tmp_path / "gradients"), "--dpi", "30",
                     "--map-days", "1", "2", *extra])


def _make_data() -> tuple[xr.Dataset, xr.Dataset]:
    r'''Consistency dataset and TM gradients of the synthetic case.'''
    z500 = _make_z500()
    tm = argparse.Namespace(**TM_SETTINGS)
    gradients = gradient.build_dataset(z500.to_dataset("source"), [INIT],
                                       {STEERED: 0.1}, tm)
    data = geo.consistency_dataset(z500, geo.geostrophic_u(z500),
                                   gradients, [STEERED])
    return data, gradients


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestGeostrophicConsistencyFunctional:
    r'''End-to-end runs on a synthetic swap run.'''

    def test_main_writes_outputs_and_reports(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''main saves fields, dataset, statistics and every figure.'''
        table = _main(tmp_path, monkeypatch)

        output = tmp_path / "out" / "run"
        for name in (geo.FIELD_FILE, *geo.OUTPUT_NAMES.values(),
                     geo.FIGURE_NAMES["scatter"],
                     geo.FIGURE_NAMES["series"]):
            assert (output / name).is_file()
        scatter = output / geo.FIGURE_NAMES["scatter"]
        assert scatter.with_suffix(".pdf").is_file()
        case = output / "2021-06-30"
        for name in (geo.FIGURE_NAMES["southern"],
                     geo.FIGURE_NAMES["northern"],
                     geo.FIGURE_NAMES["winds"].format(gamma="0.1"),
                     geo.FIGURE_NAMES["series"]):
            assert (case / name).is_file()
        row = table[(table["quantity"] == "gradient")
                    & (table["delta"] == "tm")
                    & (table["lead_days"] == "all")
                    & (table["band"] == "southern")].iloc[0]
        assert row["pearson_r"] > 0.95
        assert row["experiment"] == "Blocking suppression"
        numerical = table[table["quantity"] == "numerical_check"]
        assert numerical["rmse"].max() < 1.0e-6
        printed = capsys.readouterr().out
        assert "TM blocking days match" in printed
        assert "Numerical check" in printed
        assert "γ = 0.1 southern (GHGS)" in printed

    def test_replot_reads_the_saved_fields(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot reads u500_fields.nc and rolls nothing out.'''
        first = _main(tmp_path, monkeypatch)

        def _refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("rolled out again")

        monkeypatch.setattr(geo, "rollout_fields", _refuse)
        # The run of the first call, not written again while it is open.
        again = geo.main(["--run-dir", str(tmp_path / "run"),
                          "--output-dir", str(tmp_path / "out"),
                          "--gradient-dir", str(tmp_path / "gradients"),
                          "--dpi", "30", "--map-days", "1", "--replot"])

        np.testing.assert_allclose(again["pearson_r"], first["pearson_r"])

    def test_scatter_of_blocking_runs_is_titled_by_initialization(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''fig4 of a blocking run is titled Blocking initialization.'''
        titles = []
        draw = geo.plot_scatter

        def _record(*args: object) -> object:
            titles.append(args[4])
            return draw(*args)

        monkeypatch.setattr(geo, "plot_scatter", _record)

        table = _main(tmp_path, monkeypatch)

        assert titles == ["Blocking initialization"]
        assert set(table["experiment"]) == {"Blocking suppression"}


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestGeostrophicConsistencyUnittest:
    r'''Geostrophy, integrals, statistics and checks.'''

    def test_geostrophic_u_of_a_uniform_westerly(self) -> None:
        r'''Z500 of a uniform 10 m/s westerly gives 10 m/s back.'''
        lat = np.arange(20.0, 81.0, 0.5)
        z = 5500.0 + (2.0 * geo.OMEGA * geo.EARTH_RADIUS_M * 10.0
                      / geo.GRAVITY) * np.cos(np.radians(lat))
        field = xr.DataArray(np.tile(z, (2, 1)).T,
                             dims=("latitude", "longitude"),
                             coords={"latitude": lat,
                                     "longitude": [0.0, 10.0]})

        wind = geo.geostrophic_u(field)

        assert wind.dims == ("latitude", "longitude")
        np.testing.assert_allclose(wind.isel(latitude=slice(1, -1)), 10.0,
                                   rtol=1e-4)

    def test_wind_integral_inverts_a_westerly_to_a_falling_height(
            self,
    ) -> None:
        r'''A westerly response lowers the gradient, as -(a/g) int f du.'''
        lat = np.arange(30.0, 91.0, 5.0)
        du = xr.DataArray(np.full(lat.size, 5.0), dims="latitude",
                          coords={"latitude": lat})

        south = float(geo.band_gradient_from_wind(du, 40.0, 60.0))
        north = float(geo.band_gradient_from_wind(du, 60.0, 80.0))

        assert south < 0.0 and north < 0.0
        exact = (2.0 * geo.OMEGA * geo.EARTH_RADIUS_M * 5.0 / geo.GRAVITY
                 * (np.cos(np.radians(80.0)) - np.cos(np.radians(60.0)))
                 / 20.0)
        assert north == pytest.approx(exact, rel=1e-6)

    def test_height_integral_returns_the_tm_gradient(self) -> None:
        r'''Z500 through its geostrophic wind returns the TM gradient.'''
        rng = np.random.default_rng(19921225)
        z = xr.DataArray(5500.0 + 100.0 * rng.normal(size=LATITUDE.size),
                         dims="latitude", coords={"latitude": LATITUDE})

        found = float(geo.band_gradient_from_height(z, 35.0, 55.0))

        ends = z.interp(latitude=[35.0, 55.0]).values
        assert found == pytest.approx((ends[1] - ends[0]) / 20.0,
                                      rel=1e-10)

    def test_band_mean_weights_by_cosine(self) -> None:
        r'''A wind rising with latitude averages below its band centre.'''
        lat = np.arange(30.0, 91.0, 5.0)
        u = xr.DataArray(lat - 50.0, dims="latitude",
                         coords={"latitude": lat})

        assert float(geo.band_mean(u, 40.0, 60.0)) < 0.0

    def test_agreement_of_a_scaled_estimate(self) -> None:
        r'''A doubled estimate: r 1, slope 2, every sign shared.'''
        x = np.array([-2.0, -1.0, 1.0, 3.0])

        stats = geo.agreement(x, 2.0 * x)

        assert stats["pearson_r"] == pytest.approx(1.0)
        assert stats["slope"] == pytest.approx(2.0)
        assert stats["sign_agreement"] == 1.0
        assert stats["rmse"] == pytest.approx(np.sqrt(np.mean(x ** 2)))
        assert stats["n"] == 4

    def test_stat_longitudes_wrap_the_meridian(self) -> None:
        r'''Sectors across 0 E are taken from either longitude range.'''
        index = geo.stat_longitudes(LONGITUDE, (-11.25, 11.25))

        np.testing.assert_allclose(LONGITUDE[index],
                                   [0.0, 5.625, 11.25, 348.75, 354.375])

    def test_dataset_takes_the_tm_shift_of_the_original(self) -> None:
        r'''The TM-shift responses equal those of build_dataset.'''
        data, gradients = _make_data()

        np.testing.assert_allclose(
            data["dgrad_z500_tm"].sel(band="southern").values,
            gradients["delta_ghgs_tm"].values, equal_nan=True,
        )
        np.testing.assert_allclose(
            data["dgrad_z500"].sel(band="northern", delta=5.0).values,
            gradients["delta_ghgn"].sel(delta=5.0).values,
        )
        assert geo.check_numerical(data) < 1.0e-6

    def test_band_mask_follows_the_shift(self) -> None:
        r'''At the TM shift the band rows move with the original's shift.'''
        data, _ = _make_data()

        mask = geo._band_mask(data, "southern", "tm")
        fixed = geo._band_mask(data, "southern", "-5")

        assert set(mask.dims) == {"init", "lead", "longitude", "latitude"}
        shift = data["tm_delta_original"].isel(init=0, lead=0, longitude=0)
        rows = LATITUDE[mask.isel(init=0, lead=0, longitude=0).values]
        south, north = geo.band_edges("southern", float(shift))
        assert rows.min() >= south and rows.max() <= north
        assert LATITUDE[fixed.values].min() > 35.0

    def test_saved_gradients_are_compared(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The same gradients pass; no file skips the comparison.'''
        _, gradients = _make_data()
        path = tmp_path / "meridional_gradients.nc"
        gradients.to_netcdf(path)

        assert geo.check_saved_gradients(gradients, path) == 0.0
        assert geo.check_saved_gradients(gradients,
                                         tmp_path / "none.nc") is None

    def test_require_level_accepts_500(self) -> None:
        r'''A state with 500 hPa passes.'''
        assert geo.require_level([300, 500.0, 850]) == 500.0

    def test_report_names_band_and_lead_correlations(self) -> None:
        r'''One line per gamma and band with the lead-day correlations.'''
        data, _ = _make_data()
        table = geo.consistency_stats(data, {STEERED: 0.1}, (0.0, 60.0))

        lines = geo.report_lines(table, {STEERED: "γ = 0.1"})

        assert len(lines) == 2
        assert lines[1].startswith("γ = 0.1 northern (GHGN)")
        assert lines[0].count("r by lead") == 1

    def test_plot_scatter_writes_png_and_vector_pdf(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The scatter is saved as PNG and as a PDF of TrueType text.'''
        data, _ = _make_data()
        path = tmp_path / geo.FIGURE_NAMES["scatter"]

        figure = geo.plot_scatter(data, {STEERED: "γ = 0.1"}, "tm",
                                  (0.0, 60.0), "Blocking suppression",
                                  path, dpi=30)

        pdf = path.with_suffix(".pdf").read_bytes()
        axis = figure.axes[0]
        geo.plt.close(figure)
        assert path.is_file()
        assert pdf.startswith(b"%PDF")
        assert b"/FontFile2" in pdf
        assert b"/Type3" not in pdf
        assert axis.xaxis.label.get_fontsize() == pytest.approx(
            geo.SCATTER_FONTS["label"])
        assert axis.get_xlabel() == (f"ΔGHGS from Z500\n"
                                     f"[{geo.GRADIENT_UNITS}]")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestGeostrophicConsistencyErrors:
    r'''Levels, units, grids, gradients and saved fields.'''

    def test_require_level_refuses_other_levels(self) -> None:
        r'''Without 500 hPa no other level stands in.'''
        with pytest.raises(ValueError, match="no other level"):
            geo.require_level([250.0, 300.0])

    def test_check_fields_rejects_geopotential(self) -> None:
        r'''Geopotential in m2 s-2 is not taken for gpm.'''
        fields = _make_fields()

        with pytest.raises(ValueError, match="geopotential"):
            geo.check_fields(fields["z500"] * 9.80665, fields["u"])

    def test_check_fields_rejects_winds_and_grids(self) -> None:
        r'''Winds beyond the limit and other grids raise ValueError.'''
        fields = _make_fields()

        with pytest.raises(ValueError, match="m s-1"):
            geo.check_fields(fields["z500"], fields["u"] * 100.0)
        shifted = fields["u"].assign_coords(
            longitude=fields["longitude"] + 1.0)
        with pytest.raises(ValueError, match="longitude"):
            geo.check_fields(fields["z500"], shifted)

    def test_saved_gradients_must_agree(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Other saved gradients raise GradientMismatch.'''
        _, gradients = _make_data()
        path = tmp_path / "meridional_gradients.nc"
        changed = gradients.copy(deep=True)
        changed["ghgs"] = changed["ghgs"] + 0.5
        changed.to_netcdf(path)

        with pytest.raises(geo.GradientMismatch, match="GHGS"):
            geo.check_saved_gradients(gradients, path)

    def test_check_numerical_catches_a_wrong_integral(self) -> None:
        r'''A numerical check off the TM gradients raises RuntimeError.'''
        data, _ = _make_data()
        data["dgrad_numerical"] = data["dgrad_numerical"] * 2.0 + 1.0

        with pytest.raises(RuntimeError, match="geostrophic"):
            geo.check_numerical(data)

    def test_main_rejects_another_tm_classification(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A blocking matrix the Z500 does not give stops the run.'''
        stored = _stored_rows()
        stored.loc[stored["source"] == "original",
                   "european_blocking_day"] = False
        run_dir = _create_run(tmp_path / "run", stored)
        monkeypatch.setattr(geo, "rollout_fields",
                            lambda *args, **kwargs: _make_fields())

        with pytest.raises(gradient.ClassificationMismatch):
            geo.main(["--run-dir", str(run_dir), "--output-dir",
                      str(tmp_path / "out")])
        assert not (tmp_path / "out").exists()

    def test_replot_needs_saved_500_hpa_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''No saved fields, or fields of another level, are refused.'''
        run_dir = _create_run(tmp_path / "run")
        argv = ["--run-dir", str(run_dir), "--replot", "--output-dir",
                str(tmp_path / "out"), "--gradient-dir",
                str(tmp_path / "none")]

        with pytest.raises(FileNotFoundError, match="--replot"):
            geo.main(argv)
        saved = tmp_path / "out" / "run"
        saved.mkdir(parents=True)
        fields = _make_fields()
        fields.attrs["level_hpa"] = 250.0
        fields.to_netcdf(saved / geo.FIELD_FILE)
        with pytest.raises(ValueError, match="not 500 hPa"):
            geo.main(argv)

    @pytest.mark.parametrize(
        "extra, match",
        [(["--dpi", "0"], "dpi"),
         (["--z500-tolerance", "-1"], "tolerance"),
         (["--hovmoller-lons", "60", "-60"], "hovmoller")],
    )
    def test_validate_args_rejects_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid resolutions, tolerances and ranges raise.'''
        with pytest.raises(ValueError, match=match):
            geo._validate_args(geo.build_parser().parse_args(extra))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestGeostrophicConsistencyEdgeCases:
    r'''Empty samples and the equator.'''

    def test_agreement_without_pairs(self) -> None:
        r'''No finite pair gives n = 0 and NaN statistics.'''
        stats = geo.agreement([np.nan, 1.0], [2.0, np.nan])

        assert stats["n"] == 0
        assert np.isnan(stats["pearson_r"]) and np.isnan(stats["rmse"])

    def test_agreement_without_spread(self) -> None:
        r'''Constant pairs have an RMSE but no correlation or slope.'''
        stats = geo.agreement([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])

        assert stats["rmse"] == pytest.approx(1.0)
        assert np.isnan(stats["pearson_r"]) and np.isnan(stats["slope"])

    def test_geostrophic_u_is_nan_near_the_equator(self) -> None:
        r'''Within GEOSTROPHIC_MIN_LAT of the equator no wind is formed.'''
        wind = geo.geostrophic_u(_make_z500())

        near = np.abs(LATITUDE) < geo.GEOSTROPHIC_MIN_LAT
        assert np.isnan(wind.sel(latitude=LATITUDE[near])).all()
        assert np.isfinite(wind.sel(latitude=LATITUDE[~near])).all()
