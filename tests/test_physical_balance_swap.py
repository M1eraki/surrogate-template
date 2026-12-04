# -*- coding: utf-8 -*-
r'''Tests for evaluation/physical_balance/analyze_swap_balance.py and
plot_swap_balance.py.

A synthetic multi-level export of one case holds ERA5, the original and
one steered forecast.  All are isothermal (T = 250 K, q = 0), with a
horizontal geopotential pattern and its geostrophic wind.  The steered
forecast is warmer by DELTA_T from lead 6 h on, Z unchanged.  One
region cell has a surface pressure of 840 hPa.  The run lookup is
monkeypatched; the export, surface pressure and ERA5 reference are
files.
'''

# System modules
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.physical_balance import analyze_era5_geostrophic_balance \
    as geostrophic
from evaluation.physical_balance import analyze_swap_balance as swap
from evaluation.physical_balance import common
from evaluation.physical_balance import physics
from evaluation.physical_balance import plot_swap_balance as plot


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
PRESSURE = np.array([300.0, 400.0, 500.0, 600.0, 700.0, 850.0])
INIT = pd.Timestamp("2020-01-17")
N_STATES = 8
LEAD = pd.to_timedelta(np.arange(N_STATES) * 6, unit="h")
STEERED = "swap,gamma=0.1"
SOURCES = [swap.ANALYSIS, swap.ORIGINAL, STEERED]
T0 = 250.0
U0 = 10.0
WAVE = 2.0e3
DELTA_T = 2.0
HIGH_ROW, HIGH_COL = 24, 4


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _pattern() -> np.ndarray:
    r'''Horizontal geopotential pattern (latitude, longitude), m2 s-2.'''
    phi = np.deg2rad(LATITUDE)[:, None]
    lam = np.deg2rad(LONGITUDE)[None, :]
    return (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0 * np.cos(phi)
            + WAVE * np.cos(phi) ** 2 * np.sin(2.0 * lam))


def _make_export(
        delta_t: float = DELTA_T,
        lead_zero_offset: float = 0.0,
        drop: tuple[str, ...] = (),
) -> xr.Dataset:
    r'''The export of one case; the steered T is warmer from lead 6 h.'''
    vertical = -physics.R_DRY * T0 * np.log(PRESSURE / 1000.0)
    height = (vertical[:, None, None] + _pattern()[None]) / physics.G0
    u_g, v_g = physics.geostrophic_wind(_pattern(), LATITUDE, LONGITUDE)
    shape = (1, len(SOURCES), N_STATES, PRESSURE.size, LATITUDE.size,
             LONGITUDE.size)
    temperature = np.full(shape, T0)
    temperature[0, 2, 1:] += delta_t
    temperature[0, 2, 0] += lead_zero_offset
    dims = ("init", "source", "time", "pressure", "latitude", "longitude")
    data = xr.Dataset(
        {"z": (dims, np.broadcast_to(height, shape).astype(np.float32)),
         "temperature": (dims, temperature.astype(np.float32)),
         "q": (dims, np.zeros(shape, dtype=np.float32)),
         "u": (dims, np.broadcast_to(np.nan_to_num(u_g),
                                     shape).astype(np.float32)),
         "v": (dims, np.broadcast_to(np.nan_to_num(v_g),
                                     shape).astype(np.float32))},
        coords={"init": [INIT], "source": np.array(SOURCES, dtype=str),
                "time": LEAD, "lead_hours": ("time", np.arange(N_STATES)
                                             * 6),
                "valid_time": (("init", "time"),
                               (INIT + LEAD).values[None, :]),
                "pressure": PRESSURE, "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "gamma": ("source", [np.nan, np.nan, 0.1])},
    )
    return data.drop_vars(list(drop))


def _write_export(tmp_path: pathlib.Path, export: xr.Dataset | None
                  ) -> pathlib.Path:
    r'''A run directory holding the export (none for ``None``).'''
    run_dir = tmp_path / "run"
    path = run_dir / "sae_dynamics" / "pv_multilevel_6hourly.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    if export is not None:
        export.to_netcdf(path)
    return run_dir


def _write_surface(tmp_path: pathlib.Path) -> pathlib.Path:
    r'''ERA5 surface pressure at the valid times, 840 hPa at one cell.'''
    times = INIT + LEAD
    values = np.full((times.size, LONGITUDE.size, LATITUDE.size),
                     101000.0, dtype=np.float32)
    values[:, HIGH_COL, HIGH_ROW] = 84000.0
    path = tmp_path / "sp.nc"
    xr.Dataset(
        {"surface_pressure": (("time", "longitude", "latitude"), values,
                              {"units": "Pa"})},
        coords={"time": times, "longitude": LONGITUDE,
                "latitude": LATITUDE},
    ).to_netcdf(path)
    return path


def _write_reference(
        tmp_path: pathlib.Path,
        region: list[float] = list(common.DEFAULT_REGION),
) -> pathlib.Path:
    r'''ERA5 reference metrics: January small, July large.'''
    directory = tmp_path / "reference"
    directory.mkdir()
    times = list(pd.date_range("2020-01-05", periods=4, freq="6h")) \
        + list(pd.date_range("2020-07-05", periods=4, freq="6h"))
    values = [1.0] * 4 + [100.0] * 4
    hydro = pd.DataFrame([
        {"time": time, "layer": layer, "tv_mode": "virtual", "rmse": value,
         "bias": value, "mae": value, "p95": value,
         "relative_rmse_pct": value}
        for layer in ("850-500", "700-300")
        for time, value in zip(times, values)])
    geo = pd.DataFrame([
        {"time": time, "level_hpa": level, "rmse_g": value,
         "relative_g": value, "corr_u": value, "corr_v": value,
         "ageo_p95": value, "rmse_u": value, "rmse_v": value,
         "rms_u": 100.0, "rms_v": 100.0}
        for level in (500.0, 300.0, 850.0)
        for time, value in zip(times, values)])
    hydro.to_csv(directory / "era5_hydrostatic_metrics.csv", index=False)
    geo.to_csv(directory / "era5_geostrophic_metrics.csv", index=False)
    (directory / "era5_hydrostatic_run_parameters.json").write_text(
        json.dumps({"arguments": {"region": region}}))
    return directory


def _serve_run(monkeypatch: pytest.MonkeyPatch,
               run_dir: pathlib.Path,
               sources: dict[str, float] | None = None) -> None:
    r'''Replace the run lookup by one case and its steered gammas.'''
    steered = {STEERED: 0.1} if sources is None else sources

    def _resolve(args: object) -> dict:
        return {"run_dir": run_dir, "inits": [INIT],
                "sources": steered, "init_group": "blocking",
                "output_dir": pathlib.Path(args.output_dir) / run_dir.name}

    monkeypatch.setattr(swap.wave_common, "resolve_run", _resolve)


def _args(tmp_path: pathlib.Path, reference: pathlib.Path,
          *extra: str) -> list[str]:
    r'''Command line on the synthetic files.'''
    return ["--surface-pressure", str(tmp_path / "sp.nc"),
            "--reference-dir", str(reference),
            "--output-dir", str(tmp_path / "out"), "--map-days", "1",
            "--ageo-days", "1", "--dpi", "30", *extra]


def _run(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
         export: xr.Dataset | None, *extra: str,
         region: list[float] = list(common.DEFAULT_REGION)
         ) -> pathlib.Path:
    r'''Write every input and run the analysis.'''
    run_dir = _write_export(tmp_path, export)
    _write_surface(tmp_path)
    reference = _write_reference(tmp_path, region)
    _serve_run(monkeypatch, run_dir)
    return swap.main(_args(tmp_path, reference, *extra))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwapBalanceFunctional:
    r'''The analysis end to end on the synthetic export.'''

    def test_main_measures_every_source(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Balanced ERA5 and original; the steered E_H of dT.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        hydro = pd.read_csv(out / swap.HYDRO_FILE, dtype={"target": str})
        geo = pd.read_csv(out / swap.GEO_FILE, dtype={"target": str})
        assert len(hydro) == len(SOURCES) * N_STATES * 2
        assert len(geo) == len(SOURCES) * N_STATES * 3
        rows = hydro[hydro["target"] == "850-500"]
        assert rows[rows["source"] != STEERED]["rmse"].max() < 0.02
        later = rows[(rows["source"] == STEERED) & (rows["lead_hours"] > 0)]
        expected = (-physics.R_DRY / physics.G0 * DELTA_T
                    * np.log(850.0 / 500.0))
        np.testing.assert_allclose(later["bias"], expected, rtol=1e-3)
        assert rows[rows["lead_hours"] == 0.0]["rmse"].nunique() == 1
        assert (rows["n_valid"] == 98).all()
        at_500 = geo[geo["target"] == "500"]
        assert (at_500["relative_g"] < 1e-4).all()
        assert (at_500["corr_u"] > 0.999).all()
        for name in (swap.SUMMARY_FILE, swap.BACKGROUND_FILE,
                     swap.MAPS_FILE, swap.PARAMETERS_FILE):
            assert (out / name).is_file()
        summary = pd.read_csv(out / swap.SUMMARY_FILE,
                              dtype={"target": str})
        shift = summary[(summary["comparison"] == f"{STEERED} - original")
                        & (summary["metric"] == "bias")
                        & (summary["target"] == "850-500")
                        & (summary["lead_hours"] == 6.0)]
        assert shift["mean"].iloc[0] == pytest.approx(expected, rel=1e-3)

    def test_maps_hold_the_lead_days_on_the_map_region(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Daily means of E_H, |V_a| and Z500 on 80 W-80 E, 20-85 N.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        with xr.open_dataset(out / swap.MAPS_FILE) as stored:
            maps = stored.load()

        assert maps["E_H"].dims == ("init", "source", "lead_day",
                                    "latitude", "longitude")
        assert maps["lead_day"].values.tolist() == [1]
        assert maps.sizes["longitude"] == 29
        steered = maps["E_H"].sel(source=STEERED).values
        assert float(np.nanmean(steered)) == pytest.approx(
            -physics.R_DRY / physics.G0 * DELTA_T * np.log(850.0 / 500.0),
            rel=1e-3)

    def test_ageostrophic_maps_use_each_forecast_own_heights(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A steered Z pattern 10 % stronger, same U: U_a = -0.1 U_g.'''
        export = _make_export()
        vertical = -physics.R_DRY * T0 * np.log(PRESSURE / 1000.0)
        heights = export["z"].values.copy()
        heights[0, 2, 1:] = (vertical[:, None, None]
                             + 1.1 * _pattern()[None]) / physics.G0
        export["z"] = (export["z"].dims, heights)

        out = _run(tmp_path, monkeypatch, export)

        with xr.open_dataset(out / swap.AGEO_FILE) as stored:
            ageo = stored.load()
        u_g, _ = physics.geostrophic_wind(_pattern(), LATITUDE, LONGITUDE)
        expected = xr.DataArray(
            -0.1 * u_g, dims=("latitude", "longitude"),
            coords={"latitude": LATITUDE, "longitude": LONGITUDE},
        ).sel(latitude=ageo["latitude"].values,
              longitude=np.mod(ageo["longitude"].values, 360.0),
              method="nearest")
        assert ageo["U_a"].dims == ("init", "source", "lead_day",
                                    "latitude", "longitude")
        assert ageo["lead_day"].values.tolist() == [1]
        assert ageo["source"].values.tolist() == SOURCES
        steered = ageo["U_a"].sel(source=STEERED, lead_day=1).isel(init=0)
        np.testing.assert_allclose(steered.values, expected.values,
                                   atol=1e-3)
        assert np.abs(expected.values).max() > 0.5
        original = ageo["U_a"].sel(source=swap.ORIGINAL).values
        assert np.nanmax(np.abs(original)) < 1e-3
        parameters = json.loads((out / swap.PARAMETERS_FILE).read_text())
        assert parameters["ageo_days"] == [1]

    def test_background_takes_the_season_of_the_case(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A January case takes the January rows, not July.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        background = pd.read_csv(out / swap.BACKGROUND_FILE,
                                 dtype={"target": str})

        assert set(background["group"]) == {"DJF", swap.EVENT_GROUP}
        rows = background[(background["group"] == "DJF")
                          & (background["target"] == "850-500")
                          & (background["metric"] == "rmse")]
        assert rows["p95"].iloc[0] == 1.0
        assert rows["n_times"].iloc[0] == 4
        daily = background[(background["group"] == "DJF")
                           & (background["target"] == "850-500")
                           & (background["metric"] == swap.RELATIVE_METRIC)]
        assert daily["p50"].iloc[0] == pytest.approx(1.0)
        assert daily["n_times"].iloc[0] == 1
        zonal = background[(background["group"] == "DJF")
                           & (background["target"] == "500")
                           & (background["metric"] == "relative_u_pct")]
        assert zonal["p50"].iloc[0] == pytest.approx(1.0)

    def test_daily_relative_error_of_the_steered_forecast(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A warmer steered column is dT / T0 of the thickness, daily.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        daily = pd.read_csv(out / swap.DAILY_FILE, dtype={"target": str})

        assert len(daily) == len(SOURCES) * 2 * (2 + 3 + 3)
        winds = daily[daily["metric"].isin(["relative_u_pct",
                                            "relative_v_pct"])
                      & (daily["target"] == "500")]
        assert len(winds) == len(SOURCES) * 2 * 2
        assert (winds["value"] < 0.01).all()
        steered = daily[(daily["kind"] == "hydrostatic")
                        & (daily["target"] == "850-500")
                        & (daily["source"] == STEERED)]
        values = steered.set_index("lead_day")["value"]
        share = 100.0 * DELTA_T / T0
        assert values[1] == pytest.approx(share, rel=1e-3)
        assert values[0] == pytest.approx(share * np.sqrt(0.75), rel=1e-3)
        assert (steered["n_times"] == 4).all()

    def test_plausible_only_leaves_the_implausible_column_out(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A 369 K column: out of E_H, and of U_g with its 4 neighbours.'''
        export = _make_export()
        temperature = export["temperature"].values.copy()
        temperature[0, 2, 1:, 3, 26, 6] = 369.0
        export["temperature"] = (export["temperature"].dims, temperature)

        out = _run(tmp_path, monkeypatch, export, "--plausible-only")

        hydro = pd.read_csv(out / swap.HYDRO_FILE, dtype={"target": str})
        geo = pd.read_csv(out / swap.GEO_FILE, dtype={"target": str})

        def _later(table: pd.DataFrame, target: str,
                   source: str) -> pd.Series:
            return table[(table["target"] == target)
                         & (table["source"] == source)
                         & (table["lead_hours"] > 0)]["n_valid"]

        assert (_later(hydro, "850-500", STEERED) == 97).all()
        assert (_later(hydro, "850-500", swap.ANALYSIS) == 98).all()
        assert (_later(geo, "500", STEERED) == 94).all()
        assert (_later(geo, "500", swap.ORIGINAL) == 99).all()
        left_out = pd.read_csv(out / swap.EXCLUDED_FILE)
        steered = left_out[(left_out["source"] == STEERED)
                           & (left_out["lead_hours"] > 0)]
        assert (steered["n_excluded_region"] == 1).all()
        assert left_out[left_out["source"] != STEERED]["n_excluded"].sum() \
            == 0
        parameters = json.loads((out / swap.PARAMETERS_FILE).read_text())
        assert parameters["plausible_only"]

    def test_daily_mean_checks_the_mean_state_of_each_day(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--daily-mean: one state per day; day 0 holds 3/4 of the dT.'''
        with pytest.warns(UserWarning, match="daily-mean"):
            out = _run(tmp_path, monkeypatch, _make_export(),
                       "--daily-mean")

        hydro = pd.read_csv(out / swap.HYDRO_FILE, dtype={"target": str})
        bias = hydro[(hydro["target"] == "850-500")
                     & (hydro["source"] == STEERED)].set_index(
            "lead_hours")["bias"]
        expected = (-physics.R_DRY / physics.G0 * DELTA_T
                    * np.log(850.0 / 500.0))
        assert bias.index.tolist() == [0.0, 24.0]
        assert bias[24.0] == pytest.approx(expected, rel=1e-3)
        assert bias[0.0] == pytest.approx(0.75 * expected, rel=1e-3)
        assert len(hydro) == len(SOURCES) * 2 * 2
        parameters = json.loads((out / swap.PARAMETERS_FILE).read_text())
        assert parameters["daily_mean"]

    def test_reference_of_another_region_is_left_out(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A reference of another region draws no band, with a warning.'''
        with pytest.warns(UserWarning, match="background band"):
            out = _run(tmp_path, monkeypatch, _make_export(),
                       region=[0.0, 60.0, 40.0, 80.0])

        assert pd.read_csv(out / swap.BACKGROUND_FILE).empty

    def test_global_option_covers_the_globe(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--global: every cell, geostrophy poleward of 20, global maps.'''
        with pytest.warns(UserWarning, match="background band"):
            out = _run(tmp_path, monkeypatch, _make_export(), "--global")

        hydro = pd.read_csv(out / swap.HYDRO_FILE, dtype={"target": str})
        geo = pd.read_csv(out / swap.GEO_FILE, dtype={"target": str})
        layer = hydro[hydro["target"] == "850-500"]
        assert (layer["n_valid"] == LATITUDE.size * LONGITUDE.size - 1).all()
        assert (geo[geo["target"] == "500"]["relative_g"] < 1e-4).all()
        with xr.open_dataset(out / swap.MAPS_FILE) as stored:
            assert stored.sizes["longitude"] == LONGITUDE.size
            assert stored.sizes["latitude"] == LATITUDE.size
        parameters = json.loads((out / swap.PARAMETERS_FILE).read_text())
        assert parameters["domain"] == "global"
        assert parameters["equator_band"] == swap.GLOBAL_EQUATOR_BAND
        assert (out / plot.EVENT_DIR / plot.GEO_MAPS_FILE).is_file()

    def test_reference_of_another_equator_band_is_left_out(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A global reference of the 10 degree band draws no band.'''
        with pytest.warns(UserWarning, match="equator-band 20"):
            out = _run(tmp_path, monkeypatch, _make_export(), "--global",
                       region=list(swap.GLOBAL_REGION))

        assert pd.read_csv(out / swap.BACKGROUND_FILE).empty


class TestSwapPlotFunctional:
    r'''Figures of a case and of the event mean.'''

    def test_figures_are_written(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Series and the three map figures, per case and mean.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        for directory in (out / "2020-01-17", out / plot.EVENT_DIR):
            for name in (plot.SERIES_FILE, plot.RELATIVE_FILE,
                         plot.HYDRO_MAPS_FILE, plot.GEO_MAPS_FILE,
                         plot.AGEO_MAPS_FILE):
                assert (directory / name).is_file()

    def test_redraw_from_the_outputs(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The plot CLI redraws a finished run with the gamma asked.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        written = plot.main([str(out), "--gamma", "0.1", "--dpi", "30"])

        assert len(written) == 10
        assert all(path.is_file() for path in written)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwapBalanceUnittest:
    r'''Fields, lead days, names and the summary.'''

    def test_source_fields_follow_the_balance_functions(self) -> None:
        r'''Renamed fields on (time, level, lat, lon), valid times.'''
        fields = swap.source_fields(_make_export(), INIT, swap.ORIGINAL)

        assert set(fields.data_vars) == {"geopotential", "temperature",
                                         "specific_humidity", "u", "v"}
        assert fields["geopotential"].dims == ("time", "level",
                                               "latitude", "longitude")
        assert pd.Timestamp(fields["time"].values[1]) == INIT \
            + pd.Timedelta(hours=6)

    def test_daily_means_take_the_states_of_the_day(self) -> None:
        r'''Lead day 1 averages the states at 24 to 42 h.'''
        field = xr.DataArray(
            np.arange(8.0)[:, None, None] * np.ones((8, 1, 1)),
            dims=("time", "latitude", "longitude"),
            coords={"latitude": [50.0], "longitude": [0.0]})

        daily = swap.daily_means(field, np.arange(8) * 6.0, [1])

        assert daily.values.ravel().tolist() == [5.5]

    def test_season_and_target_names(self) -> None:
        r'''Seasons by month; levels written without decimals.'''
        assert swap.season_of(pd.Timestamp("2021-05-29")) == "MAM"
        assert swap.season_of(pd.Timestamp("2020-12-01")) == "DJF"
        assert swap.target_name(500.0) == "500"
        assert swap.target_name("850-500") == "850-500"

    def test_lead_summary_differences(self) -> None:
        r'''original - ERA5 and steered - original, mean over cases.'''
        base = {"init_date": "2020-01-17", "lead_hours": 6.0}
        hydro = pd.DataFrame([
            {**base, "source": source, "target": "850-500", "rmse": value,
             "bias": 0.0, "mae": 0.0, "p95": 0.0}
            for source, value in zip(SOURCES, [1.0, 3.0, 4.0])])
        geo = pd.DataFrame([
            {**base, "source": source, "target": "500", "rmse_g": value,
             "relative_g": 0.0, "corr_u": 1.0, "corr_v": 1.0,
             "ageo_p95": 0.0}
            for source, value in zip(SOURCES, [2.0, 2.5, 2.5])])

        summary = swap.lead_summary(hydro, geo, [STEERED])

        def _mean(comparison: str, metric: str) -> float:
            row = summary[(summary["comparison"] == comparison)
                          & (summary["metric"] == metric)]
            return float(row["mean"].iloc[0])

        assert _mean("original - ERA5", "rmse") == 2.0
        assert _mean(f"{STEERED} - original", "rmse") == 1.0
        assert _mean("original - ERA5", "rmse_g") == 0.5

    def test_daily_relative_pools_the_states_of_a_day(self) -> None:
        r'''100 sqrt(sum e^2 / sum r^2) per day; NaN gamma groups kept.'''
        table = pd.DataFrame({"source": ["a"] * 3, "gamma": [np.nan] * 3,
                              "lead_day": [0, 0, 1],
                              "rmse": [3.0, 4.0, 1.0],
                              "rms_field": [100.0, 100.0, 50.0]})

        daily = swap.daily_relative(table, "rmse",
                                    ["source", "gamma", "lead_day"])

        np.testing.assert_allclose(daily["value"],
                                   [100.0 * np.sqrt(25.0 / 2.0e4), 2.0])
        assert daily["n_times"].tolist() == [2, 1]

    def test_domain_fills_the_unset_options(self) -> None:
        r'''Europe by default; --global fills the rest, flags win.'''
        europe = swap.build_parser().parse_args(["--surface-pressure", "s"])
        world = swap.build_parser().parse_args(
            ["--surface-pressure", "s", "--global", "--equator-band", "15"])

        assert swap.apply_domain(europe) == "europe"
        assert europe.region == list(common.DEFAULT_REGION)
        assert europe.equator_band == physics.EQUATOR_BAND_DEG
        assert swap.apply_domain(world) == "global"
        assert world.map_region == list(swap.GLOBAL_MAP_REGION)
        assert world.equator_band == 15.0
        assert world.output_dir == swap.GLOBAL_OUTPUT_DIR

    def test_plausible_only_writes_to_its_own_directory(self) -> None:
        r'''_plausible after the default directory; an explicit one kept.'''
        parser = swap.build_parser()
        europe = parser.parse_args(["--surface-pressure", "s",
                                    "--plausible-only"])
        world = parser.parse_args(["--surface-pressure", "s",
                                   "--plausible-only", "--global"])
        mine = parser.parse_args(["--surface-pressure", "s",
                                  "--plausible-only", "--output-dir", "x"])

        for args in (europe, world, mine):
            swap.apply_domain(args)

        assert europe.output_dir.name == "swap_plausible"
        assert world.output_dir.name == "swap_global_plausible"
        assert mine.output_dir == pathlib.Path("x")

    def test_daily_mean_uses_its_own_directories(self) -> None:
        r'''_daily results and an _daily ERA5 reference by default.'''
        args = swap.build_parser().parse_args(
            ["--surface-pressure", "s", "--daily-mean", "--plausible-only"])

        swap.apply_domain(args)

        assert args.output_dir.name == "swap_daily_plausible"
        assert args.reference_dir.name == "era5_reference_daily"

    def test_lead_day_reduce_and_all(self) -> None:
        r'''Mean or minimum of the 4 states of a day; a mask held all day.'''
        data = xr.DataArray(np.arange(8.0), dims="time",
                            coords={"time": INIT + LEAD})

        mean = swap.lead_day_reduce(data, INIT)
        low = swap.lead_day_reduce(data, INIT, "min")
        flags = swap.lead_day_all(np.arange(8) != 5, np.arange(8) * 6.0)

        assert mean.values.tolist() == [1.5, 5.5]
        assert low.values.tolist() == [0.0, 4.0]
        assert pd.Timestamp(mean["time"].values[1]) == INIT \
            + pd.Timedelta(days=1)
        assert flags.tolist() == [True, False]

    def test_plausible_columns_drop_the_implausible_one(self) -> None:
        r'''One T of 369 K at 600 hPa drops that column at that time.'''
        fields = swap.source_fields(_make_export(), INIT, STEERED)
        temperature = fields["temperature"].values.copy()
        temperature[1, 3, 26, 6] = 369.0
        fields["temperature"] = (fields["temperature"].dims, temperature)

        usable = swap.plausible_columns(
            fields, swap.used_levels(fields["level"].values))

        assert usable.shape == (N_STATES, LATITUDE.size, LONGITUDE.size)
        assert not usable[1, 26, 6]
        assert usable.sum() == usable.size - 1

    def test_equator_band_masks_the_tropics(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Cells within the band are invalid, their wind left out too.'''
        fields = swap.source_fields(_make_export(), INIT, swap.ORIGINAL)
        surface = common.load_surface_pressure(_write_surface(tmp_path),
                                               INIT + LEAD)

        data = geostrophic.compute_geostrophic(
            fields.sel(level=[500.0]), surface, swap.GLOBAL_REGION, "gpm",
            equator_band=20.0)

        latitude = data["latitude"].values
        valid = data["valid"].isel(time=0, level=0).values
        wind = data["U"].isel(time=0, level=0).values
        tropics = np.abs(latitude) < 20.0
        assert not valid[tropics].any()
        assert np.isnan(wind[tropics]).all()
        assert valid[np.isclose(latitude, 25.3125)].all()


class TestSwapPlotUnittest:
    r'''Choice of the steered source and the long metric table.'''

    def test_steered_choice_defaults_to_the_largest_gamma(self) -> None:
        r'''The largest gamma, or the one asked.'''
        gammas = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}

        assert plot.choose_steered(gammas) == "swap,gamma=0.1"
        assert plot.choose_steered(gammas, 0.01) == "swap,gamma=0.01"

    def test_ageostrophic_rows_start_with_the_original(self) -> None:
        r'''The original first, then every gamma in run order; no ERA5.'''
        order = [swap.ANALYSIS, swap.ORIGINAL, "swap,gamma=0.01",
                 "swap,gamma=0.1"]

        assert plot.ageostrophic_rows(order) == order[1:]

    def test_series_panels_draw_e_h_rmse_and_rmse_g_only(self) -> None:
        r'''E_H RMSE at 850-500 and RMSE_G at 500 hPa, then the legend.'''
        panels = {(target, metrics)
                  for _, target, metrics, _ in plot.SERIES_PANELS}

        assert panels == {("850-500", ("rmse",)), ("500", ("rmse_g",))}
        assert len(plot.SERIES_CELLS) == len(plot.SERIES_PANELS)
        assert plot.LEGEND_CELL not in plot.SERIES_CELLS

    def test_daily_panels_split_the_wind_into_u_and_v(self) -> None:
        r'''E_H over H_Z, U_a over U and V_a over V; one legend cell.'''
        metrics = [metric for _, _, (metric,), _ in plot.RELATIVE_PANELS]
        _, cells, legend, _ = plot.RELATIVE_LAYOUT

        assert metrics == [swap.RELATIVE_METRIC, "relative_u_pct",
                           "relative_v_pct"]
        assert len(cells) == len(plot.RELATIVE_PANELS)
        assert legend not in cells

    def test_long_metrics_stack_both_kinds(self) -> None:
        r'''One row per metric, tagged hydrostatic or geostrophic.'''
        base = {"init_date": "2020-01-17", "source": swap.ORIGINAL,
                "lead_hours": 0.0}
        hydro = pd.DataFrame([{**base, "target": "850-500", "rmse": 1.0,
                               "bias": 0.0, "mae": 0.5, "p95": 2.0}])
        geo = pd.DataFrame([{**base, "target": "500", "rmse_g": 3.0,
                             "relative_g": 0.2, "corr_u": 0.9,
                             "corr_v": 0.8, "ageo_p95": 4.0}])

        table = plot.long_metrics(hydro, geo)

        assert len(table) == len(swap.HYDRO_METRICS) \
            + len(swap.GEO_METRICS)
        row = table[(table["kind"] == "geostrophic")
                    & (table["metric"] == "rmse_g")]
        assert row["value"].iloc[0] == 3.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSwapBalanceErrors:
    r'''Refused exports.'''

    def test_lead_zero_difference_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Sources not starting from one state are refused.'''
        with pytest.raises(ValueError, match="Lead 0"):
            _run(tmp_path, monkeypatch, _make_export(lead_zero_offset=1.0))

    def test_export_without_heights_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An export of before z and q asks for a new export.'''
        with pytest.raises(ValueError, match="--overwrite"):
            _run(tmp_path, monkeypatch, _make_export(drop=("z",)))

    def test_missing_export_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''No export names export_multilevel.'''
        with pytest.raises(FileNotFoundError, match="export_multilevel"):
            _run(tmp_path, monkeypatch, None)

    def test_export_of_other_gammas_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A run steered again with another gamma asks for a new export.'''
        run_dir = _write_export(tmp_path, _make_export())
        _write_surface(tmp_path)
        reference = _write_reference(tmp_path)
        _serve_run(monkeypatch, run_dir, {"swap,gamma=0.07": 0.07})

        with pytest.raises(ValueError, match="steered again"):
            swap.main(_args(tmp_path, reference))

    def test_ageostrophic_day_beyond_the_export_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A U_a lead day the export does not hold is refused.'''
        with pytest.raises(ValueError, match="No state on lead day 3"):
            _run(tmp_path, monkeypatch, _make_export(), "--ageo-days", "3")


class TestSwapPlotErrors:
    r'''Refused choices of the steered source.'''

    def test_steered_choice_rejects_an_absent_gamma(self) -> None:
        r'''A gamma not in the run is refused.'''
        gammas = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}

        with pytest.raises(ValueError, match="gamma 0.5"):
            plot.choose_steered(gammas, 0.5)

    def test_steered_choice_rejects_a_run_without_steering(self) -> None:
        r'''Outputs without a steered source are refused.'''
        with pytest.raises(ValueError, match="No steered"):
            plot.choose_steered({})


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSwapPlotEdgeCases:
    r'''Outputs written before the U_a maps existed.'''

    def test_redraw_without_ageostrophic_maps_warns(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''No U_a file: the other figures are drawn, with a warning.'''
        out = _run(tmp_path, monkeypatch, _make_export())
        (out / swap.AGEO_FILE).unlink()

        with pytest.warns(UserWarning, match="maps are left out"):
            written = plot.draw_run(out, dpi=30)

        assert len(written) == 8
        assert not any(path.name == plot.AGEO_MAPS_FILE
                       for path in written)
