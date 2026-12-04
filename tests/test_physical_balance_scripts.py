# -*- coding: utf-8 -*-
r'''Tests of the ERA5 balance scripts on a synthetic packed store.

The store is isothermal (T = 250 K) on the 5.625 deg grid.  Its
geopotential is the hypsometric profile plus a horizontal pattern that
is the same on every level, and its winds are the geostrophic wind of
that pattern.  So the dry hydrostatic residual vanishes, the virtual
one is -0.61 q H_Z, and the ageostrophic wind vanishes.  One cell of
the region has a surface pressure of 840 hPa.  The data loader is
monkeypatched to serve the in-memory store.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.physical_balance import analyze_era5_geostrophic_balance \
    as geostrophic
from evaluation.physical_balance import analyze_era5_hydrostatic_balance \
    as hydrostatic
from evaluation.physical_balance import common
from evaluation.physical_balance import physics
from evaluation.physical_balance import plot_era5_balance as plot
from evaluation.physical_balance import validate_era5_balance as validate


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850,
                   925, 1000])
NAMES = ["geopotential", "temperature", "specific_humidity",
         "u_component_of_wind", "v_component_of_wind", "vertical_velocity",
         "10m_u_component_of_wind", "10m_v_component_of_wind",
         "mean_sea_level_pressure", "2m_temperature"]
TIMES = pd.date_range("2020-01-01", periods=8, freq="6h")
T0 = 250.0
U0 = 10.0
WAVE = 2.0e3
# One region cell (47.8125 N, 22.5 E) where 850 hPa is below ground.
HIGH_ROW, HIGH_COL = 24, 4
HIGH_PRESSURE = 84000.0
# The same cell in the region (rows from 36.5625 N, columns from 0 E).
REGION_ROW, REGION_COL = HIGH_ROW - 22, HIGH_COL


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_geopotential() -> np.ndarray:
    r'''Phi (level, latitude, longitude): hypsometric plus a pattern.'''
    vertical = -physics.R_DRY * T0 * np.log(LEVELS / 1000.0)
    phi = np.deg2rad(LATITUDE)[:, None]
    lam = np.deg2rad(LONGITUDE)[None, :]
    pattern = (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0
               * np.cos(phi) + WAVE * np.cos(phi) ** 2 * np.sin(2.0 * lam))
    return vertical[:, None, None] + pattern[None]


def _make_store(humidity: float | None = 0.0) -> xr.Dataset:
    r'''Packed store; without humidity the channel is left out.'''
    geopotential = _make_geopotential()
    u_g, v_g = physics.geostrophic_wind(geopotential[0], LATITUDE,
                                        LONGITUDE)
    names = (NAMES if humidity is not None
             else [name for name in NAMES if name != "specific_humidity"])
    fill = {"geopotential": geopotential, "temperature": T0,
            "specific_humidity": humidity,
            "u_component_of_wind": np.nan_to_num(u_g),
            "v_component_of_wind": np.nan_to_num(v_g)}
    shape = (TIMES.size, len(names), LEVELS.size, LONGITUDE.size,
             LATITUDE.size)
    truth = np.zeros(shape, dtype=np.float32)
    for index, name in enumerate(names):
        if name in fill:
            value = np.broadcast_to(
                fill[name], (LEVELS.size, LATITUDE.size, LONGITUDE.size),
            )
            truth[:, index] = np.swapaxes(value, -1, -2)[None]
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth, {"units": "m**2 s**-2",
                           "standard_name": "geopotential"})},
        coords={"time": TIMES, "var_name": names, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    )


def _make_surface(times: pd.DatetimeIndex = TIMES) -> xr.Dataset:
    r'''1010 hPa everywhere but 840 hPa at the high cell.'''
    values = np.full((times.size, LONGITUDE.size, LATITUDE.size),
                     101000.0, dtype=np.float32)
    values[:, HIGH_COL, HIGH_ROW] = HIGH_PRESSURE
    return xr.Dataset(
        {"surface_pressure": (("time", "longitude", "latitude"), values,
                              {"units": "Pa"})},
        coords={"time": times, "longitude": LONGITUDE,
                "latitude": LATITUDE},
    )


def _serve(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
        surface: xr.Dataset,
) -> None:
    r'''Open the store for *.zarr paths and the surface pressure else.'''
    def _open(path: pathlib.Path) -> xr.Dataset:
        return store if str(path).endswith(".zarr") else surface

    monkeypatch.setattr(common, "open_dataset", _open)


def _args(tmp_path: pathlib.Path, *extra: str) -> list[str]:
    r'''Command line of the analyses on the synthetic inputs.'''
    return ["--input", str(tmp_path / "store.zarr"),
            "--surface-pressure", str(tmp_path / "sp.nc"),
            "--output-dir", str(tmp_path / "out"), *extra]


def _load(path: pathlib.Path) -> xr.Dataset:
    r'''A NetCDF output, in memory.'''
    with xr.open_dataset(path) as stored:
        return stored.load()


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestHydrostaticFunctional:
    r'''The hydrostatic analysis end to end.'''

    def test_main_closes_the_isothermal_balance(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''E_H vanishes; the high cell drops out of 850-500 only.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        out = hydrostatic.main(_args(tmp_path))

        data = _load(out / hydrostatic.FIELD_FILE)
        assert data["E_H"].dims == ("time", "layer", "tv_mode",
                                    "latitude", "longitude")
        assert (data.sizes["latitude"], data.sizes["longitude"]) == (9, 11)
        assert data["layer"].values.tolist() == ["850-500", "700-300"]
        assert float(np.nanmax(np.abs(data["E_H"].values))) < 0.02
        valid = data["valid"].values
        assert not valid[:, 0, REGION_ROW, REGION_COL].any()
        assert valid[:, 1, REGION_ROW, REGION_COL].all()
        assert np.isnan(data["E_H"].values[:, 0, :, REGION_ROW,
                                           REGION_COL]).all()
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)
        assert data["tv_mode"].values.tolist() == ["virtual"]
        metrics = pd.read_csv(out / hydrostatic.METRICS_FILE)
        assert len(metrics) == TIMES.size * 2
        primary = metrics[metrics["layer"] == "850-500"]
        np.testing.assert_allclose(primary["mean_hz"], expected, rtol=1e-6)
        assert set(pd.read_csv(out / hydrostatic.SUMMARY_FILE)["group"]) \
            == {"all", "DJF"}
        assert set(pd.read_csv(out / hydrostatic.DAILY_FILE)["group"]) \
            == {"2020-01-01", "2020-01-02"}
        assert (out / hydrostatic.PARAMETERS_FILE).is_file()

    def test_humidity_lowers_the_virtual_residual(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Virtual E_H = -0.61 q H_Z; dry E_H (asked) stays zero.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())

        data = _load(hydrostatic.main(_args(tmp_path, "--tv-mode", "both"))
                     / hydrostatic.FIELD_FILE)

        expected = -physics.VIRTUAL_FACTOR * 0.005 * data["H_Z"].values
        np.testing.assert_allclose(
            data["E_H"].sel(tv_mode="virtual").values, expected, rtol=1e-3,
        )
        dry = data["E_H"].sel(tv_mode="dry").values
        assert float(np.nanmax(np.abs(dry))) < 0.02

    def test_store_without_humidity_falls_back_to_dry(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Only dry results, flagged as the dry-air approximation.'''
        _serve(monkeypatch, _make_store(None), _make_surface())

        with pytest.warns(UserWarning, match="dry-air"):
            out = hydrostatic.main(_args(tmp_path, "--tv-mode", "both"))

        data = _load(out / hydrostatic.FIELD_FILE)
        assert data["tv_mode"].values.tolist() == ["dry"]
        assert int(data.attrs["dry_air_approximation"]) == 1


class TestGeostrophicFunctional:
    r'''The geostrophic analysis end to end.'''

    def test_main_recovers_the_geostrophic_wind(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The store's winds are geostrophic: V_a vanishes, r = 1.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        out = geostrophic.main(_args(tmp_path))

        data = _load(out / geostrophic.FIELD_FILE)
        assert data["U_a"].dims == ("time", "level", "latitude",
                                    "longitude")
        assert data["level"].values.tolist() == [500.0, 300.0, 850.0]
        at_500 = data.sel(level=500.0)
        assert float(np.nanmax(at_500["speed_a"].values)) < 1e-3
        assert bool(at_500["valid"].values.all())
        metrics = pd.read_csv(out / geostrophic.METRICS_FILE)
        rows = metrics[metrics["level_hpa"] == 500.0]
        assert (rows["corr_u"] > 0.999).all()
        assert (rows["corr_v"] > 0.999).all()
        assert (rows["relative_g"] < 1e-4).all()
        assert {"alpha_mean", "ageo_p95", "force_relative"} <= set(
            metrics.columns)
        assert set(pd.read_csv(out / geostrophic.SUMMARY_FILE)["group"]) \
            == {"all", "DJF"}

    def test_high_terrain_masks_850_and_its_neighbours(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''850 hPa is invalid at the high cell and its four neighbours.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        data = _load(geostrophic.main(_args(tmp_path))
                     / geostrophic.FIELD_FILE)

        valid = data["valid"].sel(level=850.0).values[0]
        for row, col in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            assert not valid[REGION_ROW + row, REGION_COL + col]
        assert valid[REGION_ROW + 3, REGION_COL + 3]
        assert np.isnan(data["U_g"].sel(level=850.0).values[
            0, REGION_ROW, REGION_COL])


class TestPlotFunctional:
    r'''Figures from the outputs of both analyses.'''

    def test_draw_available_writes_every_figure(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Figures 1-4 as PNG only; the period mean is the one column.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())
        out = hydrostatic.main(_args(tmp_path))
        geostrophic.main(_args(tmp_path))

        written = plot.draw_available(out, dpi=30, with_850=True)

        names = sorted(path.name for path in written)
        assert names[:2] == ["fig1_hydrostatic_700-300.png",
                             "fig1_hydrostatic_850-500.png"]
        assert "fig2_geostrophic_wind_500.png" in names
        assert "fig3_geostrophic_residuals_mean.png" in names
        assert "fig4_balance_metrics.png" in names
        assert sum(name.startswith("fig3") for name in names) == 1
        for path in written:
            assert path.is_file()
            assert not path.with_suffix(".pdf").exists()


class TestPlotUnittest:
    r'''Columns and their fields.'''

    def test_columns_default_to_the_period_mean(self) -> None:
        r'''Only the mean by default; times and a day come before it.'''
        default = plot.choose_columns()
        columns = plot.choose_columns(["2020-01-01 06:00"], "2020-01-02")

        assert [kind for _, kind, _ in default] == ["mean"]
        assert [kind for _, kind, _ in columns] == ["time", "day", "mean"]
        assert columns[0][2] == pd.Timestamp("2020-01-01 06:00")

    def test_select_column_time_day_and_mean(self) -> None:
        r'''One time, a daily mean and the period mean.'''
        times = pd.date_range("2020-01-01", periods=6, freq="6h")
        data = xr.DataArray(
            np.arange(6.0)[:, None, None] * np.ones((6, 2, 2)),
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": [40.0, 50.0],
                    "longitude": [0.0, 5.625]},
        )

        one = plot.select_column(data, "time", times[1])
        day = plot.select_column(data, "day", pd.Timestamp("2020-01-02"))
        mean = plot.select_column(data, "mean", None)

        assert float(one[0, 0]) == 1.0
        assert float(day[0, 0]) == 4.5
        assert float(mean[0, 0]) == 2.5

    def test_metrics_lines_leave_out_the_dry_air_mode(self) -> None:
        r'''Only the virtual series are drawn when both modes exist.'''
        times = pd.date_range("2020-01-01", periods=2, freq="6h")
        per_time = pd.DataFrame({
            "time": list(times) * 2, "layer": "850-500",
            "tv_mode": ["virtual"] * 2 + ["dry"] * 2,
            "rmse": [1.0, 2.0, 3.0, 4.0],
        })
        daily = pd.DataFrame({"group": ["2020-01-01"] * 2,
                              "layer": "850-500",
                              "tv_mode": ["virtual", "dry"],
                              "rmse": [1.5, 3.5]})

        specs = plot._line_specs(per_time, daily, "hydro")

        assert len(specs) == 1
        assert specs[0][0] == "850-500 hPa, virtual"
        assert specs[0][3]["rmse"].tolist() == [1.0, 2.0]

    def test_main_without_outputs_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''No balance output in the directory raises.'''
        with pytest.raises(FileNotFoundError, match="analyze_era5"):
            plot.main(["--output-dir", str(tmp_path)])


class TestValidateFunctional:
    r'''The validation report on the synthetic outputs.'''

    def test_main_writes_every_section(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Twelve numbered sections; the identity and checks close.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())
        hydrostatic.main(_args(tmp_path))
        geostrophic.main(_args(tmp_path))

        report = validate.main(_args(tmp_path))

        text = report.read_text()
        for number in range(1, 13):
            assert f"## {number}. " in text
        identity = validate.identity_rows(_load(
            tmp_path / "out" / geostrophic.FIELD_FILE))
        assert max(row["max_abs_rx_minus_f_va"] for row in identity) < 1e-9
        checks = validate.synthetic_checks(LATITUDE, LONGITUDE)
        values = {row["check"]: row["value"] for row in checks}
        assert values["isothermal H_T - analytic (m)"] < 1e-9
        assert values["force identity max |R_x - f V_a| (m s-2)"] < 1e-15


class TestValidateErrors:
    r'''The validation needs the analyses' outputs.'''

    def test_missing_outputs_name_the_scripts(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without the NetCDF outputs the report is not written.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        with pytest.raises(FileNotFoundError,
                           match="analyze_era5_hydrostatic_balance"):
            validate.main(_args(tmp_path))


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHydrostaticErrors:
    r'''Refused settings and inputs.'''

    def test_virtual_mode_needs_humidity(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--tv-mode virtual without specific humidity raises.'''
        _serve(monkeypatch, _make_store(None), _make_surface())

        with pytest.raises(ValueError, match="specific_humidity"):
            hydrostatic.main(_args(tmp_path, "--tv-mode", "virtual"))

    def test_surface_pressure_must_cover_every_time(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing surface-pressure time raises.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface(TIMES[:-1]))

        with pytest.raises(ValueError, match="lacks"):
            hydrostatic.main(_args(tmp_path))

    @pytest.mark.parametrize("layer, match",
                             [("1100-500", "extrapolated"),
                              ("500-850", "bottom")])
    def test_bad_layers(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            layer: str,
            match: str,
    ) -> None:
        r'''Layers beyond the levels or written top first raise.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        with pytest.raises(ValueError, match=match):
            hydrostatic.main(_args(tmp_path, "--layers", layer))
