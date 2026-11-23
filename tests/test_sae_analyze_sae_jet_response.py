# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_jet_response.py.

Covers the level choice, the jet cores and their matching, the cell
areas, the diagnostics of synthetic winds (a jet shifted north and a
second branch in the steered forecast), the reproduction check, the
metrics and timing tables with the area-mean U of the series level
and the sector-mean GHGS, the layout and dU colour scale of the
difference figure, the report and an end-to-end run with the rollouts replaced by synthetic
fields, then redrawn with --replot.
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
from evaluation.sae import analyze_sae_jet_response as jet


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2021-06-30")
STEERED = "swap,gamma=0.1"
SOURCES = ("analysis", "original", STEERED)
N_LEADS = 3
# Sector longitudes of -60 ... 60 E on the 5.625 deg grid: 56.25 W to
# 56.25 E, 61.875 lying beyond either edge.
N_SECTOR = 21
TM_SETTINGS = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
               "sector_lon_min": 0.0, "sector_lon_max": 60.0,
               "min_blocked_cells": 2, "zonal_width": "cells"}
# A 60 N ridge blocks every longitude; the steered forecast loses it
# at lead 2, where Z500 rises linearly, 2 m per degree.
RIDGE_GPM = 400.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _jet(centre: float, speed: float, width: float = 8.0) -> np.ndarray:
    r'''Gaussian U profile of one jet.'''
    return speed * np.exp(-((LATITUDE - centre) / width) ** 2)


def _make_fields() -> xr.Dataset:
    r'''One case: the steered jet splits at lead 1, moves north at 2.'''
    u = np.zeros((1, len(SOURCES), N_LEADS, LATITUDE.size, LONGITUDE.size))
    for index in range(len(SOURCES)):
        u[0, index] = _jet(45.0, 30.0)[None, :, None]
    u[0, 2, 1] += _jet(70.0, 25.0, 4.0)[:, None]
    u[0, 2, 2] = _jet(50.0, 26.0)[:, None]
    v = np.zeros_like(u)
    v[0, 2] = 2.0
    ridge = RIDGE_GPM * np.exp(-((LATITUDE - 60.0) / 10.0) ** 2)
    z500 = (5500.0 + 0.0 * u + 2.0 * LATITUDE[None, None, None, :, None]
            + ridge[None, None, None, :, None])
    z500[0, 2, 2] -= ridge[:, None]
    dims = ("init", "source", "lead", "latitude", "longitude")
    coords = {"init": [INIT], "source": list(SOURCES),
              "lead": np.arange(N_LEADS), "latitude": LATITUDE,
              "longitude": LONGITUDE}
    fields = xr.Dataset({"u": (dims, u), "v": (dims, v),
                         "z500": (dims, z500),
                         "u_series": (dims, 0.5 * u + 3.0),
                         "v_series": (dims, 0.5 * v)}, coords=coords)
    fields.attrs.update({"level_hpa": 250.0, "level_label": "250 hPa",
                         "series_level_hpa": 500.0,
                         "series_level_label": "500 hPa",
                         "series_level_requested": 500.0,
                         "token_region": [0.0, 60.0, 35.0, 85.0]})
    return fields


def _config(**changes: object) -> argparse.Namespace:
    r'''Jet settings of the parser defaults, ``changes`` applied.'''
    argv = []
    for key, value in changes.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        argv += [f"--{key.replace('_', '-')}", *map(str, values)]
    return jet.build_parser().parse_args(argv)


def _stored_rows(bi_drop: float = 30.0) -> pd.DataFrame:
    r'''Lead diagnostics: the steered BI drops and TM is lost at lead 2.

    The TM classification is that of the synthetic Z500.
    '''
    z500 = _make_fields()["z500"]
    tm = argparse.Namespace(**TM_SETTINGS)
    rows = []
    for source in SOURCES:
        case = gradient.tm_diagnostics(z500.sel(init=INIT, source=source),
                                       INIT, tm)
        for lead in range(N_LEADS):
            steered = source == STEERED
            rows.append({
                "init_date": INIT, "source": source, "lead_days": lead,
                "valid_date": INIT + pd.Timedelta(days=lead),
                "finite": True,
                "european_blocking_day": bool(
                    case["european_blocking_day"].sel(lead=lead)),
                "max_contiguous_blocked_cells": int(
                    case["max_contiguous_blocked_cells"].sel(lead=lead)),
                "blocking_intensity_gpm": 150.0 - (bi_drop if steered
                                                   and lead >= 2 else 0.0),
            })
    return pd.DataFrame(rows)


def _create_run(
        directory: pathlib.Path,
        stored: pd.DataFrame | None = None,
) -> pathlib.Path:
    r'''A swap run directory whose stored Z500 the fields reproduce.'''
    directory.mkdir(parents=True, exist_ok=True)
    fields = _make_fields()
    xr.Dataset({
        source: fields["z500"].sel(source=source).drop_vars(
            "source",
        ).astype(np.float32)
        for source in SOURCES
    }).to_netcdf(directory / "daily_z500.nc")
    (_stored_rows() if stored is None else stored).to_csv(
        directory / "lead_diagnostics.csv", index=False,
    )
    (directory / "run_parameters.json").write_text(json.dumps({
        "settings": [{"source": STEERED, "gamma": 0.1, "zeroed": True}],
        "amplified": {"colour": "blue", "features": [1]},
        "zeroed": {"colour": "red", "features": [2]},
        "arguments": {**TM_SETTINGS, "init_group": "blocking", "lead": 1,
                      "n_top": 1},
    }))
    return directory


def _make_metrics() -> tuple[xr.Dataset, pd.DataFrame]:
    r'''Diagnostics and metrics of the synthetic case, GHGS included.'''
    data = jet.jet_diagnostics(_make_fields(), _config())
    tm = argparse.Namespace(**TM_SETTINGS)
    gradients = gradient.build_dataset(_make_fields()["z500"].to_dataset(
        "source",
    ), [INIT], {STEERED: 0.1}, tm)
    data.attrs.update({"ghgs_delta": "tm", "ghgs_sector": [0.0, 60.0]})
    metrics = jet.metrics_table(data, _stored_rows(), {STEERED: 0.1},
                                jet.ghgs_sector_table(gradients))
    return data, metrics


def _main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
) -> pd.DataFrame:
    r'''Run main on the synthetic run, the rollouts replaced.'''
    run_dir = _create_run(tmp_path / "run")
    monkeypatch.setattr(jet, "compute_fields",
                        lambda *args, **kwargs: _make_fields())
    return jet.main(["--run-dir", str(run_dir), "--output-dir",
                     str(tmp_path / "out"), "--dpi", "30",
                     "--map-days", "1", "2", *extra])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestJetResponseFunctional:
    r'''End-to-end runs on synthetic fields.'''

    def test_main_writes_outputs_and_reports(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''main saves fields, diagnostics, tables, figures and a report.'''
        timing = _main(tmp_path, monkeypatch)

        output = tmp_path / "out" / "run"
        for name in (jet.FIELD_FILE, *jet.OUTPUT_NAMES.values()):
            assert (output / name).is_file()
        for name in jet.FIGURE_NAMES.values():
            assert (output / "2021-06-30" / name).is_file()
        row = timing.iloc[0]
        assert row["jet_shift"] == "north"
        assert row["first_lead_core_shift_mean"] == 2
        assert row["first_lead_split_fraction_change"] == 1
        assert row["first_blocking_lead"] == 2
        assert row["timing"] == "jet earlier"
        metrics = pd.read_csv(output / jet.OUTPUT_NAMES["metrics"])
        assert {jet.SERIES_SUMMARY, jet.GHGS_COLUMN,
                f"{jet.GHGS_COLUMN}_change"}.issubset(metrics.columns)
        printed = capsys.readouterr().out
        assert "reproduces daily_z500.nc" in printed
        assert "TM blocking days match" in printed
        assert "2021-06-30 γ = 0.1:" in printed

    def test_replot_reuses_the_saved_fields(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot reads jet_fields.nc and rolls nothing out.'''
        _main(tmp_path, monkeypatch)

        def _refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("rolled out again")

        monkeypatch.setattr(jet, "compute_fields", _refuse)
        timing = jet.main(["--run-dir", str(tmp_path / "run"),
                           "--output-dir", str(tmp_path / "out"),
                           "--dpi", "30", "--map-days", "1", "--replot"])

        assert timing.iloc[0]["jet_shift"] == "north"

    def test_difference_figure_has_maps_bar_and_series(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One bar as tall as the map rows, BI, GHGS and a legend.'''
        data, metrics = _make_metrics()
        case = data.sel(init=INIT)
        case.attrs = data.attrs

        figure = jet.plot_difference_maps(
            case, metrics, {STEERED: "γ = 0.1"},
            {"analysis": "ERA5", "original": "Original", STEERED: "γ = 0.1"},
            [1, 2], jet.DEFAULT_MAP_REGION, (0.0, 60.0, 35.0, 85.0), "t",
            tmp_path / "d.png", dpi=30,
        )
        jet.plt.close(figure)

        maps, bar = figure.axes[:2], figure.axes[2]
        series, legend = figure.axes[3:5], figure.axes[5]
        placed = bar.get_position(original=True)
        for axis in maps:
            assert axis.get_aspect() == pytest.approx(
                jet.DIFFERENCE_MAP_STRETCH)
            position = axis.get_position(original=True)
            assert placed.x0 > position.x1
            assert placed.y0 == pytest.approx(position.y0)
            assert placed.y1 == pytest.approx(position.y1)
        assert bar.get_ylabel().startswith("ΔU at 500 hPa")
        assert len(bar.get_yticks()) == jet.DIFFERENCE_BAR_TICKS
        assert len(bar.yaxis.get_minorticklocs()) == 0
        titles = [axis.get_title() for axis in series]
        assert titles == ["Blocking intensity", "GHGS"]
        # ERA5 has no GHGS: three lines of BI, two of GHGS.
        assert [len(axis.lines) for axis in series] == [3, 2]
        assert [line.get_color() for line in series[0].lines] == [
            "#000000", "#0072B2", jet.STEERED_COLORS[0]]
        texts = [text.get_text()
                 for text in legend.get_legend().get_texts()]
        assert texts == ["ERA5", "Original", "γ = 0.1",
                         "No TM blocking day"]
        assert (tmp_path / "d.png").is_file()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestJetResponseUnittest:
    r'''Levels, cores, weights, diagnostics and tables.'''

    def test_choose_level_prefers_250_then_300(self) -> None:
        r'''The requested level, then 300 hPa, then the nearest.'''
        assert jet.choose_level([200, 250, 300]) == (250.0, "250 hPa")
        assert jet.choose_level([200, 300])[0] == 300.0
        level, label = jet.choose_level([150, 200, 500])
        assert level == 200.0 and "nearest" in label

    def test_daily_fields_read_levels_and_average_days(self) -> None:
        r'''Z500 in gpm and U, V at the level, averaged per day.'''
        names = ["geopotential", "u_component_of_wind",
                 "v_component_of_wind"]
        levels = np.array([250, 500])
        states = []
        for step in range(8):
            state = np.zeros((3, 2, 4, 3), dtype=np.float32)
            state[0, 1] = 9.80665 * 5500.0
            state[1, 0] = step
            state[2, 0] = -1.0
            state[1, 1] = 99.0
            states.append(state)
        run_args = argparse.Namespace(
            step_hours=6, variable="geopotential", level=500.0,
            max_lead_days=1, lead_sampling="daily-mean",
            incomplete_days="error",
        )

        daily = jet.daily_fields(states, names, levels, INIT, run_args,
                                 "geopotential", 250.0,
                                 np.array([0.0, 90.0, 180.0, 270.0]),
                                 np.array([-30.0, 0.0, 30.0]), 500.0)

        assert daily["lead"].values.tolist() == [0, 1]
        np.testing.assert_allclose(daily["z500"].values, 5500.0)
        np.testing.assert_allclose(daily["u"].isel(latitude=0,
                                                   longitude=0), [1.5, 5.5])
        np.testing.assert_allclose(daily["v"].values, -1.0)
        np.testing.assert_allclose(daily["u_series"].values, 99.0)
        np.testing.assert_allclose(daily["v_series"].values, 0.0)

    def test_jet_cores_handle_one_two_and_close_peaks(self) -> None:
        r'''Separate peaks are two jets; close or weak ones are not.'''
        single = jet.jet_cores(LATITUDE, _jet(45.0, 30.0))
        double = jet.jet_cores(LATITUDE, _jet(45.0, 30.0)
                               + _jet(70.0, 25.0, 4.0))
        close = jet.jet_cores(LATITUDE, _jet(45.0, 30.0, 4.0)
                              + _jet(54.0, 25.0, 4.0))
        weak = jet.jet_cores(LATITUDE, _jet(45.0, 10.0))

        assert len(single) == 1
        assert single[0][0] == pytest.approx(45.0, abs=1.0)
        assert [round(lat) for lat, _ in double] == [45, 70]
        assert len(close) == 1
        assert weak == []

    def test_jet_cores_ignore_maxima_beyond_the_band(self) -> None:
        r'''A subtropical jet below the band gives no core.'''
        assert jet.jet_cores(LATITUDE, _jet(20.0, 40.0)) == []

    def test_cell_weights_cover_the_sphere(self) -> None:
        r'''Cell areas sum to 2 (sin 90 - sin -90) and peak at the equator.'''
        weights = jet.cell_weights(LATITUDE)

        assert weights.sum() == pytest.approx(2.0)
        assert weights.argmax() in (15, 16)

    def test_jet_diagnostics_measure_shift_and_split(self) -> None:
        r'''The steered jet moves 5 deg north and splits a day earlier.'''
        data = jet.jet_diagnostics(_make_fields(), _config())
        steered = data.sel(init=INIT, steered=STEERED)

        assert data.sizes["jet_longitude"] == N_SECTOR
        assert float(steered["core_shift_mean"].sel(lead=2)) == (
            pytest.approx(5.0, abs=1.0))
        assert int(steered["cores_new_total"].sel(lead=1)) == N_SECTOR
        assert float(data["split_fraction"].sel(
            init=INIT, source=STEERED, lead=1)) == 1.0
        np.testing.assert_allclose(
            data["dv"].sel(init=INIT, steered=STEERED).values, 2.0,
        )
        original = data.sel(init=INIT, source="original", lead=0)
        assert float(original["ws_max"]) == pytest.approx(
            float(original["u"].max()), rel=1e-6,
        )

    def test_area_mean_of_a_constant_is_the_constant(self) -> None:
        r'''Area weights average a uniform field to its value.'''
        fields = _make_fields()
        fields["u"] = fields["u"] * 0.0 + 12.0

        data = jet.jet_diagnostics(fields, _config())

        np.testing.assert_allclose(data["u_area_mean"].values, 12.0)
        np.testing.assert_allclose(data["u_band"].values, 12.0)

    def test_difference_level_winds_give_their_responses(self) -> None:
        r'''dU and dV of the difference figure come from its level.'''
        data = jet.jet_diagnostics(_make_fields(), _config())

        du, dv, label = jet._difference_winds(data)

        assert label == "500 hPa"
        np.testing.assert_allclose(du, 0.5 * data["du"], atol=1e-12)
        np.testing.assert_allclose(dv.sel(steered=STEERED), 1.0)

    def test_series_level_is_averaged_over_the_series_box(self) -> None:
        r'''U of the series level is averaged over 0-60 E, 35-85 N only.'''
        fields = _make_fields()
        lon = np.where(LONGITUDE >= 180.0, LONGITUDE - 360.0, LONGITUDE)
        inside = (((LATITUDE >= 35.0) & (LATITUDE <= 85.0))[:, None]
                  & ((lon >= 0.0) & (lon <= 60.0))[None, :])
        fields["u_series"] = fields["u"] * 0.0 + np.where(inside, 7.0,
                                                          -50.0)

        data = jet.jet_diagnostics(fields, _config())

        np.testing.assert_allclose(data[jet.SERIES_SUMMARY].values, 7.0)
        assert data.attrs["series_box"] == [0.0, 60.0, 35.0, 85.0]

    def test_ghgs_sector_table_averages_the_sector(self) -> None:
        r'''The ridge raises GHGS; the steered lead 2 keeps 2 m/deg.'''
        _, metrics = _make_metrics()

        steered = jet._rows(metrics, STEERED)
        original = jet._rows(metrics, "original")
        np.testing.assert_allclose(steered[jet.GHGS_COLUMN].iloc[2], 2.0,
                                   rtol=1e-5)
        assert (original[jet.GHGS_COLUMN] > 2.0).all()
        np.testing.assert_allclose(
            steered[f"{jet.GHGS_COLUMN}_change"].iloc[:2], 0.0, atol=1e-6,
        )
        assert jet._rows(metrics, "analysis")[jet.GHGS_COLUMN].isna().all()

    def test_ghgs_sector_table_takes_a_fixed_shift(self) -> None:
        r'''A fixed Delta averages GHGS of that triplet.'''
        tm = argparse.Namespace(**TM_SETTINGS)
        gradients = gradient.build_dataset(
            _make_fields()["z500"].to_dataset("source"), [INIT],
            {STEERED: 0.1}, tm,
        )

        table = jet.ghgs_sector_table(gradients, 0.0)

        sector = gradients["ghgs"].sel(delta=0.0).isel(
            longitude=np.flatnonzero(gradients["in_sector"].values),
        ).mean("longitude")
        np.testing.assert_allclose(
            table[jet.GHGS_COLUMN].to_numpy(),
            sector.transpose("init", "source", "lead").values.ravel(),
        )

    def test_difference_layout_spans_the_map_rows(self) -> None:
        r'''The bar spans the rows; the legend reaches the right edge.'''
        layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 3, 4)

        bar, maps = layout["bar"], layout["maps"]
        # Equirectangular at 30 N: 65 deg of latitude over 160 of
        # longitude, stretched by 1 / cos 30; labels 20 deg apart fit.
        assert jet.DIFFERENCE_TRUE_SCALE_LAT == 30.0
        assert maps[0][0][3] / maps[0][0][2] == pytest.approx(
            65.0 / 160.0 / np.cos(np.radians(30.0)))
        assert jet.maps._lat_ticks(20.0, 85.0, layout["map_height"],
                                   jet.DIFFERENCE_FONTS["tick"]) == [
            40.0, 60.0, 80.0]
        assert bar[1] == pytest.approx(maps[-1][0][1])
        assert bar[1] + bar[3] == pytest.approx(maps[0][0][1]
                                                + maps[0][0][3])
        assert bar[0] > maps[0][-1][0] + maps[0][-1][2]
        first, legend = layout["series"][0], layout["legend"]
        assert len(layout["series"]) == jet.DIFFERENCE_SERIES_PANELS == 2
        assert legend[0] > layout["series"][-1][0] + layout["series"][-1][2]
        assert first[0] == pytest.approx(maps[0][0][0])
        assert legend[0] + legend[2] == pytest.approx(layout["size"][0])
        assert first[1] + first[3] < maps[-1][0][1]

    def test_series_panels_are_bi_and_ghgs(self) -> None:
        r'''The series show BI and GHGS, the latter with a fixed shift.'''
        panels = jet._series_panels({"ghgs_delta": "-5"})

        assert [name for name, _, _ in panels] == [
            "blocking_intensity_gpm", jet.GHGS_COLUMN]
        assert panels[1][1] == "GHGS, Δφ = -5°"

    def test_source_colors_follow_okabe_ito(self) -> None:
        r'''ERA5 black, original blue, gammas the steered colours in turn.'''
        steered = [f"swap,gamma={index}" for index in range(7)]

        colors = jet._source_colors(["analysis", "original", *steered])

        assert colors["analysis"] == "#000000"
        assert colors["original"] == "#0072B2"
        assert [colors[name] for name in steered[:3]] == [
            "#E69F00", "#D55E00", "#CC79A7"]
        assert colors[steered[6]] == colors[steered[0]]

    def test_robust_scale_leaves_a_few_extremes_out(self) -> None:
        r'''One extreme point does not widen the dU scale.'''
        values = np.linspace(-5.0, 5.0, 100).reshape(10, 10)
        values[0, 0] = 80.0
        field = xr.DataArray(values, dims=("latitude", "longitude"),
                             coords={"latitude": np.linspace(40, 60, 10),
                                     "longitude": np.linspace(0, 20, 10)})
        region = (0.0, 20.0, 40.0, 60.0)

        levels, ticks = jet._robust_scale([field], region)

        assert levels[0] == pytest.approx(-levels[-1])
        assert 5.0 < levels[-1] < 10.0
        assert jet._symmetric_levels([field], region)[-1] >= 80.0

    def test_robust_scale_puts_every_label_on_a_bin_edge(self) -> None:
        r'''Five round labels, zero included, every other level.'''
        field = xr.DataArray(np.linspace(-17.0, 17.0, 9).reshape(3, 3),
                             dims=("latitude", "longitude"),
                             coords={"latitude": [40.0, 50.0, 60.0],
                                     "longitude": [0.0, 10.0, 20.0]})

        levels, ticks = jet._robust_scale([field], (0.0, 20.0, 40.0, 60.0),
                                          100.0)

        assert len(ticks) == jet.DIFFERENCE_BAR_TICKS
        np.testing.assert_allclose(
            levels[::jet.DIFFERENCE_BINS_PER_TICK], ticks,
        )
        assert len(levels) - 1 == (jet.DIFFERENCE_BINS_PER_TICK
                                   * (jet.DIFFERENCE_BAR_TICKS - 1))
        assert 0.0 in ticks.tolist()
        assert ticks[-1] >= 17.0
        np.testing.assert_allclose(np.diff(levels), np.diff(levels)[0])

    def test_tick_text_is_short_with_a_true_minus(self) -> None:
        r'''Labels drop trailing zeros and use the minus sign.'''
        assert [jet._tick_text(value) for value in (-20.0, 0.0, 7.5)] == [
            "−20", "0", "7.5"]

    def test_difference_cmap_avoids_the_darkest_colours(self) -> None:
        r'''Bins sample the lighter part of the map; extensions go deeper.'''
        levels = np.linspace(-6.0, 6.0, 13)

        cmap, norm = jet._difference_cmap(levels)

        base = jet.matplotlib.colormaps[jet.CMAP]
        low, high = jet.DIFFERENCE_CMAP_RANGE
        assert cmap.N == len(levels) - 1
        np.testing.assert_allclose(cmap(0), base(low))
        np.testing.assert_allclose(cmap(cmap.N - 1), base(high))
        np.testing.assert_allclose(cmap.get_under(), base(0.5 * low))
        np.testing.assert_allclose(cmap.get_over(),
                                   base(0.5 * (1.0 + high)))
        np.testing.assert_allclose(norm.boundaries, levels)

    def test_check_reproduction_reports_the_largest_gap(self) -> None:
        r'''Reproduced Z500 passes with its largest difference.'''
        fields = _make_fields()
        stored = xr.Dataset({
            source: fields["z500"].sel(source=source).drop_vars("source")
            + 0.25 for source in SOURCES
        })

        largest = jet.check_reproduction(fields, stored, 1.0)

        assert largest == pytest.approx(dict.fromkeys(SOURCES, 0.25))

    def test_metrics_and_timing_tables(self) -> None:
        r'''Changes, TM losses and the order of the responses.'''
        data = jet.jet_diagnostics(_make_fields(), _config())
        metrics = jet.metrics_table(data, _stored_rows(), {STEERED: 0.1})

        timing = jet.timing_table(metrics, jet.DEFAULT_THRESHOLDS)

        steered = metrics[metrics["source"] == STEERED]
        assert steered["tm_change"].tolist() == ["", "", "lost"]
        np.testing.assert_allclose(steered["bi_change"], [0.0, 0.0, -30.0])
        assert metrics.loc[metrics["source"] == "original",
                           "core_shift_mean"].isna().all()
        assert timing.iloc[0]["first_lead_bi"] == 2
        assert timing.iloc[0]["first_lead_tm"] == 2
        assert timing.iloc[0]["split"] == "more split"

    @pytest.mark.parametrize(
        "jet_lead, stop_lead, text",
        [(1, 2, "jet earlier"), (2, 2, "concurrent"), (3, 2, "jet later"),
         (None, 2, "no jet response"), (1, None, "no blocking response")],
    )
    def test_timing_orders_the_first_responses(
            self,
            jet_lead: int | None,
            stop_lead: int | None,
            text: str,
    ) -> None:
        r'''The first jet and blocking lead days are ordered.'''
        assert jet._timing(jet_lead, stop_lead) == text


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestJetResponseErrors:
    r'''Settings, reproduction and saved fields.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--jet-lats", "75", "25"], "jet-lats"),
            (["--series-box", "60", "0", "35", "85"], "series-box"),
            (["--split-dip", "1.5"], "split-dip"),
            (["--u-threshold", "-1"], "u-threshold"),
            (["--dpi", "0"], "dpi"),
        ],
    )
    def test_validate_args_rejects_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid ranges, dips, thresholds and resolutions raise.'''
        with pytest.raises(ValueError, match=match):
            jet._validate_args(jet.build_parser().parse_args(extra))

    def test_check_reproduction_rejects_other_forecasts(self) -> None:
        r'''Z500 beyond the tolerance stops the analysis.'''
        fields = _make_fields()
        stored = xr.Dataset({
            source: fields["z500"].sel(source=source).drop_vars("source")
            for source in SOURCES
        })
        stored[STEERED] = stored[STEERED] + 5.0

        with pytest.raises(jet.ReproductionMismatch,
                           match="swap,gamma=0.1: up to 5 gpm"):
            jet.check_reproduction(fields, stored, 1.0)

    def test_check_reproduction_compares_shapes_and_gaps(self) -> None:
        r'''Other lead days or blown-up days are mismatches.'''
        fields = _make_fields()
        stored = xr.Dataset({
            source: fields["z500"].sel(source=source).drop_vars("source")
            for source in SOURCES
        })
        shorter = stored.isel(lead=slice(0, 2))
        blown = stored.copy(deep=True)
        blown["original"][0, 1, 0, 0] = np.nan

        with pytest.raises(jet.ReproductionMismatch, match="shape"):
            jet.check_reproduction(fields, shorter)
        with pytest.raises(jet.ReproductionMismatch, match="finite"):
            jet.check_reproduction(fields, blown)

    def test_check_reproduction_needs_every_source(self) -> None:
        r'''A source absent from daily_z500.nc is a mismatch.'''
        fields = _make_fields()
        stored = xr.Dataset({"original": fields["z500"].sel(
            source="original").drop_vars("source")})

        with pytest.raises(jet.ReproductionMismatch, match="absent"):
            jet.check_reproduction(fields, stored)

    def test_replot_needs_saved_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--replot without jet_fields.nc raises FileNotFoundError.'''
        run_dir = _create_run(tmp_path / "run")

        with pytest.raises(FileNotFoundError, match="--replot"):
            jet.main(["--run-dir", str(run_dir), "--replot",
                      "--output-dir", str(tmp_path / "out")])

    def test_replot_needs_u_at_the_series_level(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Fields saved without U at --series-level are refused.'''
        run_dir = _create_run(tmp_path / "run")
        saved = tmp_path / "out" / "run"
        saved.mkdir(parents=True)
        fields = _make_fields().drop_vars(["u_series", "v_series"])
        for key in ("series_level_hpa", "series_level_label",
                    "series_level_requested"):
            del fields.attrs[key]
        fields.to_netcdf(saved / jet.FIELD_FILE)

        with pytest.raises(FileNotFoundError, match="500 hPa"):
            jet.main(["--run-dir", str(run_dir), "--replot",
                      "--output-dir", str(tmp_path / "out")])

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
        monkeypatch.setattr(jet, "compute_fields",
                            lambda *args, **kwargs: _make_fields())

        with pytest.raises(gradient.ClassificationMismatch):
            jet.main(["--run-dir", str(run_dir), "--output-dir",
                      str(tmp_path / "out")])
        assert not (tmp_path / "out").exists()

    def test_difference_maps_need_the_series(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Metrics without the series columns raise KeyError.'''
        data, metrics = _make_metrics()

        with pytest.raises(KeyError, match="GHGS series"):
            jet.plot_difference_maps(
                data.sel(init=INIT), metrics.drop(columns=jet.GHGS_COLUMN),
                {STEERED: "γ"}, {STEERED: "γ"}, [1],
                jet.DEFAULT_MAP_REGION, None, "t", tmp_path / "d.png",
            )

    def test_jet_diagnostics_need_a_sector(self) -> None:
        r'''A band without grid points raises ValueError.'''
        with pytest.raises(ValueError, match="no grid point"):
            jet.jet_diagnostics(_make_fields(), _config(band_lats=[1, 2]))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestJetResponseEdgeCases:
    r'''Profiles and cores without jets.'''

    def test_no_jet_gives_nan_summaries(self) -> None:
        r'''Calm winds give no core, NaN latitudes and zero shares.'''
        fields = _make_fields()
        fields["u"] = fields["u"] * 0.0

        data = jet.jet_diagnostics(fields, _config())

        assert np.isnan(data["jet_lat_mean"].values).all()
        assert np.isnan(data["core_shift_mean"].values).all()
        np.testing.assert_allclose(data["jet_fraction"].values, 0.0)

    def test_replot_reuses_u_when_at_the_series_level(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without u_series, U at the series level stands in for it.'''
        path = tmp_path / jet.FIELD_FILE
        fields = _make_fields().drop_vars(["u_series", "v_series"])
        fields.to_netcdf(path)

        loaded = jet._load_fields(path, [INIT], {STEERED: 0.1}, 250.0)

        np.testing.assert_allclose(loaded["u_series"], loaded["u"])
        np.testing.assert_allclose(loaded["v_series"], loaded["v"])
        assert loaded.attrs["series_level_label"] == "250 hPa"

    def test_difference_winds_fall_back_to_the_main_level(self) -> None:
        r'''Without the difference-level winds, dU and dV at --level.'''
        fields = _make_fields().drop_vars("v_series")
        data = jet.jet_diagnostics(fields, _config())

        du, dv, label = jet._difference_winds(data)

        assert label == "250 hPa"
        np.testing.assert_allclose(du, data["du"])
        np.testing.assert_allclose(dv, data["dv"])

    def test_one_map_column_keeps_the_series_wide(self) -> None:
        r'''Series panels keep their least width under one map column.'''
        layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 1, 1)

        widths = [panel[2] for panel in layout["series"]]
        np.testing.assert_allclose(widths, jet.SERIES_PANEL_MIN_IN)

    def test_match_cores_with_empty_profiles(self) -> None:
        r'''Unmatched cores are counted as lost or new.'''
        assert jet.match_cores([], []) == ([], 0, 0)
        assert jet.match_cores([(45.0, 30.0)], []) == ([], 1, 0)
        assert jet.match_cores([], [(45.0, 30.0)]) == ([], 0, 1)
