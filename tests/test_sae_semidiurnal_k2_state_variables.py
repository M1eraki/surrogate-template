# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_k2_state_variables.py.

Covers the blockwise hourly means of analysis fields, the pooled
contrast and its wavenumber-2 part, the comparison table, the profile
and map figures, and end-to-end runs on a synthetic migrating tide in
which every variable level is the feature's wave moved east by a known
shift, so that coherence, crest shift, r_k2 and R2 are known exactly.
'''

# System modules
import argparse
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh

# Internal modules
from evaluation.sae import semidiurnal_contrast_wavenumber2 as k2
from evaluation.sae import semidiurnal_k2_state_variables as sv


SEED = 19921225
FEATURES = [7, 3]
LONGITUDE = 5.625 * np.arange(64)
LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LEVELS = [50, 200, 500, 850]
VAR_NAMES = ["geopotential", "temperature", "u_component_of_wind",
             "v_component_of_wind", "vertical_velocity",
             "10m_u_component_of_wind", "10m_v_component_of_wind",
             k2.MSLP_VARIABLE, "2m_temperature"]
# Crest of every field east of the feature's, degrees; levels add p/100.
SHIFTS = {"U10": 10.0, "V10": -20.0, "T2m": 30.0, "MSLP": -45.0,
          "U": 0.0, "V": 20.0, "T": -30.0, "W": 60.0}
# Background and wave amplitude in analysis units (MSLP in Pa).
BACKGROUND = {"U10": (3.0, 0.2), "V10": (-1.0, 0.2),
              "T2m": (285.0, 0.5), "MSLP": (101000.0, 100.0),
              "U": (10.0, 0.3), "V": (0.5, 0.3), "T": (250.0, 0.2),
              "W": (0.0, 0.01)}
PHASE = 0.7
STEM = "semidiurnal_k2_state_variables_7_3_20200101_20200103"


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_times(n_days: int, start: str = "2020-01-01") -> np.ndarray:
    r'''Six-hourly times of ``n_days`` days.'''
    return pd.date_range(start, periods=4 * n_days, freq="6h").values


def _shift(name: str, level: int | None) -> float:
    r'''Known crest shift of a field east of feature 7, degrees.'''
    return SHIFTS[name] + (0.0 if level is None else level / 100.0)


def _wave(times: np.ndarray, shift: float) -> np.ndarray:
    r'''Migrating S2 of cos(latitude) moved east by ``shift``.

    Returns ``(time, 64, 32)``; its contrast is
    ``cos(phi) cos(2 (lambda - shift) - PHASE)``.
    '''
    lam = np.deg2rad(LONGITUDE - shift)[None, :, None]
    phi = np.deg2rad(LATITUDE)[None, None, :]
    hours = pd.DatetimeIndex(times).hour.to_numpy(float)[:, None, None]
    sun = 2.0 * np.pi * hours / 24.0
    return np.cos(phi) * np.cos(2.0 * (lam + sun) - PHASE)


def _daily_noise(times: np.ndarray, scale: float) -> np.ndarray:
    r'''Noise constant within each day, cancelled by the contrast.'''
    rng = np.random.default_rng(seed=SEED)
    stamps = pd.DatetimeIndex(times)
    day = (stamps.normalize() - stamps[0].normalize()).days.to_numpy()
    return scale * rng.normal(size=(day.max() + 1, 64, 32))[day]


def _make_field(times: np.ndarray, name: str,
                level: int | None) -> np.ndarray:
    r'''Background, the shifted wave and daily noise of a field.'''
    mean, amplitude = BACKGROUND[name]
    return (mean + amplitude * _wave(times, _shift(name, level))
            + _daily_noise(times, 0.5 * amplitude))


def _create_analysis(
        path: pathlib.Path,
        times: np.ndarray,
        levels: list[int] = LEVELS,
        latitude: np.ndarray = LATITUDE,
) -> pathlib.Path:
    r'''Analysis zarr whose fields are the shifted synthetic waves.'''
    truth = np.zeros((len(times), len(VAR_NAMES), len(levels), 64, 32),
                     dtype=np.float32)
    for variable, name in sv.SURFACE_VARIABLES:
        truth[:, VAR_NAMES.index(variable)] = _make_field(
            times, name, None)[:, None]
    for variable, name in sv.LEVEL_VARIABLES:
        for index, level in enumerate(levels):
            truth[:, VAR_NAMES.index(variable), index] = _make_field(
                times, name, level)
    xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude",
                    "latitude"), truth)},
        coords={"time": np.asarray(times).astype("datetime64[ns]"),
                "var_name": VAR_NAMES, "level": levels,
                "longitude": LONGITUDE, "latitude": latitude},
    ).to_zarr(path, consolidated=True)
    return path


def _create_activations(path: pathlib.Path,
                        times: np.ndarray) -> pathlib.Path:
    r'''Feature 7 = +0.01 wave, 3 = -0.02 wave, 9 silent, on tokens.'''
    pooled = k2.patch_mean(_wave(times, 0.0), LATITUDE)
    values = np.stack([-0.02 * pooled + 1.0, np.zeros_like(pooled),
                       0.01 * pooled + 2.0], axis=1)
    np.savez(path, times=np.asarray(times).astype("datetime64[ns]"),
             features=np.array([3, 9, 7]), activations=values)
    return path


def _create_inputs(
        tmp_path: pathlib.Path,
        levels: list[int] = LEVELS,
) -> dict[str, pathlib.Path]:
    r'''Three analysis days; activations lack 01-02 06 UTC.'''
    times = _make_times(3)
    return {
        "analysis": _create_analysis(tmp_path / "analysis.zarr", times,
                                     levels),
        "activations": _create_activations(tmp_path / "acts.npz",
                                           np.delete(times, 5)),
    }


def _run_main(
        tmp_path: pathlib.Path,
        paths: dict[str, pathlib.Path],
        *extra: str,
) -> pd.DataFrame:
    r'''Run ``main`` on the synthetic inputs, outputs in ``out``.'''
    return sv.main([
        "--features", *(str(feature) for feature in FEATURES),
        "--plot-features", "7",
        "--activations-path", str(paths["activations"]),
        "--analysis-path", str(paths["analysis"]),
        "--map-levels", "850", "200", "--block-times", "5",
        "--output-dir", str(tmp_path / "out"), "--dpi", "20", *extra,
    ])


def _token_weights() -> np.ndarray:
    r'''cos(latitude) of the token rows, (32, 16).'''
    lat = LATITUDE.reshape(16, 2).mean(axis=1)
    return np.broadcast_to(np.cos(np.deg2rad(lat)), (32, 16))


def _make_variable_fields() -> dict[str, dict]:
    r'''Random D and D_k2 of every surface and level field.'''
    rng = np.random.default_rng(seed=SEED)
    fields = {}
    for _, name in sv.SURFACE_VARIABLES:
        d = rng.normal(size=(1, 32, 16))
        fields[name] = {"levels": None, "d": d,
                        "k2": k2.keep_wavenumber(d, axis=-2),
                        "units": sv.UNITS[name]}
    for _, name in sv.LEVEL_VARIABLES:
        d = rng.normal(size=(len(LEVELS), 32, 16))
        fields[name] = {"levels": list(LEVELS), "d": d,
                        "k2": k2.keep_wavenumber(d, axis=-2),
                        "units": sv.UNITS[name]}
    return fields


def _make_feature_fields() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    r'''Random D and D_k2 of features 7 and 3.'''
    rng = np.random.default_rng(seed=SEED + 1)
    fields = {}
    for feature in FEATURES:
        d = rng.normal(size=(32, 16))
        fields[feature] = (d, k2.keep_wavenumber(d))
    return fields


def _make_table() -> pd.DataFrame:
    r'''Comparison table of the random fields.'''
    return sv.comparison_table(_make_feature_fields(),
                               _make_variable_fields(), _token_weights(),
                               2)


def _make_analysis_dataset(levels: list[int] = LEVELS) -> xr.Dataset:
    r'''In-memory analysis with known values: time + level/1000.'''
    n_times = 8
    truth = np.zeros((n_times, 2, len(levels), 64, 32))
    truth += np.arange(n_times)[:, None, None, None, None]
    truth += (np.asarray(levels) / 1000.0)[None, None, :, None, None]
    truth[:, 1] *= -1.0
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude",
                    "latitude"), truth)},
        coords={"time": _make_times(2), "var_name": ["a", "b"],
                "level": levels},
    )


def _close() -> None:
    r'''Close every figure.'''
    plt.close("all")


def _map_axes(figure: plt.Figure) -> list[plt.Axes]:
    r'''Map axes of ``plot_maps``, in drawing order (bars left out).'''
    return [axis for axis in figure.axes
            if any(isinstance(item, QuadMesh)
                   for item in axis.collections)
            and axis.get_ylabel() == ""]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestStateVariablesFunctional:
    r'''End-to-end runs on synthetic shifted tides.'''

    def test_main_writes_tables_fields_and_figures(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''CSV, NetCDF, profile and map PNG and PDF of feature 7.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        _close()

        out = tmp_path / "out"
        assert (out / f"{STEM}.csv").is_file()
        assert (out / f"{STEM}.nc").is_file()
        for kind in ("profiles", "maps"):
            for suffix in (".png", ".pdf"):
                assert (out / f"{STEM}_7_{kind}{suffix}").is_file()
        assert not list(out.glob(f"{STEM}_3_*"))

    def test_main_recovers_every_known_shift(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''|gamma| 1 and the set crest shift for every field level.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        _close()

        rows = table[table["feature"] == 7]
        assert len(rows) == 4 + 4 * len(LEVELS)
        for row in rows.itertuples():
            level = None if pd.isna(row.level) else int(row.level)
            assert row.coherence == pytest.approx(1.0, abs=1e-4)
            assert row.crest_shift_deg == pytest.approx(
                _shift(row.variable, level), abs=0.02)
            assert row.local_time_lag_h == pytest.approx(
                row.crest_shift_deg / 15.0)

    def test_main_r_k2_is_coherence_times_cosine(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''r_k2 = cos(2 shift) for feature 7, its negative for 3.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        _close()

        seven = table[table["feature"] == 7].reset_index(drop=True)
        three = table[table["feature"] == 3].reset_index(drop=True)
        np.testing.assert_allclose(
            seven["r_k2"], np.cos(np.deg2rad(2.0 * seven["crest_shift_deg"])),
            atol=1e-4,
        )
        np.testing.assert_allclose(three["r_k2"], -seven["r_k2"],
                                   atol=1e-4)
        np.testing.assert_allclose(
            np.abs(np.abs(three["crest_shift_deg"]
                          - seven["crest_shift_deg"]) - 90.0),
            0.0, atol=0.02,
        )

    def test_main_contrast_is_pure_wavenumber2(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Daily noise cancels on complete days: R2 = 1 everywhere.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        _close()

        np.testing.assert_allclose(table["R2"], 1.0, atol=1e-6)
        assert set(table["n_days"]) == {2}

    def test_main_netcdf_holds_surface_and_level_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Surface maps (lat, lon); level maps (level, lat, lon).'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        _close()

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        assert saved["D_U10_k2"].dims == ("latitude", "longitude")
        assert saved["D_W_k2"].dims == ("level", "latitude", "longitude")
        assert saved["level"].values.tolist() == LEVELS
        assert saved["D_MSLP"].attrs["units"] == "hPa"
        assert saved["D_T"].attrs["units"] == "K"
        assert saved["D_7_k2"].shape == (16, 32)
        assert saved.attrs["n_days"] == 2
        assert "not the full semidiurnal tide" in saved.attrs["description"]
        saved.close()

    def test_main_mslp_contrast_is_in_hpa(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The 100 Pa wave gives an MSLP contrast below 1 hPa.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        _close()

        rms = table[(table["variable"] == "MSLP")
                    & (table["feature"] == 7)]["k2_rms"].iloc[0]
        assert 0.3 < rms < 1.0

    def test_main_prints_every_variable_once_per_feature(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''The ranking lists the 8 variables at their best level.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        _close()

        printed = capsys.readouterr().out
        assert "2 complete days" in printed
        assert printed.count("Feature #7:") == 1
        for name in ("U10", "V10", "T2m", "MSLP"):
            assert printed.count(f"  {name} ") == 2
        for name in ("U", "V", "T", "W"):
            assert printed.count(f"  {name} ") == 2

    def test_main_without_plot_features_draws_nothing(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An empty --plot-features writes only the CSV and NetCDF.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths, "--plot-features")
        _close()

        assert sorted(p.suffix for p in (tmp_path / "out").iterdir()) \
            == [".csv", ".nc"]

    def test_plots_write_vector_pdfs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Both PDFs embed TrueType text and no Type 3 fonts.'''
        table = _make_table()

        sv.plot_profiles(table, 7, tmp_path / "p.png", 20)
        sv.plot_maps(7, _make_feature_fields()[7][1], 0.3,
                     _make_variable_fields(), table, [850],
                     tmp_path / "m.png", 20)
        _close()

        for name in ("p.pdf", "m.pdf"):
            pdf = (tmp_path / name).read_bytes()
            assert b"/FontFile2" in pdf
            assert b"/Type3" not in pdf


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestStateVariablesUnittest:
    r'''Isolated tests of the reader, table and figures.'''

    def test_parser_defaults(self) -> None:
        r'''Both features compared, #6242 drawn, four map levels.'''
        args = sv.build_parser().parse_args([])

        assert args.features == [6242, 4208]
        assert args.plot_features == [6242]
        assert args.map_levels == [850, 500, 200, 50]
        assert args.block_times == 200
        assert (args.start_time, args.end_time) == ("2020-01-01T00",
                                                    "2021-01-01T00")

    def test_hourly_field_means_average_each_slot(self) -> None:
        r'''Slot means of the chosen levels, in the requested order.'''
        dataset = _make_analysis_dataset()
        slots = np.arange(8) % 4

        means = sv.hourly_field_means(dataset, "a", np.arange(8), slots,
                                      [850, 50], block_times=3)

        assert means.shape == (4, 2, 64, 32)
        np.testing.assert_allclose(means[:, 0, 0, 0],
                                   np.arange(4) + 2.0 + 0.85)
        np.testing.assert_allclose(means[:, 1, 0, 0],
                                   np.arange(4) + 2.0 + 0.05)

    def test_hourly_field_means_block_size_does_not_matter(self) -> None:
        r'''One block or many give the same means.'''
        dataset = _make_analysis_dataset()
        slots = np.arange(8) % 4

        small = sv.hourly_field_means(dataset, "b", np.arange(8), slots,
                                      LEVELS, block_times=1)
        large = sv.hourly_field_means(dataset, "b", np.arange(8), slots,
                                      LEVELS, block_times=100)

        np.testing.assert_allclose(small, large)

    def test_hourly_field_means_surface_reads_first_level(self) -> None:
        r'''levels=None reads level index 0 only.'''
        dataset = _make_analysis_dataset()

        means = sv.hourly_field_means(dataset, "b", np.arange(4),
                                      np.arange(4), None)

        assert means.shape == (4, 1, 64, 32)
        np.testing.assert_allclose(means[:, 0, 0, 0],
                                   -(np.arange(4) + 0.05))

    def test_contrast_maps_match_the_contrast_script(self) -> None:
        r'''Pool, contrast and k2 filter as semidiurnal_contrast_k2.'''
        rng = np.random.default_rng(seed=SEED)
        hourly_values = rng.normal(size=(4, 3, 64, 32))

        d, wave = sv.contrast_maps(hourly_values, LATITUDE)

        expected = k2.semidiurnal_contrast(
            k2.patch_mean(hourly_values[:, 1], LATITUDE)).reshape(32, 16)
        np.testing.assert_allclose(d[1], expected, atol=1e-12)
        np.testing.assert_allclose(wave[1], k2.keep_wavenumber(expected),
                                   atol=1e-12)

    def test_comparison_table_rows_and_values(self) -> None:
        r'''One row per feature and field level; values as computed.'''
        features = _make_feature_fields()
        variables = _make_variable_fields()
        weights = _token_weights()

        table = sv.comparison_table(features, variables, weights, 2)

        assert list(table.columns) == list(sv.COLUMNS)
        assert len(table) == 2 * (4 + 4 * len(LEVELS))
        assert table[table["variable"] == "T2m"]["level"].isna().all()
        row = sv._row_of(table[table["feature"] == 3], "W", 500)
        wave = variables["W"]["k2"][LEVELS.index(500)]
        gamma, shift = k2.wave_coherence(wave, features[3][1], weights)
        assert row["coherence"] == pytest.approx(gamma)
        assert row["crest_shift_deg"] == pytest.approx(shift)
        assert row["r_k2"] == pytest.approx(
            gamma * np.cos(np.deg2rad(2.0 * shift)))
        assert row["units"] == "Pa s-1"

    def test_plot_profiles_panels_and_legend(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three lettered panels; shift ticks carry the hours.'''
        figure = sv.plot_profiles(_make_table(), 7, tmp_path / "p.png",
                                  20)

        letters = [axis._left_title.get_text() for axis in figure.axes]
        ticks = [label.get_text()
                 for label in figure.axes[2].get_xticklabels()]
        legend = [text.get_text() for text in figure.legends[0].texts]
        limits = figure.axes[2].get_xlim()
        _close()
        assert letters == ["(a)", "(b)", "(c)"]
        assert ticks[1] == "\N{MINUS SIGN}45\n\N{MINUS SIGN}3 h"
        assert legend == ["U / U10", "V / V10", "T / T2m", "W", "MSLP"]
        assert limits == sv.SHIFT_LIMITS

    def test_plot_profiles_marks_the_surface_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four markers per panel sit at the surface pressure.'''
        figure = sv.plot_profiles(_make_table(), 7, tmp_path / "p.png",
                                  20)

        at_surface = [
            line for line in figure.axes[1].get_lines()
            if np.allclose(line.get_ydata(), sv.SURFACE_PRESSURE)
            and line.get_marker() in ("s", "*")
        ]
        _close()
        assert len(at_surface) == 4

    def test_plot_maps_panels_bars_and_notes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Feature map and one W map per level, a bar and a note each.'''
        table = _make_table()

        figure = sv.plot_maps(7, _make_feature_fields()[7][1], 0.3,
                              _make_variable_fields(), table,
                              [850, 500, 200, 50], tmp_path / "m.png", 20)

        maps = _map_axes(figure)
        titles = [axis._left_title.get_text() for axis in maps]
        notes = [[text.get_text() for text in axis.texts] for axis in maps]
        n_axes = len(figure.axes)
        _close()
        assert len(maps) == 5
        assert n_axes == 10
        assert titles == ["(a) Feature #7", "(b) W 850 hPa",
                          "(c) W 500 hPa", "(d) W 200 hPa", "(e) W 50 hPa"]
        assert [len(texts) for texts in notes] == [1] * 5
        assert all(texts[0].startswith("r = ") for texts in notes[1:])
        assert not any("gamma" in texts[0] for texts in notes)

    def test_plot_maps_centres_feature_above_two_columns(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Feature centred on top; W maps two per row, reading order.'''
        figure = sv.plot_maps(7, _make_feature_fields()[7][1], 0.3,
                              _make_variable_fields(), _make_table(),
                              [850, 500, 200, 50], tmp_path / "m.png", 20)

        boxes = [axis.get_position() for axis in _map_axes(figure)]
        _close()
        top, first, second, third, fourth = boxes
        assert 0.5 * (top.x0 + top.x1) == pytest.approx(
            0.5 * (first.x0 + second.x1))
        assert top.y0 > first.y1
        assert first.y0 == pytest.approx(second.y0)
        assert third.y0 == pytest.approx(fourth.y0)
        assert third.y1 < first.y0
        assert (first.x0, second.x0) == pytest.approx((third.x0,
                                                       fourth.x0))
        assert second.x0 > first.x1

    def test_plot_maps_scales_are_symmetric_per_panel(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every map has its own zero-centred norm at its maximum.'''
        variables = _make_variable_fields()

        figure = sv.plot_maps(7, _make_feature_fields()[7][1], 0.3,
                              variables, _make_table(), [500],
                              tmp_path / "m.png", 20)

        norms = {}
        for axis in figure.axes:
            title = axis._left_title.get_text()
            meshes = [item for item in axis.collections
                      if isinstance(item, QuadMesh)]
            if title and meshes:
                norms[title] = meshes[0].norm
        _close()
        w500 = norms["(b) W 500 hPa"]
        expected = np.abs(variables["W"]["k2"][LEVELS.index(500)]).max()
        assert w500.vmax == pytest.approx(expected)
        assert w500.vmin == -w500.vmax

    def test_break_wraps_splits_jumps_across_ninety(self) -> None:
        r'''A jump from +89 to -89 deg gets a gap; small steps do not.'''
        x, y = sv._break_wraps(np.array([10.0, 30.0, 89.0, -89.0]),
                               np.arange(4.0))

        assert np.isnan(x).sum() == 1
        assert np.isnan(x[3]) and np.isnan(y[3])

    def test_small_helpers(self) -> None:
        r'''Labels, ticks, level positions and signs.'''
        item = {"levels": [50, 850]}

        assert sv._field_label("W", 500) == "W 500 hPa"
        assert sv._field_index(item, 850) == 1
        assert sv._field_index({"levels": None}, None) == 0
        assert sv._shift_tick(0) == "0\n0 h"
        assert sv._shift_tick(90) == "90\n+6 h"
        assert sv._sign("-1") == "\N{MINUS SIGN}1"

    def test_level_helpers(self) -> None:
        r'''Analysis levels sorted; positions follow the stored order.'''
        dataset = _make_analysis_dataset([850, 50, 500])

        assert sv._analysis_levels(dataset) == [50, 500, 850]
        assert sv._level_indices(dataset, [50, 850]) == [1, 0]
        assert sv._level_indices(dataset, None) == [0]

    def test_report_lines_rank_variables_by_coherence(self) -> None:
        r'''One line per variable and feature, best coherence first.'''
        table = _make_table()

        lines = sv._report_lines(table)

        assert len(lines) == 2 * (2 + 8)
        values = [float(line.split()[-5]) for line in lines[2:10]]
        assert values == sorted(values, reverse=True)

    def test_fields_dataset_without_levels_of_features(self) -> None:
        r'''Feature maps (lat, lon) in SAE activation units.'''
        args = argparse.Namespace(activations_path=pathlib.Path("a"),
                                  analysis_path=pathlib.Path("b"))
        times = np.array(_make_times(1), dtype="datetime64[h]")

        data = sv._fields_dataset(_make_feature_fields(),
                                  _make_variable_fields(), LATITUDE,
                                  times, args)

        assert data["D_3"].attrs["units"] == "SAE activation"
        assert data["D_V"].shape == (len(LEVELS), 16, 32)
        np.testing.assert_allclose(data["D_3_k2"].values,
                                   _make_feature_fields()[3][1].T)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestStateVariablesErrors:
    r'''Invalid inputs fail with clear errors.'''

    def test_hourly_field_means_missing_variable(self) -> None:
        r'''An absent var_name raises KeyError.'''
        with pytest.raises(KeyError, match="absent"):
            sv.hourly_field_means(_make_analysis_dataset(), "z",
                                  np.arange(4), np.arange(4), None)

    def test_hourly_field_means_missing_level(self) -> None:
        r'''An absent level raises KeyError.'''
        with pytest.raises(KeyError, match="Level 925"):
            sv.hourly_field_means(_make_analysis_dataset(), "a",
                                  np.arange(4), np.arange(4), [925])

    def test_hourly_field_means_slots_mismatch(self) -> None:
        r'''Indices and slots of different lengths raise.'''
        with pytest.raises(ValueError, match="slots"):
            sv.hourly_field_means(_make_analysis_dataset(), "a",
                                  np.arange(4), np.arange(3), None)

    def test_hourly_field_means_empty_slot(self) -> None:
        r'''A slot without any time raises.'''
        with pytest.raises(ValueError, match="needs a time"):
            sv.hourly_field_means(_make_analysis_dataset(), "a",
                                  np.arange(3), np.arange(3), None)

    @pytest.mark.parametrize("argv, match", [
        (["--plot-features", "1"], "among --features"),
        (["--map-levels", "850", "850"], "distinct"),
        (["--block-times", "0"], "block-times"),
        (["--dpi", "0"], "dpi"),
    ])
    def test_validate_args_rejects_bad_options(
            self,
            argv: list[str],
            match: str,
    ) -> None:
        r'''Undrawable features, repeated levels, bad sizes.'''
        args = sv.build_parser().parse_args(argv)

        with pytest.raises(ValueError, match=match):
            sv._validate_args(args)

    def test_main_rejects_absent_map_level(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A map level missing from the analysis raises.'''
        paths = _create_inputs(tmp_path)

        with pytest.raises(ValueError, match="not analysis levels"):
            _run_main(tmp_path, paths, "--map-levels", "925")

    def test_main_rejects_north_to_south_grid(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Decreasing latitudes raise before any field is read.'''
        times = _make_times(1)
        paths = {
            "analysis": _create_analysis(tmp_path / "a.zarr", times,
                                         latitude=LATITUDE[::-1]),
            "activations": _create_activations(tmp_path / "b.npz", times),
        }

        with pytest.raises(ValueError, match="south to north"):
            _run_main(tmp_path, paths)

    def test_plot_profiles_unknown_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A feature without rows raises.'''
        with pytest.raises(ValueError, match="No comparison"):
            sv.plot_profiles(_make_table(), 99, tmp_path / "p.png")

    def test_row_and_field_lookups(self) -> None:
        r'''Missing rows and levels raise KeyError.'''
        table = _make_table()

        with pytest.raises(KeyError, match="U 925 hPa"):
            sv._row_of(table, "U", 925)
        with pytest.raises(KeyError, match="No level"):
            sv._field_index({"levels": [50]}, 850)

    def test_validate_map_levels(self) -> None:
        r'''Absent map levels are listed.'''
        with pytest.raises(ValueError, match=r"\[925\]"):
            sv._validate_map_levels([850, 925], [500, 850])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestStateVariablesEdgeCases:
    r'''Boundary inputs.'''

    def test_plot_maps_odd_level_count_starts_a_new_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three levels: the third map sits alone under the first.'''
        figure = sv.plot_maps(7, _make_feature_fields()[7][1], 0.3,
                              _make_variable_fields(), _make_table(),
                              [850, 500, 200], tmp_path / "m.png", 20)

        boxes = [axis.get_position() for axis in _map_axes(figure)]
        _close()
        assert len(boxes) == 4
        assert boxes[3].x0 == pytest.approx(boxes[1].x0)
        assert boxes[3].y1 < boxes[1].y0

    def test_single_level_analysis(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One pressure level: one row per level variable, maps drawn.'''
        paths = _create_inputs(tmp_path, levels=[850])

        table = sv.main([
            "--features", "7", "--plot-features", "7",
            "--activations-path", str(paths["activations"]),
            "--analysis-path", str(paths["analysis"]),
            "--map-levels", "850", "--output-dir",
            str(tmp_path / "out"), "--dpi", "20",
        ])
        _close()

        assert len(table) == 8
        assert table["coherence"].min() == pytest.approx(1.0, abs=1e-4)

    def test_field_without_wave_has_nan_coherence(self) -> None:
        r'''A zero field gives NaN coherence and drops from the ranking.'''
        variables = _make_variable_fields()
        variables["W"]["d"] = np.zeros_like(variables["W"]["d"])
        variables["W"]["k2"] = np.zeros_like(variables["W"]["k2"])

        table = sv.comparison_table(_make_feature_fields(), variables,
                                    _token_weights(), 1)
        lines = sv._report_lines(table)

        assert table[table["variable"] == "W"]["coherence"].isna().all()
        assert not any(line.startswith("  W ") for line in lines)
        assert len(lines) == 2 * (2 + 7)
