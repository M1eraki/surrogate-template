# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_contrast_wavenumber2.py.

Covers the activation reader, the complete-day times, the hourly means,
the cos(latitude)-weighted 2 x 2 patch mean, the signed semidiurnal
contrast, the wavenumber-2 filter and its energy share, the statistics
table, the MSLP reader, the 2 x 3 figure with its vector PDF, and an
end-to-end run on a synthetic migrating semidiurnal tide whose
wavenumber-2 part, correlations and R2 are known in closed form.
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
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import plot_sae_leading_feature_coverage as leading
from evaluation.sae import semidiurnal_contrast_wavenumber2 as k2


SEED = 19921225
FEATURES = [7, 3]
STORED_FEATURES = [3, 9, 7]
GRID_STEP = 5.625
LONGITUDE = GRID_STEP * np.arange(64)
LATITUDE = np.linspace(-87.1875, 87.1875, 32)
# Synthetic tide in Pa: migrating S2 (k = 2), standing k = 3 semidiurnal,
# zonally uniform S2, migrating S1 and day-to-day noise.  Stored as
# float32 like the analysis: closed-form checks hold to ~1e-4 hPa.
S2_PA = 120.0
K3_PA = 30.0
PHASE = 0.7
STEM = "semidiurnal_contrast_k2_7_3_mslp_20200101_20200104"


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_times(n_days: int, start: str = "2020-01-01") -> np.ndarray:
    r'''Six-hourly times of ``n_days`` days.'''
    return pd.date_range(start, periods=4 * n_days, freq="6h").values


def _make_mslp(times: np.ndarray) -> np.ndarray:
    r'''Synthetic MSLP in Pa, ``(time, 64, 32)``, float32 as stored.'''
    rng = np.random.default_rng(seed=SEED)
    lam = np.deg2rad(LONGITUDE)[None, :, None]
    phi = np.deg2rad(LATITUDE)[None, None, :]
    stamps = pd.DatetimeIndex(times)
    hours = stamps.hour.to_numpy(dtype=float)[:, None, None]
    sun = 2.0 * np.pi * hours / 24.0
    day = (stamps.normalize() - stamps[0].normalize()).days.to_numpy()
    noise = rng.normal(scale=200.0, size=(day.max() + 1, 64, 32))
    return (
        101000.0 + 300.0 * np.sin(phi)
        + S2_PA * np.cos(phi) * np.cos(2.0 * (lam + sun) - PHASE)
        + K3_PA * np.cos(phi) * np.cos(3.0 * lam) * np.cos(2.0 * sun)
        + 50.0 * np.cos(phi) * np.cos(2.0 * sun)
        + 40.0 * np.cos(phi) * np.cos(lam + sun)
        + noise[day]
    ).astype(np.float32)


def _make_activations(mslp_pa: np.ndarray) -> np.ndarray:
    r'''Stored features 3, 9, 7 linear in the pooled MSLP (hPa).'''
    hpa = np.asarray(mslp_pa, dtype=np.float64) / 100.0
    pooled = k2.patch_mean(hpa, LATITUDE) - 1010.0
    return np.stack(
        [-0.02 * pooled + 5.0, np.zeros_like(pooled), 0.01 * pooled],
        axis=1,
    )


def _create_activations(
        path: pathlib.Path,
        times: np.ndarray,
        activations: np.ndarray,
        features: list[int] = STORED_FEATURES,
) -> pathlib.Path:
    r'''Write an activation NPZ as semidiurnal_feature_series_online.'''
    np.savez(path, times=np.asarray(times).astype("datetime64[ns]"),
             features=np.asarray(features, dtype=np.int64),
             activations=activations)
    return path


def _create_analysis(
        path: pathlib.Path,
        times: np.ndarray,
        mslp_pa: np.ndarray,
        latitude: np.ndarray = LATITUDE,
) -> pathlib.Path:
    r'''Write an analysis zarr with ``truth`` holding MSLP and Z.'''
    truth = np.zeros((len(times), 2, 2, 64, 32), dtype=np.float32)
    truth[:, 1] = mslp_pa[:, None]
    truth[:, 0] = 5.0e4
    xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude",
                    "latitude"), truth)},
        coords={"time": np.asarray(times).astype("datetime64[ns]"),
                "var_name": ["geopotential", k2.MSLP_VARIABLE],
                "level": [500, 850], "longitude": LONGITUDE,
                "latitude": latitude},
    ).to_zarr(path, consolidated=True)
    return path


def _create_inputs(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    r'''Analysis of 5 days, activations of 4 days lacking 01-02 06 UTC.

    Complete in both: 2020-01-01, 03 and 04.
    '''
    analysis_times = _make_times(5)
    mslp = _make_mslp(analysis_times)
    activations = _make_activations(mslp[:16])
    kept = np.delete(np.arange(16), 5)
    return {
        "analysis": _create_analysis(tmp_path / "analysis.zarr",
                                     analysis_times, mslp),
        "activations": _create_activations(
            tmp_path / "acts.npz", analysis_times[:16][kept],
            activations[kept],
        ),
    }


def _run_main(
        tmp_path: pathlib.Path,
        paths: dict[str, pathlib.Path],
        *extra: str,
) -> pd.DataFrame:
    r'''Run ``main`` on the synthetic inputs, outputs in ``out``.'''
    return k2.main([
        "--features", *(str(feature) for feature in FEATURES),
        "--activations-path", str(paths["activations"]),
        "--analysis-path", str(paths["analysis"]),
        "--output-dir", str(tmp_path / "out"), "--dpi", "20", *extra,
    ])


def _expected_mslp_k2() -> np.ndarray:
    r'''Closed-form k = 2 contrast of the synthetic MSLP on tokens, hPa.

    Pooling two cells 5.625 deg apart scales wavenumber k by
    cos(k 5.625 / 2 deg); the latitude pair keeps cos-weighted cos(phi).
    '''
    phi = np.deg2rad(LATITUDE).reshape(16, 2)
    amplitude = (np.cos(phi) ** 2).sum(axis=1) / np.cos(phi).sum(axis=1)
    centres = np.deg2rad(GRID_STEP * (2 * np.arange(32) + 0.5))
    return (S2_PA / 100.0 * np.cos(np.deg2rad(GRID_STEP))
            * np.cos(2.0 * centres - PHASE)[:, None] * amplitude[None])


def _expected_share() -> float:
    r'''Wavenumber-2 share of the synthetic contrast's zonal anomalies.'''
    e2 = (S2_PA * np.cos(np.deg2rad(GRID_STEP))) ** 2
    e3 = (K3_PA * np.cos(np.deg2rad(1.5 * GRID_STEP))) ** 2
    return float(e2 / (e2 + e3))


def _make_fields(features: list[int] = FEATURES) -> dict[str, np.ndarray]:
    r'''Random contrast maps and their k = 2 parts, (32, 16).'''
    rng = np.random.default_rng(seed=SEED)
    fields = {}
    for scale, name in zip((0.01, 0.02, 1.0),
                           [*(str(f) for f in features), k2.MSLP]):
        grid = scale * rng.normal(size=(32, 16))
        fields[f"D_{name}"] = grid
        fields[f"D_{name}_k2"] = k2.keep_wavenumber(grid)
    return fields


def _token_weights() -> np.ndarray:
    r'''cos(latitude) of the token rows, broadcast to (32, 16).'''
    lat = LATITUDE.reshape(16, 2).mean(axis=1)
    return np.broadcast_to(np.cos(np.deg2rad(lat)), (32, 16))


def _plot(tmp_path: pathlib.Path) -> plt.Figure:
    r'''The 2 x 3 figure of the random fields.'''
    fields = _make_fields()
    table = k2.statistics_table(fields, FEATURES, _token_weights(), 5)
    lon_edges, lat_edges = leading.patch_edges()
    return k2.plot_contrast_maps(FEATURES, fields, table, lon_edges,
                                 lat_edges, tmp_path / "maps.png", 20)


def _value(table: pd.DataFrame, statistic: str, field: str) -> float:
    r'''One value of the statistics table.'''
    return k2._statistic(table, statistic, field)


def _mesh(axis: plt.Axes) -> QuadMesh:
    r'''The single colour mesh of a map panel.'''
    meshes = [item for item in axis.collections
              if isinstance(item, QuadMesh)]
    assert len(meshes) == 1
    return meshes[0]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestContrastWavenumber2Functional:
    r'''End-to-end runs on a synthetic semidiurnal tide.'''

    def test_main_writes_figure_netcdf_and_table(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''PNG, PDF, NetCDF and CSV share the stem of the period.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        for suffix in (".png", ".pdf", ".nc", ".csv"):
            assert (tmp_path / "out" / f"{STEM}{suffix}").is_file()

    def test_main_uses_days_complete_in_both_sources(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The day missing one activation and the extra day drop out.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        plt.close("all")

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        assert set(table["n_days"]) == {3}
        assert saved.attrs["n_days"] == 3
        assert saved.attrs["first_time"] == "2020-01-01T00"
        assert saved.attrs["last_time"] == "2020-01-04T18"
        saved.close()

    def test_main_recovers_the_closed_form_wavenumber2_tide(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''D_MSLP_k2 is the pooled migrating S2 in hPa, phase kept.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        np.testing.assert_allclose(saved["D_MSLP_k2"].values.T,
                                   _expected_mslp_k2(), atol=1e-4)
        saved.close()

    def test_main_contrast_cancels_noise_and_diurnal_cycle(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''D_MSLP holds the S2 waves only, without S1 and daily noise.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        contrast = saved["D_MSLP"].values.T
        phi = np.deg2rad(LATITUDE).reshape(16, 2)
        amplitude = (np.cos(phi) ** 2).sum(1) / np.cos(phi).sum(1)
        centres = np.deg2rad(GRID_STEP * (2 * np.arange(32) + 0.5))
        k3_part = (K3_PA / 100.0 * np.cos(np.deg2rad(1.5 * GRID_STEP))
                   * np.cos(3.0 * centres)[:, None] * amplitude)
        expected = (_expected_mslp_k2() + k3_part
                    + 0.5 * np.broadcast_to(amplitude, (32, 16)))
        np.testing.assert_allclose(contrast, expected, atol=1e-4)
        saved.close()

    def test_main_statistics_follow_the_linear_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''r is +1 for 7 and -1 for 3; every R2 is the closed form.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        plt.close("all")

        for suffix in ("", "_k2"):
            assert _value(table, "pearson_r", f"D_7{suffix}") \
                == pytest.approx(1.0, abs=1e-9)
            assert _value(table, "pearson_r", f"D_3{suffix}") \
                == pytest.approx(-1.0, abs=1e-9)
        for name in ("7", "3", k2.MSLP):
            assert _value(table, "R2", f"D_{name}_k2") \
                == pytest.approx(_expected_share(), rel=1e-4)

    def test_main_keeps_the_sign_and_scale_of_each_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''D_3 is -0.02 D_MSLP: no sign flip, no standardisation.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        np.testing.assert_allclose(saved["D_3"].values,
                                   -0.02 * saved["D_MSLP"].values,
                                   atol=1e-12)
        np.testing.assert_allclose(saved["D_7_k2"].values,
                                   0.01 * saved["D_MSLP_k2"].values,
                                   atol=1e-12)
        saved.close()

    def test_main_netcdf_is_on_token_latitudes_and_longitudes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Six (latitude, longitude) maps on the token centres.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        saved = xr.open_dataset(tmp_path / "out" / f"{STEM}.nc")
        assert sorted(saved.data_vars) == sorted(
            ["D_7", "D_7_k2", "D_3", "D_3_k2", "D_MSLP", "D_MSLP_k2"])
        assert saved["D_MSLP"].dims == ("latitude", "longitude")
        assert saved["D_MSLP"].attrs["units"] == "hPa"
        np.testing.assert_allclose(
            saved["longitude"].values,
            GRID_STEP * (2 * np.arange(32) + 0.5), atol=0.01,
        )
        np.testing.assert_allclose(
            saved["latitude"].values,
            LATITUDE.reshape(16, 2).mean(axis=1), atol=0.05,
        )
        assert "not the full semidiurnal tide" in saved.attrs["description"]
        saved.close()

    def test_main_csv_matches_the_returned_table(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four r, three phase rows per k2 feature, then three R2.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        plt.close("all")

        saved = pd.read_csv(tmp_path / "out" / f"{STEM}.csv",
                            keep_default_na=False)
        phase = ["coherence", "crest_shift_deg", "local_time_lag_h"]
        assert list(saved["statistic"]) == (
            ["pearson_r"] * 4 + phase * 2 + ["R2"] * 3
        )
        np.testing.assert_allclose(saved["value"], table["value"])

    def test_main_coherence_of_linear_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''7 = +0.01 MSLP: |gamma| 1, no shift; 3 flips sign: 90 deg.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths)
        plt.close("all")

        for name in ("D_7_k2", "D_3_k2"):
            assert _value(table, "coherence", name) == pytest.approx(
                1.0, abs=1e-9)
        assert _value(table, "crest_shift_deg", "D_7_k2") \
            == pytest.approx(0.0, abs=1e-6)
        assert abs(_value(table, "crest_shift_deg", "D_3_k2")) \
            == pytest.approx(90.0, abs=1e-6)
        assert abs(_value(table, "local_time_lag_h", "D_3_k2")) \
            == pytest.approx(6.0, abs=1e-6)

    def test_main_prints_every_statistic(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''The terminal report lists the days, r and R2.'''
        paths = _create_inputs(tmp_path)

        _run_main(tmp_path, paths)
        plt.close("all")

        printed = capsys.readouterr().out
        assert "3 complete days" in printed
        assert "D_3_k2 vs D_MSLP_k2" in printed
        assert "r = -1.000" in printed
        assert f"R2 = {100.0 * _expected_share():.1f}%" in printed

    def test_main_end_time_is_exclusive(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An end at 2020-01-04 00 UTC leaves days 01 and 03.'''
        paths = _create_inputs(tmp_path)

        table = _run_main(tmp_path, paths, "--end-time", "2020-01-04T00")
        plt.close("all")

        assert set(table["n_days"]) == {2}
        assert (tmp_path / "out" / (
            "semidiurnal_contrast_k2_7_3_mslp_20200101_20200103.csv"
        )).is_file()

    def test_plot_writes_png_and_vector_pdf(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The PDF embeds TrueType text and no Type 3 fonts.'''
        figure = _plot(tmp_path)
        plt.close(figure)

        pdf = (tmp_path / "maps.pdf").read_bytes()
        assert (tmp_path / "maps.png").is_file()
        assert b"/FontFile2" in pdf
        assert b"/Type3" not in pdf


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestContrastWavenumber2Unittest:
    r'''Isolated tests of the readers, decomposition and figure.'''

    def test_parser_defaults_cover_2020_and_both_features(self) -> None:
        r'''Defaults: #6242 and #4208, 2020, 300 dpi, analysis 2020-22.'''
        args = k2.build_parser().parse_args([])

        assert args.features == [6242, 4208]
        assert (args.start_time, args.end_time) == ("2020-01-01T00",
                                                    "2021-01-01T00")
        assert args.dpi == 300
        assert args.analysis_path.name.endswith("2020_2022.zarr")
        assert args.activations_path.parent == args.output_dir

    def test_load_activations_picks_features_in_order(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Features 7 then 3 come from stored columns 2 and 0.'''
        rng = np.random.default_rng(seed=SEED)
        values = rng.random((8, 3, 512)).astype(np.float32)
        path = _create_activations(tmp_path / "a.npz", _make_times(2),
                                   values)

        times, acts = k2.load_activations(path, [7, 3], "2020-01-01",
                                          "2021-01-01")

        assert acts.dtype == np.float64
        assert times.dtype == np.dtype("datetime64[h]")
        np.testing.assert_allclose(acts, values[:, [2, 0]])

    def test_load_activations_keeps_the_period_and_sorts(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Times before the start or at the end drop; order rises.'''
        times = _make_times(3)
        values = np.arange(12, dtype=np.float32)[:, None, None] \
            * np.ones((1, 3, 512), dtype=np.float32)
        order = np.arange(12)[::-1]
        path = _create_activations(tmp_path / "a.npz", times[order],
                                   values[order])

        kept, acts = k2.load_activations(path, [9], "2020-01-01T06",
                                         "2020-01-03T00")

        assert [str(t) for t in kept[[0, -1]]] == ["2020-01-01T06",
                                                   "2020-01-02T18"]
        np.testing.assert_allclose(acts[:, 0, 0], np.arange(1, 8))

    def test_complete_times_intersects_and_keeps_whole_days(self) -> None:
        r'''Only days with all four hours in every set remain.'''
        first = _make_times(3)
        second = np.delete(_make_times(4), 6)

        times = k2.complete_times(first, second)

        assert times.dtype == np.dtype("datetime64[h]")
        assert [str(t) for t in times[::4]] == ["2020-01-01T00",
                                                "2020-01-03T00"]
        assert times.size == 8

    def test_complete_times_ignores_other_hours(self) -> None:
        r'''Extra 03 UTC times neither complete nor enter a day.'''
        six_hourly = _make_times(1)
        three_hourly = pd.date_range("2020-01-01", periods=8,
                                     freq="3h").values

        times = k2.complete_times(six_hourly, three_hourly)

        assert [int(pd.Timestamp(t).hour) for t in times] == [0, 6, 12, 18]

    def test_hourly_means_average_each_hour(self) -> None:
        r'''Each slot is the mean of its hour over the days.'''
        values = np.arange(24.0).reshape(12, 2)

        means = k2.hourly_means(values, _make_times(3))

        np.testing.assert_allclose(means[:, 0], [8.0, 10.0, 12.0, 14.0])
        assert means.shape == (4, 2)

    def test_patch_mean_weights_latitudes_by_cosine(self) -> None:
        r'''A token is the cos-weighted mean of its 2 x 2 cells.'''
        rng = np.random.default_rng(seed=SEED)
        field = rng.normal(size=(64, 32))
        weights = np.cos(np.deg2rad(LATITUDE))

        pooled = k2.patch_mean(field, LATITUDE)

        for token in (0, 17, 511, 260):
            i, j = divmod(token, 16)
            block = field[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            w = weights[2 * j:2 * j + 2]
            expected = (block * w).sum() / (2.0 * w.sum())
            assert pooled[token] == pytest.approx(expected, rel=1e-12)

    def test_patch_mean_differs_from_plain_mean_near_poles(self) -> None:
        r'''The polar patch leans to its lower-latitude row.'''
        field = np.zeros((64, 32))
        field[:, 1] = 1.0

        pooled = k2.patch_mean(field, LATITUDE)

        assert pooled[0] > corr.pool_to_tokens(field)[0] == 0.5

    def test_patch_mean_keeps_leading_axes(self) -> None:
        r'''(hour, 64, 32) pools to (hour, 512).'''
        field = np.ones((4, 64, 32))

        pooled = k2.patch_mean(field, LATITUDE)

        assert pooled.shape == (4, 512)
        np.testing.assert_allclose(pooled, 1.0)

    def test_semidiurnal_contrast_is_signed_quarter_sum(self) -> None:
        r'''(X00 + X12 - X06 - X18) / 4, negative values kept.'''
        hourly_values = np.array([[1.0, 0.0], [3.0, 0.0],
                                  [1.0, 0.0], [3.0, 8.0]])

        contrast = k2.semidiurnal_contrast(hourly_values)

        np.testing.assert_allclose(contrast, [-1.0, -2.0])

    def test_keep_wavenumber_returns_wave2_with_amplitude_and_phase(
            self,
    ) -> None:
        r'''Every latitude keeps its own wavenumber-2 wave exactly.'''
        lam = np.deg2rad(11.25 * np.arange(32))[:, None]
        phase = np.linspace(0.0, 3.0, 16)[None]
        amplitude = np.linspace(0.5, 2.0, 16)[None]
        wave = amplitude * np.cos(2.0 * lam - phase)
        field = (wave + 3.0 + np.sin(lam) + 0.4 * np.cos(3.0 * lam)
                 + 0.1 * np.cos(16.0 * lam))

        kept = k2.keep_wavenumber(field)

        np.testing.assert_allclose(kept, wave, atol=1e-12)

    def test_keep_wavenumber_along_another_axis(self) -> None:
        r'''axis=1 filters along the second axis.'''
        lam = np.deg2rad(11.25 * np.arange(32))
        field = np.stack([np.cos(2.0 * lam) + np.cos(lam)] * 3)

        kept = k2.keep_wavenumber(field, axis=1)

        np.testing.assert_allclose(kept[1], np.cos(2.0 * lam), atol=1e-12)

    def test_wavenumber_fraction_weights_latitudes(self) -> None:
        r'''k2 at one latitude, k3 at another: R = w0 / (w0 + w1).'''
        lam = np.deg2rad(11.25 * np.arange(32))
        contrast = np.stack([np.cos(2.0 * lam) + 1.0, np.cos(3.0 * lam)],
                            axis=1)
        weights = np.array([[3.0, 1.0]])

        share = k2.wavenumber_fraction(contrast, k2.keep_wavenumber(
            contrast), weights)

        assert share == pytest.approx(0.75, rel=1e-12)

    def test_wavenumber_fraction_is_one_for_pure_wave2(self) -> None:
        r'''A wavenumber-2 wave plus zonal means gives R = 1.'''
        lam = np.deg2rad(11.25 * np.arange(32))[:, None]
        contrast = np.cos(2.0 * lam + np.arange(16)) + np.arange(16)

        share = k2.wavenumber_fraction(
            contrast, k2.keep_wavenumber(contrast), _token_weights(),
        )

        assert share == pytest.approx(1.0, rel=1e-12)

    @pytest.mark.parametrize("shift", [-67.5, -45.0, 0.0, 22.5, 45.0])
    def test_wave_coherence_finds_the_shift_of_a_moved_wave(
            self,
            shift: float,
    ) -> None:
        r'''A wave moved east by ``shift`` deg: |gamma| 1 and ``shift``.'''
        lam = np.deg2rad(11.25 * np.arange(32))[:, None]
        phase = np.linspace(0.0, 1.0, 16)[None]
        amplitude = np.linspace(0.2, 1.0, 16)[None]
        reference = amplitude * np.cos(2.0 * lam - phase) + 7.0
        moved = 3.0 * amplitude * np.cos(
            2.0 * (lam - np.deg2rad(shift)) - phase) + np.cos(lam)

        gamma, found = k2.wave_coherence(moved, reference,
                                         _token_weights())

        assert gamma == pytest.approx(1.0, abs=1e-12)
        assert found == pytest.approx(shift, abs=1e-9)

    def test_wave_coherence_explains_the_pearson_r(self) -> None:
        r'''r of the k2 parts equals |gamma| cos(2 shift).'''
        rng = np.random.default_rng(seed=SEED)
        field = k2.keep_wavenumber(rng.normal(size=(32, 16)))
        reference = k2.keep_wavenumber(rng.normal(size=(32, 16)))
        weights = _token_weights()

        gamma, shift = k2.wave_coherence(field, reference, weights)

        r = corr.pearson(field.ravel(), reference.ravel(), weights.ravel())
        assert r == pytest.approx(
            gamma * np.cos(np.deg2rad(2.0 * shift)), abs=1e-12)
        assert gamma > abs(r)

    def test_wave_coherence_equals_r_after_the_best_shift(self) -> None:
        r'''Rolling the field back by the shift gives r = |gamma|.'''
        rng = np.random.default_rng(seed=SEED)
        reference = k2.keep_wavenumber(rng.normal(size=(32, 16)))
        field = np.roll(reference, 4, axis=0) \
            + 0.3 * k2.keep_wavenumber(rng.normal(size=(32, 16)))
        weights = _token_weights()

        gamma, shift = k2.wave_coherence(field, reference, weights)

        back = np.roll(field, -4, axis=0)
        r = corr.pearson(back.ravel(), reference.ravel(), weights.ravel())
        assert shift == pytest.approx(45.0, abs=8.0)
        assert r == pytest.approx(
            gamma * np.cos(np.deg2rad(2.0 * (shift - 45.0))), abs=1e-12)
        assert 0.95 * gamma < r <= gamma

    def test_wave_coherence_ignores_other_wavenumbers(self) -> None:
        r'''Full fields and their k2 parts give the same result.'''
        rng = np.random.default_rng(seed=SEED)
        field = rng.normal(size=(32, 16))
        reference = rng.normal(size=(32, 16))
        weights = _token_weights()

        full = k2.wave_coherence(field, reference, weights)
        parts = k2.wave_coherence(k2.keep_wavenumber(field),
                                  k2.keep_wavenumber(reference), weights)

        np.testing.assert_allclose(full, parts, atol=1e-12)

    def test_wave_coherence_weights_latitudes(self) -> None:
        r'''A heavy latitude in phase outweighs a light one in quadrature.'''
        lam = np.deg2rad(11.25 * np.arange(32))
        reference = np.stack([np.cos(2.0 * lam)] * 2, axis=1)
        field = np.stack([np.cos(2.0 * lam), np.sin(2.0 * lam)], axis=1)

        gamma, shift = k2.wave_coherence(field, reference,
                                         np.array([[3.0, 1.0]]))

        assert gamma == pytest.approx(np.sqrt(10.0) / 4.0, rel=1e-12)
        assert shift == pytest.approx(
            np.degrees(np.arctan2(1.0, 3.0)) / 2.0, rel=1e-12)

    def test_statistics_table_rows_and_values(self) -> None:
        r'''Four r, coherence, shift and lag of k2 features, three R2.'''
        fields = _make_fields()
        weights = _token_weights()

        table = k2.statistics_table(fields, FEATURES, weights, 366)

        assert list(table["field"]) == [
            "D_7", "D_3", "D_7_k2", "D_3_k2", *["D_7_k2"] * 3,
            *["D_3_k2"] * 3, "D_7_k2", "D_3_k2", "D_MSLP_k2",
        ]
        assert list(table["reference"])[:10] == [
            "D_MSLP", "D_MSLP", *["D_MSLP_k2"] * 8]
        assert set(table["n_days"]) == {366}
        assert _value(table, "pearson_r", "D_3_k2") == pytest.approx(
            corr.pearson(fields["D_3_k2"].ravel(),
                         fields["D_MSLP_k2"].ravel(), weights.ravel()))
        gamma, shift = k2.wave_coherence(fields["D_3_k2"],
                                         fields["D_MSLP_k2"], weights)
        assert _value(table, "coherence", "D_3_k2") == pytest.approx(gamma)
        assert _value(table, "crest_shift_deg", "D_3_k2") \
            == pytest.approx(shift)
        assert _value(table, "local_time_lag_h", "D_3_k2") \
            == pytest.approx(shift / 15.0)
        assert _value(table, "R2", "D_MSLP_k2") == pytest.approx(
            k2.wavenumber_fraction(fields["D_MSLP"], fields["D_MSLP_k2"],
                                   weights))

    def test_read_mslp_converts_pa_to_hpa(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The requested times are read in hPa on the model grid.'''
        times = _make_times(2)
        mslp = _make_mslp(times)
        path = _create_analysis(tmp_path / "a.zarr", times, mslp)

        values, lon, lat = k2.read_mslp(path, times[[5, 2]])

        assert values.dtype == np.float64
        np.testing.assert_allclose(
            values, mslp[[5, 2]].astype(np.float64) / 100.0, rtol=1e-12,
        )
        np.testing.assert_allclose(lon, LONGITUDE)
        np.testing.assert_allclose(lat, LATITUDE)

    def test_plot_has_six_maps_and_four_bars(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Panels (a)-(f) and a feature and an MSLP bar per row.'''
        figure = _plot(tmp_path)

        letters = [axis._left_title.get_text() for axis in figure.axes[:6]]
        bars = [axis.get_ylabel() for axis in figure.axes[6:]]
        titles = [axis.get_title() for axis in figure.axes[:3]]
        plt.close(figure)
        assert letters == ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        assert bars == ["Activation", "hPa"] * 2
        assert titles == ["Feature #7", "Feature #3", "ERA5 MSLP"]

    def test_plot_features_share_a_symmetric_scale_per_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One zero-centred norm per row for the features; MSLP apart.'''
        figure = _plot(tmp_path)

        meshes = [_mesh(axis) for axis in figure.axes[:6]]
        norms = [mesh.norm for mesh in meshes]
        cmaps = {mesh.cmap.name for mesh in meshes}
        plt.close(figure)
        fields = _make_fields()
        for row, suffix in enumerate(("", "_k2")):
            limit = max(np.abs(fields[f"D_{name}{suffix}"]).max()
                        for name in ("7", "3"))
            first, second, mslp = norms[3 * row:3 * row + 3]
            assert (first.vmin, first.vmax) == (second.vmin, second.vmax)
            assert first.vmax == pytest.approx(limit)
            assert first.vmin == -first.vmax
            assert mslp.vmax == pytest.approx(
                np.abs(fields[f"D_MSLP{suffix}"]).max())
            assert mslp.vmin == -mslp.vmax
        assert cmaps == {"RdBu_r"}

    def test_plot_notes_r_and_r2_in_the_right_panels(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''r in (a), (b), (d), (e); R2 in (d)-(f); nothing in (c).'''
        figure = _plot(tmp_path)

        notes = [" ".join(text.get_text() for text in axis.texts
                          if text.get_rotation() == 0)
                 for axis in figure.axes[:6]]
        plt.close(figure)
        assert ["r = " in note for note in notes] == [
            True, True, False, True, True, False]
        assert ["$R_2$" in note for note in notes] == [
            False, False, False, True, True, True]
        assert ["$|\\gamma|$" in note for note in notes] == [
            False, False, False, True, True, False]
        assert notes[2] == ""

    def test_plot_row_labels_and_bars_do_not_collide(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Row labels stay apart; the feature bar title clears MSLP.'''
        figure = _plot(tmp_path)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()

        labels = [text.get_window_extent(renderer)
                  for axis in figure.axes[:6] for text in axis.texts
                  if text.get_rotation() == 90]
        bar_label = figure.axes[6].yaxis.label.get_window_extent(renderer)
        mslp_box = figure.axes[2].get_window_extent(renderer)
        plt.close(figure)
        assert len(labels) == 2
        assert not labels[0].overlaps(labels[1])
        assert bar_label.x1 < mslp_box.x0

    def test_panel_note_uses_a_typographic_minus(self) -> None:
        r'''Negative r is written with U+2212 and R2 in percent.'''
        table = pd.DataFrame({
            "statistic": ["pearson_r", "R2"], "field": ["D_3_k2"] * 2,
            "reference": ["D_MSLP_k2", ""], "value": [-0.8, 0.304],
        })

        note = k2._panel_note(table, "3", "_k2")

        assert note == "r = \N{MINUS SIGN}0.80\n$R_2$ = 30%"

    def test_phase_note_only_in_feature_wavenumber2_panels(self) -> None:
        r'''|gamma| and the signed shift, none for row 1 or MSLP.'''
        table = pd.DataFrame({
            "statistic": ["coherence", "crest_shift_deg"],
            "field": ["D_3_k2"] * 2, "reference": ["D_MSLP_k2"] * 2,
            "value": [0.762, -45.4],
        })

        note = k2._phase_note(table, "3", "_k2")

        assert note == ("$|\\gamma|$ = 0.76\n"
                        "$\\Delta\\lambda$ = \N{MINUS SIGN}45°")
        assert k2._phase_note(table, "3", "") == ""
        assert k2._phase_note(table, k2.MSLP, "_k2") == ""

    def test_symmetric_norm_handles_zero_and_nan(self) -> None:
        r'''NaN is ignored; an all-zero map gets a tiny symmetric range.'''
        norm = k2._symmetric_norm([np.array([np.nan, -2.0]),
                                   np.array([1.0])])
        flat = k2._symmetric_norm([np.zeros(3)])

        assert (norm.vmin, norm.vmax) == (-2.0, 2.0)
        assert flat.vmax > 0.0 and flat.vmin == -flat.vmax

    def test_report_lines_list_fields_and_statistics(self) -> None:
        r'''Ranges of the six fields, four r and three R2.'''
        fields = _make_fields()
        table = k2.statistics_table(fields, FEATURES, _token_weights(), 1)

        lines = k2._report_lines(fields, table, _token_weights())

        assert sum("rms" in line for line in lines) == 6
        assert sum(" vs " in line for line in lines) == 4
        assert sum("R2 = " in line for line in lines) == 3
        assert sum("|gamma| = " in line for line in lines) == 2


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestContrastWavenumber2Errors:
    r'''Invalid inputs fail with clear errors.'''

    def test_load_activations_missing_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing NPZ names the script that writes it.'''
        with pytest.raises(FileNotFoundError, match="series_online"):
            k2.load_activations(tmp_path / "none.npz", [7], "2020",
                                "2021")

    def test_load_activations_absent_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A feature not stored is rejected.'''
        path = _create_activations(tmp_path / "a.npz", _make_times(1),
                                   np.zeros((4, 3, 512)))

        with pytest.raises(ValueError, match=r"not \[5\]"):
            k2.load_activations(path, [7, 5], "2020", "2021")

    def test_load_activations_wrong_shape(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Activations not (time, feature, 512) are rejected.'''
        path = _create_activations(tmp_path / "a.npz", _make_times(1),
                                   np.zeros((4, 3, 256)))

        with pytest.raises(ValueError, match="shape"):
            k2.load_activations(path, [7], "2020", "2021")

    def test_load_activations_repeated_times(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A repeated time is rejected.'''
        times = _make_times(1)[[0, 1, 1, 2]]
        path = _create_activations(tmp_path / "a.npz", times,
                                   np.zeros((4, 3, 512)))

        with pytest.raises(ValueError, match="repeated"):
            k2.load_activations(path, [7], "2020", "2021")

    def test_load_activations_empty_period(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A period without times is rejected.'''
        path = _create_activations(tmp_path / "a.npz", _make_times(1),
                                   np.zeros((4, 3, 512)))

        with pytest.raises(ValueError, match="no time"):
            k2.load_activations(path, [7], "2021", "2022")

    def test_complete_times_without_complete_day(self) -> None:
        r'''No day complete in every set raises.'''
        with pytest.raises(ValueError, match="No day"):
            k2.complete_times(_make_times(1), _make_times(1)[:3])

    def test_hourly_means_length_mismatch(self) -> None:
        r'''Values and times of different lengths raise.'''
        with pytest.raises(ValueError, match="values for"):
            k2.hourly_means(np.zeros(5), _make_times(1))

    def test_hourly_means_missing_hour(self) -> None:
        r'''An hour without a time raises.'''
        with pytest.raises(ValueError, match="at least one"):
            k2.hourly_means(np.zeros(3), _make_times(1)[:3])

    def test_hourly_means_other_hour(self) -> None:
        r'''A time at another hour raises.'''
        times = pd.date_range("2020-01-01T03", periods=4, freq="6h").values

        with pytest.raises(ValueError, match="not among"):
            k2.hourly_means(np.zeros(4), times)

    def test_patch_mean_wrong_grid(self) -> None:
        r'''A grid other than 64 x 32 raises.'''
        with pytest.raises(ValueError, match="is not"):
            k2.patch_mean(np.zeros((32, 64)), LATITUDE)

    def test_patch_mean_wrong_latitudes(self) -> None:
        r'''Latitudes not matching the grid raise.'''
        with pytest.raises(ValueError, match="16 latitudes"):
            k2.patch_mean(np.zeros((64, 32)), LATITUDE[:16])

    @pytest.mark.parametrize("wavenumber", [0, 17])
    def test_keep_wavenumber_out_of_range(self, wavenumber: int) -> None:
        r'''Wavenumbers outside [1, n_lon / 2] raise.'''
        with pytest.raises(ValueError, match="not in"):
            k2.keep_wavenumber(np.zeros((32, 16)), wavenumber)

    def test_read_mslp_north_to_south(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Decreasing latitudes are rejected.'''
        times = _make_times(1)
        path = _create_analysis(tmp_path / "a.zarr", times,
                                _make_mslp(times), LATITUDE[::-1])

        with pytest.raises(ValueError, match="south to north"):
            k2.read_mslp(path, times)

    def test_read_mslp_field_not_in_pa(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''MSLP stored in hPa (10 hPa once converted) is rejected.'''
        times = _make_times(1)
        path = _create_analysis(tmp_path / "a.zarr", times,
                                _make_mslp(times) / 100.0)

        with pytest.raises(ValueError, match="not MSLP in Pa"):
            k2.read_mslp(path, times)

    def test_read_mslp_missing_time(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A time absent from the analysis raises KeyError.'''
        times = _make_times(1)
        path = _create_analysis(tmp_path / "a.zarr", times,
                                _make_mslp(times))

        with pytest.raises(KeyError, match="exact"):
            k2.read_mslp(path, _make_times(1, "2020-02-01"))

    def test_statistic_missing_row(self) -> None:
        r'''A statistic absent from the table raises KeyError.'''
        table = pd.DataFrame({"statistic": ["R2"], "field": ["D_x_k2"],
                              "value": [0.5]})

        with pytest.raises(KeyError, match="pearson_r"):
            k2._statistic(table, "pearson_r", "D_x")

    @pytest.mark.parametrize("argv, match", [
        (["--features", "1", "1"], "distinct"),
        (["--features", "-1"], "distinct"),
        (["--dpi", "0"], "dpi"),
        (["--start-time", "2021", "--end-time", "2020"], "precede"),
    ])
    def test_validate_args_rejects_bad_options(
            self,
            argv: list[str],
            match: str,
    ) -> None:
        r'''Repeated or negative features, dpi < 1, empty period.'''
        args = k2.build_parser().parse_args(argv)

        with pytest.raises(ValueError, match=match):
            k2._validate_args(args)

    def test_main_rejects_bad_options_before_reading(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Invalid options fail without touching missing inputs.'''
        with pytest.raises(ValueError, match="dpi"):
            k2.main(["--dpi", "0", "--activations-path",
                     str(tmp_path / "none.npz")])

    def test_main_without_common_complete_day(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Activations and analysis of different days raise.'''
        times = _make_times(1)
        mslp = _make_mslp(times)
        paths = {
            "analysis": _create_analysis(tmp_path / "a.zarr", times, mslp),
            "activations": _create_activations(
                tmp_path / "b.npz", _make_times(1, "2020-03-01"),
                _make_activations(mslp),
            ),
        }

        with pytest.raises(ValueError, match="No day"):
            _run_main(tmp_path, paths)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestContrastWavenumber2EdgeCases:
    r'''Boundary inputs.'''

    def test_single_feature_gets_two_columns(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One feature and MSLP: four maps, r and R2 still drawn.'''
        fields = {key: value for key, value in _make_fields().items()
                  if not key.startswith("D_3")}
        table = k2.statistics_table(fields, [7], _token_weights(), 1)
        lon_edges, lat_edges = leading.patch_edges()

        figure = k2.plot_contrast_maps([7], fields, table, lon_edges,
                                       lat_edges, tmp_path / "one.png", 20)

        letters = [axis._left_title.get_text() for axis in figure.axes[:4]]
        plt.close(figure)
        assert letters == ["(a)", "(b)", "(c)", "(d)"]
        assert len(table) == 7

    def test_wavenumber_fraction_of_zonally_uniform_field_is_nan(
            self,
    ) -> None:
        r'''No zonal anomaly: R2 is NaN, not a division error.'''
        contrast = np.ones((32, 16)) * np.arange(16)

        share = k2.wavenumber_fraction(
            contrast, k2.keep_wavenumber(contrast), _token_weights(),
        )

        assert np.isnan(share)

    def test_keep_wavenumber_nyquist(self) -> None:
        r'''The Nyquist wavenumber 16 of 32 longitudes is kept exactly.'''
        alternating = np.cos(np.pi * np.arange(32))

        kept = k2.keep_wavenumber(alternating, 16)

        np.testing.assert_allclose(kept, alternating, atol=1e-12)

    def test_complete_times_of_one_set(self) -> None:
        r'''One set alone: its complete days only.'''
        times = np.delete(_make_times(2), 7)

        kept = k2.complete_times(times)

        assert kept.size == 4

    def test_fields_dataset_transposes_to_latitude_longitude(self) -> None:
        r'''Maps (lon, lat) are stored as (latitude, longitude).'''
        fields = _make_fields()
        args = argparse.Namespace(activations_path=pathlib.Path("a.npz"),
                                  analysis_path=pathlib.Path("b.zarr"))
        times = np.array(_make_times(1), dtype="datetime64[h]")

        data = k2._fields_dataset(fields, np.arange(32.0),
                                  np.arange(16.0), times, args)

        np.testing.assert_allclose(data["D_7"].values, fields["D_7"].T)
        assert data["D_7"].attrs["units"] == "SAE activation"
        assert data["D_7_k2"].attrs["long_name"].startswith("zonal")
        assert data.attrs["n_days"] == 1
