# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_position_feature_composites.py.

Covers the one-pass composites per ranking position and season, the
group table and both figures.
'''

# System modules
import pathlib
from types import SimpleNamespace

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import plot_sae_position_feature_composites as comp
from evaluation.sae import plot_sae_leading_feature_coverage as leading


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the cache values.'''

    n_input = 3
    n_dict = 3

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_cache() -> np.ndarray:
    r'''Three times, four tokens: the 2nd feature alternates 1 and 2.'''
    cache = np.zeros((3, 4, 3), dtype=np.float32)
    cache[:, :, 0] = 10.0
    # Time 0: feature 1 second; times 1 and 2: feature 2 second.
    cache[0, :2, 1] = 3.0
    cache[0, 0, 2] = 1.0
    cache[1, :, 2] = 2.0
    cache[1, 0, 1] = 1.0
    cache[2, :2, 2] = 4.0
    return cache


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPositionCompositesUnittest:
    r'''Isolated tests for composites and tables.'''

    def test_composites_follow_the_feature_at_the_position(self) -> None:
        r'''Each time adds its own 2nd feature's map to that feature.'''
        stats = comp.accumulate_position_composites(
            _IdentitySAEStub(), _make_cache(), "cpu", 2, 2,
            np.array([0, 2, 2]),
        )

        np.testing.assert_array_equal(stats["feature"], [1, 2, 2])
        np.testing.assert_allclose(stats["sum"][1], [3.0, 3.0, 0.0, 0.0])
        np.testing.assert_allclose(stats["sum"][2], [6.0, 6.0, 2.0, 2.0])
        np.testing.assert_allclose(stats["fired"][2], [2, 2, 1, 1])
        np.testing.assert_allclose(stats["sum"][0], 0.0)
        np.testing.assert_allclose(
            stats["season_sum"][0, 1], [3.0, 3.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(stats["season_sum"][2, 1], 0.0)
        np.testing.assert_allclose(
            stats["season_sum"][2, 2], stats["sum"][2],
        )

    def test_maps_keep_each_times_own_feature(self) -> None:
        r'''maps holds, per time, the activation of its 2nd feature.'''
        cache = _make_cache()

        stats = comp.accumulate_position_composites(
            _IdentitySAEStub(), cache, "cpu", 2, 2, np.array([0, 2, 2]),
        )

        np.testing.assert_allclose(stats["maps"][0], cache[0, :, 1])
        np.testing.assert_allclose(stats["maps"][1:], cache[1:, :, 2])

    def test_row_correlations_match_pearson(self) -> None:
        r'''Each row's r equals the scalar Pearson r.'''
        rng = np.random.default_rng(seed=19921225)
        x = rng.normal(size=50)
        rows = rng.normal(size=(3, 50))

        actual = comp.row_correlations(x, rows)

        np.testing.assert_allclose(
            actual, [np.corrcoef(x, row)[0, 1] for row in rows],
        )

    def test_instantaneous_correlations_average_per_group(self) -> None:
        r'''Per-time r is averaged within each (hour, feature) group.'''
        import xarray as xr

        rng = np.random.default_rng(seed=19921225)
        stamps = np.array(
            ["2020-01-01T00", "2020-01-01T06", "2020-01-02T00"],
            dtype="datetime64[h]",
        )
        truth = rng.normal(size=(3, 2, 2, 64, 32))
        dataset = xr.Dataset(
            {"truth": (("time", "var_name", "level", "longitude",
                        "latitude"), truth)},
            coords={
                "time": stamps.astype("datetime64[ns]"),
                "var_name": ["geopotential", "2m_temperature"],
                "level": [500, 850],
                "longitude": 5.625 * np.arange(64),
                "latitude": np.linspace(-87.1875, 87.1875, 32),
            },
        )
        z500 = corr.pool_to_tokens(truth[:, 0, 0])
        t2m = corr.pool_to_tokens(truth[:, 1, 0])
        # Time 0 follows Z500, time 2 its opposite; time 1 follows T2m.
        maps = np.stack([z500[0], t2m[1], -z500[2]])

        table = comp.instantaneous_correlations(
            maps, stamps, [(0, 0, 4, 2), (6, 1, 7, 1)],
            np.array([4, 7, 4]), np.array([0, 1, 0]), dataset,
        )

        z = table[(table["feature"] == 4) & (table["level"] == 500)]
        t = table[(table["feature"] == 7) & table["level"].isna()]
        assert z["r"].item() == pytest.approx(0.0, abs=1e-12)
        assert z["r_std"].item() == pytest.approx(1.0)
        assert t["r"].item() == pytest.approx(1.0)
        assert table["short"].tolist()[:3] == ["Z", "Z", "T2m"]
        assert len(table) == 2 * 3

    def test_all_time_statistics_ignore_the_rank(self) -> None:
        r'''Every feature is summed at every time, ranked or not.'''
        cache = _make_cache()

        stats = comp.accumulate_position_composites(
            _IdentitySAEStub(), cache, "cpu", 2, 2,
            np.array([0, 2, 2]), hours=np.array([0, 1, 0]),
        )

        np.testing.assert_allclose(
            stats["global_sums"], cache.sum(axis=1), rtol=1e-6,
        )
        np.testing.assert_allclose(
            stats["all_hour_sum"][0], (cache[0] + cache[2]).T,
        )
        np.testing.assert_allclose(stats["all_hour_sum"][1], cache[1].T)
        # Feature 1 fires at times 0 and 1 only.
        np.testing.assert_array_equal(
            stats["all_hour_fired_times"], [[2, 1, 2], [1, 1, 1]],
        )
        np.testing.assert_array_equal(stats["hour_times"], [2, 1])

    def test_feature_state_correlations_label_feature_and_position(
            self,
    ) -> None:
        r'''One group per position and feature, any hour; absent skipped.'''
        import xarray as xr

        rng = np.random.default_rng(seed=19921225)
        stamps = np.array(
            ["2020-01-01T00", "2020-01-01T06", "2020-01-01T12"],
            dtype="datetime64[h]",
        )
        truth = rng.normal(size=(3, 1, 1, 64, 32))
        dataset = xr.Dataset(
            {"truth": (("time", "var_name", "level", "longitude",
                        "latitude"), truth)},
            coords={"time": stamps.astype("datetime64[ns]"),
                    "var_name": ["2m_temperature"], "level": [1000]},
        )
        t2m = corr.pool_to_tokens(truth[:, 0, 0])
        stats = {5: {"feature": np.array([4, 4, 9]), "maps": t2m}}
        args = SimpleNamespace(
            state_positions=[5], state_features=[4, 7],
            snapshots_per_batch=1, peak_selection_mode="sum",
        )

        table = comp.feature_state_correlations(
            args, None, None, "cpu", stamps, np.zeros(3, dtype=int), stats,
            dataset,
        )

        assert table["label"].tolist() == ["#4, 5th position (n=2)"]
        assert table["r"].item() == pytest.approx(1.0)
        assert table["position"].tolist() == [5]

    def test_composites_split_by_hour(self) -> None:
        r'''With hours, each time also adds to its (hour, feature) slot.'''
        stats = comp.accumulate_position_composites(
            _IdentitySAEStub(), _make_cache(), "cpu", 2, 2,
            np.array([0, 2, 2]), hours=np.array([0, 1, 0]),
        )

        assert stats["hour_sum"].shape == (2, 3, 4)
        np.testing.assert_allclose(
            stats["hour_sum"][0, 1], [3.0, 3.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            stats["hour_sum"][0, 2], [4.0, 4.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            stats["hour_sum"][1, 2], [2.0, 2.0, 2.0, 2.0],
        )
        np.testing.assert_allclose(
            stats["hour_sum"].sum(axis=0), stats["sum"],
        )

    def test_hour_index_maps_times_to_sorted_hours(self) -> None:
        r'''Hours of day are indexed in increasing order.'''
        index, hours = comp.hour_index(np.array(
            ["2020-01-01T18", "2020-01-01T00", "2020-01-01T06",
             "2020-01-01T12"], dtype="datetime64[h]",
        ))

        assert hours == [0, 6, 12, 18]
        assert index.tolist() == [3, 0, 1, 2]

    def test_hourly_groups_skip_stray_times(self) -> None:
        r'''Groups below the minimum are dropped; order is by hour.'''
        features = np.array([4, 4, 4, 7, 7, 4])
        slots = np.array([0, 0, 0, 1, 1, 1])

        found = comp.hourly_groups(features, slots, [0, 6], [4, 7], 2)

        assert found == [(0, 0, 4, 3), (6, 1, 7, 2)]

    def test_semidiurnal_pattern_keeps_only_the_12_hour_harmonic(
            self,
    ) -> None:
        r'''Mean and 24 h harmonic cancel; the 12 h one is recovered.'''
        hours = np.array([0, 6, 12, 18])
        pattern = np.array([0.5, -1.0, 2.0])
        fields = (
            1000.0
            + 3.0 * np.cos(2 * np.pi * hours / 24.0)[:, None]
            + np.cos(2 * np.pi * hours / 12.0)[:, None] * pattern
        )

        s2 = comp.semidiurnal_pattern(fields, list(hours))

        np.testing.assert_allclose(s2, pattern, atol=1e-12)
        np.testing.assert_allclose(
            comp.tide_sign(hours), [1.0, -1.0, 1.0, -1.0], atol=1e-12,
        )

    def test_hourly_climatology_averages_days_per_hour(self) -> None:
        r'''Each hour's field is its mean over dayofyear.'''
        import xarray as xr

        values = np.zeros((1, 2, 3, 2, 2, 1))
        values[0, 0] = np.arange(3.0)[:, None, None, None]
        values[0, 1] = 10.0
        dataset = xr.Dataset(
            {"climatology": (
                ("var_name", "hour", "dayofyear", "level", "longitude",
                 "latitude"), values,
            )},
            coords={
                "var_name": ["mean_sea_level_pressure"], "hour": [0, 12],
                "dayofyear": [1, 2, 3], "level": [500, 850],
                "longitude": [0.0, 180.0], "latitude": [0.0],
            },
        )

        fields, hours = comp.hourly_climatology(
            dataset, "mean_sea_level_pressure", None,
        )

        assert hours == [0, 12]
        np.testing.assert_allclose(fields[:, 0, 0], [1.0, 10.0])

    def test_tide_correlations_use_each_hours_sign(self) -> None:
        r'''06 UTC compares with -S2: a map equal to -S2 gives r = 1.'''
        pattern = np.sin(np.linspace(0.0, 6.0, 512))
        activation = np.stack([pattern, -pattern])

        table = comp.tide_correlations(
            [(0, 0, 4, 9), (6, 1, 7, 9)], activation, pattern,
            np.zeros(512),
        )

        np.testing.assert_allclose(table["r"], [1.0, 1.0])
        # |S2| has no sign: opposite maps correlate oppositely with it.
        assert table["r_abs"][1] == pytest.approx(-table["r_abs"][0])
        assert table["feature"].tolist() == [4, 7]

    def test_composite_maps_divide_by_group_size(self) -> None:
        r'''Means per group on the patch grid; empty groups are NaN.'''
        sums = np.stack([np.full(512, 6.0), np.zeros(512)])

        maps = comp.composite_maps(sums, np.array([3, 0]))

        assert maps.shape == (2, 32, 16)
        np.testing.assert_allclose(maps[0], 2.0)
        assert np.isnan(maps[1]).all()

    def test_group_table_counts_seasons_and_hours(self) -> None:
        r'''Each feature's group size per season and per hour of day.'''
        times = np.array(
            ["2020-01-01T00", "2020-01-01T06", "2020-07-01T12",
             "2020-07-01T18"], dtype="datetime64[h]",
        )

        table = comp.group_table(
            np.array([4, 7, 4, 7]), times, leading.season_index(times),
        )

        assert table["feature"].tolist() == [4, 7]
        assert table[["DJF", "JJA"]].values.tolist() == [[1, 1], [1, 1]]
        assert table[["h00", "h06", "h12", "h18"]].values.tolist() == [
            [1, 0, 1, 0], [0, 1, 0, 1],
        ]
        assert table["fraction"].sum() == pytest.approx(1.0)

    def test_month_hour_table_counts_every_month_and_hour(self) -> None:
        r'''Counts and shares per month and hour, zero when never held.'''
        times = np.array(
            ["2020-01-01T00", "2020-01-01T06", "2020-01-02T00",
             "2020-01-02T06", "2020-02-01T00", "2020-02-01T06"],
            dtype="datetime64[h]",
        )

        table = comp.month_hour_table(
            np.array([4, 7, 4, 4, 7, 7]), times, [4, 7],
        )

        four = table[table["feature"] == 4].set_index(["month", "hour"])
        seven = table[table["feature"] == 7].set_index(["month", "hour"])
        assert four.loc[(1, 0), "n_times"] == 2
        assert four.loc[(1, 6), "fraction"] == pytest.approx(0.5)
        assert four.loc[(2, 0), "n_times"] == 0
        assert seven.loc[(2, 6), "fraction"] == pytest.approx(1.0)
        assert len(table) == 2 * 4
        assert (table.groupby(["month", "hour"])["fraction"].sum()
                <= 1.0 + 1e-12).all()

    def test_parser_defaults_to_the_fourth_position(self) -> None:
        r'''Position 4 by token sums unless told otherwise.'''
        args = comp.build_parser().parse_args([])

        assert args.position == 4
        assert args.peak_selection_mode == "sum"


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPositionCompositesFunctional:
    r'''Figure-level tests.'''

    def test_composite_figure_has_two_rows_and_a_bar_per_map(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two features: four maps, four bars as tall as their maps.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()

        figure = comp.plot_composites(
            ["#1 (3 times)", "#2 (5 times)"], rng.random((2, 32, 16)),
            rng.random((2, 32, 16)), lon, lat, "test",
            tmp_path / "composite.png", dpi=40,
        )

        maps, bars = figure.axes[:4], figure.axes[4:]
        assert [axis.get_title() for axis in maps[:2]] == [
            "#1 (3 times)", "#2 (5 times)",
        ]
        assert len(bars) == 4
        for axis, bar in zip(maps, bars):
            assert bar.get_position().height == pytest.approx(
                axis.get_position().height,
            )
        assert (tmp_path / "composite.png").exists()
        plt.close(figure)

    def test_composite_figure_uses_given_activation_scales(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''mean_norms set the activation rows; frequency stays 0-1.'''
        from matplotlib.colors import Normalize

        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        norm = Normalize(0.0, 5.0)

        figure = comp.plot_composites(
            ["00 UTC: #1", "12 UTC: #1"], rng.random((2, 32, 16)),
            rng.random((2, 32, 16)), lon, lat, "test",
            tmp_path / "hourly.png", dpi=40, mean_norms=[norm, norm],
        )

        bars = figure.axes[4:]
        assert [bar._colorbar.vmax for bar in bars] == pytest.approx(
            [5.0, 5.0, 1.0, 1.0],
        )
        plt.close(figure)

    def test_all_time_figure_maps_each_feature_and_compares_sums(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''2 x 4 maps noting fired times, then two S_j(t) lines.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        stamps = (
            np.datetime64("2020-01-01T00", "h")
            + np.arange(40) * np.timedelta64(6, "h")
        )

        figure = comp.plot_all_time_features(
            [6242, 4208], [0, 6, 12, 18], rng.random((2, 4, 32, 16)),
            np.array([[10, 10, 10, 9], [10, 8, 10, 10]]),
            np.array([10, 10, 10, 10]), rng.random((40, 2)), stamps,
            lon, lat, "test", tmp_path / "all.png", dpi=40, zoom_days=3,
        )

        maps = figure.axes[:8]
        assert [axis.get_title() for axis in maps[:4]] == [
            "00 UTC", "06 UTC", "12 UTC", "18 UTC",
        ]
        assert maps[3].texts[0].get_text() == "fired 9/10"
        assert maps[5].texts[0].get_text() == "fired 8/10"
        whole, close = figure.axes[8], figure.axes[9]
        assert len(whole.get_lines()) == 2
        assert len(close.get_lines()[0].get_xdata()) == 12
        assert len(figure.axes) == 8 + 2 + 2
        assert (tmp_path / "all.png").exists()
        plt.close(figure)

    def test_tide_figure_draws_s2_above_composites(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two hours: S2 row symmetric about 0, r in the lower titles.'''
        import pandas as pd
        from matplotlib.colors import Normalize

        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        s2 = rng.normal(size=(2, 32, 16))
        table = pd.DataFrame({
            "r": [0.5, -0.2], "r_positive": [0.4, 0.1],
            "r_negative": [-0.3, 0.2], "residual_r": [0.1, 0.0],
        })

        figure = comp.plot_tide_comparison(
            [(0, 0, 4, 9), (6, 1, 7, 8)], s2, rng.random((2, 32, 16)),
            [Normalize(0.0, 1.0)] * 2, table, "MSLP S2 [hPa]", lon, lat,
            "test", tmp_path / "s2.png", dpi=40,
        )

        maps = figure.axes[:4]
        assert [axis.get_title() for axis in maps[::2]] == [
            "00 UTC", "06 UTC",
        ]
        assert maps[1].get_title().startswith("#4 (n=9)\nr=0.50")
        bar = figure.axes[4]._colorbar
        assert bar.vmin == pytest.approx(-bar.vmax)
        assert (tmp_path / "s2.png").exists()
        plt.close(figure)

    def test_group_maps_draw_one_map_per_group(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Five groups in rows of 2: titles with n and share, one bar each.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()

        figure = comp.plot_group_maps(
            [11, 22, 33, 44, 55], np.array([50, 25, 15, 6, 4]), 100,
            rng.random((5, 32, 16)), lon, lat, "test",
            tmp_path / "groups.png", dpi=40, n_cols=2,
        )

        maps, bars = figure.axes[:5], figure.axes[5:]
        assert [axis.get_title() for axis in maps] == [
            "#11: n=50 (50.0%)", "#22: n=25 (25.0%)", "#33: n=15 (15.0%)",
            "#44: n=6 (6.0%)", "#55: n=4 (4.0%)",
        ]
        assert len(bars) == 5
        assert bars[0]._colorbar.vmin == pytest.approx(0.0)
        assert (tmp_path / "groups.png").exists()
        plt.close(figure)

    def test_month_hour_figure_has_a_panel_per_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One heat map per feature, hours by months, counts printed.'''
        times = np.array(
            [np.datetime64("2020-01-01T00", "h")
             + np.timedelta64(6 * index, "h") for index in range(8)],
        )
        table = comp.month_hour_table(
            np.array([4, 7] * 4), times, [4, 7],
        )

        figure = comp.plot_month_hour(
            table, [4, 7], "test", tmp_path / "month_hour.png", dpi=40,
        )

        panels = figure.axes
        assert len(panels) == 2
        assert [axis.get_title() for axis in panels] == [
            "#4 (4 times)", "#7 (4 times)",
        ]
        assert [label.get_text() for label in
                panels[0].get_yticklabels()] == [
            "00 UTC", "06 UTC", "12 UTC", "18 UTC",
        ]
        assert [text.get_text() for text in panels[0].texts] == [
            "2", "0", "2", "0",
        ]
        assert (tmp_path / "month_hour.png").exists()
        plt.close(figure)

    def test_seasonal_figure_notes_counts_and_shares_row_scales(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One feature: 2 x 4 maps, one bar per row, n in every map.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        mean = rng.random((4, 1, 32, 16))
        mean[3] = np.nan

        figure = comp.plot_seasonal_composites(
            ["#1"], mean, rng.random((4, 1, 32, 16)),
            np.array([[3], [4], [5], [0]]), lon, lat, "test",
            tmp_path / "seasonal.png", dpi=40,
        )

        maps, bars = figure.axes[:8], figure.axes[8:]
        assert [axis.get_title() for axis in maps[:4]] == [
            "DJF", "MAM", "JJA", "SON",
        ]
        assert [axis.texts[0].get_text() for axis in maps[:4]] == [
            "n=3", "n=4", "n=5", "n=0",
        ]
        assert len(bars) == 2
        assert bars[1]._colorbar.vmax == pytest.approx(1.0)
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPositionCompositesErrors:
    r'''Error condition tests.'''

    def test_rejects_position_beyond_the_dictionary(self) -> None:
        r'''A position past n_dict raises ValueError.'''
        with pytest.raises(ValueError, match="position"):
            comp.accumulate_position_composites(
                _IdentitySAEStub(), _make_cache(), "cpu", 1, 4,
                np.zeros(3, dtype=int),
            )

    def test_rejects_misaligned_seasons(self) -> None:
        r'''One season index per snapshot is required.'''
        with pytest.raises(ValueError, match="seasons"):
            comp.accumulate_position_composites(
                _IdentitySAEStub(), _make_cache(), "cpu", 1, 2,
                np.zeros(2, dtype=int),
            )

    def test_all_time_figure_rejects_wrong_shapes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Maps not shaped (feature, hour, 32, 16) raise ValueError.'''
        lon, lat = leading.patch_edges()

        with pytest.raises(ValueError, match="maps have shape"):
            comp.plot_all_time_features(
                [1], [0, 6], np.zeros((1, 3, 32, 16)), np.ones((1, 2)),
                np.ones(2), np.zeros((4, 1)),
                np.arange(4).astype("datetime64[D]"), lon, lat, "t",
                tmp_path / "a.png",
            )

    def test_group_maps_reject_misaligned_inputs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Features, counts and maps of different lengths raise.'''
        lon, lat = leading.patch_edges()

        with pytest.raises(ValueError, match="align"):
            comp.plot_group_maps(
                [1, 2], np.array([3]), 3, np.zeros((2, 32, 16)), lon, lat,
                "t", tmp_path / "g.png",
            )

    def test_seasonal_figure_rejects_wrong_shapes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Maps not shaped (season, feature, 32, 16) raise ValueError.'''
        lon, lat = leading.patch_edges()

        with pytest.raises(ValueError, match="Seasonal maps"):
            comp.plot_seasonal_composites(
                ["#1"], np.zeros((3, 1, 32, 16)), np.zeros((3, 1, 32, 16)),
                np.ones((3, 1)), lon, lat, "test", tmp_path / "s.png",
            )
