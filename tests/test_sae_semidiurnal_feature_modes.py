# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_feature_modes.py.

Covers the hourly means of features and state, the background and
12-hour modes, the area-weighted mode correlations and the figures.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import plot_sae_leading_feature_coverage as leading
from evaluation.sae import semidiurnal_feature_modes as modes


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

def _make_stamps(days: int = 2) -> np.ndarray:
    r'''6-hourly times over ``days`` days from 2020-01-01.'''
    return (
        np.datetime64("2020-01-01T00", "h")
        + np.arange(4 * days) * np.timedelta64(6, "h")
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSemidiurnalModesUnittest:
    r'''Isolated tests for means, modes and correlations.'''

    def test_modes_follow_the_definitions(self) -> None:
        r'''M is the hourly mean; D = (A00 - A06 + A12 - A18) / 4.'''
        hourly = np.array([[4.0, 1.0], [1.0, 1.0], [3.0, 1.0],
                           [0.0, 1.0]])

        mean, alternating = modes.modes(hourly, [0, 6, 12, 18])

        np.testing.assert_allclose(mean, [2.0, 1.0])
        np.testing.assert_allclose(alternating, [1.5, 0.0])

    def test_hourly_feature_means_average_each_hour(self) -> None:
        r'''Each hour's mean of the chosen features, per token.'''
        cache = np.zeros((8, 2, 3), dtype=np.float32)
        cache[:, :, 2] = np.arange(8.0)[:, None]
        cache[:, 0, 0] = 1.0
        stamps = _make_stamps()
        slots = np.arange(8) % 4

        means = modes.hourly_feature_means(
            _IdentitySAEStub(), cache, "cpu", 3, [2, 0], slots, 4,
        )

        assert means.shape == (2, 4, 2)
        np.testing.assert_allclose(means[0, :, 0], [2.0, 3.0, 4.0, 5.0])
        np.testing.assert_allclose(means[1, :, 0], 1.0)
        np.testing.assert_allclose(means[1, :, 1], 0.0)
        assert stamps.size == 8

    def test_hourly_feature_means_can_keep_every_time(self) -> None:
        r'''keep_series also returns each time's feature activations.'''
        cache = np.random.default_rng(seed=19921225).random(
            (8, 2, 3),
        ).astype(np.float32)

        means, series = modes.hourly_feature_means(
            _IdentitySAEStub(), cache, "cpu", 3, [2, 0], np.arange(8) % 4,
            4, keep_series=True,
        )

        assert series.shape == (8, 2, 2)
        np.testing.assert_allclose(series[:, 0], cache[:, :, 2])
        np.testing.assert_allclose(
            means[0], series[:, 0].reshape(2, 4, 2).mean(axis=0),
            rtol=1e-6,
        )

    def test_state_token_series_pools_every_field_per_time(self) -> None:
        r'''Each time's fields are pooled on the 2 x 2 token patches.'''
        rng = np.random.default_rng(seed=19921225)
        stamps = _make_stamps(1)
        truth = rng.normal(size=(4, 2, 2, 64, 32))
        dataset = xr.Dataset(
            {"truth": (("time", "var_name", "level", "longitude",
                        "latitude"), truth)},
            coords={"time": stamps.astype("datetime64[ns]"),
                    "var_name": ["geopotential", "2m_temperature"],
                    "level": [500, 850]},
        )
        fields = [("geopotential", "Z", 850, 0, 1),
                  ("2m_temperature", "T2m", None, 1, 0)]

        series = modes.state_token_series(
            dataset, stamps, fields, batch_times=3,
        )

        assert series.shape == (4, 2, 512)
        np.testing.assert_allclose(
            series[2, 0], corr.pool_to_tokens(truth[2, 0, 1]), rtol=1e-6,
        )
        np.testing.assert_allclose(
            series[3, 1], corr.pool_to_tokens(truth[3, 1, 0]), rtol=1e-6,
        )

    def test_daily_modes_combine_each_days_four_hours(self) -> None:
        r'''D(d) = (X00 - X06 + X12 - X18) / 4 for every day.'''
        stamps = _make_stamps(2)
        series = np.array([4.0, 1.0, 3.0, 0.0, 2.0, 2.0, 2.0, 2.0])

        daily, days = modes.daily_modes(series[:, None], stamps)

        np.testing.assert_allclose(daily[:, 0], [1.5, 0.0])
        assert [str(day) for day in days] == ["2020-01-01", "2020-01-02"]

    def test_remove_monthly_mean_centres_every_month(self) -> None:
        r'''Each calendar month averages to zero at every point.'''
        rng = np.random.default_rng(seed=19921225)
        days = np.arange("2020-01-20", "2020-02-10", dtype="datetime64[D]")
        daily = rng.normal(size=(days.size, 3)) + 5.0

        anomaly = modes.remove_monthly_mean(daily, days)

        january = days < np.datetime64("2020-02-01")
        np.testing.assert_allclose(anomaly[january].mean(axis=0), 0.0,
                                   atol=1e-12)
        np.testing.assert_allclose(anomaly[~january].mean(axis=0), 0.0,
                                   atol=1e-12)

    def test_pointwise_correlation_is_per_token(self) -> None:
        r'''Each token and field correlates its own day series.'''
        rng = np.random.default_rng(seed=19921225)
        x = rng.normal(size=(30, 4))
        y = np.stack([x, -2.0 * x + 1.0], axis=1)

        r = modes.pointwise_correlation(x, y)

        assert r.shape == (2, 4)
        np.testing.assert_allclose(r[0], 1.0)
        np.testing.assert_allclose(r[1], -1.0)

    def test_area_mean_weights_by_latitude_and_skips_nan(self) -> None:
        r'''cos(lat) weights; NaN tokens are left out.'''
        mean = modes.area_mean(
            np.array([[1.0, 3.0, np.nan]]), np.array([0.0, 60.0, 0.0]),
        )

        np.testing.assert_allclose(mean, [(1.0 + 1.5) / 1.5])

    def test_state_mode_table_weights_by_latitude(self) -> None:
        r'''Weighted r ignores zero-weight (polar) tokens.'''
        mode = np.array([1.0, 2.0, 3.0, 10.0])
        field = np.array([1.0, 2.0, 3.0, -10.0])

        table = modes.state_mode_table(
            [7], mode[None], field[None], [("x", "X", None, 0, 0)],
            np.array([0.0, 0.0, 0.0, 90.0]),
        )

        assert table["weighted_r"].item() == pytest.approx(1.0)
        assert table["r"].item() < 0.0
        assert table["label"].item() == "#7"


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSemidiurnalModesFunctional:
    r'''Figure-level tests.'''

    def test_feature_modes_figure_has_m_and_d_per_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two features: 2 x 2 maps, D on a scale symmetric about 0.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()

        figure = modes.plot_feature_modes(
            [1, 2], rng.random((2, 32, 16)), rng.normal(size=(2, 32, 16)),
            lon, lat, "test", tmp_path / "modes.png", dpi=40,
        )

        maps, bars = figure.axes[:4], figure.axes[4:]
        assert maps[0].get_title() == r"Background $M_j$"
        assert bars[1]._colorbar.vmin == pytest.approx(
            -bars[1]._colorbar.vmax,
        )
        assert bars[0]._colorbar.vmin == pytest.approx(0.0)
        assert (tmp_path / "modes.png").exists()
        plt.close(figure)

    def test_daily_maps_share_a_fixed_minus_one_to_one_scale(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three maps in two rows, one bar on [-1, 1], mean r in titles.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()

        figure = modes.plot_daily_correlation_maps(
            rng.uniform(-0.5, 0.5, size=(3, 32, 16)), ["Z500", "T850", "Q700"],
            np.array([0.1, -0.2, 0.3]), lon, lat, "test",
            tmp_path / "daily.png", dpi=40, n_cols=2,
        )

        maps = [axis for axis in figure.axes if axis.get_title()]
        assert [axis.get_title() for axis in maps] == [
            "Z500\nmean r = 0.10", "T850\nmean r = -0.20",
            "Q700\nmean r = 0.30",
        ]
        bar = figure.axes[-1]._colorbar
        assert (bar.vmin, bar.vmax) == (-1.0, 1.0)
        assert len(figure.axes) == 3 + 1
        assert (tmp_path / "daily.png").exists()
        plt.close(figure)

    def test_best_matches_show_the_strongest_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Each row: D_j, then the fields by decreasing |r|.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        mode = rng.normal(size=512)
        fields = [
            ("geopotential", "Z", 500, 0, 0),
            ("temperature", "T", 850, 1, 1),
            ("2m_temperature", "T2m", None, 2, 0),
        ]
        state = np.stack([rng.normal(size=512), -mode, 0.5 * mode
                          + rng.normal(size=512)])
        table = modes.state_mode_table(
            [1], mode[None], state, fields, np.zeros(512),
        )

        figure = modes.plot_best_matches(
            table, [1], mode.reshape(1, 32, 16), state.reshape(3, 32, 16),
            fields, 2, lon, lat, "test", tmp_path / "best.png", dpi=40,
        )

        titles = [axis.get_title() for axis in figure.axes[:3]]
        assert titles[0] == "#1: $D_j$"
        assert titles[1].startswith("$D_v$ T850")
        assert "r$ = -1.00" in titles[1]
        assert titles[2].startswith("$D_v$ T2m")
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSemidiurnalModesErrors:
    r'''Error condition tests.'''

    def test_modes_need_the_four_synoptic_hours(self) -> None:
        r'''Hours other than 00, 06, 12, 18 UTC raise ValueError.'''
        with pytest.raises(ValueError, match="need hours"):
            modes.modes(np.zeros((3, 2)), [0, 12, 18])

    def test_hourly_feature_means_reject_unknown_features(self) -> None:
        r'''A feature beyond the dictionary raises ValueError.'''
        with pytest.raises(ValueError, match="Features"):
            modes.hourly_feature_means(
                _IdentitySAEStub(), np.zeros((4, 2, 3)), "cpu", 2, [3],
                np.arange(4), 4,
            )

    def test_daily_modes_reject_partial_or_unordered_days(self) -> None:
        r'''Days must hold 00, 06, 12, 18 UTC in this order.'''
        stamps = _make_stamps(2)

        with pytest.raises(ValueError, match="whole days"):
            modes.daily_modes(np.zeros(7), stamps[:7])
        with pytest.raises(ValueError, match="in this order"):
            modes.daily_modes(np.zeros(8), np.roll(stamps, 1))

    def test_best_matches_reject_non_positive_count(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--n-best below one raises ValueError.'''
        lon, lat = leading.patch_edges()

        with pytest.raises(ValueError, match="n-best"):
            modes.plot_best_matches(
                None, [1], np.zeros((1, 32, 16)), np.zeros((1, 32, 16)),
                [("x", "X", None, 0, 0)], 0, lon, lat, "t",
                tmp_path / "b.png",
            )
