# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_leading_feature_coverage.py.

Covers the one-pass statistics, the leading-feature choice, the patch
reshaping and the 2 x n maps above the coverage lines.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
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
# Unit tests
# -----------------------------------------------------------

class TestLeadingCoverageUnittest:
    r'''Isolated tests for statistics and reshaping.'''

    def test_statistics_give_mean_frequency_and_coverage(self) -> None:
        r'''Zeros count in the mean; coverage is the firing share.'''
        cache = np.zeros((2, 4, 3), dtype=np.float32)
        cache[0, :, 0] = 2.0
        cache[1, :2, 0] = 1.0
        cache[0, 0, 1] = 5.0

        stats = leading.accumulate_statistics(
            _IdentitySAEStub(), cache, "cpu", 1, "sum", 2,
        )

        np.testing.assert_allclose(stats["mean"][:, 0], [1.5, 1.5, 1, 1])
        np.testing.assert_allclose(
            stats["frequency"][:, 0], [1.0, 1.0, 0.5, 0.5],
        )
        np.testing.assert_allclose(stats["coverage"][:, 0], [1.0, 0.5])
        np.testing.assert_allclose(stats["coverage"][:, 1], [0.25, 0.0])
        np.testing.assert_array_equal(stats["top_features"][0], [0, 1])

    def test_season_index_groups_months_meteorologically(self) -> None:
        r'''Dec, Jan and Feb are DJF; Mar-May MAM; and so on.'''
        times = pd.to_datetime(
            [f"2020-{month:02d}-15" for month in range(1, 13)],
        )

        index = leading.season_index(times.to_numpy())

        np.testing.assert_array_equal(
            index, [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0],
        )

    def test_statistics_accumulate_each_season_separately(self) -> None:
        r'''Seasonal mean and frequency use only that season's times.'''
        cache = np.zeros((3, 2, 3), dtype=np.float32)
        cache[0, :, 0] = 2.0
        cache[1, 0, 0] = 4.0
        cache[2, :, 0] = 6.0

        stats = leading.accumulate_statistics(
            _IdentitySAEStub(), cache, "cpu", 2, "sum", 1,
            seasons=np.array([0, 0, 2]),
        )

        np.testing.assert_array_equal(stats["season_counts"], [2, 0, 1, 0])
        np.testing.assert_allclose(stats["season_mean"][0, :, 0], [3, 1])
        np.testing.assert_allclose(
            stats["season_frequency"][0, :, 0], [1.0, 0.5],
        )
        np.testing.assert_allclose(stats["season_mean"][2, :, 0], [6, 6])
        np.testing.assert_allclose(stats["season_mean"][1], 0.0)

    def test_leading_features_take_the_mode_per_position(self) -> None:
        r'''Each position reports its most frequent feature and share.'''
        rows = leading.leading_features(np.array([[7, 3], [7, 5], [7, 3]]))

        assert [(p, f) for p, f, _ in rows] == [(1, 7), (2, 3)]
        assert rows[1][2] == pytest.approx(2 / 3)

    def test_patch_maps_follow_the_token_layout(self) -> None:
        r'''Token t sits at longitude t // 16 and latitude t % 16.'''
        per_token = np.arange(512, dtype=np.float64)[:, None] * [1, 10]

        maps = leading.patch_maps(per_token, [1])

        assert maps.shape == (1, 32, 16)
        assert maps[0, 2, 3] == pytest.approx(10 * (2 * 16 + 3))

    def test_patch_edges_bound_the_globe(self) -> None:
        r'''Patch edges span 360 degrees and stop at the poles.'''
        lon, lat = leading.patch_edges()

        assert lon.shape == (33,) and lat.shape == (17,)
        assert lon[-1] - lon[0] == pytest.approx(360.0, abs=1e-3)
        assert lat[0] == pytest.approx(-90.0)
        assert lat[-1] == pytest.approx(90.0)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestLeadingCoverageFunctional:
    r'''Figure-level tests.'''

    def test_plot_has_two_map_rows_and_one_line_per_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three features: six maps, six bars and three lines.'''
        rng = np.random.default_rng(seed=19921225)
        times = pd.date_range("2020-01-01", periods=8, freq="6h")
        lon, lat = leading.patch_edges()

        figure = leading.plot_leading_features(
            [1, 2, 3], ["#1 (1st)", "#2 (2nd)", "#3 (3rd)"],
            rng.random((3, 32, 16)), rng.random((3, 32, 16)),
            rng.random((8, 3)), times.to_numpy(), lon, lat, "test",
            tmp_path / "leading.png", dpi=60,
        )

        maps = figure.axes[:3] + figure.axes[3:6]
        lines = figure.axes[6]
        assert [axis.get_title(loc="left") for axis in maps] == [
            "(a) #1 (1st)", "(b) #2 (2nd)", "(c) #3 (3rd)",
            "(d) #1 (1st)", "(e) #2 (2nd)", "(f) #3 (3rd)",
        ]
        assert lines.get_title(loc="left") == "(g) Global coverage"
        assert figure._suptitle is None
        assert all(axis._left_title.get_fontweight() == "bold" for axis in maps)
        assert len(lines.get_lines()) == 3
        assert len(figure.axes) == 6 + 1 + 6
        assert (tmp_path / "leading.png").exists()
        plt.close(figure)

    def test_seasonal_maps_share_scale_along_each_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three inputs show only two features, without sample counts.'''
        rng = np.random.default_rng(seed=19921225)
        lon, lat = leading.patch_edges()
        mean = rng.random((4, 3, 32, 16))
        mean[2, 0] *= 3.0

        figure = leading.plot_seasonal_maps(
            ["#1 (1st)", "#2 (2nd)", "#3 (3rd)"],
            mean, rng.random((4, 3, 32, 16)),
            np.array([364, 368, 368, 364]), lon, lat, "test",
            tmp_path / "seasonal.png", dpi=60,
        )

        maps, bars = figure.axes[:16], figure.axes[16:]
        assert [axis.get_title(loc="left") for axis in maps[:4]] == [
            "(a) DJF", "(b) MAM", "(c) JJA", "(d) SON",
        ]
        assert maps[-1].get_title(loc="left") == "(p) SON"
        assert figure._suptitle is None
        assert not any("n =" in text.get_text() or "#3" in text.get_text()
                       for axis in maps for text in axis.texts)
        assert len(bars) == 4
        assert bars[0]._colorbar.vmax == pytest.approx(mean[:, 0].max())
        assert bars[1]._colorbar.vmax == pytest.approx(1.0)
        assert (tmp_path / "seasonal.png").exists()
        assert (tmp_path / "seasonal.pdf").read_bytes().startswith(b"%PDF-")
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestLeadingCoverageErrors:
    r'''Error condition tests.'''

    def test_statistics_reject_unknown_mode(self) -> None:
        r'''A mode other than max or sum raises ValueError.'''
        with pytest.raises(ValueError, match="peak_selection_mode"):
            leading.accumulate_statistics(
                _IdentitySAEStub(), np.zeros((1, 2, 3)), "cpu", 1, "mean",
            )

    def test_seasonal_maps_reject_wrong_shape(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Maps that do not match labels and seasons raise ValueError.'''
        lon, lat = leading.patch_edges()

        with pytest.raises(ValueError, match="Seasonal maps"):
            leading.plot_seasonal_maps(
                ["#1"], np.zeros((3, 1, 32, 16)), np.zeros((3, 1, 32, 16)),
                np.ones(3), lon, lat, "test", tmp_path / "s.png",
            )

    def test_statistics_reject_too_many_positions(self) -> None:
        r'''n_top beyond the dictionary raises ValueError.'''
        with pytest.raises(ValueError, match="n_top"):
            leading.accumulate_statistics(
                _IdentitySAEStub(), np.zeros((1, 2, 3)), "cpu", 1, "sum",
                4,
            )
