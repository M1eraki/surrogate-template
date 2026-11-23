# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_feature_peak_variables.py.

Covers variable parsing, the single encoding pass, feature choice and
the row-per-time figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

# Internal modules
from evaluation.sae import plot_sae_feature_peak_variables as peaks


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encodes each input vector to its positive part.'''

    def __init__(self, width: int) -> None:
        self.n_input = width
        self.n_dict = width

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values.clamp(min=0.0), None


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPeakVariablesUnittest:
    r'''Isolated tests for parsing, encoding and feature choice.'''

    def test_parse_variable_reads_levels_and_surface_names(self) -> None:
        r'''Level names give the level; surface names their variable.'''
        q700 = peaks.parse_variable("q700")
        mslp = peaks.parse_variable("mslp")

        assert (q700.variable, q700.level, q700.label) == (
            "specific_humidity", 700, "Q700",
        )
        assert (mslp.variable, mslp.level) == (
            "mean_sea_level_pressure", None,
        )

    def test_temperatures_use_seismic_centred_on_zero(self) -> None:
        r'''T2m and level temperatures use seismic, symmetric about 0.'''
        for name in ("t2m", "t850"):
            spec = peaks.parse_variable(name)

            assert (spec.cmap, spec.zero_centred, spec.unit) == (
                "seismic", True, "°C",
            )

    def test_variable_conversion_to_display_units(self) -> None:
        r'''Z in m, T2m in Celsius, Q in g/kg and MSLP in hPa.'''
        np.testing.assert_allclose(
            peaks.parse_variable("z500").convert(np.array([9.80665e3])),
            [1000.0],
        )
        np.testing.assert_allclose(
            peaks.parse_variable("t2m").convert(np.array([273.15])), [0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            peaks.parse_variable("q700").convert(np.array([0.004])), [4.0],
        )
        np.testing.assert_allclose(
            peaks.parse_variable("mslp").convert(np.array([101325.0])),
            [1013.25],
        )

    def test_encode_statistics_gives_maxima_and_feature_map_ranking(
            self,
    ) -> None:
        r'''M(t) is the token maximum; total ranking follows the sums.'''
        cache = np.zeros((3, 512, 2), dtype=np.float32)
        cache[:, 7, 0] = [1.0, 4.0, 2.0]
        cache[:, :, 1] = 0.5
        token_lon = np.repeat(5.625 + 11.25 * np.arange(32), 16)
        token_lat = np.tile(-84.375 + 11.25 * np.arange(16), 32)

        maxima, atlas = peaks.encode_statistics(
            _IdentitySAEStub(2), cache, torch.device("cpu"), 2,
            token_lon, token_lat, pathlib.Path("sae.pt"),
        )
        scores = peaks.feature_scores(atlas, "total")

        np.testing.assert_allclose(maxima[:, 0], [1.0, 4.0, 2.0])
        np.testing.assert_allclose(maxima[:, 1], 0.5)
        np.testing.assert_allclose(scores, [7.0, 0.5 * 3 * 512])
        assert peaks.choose_feature(scores, None, 1) == (1, 1)
        assert int(atlas["n_snapshots"]) == 3

    def test_encode_statistics_can_sum_tokens_for_peak_selection(
            self,
    ) -> None:
        r'''Sum mode scores each snapshot by all 512 token activations.'''
        cache = np.zeros((2, 512, 1), dtype=np.float32)
        cache[0, :2, 0] = [4.0, 3.0]
        cache[1, :3, 0] = [3.0, 3.0, 3.0]
        token_lon = np.repeat(5.625 + 11.25 * np.arange(32), 16)
        token_lat = np.tile(-84.375 + 11.25 * np.arange(16), 32)

        sums, _ = peaks.encode_statistics(
            _IdentitySAEStub(1), cache, torch.device("cpu"), 2,
            token_lon, token_lat, pathlib.Path("sae.pt"),
            peak_selection_mode="sum",
        )

        np.testing.assert_allclose(sums[:, 0], [7.0, 9.0])

    def test_feature_scores_restore_the_module_setting(self) -> None:
        r'''Ranking by another score leaves RANK_BY unchanged.'''
        before = peaks.feature_maps.RANK_BY
        atlas = {
            "token_lon": np.repeat(5.625 + 11.25 * np.arange(32), 16),
            "token_lat": np.tile(-84.375 + 11.25 * np.arange(16), 32),
            "max_act": np.array([3.0, 1.0]),
        }

        scores = peaks.feature_scores(atlas, "max_act")

        np.testing.assert_allclose(scores, [3.0, 1.0])
        assert peaks.feature_maps.RANK_BY == before

    def test_choose_features_accepts_one_or_several(self) -> None:
        r'''Ranks or indices give one (feature, rank) pair each.'''
        scores = np.array([2.0, 9.0, 5.0])

        assert peaks.choose_features(scores, None, [1]) == [(1, 1)]
        assert peaks.choose_features(scores, None, [1, 3]) == [
            (1, 1), (0, 3),
        ]
        assert peaks.choose_features(scores, [2, 1], [1]) == [
            (2, 2), (1, 1),
        ]

    def test_summed_maps_add_features_token_by_token(self) -> None:
        r'''The sum is per token, so its maximum is not a sum of maxima.'''
        cache = np.zeros((2, 512, 3), dtype=np.float32)
        cache[:, 0, 0] = 3.0
        cache[:, 1, 1] = 2.0
        cache[:, 0, 2] = 1.0

        summed = peaks.summed_feature_maps(
            _IdentitySAEStub(3), cache, [0, 1], torch.device("cpu"), 1,
        )

        assert summed.shape == (2, 512)
        np.testing.assert_allclose(summed[:, 0], 3.0)
        np.testing.assert_allclose(summed[:, 1], 2.0)
        np.testing.assert_allclose(summed.max(axis=1), 3.0)

    def test_feature_label_names_one_feature_or_a_sum(self) -> None:
        r'''One feature is named; several read as a sum.'''
        assert peaks.feature_label([7]) == "Feature #7"
        assert peaks.feature_label([7, 9]) == "Sum of #7 + #9"

    def test_parser_accepts_several_ranks(self) -> None:
        r'''Ranks and the max/sum peak-selection switch are accepted.'''
        parser = peaks.build_parser()

        defaults = parser.parse_args([])
        assert defaults.feature_rank == [1]
        assert defaults.peak_selection_mode == "max"
        assert parser.parse_args(
            ["--feature-rank", "1", "2"],
        ).feature_rank == [1, 2]
        assert parser.parse_args(
            ["--peak-selection-mode", "sum"],
        ).peak_selection_mode == "sum"

    def test_choose_feature_by_index_or_rank(self) -> None:
        r'''An index reports its rank; a rank picks its feature.'''
        totals = np.array([2.0, 9.0, 5.0])

        assert peaks.choose_feature(totals, None, 1) == (1, 1)
        assert peaks.choose_feature(totals, 2, 1) == (2, 2)

    def test_dominant_features_take_the_largest_score(self) -> None:
        r'''Every time's dominant feature is its argmax over features.'''
        scores = np.array([[1.0, 4.0, 2.0], [7.0, 1.0, 3.0]])

        np.testing.assert_array_equal(
            peaks.dominant_features(scores), [1, 0],
        )

    def test_select_dominant_peaks_skips_non_dominant_times(self) -> None:
        r'''A stronger peak where the feature is not dominant is skipped.'''
        stamps = np.arange(
            "2020-01-01T00", "2020-01-03T00", 6, dtype="datetime64[h]",
        )
        series = np.array([9.0, 1.0, 5.0, 2.0, 8.0, 3.0, 4.0, 0.5])
        eligible = np.array([False, True, True, True, False, True, True,
                             True])

        chosen = peaks.select_dominant_peaks(
            series, stamps, eligible, 2, 12,
        )

        np.testing.assert_array_equal(chosen, [2, 6])

    def test_select_dominant_peaks_returns_fewer_when_exhausted(
            self,
    ) -> None:
        r'''Too few separated dominant times give a shorter selection.'''
        stamps = np.arange(
            "2020-01-01T00", "2020-01-02T00", 6, dtype="datetime64[h]",
        )

        chosen = peaks.select_dominant_peaks(
            np.array([4.0, 3.0, 2.0, 1.0]), stamps,
            np.array([True, True, False, False]), 3, 48,
        )

        np.testing.assert_array_equal(chosen, [0])

    def test_parser_requires_dominant_by_default(self) -> None:
        r'''Dominance is required unless --no-require-dominant is given.'''
        parser = peaks.build_parser()

        assert parser.parse_args([]).require_dominant is True
        assert parser.parse_args(
            ["--no-require-dominant"],
        ).require_dominant is False


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPeakVariablesFunctional:
    r'''Figure-level tests.'''

    def test_plot_has_a_row_per_time_and_column_per_quantity(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two times and two variables give 2 x 3 maps and 3 bars.'''
        rng = np.random.default_rng(seed=19921225)
        specs = [peaks.parse_variable("z500"), peaks.parse_variable("u850")]
        fields = [
            5500.0 + 50.0 * rng.normal(size=(2, 64, 32)),
            10.0 * rng.normal(size=(2, 64, 32)),
        ]
        times = np.array(["2020-07-14T06", "2020-03-02T18"],
                         dtype="datetime64[h]")

        figure = peaks.plot_peak_rows(
            times, np.array([3.1, 2.7]), rng.random((2, 64, 32)),
            fields, specs, 5.625 * np.arange(64),
            np.linspace(-87.1875, 87.1875, 32), tmp_path / "peaks.png",
            "test", dpi=60,
        )

        assert [axis.get_title() for axis in figure.axes[:3]] == [
            "SAE activation", "Z500", "U850",
        ]
        assert len(figure.axes) == 2 * 3 + 3
        assert figure.axes[6].get_xlabel() == "SAE activation"
        assert (tmp_path / "peaks.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPeakVariablesErrors:
    r'''Error condition tests.'''

    def test_parse_variable_rejects_unknown_name(self) -> None:
        r'''An unknown name raises ValueError.'''
        with pytest.raises(ValueError, match="Unknown variable"):
            peaks.parse_variable("rh700")

    def test_feature_scores_rejects_unknown_ranking(self) -> None:
        r'''A ranking outside the feature-map choices raises.'''
        with pytest.raises(ValueError, match="Unknown ranking"):
            peaks.feature_scores({}, "median")

    def test_choose_features_rejects_repeats(self) -> None:
        r'''The same feature twice raises ValueError.'''
        with pytest.raises(ValueError, match="repeat"):
            peaks.choose_features(np.ones(3), [1, 1], [1])

    def test_choose_feature_rejects_out_of_range(self) -> None:
        r'''Feature and rank outside the dictionary raise ValueError.'''
        totals = np.ones(3)

        with pytest.raises(ValueError, match="--feature"):
            peaks.choose_feature(totals, 3, 1)
        with pytest.raises(ValueError, match="--feature-rank"):
            peaks.choose_feature(totals, None, 4)

    def test_select_dominant_peaks_rejects_no_dominant_time(self) -> None:
        r'''A feature that never dominates raises ValueError.'''
        stamps = np.arange(
            "2020-01-01T00", "2020-01-02T00", 6, dtype="datetime64[h]",
        )

        with pytest.raises(ValueError, match="dominant feature at no"):
            peaks.select_dominant_peaks(
                np.ones(4), stamps, np.zeros(4, dtype=bool), 2, 6,
            )
