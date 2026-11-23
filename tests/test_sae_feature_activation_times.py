# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/classify_features_by_activation_times.py.

Covers the activity encoding, the categories, the episodes, the
per-feature, per-time and specific-time tables and the two figures.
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
from evaluation.sae import classify_features_by_activation_times as acts


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the cache values.'''

    n_input = 4
    n_dict = 4

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(n_times: int) -> np.ndarray:
    r'''6-hourly times from 2020-01-01T00.'''
    return (
        np.datetime64("2020-01-01T00", "h")
        + np.arange(n_times) * np.timedelta64(6, "h")
    )


def _make_activity() -> dict[str, np.ndarray]:
    r'''Ten times of four features: always, intermittent, specific, off.

    Feature 2 fires at times 1, 2 and 8: two episodes, 36 h apart.
    '''
    n_times = 10
    tokens = np.zeros((n_times, 4), dtype=np.int16)
    tokens[:, 0] = 3
    tokens[::2, 1] = 1
    tokens[[1, 2, 8], 2] = [2, 4, 1]
    sums = tokens.astype(np.float32) * 1.5
    sums[2, 2] = 10.0
    stamps = _make_stamps(n_times)
    active = acts.active_mask(tokens, 1)
    categories = acts.classify_features(active.mean(axis=0), 1.0, 0.3)
    return {
        "times": stamps,
        "tokens": tokens,
        "sums": sums,
        "active": active,
        "categories": categories,
        "ranks": np.array([1, 2, 3, 4]),
        "starts": acts.episode_starts(stamps, active, 24),
    }


def _build_tables(data: dict[str, np.ndarray]) -> tuple[pd.DataFrame, ...]:
    r'''Feature, time, specific-time and episode tables of ``data``.'''
    features = acts.feature_table(
        data["times"], data["active"], data["tokens"], data["sums"],
        data["categories"], data["ranks"], data["starts"],
    )
    times = acts.time_table(
        data["times"], data["active"], data["sums"], data["categories"],
    )
    specific = acts.specific_times_table(
        data["times"], data["active"], data["tokens"], data["sums"],
        data["categories"], data["ranks"], data["starts"],
    )
    return features, times, specific, acts.episode_table(specific)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestActivationTimesFunctional:
    r'''End-to-end tables and figures from synthetic activity.'''

    def test_figures_written_for_all_categories(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Both figures are written to disk.'''
        features, times, specific, _ = _build_tables(_make_activity())

        frequency = acts.plot_frequency(
            features, 1.0, 0.3, "title", tmp_path / "f.png", dpi=40,
        )
        timeline = acts.plot_specific_timeline(
            features, times, specific, "title", tmp_path / "t.png",
            dpi=40,
        )

        assert (tmp_path / "f.png").exists()
        assert (tmp_path / "t.png").exists()
        plt.close(frequency)
        plt.close(timeline)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestActivationTimesUnittest:
    r'''Isolated tests for encoding, categories and tables.'''

    def test_encode_activity_counts_tokens_above_threshold(self) -> None:
        r'''n_j(t) counts tokens over the threshold, S_j(t) sums them.'''
        cache = np.zeros((2, 3, 4), dtype=np.float32)
        cache[0, :, 0] = [1.0, 0.2, 0.0]
        cache[1, 1, 3] = 2.0

        tokens, sums, totals = acts.encode_activity(
            _IdentitySAEStub(), cache, "cpu", 1, 0.5,
        )

        np.testing.assert_array_equal(tokens, [[1, 0, 0, 0], [0, 0, 0, 1]])
        np.testing.assert_allclose(sums[0], [1.2, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(totals, [1.2, 0.0, 0.0, 2.0])
        assert tokens.dtype == np.int16

    def test_sum_thresholds_peak_scales_each_feature(self) -> None:
        r'''peak mode: the ratio times each feature's largest sum.'''
        sums = np.array([[2.0, 0.0, 0.0], [8.0, 1.0, 0.0]])

        thresholds = acts.sum_thresholds(sums, "peak", 0.25)

        np.testing.assert_allclose(thresholds, [2.0, 0.25, 0.0])

    def test_sum_thresholds_global_is_one_quantile(self) -> None:
        r'''global mode: one quantile of the positive sums for all.'''
        sums = np.array([[1.0, 0.0], [2.0, 3.0], [0.0, 4.0]])

        thresholds = acts.sum_thresholds(sums, "global",
                                         global_quantile=0.5)

        np.testing.assert_allclose(thresholds, [2.5, 2.5])

    def test_sum_active_mask_needs_positive_sum(self) -> None:
        r'''A zero sum stays inactive under a zero threshold.'''
        sums = np.array([[2.0, 0.0, 0.0], [8.0, 1.0, 0.0]])
        thresholds = acts.sum_thresholds(sums, "peak", 0.25)

        active = acts.sum_active_mask(sums, thresholds)

        np.testing.assert_array_equal(
            active, [[True, False, False], [True, True, False]],
        )

    def test_criterion_tags_every_mode(self) -> None:
        r'''Each activity mode gets its own file-name tag.'''
        args = acts.build_parser().parse_args([])
        tags = []

        for mode in acts.ACTIVITY_MODES:
            args.activity_mode = mode
            tags.append(acts._criterion(args)[0])

        assert tags == ["peak0.1", "global0.5", "tokens1"]

    def test_classify_features_uses_thresholds(self) -> None:
        r'''Frequencies map to always, intermittent, specific, inactive.'''
        categories = acts.classify_features(
            np.array([1.0, 0.95, 0.5, 0.1, 0.0]), 0.9, 0.1,
        )

        assert categories.tolist() == [
            "always", "always", "intermittent", "specific", "inactive",
        ]

    def test_episode_starts_bridge_gaps_up_to_max(self) -> None:
        r'''A 24 h gap stays in the episode, a 30 h one starts anew.'''
        active = np.zeros((10, 1), dtype=bool)
        active[[0, 4, 9], 0] = True

        starts = acts.episode_starts(_make_stamps(10), active, 24)

        assert np.flatnonzero(starts[:, 0]).tolist() == [0, 9]

    def test_feature_table_reports_activity(self) -> None:
        r'''Counts, episodes, means and times follow the activity.'''
        features, _, _, _ = _build_tables(_make_activity())

        row = features.set_index("feature").loc[2]

        assert features["category"].astype(str).tolist() == [
            "always", "intermittent", "specific", "inactive",
        ]
        assert row["n_active_times"] == 3
        assert row["n_episodes"] == 2
        assert row["mean_active_tokens"] == pytest.approx(7 / 3)
        assert row["peak_time"] == pd.Timestamp("2020-01-01T12")
        assert row["last_time"] == pd.Timestamp("2020-01-03T00")
        assert row["m01"] == 3
        assert pd.isna(row["sum_threshold"])
        assert pd.isna(features.set_index("feature").loc[3, "first_time"])

    def test_feature_table_keeps_sum_thresholds(self) -> None:
        r'''Given thresholds land in sum_threshold, per feature.'''
        data = _make_activity()

        features = acts.feature_table(
            data["times"], data["active"], data["tokens"], data["sums"],
            data["categories"], data["ranks"], data["starts"],
            np.array([0.1, 0.2, 0.3, 0.4]),
        )

        np.testing.assert_allclose(
            features.sort_values("feature")["sum_threshold"],
            [0.1, 0.2, 0.3, 0.4],
        )
        assert features.set_index("feature").loc[0, "median_sum"] == (
            pytest.approx(4.5)
        )

    def test_time_table_lists_specific_features(self) -> None:
        r'''Per time, category counts and the specific features.'''
        _, times, _, _ = _build_tables(_make_activity())

        assert times["n_always"].tolist() == [1] * 10
        assert times["n_specific"].tolist() == [
            0, 1, 1, 0, 0, 0, 0, 0, 1, 0,
        ]
        assert times.loc[2, "specific_features"] == "2"
        assert times.loc[0, "specific_features"] == ""

    def test_specific_tables_number_episodes(self) -> None:
        r'''Specific times carry episodes; episodes keep their peak.'''
        _, _, specific, episodes = _build_tables(_make_activity())

        assert specific["episode"].tolist() == [1, 1, 2]
        assert episodes["n_times"].tolist() == [2, 1]
        assert episodes.loc[0, "peak_time"] == pd.Timestamp(
            "2020-01-01T12"
        )
        assert episodes.loc[0, "peak_sum"] == pytest.approx(10.0)

    def test_summary_table_counts_every_category(self) -> None:
        r'''Every category appears, shares sum to one.'''
        features, _, _, _ = _build_tables(_make_activity())

        summary = acts.summary_table(features)

        assert summary["n_features"].tolist() == [1, 1, 1, 1]
        assert summary["fraction"].sum() == pytest.approx(1.0)

    def test_default_output_dir_names_cache_and_dictionary(self) -> None:
        r'''The directory names the cache and the dictionary.'''
        path = acts._default_output_dir(
            pathlib.Path("data/sae/cache_a/dict_b/sae_best.pt"),
        )

        assert path.name == "sae_feature_activation_times_cache_a_dict_b"


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestActivationTimesErrors:
    r'''Invalid settings are refused.'''

    @pytest.mark.parametrize(
        "always, specific", [(1.0, 0.0), (0.5, 0.5), (1.2, 0.1)],
    )
    def test_classify_features_raises_on_bad_fractions(
            self,
            always: float,
            specific: float,
    ) -> None:
        r'''Fractions must satisfy 0 < specific < always <= 1.'''
        with pytest.raises(ValueError, match="specific_fraction"):
            acts.classify_features(np.array([0.5]), always, specific)

    @pytest.mark.parametrize(
        "mode, ratio, quantile, match",
        [
            ("peak", 0.0, 0.5, "peak_ratio"),
            ("peak", 1.5, 0.5, "peak_ratio"),
            ("global", 0.1, 1.0, "global_quantile"),
            ("tokens", 0.1, 0.5, "mode"),
        ],
    )
    def test_sum_thresholds_raises_on_bad_settings(
            self,
            mode: str,
            ratio: float,
            quantile: float,
            match: str,
    ) -> None:
        r'''Ratio, quantile and mode are checked.'''
        with pytest.raises(ValueError, match=match):
            acts.sum_thresholds(np.ones((2, 2)), mode, ratio, quantile)

    def test_active_mask_raises_on_zero_tokens(self) -> None:
        r'''At least one token is needed to be active.'''
        with pytest.raises(ValueError, match="min_active_tokens"):
            acts.active_mask(np.zeros((1, 1)), 0)

    def test_episode_starts_raises_on_negative_gap(self) -> None:
        r'''A negative gap is refused.'''
        with pytest.raises(ValueError, match="max_gap_hours"):
            acts.episode_starts(_make_stamps(1), np.ones((1, 1)), -1)

    def test_encode_activity_raises_on_bad_settings(self) -> None:
        r'''Batch size must be positive, the threshold non-negative.'''
        cache = np.zeros((1, 1, 4), dtype=np.float32)

        with pytest.raises(ValueError, match="snapshots_per_batch"):
            acts.encode_activity(_IdentitySAEStub(), cache, "cpu", 0)
        with pytest.raises(ValueError, match="activation_threshold"):
            acts.encode_activity(_IdentitySAEStub(), cache, "cpu", 1, -1.0)

    def test_plot_specific_timeline_raises_on_zero_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''At least one timeline row is needed.'''
        features, times, specific, _ = _build_tables(_make_activity())

        with pytest.raises(ValueError, match="timeline-features"):
            acts.plot_specific_timeline(
                features, times, specific, "t", tmp_path / "t.png", 0,
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestActivationTimesEdgeCases:
    r'''Empty selections.'''

    def test_no_specific_feature_gives_empty_outputs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without specific features no episode or timeline is made.'''
        data = _make_activity()
        data["categories"] = acts.classify_features(
            data["active"].mean(axis=0), 1.0, 0.1,
        )
        features, times, specific, episodes = _build_tables(data)

        timeline = acts.plot_specific_timeline(
            features, times, specific, "t", tmp_path / "t.png",
        )

        assert specific.empty
        assert episodes.empty
        assert timeline is None
        assert not (tmp_path / "t.png").exists()
