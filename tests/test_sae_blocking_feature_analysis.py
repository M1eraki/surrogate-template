# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/blocking_feature_analysis.py and plots.

Covers the day-level aggregation of snapshots, incomplete days, the
season weights, the independent resampling units, the feature
comparison with unequal groups, zero-activation features and event
counts, the intervals and the permutation test, the candidate
selection, the token-day frequency and the figures.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

# Internal modules
from evaluation.sae import blocking_feature_analysis as analysis
from evaluation.sae import blocking_feature_plots as plots


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(n_days: int, hours: tuple = (0, 6, 12, 18)) -> np.ndarray:
    r'''Snapshot times of ``n_days`` days from 2020-01-01.'''
    days = np.datetime64("2020-01-01T00", "h") + np.arange(n_days) * 24
    return np.concatenate([
        days[:, None] + np.asarray(hours)[None, :]
    ], axis=None).astype("datetime64[h]")


def _make_daily(
        active: np.ndarray,
        intensity: np.ndarray | None = None,
        start: str = "2020-01-01",
) -> analysis.DailyMetrics:
    r'''Daily metrics with the given active flags, one row per day.'''
    flags = np.asarray(active, dtype=bool)
    values = (
        flags.astype(np.float32) if intensity is None
        else np.asarray(intensity, dtype=np.float32)
    )
    n_days = flags.shape[0]
    return analysis.DailyMetrics(
        days=pd.date_range(start, periods=n_days),
        n_hours=np.full(n_days, 4),
        complete=np.ones(n_days, dtype=bool),
        active=flags,
        n_active_hours=flags.astype(np.int8),
        area_fraction=0.5 * flags.astype(np.float32),
        intensity=values,
        region_sum=values * 2.0,
    )


def _make_groups() -> dict[str, np.ndarray]:
    r'''Seven days: two blocking events (2 + 1 days), four other days.

    Days 0-1 belong to event 1, day 3 to event 2; days 2, 4, 5, 6 are
    non-blocking.  Feature 0 fires on every blocking day and on one
    non-blocking day, feature 1 never, feature 2 on non-blocking days
    only and feature 3 in event 1 only.
    '''
    groups = np.array(["blocking", "blocking", "non_blocking", "blocking",
                       "non_blocking", "non_blocking", "non_blocking"],
                      dtype=object)
    events = np.array([1, 1, 0, 2, 0, 0, 0])
    active = np.zeros((7, 4), dtype=bool)
    active[[0, 1, 3], 0] = True
    active[2, 0] = True
    active[[2, 4, 5], 2] = True
    active[[0, 1], 3] = True
    daily = _make_daily(active)
    weights = analysis.day_weights(groups, daily.days)
    clusters = analysis.assign_clusters(daily.days, groups, events, 7)
    return {"daily": daily, "groups": groups, "events": events,
            "weights": weights, "clusters": clusters}


def _make_table() -> pd.DataFrame:
    r'''Comparison of the ``_make_groups`` days with intervals.'''
    data = _make_groups()
    return analysis.compare_features(
        data["daily"], data["groups"], data["weights"], data["clusters"],
        data["events"], n_bootstrap=50, seed=19921225,
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBlockingFeatureFunctional:
    r'''From the comparison table to the written figures.'''

    def test_share_and_intensity_figures_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Scatter, share and intensity figures are saved.'''
        table = _make_table()
        preferring, avoiding = analysis.select_candidates(table, 3, 1)

        figures = [
            plots.plot_proportion_scatter(
                table, preferring, avoiding, "caption",
                tmp_path / "a.png", dpi=30,
            ),
            plots.plot_proportion_scatter(
                table, preferring, avoiding, "caption",
                tmp_path / "d.png", dpi=30, quantity="intensity",
            ),
            plots.plot_proportion_scatter(
                table, preferring, avoiding, "caption",
                tmp_path / "e.png", dpi=30, quantity="nonzero_intensity",
            ),
            plots.plot_candidate_intensity(
                preferring, avoiding, "caption", tmp_path / "f.png",
                dpi=30, quantity="nonzero_intensity",
            ),
            plots.plot_candidate_proportions(
                preferring, avoiding, "caption", tmp_path / "b.png",
                dpi=30,
            ),
            plots.plot_candidate_intensity(
                preferring, avoiding, "caption", tmp_path / "c.png",
                dpi=30,
            ),
        ]

        for name in ("a", "b", "c", "d", "e", "f"):
            assert (tmp_path / f"{name}.png").exists()
        for figure in figures:
            plt.close(figure)

    def test_map_and_series_figures_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Token maps and event series are saved.'''
        lon = np.repeat(np.arange(32) * 11.25 + 2.8125, 16)
        lat = np.tile(np.linspace(-84.4, 84.4, 16), 32)
        rng = np.random.default_rng(seed=19921225)
        frequency = {
            "blocking": rng.uniform(size=(512, 2)),
            "non_blocking": rng.uniform(size=(512, 2)),
        }
        frequency["difference"] = (
            frequency["blocking"] - frequency["non_blocking"]
        )
        events = pd.DataFrame({
            "blocking_event_id": [1, 2],
            "event_start": pd.to_datetime(["2020-01-02", "2020-01-05"]),
            "event_end": pd.to_datetime(["2020-01-03", "2020-01-05"]),
        })

        first = plots.plot_token_frequency_maps(
            frequency, [7, 9], "title", "caption", lon, lat,
            tmp_path / "m.png", (0.0, 60.0, 35.0, 85.0), dpi=30,
        )
        second = plots.plot_event_timeseries(
            pd.date_range("2020-01-01", periods=7),
            rng.uniform(size=(7, 2)), [7, 9], events, "caption",
            tmp_path / "s.png", dpi=30,
        )

        assert (tmp_path / "m.png").exists()
        assert (tmp_path / "s.png").exists()
        plt.close(first)
        plt.close(second)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBlockingFeatureUnittest:
    r'''Isolated tests of the analysis functions.'''

    def test_aggregate_daily_reduces_hours_to_days(self) -> None:
        r'''Four snapshots give one day: counts, shares and means.'''
        counts = np.array([[2, 0], [0, 0], [4, 0], [0, 0]])
        sums = np.array([[1.0, 0.0], [0.0, 0.0], [3.0, 0.0], [0.0, 0.0]])

        daily, incomplete = analysis.aggregate_daily(
            _make_stamps(1), counts, sums, n_tokens=4,
            min_active_hours=2,
        )

        assert daily.days.size == 1
        assert daily.active.tolist() == [[True, False]]
        assert daily.n_active_hours.tolist() == [[2, 0]]
        np.testing.assert_allclose(daily.area_fraction, [[0.375, 0.0]])
        np.testing.assert_allclose(daily.intensity, [[0.25, 0.0]])
        np.testing.assert_allclose(daily.region_sum, [[1.0, 0.0]])
        np.testing.assert_allclose(daily.accumulated, [[4.0, 0.0]])
        np.testing.assert_allclose(daily.active_token_hours, [[6.0, 0.0]])
        assert incomplete.empty

    def test_aggregate_daily_min_active_hours(self) -> None:
        r'''One active snapshot is not enough when two are required.'''
        counts = np.array([[1], [0], [0], [0]])

        daily, _ = analysis.aggregate_daily(
            _make_stamps(1), counts, counts.astype(float), 4,
            min_active_hours=2,
        )

        assert daily.active.tolist() == [[False]]

    def test_aggregate_daily_ignores_other_hours(self) -> None:
        r'''Snapshots outside the hours do not enter the day.'''
        stamps = _make_stamps(1, (0, 3, 6, 12, 18))
        counts = np.array([[0], [9], [0], [0], [0]])

        daily, _ = analysis.aggregate_daily(
            stamps, counts, counts.astype(float), 9,
        )

        assert daily.active.tolist() == [[False]]

    @pytest.mark.parametrize("rule, n_days", [("drop", 1), ("keep", 2)])
    def test_aggregate_daily_incomplete_days(
            self,
            rule: str,
            n_days: int,
    ) -> None:
        r'''A day missing an hour is reported, then dropped or kept.'''
        stamps = _make_stamps(2)[:-1]
        counts = np.zeros((7, 1), dtype=np.int16)
        counts[4:6] = 1

        daily, report = analysis.aggregate_daily(
            stamps, counts, counts.astype(float), 2, min_active_hours=3,
            incomplete=rule,
        )

        assert daily.days.size == n_days
        assert report["hours_found"].tolist() == ["00,06,12"]
        assert report["action"].tolist() == [
            "dropped" if rule == "drop" else "kept"
        ]
        if rule == "keep":
            assert daily.complete.tolist() == [True, False]
            assert daily.active.tolist() == [[False], [False]]

    def test_day_weights_match_months(self) -> None:
        r'''Month weights give other days the blocking month shares.'''
        groups = np.array(["blocking", "blocking", "non_blocking",
                           "non_blocking", "non_blocking", "excluded"])
        days = pd.to_datetime(["2020-01-05", "2020-02-05", "2020-01-06",
                               "2020-02-06", "2020-02-07", "2020-01-07"])

        weights = analysis.day_weights(groups, days, "month")

        np.testing.assert_allclose(weights, [1, 1, 1.5, 0.75, 0.75, 0])
        other = groups == "non_blocking"
        january = (days.month == 1) & other
        assert weights[january].sum() / weights[other].sum() == (
            pytest.approx(0.5)
        )

    def test_day_weights_none_keeps_compared_days(self) -> None:
        r'''Without adjustment every compared day weighs 1.'''
        weights = analysis.day_weights(
            np.array(["blocking", "excluded", "non_blocking"]),
            pd.date_range("2020-01-01", periods=3),
        )

        assert weights.tolist() == [1.0, 0.0, 1.0]

    def test_assign_clusters_events_blocks_and_gaps(self) -> None:
        r'''Events, block length and calendar gaps define the units.'''
        days = pd.to_datetime([
            "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
            "2020-01-05", "2020-01-07", "2020-01-08", "2020-01-09",
        ])
        groups = np.array(["non_blocking", "non_blocking", "non_blocking",
                           "blocking", "blocking", "non_blocking",
                           "excluded", "blocking"])
        events = np.array([0, 0, 0, 1, 1, 0, 0, 2])

        clusters = analysis.assign_clusters(days, groups, events, 2)

        assert clusters.tolist() == [2, 2, 3, 0, 0, 4, -1, 1]

    def test_compare_features_unequal_groups(self) -> None:
        r'''Shares use each group's own day count.'''
        table = _make_table().set_index("feature")

        assert table.loc[0, "n_days_blocking"] == 3
        assert table.loc[0, "n_days_non_blocking"] == 4
        assert table.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert table.loc[0, "p_non_blocking"] == pytest.approx(0.25)
        assert table.loc[0, "p_diff"] == pytest.approx(0.75)
        assert table.loc[0, "area_diff"] == pytest.approx(0.375)

    def test_compare_features_zero_activation_feature(self) -> None:
        r'''A silent feature has zero shares and no conditional mean.'''
        row = _make_table().set_index("feature").loc[1]

        assert row["p_blocking"] == 0.0
        assert row["p_diff"] == 0.0
        assert row["intensity_diff"] == 0.0
        assert np.isnan(row["cond_intensity_blocking"])
        assert row["only_in_sample"] == ""

    def test_compare_features_counts_distinct_events(self) -> None:
        r'''Events with activity are counted once, not per day.'''
        table = _make_table().set_index("feature")

        assert table.loc[0, "n_events"] == 2
        assert table.loc[0, "n_events_active"] == 2
        assert table.loc[3, "n_events_active"] == 1
        assert table.loc[3, "n_active_days_blocking"] == 2
        assert table.loc[3, "only_in_sample"] == "blocking"
        assert table.loc[2, "only_in_sample"] == "non_blocking"
        assert table.loc[2, "n_units_active_non_blocking"] == 2

    def test_compare_features_conditional_intensity(self) -> None:
        r'''Conditional intensity averages the active days only.'''
        data = _make_groups()
        intensity = data["daily"].active * 2.0
        intensity[0, 0] = 4.0
        daily = _make_daily(data["daily"].active, intensity)

        table = analysis.compare_features(
            daily, data["groups"], data["weights"], data["clusters"],
            data["events"], n_bootstrap=0,
        )

        assert table.loc[0, "cond_intensity_blocking"] == (
            pytest.approx(8.0 / 3.0)
        )
        assert table.loc[0, "intensity_blocking"] == pytest.approx(8 / 3)
        assert np.isnan(table.loc[0, "p_diff_lo"])

    def test_compare_features_ignores_zero_weight_days(self) -> None:
        r'''A day of weight 0 leaves every statistic unchanged.'''
        data = _make_groups()
        weights = data["weights"].copy()
        weights[2] = 0.0

        table = analysis.compare_features(
            data["daily"], data["groups"], weights, data["clusters"],
            data["events"], n_bootstrap=0,
        )

        assert table.loc[0, "n_days_non_blocking"] == 3
        assert table.loc[0, "p_non_blocking"] == pytest.approx(0.0)

    def test_compare_features_intervals_bracket_estimates(self) -> None:
        r'''Bootstrap bounds bracket the estimates and are seeded.'''
        first, second = _make_table(), _make_table()

        assert np.all(first["p_diff_lo"] <= first["p_diff"] + 1e-12)
        assert np.all(first["p_diff_hi"] >= first["p_diff"] - 1e-12)
        np.testing.assert_allclose(first["p_diff_lo"], second["p_diff_lo"])
        assert first["significant"].sum() == 0
        assert first["p_value"].isna().all()

    def test_compare_features_permutation_and_fdr(self) -> None:
        r'''With inference, p-values and q-values are valid.'''
        data = _make_groups()

        table = analysis.compare_features(
            data["daily"], data["groups"], data["weights"],
            data["clusters"], data["events"], n_bootstrap=0,
            inference=True, n_permutations=99,
        )

        assert table["p_value"].between(0.01, 1.0).all()
        assert np.all(table["q_value"] >= table["p_value"] - 1e-12)

    def test_benjamini_hochberg_is_monotone(self) -> None:
        r'''q-values keep the order of the p-values and stay <= 1.'''
        p_values = np.array([0.001, 0.5, 0.02, 0.9, 0.03])

        q_values = analysis.benjamini_hochberg(p_values)

        order = np.argsort(p_values)
        assert np.all(np.diff(q_values[order]) >= 0)
        assert q_values.max() <= 1.0
        assert q_values[0] == pytest.approx(0.005)

    @pytest.mark.parametrize(
        "events, years, allowed",
        [(12, 1, False), (30, 1, False), (30, 3, True)],
    )
    def test_inference_allowed(
            self,
            events: int,
            years: int,
            allowed: bool,
    ) -> None:
        r'''Inference needs enough events and years.'''
        result, status = analysis.inference_allowed(events, years, 20, 2)

        assert result is allowed
        assert ("exploratory" in status) is not allowed

    def test_select_candidates_orders_and_filters(self) -> None:
        r'''Ranking by share difference, area as tie break, units kept.'''
        table = pd.DataFrame({
            "feature": [0, 1, 2, 3, 4],
            "p_diff": [0.4, 0.4, 0.6, -0.3, -0.1],
            "area_diff": [0.1, 0.2, 0.0, -0.1, -0.2],
            "n_events_active": [2, 2, 1, 0, 0],
            "n_units_active_non_blocking": [1, 1, 1, 3, 2],
        })

        preferring, avoiding = analysis.select_candidates(table, 5, 2)

        assert preferring["feature"].tolist() == [1, 0]
        assert avoiding["feature"].tolist() == [3, 4]

    def test_select_candidates_by_intensity(self) -> None:
        r'''Intensity rankings order by their differences; NaN drops.'''
        table = pd.DataFrame({
            "feature": [0, 1, 2, 3, 4],
            "p_diff": [0.4, 0.1, 0.6, -0.3, -0.1],
            "area_diff": [0.1, 0.2, 0.0, -0.1, -0.2],
            "intensity_diff": [0.002, 0.009, 0.001, -0.001, -0.004],
            "nonzero_intensity_diff": [0.3, np.nan, 0.5, -0.2, -0.1],
            "n_events_active": [2, 2, 2, 0, 0],
            "n_units_active_non_blocking": [1, 1, 1, 3, 2],
        })

        by_share, _ = analysis.select_candidates(table, 5, 2)
        with_zeros, avoiding = analysis.select_candidates(
            table, 5, 2, rank_by="intensity_with_zeros",
        )
        nonzero, nonzero_avoiding = analysis.select_candidates(
            table, 5, 2, rank_by="intensity",
        )

        assert by_share["feature"].tolist() == [2, 0, 1]
        assert with_zeros["feature"].tolist() == [1, 0, 2]
        assert avoiding["feature"].tolist() == [4, 3]
        assert nonzero["feature"].tolist() == [2, 0]
        assert nonzero_avoiding["feature"].tolist() == [3, 4]

    def test_compare_features_region_sum_difference(self) -> None:
        r'''Token sums are compared without dividing by the tokens.'''
        table = _make_table().set_index("feature")

        assert table.loc[0, "region_sum_blocking"] == pytest.approx(2.0)
        assert table.loc[0, "region_sum_non_blocking"] == (
            pytest.approx(0.5)
        )
        assert table.loc[0, "region_sum_diff"] == pytest.approx(1.5)
        assert table.loc[0, "region_sum_diff_lo"] <= 1.5 + 1e-12
        assert table.loc[0, "region_sum_diff_hi"] >= 1.5 - 1e-12

    def test_select_candidates_by_sum(self) -> None:
        r'''The sum ranking orders by the token-summed difference.'''
        table = pd.DataFrame({
            "feature": [0, 1, 2, 3],
            "p_diff": [0.4, 0.1, 0.6, -0.3],
            "region_sum_diff": [2.0, 9.0, 1.0, -3.0],
            "n_events_active": [2, 2, 2, 0],
            "n_units_active_non_blocking": [1, 1, 1, 3],
        })

        preferring, avoiding = analysis.select_candidates(
            table, 5, 2, rank_by="sum",
        )

        assert preferring["feature"].tolist() == [1, 0, 2]
        assert avoiding["feature"].tolist() == [3]

    def test_compare_features_nonzero_intensity(self) -> None:
        r'''Zero-excluding means pool activation over active tokens.'''
        daily = analysis.DailyMetrics(
            days=pd.date_range("2020-01-01", periods=3),
            n_hours=np.full(3, 4), complete=np.ones(3, dtype=bool),
            active=np.array([[True, True], [True, False], [False, True]]),
            n_active_hours=np.ones((3, 2), dtype=np.int8),
            area_fraction=np.full((3, 2), 0.1, dtype=np.float32),
            intensity=np.full((3, 2), 0.1, dtype=np.float32),
            region_sum=np.full((3, 2), 0.4, dtype=np.float32),
            accumulated=np.array([[6.0, 1.0], [4.0, 0.0], [0.0, 3.0]]),
            active_token_hours=np.array([[2.0, 1.0], [4.0, 0.0],
                                         [0.0, 2.0]]),
        )
        groups = np.array(["blocking", "blocking", "non_blocking"],
                          dtype=object)
        events = np.array([1, 1, 0])

        table = analysis.compare_features(
            daily, groups, np.ones(3),
            analysis.assign_clusters(daily.days, groups, events), events,
            n_bootstrap=20,
        ).set_index("feature")

        assert table.loc[0, "nonzero_intensity_blocking"] == (
            pytest.approx(10.0 / 6.0)
        )
        assert np.isnan(table.loc[0, "nonzero_intensity_non_blocking"])
        assert np.isnan(table.loc[0, "nonzero_intensity_diff"])
        assert table.loc[1, "nonzero_intensity_diff"] == pytest.approx(-0.5)
        assert np.isnan(table.loc[0, "nonzero_intensity_diff_lo"])

    def test_token_day_frequency(self) -> None:
        r'''Token-day shares follow the active days of each group.'''
        stamps = _make_stamps(2, (0, 6))
        active = np.zeros((4, 2, 1), dtype=bool)
        active[0, 0, 0] = True
        active[2:, 1, 0] = True
        daily = _make_daily(np.zeros((2, 1)))
        daily.n_hours = np.array([2, 2])

        frequency = analysis.token_day_frequency(
            active, stamps, daily,
            np.array(["blocking", "non_blocking"], dtype=object),
            np.ones(2), min_active_hours=2,
        )

        np.testing.assert_allclose(frequency["blocking"][:, 0], [0, 0])
        np.testing.assert_allclose(frequency["non_blocking"][:, 0], [0, 1])
        np.testing.assert_allclose(frequency["difference"][:, 0], [0, -1])

    def test_token_day_intensity_averages_with_zeros(self) -> None:
        r'''Day means include zero snapshots; days are weighted.'''
        stamps = _make_stamps(3, (0, 6))
        values = np.zeros((6, 2, 1), dtype=np.float32)
        values[0, 0, 0] = 4.0
        values[2:4, 1, 0] = 1.0
        values[4, 1, 0] = 3.0
        daily = _make_daily(np.zeros((3, 1)))
        daily.n_hours = np.array([2, 2, 2])

        intensity = analysis.token_day_intensity(
            values, stamps, daily,
            np.array(["blocking", "non_blocking", "non_blocking"],
                     dtype=object),
            np.array([1.0, 1.0, 3.0]),
        )

        np.testing.assert_allclose(intensity["blocking"][:, 0], [2.0, 0])
        np.testing.assert_allclose(intensity["non_blocking"][:, 0],
                                   [0.0, 1.375])
        np.testing.assert_allclose(intensity["difference"][:, 0],
                                   [2.0, -1.375])

    def test_token_day_conditional_intensity_skips_inactive_days(
            self,
    ) -> None:
        r'''Only active token-days enter; never-active tokens are NaN.'''
        stamps = _make_stamps(3, (0, 6))
        values = np.zeros((6, 2, 1), dtype=np.float32)
        values[0, 0, 0] = 4.0
        values[2:4, 1, 0] = 1.0
        values[4, 1, 0] = 3.0
        daily = _make_daily(np.zeros((3, 1)))
        daily.n_hours = np.array([2, 2, 2])
        groups = np.array(["blocking", "non_blocking", "non_blocking"],
                          dtype=object)

        conditional = analysis.token_day_conditional_intensity(
            values, stamps, daily, groups, np.array([1.0, 1.0, 3.0]),
        )
        strict = analysis.token_day_conditional_intensity(
            values, stamps, daily, groups, np.ones(3),
            min_active_hours=2,
        )

        np.testing.assert_allclose(conditional["blocking"][:, 0],
                                   [2.0, np.nan])
        assert np.isnan(conditional["non_blocking"][0, 0])
        assert conditional["non_blocking"][1, 0] == pytest.approx(1.375)
        assert conditional["n_active_days_non_blocking"][1, 0] == 2
        assert np.isnan(conditional["difference"]).all()
        assert strict["non_blocking"][1, 0] == pytest.approx(1.0)
        assert strict["n_active_days_non_blocking"][1, 0] == 1

    def test_token_maps_leave_nan_blank(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''NaN tokens are drawn without breaking the colour scales.'''
        lon = np.repeat(np.arange(32) * 11.25 + 2.8125, 16)
        lat = np.tile(np.linspace(-84.4, 84.4, 16), 32)
        values = np.full((512, 1), np.nan)
        values[:10] = 0.5
        maps = {"blocking": values, "non_blocking": values,
                "difference": values - values}

        figure = plots.plot_token_frequency_maps(
            maps, [3], "title", "caption", lon, lat, tmp_path / "n.png",
            dpi=30,
        )

        assert (tmp_path / "n.png").exists()
        plt.close(figure)

    def test_proportion_scatter_marks_blocking_candidates_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without show_avoiding only the red candidates are named.'''
        table = _make_table()
        preferring, avoiding = analysis.select_candidates(table, 3, 1)

        figure = plots.plot_proportion_scatter(
            table, preferring, avoiding, "caption", tmp_path / "a.png",
            dpi=30, show_avoiding=False,
        )

        axis = figure.axes[0]
        names = sorted(text.get_text() for text in axis.texts)
        assert len(axis.collections) == 2
        assert names == sorted(f"#{f}" for f in preferring["feature"])
        assert not avoiding.empty
        assert axis.get_title() == "caption"
        plt.close(figure)

    def test_token_maps_european_extent(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A regional view crosses 0 E with the tokens west of it.'''
        lon = np.repeat(np.arange(32) * 11.25 + 2.8125, 16)
        lat = np.tile(np.linspace(-84.4, 84.4, 16), 32)
        values = np.zeros((512, 1))
        maps = {"blocking": values, "non_blocking": values,
                "difference": values}

        figure = plots.plot_token_frequency_maps(
            maps, [3], "title", "caption", lon, lat, tmp_path / "e.png",
            (0.0, 60.0, 35.0, 85.0), dpi=30,
            extent=(-40.0, 90.0, 20.0, 88.0),
        )
        edges, order = plots._display_lon_edges(lon)

        assert (tmp_path / "e.png").exists()
        assert edges[0] == pytest.approx(-180.0 - 2.8125)
        assert edges[-1] - edges[0] == pytest.approx(360.0)
        assert np.all(np.diff(edges) > 0)
        assert sorted(order.tolist()) == list(range(32))
        plt.close(figure)

    def test_token_edges_and_grid(self) -> None:
        r'''Token cells close at the poles; latitude varies fastest.'''
        lon = np.repeat(np.arange(32) * 11.25 + 2.8125, 16)
        lat = np.tile(np.linspace(-84.4, 84.4, 16), 32)

        lon_edges, lat_edges = plots.token_edges(lon, lat)

        assert lon_edges[0] == pytest.approx(-2.8125)
        assert lon_edges.size == 33
        assert lat_edges[[0, -1]].tolist() == [-90.0, 90.0]
        assert plots.token_grid(np.arange(512))[2, 3] == 35


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBlockingFeatureErrors:
    r'''Invalid inputs are refused.'''

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"min_active_hours": 5}, "min_active_hours"),
            ({"incomplete": "fill"}, "incomplete"),
            ({"min_active_tokens": 0}, "min_active_tokens"),
            ({"hours": (3,)}, "No snapshot"),
            ({"n_tokens": 0}, "n_tokens"),
        ],
    )
    def test_aggregate_daily_raises(self, kwargs: dict, match: str) -> None:
        r'''Settings and hours are checked.'''
        settings = {"n_tokens": 4, **kwargs}

        with pytest.raises(ValueError, match=match):
            analysis.aggregate_daily(
                _make_stamps(1), np.zeros((4, 1)), np.zeros((4, 1)),
                **settings,
            )

    def test_aggregate_daily_raises_on_shapes(self) -> None:
        r'''Counts, sums and times must align.'''
        with pytest.raises(ValueError, match="Shapes differ"):
            analysis.aggregate_daily(
                _make_stamps(1), np.zeros((4, 1)), np.zeros((3, 1)), 4,
            )

    def test_day_weights_raises(self) -> None:
        r'''Unknown adjustments and months without both groups fail.'''
        days = pd.to_datetime(["2020-01-01", "2020-02-01"])
        groups = np.array(["blocking", "non_blocking"])

        with pytest.raises(ValueError, match="season_adjust"):
            analysis.day_weights(groups, days, "year")
        with pytest.raises(ValueError, match="No month"):
            analysis.day_weights(groups, days, "month")

    def test_assign_clusters_raises(self) -> None:
        r'''Blocking days need events; blocks need a length.'''
        days = pd.date_range("2020-01-01", periods=2)
        groups = np.array(["blocking", "non_blocking"])

        with pytest.raises(ValueError, match="event id"):
            analysis.assign_clusters(days, groups, np.array([0, 0]))
        with pytest.raises(ValueError, match="block_days"):
            analysis.assign_clusters(days, groups, np.array([1, 0]), 0)

    def test_compare_features_raises(self) -> None:
        r'''Misaligned arrays, empty groups and bad levels fail.'''
        data = _make_groups()
        arguments = [data["daily"], data["groups"], data["weights"],
                     data["clusters"], data["events"]]

        with pytest.raises(ValueError, match="groups has shape"):
            analysis.compare_features(
                data["daily"], data["groups"][:3], *arguments[2:],
            )
        with pytest.raises(ValueError, match="ci_level"):
            analysis.compare_features(*arguments, ci_level=1.5)
        empty = np.where(data["groups"] == "blocking", "excluded",
                         data["groups"]).astype(object)
        with pytest.raises(ValueError, match="No blocking day"):
            analysis.compare_features(
                data["daily"], empty, data["weights"], data["clusters"],
                data["events"], n_bootstrap=0,
            )

    def test_token_day_intensity_raises_without_group(self) -> None:
        r'''Both groups need a day with a positive weight.'''
        daily = _make_daily(np.zeros((2, 1)))

        with pytest.raises(ValueError, match="No non_blocking day"):
            analysis.token_day_intensity(
                np.zeros((8, 2, 1)), _make_stamps(2), daily,
                np.array(["blocking", "excluded"], dtype=object),
                np.ones(2),
            )

    def test_select_candidates_raises(self) -> None:
        r'''top_n must be positive and the ranking known.'''
        with pytest.raises(ValueError, match="top_n"):
            analysis.select_candidates(_make_table(), 0)
        with pytest.raises(ValueError, match="rank_by"):
            analysis.select_candidates(_make_table(), rank_by="sum")

    def test_scatter_raises_on_unknown_quantity(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Only shares and intensities can be scattered.'''
        table = _make_table()

        with pytest.raises(ValueError, match="quantity"):
            plots.plot_proportion_scatter(
                table, table.iloc[:0], table.iloc[:0], "c",
                tmp_path / "s.png", quantity="area",
            )
        with pytest.raises(ValueError, match="quantity"):
            plots.plot_candidate_intensity(
                table.iloc[:0], table.iloc[:0], "c", tmp_path / "i.png",
                quantity="area",
            )

    def test_plots_raise_without_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Maps and series need at least one feature.'''
        with pytest.raises(ValueError, match="No feature"):
            plots.plot_token_frequency_maps(
                {}, [], "t", "c", np.zeros(512), np.zeros(512),
                tmp_path / "m.png",
            )
        with pytest.raises(ValueError, match="No feature"):
            plots.plot_event_timeseries(
                pd.date_range("2020-01-01", periods=2), np.zeros((2, 0)),
                [], pd.DataFrame(), "c", tmp_path / "s.png",
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestBlockingFeatureEdgeCases:
    r'''Empty candidate lists and single units.'''

    def test_empty_candidates_are_drawn(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Empty candidate lists still give figures.'''
        table = _make_table()
        empty = table.iloc[:0]

        figure = plots.plot_candidate_proportions(
            empty, empty, "caption", tmp_path / "e.png", dpi=30,
        )

        assert (tmp_path / "e.png").exists()
        plt.close(figure)

    def test_single_event_gives_degenerate_interval(self) -> None:
        r'''One blocking unit leaves the blocking share fixed.'''
        groups = np.array(["blocking", "non_blocking", "non_blocking"],
                          dtype=object)
        daily = _make_daily(np.array([[True], [False], [True]]))

        table = analysis.compare_features(
            daily, groups, np.ones(3), np.array([0, 1, 1]),
            np.array([1, 0, 0]), n_bootstrap=30,
        )

        assert table.loc[0, "p_blocking_lo"] == pytest.approx(1.0)
        assert table.loc[0, "p_blocking_hi"] == pytest.approx(1.0)
