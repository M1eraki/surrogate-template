# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/heatwave_feature_screening.py.

Covers the European box weights, the heatwave and control masks, the
standardised differences, the consistency ranking, the candidate
choice, the daily windows and the three figures.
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
from evaluation.sae import heatwave_feature_screening as screen
from MyModel.interpret import token_coordinates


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

def _make_events() -> pd.DataFrame:
    r'''Two short events ten days apart.'''
    return pd.DataFrame({
        "event_id": [1, 2],
        "start_date": pd.to_datetime(["2020-07-10", "2020-07-20"]),
        "end_date": pd.to_datetime(["2020-07-11", "2020-07-21"]),
    })


def _make_stamps() -> np.ndarray:
    r'''6-hourly times from 2020-06-20 to 2020-08-10.'''
    return np.arange(
        "2020-06-20T00", "2020-08-10T00", 6, dtype="datetime64[h]",
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestScreeningUnittest:
    r'''Isolated tests for weights, masks, D and the ranking.'''

    def test_box_weights_cover_europe_on_the_token_grid(self) -> None:
        r'''Only tokens in the box weigh, by cos(latitude), summing to 1.'''
        lon, lat = token_coordinates(degrees=True)

        weights = screen.box_weights(lon, lat, screen.DEFAULT_BOX)

        inside = weights > 0
        signed = screen.signed_longitude(lon[inside])
        assert weights.sum() == pytest.approx(1.0)
        assert signed.min() >= -10.0 and signed.max() <= 60.0
        assert lat[inside].min() >= 30.0 and lat[inside].max() <= 70.0
        assert inside.sum() > 10

    def test_event_masks_exclude_every_heatwave_from_controls(
            self,
    ) -> None:
        r'''Controls lie near their event but away from all events.'''
        stamps = _make_stamps()
        days = pd.DatetimeIndex(stamps).normalize()

        masks = screen.event_masks(stamps, _make_events(), 15, 2)

        heat, control = masks[0]
        assert heat.sum() == 2 * 4
        assert not (heat & control).any()
        excluded = (
            (days >= "2020-07-18") & (days <= "2020-07-23")
        )
        assert not (control & np.asarray(excluded)).any()
        assert days[control].min() >= pd.Timestamp("2020-06-25")
        assert days[control].max() <= pd.Timestamp("2020-07-26")

    def test_control_year_exclusions_pad_events_and_hot_days(self) -> None:
        r'''Events and hot days are excluded, widened by the padding.'''
        events = pd.DataFrame({
            "start_date": pd.to_datetime(["2021-07-10"]),
            "end_date": pd.to_datetime(["2021-07-11"]),
        })
        daily = pd.DataFrame({
            "date": pd.to_datetime(["2021-08-01", "2021-08-02"]),
            "gap_filled_hot_day": [True, False],
        })

        excluded = screen.control_year_exclusions(events, daily, 1)

        assert [str(day.date()) for day in excluded] == [
            "2021-07-09", "2021-07-10", "2021-07-11", "2021-07-12",
            "2021-07-31", "2021-08-01", "2021-08-02",
        ]

    def test_other_year_masks_use_same_months_and_drop_empty(
            self,
    ) -> None:
        r'''Controls lie in the event months of the other year only.'''
        stamps = np.concatenate([
            np.arange("2020-07-01T00", "2020-09-01T00", 6,
                      dtype="datetime64[h]"),
            np.arange("2021-07-01T00", "2021-09-01T00", 6,
                      dtype="datetime64[h]"),
        ])
        events = pd.DataFrame({
            "event_id": [1, 3],
            "start_date": pd.to_datetime(["2020-07-05", "2020-08-06"]),
            "end_date": pd.to_datetime(["2020-07-21", "2020-08-11"]),
        })
        july = pd.date_range("2021-07-01", "2021-07-31", freq="D")
        excluded = july.append(pd.DatetimeIndex(["2021-08-10"]))

        kept, masks = screen.other_year_masks(stamps, events, 2021,
                                              excluded)

        assert kept["event_id"].tolist() == [3]
        heat, control = masks[0]
        days = pd.DatetimeIndex(stamps[control]).normalize()
        assert heat.sum() == 6 * 4
        assert set(days.month) == {8} and set(days.year) == {2021}
        assert control.sum() == 30 * 4
        assert pd.Timestamp("2021-08-10") not in days

    def test_standardised_differences_follow_the_definition(self) -> None:
        r'''D = (mean_hw - mean_ctl) / (std_ctl + eps), per event.'''
        rng = np.random.default_rng(seed=19921225)
        series = rng.normal(size=(40, 3))
        heat = np.zeros(40, dtype=bool)
        heat[:5] = True
        masks = [(heat, ~heat)]

        stats = screen.standardised_differences(series, masks, 0.1)

        expected = (
            (series[heat].mean(0) - series[~heat].mean(0))
            / (series[~heat].std(0, ddof=1) + 0.1)
        )
        np.testing.assert_allclose(stats["D"][:, 0], expected)

    def test_rank_features_needs_consistency_and_activity(self) -> None:
        r'''Mixed signs or no activity give a zero score.'''
        stats = {
            "D": np.array([[2.0, 3.0], [-2.0, 3.0], [-1.0, -2.0],
                           [5.0, 5.0]]),
            "mean_hw": np.array([[1.0, 1.0]] * 3 + [[0.0, 0.0]]),
            "mean_ctl": np.zeros((4, 2)),
            "std_ctl": np.ones((4, 2)),
        }

        table = screen.rank_features(stats, [1, 2], 0.5)

        scores = table.set_index("feature")["score"].sort_index()
        assert scores.tolist() == [2.0, 0.0, -1.0, 0.0]
        assert table["feature"].tolist()[:2] == [0, 2]
        assert table["consistent"].tolist()[:2] == [True, True]

    def test_select_candidates_takes_both_directions(self) -> None:
        r'''Increases first (largest), then decreases (most negative).'''
        table = pd.DataFrame({"feature": [1, 2, 3, 4, 5],
                              "score": [3.0, 0.4, -2.0, 1.0, -0.6]})

        chosen = screen.select_candidates(table, 5, 5, 0.5)

        assert chosen["feature"].tolist() == [1, 4, 3, 5]
        assert chosen["direction"].tolist() == [
            "increase", "increase", "decrease", "decrease",
        ]

    def test_regional_series_weights_tokens(self) -> None:
        r'''Box means are the weighted sum over tokens per feature.'''
        cache = np.random.default_rng(seed=19921225).random(
            (5, 4, 3),
        ).astype(np.float32)
        weights = np.array([0.5, 0.5, 0.0, 0.0])

        series = screen.regional_series(
            _IdentitySAEStub(), cache, "cpu", 2, weights,
        )

        np.testing.assert_allclose(
            series, cache[:, :2].mean(axis=1), rtol=1e-6,
        )

    def test_daily_window_spans_before_and_after(self) -> None:
        r'''Days -7 ... end + 5 relative to the start, daily means.'''
        stamps = _make_stamps()
        values = np.arange(len(stamps), dtype=float)

        days, means = screen.daily_window(
            values, stamps, pd.Timestamp("2020-07-10"),
            pd.Timestamp("2020-07-11"),
        )

        assert days[0] == -7 and days[-1] == 1 + 5
        first = np.flatnonzero(
            pd.DatetimeIndex(stamps).normalize() == "2020-07-03",
        )
        assert means[0] == pytest.approx(values[first].mean())


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestScreeningFunctional:
    r'''Figure-level tests.'''

    @staticmethod
    def _candidates() -> pd.DataFrame:
        r'''Two increases and one decrease over two events.'''
        return pd.DataFrame({
            "feature": [7, 9, 3], "score": [2.0, 1.0, -1.5],
            "D_e1": [2.5, 1.2, -1.5], "D_e2": [2.0, 1.0, -2.0],
        })

    def test_heatmap_annotates_every_cell(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Rows are candidates with their sign, columns events.'''
        figure = screen.plot_d_heatmap(
            self._candidates(), [1, 2], "test", tmp_path / "d.png", dpi=40,
        )

        axis = figure.axes[0]
        assert len(axis.texts) == 3 * 2
        assert [label.get_text() for label in axis.get_yticklabels()] == [
            "#7 (+)", "#9 (+)", "#3 (−)",
        ]
        plt.close(figure)

    def test_event_maps_draw_state_and_token_grids(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A model-grid and a token-grid panel, each with its bar.'''
        rng = np.random.default_rng(seed=19921225)
        panels = [
            ("T2m", 5.625 * np.arange(64), np.linspace(-87.2, 87.2, 32),
             rng.normal(size=(64, 32))),
            ("#7", 11.25 * np.arange(32) + 2.8, np.linspace(-84, 84, 16),
             rng.normal(size=(32, 16))),
        ]

        figure = screen.plot_event_maps(
            panels, screen.DEFAULT_MAP_EXTENT, screen.DEFAULT_BOX, "test",
            tmp_path / "maps.png", dpi=40,
        )

        maps = [axis for axis in figure.axes if axis.get_title()]
        assert [axis.get_title() for axis in maps] == ["T2m", "#7"]
        assert len(figure.axes) == 2 + 2
        assert (tmp_path / "maps.png").exists()
        plt.close(figure)

    def test_timeseries_have_three_rows_per_event(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''SAE, T2m and Z500 rows; one line per candidate.'''
        events = _make_events()
        days = np.arange(-7, 7)
        window = {"days": days, "sae": np.zeros((14, 3)),
                  "t2m": np.zeros(14), "z500": np.zeros(14)}

        figure = screen.plot_timeseries(
            events, [window, window], self._candidates(), "test",
            tmp_path / "ts.png", dpi=40,
        )

        assert len(figure.axes) == 3 * 2
        assert len(figure.axes[0].get_lines()) == 3 + 1
        assert len(figure.legends[0].get_texts()) == 3
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestScreeningErrors:
    r'''Error condition tests.'''

    def test_box_weights_reject_empty_box(self) -> None:
        r'''A box without grid points raises ValueError.'''
        with pytest.raises(ValueError, match="No grid point"):
            screen.box_weights(np.zeros(3), np.zeros(3),
                               (10.0, 20.0, 10.0, 20.0))

    def test_other_year_masks_reject_when_no_event_keeps_controls(
            self,
    ) -> None:
        r'''Every control day excluded raises ValueError.'''
        stamps = np.arange("2021-07-01T00", "2021-07-03T00", 6,
                           dtype="datetime64[h]")
        events = pd.DataFrame({
            "event_id": [1], "start_date": pd.to_datetime(["2020-07-05"]),
            "end_date": pd.to_datetime(["2020-07-06"]),
        })
        stamps = np.concatenate([
            np.arange("2020-07-05T00", "2020-07-07T00", 6,
                      dtype="datetime64[h]"), stamps,
        ])

        with pytest.raises(ValueError, match="No event"):
            screen.other_year_masks(
                stamps, events, 2021,
                pd.date_range("2021-07-01", "2021-07-31", freq="D"),
            )

    def test_event_masks_reject_events_without_controls(self) -> None:
        r'''An event whose window is all excluded raises ValueError.'''
        with pytest.raises(ValueError, match="control times"):
            screen.event_masks(_make_stamps(), _make_events(), 1, 3)
