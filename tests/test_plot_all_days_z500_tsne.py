# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_all_days_z500_tsne.py.

Covers the TM settings and flags of every day, the agreement of the
flags with the lifecycle dataset, the day table, the neighbours outside
a time window, the ROC AUC, the year shuffles of its null, the scores
of both label sets and an end-to-end run on synthetic files, with stubs
in place of openTSNE and of the TM detection.
'''

# System modules
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import plot_all_days_z500_tsne as alldays
from tests import test_plot_blocking_z500_tsne as base


SEED = base.SEED
REGION = (-30.0, 60.0, 30.0, 80.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_detector(calls: list) -> object:
    r'''TM stand-in: a day blocks where 55-85 N, 0-60 E is raised,
    recording the settings of every call.'''

    def _detect(daily: xr.DataArray, **settings: object) -> pd.DataFrame:
        calls.append(settings)
        rows = np.flatnonzero(daily["latitude"].values >= 55.0)
        columns = np.flatnonzero(daily["longitude"].values <= 60.0)
        box = daily.isel(latitude=rows, longitude=columns)
        raised = box.mean(dim=("latitude", "longitude")).values > 5550.0
        return pd.DataFrame({
            "time": daily["time"].values,
            "european_blocking_day": raised,
        })

    return _detect


def _make_climatology() -> xr.DataArray:
    r'''Constant 5500 gpm climatology on the test grid.'''
    return xr.DataArray(
        np.full((366, base.LATITUDE.size, base.LONGITUDE.size), 5500.0),
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367),
                "latitude": base.LATITUDE, "longitude": base.LONGITUDE},
    )


def _make_january() -> tuple[pd.DatetimeIndex, np.ndarray]:
    r'''Days of January 2000, TM blocking on the 1st to the 5th.'''
    days = pd.date_range("2000-01-01", "2000-01-31")
    return days, np.asarray(days.day <= 5)


def _make_samples() -> pd.DataFrame:
    r'''Two maintenance days and one matched day of January 2000.'''
    return pd.DataFrame({
        "date": pd.to_datetime(["2000-01-03", "2000-01-04", "2000-01-20"]),
        "sample_class": ["blocking", "blocking", "non_blocking"],
        "event_id": ["E20000101"] * 3,
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestAllDaysFunctional:
    r'''End-to-end run on synthetic lifecycle files.'''

    def test_main_writes_days_metrics_and_figure(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main embeds every day and scores the raised days apart.'''
        tsne_calls: list = []
        tm_calls: list = []
        monkeypatch.setattr(
            alldays.tsne, "_load_tsne",
            lambda: base._build_tsne_stub(tsne_calls),
        )
        monkeypatch.setattr(alldays.composites, "detect_blocking",
                            _build_detector(tm_calls))
        dataset_dir = base._create_dataset(
            tmp_path, base._create_z500(tmp_path, base._make_labels()),
        )
        climatology = base._create_climatology(tmp_path)

        run_dir = alldays.main([
            "--dataset-dir", str(dataset_dir),
            "--climatology-input", str(climatology),
            "--output-dir", str(tmp_path / "out"),
            "--n-pcs", "4", "--k-neighbours", "3",
            "--exclusion-days", "2", "--n-permutations", "20",
            "--dpi", "40",
        ])
        alldays.plt.close("all")

        names = {path.name for path in run_dir.iterdir()}
        assert {
            "days.csv", "metrics.csv", "embedding.npz",
            "run_parameters.json", "all_days_embedding.png",
        }.issubset(names)
        days = pd.read_csv(run_dir / "days.csv", keep_default_na=False)
        assert len(days) == 366
        assert int(days["tm_blocking"].sum()) == base.N_CASES
        classes = days["lifecycle_class"].value_counts().to_dict()
        assert classes["blocking"] == base.N_CASES
        assert classes["non_blocking"] == base.N_CASES
        metrics = pd.read_csv(run_dir / "metrics.csv")
        assert list(zip(metrics["label_set"], metrics["space"])) == [
            ("tm_all_days", "pca4"), ("lifecycle_days", "pca4"),
            ("tm_all_days", "tsne"), ("lifecycle_days", "tsne"),
        ]
        np.testing.assert_allclose(metrics["knn_balanced_accuracy"], 1.0)
        np.testing.assert_allclose(
            metrics.loc[metrics["label_set"] == "tm_all_days", "knn_auc"],
            1.0,
        )
        assert len(tsne_calls) == 1
        assert tsne_calls[0]["perplexity"] == pytest.approx(50.0)
        assert len(tm_calls) == 1
        assert tm_calls[0]["sector"] == (0.0, 60.0)
        parameters = json.loads(
            (run_dir / "run_parameters.json").read_text(),
        )
        assert parameters["counts"]["tm_blocking_days"] == base.N_CASES
        assert parameters["counts"]["recorded_tm_blocking_days"] is None
        assert parameters["grid"]["n_points"] == 50


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestAllDaysUnittest:
    r'''Isolated tests of the labels, neighbours and scores.'''

    def test_tm_settings_read_the_dataset_arguments(self) -> None:
        r'''Recorded TM settings win over the defaults.'''
        settings = alldays.tm_settings({"arguments": {
            "sector_lon_min": -10, "sector_lon_max": 50,
            "min_blocked_cells": 3,
        }})

        assert settings["sector"] == (-10.0, 50.0)
        assert settings["min_blocked_cells"] == 3
        assert settings["ghgn_threshold"] == pytest.approx(-10.0)
        assert settings["zonal_width"] == "cells"

    def test_training_days_include_both_ends(self) -> None:
        r'''The period runs from its first to its last day.'''
        days = alldays.training_days(
            {"training_period": ["2000-12-30", "2001-01-02"]},
        )

        assert days.size == 4
        assert days[-1] == pd.Timestamp("2001-01-02")

    def test_tm_daily_flags_follow_the_days_of_the_field(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Flags are matched to the field by day, not by order.'''

        def _reversed(daily: xr.DataArray, **settings: object) -> object:
            return pd.DataFrame({
                "time": daily["time"].values[::-1],
                "european_blocking_day": [True, False, False],
            })

        monkeypatch.setattr(alldays.composites, "detect_blocking",
                            _reversed)

        flags = alldays.tm_daily_flags(
            base._make_field(3), alldays.tm_settings({}),
        )

        assert flags.tolist() == [False, False, True]

    def test_check_tm_labels_returns_the_recorded_count(self) -> None:
        r'''Agreeing flags pass and the summary count comes back.'''
        days, flags = _make_january()
        summary = {"control_pool": {"exclusion_reasons": {
            "blocking_day": 5,
        }}}

        recorded = alldays.check_tm_labels(days, flags, _make_samples(),
                                           summary)

        assert recorded == 5

    def test_build_day_table_marks_lifecycle_days(self) -> None:
        r'''Lifecycle days carry their class and event, others none.'''
        days, flags = _make_january()

        table = alldays.build_day_table(days, flags, _make_samples())

        assert len(table) == 31
        assert table["lifecycle_class"].value_counts().to_dict() == {
            "": 28, "blocking": 2, "non_blocking": 1,
        }
        assert table.loc[2, "event_id"] == "E20000101"
        assert table.loc[0, "event_id"] == ""
        assert int(table["tm_blocking"].sum()) == 5

    def test_window_neighbours_skip_days_within_the_window(self) -> None:
        r'''The nearest day farther than the window is the neighbour.'''
        points = np.array([[0.0], [0.1], [0.2], [5.0], [5.1]])

        neighbours = alldays.window_neighbours(points, np.arange(5), 1, 1)

        np.testing.assert_array_equal(neighbours.ravel(), [2, 3, 0, 1, 2])

    def test_roc_auc_counts_ties_half(self) -> None:
        r'''A tie between the classes counts one half.'''
        assert alldays.roc_auc([True, False], [0.5, 0.5]) == 0.5
        assert alldays.roc_auc([True, False], [0.0, 1.0]) == 0.0
        assert alldays.roc_auc(
            [True, True, False, False], [0.9, 0.4, 0.1, 0.4],
        ) == pytest.approx(0.875)

    def test_calendar_table_fills_29_february_of_common_years(
            self,
    ) -> None:
        r'''A common year lends 28 February to the leap day.'''
        days = pd.date_range("2003-01-01", "2004-12-31")

        years, doys, table = alldays.calendar_table(days)

        assert table.shape == (2, 366)
        assert table[0, 59] == table[0, 58] == 58
        assert table[1, 59] == 365 + 59
        assert doys[59] == 60
        assert years[365] == 1

    def test_shuffle_years_moves_labels_between_years(self) -> None:
        r'''Exchanged years swap the labels of the same calendar days.'''
        days = pd.date_range("2003-01-01", "2004-12-31")
        years, doys, table = alldays.calendar_table(days)
        labels = np.asarray((days.year == 2003) & (days.month == 2))

        moved = alldays.shuffle_years(labels, years, doys, table,
                                      np.array([1, 0]))

        assert not moved[:365].any()
        february = np.asarray((days.year == 2004) & (days.month == 2))
        assert moved[february].all()
        assert int(moved.sum()) == 29

    def test_evaluate_all_days_scores_separated_days(self) -> None:
        r'''Shifted blocking days score 1 above a year-shuffle null.'''
        days = pd.date_range("2003-01-01", "2004-12-31")
        labels = np.asarray(
            (days.year == 2003) & (days.day >= 10) & (days.day <= 14),
        )
        rng = np.random.default_rng(seed=SEED)
        points = rng.normal(size=(days.size, 2)) + 20.0 * labels[:, None]

        scores, share = alldays.evaluate_all_days(
            points, labels, days, 3, 2, 50, SEED,
        )

        assert scores["n_blocking"] == 60
        assert scores["knn_auc"] == pytest.approx(1.0)
        assert scores["knn_balanced_accuracy"] == pytest.approx(1.0)
        assert scores["knn_auc_null_mean"] < 1.0
        assert scores["neighbour_exclusion"] == "within 2 days"
        np.testing.assert_allclose(share[labels], 1.0)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestAllDaysErrors:
    r'''Disagreeing labels, missing days and invalid settings.'''

    def test_check_tm_labels_rejects_disagreeing_day(self) -> None:
        r'''A maintenance day without TM blocking is rejected.'''
        days, flags = _make_january()
        flags[3] = False

        with pytest.raises(ValueError, match="disagree"):
            alldays.check_tm_labels(days, flags, _make_samples(), {})

    def test_check_tm_labels_rejects_other_blocking_count(self) -> None:
        r'''A count unlike the summary's is rejected.'''
        days, flags = _make_january()
        summary = {"control_pool": {"exclusion_reasons": {
            "blocking_day": 6,
        }}}

        with pytest.raises(ValueError, match="TM blocking days"):
            alldays.check_tm_labels(days, flags, _make_samples(), summary)

    def test_check_tm_labels_rejects_day_outside_period(self) -> None:
        r'''A lifecycle day outside the period is rejected.'''
        days, flags = _make_january()
        samples = _make_samples()
        samples.loc[2, "date"] = pd.Timestamp("2000-02-15")

        with pytest.raises(ValueError, match="outside"):
            alldays.check_tm_labels(days, flags, samples, {})

    def test_load_all_days_rejects_missing_day(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A day absent from the store is rejected.'''
        path = base._create_z500(tmp_path, drop=pd.Timestamp("2000-06-01"))

        with pytest.raises(ValueError, match="missing from"):
            alldays.load_all_days(
                pd.date_range("2000-01-01", "2000-12-31"),
                base._make_settings(path), alldays.tm_settings({}),
                _make_climatology(), REGION,
            )

    def test_tm_daily_flags_rejects_day_without_flag(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A day the detection skipped is rejected.'''

        def _short(daily: xr.DataArray, **settings: object) -> object:
            return pd.DataFrame({
                "time": daily["time"].values[:2],
                "european_blocking_day": [True, False],
            })

        monkeypatch.setattr(alldays.composites, "detect_blocking", _short)

        with pytest.raises(ValueError, match="no flag"):
            alldays.tm_daily_flags(base._make_field(3),
                                   alldays.tm_settings({}))

    def test_window_neighbours_rejects_too_many_neighbours(self) -> None:
        r'''A window leaving fewer than k days is rejected.'''
        with pytest.raises(ValueError, match="neighbours"):
            alldays.window_neighbours(np.zeros((3, 1)), np.arange(3), 2, 1)

    def test_calendar_table_rejects_partial_year(self) -> None:
        r'''The year shuffle needs whole calendar years.'''
        with pytest.raises(ValueError, match="whole calendar years"):
            alldays.calendar_table(pd.date_range("2003-01-01",
                                                 "2003-06-30"))

    def test_training_days_rejects_missing_period(self) -> None:
        r'''A summary without a period is rejected.'''
        with pytest.raises(ValueError, match="training_period"):
            alldays.training_days({})

    def test_roc_auc_rejects_one_class(self) -> None:
        r'''One class has no ROC curve.'''
        with pytest.raises(ValueError, match="Both classes"):
            alldays.roc_auc([True, True], [0.1, 0.2])

    def test_main_rejects_invalid_settings(self) -> None:
        r'''Every invalid setting is named before any reading.'''
        with pytest.raises(ValueError,
                           match="no extent.*perplexity.*odd.*n-pcs"):
            alldays.main([
                "--region", "10", "0", "30", "80", "--perplexity", "0",
                "--k-neighbours", "2", "--n-pcs", "1",
            ])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestAllDaysEdgeCases:
    r'''Identity shuffles, constant scores and no time window.'''

    def test_shuffle_years_identity_keeps_labels(self) -> None:
        r'''The identity order leaves every label in place.'''
        days = pd.date_range("2003-01-01", "2004-12-31")
        years, doys, table = alldays.calendar_table(days)
        labels = np.asarray(days.day == 1)

        moved = alldays.shuffle_years(labels, years, doys, table,
                                      np.array([0, 1]))

        np.testing.assert_array_equal(moved, labels)

    def test_roc_auc_of_constant_score_is_half(self) -> None:
        r'''A score that ranks nothing gives 0.5.'''
        assert alldays.roc_auc([True, False, False], [1.0] * 3) == 0.5

    def test_window_neighbours_without_window_skip_only_self(self) -> None:
        r'''An exclusion of 0 days leaves out the day itself only.'''
        neighbours = alldays.window_neighbours(
            np.array([[0.0], [1.0], [3.0]]), np.arange(3), 1, 0,
        )

        np.testing.assert_array_equal(neighbours.ravel(), [1, 0, 1])
