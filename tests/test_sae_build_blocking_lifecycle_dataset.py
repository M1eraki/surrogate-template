# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/build_blocking_lifecycle_dataset.py.

Covers the lifecycle phases and their availability, events crossing
the training-period and record boundaries, the clean control pool,
the matched control draws without reuse, the summary and the written
outputs of an end-to-end run on synthetic Z500.
'''

# System modules
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import build_blocking_lifecycle_dataset as life
from evaluation.sae import plot_european_blocking_z500_composites as comp


# Record of 120 days from 2000-01-01; the period is days 30-89.
START = "2000-01-01"
PERIOD = ("2000-01-31", "2000-03-30")
# Event E1 (8 days), a 2-day short run and event E2 (5 days).
SPANS = ((40, 48), (60, 62), (70, 75))


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _day(index: int) -> pd.Timestamp:
    r'''Date of day ``index`` of the synthetic record.'''
    return pd.Timestamp(START) + pd.Timedelta(days=index)


def _make_days(
        spans: tuple = SPANS,
        n_days: int = 120,
        missing: tuple = (),
        min_event_days: int = 5,
) -> pd.DataFrame:
    r'''Labelled record blocked on ``[first, stop)`` of every span.'''
    flags = np.zeros(n_days, dtype=bool)
    for first, stop in spans:
        flags[first:stop] = True
    keep = np.setdiff1d(np.arange(n_days), np.asarray(missing, dtype=int))
    diagnostics = xr.Dataset(
        {
            "european_blocking_day": ("time", flags[keep]),
            "max_contiguous_blocked_cells": (
                "time", 2 * flags[keep].astype(np.int64),
            ),
        },
        coords={"time": pd.date_range(START, periods=n_days)[keep]},
    )
    return comp.classify_days(diagnostics, min_event_days)


def _make_labels(
        spans: tuple = SPANS,
        period: tuple = PERIOD,
        **kwargs: object,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r'''Catalog with phase status and labels of a synthetic record.'''
    days = _make_days(spans, **kwargs)
    catalog = life.build_event_catalog(days, *period)
    return life.build_lifecycle_labels(days, catalog, *period)


def _phase_reasons(labels: pd.DataFrame, event_id: str) -> dict:
    r'''Unavailable reason of each phase of one event.'''
    rows = labels[labels["event_id"] == event_id]
    return rows.groupby("phase")["unavailable_reason"].first().to_dict()


def _create_z500_file(
        path: pathlib.Path,
        blocked_days: range,
        n_days: int = 100,
) -> pathlib.Path:
    r'''Daily Z500 on the 64 x 32 grid, blocked at 10-35 E on some days.

    Z500 falls 12 gpm per degree poleward; a 600 gpm high centred at
    60 N reverses the southern gradient on the blocked days.
    '''
    latitude = np.linspace(-87.1875, 87.1875, 32)
    longitude = np.arange(64) * 5.625
    base = 5900.0 - 12.0 * latitude[:, None] + 0.0 * longitude[None, :]
    high = 600.0 * np.exp(-((latitude[:, None] - 60.0) / 10.0) ** 2)
    sector = (longitude >= 10.0) & (longitude <= 35.0)
    values = np.repeat(base[None], n_days, axis=0)
    values[list(blocked_days)] += high * sector[None, :]
    xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range(START, periods=n_days),
            "latitude": latitude,
            "longitude": longitude,
        },
        name="z500",
    ).to_netcdf(path)
    return path


def _parse(*extra: str) -> object:
    r'''Parsed command line with the required arguments.'''
    return life.build_parser().parse_args([
        "--input", "z500.zarr", "--start-date", "2000-01-01",
        "--end-date", "2000-12-31", *extra,
    ])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestLifecycleDatasetFunctional:
    r'''End-to-end runs on synthetic records.'''

    def test_main_writes_dataset_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''main labels Z500 and writes the four tables and summary.'''
        path = _create_z500_file(tmp_path / "z500.nc", range(40, 48))

        run_dir = life.main([
            "--input", str(path), "--variable", "z500",
            "--z500-units", "gpm", "--start-date", "2000-01-31",
            "--end-date", "2000-03-10", "--output-dir", str(tmp_path),
        ])

        assert run_dir.name == "train_20000131_20000310_event5d"
        catalog = pd.read_csv(run_dir / "event_catalog.csv")
        assert catalog["event_id"].tolist() == ["E20000210"]
        assert catalog["duration_days"].tolist() == [8]
        onset = pd.read_csv(run_dir / "onset_matched_controls.csv")
        assert sorted(onset["lead_days"]) == [1, 3, 5]
        maintenance = pd.read_csv(
            run_dir / "maintenance_matched_controls.csv",
        )
        assert len(maintenance) == 4
        assert maintenance["control_id"].is_unique
        labels = pd.read_csv(run_dir / "lifecycle_labels.csv")
        assert len(labels) == 13
        summary = json.loads(
            (run_dir / "dataset_summary.json").read_text(),
        )
        assert summary["events"]["n_events"] == 1
        assert summary["training_period"] == ["2000-01-31", "2000-03-10"]

    def test_controls_are_clean_and_never_reused(self) -> None:
        r'''Controls are clean period days, unique per set, no overlap.'''
        days = _make_days()

        dataset = life.build_lifecycle_dataset(
            days, *PERIOD, match_window_days=60,
        )

        pool = dataset["pool"]
        clean = set(pool.loc[pool["clean"], "time"])
        lifecycle = set(dataset["labels"]["date"])
        onset = dataset["onset_controls"]
        assert len(onset) == 6
        for lead, group in onset.groupby("lead_days"):
            starts = np.sort(
                (group["control_date"] - pd.Timestamp(START)).dt.days,
            )
            assert np.all(np.diff(starts) > lead)
            assert set(group["control_date"]) <= clean
        maintenance = dataset["maintenance_controls"]
        assert len(maintenance) == 4
        assert maintenance["control_date"].is_unique
        assert set(maintenance["control_date"]) <= clean
        controls = set(onset["control_date"]) | set(
            maintenance["control_date"],
        )
        assert not controls & lifecycle


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestLifecycleDatasetUnittest:
    r'''Isolated tests of the phases, pool and matching.'''

    def test_phase_names_split_event_days(self) -> None:
        r'''An 8-day event has 5 pre-onset, 2 onset, 4 maintenance days.'''
        names = life._phase_names(np.arange(-5, 8), 8)

        assert names.tolist() == (
            ["pre_onset"] * 5 + ["onset"] * 2 + ["maintenance"] * 4
            + ["decay"] * 2
        )

    def test_labels_mark_complete_event_available(self) -> None:
        r'''Every phase of an isolated 8-day event is available.'''
        catalog, labels = _make_labels()

        rows = labels[labels["event_id"] == "E20000210"]
        assert rows["phase_available"].all()
        assert rows["relative_day"].tolist() == list(range(-5, 8))
        cases = rows.loc[rows["case_id"] != "", "case_id"].tolist()
        assert cases == [
            "E20000210_lead5", "E20000210_lead3", "E20000210_lead1",
            "E20000210_day2", "E20000210_day3", "E20000210_day4",
            "E20000210_day5",
        ]
        event = catalog.set_index("event_id").loc["E20000210"]
        assert event["n_maintenance_days"] == 4

    def test_labels_mark_short_event_maintenance_unavailable(self) -> None:
        r'''A 5-day event keeps its maintenance day but marks it unusable.'''
        catalog, labels = _make_labels()

        reasons = _phase_reasons(labels, "E20000311")
        assert reasons == {
            "pre_onset": "", "onset": "",
            "maintenance": "event_shorter_than_7d", "decay": "",
        }
        event = catalog.set_index("event_id").loc["E20000311"]
        assert not event["maintenance_available"]
        assert event["n_maintenance_days"] == 0

    def test_labels_reject_blocking_before_onset(self) -> None:
        r'''A blocking day in Day -5 to -1 voids the pre-onset phase.'''
        _, labels = _make_labels(((37, 38), (40, 48)))

        reasons = _phase_reasons(labels, "E20000210")
        assert reasons["pre_onset"] == "blocking_before_onset"
        assert reasons["onset"] == ""
        pre = labels[labels["phase"] == "pre_onset"]
        assert (pre["case_id"] == "").all()

    def test_control_pool_excludes_buffer_and_lifecycle(self) -> None:
        r'''Clean days lie 7 days from blocking and outside lifecycles.'''
        pool = life.build_control_pool(_make_days(), *PERIOD, 7)

        clean = pool.loc[pool["clean"], "time"].tolist()
        assert clean == [_day(day) for day in [30, 31, 32, *range(82, 90)]]
        reason = pool.set_index("time")["exclusion_reason"]
        assert reason[_day(37)] == "lifecycle_day"
        assert reason[_day(60)] == "blocking_day"
        assert reason[_day(56)] == "near_blocking"
        assert reason[_day(95)] == "outside_period"

    def test_onset_eligible_requires_blocking_free_horizon(self) -> None:
        r'''An onset control has no blocking day within its lead.'''
        pool = life.build_control_pool(_make_days(), *PERIOD, 0)

        lead1 = life._onset_eligible(pool, 1)
        lead3 = life._onset_eligible(pool, 3)

        assert pool["clean"].iloc[59]
        assert not lead1[59]
        assert lead1[58]
        assert not lead3[58]

    def test_match_controls_never_overlaps_windows(self) -> None:
        r'''Control windows of one set are disjoint across cases.'''
        cases = pd.DataFrame({
            "case_id": ["a", "b", "c"],
            "case_date": pd.to_datetime(["2000-01-20"] * 3),
        })
        calendar = pd.date_range(START, periods=40)

        pairs = life.match_controls(
            cases, calendar, np.ones(40, dtype=bool), span_days=3,
            window_days=30, per_case=2,
        )

        assert len(pairs) == 6
        starts = np.sort(calendar.get_indexer(pairs["control_date"]))
        assert np.all(np.diff(starts) >= 4)
        assert pairs.groupby("case_id").size().tolist() == [2, 2, 2]

    @pytest.mark.parametrize(
        "rule, window, expected",
        [("month", 15, 29), ("calendar", 3, 7)],
    )
    def test_match_controls_follow_rule(
            self,
            rule: str,
            window: int,
            expected: int,
    ) -> None:
        r'''Controls share the month or lie within the day window.'''
        cases = pd.DataFrame({
            "case_id": ["a"], "case_date": [pd.Timestamp("2000-02-15")],
        })
        calendar = pd.date_range(START, "2000-03-31")

        pairs = life.match_controls(
            cases, calendar, np.ones(calendar.size, dtype=bool),
            rule=rule, window_days=window, per_case=40,
        )

        assert len(pairs) == expected
        if rule == "month":
            assert (pairs["control_date"].dt.month == 2).all()
        else:
            assert pairs["calendar_distance_days"].max() <= window

    def test_match_controls_reproducible_with_seed(self) -> None:
        r'''The same generator seed draws the same controls.'''
        cases = pd.DataFrame({
            "case_id": ["a", "b"],
            "case_date": pd.to_datetime(["2000-01-10", "2000-01-12"]),
        })
        calendar = pd.date_range(START, periods=30)
        eligible = np.ones(30, dtype=bool)

        first, second = (
            life.match_controls(cases, calendar, eligible,
                                rng=np.random.default_rng(3))
            for _ in range(2)
        )

        pd.testing.assert_frame_equal(first, second)

    def test_calendar_distance_wraps_year_end(self) -> None:
        r'''31 December and 1 January are one day apart.'''
        days = life._day_of_year(pd.to_datetime(["2000-12-31"]))

        distance = life._calendar_distance(days, 1)

        assert distance.tolist() == [1]

    def test_labels_list_matched_control_ids(self) -> None:
        r'''Case rows list their controls, other rows stay empty.'''
        dataset = life.build_lifecycle_dataset(
            _make_days(), *PERIOD, match_window_days=60,
        )

        labels = dataset["labels"].set_index("case_id")
        onset = dataset["onset_controls"].set_index("case_id")
        case = "E20000210_lead1"
        assert labels.loc[case, "matched_control_ids"] == (
            onset.loc[case, "control_id"]
        )
        assert (labels.loc[""]["matched_control_ids"] == "").all()

    def test_validate_args_accepts_defaults(self) -> None:
        r'''The defaults read the training store and pass the checks.'''
        args = life.build_parser().parse_args([
            "--start-date", "2000-01-01", "--end-date", "2000-12-31",
        ])

        life._validate_args(args)

        assert args.input == life.TRAIN_PATH
        assert args.input.name == "wb2_train_same_arch_64_32.zarr"
        assert args.min_event_days == 5
        assert args.ghgn_threshold == -10.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestLifecycleDatasetErrors:
    r'''Invalid settings and inputs.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--min-event-days", "3"], "min-event-days"),
            (["--onset-leads", "6"], "onset-leads"),
            (["--onset-leads", "1", "1"], "repeat"),
            (["--controls-per-case", "0"], "controls-per-case"),
            (["--match-window-days", "-1"], "match-window-days"),
            (["--buffer-days", "-1"], "buffer-days"),
            (["--event-padding-days", "-1"], "event-padding-days"),
            (["--seed", "-1"], "seed"),
            (["--min-blocked-cells", "0"], "min-blocked-cells"),
            (["--sector-lon-min", "70"], "sector-lon-min"),
            (["--start-date", "2001-01-01"], "after end"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid lifecycle and control settings raise ValueError.'''
        with pytest.raises(ValueError, match=match):
            life._validate_args(_parse(*extra))

    def test_labels_reject_events_shorter_than_onset_and_decay(
            self,
    ) -> None:
        r'''Events too short for disjoint onset and decay raise.'''
        days = _make_days(((40, 42),), min_event_days=1)
        catalog = life.build_event_catalog(days, *PERIOD)

        with pytest.raises(ValueError, match="at least 4 days"):
            life.build_lifecycle_labels(days, catalog, *PERIOD)

    def test_dataset_rejects_period_outside_record(self) -> None:
        r'''A period without a record day raises ValueError.'''
        with pytest.raises(ValueError, match="No Z500 day"):
            life.build_lifecycle_dataset(
                _make_days(), "2001-01-01", "2001-02-01",
            )

    def test_match_controls_rejects_unknown_rule(self) -> None:
        r'''An unknown matching rule raises ValueError.'''
        cases = pd.DataFrame({"case_id": [], "case_date": []})

        with pytest.raises(ValueError, match="rule"):
            life.match_controls(
                cases, pd.date_range(START, periods=3),
                np.ones(3, dtype=bool), rule="season",
            )

    def test_match_controls_rejects_misfit_mask(self) -> None:
        r'''An eligibility mask of another length raises ValueError.'''
        cases = pd.DataFrame({"case_id": [], "case_date": []})

        with pytest.raises(ValueError, match="one flag"):
            life.match_controls(
                cases, pd.date_range(START, periods=3),
                np.ones(2, dtype=bool),
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestLifecycleDatasetEdgeCases:
    r'''Events at the period and record boundaries, scarce controls.'''

    def test_event_crossing_period_keeps_full_length(self) -> None:
        r'''Crossing events keep their length; outer phases are unusable.'''
        catalog, labels = _make_labels(((25, 35), (85, 95)))

        table = catalog.set_index("event_id")
        assert table["duration_days"].tolist() == [10, 10]
        assert table["crosses_period_start"].tolist() == [True, False]
        assert table["crosses_period_end"].tolist() == [False, True]
        assert _phase_reasons(labels, "E20000126") == {
            "pre_onset": "outside_period", "onset": "outside_period",
            "maintenance": "outside_period", "decay": "",
        }
        assert _phase_reasons(labels, "E20000326") == {
            "pre_onset": "", "onset": "",
            "maintenance": "outside_period", "decay": "outside_period",
        }

    def test_event_after_period_is_dropped_but_blocks_controls(
            self,
    ) -> None:
        r'''An event outside the period still voids nearby controls.'''
        days = _make_days(((92, 100),))

        catalog = life.build_event_catalog(days, *PERIOD)
        pool = life.build_control_pool(days, *PERIOD).set_index("time")

        assert catalog.empty
        assert pool.loc[_day(88), "exclusion_reason"] == "lifecycle_day"
        assert pool.loc[_day(86), "exclusion_reason"] == "near_blocking"

    def test_event_at_record_start_has_unobserved_onset(self) -> None:
        r'''An event cut by the record start keeps only its decay.'''
        catalog, labels = _make_labels(
            ((0, 6),), period=(START, PERIOD[1]),
        )

        assert not catalog["onset_observed"].iloc[0]
        assert _phase_reasons(labels, "E20000101") == {
            "pre_onset": "onset_unobserved", "onset": "onset_unobserved",
            "maintenance": "onset_unobserved", "decay": "",
        }

    def test_missing_day_before_event_hides_onset(self) -> None:
        r'''A missing day before Day 0 leaves the onset unobserved.'''
        catalog, labels = _make_labels(((40, 48),), missing=(39,))

        assert not catalog["onset_observed"].iloc[0]
        assert _phase_reasons(labels, "E20000210")["pre_onset"] == (
            "onset_unobserved"
        )

    def test_case_without_control_is_reported(self) -> None:
        r'''A case with no eligible control is listed as unmatched.'''
        days = _make_days()
        dataset = life.build_lifecycle_dataset(days, *PERIOD)

        summary = life.summarize_dataset(dataset, days, *PERIOD)

        lead5 = summary["onset_controls"]["lead_5"]
        assert lead5["unmatched_case_ids"] == ["E20000311_lead5"]
        labels = dataset["labels"].set_index("case_id")
        assert labels.loc["E20000311_lead5", "matched_control_ids"] == ""

    def test_record_without_events_gives_empty_tables(self) -> None:
        r'''A record without blocking gives empty but complete tables.'''
        days = _make_days(())

        dataset = life.build_lifecycle_dataset(days, *PERIOD)
        summary = life.summarize_dataset(dataset, days, *PERIOD)

        assert dataset["catalog"].empty
        assert "decay_available" in dataset["catalog"]
        assert dataset["onset_controls"].empty
        assert dataset["maintenance_controls"].empty
        assert summary["events"]["n_events"] == 0
        assert summary["events"]["duration_days"] is None
        assert summary["control_pool"]["n_clean_days"] > 0
