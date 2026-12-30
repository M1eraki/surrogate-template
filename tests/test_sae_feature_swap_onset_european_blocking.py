# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/feature_swap_onset_european_blocking.py.

Covers the lead-L feature sets, the initial times before blocking
onset (from days.csv or a lifecycle event catalog), the onset and
persistence metrics and their summary, the run
tag and start lead, the argument checks and a sweep with synthetic
forecasts whose blocking-matrix panels are titled by source.
'''

# System modules
import json
import pathlib
from typing import Optional

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import feature_swap_onset_european_blocking as onset


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
# Daily-mean Z500 above this is a blocking day for the fake diagnostics.
BLOCKED_ABOVE = 5500.0
# Original forecast: no blocking at lead 0, onset at lead 1.
ONSET_VALUES = [5400.0, 5600.0, 5600.0, 5600.0]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_daily(
        init: pd.Timestamp,
        values: list[float],
) -> xr.DataArray:
    r'''Daily Z500, uniform on the model grid, one value per lead day.'''
    data = np.broadcast_to(
        np.asarray(values, dtype=np.float32)[:, None, None],
        (len(values), LATITUDE.size, LONGITUDE.size),
    ).copy()
    return xr.DataArray(
        data, dims=("time", "latitude", "longitude"),
        coords={"time": pd.date_range(init, periods=len(values)),
                "latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _fake_diagnostics(
        field: xr.DataArray,
        climatology: object,
        args: object,
) -> xr.Dataset:
    r'''Blocking where the field mean exceeds ``BLOCKED_ABOVE``.'''
    mean = field.mean(("latitude", "longitude")).values
    blocked = mean > BLOCKED_ABOVE
    return xr.Dataset(
        {
            "european_blocking_day": ("time", blocked),
            "max_contiguous_blocked_cells": ("time", 3 * blocked.astype(int)),
            "blocking_intensity_gpm": ("time", mean - BLOCKED_ABOVE),
            "blocking_intensity_center_lon": ("time",
                                              np.full(mean.size, 20.0)),
            "blocking_intensity_center_lat": ("time",
                                              np.full(mean.size, 60.0)),
        },
        coords={"time": field["time"].values},
    )


def _make_days() -> pd.DataFrame:
    r'''days.csv: events from 01-02 (3 days) and 01-09 (5 days).

    01-07 is a short blocking run, so Day -2 of the second event is
    blocked; Day -2 of the first event precedes the table.
    '''
    groups = (["non_blocking"] + ["blocking"] * 3 + ["non_blocking"] * 2
              + ["excluded", "non_blocking"] + ["blocking"] * 5
              + ["non_blocking"])
    events = [0, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0]
    lengths = [0, 3, 3, 3, 0, 0, 1, 0, 5, 5, 5, 5, 5, 0]
    return pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=14).strftime("%Y-%m-%d"),
        "european_blocking_day": [length > 0 for length in lengths],
        "run_length": lengths,
        "blocking_event_id": events,
        "group": groups,
    })


def _make_catalog() -> pd.DataFrame:
    r'''event_catalog.csv of a lifecycle run: three 5-day-plus events.

    The pre-onset phase of the 03-23 event holds a blocking day.
    '''
    return pd.DataFrame({
        "event_id": ["E20200118", "E20200323", "E20200529"],
        "start_date": ["2020-01-18", "2020-03-23", "2020-05-29"],
        "duration_days": [5, 5, 6],
        "pre_onset_available": [True, False, True],
        "pre_onset_reason": ["", "blocking_before_onset", ""],
    })


def _make_controls() -> pd.DataFrame:
    r'''onset_matched_controls.csv: two lead-1 and one lead-3 control.'''
    return pd.DataFrame({
        "case_id": ["E20200529_lead1", "E20200118_lead1",
                    "E20200118_lead3"],
        "event_id": ["E20200529", "E20200118", "E20200118"],
        "lead_days": [1, 1, 3],
        "case_date": ["2020-05-28", "2020-01-17", "2020-01-15"],
        "control_rank": [1, 1, 1],
        "control_date": ["2020-05-03", "2020-02-20", "2020-02-01"],
    })


def _create_lifecycle_dir(
        directory: pathlib.Path,
        catalog: pd.DataFrame,
        controls: Optional[pd.DataFrame] = None,
) -> pathlib.Path:
    r'''Write the event catalog, and controls, of a lifecycle run.'''
    directory.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(directory / "event_catalog.csv", index=False)
    if controls is not None:
        controls.to_csv(directory / "onset_matched_controls.csv",
                        index=False)
    return directory


def _make_statistics() -> pd.DataFrame:
    r'''Discovery statistics of four features, lead1 and maintenance.

    The maintenance effects have the opposite signs, so its colours
    swap with those of lead1.
    '''
    frames = []
    for name, sign in (("lead1", 1.0), ("maintenance", -1.0)):
        frames.append(pd.DataFrame({
            "set": name, "subset": "discovery", "feature": [0, 1, 2, 3],
            "tested": True,
            "effect_size": sign * np.array([2.0, 1.0, -1.5, -0.5]),
            "mean_diff": sign * np.array([0.4, 0.1, -0.3, -0.1]),
            "diff_ci_lo": -1.0, "diff_ci_hi": 1.0, "q_value": 0.01,
        }))
    return pd.concat(frames, ignore_index=True)


def _make_candidates() -> pd.DataFrame:
    r'''Rank-1 candidates of lead1 and of maintenance.'''
    return pd.DataFrame({
        "set": ["lead1", "lead1", "maintenance", "maintenance"],
        "direction": ["positive", "negative"] * 2,
        "rank": [1, 1, 1, 1],
        "feature": [0, 2, 2, 0],
    })


def _make_onset_table() -> pd.DataFrame:
    r'''Lead diagnostics: original blocks leads 2-4, swap lead 1 only.'''
    rows = []
    for source, blocked in (("original", {2, 3, 4}),
                            ("swap,gamma=1", {1})):
        for lead in range(5):
            rows.append({
                "init_date": pd.Timestamp("2020-02-01"), "source": source,
                "lead_days": lead,
                "european_blocking_day": lead in blocked,
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestOnsetSwapFunctional:
    r'''A sweep with synthetic forecasts and diagnostics.'''

    def test_onset_map_columns(self) -> None:
        args = onset.build_parser().parse_args([
            "--init-group", "non_blocking", "--max-lead-days", "10",
        ])
        leads, heading = onset._init_map_spec(args)
        assert heading == "Non-blocking initialization"
        assert leads == [1, 3, 5, 7]
        with onset._paper_style():
            for init in (None, pd.Timestamp("2020-01-01")):
                assert onset.z500_maps._column_titles(init, leads) == [
                    "(a) Lead 1 d", "(b) Lead 3 d", "(c) Lead 5 d", "(d) Lead 7 d",
                ]
                for row, letters in enumerate(("abcd", "efgh", "ijkl", "mnop", "qrst")):
                    assert onset.z500_maps._column_titles(init, leads, row=row) == [
                        f"({letter}) Lead {day} d" for letter, day in zip(letters, leads)
                    ]
        assert onset.z500_maps._column_titles(None, leads, row=1) == []

    def test_run_sweep_measures_suppressed_onset(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A swap that stops the onset loses blocking and its events.'''
        monkeypatch.setattr(onset.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        monkeypatch.setattr(onset.blocking, "calculate_z500_anomaly",
                            lambda field, clim: field - BLOCKED_ABOVE)
        titles = {}
        draw_matrix = onset.fmod.plot_blocking_matrix

        def _record_matrix(*parts: object, **options: object) -> object:
            r'''Keep the panel titles, then draw as usual.'''
            titles.update(options.get("titles") or {})
            return draw_matrix(*parts, **options)

        monkeypatch.setattr(onset.fmod, "plot_blocking_matrix",
                            _record_matrix)
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--gammas", "1",
            "--variants", "swap", "zero", "--max-lead-days", "3",
            "--dpi", "30",
        ])
        inits = list(pd.to_datetime(["2020-02-01", "2020-03-01"]))
        baseline = {
            init: {"analysis": _make_daily(init, ONSET_VALUES),
                   "original": _make_daily(init, ONSET_VALUES)}
            for init in inits
        }
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "blocking")

        def forecast(
                init: pd.Timestamp,
                amplify: list[int],
                zero: Optional[list[int]],
                gamma: float,
        ) -> tuple[xr.DataArray, dict]:
            r'''Amplified: no blocking; zeroed only: onset a day later.'''
            values = (
                [5400.0] * 4 if gamma > 0
                else [5400.0, 5400.0, 5600.0, 5600.0]
            )
            return _make_daily(init, values), {"n_forced_token_steps": 1}

        summary = onset.run_sweep(
            args, roles, inits, baseline, forecast, None,
            np.ones(512, dtype=bool), tmp_path, start_lead=1,
        ).set_index("source")

        assert summary.loc["original", "n_blocked_at_start"] == 2
        assert summary.loc["swap,gamma=1", "n_blocked_at_start"] == 0
        assert summary.loc["swap,gamma=1", "mean_persistence_change"] == -3.0
        assert summary.loc["swap,gamma=1", "n_lost_events"] == 2
        assert summary.loc["zero", "mean_first_lead_shift"] == 1.0
        assert summary.loc["zero", "mean_longest_run_change"] == -1.0
        assert summary["feature_set"].iloc[0] == "lead1"
        assert titles == {"analysis": "ERA5", "original": "Original",
                          "swap,gamma=1": "Swap, γ = 1",
                          "zero": "Zero only"}
        for name in ("lead_diagnostics.csv", "persistence.csv",
                     "persistence_summary.csv", "transition_summary.csv",
                     "modified_tokens.csv", "daily_z500.nc",
                     "blocking_matrix.png", "blocking_intensity_leads.png",
                     "z500_difference_maps.png"):
            assert (tmp_path / name).is_file()
        for case in ("2020-02-01", "event_mean"):
            maps_dir = tmp_path / "init_maps" / case
            for name in onset.fswap.z500_maps.FIGURE_NAMES.values():
                assert (maps_dir / name).is_file()
                assert (maps_dir / name).with_suffix(".pdf").is_file()
        roles_table = pd.read_csv(tmp_path / "feature_sets.csv")
        assert roles_table.groupby("role")["colour"].first().to_dict() == {
            "amplified": "blue", "zeroed": "red",
        }
        parameters = json.loads(
            (tmp_path / "run_parameters.json").read_text(),
        )
        assert parameters["feature_set"] == "lead1"
        assert parameters["start_lead"] == 1
        assert parameters["zeroed"]["features"] == [1, 2]

    def test_main_replot_dir_uses_onset_title(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot-dir redraws a finished onset run under its title.'''
        monkeypatch.setattr(onset.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        monkeypatch.setattr(onset.blocking, "calculate_z500_anomaly",
                            lambda field, clim: field - BLOCKED_ABOVE)
        monkeypatch.setattr(onset.blocking, "load_climatology",
                            lambda args, hours=None: None)
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--gammas", "1",
            "--max-lead-days", "3", "--dpi", "30", "--no-init-maps",
        ])
        inits = [pd.Timestamp("2020-02-01")]
        baseline = {inits[0]: {
            "analysis": _make_daily(inits[0], ONSET_VALUES),
            "original": _make_daily(inits[0], ONSET_VALUES),
        }}
        onset.run_sweep(
            args, onset.fswap.swap_roles({"red": [1], "blue": [3]},
                                         "blocking"),
            inits, baseline,
            lambda init, amplify, zero, gamma: (
                _make_daily(init, [5400.0] * 4), {},
            ),
            None, np.ones(512, dtype=bool), tmp_path,
        )
        (tmp_path / "z500_difference_maps.png").unlink()
        titles = []
        draw_maps = onset.fmod.plot_difference_maps

        def _record_maps(*parts: object, **options: object) -> object:
            r'''Keep the title, then draw as usual.'''
            titles.append(parts[3])
            return draw_maps(*parts, **options)

        monkeypatch.setattr(onset.fmod, "plot_difference_maps",
                            _record_maps)

        map_specs = []
        for name in ("plot_init_maps", "plot_mean_init_maps"):
            monkeypatch.setattr(
                onset.fswap.z500_maps, name,
                lambda *parts, **options: map_specs.append((parts[4], parts[6])),
            )

        onset.main(["--replot-dir", str(tmp_path), "--dpi", "30"])

        assert (tmp_path / "z500_difference_maps.png").is_file()
        assert titles[0] == (
            "Forecasts from Day −1 of blocking events (1 cases)"
        )
        assert map_specs == [("Blocking initialization", [1, 3])] * 2

    def test_run_sweep_draws_one_gamma_per_feature(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Random draws reach the forecasts per feature, and are kept.'''
        monkeypatch.setattr(onset.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        monkeypatch.setattr(onset.blocking, "calculate_z500_anomaly",
                            lambda field, clim: field - BLOCKED_ABOVE)
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--random-gammas", "0.01", "0.1",
            "--n-random", "2", "--variants", "swap", "amplify",
            "--weaken", "scale", "--max-lead-days", "3", "--dpi", "30",
            "--no-init-maps",
        ])
        init = pd.Timestamp("2020-02-01")
        baseline = {init: {"analysis": _make_daily(init, ONSET_VALUES),
                           "original": _make_daily(init, ONSET_VALUES)}}
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "blocking")
        calls = []

        def forecast(
                init: pd.Timestamp,
                amplify: list[int],
                zero: Optional[list[int]],
                gamma: np.ndarray,
                zero_gamma: Optional[np.ndarray] = None,
        ) -> tuple[xr.DataArray, dict]:
            r'''Record the gammas; the amplified forecasts do not block.'''
            calls.append((zero, np.asarray(gamma), zero_gamma))
            return _make_daily(init, [5400.0] * 4), {}

        onset.run_sweep(args, roles, [init], baseline, forecast, None,
                        np.ones(512, dtype=bool), tmp_path)

        draws = onset.random_gamma_draws(1, 2, 0.01, 0.1, 2)
        assert len(calls) == 4
        for (zero, gamma, zero_gamma), draw in zip(calls[:2], draws):
            assert zero == [1, 2]
            np.testing.assert_allclose(gamma, draw["amplify"])
            np.testing.assert_allclose(zero_gamma, draw["zero"])
        for (zero, gamma, zero_gamma), draw in zip(calls[2:], draws):
            assert zero is None and zero_gamma is None
            np.testing.assert_allclose(gamma, draw["amplify"])
        table = pd.read_csv(tmp_path / onset.RANDOM_GAMMAS_FILE)
        assert table.groupby("source")["role"].apply(list).to_dict() == {
            "amplify,random=1": ["amplified"],
            "amplify,random=2": ["amplified"],
            "swap,random=1": ["amplified", "weakened", "weakened"],
            "swap,random=2": ["amplified", "weakened", "weakened"],
        }
        parameters = json.loads(
            (tmp_path / "run_parameters.json").read_text(),
        )
        first = parameters["settings"][0]
        assert first["source"] == "swap,random=1"
        assert first["gamma"] == pytest.approx(
            float(draws[0]["amplify"].mean()))
        np.testing.assert_allclose(first["amplified_gammas"],
                                   draws[0]["amplify"])
        np.testing.assert_allclose(first["weakened_gammas"], draws[0]["zero"])
        assert "weakened_gammas" not in parameters["settings"][2]

    def test_select_inits_reads_days_csv(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Blocking initial times are Day -1 of the kept events.'''
        path = tmp_path / "days.csv"
        _make_days().to_csv(path, index=False)
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--days-csv", str(path),
        ])

        inits, events = onset._select_inits(args)

        assert inits == list(pd.to_datetime(["2020-01-01", "2020-01-08"]))
        assert len(events) == 2

    def test_select_inits_reads_lifecycle_catalog(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--lifecycle-dir starts on Day -1 of its available events.'''
        run_dir = _create_lifecycle_dir(tmp_path / "run", _make_catalog())
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--lifecycle-dir", str(run_dir),
            "--days-csv", str(tmp_path / "absent.csv"),
        ])

        inits, events = onset._select_inits(args)

        assert inits == list(pd.to_datetime(["2020-01-17", "2020-05-28"]))
        assert events["reason"].tolist() == [
            "", "blocking_before_onset", "",
        ]

    def test_select_inits_reads_lifecycle_controls(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Non-blocking starts are the lead-L controls, in date order.'''
        run_dir = _create_lifecycle_dir(tmp_path / "run", _make_catalog(),
                                        _make_controls())
        args = onset.build_parser().parse_args([
            "--init-group", "non_blocking", "--lifecycle-dir",
            str(run_dir), "--days-csv", str(tmp_path / "absent.csv"),
        ])

        inits, events = onset._select_inits(args)

        assert inits == list(pd.to_datetime(["2020-02-20", "2020-05-03"]))
        assert events["event_id"].tolist() == ["E20200118", "E20200529"]
        assert events["case_date"].tolist() == list(
            pd.to_datetime(["2020-01-17", "2020-05-28"]),
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestOnsetSwapUnittest:
    r'''Feature sets, initial times, onset metrics and run names.'''

    def test_onset_feature_sets_take_the_lead_set(self) -> None:
        r'''The lead1 candidates are used, not those of maintenance.'''
        sets = onset.onset_feature_sets(
            _make_statistics(), _make_candidates(), 1, 5,
        )

        assert sets == {"red": [0], "blue": [2]}

    def test_onset_feature_sets_fall_back_with_warning(
            self,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Without candidates the largest effects are used, with a note.'''
        none = pd.DataFrame(columns=["set", "direction", "rank", "feature"])

        sets = onset.onset_feature_sets(_make_statistics(), none, 1, 1)

        assert sets == {"red": [0], "blue": [2]}
        assert "no positive candidate" in capsys.readouterr().out

    def test_onset_inits_start_on_day_minus_one(self) -> None:
        r'''Day -1 of every event is kept and named.'''
        table = onset.onset_inits(_make_days(), lead=1)

        assert table["init_date"].tolist() == list(
            pd.to_datetime(["2020-01-01", "2020-01-08"]),
        )
        assert table["event_start"].tolist() == list(
            pd.to_datetime(["2020-01-02", "2020-01-09"]),
        )
        assert table["kept"].tolist() == [True, True]

    @pytest.mark.parametrize(
        "lead, mode, min_length, inits, reasons",
        [
            (2, "pre-onset", 1, ["2019-12-31", "2020-01-07"],
             ["outside_table", "blocked_before_onset"]),
            (1, "pre-onset", 5, ["2020-01-01", "2020-01-08"],
             ["short_event", ""]),
            (3, "event-start", 1, ["2020-01-02", "2020-01-09"], ["", ""]),
        ],
    )
    def test_onset_inits_reasons(
            self,
            lead: int,
            mode: str,
            min_length: int,
            inits: list[str],
            reasons: list[str],
    ) -> None:
        r'''Events outside the table, blocked before onset or short drop.'''
        table = onset.onset_inits(_make_days(), lead, mode, min_length)

        assert table["init_date"].tolist() == list(pd.to_datetime(inits))
        assert table["reason"].tolist() == reasons
        assert table["kept"].tolist() == [not reason for reason in reasons]

    @pytest.mark.parametrize(
        "lead, min_length, inits, reasons",
        [
            (1, 1, ["2020-01-17", "2020-03-22", "2020-05-28"],
             ["", "blocking_before_onset", ""]),
            (3, 6, ["2020-01-15", "2020-03-20", "2020-05-26"],
             ["short_event", "blocking_before_onset", ""]),
        ],
    )
    def test_lifecycle_onset_inits_reasons(
            self,
            lead: int,
            min_length: int,
            inits: list[str],
            reasons: list[str],
    ) -> None:
        r'''Day -L of every event; unavailable or short events drop.'''
        table = onset.lifecycle_onset_inits(_make_catalog(), lead, min_length)

        assert table["init_date"].tolist() == list(pd.to_datetime(inits))
        assert table["event_length"].tolist() == [5, 5, 6]
        assert table["reason"].tolist() == reasons
        assert table["kept"].tolist() == [not reason for reason in reasons]

    def test_lifecycle_control_inits_take_one_lead(self) -> None:
        r'''Only the controls of the lead start forecasts.'''
        table = onset.lifecycle_control_inits(_make_controls(), lead=3)

        assert list(table.columns) == onset.CONTROL_COLUMNS
        assert table["init_date"].tolist() == [pd.Timestamp("2020-02-01")]
        assert table["case_date"].tolist() == [pd.Timestamp("2020-01-15")]

    @pytest.mark.parametrize(
        "options, text",
        [
            (["--lifecycle-dir", "run"],
             "on the lead-1 matched non-blocking days"),
            ([], "on the first day of non-blocking runs"),
            (["--init-group", "blocking", "--lifecycle-dir", "run"],
             "on Day -1 of blocking events"),
        ],
    )
    def test_start_text_names_the_initial_times(
            self,
            options: list[str],
            text: str,
    ) -> None:
        r'''Figure titles say which days the forecasts start on.'''
        args = onset.build_parser().parse_args(options)

        assert onset._start_text(args) == text

    def test_onset_persistence_and_summary(self) -> None:
        r'''Blocking from the start lead, runs and their change.'''
        persistence = onset.onset_persistence(_make_onset_table(), 2)

        summary = onset.summarise_onset(persistence).set_index("source")

        rows = persistence.set_index("source")
        assert rows["persistence_days"].to_dict() == {
            "original": 3, "swap,gamma=1": 0,
        }
        assert rows["blocked_at_start"].to_dict() == {
            "original": True, "swap,gamma=1": False,
        }
        assert summary.loc["original", "n_blocked_at_start"] == 1
        assert summary.loc["swap,gamma=1", "n_blocked_at_start"] == 0
        assert summary.loc["swap,gamma=1", "mean_persistence_change"] == -3.0
        assert summary.loc["swap,gamma=1", "mean_first_lead_shift"] == -1.0
        assert summary.loc["swap,gamma=1", "mean_longest_run_change"] == -2.0

    @pytest.mark.parametrize(
        "options, lead, tag",
        [
            (["--init-group", "blocking"], 1,
             "lead1_from-blocking-day-minus1_amplify-blue1_zero-red2_region"),
            (["--init-group", "blocking", "--lead", "3"], 3,
             "lead3_from-blocking-day-minus3_amplify-blue1_zero-red2_region"),
            (["--init-group", "blocking", "--blocking-inits",
              "event-start"], 1,
             "lead1_from-blocking-day0_amplify-blue1_zero-red2_region"),
            (["--scope", "global"], 1,
             "lead1_from-non-blocking_amplify-red2_zero-blue1_global"),
            (["--lifecycle-dir", "run"], 1,
             "lead1_from-non-blocking_amplify-red2_zero-blue1_region"
             "_lifecycle"),
            (["--init-group", "blocking", "--lifecycle-dir", "run",
              "--intervention-days", "1"], 1,
             "lead1_from-blocking-day-minus1_amplify-blue1_zero-red2_region"
             "_lifecycle_first1d"),
            (["--init-group", "blocking", "--weaken", "scale"], 1,
             "lead1_from-blocking-day-minus1_amplify-blue1_weaken-red2"
             "_region"),
        ],
    )
    def test_start_lead_and_run_tag(
            self,
            options: list[str],
            lead: int,
            tag: str,
    ) -> None:
        r'''Pre-onset blocking starts at lead L; the tag names the run.'''
        args = onset.build_parser().parse_args(options)
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       args.init_group)

        assert onset._start_lead(args) == lead
        assert onset._run_tag(args, roles) == tag

    def test_run_tag_marks_analysis_without_validation(self) -> None:
        r'''Features of a --split none analysis get their own directory.'''
        args = onset.build_parser().parse_args(["--init-group", "blocking"])
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "blocking")

        tag = onset._run_tag(args, roles, {"subsets": ("discovery",)})

        assert tag == (
            "lead1_from-blocking-day-minus1_amplify-blue1_zero-red2_region"
            "_nosplit"
        )

    def test_run_tag_marks_lifecycle_events(self) -> None:
        r'''Lifecycle events get their own directory, after _nosplit.'''
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--lifecycle-dir", "run",
        ])
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "blocking")

        tag = onset._run_tag(args, roles, {"subsets": ("discovery",)})

        assert tag == (
            "lead1_from-blocking-day-minus1_amplify-blue1_zero-red2_region"
            "_nosplit_lifecycle"
        )

    def test_parser_defaults(self) -> None:
        r'''Lead 1, ten features, Day -1 starts, gamma 1, swap only.'''
        args = onset.build_parser().parse_args([])

        assert args.lead == 1
        assert args.n_top == 10
        assert args.blocking_inits == "pre-onset"
        assert args.lifecycle_dir is None
        assert args.intervention_days is None
        assert args.weaken == "zero"

    def test_validate_args_accept_weaken_scale(self) -> None:
        r'''--weaken scale takes gammas up to 1 with swap and amplify.'''
        args = onset.build_parser().parse_args([
            "--weaken", "scale", "--gammas", "0.1", "1",
            "--variants", "swap", "amplify",
        ])

        onset._validate_args(args)

        assert args.weaken == "scale"

    @pytest.mark.parametrize(
        "options, steps",
        [([], None), (["--intervention-days", "1"], 4),
         (["--intervention-days", "2"], 8)],
    )
    def test_intervention_steps_cover_whole_days(
            self,
            options: list[str],
            steps: Optional[int],
    ) -> None:
        r'''One day is the four 6-hourly states of the initial day.'''
        args = onset.build_parser().parse_args(options)

        assert onset._intervention_steps(args) == steps

    def test_sweep_title_names_the_start_and_cases(self) -> None:
        r'''Titles name the start and the cases, not the window.'''
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--intervention-days", "1",
        ])
        whole = onset.build_parser().parse_args(["--init-group", "blocking"])

        title = onset._sweep_title(args, "blue", "red", 3, 30)

        assert title == "Forecasts from Day −1 of blocking events (3 cases)"
        assert title == onset._sweep_title(whole, "blue", "red", 3, 30)

    def test_validate_args_accept_lifecycle_controls(self) -> None:
        r'''Non-blocking starts may come from a lifecycle run.'''
        args = onset.build_parser().parse_args(["--lifecycle-dir", "run"])

        onset._validate_args(args)

        assert args.init_group == "non_blocking"
        assert args.gammas == [1.0]
        assert args.variants == ["swap"]

    def test_random_gamma_draws_repeat_with_the_seed(self) -> None:
        r'''One seed gives the same gammas, all within the range.'''
        first = onset.random_gamma_draws(10, 3, 0.01, 0.1, 4, seed=7)
        again = onset.random_gamma_draws(10, 3, 0.01, 0.1, 4, seed=7)
        other = onset.random_gamma_draws(10, 3, 0.01, 0.1, 4, seed=8)

        for one, two, three in zip(first, again, other):
            np.testing.assert_array_equal(one["amplify"], two["amplify"])
            np.testing.assert_array_equal(one["zero"], two["zero"])
            assert not np.allclose(one["amplify"], three["amplify"])
        values = np.concatenate([draw["amplify"] for draw in first])
        assert values.min() >= 0.01
        assert values.max() <= 0.1
        assert np.unique(values).size == values.size

    def test_random_settings_name_draws_by_variant(self) -> None:
        r'''swap and amplify per draw, mean gamma; zero once with 0.'''
        draws = onset.random_gamma_draws(2, 1, 0.0, 0.2, 2)

        settings = onset.random_settings(draws, ["swap", "amplify", "zero"])

        assert [label for label, _, _ in settings] == [
            "swap,random=1", "swap,random=2", "amplify,random=1",
            "amplify,random=2", "zero"]
        assert settings[1][1] == pytest.approx(
            float(np.mean(draws[1]["amplify"])))
        assert [zeroed for _, _, zeroed in settings] == [
            True, True, False, False, True]

    def test_sweep_plan_shares_a_draw_between_variants(self) -> None:
        r'''Draw k is the same in swap and amplify, one gamma a feature.'''
        args = onset.build_parser().parse_args([
            "--random-gammas", "0.01", "0.1", "--n-random", "2",
            "--variants", "swap", "amplify",
        ])
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "non_blocking")

        settings, draws = onset._sweep_plan(args, roles)

        assert len(settings) == 4
        assert sorted(draws) == ["amplify,random=1", "amplify,random=2",
                                 "swap,random=1", "swap,random=2"]
        assert draws["swap,random=2"] is draws["amplify,random=2"]
        assert draws["swap,random=1"]["amplify"].shape == (2,)
        assert draws["swap,random=1"]["zero"].shape == (1,)

    def test_run_tag_marks_random_gammas(self) -> None:
        r'''Random gammas get their own directory, seed when not default.'''
        roles = onset.fswap.swap_roles({"red": [1, 2], "blue": [3]},
                                       "blocking")
        base = "lead1_from-blocking-day-minus1_amplify-blue1_zero-red2_region"
        options = ["--init-group", "blocking", "--random-gammas", "0.01",
                   "0.1"]

        tag = onset._run_tag(onset.build_parser().parse_args(options),
                             roles)
        seeded = onset._run_tag(onset.build_parser().parse_args(
            [*options, "--random-seed", "3"]), roles)

        assert tag == f"{base}_randgamma0.01-0.1_n5"
        assert seeded == f"{base}_randgamma0.01-0.1_n5_seed3"

    def test_validate_args_accept_random_gammas(self) -> None:
        r'''A range from 0 up and draws >= 1 pass; scale up to HIGH 1.'''
        args = onset.build_parser().parse_args([
            "--random-gammas", "0", "1", "--weaken", "scale",
        ])

        onset._validate_args(args)

        assert args.random_gammas == [0.0, 1.0]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestOnsetSwapErrors:
    r'''Invalid settings and inputs are refused.'''

    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"lead": 0}, "lead"),
            ({"min_event_length": 0}, "min-event-length"),
            ({"init_group": "blocking", "lead": 8}, "onset lead"),
            ({"gammas": [-1.0]}, "gammas"),
            ({"init_group": "blocking", "blocking_inits": "event-start",
              "lifecycle_dir": pathlib.Path("run")}, "pre-onset"),
            ({"init_group": "blocking", "lifecycle_dir": pathlib.Path("run"),
              "init_dates": ["2020-01-01"]}, "init-dates"),
            ({"intervention_days": 0}, "intervention-days"),
            ({"intervention_days": 8}, "intervention-days"),
            ({"weaken": "scale", "gammas": [0.5, 1.5]}, "must be <= 1"),
            ({"weaken": "scale", "variants": ["swap", "zero"]},
             "zero-only control"),
            ({"random_gammas": [0.2, 0.1]}, "LOW <= HIGH"),
            ({"random_gammas": [-0.1, 0.1]}, "LOW <= HIGH"),
            ({"random_gammas": [0.1, float("inf")]}, "LOW <= HIGH"),
            ({"random_gammas": [0.1, 0.2], "n_random": 0}, "n-random"),
            ({"weaken": "scale", "random_gammas": [0.5, 1.5]},
             "HIGH of --random-gammas"),
        ],
    )
    def test_validate_args(self, changes: dict, match: str) -> None:
        r'''Lead, event length, lifecycle and maintenance checks apply.'''
        args = onset.build_parser().parse_args([])
        for name, value in changes.items():
            setattr(args, name, value)

        with pytest.raises(ValueError, match=match):
            onset._validate_args(args)

    def test_load_lifecycle_controls_needs_the_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A lifecycle run without its control table is refused.'''
        _create_lifecycle_dir(tmp_path, _make_catalog())

        with pytest.raises(FileNotFoundError,
                           match="onset_matched_controls"):
            onset._load_lifecycle_controls(tmp_path)

    def test_onset_feature_sets_need_the_set(self) -> None:
        r'''A lead absent from the analysis gives no feature.'''
        with pytest.raises(ValueError, match="lead5"):
            onset.onset_feature_sets(
                _make_statistics(), _make_candidates(), 5, 5,
            )

    def test_onset_inits_rejects_unknown_mode(self) -> None:
        r'''Only pre-onset and event-start are known.'''
        with pytest.raises(ValueError, match="mode"):
            onset.onset_inits(_make_days(), 1, "all-days")

    def test_lifecycle_onset_inits_reject_lead_beyond_pre_onset(
            self,
    ) -> None:
        r'''A lead beyond Day -5 has no pre-onset phase to rely on.'''
        with pytest.raises(ValueError, match="1-5"):
            onset.lifecycle_onset_inits(_make_catalog(), lead=6)

    def test_load_lifecycle_catalog_needs_a_lifecycle_run(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A directory without a lifecycle catalog is refused.'''
        with pytest.raises(FileNotFoundError, match="event_catalog"):
            onset._load_lifecycle_catalog(tmp_path)
        _create_lifecycle_dir(
            tmp_path, _make_catalog().drop(columns="pre_onset_available"),
        )
        with pytest.raises(ValueError, match="pre_onset_available"):
            onset._load_lifecycle_catalog(tmp_path)

    def test_summarise_onset_needs_reference(self) -> None:
        r'''The reference source must be present.'''
        persistence = onset.onset_persistence(_make_onset_table())

        with pytest.raises(KeyError, match="Reference"):
            onset.summarise_onset(persistence, "unhooked")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestOnsetSwapEdgeCases:
    r'''Records without blocking events.'''

    def test_no_event_leaves_no_initial_time(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A record without blocking gives an empty table and an error.'''
        days = _make_days().assign(
            group="non_blocking", european_blocking_day=False,
            run_length=0, blocking_event_id=0,
        )
        path = tmp_path / "days.csv"
        days.to_csv(path, index=False)
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--days-csv", str(path),
        ])

        assert onset.onset_inits(days).empty
        with pytest.raises(ValueError, match="No initial time"):
            onset._select_inits(args)

    def test_lifecycle_catalog_without_event_leaves_no_initial_time(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An empty lifecycle catalog gives an empty table and an error.'''
        run_dir = _create_lifecycle_dir(tmp_path, _make_catalog().iloc[:0])
        args = onset.build_parser().parse_args([
            "--init-group", "blocking", "--lifecycle-dir", str(run_dir),
        ])

        catalog = onset._load_lifecycle_catalog(run_dir)

        assert onset.lifecycle_onset_inits(catalog).empty
        with pytest.raises(ValueError, match="No initial time"):
            onset._select_inits(args)

    def test_lead_without_controls_leaves_no_initial_time(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A lead absent from the control table gives an error.'''
        run_dir = _create_lifecycle_dir(tmp_path, _make_catalog(),
                                        _make_controls())
        args = onset.build_parser().parse_args([
            "--lead", "2", "--lifecycle-dir", str(run_dir),
        ])

        assert onset.lifecycle_control_inits(_make_controls(), 2).empty
        with pytest.raises(ValueError, match="No initial time"):
            onset._select_inits(args)
