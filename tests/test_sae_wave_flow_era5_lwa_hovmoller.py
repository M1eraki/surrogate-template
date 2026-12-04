# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/era5_lwa_hovmoller.py.

Covers the run lookup, the events and their Day 0 checks, the ERA5
window, the per-state falwa loop with its failure handling, the daily
means, the single-latitude line, the event mean, the event cache and
the figure, end to end on a synthetic store with a stand-in for
``compute_lwa.falwa_terms``.
'''

# System modules
import argparse
import json
import warnings
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae.wave_flow import era5_lwa_hovmoller as era5


SEED = 19921225
LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
LEVELS = np.array([50.0, 500.0, 1000.0])
NAMES = ["temperature", "u_component_of_wind", "v_component_of_wind"]
BASE = pd.Timestamp("2020-01-01")
BLOCKING_INITS = ["2020-01-10", "2020-01-20"]
CONTROL_INITS = ["2020-02-05"]
WINDOW_LONGITUDES = [-90.0, -45.0, 0.0, 45.0, 90.0]
# falwa's output of a uniform field at the default 60 N, a grid row:
# the field times cos(60 N).
FALWA_FACTOR = float(np.cos(np.deg2rad(60.0)))


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_run(
        root: Path,
        group: str,
        inits: list[str],
        store: str = "store.zarr",
        lead: int = 1,
        table_lead: int | None = None,
) -> Path:
    r'''A swap run directory with its parameters and event table.'''
    run = root / group
    run.mkdir(parents=True)
    parameters = {"inits": inits,
                  "arguments": {"init_group": group, "lead": lead,
                                "input": store}}
    (run / era5.PARAMETER_FILE).write_text(json.dumps(parameters))
    dates = pd.to_datetime(inits)
    shift = pd.Timedelta(days=lead if table_lead is None else table_lead)
    if group == "blocking":
        pd.DataFrame({
            "event_start": list(dates + shift)
            + [pd.Timestamp("2020-03-01")],
            "event_length": 5,
            "init_date": list(dates) + [pd.Timestamp("2020-02-29")],
            "kept": [True] * len(inits) + [False],
            "reason": [""] * len(inits) + ["blocking_before_onset"],
        }).to_csv(run / era5.ONSET_FILE, index=False)
    else:
        pd.DataFrame({
            "event_id": "E", "case_date": dates, "control_rank": 1,
            "control_date": dates, "init_date": dates,
        }).to_csv(run / era5.CONTROL_FILE, index=False)
    return run


def _set_inits(run: Path, inits: list[str]) -> None:
    r'''Replace the initial times a run records.'''
    path = run / era5.PARAMETER_FILE
    parameters = json.loads(path.read_text())
    parameters["inits"] = inits
    path.write_text(json.dumps(parameters))


def _create_runs(tmp_path: Path) -> None:
    r'''The blocking and non-blocking runs of the functional tests.'''
    _create_run(tmp_path, "blocking", BLOCKING_INITS)
    _create_run(tmp_path, "non_blocking", CONTROL_INITS)


def _make_store(
        start: str = "2020-01-01",
        end: str = "2020-02-29 18:00",
) -> xr.Dataset:
    r'''Packed 6-hourly store; u is the time in days since BASE.'''
    times = pd.date_range(start, end, freq="6h")
    shape = (times.size, len(NAMES), LEVELS.size, LONGITUDE.size,
             LATITUDE.size)
    truth = np.zeros(shape, dtype=np.float32)
    days = ((times - BASE) / pd.Timedelta(days=1)).to_numpy()
    truth[:, 0] = 250.0
    truth[:, 1] = days[:, None, None, None]
    truth[:, 2] = 1.0
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth)},
        coords={"time": times, "var_name": NAMES, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    )


def _fake_terms(
        lon: np.ndarray,
        lat: np.ndarray,
        plev: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        t: np.ndarray,
        kmax: int,
        dz: float,
        refine: int = 4,
        npart: int | None = None,
) -> dict:
    r'''Stand-in for falwa_terms: the fields follow u at the top.'''
    top = np.asarray(u[0], dtype=float)
    return {"lwa": top, "zonal_flux": 2.0 * top,
            "zonal_flux_convergence": -top}


def _run_args(tmp_path: Path, *extra: str) -> list[str]:
    r'''Command line of main on the synthetic runs.'''
    return ["--blocking-run-dir", str(tmp_path / "blocking"),
            "--non-blocking-run-dir", str(tmp_path / "non_blocking"),
            "--half-window-days", "1",
            "--output-dir", str(tmp_path / "out"), "--dpi", "40",
            *extra]


def _patch_inputs(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
) -> dict:
    r'''Serve the store and the stand-in terms; count their use.'''
    counts = {"open": 0, "terms": 0}

    def _open(path: Path) -> tuple[xr.Dataset, str]:
        counts["open"] += 1
        return store, "truth"

    def _terms(*args: object) -> dict:
        counts["terms"] += 1
        return _fake_terms(*args)

    monkeypatch.setattr(era5.single, "_open_analysis", _open)
    monkeypatch.setattr(era5.compute_lwa, "falwa_terms", _terms)
    return counts


def _failing_terms(*args: object) -> dict:
    r'''Stand-in that fails on the state with u = 20 (2020-01-21 00).'''
    if float(args[3][0, 0, 0]) == 20.0:
        raise ValueError("no convergence")
    return _fake_terms(*args)


def _window_fields(n_states: int) -> xr.Dataset:
    r'''read_window output of the first states of 2020-01-02.'''
    times = pd.date_range("2020-01-02", periods=n_states, freq="6h")
    return era5.read_window(_make_store(), "truth", times)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestEra5HovmollerFunctional:
    r'''End-to-end runs of main on synthetic runs and store.'''

    def test_main_writes_composite_and_figure(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main writes the figure, the composite and every cache.'''
        _create_runs(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        figure = era5.main(_run_args(tmp_path))

        out = tmp_path / "out"
        assert figure == out / era5.FIGURE_FILE and figure.is_file()
        assert counts == {"open": 1, "terms": 3 * 12}
        with xr.open_dataset(out / era5.DATA_FILE) as stored:
            data = stored.load()
        assert data["lwa"].dims == ("group", "day", "longitude")
        np.testing.assert_allclose(
            data["lwa"].sel(group="blocking").values[:, 0],
            np.array([14.375, 15.375, 16.375]) * FALWA_FACTOR)
        np.testing.assert_allclose(
            data["lwa"].sel(group="non_blocking").values[:, 0],
            np.array([35.375, 36.375, 37.375]) * FALWA_FACTOR)
        assert data.attrs["cos_latitude"].startswith("falwa output")
        assert data.attrs["latitude"] == "60 N"
        assert data["n_events"].values.tolist() == [2, 1]
        assert data["day0"].sel(group="blocking").values.tolist() == [
            "2020-01-11", "2020-01-21"]
        assert data["day0"].sel(group="non_blocking").values[0] == (
            "2020-02-06")
        assert np.isnan(data["event_lwa"].sel(group="non_blocking",
                                              event=1).values).all()
        np.testing.assert_allclose(data["longitude"].values,
                                   WINDOW_LONGITUDES)
        names = sorted(path.name
                       for path in (out / era5.CACHE_SUBDIR).iterdir())
        assert names == ["blocking_2020-01-11.nc", "blocking_2020-01-21.nc",
                         "non_blocking_2020-02-06.nc"]
        figures = sorted(path.name
                         for path in (out / era5.EVENT_SUBDIR).iterdir())
        assert figures == ["blocking_2020-01-11.png",
                           "blocking_2020-01-21.png",
                           "non_blocking_2020-02-06.png"]
        record = json.loads((out / era5.RECORD_FILE).read_text())
        assert [event["day0"] for event in record["events"]] == [
            "2020-01-11", "2020-01-21", "2020-02-06"]
        assert record["failed"] == []

    def test_main_reuses_cache_without_store(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A second run reads every event from its cache.'''
        _create_runs(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())
        era5.main(_run_args(tmp_path))
        counts.update(open=0, terms=0)

        era5.main(_run_args(tmp_path))

        assert counts == {"open": 0, "terms": 0}

    def test_main_divide_cos_draws_compute_lwa_fields(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--divide-cos composites <A> as compute_lwa stores it.'''
        _create_runs(tmp_path)
        _patch_inputs(monkeypatch, _make_store())

        era5.main(_run_args(tmp_path, "--divide-cos"))

        with xr.open_dataset(tmp_path / "out" / era5.DATA_FILE) as stored:
            data = stored.load()
        np.testing.assert_allclose(
            data["lwa"].sel(group="blocking").values[:, 0],
            [14.375, 15.375, 16.375])
        assert data.attrs["cos_latitude"] == "divided by cos(phi)"

    def test_main_latitude_between_rows_interpolates(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--latitude 52.5 lies midway between the 45 and 60 N rows.'''
        _create_runs(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        middle = float(np.mean(np.cos(np.deg2rad(LATITUDE[1:3]))))

        era5.main(_run_args(tmp_path, "--latitude", "52.5"))

        with xr.open_dataset(tmp_path / "out" / era5.DATA_FILE) as stored:
            data = stored.load()
        np.testing.assert_allclose(
            data["lwa"].sel(group="blocking").values[:, 0],
            np.array([14.375, 15.375, 16.375]) * middle)
        assert data.attrs["latitude"] == "52.5 N"

    def test_main_overwrite_recomputes(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--overwrite recomputes every event.'''
        _create_runs(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())
        era5.main(_run_args(tmp_path))
        counts.update(open=0, terms=0)

        era5.main(_run_args(tmp_path, "--overwrite"))

        assert counts == {"open": 1, "terms": 36}

    def test_main_skip_failed_records_states(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--skip-failed leaves the state out and records it.'''
        _create_runs(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        monkeypatch.setattr(era5.compute_lwa, "falwa_terms",
                            _failing_terms)

        era5.main(_run_args(tmp_path, "--skip-failed"))

        out = tmp_path / "out"
        with xr.open_dataset(out / era5.DATA_FILE) as stored:
            day0 = stored["lwa"].sel(group="blocking", day=0).values
        np.testing.assert_allclose(day0,
                                   (10.375 + 20.5) / 2.0 * FALWA_FACTOR)
        record = json.loads((out / era5.RECORD_FILE).read_text())
        assert record["failed"] == [{
            "group": "blocking", "day0": "2020-01-21",
            "time": "2020-01-21 00:00",
            "error": "ValueError: no convergence"}]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestEra5HovmollerUnittest:
    r'''Isolated unit tests of the stages.'''

    def test_build_parser_defaults(self) -> None:
        r'''Defaults: top 10, lead 1, 7 days, 60 N, 90 W-120 E.'''
        args = era5.build_parser().parse_args([])

        assert (args.n_top, args.lead, args.half_window_days) == (10, 1, 7)
        assert args.latitude == 60.0
        assert tuple(args.longitudes) == (-90.0, 120.0)
        assert args.lifecycle and not args.skip_failed

    def test_window_times_span_day_minus7_to_day7(self) -> None:
        r'''60 six-hourly states from Day -7 00 to Day +7 18 UTC.'''
        times = era5.window_times(pd.Timestamp("2020-01-18"), 7)

        assert len(times) == 60
        assert times[0] == pd.Timestamp("2020-01-11")
        assert times[-1] == pd.Timestamp("2020-01-25 18:00")

    def test_find_run_dirs_given_and_looked_up(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A given run is kept; the other is looked up by its group.'''
        seen = []

        def _lookup(args: argparse.Namespace) -> Path:
            seen.append(args)
            return Path(f"runs/{args.init_group}")

        monkeypatch.setattr(era5.gradient, "run_directory", _lookup)
        args = era5.build_parser().parse_args(["--blocking-run-dir", "mine"])

        dirs = era5.find_run_dirs(args)

        assert dirs == {"blocking": Path("mine"),
                        "non_blocking": Path("runs/non_blocking")}
        assert len(seen) == 1
        assert (seen[0].n_top, seen[0].blocking_inits,
                seen[0].run_dir) == (10, "pre-onset", None)

    def test_resolve_events_day0_is_init_plus_lead(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Day 0 is init + lead days in both groups, sorted.'''
        blocking = _create_run(tmp_path, "blocking", BLOCKING_INITS[::-1])
        control = _create_run(tmp_path, "non_blocking", CONTROL_INITS)

        events = era5.resolve_events(blocking, "blocking")
        others = era5.resolve_events(control, "non_blocking")

        assert events["day0"].dt.strftime("%Y-%m-%d").tolist() == [
            "2020-01-11", "2020-01-21"]
        assert others["day0"].dt.strftime("%Y-%m-%d").tolist() == [
            "2020-02-06"]
        assert events.columns.tolist() == ["group", "init", "day0"]

    def test_resolve_store_shared_and_override(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The shared recorded store is used unless one is given.'''
        dirs = {
            "blocking": _create_run(tmp_path, "blocking", BLOCKING_INITS),
            "non_blocking": _create_run(tmp_path, "non_blocking",
                                        CONTROL_INITS),
        }

        assert era5.resolve_store(dirs) == Path("store.zarr")
        assert era5.resolve_store(dirs, Path("o.zarr")) == Path("o.zarr")

    def test_read_window_reads_every_level(self) -> None:
        r'''T, U and V come back on every level, without Z or q.'''
        fields = _window_fields(2)

        assert set(fields.data_vars) == set(era5.LWA_INPUTS)
        assert fields["u"].dims == ("time", "pressure", "latitude",
                                    "longitude")
        np.testing.assert_allclose(fields["pressure"].values, LEVELS)
        np.testing.assert_allclose(fields["u"].values[:, 0, 0, 0],
                                   [1.0, 1.25])
        np.testing.assert_allclose(fields["temperature"].values, 250.0)

    def test_event_fields_skip_failed_stores_nan(self) -> None:
        r'''A failing state is NaN and listed with skip_failed.'''
        fields = _window_fields(2)

        def _terms(*args: object) -> dict:
            if float(args[3][0, 0, 0]) == 1.25:
                raise ValueError("no convergence")
            return _fake_terms(*args)

        data, failed = era5.event_fields(fields, skip_failed=True,
                                         terms=_terms)

        assert data["lwa"].dims == ("time", "latitude", "longitude")
        np.testing.assert_allclose(data["zonal_flux"].values[0], 2.0)
        assert np.isnan(data["lwa"].values[1]).all()
        assert failed == [{"time": "2020-01-02 06:00",
                           "error": "ValueError: no convergence"}]
        assert data["lwa"].attrs["units"] == "m s-1"

    def test_event_fields_pass_the_falwa_grid(self) -> None:
        r'''kmax, dz, refine and npart reach the terms in this order.'''
        seen = []

        def _terms(*args: object) -> dict:
            seen.append(args[6:])
            return _fake_terms(*args)

        era5.event_fields(_window_fields(1), 20, 500.0, terms=_terms,
                          refine=1, npart=65)

        assert seen == [(20, 500.0, 1, 65)]

    def test_daily_means_average_each_day(self) -> None:
        r'''Each day averages its states; NaN states are skipped.'''
        data = xr.Dataset(
            {"lwa": ("time", [1.0, 3.0, np.nan, 5.0])},
            coords={"time": pd.date_range("2020-01-01", periods=4,
                                          freq="12h")})

        daily = era5.daily_means(data, pd.Timestamp("2020-01-02"))

        assert daily["day"].values.tolist() == [-1, 0]
        np.testing.assert_allclose(daily["lwa"].values, [2.0, 5.0])

    def test_falwa_weighted_multiplies_by_cosine(self) -> None:
        r'''Every field is multiplied by cos(latitude), attrs kept.'''
        data = xr.Dataset(
            {name: (("day", "latitude"), np.full((2, LATITUDE.size), 2.0),
                    {"units": "m s-1"})
             for name in era5.FIELDS},
            coords={"day": [0, 1], "latitude": LATITUDE})

        out = era5.falwa_weighted(data)

        for name in era5.FIELDS:
            np.testing.assert_allclose(
                out[name].values,
                np.tile(2.0 * np.cos(np.deg2rad(LATITUDE)), (2, 1)))
            assert out[name].dims == ("day", "latitude")
            assert out[name].attrs == {"units": "m s-1"}

    def test_latitude_hovmoller_takes_row_and_orders(self) -> None:
        r'''A grid latitude takes its row; longitudes west to east.'''
        values = np.repeat(LATITUDE[:, None], LONGITUDE.size, axis=1)
        values = values + LONGITUDE[None, :]
        daily = xr.Dataset(
            {"lwa": (("day", "latitude", "longitude"), values[None])},
            coords={"day": [0], "latitude": LATITUDE,
                    "longitude": LONGITUDE})

        line = era5.latitude_hovmoller(daily, 60.0, (-90.0, 120.0))

        np.testing.assert_allclose(line["longitude"].values,
                                   WINDOW_LONGITUDES)
        np.testing.assert_allclose(
            line["lwa"].values[0],
            60.0 + np.array([270.0, 315.0, 0.0, 45.0, 90.0]))
        assert line["lwa"].dims == ("day", "longitude")
        assert float(line["latitude"]) == 60.0

    def test_latitude_hovmoller_interpolates_between_rows(self) -> None:
        r'''A latitude between two rows is linear between them.'''
        values = np.repeat(LATITUDE[:, None] ** 2, LONGITUDE.size, axis=1)
        daily = xr.Dataset(
            {"lwa": (("latitude", "longitude"), values)},
            coords={"latitude": LATITUDE, "longitude": LONGITUDE})

        line = era5.latitude_hovmoller(daily, 50.0, (0.0, 90.0))

        np.testing.assert_allclose(line["lwa"].values,
                                   (2.0 * 45.0 ** 2 + 60.0 ** 2) / 3.0)

    def test_composite_skips_nan_events(self) -> None:
        r'''The event mean skips NaN and counts finite events.'''
        lines = xr.Dataset({"lwa": (("event", "day"),
                                    [[1.0, np.nan], [3.0, 4.0]])})

        out = era5.composite(lines)

        np.testing.assert_allclose(out["lwa"].values, [2.0, 4.0])
        assert out["n_lwa"].values.tolist() == [2, 1]

    def test_plot_hovmoller_draws_two_by_three(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Six panels, three colourbars, field titles and row counts.'''
        rng = np.random.default_rng(SEED)
        data = xr.Dataset(
            {name: (("group", "day", "longitude"),
                    rng.normal(size=(2, 3, 5)))
             for name in era5.FIELDS},
            coords={"group": list(era5.GROUPS), "day": [-1, 0, 1],
                    "longitude": WINDOW_LONGITUDES,
                    "n_events": ("group", [8, 5])})

        figure = era5.plot_hovmoller(data, tmp_path / "h.png", dpi=40)

        assert (tmp_path / "h.png").is_file()
        assert len(figure.axes) == 9
        assert [axis.get_title() for axis in figure.axes[:3]] == [
            era5.FIELD_TITLES[name] for name in era5.FIELDS]
        assert "Non-blocking (n=5)" in figure.axes[3].get_ylabel()

    def test_plot_events_one_figure_per_event(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Every real event gets a figure; padding events get none.'''
        rng = np.random.default_rng(SEED)
        dims = ("group", "event", "day", "longitude")
        stacked = xr.Dataset(
            {name: (dims, rng.normal(size=(2, 2, 3, 5)))
             for name in era5.FIELDS},
            coords={"group": list(era5.GROUPS), "event": [0, 1],
                    "day": [-1, 0, 1], "longitude": WINDOW_LONGITUDES,
                    "day0": (("group", "event"),
                             [["2020-01-11", "2020-01-21"],
                              ["2020-02-06", ""]]),
                    "init": (("group", "event"),
                             [["2020-01-10", "2020-01-20"],
                              ["2020-02-05", ""]]),
                    "n_events": ("group", [2, 1])})

        paths = era5.plot_events(stacked, tmp_path, dpi=40)

        assert [path.name for path in paths] == [
            "blocking_2020-01-11.png", "blocking_2020-01-21.png",
            "non_blocking_2020-02-06.png"]
        assert all(path.is_file() for path in paths)
        assert paths[0].parent == tmp_path / era5.EVENT_SUBDIR

    def test_colour_range_sequential_and_symmetric(self) -> None:
        r'''<A> runs from 0; the other fields are symmetric about 0.'''
        assert era5._colour_range("lwa", np.array([np.nan])) == (0.0, 1.0)
        assert era5._colour_range(
            "zonal_flux", np.array([-2.0, 2.0])) == (-2.0, 2.0)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestEra5HovmollerErrors:
    r'''Error conditions of the stages.'''

    def test_window_times_rejects_negative_half_window(self) -> None:
        r'''A negative half window raises ValueError.'''
        with pytest.raises(ValueError, match="half-window-days"):
            era5.window_times(pd.Timestamp("2020-01-18"), -1)

    def test_resolve_events_rejects_unknown_group(
            self,
            tmp_path: Path,
    ) -> None:
        r'''An unknown group raises ValueError.'''
        with pytest.raises(ValueError, match="Unknown group"):
            era5.resolve_events(tmp_path, "other")

    def test_resolve_events_requires_parameters(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A run without run_parameters.json raises.'''
        with pytest.raises(FileNotFoundError, match="run_parameters"):
            era5.resolve_events(tmp_path, "blocking")

    def test_resolve_events_rejects_other_group_run(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A blocking run read as non-blocking raises ValueError.'''
        run = _create_run(tmp_path, "blocking", BLOCKING_INITS)

        with pytest.raises(ValueError, match="is a blocking run"):
            era5.resolve_events(run, "non_blocking")

    def test_resolve_events_rejects_empty_run(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A run without initial times raises ValueError.'''
        run = _create_run(tmp_path, "blocking", BLOCKING_INITS)
        _set_inits(run, [])

        with pytest.raises(ValueError, match="no initial time"):
            era5.resolve_events(run, "blocking")

    def test_resolve_events_rejects_wrong_onset(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A Day 0 other than the event start raises ValueError.'''
        run = _create_run(tmp_path, "blocking", BLOCKING_INITS,
                          table_lead=2)

        with pytest.raises(ValueError, match="is not the event start"):
            era5.resolve_events(run, "blocking")

    def test_resolve_events_requires_kept_onset_row(
            self,
            tmp_path: Path,
    ) -> None:
        r'''An init without a kept onset row raises ValueError.'''
        run = _create_run(tmp_path, "blocking", BLOCKING_INITS)
        _set_inits(run, ["2020-02-29"])

        with pytest.raises(ValueError, match="has no kept event"):
            era5.resolve_events(run, "blocking")

    def test_resolve_events_requires_event_table(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A blocking run without onset_inits.csv raises.'''
        run = _create_run(tmp_path, "blocking", BLOCKING_INITS)
        (run / era5.ONSET_FILE).unlink()

        with pytest.raises(FileNotFoundError, match="onset_inits"):
            era5.resolve_events(run, "blocking")

    def test_resolve_events_rejects_unmatched_control(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A non-blocking init that is no control_date raises.'''
        run = _create_run(tmp_path, "non_blocking", CONTROL_INITS)
        _set_inits(run, ["2020-02-07"])

        with pytest.raises(ValueError, match="is not a control_date"):
            era5.resolve_events(run, "non_blocking")

    def test_resolve_store_rejects_different_stores(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Runs recording different stores raise ValueError.'''
        dirs = {
            "blocking": _create_run(tmp_path, "blocking", BLOCKING_INITS,
                                    store="a.zarr"),
            "non_blocking": _create_run(tmp_path, "non_blocking",
                                        CONTROL_INITS, store="b.zarr"),
        }

        with pytest.raises(ValueError, match="different stores"):
            era5.resolve_store(dirs)

    def test_read_window_lists_missing_times(self) -> None:
        r'''Times outside the store raise ValueError naming them.'''
        times = pd.date_range("2020-02-29 12:00", periods=4, freq="6h")

        with pytest.raises(ValueError, match="lacks 2 times"):
            era5.read_window(_make_store(), "truth", times)

    def test_read_window_rejects_absent_channel(self) -> None:
        r'''A temperature channel absent from the store raises.'''
        times = pd.date_range("2020-01-02", periods=1, freq="6h")

        with pytest.raises(ValueError, match="not in the store"):
            era5.read_window(_make_store(), "truth", times,
                             "air_temperature")

    def test_event_fields_raises_by_default(self) -> None:
        r'''A failing state raises RuntimeError without skip_failed.'''
        def _terms(*args: object) -> dict:
            raise ValueError("no convergence")

        with pytest.raises(RuntimeError, match="skip-failed"):
            era5.event_fields(_window_fields(1), terms=_terms)

    def test_event_fields_passes_import_error(self) -> None:
        r'''A missing falwa raises ImportError even with skip_failed.'''
        def _terms(*args: object) -> dict:
            raise ImportError("no falwa")

        with pytest.raises(ImportError, match="no falwa"):
            era5.event_fields(_window_fields(1), skip_failed=True,
                              terms=_terms)

    def test_latitude_hovmoller_rejects_bad_window(self) -> None:
        r'''Bad longitudes or an off-grid latitude raise ValueError.'''
        daily = xr.Dataset(
            {"lwa": (("latitude", "longitude"),
                     np.ones((LATITUDE.size, LONGITUDE.size)))},
            coords={"latitude": LATITUDE, "longitude": LONGITUDE})

        with pytest.raises(ValueError, match="Invalid longitudes"):
            era5.latitude_hovmoller(daily, 60.0, (120.0, -90.0))
        with pytest.raises(ValueError, match="No longitude"):
            era5.latitude_hovmoller(daily, 60.0, (100.0, 110.0))
        with pytest.raises(ValueError, match="outside the grid"):
            era5.latitude_hovmoller(daily, 80.0, (-90.0, 120.0))

    def test_main_names_failing_event(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A falwa failure names the group and Day 0 of its event.'''
        _create_runs(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        monkeypatch.setattr(era5.compute_lwa, "falwa_terms",
                            _failing_terms)

        with pytest.raises(RuntimeError,
                           match="blocking event Day 0 2020-01-21"):
            era5.main(_run_args(tmp_path))

    def test_main_rejects_cache_of_other_settings(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A cache made with another kmax asks for --overwrite.'''
        _create_runs(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        era5.main(_run_args(tmp_path))

        with pytest.raises(ValueError, match="--overwrite"):
            era5.main(_run_args(tmp_path, "--kmax", "20"))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestEra5HovmollerEdgeCases:
    r'''Boundary conditions of the stages.'''

    def test_window_times_zero_half_window_is_day0(self) -> None:
        r'''A zero half window keeps the four states of Day 0.'''
        times = era5.window_times(pd.Timestamp("2020-01-18 12:00"), 0)

        assert times.tolist() == list(pd.date_range(
            "2020-01-18", periods=4, freq="6h"))

    def test_is_true_reads_text_and_bool(self) -> None:
        r'''kept cells read as booleans from bools or text.'''
        assert era5._is_true(True) and era5._is_true(" true ")
        assert not era5._is_true("False") and not era5._is_true(0)

    def test_daily_means_all_nan_day_is_nan_quietly(self) -> None:
        r'''A day without finite states is NaN, with no warning.'''
        data = xr.Dataset(
            {"lwa": ("time", [np.nan, np.nan])},
            coords={"time": pd.date_range("2020-01-01", periods=2,
                                          freq="6h")})

        with warnings.catch_warnings():
            warnings.simplefilter("error", category=RuntimeWarning)
            daily = era5.daily_means(data, pd.Timestamp("2020-01-01"))

        assert np.isnan(daily["lwa"].values).all()
