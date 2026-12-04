# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_event_forecast_lead_features.py.

Covers the non-heatwave case table, case selection and the main loop
with the rollout and model loading stubbed out.
'''

# System modules
import pathlib
from types import SimpleNamespace

# External modules
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pytest

# Internal modules
from evaluation.sae import plot_sae_event_forecast_lead_features as events
from evaluation.sae import (
    plot_sae_heatwave_forecast_lead_features as leads,
)


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _DatasetStub:
    r'''Records whether the analysis dataset was closed.'''

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _overlaps(start: pd.Timestamp, events_csv: pathlib.Path) -> bool:
    r'''Whether the 0-7 day window from ``start`` meets any listed event.'''
    end = start + pd.Timedelta(days=7)
    table = pd.read_csv(events_csv)
    return any(
        end >= pd.Timestamp(row["start_date"])
        and start <= pd.Timestamp(row["end_date"])
        for _, row in table.iterrows()
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestEventLeadUnittest:
    r'''Isolated tests for the case table and selection.'''

    def test_cases_are_three_seasonal_dates(self) -> None:
        r'''The table holds winter, spring and autumn 2020 dates.'''
        assert events.EVENTS["start_date"].dt.strftime(
            "%Y-%m-%d"
        ).tolist() == ["2020-01-15", "2020-04-15", "2020-10-15"]
        assert events.EVENTS["event_id"].tolist() == [1, 2, 3]

    def test_forecast_windows_avoid_heatwaves_and_blocking(self) -> None:
        r'''No 0-7 day window overlaps a heatwave or Ural blocking.'''
        for start in events.EVENTS["start_date"]:
            assert not _overlaps(start, leads.heatwave.EVENTS_CSV)
            assert not _overlaps(
                start,
                leads.EVALUATION_DIR / "lime/ural_blocking_events_2020.csv",
            )

    def test_parser_keeps_lead_options_and_region(self) -> None:
        r'''Lead defaults and the European region are inherited.'''
        args = events.build_parser().parse_args([])

        assert args.max_lead_days == 7
        assert (args.lon_min, args.lon_max, args.lat_min, args.lat_max) == (
            -10.0, 60.0, 30.0, 70.0,
        )
        assert args.event_ids is None

    def test_select_events_filters_in_table_order(self) -> None:
        r'''Requested ids are returned in table order; none means all.'''
        assert events.select_events([3, 1])["event_id"].tolist() == [1, 3]
        assert len(events.select_events(None)) == 3


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestEventLeadFunctional:
    r'''Main loop with the model and rollout stubbed.'''

    def test_main_draws_each_case_with_its_title(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Every case is processed with its title, region and output.'''
        dataset = _DatasetStub()
        calls = []

        def _fake_process(
                event: pd.Series,
                args: object,
                extent: tuple,
                *rest: object,
                title: str,
                output_dir: pathlib.Path,
        ) -> list[dict]:
            calls.append((title, extent, output_dir))
            return [{"event_id": int(event["event_id"]), "lead_days": 0}]

        monkeypatch.setattr(events, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(leads, "load_resources", lambda: {
            "dataset": dataset, "state_key": "truth",
            "model": SimpleNamespace(), "sae": None, "mean": None,
            "scale": 1.0, "token_lon": None, "token_lat": None,
        })
        monkeypatch.setattr(leads, "_process_event", _fake_process)

        events.main(["--event-ids", "2", "3"])

        europe = (-10.0, 60.0, 30.0, 70.0)
        assert calls == [
            ("Spring case", europe, tmp_path),
            ("Autumn case", europe, tmp_path),
        ]
        assert dataset.closed
        summary = pd.read_csv(tmp_path / "forecast_lead_max_features.csv")
        assert summary["event_name"].tolist() == [
            "Spring case", "Autumn case",
        ]

    def test_global_main_defaults_to_four_forecast_leads(
            self, tmp_path, monkeypatch,
    ) -> None:
        dataset = _DatasetStub()
        calls = []

        def process(event, args, *rest, **options):
            calls.append((args.lead_days, options["plotter"]))
            return []

        monkeypatch.setattr(events, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(leads, "load_resources", lambda: {
            "dataset": dataset, "state_key": "truth", "model": None,
            "sae": None, "mean": None, "scale": 1.,
            "token_lon": None, "token_lat": None,
        })
        monkeypatch.setattr(leads, "_process_event", process)
        events.main(["--global-map", "--event-ids", "1"])
        assert calls == [([1, 3, 5, 7], events._plot_event_leads)]
        assert dataset.closed

    def test_global_forecasts_and_cache_replot(
            self, tmp_path, monkeypatch,
    ) -> None:
        """Only rank one and forecasts affect the three plotted scales."""
        lon = np.arange(64) * 5.625
        lat = np.linspace(-87.1875, 87.1875, 32)
        days = [1, 3, 5, 7]
        valid = np.array(["2020-01-16", "2020-01-18", "2020-01-20",
                          "2020-01-22"], dtype="datetime64[ns]")
        shape = (4, 64, 32)
        base = np.broadcast_to(np.linspace(0., .6, 32), shape).copy()
        feature_maps = np.stack([base, base + 1000.])
        fields = {
            "t2m_forecast": base * 100. - 30.,
            "z500_forecast": 5000. + base * 1000.,
            "t2m_truth": np.full(shape, 10000.),
            "z500_truth": np.full(shape, 10000.),
        }
        args = events.build_parser().parse_args(["--global-dpi", "30"])
        output = tmp_path / "case_global.png"
        fig = events.plot_global_forecasts(
            events.EVENTS.iloc[0], days, valid, feature_maps, fields,
            lon, lat, args, output, "Winter case",
            [[5] * 4, [9] * 4],
        )
        maps = [axis for axis in fig.axes if axis.get_title(loc="left")]
        bars = [axis._colorbar for axis in fig.axes
                if hasattr(axis, "_colorbar")]
        assert len(maps) == 12 and len(bars) == 3
        assert [bar.cmap.name for bar in bars] == [
            "YlGnBu", "RdBu_r", "cividis",
        ]
        assert bars[0].vmax == pytest.approx(.6)
        assert bars[1].vmax < 100. and bars[2].vmax < 7000.
        assert all(obj.get_gid() != "zero_activation"
                   for axis in maps for obj in axis.collections)
        assert [axis.get_title(loc="left") for axis in maps[:4]] == [
            "(a) Lead 1 d", "(b) Lead 3 d", "(c) Lead 5 d", "(d) Lead 7 d",
        ]
        cache = output.with_suffix(".npz")
        with np.load(cache, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["feature_maps"], base)
            np.testing.assert_array_equal(data["t2m_forecast"], fields["t2m_forecast"])
            np.testing.assert_array_equal(data["z500_forecast"], fields["z500_forecast"])
            assert data["feature_ids"].tolist() == [5] * 4
        original = cache.read_bytes()
        plt.close(fig)

        def no_model():
            raise AssertionError("Replot must not load a forecast model")

        monkeypatch.setattr(leads, "load_resources", no_model)
        events.main(["--replot-dir", str(tmp_path), "--output-dir",
                     str(tmp_path / "redrawn"), "--global-dpi", "30"])
        expected = leads._output_path(
            events.EVENTS.iloc[0], days, True, tmp_path / "redrawn",
        )
        assert expected.is_file()
        assert cache.read_bytes() == original


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestEventLeadErrors:
    r'''Error condition tests.'''

    def test_select_events_rejects_unknown_id(self) -> None:
        r'''An id outside the table raises ValueError.'''
        with pytest.raises(ValueError, match="Unknown event id"):
            events.select_events([4])
