# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_european_blocking_z500_composites.py.

Covers the TM day labels with runs, events and record edges, the
cropping of padded records, the weighted composites, the token region,
the SAE encoding passes, the day assignment, the end-to-end day-level
comparison with its files and figures, and the argument checks.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import plot_european_blocking_z500_composites as comp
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

def _make_z500(
        blocked_days: list[int],
        n_days: int = 6,
        start: str = "2020-07-01",
) -> xr.DataArray:
    r'''Daily Z500 on the 64 x 32 grid, blocked at 10-35 E on some days.

    Z500 falls 12 gpm per degree poleward (no reversal); a 600 gpm high
    centred at 60 N reverses the southern gradient and steepens the
    northern one on the blocked days.
    '''
    latitude = np.linspace(-87.1875, 87.1875, 32)
    longitude = np.arange(64) * 5.625
    base = 5900.0 - 12.0 * latitude[:, None] + 0.0 * longitude[None, :]
    high = 600.0 * np.exp(-((latitude[:, None] - 60.0) / 10.0) ** 2)
    sector = (longitude >= 10.0) & (longitude <= 35.0)
    values = np.repeat(base[None], n_days, axis=0)
    for day in blocked_days:
        values[day] += high * sector[None, :]
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range(start, periods=n_days),
            "latitude": latitude,
            "longitude": longitude,
        },
        name="z500",
    )


def _make_composites() -> xr.Dataset:
    r'''Composites of a synthetic record blocked on days 0 and 1.'''
    z500 = _make_z500([0, 1])
    days = comp.classify_days(comp.detect_blocking(z500))
    return comp.composite_days(z500, days)


def _make_args(tmp_path: pathlib.Path, *extra: str) -> argparse.Namespace:
    r'''Parsed defaults with small resampling and figures.'''
    args = comp.build_parser().parse_args([
        "--output-dir", str(tmp_path), "--n-bootstrap", "20",
        "--top-n", "3", "--map-features", "2",
        "--min-candidate-units", "1", "--dpi", "30", *extra,
    ])
    return args


def _make_activity() -> dict:
    r'''Ten days, two blocking events, four features, 512 tokens.

    Days 1-3 form event 1 and days 6-7 event 2.  Feature 0 fires on
    blocking days, feature 1 on non-blocking days, feature 2 always and
    feature 3 never; feature 0 covers 2 tokens, the others 1.
    '''
    groups = np.array(["non_blocking"] * 10, dtype=object)
    groups[[1, 2, 3, 6, 7]] = "blocking"
    events = np.zeros(10, dtype=np.int64)
    events[[1, 2, 3]] = 1
    events[[6, 7]] = 2
    days = pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=10),
        "group": groups,
        "blocking_event_id": events,
    })
    stamps = (
        np.datetime64("2020-01-01T00", "h")
        + np.arange(40) * np.timedelta64(6, "h")
    )
    blocking = np.repeat(groups == "blocking", 4)
    counts = np.zeros((40, 4), dtype=np.int16)
    counts[blocking, 0] = 2
    counts[~blocking, 1] = 1
    counts[:, 2] = 1
    sums = counts.astype(np.float32) * 0.5
    token_values = np.zeros((40, 512, 2), dtype=np.float32)
    token_values[blocking, :2, 0] = 0.5
    token_values[~blocking, 5, 1] = 0.25
    return {"days": days, "stamps": stamps, "counts": counts,
            "sums": sums, "token_values": token_values}


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBlockingCompositesFunctional:
    r'''End-to-end runs on synthetic data.'''

    @pytest.mark.parametrize(
        "region, field",
        [(None, "anomaly"), ((0.0, 60.0, 30.0, 85.0), "z500")],
    )
    def test_plot_composites_writes_png(
            self,
            tmp_path: pathlib.Path,
            region: tuple | None,
            field: str,
    ) -> None:
        r'''Global and regional maps are written.'''
        path = tmp_path / "map.png"

        figure = comp.plot_composites(
            _make_composites(), field, "title", path, region,
            (0.0, 60.0, 35.0, 85.0), dpi=30,
        )

        assert path.exists()
        plt.close(figure)

    def test_plot_composites_title_close_to_panel_titles(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The title sits less than 0.4 in above the panel titles.'''
        figure = comp.plot_composites(
            _make_composites(), "anomaly", "first line\nsecond line",
            tmp_path / "map.png", dpi=30,
        )

        renderer = figure.canvas.get_renderer()
        maps = figure.axes[0::2]
        heading = figure.texts[-1].get_window_extent(renderer)
        panel_top = max(
            axis.title.get_window_extent(renderer).y1 for axis in maps
        )
        gap_in = (heading.y0 - panel_top) / figure.dpi
        assert 0.0 < gap_in < 0.4
        assert [axis.title.get_fontsize() for axis in maps] == [
            comp.COMPOSITE_HEADER_FONT_SIZE,
        ] * 3
        assert figure.texts[-1].get_fontsize() == (
            comp.COMPOSITE_TITLE_FONT_SIZE
        )
        plt.close(figure)

    def test_plot_composites_adds_full_field_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The full Z500 is drawn as a top row above the anomaly.'''
        composites = _make_composites()
        anomaly = composites - composites.mean()
        anomaly.attrs = composites.attrs

        figure = comp.plot_composites(
            anomaly, "anomaly", "title", tmp_path / "map.png", dpi=30,
            full=composites,
        )

        maps, bars = figure.axes[0::2], figure.axes[1::2]
        assert [axis.get_title()[:3] for axis in maps] == [
            "(a)", "(b)", "(c)", "(d)", "(e)", "(f)",
        ]
        assert [bar.get_xlabel() for bar in bars] == [
            "Z500 [gpm]", "Z500 [gpm]", "Difference [gpm]",
            "Z500 anomaly [gpm]", "Z500 anomaly [gpm]", "Difference [gpm]",
        ]
        assert bars[0].get_position().y0 > maps[3].get_position().y1
        assert (tmp_path / "map.png").exists()
        plt.close(figure)

    def test_plot_composites_shrinks_wide_title(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A title wider than the row of maps is shrunk to fit it.'''
        figure = comp.plot_composites(
            _make_composites(), "anomaly", "word " * 100,
            tmp_path / "map.png", dpi=30,
        )

        renderer = figure.canvas.get_renderer()
        first, last = figure.axes[0], figure.axes[-2]
        row = (
            last.get_window_extent(renderer).x1
            - first.get_window_extent(renderer).x0
        )
        heading = figure.texts[-1]
        assert heading.get_fontsize() < comp.COMPOSITE_TITLE_FONT_SIZE
        assert heading.get_window_extent(renderer).width <= row + 1.0
        plt.close(figure)

    @pytest.mark.parametrize("field", ["anomaly", "z500"])
    def test_plot_z500_feature_panels_layout(
            self,
            tmp_path: pathlib.Path,
            field: str,
    ) -> None:
        r'''3 x 6 maps, bars as tall as the maps, vertical row labels.'''
        lon, lat = token_coordinates(degrees=True)
        rng = np.random.default_rng(seed=19921225)
        frequency = {
            "blocking": rng.uniform(size=(512, 5)),
            "non_blocking": rng.uniform(size=(512, 5)),
        }
        frequency["difference"] = (
            frequency["blocking"] - frequency["non_blocking"]
        )
        path = tmp_path / "panels.png"

        figure = comp.plot_z500_feature_panels(
            _make_composites(), frequency, [1, 2, 3, 4, 5], lon, lat,
            "title\nsecond line", path, (-40.0, 90.0, 20.0, 88.0),
            (0.0, 60.0, 35.0, 85.0), field, dpi=30,
        )

        maps, bars = figure.axes[:-6], figure.axes[-6:]
        map_heights = {round(axis.get_position().height, 6) for axis in maps}
        bar_heights = {round(axis.get_position().height, 6) for axis in bars}
        labels = figure.texts
        assert len(figure.axes) == 18 + 6
        assert map_heights == bar_heights and len(map_heights) == 1
        assert [text.get_text() for text in labels] == [
            "Blocking", "Non-blocking", "Difference",
        ]
        assert all(text.get_rotation() == 90 for text in labels)
        assert all(text.get_fontweight() == "bold" for text in labels)
        assert all(bar.get_ylabel() == "" for bar in bars)
        renderer = figure.canvas.get_renderer()
        map_height = figure.axes[0].get_window_extent(renderer).height
        assert all(
            text.get_window_extent(renderer).height <= map_height
            for text in labels
        )
        assert all(text.get_fontsize() >= 24 for text in labels)
        assert [axis.get_title() for axis in maps[:6]][1:] == [
            "#1", "#2", "#3", "#4", "#5",
        ]
        assert path.exists()
        plt.close(figure)

    def test_panel_ticks_are_interior(self) -> None:
        r'''Round interior ticks, none on the map edge.'''
        assert comp._panel_ticks(-40.0, 90.0) == [0.0, 40.0, 80.0]
        assert comp._panel_ticks(20.0, 88.0) == [40.0, 60.0, 80.0]

    def test_run_feature_comparison_writes_tables(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Comparison, candidates, daily metrics and figures are saved.'''
        data = _make_activity()
        args = _make_args(tmp_path)

        context = comp.run_feature_comparison(
            args, "region", np.ones(512, bool), (0.0, 60.0, 35.0, 85.0),
            data["counts"], data["sums"], data["stamps"], data["days"],
            tmp_path / "sae",
        )

        table = pd.read_csv(tmp_path / "sae" / "feature_comparison.csv")
        assert sorted(table["subset"].unique()) == [
            "00UTC", "06UTC", "12UTC", "18UTC", "daily",
        ]
        daily = table[table["subset"] == "daily"].set_index("feature")
        assert daily.loc[0, "p_diff"] == pytest.approx(1.0)
        assert daily.loc[1, "p_diff"] == pytest.approx(-1.0)
        assert daily.loc[2, "p_diff"] == pytest.approx(0.0)
        assert daily.loc[0, "n_events_active"] == 2
        assert daily.loc[3, "p_blocking"] == 0.0
        candidates = pd.read_csv(tmp_path / "sae" / "candidates.csv")
        assert candidates["feature"].tolist() == [0, 1]
        assert candidates["preference"].tolist() == [
            "blocking", "non_blocking",
        ]
        metrics = np.load(tmp_path / "sae" / "daily_feature_metrics.npz")
        assert metrics["active"].shape == (10, 4)
        assert context["metadata"]["n_blocking_events"] == 2
        assert context["metadata"]["inference"] is False
        assert "exploratory" in context["metadata"]["status"]
        for name in ("proportion_scatter", "candidate_proportions",
                     "candidate_intensity"):
            assert (tmp_path / "sae" / f"{name}.png").exists()

    def test_run_feature_comparison_ranks_by_intensity(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The zero-excluding intensity ranking is recorded and drawn.

        Feature 2 fires on one token at every snapshot, twice as
        strongly on blocking days: its mean without zeros prefers
        blocking.  Features 0 and 1 fire in one group only, have no
        such mean in the other and are no candidates.
        '''
        data = _make_activity()
        blocking = np.repeat(data["days"]["group"].to_numpy()
                             == "blocking", 4)
        data["sums"][blocking, 2] = 1.0
        args = _make_args(tmp_path, "--rank-by", "intensity")

        context = comp.run_feature_comparison(
            args, "region", np.ones(512, bool), None, data["counts"],
            data["sums"], data["stamps"], data["days"], tmp_path / "sae",
        )

        candidates = pd.read_csv(tmp_path / "sae" / "candidates.csv")
        table = pd.read_csv(tmp_path / "sae" / "feature_comparison.csv")
        daily = table[table["subset"] == "daily"].set_index("feature")
        assert candidates["feature"].tolist() == [2]
        assert daily.loc[2, "nonzero_intensity_blocking"] == (
            pytest.approx(1.0)
        )
        assert daily.loc[2, "nonzero_intensity_non_blocking"] == (
            pytest.approx(0.5)
        )
        assert context["metadata"]["rank_by"] == "intensity"
        assert "ranked by intensity" in context["caption"]
        assert (tmp_path / "sae" / "proportion_scatter.png").exists()

    def test_run_feature_comparison_ranks_by_sum(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The token-summed ranking is not divided by the tokens.'''
        data = _make_activity()
        args = _make_args(tmp_path, "--rank-by", "sum")

        comp.run_feature_comparison(
            args, "region", np.ones(512, bool), None, data["counts"],
            data["sums"], data["stamps"], data["days"], tmp_path / "sae",
        )

        candidates = pd.read_csv(tmp_path / "sae" / "candidates.csv")
        table = pd.read_csv(tmp_path / "sae" / "feature_comparison.csv")
        daily = table[table["subset"] == "daily"].set_index("feature")
        assert candidates["feature"].tolist() == [0, 1]
        assert daily.loc[0, "region_sum_blocking"] == pytest.approx(1.0)
        assert daily.loc[0, "region_sum_diff"] == pytest.approx(1.0)
        assert daily.loc[1, "region_sum_diff"] == pytest.approx(-0.5)

    def test_run_feature_comparison_ranks_with_zeros(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The zero-including ranking keeps one-group features.'''
        data = _make_activity()
        args = _make_args(tmp_path, "--rank-by", "intensity_with_zeros")

        comp.run_feature_comparison(
            args, "region", np.ones(512, bool), None, data["counts"],
            data["sums"], data["stamps"], data["days"], tmp_path / "sae",
        )

        candidates = pd.read_csv(tmp_path / "sae" / "candidates.csv")
        assert candidates["feature"].tolist() == [0, 1]

    def test_feature_maps_and_series_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Token frequency and intensity maps and series are saved.'''
        data = _make_activity()
        args = _make_args(tmp_path)
        context = comp.run_feature_comparison(
            args, "region", np.ones(512, bool), None, data["counts"],
            data["sums"], data["stamps"], data["days"], tmp_path / "sae",
        )
        lon, lat = token_coordinates(degrees=True)

        comp._draw_feature_maps(
            args, context, [0, 1], data["token_values"], data["stamps"],
            lon, lat, data["days"],
        )

        frequency = np.load(tmp_path / "sae" / "token_frequency.npz")
        np.testing.assert_allclose(frequency["blocking"][:2, 0], 1.0)
        np.testing.assert_allclose(frequency["non_blocking"][5, 1], 1.0)
        intensity = np.load(tmp_path / "sae" / "token_intensity.npz")
        np.testing.assert_allclose(intensity["blocking"][:2, 0], 0.5)
        np.testing.assert_allclose(intensity["non_blocking"][5, 1], 0.25)
        np.testing.assert_allclose(intensity["difference"][5, 1], -0.25)
        conditional = np.load(
            tmp_path / "sae" / "token_conditional_intensity.npz",
        )
        np.testing.assert_allclose(conditional["blocking"][:2, 0], 0.5)
        assert np.isnan(conditional["non_blocking"][0, 0])
        assert conditional["n_active_days_blocking"][0, 0] == 5
        for name in ("token_frequency_blocking",
                     "token_frequency_non_blocking",
                     "token_intensity_blocking",
                     "token_intensity_non_blocking",
                     "token_conditional_intensity_blocking",
                     "token_conditional_intensity_non_blocking",
                     "event_timeseries"):
            assert (tmp_path / "sae" / f"{name}.png").exists()

    def test_main_skip_sae_writes_days_and_parameters(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without SAE, days, composites and parameters are written.'''
        z500 = _make_z500([0, 1, 2, 5, 6, 7], n_days=10,
                          start="2019-12-30")
        z500.attrs = {"units": "gpm", "source_units": "gpm"}
        monkeypatch.setattr(comp.blocking, "load_z500",
                            lambda *args, **kwargs: z500)

        comp.main([
            "--skip-sae", "--field", "z500", "--min-event-days", "3",
            "--start-date", "2020-01-01T00", "--end-date",
            "2020-01-06T18", "--output-dir", str(tmp_path),
            "--dpi", "30",
        ])

        run_dir = tmp_path / "z500_event3d_allmonths"
        days = pd.read_csv(run_dir / "days.csv")
        assert days["time"].iloc[0].startswith("2020-01-01")
        assert days["group"].iloc[0] == "blocking"
        assert days["run_length"].iloc[0] == 3
        parameters = json.loads(
            (run_dir / "run_parameters.json").read_text()
        )
        assert parameters["n_blocking_events"] == 2
        assert (run_dir / "composites.nc").exists()
        assert (run_dir / "z500_global.png").exists()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBlockingCompositesUnittest:
    r'''Isolated tests of labels, composites, masks and encoders.'''

    def test_detect_blocking_flags_blocked_days(self) -> None:
        r'''Only the days with the 60 N high are blocking days.'''
        days = comp.detect_blocking(_make_z500([0, 1, 4]))

        assert days["european_blocking_day"].values.tolist() == [
            True, True, False, False, True, False,
        ]

    def test_classify_days_runs_and_reasons(self) -> None:
        r'''Short runs inside and at the edge are told apart.'''
        days = comp.classify_days(
            comp.detect_blocking(_make_z500([0, 1, 4])), min_event_days=2,
        )

        assert days["group"].tolist() == [
            "blocking", "blocking", "non_blocking", "non_blocking",
            "excluded", "non_blocking",
        ]
        assert days["exclusion_reason"].tolist()[4] == "short_run"
        assert days["blocking_event_id"].tolist() == [1, 1, 0, 0, 0, 0]
        assert days["run_length"].tolist() == [2, 2, 0, 0, 1, 0]
        assert days["run_touches_record_edge"].tolist()[:2] == [True, True]

    def test_classify_days_edge_truncated_run(self) -> None:
        r'''A short run at the record edge cannot be judged.'''
        days = comp.classify_days(
            comp.detect_blocking(_make_z500([4, 5])), min_event_days=3,
        )

        assert days["group"].tolist()[4:] == ["excluded", "excluded"]
        assert days["exclusion_reason"].tolist()[4:] == [
            "edge_truncated_run", "edge_truncated_run",
        ]

    def test_classify_days_keeps_selected_months(self) -> None:
        r'''Days outside --months are excluded with their reason.'''
        z500 = _make_z500([0], n_days=3)
        z500 = z500.assign_coords(
            time=pd.to_datetime(["2020-06-30", "2020-07-01", "2020-08-01"]),
        )

        days = comp.classify_days(comp.detect_blocking(z500), months=[7])

        assert days["group"].tolist() == [
            "excluded", "non_blocking", "excluded",
        ]
        assert days["exclusion_reason"].tolist()[0] == "month"

    def test_crop_keeps_events_crossing_the_period(self) -> None:
        r'''Padding keeps an event that starts before the period.'''
        padded = _make_z500([1, 2, 3, 4, 5], n_days=8, start="2019-12-29")
        labelled = comp.classify_days(
            comp.detect_blocking(padded), min_event_days=5,
        )
        cut_first = comp.classify_days(
            comp.detect_blocking(padded.isel(time=slice(3, None))),
            min_event_days=5,
        )

        days = comp.crop_days(labelled, "2020-01-01T00", "2020-01-05T18")

        assert days["time"].iloc[0] == pd.Timestamp("2020-01-01")
        assert days["group"].tolist()[:3] == ["blocking"] * 3
        assert days["run_length"].tolist()[:3] == [5, 5, 5]
        assert days["run_start"].iloc[0] == pd.Timestamp("2019-12-30")
        assert cut_first["group"].tolist()[:3] == ["excluded"] * 3

    def test_composite_days_weights(self) -> None:
        r'''Weights change the mean; zero weight drops a day.'''
        field = xr.DataArray(
            np.array([0.0, 2.0, 4.0, 8.0]).reshape(4, 1, 1),
            dims=("time", "latitude", "longitude"),
            coords={"time": pd.date_range("2020-01-01", periods=4)},
        )
        days = pd.DataFrame({
            "time": field["time"].values,
            "group": ["blocking", "blocking", "non_blocking",
                      "non_blocking"],
        })

        composites = comp.composite_days(
            field, days, np.array([1.0, 3.0, 1.0, 0.0]),
        )

        assert composites["blocking"].item() == pytest.approx(1.5)
        assert composites["non_blocking"].item() == pytest.approx(4.0)
        assert composites.attrs["n_non_blocking"] == 1

    def test_default_token_region_holds_thirty_tokens(self) -> None:
        r'''The TM sector covers 6 x 5 tokens of the model grid.'''
        lon, lat = token_coordinates(degrees=True)

        mask = comp.token_region_mask(lon, lat, comp.DEFAULT_TOKEN_REGION)

        assert int(mask.sum()) == 30
        assert lon[mask].max() < 60.0
        assert lat[mask].min() > 35.0

    def test_token_region_mask_wraps_longitudes(self) -> None:
        r'''A box across 0 E keeps tokens on both sides of it.'''
        mask = comp.token_region_mask(
            np.array([5.0, 70.0, 355.0, 5.0]),
            np.array([60.0, 60.0, 60.0, 20.0]),
            (-10.0, 60.0, 35.0, 85.0),
        )

        assert mask.tolist() == [True, False, True, False]

    def test_encode_region_activity_counts_and_sums(self) -> None:
        r'''Counts above threshold and sums per mask, one pass.'''
        cache = np.zeros((2, 3, 3), dtype=np.float32)
        cache[0, :, 0] = [1.0, 0.2, 4.0]
        cache[1, 1, 2] = 3.0
        masks = {"region": np.array([True, False, True]),
                 "global": np.ones(3, bool)}

        counts, sums, lowest = comp.encode_region_activity(
            _IdentitySAEStub(), cache, "cpu", 1, masks, 0.5,
        )

        assert counts["region"].tolist() == [[2, 0, 0], [0, 0, 0]]
        assert counts["global"].tolist() == [[2, 0, 0], [0, 0, 1]]
        np.testing.assert_allclose(sums["global"][0], [5.2, 0.0, 0.0])
        assert counts["region"].dtype == np.int16
        assert lowest == 0.0

    def test_encode_token_values_selects_features(self) -> None:
        r'''Token activations of the requested features only.'''
        cache = np.zeros((1, 2, 3), dtype=np.float32)
        cache[0, 1, 2] = 1.5

        values = comp.encode_token_values(
            _IdentitySAEStub(), cache, "cpu", 1, [2, 0],
        )

        assert values.shape == (1, 2, 2)
        assert values.dtype == np.float32
        assert values[0, :, 0].tolist() == [0.0, 1.5]
        assert not values[0, :, 1].any()

    def test_day_assignment_marks_missing_days(self) -> None:
        r'''Days absent from the table are excluded.'''
        days = pd.DataFrame({
            "time": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "group": ["blocking", "non_blocking"],
            "blocking_event_id": [3, 0],
        })

        groups, events = comp.day_assignment(
            pd.to_datetime(["2020-01-01", "2020-01-03"]), days,
        )

        assert groups.tolist() == ["blocking", "excluded"]
        assert events.tolist() == [3, 0]

    def test_file_tags(self) -> None:
        r'''Tags name the field, run length, months and season control.'''
        args = argparse.Namespace(field="anomaly", min_event_days=5,
                                  months=None, season_adjust="month")

        assert comp._file_tag(args) == (
            "z500_anomaly_event5d_allmonths_monthadjusted"
        )
        assert comp._region_tag((0.0, 60.0, 35.0, 85.0)) == (
            "0-60E_35-85N"
        )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBlockingCompositesErrors:
    r'''Invalid settings and empty groups are refused.'''

    @pytest.mark.parametrize(
        "min_event_days, months, match",
        [(0, None, "min-event-days"), (1, [13], "Months")],
    )
    def test_classify_days_raises_on_bad_grouping(
            self,
            min_event_days: int,
            months: list[int] | None,
            match: str,
    ) -> None:
        r'''Run length and months are checked.'''
        days = comp.detect_blocking(_make_z500([0]))

        with pytest.raises(ValueError, match=match):
            comp.classify_days(days, min_event_days, months)

    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"hours": [3]}, "--hours"),
            ({"hours": [0, 0]}, "repeat"),
            ({"min_active_hours": 5}, "min-active-hours"),
            ({"min_active_tokens": 0}, "min-active-tokens"),
            ({"activation_threshold": -1.0}, "activation-threshold"),
            ({"token_region": [60.0, 0.0, 35.0, 85.0]}, "token-region"),
            ({"top_n": 0}, "top-n"),
            ({"block_days": 0}, "block-days"),
            ({"ci_level": 1.0}, "ci-level"),
        ],
    )
    def test_validate_sae_args_rejects_bad_settings(
            self,
            tmp_path: pathlib.Path,
            changes: dict,
            match: str,
    ) -> None:
        r'''Hours, thresholds, region and resampling are checked.'''
        args = _make_args(tmp_path)
        for name, value in changes.items():
            setattr(args, name, value)

        with pytest.raises(ValueError, match=match):
            comp._validate_sae_args(args)

    def test_run_feature_comparison_rejects_large_token_minimum(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The token minimum cannot exceed the tokens of the mask.'''
        data = _make_activity()
        args = _make_args(tmp_path, "--min-active-tokens", "3")

        with pytest.raises(ValueError, match="exceeds"):
            comp.run_feature_comparison(
                args, "region", np.array([True, True] + [False] * 510),
                None, data["counts"], data["sums"], data["stamps"],
                data["days"], tmp_path,
            )

    def test_token_region_mask_raises_on_bad_region(self) -> None:
        r'''Empty or inverted token regions are refused.'''
        with pytest.raises(ValueError, match="no extent"):
            comp.token_region_mask(
                np.array([5.0]), np.array([60.0]), (60.0, 0.0, 35.0, 85.0),
            )
        with pytest.raises(ValueError, match="no token"):
            comp.token_region_mask(
                np.array([5.0]), np.array([60.0]),
                (100.0, 120.0, 35.0, 85.0),
            )

    def test_encoders_raise_on_bad_inputs(self) -> None:
        r'''Empty masks and feature lists are refused.'''
        cache = np.zeros((1, 3, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="must select"):
            comp.encode_region_activity(
                _IdentitySAEStub(), cache, "cpu", 1,
                {"region": np.zeros(3, bool)},
            )
        with pytest.raises(ValueError, match="features"):
            comp.encode_token_values(
                _IdentitySAEStub(), cache, "cpu", 1, [],
            )

    def test_composite_days_raises(self) -> None:
        r'''Missing groups and other times are refused.'''
        z500 = _make_z500([])
        days = comp.classify_days(comp.detect_blocking(z500))

        with pytest.raises(ValueError, match="No blocking day"):
            comp.composite_days(z500, days)
        with pytest.raises(ValueError, match="other times"):
            comp.composite_days(z500.isel(time=slice(1, None)), days)

    def test_plot_composites_raises_on_bad_inputs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Unknown fields and empty regions are refused.'''
        composites = _make_composites()

        with pytest.raises(ValueError, match="field"):
            comp.plot_composites(composites, "t850", "t",
                                 tmp_path / "a.png")
        with pytest.raises(ValueError, match="extent"):
            comp.plot_composites(composites, "z500", "t",
                                 tmp_path / "b.png", (60.0, 0.0, 30.0, 85.0))
