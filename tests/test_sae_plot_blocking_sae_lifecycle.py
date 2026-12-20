# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_blocking_sae_lifecycle.py.

Covers the feature selections, the control anchors, the lifecycle
composites with their event bootstrap, the onset Z500 days and
composites, every figure function and an end-to-end run on the outputs
of analyze_blocking_sae_lifecycle for a synthetic study, with and
without validation, and with a synthetic Z500 and climatology.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_blocking_sae_lifecycle as study
from evaluation.sae import plot_blocking_sae_lifecycle as figures
from tests.test_sae_analyze_blocking_sae_lifecycle import _create_study


# Z500 of the study years on a 4 x 8 grid; its anomaly is a tenth of
# the day index.
Z500_START = "2000-01-01"
Z500_END = "2009-12-31"
Z500_LATITUDE = np.array([-60.0, -20.0, 30.0, 70.0])
Z500_LONGITUDE = np.arange(8) * 45.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_z500_field() -> np.ndarray:
    r'''Climatological Z500 of every day, ``(latitude, longitude)``.'''
    return (5500.0 + 0.5 * Z500_LATITUDE[:, None]
            + 0.0 * Z500_LONGITUDE[None, :])


def _create_z500(
        directory: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    r'''Daily Z500 of the study and its day-of-year climatology.'''
    directory.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(Z500_START, Z500_END)
    field = _make_z500_field()
    coords = {"latitude": Z500_LATITUDE, "longitude": Z500_LONGITUDE}
    xr.DataArray(
        field[None] + 0.1 * np.arange(days.size)[:, None, None],
        dims=("time", "latitude", "longitude"), name="z500",
        coords={"time": days, **coords},
    ).to_netcdf(directory / "z500.nc")
    xr.DataArray(
        np.repeat(field[None], 366, axis=0), name="z500",
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367), **coords},
    ).to_netcdf(directory / "climatology.nc")
    return directory / "z500.nc", directory / "climatology.nc"


def _make_z500_fields(n_days: int = 3) -> dict[str, np.ndarray]:
    r'''Onset Z500 composites of both groups from Day -1 on.'''
    rng = np.random.default_rng(seed=19921225)
    fields = {"relative_day": np.arange(n_days) - 1}
    shape = (n_days, Z500_LATITUDE.size, Z500_LONGITUDE.size)
    for group in figures.Z500_GROUPS:
        anomaly = 50.0 * rng.normal(size=shape).astype(np.float32)
        fields[f"{group}_anomaly"] = anomaly
        fields[f"{group}_full"] = _make_z500_field()[None] + anomaly
        fields[f"{group}_n_events"] = np.full(n_days, 5)
    return fields


def _run_analysis(
        tmp_path: pathlib.Path,
        *extra: str,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    r'''Synthetic study, its analysis run and its metrics file.'''
    lifecycle_dir, metrics = _create_study(tmp_path / "study")
    run_dir = study.main([
        "--lifecycle-dir", str(lifecycle_dir),
        "--sae-metrics", str(metrics), "--n-permutations", "1000",
        "--refine-permutations", "0", "--n-bootstrap", "100",
        "--n-null", "100", "--top-k", "3",
        "--output-dir", str(tmp_path / "analysis"), *extra,
    ])
    return lifecycle_dir, metrics, run_dir


def _make_statistics() -> pd.DataFrame:
    r'''Discovery and validation statistics of four features, one set.'''
    rows = []
    for subset, scale in (("discovery", 1.0), ("validation", 0.8)):
        rows.append(pd.DataFrame({
            "set": "lead1", "subset": subset, "feature": [0, 1, 2, 3],
            "tested": [True, True, True, False],
            "effect_size": [2.0, 1.0, -1.5, np.nan],
            "mean_diff": scale * np.array([0.4, 0.1, -0.3, 0.0]),
            "diff_ci_lo": [0.2, -0.1, -0.5, np.nan],
            "diff_ci_hi": [0.6, 0.3, -0.1, np.nan],
            "q_value": [0.01, 0.4, 0.02, np.nan],
        }))
    return pd.concat(rows, ignore_index=True)


def _make_candidates() -> pd.DataFrame:
    r'''One positive and one negative candidate of lead 1.'''
    return pd.DataFrame({
        "set": ["lead1", "lead1"], "feature": [0, 2],
        "direction": ["positive", "negative"], "rank": [1, 1],
        "effect_size": [2.0, -1.5],
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestLifecycleFiguresFunctional:
    r'''End-to-end drawing of an analysis run.'''

    def test_main_draws_every_statistical_figure(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''main writes the five figures and the selected features.'''
        lifecycle_dir, metrics, analysis_dir = _run_analysis(tmp_path)

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir),
            "--lifecycle-dir", str(lifecycle_dir),
            "--sae-metrics", str(metrics), "--n-bootstrap", "50",
            "--formats", "png", "--output-dir", str(tmp_path / "figs"),
        ])

        for stem in ("onset_feature_comparison",
                     "maintenance_feature_comparison",
                     "event_similarity_discovery", "onset_vs_maintenance",
                     "feature_lifecycle_timeseries"):
            assert (run_dir / f"{stem}.png").is_file()
        selected = pd.read_csv(run_dir / "selected_features.csv")
        series = selected[selected["figure"] == "timeseries"]
        assert {0, 1, 2}.issubset(set(series["feature"]))
        with np.load(run_dir / "feature_lifecycle_timeseries.npz") as data:
            assert data["event_mean"].shape == (15, len(series))

    def test_main_maintenance_stage_draws_maintenance_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--stage maintenance writes the maintenance figures only.'''
        lifecycle_dir, metrics, analysis_dir = _run_analysis(tmp_path)

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir),
            "--lifecycle-dir", str(lifecycle_dir),
            "--sae-metrics", str(metrics), "--n-bootstrap", "50",
            "--stage", "maintenance", "--formats", "png",
            "--output-dir", str(tmp_path / "figs"),
        ])

        assert run_dir.name == "maintenance"
        for stem in ("maintenance_feature_comparison",
                     "event_similarity_maintenance",
                     "maintenance_replication",
                     "feature_lifecycle_timeseries"):
            assert (run_dir / f"{stem}.png").is_file()
        assert not (run_dir / "onset_feature_comparison.png").exists()
        assert not (run_dir / "onset_vs_maintenance.png").exists()
        selected = pd.read_csv(run_dir / "selected_features.csv")
        series = selected[selected["figure"] == "timeseries"]
        assert {1, 2, 3} <= set(series["feature"])
        assert set(series["direction"]) == {"positive", "negative"}

    def test_main_without_lifecycle_skips_timeseries(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Without the lifecycle inputs only the time series is skipped.'''
        _, _, analysis_dir = _run_analysis(tmp_path)

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir), "--formats", "png",
            "--output-dir", str(tmp_path / "figs"),
        ])

        assert (run_dir / "onset_vs_maintenance.png").is_file()
        assert not (run_dir / "feature_lifecycle_timeseries.png").exists()
        assert "time series skipped" in capsys.readouterr().out

    def test_main_onset_leads_limit_the_onset_comparison(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--onset-leads 1 compares lead 1 alone, beside maintenance.'''
        _, _, analysis_dir = _run_analysis(tmp_path)

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir), "--onset-leads", "1",
            "--formats", "png", "--output-dir", str(tmp_path / "figs"),
        ])

        assert (run_dir / "onset_feature_comparison.png").is_file()
        selected = pd.read_csv(run_dir / "selected_features.csv")
        compared = selected[selected["figure"] == "comparison"]
        assert set(compared["set"]) == {"lead1", "maintenance"}

    def test_main_draws_onset_z500_composites(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--z500-composites composites events and controls from Day -1.'''
        lifecycle_dir, _, analysis_dir = _run_analysis(tmp_path)
        z500, climatology = _create_z500(tmp_path / "z500")

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir),
            "--lifecycle-dir", str(lifecycle_dir), "--z500-composites",
            "--z500-days", "3", "--z500-input", str(z500),
            "--variable", "z500", "--z500-units", "gpm",
            "--climatology-input", str(climatology), "--formats", "png",
            "--output-dir", str(tmp_path / "figs"),
        ])

        assert (run_dir / "onset_z500_composites_lead1.png").is_file()
        controls = pd.read_csv(
            lifecycle_dir / "onset_matched_controls.csv",
            parse_dates=["onset_date", "control_date"],
        )
        lead1 = controls[controls["lead_days"] == 1]
        first = pd.Timestamp(Z500_START)
        onset = ((lead1["onset_date"] - first).dt.days - 1).mean()
        control = (lead1["control_date"] - first).dt.days.mean()
        with np.load(run_dir / "onset_z500_composites_lead1.npz") as data:
            assert data["relative_day"].tolist() == [-1, 0, 1]
            np.testing.assert_allclose(
                data["blocking_anomaly"][:, 0, 0],
                0.1 * (onset + np.arange(3)), rtol=1e-5,
            )
            np.testing.assert_allclose(
                data["control_anomaly"][:, 0, 0],
                0.1 * (control + np.arange(3)), rtol=1e-5,
            )
            np.testing.assert_allclose(
                data["blocking_full"] - data["blocking_anomaly"],
                np.broadcast_to(_make_z500_field(), (3, 4, 8)), rtol=1e-5,
            )
            assert data["blocking_n_events"].tolist() == [40, 40, 40]
            assert data["control_n_events"].tolist() == [40, 40, 40]

    def test_main_without_validation_skips_replication(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''A --split none run draws discovery figures, no replication.'''
        lifecycle_dir, metrics, analysis_dir = _run_analysis(
            tmp_path, "--split", "none",
        )

        run_dir = figures.main([
            "--analysis-dir", str(analysis_dir),
            "--lifecycle-dir", str(lifecycle_dir),
            "--sae-metrics", str(metrics), "--n-bootstrap", "50",
            "--stage", "maintenance", "--formats", "png",
            "--output-dir", str(tmp_path / "figs"),
        ])

        for stem in ("maintenance_feature_comparison",
                     "event_similarity_maintenance",
                     "feature_lifecycle_timeseries"):
            assert (run_dir / f"{stem}.png").is_file()
        assert not (run_dir / "maintenance_replication.png").exists()
        assert "replication skipped" in capsys.readouterr().out
        selected = pd.read_csv(run_dir / "selected_features.csv")
        series = selected[selected["figure"] == "timeseries"]
        assert set(series["direction"]) == {"positive", "negative"}


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestLifecycleFiguresUnittest:
    r'''Selections, composites and single figures.'''

    def test_select_top_features_prefers_candidates(self) -> None:
        r'''Candidates are drawn filled, with their validation means.'''
        table = figures.select_top_features(
            _make_statistics(), _make_candidates(), "lead1", 5,
        )

        assert table["feature"].tolist() == [0, 2]
        assert table["candidate"].all()
        np.testing.assert_allclose(table["validation_mean_diff"],
                                   [0.32, -0.24])

    def test_select_top_features_falls_back_on_effects(self) -> None:
        r'''Without candidates the largest tested effects are drawn.'''
        none = _make_candidates().iloc[:0]

        table = figures.select_top_features(
            _make_statistics(), none, "lead1", 1,
        )

        assert table["feature"].tolist() == [0, 2]
        assert not table["candidate"].any()

    def test_representative_features_by_category(self) -> None:
        r'''Each category gives its strongest candidates.'''
        categories = pd.DataFrame({
            "comparison": "lead1", "feature": [0, 2, 5],
            "category": ["shared", "shared", "maintenance_specific"],
            "direction": ["positive", "negative", "positive"],
        })
        candidates = pd.DataFrame({"feature": [0, 2, 5],
                                   "effect_size": [1.0, -3.0, 0.5]})

        chosen = figures.representative_features(
            categories, candidates, "lead1", 1,
        )

        assert chosen["feature"].tolist() == [2, 5]

    def test_representative_features_keep_request(self) -> None:
        r'''Requested features are used as given.'''
        chosen = figures.representative_features(
            None, None, features=[7, 3],
        )

        assert chosen["feature"].tolist() == [7, 3]
        assert set(chosen["category"]) == {"requested"}

    def test_maintenance_features_prefer_replicated(self) -> None:
        r'''Replicated candidates come first within each direction.'''
        candidates = pd.DataFrame({
            "set": ["maintenance"] * 4 + ["lead1"],
            "feature": [1, 2, 3, 4, 9],
            "direction": ["positive", "positive", "negative", "negative",
                          "positive"],
            "effect_size": [3.0, 1.0, -2.0, -1.0, 9.0],
            "replicated": [False, True, False, False, True],
        })

        chosen = figures.maintenance_features(candidates, 1)

        assert chosen["feature"].tolist() == [2, 3]
        assert set(chosen["category"]) == {"maintenance"}

    def test_maintenance_features_keep_request(self) -> None:
        r'''Requested features bypass the candidates.'''
        chosen = figures.maintenance_features(None, features=[5, 6])

        assert chosen["feature"].tolist() == [5, 6]

    def test_plot_replication_scatter_writes_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The discovery-validation scatter is written.'''
        statistics = _make_statistics().assign(set="maintenance")
        candidates = pd.DataFrame({
            "set": "maintenance", "feature": [0, 2],
            "direction": ["positive", "negative"],
            "replicated": [True, False],
            "validation_sign_agrees": [True, True],
        })

        figure = figures.plot_replication_scatter(
            statistics, candidates, "maintenance", "intensity",
            tmp_path / "replication", ("png",),
        )
        plt.close(figure)

        assert (tmp_path / "replication.png").is_file()
        assert "sign agrees 2/2, replicated 1" in figure.axes[0].get_title()

    def test_plot_similarity_matrices_with_two_subsets(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Several subsets give one titled panel each.'''
        events = np.array(["E20000101", "E20010101"])
        path = tmp_path / "similarity.npz"
        np.savez(
            path, maintenance_discovery_cosine=np.eye(2),
            maintenance_discovery_event_id=events,
            maintenance_validation_cosine=np.eye(2),
            maintenance_validation_event_id=events,
        )

        figure = figures.plot_similarity_matrices(
            path, {"similarity": {}}, ["maintenance"],
            tmp_path / "similarity", formats=("png",),
            subsets=("discovery", "validation"),
        )
        plt.close(figure)

        titles = [axis.get_title() for axis in figure.axes[:2]]
        assert titles == ["Maintenance, discovery (n = 2)",
                          "Maintenance, validation (n = 2)"]

    def test_lifecycle_composites_bootstrap_brackets_mean(self) -> None:
        r'''Event composites carry intervals around their means.'''
        rng = np.random.default_rng(19921225)
        days = pd.date_range("2000-01-01", periods=60)
        values = rng.normal(size=(60, 2))
        onsets = pd.Series(pd.date_range("2000-01-10", periods=8,
                                         freq="5D"),
                           index=[f"e{i}" for i in range(8)])
        anchors = onsets + pd.Timedelta(days=2)

        out = figures.lifecycle_composites(
            days, values, onsets, anchors, window_days=3, n_bootstrap=200,
        )

        assert out["relative_day"].tolist() == [-3, -2, -1, 0, 1, 2, 3]
        assert out["event_mean"].shape == (7, 2)
        assert np.all(out["event_lo"] <= out["event_mean"])
        assert np.all(out["event_mean"] <= out["event_hi"])
        assert out["control_n"][0, 0] == 8

    def test_control_anchors_use_smallest_lead(self) -> None:
        r'''The lead-1 control plus one day is the pseudo-onset.'''
        controls = pd.DataFrame({
            "event_id": ["a", "a", "b"], "lead_days": [5, 1, 3],
            "control_rank": [1, 1, 1],
            "control_date": pd.to_datetime(
                ["2000-01-10", "2000-02-10", "2000-03-10"],
            ),
        })

        anchors = figures.control_anchors(controls)

        assert anchors["a"] == pd.Timestamp("2000-02-11")
        assert anchors["b"] == pd.Timestamp("2000-03-13")

    def test_onset_z500_days_count_controls_from_their_date(self) -> None:
        r'''Event days start at Day -L, control days at every control.'''
        controls = pd.DataFrame({
            "event_id": ["a", "a", "b", "a"], "lead_days": [1, 1, 1, 3],
            "onset_date": pd.to_datetime(["2000-01-10", "2000-01-10",
                                          "2000-02-10", "2000-01-10"]),
            "control_date": pd.to_datetime(["2000-03-01", "2000-03-05",
                                            "2000-04-01", "2000-05-01"]),
        })

        table = figures.onset_z500_days(controls, 1, 2, {"a"})

        blocking = table[table["group"] == "blocking"]
        control = table[table["group"] == "control"]
        assert set(table["event_id"]) == {"a"}
        assert blocking["day"].dt.strftime("%m-%d").tolist() == [
            "01-09", "01-10",
        ]
        assert blocking["relative_day"].tolist() == [-1, 0]
        assert sorted(control["day"].dt.strftime("%m-%d")) == [
            "03-01", "03-02", "03-05", "03-06",
        ]

    def test_onset_z500_composites_weight_events_equally(self) -> None:
        r'''The controls of one event are averaged before the events.'''
        days = pd.date_range("2000-01-01", periods=4)
        table = pd.DataFrame({
            "event_id": ["a", "a", "b"], "group": "control",
            "relative_day": -1, "day": days[[0, 1, 3]],
        })

        out = figures.onset_z500_composites(
            table, days, {"anomaly": np.arange(4.0)},
        )

        np.testing.assert_allclose(out["control_anomaly"], [1.75])
        assert out["control_n_events"].tolist() == [2]
        assert np.isnan(out["blocking_anomaly"]).all()
        assert out["blocking_n_events"].tolist() == [0]

    def test_plot_onset_z500_composites_layout(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Bold group labels; a two-ended bar spans each pair of rows.'''
        figure = figures.plot_onset_z500_composites(
            _make_z500_fields(3), Z500_LATITUDE, Z500_LONGITUDE,
            tmp_path / "z500",
        )
        plt.close(figure)

        assert (tmp_path / "z500.png").is_file()
        assert (tmp_path / "z500.pdf").read_bytes().startswith(b"%PDF-")
        assert figure.get_size_inches()[0] == pytest.approx(
            figures.Z500_WIDTH_IN,
        )
        labels = [text for text in figure.texts
                  if text.get_fontweight() == "bold"]
        assert [text.get_text() for text in labels] == [
            "Blocking", "Non-blocking", "Blocking", "Non-blocking",
        ]
        renderer = figure.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer) for text in labels]
        for upper, lower in zip(boxes, boxes[1:]):
            assert lower.y1 < upper.y0
        maps, bars = figure.axes[:12], figure.axes[12:]
        assert len(bars) == 2
        assert [axis.get_title() for axis in maps[:3]] == [
            "Day −1", "Day 0", "Day +1",
        ]
        assert maps[0].title.get_fontsize() == figures.Z500_PANEL_TITLE_SIZE
        assert all(axis.get_title() == "" for axis in maps[3:])
        assert all(axis.title.get_fontweight() == "bold" for axis in maps[:3])
        assert all(axis.collections[0].cmap.name == figures.DIVERGING_CMAP for axis in maps)
        assert len(figure.texts) == 4
        for index, bar in enumerate(bars):
            upper = maps[6 * index].get_position(original=True)
            lower = maps[6 * index + 3].get_position(original=True)
            box = bar.get_position(original=True)
            assert box.y1 == pytest.approx(upper.y1)
            assert box.y0 == pytest.approx(lower.y0)
            assert bar._colorbar.extend == "both"

    def test_plot_feature_comparison_writes_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The comparison is written in every format, leads titled by day.'''
        table = figures.select_top_features(
            _make_statistics(), _make_candidates(), "lead1", 5,
        )

        figure = figures.plot_feature_comparison(
            {"lead1": table, "lead3": table.iloc[:0]}, "intensity",
            tmp_path / "comparison", {"lead1": 12}, formats=("png", "pdf"),
        )
        plt.close(figure)

        assert (tmp_path / "comparison.png").is_file()
        assert (tmp_path / "comparison.pdf").is_file()
        titles = [axis.get_title() for axis in figure.axes]
        assert titles == ["Day −1", "Day −3"]
        assert figure.get_size_inches()[0] == pytest.approx(
            figures.COMPARISON_WIDTH_IN,
        )

    def test_plot_feature_comparison_without_validation(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without validation means the legend has no validation entry.'''
        statistics = _make_statistics()
        discovery = statistics[statistics["subset"] == "discovery"]
        table = figures.select_top_features(
            discovery, _make_candidates(), "lead1", 5,
        )

        figure = figures.plot_feature_comparison(
            {"lead1": table}, "intensity", tmp_path / "comparison",
            formats=("png",),
        )
        plt.close(figure)

        assert table["validation_mean_diff"].isna().all()
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert labels == ["Discovery mean, 95% CI"]

    def test_plot_feature_comparison_names_fallback_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Open fallback points get a legend entry only when drawn.'''
        table = figures.select_top_features(
            _make_statistics(), _make_candidates().iloc[:0], "lead1", 1,
        )

        figure = figures.plot_feature_comparison(
            {"lead1": table}, "intensity", tmp_path / "comparison",
            formats=("png",),
        )
        plt.close(figure)

        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert labels == ["Discovery mean, 95% CI", "Not selected",
                          "Validation mean"]

    def test_plot_similarity_matrices_handles_empty_set(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A set without events is drawn as a note.'''
        path = tmp_path / "similarity.npz"
        np.savez(
            path, lead1_discovery_cosine=np.eye(3),
            lead1_discovery_event_id=np.array(
                ["E20000101", "E20000301", "E20010101"],
            ),
            maintenance_discovery_cosine=np.zeros((0, 0)),
            maintenance_discovery_event_id=np.array([], dtype=str),
        )
        summary = {"similarity": {"lead1_discovery": {
            "mean": 0.0, "null_q025": -0.1, "null_q975": 0.1,
            "p_value": 0.5,
        }}}

        figure = figures.plot_similarity_matrices(
            path, summary, ["lead1", "maintenance"],
            tmp_path / "similarity", formats=("png",),
        )
        plt.close(figure)

        assert (tmp_path / "similarity.png").is_file()

    @pytest.mark.parametrize("scale", ["linear", "symlog"])
    def test_plot_stage_scatter_writes_file(
            self,
            tmp_path: pathlib.Path,
            scale: str,
    ) -> None:
        r'''The stage scatter is written on either scale.'''
        statistics = _make_statistics()
        statistics = pd.concat([
            statistics,
            statistics.assign(set="maintenance"),
        ], ignore_index=True)
        categories = pd.DataFrame({
            "comparison": "lead1", "feature": [0, 2],
            "category": ["shared", "onset_specific"],
        })

        figure = figures.plot_stage_scatter(
            statistics, categories, {}, ["lead1"], "intensity",
            tmp_path / "scatter", scale, formats=("png",),
        )
        plt.close(figure)

        assert (tmp_path / "scatter.png").is_file()

    def test_comparison_leads_keep_request_or_all(self) -> None:
        r'''Requested leads keep their order; none asks for every lead.'''
        leads = ["lead1", "lead3", "lead5"]

        assert figures._comparison_leads([3, 1], leads) == ["lead3", "lead1"]
        assert figures._comparison_leads(None, leads) == leads

    def test_labels_and_notes(self) -> None:
        r'''Axis labels carry units; notes summarise the nulls.'''
        assert figures._difference_label("area_fraction") == (
            "Δ active area fraction, event − control [1]"
        )
        assert figures._difference_label("intensity") == (
            "Δ mean activation, event − control"
        )
        assert figures._set_label("lead5") == "Onset, lead 5 d"
        assert figures._day_title(-3) == "Day −3"
        assert figures._comparison_title("maintenance", 185) == (
            "Maintenance (n = 185)"
        )
        assert figures._round_ticks(-40.0, 90.0, 60.0) == [0.0, 60.0]
        assert figures._similarity_note({}) == "too few events"
        assert figures._cosine_note({"cosine": float("nan")}) == ""


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestLifecycleFiguresErrors:
    r'''Invalid inputs and settings.'''

    def test_load_analysis_requires_outputs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An empty analysis directory raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="feature_statistics"):
            figures.load_analysis(tmp_path)

    def test_representative_features_without_candidates(self) -> None:
        r'''No candidate and no request raises ValueError.'''
        categories = pd.DataFrame(columns=["comparison", "feature",
                                           "category", "direction"])
        candidates = pd.DataFrame({
            "feature": pd.Series(dtype=np.int64),
            "effect_size": pd.Series(dtype=np.float64),
        })

        with pytest.raises(ValueError, match="pass --features"):
            figures.representative_features(categories, candidates)

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--n-top", "0"], "n-top"),
            (["--window-days", "0"], "window-days"),
            (["--ci-level", "1.5"], "ci-level"),
            (["--z500-days", "0"], "z500-days"),
            (["--z500-composites"], "lifecycle-dir"),
            (["--map-extent", "10", "0", "20", "80"], "map-extent"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid figure settings raise ValueError.'''
        args = figures.build_parser().parse_args(
            ["--analysis-dir", "run", *extra],
        )

        with pytest.raises(ValueError, match=match):
            figures._validate_args(args)

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--similarity-subset", "validation"], "similarity-subset"),
            (["--composite-subset", "validation"], "composite-subset"),
        ],
    )
    def test_validate_subsets_rejects_missing_validation(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Validation events cannot be asked of a run without them.'''
        args = figures.build_parser().parse_args(
            ["--analysis-dir", "run", *extra],
        )

        with pytest.raises(ValueError, match=match):
            figures._validate_subsets(args, ("discovery",))

    def test_comparison_leads_reject_missing_lead(self) -> None:
        r'''A lead the analysis did not run raises ValueError.'''
        with pytest.raises(ValueError, match="onset-leads"):
            figures._comparison_leads([2], ["lead1", "lead3"])

    def test_draw_onset_z500_rejects_lead_without_controls(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A Z500 lead without onset controls raises ValueError.'''
        pd.DataFrame({
            "event_id": ["a"], "lead_days": [1],
            "onset_date": ["2000-01-10"], "control_date": ["2000-03-01"],
        }).to_csv(tmp_path / "onset_matched_controls.csv", index=False)
        args = figures.build_parser().parse_args([
            "--analysis-dir", "run", "--lifecycle-dir", str(tmp_path),
            "--z500-composites", "--z500-lead", "2",
        ])

        with pytest.raises(ValueError, match="No lead-2 control"):
            figures._draw_onset_z500(
                args, pd.DataFrame(columns=["event_id", "subset"]),
                tmp_path,
            )

    def test_plot_stage_scatter_rejects_unknown_scale(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An unknown axis scale raises ValueError.'''
        with pytest.raises(ValueError, match="scale"):
            figures.plot_stage_scatter(
                _make_statistics(), pd.DataFrame(), {}, ["lead1"],
                "intensity", tmp_path / "scatter", "log",
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestLifecycleFiguresEdgeCases:
    r'''Events without controls or data.'''

    def test_composites_without_controls_are_nan(self) -> None:
        r'''Events without an anchor give NaN control composites.'''
        days = pd.date_range("2000-01-01", periods=20)

        out = figures.lifecycle_composites(
            days, np.ones((20, 1)),
            pd.Series([pd.Timestamp("2000-01-10")], index=["e"]),
            pd.Series(dtype="datetime64[ns]"), window_days=2,
            n_bootstrap=10,
        )

        assert np.isnan(out["control_mean"]).all()
        assert np.isnan(out["difference_mean"]).all()
        np.testing.assert_allclose(out["event_mean"], 1.0)

    def test_composites_skip_days_beyond_the_record(self) -> None:
        r'''Days outside the record are left out of the means.'''
        days = pd.date_range("2000-01-01", periods=5)

        out = figures.lifecycle_composites(
            days, np.arange(5.0)[:, None],
            pd.Series([pd.Timestamp("2000-01-01")], index=["e"]),
            pd.Series(dtype="datetime64[ns]"), window_days=1,
            n_bootstrap=0,
        )

        assert np.isnan(out["event_mean"][0, 0])
        assert out["event_n"][:, 0].tolist() == [0, 1, 1]

    def test_onset_z500_composites_skip_days_without_data(self) -> None:
        r'''A day beyond the Z500 record leaves its column empty.'''
        table = pd.DataFrame({
            "event_id": "a", "group": "blocking", "relative_day": [-1, 0],
            "day": pd.to_datetime(["2000-01-01", "2000-01-09"]),
        })

        out = figures.onset_z500_composites(
            table, pd.date_range("2000-01-01", periods=3),
            {"full": np.ones(3)},
        )

        assert out["blocking_n_events"].tolist() == [1, 0]
        np.testing.assert_allclose(out["blocking_full"][0], 1.0)
        assert np.isnan(out["blocking_full"][1])

    def test_extent_values_keep_whole_field_outside_grid(self) -> None:
        r'''An extent between grid points keeps every finite value.'''
        values = np.array([[1.0, np.nan], [3.0, 4.0]])

        kept = figures._extent_values(
            values, np.array([0.0, 50.0]), np.array([10.0, 350.0]),
            (20.0, 30.0, 10.0, 20.0),
        )

        np.testing.assert_allclose(kept, [1.0, 3.0, 4.0])
