# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_blocking_sae_onset_composites.py.

Covers the lead features of an analysis run, the blocking and
non-blocking days of one lead, the day labels, the lifecycle run the
analysis read, the run tag, the overview of all features, the redraw
of a finished run and an end-to-end run on a synthetic lifecycle
dataset, analysis, cache, Z500 and climatology.
'''

# System modules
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
import MyModel.interpret as interpret
from evaluation.sae import build_blocking_lifecycle_dataset as life
from evaluation.sae import plot_blocking_sae_onset_composites as onset
from evaluation.sae import plot_european_blocking_z500_composites as comp


START = "2000-01-01"
N_DAYS = 120
PERIOD = ("2000-01-31", "2000-03-30")
# An 8-day event (Day 40) and a 5-day one (Day 70).
SPANS = ((40, 48), (70, 75))
N_FEATURES = 3


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the cache values.'''

    n_input = N_FEATURES
    n_dict = N_FEATURES

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        r'''Return the values as activations.'''
        return values, None

    def to(self, device: object) -> "_IdentitySAEStub":
        r'''Stay on the CPU.'''
        return self

    def eval(self) -> "_IdentitySAEStub":
        r'''No training mode to leave.'''
        return self


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_statistics() -> pd.DataFrame:
    r'''Discovery statistics of three lead-1 features.'''
    return pd.DataFrame({
        "set": "lead1", "subset": "discovery", "feature": [0, 1, 2],
        "tested": True, "effect_size": [0.9, -0.5, -1.2],
        "mean_diff": [0.3, -0.1, -0.2], "diff_ci_lo": [0.1, -0.2, -0.3],
        "diff_ci_hi": [0.5, -0.05, -0.1], "q_value": [0.01, 0.2, 0.01],
    })


def _make_candidates() -> pd.DataFrame:
    r'''Feature 0 red and feature 2 blue at lead 1.'''
    return pd.DataFrame({
        "set": ["lead1", "lead1"], "direction": ["positive", "negative"],
        "rank": [1, 1], "feature": [0, 2], "effect_size": [0.9, -1.2],
    })


def _make_controls() -> pd.DataFrame:
    r'''Lead-1 pairs of events a (two controls) and b, a lead-3 pair.'''
    return pd.DataFrame({
        "event_id": ["a", "a", "b", "a"], "lead_days": [1, 1, 1, 3],
        "onset_date": pd.to_datetime(["2000-01-10", "2000-01-10",
                                      "2000-02-10", "2000-01-10"]),
        "control_date": pd.to_datetime(["2000-03-01", "2000-03-05",
                                        "2000-04-01", "2000-05-01"]),
    })


def _make_stamps(n_days: int = N_DAYS) -> pd.DatetimeIndex:
    r'''6-hourly times of the record.'''
    return pd.date_range(START, periods=4 * n_days, freq="6h")


def _make_values(stamps: pd.DatetimeIndex) -> np.ndarray:
    r'''Feature 0 at 1 everywhere, feature 2 at 0.5 at 12 UTC only.'''
    values = np.zeros((stamps.size, 512, N_FEATURES), dtype=np.float32)
    values[..., 0] = 1.0
    values[stamps.hour == 12, :, 2] = 0.5
    return values


def _create_lifecycle(directory: pathlib.Path) -> pathlib.Path:
    r'''Lifecycle tables of two synthetic events, as Task 1 writes them.'''
    flags = np.zeros(N_DAYS, dtype=bool)
    for first, stop in SPANS:
        flags[first:stop] = True
    diagnostics = xr.Dataset(
        {"european_blocking_day": ("time", flags),
         "max_contiguous_blocked_cells": ("time", 2 * flags.astype(int))},
        coords={"time": pd.date_range(START, periods=N_DAYS)},
    )
    days = comp.classify_days(diagnostics, 5)
    dataset = life.build_lifecycle_dataset(days, *PERIOD,
                                           match_window_days=60)
    life.write_dataset(dataset, {}, directory)
    return directory


def _create_analysis(
        directory: pathlib.Path,
        lifecycle_dir: pathlib.Path,
) -> pathlib.Path:
    r'''Analysis run without validation that read ``lifecycle_dir``.'''
    directory.mkdir(parents=True, exist_ok=True)
    _make_statistics().to_csv(directory / "feature_statistics.csv",
                              index=False)
    _make_candidates().to_csv(directory / "candidate_features.csv",
                              index=False)
    pd.DataFrame(columns=["comparison", "feature", "category",
                          "direction"]).to_csv(
        directory / "stage_feature_categories.csv", index=False,
    )
    pd.DataFrame(columns=["event_id", "subset"]).to_csv(
        directory / "event_table.csv", index=False,
    )
    (directory / "analysis_summary.json").write_text(json.dumps({
        "arguments": {"lifecycle_dir": str(lifecycle_dir)},
        "split": {"subsets": ["discovery"]},
        "sets": {"lead1": {}, "maintenance": {}},
    }))
    np.savez(directory / "similarity_matrices.npz")
    return directory


def _create_cache(directory: pathlib.Path) -> pathlib.Path:
    r'''Write ``train.npy`` and its metadata.'''
    directory.mkdir(parents=True, exist_ok=True)
    stamps = _make_stamps()
    np.save(directory / "train.npy", _make_values(stamps))
    np.savez(directory / "train_meta.npz",
             times=np.asarray(stamps.values).astype("datetime64[h]"))
    return directory / "train.npy"


def _create_z500(
        directory: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    r'''Daily Z500 whose anomaly equals the day index, and climatology.'''
    directory.mkdir(parents=True, exist_ok=True)
    latitude = np.linspace(-87.1875, 87.1875, 32)
    longitude = np.arange(64) * 5.625
    field = 5500.0 + 0.5 * latitude[:, None] + 0.0 * longitude[None, :]
    values = field[None] + np.arange(N_DAYS)[:, None, None]
    coords = {"latitude": latitude, "longitude": longitude}
    xr.DataArray(
        values, dims=("time", "latitude", "longitude"), name="z500",
        coords={"time": pd.date_range(START, periods=N_DAYS), **coords},
    ).to_netcdf(directory / "z500.nc")
    xr.DataArray(
        np.repeat(field[None], 366, axis=0), name="z500",
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367), **coords},
    ).to_netcdf(directory / "climatology.nc")
    return directory / "z500.nc", directory / "climatology.nc"


def _run_main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
) -> pathlib.Path:
    r'''Run main on the synthetic inputs with the identity SAE.'''
    lifecycle_dir = _create_lifecycle(tmp_path / "lifecycle")
    analysis_dir = _create_analysis(tmp_path / "run_nosplit", lifecycle_dir)
    cache = _create_cache(tmp_path / "cache")
    z500, climatology = _create_z500(tmp_path / "z500")
    sae_path = tmp_path / "dict" / "sae_best.pt"
    sae_path.parent.mkdir(parents=True, exist_ok=True)
    sae_path.touch()
    monkeypatch.setattr(
        interpret, "load_sae_checkpoint",
        lambda path, map_location=None: _IdentitySAEStub(),
    )
    return onset.main([
        "--analysis-dir", str(analysis_dir), "--cache-path", str(cache),
        "--sae-path", str(sae_path), "--z500-input", str(z500),
        "--variable", "z500", "--z500-units", "gpm",
        "--climatology-input", str(climatology), "--device", "cpu",
        "--rows-per-read", "16", "--formats", "png",
        "--output-dir", str(tmp_path / "out"), *extra,
    ])


def _make_overview_inputs(
        n_positive: int,
        n_negative: int,
) -> dict:
    r'''Arguments of plot_feature_overview for red and blue features.'''
    rng = np.random.default_rng(19921225)
    n_features = n_positive + n_negative
    token_lon, token_lat = (
        np.asarray(values, dtype=np.float64)
        for values in interpret.token_coordinates(degrees=True)
    )
    tokens = {
        name: rng.uniform(0.0, 0.5, size=(n_features, 512)).astype(
            np.float32,
        )
        for name in onset.NAMES
    }
    z500 = {
        name: rng.normal(0.0, 50.0, size=(32, 64)).astype(np.float32)
        for name in onset.NAMES
    }
    return {
        "features": list(range(n_features)),
        "directions": ["positive"] * n_positive + ["negative"] * n_negative,
        "token_maps": tokens,
        "z500_maps": z500,
        "token_lon": token_lon,
        "token_lat": token_lat,
        "z500_lat": np.linspace(-87.1875, 87.1875, 32),
        "z500_lon": np.arange(64) * 5.625,
    }


def _map_axes(figure: object) -> list:
    r'''Map axes of a figure: those with a title, in drawing order.'''
    return [axis for axis in figure.axes if axis.get_title()]


def _lead1_day_indices(
        lifecycle_dir: pathlib.Path,
        offset: float,
) -> tuple[float, float, int]:
    r'''Equal-event mean day index of onset + offset and of controls.'''
    controls = pd.read_csv(lifecycle_dir / "onset_matched_controls.csv",
                           parse_dates=["onset_date", "control_date"])
    pairs = controls[controls["lead_days"] == 1]
    start = pd.Timestamp(START)
    case = (pairs.groupby("event_id")["onset_date"].first()
            - start).dt.days + offset
    control = (pairs["control_date"] - start).dt.days.groupby(
        pairs["event_id"],
    ).mean()
    return float(case.mean()), float(control.mean()), int(case.size)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestOnsetCompositesFunctional:
    r'''End-to-end runs on synthetic inputs.'''

    def test_main_draws_the_lead_features(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main composites Day -1 and its controls of every lead-1 event.'''
        run_dir = _run_main(tmp_path, monkeypatch)

        assert run_dir.name == "run_nosplit_lead1_all"
        for feature in (0, 2):
            assert (run_dir / f"spatial_composite_{feature}.png").is_file()
        assert (run_dir / f"{onset.OVERVIEW_STEM}.png").is_file()
        selected = pd.read_csv(run_dir / "selected_features.csv")
        assert selected["feature"].tolist() == [0, 2]
        case, control, n_events = _lead1_day_indices(
            tmp_path / "lifecycle", -1.0,
        )
        assert n_events >= 1
        with np.load(run_dir / "spatial_composites.npz") as data:
            assert data["token_blocking"].shape == (2, 512)
            np.testing.assert_allclose(data["token_blocking"][0], 1.0)
            np.testing.assert_allclose(data["token_non_blocking"][1], 0.125)
            np.testing.assert_allclose(
                data["token_blocking_minus_control"], 0.0, atol=1e-6,
            )
            np.testing.assert_allclose(data["z500_blocking"], case,
                                       rtol=1e-5)
            np.testing.assert_allclose(data["z500_non_blocking"], control,
                                       rtol=1e-5)
            np.testing.assert_allclose(
                data["z500_blocking_minus_control"], case - control,
                rtol=1e-5, atol=1e-4,
            )
            assert int(data["n_events_blocking"]) == n_events
            assert int(data["n_events_blocking_minus_control"]) == n_events
        parameters = json.loads(
            (run_dir / "composite_parameters.json").read_text(),
        )
        assert parameters["case_days"] == [-1]
        assert parameters["lifecycle_dir"] == str(tmp_path / "lifecycle")

    def test_main_with_case_days(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--case-days composites the onset days against the controls.'''
        run_dir = _run_main(tmp_path, monkeypatch, "--case-days", "0", "1",
                            "--features", "2")

        assert run_dir.name == "run_nosplit_lead1_all_days0_1"
        case, _, _ = _lead1_day_indices(tmp_path / "lifecycle", 0.5)
        with np.load(run_dir / "spatial_composites.npz") as data:
            assert data["features"].tolist() == [2]
            np.testing.assert_allclose(data["z500_blocking"], case,
                                       rtol=1e-5)
        # A requested feature has no colour: no overview.
        assert not (run_dir / f"{onset.OVERVIEW_STEM}.png").exists()

    def test_main_replot_dir_redraws_from_files(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot-dir redraws every figure without encoding.'''
        run_dir = _run_main(tmp_path, monkeypatch)
        figures = sorted(run_dir.glob("*.png"))
        for path in figures:
            path.unlink()

        replotted = onset.main(["--replot-dir", str(run_dir)])

        assert replotted == run_dir
        assert [path.name for path in figures] == sorted(
            path.name for path in run_dir.glob("*.png")
        )
        assert f"{onset.OVERVIEW_STEM}.png" in [path.name for path in figures]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestOnsetCompositesUnittest:
    r'''Features, day groups, labels, lifecycle run and tag.'''

    def test_lead_features_takes_the_comparison_panel(self) -> None:
        r'''The red and blue candidates of the lead, largest mean first.'''
        analysis = {"sets": ["lead1"], "statistics": _make_statistics(),
                    "candidates": _make_candidates()}

        table = onset.lead_features(analysis, 1)

        assert table["feature"].tolist() == [0, 2]
        assert table["direction"].tolist() == ["positive", "negative"]
        assert onset.lead_features(analysis, 1, features=[5])[
            "feature"].tolist() == [5]

    def test_lead_day_groups_pairs_days_of_one_lead(self) -> None:
        r'''Day -L once per event and every lead-L control are kept.'''
        table = onset.lead_day_groups(_make_controls(), 1)

        blocking = table[table["group"] == onset.CASE]
        assert blocking["day"].dt.strftime("%m-%d").tolist() == [
            "01-09", "02-09",
        ]
        assert table.loc[table["group"] == onset.CONTROL, "day"].dt.strftime(
            "%m-%d").tolist() == ["03-01", "03-05", "04-01"]

    def test_lead_day_groups_with_case_days_and_events(self) -> None:
        r'''Other blocking days and an event subset are honoured.'''
        table = onset.lead_day_groups(_make_controls(), 1, [0, 1], {"b"})

        assert table["event_id"].unique().tolist() == ["b"]
        assert table.loc[table["group"] == onset.CASE, "day"].dt.strftime(
            "%m-%d").tolist() == ["02-10", "02-11"]

    @pytest.mark.parametrize(
        "offsets, label",
        [
            ([-1], "Day −1"),
            ([1, 0], "Day 0, +1"),
            ([-5, -4, -3, -2, -1], "Day −5 to −1"),
            ([-3, 0, 2], "Day −3, 0, +2"),
        ],
    )
    def test_day_label_writes_signed_days(
            self,
            offsets: list[int],
            label: str,
    ) -> None:
        r'''Days are signed with a minus sign; runs become ranges.'''
        assert onset.day_label(offsets) == label

    def test_lifecycle_dir_follows_the_analysis(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The lifecycle run comes from the option or the summary.'''
        relative = {"arguments": {"lifecycle_dir": "evaluation/no_run"}}
        absolute = {"arguments": {"lifecycle_dir": str(tmp_path)}}

        assert onset._lifecycle_dir(pathlib.Path("x"), relative) == (
            pathlib.Path("x")
        )
        assert onset._lifecycle_dir(None, absolute) == tmp_path
        assert onset._lifecycle_dir(None, relative) == (
            onset.EVALUATION_DIR.parent / "evaluation" / "no_run"
        )

    @pytest.mark.parametrize(
        "extra, tag",
        [
            ([], "run_lead1_all"),
            (["--case-days", "-1"], "run_lead1_all"),
            (["--lead", "3", "--case-days", "1", "0"],
             "run_lead3_all_days0_1"),
            (["--composite-subset", "discovery"], "run_lead1_discovery"),
        ],
    )
    def test_run_tag_names_lead_subset_and_days(
            self,
            extra: list[str],
            tag: str,
    ) -> None:
        r'''The tag adds the lead, subset and non-default blocking days.'''
        args = onset.build_parser().parse_args(
            ["--analysis-dir", "a/run", *extra],
        )

        assert onset._run_tag(args) == tag

    def test_plot_feature_overview_rows_and_empty_slots(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Z500 then five features a row, column 1 empty below, per group.'''
        inputs = _make_overview_inputs(10, 10)

        figure = onset.plot_feature_overview(
            **inputs, output_stem=tmp_path / "overview", formats=("png",),
        )
        plt.close(figure)

        maps = _map_axes(figure)
        width = figure.get_size_inches()[0]
        assert width == pytest.approx(
            onset.OVERVIEW_LEFT_IN + 6 * onset.OVERVIEW_PANEL_IN
            + onset.OVERVIEW_Z500_GAP_IN + 4 * onset.OVERVIEW_GAP_IN
            + onset.OVERVIEW_RIGHT_IN,
        )
        # Text of 13 pt or more stays at 7 pt or more at 7.2 in.
        assert onset.OVERVIEW_TICK_SIZE * 7.2 / width >= 6.9
        assert len(figure.axes) == 2 + 20 + 2
        assert sum(axis.get_title().endswith(onset.Z500_TITLE)
                   for axis in maps) == 2
        lefts = sorted({round(axis.get_position().x0, 6) for axis in maps})
        assert len(lefts) == 1 + onset.OVERVIEW_COLUMNS
        first_column = [axis for axis in maps
                        if round(axis.get_position().x0, 6) == lefts[0]]
        assert [axis.get_title() for axis in first_column] == [
            f"(Aa) {onset.Z500_TITLE}", f"(Ba) {onset.Z500_TITLE}",
        ]
        rows = sorted({round(axis.get_position().y0, 6) for axis in maps})
        assert len(rows) == 4
        features = [axis.get_title() for axis in maps
                    if not axis.get_title().endswith(onset.Z500_TITLE)]
        assert features == [
            f"({group}{chr(ord('b') + rank)}) #{offset + rank}"
            for group, offset in (("A", 0), ("B", 10))
            for rank in range(10)
        ]
        labels = [text for text in figure.texts if "Day" in text.get_text()]
        assert [text.get_text() for text in labels] == [
            "(A) Blocking Day -1", "(B) Non-blocking Day -1",
        ]
        assert all(text.get_fontweight() == "bold" for text in labels)
        assert all(text.get_rotation() == 0 for text in labels)
        for label, axis in zip(labels, first_column):
            assert label.get_position()[1] > axis.get_position().y1
        assert (tmp_path / "overview.png").is_file()

    def test_plot_feature_overview_scales_each_map_to_its_maximum(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Feature maps peaking 20 times apart both reach 1 of the bar.'''
        inputs = _make_overview_inputs(1, 1)
        inputs["token_maps"][onset.CASE][0] *= 0.0
        inputs["token_maps"][onset.CASE][0][100] = 0.04
        inputs["token_maps"][onset.CONTROL][1] *= 0.0
        inputs["token_maps"][onset.CONTROL][1][7] = 0.8

        figure = onset.plot_feature_overview(
            **inputs, output_stem=tmp_path / "overview", formats=("png",),
        )
        plt.close(figure)

        maps = {axis.get_title().split(") ", 1)[-1]: axis
                for axis in _map_axes(figure)}
        for title in ("#0", "#1"):
            mesh = maps[title].collections[0]
            assert float(np.nanmax(mesh.get_array())) == pytest.approx(1.0)
            assert (mesh.norm.vmin, mesh.norm.vmax) == (0.0, 1.0)
        bar = figure.axes[-1]
        assert bar.get_xlabel() == onset.FEATURE_BAR_LABEL
        np.testing.assert_allclose(bar.get_xticks(),
                                   onset.FEATURE_BAR_TICKS)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestOnsetCompositesErrors:
    r'''Invalid settings and inputs.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--lead", "0"], "lead"),
            (["--n-top", "0"], "n-top"),
            (["--case-days", "0", "0"], "case-days"),
            (["--hours", "3"], "hours"),
            (["--rows-per-read", "0"], "rows-per-read"),
            (["--map-extent", "10", "0", "20", "80"], "extent"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid composite settings raise ValueError.'''
        args = onset.build_parser().parse_args(extra)

        with pytest.raises(ValueError, match=match):
            onset._validate_args(args)

    def test_lead_features_needs_the_lead_set(self) -> None:
        r'''A lead the analysis did not run raises ValueError.'''
        analysis = {"sets": ["lead1"], "statistics": _make_statistics(),
                    "candidates": _make_candidates()}

        with pytest.raises(ValueError, match="lead2"):
            onset.lead_features(analysis, 2)

    def test_lifecycle_dir_needs_a_recorded_run(self) -> None:
        r'''A summary without the lifecycle run asks for the option.'''
        with pytest.raises(ValueError, match="--lifecycle-dir"):
            onset._lifecycle_dir(None, {})

    def test_main_requires_onset_controls(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A lifecycle run without onset controls raises.'''
        analysis_dir = _create_analysis(tmp_path / "run", tmp_path / "none")

        with pytest.raises(FileNotFoundError,
                           match="onset_matched_controls"):
            onset.main(["--analysis-dir", str(analysis_dir)])

    def test_main_refuses_validation_of_nosplit_run(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Validation events cannot come from a run without them.'''
        analysis_dir = _create_analysis(tmp_path / "run", tmp_path / "none")

        with pytest.raises(ValueError, match="composite-subset"):
            onset.main(["--analysis-dir", str(analysis_dir),
                        "--composite-subset", "validation"])

    def test_plot_feature_overview_needs_one_direction_per_feature(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Features and directions of different lengths raise.'''
        inputs = _make_overview_inputs(2, 2)
        inputs["directions"] = inputs["directions"][:3]

        with pytest.raises(ValueError, match="direction"):
            onset.plot_feature_overview(
                **inputs, output_stem=tmp_path / "overview",
            )

    def test_replot_dir_needs_the_run_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A directory without the composites raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="spatial_composites"):
            onset.main(["--replot-dir", str(tmp_path)])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestOnsetCompositesEdgeCases:
    r'''Leads and events without pairs.'''

    def test_lead_day_groups_of_absent_lead_is_empty(self) -> None:
        r'''A lead without pairs gives no day.'''
        assert onset.lead_day_groups(_make_controls(), 5).empty

    def test_plot_feature_overview_with_short_groups(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two red and seven blue features take one and two rows.'''
        inputs = _make_overview_inputs(2, 7)

        figure = onset.plot_feature_overview(
            **inputs, output_stem=tmp_path / "overview", formats=("png",),
        )
        plt.close(figure)

        maps = _map_axes(figure)
        assert len(maps) == 2 + 9
        rows = sorted({round(axis.get_position().y0, 6) for axis in maps})
        assert len(rows) == 3

    def test_main_rejects_events_without_case(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A discovery subset without events has no case to draw.'''
        lifecycle_dir = _create_lifecycle(tmp_path / "lifecycle")
        analysis_dir = _create_analysis(tmp_path / "run", lifecycle_dir)

        with pytest.raises(ValueError, match="No lead-1 case"):
            onset.main(["--analysis-dir", str(analysis_dir),
                        "--composite-subset", "discovery"])
