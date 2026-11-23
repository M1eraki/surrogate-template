# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_blocking_sae_spatial_composites.py.

Covers the lifecycle day groups, the blockwise token encoding of a few
features with incomplete days, the equal-event composites and stage
differences, the map figure and an end-to-end run on a synthetic
lifecycle dataset, cache, Z500 and climatology.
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
from evaluation.sae import plot_blocking_sae_spatial_composites as spatial
from evaluation.sae import plot_european_blocking_z500_composites as comp


START = "2000-01-01"
N_DAYS = 120
PERIOD = ("2000-01-31", "2000-03-30")
# An 8-day event (Day 40) and a 5-day one (Day 70).
SPANS = ((40, 48), (70, 75))
N_FEATURES = 3
# Day 36, a pre-onset day of the first event, lacks this snapshot.
MISSING_STAMP = "2000-02-06T06"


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

def _make_stamps(n_days: int = N_DAYS) -> pd.DatetimeIndex:
    r'''6-hourly times of the record without ``MISSING_STAMP``.'''
    stamps = pd.date_range(START, periods=4 * n_days, freq="6h")
    return stamps[stamps != pd.Timestamp(MISSING_STAMP)]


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
    cache = _create_cache(tmp_path / "cache")
    z500, climatology = _create_z500(tmp_path / "z500")
    sae_path = tmp_path / "dict" / "sae_best.pt"
    sae_path.parent.mkdir(parents=True, exist_ok=True)
    sae_path.touch()
    monkeypatch.setattr(
        interpret, "load_sae_checkpoint",
        lambda path, map_location=None: _IdentitySAEStub(),
    )
    return spatial.main([
        "--lifecycle-dir", str(lifecycle_dir), "--cache-path", str(cache),
        "--sae-path", str(sae_path), "--z500-input", str(z500),
        "--variable", "z500", "--z500-units", "gpm",
        "--climatology-input", str(climatology), "--device", "cpu",
        "--rows-per-read", "16", "--formats", "png",
        "--output-dir", str(tmp_path / "out"), *extra,
    ])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSpatialCompositesFunctional:
    r'''End-to-end run on synthetic inputs.'''

    def test_main_writes_maps_and_composites(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main draws every feature and composites events equally.'''
        run_dir = _run_main(tmp_path, monkeypatch, "--features", "0", "2")

        for feature in (0, 2):
            assert (run_dir / f"spatial_composite_{feature}.png").is_file()
        with np.load(run_dir / "spatial_composites.npz") as data:
            assert data["token_pre_onset"].shape == (2, 512)
            np.testing.assert_allclose(data["token_pre_onset"][0], 1.0)
            np.testing.assert_allclose(data["token_pre_onset"][1], 0.125)
            np.testing.assert_allclose(
                data["token_pre_onset_minus_control"], 0.0, atol=1e-6,
            )
            # Event 1 lacks Day 36: (mean(35, 37, 38, 39) + 67) / 2.
            np.testing.assert_allclose(
                data["z500_pre_onset"], 52.125, rtol=1e-5,
            )
            assert int(data["n_events_pre_onset"]) == 2
            assert int(data["n_events_maintenance"]) == 1
        missing = pd.read_csv(run_dir / "missing_days.csv")
        assert missing["day"].tolist() == ["2000-02-06"]
        assert missing["n_hours"].tolist() == [3]
        parameters = json.loads(
            (run_dir / "composite_parameters.json").read_text(),
        )
        assert parameters["n_days_missing_hours"] == 1


    def test_main_maintenance_stage(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--stage maintenance encodes and draws maintenance only.'''
        run_dir = _run_main(tmp_path, monkeypatch, "--features", "0", "2",
                            "--stage", "maintenance")

        assert run_dir.name.endswith("_all_maintenance")
        assert (run_dir / "spatial_composite_2.png").is_file()
        with np.load(run_dir / "spatial_composites.npz") as data:
            np.testing.assert_allclose(data["token_maintenance"][0], 1.0)
            np.testing.assert_allclose(
                data["token_maintenance_minus_control"], 0.0, atol=1e-6,
            )
            assert int(data["n_events_maintenance"]) == 1
            assert int(data["n_events_pre_onset"]) == 0


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSpatialCompositesUnittest:
    r'''Day groups, encoding, composites and the figure.'''

    def test_stage_days_keeps_available_phases_and_events(self) -> None:
        r'''Unavailable phases and other events are left out.'''
        labels = pd.DataFrame({
            "event_id": ["a", "a", "b"],
            "phase": ["maintenance", "onset", "pre_onset"],
            "phase_available": [True, False, True],
            "date": pd.to_datetime(
                ["2000-01-03", "2000-01-01", "2000-02-01"],
            ),
        })
        controls = pd.DataFrame({
            "event_id": ["a", "a"],
            "control_date": pd.to_datetime(["2000-03-01", "2000-03-01"]),
        })

        table = spatial.stage_days(labels, controls, controls, {"a"})

        assert table["group"].tolist() == [
            "maintenance", "onset_control", "maintenance_control",
        ]

    def test_token_day_means_reads_complete_days(self) -> None:
        r'''Complete days are averaged; incomplete ones are listed.'''
        stamps = _make_stamps(40)
        cache = _make_values(stamps)
        days = pd.to_datetime(["2000-02-05", "2000-02-06", "2000-02-07"])

        kept, values, missing = spatial.token_day_means(
            _IdentitySAEStub(), cache,
            np.asarray(stamps.values).astype("datetime64[h]"), days,
            [0, 2], "cpu", rows_per_read=3,
        )

        assert kept.strftime("%m-%d").tolist() == ["02-05", "02-07"]
        assert values.shape == (2, 512, 2)
        np.testing.assert_allclose(values[..., 0], 1.0)
        np.testing.assert_allclose(values[..., 1], 0.125)
        assert missing["n_hours"].tolist() == [3]

    def test_composites_pair_stages_with_their_controls(self) -> None:
        r'''Differences use only the events holding both groups.'''
        groups = pd.DataFrame({
            "event_id": ["a", "a", "b", "b"],
            "group": ["maintenance", "maintenance", "maintenance",
                      "maintenance_control"],
            "day": pd.to_datetime(["2000-01-01", "2000-01-02",
                                   "2000-01-03", "2000-01-04"]),
        })
        days = pd.date_range("2000-01-01", periods=4)

        result = spatial.composite_groups(
            spatial.event_group_means(groups, days,
                                      np.array([1.0, 3.0, 6.0, 4.0])),
            (),
        )

        assert result["maintenance"]["mean"] == pytest.approx(4.0)
        assert result["maintenance_minus_control"]["mean"] == (
            pytest.approx(2.0)
        )
        assert result["maintenance_minus_control"]["n_events"] == 1
        assert np.isnan(result["onset"]["mean"])

    def test_composites_of_given_groups_and_pairs(self) -> None:
        r'''Other groups are averaged and differenced as asked.'''
        groups = pd.DataFrame({
            "event_id": ["a", "a", "b"],
            "group": ["case", "control", "case"],
            "day": pd.to_datetime(["2000-01-01", "2000-01-02",
                                   "2000-01-03"]),
        })

        result = spatial.composite_groups(
            spatial.event_group_means(
                groups, pd.date_range("2000-01-01", periods=3),
                np.array([5.0, 1.0, 3.0]), ("case", "control"),
            ),
            (), {"case": "control"},
        )

        assert set(result) == {"case", "control", "case_minus_control"}
        assert result["case"]["mean"] == pytest.approx(4.0)
        assert result["case_minus_control"]["mean"] == pytest.approx(4.0)
        assert result["case_minus_control"]["n_events"] == 1

    def test_plot_spatial_composites_writes_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The three-row map figure is written.'''
        lon, lat = (np.asarray(values, dtype=np.float64)
                    for values in interpret.token_coordinates(degrees=True))
        rng = np.random.default_rng(19921225)
        tokens = {name: rng.random(512) for name in spatial.GROUPS}
        tokens.update({f"{stage}_minus_control": rng.normal(size=512)
                       for stage in spatial.STAGES})
        z_lat = np.linspace(-87.1875, 87.1875, 32)
        z_lon = np.arange(64) * 5.625
        z500 = {name: rng.normal(size=(32, 64)) for name in spatial.GROUPS}

        figure = spatial.plot_spatial_composites(
            7, tokens, z500, {"onset": 3}, lon, lat, z_lat, z_lon,
            tmp_path / "map", box=comp.DEFAULT_TOKEN_REGION,
            formats=("png",),
        )
        plt.close(figure)

        assert (tmp_path / "map.png").is_file()

    def test_plot_maintenance_composites_writes_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The two-row maintenance figure is written.'''
        lon, lat = (np.asarray(values, dtype=np.float64)
                    for values in interpret.token_coordinates(degrees=True))
        rng = np.random.default_rng(19921225)
        names = (*spatial.MAINTENANCE_GROUPS,
                 spatial.MAINTENANCE_DIFFERENCE)
        tokens = {name: rng.random(512) for name in names}
        z500 = {name: rng.normal(size=(32, 64)) for name in names}

        figure = spatial.plot_maintenance_composites(
            7, tokens, z500, {"maintenance": 3}, lon, lat,
            np.linspace(-87.1875, 87.1875, 32), np.arange(64) * 5.625,
            tmp_path / "maintenance", formats=("png",),
        )
        plt.close(figure)

        assert (tmp_path / "maintenance.png").is_file()

    @pytest.mark.parametrize(
        "subsets, stage, tag",
        [
            (("discovery", "validation"), "all", "run_all"),
            (("discovery",), "all", "run_nosplit_all"),
            (("discovery",), "maintenance", "run_nosplit_all_maintenance"),
            (None, "all", "run_all"),
        ],
    )
    def test_run_tag_marks_analysis_without_validation(
            self,
            subsets: tuple,
            stage: str,
            tag: str,
    ) -> None:
        r'''A --split none analysis writes beside, not over, the others.'''
        args = spatial.build_parser().parse_args(
            ["--lifecycle-dir", "a/run", "--stage", stage],
        )
        analysis = None if subsets is None else {"subsets": subsets}

        assert spatial._run_tag(args, analysis) == tag


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSpatialCompositesErrors:
    r'''Invalid settings and inputs.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            ([], "--features or --analysis-dir"),
            (["--features", "1", "--composite-subset", "validation"],
             "analysis-dir"),
            (["--features", "1", "--hours", "3"], "hours"),
            (["--features", "1", "--rows-per-read", "0"], "rows-per-read"),
            (["--features", "1", "--map-extent", "10", "0", "20", "80"],
             "extent"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid composite settings raise ValueError.'''
        args = spatial.build_parser().parse_args(
            ["--lifecycle-dir", "run", *extra],
        )

        with pytest.raises(ValueError, match=match):
            spatial._validate_args(args)

    def test_validate_subset_rejects_missing_validation(self) -> None:
        r'''Validation events cannot come from a run without them.'''
        args = spatial.build_parser().parse_args(
            ["--lifecycle-dir", "run", "--composite-subset", "validation"],
        )

        with pytest.raises(ValueError, match="composite-subset"):
            spatial._validate_subset(args, {"subsets": ("discovery",)})

    def test_main_requires_lifecycle_tables(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A lifecycle directory without labels raises.'''
        with pytest.raises(FileNotFoundError, match="lifecycle_labels"):
            spatial.main(["--lifecycle-dir", str(tmp_path),
                          "--features", "0"])

    def test_token_day_means_requires_features(self) -> None:
        r'''No feature raises ValueError.'''
        with pytest.raises(ValueError, match="features"):
            spatial.token_day_means(
                _IdentitySAEStub(), np.zeros((1, 512, 3)),
                np.array(["2000-01-01T00"], dtype="datetime64[h]"),
                pd.to_datetime(["2000-01-01"]), [], "cpu",
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSpatialCompositesEdgeCases:
    r'''Days absent from the cache.'''

    def test_token_day_means_without_complete_day(self) -> None:
        r'''Days beyond the cache give empty arrays, all listed.'''
        stamps = _make_stamps(2)

        kept, values, missing = spatial.token_day_means(
            _IdentitySAEStub(), _make_values(stamps),
            np.asarray(stamps.values).astype("datetime64[h]"),
            pd.to_datetime(["2001-01-01"]), [0], "cpu",
        )

        assert kept.size == 0
        assert values.shape == (0, 512, 1)
        assert missing["n_hours"].tolist() == [0]
