# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/extract_blocking_sae_daily_metrics.py.

Covers the cache opening with gaps, the month-aligned chunks, the
hourly grid with explicit missing hours, the daily metrics with the
conditional intensity, the chunk encoding, reuse and streamed merge,
the completeness table and end-to-end runs on a synthetic cache.
'''

# System modules
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
import MyModel.interpret as interpret
from evaluation.sae import extract_blocking_sae_daily_metrics as extract
from evaluation.sae import plot_european_blocking_z500_composites as comp


# Feature 0 fires everywhere at 1.0, feature 1 never, feature 2 at
# 0.5 everywhere at 12 UTC only.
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

def _make_stamps(
        start: str,
        periods: int,
        drop: tuple[str, ...] = (),
) -> np.ndarray:
    r'''6-hourly times without the ``drop`` times.'''
    stamps = pd.date_range(start, periods=periods, freq="6h")
    stamps = stamps[~stamps.isin(pd.to_datetime(list(drop)))]
    return np.asarray(stamps.values).astype("datetime64[h]")


def _make_values(stamps: np.ndarray) -> np.ndarray:
    r'''Cache values of the three synthetic features on 512 tokens.'''
    values = np.zeros((stamps.size, 512, N_FEATURES), dtype=np.float32)
    values[..., 0] = 1.0
    noon = pd.DatetimeIndex(stamps).hour == 12
    values[noon, :, 2] = 0.5
    return values


def _make_mask(n_tokens: int = 4) -> np.ndarray:
    r'''Region of the first ``n_tokens`` tokens.'''
    mask = np.zeros(512, dtype=bool)
    mask[:n_tokens] = True
    return mask


def _create_cache(
        directory: pathlib.Path,
        stamps: np.ndarray,
) -> pathlib.Path:
    r'''Write ``train.npy`` and ``train_meta.npz`` for ``stamps``.'''
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "train.npy"
    np.save(path, _make_values(stamps))
    np.savez(directory / "train_meta.npz", times=stamps)
    return path


def _run_main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        stamps: np.ndarray,
        *extra: str,
) -> pathlib.Path:
    r'''Run main on a synthetic cache with the identity SAE.'''
    cache = _create_cache(tmp_path / "cache", stamps)
    sae_path = tmp_path / "dict_m3_k1" / "sae_best.pt"
    sae_path.parent.mkdir(parents=True, exist_ok=True)
    sae_path.touch()
    monkeypatch.setattr(
        interpret, "load_sae_checkpoint",
        lambda path, map_location=None: _IdentitySAEStub(),
    )
    return extract.main([
        "--cache-path", str(cache), "--sae-path", str(sae_path),
        "--device", "cpu", "--output-dir", str(tmp_path / "out"),
        *extra,
    ])


def _days(*values: str) -> np.ndarray:
    r'''Days as ``datetime64[D]``.'''
    return np.asarray(values, dtype="datetime64[D]")


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestExtractDailyMetricsFunctional:
    r'''End-to-end runs on a synthetic cache.'''

    def test_main_writes_metrics_and_records_gaps(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main drops the incomplete day and lists every gap.'''
        stamps = _make_stamps("2000-01-01", 8, ("2000-01-02T06",))

        run_dir = _run_main(
            tmp_path, monkeypatch, stamps, "--start-date", "2000-01-01",
            "--end-date", "2000-01-03",
        )

        with np.load(run_dir / "sae_daily_metrics.npz") as data:
            np.testing.assert_array_equal(data["days"], _days("2000-01-01"))
            np.testing.assert_allclose(
                data["intensity"], [[1.0, 0.0, 0.125]], rtol=1e-6,
            )
            np.testing.assert_allclose(
                data["area_fraction"], [[1.0, 0.0, 0.25]], rtol=1e-6,
            )
            assert data["active"].tolist() == [[True, False, True]]
            np.testing.assert_array_equal(
                data["missing_days"], _days("2000-01-03"),
            )
            np.testing.assert_array_equal(
                data["incomplete_days"], _days("2000-01-02"),
            )
            assert int(data["n_tokens"]) > 0
        table = pd.read_csv(run_dir / "data_completeness.csv")
        assert table["status"].tolist() == [
            "complete", "incomplete", "missing",
        ]
        assert table["hours_found"].tolist()[1] == "00,12,18"
        parameters = json.loads(
            (run_dir / "extraction_parameters.json").read_text(),
        )
        assert parameters["n_days"] == {
            "complete": 1, "incomplete": 1, "missing": 1,
        }

    def test_main_keeps_incomplete_days_flagged(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--incomplete-hours keep keeps the day with its hour mask.'''
        stamps = _make_stamps("2000-01-01", 8, ("2000-01-02T06",))

        run_dir = _run_main(
            tmp_path, monkeypatch, stamps, "--incomplete-hours", "keep",
        )

        with np.load(run_dir / "sae_daily_metrics.npz") as data:
            assert data["complete"].tolist() == [True, False]
            assert data["hour_present"][1].tolist() == [
                True, False, True, True,
            ]
            np.testing.assert_allclose(
                data["intensity"][1], [1.0, 0.0, 0.5 / 3], rtol=1e-6,
            )

    def test_main_reuses_and_merges_monthly_chunks(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Monthly chunks are merged in order and reused on a rerun.'''
        stamps = _make_stamps("2000-01-31", 8)

        run_dir = _run_main(
            tmp_path, monkeypatch, stamps, "--chunk-months", "1",
        )
        _run_main(tmp_path, monkeypatch, stamps, "--chunk-months", "1")

        assert len(list((run_dir / "chunks").glob("*.npz"))) == 2
        assert capsys.readouterr().out.count("Reusing") == 2
        with np.load(run_dir / "sae_daily_metrics.npz") as data:
            np.testing.assert_array_equal(
                data["days"], _days("2000-01-31", "2000-02-01"),
            )
            assert data["intensity"].shape == (2, N_FEATURES)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestExtractDailyMetricsUnittest:
    r'''Isolated tests of the chunks, grids and daily metrics.'''

    def test_chunk_periods_align_on_calendar_years(self) -> None:
        r'''Yearly chunks start on 1 January and cover every day.'''
        chunks = extract.chunk_periods("1999-06-10", "2001-03-01", 12)

        assert [(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}") for a, b in chunks] == [
            ("1999-06-10", "1999-12-31"), ("2000-01-01", "2000-12-31"),
            ("2001-01-01", "2001-03-01"),
        ]

    def test_hourly_grid_marks_missing_hours(self) -> None:
        r'''Missing hours hold -1 counts, NaN sums and no presence.'''
        stamps = _make_stamps("2000-01-01", 2)

        grid = extract.hourly_grid(
            stamps, np.array([[2, 0], [1, 3]]),
            np.array([[1.0, 0.0], [0.5, 2.0]]),
            pd.date_range("2000-01-01", periods=2),
        )

        assert grid["hourly_present"].tolist() == [
            [True, True, False, False], [False] * 4,
        ]
        assert grid["hourly_region_count"][0, 1].tolist() == [1, 3]
        assert (grid["hourly_region_count"][1] == -1).all()
        assert np.isnan(grid["hourly_region_sum"][0, 2:]).all()

    def test_daily_metrics_conditional_intensity(self) -> None:
        r'''The conditional intensity averages the non-zero tokens only.'''
        stamps = _make_stamps("2000-01-01", 4)
        counts = np.array([[2, 0], [2, 0], [0, 0], [0, 0]])
        sums = np.array([[3.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

        daily = extract.daily_metrics(stamps, counts, sums, 4)

        np.testing.assert_allclose(
            daily["intensity"], [[0.25, 0.0]], rtol=1e-6,
        )
        assert daily["conditional_intensity"][0, 0] == pytest.approx(1.0)
        assert np.isnan(daily["conditional_intensity"][0, 1])
        assert daily["n_active_hours"].tolist() == [[2, 0]]

    def test_extract_chunk_encodes_region_metrics(self) -> None:
        r'''extract_chunk reduces the identity encoding of the region.'''
        stamps = _make_stamps("2000-01-01", 8)

        arrays, lowest = extract.extract_chunk(
            _IdentitySAEStub(), _make_values(stamps), stamps,
            "2000-01-01", "2000-01-02", _make_mask(), "cpu",
        )

        np.testing.assert_allclose(
            arrays["area_fraction"], [[1.0, 0.0, 0.25]] * 2, rtol=1e-6,
        )
        np.testing.assert_allclose(
            arrays["conditional_intensity"][:, [0, 2]], [[1.0, 0.5]] * 2,
            rtol=1e-6,
        )
        assert arrays["hourly_region_count"].shape == (2, 4, N_FEATURES)
        assert arrays["hour_present"].all()
        assert lowest == pytest.approx(0.0)

    def test_completeness_table_lists_status(self) -> None:
        r'''Days are complete, incomplete or missing by their hours.'''
        present = np.array([[True] * 4, [True, False, True, True],
                            [False] * 4])

        table = extract.completeness_table(
            _days("2000-01-01", "2000-01-02", "2000-01-03"), present,
            _days("2000-01-01"),
        )

        assert table["status"].tolist() == [
            "complete", "incomplete", "missing",
        ]
        assert table["in_daily_metrics"].tolist() == [True, False, False]
        assert table["hours_found"].tolist()[2] == ""

    def test_merge_chunks_concatenates_daily_arrays(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The merged file holds the daily arrays of all chunks.'''
        stamps = _make_stamps("2000-01-01", 8)
        paths = []
        for day in ("2000-01-01", "2000-01-02"):
            arrays, lowest = extract.extract_chunk(
                _IdentitySAEStub(), _make_values(stamps), stamps, day, day,
                _make_mask(), "cpu",
            )
            paths.append(tmp_path / f"{day}.npz")
            extract.write_chunk(paths[-1], arrays, {"day": day}, lowest)

        extract.merge_chunks(paths, tmp_path / "all.npz", {"hours": [0]})

        with np.load(tmp_path / "all.npz") as data:
            assert set(extract.DAILY_KEYS) <= set(data.files)
            np.testing.assert_array_equal(
                data["days"], _days("2000-01-01", "2000-01-02"),
            )
            assert data["hours"].tolist() == [0]
            assert "hourly_region_count" not in data.files

    def test_chunk_is_current_compares_settings(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A chunk is reused only with identical settings.'''
        stamps = _make_stamps("2000-01-01", 4)
        arrays, lowest = extract.extract_chunk(
            _IdentitySAEStub(), _make_values(stamps), stamps,
            "2000-01-01", "2000-01-01", _make_mask(), "cpu",
        )
        path = tmp_path / "chunk.npz"

        extract.write_chunk(path, arrays, {"hours": [0, 6]}, lowest)

        assert extract.chunk_is_current(path, {"hours": [0, 6]})
        assert not extract.chunk_is_current(path, {"hours": [0]})

    def test_open_cache_reads_times_with_gaps(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A cache with a missing time opens with its times.'''
        stamps = _make_stamps("2000-01-01", 4, ("2000-01-01T06",))
        path = _create_cache(tmp_path, stamps)

        cache, times, mode, _ = extract.open_cache(path)

        assert cache.shape == (3, 512, N_FEATURES)
        np.testing.assert_array_equal(times, stamps)
        assert mode == "centered_mean_norm"

    def test_default_region_is_tm_sector(self) -> None:
        r'''The default token region is 0-60 E, 35-85 N.'''
        args = extract.build_parser().parse_args([])

        assert tuple(args.token_region) == comp.DEFAULT_TOKEN_REGION
        assert tuple(args.token_region) == (0.0, 60.0, 35.0, 85.0)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestExtractDailyMetricsErrors:
    r'''Invalid settings and inputs.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--hours", "3"], "hours"),
            (["--hours", "0", "0"], "repeat"),
            (["--min-active-hours", "5"], "min-active-hours"),
            (["--chunk-months", "0"], "chunk-months"),
            (["--min-active-tokens", "0"], "min-active-tokens"),
            (["--snapshots-per-batch", "0"], "snapshots-per-batch"),
            (["--token-region", "10", "0", "35", "85"], "extent"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid hours, thresholds and chunks raise ValueError.'''
        args = extract.build_parser().parse_args(extra)

        with pytest.raises(ValueError, match=match):
            extract._validate_args(args)

    def test_open_cache_requires_metadata(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A cache without metadata raises FileNotFoundError.'''
        np.save(tmp_path / "train.npy", np.zeros((1, 512, N_FEATURES)))

        with pytest.raises(FileNotFoundError, match="metadata"):
            extract.open_cache(tmp_path / "train.npy")

    def test_open_cache_rejects_time_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Metadata with another number of times raises ValueError.'''
        path = _create_cache(tmp_path, _make_stamps("2000-01-01", 2))
        np.savez(tmp_path / "train_meta.npz",
                 times=_make_stamps("2000-01-01", 3))

        with pytest.raises(ValueError, match="times for"):
            extract.open_cache(path)

    def test_hourly_grid_rejects_other_hours(self) -> None:
        r'''A snapshot outside the grid hours raises ValueError.'''
        stamps = np.array(["2000-01-01T03"], dtype="datetime64[h]")

        with pytest.raises(ValueError, match="outside"):
            extract.hourly_grid(
                stamps, np.zeros((1, 1)), np.zeros((1, 1)),
                pd.date_range("2000-01-01", periods=1),
            )

    def test_extract_chunk_rejects_empty_mask(self) -> None:
        r'''An empty token mask raises ValueError.'''
        stamps = _make_stamps("2000-01-01", 4)

        with pytest.raises(ValueError, match="no token"):
            extract.extract_chunk(
                _IdentitySAEStub(), _make_values(stamps), stamps,
                "2000-01-01", "2000-01-01", np.zeros(512, bool), "cpu",
            )

    def test_main_requires_sae_checkpoint(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing SAE checkpoint raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            extract.main(["--sae-path", str(tmp_path / "absent.pt")])

    def test_main_rejects_too_many_active_tokens(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''More active tokens than region tokens raises ValueError.'''
        with pytest.raises(ValueError, match="exceeds"):
            _run_main(
                tmp_path, monkeypatch, _make_stamps("2000-01-01", 4),
                "--min-active-tokens", "600",
            )

    def test_merge_chunks_requires_chunks(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Merging no chunk raises ValueError.'''
        with pytest.raises(ValueError, match="No chunk"):
            extract.merge_chunks([], tmp_path / "all.npz", {})


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestExtractDailyMetricsEdgeCases:
    r'''Chunks without data and period edges.'''

    def test_chunk_without_snapshot_is_all_missing(self) -> None:
        r'''A chunk beyond the cache has no daily row, only gaps.'''
        stamps = _make_stamps("2000-01-01", 4)

        arrays, lowest = extract.extract_chunk(
            _IdentitySAEStub(), _make_values(stamps), stamps,
            "2000-02-01", "2000-02-02", _make_mask(), "cpu",
        )

        assert arrays["intensity"].shape == (0, N_FEATURES)
        assert arrays["hour_present"].shape == (0, 4)
        assert not arrays["hourly_present"].any()
        assert (arrays["hourly_region_count"] == -1).all()
        assert lowest == np.inf

    def test_chunk_periods_single_day(self) -> None:
        r'''A one-day period is one chunk.'''
        chunks = extract.chunk_periods("2000-12-31", "2000-12-31")

        assert chunks == [(pd.Timestamp("2000-12-31"),
                           pd.Timestamp("2000-12-31"))]

    def test_chunk_periods_reject_reversed_period(self) -> None:
        r'''A start after the end raises ValueError.'''
        with pytest.raises(ValueError, match="after end"):
            extract.chunk_periods("2001-01-01", "2000-01-01")
