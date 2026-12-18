# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/plot_flow_sae_position_maps_month_hour.py.

Reuses the small strict flow test cache of the flow feature-map tests
-- two Euler steps stacked in blocks, 512 tokens, eight six-hourly
snapshots across a year boundary -- and a strict online SAE.  The
composites of one step are checked end to end against direct encoding
of that step's block over one complete day (every hour of one month),
together with the selected groups, the written tables, the cross-check
against the dominant-feature groups, the redraw from saved plot data
and the error conditions.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest

# Internal modules
from MyModel.flow_sae import group_flow_times_by_dominant_feature as gft
from MyModel.flow_sae import plot_flow_sae_position_maps_month_hour as pmh
from evaluation.sae import plot_sae_peak_feature_weather as peak_weather
from evaluation.sae import plot_sae_position_feature_composites as composites
from tests.test_sae_plot_flow_feature_maps import (
    DICT_NAME,
    N_DICT,
    _create_flow_cache,
    _create_sae_checkpoint,
    _make_direct_codes,
)


# 2021-01-01 00 to 18 UTC: rows 2 to 5 of the test cache.
DAY = ["--start-time", "2021-01-01T00", "--end-time", "2021-01-02T00"]
DAY_ROWS = (2, 6)
WHOLE = ["--start-time", "2020-12-31T12", "--end-time", "2021-01-02T12"]
POSITION = 3
CLOSE = {"rtol": 1e-5, "atol": 1e-6}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_argv(flow_run: dict, *extra: str) -> list:
    r'''Return the arguments of a small, fast run on the test cache.'''
    return [
        "--cache-path", str(flow_run["cache_path"]),
        "--sae-path", str(flow_run["sae_path"]),
        "--output-dir", str(flow_run["output_dir"]),
        "--snapshots-per-batch", "3",
        "--device", "cpu",
        "--dpi", "20",
        *extra,
    ]


def _make_stem(step: int = 25) -> str:
    r'''Return the stem of the one-day period at a step.'''
    return f"position3_composites_sum_20210101_20210101_step{step:02d}"


def _make_position_features(
        flow_run: dict,
        block: int,
        position: int = POSITION,
) -> tuple:
    r'''Return the direct codes of the day and the feature at a position.'''
    codes = _make_direct_codes(flow_run, block, *DAY_ROWS)
    order = np.argsort(-codes.sum(axis=1), axis=1, kind="stable")
    return codes, order[:, position - 1]


def _load_npz(path: pathlib.Path) -> dict:
    r'''Return the arrays of an npz file.'''
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture()
def flow_run(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> dict:
    r'''
    Write a flow test cache and a strict SAE; draw maps without cartopy.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for attribute patching.

    Returns
    -------
    dict
        The ``cache_dir``, ``cache_path``, ``sae_path`` and the
        ``output_dir`` of the figures and tables.
    '''
    monkeypatch.setattr(peak_weather, "HAS_CARTOPY", False)
    cache_dir = tmp_path / "cache"
    cache_path = _create_flow_cache(cache_dir)
    sae_path = _create_sae_checkpoint(
        cache_dir / DICT_NAME / "sae_best.pt",
    )
    return {
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "sae_path": sae_path,
        "output_dir": tmp_path / "groups",
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFlowPositionMapsFunctional:
    r'''End-to-end tests for the flow rank-conditioned figure.'''

    def test_main_composites_match_direct_encoding(
            self,
            flow_run: dict,
    ) -> None:
        r'''Maps average each feature over the times it holds the rank.'''
        pmh.main(_make_argv(flow_run, *DAY))

        data = _load_npz(
            flow_run["output_dir"]
            / f"{_make_stem()}_maps_month_hour.npz"
        )
        codes, held = _make_position_features(flow_run, 1)
        assert data["features"].size >= 1
        for feature, count, field in zip(
                data["features"], data["counts"], data["mean_maps"],
        ):
            times = held == feature
            assert int(count) == int(times.sum())
            np.testing.assert_allclose(
                field,
                codes[times, :, feature].mean(axis=0).reshape(32, 16),
                **CLOSE,
            )
        assert int(data["position"]) == POSITION
        assert int(data["euler_step"]) == 25

    def test_main_draws_the_largest_groups(self, flow_run: dict) -> None:
        r'''Drawn features are the largest groups at the position.'''
        pmh.main(_make_argv(flow_run, *DAY))

        data = _load_npz(
            flow_run["output_dir"]
            / f"{_make_stem()}_maps_month_hour.npz"
        )
        _, held = _make_position_features(flow_run, 1)
        sizes = pd.Series(held).value_counts()
        drawn = [int(feature) for feature in data["features"]]
        assert len(drawn) == min(2, sizes.size)
        smallest = min(int(sizes[feature]) for feature in drawn)
        others = sizes.drop(drawn)
        assert others.empty or int(others.max()) <= smallest

    def test_main_writes_tables_figure_and_plot_data(
            self,
            flow_run: dict,
    ) -> None:
        r'''Groups, month/hour table, figure and its data are written.'''
        pmh.main(_make_argv(flow_run, *DAY))

        stem = _make_stem()
        for suffix in (
                "groups.csv", "month_hour.csv", "maps_month_hour.png",
                "maps_month_hour.npz",
        ):
            assert (flow_run["output_dir"] / f"{stem}_{suffix}").exists()
        table = pd.read_csv(flow_run["output_dir"] / f"{stem}_groups.csv")
        _, held = _make_position_features(flow_run, 1)
        assert dict(zip(table["feature"], table["n_times"])) == {
            int(feature): int(count)
            for feature, count in pd.Series(held).value_counts().items()
        }
        month_hour = pd.read_csv(
            flow_run["output_dir"] / f"{stem}_month_hour.csv"
        )
        assert sorted(month_hour["hour"].unique()) == [0, 6, 12, 18]
        assert set(month_hour["slot_times"]) == {1}

    def test_main_redraws_from_plot_data_without_cache(
            self,
            flow_run: dict,
    ) -> None:
        r'''--plot-data draws the figure without the cache or the SAE.'''
        pmh.main(_make_argv(flow_run, *DAY))
        flow_run["cache_path"].unlink()
        flow_run["sae_path"].unlink()
        redraw = flow_run["output_dir"] / "redraw.png"

        pmh.main([
            "--plot-data", str(
                flow_run["output_dir"]
                / f"{_make_stem()}_maps_month_hour.npz"
            ),
            "--output-dir", str(flow_run["output_dir"]),
            "--output-path", str(redraw),
            "--dpi", "20",
        ])

        assert redraw.exists()

    def test_main_checks_sizes_against_dominant_groups(
            self,
            flow_run: dict,
    ) -> None:
        r'''Group sizes agree with group_flow_times_by_dominant_feature.'''
        gft.main([
            "--cache-path", str(flow_run["cache_path"]),
            "--sae-path", str(flow_run["sae_path"]),
            "--output-dir", str(flow_run["output_dir"]),
            "--positions", "4", "--snapshots-per-batch", "3",
            "--device", "cpu", "--dpi", "20", "--correlation-positions",
            *DAY,
        ])
        groups_path = (
            flow_run["output_dir"]
            / "dominant_feature_groups_sum_20210101_20210101_step25_"
            "groups.csv"
        )

        pmh.main(_make_argv(flow_run, *DAY))

        written = pd.read_csv(groups_path)
        written.loc[written["position"] == POSITION, "n_times"] += 1
        written.to_csv(groups_path, index=False)
        with pytest.raises(ValueError, match="do not match"):
            pmh.main(_make_argv(flow_run, *DAY))


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFlowPositionMapsUnittest:
    r'''Isolated unit tests for the flow rank-conditioned helpers.'''

    def test_parser_defaults(self) -> None:
        r'''Step 25, position 3, two groups, the det period and score.'''
        args = pmh.build_parser().parse_args([])
        reference = composites.build_parser().parse_args([])

        assert (args.euler_step, args.position, args.max_features) == (
            25, 3, 2,
        )
        assert args.features is None
        assert args.cache_path == gft.CACHE_PATH
        assert args.sae_path == gft.SAE_PATH
        for name in (
                "start_time", "end_time", "peak_selection_mode",
                "snapshots_per_batch", "dpi",
        ):
            assert getattr(args, name) == getattr(reference, name)

    def test_select_features_takes_largest_or_chosen(self) -> None:
        r'''Largest groups by default; chosen features in their order.'''
        table = pd.DataFrame({"feature": [7, 3, 9], "n_times": [5, 3, 1]})

        assert pmh.select_features(table, 2) == [7, 3]
        assert pmh.select_features(table, 5) == [7, 3, 9]
        assert pmh.select_features(table, 1, [9, 7]) == [9, 7]

    def test_stem_appends_the_step(self) -> None:
        r'''The stem is the det stem with the step appended.'''
        stamps = np.array(
            ["2020-01-01T00", "2020-12-31T18"], dtype="datetime64[h]",
        )

        assert pmh._stem(3, "sum", stamps, 25) == (
            "position3_composites_sum_20200101_20201231_step25"
        )

    def test_check_group_counts_skips_missing_file_or_position(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without the file or the position nothing is compared.'''
        table = pd.DataFrame({"feature": [7], "n_times": [4]})
        path = tmp_path / "groups.csv"

        assert not pmh.check_group_counts(table, path, 3)
        pd.DataFrame({
            "position": [1], "feature": [7], "n_times": [4],
        }).to_csv(path, index=False)
        assert not pmh.check_group_counts(table, path, 3)

    def test_check_group_counts_accepts_equal_sizes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Equal sizes at the position pass.'''
        table = pd.DataFrame({"feature": [7, 3], "n_times": [3, 1]})
        path = tmp_path / "groups.csv"
        pd.DataFrame({
            "position": [3, 3, 1], "feature": [3, 7, 5],
            "n_times": [1, 3, 4],
        }).to_csv(path, index=False)

        assert pmh.check_group_counts(table, path, 3)

    def test_validate_month_hour_grid_accepts_full_grid(self) -> None:
        r'''Every hour of every month leaves no empty cell.'''
        stamps = np.arange(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2020-03-01T00", "h"),
            np.timedelta64(6, "h"),
        )

        pmh._validate_month_hour_grid(stamps)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFlowPositionMapsErrors:
    r'''Error condition tests for the flow rank-conditioned figure.'''

    def test_main_rejects_uncached_step(self, flow_run: dict) -> None:
        r'''A step the cache does not hold is refused.'''
        with pytest.raises(ValueError, match=r"\[3\] are not cached"):
            pmh.main(_make_argv(flow_run, *DAY, "--euler-step", "3"))

    def test_main_rejects_position_below_one(self, flow_run: dict) -> None:
        r'''--position below one is refused before any encoding.'''
        with pytest.raises(ValueError, match="--position must be"):
            pmh.main(_make_argv(flow_run, *DAY, "--position", "0"))

    def test_main_rejects_repeated_features(self, flow_run: dict) -> None:
        r'''A feature given twice is refused.'''
        with pytest.raises(ValueError, match="must be distinct"):
            pmh.main(_make_argv(flow_run, *DAY, "--features", "4", "4"))

    def test_main_rejects_feature_never_at_position(
            self,
            flow_run: dict,
    ) -> None:
        r'''A chosen feature that never holds the position is refused.'''
        _, held = _make_position_features(flow_run, 1)
        absent = min(set(range(N_DICT)) - set(held.tolist()))

        with pytest.raises(ValueError, match="never hold the position"):
            pmh.main(_make_argv(
                flow_run, *DAY, "--features", str(absent),
            ))

    def test_main_rejects_incomplete_month_hour_grid(
            self,
            flow_run: dict,
    ) -> None:
        r'''A period whose first month lacks hours is refused early.'''
        with pytest.raises(ValueError, match="month-by-hour"):
            pmh.main(_make_argv(flow_run, *WHOLE))

        assert not flow_run["output_dir"].exists()

    def test_main_rejects_missing_sae(self, flow_run: dict) -> None:
        r'''A missing SAE checkpoint is reported by name.'''
        argv = _make_argv(flow_run, *DAY)
        argv[argv.index("--sae-path") + 1] = str(
            flow_run["cache_dir"] / "missing.pt"
        )

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            pmh.main(argv)

    def test_check_group_counts_rejects_different_sizes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Different sizes at the position are reported.'''
        table = pd.DataFrame({"feature": [7, 3], "n_times": [3, 1]})
        path = tmp_path / "groups.csv"
        pd.DataFrame({
            "position": [3], "feature": [7], "n_times": [4],
        }).to_csv(path, index=False)

        with pytest.raises(ValueError, match="do not match"):
            pmh.check_group_counts(table, path, 3)

    def test_select_features_rejects_absent_feature(self) -> None:
        r'''A feature outside the groups is reported.'''
        table = pd.DataFrame({"feature": [7, 3], "n_times": [5, 3]})

        with pytest.raises(ValueError, match=r"\[9\] never hold"):
            pmh.select_features(table, 2, [7, 9])

    def test_load_plot_data_rejects_missing_or_incomplete_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Missing files and entries are reported.'''
        path = tmp_path / "plot.npz"
        with pytest.raises(FileNotFoundError, match="plot data"):
            pmh.load_plot_data(path)

        np.savez(path, features=np.array([1]))
        with pytest.raises(ValueError, match="lacks"):
            pmh.load_plot_data(path)

    def test_validate_month_hour_grid_rejects_missing_slot(self) -> None:
        r'''A month without one of the hours is refused.'''
        stamps = np.array(
            ["2020-12-31T18", "2021-01-01T00", "2021-01-01T06",
             "2021-01-01T12", "2021-01-01T18"],
            dtype="datetime64[h]",
        )

        with pytest.raises(ValueError, match="3 \\(month, hour\\) slots"):
            pmh._validate_month_hour_grid(stamps)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestFlowPositionMapsEdgeCases:
    r'''Boundary condition tests for the flow rank-conditioned figure.'''

    def test_main_single_feature(self, flow_run: dict) -> None:
        r'''--max-features 1 draws the largest group only.'''
        pmh.main(_make_argv(flow_run, *DAY, "--max-features", "1"))

        data = _load_npz(
            flow_run["output_dir"]
            / f"{_make_stem()}_maps_month_hour.npz"
        )
        _, held = _make_position_features(flow_run, 1)
        assert data["features"].size == 1
        assert int(data["counts"][0]) == int(
            pd.Series(held).value_counts().max()
        )

    def test_main_step_one_reads_first_block(self, flow_run: dict) -> None:
        r'''Step 1 composites the first block under its own stem.'''
        pmh.main(_make_argv(flow_run, *DAY, "--euler-step", "1"))

        data = _load_npz(
            flow_run["output_dir"]
            / f"{_make_stem(1)}_maps_month_hour.npz"
        )
        codes, held = _make_position_features(flow_run, 0)
        feature = int(data["features"][0])
        np.testing.assert_allclose(
            data["mean_maps"][0],
            codes[held == feature, :, feature].mean(axis=0).reshape(32, 16),
            **CLOSE,
        )
        assert int(data["euler_step"]) == 1

    def test_main_chosen_features_keep_their_order(
            self,
            flow_run: dict,
    ) -> None:
        r'''--features draws the chosen groups in the given order.'''
        _, held = _make_position_features(flow_run, 1)
        chosen = sorted(set(held.tolist()), reverse=True)

        pmh.main(_make_argv(
            flow_run, *DAY, "--features", *[str(f) for f in chosen],
        ))

        data = _load_npz(
            flow_run["output_dir"]
            / f"{_make_stem()}_maps_month_hour.npz"
        )
        assert data["features"].tolist() == chosen
