# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/group_flow_times_by_dominant_feature.py.

Reuses the small strict flow test cache of the flow feature-map tests
-- two Euler steps stacked in blocks, 512 tokens, eight six-hourly
snapshots across a year boundary -- and a strict online SAE, then
groups the times of each step end to end: scores against direct
encoding of that step's block only, the period, the files and the
cross-step comparison; the climatology correlation of each step's
leading features against a synthetic 64 x 32 climatology, in one
figure for all steps.  A three-step cache (steps 1, 13 and 25) checks
the tables of every step, the figure and correlation steps, the
comparison with the last step and the features stable across the
steps against direct encoding; synthetic activities check the stable
table and its figure.  Plus the parser defaults shared with the
deterministic scripts and the error conditions.
'''

# System modules
import pathlib
from typing import Optional

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import group_times_by_dominant_feature as groups
from MyModel.flow_sae import group_flow_times_by_dominant_feature as gft
from MyModel.interpret import load_sae_checkpoint
from tests.test_sae_plot_flow_feature_maps import (
    DICT_NAME,
    N_DICT,
    N_INPUT,
    N_SNAPSHOTS,
    N_TOKENS,
    SEED,
    _create_flow_cache,
    _create_sae_checkpoint,
    _make_direct_codes,
    _make_meta,
    _make_stamps,
    _make_unix_ns,
)


WHOLE = ["--start-time", "2020-12-31T12", "--end-time", "2021-01-02T12"]
WHOLE_STEM = "dominant_feature_groups_sum_20201231_20210102"
CORRELATION_STEM = "climatology_correlation_sum_20201231_20210102"
POSITIONS = 4
CLOSE = {"rtol": 1e-5, "atol": 1e-6}
LEVELS = np.array([500, 850], dtype=np.int32)
# Euler indices of the three-step cache: steps 1, 13 and 25.
THREE_STEPS = np.array([0, 12, 24])
THREE_LABEL = "steps01-13-25"
NO_CORRELATION = ("--correlation-positions",)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_argv(flow_run: dict, *extra: str) -> list:
    r'''Return the arguments of a small, fast run on the test cache.'''
    return [
        "--cache-path", str(flow_run["cache_path"]),
        "--sae-path", str(flow_run["sae_path"]),
        "--output-dir", str(flow_run["output_dir"]),
        "--clim-mean-path", str(flow_run["clim_mean_path"]),
        "--clim-path", str(flow_run["clim_path"]),
        "--positions", str(POSITIONS),
        "--snapshots-per-batch", "3",
        "--device", "cpu",
        "--dpi", "20",
        *extra,
    ]


def _read_times(flow_run: dict, stem: str, step: int) -> pd.DataFrame:
    r'''Read the time table written for a step.'''
    return pd.read_csv(
        flow_run["output_dir"] / f"{stem}_step{step:02d}_times.csv",
        parse_dates=["time"],
    )


def _read_summary(flow_run: dict, step: int) -> pd.DataFrame:
    r'''Read the summary table written for a step over WHOLE.'''
    return pd.read_csv(
        flow_run["output_dir"] / f"{WHOLE_STEM}_step{step:02d}_summary.csv"
    )


def _create_climatology(
        path: pathlib.Path,
        flip_latitude: bool = False,
) -> xr.Dataset:
    r'''Write a time-mean climatology on the 64 x 32 model grid.'''
    rng = np.random.default_rng(seed=SEED)
    latitude = np.linspace(-87.1875, 87.1875, 32)
    if flip_latitude:
        latitude = latitude[::-1]
    dataset = xr.Dataset(
        {
            "geopotential": (
                ("level", "longitude", "latitude"),
                rng.normal(size=(LEVELS.size, 64, 32)),
            ),
            "2m_temperature": (
                ("longitude", "latitude"),
                280.0 + rng.normal(size=(64, 32)),
            ),
        },
        coords={
            "level": LEVELS,
            "longitude": 5.625 * np.arange(64),
            "latitude": latitude,
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(path)
    return dataset


def _make_expected_r(
        flow_run: dict,
        block: int,
        feature: int,
        field: np.ndarray,
) -> float:
    r'''Return r of a feature's direct time-mean map and a pooled field.'''
    mean = _make_direct_codes(flow_run, block).mean(axis=0)
    return corr.pearson(mean[:, feature], corr.pool_to_tokens(field))


def _create_three_step_cache(cache_dir: pathlib.Path) -> pathlib.Path:
    r'''Write a strict flow test cache of Euler steps 1, 13 and 25.'''
    times = _make_stamps()
    rng = np.random.default_rng(seed=SEED)
    shape = (times.size, N_TOKENS, N_INPUT)
    blocks = [
        rng.normal(size=shape) + shift * rng.normal(size=N_INPUT)
        for shift in (0.0, 1.5, 3.0)
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        cache_dir / "test.npy",
        np.concatenate(blocks).astype(np.float32),
    )
    meta = _make_meta(times)
    meta.update({
        "n_snapshots": np.int64(THREE_STEPS.size * times.size),
        "times": np.tile(_make_unix_ns(times), THREE_STEPS.size),
        "cached_euler_steps": THREE_STEPS,
        "cached_pseudo_times": THREE_STEPS / 25.0,
    })
    np.savez(cache_dir / "test_meta.npz", **meta)
    return cache_dir / "test.npy"


def _make_activity(
        ranks: dict,
        n_active: Optional[dict] = None,
        n_times: int = 4,
) -> dict:
    r'''Return group_step activities with the given ranks per step.'''
    activity = {}
    for step, step_ranks in ranks.items():
        step_ranks = np.asarray(step_ranks, dtype=np.int64)
        counts = (n_active or {}).get(step, [n_times] * step_ranks.size)
        activity[step] = {
            "mean_sum": 100.0 / step_ranks,
            "rank": step_ranks,
            "n_active": np.asarray(counts, dtype=np.int64),
            "n_times": n_times,
        }
    return activity


def _read_three_step(run: dict, suffix: str) -> pd.DataFrame:
    r'''Read a cross-step table of the three-step run.'''
    return pd.read_csv(
        run["output_dir"] / f"{WHOLE_STEM}_{THREE_LABEL}_{suffix}.csv"
    )


def _make_token_fields() -> list:
    r'''Return two token fields in the layout of climatology_tokens.'''
    rng = np.random.default_rng(seed=SEED)
    fields = []
    for name, short, level in (
            ("geopotential", "Z", 500), ("2m_temperature", "T2m", None),
    ):
        values = rng.normal(size=N_TOKENS)
        fields.append({
            "variable": name, "short": short, "level": level,
            "values": values, "display": values,
        })
    return fields


@pytest.fixture()
def flow_run(tmp_path: pathlib.Path) -> dict:
    r'''
    Write a flow test cache and a strict SAE.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    dict
        The ``cache_dir``, ``cache_path``, ``sae_path``, the
        ``output_dir`` of the figures and tables, the time-mean
        ``climatology`` at ``clim_mean_path`` and a missing
        ``clim_path``.
    '''
    cache_dir = tmp_path / "cache"
    cache_path = _create_flow_cache(cache_dir)
    sae_path = _create_sae_checkpoint(
        cache_dir / DICT_NAME / "sae_best.pt",
    )
    clim_mean_path = tmp_path / "clim" / "climatology_time_mean.nc"
    return {
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "sae_path": sae_path,
        "output_dir": tmp_path / "groups",
        "clim_mean_path": clim_mean_path,
        "clim_path": tmp_path / "clim" / "missing.zarr",
        "climatology": _create_climatology(clim_mean_path),
    }


@pytest.fixture()
def three_step_run(tmp_path: pathlib.Path) -> dict:
    r'''
    Write a flow test cache of three Euler steps and a strict SAE.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    dict
        The ``cache_dir``, ``cache_path``, ``sae_path``, the
        ``output_dir`` and missing climatology paths: runs on it skip
        the correlation.
    '''
    cache_dir = tmp_path / "cache"
    cache_path = _create_three_step_cache(cache_dir)
    sae_path = _create_sae_checkpoint(
        cache_dir / DICT_NAME / "sae_best.pt",
    )
    return {
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "sae_path": sae_path,
        "output_dir": tmp_path / "groups",
        "clim_mean_path": tmp_path / "clim" / "missing.nc",
        "clim_path": tmp_path / "clim" / "missing.zarr",
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestGroupFlowTimesFunctional:
    r'''End-to-end tests for the per-step dominant-feature groups.'''

    def test_main_writes_tables_and_figures_per_step(
            self,
            flow_run: dict,
    ) -> None:
        r'''Every step gets the tables and figures of the det script.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        for step in (1, 25):
            stem = f"{WHOLE_STEM}_step{step:02d}"
            for suffix in (
                    "times.csv", "groups.csv", "summary.csv",
                    "positions1-2-3.png", "position4.png",
            ):
                assert (flow_run["output_dir"] / f"{stem}_{suffix}").exists()
        assert (
            flow_run["output_dir"]
            / f"{WHOLE_STEM}_steps01-25_comparison.csv"
        ).exists()

    def test_main_scores_each_step_from_its_own_block(
            self,
            flow_run: dict,
    ) -> None:
        r'''A step's ranking is that of its block's token sums only.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        for block, step in enumerate((1, 25)):
            times = _read_times(flow_run, WHOLE_STEM, step)
            sums = _make_direct_codes(flow_run, block).sum(axis=1)
            leading = np.sort(sums, axis=1)[:, ::-1]
            for position in range(1, POSITIONS + 2):
                scores = times[f"score_{position}"].to_numpy()
                features = times[f"feature_{position}"].to_numpy()
                np.testing.assert_allclose(
                    scores, leading[:, position - 1], **CLOSE,
                )
                np.testing.assert_allclose(
                    sums[np.arange(N_SNAPSHOTS), features], scores,
                    **CLOSE,
                )

    def test_main_groups_follow_the_deterministic_functions(
            self,
            flow_run: dict,
    ) -> None:
        r'''Group tables are the det script's tables of the time table.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        stem = f"{WHOLE_STEM}_step25"
        times = _read_times(flow_run, WHOLE_STEM, 25)
        written = pd.read_csv(flow_run["output_dir"] / f"{stem}_groups.csv")
        for position in range(1, POSITIONS + 1):
            expected = times.groupby(f"feature_{position}").size()
            table = written[written["position"] == position]
            assert dict(zip(table["feature"], table["n_times"])) == {
                int(feature): int(count)
                for feature, count in expected.items()
            }
            assert table["n_times"].is_monotonic_decreasing
        assert sorted(written["position"].unique()) == [1, 2, 3, 4]

    def test_main_period_restricts_both_steps(
            self,
            flow_run: dict,
    ) -> None:
        r'''--start-time and --end-time select the same times per step.'''
        gft.main(_make_argv(
            flow_run, "--start-time", "2021-01-01T00",
            "--end-time", "2021-01-02T00",
        ))

        stem = "dominant_feature_groups_sum_20210101_20210101"
        for block, step in enumerate((1, 25)):
            times = _read_times(flow_run, stem, step)
            sums = _make_direct_codes(
                flow_run, block, first=2, stop=6,
            ).sum(axis=1)
            assert times["time"].dt.hour.tolist() == [0, 6, 12, 18]
            np.testing.assert_allclose(
                times["score_1"].to_numpy(), sums.max(axis=1), **CLOSE,
            )

    def test_main_comparison_counts_shared_features(
            self,
            flow_run: dict,
    ) -> None:
        r'''The comparison holds the per-position agreement of the steps.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        early = _read_times(flow_run, WHOLE_STEM, 1)
        late = _read_times(flow_run, WHOLE_STEM, 25)
        comparison = pd.read_csv(
            flow_run["output_dir"]
            / f"{WHOLE_STEM}_steps01-25_comparison.csv"
        )
        assert comparison["position"].tolist() == [1, 2, 3, 4]
        assert set(comparison["step_a"]) == {1}
        assert set(comparison["step_b"]) == {25}
        for row in comparison.itertuples():
            column = f"feature_{row.position}"
            assert row.same_feature_fraction == pytest.approx(
                float((early[column] == late[column]).mean())
            )
            assert row.n_times == N_SNAPSHOTS

    def test_main_correlates_each_steps_leading_features(
            self,
            flow_run: dict,
    ) -> None:
        r'''r is that of each step's own largest groups at 1st and 2nd.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        table = pd.read_csv(
            flow_run["output_dir"] / f"{CORRELATION_STEM}_steps01-25.csv"
        )
        climatology = flow_run["climatology"]
        geopotential = climatology["geopotential"].transpose(
            "level", "longitude", "latitude",
        )
        fields = {
            ("geopotential", float(level)): geopotential.sel(
                level=level,
            ).values
            for level in LEVELS
        }
        fields[("2m_temperature", None)] = climatology[
            "2m_temperature"
        ].transpose("longitude", "latitude").values
        for block, step in enumerate((1, 25)):
            summary = _read_summary(flow_run, step).set_index("position")
            for position in (1, 2):
                feature = int(summary.loc[position, "largest_feature"])
                rows = table[
                    (table["step"] == step) & (table["position"] == position)
                ]
                assert set(rows["feature"]) == {feature}
                assert rows["group_fraction"].iloc[0] == pytest.approx(
                    summary.loc[position, "largest_fraction"]
                )
                for (variable, level), field in fields.items():
                    match = rows[rows["variable"] == variable]
                    if level is not None:
                        match = match[match["level"] == level]
                    assert len(match) == 1
                    assert match["r"].iloc[0] == pytest.approx(
                        _make_expected_r(flow_run, block, feature, field),
                        rel=1e-5, abs=1e-6,
                    )

    def test_main_draws_both_steps_in_one_r_figure(
            self,
            flow_run: dict,
    ) -> None:
        r'''One figure and one wide r table hold both steps, in order.'''
        gft.main(_make_argv(flow_run, *WHOLE))

        base = flow_run["output_dir"] / f"{CORRELATION_STEM}_steps01-25"
        wide = pd.read_csv(f"{base}_wide.csv")
        expected = ["short", "level"]
        for step in (1, 25):
            summary = _read_summary(flow_run, step).set_index("position")
            for position, ordinal in ((1, "1st"), (2, "2nd")):
                feature = int(summary.loc[position, "largest_feature"])
                expected.append(f"Step {step}, #{feature} ({ordinal})")
        assert wide.columns.tolist() == expected
        assert pathlib.Path(f"{base}.png").exists()
        names = [path.name for path in flow_run["output_dir"].iterdir()]
        assert not any("cosine" in name for name in names)
        assert not any("residual" in name for name in names)
        assert not any(name.endswith(".npz") for name in names)

    def test_main_correlation_steps_choose_the_panels(
            self,
            flow_run: dict,
    ) -> None:
        r'''--correlation-steps keeps the correlation of those steps.'''
        gft.main(_make_argv(flow_run, *WHOLE, "--correlation-steps", "25"))

        output = flow_run["output_dir"]
        wide = pd.read_csv(output / f"{CORRELATION_STEM}_step25_wide.csv")
        labels = wide.columns.tolist()[2:]
        assert len(labels) == 2
        assert all(label.startswith("Step 25, #") for label in labels)
        assert not (
            output / f"{CORRELATION_STEM}_steps01-25_wide.csv"
        ).exists()

    def test_main_three_steps_write_tables_of_every_step(
            self,
            three_step_run: dict,
    ) -> None:
        r'''Every step gets its tables; the first and last its figures.'''
        gft.main(_make_argv(three_step_run, *WHOLE, *NO_CORRELATION))

        output = three_step_run["output_dir"]
        for step in (1, 13, 25):
            for suffix in ("times.csv", "groups.csv", "summary.csv"):
                path = output / f"{WHOLE_STEM}_step{step:02d}_{suffix}"
                assert path.exists()
        figures = sorted(
            path.name for path in output.glob(f"{WHOLE_STEM}_step??_*.png")
        )
        assert figures == sorted(
            f"{WHOLE_STEM}_step{step:02d}_{name}"
            for step in (1, 25)
            for name in ("positions1-2-3.png", "position4.png")
        )
        assert (
            output / f"{WHOLE_STEM}_{THREE_LABEL}_stable_features.png"
        ).exists()

    def test_main_compares_every_step_with_the_last(
            self,
            three_step_run: dict,
    ) -> None:
        r'''Steps 1 and 13 are each compared with step 25.'''
        gft.main(_make_argv(three_step_run, *WHOLE, *NO_CORRELATION))

        comparison = _read_three_step(three_step_run, "comparison")
        pairs = sorted(set(zip(comparison["step_a"], comparison["step_b"])))
        assert pairs == [(1, 25), (13, 25)]
        late = _read_times(three_step_run, WHOLE_STEM, 25)
        for row in comparison.itertuples():
            early = _read_times(three_step_run, WHOLE_STEM, row.step_a)
            column = f"feature_{row.position}"
            assert row.same_feature_fraction == pytest.approx(
                float((early[column] == late[column]).mean())
            )

    def test_main_stable_features_match_direct_encoding(
            self,
            three_step_run: dict,
    ) -> None:
        r'''Active features, ranks and means are those of each block.'''
        gft.main(_make_argv(three_step_run, *WHOLE, *NO_CORRELATION))

        table = _read_three_step(three_step_run, "stable_features")
        sums = [
            _make_direct_codes(three_step_run, block).sum(axis=1)
            for block in range(THREE_STEPS.size)
        ]
        active = np.all([(step_sums > 0).all(axis=0) for step_sums in sums],
                        axis=0)
        assert sorted(table["feature"]) == np.flatnonzero(active).tolist()
        indexed = table.set_index("feature")
        features = indexed.index.to_numpy()
        for block, step in enumerate((1, 13, 25)):
            np.testing.assert_array_equal(
                indexed[f"rank_step{step:02d}"].to_numpy(),
                groups.total_ranks(sums[block].sum(axis=0))[features],
            )
            np.testing.assert_allclose(
                indexed[f"mean_sum_step{step:02d}"].to_numpy(),
                sums[block].mean(axis=0)[features], **CLOSE,
            )
        ranks = indexed[
            [f"rank_step{step:02d}" for step in (1, 13, 25)]
        ].to_numpy()
        np.testing.assert_array_equal(
            indexed["stable"].to_numpy(),
            ranks.max(axis=1) == ranks.min(axis=1),
        )

    def test_main_figure_steps_choose_the_drawn_steps(
            self,
            three_step_run: dict,
    ) -> None:
        r'''--figure-steps draws the group figures of those steps only.'''
        gft.main(_make_argv(
            three_step_run, *WHOLE, *NO_CORRELATION, "--figure-steps", "13",
        ))

        figures = sorted(
            path.name for path in three_step_run["output_dir"].glob(
                f"{WHOLE_STEM}_step??_*.png"
            )
        )
        assert figures == [
            f"{WHOLE_STEM}_step13_position4.png",
            f"{WHOLE_STEM}_step13_positions1-2-3.png",
        ]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestGroupFlowTimesUnittest:
    r'''Isolated unit tests for the per-step grouping helpers.'''

    def test_parser_defaults_match_deterministic_run(self) -> None:
        r'''Defaults are those of the det figures, positions 1 to 10.'''
        flow = gft.build_parser().parse_args([])
        reference = groups.build_parser().parse_args([])

        assert flow.positions == 10
        for name in (
                "start_time", "end_time", "peak_selection_mode",
                "top_groups", "combine_positions", "snapshots_per_batch",
                "dpi",
        ):
            assert getattr(flow, name) == getattr(reference, name)
        assert flow.peak_selection_mode == "sum"
        assert flow.euler_steps is None

    def test_parser_correlation_defaults(self) -> None:
        r'''Positions 1 and 2, climatology of the det correlation script.'''
        flow = gft.build_parser().parse_args([])
        reference = corr.build_parser().parse_args([])

        assert flow.correlation_positions == [1, 2]
        assert flow.clim_mean_path == reference.clim_mean_path
        assert flow.clim_path == reference.clim_path

    def test_period_stem_names_mode_and_dates(self) -> None:
        r'''The stem follows the det script's file names.'''
        stem = gft._period_stem("max", _make_stamps())

        assert stem == "dominant_feature_groups_max_20201231_20210102"

    def test_period_stem_takes_correlation_prefix(self) -> None:
        r'''The correlation stem follows the det correlation script.'''
        stem = gft._period_stem(
            "sum", _make_stamps(), "climatology_correlation",
        )

        assert stem == CORRELATION_STEM

    def test_steps_label_names_one_or_more_steps(self) -> None:
        r'''One step is step<nn>; several are steps<nn>-<nn>.'''
        assert gft._steps_label([25, 1]) == "steps01-25"
        assert gft._steps_label([1]) == "step01"

    def test_score_times_with_mean_matches_score_times(
            self,
            flow_run: dict,
    ) -> None:
        r'''Scores equal score_times; the mean is the direct time mean.'''
        sae = load_sae_checkpoint(str(flow_run["sae_path"]))
        rows = np.load(flow_run["cache_path"])[:N_SNAPSHOTS]
        device = torch.device("cpu")

        scores, features, totals, mean, active = gft.score_times_with_mean(
            sae, rows, device, 3, "max", 5,
        )

        expected = groups.score_times(sae, rows, device, 3, "max", 5)
        codes = _make_direct_codes(flow_run, 0)
        np.testing.assert_array_equal(features, expected[1])
        np.testing.assert_allclose(scores, expected[0], **CLOSE)
        np.testing.assert_allclose(totals, expected[2], **CLOSE)
        assert mean.shape == (N_TOKENS, N_DICT)
        np.testing.assert_allclose(mean, codes.mean(axis=0), **CLOSE)
        np.testing.assert_array_equal(
            active, (codes.sum(axis=1) > 0).sum(axis=0),
        )

    def test_correlation_features_take_largest_groups(self) -> None:
        r'''Each position gives its largest group's feature and share.'''
        summary = pd.DataFrame({
            "position": [1, 2, 3],
            "largest_feature": [7, 3, 9],
            "largest_fraction": [1.0, 0.75, 0.5],
        })

        chosen = gft.correlation_features(summary, [2, 1])

        assert chosen == [(2, 3, 0.75), (1, 7, 1.0)]

    def test_step_correlation_table_labels_and_values(self) -> None:
        r'''Labels name step and position; r is over the tokens.'''
        rng = np.random.default_rng(seed=SEED)
        mean = rng.normal(size=(N_TOKENS, 4))
        fields = _make_token_fields()
        token_lat = np.linspace(-80.0, 80.0, N_TOKENS)

        table = gft.step_correlation_table(
            25, [(1, 2, 1.0), (2, 0, 0.5)], mean, fields, token_lat,
        )

        assert list(dict.fromkeys(table["label"])) == [
            "Step 25, #2 (1st)", "Step 25, #0 (2nd)",
        ]
        assert table.columns.tolist()[:3] == [
            "step", "position", "group_fraction",
        ]
        assert set(table["step"]) == {25}
        assert table["position"].tolist() == [1, 1, 2, 2]
        assert table["group_fraction"].tolist() == [1.0, 1.0, 0.5, 0.5]
        assert table["r"].iloc[0] == pytest.approx(
            corr.pearson(mean[:, 2], fields[0]["values"])
        )
        assert table["r"].iloc[3] == pytest.approx(
            corr.pearson(mean[:, 0], fields[1]["values"])
        )

    def test_write_correlations_writes_r_outputs_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The long table, the wide r table and one figure are written.'''
        rng = np.random.default_rng(seed=SEED)
        table = pd.concat([
            gft.step_correlation_table(
                step, [(1, 1, 1.0), (2, 3, 0.5)],
                rng.normal(size=(N_TOKENS, 4)), _make_token_fields(),
                np.zeros(N_TOKENS),
            )
            for step in (1, 25)
        ], ignore_index=True)

        paths = gft.write_correlations(table, tmp_path / "corr", dpi=20)

        assert [path.name for path in paths] == [
            "corr.csv", "corr_wide.csv", "corr.png",
        ]
        assert all(path.exists() for path in paths)
        wide = pd.read_csv(paths[1])
        np.testing.assert_allclose(
            wide["Step 25, #3 (2nd)"].to_numpy(),
            table.loc[table["label"] == "Step 25, #3 (2nd)", "r"].to_numpy(),
        )
        assert sorted(path.name for path in tmp_path.iterdir()) == [
            "corr.csv", "corr.png", "corr_wide.csv",
        ]

    def test_matches_reference_period_only_for_2020(self) -> None:
        r'''Only calendar 2020 is the deterministic period.'''
        assert gft._matches_reference_period(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2021-01-01T00", "h"),
        )
        assert not gft._matches_reference_period(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2022-01-01T00", "h"),
        )

    def test_compare_steps_counts_agreement_per_position(self) -> None:
        r'''Agreement is the share of times with the same feature.'''
        stamps = _make_stamps(4)
        early = groups.time_table(
            stamps, np.ones((4, 3)),
            np.array([[5, 1, 2], [5, 2, 1], [5, 1, 2], [6, 1, 2]]),
        )
        late = groups.time_table(
            stamps, np.ones((4, 3)),
            np.array([[5, 1, 2], [6, 1, 2], [6, 1, 2], [6, 2, 1]]),
        )
        ranks = np.arange(1, 8)
        summaries = {
            step: groups.summary_table(pd.concat(
                [groups.group_table(table, ranks, p) for p in (1, 2)],
                ignore_index=True,
            ))
            for step, table in ((1, early), (25, late))
        }

        comparison = gft.compare_steps({1: early, 25: late}, summaries)

        assert comparison["same_feature_fraction"].tolist() == [0.5, 0.5]
        assert comparison["largest_feature_a"].tolist() == [5, 1]
        assert comparison["largest_feature_b"].tolist() == [6, 1]
        assert comparison["n_groups_a"].tolist() == [2, 2]

    def test_render_step_draws_combined_and_single_positions(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Combined positions share a figure; the rest get their own.'''
        stamps = _make_stamps(4)
        times = groups.time_table(
            stamps, np.ones((4, 3)),
            np.array([[5, 1, 2], [5, 2, 1], [5, 1, 2], [6, 1, 2]]),
        )
        table = pd.concat(
            [groups.group_table(times, np.arange(1, 8), p)
             for p in (1, 2)],
            ignore_index=True,
        )

        written = gft.render_step(table, [1, 9], "stem", tmp_path, dpi=20)

        assert [path.name for path in written] == [
            "stem_positions1.png", "stem_position2.png",
        ]
        assert all(path.exists() for path in written)

    def test_parser_defaults_read_the_all_step_cache(self) -> None:
        r'''The all-step cache, first and last step, the same rank.'''
        args = gft.build_parser().parse_args([])

        assert args.cache_path == gft.ALL_STEPS_CACHE_PATH
        assert gft.ALL_STEPS_CACHE_PATH.parts[-4:] == (
            "flow_sae", "layer7_flow003_strict", "all_steps", "test.npy",
        )
        assert args.figure_steps is None
        assert args.correlation_steps is None
        assert (args.rank_tolerance, args.background_top) == (0, 20)

    def test_resolve_steps_defaults_to_first_and_last(self) -> None:
        r'''None takes the ends; given steps are kept if selected.'''
        cached = [1, 13, 25]

        assert gft._resolve_steps(None, [25, 1, 13], cached, "-x") == [1, 25]
        assert gft._resolve_steps(None, [13], cached, "-x") == [13]
        assert gft._resolve_steps([13, 25], [1, 13], cached, "-x") == [13]
        assert gft._resolve_steps([], [1, 13], cached, "-x") == []

    def test_steps_label_names_consecutive_steps(self) -> None:
        r'''Three or more consecutive steps are named by their ends.'''
        assert gft._steps_label(range(1, 26)) == "steps01to25"
        assert gft._steps_label([1, 13, 25]) == "steps01-13-25"
        assert gft._steps_label([24, 25]) == "steps24-25"

    def test_compare_steps_pairs_every_step_with_reference(self) -> None:
        r'''With a reference, every other step is compared with it.'''
        stamps = _make_stamps(4)
        features = {
            1: [[5, 1], [5, 2], [5, 1], [6, 1]],
            13: [[5, 1], [6, 1], [6, 1], [6, 2]],
            25: [[5, 2], [5, 1], [6, 1], [6, 1]],
        }
        tables = {
            step: groups.time_table(
                stamps, np.ones((4, 2)), np.array(step_features),
            )
            for step, step_features in features.items()
        }
        summaries = {
            step: groups.summary_table(
                groups.group_table(table, np.arange(1, 8), 1),
            )
            for step, table in tables.items()
        }

        comparison = gft.compare_steps(tables, summaries, reference=25)

        assert list(zip(comparison["step_a"], comparison["step_b"])) == [
            (1, 25), (13, 25),
        ]
        assert comparison["same_feature_fraction"].tolist() == [0.75, 0.75]

    def test_stable_feature_table_keeps_features_active_throughout(
            self,
    ) -> None:
        r'''Only features active at every step are listed, by mean rank.'''
        activity = _make_activity(
            {1: [1, 2, 3, 4], 13: [1, 3, 2, 4], 25: [1, 2, 4, 3]},
            n_active={13: [4, 4, 4, 3]},
        )

        table = gft.stable_feature_table(activity)

        assert table["feature"].tolist() == [0, 1, 2]
        assert table["stable"].tolist() == [True, False, False]
        assert table["rank_spread"].tolist() == [0, 1, 2]
        assert table.columns.tolist()[6:] == [
            "rank_step01", "rank_step13", "rank_step25",
            "mean_sum_step01", "mean_sum_step13", "mean_sum_step25",
        ]
        np.testing.assert_allclose(
            table["mean_sum_step13"].to_numpy(), [100.0, 100.0 / 3, 50.0],
        )

    def test_stable_feature_table_tolerance_widens_stability(self) -> None:
        r'''A tolerance of 1 also keeps ranks that move by one.'''
        activity = _make_activity(
            {1: [1, 2, 3], 13: [1, 3, 2], 25: [1, 2, 4]},
        )

        table = gft.stable_feature_table(activity, tolerance=1)

        assert table["stable"].tolist() == [True, True, False]

    def test_plot_stable_features_draws_stable_and_background(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Stable features in colour; near ones in grey; far ones not.'''
        table = gft.stable_feature_table(
            _make_activity({1: [1, 2, 3, 40], 25: [1, 3, 2, 41]}),
        )

        figure = gft.plot_stable_features(
            table, [1, 25], tmp_path / "stable.png", background_top=3,
            dpi=20,
        )

        rank_axis, sum_axis = figure.axes
        lines = rank_axis.get_lines()
        assert [line.get_color() for line in lines] == [
            gft.BACKGROUND_COLOR, gft.BACKGROUND_COLOR, gft.STABLE_COLORS[0],
        ]
        np.testing.assert_allclose(lines[2].get_ydata(), [1.0, 1.0])
        np.testing.assert_allclose(
            sum_axis.get_lines()[2].get_ydata(), [100.0, 100.0],
        )
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert labels == [
            "#0 (rank 1)",
            "Other features active throughout, best rank <= 3",
        ]
        assert rank_axis.yaxis_inverted()
        assert rank_axis.get_yscale() == "linear"
        assert sum_axis.get_yscale() == "log"
        assert (tmp_path / "stable.png").exists()
        plt.close(figure)

    def test_plot_stable_features_uses_log_axis_for_far_ranks(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Ranks beyond LOG_RANK_ABOVE are drawn on a log axis.'''
        table = gft.stable_feature_table(
            _make_activity({1: [1, 50], 25: [1, 60]}),
        )

        figure = gft.plot_stable_features(
            table, [1, 25], tmp_path / "stable.png", background_top=100,
            dpi=20,
        )

        assert figure.axes[0].get_yscale() == "log"
        assert figure.axes[0].yaxis_inverted()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestGroupFlowTimesErrors:
    r'''Error condition tests for the per-step grouping.'''

    def test_main_rejects_uncached_step(self, flow_run: dict) -> None:
        r'''A step the cache does not hold is refused.'''
        with pytest.raises(ValueError, match=r"\[3\] are not cached"):
            gft.main(_make_argv(flow_run, *WHOLE, "--euler-steps", "3"))

    def test_main_rejects_period_beyond_cache(self, flow_run: dict) -> None:
        r'''A period with times the cache lacks is refused.'''
        with pytest.raises(ValueError, match="complete continuous"):
            gft.main(_make_argv(
                flow_run, "--start-time", "2020-12-31T00",
                "--end-time", "2021-01-02T12",
            ))

    def test_main_rejects_positions_below_one(self, flow_run: dict) -> None:
        r'''--positions below one is refused before any encoding.'''
        argv = _make_argv(flow_run, *WHOLE)
        argv[argv.index("--positions") + 1] = "0"

        with pytest.raises(ValueError, match="--positions"):
            gft.main(argv)

    def test_main_rejects_missing_sae(self, flow_run: dict) -> None:
        r'''A missing SAE checkpoint is reported by name.'''
        argv = _make_argv(flow_run, *WHOLE)
        argv[argv.index("--sae-path") + 1] = str(
            flow_run["cache_dir"] / "missing.pt"
        )

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            gft.main(argv)

    def test_main_rejects_deterministic_cache(self, flow_run: dict) -> None:
        r'''A cache that is not a flow cache is refused.'''
        np.savez(
            flow_run["cache_dir"] / "test_meta.npz",
            **_make_meta(_make_stamps(), model_kind=np.asarray("det")),
        )

        with pytest.raises(ValueError, match="not a flow cache"):
            gft.main(_make_argv(flow_run, *WHOLE))

    def test_main_rejects_sae_of_other_normalisation(
            self,
            flow_run: dict,
    ) -> None:
        r'''An SAE trained in another space does not encode the cache.'''
        _create_sae_checkpoint(
            flow_run["sae_path"], mode="sample_centered_unit_norm",
        )

        with pytest.raises(ValueError, match="normalisation mode"):
            gft.main(_make_argv(flow_run, *WHOLE))

    def test_load_flow_cache_rejects_missing_cache(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing cache file is reported.'''
        with pytest.raises(FileNotFoundError, match="Missing cache"):
            gft.load_flow_cache(tmp_path / "test.npy", 7)

    def test_group_step_rejects_misaligned_times(self) -> None:
        r'''Rows and times of different lengths are refused.'''

        class _SaeStub:
            n_dict = N_DICT

        with pytest.raises(ValueError, match="3 rows but 2 times"):
            gft.group_step(
                _SaeStub(), np.zeros((3, 512, 8)), _make_stamps(2),
                "cpu", 2,
            )

    def test_compare_steps_rejects_different_times(self) -> None:
        r'''Steps over different times cannot be compared.'''
        features = np.array([[5, 1], [5, 2]])
        early = groups.time_table(
            _make_stamps(2), np.ones((2, 2)), features,
        )
        late = groups.time_table(
            _make_stamps(3)[1:], np.ones((2, 2)), features,
        )

        with pytest.raises(ValueError, match="different times"):
            gft.compare_steps({1: early, 25: late}, {})

    def test_main_rejects_correlation_position_not_grouped(
            self,
            flow_run: dict,
    ) -> None:
        r'''A correlation position beyond --positions is refused.'''
        with pytest.raises(ValueError, match="must lie in \\[1, 4\\]"):
            gft.main(_make_argv(
                flow_run, *WHOLE, "--correlation-positions", "1", "5",
            ))

    def test_main_rejects_repeated_correlation_positions(
            self,
            flow_run: dict,
    ) -> None:
        r'''A correlation position given twice is refused.'''
        with pytest.raises(ValueError, match="must be distinct"):
            gft.main(_make_argv(
                flow_run, *WHOLE, "--correlation-positions", "2", "2",
            ))

    def test_main_rejects_misaligned_climatology(
            self,
            flow_run: dict,
    ) -> None:
        r'''A climatology flipped in latitude does not match the tokens.'''
        _create_climatology(flow_run["clim_mean_path"], flip_latitude=True)

        with pytest.raises(ValueError, match="token layout"):
            gft.main(_make_argv(flow_run, *WHOLE))

        assert not flow_run["output_dir"].joinpath(
            f"{WHOLE_STEM}_step01_times.csv"
        ).exists()

    def test_main_rejects_missing_climatology(self, flow_run: dict) -> None:
        r'''Without either climatology the correlation cannot run.'''
        flow_run["clim_mean_path"].unlink()

        with pytest.raises(FileNotFoundError, match="Neither"):
            gft.main(_make_argv(flow_run, *WHOLE))

    def test_correlation_features_rejects_ungrouped_position(self) -> None:
        r'''A position missing from the summary is reported.'''
        summary = pd.DataFrame({
            "position": [1, 2],
            "largest_feature": [7, 3],
            "largest_fraction": [1.0, 0.5],
        })

        with pytest.raises(ValueError, match="Position 3 was not grouped"):
            gft.correlation_features(summary, [1, 3])

    def test_wide_table_rejects_different_fields(self) -> None:
        r'''Labels over different fields cannot share the rows.'''
        table = pd.DataFrame({
            "label": ["#1", "#1", "#2", "#2"],
            "short": ["Z", "T2m", "Z", "U10"],
            "level": pd.array([500, None, 500, None], dtype="Int64"),
            "r": [0.5, 0.1, -0.2, 0.3],
        })

        with pytest.raises(ValueError, match="other fields"):
            gft._wide_table(table)

    def test_score_times_with_mean_rejects_empty_cache(self) -> None:
        r'''An empty period has no time mean.'''

        class _SaeStub:
            n_dict = N_DICT

        with pytest.raises(ValueError, match="no snapshot"):
            gft.score_times_with_mean(
                _SaeStub(), np.zeros((0, N_TOKENS, 8)), "cpu", 2,
            )

    def test_score_times_with_mean_rejects_unknown_mode(self) -> None:
        r'''Only max and sum order the features.'''

        class _SaeStub:
            n_dict = N_DICT

        with pytest.raises(ValueError, match="'max' or 'sum'"):
            gft.score_times_with_mean(
                _SaeStub(), np.zeros((2, N_TOKENS, 8)), "cpu", 2, "mean",
            )

    def test_main_rejects_uncached_figure_step(self, flow_run: dict) -> None:
        r'''A figure step the cache does not hold is refused.'''
        with pytest.raises(
                ValueError, match=r"--figure-steps \[3\] are not cached",
        ):
            gft.main(_make_argv(flow_run, *WHOLE, "--figure-steps", "3"))

    def test_main_rejects_uncached_correlation_step(
            self,
            flow_run: dict,
    ) -> None:
        r'''A correlation step the cache does not hold is refused.'''
        with pytest.raises(
                ValueError, match=r"--correlation-steps \[7\] are not cached",
        ):
            gft.main(_make_argv(
                flow_run, *WHOLE, "--correlation-steps", "7",
            ))

    def test_main_rejects_negative_rank_tolerance(
            self,
            flow_run: dict,
    ) -> None:
        r'''A negative rank tolerance is refused before any encoding.'''
        with pytest.raises(
                ValueError, match="--rank-tolerance must be at least 0",
        ):
            gft.main(_make_argv(flow_run, *WHOLE, "--rank-tolerance", "-1"))

    def test_stable_feature_table_rejects_unequal_times(self) -> None:
        r'''Steps over different numbers of times cannot be compared.'''
        activity = _make_activity({1: [1, 2]})
        activity.update(_make_activity({25: [1, 2]}, n_times=5))

        with pytest.raises(ValueError, match="different numbers of times"):
            gft.stable_feature_table(activity)

    def test_stable_feature_table_rejects_negative_tolerance(self) -> None:
        r'''A negative tolerance is refused.'''
        with pytest.raises(ValueError, match="at least 0"):
            gft.stable_feature_table(_make_activity({1: [1]}), -1)

    def test_stable_feature_table_rejects_no_step(self) -> None:
        r'''Without a step there is nothing to compare.'''
        with pytest.raises(ValueError, match="No step"):
            gft.stable_feature_table({})

    def test_compare_steps_rejects_ungrouped_reference(self) -> None:
        r'''The reference has to be one of the grouped steps.'''
        times = groups.time_table(
            _make_stamps(2), np.ones((2, 2)), np.array([[5, 1], [5, 2]]),
        )

        with pytest.raises(ValueError, match="Reference step 25"):
            gft.compare_steps({1: times}, {}, reference=25)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestGroupFlowTimesEdgeCases:
    r'''Boundary condition tests for the per-step grouping.'''

    def test_main_single_step_writes_no_comparison(
            self,
            flow_run: dict,
    ) -> None:
        r'''With one step there is nothing to compare.'''
        gft.main(_make_argv(flow_run, *WHOLE, "--euler-steps", "25"))

        names = sorted(path.name for path in flow_run["output_dir"].iterdir())
        assert not any("comparison" in name for name in names)
        assert not any("step01" in name for name in names)
        assert f"{WHOLE_STEM}_step25_groups.csv" in names

    def test_main_without_combined_positions_draws_each_alone(
            self,
            flow_run: dict,
    ) -> None:
        r'''An empty --combine-positions gives every position a figure.'''
        argv = _make_argv(
            flow_run, *WHOLE, "--euler-steps", "1",
            "--combine-positions",
        )
        argv[argv.index("--positions") + 1] = "2"

        gft.main(argv)

        figures = sorted(
            path.name
            for path in flow_run["output_dir"].glob(f"{WHOLE_STEM}*.png")
        )
        assert figures == [
            f"{WHOLE_STEM}_step01_position1.png",
            f"{WHOLE_STEM}_step01_position2.png",
        ]

    def test_main_without_correlation_positions_skips_climatology(
            self,
            flow_run: dict,
    ) -> None:
        r'''An empty --correlation-positions neither reads nor writes it.'''
        flow_run["clim_mean_path"].unlink()

        gft.main(_make_argv(flow_run, *WHOLE, "--correlation-positions"))

        names = [path.name for path in flow_run["output_dir"].iterdir()]
        assert not any(name.startswith("climatology") for name in names)
        assert f"{WHOLE_STEM}_step25_groups.csv" in names

    def test_main_single_step_correlation_has_two_panels(
            self,
            flow_run: dict,
    ) -> None:
        r'''With one step the figure has its two positions only.'''
        gft.main(_make_argv(flow_run, *WHOLE, "--euler-steps", "25"))

        base = flow_run["output_dir"] / f"{CORRELATION_STEM}_step25"
        wide = pd.read_csv(f"{base}_wide.csv")
        labels = wide.columns.tolist()[2:]
        assert len(labels) == 2
        assert all(label.startswith("Step 25, #") for label in labels)
        assert pathlib.Path(f"{base}.png").exists()

    def test_main_single_correlation_position(self, flow_run: dict) -> None:
        r'''One position gives one panel per step.'''
        gft.main(_make_argv(
            flow_run, *WHOLE, "--correlation-positions", "1",
        ))

        wide = pd.read_csv(
            flow_run["output_dir"]
            / f"{CORRELATION_STEM}_steps01-25_wide.csv"
        )
        labels = wide.columns.tolist()[2:]
        assert [label.split(",")[0] for label in labels] == [
            "Step 1", "Step 25",
        ]
        assert all(label.endswith("(1st)") for label in labels)

    def test_main_without_figure_steps_draws_only_stable_figure(
            self,
            three_step_run: dict,
    ) -> None:
        r'''An empty --figure-steps leaves the stable figure alone.'''
        gft.main(_make_argv(
            three_step_run, *WHOLE, *NO_CORRELATION, "--figure-steps",
        ))

        output = three_step_run["output_dir"]
        figures = sorted(path.name for path in output.glob("*.png"))
        assert figures == [f"{WHOLE_STEM}_{THREE_LABEL}_stable_features.png"]
        assert (output / f"{WHOLE_STEM}_step13_groups.csv").exists()

    def test_stable_feature_table_without_active_feature_is_empty(
            self,
    ) -> None:
        r'''No feature active at every time gives an empty table.'''
        activity = _make_activity(
            {1: [1, 2], 25: [2, 1]}, n_active={1: [3, 0]},
        )

        table = gft.stable_feature_table(activity)

        assert table.empty
        assert "rank_step01" in table.columns
        assert "mean_sum_step25" in table.columns

    def test_plot_stable_features_without_features_says_so(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An empty table draws a figure that says why it is empty.'''
        table = gft.stable_feature_table(
            _make_activity({1: [1, 2], 25: [2, 1]}, n_active={1: [0, 0]}),
        )

        figure = gft.plot_stable_features(
            table, [1, 25], tmp_path / "empty.png", dpi=20,
        )

        texts = [text.get_text() for text in figure.axes[0].texts]
        assert texts == ["No feature is active at every time and step"]
        assert figure.legends == []
        assert (tmp_path / "empty.png").exists()
        plt.close(figure)

    def test_plot_stable_features_without_drawn_feature_says_so(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Features neither stable nor near the top leave a message.'''
        table = gft.stable_feature_table(
            _make_activity({1: [5, 6], 25: [6, 5]}),
        )

        figure = gft.plot_stable_features(
            table, [1, 25], tmp_path / "none.png", background_top=1,
            dpi=20,
        )

        texts = [text.get_text() for text in figure.axes[1].texts]
        assert texts == ["No feature to draw"]
        assert figure.axes[0].get_title() == (
            "0 stable of 2 features active throughout"
        )
        plt.close(figure)
