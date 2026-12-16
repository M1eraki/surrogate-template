# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/group_flow_times_by_dominant_feature.py.

Reuses the small strict flow test cache of the flow feature-map tests
-- two Euler steps stacked in blocks, 512 tokens, eight six-hourly
snapshots across a year boundary -- and a strict online SAE, then
groups the times of each step end to end: scores against direct
encoding of that step's block only, the period, the files and the
cross-step comparison; the climatology correlation of each step's
leading features against a synthetic 64 x 32 climatology, in one
figure for all steps; plus the parser defaults shared with the
deterministic scripts and the error conditions.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import group_flow_times_by_dominant_feature as gft
from evaluation.sae import group_times_by_dominant_feature as groups
from MyModel.interpret import load_sae_checkpoint
from tests.test_sae_plot_flow_feature_maps import (
    DICT_NAME,
    N_DICT,
    N_SNAPSHOTS,
    N_TOKENS,
    SEED,
    _create_flow_cache,
    _create_sae_checkpoint,
    _make_direct_codes,
    _make_meta,
    _make_stamps,
)


WHOLE = ["--start-time", "2020-12-31T12", "--end-time", "2021-01-02T12"]
WHOLE_STEM = "dominant_feature_groups_sum_20201231_20210102"
CORRELATION_STEM = "climatology_correlation_sum_20201231_20210102"
POSITIONS = 4
CLOSE = {"rtol": 1e-5, "atol": 1e-6}
LEVELS = np.array([500, 850], dtype=np.int32)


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

        scores, features, totals, mean = gft.score_times_with_mean(
            sae, rows, device, 3, "max", 5,
        )

        expected = groups.score_times(sae, rows, device, 3, "max", 5)
        np.testing.assert_array_equal(features, expected[1])
        np.testing.assert_allclose(scores, expected[0], **CLOSE)
        np.testing.assert_allclose(totals, expected[2], **CLOSE)
        assert mean.shape == (N_TOKENS, N_DICT)
        np.testing.assert_allclose(
            mean, _make_direct_codes(flow_run, 0).mean(axis=0), **CLOSE,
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
