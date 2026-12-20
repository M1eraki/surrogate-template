# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/group_times_by_dominant_feature.py.

Covers the top-n scoring, the total ranking, the per-time, per-group
and per-position tables and the two-panel figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import group_times_by_dominant_feature as groups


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

def _make_times(
        first: list[int],
        second: list[int] | None = None,
) -> pd.DataFrame:
    r'''Daily time table with the given 1st and 2nd features.'''
    stamps = (
        np.datetime64("2020-01-30T00", "h")
        + np.arange(len(first)) * np.timedelta64(24, "h")
    )
    second = [0] * len(first) if second is None else second
    top_features = np.stack([np.asarray(first), np.asarray(second)], axis=1)
    top_scores = np.tile([4.0, 1.0], (len(first), 1))
    return groups.time_table(stamps, top_scores, top_features)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestDominantGroupsUnittest:
    r'''Isolated tests for scoring and tables.'''

    def test_score_times_sum_and_max_order_features_differently(
            self,
    ) -> None:
        r'''A broad weak feature wins the sum, a sharp one the max.'''
        cache = np.zeros((1, 4, 3), dtype=np.float32)
        cache[0, :, 0] = 1.0
        cache[0, 0, 1] = 3.0
        cache[0, 1, 2] = 0.5

        sum_scores, sum_features, totals = groups.score_times(
            _IdentitySAEStub(), cache, "cpu", 1, "sum", 3,
        )
        max_scores, max_features, _ = groups.score_times(
            _IdentitySAEStub(), cache, "cpu", 1, "max", 3,
        )

        np.testing.assert_array_equal(sum_features, [[0, 1, 2]])
        np.testing.assert_allclose(sum_scores, [[4.0, 3.0, 0.5]])
        np.testing.assert_array_equal(max_features, [[1, 0, 2]])
        np.testing.assert_allclose(max_scores, [[3.0, 1.0, 0.5]])
        np.testing.assert_allclose(totals, [4.0, 3.0, 0.5])

    def test_total_ranks_follow_descending_totals(self) -> None:
        r'''The largest total is rank 1.'''
        np.testing.assert_array_equal(
            groups.total_ranks(np.array([2.0, 9.0, 5.0])), [3, 1, 2],
        )

    def test_time_table_has_one_column_pair_per_position(self) -> None:
        r'''feature_r and score_r hold position r, largest first.'''
        table = groups.time_table(
            np.array(["2020-01-01T00"], dtype="datetime64[h]"),
            np.array([[4.0, 2.0, 1.0]]), np.array([[7, 3, 5]]),
        )

        assert [table[f"feature_{r}"].item() for r in (1, 2, 3)] == [
            7, 3, 5,
        ]
        assert table["score_3"].item() == pytest.approx(1.0)

    def test_group_table_counts_sizes_and_months(self) -> None:
        r'''Position-1 groups are ordered by size, counted per month.'''
        times = _make_times([5, 2, 5, 5])

        table = groups.group_table(times, np.arange(1, 7), 1)

        assert table["feature"].tolist() == [5, 2]
        assert table["n_times"].tolist() == [3, 1]
        assert table["group"].tolist() == [1, 2]
        assert table.loc[0, "m01"] == 1
        assert table.loc[0, "m02"] == 2
        assert table["fraction"].sum() == pytest.approx(1.0)
        assert table.loc[0, "total_rank"] == 6
        np.testing.assert_allclose(table["mean_next_ratio"], 0.25)

    def test_group_table_groups_by_the_requested_position(self) -> None:
        r'''Position 2 groups by the runner-up, whatever the 1st is.'''
        times = _make_times([5, 2, 5, 5], second=[1, 1, 3, 1])

        table = groups.group_table(times, np.arange(1, 7), 2)

        assert table["position"].unique().tolist() == [2]
        assert table["feature"].tolist() == [1, 3]
        assert table["n_times"].tolist() == [3, 1]
        assert table["mean_next_ratio"].isna().all()

    def test_summary_counts_groups_per_position(self) -> None:
        r'''One summary row per position with its group count.'''
        times = _make_times([5, 2, 5, 5], second=[1, 1, 3, 1])
        table = pd.concat([
            groups.group_table(times, np.arange(1, 7), position)
            for position in (1, 2)
        ])

        summary = groups.summary_table(table)

        assert summary["n_groups"].tolist() == [2, 2]
        assert summary["largest_feature"].tolist() == [5, 1]
        assert summary["largest_fraction"].tolist() == [0.75, 0.75]

    def test_ordinal_suffixes(self) -> None:
        r'''1st, 2nd, 3rd, then th, with 11-13 as th.'''
        assert [groups.ordinal(n) for n in (1, 2, 3, 6, 12, 22)] == [
            "1st", "2nd", "3rd", "6th", "12th", "22nd",
        ]

    def test_parser_defaults_to_six_positions(self) -> None:
        r'''Positions 1 to 6 by token sums unless told otherwise.'''
        args = groups.build_parser().parse_args([])

        assert args.positions == 6
        assert args.peak_selection_mode == "sum"


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestDominantGroupsFunctional:
    r'''Figure-level tests.'''

    def test_plot_pools_groups_beyond_top_into_others(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two named groups plus one pooled bar; monthly bars stack.'''
        table = groups.group_table(
            _make_times([5, 2, 5, 3, 4]), np.arange(1, 7), 1,
        )

        figure = groups.plot_groups(
            table, "test", tmp_path / "groups.png", top_groups=2, dpi=60,
            legend_title="2nd feature",
        )

        sizes, months = figure.axes
        assert [tick.get_text() for tick in sizes.get_xticklabels()] == [
            "#5\n(r6)", "#2\n(r3)", "2 others",
        ]
        assert len(months.patches) == 3 * 12
        assert months.get_legend() is None
        assert (tmp_path / "groups.png").exists()
        assert (tmp_path / "groups.pdf").read_bytes().startswith(b"%PDF-")
        plt.close(figure)

    def test_positions_figure_has_one_row_per_position(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Positions 1 and 2: two labelled rows without legends.'''
        times = _make_times([5, 2, 5, 5], second=[1, 1, 3, 1])
        table = pd.concat([
            groups.group_table(times, np.arange(1, 7), position)
            for position in (1, 2)
        ])

        figure = groups.plot_position_groups(
            table, [1, 2], "test", tmp_path / "positions.png", dpi=40,
        )

        assert len(figure.axes) == 2 * 2
        bars_1, months_1, bars_2, months_2 = figure.axes
        assert [text.get_text() for text in bars_1.texts][-1] == (
            "1st position"
        )
        assert [text.get_text() for text in bars_2.texts][-1] == (
            "2nd position"
        )
        assert months_1.get_legend() is None
        assert months_2.get_legend() is None
        assert [tick.get_text() for tick in bars_2.get_xticklabels()] == [
            "#1\n(r2)", "#3\n(r4)",
        ]
        assert (tmp_path / "positions.png").exists()
        assert (tmp_path / "positions.pdf").read_bytes().startswith(b"%PDF-")
        plt.close(figure)

    def test_parser_combines_the_first_three_positions(self) -> None:
        r'''Positions 1-3 are combined by default; none can be given.'''
        parser = groups.build_parser()

        assert parser.parse_args([]).combine_positions == [1, 2, 3]
        assert parser.parse_args(
            ["--combine-positions"],
        ).combine_positions == []


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestDominantGroupsErrors:
    r'''Error condition tests.'''

    def test_score_times_rejects_unknown_mode(self) -> None:
        r'''A mode other than max or sum raises ValueError.'''
        with pytest.raises(ValueError, match="peak_selection_mode"):
            groups.score_times(
                _IdentitySAEStub(), np.zeros((1, 2, 3)), "cpu", 1, "mean",
            )

    def test_score_times_rejects_more_positions_than_features(self) -> None:
        r'''n_top beyond the dictionary raises ValueError.'''
        with pytest.raises(ValueError, match="n_top"):
            groups.score_times(
                _IdentitySAEStub(), np.zeros((1, 2, 3)), "cpu", 1, "sum",
                4,
            )

    def test_group_table_rejects_missing_position(self) -> None:
        r'''A position beyond the table raises KeyError.'''
        with pytest.raises(KeyError, match="position 3"):
            groups.group_table(_make_times([1]), np.arange(1, 3), 3)

    def test_positions_figure_rejects_missing_position(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A position absent from the table raises ValueError.'''
        table = groups.group_table(_make_times([1]), np.arange(1, 3), 1)

        with pytest.raises(ValueError, match="position 2"):
            groups.plot_position_groups(
                table, [1, 2], "test", tmp_path / "p.png",
            )

    def test_plot_rejects_non_positive_top_groups(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--top-groups below one raises ValueError.'''
        table = groups.group_table(_make_times([1]), np.arange(1, 3), 1)

        with pytest.raises(ValueError, match="top-groups"):
            groups.plot_groups(table, "test", tmp_path / "g.png", 0)
