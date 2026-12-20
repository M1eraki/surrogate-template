# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/forecast_phase_features.py.

Covers the choice of initial analyses, the feature totals and ranks,
the batched rollout with block capture, the step and dominance tables
and both figures.
'''

# System modules
import pathlib
from types import SimpleNamespace

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import forecast_phase_features as phase


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: 4 features, one per channel.'''

    n_input = 4
    n_dict = 4

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values, None


class _NetworkStub(torch.nn.Module):
    r'''Two identity blocks over (batch, token, 4) tokens.'''

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(2)]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


class _ForecastStub(torch.nn.Module):
    r'''Swaps channels 0 and 1 each step; tokens are the state itself.'''

    state_key = "truth"

    def __init__(self) -> None:
        super().__init__()
        self.network = _NetworkStub()

    def forward(self, truth: torch.Tensor) -> tuple[torch.Tensor]:
        self.network(truth[:, 0])
        return (truth[..., [1, 0, 2, 3]],)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestForecastPhaseUnittest:
    r'''Isolated tests for times, totals, rollout and tables.'''

    def test_initial_times_keep_hours_and_day_stride(self) -> None:
        r'''Only the requested hours of every N-th day are kept.'''
        stamps = (
            np.datetime64("2020-01-01T00", "h")
            + np.arange(16) * np.timedelta64(6, "h")
        )

        indices = phase.initial_times(
            stamps, "2020-01-01", "2020-01-04", [0, 6], 2,
        )

        np.testing.assert_array_equal(indices, [0, 1, 8, 9])

    def test_feature_totals_sum_tokens_and_rank(self) -> None:
        r'''S_j sums the tokens; rank 1 is the largest of all features.'''
        hidden = torch.zeros((1, 3, 4))
        hidden[0, :, 0] = 1.0
        hidden[0, :, 1] = 2.0
        hidden[0, 0, 3] = 4.0

        totals, ranks = phase.feature_totals(
            _IdentitySAEStub(), hidden, [0, 1],
        )

        np.testing.assert_allclose(totals, [[3.0, 6.0]])
        np.testing.assert_array_equal(ranks, [[3, 1]])

    def test_rollout_totals_follow_the_forecasts(self) -> None:
        r'''Step s encodes the input of the s-th forward call.'''
        model = SimpleNamespace(module=_ForecastStub(), device="cpu")
        states = np.zeros((2, 5, 4), dtype=np.float32)
        states[:, :, 0] = 1.0

        totals, ranks = phase.rollout_totals(
            model, _IdentitySAEStub(), states, 3, [0, 1], layer_index=1,
        )

        assert totals.shape == (2, 4, 2)
        np.testing.assert_allclose(
            totals[0], [[5, 0], [0, 5], [5, 0], [0, 5]],
        )
        np.testing.assert_array_equal(ranks[0, 0], [1, 2])

    def test_step_table_adds_valid_times_and_analysis(self) -> None:
        r'''Valid times advance 6 h per step; analyses join on them.'''
        reference = pd.DataFrame(
            {"S_1": [9.0, 8.0]},
            index=pd.to_datetime(["2020-01-01T06", "2020-01-01T12"]),
        )

        table = phase.step_table(
            np.array(["2020-01-01T06"], dtype="datetime64[h]"),
            np.array([[[3.0], [2.0], [1.0]]]),
            np.array([[[4], [5], [6]]]), [1], reference,
        )

        assert table["valid_hour"].tolist() == [6, 12, 18]
        assert table["lead_hours"].tolist() == [0, 6, 12]
        np.testing.assert_allclose(
            table["analysis_S_1"], [9.0, 8.0, np.nan],
        )

    def test_dominance_table_counts_shares_per_cell(self) -> None:
        r'''Share and mean difference per initial hour and step.'''
        table = pd.DataFrame({
            "init_hour": [0, 0, 6, 6], "step": [1, 1, 1, 1],
            "valid_hour": [6, 6, 12, 12],
            "S_1": [1.0, 3.0, 5.0, 6.0], "S_2": [2.0, 2.0, 1.0, 1.0],
        })

        summary = phase.dominance_table(table, 1, 2)

        assert summary["share"].tolist() == [0.5, 1.0]
        np.testing.assert_allclose(summary["mean_difference"], [0.0, 4.5])
        assert summary["valid_hour"].tolist() == [6, 12]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestForecastPhaseFunctional:
    r'''Figure-level tests.'''

    @staticmethod
    def _table() -> pd.DataFrame:
        r'''Two initial hours, five steps, alternating totals.'''
        rows = []
        for hour in (0, 6):
            for day in range(3):
                init = pd.Timestamp("2020-01-01") + pd.Timedelta(
                    days=day, hours=hour,
                )
                for step in range(5):
                    lead = (hour // 6 + step) % 2
                    rows.append({
                        "init_time": init, "init_hour": hour,
                        "step": step,
                        "valid_hour": (hour + 6 * step) % 24,
                        "S_1": 10.0 - 6.0 * lead + day,
                        "S_2": 3.0 + 6.0 * lead,
                        "analysis_S_1": 10.0 - 6.0 * lead,
                        "analysis_S_2": 3.0 + 6.0 * lead,
                    })
        return pd.DataFrame(rows)

    def test_totals_figure_has_a_panel_per_initial_hour(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Panels per hour, daily ticks, one legend below the panels.'''
        figure = phase.plot_totals(
            self._table(), [1, 2], "test", tmp_path / "totals.png", dpi=40,
        )

        assert len(figure.axes) == 2
        assert len(figure.axes[0].get_lines()) == 4
        labels = [label.get_text() for label in
                  figure.axes[1].get_xticklabels()]
        assert labels == ["0 d\n06Z", "1 d\n06Z"]
        assert len(figure.legends) == 1
        assert figure.axes[0].get_legend() is None
        assert len(figure.legends[0].get_texts()) == 4
        assert (tmp_path / "totals.png").exists()
        assert (tmp_path / "totals.pdf").read_bytes().startswith(b"%PDF-")
        plt.close(figure)

    def test_dominance_figure_prints_share_and_valid_hour(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One cell per initial hour and step, with its valid hour.'''
        summary = phase.dominance_table(self._table(), 1, 2)

        figure = phase.plot_dominance(
            summary, 1, 2, "test", tmp_path / "dominance.png", dpi=40,
        )

        texts = [text.get_text() for text in figure.axes[0].texts]
        assert texts[:3] == ["1.00\n00Z", "0.00\n06Z", "1.00\n12Z"]
        assert len(texts) == 2 * 5
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestForecastPhaseErrors:
    r'''Error condition tests.'''

    def test_initial_times_reject_bad_stride_and_empty_period(self) -> None:
        r'''A zero stride or an empty selection raises ValueError.'''
        stamps = np.arange(4).astype("datetime64[D]").astype(
            "datetime64[h]",
        )

        with pytest.raises(ValueError, match="day-stride"):
            phase.initial_times(stamps, "1970-01-01", "1970-01-05", [0], 0)
        with pytest.raises(ValueError, match="No initial"):
            phase.initial_times(stamps, "1980-01-01", "1980-01-05", [0])

    def test_main_needs_two_distinct_features(self) -> None:
        r'''Fewer than two features raise ValueError before loading.'''
        with pytest.raises(ValueError, match="two distinct"):
            phase.main(["--features", "6242"])
