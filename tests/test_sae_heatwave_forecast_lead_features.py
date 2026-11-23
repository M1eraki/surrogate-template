# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_heatwave_forecast_lead_features.py.

Covers the lead-day bookkeeping, packed-state field access, the
autoregressive rollout with hidden-state capture and the five-row figure.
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
from evaluation.sae import (
    plot_sae_heatwave_forecast_lead_features as leads,
)


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _NetworkStub(torch.nn.Module):
    r'''Two linear blocks over a (batch, 512, 4) token tensor.'''

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(19921225)
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4) for _ in range(2)]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


class _ForecastStub(torch.nn.Module):
    r'''Adds 1 to the state each step; tokens are the state itself.'''

    state_key = "truth"

    def __init__(self) -> None:
        super().__init__()
        self.network = _NetworkStub()

    def forward(self, truth: torch.Tensor) -> tuple[torch.Tensor]:
        self.network(truth[:, 0].reshape(1, 512, 4))
        return (truth + 1.0,)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestForecastLeadUnittest:
    r'''Isolated tests for the lead helpers and the rollout.'''

    def test_lead_steps_for_six_hour_steps(self) -> None:
        r'''Whole lead days are every fourth 6 h forward call.'''
        assert leads.lead_steps(7, 6) == [0, 4, 8, 12, 16, 20, 24, 28]

    @pytest.mark.parametrize(
        "extent", [(-10.0, 60.0, 30.0, 70.0), (-180.0, 180.0, -90.0, 90.0)],
    )
    def test_layout_rows_are_one_map_tall_with_a_small_gap(
            self,
            extent: tuple,
    ) -> None:
        r'''Rows are separated by ROW_GAP_IN inches and nothing more.'''
        (width, height), adjust = leads.lead_figure_layout(5, 8, extent)
        panel_width = (
            width * (adjust["right"] - adjust["left"])
            / (8 + adjust["wspace"] * 7)
        )
        map_height = panel_width * (extent[3] - extent[2]) / (
            extent[1] - extent[0]
        )

        assert adjust["hspace"] * map_height == pytest.approx(
            leads.ROW_GAP_IN
        )
        assert height == pytest.approx(
            leads.HEADER_IN + leads.BOTTOM_IN + 5 * map_height
            + 4 * leads.ROW_GAP_IN
        )

    def test_contour_level_defaults_are_coarse_for_feature_and_z500(
            self,
    ) -> None:
        r'''Feature and Z500 use wide bands; T2m keeps its fine levels.'''
        args = leads.build_parser().parse_args([])

        assert args.feature_contour_levels == 10
        assert args.z500_contour_levels == 13
        assert args.contour_levels == 24

    def test_feature_rows_default_to_ranks_one_and_two(self) -> None:
        r'''By default the first two feature ranks get a row each.'''
        args = leads.build_parser().parse_args([])

        ranks = leads.feature_ranks(args.feature_rank, args.n_feature_rows)

        assert ranks == [1, 2]
        assert leads.bar_groups(len(ranks)) == [
            (0, 0), (1, 1), (2, 3), (4, 5),
        ]
        assert leads.feature_description(ranks) == (
            "rank 1 and 2 SAE features"
        )

    def test_selected_leads_default_and_explicit(self) -> None:
        r'''Without --lead-days all days 0..max; otherwise the sorted set.'''
        assert leads.selected_leads(None, 3) == [0, 1, 2, 3]
        assert leads.selected_leads([7, 1, 5, 3, 1], 7) == [1, 3, 5, 7]

    def test_parser_accepts_lead_days(self) -> None:
        r'''--lead-days takes a list of whole days; default is None.'''
        parser = leads.build_parser()

        assert parser.parse_args([]).lead_days is None
        assert parser.parse_args(
            ["--lead-days", "1", "3", "5", "7"],
        ).lead_days == [1, 3, 5, 7]

    def test_output_path_names_selected_leads(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Selected leads are listed in the file name.'''
        event = pd.Series({
            "event_id": 2, "start_date": pd.Timestamp("2020-07-27"),
        })

        path = leads._output_path(event, [1, 3, 5, 7], False, tmp_path)

        assert path.name == (
            "event_02_20200727_forecast_lead1-3-5-7d_feature_t2m_z500.png"
        )

    def test_selection_suffix_keeps_default_name(self) -> None:
        r'''Only non-default selections add a suffix.'''
        assert leads.selection_suffix("daily", 1) == ""
        assert leads.selection_suffix("daily", 2) == "_rank2"
        assert leads.selection_suffix("first-day", 1) == "_first_day"

    def test_output_path_separates_rank_two(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Rank 2 writes beside, not over, the maximum-feature PNG.'''
        event = pd.Series({
            "event_id": 1, "start_date": pd.Timestamp("2020-07-05"),
        })

        default = leads._output_path(event, 7, False, tmp_path)
        second = leads._output_path(event, 7, True, tmp_path, "_rank2")

        assert default.name == (
            "event_01_20200705_forecast_lead0-7d_feature_t2m_z500.png"
        )
        assert second.name == (
            "event_01_20200705_forecast_lead0-7d_feature_t2m_z500"
            "_rank2_global.png"
        )

    def test_packed_field_reads_surface_and_level(self) -> None:
        r'''Surface variables use slot 0; level variables their level.'''
        state = np.arange(2 * 3 * 2 * 2, dtype=np.float32).reshape(
            2, 3, 2, 2,
        )
        names = ["2m_temperature", "geopotential"]
        levels = np.asarray([1000, 850, 500])

        surface = leads.packed_field(state, names, levels, names[0], None)
        upper = leads.packed_field(state, names, levels, names[1], 500)

        np.testing.assert_array_equal(surface, state[0, 0])
        np.testing.assert_array_equal(upper, state[1, 2])

    def test_rollout_feeds_forecasts_back_and_records_steps(self) -> None:
        r'''Recorded states advance by one per step; hidden is captured.'''
        model = SimpleNamespace(module=_ForecastStub(), device="cpu")
        initial = np.zeros((512, 4), dtype=np.float32)

        hidden, states = leads.rollout(model, initial, [0, 2, 3], 0)

        assert sorted(states) == [0, 2, 3]
        np.testing.assert_allclose(states[2], 2.0)
        np.testing.assert_allclose(states[3], 3.0)
        assert hidden[3].shape == (512, 4)
        assert not np.allclose(hidden[0], hidden[3])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestForecastLeadFunctional:
    r'''Figure-level tests.'''

    def test_plot_leads_draws_five_rows_with_shared_scales(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Forecast and truth rows share one colour scale per variable.'''
        rng = np.random.default_rng(seed=19921225)
        shape = (2, 64, 32)
        fields = {
            "t2m_forecast": 20.0 + rng.normal(size=shape),
            "t2m_truth": 22.0 + rng.normal(size=shape),
            "z500_forecast": 5600.0 + 50.0 * rng.normal(size=shape),
            "z500_truth": 5650.0 + 50.0 * rng.normal(size=shape),
        }
        args = leads.build_parser().parse_args([])
        event = pd.Series({
            "event_id": 1, "start_date": pd.Timestamp("2020-07-05"),
        })
        empty = (np.asarray([]), np.asarray([]))

        figure = leads._plot_leads(
            event, [0, 1],
            np.asarray(["2020-07-05", "2020-07-06"], dtype="datetime64[ns]"),
            rng.random(shape), [empty, empty], fields,
            np.linspace(0.0, 360.0, 64, endpoint=False),
            np.linspace(-87.1875, 87.1875, 32),
            (-10.0, 60.0, 30.0, 70.0), args, tmp_path / "leads.png",
        )

        # One bar per variable: forecast and truth rows share theirs.
        bars = figure.axes[10:]
        assert [bar.yaxis.label.get_text() for bar in bars] == [
            "SAE activation", "T2m [$^\\circ$C]", "Z500 [m]",
        ]
        assert bars[1]._colorbar.cmap.name == "Reds"
        t2m_rows = [figure.axes[2], figure.axes[4]]
        bar_box = bars[1].get_position()
        assert bar_box.y1 < t2m_rows[0].get_position().y1
        assert bar_box.y0 > t2m_rows[1].get_position().y0
        assert figure.axes[0].get_title() == "Lead 0 d (07-05)"
        assert (tmp_path / "leads.png").exists()
        plt.close(figure)

    def test_plot_leads_draws_one_row_per_feature_rank(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Ranks 1 and 2 get a row, a colour bar and feature labels.'''
        rng = np.random.default_rng(seed=19921225)
        shape = (2, 64, 32)
        fields = {
            "t2m_forecast": 20.0 + rng.normal(size=shape),
            "t2m_truth": 22.0 + rng.normal(size=shape),
            "z500_forecast": 5600.0 + 50.0 * rng.normal(size=shape),
            "z500_truth": 5650.0 + 50.0 * rng.normal(size=shape),
        }
        args = leads.build_parser().parse_args([])
        event = pd.Series({
            "event_id": 1, "start_date": pd.Timestamp("2020-07-05"),
        })
        empty = (np.asarray([]), np.asarray([]))

        figure = leads._plot_leads(
            event, [0, 1],
            np.asarray(["2020-07-05", "2020-07-06"], dtype="datetime64[ns]"),
            rng.random((2,) + shape), [[empty, empty], [empty, empty]],
            fields,
            np.linspace(0.0, 360.0, 64, endpoint=False),
            np.linspace(-87.1875, 87.1875, 32),
            (-10.0, 60.0, 30.0, 70.0), args, tmp_path / "leads.png",
            feature_ids=[[6242, 6242], [4208, 923]],
        )

        bars = figure.axes[12:]
        assert [bar.yaxis.label.get_text() for bar in bars] == [
            "SAE activation", "SAE activation", "T2m [$^\\circ$C]",
            "Z500 [m]",
        ]
        labels = [
            [text.get_text() for text in figure.axes[index].texts]
            for index in (0, 3)
        ]
        assert labels == [["#6242", "SAE rank 1"], ["#923"]]
        assert "rank 1 and 2 SAE features" in figure._suptitle.get_text()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestForecastLeadErrors:
    r'''Error condition tests.'''

    def test_lead_steps_reject_steps_not_dividing_a_day(self) -> None:
        r'''A 5 h step never lands on a whole day.'''
        with pytest.raises(ValueError, match="divide 24"):
            leads.lead_steps(7, 5)

    def test_validate_plot_args_rejects_zero_feature_rows(self) -> None:
        r'''--n-feature-rows below 1 raises ValueError.'''
        args = leads.build_parser().parse_args(["--n-feature-rows", "0"])

        with pytest.raises(ValueError, match="n-feature-rows"):
            leads.validate_plot_args(args)

    def test_selected_leads_reject_negative_days(self) -> None:
        r'''A negative lead day raises ValueError.'''
        with pytest.raises(ValueError, match="negative"):
            leads.selected_leads([-1, 3], 7)

    def test_packed_field_unknown_level_raises(self) -> None:
        r'''A missing pressure level raises KeyError.'''
        with pytest.raises(KeyError, match="Level 300"):
            leads.packed_field(
                np.zeros((1, 2, 2, 2)), ["geopotential"],
                np.asarray([500, 850]), "geopotential", 300,
            )
