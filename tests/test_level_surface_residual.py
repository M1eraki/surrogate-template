#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous
r'''Tests for level/surface residual adapters.'''

# System modules
from unittest.mock import MagicMock

# External modules
import pytest
import torch

# Internal modules
from MyModel.modules import (
    LevelSurfaceResidualForecastModule,
    LevelSurfaceResidualTrainingModule,
)
from MyModel.networks.branch_fusion_arches_like_datetime import (
    BranchFusionArchesLikeDateTimeNetwork,
)
from MyModel.pipelines import (
    LevelSurfaceResidualPrediction,
    LevelSurfaceSelectionNormalization,
    PostPipeline,
    PrePipeline,
)


class _ZeroBranchNet(torch.nn.Module):
    r'''Return all-zero split-branch predictions.'''

    def __init__(self) -> None:
        super().__init__()
        self.last_calendar_month = None
        self.last_calendar_hour = None

    def forward(
            self,
            x_lev: torch.Tensor,
            x_sfc: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
            calendar_month: torch.Tensor | None = None,
            calendar_hour: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.last_calendar_month = calendar_month
        self.last_calendar_hour = calendar_hour
        return (
            torch.zeros_like(x_lev),
            torch.zeros_like(x_sfc),
        )


def _make_pre() -> LevelSurfaceSelectionNormalization:
    r'''Build a minimal branch pre-processor.'''
    return LevelSurfaceSelectionNormalization(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        in_mean=[0.0] * 5,
        in_std=[1.0] * 5,
    )


def _make_post() -> LevelSurfaceResidualPrediction:
    r'''Build a minimal branch post-processor.'''
    return LevelSurfaceResidualPrediction(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        res_mean=[0.0] * 5,
        res_std=[1.0] * 5,
    )


def _make_state(
        batch_size: int = 2,
        n_steps: int = 2,
) -> torch.Tensor:
    r'''Create a deterministic test state tensor.'''
    state = torch.zeros(
        batch_size, n_steps, 3, 2, 2, 2,
        dtype=torch.float32,
    )
    state[:, :, 2, 1] = 7.0
    return state


class TestLevelSurfacePipelines:
    r'''Unit tests for level/surface pipeline modules.'''

    def test_selection_normalization_returns_split_branches(
            self,
    ) -> None:
        r'''The pre adapter returns normalized level and surface tensors.'''
        state = torch.arange(
            1 * 2 * 3 * 2 * 2 * 2,
            dtype=torch.float32,
        ).reshape(1, 2, 3, 2, 2, 2)
        module = _make_pre()

        level, surface = module(state)

        assert level.shape == (1, 2, 2, 2, 2)
        assert surface.shape == (1, 1, 2, 2)
        torch.testing.assert_close(
            level[0, 0], state[0, -1, 0],
        )
        torch.testing.assert_close(
            surface[0, 0], state[0, -1, 2, 0],
        )

    def test_residual_prediction_round_trips_split_targets(
            self,
    ) -> None:
        r'''The post adapter reconstructs the physical state.'''
        initial = torch.zeros(
            1, 3, 2, 2, 2, dtype=torch.float32,
        )
        initial[:, 2, 1] = 7.0
        target = initial.clone()
        target[:, 0] = 1.0
        target[:, 1] = 2.0
        target[:, 2, 0] = 3.0
        module = _make_post()

        latent = module.to_latent(
            target=target,
            initial=initial,
        )
        recovered = module(
            prediction=latent,
            initial=initial,
        )

        assert latent[0].shape == (1, 2, 2, 2, 2)
        assert latent[1].shape == (1, 1, 2, 2)
        torch.testing.assert_close(recovered, target)


class TestLevelSurfaceModules:
    r'''Unit tests for level/surface training and forecast modules.'''

    def test_training_module_decodes_cf_time_and_zero_residual(
            self,
    ) -> None:
        r'''Training decodes month/hour from raw time and yields zero loss.'''
        state = _make_state()
        network = _ZeroBranchNet()
        module = LevelSurfaceResidualTrainingModule(
            network=network,
            pre_pipeline=PrePipeline(state=_make_pre()),
            post_pipeline=PostPipeline(state=_make_post()),
            state_key="truth",
            pipeline_key="state",
            time_key="time",
            time_units="hours since 1959-01-01",
            time_calendar="proleptic_gregorian",
            lr=1e-3,
            lr_warmup_steps=0,
            total_steps=10,
            weight_decay=0.0,
            ema_rate=0.0,
        )
        module.log = MagicMock()

        outputs = module.estimate_loss(
            {
                "truth": state,
                "time": torch.tensor([6, 12]),
            },
            prefix="val",
        )

        assert outputs["loss"].item() == pytest.approx(0.0)
        torch.testing.assert_close(
            network.last_calendar_month,
            torch.tensor([1, 1], dtype=torch.long),
        )
        torch.testing.assert_close(
            network.last_calendar_hour,
            torch.tensor([6, 12], dtype=torch.long),
        )

    def test_forecast_module_uses_forcing_calendar_inputs(
            self,
    ) -> None:
        r'''Forecast module forwards calendar forcings to the network.'''
        state = _make_state(batch_size=1, n_steps=1)
        network = _ZeroBranchNet()
        module = LevelSurfaceResidualForecastModule(
            network=network,
            pre_pipeline=PrePipeline(state=_make_pre()),
            post_pipeline=PostPipeline(state=_make_post()),
            state_key="truth",
            pipeline_key="state",
            calendar_month_key="calendar_month",
            calendar_hour_key="calendar_hour",
        )

        result = module(
            truth=state,
            calendar_month=torch.tensor([[1, 2]]),
            calendar_hour=torch.tensor([[0, 6]]),
        )

        assert isinstance(result, tuple)
        assert result[0].shape == (1, 1, 3, 2, 2, 2)
        torch.testing.assert_close(
            network.last_calendar_month,
            torch.tensor([2], dtype=torch.long),
        )
        torch.testing.assert_close(
            network.last_calendar_hour,
            torch.tensor([6], dtype=torch.long),
        )

    def test_forecast_module_decodes_time_forcing_window(
            self,
    ) -> None:
        r'''Forecast decodes the selected target time from the forcing window.'''
        state = _make_state(batch_size=1, n_steps=1)
        network = _ZeroBranchNet()
        module = LevelSurfaceResidualForecastModule(
            network=network,
            pre_pipeline=PrePipeline(state=_make_pre()),
            post_pipeline=PostPipeline(state=_make_post()),
            state_key="truth",
            pipeline_key="state",
            time_key="time",
            time_units="hours since 1959-01-01",
            time_calendar="proleptic_gregorian",
            condition_time_index=-1,
        )

        result = module(
            truth=state,
            time=torch.tensor([[0.0, 6.0]]),
        )

        assert isinstance(result, tuple)
        assert result[0].shape == (1, 1, 3, 2, 2, 2)
        torch.testing.assert_close(
            network.last_calendar_month,
            torch.tensor([1], dtype=torch.long),
        )
        torch.testing.assert_close(
            network.last_calendar_hour,
            torch.tensor([6], dtype=torch.long),
        )


class TestBranchFusionWrapper:
    r'''Unit tests for the Arches-like branch-fusion wrapper.'''

    def test_wrapper_instantiates_external_factory(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Wrapper forwards config values to the external factory.'''
        recorded = {}

        def _fake_factory(**kwargs: object) -> torch.nn.Module:
            recorded.update(kwargs)
            return torch.nn.Identity()

        monkeypatch.setattr(
            "MyModel.networks.branch_fusion_arches_like_datetime."
            "_load_branch_fusion_factory",
            lambda: _fake_factory,
        )

        model = BranchFusionArchesLikeDateTimeNetwork(
            branch_features=64,
            branch_blocks=2,
            fusion_blocks=(1, 2, 2, 1),
            use_calendar_time=False,
        )

        assert isinstance(model.model, torch.nn.Identity)
        assert recorded["branch_features"] == 64
        assert recorded["branch_blocks"] == 2
        assert recorded["fusion_blocks"] == (1, 2, 2, 1)
        assert recorded["use_calendar_time"] is False
