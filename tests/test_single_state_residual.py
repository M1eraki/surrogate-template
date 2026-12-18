#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji
r'''Tests for the single-state residual adapters.'''

# System modules
from unittest.mock import MagicMock

# External modules
import pytest
import torch

# Internal modules
from MyModel.modules import (
    SameArchForecastModule,
    SingleStateResidualTrainingModule,
)
from MyModel.networks.same_arch_transformer import (
    SameArchTransformer,
)
from MyModel.pipelines import (
    PostPipeline,
    PrePipeline,
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)


class _ZeroConv(torch.nn.Module):
    r'''Return all-zero channel maps with the configured width.'''

    def __init__(
            self,
            out_channels: int,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Return zeros on the same device and dtype as input.'''
        return torch.zeros(
            in_tensor.size(0),
            self.out_channels,
            *in_tensor.shape[-2:],
            dtype=in_tensor.dtype,
            device=in_tensor.device,
        )


def _make_pre() -> SingleStateSelectionNormalization:
    r'''Build a minimal same-arch pre-processor.'''
    return SingleStateSelectionNormalization(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        in_mean=[0.0] * 5,
        in_std=[1.0] * 5,
    )


def _make_post() -> SingleStateResidualPrediction:
    r'''Build a minimal same-arch post-processor.'''
    return SingleStateResidualPrediction(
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
    state[:, :, 2, 1] = 9.0
    return state


class TestSingleStatePipelines:
    r'''Unit tests for single-state pipeline modules.'''

    def test_selection_normalization_flattens_time_and_channels(
            self,
    ) -> None:
        r'''The pre adapter flattens level and time dimensions.'''
        in_tensor = torch.arange(
            1 * 2 * 3 * 2 * 2 * 2,
            dtype=torch.float32,
        ).reshape(1, 2, 3, 2, 2, 2)
        module = _make_pre()

        out = module(in_tensor)

        assert out.shape == (1, 10, 2, 2)
        expected_first = torch.cat(
            [
                in_tensor[0, 0, 0],
                in_tensor[0, 0, 1],
                in_tensor[0, 0, 2, 0].unsqueeze(0),
            ],
            dim=0,
        )
        torch.testing.assert_close(
            out[0, :5], expected_first,
        )

    def test_residual_prediction_is_inverse_of_to_latent(
            self,
    ) -> None:
        r'''The post adapter round-trips selected channels.'''
        initial = torch.zeros(
            1, 3, 2, 2, 2, dtype=torch.float32,
        )
        initial[:, 2, 1] = 9.0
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

        assert latent.shape == (1, 5, 2, 2)
        torch.testing.assert_close(
            recovered[:, 0], target[:, 0],
        )
        torch.testing.assert_close(
            recovered[:, 1], target[:, 1],
        )
        torch.testing.assert_close(
            recovered[:, 2, 0], target[:, 2, 0],
        )
        torch.testing.assert_close(
            recovered[:, 2, 1], initial[:, 2, 1],
        )


class TestSingleStateModules:
    r'''Unit tests for residual training and forecast modules.'''

    def test_training_module_returns_zero_loss_for_zero_residual(
            self,
    ) -> None:
        r'''Zero residual targets yield zero loss with a zero net.'''
        state = _make_state()
        module = SingleStateResidualTrainingModule(
            network=_ZeroConv(out_channels=5),
            pre_pipeline=PrePipeline(
                geopotential=_make_pre(),
            ),
            post_pipeline=PostPipeline(
                geopotential=_make_post(),
            ),
            state_key="geopotential",
            lr=1e-3,
            lr_warmup_steps=0,
            total_steps=10,
            weight_decay=0.0,
            ema_rate=0.0,
        )
        module.log = MagicMock()

        outputs = module.estimate_loss(
            {"geopotential": state},
            prefix="val",
        )

        assert outputs["loss"].item() == pytest.approx(0.0)
        module.log.assert_called_once()

    def test_same_arch_forecast_module_returns_single_step_tuple(
            self,
    ) -> None:
        r'''Forecast module wraps the next state in a time axis.'''
        state = _make_state(batch_size=1, n_steps=1)
        module = SameArchForecastModule(
            network=_ZeroConv(out_channels=5),
            pre_pipeline=PrePipeline(
                geopotential=_make_pre(),
            ),
            post_pipeline=PostPipeline(
                geopotential=_make_post(),
            ),
            state_key="geopotential",
            pipeline_key="geopotential",
        )

        result = module(geopotential=state)

        assert isinstance(result, tuple)
        assert len(result) == 1
        assert result[0].shape == (1, 1, 3, 2, 2, 2)
        torch.testing.assert_close(
            result[0][:, 0],
            state[:, -1],
        )


class TestSameArchNetworkWrapper:
    r'''Unit tests for the same-arch network wrapper.'''

    def test_wrapper_derives_channel_counts(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''n_input and n_output default to flattened channel count.'''
        recorded = {}

        def _fake_factory(**kwargs: object) -> torch.nn.Module:
            recorded.update(kwargs)
            return torch.nn.Identity()

        monkeypatch.setattr(
            "MyModel.networks.same_arch_transformer."
            "_load_same_arch_factory",
            lambda: _fake_factory,
        )

        model = SameArchTransformer(
            level_variable_indices=[0, 1],
            surface_variable_indices=[2],
            level_count=4,
            n_blocks=2,
            n_features=32,
            n_heads=4,
        )

        assert isinstance(model.model, torch.nn.Identity)
        assert recorded["n_input"] == 9
        assert recorded["n_output"] == 9
