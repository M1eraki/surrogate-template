#!/bin/env python
# -*- coding: utf-8 -*-
r'''Tests for same-arch deterministic-backbone CRPS modules.'''

from unittest.mock import MagicMock

import torch

from MyModel.modules.same_arch_det_crps_forecast_module import (
    SameArchDetCRPSForecastModule,
)
from MyModel.modules.same_arch_det_crps_train_module import (
    SameArchDetCRPSTrainModule,
    _adapt_det_tokenizer_weight,
)
from MyModel.pipelines import (
    PostPipeline,
    PrePipeline,
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)


class _EchoNoiseNetwork(torch.nn.Module):
    r'''Return the noise half of a concatenated noise/condition input.'''

    n_input = 10
    n_output = 5

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.last_input = None

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.last_input = in_tensor.detach()
        return in_tensor[:, :self.n_output] + self.dummy


def _make_pre() -> SingleStateSelectionNormalization:
    return SingleStateSelectionNormalization(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        in_mean=[0.0] * 5,
        in_std=[1.0] * 5,
    )


def _make_post() -> SingleStateResidualPrediction:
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
    state = torch.zeros(
        batch_size,
        n_steps,
        3,
        2,
        2,
        2,
        dtype=torch.float32,
    )
    state[:, :, 2, 1] = 9.0
    state[:, -1, 0] = 1.0
    return state


def test_single_gpu_training_uses_two_local_members() -> None:
    r'''Without DDP, the CRPS objective uses two local samples.'''
    network = _EchoNoiseNetwork()
    module = SameArchDetCRPSTrainModule(
        network=network,
        pre_pipeline=PrePipeline(state=_make_pre()),
        post_pipeline=PostPipeline(state=_make_post()),
        state_key="truth",
        pipeline_key="state",
        lat_weights=[1.0, 1.0],
        single_gpu_ens=2,
        lr=1e-3,
        lr_warmup_steps=0,
        total_steps=10,
        weight_decay=0.0,
        ema_rate=0.0,
    )
    module.log = MagicMock()
    batch = {"truth": _make_state(batch_size=2)}

    outputs = module.estimate_loss(batch, prefix="train")

    assert outputs["samples_residual_norm"].shape == (2, 2, 5, 2, 2)
    assert network.last_input.shape == (4, 10, 2, 2)
    condition = network.last_input[:, 5:]
    torch.testing.assert_close(condition[0], condition[1])
    torch.testing.assert_close(condition[2], condition[3])
    assert outputs["loss"].ndim == 0


def test_ddp_local_ensemble_size_is_configurable() -> None:
    r'''DDP local ensemble count is configurable without changing defaults.'''
    default_module = SameArchDetCRPSTrainModule(
        network=_EchoNoiseNetwork(),
        pre_pipeline=PrePipeline(state=_make_pre()),
        post_pipeline=PostPipeline(state=_make_post()),
        state_key="truth",
        pipeline_key="state",
        lat_weights=[1.0, 1.0],
        single_gpu_ens=2,
        lr=1e-3,
        lr_warmup_steps=0,
        total_steps=10,
        weight_decay=0.0,
        ema_rate=0.0,
    )
    default_module._world_size = lambda: 2

    configured_module = SameArchDetCRPSTrainModule(
        network=_EchoNoiseNetwork(),
        pre_pipeline=PrePipeline(state=_make_pre()),
        post_pipeline=PostPipeline(state=_make_post()),
        state_key="truth",
        pipeline_key="state",
        lat_weights=[1.0, 1.0],
        single_gpu_ens=2,
        ddp_local_ens=2,
        lr=1e-3,
        lr_warmup_steps=0,
        total_steps=10,
        weight_decay=0.0,
        ema_rate=0.0,
    )
    configured_module._world_size = lambda: 2

    assert default_module._local_ensemble_size() == 1
    assert configured_module._local_ensemble_size() == 2


def test_ddp_local_ensemble_size_must_be_positive() -> None:
    r'''Each DDP rank must produce at least one local CRPS member.'''
    try:
        SameArchDetCRPSTrainModule(
            network=_EchoNoiseNetwork(),
            pre_pipeline=PrePipeline(state=_make_pre()),
            post_pipeline=PostPipeline(state=_make_post()),
            state_key="truth",
            pipeline_key="state",
            lat_weights=[1.0, 1.0],
            single_gpu_ens=2,
            ddp_local_ens=0,
            lr=1e-3,
            lr_warmup_steps=0,
            total_steps=10,
            weight_decay=0.0,
            ema_rate=0.0,
        )
    except ValueError as exc:
        assert "ddp_local_ens must be >= 1" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected ddp_local_ens validation to fail.")


def test_forecast_module_returns_ten_member_batch_shape() -> None:
    r'''Forecast produces one stochastic member for each batch row.'''
    network = _EchoNoiseNetwork()
    module = SameArchDetCRPSForecastModule(
        network=network,
        pre_pipeline=PrePipeline(state=_make_pre()),
        post_pipeline=PostPipeline(state=_make_post()),
        state_key="truth",
        pipeline_key="state",
    )
    truth = _make_state(batch_size=10, n_steps=1)

    (next_truth,) = module(truth=truth)

    assert next_truth.shape == (10, 1, 3, 2, 2, 2)
    assert network.last_input.shape == (10, 10, 2, 2)


def test_det_tokenizer_weight_adaptation_preserves_condition_channels() -> None:
    r'''Warm-start copies det condition and bias weights into 2C input.'''
    old_weight = torch.arange(
        2 * 6 * 1 * 1,
        dtype=torch.float32,
    ).reshape(2, 6, 1, 1)
    new_weight = torch.full((2, 11, 1, 1), -1.0)

    adapted = _adapt_det_tokenizer_weight(
        det_weight=old_weight,
        target_weight=new_weight,
        condition_channels=5,
        noise_init="zero",
    )

    torch.testing.assert_close(
        adapted[:, :5],
        torch.zeros_like(adapted[:, :5]),
    )
    torch.testing.assert_close(adapted[:, 5:10], old_weight[:, :5])
    torch.testing.assert_close(adapted[:, -1:], old_weight[:, -1:])
