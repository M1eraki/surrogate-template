# -*- coding: utf-8 -*-
r'''Tests that flow forecast output is a full state, not a raw residual.'''

from pathlib import Path

import torch

from MyModel.modules.same_arch_flow_forecast_module import (
    SameArchFlowForecastModule,
)


class _DummyNetwork(torch.nn.Module):
    n_input = 4
    n_output = 2

    def forward(
        self,
        x: torch.Tensor,
        pseudo_time: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros(
            x.size(0),
            self.n_output,
            *x.shape[-2:],
            dtype=x.dtype,
            device=x.device,
        )


def test_flow_forecast_module_returns_current_plus_residual(tmp_path: Path) -> None:
    r'''The forecast module returns full next_truth for BINX, not residuals.'''
    stats_path = tmp_path / "stats.pt"
    torch.save(
        {
            "in_mean": torch.tensor([0.0, 0.0]),
            "in_std": torch.tensor([1.0, 1.0]),
            "res_mean": torch.tensor([2.0, 3.0]),
            "res_std": torch.tensor([1.0, 1.0]),
        },
        stats_path,
    )

    module = SameArchFlowForecastModule(
        network=_DummyNetwork(),
        pre_pipeline=None,
        post_pipeline=None,
        stats_path=str(stats_path),
        level_var_indices=(0,),
        surface_var_indices=(),
        level_count=2,
        integration_steps=1,
        noise_variance=1.0,
    )
    module._sample_residual = lambda cond_norm: torch.zeros_like(cond_norm)

    truth = torch.zeros((1, 1, 1, 2, 2, 2), dtype=torch.float32)
    truth[:, :, 0, 0] = 10.0
    truth[:, :, 0, 1] = 20.0

    (next_truth_window,) = module(truth=truth)

    assert next_truth_window.shape == (1, 1, 1, 2, 2, 2)
    torch.testing.assert_close(
        next_truth_window[:, 0, 0, 0],
        torch.full((1, 2, 2), 12.0),
    )
    torch.testing.assert_close(
        next_truth_window[:, 0, 0, 1],
        torch.full((1, 2, 2), 23.0),
    )
