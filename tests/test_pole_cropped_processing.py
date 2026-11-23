# -*- coding: utf-8 -*-
r'''Tests for MyModel/modules/pole_cropped_processing.py.

Checks the pole crop and the linear extrapolation helpers, that the
pre/post adapters drop the pole row before the network and the loss,
and that decoded states regain the row by linear extrapolation of
the physical field.
'''

# System modules
from typing import Any

# External modules
import pytest
import torch

# Internal modules
from MyModel.modules import SameArchForecastModule
from MyModel.modules.pole_cropped_processing import (
    PoleCroppedSelectionNormalization,
    PoleExtrapolatedResidualPrediction,
    crop_pole,
    extrapolate_pole,
)
from MyModel.modules.single_state_processing import (
    SingleStateSelectionNormalization,
)
from MyModel.pipelines import PostPipeline, PrePipeline


_N_LAT = 5
_N_CHANNELS = 5


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _ConstantResidualNet(torch.nn.Module):
    r'''Return a constant latent residual on the input grid.'''

    def __init__(
            self,
            value: float,
    ) -> None:
        super().__init__()
        self.value = float(value)

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Return ``value`` everywhere with five channels.'''
        return torch.full(
            (in_tensor.shape[0], _N_CHANNELS, *in_tensor.shape[-2:]),
            self.value,
        )


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_pre(
        **overrides: Any,
) -> PoleCroppedSelectionNormalization:
    r'''Build a pre adapter for 2 level vars x 2 levels + 1 surface.'''
    kwargs = {
        "level_variable_indices": [0, 1],
        "surface_variable_indices": [2],
        "in_mean": [0.5] * _N_CHANNELS,
        "in_std": [2.0] * _N_CHANNELS,
    }
    kwargs.update(overrides)
    return PoleCroppedSelectionNormalization(**kwargs)


def _build_post(
        **overrides: Any,
) -> PoleExtrapolatedResidualPrediction:
    r'''Build a post adapter for 2 level vars x 2 levels + 1 surface.'''
    kwargs = {
        "level_variable_indices": [0, 1],
        "surface_variable_indices": [2],
        "res_mean": [0.1] * _N_CHANNELS,
        "res_std": [3.0] * _N_CHANNELS,
    }
    kwargs.update(overrides)
    return PoleExtrapolatedResidualPrediction(**kwargs)


def _make_linear_state(
        offset: float = 0.0,
        slope: float = 1.0,
) -> torch.Tensor:
    r'''Return a (1, V, L, X, Y) state that is linear in latitude.'''
    lat = torch.arange(_N_LAT, dtype=torch.float32)
    state = offset + slope * lat
    return state.expand(1, 3, 2, 4, _N_LAT).clone()


def _make_random_state(
        n_steps: int = 1,
) -> torch.Tensor:
    r'''Return a deterministic (1, T, V, L, X, Y) state window.'''
    generator = torch.Generator().manual_seed(19921225)
    return torch.randn(1, n_steps, 3, 2, 4, _N_LAT, generator=generator)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPoleCroppedProcessingFunctional:
    r'''End-to-end tests for the pole-cropping adapters.'''

    def test_pre_matches_plain_adapter_on_cropped_state(self) -> None:
        r'''The pre adapter equals the plain one minus the pole row.'''
        state = _make_random_state()
        plain = SingleStateSelectionNormalization(
            level_variable_indices=[0, 1],
            surface_variable_indices=[2],
            in_mean=[0.5] * _N_CHANNELS,
            in_std=[2.0] * _N_CHANNELS,
        )

        actual = _build_pre()(state)

        assert actual.shape == (1, _N_CHANNELS, 4, _N_LAT - 1)
        torch.testing.assert_close(actual, plain(state[..., 1:]))

    def test_post_round_trips_latitude_linear_target(self) -> None:
        r'''to_latent then forward recovers a target linear in lat.'''
        post = _build_post()
        initial = _make_linear_state(offset=1.0, slope=2.0)
        target = _make_linear_state(offset=4.0, slope=-1.0)

        latent = post.to_latent(target=target, initial=initial)
        recovered = post(prediction=latent, initial=initial)

        assert latent.shape == (1, _N_CHANNELS, 4, _N_LAT - 1)
        torch.testing.assert_close(
            recovered[:, [0, 1]], target[:, [0, 1]],
        )
        torch.testing.assert_close(
            recovered[:, 2, 0], target[:, 2, 0],
        )

    def test_forecast_step_restores_full_grid(self) -> None:
        r'''A forecast step returns all rows with an extrapolated pole.'''
        module = SameArchForecastModule(
            network=_ConstantResidualNet(value=1.0),
            pre_pipeline=PrePipeline(state=_build_pre()),
            post_pipeline=PostPipeline(state=_build_post()),
            state_key="truth",
            pipeline_key="state",
        )
        state = _make_random_state()

        (next_state,) = module(truth=state)

        assert next_state.shape == (1, 1, 3, 2, 4, _N_LAT)
        expected_pole = (
            2.0 * next_state[..., 1] - next_state[..., 2]
        )
        torch.testing.assert_close(
            next_state[..., 0], expected_pole,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPoleCroppedProcessingUnittest:
    r'''Isolated unit tests for the crop and extrapolation helpers.'''

    def test_crop_pole_removes_first_row(self) -> None:
        r'''pole_index 0 drops the first latitude.'''
        out = crop_pole(torch.arange(4.0), pole_index=0)

        assert out.tolist() == [1.0, 2.0, 3.0]

    def test_crop_pole_removes_last_row(self) -> None:
        r'''pole_index -1 drops the last latitude.'''
        out = crop_pole(torch.arange(4.0), pole_index=-1)

        assert out.tolist() == [0.0, 1.0, 2.0]

    def test_extrapolate_pole_prepends_linear_value(self) -> None:
        r'''pole_index 0 prepends 2 * x1 - x2.'''
        out = extrapolate_pole(torch.tensor([1.0, 3.0]), pole_index=0)

        assert out.tolist() == [-1.0, 1.0, 3.0]

    def test_extrapolate_pole_appends_linear_value(self) -> None:
        r'''pole_index -1 appends 2 * x_n - x_(n-1).'''
        out = extrapolate_pole(torch.tensor([1.0, 3.0]), pole_index=-1)

        assert out.tolist() == [1.0, 3.0, 5.0]

    def test_crop_then_extrapolate_restores_linear_field(self) -> None:
        r'''A field linear in latitude survives crop + extrapolate.'''
        state = _make_linear_state(offset=2.0, slope=0.5)

        restored = extrapolate_pole(crop_pole(state))

        torch.testing.assert_close(restored, state)

    def test_post_forward_extrapolates_physical_state(self) -> None:
        r'''The pole row of the output is 2 * row1 - row2.'''
        post = _build_post()
        initial = _make_random_state()[:, 0]
        generator = torch.Generator().manual_seed(19921225)
        prediction = torch.randn(
            1, _N_CHANNELS, 4, _N_LAT - 1, generator=generator,
        )

        out = post(prediction=prediction, initial=initial)

        assert out.shape == initial.shape
        torch.testing.assert_close(
            out[..., 0], 2.0 * out[..., 1] - out[..., 2],
        )

    def test_post_supports_north_to_south_grids(self) -> None:
        r'''pole_index -1 crops and refills the last row.'''
        post = _build_post(pole_index=-1)
        initial = _make_linear_state(offset=1.0, slope=2.0)
        target = _make_linear_state(offset=4.0, slope=-1.0)

        latent = post.to_latent(target=target, initial=initial)
        recovered = post(prediction=latent, initial=initial)

        assert post.pole_index == -1
        torch.testing.assert_close(
            recovered[:, [0, 1]], target[:, [0, 1]],
        )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPoleCroppedProcessingErrors:
    r'''Error condition tests for the pole-cropping adapters.'''

    def test_crop_pole_rejects_single_row(self) -> None:
        r'''crop_pole needs at least two latitude rows.'''
        with pytest.raises(ValueError, match="two latitude rows"):
            crop_pole(torch.zeros(3, 1))

    def test_extrapolate_pole_rejects_invalid_index(self) -> None:
        r'''extrapolate_pole accepts only pole_index 0 or -1.'''
        with pytest.raises(ValueError, match="pole_index"):
            extrapolate_pole(torch.zeros(3, 2), pole_index=1)

    def test_pre_rejects_invalid_pole_index(self) -> None:
        r'''The pre adapter validates pole_index.'''
        with pytest.raises(ValueError, match="pole_index"):
            _build_pre(pole_index=2)

    def test_pre_rejects_spatial_statistics(self) -> None:
        r'''Spatial input statistics cannot follow the pole crop.'''
        spatial = torch.zeros(_N_CHANNELS, 4, _N_LAT).tolist()

        with pytest.raises(ValueError, match="one value per channel"):
            _build_pre(in_mean=spatial)

    def test_post_rejects_spatial_statistics(self) -> None:
        r'''Spatial residual statistics cannot follow the pole crop.'''
        spatial = torch.ones(_N_CHANNELS, 4, _N_LAT).tolist()

        with pytest.raises(ValueError, match="one value per channel"):
            _build_post(res_std=spatial)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestPoleCroppedProcessingEdgeCases:
    r'''Boundary condition tests for the pole-cropping helpers.'''

    def test_extrapolate_two_rows_gives_three(self) -> None:
        r'''The smallest valid input grows from two to three rows.'''
        out = extrapolate_pole(torch.zeros(2, 4, 2))

        assert out.shape == (2, 4, 3)

    def test_crop_pole_two_rows_leaves_one(self) -> None:
        r'''Cropping a two-row grid leaves a single row.'''
        out = crop_pole(torch.arange(2.0))

        assert out.tolist() == [1.0]
