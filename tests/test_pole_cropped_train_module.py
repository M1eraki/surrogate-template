# -*- coding: utf-8 -*-
r'''Tests for MyModel/modules/pole_cropped_train_module.py.

Checks that the latitude weights lose their pole entry while keeping
their mean, that the pole latitude is verified against the stored
latitudes, and that the loss runs on the cropped grid.
'''

# System modules
import pathlib
from typing import Any
from unittest.mock import MagicMock

# External modules
import pytest
import torch

# Internal modules
from MyModel.modules.pole_cropped_processing import (
    PoleCroppedSelectionNormalization,
    PoleExtrapolatedResidualPrediction,
)
from MyModel.modules.pole_cropped_train_module import (
    PoleCroppedSameArchTrainModule,
    _crop_lat_weights,
)
from MyModel.pipelines import PostPipeline, PrePipeline


_LAT_VALUES = [-90.0, -45.0, 0.0, 45.0, 90.0]
_LAT_WEIGHTS = [0.0, 0.75, 1.5, 0.75, 0.0]
_N_CHANNELS = 5


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _ScaledInputNet(torch.nn.Module):
    r'''Return the input times a constant; zero keeps zero loss.'''

    def __init__(
            self,
            scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(float(scale)))

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Return ``scale * in_tensor``.'''
        return self.scale * in_tensor


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_stats(
        path: pathlib.Path,
        lat_values: Any = _LAT_VALUES,
        lat_weights: Any = _LAT_WEIGHTS,
        include_lat_values: bool = True,
) -> str:
    r'''Write a statistics file with latitude weights and values.'''
    stats = {"lat_weights": torch.tensor(lat_weights)}
    if include_lat_values:
        stats["lat_values"] = torch.tensor(lat_values)
    torch.save(stats, str(path))
    return str(path)


def _build_module(
        stats_path: str,
        **overrides: Any,
) -> PoleCroppedSameArchTrainModule:
    r'''Build a training module on a 4 lon x 5 lat toy grid.'''
    pre = PoleCroppedSelectionNormalization(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        in_mean=[0.0] * _N_CHANNELS,
        in_std=[1.0] * _N_CHANNELS,
    )
    post = PoleExtrapolatedResidualPrediction(
        level_variable_indices=[0, 1],
        surface_variable_indices=[2],
        res_mean=[0.0] * _N_CHANNELS,
        res_std=[1.0] * _N_CHANNELS,
    )
    kwargs = {
        "network": _ScaledInputNet(),
        "pre_pipeline": PrePipeline(state=pre),
        "post_pipeline": PostPipeline(state=post),
        "lat_weights_path": stats_path,
        "state_key": "truth",
        "pipeline_key": "state",
        "lr": 1e-3,
        "lr_warmup_steps": 0,
        "total_steps": 10,
        "weight_decay": 0.0,
        "ema_rate": 0.0,
    }
    kwargs.update(overrides)
    module = PoleCroppedSameArchTrainModule(**kwargs)
    module.log = MagicMock()
    return module


def _make_batch(
        change: float = 0.0,
) -> dict:
    r'''Return a two-step batch whose second step adds ``change``.'''
    generator = torch.Generator().manual_seed(19921225)
    first = torch.randn(2, 1, 3, 2, 4, 5, generator=generator)
    return {"truth": torch.cat((first, first + change), dim=1)}


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPoleCroppedTrainModuleFunctional:
    r'''End-to-end tests for the pole-cropped training module.'''

    def test_loss_is_zero_for_zero_residual(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A zero network and zero residual give zero loss.'''
        module = _build_module(_create_stats(tmp_path / "stats.pt"))

        losses = module.estimate_loss(_make_batch(), prefix="val")

        assert losses["loss"].item() == pytest.approx(0.0)

    def test_loss_ignores_pole_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A change confined to the pole row leaves the loss at 0.'''
        module = _build_module(_create_stats(tmp_path / "stats.pt"))
        batch = _make_batch()
        batch["truth"][:, 1, ..., 0] += 5.0

        losses = module.estimate_loss(batch, prefix="val")

        assert losses["loss"].item() == pytest.approx(0.0)

    def test_loss_is_positive_off_the_pole(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A change on the kept rows yields a positive loss.'''
        module = _build_module(_create_stats(tmp_path / "stats.pt"))

        losses = module.estimate_loss(
            _make_batch(change=1.0), prefix="train",
        )

        assert losses["loss"].item() > 0.0


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPoleCroppedTrainModuleUnittest:
    r'''Isolated unit tests for the latitude weight cropping.'''

    def test_lat_weights_lose_pole_and_keep_mean(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Cropped weights have one row less and the same mean.'''
        module = _build_module(_create_stats(tmp_path / "stats.pt"))

        weights = module.lat_weights

        assert weights.shape == (4,)
        assert weights.mean().item() == pytest.approx(0.6)
        torch.testing.assert_close(
            weights, torch.tensor([0.6, 1.2, 0.6, 0.0]),
        )

    def test_crop_lat_weights_rescales_to_full_mean(self) -> None:
        r'''_crop_lat_weights keeps the mean of the full weights.'''
        out = _crop_lat_weights(
            torch.tensor([0.0, 1.0, 2.0, 3.0]),
            torch.tensor([-90.0, -30.0, 30.0, 90.0]),
            0,
            -90.0,
        )

        torch.testing.assert_close(out, torch.tensor([0.75, 1.5, 2.25]))

    def test_crop_lat_weights_drops_last_row(self) -> None:
        r'''pole_index -1 drops the last weight of an N->S grid.'''
        out = _crop_lat_weights(
            torch.tensor([3.0, 2.0, 1.0, 0.0]),
            torch.tensor([90.0, 30.0, -30.0, -90.0]),
            -1,
            -90.0,
        )

        torch.testing.assert_close(out, torch.tensor([2.25, 1.5, 0.75]))

    def test_module_stores_pole_settings(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The module keeps pole_index and expected_pole_lat.'''
        module = _build_module(_create_stats(tmp_path / "stats.pt"))

        assert module.pole_index == 0
        assert module.expected_pole_lat == pytest.approx(-90.0)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPoleCroppedTrainModuleErrors:
    r'''Error condition tests for the pole-cropped training module.'''

    def test_rejects_invalid_pole_index(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''pole_index must be 0 or -1.'''
        with pytest.raises(ValueError, match="pole_index"):
            _build_module(
                _create_stats(tmp_path / "stats.pt"), pole_index=2,
            )

    def test_rejects_missing_lat_values(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The stats file must hold the latitude values.'''
        path = _create_stats(
            tmp_path / "stats.pt", include_lat_values=False,
        )

        with pytest.raises(ValueError, match="lat_values"):
            _build_module(path)

    def test_rejects_wrong_pole_latitude(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An N->S grid with pole_index 0 fails the pole check.'''
        path = _create_stats(
            tmp_path / "stats.pt", lat_values=_LAT_VALUES[::-1],
        )

        with pytest.raises(ValueError, match="expected -90"):
            _build_module(path)

    def test_rejects_mismatched_lengths(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Weights and latitudes must have the same length.'''
        path = _create_stats(
            tmp_path / "stats.pt", lat_values=_LAT_VALUES[:-1],
        )

        with pytest.raises(ValueError, match="lat_values has shape"):
            _build_module(path)

    def test_rejects_two_dimensional_weights(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Pole cropping needs 1D latitude weights.'''
        path = _create_stats(tmp_path / "stats.pt")

        with pytest.raises(ValueError, match="1D latitude weights"):
            _build_module(path, lat_weights=[[1.0] * 5] * 4)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestPoleCroppedTrainModuleEdgeCases:
    r'''Boundary condition tests for the latitude weight cropping.'''

    def test_crop_lat_weights_two_rows(self) -> None:
        r'''Two rows crop to one weight equal to the full mean.'''
        out = _crop_lat_weights(
            torch.tensor([0.0, 2.0]),
            torch.tensor([-90.0, 90.0]),
            0,
            -90.0,
        )

        torch.testing.assert_close(out, torch.tensor([1.0]))
