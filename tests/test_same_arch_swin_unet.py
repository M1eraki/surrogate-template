# -*- coding: utf-8 -*-
r'''Tests for MyModel/networks/same_arch_swin_unet.py.

Checks the channel bookkeeping, the pole-row removal from the grid
coordinates (default grid and zarr coordinates) and the interface
expected by the flow-matching training module.
'''

# System modules
import pathlib
from typing import Any

# External modules
import numpy as np
import pytest
import torch
import xarray as xr

# Internal modules
from MyModel.networks.same_arch_swin_unet import SameArchSwinUNet


_SMALL_KWARGS = {
    "level_variable_indices": [0, 1],
    "surface_variable_indices": [2],
    "level_count": 3,
    "raw_grid_shape": [16, 9],
    "hires_features": 16,
    "n_heads": 2,
    "encoder_depth": 2,
    "bottleneck_depth": 1,
    "decoder_depth": 2,
    "window_size": [4, 2],
    "shift_size": [2, 1],
    "mult": 1,
    "hires_rope_max_l": 2,
    "lowres_rope_max_l": 1,
    "n_embedding": 8,
    "head_hidden_channels": 8,
}
_STATE_CHANNELS = 7


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_wrapper(
        **overrides: Any,
) -> SameArchSwinUNet:
    r'''Build a small wrapper with a fixed seed.'''
    torch.manual_seed(19921225)
    kwargs = dict(_SMALL_KWARGS)
    kwargs.update(overrides)
    return SameArchSwinUNet(**kwargs)


def _create_grid_store(
        path: pathlib.Path,
        lat_deg: np.ndarray,
) -> str:
    r'''Write a 16-longitude zarr store with the given latitudes.'''
    lon_deg = np.arange(16) * 22.5
    field = np.zeros((16, lat_deg.size), dtype=np.float32)
    xr.Dataset(
        {"truth": (("longitude", "latitude"), field)},
        coords={"longitude": lon_deg, "latitude": lat_deg},
    ).to_zarr(str(path), mode="w")
    return str(path)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSameArchSwinUNetFunctional:
    r'''End-to-end tests for the Swin U-Net wrapper.'''

    def test_forward_on_cropped_grid(self) -> None:
        r'''The wrapper maps a cropped state to a cropped output.'''
        net = _build_wrapper()

        out = net(torch.randn(2, _STATE_CHANNELS, 16, 8))

        assert out.shape == (2, _STATE_CHANNELS, 16, 8)

    def test_flow_configuration_takes_pseudo_time(self) -> None:
        r'''Flow setup: 2C inputs, C outputs and (B, 1) time.'''
        net = _build_wrapper(
            n_input=2 * _STATE_CHANNELS,
            n_output=_STATE_CHANNELS,
            use_time=True,
        )

        out = net(
            torch.randn(2, 2 * _STATE_CHANNELS, 16, 8),
            pseudo_time=torch.rand(2, 1),
        )

        assert net.n_input == 14
        assert net.n_output == 7
        assert net.use_time
        assert out.shape == (2, _STATE_CHANNELS, 16, 8)

    def test_coordinates_read_from_zarr_store(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''coord_source_path supplies the grid latitudes.'''
        path = _create_grid_store(
            tmp_path / "grid.zarr", np.linspace(-90.0, 90.0, 9),
        )

        net = _build_wrapper(coord_source_path=path)

        assert net.grid_shape == (16, 8)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSameArchSwinUNetUnittest:
    r'''Isolated unit tests for the wrapper bookkeeping.'''

    def test_channels_default_to_state_width(self) -> None:
        r'''n_input and n_output default to the flattened state.'''
        net = _build_wrapper()

        assert net.n_input == _STATE_CHANNELS
        assert net.n_output == _STATE_CHANNELS
        assert net.model.n_input == _STATE_CHANNELS

    def test_grid_shape_excludes_pole_row(self) -> None:
        r'''The network grid has one latitude less than the data.'''
        net = _build_wrapper()

        assert net.raw_grid_shape == (16, 9)
        assert net.grid_shape == (16, 8)

    def test_use_time_defaults_to_false(self) -> None:
        r'''The deterministic default keeps use_time off.'''
        net = _build_wrapper()

        assert not net.use_time
        assert net.n_embedding == 8

    def test_parameter_names_satisfy_flow_optimizer(self) -> None:
        r'''Names contain bias, norm and gate for no-decay groups.'''
        net = _build_wrapper(use_time=True)

        names = " ".join(name for name, _ in net.named_parameters())

        for keyword in ("bias", "norm", "gate"):
            assert keyword in names

    def test_north_to_south_grid_drops_last_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''pole_index -1 removes the south pole of an N->S grid.'''
        path = _create_grid_store(
            tmp_path / "grid.zarr", np.linspace(90.0, -90.0, 9),
        )

        net = _build_wrapper(coord_source_path=path, pole_index=-1)

        assert net.pole_index == -1
        assert net.grid_shape == (16, 8)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSameArchSwinUNetErrors:
    r'''Error condition tests for the wrapper.'''

    def test_rejects_invalid_pole_index(self) -> None:
        r'''pole_index must be 0 or -1.'''
        with pytest.raises(ValueError, match="pole_index"):
            _build_wrapper(pole_index=3)

    def test_rejects_grid_with_wrong_latitude_order(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A N->S grid with pole_index 0 fails the pole check.'''
        path = _create_grid_store(
            tmp_path / "grid.zarr", np.linspace(90.0, -90.0, 9),
        )

        with pytest.raises(ValueError, match="latitude order"):
            _build_wrapper(coord_source_path=path)

    def test_rejects_full_grid_input(self) -> None:
        r'''An input that still has the pole row is rejected.'''
        net = _build_wrapper()

        with pytest.raises(ValueError, match="pole row"):
            net(torch.randn(1, _STATE_CHANNELS, 16, 9))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSameArchSwinUNetEdgeCases:
    r'''Boundary condition tests for the wrapper.'''

    def test_surface_only_state(self) -> None:
        r'''A state without level variables has surface channels only.'''
        net = _build_wrapper(
            level_variable_indices=[], surface_variable_indices=[0, 1],
        )

        assert net.n_input == 2
        assert net(torch.randn(1, 2, 16, 8)).shape == (1, 2, 16, 8)
