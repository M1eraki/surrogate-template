#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Tests for longitude RoPE with learned latitude embeddings.'''

# System modules

# External modules
import pytest
import torch

# Internal modules
from MyModel.networks.transformer_lon_rope_lat_pe import (
    LearnedLatitudeEmbedding,
    LongitudeRopeLayer,
    SelfAttentionLayer,
    Transformer,
)


def _roll_longitude(
        in_tensor: torch.Tensor,
        n_longitude: int,
        n_latitude: int,
        shifts: int,
) -> torch.Tensor:
    r'''Roll flattened longitude-major tokens along longitude.'''
    token_map = in_tensor.reshape(
        in_tensor.shape[0],
        n_longitude,
        n_latitude,
        in_tensor.shape[-1],
    )
    return torch.roll(token_map, shifts=shifts, dims=1).reshape_as(
        in_tensor
    )


def test_latitude_embedding_repeats_only_along_longitude() -> None:
    r'''Every longitude receives the same learned latitude rows.'''
    layer = LearnedLatitudeEmbedding(
        n_features=6,
        token_grid_shape=(4, 3),
        init_std=0.02,
    )
    expected_rows = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    with torch.no_grad():
        layer.embedding.copy_(expected_rows)

    output = layer(torch.zeros(2, 12, 6)).reshape(2, 4, 3, 6)

    for longitude_idx in range(4):
        torch.testing.assert_close(
            output[:, longitude_idx],
            expected_rows.unsqueeze(0).expand(2, -1, -1),
        )


def test_longitude_rope_uses_repeated_integer_wavenumbers() -> None:
    r'''Rotary pairs cycle through integer zonal wavenumbers.'''
    layer = LongitudeRopeLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        max_wavenumber=2,
    )

    torch.testing.assert_close(
        layer.wavenumbers,
        torch.tensor([1, 2, 1, 2], dtype=torch.float32),
    )
    assert layer.cos_angles.shape == (12, 1, 4)
    assert layer.sin_angles.shape == (12, 1, 4)
    assert tuple(layer.parameters()) == ()


def test_longitude_rope_is_periodic_across_full_turn() -> None:
    r'''Integer rotary phases close exactly after a full turn.'''
    layer = LongitudeRopeLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        max_wavenumber=2,
    )
    phase = 2 * torch.pi * layer.wavenumbers

    torch.testing.assert_close(
        torch.cos(phase),
        torch.ones_like(phase),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        torch.sin(phase),
        torch.zeros_like(phase),
        atol=1e-6,
        rtol=0,
    )


def test_attention_is_equivariant_to_token_aligned_longitude_roll() -> None:
    r'''Latitude PE and longitude RoPE commute with longitude rolls.'''
    torch.manual_seed(7)
    latitude_embedding = LearnedLatitudeEmbedding(
        n_features=16,
        token_grid_shape=(4, 3),
    )
    attention = SelfAttentionLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        longitude_max_wavenumber=2,
    ).eval()
    tokens = torch.randn(2, 12, 16)
    positioned = latitude_embedding(tokens)

    actual = attention(_roll_longitude(positioned, 4, 3, 1))
    expected = _roll_longitude(attention(positioned), 4, 3, 1)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_longitude_rope_rejects_invalid_head_dimension() -> None:
    r'''Each attention head must split into two-dimensional pairs.'''
    with pytest.raises(ValueError, match="head dimension must be even"):
        LongitudeRopeLayer(
            n_features=20,
            n_heads=4,
            token_grid_shape=(4, 3),
            max_wavenumber=2,
        )


def test_longitude_rope_rejects_wavenumber_above_nyquist() -> None:
    r'''The largest zonal wavenumber cannot exceed Nyquist.'''
    with pytest.raises(ValueError, match="Nyquist"):
        LongitudeRopeLayer(
            n_features=16,
            n_heads=2,
            token_grid_shape=(4, 3),
            max_wavenumber=3,
        )


def test_base_transformer_preserves_full_resolution_shape() -> None:
    r'''The new positional backbone preserves the original field shape.'''
    model = Transformer(
        n_input=4,
        n_output=4,
        n_features=16,
        n_blocks=1,
        n_heads=2,
        n_embedding=8,
        mult=1,
        use_time=False,
    ).eval()

    output = model(torch.randn(1, 4, 64, 32))

    assert output.shape == (1, 4, 64, 32)


def test_same_arch_wrapper_uses_conv_pixelshuffle_and_time() -> None:
    r'''The flow-compatible wrapper preserves its public contract.'''
    from MyModel.networks import SameArchLonRopeLatPETransformer
    from MyModel.networks.transformer_conv_pixelshuffle import (
        ConvPixelShuffleHead,
    )

    model = SameArchLonRopeLatPETransformer(
        n_input=8,
        n_output=4,
        level_variable_indices=(0,),
        surface_variable_indices=(1,),
        level_count=2,
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        use_time=True,
        n_embedding=8,
        head_hidden_channels=8,
    ).eval()

    output = model(
        torch.randn(1, 8, 64, 32),
        pseudo_time=torch.rand(1, 1),
    )

    assert output.shape == (1, 4, 64, 32)
    assert model.n_input == 8
    assert model.n_output == 4
    assert model.level_variable_indices == (0,)
    assert model.surface_variable_indices == (1,)
    assert isinstance(model.model.head, ConvPixelShuffleHead)
    assert model.model.latitude_embedding.embedding.shape == (16, 16)
