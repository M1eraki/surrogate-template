from __future__ import annotations

import pytest
import torch

from MyModel.networks.transformer_factorised_rope import (
    FactorisedRopeLayer,
    SelfAttentionLayer,
    Transformer,
)
from MyModel.networks.same_arch_factorised_rope_transformer import (
    SameArchFactorisedRopeTransformer,
)
from MyModel.networks.transformer_conv_pixelshuffle import (
    ConvPixelShuffleHead,
)
from MyModel.networks.transformer_factorised_rope_conv_pixelshuffle import (
    Transformer as ConvFactorisedTransformer,
)


def make_layer() -> FactorisedRopeLayer:
    return FactorisedRopeLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
    )


def test_factorised_rope_allocates_phase_groups() -> None:
    layer = make_layer()
    torch.testing.assert_close(
        layer.zonal_wavenumbers,
        torch.tensor([1.0, 2.0]),
    )
    torch.testing.assert_close(
        layer.meridional_wavenumbers,
        torch.tensor([1.0, 2.0]),
    )
    assert layer.cos_angles.shape == (12, 1, 4)
    assert layer.sin_angles.shape == (12, 1, 4)
    assert layer.gain_delta.shape == (2, 3, 4)


def test_phase_axes_follow_longitude_major_token_order() -> None:
    layer = make_layer()
    angles = layer.phase_angles
    # Tokens 0 and 1 share longitude but use adjacent latitudes.
    torch.testing.assert_close(angles[0, :2], angles[1, :2])
    assert not torch.allclose(angles[0, 2:], angles[1, 2:])
    # Tokens 0 and 3 share latitude but use adjacent longitudes.
    assert not torch.allclose(angles[0, :2], angles[3, :2])
    torch.testing.assert_close(angles[0, 2:], angles[3, 2:])


def test_zero_delta_produces_exact_unit_gain() -> None:
    layer = make_layer()
    reference = torch.zeros(1, 12, 2, 8)
    gains = layer.normalized_token_gains(reference)
    torch.testing.assert_close(gains, torch.ones_like(gains))


def test_nonuniform_gain_has_unit_rms_per_head_and_latitude() -> None:
    layer = make_layer()
    with torch.no_grad():
        layer.gain_delta.copy_(torch.tensor([
            [
                [0.5, -0.25, 0.75, -0.5],
                [0.1, 0.2, -0.3, 0.4],
                [-0.2, 0.6, 0.3, -0.1],
            ],
            [
                [-0.4, 0.8, -0.1, 0.2],
                [0.7, -0.2, 0.5, -0.6],
                [0.3, 0.1, -0.5, 0.9],
            ],
        ]))
    reference = torch.zeros(1, 12, 2, 8)
    gains = layer.normalized_token_gains(reference).reshape(4, 3, 2, 4)
    rms = gains[0].square().mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms))


def test_production_wavenumbers_repeat_one_to_sixteen_twice() -> None:
    layer = FactorisedRopeLayer(
        n_features=1024,
        n_heads=8,
        token_grid_shape=(32, 16),
        n_zonal_pairs=32,
        n_meridional_pairs=32,
        longitude_max_wavenumber=16,
        meridional_max_wavenumber=16,
    )
    expected = torch.arange(1, 17, dtype=torch.float32).repeat(2)
    torch.testing.assert_close(layer.zonal_wavenumbers, expected)
    torch.testing.assert_close(layer.meridional_wavenumbers, expected)


def test_latitude_gain_repeats_across_longitude() -> None:
    layer = make_layer()
    with torch.no_grad():
        layer.gain_delta[:, 1, 0] = 0.5
        layer.gain_delta[:, 1, 1] = -0.25
    reference = torch.zeros(1, 12, 2, 8)
    gains = layer.normalized_token_gains(reference).reshape(4, 3, 2, 4)
    for longitude_index in range(1, 4):
        torch.testing.assert_close(gains[0], gains[longitude_index])


def test_factorised_rope_preserves_shape_and_dtype() -> None:
    layer = make_layer()
    values = torch.randn(2, 12, 2, 8, dtype=torch.float32)
    output = layer(values)
    assert output.shape == values.shape
    assert output.dtype == values.dtype


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_features": 18}, "head dimension must be even"),
        ({"n_zonal_pairs": 1}, "sum to"),
        ({"longitude_max_wavenumber": 3}, "Nyquist"),
        ({"meridional_max_wavenumber": 0}, "positive"),
    ],
)
def test_factorised_rope_rejects_invalid_geometry(
    kwargs: dict[str, int],
    message: str,
) -> None:
    arguments = {
        "n_features": 16,
        "n_heads": 2,
        "token_grid_shape": (4, 3),
        "n_zonal_pairs": 2,
        "n_meridional_pairs": 2,
        "longitude_max_wavenumber": 2,
        "meridional_max_wavenumber": 2,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        FactorisedRopeLayer(**arguments)


def roll_longitude(
    tokens: torch.Tensor,
    n_longitude: int,
    n_latitude: int,
    shifts: int,
) -> torch.Tensor:
    token_map = tokens.reshape(
        tokens.shape[0],
        n_longitude,
        n_latitude,
        tokens.shape[-1],
    )
    return torch.roll(token_map, shifts=shifts, dims=1).reshape_as(tokens)


def test_factorised_attention_is_longitude_roll_equivariant() -> None:
    torch.manual_seed(7)
    attention = SelfAttentionLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
    ).eval()
    with torch.no_grad():
        attention.rope_layer.gain_delta.normal_(mean=0.0, std=0.1)
    tokens = torch.randn(2, 12, 16)
    actual = attention(roll_longitude(tokens, 4, 3, 1))
    expected = roll_longitude(attention(tokens), 4, 3, 1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_transformer_uses_independent_gain_per_block() -> None:
    model = Transformer(
        n_input=4,
        n_output=4,
        n_features=16,
        n_blocks=2,
        n_heads=2,
        n_embedding=8,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=False,
    )
    first = model.blocks[0].attn.rope_layer.gain_delta
    second = model.blocks[1].attn.rope_layer.gain_delta
    assert first.data_ptr() != second.data_ptr()
    assert not hasattr(model, "latitude_embedding")


def test_base_factorised_transformer_preserves_field_shape() -> None:
    model = Transformer(
        n_input=4,
        n_output=4,
        n_features=16,
        n_blocks=1,
        n_heads=2,
        n_embedding=8,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=False,
    ).eval()
    output = model(torch.randn(1, 4, 64, 32))
    assert output.shape == (1, 4, 64, 32)


def test_gain_delta_receives_gradient() -> None:
    layer = make_layer()
    values = torch.randn(2, 12, 2, 8, requires_grad=True)
    layer(values).square().mean().backward()
    assert layer.gain_delta.grad is not None
    assert torch.isfinite(layer.gain_delta.grad).all()


def make_wrapper(use_time: bool) -> SameArchFactorisedRopeTransformer:
    return SameArchFactorisedRopeTransformer(
        n_input=8,
        n_output=4,
        level_variable_indices=(0,),
        surface_variable_indices=(1,),
        level_count=2,
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=use_time,
        n_embedding=8,
        head_hidden_channels=8,
    ).eval()


def test_deterministic_wrapper_uses_factorised_conv_head() -> None:
    model = make_wrapper(use_time=False)
    output = model(torch.randn(1, 8, 64, 32))
    assert output.shape == (1, 4, 64, 32)
    assert isinstance(model.model.head, ConvPixelShuffleHead)
    assert not hasattr(model.model, "latitude_embedding")


def test_flow_wrapper_accepts_pseudo_time() -> None:
    model = make_wrapper(use_time=True)
    output = model(
        torch.randn(1, 8, 64, 32),
        pseudo_time=torch.rand(1, 1),
    )
    assert output.shape == (1, 4, 64, 32)


def test_wrapper_derives_deterministic_channel_count() -> None:
    model = SameArchFactorisedRopeTransformer(
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        n_embedding=8,
        head_hidden_channels=8,
    )
    assert model.n_input == 82
    assert model.n_output == 82


def test_default_width_supports_the_default_pair_allocation() -> None:
    attention = SelfAttentionLayer()
    assert attention.n_features_head == 128
    assert attention.rope_layer.n_pairs == 64

    model = ConvFactorisedTransformer(
        n_input=1,
        n_output=1,
        n_blocks=1,
        use_time=False,
        head_hidden_channels=1,
    )
    gain = model.blocks[0].attn.rope_layer.gain_delta
    assert gain.shape == (8, 16, 64)
