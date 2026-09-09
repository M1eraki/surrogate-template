from __future__ import annotations

import pytest
import torch

from MyModel.networks.transformer_factorised_rope import (
    FactorisedRopeLayer,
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
