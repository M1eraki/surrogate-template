#!/bin/env python
# -*- coding: utf-8 -*-

r'''Tests for longitude-circular, latitude-zero decoder padding.'''

import pytest
import torch

from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
    LongitudeCircularConv2d,
)


SMALL_MODEL_KWARGS = {
    "n_input": 4,
    "n_output": 3,
    "n_features": 16,
    "n_blocks": 1,
    "n_heads": 2,
    "n_embedding": 8,
    "mult": 1,
    "use_time": False,
    "head_hidden_channels": 8,
}


def _single_weight_conv(
        kernel_row: int,
        kernel_column: int,
) -> LongitudeCircularConv2d:
    conv = LongitudeCircularConv2d(
        1,
        1,
        kernel_size=3,
        bias=False,
    )
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, kernel_row, kernel_column] = 1.0
    return conv


def test_longitude_boundary_wraps_last_index_into_first_output() -> None:
    conv = _single_weight_conv(kernel_row=0, kernel_column=1)
    in_tensor = torch.zeros(1, 1, 4, 3)
    in_tensor[0, 0, -1, 1] = 7.0

    out_tensor = conv(in_tensor)

    assert out_tensor.shape == in_tensor.shape
    assert out_tensor[0, 0, 0, 1].item() == pytest.approx(7.0)


def test_latitude_boundary_is_zero_padded_not_wrapped() -> None:
    conv = _single_weight_conv(kernel_row=1, kernel_column=0)
    in_tensor = torch.zeros(1, 1, 4, 3)
    in_tensor[0, 0, 1, -1] = 7.0

    out_tensor = conv(in_tensor)

    assert out_tensor[0, 0, 1, 0].item() == pytest.approx(0.0)


def test_longitude_circular_conv_rejects_non_field_input() -> None:
    conv = LongitudeCircularConv2d(1, 1, kernel_size=3)

    with pytest.raises(
            ValueError,
            match=r"\[B, C, longitude, latitude\]",
    ):
        conv(torch.zeros(1, 4, 3))


def test_circular_transformer_preserves_full_resolution_shape() -> None:
    from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
        Transformer,
    )

    model = Transformer(**SMALL_MODEL_KWARGS).eval()

    out_tensor = model(torch.randn(1, 4, 64, 32))

    assert out_tensor.shape == (1, 3, 64, 32)


def test_all_decoder_convolutions_use_longitude_circular_padding() -> None:
    from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
        ConvPixelShuffleHead,
    )

    head = ConvPixelShuffleHead(
        n_features=16,
        n_output=3,
        n_embedding=8,
        hidden_channels=8,
    )

    assert isinstance(head.pre[0], LongitudeCircularConv2d)
    assert isinstance(head.up, LongitudeCircularConv2d)
    assert isinstance(head.out, LongitudeCircularConv2d)


def test_circular_and_baseline_models_have_identical_initial_parameters(
) -> None:
    from MyModel.networks.transformer_conv_pixelshuffle import (
        Transformer as ZeroPaddingTransformer,
    )
    from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
        Transformer as CircularTransformer,
    )

    torch.manual_seed(42)
    baseline = ZeroPaddingTransformer(**SMALL_MODEL_KWARGS)
    torch.manual_seed(42)
    circular = CircularTransformer(**SMALL_MODEL_KWARGS)

    baseline_state = baseline.state_dict()
    circular_state = circular.state_dict()

    assert baseline_state.keys() == circular_state.keys()
    for key in baseline_state:
        assert baseline_state[key].shape == circular_state[key].shape
        assert torch.equal(baseline_state[key], circular_state[key]), key


def test_up_convolution_retains_icnr_repeated_subkernels() -> None:
    from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
        ConvPixelShuffleHead,
    )

    head = ConvPixelShuffleHead(
        n_features=16,
        n_output=3,
        n_embedding=8,
        hidden_channels=8,
    )
    kernels = head.up.weight.detach().reshape(8, 4, 8, 3, 3)

    assert torch.equal(kernels[:, 0], kernels[:, 1])
    assert torch.equal(kernels[:, 0], kernels[:, 2])
    assert torch.equal(kernels[:, 0], kernels[:, 3])
