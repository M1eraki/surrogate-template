#!/bin/env python
# -*- coding: utf-8 -*-

r'''Tests for longitude-circular, latitude-zero decoder padding.'''

import pytest
import torch

from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
    LongitudeCircularConv2d,
)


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
