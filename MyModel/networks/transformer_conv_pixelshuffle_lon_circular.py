#!/bin/env python
# -*- coding: utf-8 -*-

r'''ConvPixelShuffle decoder with periodic longitude boundaries.'''

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LongitudeCircularConv2d(nn.Conv2d):
    r'''Conv2d for fields laid out as [B, C, longitude, latitude].'''

    def __init__(self, *args, **kwargs) -> None:
        requested_padding = kwargs.pop("padding", 1)
        if requested_padding not in (1, (1, 1)):
            raise ValueError(
                "LongitudeCircularConv2d requires one-cell padding for "
                f"a 3x3 kernel, got padding={requested_padding}."
            )
        kwargs["padding"] = (0, 1)
        kwargs["padding_mode"] = "zeros"
        super().__init__(*args, **kwargs)

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        if in_tensor.ndim != 4:
            raise ValueError(
                "LongitudeCircularConv2d expects "
                "[B, C, longitude, latitude], "
                f"got shape {tuple(in_tensor.shape)}."
            )
        in_tensor = F.pad(
            in_tensor,
            (0, 0, 1, 1),
            mode="circular",
        )
        return super().forward(in_tensor)
