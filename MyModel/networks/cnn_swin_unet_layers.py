"""CNN and pre-norm Swin blocks for longitude-major fields."""

from math import gcd
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .swin_2d_layers import WindowSelfAttention2D
from .transformer_conv_pixelshuffle_lon_circular import LongitudeCircularConv2d


def cnn_token_coords(lat_deg: Sequence[float], lon_deg: Sequence[float]) -> torch.Tensor:
    """Return (colatitude, longitude) radians in [lon, lat, 2] order.

    The 2x2 stride-2 patch centres are 2*j + 0.5. The 3x3 stride-2
    convolution with padding 1 samples patch j = 2*i at its centre.
    Interpolate at 4*i + 0.5 on each cropped axis, including across 0°.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.unwrap(np.deg2rad(lon_deg))
    if any(len(axis) < 4 or len(axis) % 4 for axis in (lat, lon)):
        raise ValueError("Both cropped grid dimensions must be divisible by 4")
    lat_mid = (lat[::4] + lat[1::4]) / 2
    lon_mid = (lon[::4] + lon[1::4]) / 2
    colat, longitude = np.meshgrid(np.deg2rad(90 - lat_mid), lon_mid, indexing="xy")
    return torch.tensor(np.stack((colat, longitude), axis=-1), dtype=torch.float32)


class ResidualConv(nn.Module):
    """modulev2 ResBlock with longitude wrap and zero latitude padding."""

    def __init__(self, in_dim: int, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(gcd(32, in_dim), in_dim, eps=1e-6)
        self.conv1 = LongitudeCircularConv2d(in_dim, dim, 3)
        self.norm2 = nn.GroupNorm(gcd(32, dim), dim, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = LongitudeCircularConv2d(dim, dim, 3)
        self.skip = nn.Identity() if in_dim == dim else nn.Conv2d(in_dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return self.skip(x) + self.conv2(self.dropout(self.norm2(h)))


class LongitudeUpsample(nn.Module):
    """Wrap one input column and crop its two output columns on each side."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.pad(x, (0, 0, 1, 1), mode="circular"))[:, :, 2:-2, :]


class CNNSwinBlock(nn.Module):
    """Pre-LN residual branches with MyModel spherical window attention."""

    def __init__(
        self, dim: int, mlp_ratio: int, dropout: float,
        time_dim: Optional[int], **attention_kwargs,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = WindowSelfAttention2D(n_features=dim, **attention_kwargs)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(time_dim, 2 * dim) if time_dim is not None else None

    def forward(self, x: torch.Tensor, embedding: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.attn_norm(x)
        if self.gate_layer is not None:
            attn_gate, ffn_gate = self.gate_layer(embedding).unsqueeze(1).chunk(2, dim=-1)
            h = h * attn_gate
        x = x + self.attn(h)
        h = self.ffn_norm(x)
        if self.gate_layer is not None:
            h = h * ffn_gate
        return x + self.ffn(h)
