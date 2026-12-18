#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Two-dimensional Swin window attention on a longitude-latitude grid.

Tokens are laid out longitude-major, ``(B, n_lon * n_lat, C)``.
Attention is restricted to non-overlapping windows of
``(window_lon, window_lat)`` tokens. Shifted blocks roll the grid
by half a window before partitioning:

* longitude is periodic, so the roll needs no mask;
* latitude is not periodic, so tokens that wrapped across the
  poles are masked from each other.

Positions enter through the spherical rotary embedding. It is
applied to queries and keys at each token's true position before
the roll, so every token keeps its own encoding whichever window
it lands in, including windows that cross the date line.
'''

# System modules
import logging
from typing import Optional, Sequence, Tuple

# External modules
import torch
import torch.nn.functional as F  # noqa: N812

# Internal modules
from .transformer import MLPLayer, MixedPrecisionRMSNorm, self_attention
from .transformer_unet import MeshSphericalRopeLayer


main_logger = logging.getLogger(__name__)

__all__ = [
    "SwinBlock2D",
    "WindowSelfAttention2D",
    "build_lat_shift_mask",
    "window_partition_2d",
    "window_reverse_2d",
]


def _pair(
        values: Sequence[int],
        name: str,
) -> Tuple[int, int]:
    r'''
    Return a sequence of two integers as a tuple.

    Parameters
    ----------
    values : sequence of int
        Two values ordered as ``(longitude, latitude)``.
    name : str
        Argument name for error messages.

    Returns
    -------
    Tuple[int, int]
        The two values as integers.

    Raises
    ------
    ValueError
        If ``values`` does not hold exactly two entries.

    Examples
    --------
    >>> _pair([12, 12], "window_size")
    (12, 12)
    '''
    pair = tuple(int(value) for value in values)
    if len(pair) != 2:
        raise ValueError(
            f"{name} must hold two values (lon, lat), got "
            f"{tuple(values)}."
        )
    return pair[0], pair[1]


def _validate_window_config(
        grid_shape: Sequence[int],
        window_size: Sequence[int],
        shift_size: Sequence[int],
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    r'''
    Check that windows tile the grid and shifts fit the windows.

    Parameters
    ----------
    grid_shape : sequence of int
        Token grid as ``(n_lon, n_lat)``.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.
    shift_size : sequence of int
        Shift as ``(shift_lon, shift_lat)``.

    Returns
    -------
    Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]
        Validated grid, window and shift.

    Raises
    ------
    ValueError
        If a size is not positive, a window does not divide the
        grid, or a shift is outside ``[0, window)``.

    Examples
    --------
    >>> _validate_window_config((120, 60), (12, 12), (6, 6))
    ((120, 60), (12, 12), (6, 6))
    '''
    grid = _pair(grid_shape, "grid_shape")
    window = _pair(window_size, "window_size")
    shift = _pair(shift_size, "shift_size")
    for axis in range(2):
        if grid[axis] < 1 or window[axis] < 1:
            raise ValueError(
                f"grid_shape {grid} and window_size {window} must "
                "be positive."
            )
        if grid[axis] % window[axis] != 0:
            raise ValueError(
                f"window_size {window} does not divide the token "
                f"grid {grid}."
            )
        if not 0 <= shift[axis] < window[axis]:
            raise ValueError(
                f"shift_size {shift} must lie in [0, window_size) "
                f"for window_size {window}."
            )
    return grid, window, shift


def window_partition_2d(
        tensor: torch.Tensor,
        window_size: Sequence[int],
) -> torch.Tensor:
    r'''
    Split a grid into non-overlapping windows.

    Parameters
    ----------
    tensor : torch.Tensor
        Grid of shape ``(B, n_lon, n_lat, *rest)``.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.

    Returns
    -------
    torch.Tensor
        Windows of shape ``(B, n_lon // window_lon,
        n_lat // window_lat, window_lon * window_lat, *rest)``.
        Inside a window the latitude index runs fastest.

    Examples
    --------
    >>> window_partition_2d(torch.zeros(2, 8, 4, 3), (4, 2)).shape
    torch.Size([2, 2, 2, 8, 3])
    '''
    window_lon, window_lat = _pair(window_size, "window_size")
    batch_size, n_lon, n_lat = tensor.shape[:3]
    rest = tensor.shape[3:]
    tensor = tensor.reshape(
        batch_size,
        n_lon // window_lon, window_lon,
        n_lat // window_lat, window_lat,
        *rest,
    ).movedim(3, 2)
    return tensor.reshape(
        batch_size,
        n_lon // window_lon,
        n_lat // window_lat,
        window_lon * window_lat,
        *rest,
    )


def window_reverse_2d(
        windows: torch.Tensor,
        window_size: Sequence[int],
) -> torch.Tensor:
    r'''
    Merge windows back into the grid; inverse of the partition.

    Parameters
    ----------
    windows : torch.Tensor
        Windows of shape ``(B, n_win_lon, n_win_lat,
        window_lon * window_lat, *rest)``.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.

    Returns
    -------
    torch.Tensor
        Grid of shape ``(B, n_win_lon * window_lon,
        n_win_lat * window_lat, *rest)``.

    Examples
    --------
    >>> window_reverse_2d(torch.zeros(2, 2, 2, 8, 3), (4, 2)).shape
    torch.Size([2, 8, 4, 3])
    '''
    window_lon, window_lat = _pair(window_size, "window_size")
    batch_size, n_win_lon, n_win_lat = windows.shape[:3]
    rest = windows.shape[4:]
    windows = windows.reshape(
        batch_size, n_win_lon, n_win_lat,
        window_lon, window_lat, *rest,
    ).movedim(2, 3)
    return windows.reshape(
        batch_size,
        n_win_lon * window_lon,
        n_win_lat * window_lat,
        *rest,
    )


def build_lat_shift_mask(
        n_lat: int,
        window_size: Sequence[int],
        shift_lat: int,
) -> torch.Tensor:
    r'''
    Build the attention mask for a latitude-shifted window layer.

    After rolling the grid by ``-shift_lat`` along latitude, the
    last latitude window holds the northernmost rows next to the
    southernmost ones. Tokens of the two groups must not attend to
    each other. Rolled rows are labelled 0 (unaffected), 1 (rows
    that stayed at the top) and 2 (rows that wrapped around); only
    equal labels may attend.

    Parameters
    ----------
    n_lat : int
        Number of latitude tokens.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.
    shift_lat : int
        Latitude shift in tokens, ``0 < shift_lat < window_lat``.

    Returns
    -------
    torch.Tensor
        Boolean mask of shape ``(n_lat // window_lat, n_win, n_win)``
        with ``n_win = window_lon * window_lat``; True marks pairs
        that may attend.

    Examples
    --------
    >>> build_lat_shift_mask(60, (12, 12), 6).shape
    torch.Size([5, 144, 144])
    '''
    window_lon, window_lat = _pair(window_size, "window_size")
    labels = torch.zeros(n_lat, dtype=torch.long)
    labels[n_lat - window_lat:n_lat - shift_lat] = 1
    labels[n_lat - shift_lat:] = 2
    labels = labels.view(n_lat // window_lat, 1, window_lat)
    labels = labels.expand(-1, window_lon, -1).reshape(
        n_lat // window_lat, window_lon * window_lat,
    )
    return labels[:, :, None] == labels[:, None, :]


class WindowSelfAttention2D(torch.nn.Module):
    r'''
    Window self-attention with spherical RoPE and periodic longitude.

    Parameters
    ----------
    n_features : int
        Token width.
    n_heads : int
        Number of attention heads.
    grid_shape : sequence of int
        Token grid as ``(n_lon, n_lat)``.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.
    shift_size : sequence of int
        Roll as ``(shift_lon, shift_lat)``; ``(0, 0)`` disables it.
    mesh_features : torch.Tensor
        Spherical harmonic features at the token positions,
        shape ``(n_lon * n_lat, n_harmonics)``.
    rope_alpha : float, optional, default = 1.0
        Scale of the rotary angles.

    Attributes
    ----------
    grid_shape : Tuple[int, int]
        Token grid.
    window_size : Tuple[int, int]
        Window size.
    shift_size : Tuple[int, int]
        Roll applied before partitioning.
    attn_mask : torch.Tensor or None
        Latitude wrap mask, None when ``shift_lat`` is 0.

    Raises
    ------
    ValueError
        If ``n_features`` is not divisible by ``n_heads``, the
        window configuration is invalid, or ``mesh_features`` has
        the wrong number of rows.

    Examples
    --------
    >>> mesh = torch.randn(32, 4)
    >>> layer = WindowSelfAttention2D(16, 2, (8, 4), (4, 2), (2, 1), mesh)
    >>> layer(torch.randn(3, 32, 16)).shape
    torch.Size([3, 32, 16])
    '''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            grid_shape: Sequence[int],
            window_size: Sequence[int],
            shift_size: Sequence[int],
            mesh_features: torch.Tensor,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if n_features % n_heads != 0:
            raise ValueError(
                f"n_features={n_features} must be divisible by "
                f"n_heads={n_heads}."
            )
        self.grid_shape, self.window_size, self.shift_size = (
            _validate_window_config(grid_shape, window_size, shift_size)
        )
        n_tokens = self.grid_shape[0] * self.grid_shape[1]
        if mesh_features.shape[0] != n_tokens:
            raise ValueError(
                f"mesh_features has {mesh_features.shape[0]} rows, "
                f"expected {n_tokens} tokens."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.head_dim = self.n_features // self.n_heads
        self.qkv_layer = torch.nn.Linear(
            self.n_features, 3 * self.n_features, bias=False,
        )
        self.q_norm = MixedPrecisionRMSNorm(self.head_dim)
        self.k_norm = MixedPrecisionRMSNorm(self.head_dim)
        self.rope_layer = MeshSphericalRopeLayer(
            head_dim=self.head_dim,
            n_heads=self.n_heads,
            mesh_features=mesh_features,
            alpha=rope_alpha,
        )
        self.out_layer = torch.nn.Linear(
            self.n_features, self.n_features, bias=False,
        )
        mask = (
            build_lat_shift_mask(
                self.grid_shape[1], self.window_size,
                self.shift_size[1],
            )
            if self.shift_size[1] > 0 else None
        )
        self.attn_mask: Optional[torch.Tensor]
        self.register_buffer("attn_mask", mask, persistent=False)

    def _roll(
            self,
            grid: torch.Tensor,
            sign: int,
    ) -> torch.Tensor:
        r'''
        Roll a ``(B, n_lon, n_lat, ...)`` grid by the shift.

        Parameters
        ----------
        grid : torch.Tensor
            Token grid.
        sign : int
            -1 before partitioning, +1 to undo the roll.

        Returns
        -------
        torch.Tensor
            Rolled grid, or ``grid`` itself without a shift.

        Examples
        --------
        >>> rolled = layer._roll(grid, sign=-1)
        '''
        if self.shift_size == (0, 0):
            return grid
        return torch.roll(
            grid,
            shifts=(sign * self.shift_size[0], sign * self.shift_size[1]),
            dims=(1, 2),
        )

    def _attend(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            batch_size: int,
            n_win_lon: int,
    ) -> torch.Tensor:
        r'''
        Run attention inside every window.

        Parameters
        ----------
        query, key, value : torch.Tensor
            Window tensors of shape ``(B * n_windows, n_win,
            n_heads, head_dim)`` ordered as
            ``(batch, window_lon, window_lat)``.
        batch_size : int
            Batch size ``B``.
        n_win_lon : int
            Number of windows along longitude.

        Returns
        -------
        torch.Tensor
            Attention output with the shape of ``query``.

        Examples
        --------
        >>> out = layer._attend(q, k, v, batch_size=2, n_win_lon=10)
        '''
        if self.attn_mask is None:
            return self_attention(query, key, value)
        n_win = query.shape[1]
        mask = self.attn_mask[None, None].expand(
            batch_size, n_win_lon, -1, -1, -1,
        ).reshape(-1, 1, n_win, n_win)
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=mask,
        )
        return out.transpose(1, 2)

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Apply window attention to longitude-major tokens.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Tokens of shape ``(B, n_lon * n_lat, n_features)``.

        Returns
        -------
        torch.Tensor
            Output tokens with the same shape.

        Raises
        ------
        ValueError
            If the token count does not match the grid.

        Examples
        --------
        >>> layer(torch.randn(3, 32, 16)).shape
        torch.Size([3, 32, 16])
        '''
        batch_size, n_tokens, _ = in_tensor.shape
        n_lon, n_lat = self.grid_shape
        if n_tokens != n_lon * n_lat:
            raise ValueError(
                f"Expected {n_lon * n_lat} tokens for grid "
                f"{self.grid_shape}, got {n_tokens}."
            )
        qkv = self.qkv_layer(in_tensor).view(
            batch_size, n_tokens, 3, self.n_heads, self.head_dim,
        )
        query, key, value = qkv.unbind(dim=2)
        query = self.rope_layer(self.q_norm(query))
        key = self.rope_layer(self.k_norm(key))
        qkv = torch.stack((query, key, value), dim=2).view(
            batch_size, n_lon, n_lat, 3, self.n_heads, self.head_dim,
        )
        windows = window_partition_2d(
            self._roll(qkv, sign=-1), self.window_size,
        )
        n_win_lon, n_win_lat, n_win = windows.shape[1:4]
        query, key, value = windows.reshape(
            -1, n_win, 3, self.n_heads, self.head_dim,
        ).unbind(dim=2)
        out = self._attend(query, key, value, batch_size, n_win_lon)
        out = out.reshape(
            batch_size, n_win_lon, n_win_lat, n_win, self.n_features,
        )
        out = self._roll(
            window_reverse_2d(out, self.window_size), sign=1,
        )
        return self.out_layer(
            out.reshape(batch_size, n_tokens, self.n_features)
        )


class SwinBlock2D(torch.nn.Module):
    r'''
    Conditioned window-attention block in the same-arch style.

    The block mirrors ``TransformerBlock``: RMS-normalised inputs
    are scaled by gates computed from the time embedding, and both
    residual branches carry zero-initialised layer scales. With a
    zero embedding (``use_time=False``) the gates reduce to the
    learned biases of ``gate_layer``.

    Parameters
    ----------
    n_features : int
        Token width.
    n_heads : int
        Number of attention heads.
    n_embedding : int
        Width of the time embedding.
    grid_shape : sequence of int
        Token grid as ``(n_lon, n_lat)``.
    window_size : sequence of int
        Window as ``(window_lon, window_lat)``.
    shift_size : sequence of int
        Roll as ``(shift_lon, shift_lat)``.
    mesh_features : torch.Tensor
        Spherical harmonic features at the token positions.
    mult : int, optional, default = 2
        Hidden width multiplier of the SwiGLU MLP.
    rope_alpha : float, optional, default = 1.0
        Scale of the rotary angles.

    Raises
    ------
    ValueError
        See :class:`WindowSelfAttention2D`.

    Examples
    --------
    >>> block = SwinBlock2D(16, 2, 8, (8, 4), (4, 2), (0, 0), mesh)
    >>> block(torch.randn(3, 32, 16), torch.zeros(3, 8)).shape
    torch.Size([3, 32, 16])
    '''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            n_embedding: int,
            grid_shape: Sequence[int],
            window_size: Sequence[int],
            shift_size: Sequence[int],
            mesh_features: torch.Tensor,
            mult: int = 2,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.gate_layer = torch.nn.Linear(
            n_embedding, 2 * n_features, bias=True,
        )
        self.attn_norm = MixedPrecisionRMSNorm(n_features)
        self.attn = WindowSelfAttention2D(
            n_features=n_features,
            n_heads=n_heads,
            grid_shape=grid_shape,
            window_size=window_size,
            shift_size=shift_size,
            mesh_features=mesh_features,
            rope_alpha=rope_alpha,
        )
        self.ffn_norm = MixedPrecisionRMSNorm(n_features)
        self.ffn = MLPLayer(n_features=n_features, mult=mult)
        self.gamma_attn = torch.nn.Parameter(torch.zeros(n_features))
        self.gamma_ffn = torch.nn.Parameter(torch.zeros(n_features))

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Apply the gated attention and MLP branches.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Tokens of shape ``(B, n_tokens, n_features)``.
        embedding : torch.Tensor
            Time embedding of shape ``(B, n_embedding)``.

        Returns
        -------
        torch.Tensor
            Output tokens with the shape of ``in_tensor``.

        Examples
        --------
        >>> block(torch.randn(3, 32, 16), torch.zeros(3, 8)).shape
        torch.Size([3, 32, 16])
        '''
        gate_attn, gate_ffn = self.gate_layer(
            embedding
        ).unsqueeze(1).chunk(2, dim=-1)
        attn_input = self.attn_norm(in_tensor) * gate_attn
        out_tensor = in_tensor + self.gamma_attn * self.attn(attn_input)
        ffn_input = self.ffn_norm(out_tensor) * gate_ffn
        return out_tensor + self.gamma_ffn * self.ffn(ffn_input)
