# -*- coding: utf-8 -*-
r'''Tests for MyModel/networks/swin_2d_layers.py.

The central check compares the window attention with a reference
that runs full attention over all tokens, restricted by an explicit
mask built from the rolled window membership and the latitude wrap
regions. Matching outputs show that RoPE follows each token, that
longitude wraps periodically and that tokens across the poles never
attend to each other.
'''

# System modules
from typing import Tuple

# External modules
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

# Internal modules
from MyModel.networks.swin_2d_layers import (
    SwinBlock2D,
    WindowSelfAttention2D,
    build_lat_shift_mask,
    window_partition_2d,
    window_reverse_2d,
)


_GRID = (8, 4)
_WINDOW = (4, 2)
_N_TOKENS = _GRID[0] * _GRID[1]
_N_FEATURES = 16
_N_HEADS = 2


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_mesh(
        n_tokens: int = _N_TOKENS,
        n_harmonics: int = 4,
) -> torch.Tensor:
    r'''Return deterministic stand-in harmonic features.'''
    generator = torch.Generator().manual_seed(19921225)
    return torch.randn(n_tokens, n_harmonics, generator=generator)


def _build_attention(
        shift: Tuple[int, int],
) -> WindowSelfAttention2D:
    r'''Build a small window attention with a fixed seed.'''
    torch.manual_seed(19921225)
    return WindowSelfAttention2D(
        n_features=_N_FEATURES,
        n_heads=_N_HEADS,
        grid_shape=_GRID,
        window_size=_WINDOW,
        shift_size=shift,
        mesh_features=_make_mesh(),
        rope_alpha=1.0,
    )


def _make_tokens(
        batch_size: int = 2,
) -> torch.Tensor:
    r'''Return deterministic longitude-major tokens.'''
    generator = torch.Generator().manual_seed(19921225)
    return torch.randn(
        batch_size, _N_TOKENS, _N_FEATURES, generator=generator,
    )


def _reference_mask(
        shift: Tuple[int, int],
) -> torch.Tensor:
    r'''Return the (N, N) mask of tokens sharing a rolled window.'''
    n_lon, n_lat = _GRID
    win_lon, win_lat = _WINDOW
    lon_idx = torch.arange(n_lon).repeat_interleave(n_lat)
    lat_idx = torch.arange(n_lat).repeat(n_lon)
    lon_rolled = (lon_idx - shift[0]) % n_lon
    lat_rolled = (lat_idx - shift[1]) % n_lat
    window_id = (
        (lon_rolled // win_lon) * (n_lat // win_lat)
        + lat_rolled // win_lat
    )
    region = torch.zeros(_N_TOKENS, dtype=torch.long)
    if shift[1] > 0:
        top = (lat_rolled >= n_lat - win_lat) & (
            lat_rolled < n_lat - shift[1]
        )
        region[top] = 1
        region[lat_rolled >= n_lat - shift[1]] = 2
    same_window = window_id[:, None] == window_id[None, :]
    same_region = region[:, None] == region[None, :]
    return same_window & same_region


def _reference_attention(
        layer: WindowSelfAttention2D,
        tokens: torch.Tensor,
        shift: Tuple[int, int],
) -> torch.Tensor:
    r'''Run full attention restricted by the reference mask.'''
    batch_size = tokens.shape[0]
    qkv = layer.qkv_layer(tokens).view(
        batch_size, _N_TOKENS, 3, _N_HEADS, layer.head_dim,
    )
    query, key, value = qkv.unbind(dim=2)
    query = layer.rope_layer(layer.q_norm(query))
    key = layer.rope_layer(layer.k_norm(key))
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=_reference_mask(shift),
    )
    out = out.transpose(1, 2).reshape(
        batch_size, _N_TOKENS, _N_FEATURES,
    )
    return layer.out_layer(out)


def _token_index(
        lon: int,
        lat: int,
) -> int:
    r'''Return the longitude-major index of a grid token.'''
    return lon * _GRID[1] + lat


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwin2DFunctional:
    r'''End-to-end checks of window attention against a reference.'''

    @pytest.mark.parametrize("shift", [(0, 0), (2, 0), (2, 1)])
    def test_window_attention_matches_masked_full_attention(
            self,
            shift: Tuple[int, int],
    ) -> None:
        r'''Window attention equals masked attention over all tokens.'''
        layer = _build_attention(shift)
        tokens = _make_tokens()

        actual = layer(tokens)
        expected = _reference_attention(layer, tokens, shift)

        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_shifted_layer_connects_across_date_line(self) -> None:
        r'''Shifted windows join the first and last longitudes.'''
        layer = _build_attention((2, 1))
        tokens = _make_tokens()
        perturbed = tokens.clone()
        perturbed[:, _token_index(_GRID[0] - 1, 1)] += 1.0

        delta = layer(perturbed) - layer(tokens)

        assert delta[:, _token_index(0, 1)].abs().max() > 1e-4

    def test_shifted_layer_masks_tokens_across_poles(self) -> None:
        r'''Southernmost tokens ignore the northernmost row.'''
        layer = _build_attention((2, 1))
        tokens = _make_tokens()
        perturbed = tokens.clone()
        north = [_token_index(lon, _GRID[1] - 1) for lon in range(8)]
        south = [_token_index(lon, 0) for lon in range(8)]
        perturbed[:, north] += 1.0

        delta = layer(perturbed) - layer(tokens)

        torch.testing.assert_close(
            delta[:, south], torch.zeros_like(delta[:, south]),
        )

    def test_unshifted_layer_keeps_windows_separate(self) -> None:
        r'''Without a shift, windows do not exchange information.'''
        layer = _build_attention((0, 0))
        tokens = _make_tokens()
        perturbed = tokens.clone()
        perturbed[:, _token_index(_GRID[0] - 1, 1)] += 1.0

        delta = layer(perturbed) - layer(tokens)

        torch.testing.assert_close(
            delta[:, _token_index(0, 1)],
            torch.zeros_like(delta[:, 0]),
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwin2DUnittest:
    r'''Isolated unit tests for the window helpers and the block.'''

    def test_window_partition_orders_latitude_fastest(self) -> None:
        r'''The first window lists its tokens latitude fastest.'''
        grid = torch.arange(_N_TOKENS).view(1, *_GRID, 1)

        windows = window_partition_2d(grid, _WINDOW)

        assert windows.shape == (1, 2, 2, 8, 1)
        assert windows[0, 0, 0, :, 0].tolist() == [
            0, 1, 4, 5, 8, 9, 12, 13,
        ]

    def test_window_reverse_inverts_partition(self) -> None:
        r'''window_reverse_2d restores the partitioned grid.'''
        grid = torch.randn(2, *_GRID, 3, 5)

        restored = window_reverse_2d(
            window_partition_2d(grid, _WINDOW), _WINDOW,
        )

        torch.testing.assert_close(restored, grid)

    def test_build_lat_shift_mask_separates_wrapped_rows(self) -> None:
        r'''Only the last latitude window splits into two groups.'''
        mask = build_lat_shift_mask(4, (1, 2), 1)

        assert mask.shape == (2, 2, 2)
        assert mask[0].all()
        assert mask[1].tolist() == [[True, False], [False, True]]

    def test_attention_mask_only_for_latitude_shift(self) -> None:
        r'''attn_mask exists only when the latitude shift is set.'''
        assert _build_attention((0, 0)).attn_mask is None
        assert _build_attention((2, 0)).attn_mask is None
        assert _build_attention((2, 1)).attn_mask.shape == (2, 8, 8)

    def test_swin_block_starts_as_identity(self) -> None:
        r'''Zero layer scales make the block an identity map.'''
        block = SwinBlock2D(
            _N_FEATURES, _N_HEADS, 8, _GRID, _WINDOW, (2, 1),
            _make_mesh(),
        )
        tokens = _make_tokens()

        out = block(tokens, torch.zeros(2, 8))

        torch.testing.assert_close(out, tokens)

    def test_swin_block_gates_follow_embedding(self) -> None:
        r'''With open layer scales, the embedding changes the output.'''
        torch.manual_seed(19921225)
        block = SwinBlock2D(
            _N_FEATURES, _N_HEADS, 8, _GRID, _WINDOW, (2, 1),
            _make_mesh(), mult=1,
        )
        with torch.no_grad():
            block.gamma_attn.fill_(1.0)
            block.gamma_ffn.fill_(1.0)
        tokens = _make_tokens()

        out_zero = block(tokens, torch.zeros(2, 8))
        out_ones = block(tokens, torch.ones(2, 8))

        assert out_zero.shape == tokens.shape
        assert (out_zero - out_ones).abs().max() > 1e-4

    def test_swin_block_backpropagates_to_attention(self) -> None:
        r'''Gradients reach the attention weights of the block.'''
        block = SwinBlock2D(
            _N_FEATURES, _N_HEADS, 8, _GRID, _WINDOW, (2, 1),
            _make_mesh(),
        )
        with torch.no_grad():
            block.gamma_attn.fill_(1.0)

        block(_make_tokens(), torch.zeros(2, 8)).sum().backward()

        assert block.attn.qkv_layer.weight.grad.abs().sum() > 0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSwin2DErrors:
    r'''Error condition tests for the Swin layers.'''

    def test_attention_rejects_indivisible_heads(self) -> None:
        r'''n_features must be divisible by n_heads.'''
        with pytest.raises(ValueError, match="divisible by"):
            WindowSelfAttention2D(
                15, 2, _GRID, _WINDOW, (0, 0), _make_mesh(),
            )

    @pytest.mark.parametrize(
        "window, shift, message",
        [
            ((4, 2, 1), (0, 0), "two values"),
            ((0, 2), (0, 0), "positive"),
            ((3, 2), (0, 0), "does not divide"),
            ((4, 2), (4, 0), r"\[0, window_size\)"),
            ((4, 2), (0, -1), r"\[0, window_size\)"),
        ],
    )
    def test_attention_rejects_bad_window_config(
            self,
            window: tuple,
            shift: tuple,
            message: str,
    ) -> None:
        r'''Windows must tile the grid and shifts fit the windows.'''
        with pytest.raises(ValueError, match=message):
            WindowSelfAttention2D(
                _N_FEATURES, _N_HEADS, _GRID, window, shift,
                _make_mesh(),
            )

    def test_attention_rejects_mesh_of_wrong_size(self) -> None:
        r'''mesh_features needs one row per token.'''
        with pytest.raises(ValueError, match="mesh_features"):
            WindowSelfAttention2D(
                _N_FEATURES, _N_HEADS, _GRID, _WINDOW, (0, 0),
                _make_mesh(n_tokens=_N_TOKENS - 1),
            )

    def test_attention_rejects_wrong_token_count(self) -> None:
        r'''forward rejects inputs that do not match the grid.'''
        layer = _build_attention((0, 0))

        with pytest.raises(ValueError, match="tokens for grid"):
            layer(torch.randn(1, _N_TOKENS + 1, _N_FEATURES))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSwin2DEdgeCases:
    r'''Boundary condition tests for the Swin layers.'''

    def test_single_window_covers_whole_grid(self) -> None:
        r'''A window equal to the grid reduces to global attention.'''
        layer = WindowSelfAttention2D(
            _N_FEATURES, _N_HEADS, _GRID, _GRID, (0, 0), _make_mesh(),
        )
        tokens = _make_tokens()

        out = layer(tokens)

        assert out.shape == tokens.shape

    def test_batch_of_one_matches_batched_result(self) -> None:
        r'''Each batch member is processed independently.'''
        layer = _build_attention((2, 1))
        tokens = _make_tokens(batch_size=3)

        batched = layer(tokens)
        single = layer(tokens[1:2])

        torch.testing.assert_close(
            batched[1:2], single, atol=1e-5, rtol=1e-5,
        )
