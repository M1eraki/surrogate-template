#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Transformer with zonal RoPE and learned latitude embeddings.'''

# System modules
import logging
import math
from typing import Sequence

# External modules
import torch

# Internal modules
from .transformer import (
    Head,
    MLPLayer,
    MixedPrecisionRMSNorm,
    RandomFourierEmbedding,
    Tokenizer,
    self_attention,
)


main_logger = logging.getLogger(__name__)


__all__ = [
    "LearnedLatitudeEmbedding",
    "LongitudeRopeLayer",
    "SelfAttentionLayer",
    "Transformer",
    "TransformerBlock",
    "get_net",
]


TOKEN_GRID_SHAPE = (32, 16)


def _validate_token_grid_shape(
        token_grid_shape: Sequence[int],
) -> tuple[int, int]:
    r'''Validate and normalize a longitude-latitude token grid.'''
    normalized = tuple(int(value) for value in token_grid_shape)
    if len(normalized) != 2 or any(value <= 0 for value in normalized):
        raise ValueError(
            "token_grid_shape must contain two positive values, "
            f"got {normalized}."
        )
    return normalized


class LearnedLatitudeEmbedding(torch.nn.Module):
    r'''Add one learned embedding per latitude row to flattened tokens.'''

    def __init__(
            self,
            n_features: int,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if n_features <= 0:
            raise ValueError(
                f"n_features must be positive, got {n_features}."
            )
        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )
        self.n_features = int(n_features)
        self.n_longitude, self.n_latitude = (
            _validate_token_grid_shape(token_grid_shape)
        )
        self.embedding = torch.nn.Parameter(
            torch.empty(self.n_latitude, self.n_features)
        )
        torch.nn.init.normal_(self.embedding, mean=0.0, std=init_std)

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Add latitude rows repeated over all longitude positions.'''
        expected_tokens = self.n_longitude * self.n_latitude
        if in_tensor.ndim != 3:
            raise ValueError(
                "in_tensor must have shape (batch, tokens, features), "
                f"got {tuple(in_tensor.shape)}."
            )
        if in_tensor.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens, got "
                f"{in_tensor.shape[1]}."
            )
        if in_tensor.shape[2] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got "
                f"{in_tensor.shape[2]}."
            )
        position = self.embedding.repeat(self.n_longitude, 1)
        position = position.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        return in_tensor + position.unsqueeze(0)


class LongitudeRopeLayer(torch.nn.Module):
    r'''Rotate attention pairs using fixed integer longitude phases.'''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            max_wavenumber: int = 16,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_features % n_heads != 0:
            raise ValueError(
                "n_features must be divisible by a positive n_heads."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.head_features = self.n_features // self.n_heads
        if self.head_features % 2 != 0:
            raise ValueError("The attention head dimension must be even.")
        self.n_longitude, self.n_latitude = (
            _validate_token_grid_shape(token_grid_shape)
        )
        nyquist = self.n_longitude // 2
        if max_wavenumber <= 0 or max_wavenumber > nyquist:
            raise ValueError(
                "max_wavenumber must be positive and cannot exceed the "
                f"longitude Nyquist limit {nyquist}, got "
                f"{max_wavenumber}."
            )
        self.max_wavenumber = int(max_wavenumber)
        n_pairs = self.head_features // 2
        wavenumbers = (
            torch.arange(n_pairs, dtype=torch.float32)
            .remainder(self.max_wavenumber)
            .add(1)
        )
        longitude = (
            2.0
            * math.pi
            * torch.arange(self.n_longitude, dtype=torch.float32)
            / self.n_longitude
        )
        token_longitude = longitude.repeat_interleave(self.n_latitude)
        angles = token_longitude[:, None] * wavenumbers[None, :]
        self.register_buffer(
            "wavenumbers",
            wavenumbers,
            persistent=False,
        )
        self.register_buffer(
            "cos_angles",
            torch.cos(angles).unsqueeze(1),
            persistent=False,
        )
        self.register_buffer(
            "sin_angles",
            torch.sin(angles).unsqueeze(1),
            persistent=False,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply fixed zonal rotations to interleaved feature pairs.'''
        expected_tokens = self.n_longitude * self.n_latitude
        if in_tensor.ndim != 4:
            raise ValueError(
                "in_tensor must have shape "
                "(batch, tokens, heads, head_features)."
            )
        if in_tensor.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens, got "
                f"{in_tensor.shape[1]}."
            )
        if in_tensor.shape[2] != self.n_heads:
            raise ValueError(
                f"Expected {self.n_heads} heads, got "
                f"{in_tensor.shape[2]}."
            )
        if in_tensor.shape[3] != self.head_features:
            raise ValueError(
                f"Expected head dimension {self.head_features}, got "
                f"{in_tensor.shape[3]}."
            )
        cos_angles = self.cos_angles.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        sin_angles = self.sin_angles.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        even = in_tensor[..., 0::2]
        odd = in_tensor[..., 1::2]
        rotated_even = even * cos_angles - odd * sin_angles
        rotated_odd = even * sin_angles + odd * cos_angles
        return torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        ).reshape_as(in_tensor)


class SelfAttentionLayer(torch.nn.Module):
    r'''Global attention with fixed integer-wavenumber longitude RoPE.'''

    def __init__(
            self,
            n_features: int = 512,
            n_heads: int = 8,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            longitude_max_wavenumber: int = 16,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_features % n_heads != 0:
            raise ValueError(
                "n_features must be divisible by a positive n_heads."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.n_features_head = self.n_features // self.n_heads
        self.qkv_layer = torch.nn.Linear(
            self.n_features,
            self.n_features * 3,
            bias=False,
        )
        self.q_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.k_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.rope_layer = LongitudeRopeLayer(
            n_features=self.n_features,
            n_heads=self.n_heads,
            token_grid_shape=token_grid_shape,
            max_wavenumber=longitude_max_wavenumber,
        )
        self.out_layer = torch.nn.Linear(
            self.n_features,
            self.n_features,
            bias=False,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Project, rotate and globally attend over input tokens.'''
        batch_size, n_tokens, _ = in_tensor.shape
        qkv_proj = self.qkv_layer(in_tensor).view(
            batch_size,
            n_tokens,
            3,
            self.n_heads,
            self.n_features_head,
        )
        q_proj, k_proj, v_proj = qkv_proj.unbind(dim=2)
        q_proj = self.rope_layer(self.q_norm(q_proj))
        k_proj = self.rope_layer(self.k_norm(k_proj))
        out_tensor = self_attention(q_proj, k_proj, v_proj)
        out_tensor = out_tensor.reshape(batch_size, n_tokens, -1)
        return self.out_layer(out_tensor)


class TransformerBlock(torch.nn.Module):
    r'''Transformer block using longitude-only rotary attention.'''

    def __init__(
            self,
            n_features: int,
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            longitude_max_wavenumber: int = 16,
    ) -> None:
        super().__init__()
        self.gate_layer = torch.nn.Linear(
            n_embedding,
            n_features * 2,
            bias=True,
        )
        self.attn_norm = MixedPrecisionRMSNorm(n_features)
        self.attn = SelfAttentionLayer(
            n_features=n_features,
            n_heads=n_heads,
            token_grid_shape=token_grid_shape,
            longitude_max_wavenumber=longitude_max_wavenumber,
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
        r'''Apply gated attention and feed-forward residual branches.'''
        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        gate_attn, gate_ffn = gate_tensor.chunk(2, dim=-1)
        attn_input = self.attn_norm(in_tensor) * gate_attn
        out_tensor = (
            in_tensor
            + self.gamma_attn * self.attn(attn_input)
        )
        ffn_input = self.ffn_norm(out_tensor) * gate_ffn
        return out_tensor + self.gamma_ffn * self.ffn(ffn_input)


class Transformer(torch.nn.Module):
    r'''Vision transformer with learned latitude and zonal RoPE.'''

    def __init__(
            self,
            n_input: int = 3,
            n_output: int = 3,
            n_features: int = 512,
            n_blocks: int = 4,
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            longitude_max_wavenumber: int = 16,
            latitude_embedding_std: float = 0.02,
            wave_length: float = 0.1,
            use_time: bool = True,
    ) -> None:
        super().__init__()
        self.n_embedding = int(n_embedding)
        self.token_grid_shape = _validate_token_grid_shape(
            token_grid_shape
        )
        self.tokenizer = Tokenizer(
            n_channels=n_input,
            n_features=n_features,
        )
        self.latitude_embedding = LearnedLatitudeEmbedding(
            n_features=n_features,
            token_grid_shape=self.token_grid_shape,
            init_std=latitude_embedding_std,
        )
        self.blocks = torch.nn.ModuleList([
            TransformerBlock(
                n_features=n_features,
                n_heads=n_heads,
                n_embedding=n_embedding,
                mult=mult,
                token_grid_shape=self.token_grid_shape,
                longitude_max_wavenumber=longitude_max_wavenumber,
            )
            for _ in range(n_blocks)
        ])
        self.head = Head(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
        )
        if use_time:
            self.embedding = RandomFourierEmbedding(
                n_embedding,
                n_features,
                wave_length,
            )
        else:
            self.embedding = None

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r'''Encode a field and return a full-resolution prediction.'''
        if self.embedding is not None and pseudo_time is not None:
            embedding = self.embedding(pseudo_time)
        else:
            embedding = torch.zeros(
                in_tensor.shape[0],
                self.n_embedding,
                device=in_tensor.device,
                dtype=in_tensor.dtype,
            )
        out_tensor = self.latitude_embedding(self.tokenizer(in_tensor))
        for block in self.blocks:
            out_tensor = block(out_tensor, embedding)
        return self.head(out_tensor, embedding)


def get_net(
        n_input: int = 7,
        n_output: int = 7,
        n_blocks: int = 8,
        n_features: int = 512,
        n_heads: int = 8,
        mult: int = 2,
        token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
        longitude_max_wavenumber: int = 16,
        latitude_embedding_std: float = 0.02,
        use_time: bool = False,
        n_embedding: int = 256,
        wave_length: float = 0.1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
) -> Transformer:
    r'''Construct the longitude-RoPE latitude-embedding transformer.'''
    transformer = Transformer(
        n_input=n_input,
        n_output=n_output,
        n_blocks=n_blocks,
        n_features=n_features,
        n_heads=n_heads,
        mult=mult,
        token_grid_shape=token_grid_shape,
        longitude_max_wavenumber=longitude_max_wavenumber,
        latitude_embedding_std=latitude_embedding_std,
        use_time=use_time,
        n_embedding=n_embedding,
        wave_length=wave_length,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
