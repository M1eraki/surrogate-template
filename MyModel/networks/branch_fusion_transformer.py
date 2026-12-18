#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Branch-fusion transformer wrappers compatible with the same-arch training APIs.'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import torch
import torch.nn as nn

# Internal modules
from .geoarches_spherical_rope import (
    build_stage1_mesh_from_zarr,
    build_stage_mesh_features,
)
from .transformer import (
    RandomFourierEmbedding,
    Tokenizer,
    get_spherical_features,
)
from .transformer_conv_pixelshuffle import ConvPixelShuffleHead
from .transformer_unet import StageTransformerBlock


main_logger = logging.getLogger(__name__)


__all__ = [
    "BranchFusionDetTransformer",
    "BranchFusionFlowTransformer",
    "BranchFusionTransformer",
]


def _normalize_indices(
        indices: Sequence[int],
) -> tuple[int, ...]:
    return tuple(int(idx) for idx in indices)


def _expected_channels(
        level_variable_indices: Sequence[int],
        surface_variable_indices: Sequence[int],
        level_count: int,
) -> int:
    return (
        len(tuple(level_variable_indices)) * int(level_count)
        + len(tuple(surface_variable_indices))
    )


def _split_flat_channels(
        flat_tensor: torch.Tensor,
        level_variable_indices: Sequence[int],
        surface_variable_indices: Sequence[int],
        level_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if flat_tensor.ndim != 4:
        raise ValueError(
            "Expected flat channels with shape "
            f"(B, C, X, Y), got {tuple(flat_tensor.shape)}."
        )

    level_variable_indices = tuple(level_variable_indices)
    surface_variable_indices = tuple(surface_variable_indices)
    level_count = int(level_count)
    n_level_vars = len(level_variable_indices)
    n_surface_vars = len(surface_variable_indices)
    expected_channels = (
        n_level_vars * level_count + n_surface_vars
    )
    if flat_tensor.size(1) != expected_channels:
        raise ValueError(
            f"Flat tensor has {flat_tensor.size(1)} channels, "
            f"expected {expected_channels}."
        )

    offset = n_level_vars * level_count
    level_tensor = flat_tensor[:, :offset, ...].reshape(
        flat_tensor.size(0),
        n_level_vars,
        level_count,
        *flat_tensor.shape[-2:],
    )
    surface_tensor = flat_tensor[:, offset:, ...]
    return level_tensor, surface_tensor


def _merge_level_surface(
        level_tensor: torch.Tensor,
        surface_tensor: torch.Tensor,
) -> torch.Tensor:
    if level_tensor.ndim != 5:
        raise ValueError(
            "Expected level tensor with shape "
            f"(B, V, L, X, Y), got {tuple(level_tensor.shape)}."
        )
    if surface_tensor.ndim != 4:
        raise ValueError(
            "Expected surface tensor with shape "
            f"(B, V, X, Y), got {tuple(surface_tensor.shape)}."
        )
    batch_size = int(level_tensor.size(0))
    flattened_level = level_tensor.reshape(
        batch_size,
        -1,
        *level_tensor.shape[-2:],
    )
    return torch.cat((flattened_level, surface_tensor), dim=1)


class BranchTransformerEncoder(nn.Module):
    r'''Tokenizer plus transformer stack for one branch.'''

    def __init__(
            self,
            n_input: int,
            n_features: int,
            n_blocks: int,
            n_heads: int,
            n_embedding: int,
            mult: int,
            rope_alpha: float,
            mesh_features: torch.Tensor,
    ) -> None:
        super().__init__()
        self.tokenizer = Tokenizer(
            n_channels=n_input,
            n_features=n_features,
        )
        self.blocks = nn.ModuleList([
            StageTransformerBlock(
                n_features=n_features,
                n_heads=n_heads,
                n_embedding=n_embedding,
                mesh_features=mesh_features,
                mult=mult,
                rope_alpha=rope_alpha,
            )
            for _ in range(int(n_blocks))
        ])

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        out_tensor = self.tokenizer(in_tensor)
        for block in self.blocks:
            out_tensor = block(out_tensor, embedding)
        return out_tensor


class FusionTransformer(nn.Module):
    r'''Shared transformer stack that mixes all branch tokens.'''

    def __init__(
            self,
            n_features: int,
            n_blocks: int,
            n_heads: int,
            n_embedding: int,
            mult: int,
            rope_alpha: float,
            mesh_features: torch.Tensor,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            StageTransformerBlock(
                n_features=n_features,
                n_heads=n_heads,
                n_embedding=n_embedding,
                mesh_features=mesh_features,
                mult=mult,
                rope_alpha=rope_alpha,
            )
            for _ in range(int(n_blocks))
        ])

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        out_tensor = in_tensor
        for block in self.blocks:
            out_tensor = block(out_tensor, embedding)
        return out_tensor


class BranchFusionTransformer(nn.Module):
    r'''Core branch-fusion model with configurable branch input/output widths.'''

    def __init__(
            self,
            n_level_variables: int,
            level_input_channels: int,
            level_output_channels: int,
            surface_input_channels: int,
            surface_output_channels: int,
            branch_features: int = 192,
            branch_blocks: int = 16,
            fusion_blocks: int = 16,
            branch_heads: int = 8,
            fusion_heads: int = 8,
            fusion_hidden_features: int | None = None,
            n_embedding: int = 256,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            wave_length: float = 0.1,
            head_hidden_channels: int | None = None,
            use_branch_skip: bool = False,
            coord_source_path: str | None = None,
            coord_variable: str = "truth",
            latitude_name: str = "latitude",
            longitude_name: str = "longitude",
            raw_spatial_size: Sequence[int] = (32, 64),
            spatial_order: str = "lon_lat",
    ) -> None:
        super().__init__()
        self.n_level_variables = int(n_level_variables)
        self.level_input_channels = int(level_input_channels)
        self.level_output_channels = int(level_output_channels)
        self.surface_input_channels = int(surface_input_channels)
        self.surface_output_channels = int(surface_output_channels)
        self.branch_features = int(branch_features)
        self.fusion_input_features = (
            (1 + self.n_level_variables) * self.branch_features
        )
        self.fusion_features = (
            self.fusion_input_features
            if fusion_hidden_features is None
            else int(fusion_hidden_features)
        )
        if self.fusion_features <= 0:
            raise ValueError(
                "fusion_hidden_features must be positive, got "
                f"{self.fusion_features}."
            )
        if self.fusion_features % int(fusion_heads) != 0:
            raise ValueError(
                "fusion_hidden_features must be divisible by "
                f"fusion_heads ({fusion_heads}), got "
                f"{self.fusion_features}."
            )
        self.n_embedding = int(n_embedding)
        self.use_time = bool(use_time)
        self.use_branch_skip = bool(use_branch_skip)

        if coord_source_path is not None:
            grid_spec = build_stage1_mesh_from_zarr(
                coord_source_path=coord_source_path,
                data_variable=coord_variable,
                max_l=int(rope_max_l),
                latitude_name=latitude_name,
                longitude_name=longitude_name,
            )
            mesh_features = grid_spec.mesh_features
            self.raw_spatial_shape = grid_spec.raw_spatial_shape
            self.token_spatial_shape = grid_spec.token_spatial_shape
            self.spatial_order = grid_spec.spatial_order
        else:
            raw_lat, raw_lon = tuple(
                int(v) for v in raw_spatial_size
            )
            if (
                    (raw_lat, raw_lon) == (32, 64)
                    and spatial_order == "lon_lat"
            ):
                mesh_features = get_spherical_features(
                    max_l=int(rope_max_l)
                )
            else:
                stage1_mesh, _ = build_stage_mesh_features(
                    raw_spatial_size=(raw_lat, raw_lon),
                    max_l=int(rope_max_l),
                    spatial_order=spatial_order,
                )
                mesh_features = stage1_mesh
            if spatial_order == "lon_lat":
                self.raw_spatial_shape = (raw_lon, raw_lat)
            elif spatial_order == "lat_lon":
                self.raw_spatial_shape = (raw_lat, raw_lon)
            else:
                raise ValueError(
                    f"Unsupported spatial_order={spatial_order!r}."
                )
            self.token_spatial_shape = tuple(
                size // 2 for size in self.raw_spatial_shape
            )
            self.spatial_order = spatial_order
        self.token_count = int(mesh_features.shape[0])

        self.surface_encoder = BranchTransformerEncoder(
            n_input=self.surface_input_channels,
            n_features=self.branch_features,
            n_blocks=branch_blocks,
            n_heads=branch_heads,
            n_embedding=n_embedding,
            mult=mult,
            rope_alpha=rope_alpha,
            mesh_features=mesh_features,
        )
        self.level_encoders = nn.ModuleList([
            BranchTransformerEncoder(
                n_input=self.level_input_channels,
                n_features=self.branch_features,
                n_blocks=branch_blocks,
                n_heads=branch_heads,
                n_embedding=n_embedding,
                mult=mult,
                rope_alpha=rope_alpha,
                mesh_features=mesh_features,
            )
            for _ in range(self.n_level_variables)
        ])
        if self.fusion_features == self.fusion_input_features:
            self.proj = nn.Identity()
            self.deproj = nn.Identity()
        else:
            self.proj = nn.Linear(
                self.fusion_input_features,
                self.fusion_features,
            )
            self.deproj = nn.Linear(
                self.fusion_features,
                self.fusion_input_features,
            )
        self.fusion_transformer = FusionTransformer(
            n_features=self.fusion_features,
            n_blocks=fusion_blocks,
            n_heads=fusion_heads,
            n_embedding=n_embedding,
            mult=mult,
            rope_alpha=rope_alpha,
            mesh_features=mesh_features,
        )
        self.surface_head = ConvPixelShuffleHead(
            n_features=self.branch_features,
            n_output=self.surface_output_channels,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
            token_grid_shape=self.token_spatial_shape,
        )
        self.level_heads = nn.ModuleList([
            ConvPixelShuffleHead(
                n_features=self.branch_features,
                n_output=self.level_output_channels,
                n_embedding=n_embedding,
                hidden_channels=head_hidden_channels,
                token_grid_shape=self.token_spatial_shape,
            )
            for _ in range(self.n_level_variables)
        ])

        if self.use_time:
            self.embedding = RandomFourierEmbedding(
                n_output=n_embedding,
                n_features=n_embedding,
                wave_length=wave_length,
            )
        else:
            self.embedding = None

    def _get_embedding(
            self,
            batch_size: int,
            pseudo_time: Optional[torch.Tensor],
            *,
            device: torch.device,
            dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.embedding is not None and pseudo_time is not None:
            return self.embedding(
                pseudo_time.to(device=device, dtype=dtype)
            )
        return torch.zeros(
            batch_size,
            self.n_embedding,
            device=device,
            dtype=dtype,
        )

    def forward(
            self,
            x_lev: torch.Tensor,
            x_sfc: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_lev.ndim != 5:
            raise ValueError(
                "x_lev must be shaped (B, V, C, X, Y), got "
                f"{tuple(x_lev.shape)}."
            )
        if x_sfc.ndim != 4:
            raise ValueError(
                "x_sfc must be shaped (B, C, X, Y), got "
                f"{tuple(x_sfc.shape)}."
            )
        if x_lev.shape[1] != self.n_level_variables:
            raise ValueError(
                f"x_lev has {x_lev.shape[1]} level branches, "
                f"expected {self.n_level_variables}."
            )
        if x_lev.shape[2] != self.level_input_channels:
            raise ValueError(
                f"x_lev has {x_lev.shape[2]} channels per level "
                f"branch, expected {self.level_input_channels}."
            )
        if x_sfc.shape[1] != self.surface_input_channels:
            raise ValueError(
                f"x_sfc has {x_sfc.shape[1]} channels, "
                f"expected {self.surface_input_channels}."
            )
        if tuple(x_lev.shape[-2:]) != self.raw_spatial_shape:
            raise ValueError(
                "x_lev expected spatial shape "
                f"{self.raw_spatial_shape} ({self.spatial_order}), got "
                f"{tuple(x_lev.shape[-2:])}."
            )
        if tuple(x_sfc.shape[-2:]) != self.raw_spatial_shape:
            raise ValueError(
                "x_sfc expected spatial shape "
                f"{self.raw_spatial_shape} ({self.spatial_order}), got "
                f"{tuple(x_sfc.shape[-2:])}."
            )

        batch_size = int(x_lev.size(0))
        embedding = self._get_embedding(
            batch_size=batch_size,
            pseudo_time=pseudo_time,
            device=x_lev.device,
            dtype=x_lev.dtype,
        )
        surface_tokens = self.surface_encoder(x_sfc, embedding)
        if surface_tokens.shape[1] != self.token_count:
            raise ValueError(
                f"Surface token count mismatch: expected "
                f"{self.token_count}, got {surface_tokens.shape[1]}."
            )

        level_tokens = []
        for idx_var, encoder in enumerate(self.level_encoders):
            tokens = encoder(x_lev[:, idx_var], embedding)
            if tokens.shape[1] != self.token_count:
                raise ValueError(
                    f"Level branch {idx_var} token count mismatch: "
                    f"expected {self.token_count}, got {tokens.shape[1]}."
                )
            level_tokens.append(tokens)

        branch_tokens = torch.cat(
            [surface_tokens] + level_tokens,
            dim=-1,
        )
        fused_tokens = self.proj(branch_tokens)
        fused_tokens = self.fusion_transformer(fused_tokens, embedding)
        fused_tokens = self.deproj(fused_tokens)
        if self.use_branch_skip:
            fused_tokens = fused_tokens + branch_tokens
        fused_splits = torch.split(
            fused_tokens,
            self.branch_features,
            dim=-1,
        )
        pred_sfc = self.surface_head(fused_splits[0], embedding)
        pred_lev = torch.stack([
            head(tokens, embedding)
            for head, tokens in zip(
                self.level_heads,
                fused_splits[1:],
            )
        ], dim=1)
        return pred_lev, pred_sfc


class BranchFusionDetTransformer(nn.Module):
    r'''Branch-fusion wrapper for deterministic same-arch residual training.'''

    def __init__(
            self,
            level_variable_indices: Sequence[int] = (
                0, 1, 2, 3, 4, 5,
            ),
            surface_variable_indices: Sequence[int] = (
                6, 7, 8, 9,
            ),
            level_count: int = 13,
            branch_features: int = 192,
            branch_blocks: int = 16,
            fusion_blocks: int = 16,
            branch_heads: int = 8,
            fusion_heads: int = 8,
            fusion_hidden_features: int | None = None,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int | None = None,
            use_branch_skip: bool = False,
            coord_source_path: str | None = None,
            coord_variable: str = "truth",
            latitude_name: str = "latitude",
            longitude_name: str = "longitude",
            raw_spatial_size: Sequence[int] = (32, 64),
            spatial_order: str = "lon_lat",
    ) -> None:
        super().__init__()
        self.level_variable_indices = _normalize_indices(
            level_variable_indices
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices
        )
        self.level_count = int(level_count)
        self.condition_channels = _expected_channels(
            self.level_variable_indices,
            self.surface_variable_indices,
            self.level_count,
        )
        self.n_input = self.condition_channels
        self.n_output = self.condition_channels
        self.model = BranchFusionTransformer(
            n_level_variables=len(self.level_variable_indices),
            level_input_channels=self.level_count,
            level_output_channels=self.level_count,
            surface_input_channels=len(
                self.surface_variable_indices
            ),
            surface_output_channels=len(
                self.surface_variable_indices
            ),
            branch_features=branch_features,
            branch_blocks=branch_blocks,
            fusion_blocks=fusion_blocks,
            branch_heads=branch_heads,
            fusion_heads=fusion_heads,
            fusion_hidden_features=fusion_hidden_features,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            use_time=use_time,
            n_embedding=n_embedding,
            wave_length=wave_length,
            head_hidden_channels=head_hidden_channels,
            use_branch_skip=use_branch_skip,
            coord_source_path=coord_source_path,
            coord_variable=coord_variable,
            latitude_name=latitude_name,
            longitude_name=longitude_name,
            raw_spatial_size=raw_spatial_size,
            spatial_order=spatial_order,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_lev, x_sfc = _split_flat_channels(
            flat_tensor=in_tensor,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=self.level_count,
        )
        pred_lev, pred_sfc = self.model(
            x_lev=x_lev,
            x_sfc=x_sfc,
            pseudo_time=pseudo_time,
        )
        return _merge_level_surface(pred_lev, pred_sfc)


class BranchFusionFlowTransformer(nn.Module):
    r'''Branch-fusion wrapper for flow-matching same-arch training.'''

    def __init__(
            self,
            level_variable_indices: Sequence[int] = (
                0, 1, 2, 3, 4, 5,
            ),
            surface_variable_indices: Sequence[int] = (
                6, 7, 8, 9,
            ),
            level_count: int = 13,
            branch_features: int = 192,
            branch_blocks: int = 16,
            fusion_blocks: int = 16,
            branch_heads: int = 8,
            fusion_heads: int = 8,
            fusion_hidden_features: int | None = None,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = True,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int | None = None,
            use_branch_skip: bool = False,
            coord_source_path: str | None = None,
            coord_variable: str = "truth",
            latitude_name: str = "latitude",
            longitude_name: str = "longitude",
            raw_spatial_size: Sequence[int] = (32, 64),
            spatial_order: str = "lon_lat",
    ) -> None:
        super().__init__()
        self.level_variable_indices = _normalize_indices(
            level_variable_indices
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices
        )
        self.level_count = int(level_count)
        self.condition_channels = _expected_channels(
            self.level_variable_indices,
            self.surface_variable_indices,
            self.level_count,
        )
        self.n_input = 2 * self.condition_channels
        self.n_output = self.condition_channels
        self.model = BranchFusionTransformer(
            n_level_variables=len(self.level_variable_indices),
            level_input_channels=2 * self.level_count,
            level_output_channels=self.level_count,
            surface_input_channels=2 * len(
                self.surface_variable_indices
            ),
            surface_output_channels=len(
                self.surface_variable_indices
            ),
            branch_features=branch_features,
            branch_blocks=branch_blocks,
            fusion_blocks=fusion_blocks,
            branch_heads=branch_heads,
            fusion_heads=fusion_heads,
            fusion_hidden_features=fusion_hidden_features,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            use_time=use_time,
            n_embedding=n_embedding,
            wave_length=wave_length,
            head_hidden_channels=head_hidden_channels,
            use_branch_skip=use_branch_skip,
            coord_source_path=coord_source_path,
            coord_variable=coord_variable,
            latitude_name=latitude_name,
            longitude_name=longitude_name,
            raw_spatial_size=raw_spatial_size,
            spatial_order=spatial_order,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if in_tensor.ndim != 4:
            raise ValueError(
                "Expected flow input with shape (B, 2C, X, Y), "
                f"got {tuple(in_tensor.shape)}."
            )
        if in_tensor.size(1) != self.n_input:
            raise ValueError(
                f"Flow input has {in_tensor.size(1)} channels, "
                f"expected {self.n_input}."
            )

        intermediate_state, cond_state = torch.split(
            in_tensor,
            self.condition_channels,
            dim=1,
        )
        int_lev, int_sfc = _split_flat_channels(
            flat_tensor=intermediate_state,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=self.level_count,
        )
        cond_lev, cond_sfc = _split_flat_channels(
            flat_tensor=cond_state,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=self.level_count,
        )
        flow_lev = torch.cat((int_lev, cond_lev), dim=2)
        flow_sfc = torch.cat((int_sfc, cond_sfc), dim=1)
        pred_lev, pred_sfc = self.model(
            x_lev=flow_lev,
            x_sfc=flow_sfc,
            pseudo_time=pseudo_time,
        )
        return _merge_level_surface(pred_lev, pred_sfc)
