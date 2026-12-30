"""One CNN encoder/decoder scale around a deep spherical Swin stage."""

from typing import Optional, Sequence

import torch
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from .cnn_swin_unet_layers import (
    CNNSwinBlock, LongitudeUpsample, ResidualConv, cnn_token_coords,
)
from .geoarches_spherical_rope import get_spherical_features_from_coords
from .geoarches_det_network import _load_constant_masks
from .transformer import RandomFourierEmbedding
from .transformer_conv_pixelshuffle_lon_circular import LongitudeCircularConv2d


class TransformerCNNSwinUNet(nn.Module):
    """Use one resolution for all attention and skip the entire Swin stage."""

    def __init__(
        self,
        n_input: int,
        n_output: int,
        lat_deg: Sequence[float],
        lon_deg: Sequence[float],
        embed_dim: int = 768,
        cnn_depth: int = 4,
        depth: int = 48,
        n_heads: int = 8,
        window_size: Sequence[int] = (6, 6),
        shift_size: Sequence[int] = (3, 3),
        mlp_ratio: int = 4,
        long_residual_interval: int = 12,
        long_residual_scale: float = 1.0,
        dropout: float = 0.0,
        rope_max_l: int = 13,
        rope_alpha: float = 0.025,
        use_time: bool = False,
        n_embedding: int = 256,
        wave_length: float = 0.1,
        use_checkpoint: bool = True,
        use_constant_masks: bool = False,
        constant_masks_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        if depth <= 0 or depth % 2:
            raise ValueError("depth must be positive and even for paired Swin blocks")
        if long_residual_interval < 2 or long_residual_interval % 2:
            raise ValueError("long_residual_interval must count complete Swin pairs")
        if n_heads <= 0 or embed_dim <= 0 or embed_dim % (2 * n_heads):
            raise ValueError("embed_dim must give an even head dimension for spherical RoPE")
        if min(cnn_depth, mlp_ratio) < 1 or rope_max_l < 0:
            raise ValueError("cnn_depth and mlp_ratio must be positive and rope_max_l nonnegative")
        if use_time and (n_embedding <= 0 or wave_length <= 0):
            raise ValueError("Time embedding requires positive n_embedding and wave_length")

        self.n_input = n_input
        self.n_output = n_output
        self.grid_shape = (len(lon_deg), len(lat_deg))
        coords = cnn_token_coords(lat_deg, lon_deg)
        self.token_shape = tuple(coords.shape[:2])
        mesh = get_spherical_features_from_coords(coords.flatten(0, 1), max_l=rope_max_l)
        self.long_residual_interval = long_residual_interval
        self.long_residual_scale = long_residual_scale
        self.use_checkpoint = use_checkpoint
        self.n_embedding = n_embedding
        self.embedding = (
            RandomFourierEmbedding(n_embedding, embed_dim, wave_length) if use_time else None
        )

        # Keep n_input, n_output and the training targets purely dynamic.
        # The prepared file is already unrolled and south-pole cropped.
        masks = None
        if use_constant_masks:
            if not constant_masks_path:
                raise ValueError("use_constant_masks requires constant_masks_path")
            fields = _load_constant_masks(constant_masks_path).detach()
            expected = (3, 1, *self.grid_shape)
            if fields.shape != expected or not torch.isfinite(fields).all():
                raise ValueError(
                    f"Expected finite constant masks of shape {expected} in "
                    f"(field, 1, lon, lat) order, got {tuple(fields.shape)} "
                    f"from {constant_masks_path}"
                )
            masks = fields[:, 0].unsqueeze(0)
        self.register_buffer("constant_masks", masks)
        patch_channels = n_input + (3 if use_constant_masks else 0)
        self.patch = nn.Conv2d(patch_channels, embed_dim, kernel_size=2, stride=2)
        self.patch_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.downsample = LongitudeCircularConv2d(embed_dim, embed_dim, 3, stride=2)
        self.encoder = nn.Sequential(*(
            ResidualConv(embed_dim, embed_dim, dropout) for _ in range(cnn_depth)
        ))
        self.blocks = nn.ModuleList(
            CNNSwinBlock(
                dim=embed_dim, mlp_ratio=mlp_ratio, dropout=dropout,
                time_dim=n_embedding if use_time else None,
                n_heads=n_heads, grid_shape=self.token_shape, window_size=window_size,
                shift_size=shift_size if i % 2 else (0, 0),
                mesh_features=mesh, rope_alpha=rope_alpha,
            )
            for i in range(depth)
        )
        self.decoder = nn.Sequential(*(
            ResidualConv(embed_dim * (2 if i == 0 else 1), embed_dim, dropout)
            for i in range(cnn_depth)
        ))
        self.upsample = LongitudeUpsample(embed_dim)
        self.head_gate = nn.Linear(n_embedding, embed_dim) if use_time else None
        self.head = nn.Linear(embed_dim, 4 * n_output)

    def _stage(self, tokens: torch.Tensor, embedding: Optional[torch.Tensor]) -> torch.Tensor:
        retained = tokens
        recompute = self.use_checkpoint and self.training and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks, start=1):
            if recompute:
                tokens = checkpoint(block, tokens, embedding, use_reentrant=False)
            else:
                tokens = block(tokens, embedding)
            if i % self.long_residual_interval == 0:
                tokens = tokens + self.long_residual_scale * retained
                retained = tokens
        return tokens

    def forward(
        self, in_tensor: torch.Tensor, pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if in_tensor.ndim != 4 or in_tensor.shape[1:] != (self.n_input, *self.grid_shape):
            raise ValueError(
                f"Expected cropped (B, {self.n_input}, {self.grid_shape[0]}, "
                f"{self.grid_shape[1]}), got {tuple(in_tensor.shape)}"
            )
        embedding = None
        if self.embedding is not None:
            if pseudo_time is None:
                embedding = in_tensor.new_zeros(in_tensor.shape[0], self.n_embedding)
            elif pseudo_time.shape != (in_tensor.shape[0], 1):
                raise ValueError("pseudo_time must have shape (B, 1)")
            else:
                embedding = self.embedding(pseudo_time)

        if self.constant_masks is not None:
            static = self.constant_masks.to(in_tensor).expand(in_tensor.shape[0], -1, -1, -1)
            in_tensor = torch.cat((in_tensor, static), dim=1)
        x = self.patch_norm(self.patch(in_tensor).movedim(1, -1))
        skip = self.encoder(self.downsample(x.movedim(-1, 1)))
        tokens = self._stage(rearrange(skip, "b c x y -> b (x y) c"), embedding)
        x = rearrange(tokens, "b (x y) c -> b c x y", x=self.token_shape[0])
        x = self.decoder(torch.cat((x, skip), dim=1))
        x = self.upsample(x).movedim(1, -1)
        if self.head_gate is not None:
            x = x * self.head_gate(embedding)[:, None, None, :]
        return rearrange(
            self.head(x), "b x y (p q c) -> b c (x p) (y q)", p=2, q=2,
        )
