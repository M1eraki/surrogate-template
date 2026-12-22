"""Single-resolution Swin with spherical RoPE and a PixelShuffle output."""

from typing import Optional, Sequence

import torch

from .swin_2d_layers import SwinBlock2D
from .token_coords import build_token_mesh_features
from .transformer import RandomFourierEmbedding, Tokenizer
from .transformer_conv_pixelshuffle import ConvPixelShuffleHead
from .transformer_swin_unet import PATCH_SIZE, _apply_blocks


class TransformerSwin(torch.nn.Module):
    """Alternate regular and shifted windows on the same patch grid."""

    def __init__(
            self,
            n_input: int,
            n_output: int,
            lat_deg: Sequence[float],
            lon_deg: Sequence[float],
            n_features: int = 512,
            n_heads: int = 8,
            depth: int = 16,
            window_size: Sequence[int] = (12, 12),
            shift_size: Sequence[int] = (6, 6),
            mult: int = 2,
            rope_max_l: int = 26,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int = 256,
            use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grid_shape = (len(lon_deg), len(lat_deg))
        if any(size % PATCH_SIZE for size in self.grid_shape):
            raise ValueError("Both cropped grid dimensions must be even")
        if depth < 1:
            raise ValueError("depth must be positive")
        self.token_shape = tuple(size // PATCH_SIZE for size in self.grid_shape)
        self.n_input = n_input
        self.n_output = n_output
        self.n_features = n_features
        self.n_embedding = n_embedding
        self.use_checkpoint = use_checkpoint
        self.embedding = (
            RandomFourierEmbedding(n_embedding, n_features, wave_length)
            if use_time else None
        )
        self.tokenizer = Tokenizer(n_channels=n_input, n_features=n_features)
        mesh = build_token_mesh_features(
            lat_deg, lon_deg, n_pool=1, max_l=rope_max_l,
        )
        self.blocks = torch.nn.ModuleList([
            SwinBlock2D(
                n_features=n_features,
                n_heads=n_heads,
                n_embedding=n_embedding,
                grid_shape=self.token_shape,
                window_size=window_size,
                shift_size=shift_size if i % 2 else (0, 0),
                mesh_features=mesh,
                mult=mult,
                rope_alpha=rope_alpha,
            )
            for i in range(depth)
        ])
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
            up_factor=PATCH_SIZE,
            token_grid_shape=self.token_shape,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        expected = (self.n_input, *self.grid_shape)
        if in_tensor.ndim != 4 or in_tensor.shape[1:] != expected:
            raise ValueError(
                f"Expected cropped input (B, C, lon, lat) with trailing shape {expected}, got {tuple(in_tensor.shape)}"
            )
        if self.embedding is not None and pseudo_time is not None:
            conditioning = self.embedding(pseudo_time)
        else:
            conditioning = in_tensor.new_zeros(in_tensor.shape[0], self.n_embedding)
        tokens = _apply_blocks(
            self.blocks, self.tokenizer(in_tensor), conditioning,
            self.training and self.use_checkpoint,
        )
        return self.head(tokens, conditioning)
