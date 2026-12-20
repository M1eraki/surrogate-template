# -*- coding: utf-8 -*-
r'''Tests for MyModel/networks/transformer_swin_unet.py.

Uses a 16 lon x 8 lat grid (8 x 4 Swin tokens, 4 x 2 bottleneck
tokens) to check shapes, stage layout, the time embedding switch,
activation checkpointing and input validation.
'''

# System modules
from typing import Any

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.networks.transformer_swin_unet import TransformerSwinUNet


_N_CHANNELS = 3
_LAT = np.linspace(-90.0, 90.0, 9)[1:]
_LON = np.arange(16) * 22.5


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_net(
        **overrides: Any,
) -> TransformerSwinUNet:
    r'''Build a small Swin U-Net with a fixed seed.'''
    torch.manual_seed(19921225)
    kwargs = {
        "n_input": _N_CHANNELS,
        "n_output": _N_CHANNELS,
        "lat_deg": _LAT,
        "lon_deg": _LON,
        "hires_features": 16,
        "n_heads": 2,
        "encoder_depth": 2,
        "bottleneck_depth": 1,
        "decoder_depth": 2,
        "window_size": (4, 2),
        "shift_size": (2, 1),
        "mult": 1,
        "hires_rope_max_l": 2,
        "lowres_rope_max_l": 1,
        "n_embedding": 8,
        "head_hidden_channels": 8,
    }
    kwargs.update(overrides)
    return TransformerSwinUNet(**kwargs)


def _make_input(
        batch_size: int = 2,
) -> torch.Tensor:
    r'''Return a deterministic network input.'''
    generator = torch.Generator().manual_seed(19921225)
    return torch.randn(
        batch_size, _N_CHANNELS, 16, 8, generator=generator,
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTransformerSwinUNetFunctional:
    r'''End-to-end tests for the Swin U-Net.'''

    def test_skip_reaches_decoder_without_projection(self) -> None:
        net = _build_net(
            bottleneck_depth=None, stage2_depth=1, stage3_depth=1,
            share_stage_gates=True, use_skip_fusion=False,
            use_checkpoint=True,
        )
        branches = []
        net.encoder_blocks[-1].register_forward_hook(
            lambda _, args, out: branches.append(out),
        )
        net.upsample.register_forward_hook(
            lambda _, args, out: branches.append(out),
        )
        decoder_inputs = []
        net.decoder_blocks[0].register_forward_pre_hook(
            lambda _, args: decoder_inputs.append(args[0]),
        )
        out = net(_make_input())
        skip, upsampled = branches
        torch.testing.assert_close(
            decoder_inputs[0], torch.cat((upsampled, skip), dim=-1),
        )
        decoder_inputs[0].retain_grad()
        out.square().mean().backward()
        for grad in decoder_inputs[0].grad.chunk(2, dim=-1):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0

    def test_legacy_config_keeps_skip_projection(self) -> None:
        net = _build_net()
        assert net.state_dict()["skip_fusion.weight"].shape == (16, 32)
        assert net.decoder_blocks[0].attn.n_features == 16
        assert net.head.n_features == 16

    @pytest.mark.parametrize("use_time", [False, True])
    def test_stage_gate_matches_tied_block_projections(
            self, use_time: bool,
    ) -> None:
        r'''Shared gate gradients equal the sum of individual gradients.'''
        settings = dict(
            bottleneck_depth=None, stage2_depth=2, stage3_depth=3,
            use_time=use_time,
        )
        net = _build_net(
            **settings, share_stage_gates=True, use_checkpoint=True,
        )
        reference = _build_net(**settings, share_stage_gates=False)
        calls = []
        with torch.no_grad():
            for stage in (net.stage2, net.stage3):
                stage.gate_layer.register_forward_hook(
                    lambda module, *_: calls.append(module),
                )
                for block in stage.blocks:
                    block.gamma_attn.fill_(0.5)
                    block.gamma_ffn.fill_(0.5)
        # Copy each shared gate into every local gate of its stage.
        weights = net.state_dict()
        for name in ("stage2", "stage3"):
            stage = getattr(net, name)
            for key in ("weight", "bias"):
                shared = weights.pop(f"{name}.gate_layer.{key}")
                for idx in range(len(stage.blocks)):
                    weights[f"{name}.blocks.{idx}.gate_layer.{key}"] = shared
        reference.load_state_dict(weights, strict=True)
        inputs = _make_input()
        time = torch.rand(2, 1)
        out = net(inputs, time)
        expected = reference(inputs, time)
        torch.testing.assert_close(out, expected)
        out.square().sum().backward()
        expected.square().sum().backward()
        assert calls == [net.stage2.gate_layer, net.stage3.gate_layer]
        for name in ("stage2", "stage3"):
            gate = getattr(net, name).gate_layer
            blocks = getattr(reference, name).blocks
            assert gate.bias.grad.abs().sum() > 0
            for key in ("weight", "bias"):
                summed = sum(getattr(b.gate_layer, key).grad for b in blocks)
                torch.testing.assert_close(getattr(gate, key).grad, summed)

    def test_forward_keeps_grid_shape(self) -> None:
        r'''The output has the input grid and n_output channels.'''
        net = _build_net(n_output=5)

        out = net(_make_input())

        assert out.shape == (2, 5, 16, 8)

    def test_backward_reaches_every_trainable_parameter(self) -> None:
        r'''Every trainable parameter receives a gradient tensor.'''
        net = _build_net(use_time=True)

        net(_make_input(), pseudo_time=torch.rand(2, 1)).sum().backward()

        missing = [
            name for name, param in net.named_parameters()
            if param.requires_grad and param.grad is None
        ]
        assert missing == []

    def test_checkpointing_matches_plain_forward(self) -> None:
        r'''Activation checkpointing leaves outputs and grads equal.'''
        net = _build_net()
        for block in net.encoder_blocks:
            with torch.no_grad():
                block.gamma_attn.fill_(1.0)
        net.train()
        inputs = _make_input()

        plain = net(inputs)
        plain.sum().backward()
        plain_grad = net.tokenizer.in_layer.weight.grad.clone()
        net.zero_grad()
        net.use_checkpoint = True
        recomputed = net(inputs)
        recomputed.sum().backward()

        torch.testing.assert_close(recomputed, plain)
        torch.testing.assert_close(
            net.tokenizer.in_layer.weight.grad, plain_grad,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTransformerSwinUNetUnittest:
    r'''Isolated unit tests for the Swin U-Net layout.'''

    def test_token_shapes_follow_grid(self) -> None:
        r'''Patch and bottleneck token grids halve the grid twice.'''
        net = _build_net()

        assert net.grid_shape == (16, 8)
        assert net.token_shape == (8, 4)
        assert net.low_token_shape == (4, 2)

    def test_swin_stages_alternate_shifts(self) -> None:
        r'''Even Swin blocks are unshifted, odd blocks shifted.'''
        net = _build_net()

        shifts = [
            block.attn.shift_size
            for block in [*net.encoder_blocks, *net.decoder_blocks]
        ]

        assert shifts == [(0, 0), (2, 1), (0, 0), (2, 1)]

    def test_rope_meshes_match_token_grids(self) -> None:
        r'''RoPE features have one row per token of each stage.'''
        net = _build_net()

        hires = net.encoder_blocks[0].attn.rope_layer.mesh_features
        lowres = net.bottleneck_blocks[0].attn.rope_layer.mesh_features

        assert hires.shape == (32, 9)
        assert lowres.shape == (8, 4)

    def test_widths_double_in_bottleneck(self) -> None:
        r'''The bottleneck runs at twice the high-res width.'''
        net = _build_net()

        assert net.lowres_features == 32
        assert net.bottleneck_blocks[0].attn.n_features == 32

    def test_use_time_false_ignores_pseudo_time(self) -> None:
        r'''Without use_time the output does not depend on time.'''
        net = _build_net(use_time=False)
        inputs = _make_input()

        out_none = net(inputs)
        out_time = net(inputs, pseudo_time=torch.full((2, 1), 0.7))

        assert net.embedding is None
        torch.testing.assert_close(out_time, out_none)

    def test_use_time_true_conditions_on_pseudo_time(self) -> None:
        r'''With use_time the output changes with pseudo_time.'''
        net = _build_net(use_time=True)
        inputs = _make_input()

        out_early = net(inputs, pseudo_time=torch.full((2, 1), 0.1))
        out_late = net(inputs, pseudo_time=torch.full((2, 1), 0.9))

        assert net.embedding is not None
        assert (out_early - out_late).abs().max() > 1e-6

    def test_use_time_true_without_time_uses_zero_embedding(
            self,
    ) -> None:
        r'''Missing pseudo_time falls back to a zero embedding.'''
        net = _build_net(use_time=True)
        inputs = _make_input()

        embedding = net._embedding(inputs, None)

        torch.testing.assert_close(embedding, torch.zeros(2, 8))
        assert net(inputs).shape == (2, _N_CHANNELS, 16, 8)

    def test_embedding_matches_existing_fourier_width(self) -> None:
        r'''Fourier features use the bottleneck width, as before.'''
        net = _build_net(use_time=True)

        assert net.embedding.fourier_weights.shape == (1, 16)
        assert not net.embedding.fourier_weights.requires_grad


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTransformerSwinUNetErrors:
    r'''Error condition tests for the Swin U-Net.'''

    @pytest.mark.parametrize("kwargs", [
        {"share_stage_gates": True},
        {"stage2_depth": 6, "bottleneck_depth": None},
        {"stage2_depth": 6, "stage3_depth": 6, "bottleneck_depth": 12},
        {"stage2_depth": 6, "stage3_depth": -1, "bottleneck_depth": None},
    ])
    def test_invalid_stage_settings(self, kwargs: dict) -> None:
        with pytest.raises(ValueError, match="depth"):
            _build_net(**kwargs)

    def test_init_rejects_grid_not_divisible_by_four(self) -> None:
        r'''The grid must be a multiple of 4 in both directions.'''
        with pytest.raises(ValueError, match="multiple of 4"):
            _build_net(lat_deg=np.linspace(-87.0, 90.0, 6))

    def test_init_rejects_too_small_grid(self) -> None:
        r'''A grid smaller than 4 rows is rejected.'''
        with pytest.raises(ValueError, match="lon_deg"):
            _build_net(lon_deg=np.arange(0))

    def test_init_rejects_negative_depth(self) -> None:
        r'''Stage depths must not be negative.'''
        with pytest.raises(ValueError, match="depths"):
            _build_net(encoder_depth=-1)

    def test_forward_rejects_uncropped_grid(self) -> None:
        r'''An input that still has the pole row is rejected.'''
        net = _build_net()

        with pytest.raises(ValueError, match="pole row"):
            net(torch.randn(1, _N_CHANNELS, 16, 9))

    def test_forward_rejects_wrong_rank(self) -> None:
        r'''A 3D input is rejected.'''
        net = _build_net()

        with pytest.raises(ValueError, match="Expected input"):
            net(torch.randn(_N_CHANNELS, 16, 8))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTransformerSwinUNetEdgeCases:
    r'''Boundary condition tests for the Swin U-Net.'''

    def test_zero_depth_stages_still_run(self) -> None:
        r'''Empty stages leave only tokenizer, sampling and head.'''
        net = _build_net(
            encoder_depth=0, bottleneck_depth=0, decoder_depth=0,
        )

        out = net(_make_input(batch_size=1))

        assert out.shape == (1, _N_CHANNELS, 16, 8)

    def test_checkpointing_skipped_in_eval_mode(self) -> None:
        r'''use_checkpoint has no effect outside training.'''
        net = _build_net(use_checkpoint=True)
        net.eval()
        inputs = _make_input(batch_size=1)

        with torch.no_grad():
            out = net(inputs)

        assert out.shape == (1, _N_CHANNELS, 16, 8)
