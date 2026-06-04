import torch


def _small_unet_kwargs():
    return dict(
        n_input=4,
        n_output=4,
        level_variable_indices=(),
        surface_variable_indices=(0, 1, 2, 3),
        level_count=0,
        stage_depths=(1, 1, 1, 1),
        n_features=32,
        n_heads=4,
        mult=1,
        rope_max_l=3,
        rope_alpha=0.025,
        use_time=True,
        n_embedding=16,
        wave_length=0.1,
        head_hidden_channels=16,
    )


def test_same_arch_unet_transformer_preserves_shape_and_stage_rope_sizes():
    from MyModel.networks.same_arch_transformer_unet import (
        SameArchTransformerUNet,
    )

    model = SameArchTransformerUNet(
        **_small_unet_kwargs(),
    )
    in_tensor = torch.randn(2, 4, 64, 32)
    pseudo_time = torch.rand(2, 1)

    out_tensor = model(in_tensor, pseudo_time=pseudo_time)

    assert out_tensor.shape == (2, 4, 64, 32)
    assert (
        model.model.stage1_blocks[0]
        .attn.rope_layer.mesh_features.shape[0]
        == 32 * 16
    )
    assert (
        model.model.stage2_blocks[0]
        .attn.rope_layer.mesh_features.shape[0]
        == 16 * 8
    )
    assert (
        model.model.stage3_blocks[0]
        .attn.rope_layer.mesh_features.shape[0]
        == 16 * 8
    )
    assert (
        model.model.stage4_blocks[0]
        .attn.rope_layer.mesh_features.shape[0]
        == 32 * 16
    )


def test_same_arch_unet_decoder_upsampling_switch_defaults_to_pixelshuffle():
    from MyModel.networks.same_arch_transformer_unet import (
        SameArchTransformerUNet,
    )
    from MyModel.networks.transformer_conv_pixelshuffle import (
        ConvPixelShuffleHead,
    )
    from MyModel.networks.transformer_unet import ConvBilinearHead

    default_model = SameArchTransformerUNet(**_small_unet_kwargs())
    bilinear_model = SameArchTransformerUNet(
        **_small_unet_kwargs(),
        decoder_upsampling="bilinear",
    )

    assert isinstance(default_model.model.head, ConvPixelShuffleHead)
    assert default_model.model.decoder_upsampling == "pixelshuffle"
    assert isinstance(bilinear_model.model.head, ConvBilinearHead)
    assert bilinear_model.model.decoder_upsampling == "bilinear"
