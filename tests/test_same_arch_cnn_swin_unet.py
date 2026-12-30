"""CNN sampling centres, longitude boundaries and the two training paths."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from MyModel.networks.cnn_swin_unet_layers import LongitudeUpsample, cnn_token_coords
from MyModel.networks.geoarches_spherical_rope import get_spherical_features_from_coords
from MyModel.networks.same_arch_cnn_swin_unet import SameArchCNNSwinUNet
from MyModel.networks.swin_2d_layers import WindowSelfAttention2D
from MyModel.networks.token_coords import default_grid_coords


CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
DET = "same_arch_cnn_swin_unet_1p5"
FLOW = "same_arch_flow_cnn_swin_unet_1p5"
SMALL = dict(embed_dim=16, n_heads=2, cnn_depth=1, depth=4, rope_max_l=2,
             raw_grid_shape=[16, 9], window_size=[2, 2], shift_size=[1, 1],
             n_embedding=8, long_residual_interval=2)


def test_sampling_centres_and_rope_mesh():
    lat, lon = default_grid_coords((240, 121))
    coords = cnn_token_coords(lat[1:], lon)
    assert coords.shape == (60, 30, 2)
    torch.testing.assert_close(torch.rad2deg(coords[:, :, 0]), (
        177.75 - 6 * torch.arange(30)
    ).expand(60, -1))
    torch.testing.assert_close(torch.rad2deg(coords[:, :, 1]), (
        0.75 + 6 * torch.arange(60)
    )[:, None].expand(-1, 30))
    net = SameArchCNNSwinUNet(embed_dim=16, n_heads=2, cnn_depth=1, depth=2)
    mesh = get_spherical_features_from_coords(coords.flatten(0, 1), max_l=13)
    for i, block in enumerate(net.model.blocks):
        assert isinstance(block.attn, WindowSelfAttention2D)
        assert block.attn.shift_size == (3 * i, 3 * i)
        torch.testing.assert_close(block.attn.rope_layer.mesh_features, mesh)
    # A patch can cross the date line in external coordinate stores.
    wrapped = cnn_token_coords([40, 35, 20, 10], [359, 1, 3, 5])[0, 0]
    torch.testing.assert_close(wrapped.cos(), torch.deg2rad(torch.tensor([52.5, 0.])).cos())


def test_cnn_shift_equivariance_at_longitude_seam():
    model = SameArchCNNSwinUNet(**SMALL).model
    x = torch.randn(1, 16, 8, 4)
    torch.testing.assert_close(model.downsample(x.roll(2, 2)), model.downsample(x).roll(1, 2))
    up = LongitudeUpsample(16)
    torch.testing.assert_close(up(x.roll(1, 2)), up(x).roll(2, 2))


def test_convolutions_wrap_longitude_only():
    model = SameArchCNNSwinUNet(**SMALL).model
    with torch.no_grad():
        for conv in (model.downsample, model.encoder[0].conv1, model.decoder[0].conv2):
            conv.weight.fill_(1)
            conv.bias.zero_()
            x = torch.zeros(1, conv.in_channels, 8, 4)
            x[0, 0, -1, 0] = 1
            assert conv(x)[0, 0, 0, 0] == 1
            x.zero_()
            x[0, 0, 0, -1] = 1
            assert conv(x)[0, 0, 0, 0] == 0
        model.upsample.up.weight.fill_(1)
        model.upsample.up.bias.zero_()
        y = model.upsample(x)
        assert y[0, 0, -1, -1] == 1
        assert y[0, 0, 0, 0] == 0


def test_long_residual_counts_blocks_and_refreshes_skip():
    model = SameArchCNNSwinUNet(**{**SMALL, "depth": 6, "long_residual_interval": 4}).model
    model.eval()
    x = torch.randn(1, 8, 16)
    y = x
    for i, block in enumerate(model.blocks, 1):
        y = block(y, None)
        if i == 4:
            y = y + x
    torch.testing.assert_close(model._stage(x, None), y)
    model.long_residual_interval = 2
    for p in model.blocks.parameters():
        p.detach().zero_()
    torch.testing.assert_close(model._stage(x, None), 8 * x)


def test_deterministic_forecast_matches_training():
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        train = compose("train", [f"experiments={DET}_train"])
        forecast = compose("forecast", [f"experiments={DET}_forecast"])
    assert train.network == forecast.network
    assert forecast.ckpt_path == f"data/models/{train.exp_name}/best.ckpt"
    assert train.network.embed_dim == 768 and train.network.depth == 48
    assert train.network.long_residual_interval == 12
    assert not train.network.use_constant_masks
    net = instantiate(train.network, **SMALL)
    assert net.model.patch.in_channels == 82
    assert "model.constant_masks" not in net.state_dict()
    restored = instantiate(forecast.network, **SMALL)
    restored.load_state_dict(net.state_dict(), strict=True)
    assert not net.use_time and net.model.embedding is None
    x = torch.randn(2, 82, 16, 8)
    with torch.no_grad():
        torch.testing.assert_close(net(x), restored(x, pseudo_time=torch.rand(2, 1)))
    with pytest.raises(ValueError, match="cropped"):
        net(torch.randn(1, 82, 16, 9))


@pytest.mark.parametrize("experiment", [DET, FLOW])
@pytest.mark.parametrize("use_masks", [False, True])
def test_training_step_with_checkpointing(tmp_path, experiment, use_masks):
    stats = tmp_path / "stats.pt"
    torch.save(dict(in_mean=torch.zeros(82), in_std=torch.ones(82),
                    res_mean=torch.zeros(82), res_std=torch.ones(82),
                    lat_weights=torch.ones(9), lat_values=torch.linspace(-90, 90, 9)), stats)
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        cfg = compose("train", [f"experiments={experiment}_train", f"data.stats_path={stats}"])
    cfg.network.update(SMALL)
    cfg.data.data_path = str(tmp_path)
    cfg.network.use_constant_masks = use_masks
    fields = torch.randn(3, 1, 16, 8)
    if use_masks:
        torch.save(fields, cfg.network.constant_masks_path)
    module = instantiate(cfg.train_module)
    net = module.network
    dynamic = 164 if experiment == FLOW else 82
    assert (net.n_input, net.n_output) == (dynamic, 82)
    assert net.model.patch.in_channels == dynamic + (3 if use_masks else 0)
    if use_masks:
        assert "model.constant_masks" in dict(net.named_buffers())
        assert not net.model.constant_masks.requires_grad
        def verify_patch_input(layer, args):
            torch.testing.assert_close(args[0][:, dynamic:], fields[:, 0].expand(2, -1, -1, -1))
        net.model.patch.register_forward_pre_hook(verify_patch_input)
    assert net.model.use_checkpoint
    opt = module.configure_optimizers()["optimizer"]
    truth = torch.randn(2, 2, 10, 13, 16, 9)
    truth[..., 0] = torch.nan
    if experiment == FLOW:
        x, target, time = module._build_training_tensors(truth)
        assert net.use_time and x.shape == (2, 164, 16, 8)
        out = net(x, pseudo_time=time)
        assert out.shape == target.shape == (2, 82, 16, 8)
        with torch.no_grad():
            assert not torch.allclose(out, net(x, pseudo_time=time + 0.1))
        loss = module._compute_flow_loss(out, target)
    else:
        loss = module.estimate_loss({module.state_key: truth})["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in net.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    if experiment == FLOW:
        assert net.model.embedding.mlp[0].weight.grad.abs().sum() > 0
    opt.step()
    if use_masks:
        torch.testing.assert_close(net.model.constant_masks[0], fields[:, 0])


def test_constant_fields_require_cropped_lon_lat_layout(tmp_path):
    path = tmp_path / "masks.pt"
    net = SameArchCNNSwinUNet(**SMALL, constant_masks_path=path)
    assert net.model.constant_masks is None
    with pytest.raises(FileNotFoundError):
        SameArchCNNSwinUNet(**SMALL, use_constant_masks=True, constant_masks_path=path)
    for fields in (torch.zeros(3, 1, 8, 16), torch.zeros(2, 1, 16, 8),
                   torch.full((3, 1, 16, 8), float("nan"))):
        torch.save(fields, path)
        with pytest.raises(ValueError, match="finite constant masks"):
            SameArchCNNSwinUNet(**SMALL, use_constant_masks=True, constant_masks_path=path)


@pytest.mark.parametrize("base,experiment", [
    ("same_arch_swin_unet_1p5", DET), ("same_arch_flow_swin_unet_1p5", FLOW),
])
def test_existing_launcher_can_select_new_network_by_override(base, experiment):
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        original = compose("train", [f"experiments={base}_train"])
        selected = compose("train", [
            f"experiments={base}_train", "network.use_checkpoint=true",
            f"network={DET}", f"exp_name={experiment}_train", "batch_size=1",
        ])
        direct = compose("train", [f"experiments={experiment}_train"])
    assert selected.network == direct.network
    assert selected.train_module == direct.train_module
    assert original.network._target_ != selected.network._target_
    assert original.exp_name != selected.exp_name


def test_sampling_geometry_matches_convolution_centres():
    # Probe the exact receptive-field centre with a linear ramp and symmetric kernels.
    model = SameArchCNNSwinUNet(**SMALL).model
    x = torch.zeros(1, 82, 16, 8)
    x[0, 0] = torch.arange(16)[:, None]
    x[0, 1] = torch.arange(8)[None, :]
    with torch.no_grad():
        for layer in (model.patch, model.downsample):
            layer.weight.zero_()
            layer.bias.zero_()
        for i in range(2):
            model.patch.weight[i, i].fill_(0.25)
            model.downsample.weight[i, i, 1, 1] = 1
        ramp = model.downsample(model.patch(x))[0]
    lat, lon = default_grid_coords((16, 9))
    colat, longitude = torch.rad2deg(cnn_token_coords(lat[1:], lon)).unbind(dim=-1)
    torch.testing.assert_close(longitude, ramp[0] * 22.5)
    torch.testing.assert_close(90 - colat, -67.5 + ramp[1] * 22.5)
