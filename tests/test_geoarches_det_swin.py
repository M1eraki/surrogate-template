# -*- coding: utf-8 -*-
r'''Regression tests for the GeoArches 1.5 degree Swin variant.'''

from pathlib import Path

import lightning.pytorch as pl
import pytest
import torch
from flow_core.inference.checkpoint import _prepare_checkpoint_state_dict
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from MyModel.forecast_config import resolve_forecast_config
from MyModel.networks.geoarches_archesweather_layers import EarthSpecificBlock
from MyModel.networks.geoarches_swin_layers import GeoArchesSwinBlock


CONFIG = str(Path(__file__).resolve().parents[1] / "configs")


def _block_settings() -> dict:
    return dict(
        dim=16,
        input_resolution=(2, 8, 4),
        window_size=(1, 8, 4),
        num_heads=2,
        roll_type=0,
        spatial_pos_encoding="spherical_rope",
        rope_mesh_features=torch.randn(32, 9),
    )


def test_whole_window_matches_original_block() -> None:
    settings = _block_settings()
    settings["axis_attn"] = True
    original = EarthSpecificBlock(**settings).eval()
    swin = GeoArchesSwinBlock(**settings).eval()
    swin.load_state_dict(original.state_dict(), strict=True)
    x = torch.randn(2, 64, 16)
    c = torch.randn(2, 96)
    torch.testing.assert_close(swin(x, c), original(x, c))


def test_shift_wraps_only_longitude() -> None:
    settings = _block_settings()
    settings.update(window_size=(1, 4, 2), roll_type=1)
    block = GeoArchesSwinBlock(**settings).eval()
    with torch.no_grad():
        # Uniform attention and identity value and output projections.
        block.attn.qkv.weight.zero_()
        block.attn.qkv.weight[32:].copy_(torch.eye(16))
        block.attn.qkv.bias.zero_()
        block.attn.proj.weight.copy_(torch.eye(16))
        block.attn.proj.bias.zero_()
    x = torch.zeros(2, 2, 8, 4, 16)
    x[0, 0, 0, 0] = 1
    out = block._horizontal_attention(x.flatten(1, 3)).view_as(x)
    expected = torch.zeros_like(x)
    expected[0, 0, [6, 7, 0, 1], 0] = 0.25
    torch.testing.assert_close(out, expected)


def test_shift_keeps_geographic_rope_positions() -> None:
    r'''Compare the shifted block with dense, geographically masked QK.'''
    settings = _block_settings()
    settings.update(window_size=(1, 4, 2), roll_type=1)
    block = GeoArchesSwinBlock(**settings).eval()
    x = torch.randn(2, 64, 16)
    attn = block.attn
    q, k, v = attn.qkv(x).view(2, 2, 32, 3, 2, 8).unbind(3)
    q = attn.rope(q.movedim(3, 1))
    k = attn.rope(k.movedim(3, 1))
    scores = (q @ k.transpose(-2, -1)) * attn.scale
    # Longitude wraps, latitude bins remain distinct across the poles.
    lon, lat = torch.arange(32) // 4, torch.arange(32) % 4
    x_bin = (lon - 2) % 8 // 4
    y_bin = (lat - 1) // 2
    same = (x_bin[:, None] == x_bin) & (y_bin[:, None] == y_bin)
    weights = scores.masked_fill(~same, -torch.inf).softmax(-1)
    out = (weights @ v.movedim(3, 1)).movedim(1, 3).reshape_as(x)
    torch.testing.assert_close(block._horizontal_attention(x), attn.proj(out))


@pytest.mark.parametrize("window", [(2, 4, 2), (1, 3, 2)])
def test_bad_windows_fail_early(window: tuple) -> None:
    settings = _block_settings()
    settings["window_size"] = window
    with pytest.raises(ValueError):
        GeoArchesSwinBlock(**settings)


def test_train_and_forecast(tmp_path: Path, monkeypatch) -> None:
    stats = tmp_path / "stats.pt"
    torch.save(dict(
        in_mean=torch.arange(82) / 82,
        in_std=torch.ones(82),
        res_mean=torch.zeros(82),
        res_std=torch.ones(82),
        lat_weights=torch.arange(9).float(),
        lat_values=torch.linspace(-90, 90, 9),
    ), stats)
    overrides = [
        f"data.stats_path={stats}",
        "network.raw_grid_shape=[16,9]",
        "network.coord_source_path=null",
        "network.emb_dim=16",
        "network.out_emb_dim=32",
        "network.num_heads=[2,4,4,2]",
        "network.window_size_stage1=[1,4,2]",
        "network.window_size_stage2=[1,2,2]",
        "network.window_size_stage3=[1,2,2]",
        "network.window_size_stage4=[1,4,2]",
    ]
    with initialize_config_dir(config_dir=CONFIG, version_base=None):
        cfg = compose("train", [
            "experiments=geoarches_det_swin_1p5_train", *overrides,
        ])
        forecast = compose("forecast", [
            "experiments=geoarches_det_swin_1p5_forecast", *overrides,
        ])
        auto = compose("forecast", [f"training_run_dir={tmp_path}"])
    (tmp_path / "hydra").mkdir()
    OmegaConf.save(cfg, tmp_path / "hydra/config.yaml")
    inferred = resolve_forecast_config(auto)
    forecast = resolve_forecast_config(forecast)
    assert (
        inferred.inference_module._target_ == forecast.inference_module._target_
    )
    assert cfg.data.n_steps == 2
    for network in (cfg.network, forecast.network, inferred.network):
        assert network.hires_rope_max_l == 26
        assert network.lowres_rope_max_l == 13
        assert network.rope_alpha == 0.025
    train = instantiate(cfg.train_module)
    assert not train.use_prev and not train.use_time_cond
    assert train.lat_weights.shape == (1, 1, 1, 1, 8)
    torch.testing.assert_close(train.lat_weights.mean(), torch.tensor(4.0))
    monkeypatch.setattr(train, "_log_losses", lambda **kwargs: None)
    net = train.network
    assert net.backbone.tensor_size == (8, 8, 4)
    for i, depth in enumerate((2, 6, 6, 2), start=1):
        layer = getattr(net.backbone, f"layer{i}")
        assert len(layer.blocks) == depth
        assert layer.checkpoint_blocks
        max_l = 26 if i in (1, 4) else 13
        for j, block in enumerate(layer.blocks):
            rope = block.attn.rope
            assert rope.alpha == 0.025
            assert rope.mesh_features.shape[1] == (max_l + 1) ** 2
            assert rope.weights.shape[1] == (max_l + 1) ** 2
            assert block.roll == bool(j % 2)
            assert hasattr(block, "axis_attn")
        # Open the zero-initialized AdaLN gates to exercise attention.
        with torch.no_grad():
            layer.adaLN_modulation[-1].bias.fill_(0.1)
    truth = torch.randn(1, 2, 10, 13, 16, 9)
    truth[..., 0] = torch.nan
    loss = train.estimate_loss({"truth": truth})["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    block = net.backbone.layer1.blocks[1]
    for param in (block.attn.qkv.weight, block.attn.rope.weights,
                  next(block.axis_attn.parameters())):
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    model = instantiate(inferred.inference_module).eval()
    weights = _prepare_checkpoint_state_dict(train.state_dict(), model)
    model.load_state_dict(weights, strict=True)
    with torch.no_grad():
        pred, = model(truth=truth[:, :1].nan_to_num())
        second, = model(truth=pred)
    assert pred.shape == second.shape == truth[:, :1].shape
    assert torch.isfinite(second).all()
    fields = pred[:, :, :6]
    torch.testing.assert_close(
        fields[..., 0], 2 * fields[..., 1] - fields[..., 2],
    )

    # Two microbatches, one optimizer update and one EMA update.
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_steps=1, max_epochs=1,
        accumulate_grad_batches=2, logger=False, enable_checkpointing=False,
        enable_model_summary=False, enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    loader = torch.utils.data.DataLoader(
        [{"truth": truth[0].nan_to_num()}] * 2, batch_size=1,
    )
    trainer.fit(train, train_dataloaders=loader)
    assert train.global_step == train.ema_network.n_averaged.item() == 1
