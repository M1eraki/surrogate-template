"""Integration check for the packed 1.5 degree flow-matching experiment."""
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


def test_flow_swin_training(tmp_path):
    stats = tmp_path / "stats.pt"
    torch.save(dict(in_mean=torch.zeros(82), in_std=torch.ones(82),
                    res_mean=torch.zeros(82), res_std=torch.ones(82),
                    lat_weights=torch.arange(9).float(),
                    lat_values=torch.linspace(-90, 90, 9)), stats)
    with initialize_config_dir(version_base=None,
                               config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = compose(config_name="train", overrides=[
            "experiments=same_arch_flow_swin_unet_1p5_train", f"data.stats_path={stats}",
            "network.raw_grid_shape=[16,9]", "network.hires_features=16", "network.n_heads=2",
            "network.window_size=[4,2]", "network.shift_size=[2,1]",
            "network.hires_rope_max_l=2", "network.lowres_rope_max_l=1",
            "network.head_hidden_channels=8", "network.n_embedding=8",
            "train_module.total_steps=700000",
        ])
    assert cfg.trainer.max_steps == 700000
    m = instantiate(cfg.train_module)
    assert m.network.use_time
    assert m.lat_weights.shape == (8,)
    torch.testing.assert_close(m.lat_weights.mean(), torch.tensor(4.0))
    truth = torch.randn(2, 2, 10, 13, 16, 9)
    truth[..., 0] = torch.nan
    x, v, t = m._build_training_tensors(truth)
    assert x.shape == (2, 164, 16, 8)
    assert v.shape == (2, 82, 16, 8)
    assert t.shape == (2, 1)
    assert torch.all((t >= 0) & (t <= 1))
    # x_t + (1-t) v = normalized residual. Check both kinds of channels.
    recovered = x[:, :82] + (1-t[:, :, None, None]) * v
    for channel, var, level in [(0, 0, 0), (81, 9, 0)]:
        current, future = truth[:, :, var, level, :, 1:].unbind(1)
        torch.testing.assert_close(x[:, channel+82], current)
        torch.testing.assert_close(recovered[:, channel], future-current)
    opt = m.configure_optimizers()["optimizer"]
    loss = m._compute_flow_loss(m.network(x, pseudo_time=t), v)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in m.network.parameters() if p.requires_grad)
    opt.step()
