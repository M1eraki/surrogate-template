"""Check the rates used by Adam at each SAE update."""
import pytest
import torch
from omegaconf import OmegaConf

from MyModel.interpret.train_sae import _build_scheduler


def _rates(**overrides):
    cfg = OmegaConf.create(dict(lr=6e-5, min_lr=1e-6, total_steps=6,
                                warmup_steps=3) | overrides)
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=cfg.lr)
    scheduler = _build_scheduler(opt, cfg)
    rates = []
    for _ in range(cfg.total_steps):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    return rates


def test_custom_warmup_and_cosine():
    assert _rates(start_lr=1e-5) == pytest.approx(
        [1e-5, 3.5e-5, 6e-5, 6e-5, 3.05e-5, 1e-6])
    assert _rates(start_lr=0)[0] == 0


def test_legacy_warmup():
    assert _rates() == _rates(start_lr=None)
    assert _rates()[:3] == pytest.approx([2e-5, 4e-5, 6e-5])


@pytest.mark.parametrize("start", [-1e-6, 8e-5])
def test_invalid_start(start):
    with pytest.raises(ValueError, match="start_lr"):
        _rates(start_lr=start)
