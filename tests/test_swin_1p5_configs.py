"""Verify matching training and forecast settings for single-scale Swin."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from MyModel.forecast_config import resolve_forecast_config
from MyModel.networks.same_arch_swin import SameArchSwin


def test_swin_train_forecast(tmp_path):
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        train = compose("train", ["experiments=same_arch_swin_1p5_train"])
        forecast = compose("forecast", ["experiments=same_arch_swin_1p5_forecast"])
        assert forecast.network == train.network
        assert forecast.ckpt_path == f"data/models/{train.exp_name}/best.ckpt"
        assert train.network.depth == 16
        assert train.network.n_features == 512
        assert train.network.rope_max_l == 26
        train.network.depth = 2
        train.network.n_features = 32
        train.network.rope_max_l = 2
        (tmp_path / "hydra").mkdir()
        OmegaConf.save(train, tmp_path / "hydra/config.yaml")
        forecast.training_run_dir = str(tmp_path)
        restored = resolve_forecast_config(forecast).inference_module.network
        assert restored == train.network
        net = instantiate(restored)
        assert isinstance(net, SameArchSwin)
        assert net.model.token_shape == (120, 60)
        assert net.n_input == net.n_output == 82
