# -*- coding: utf-8 -*-
r'''Tests for the 1.5 degree Swin U-Net Hydra configs.

Composes ``train.yaml`` with ``experiments=same_arch_swin_unet_1p5_train``
and checks the targets, the shared pole settings and that the
network and pipelines instantiate (the network on a toy grid).
'''

# System modules
import pathlib
from typing import Iterator

# External modules
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig

# Internal modules
from MyModel.modules.pole_cropped_processing import (
    PoleCroppedSelectionNormalization,
    PoleExtrapolatedResidualPrediction,
)
from MyModel.networks.same_arch_swin_unet import SameArchSwinUNet


_CONFIG_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "configs")
_EXPERIMENT = "experiments=same_arch_swin_unet_1p5_train"
_N_CHANNELS = 82


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_stats(
        path: pathlib.Path,
) -> str:
    r'''Write per-channel statistics like the 1.5 degree file.'''
    stats = {
        "in_mean": torch.zeros(_N_CHANNELS),
        "in_std": torch.ones(_N_CHANNELS),
        "res_mean": torch.zeros(_N_CHANNELS),
        "res_std": torch.ones(_N_CHANNELS),
        "lat_weights": torch.ones(121),
        "lat_values": torch.linspace(-90.0, 90.0, 121),
    }
    torch.save(stats, str(path))
    return str(path)


@pytest.fixture()
def train_cfg(
        tmp_path: pathlib.Path,
) -> Iterator[DictConfig]:
    r'''
    Compose the 1.5 degree training config with a local stats file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    Iterator[DictConfig]
        The composed configuration.
    '''
    stats_path = _create_stats(tmp_path / "stats.pt")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base=None):
        yield compose(
            config_name="train",
            overrides=[_EXPERIMENT, f"data.stats_path={stats_path}"],
        )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwinUNet1p5ConfigsFunctional:
    r'''Instantiation tests for the 1.5 degree configs.'''

    def test_network_instantiates_on_toy_grid(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''The network config builds a working model.'''
        net = instantiate(
            train_cfg.network,
            raw_grid_shape=[16, 9],
            hires_features=16,
            n_heads=2,
            bottleneck_depth=1,
            window_size=[4, 2],
            shift_size=[2, 1],
            hires_rope_max_l=2,
            lowres_rope_max_l=1,
            head_hidden_channels=8,
        )

        out = net(torch.randn(1, _N_CHANNELS, 16, 8))

        assert isinstance(net, SameArchSwinUNet)
        assert out.shape == (1, _N_CHANNELS, 16, 8)

    def test_pipelines_instantiate_with_pole_crop(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''Both pipelines use the pole-cropping state modules.'''
        pre = instantiate(train_cfg.pre_pipeline)
        post = instantiate(train_cfg.post_pipeline)

        assert isinstance(pre["state"], PoleCroppedSelectionNormalization)
        assert isinstance(
            post["state"], PoleExtrapolatedResidualPrediction,
        )
        assert pre["state"].pole_index == 0
        assert post["state"].pole_index == 0


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwinUNet1p5ConfigsUnittest:
    r'''Value checks for the composed 1.5 degree configs.'''

    def test_network_matches_det_time_settings(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''use_time, n_embedding and wave_length match the 64x32 net.'''
        network = train_cfg.network

        assert network.use_time is False
        assert network.n_embedding == 256
        assert network.wave_length == pytest.approx(0.1)

    def test_network_grid_and_stages(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''The network uses the 240 x 121 grid and the B layout.'''
        network = train_cfg.network

        assert list(network.raw_grid_shape) == [240, 121]
        assert network.pole_index == 0
        assert network.encoder_depth == 2
        assert network.bottleneck_depth == 12
        assert network.decoder_depth == 2
        assert list(network.window_size) == [12, 12]

    def test_pole_settings_follow_network(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''Pipelines and train module reuse the network pole index.'''
        assert train_cfg.pre_pipeline.state.pole_index == 0
        assert train_cfg.post_pipeline.state.pole_index == 0
        assert train_cfg.train_module.pole_index == 0
        assert train_cfg.train_module.expected_pole_lat == -90.0

    def test_train_module_targets_pole_cropped_module(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''The train module crops lat weights from the stats file.'''
        module = train_cfg.train_module

        assert module._target_.endswith(
            "PoleCroppedSameArchTrainModule"
        )
        assert module.lat_weights_path == train_cfg.data.stats_path
        assert module.lat_values_key == "lat_values"

    def test_data_points_to_rechunked_stores(
            self,
            train_cfg: DictConfig,
    ) -> None:
        r'''Train, val and test paths use the time-rechunked stores.'''
        data = train_cfg.data

        for path in (data.train_path, data.val_path, data.test_path):
            assert path.endswith("_240_121_t1.zarr")
