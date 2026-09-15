# -*- coding: utf-8 -*-
r'''Tests for the SAE area-weighted temporal-spectrum workflow.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spectrum_config_targets_only_main_sae() -> None:
    r'''The defaults use the main dictionary and one PNG figure.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae_spectrum")

    assert cfg.layer_index == 7
    assert cfg.sae_path.endswith("dict_m4096_k32/sae.pt")
    assert cfg.cache_path.endswith("layer7/train.npy")
    assert cfg.output_names.figure == "figure_sae_timescales.png"
    assert set(cfg.targets) == {
        "semidiurnal", "diurnal", "semiannual", "annual",
    }
    assert "unweighted" not in str(cfg).lower()
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")
