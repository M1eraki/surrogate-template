# -*- coding: utf-8 -*-
r'''Tests for SAE top-feature spatial activation maps.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spatial_map_config_targets_main_sae_and_one_png() -> None:
    r'''Defaults describe the approved main-SAE figure contract.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae_spatial_maps")

    assert cfg.layer_index == 7
    assert cfg.atlas_path.endswith("dict_m4096_k32/atlas/atlas.npz")
    assert cfg.top_n == 20
    assert cfg.panel_columns == 4
    assert cfg.panel_rows == 5
    assert cfg.output_name.endswith(".png")
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")
    assert "area_weight" not in str(cfg).lower()
