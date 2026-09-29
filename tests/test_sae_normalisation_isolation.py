# -*- coding: utf-8 -*-
from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_existing_default_configs_keep_their_original_paths_and_mode() -> None:
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cache = compose(config_name="sae/sae_cache")
        train = compose(config_name="sae/sae_train")

    assert cache.normalisation_mode == "centered_mean_norm"
    assert cache.out_dir == "data/sae/layer7"
    assert train.cache_dir == "data/sae/layer7"
    assert train.out_dir == "data/sae/layer7/dict_m4096_k32"
    assert train.exp_name == "sae_l7_m4096_k32"


def test_token_centered_presets_use_isolated_cache_and_training_paths() -> None:
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cache = compose(config_name="sae/sae_cache_token_centered_mean_norm")
        train = compose(config_name="sae/sae_train_token_centered_mean_norm")

    expected = "data/sae/layer7_token_centered_mean_norm"
    assert cache.normalisation_mode == "token_centered_mean_norm"
    assert cache.out_dir == expected
    assert train.cache_dir == expected
    assert train.cache_path == f"{expected}/train.npy"
    assert train.val_cache_path == f"{expected}/val.npy"
    assert train.cache_meta_path == f"{expected}/train_meta.npz"
    assert train.out_dir == f"{expected}/dict_m4096_k32"
    assert train.exp_name.endswith("_token_centered_mean_norm")


def test_cache_refuses_to_mix_normalisation_modes_in_one_directory(
        tmp_path: Path,
) -> None:
    from MyModel.interpret.cache_activations import (
        _validate_output_directory_mode,
    )

    np.savez(
        tmp_path / "train_meta.npz",
        normalisation_mode=np.asarray("uncentered_rms"),
    )

    with pytest.raises(ValueError, match="uncentered_rms"):
        _validate_output_directory_mode(
            tmp_path, "token_centered_mean_norm",
        )


def test_cache_allows_reusing_directory_for_same_mode(tmp_path: Path) -> None:
    from MyModel.interpret.cache_activations import (
        _validate_output_directory_mode,
    )

    np.savez(
        tmp_path / "train_meta.npz",
        normalisation_mode=np.asarray("token_centered_mean_norm"),
    )

    _validate_output_directory_mode(tmp_path, "token_centered_mean_norm")
