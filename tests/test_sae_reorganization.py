# -*- coding: utf-8 -*-
r'''Regression tests for the reorganized SAE workflow.'''

from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAMES = (
    "sae_cache",
    "sae_train",
    "sae_atlas",
    "sae_spectrum",
    "sae_spatial_maps",
    "forecast_sae",
)
TRAINING_MODULES = ("cache_activations", "train_sae")


def test_sae_configs_live_only_in_nested_directory() -> None:
    for name in CONFIG_NAMES:
        assert (PROJECT_ROOT / "configs" / "sae" / f"{name}.yaml").is_file()
        assert not (PROJECT_ROOT / "configs" / f"{name}.yaml").exists()


@pytest.mark.parametrize(
    ("config_name", "root_key"),
    [
        ("sae/sae_cache", "layer_index"),
        ("sae/sae_train", "layer_index"),
        ("sae/sae_atlas", "layer_index"),
        ("sae/sae_spectrum", "layer_index"),
        ("sae/sae_spatial_maps", "layer_index"),
        ("sae/forecast_sae", "forecast_module"),
    ],
)
def test_nested_sae_configs_compose_at_global_package(
    config_name: str,
    root_key: str,
) -> None:
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name=config_name)
    assert root_key in cfg


def test_nested_sae_config_interpolations_match_original_contract() -> None:
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        train_cfg = compose(config_name="sae/sae_train")
        spectrum_cfg = compose(config_name="sae/sae_spectrum")
        spatial_cfg = compose(config_name="sae/sae_spatial_maps")
        forecast_cfg = compose(config_name="sae/forecast_sae")

    assert train_cfg.cache_path == "data/sae/layer7/train.npy"
    assert train_cfg.out_dir == "data/sae/layer7/dict_m4096_k32"
    assert spectrum_cfg.sae_path.endswith("dict_m4096_k32/sae_best.pt")
    assert spatial_cfg.atlas_path.endswith("dict_m4096_k32/atlas/atlas.npz")
    assert forecast_cfg.sae.sae_path.endswith(
        "dict_m4096_k32/sae_best.pt"
    )


def test_sae_training_modules_live_only_in_interpret_package() -> None:
    for name in TRAINING_MODULES:
        assert (PROJECT_ROOT / "MyModel" / "interpret" / f"{name}.py").is_file()
        assert not (PROJECT_ROOT / "scripts" / f"{name}.py").exists()


@pytest.mark.parametrize(
    ("launcher", "new_module", "old_module"),
    [
        ("run_cache_activations_tmux.sh", "MyModel.interpret.cache_activations", "scripts.cache_activations"),
        ("run_train_sae_tmux.sh", "MyModel.interpret.train_sae", "scripts.train_sae"),
        ("run_sae_sweep_tmux.sh", "MyModel.interpret.train_sae", "scripts.train_sae"),
    ],
)
def test_training_launchers_use_interpret_modules(
        launcher: str,
        new_module: str,
        old_module: str,
) -> None:
    source = (PROJECT_ROOT / "scripts" / launcher).read_text()
    assert new_module in source
    assert old_module not in source


EVALUATION_WORKFLOW_MODULES = (
    "feature_atlas",
    "sae_temporal_spectrum",
    "plot_sae_spatial_maps",
    "forecast_sae",
)

STANDALONE_EVALUATION_MODULES = (
    "eval_sae_forecast_fidelity",
    "plot_sae_atlas_comparison",
    "plot_sae_feature_frequency",
    "plot_sae_feature_maps",
    "plot_sae_forecast_fidelity",
    "plot_sae_reconstruction",
    "plot_sae_timescales",
)
PLOTTING_MODULES = tuple(
    name for name in STANDALONE_EVALUATION_MODULES
    if name.startswith("plot_")
)


def test_post_training_modules_live_only_in_evaluation_package() -> None:
    for name in EVALUATION_WORKFLOW_MODULES:
        assert (PROJECT_ROOT / "evaluation" / "sae" / f"{name}.py").is_file()
        assert not (PROJECT_ROOT / "scripts" / f"{name}.py").exists()
    assert (PROJECT_ROOT / "evaluation" / "sae" / "__init__.py").is_file()


@pytest.mark.parametrize(
    ("launcher", "new_module", "old_module"),
    [
        ("run_feature_atlas_tmux.sh", "evaluation.sae.feature_atlas", "scripts.feature_atlas"),
        ("run_forecast_sae_tmux.sh", "evaluation.sae.forecast_sae", "scripts.forecast_sae"),
    ],
)
def test_evaluation_launchers_use_evaluation_modules(
        launcher: str,
        new_module: str,
        old_module: str,
) -> None:
    source = (PROJECT_ROOT / "scripts" / launcher).read_text()
    assert new_module in source
    assert old_module not in source


@pytest.mark.parametrize("module_name", EVALUATION_WORKFLOW_MODULES)
def test_evaluation_module_help_uses_workspace_configs(module_name: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", f"evaluation.sae.{module_name}", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "layer_index: 7" in result.stdout


def test_existing_sae_evaluations_live_only_in_sae_subdirectory() -> None:
    for name in STANDALONE_EVALUATION_MODULES:
        assert (PROJECT_ROOT / "evaluation" / "sae" / f"{name}.py").is_file()
        assert not (PROJECT_ROOT / "evaluation" / f"{name}.py").exists()


@pytest.mark.parametrize("module_name", STANDALONE_EVALUATION_MODULES)
def test_evaluation_scripts_derive_repo_root_without_resolving_symlink(
        module_name: str,
) -> None:
    source = (
        PROJECT_ROOT / "evaluation" / "sae" / f"{module_name}.py"
    ).read_text()
    assert "SCRIPT_DIR = Path(__file__).absolute().parent" in source
    assert "EVALUATION_DIR = SCRIPT_DIR.parent" in source
    assert "REPO_ROOT = EVALUATION_DIR.parent" in source
    assert "Path(__file__).resolve()" not in source


@pytest.mark.parametrize("module_name", PLOTTING_MODULES)
def test_plot_defaults_remain_in_parent_evaluation_directory(
        module_name: str,
) -> None:
    source = (
        PROJECT_ROOT / "evaluation" / "sae" / f"{module_name}.py"
    ).read_text()
    output_start = source.index("OUTPUT_PATH = Path(")
    output_end = source.index("\n\n", output_start)
    output_block = source[output_start:output_end]
    assert "EVALUATION_DIR" in output_block
    assert "SCRIPT_DIR" not in output_block


def test_fidelity_evaluation_imports_parent_metrics_module() -> None:
    source = (
        PROJECT_ROOT
        / "evaluation"
        / "sae"
        / "eval_sae_forecast_fidelity.py"
    ).read_text()
    assert "sys.path.insert(0, str(EVALUATION_DIR))" in source


def test_standalone_evaluation_usage_uses_package_modules() -> None:
    sources = {
        name: (
            PROJECT_ROOT / "evaluation" / "sae" / f"{name}.py"
        ).read_text()
        for name in STANDALONE_EVALUATION_MODULES
    }
    all_source = "\n".join(sources.values())
    recovery_source = sources["plot_sae_forecast_fidelity"]

    assert (
        "python -m evaluation.sae.eval_sae_forecast_fidelity with "
        in recovery_source
    )

    for name, source in sources.items():
        assert f"python -m evaluation.sae.{name}" in source
        assert f"evaluation/{name}.py" not in all_source
