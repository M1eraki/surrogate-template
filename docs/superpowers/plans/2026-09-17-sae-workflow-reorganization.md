# SAE Workflow Reorganization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move SAE training Python entrypoints into `MyModel/interpret/`, move post-training SAE Python evaluation into `evaluation/sae/`, move all SAE configs into `configs/sae/`, and keep every shell launcher operational in `scripts/`.

**Architecture:** Preserve the existing three-stage data flow while changing only source ownership and module/config paths. Hydra continues to search from the top-level `configs/` tree, nested configs retain the global package, and evaluation scripts derive paths lexically so the `evaluation` symlink does not redirect repository-root detection. The old Python entrypoints are removed without compatibility wrappers.

**Tech Stack:** Python 3, Hydra/OmegaConf, PyTorch, NumPy, pytest, Bash/tmux launchers, Git, symlink-backed evaluation directory.

**Spec:** `docs/superpowers/specs/2026-09-17-sae-workflow-reorganization-design.md`

## Global Constraints

- Keep all five `scripts/run_*sae*.sh` and `scripts/run_feature_atlas_tmux.sh` launchers in `scripts/`; only update their Python module calls.
- Do not leave compatibility wrappers at the old `scripts.*` Python module paths.
- Do not move or overwrite generated PNG, CSV, activation cache, SAE checkpoint, atlas, or forecast artifacts.
- Keep Hydra's search root at top-level `configs/`; nested SAE configs use `# @package _global_` and absolute defaults.
- Treat `evaluation/sae/` as canonical runtime state even though `evaluation` is a symlink and its contents are not tracked by this Git repository.
- Do not change SAE algorithms, feature ranking, plot styling, or forecast behavior.
- Do not launch a full activation cache, SAE training, atlas generation, or forecast job during validation.
- Use `superpowers:test-driven-development` while implementing each behavior change and `superpowers:verification-before-completion` before the final completion claim.

---

### Task 1: Move and preserve the six Hydra configurations

**Files:**
- Create: `tests/test_sae_reorganization.py`
- Move: `configs/sae_cache.yaml` -> `configs/sae/sae_cache.yaml`
- Move: `configs/sae_train.yaml` -> `configs/sae/sae_train.yaml`
- Move: `configs/sae_atlas.yaml` -> `configs/sae/sae_atlas.yaml`
- Move: `configs/sae_spectrum.yaml` -> `configs/sae/sae_spectrum.yaml`
- Move: `configs/sae_spatial_maps.yaml` -> `configs/sae/sae_spatial_maps.yaml`
- Move: `configs/forecast_sae.yaml` -> `configs/sae/forecast_sae.yaml`

**Interfaces:**
- Consumes: top-level Hydra groups in `configs/hydra/`, `configs/data/`, `configs/network/`, `configs/logger/`, and `configs/forecast.yaml`.
- Produces: six primary config names: `sae/sae_cache`, `sae/sae_train`, `sae/sae_atlas`, `sae/sae_spectrum`, `sae/sae_spatial_maps`, and `sae/forecast_sae`, all with the original root-level schema.

- [ ] **Step 1: Record generated evaluation artifacts before any migration**

Run:

```bash
find -L evaluation -maxdepth 1 -type f \
  \( -name 'sae_*.png' -o -name 'sae_*.csv' \) -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > /tmp/sae-evaluation-artifacts.before.sha256
```

Expected: the file contains checksums for the existing SAE PNG and CSV outputs.

- [ ] **Step 2: Write failing layout and composition tests**

Create `tests/test_sae_reorganization.py` with:

```python
# -*- coding: utf-8 -*-
r'''Regression tests for the reorganized SAE workflow.'''

from pathlib import Path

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
    assert spectrum_cfg.sae_path.endswith("dict_m4096_k32/sae.pt")
    assert spatial_cfg.atlas_path.endswith("dict_m4096_k32/atlas/atlas.npz")
    assert forecast_cfg.sae.sae_path.endswith("dict_m4096_k32/sae.pt")
```

- [ ] **Step 3: Run the layout test and verify it fails**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_reorganization.py::test_sae_configs_live_only_in_nested_directory -v
```

Expected: FAIL because `configs/sae/sae_cache.yaml` and the other nested configs do not exist yet.

- [ ] **Step 4: Move the configs and make their defaults absolute**

Run:

```bash
mkdir -p configs/sae
git mv configs/sae_cache.yaml configs/sae/sae_cache.yaml
git mv configs/sae_train.yaml configs/sae/sae_train.yaml
git mv configs/sae_atlas.yaml configs/sae/sae_atlas.yaml
git mv configs/sae_spectrum.yaml configs/sae/sae_spectrum.yaml
git mv configs/sae_spatial_maps.yaml configs/sae/sae_spatial_maps.yaml
git mv configs/forecast_sae.yaml configs/sae/forecast_sae.yaml
```

Add `# @package _global_` as the first line of every moved config. Replace the defaults blocks with the following exact group references.

`configs/sae/sae_cache.yaml`:

```yaml
# @package _global_

defaults:
  - /hydra: default
  - /data: null
  - /pre_pipeline: null
  - /post_pipeline: null
  - /network: null
  - /inference_module: null
  - _self_
  - optional /experiments: null
```

`configs/sae/sae_train.yaml`:

```yaml
# @package _global_

defaults:
  - /hydra: default
  - /logger: wandb
  - _self_
```

`configs/sae/sae_atlas.yaml`, `configs/sae/sae_spectrum.yaml`, and `configs/sae/sae_spatial_maps.yaml`:

```yaml
# @package _global_

defaults:
  - /hydra: default
  - _self_
```

`configs/sae/forecast_sae.yaml`:

```yaml
# @package _global_

defaults:
  - /forecast
  - _self_
```

Keep the remaining config bodies byte-for-byte equivalent except for live path comments that now name the new Python modules.

- [ ] **Step 5: Run the complete config regression test**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_reorganization.py -v
```

Expected: all config tests PASS and Hydra resolves the absolute optional
`/experiments` group without changing the search root or package contract.

- [ ] **Step 6: Commit the config migration**

```bash
git add configs/sae tests/test_sae_reorganization.py
git commit -m "refactor: group SAE configs"
```

---

### Task 2: Move activation caching and SAE training into `MyModel.interpret`

**Files:**
- Move: `scripts/cache_activations.py` -> `MyModel/interpret/cache_activations.py`
- Move: `scripts/train_sae.py` -> `MyModel/interpret/train_sae.py`
- Modify: `scripts/run_cache_activations_tmux.sh:49`
- Modify: `scripts/run_train_sae_tmux.sh:44`
- Modify: `scripts/run_sae_sweep_tmux.sh:87,134`
- Modify: `MyModel/interpret/__init__.py:17-20`
- Modify: `MyModel/interpret/substitution.py:88,138`
- Modify: `tests/test_flow_migration.py:211-218`
- Modify: `tests/test_sae_reorganization.py`

**Interfaces:**
- Consumes: `MyModel.interpret` public SAE/data helpers and nested configs `sae/sae_cache` and `sae/sae_train` from Task 1.
- Produces: executable modules `MyModel.interpret.cache_activations.main_cache` and `MyModel.interpret.train_sae.main_train_sae`; unchanged cache, metadata, checkpoint, and history formats.

- [ ] **Step 1: Write failing training-module ownership tests**

Append to `tests/test_sae_reorganization.py`:

```python
TRAINING_MODULES = ("cache_activations", "train_sae")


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
```

Change `tests/test_flow_migration.py:212` to the new import before moving the implementation:

```python
from MyModel.interpret.cache_activations import _load_module
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py::test_sae_training_modules_live_only_in_interpret_package \
  tests/test_flow_migration.py::test_sae_cache_uses_flow_inference_checkpoint_contract \
  -v
```

Expected: FAIL because the new training modules do not exist.

- [ ] **Step 3: Move the two modules and update their Hydra decorators**

Run:

```bash
git mv scripts/cache_activations.py MyModel/interpret/cache_activations.py
git mv scripts/train_sae.py MyModel/interpret/train_sae.py
```

Use this decorator in `cache_activations.py`:

```python
@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_cache",
)
```

Use this decorator in `train_sae.py`:

```python
@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_train",
)
```

Update executable examples to `python -m MyModel.interpret.cache_activations` and `python -m MyModel.interpret.train_sae`. Update the cache script's live config comment from `configs/sae_train.yaml` to `configs/sae/sae_train.yaml`.

- [ ] **Step 4: Update the training launchers and interpretability documentation**

Apply these exact module substitutions without moving the shell files:

```text
scripts.cache_activations -> MyModel.interpret.cache_activations
scripts.train_sae -> MyModel.interpret.train_sae
```

Update `MyModel/interpret/__init__.py` to name the two new modules:

```python
The workflow is deliberately two-stage:
``MyModel.interpret.cache_activations`` writes a normalised activation
cache once, and ``MyModel.interpret.train_sae`` trains dictionaries from
that cache.
```

Update checkpoint provenance in `MyModel/interpret/substitution.py`:

```text
scripts/train_sae.py -> MyModel.interpret.train_sae
scripts/cache_activations.py -> MyModel.interpret.cache_activations
```

- [ ] **Step 5: Run training entrypoint and launcher checks**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  MyModel/interpret/cache_activations.py \
  MyModel/interpret/train_sae.py
bash -n scripts/run_cache_activations_tmux.sh
bash -n scripts/run_train_sae_tmux.sh
bash -n scripts/run_sae_sweep_tmux.sh
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m MyModel.interpret.cache_activations --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m MyModel.interpret.train_sae --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py \
  tests/test_flow_migration.py::test_sae_cache_uses_flow_inference_checkpoint_contract \
  -v
```

Expected: compilation, shell parsing, both help commands, and all selected tests PASS; no cache or training run starts.

- [ ] **Step 6: Commit the training-entrypoint migration**

```bash
git add \
  MyModel/interpret \
  scripts/run_cache_activations_tmux.sh \
  scripts/run_train_sae_tmux.sh \
  scripts/run_sae_sweep_tmux.sh \
  tests/test_flow_migration.py \
  tests/test_sae_reorganization.py
git add -u scripts/cache_activations.py scripts/train_sae.py
git commit -m "refactor: move SAE training into interpret package"
```

---

### Task 3: Move the four post-training workflow modules into `evaluation.sae`

**Files:**
- Create externally: `evaluation/sae/__init__.py`
- Move externally: `scripts/feature_atlas.py` -> `evaluation/sae/feature_atlas.py`
- Move externally: `scripts/sae_temporal_spectrum.py` -> `evaluation/sae/sae_temporal_spectrum.py`
- Move externally: `scripts/plot_sae_spatial_maps.py` -> `evaluation/sae/plot_sae_spatial_maps.py`
- Move externally: `scripts/forecast_sae.py` -> `evaluation/sae/forecast_sae.py`
- Modify: `scripts/run_feature_atlas_tmux.sh:34`
- Modify: `scripts/run_forecast_sae_tmux.sh:65`
- Modify: `tests/test_sae_temporal_spectrum.py`
- Modify: `tests/test_sae_spatial_maps.py`
- Modify: `tests/test_flow_migration.py:221-234`
- Modify: `tests/test_sae_reorganization.py`

**Interfaces:**
- Consumes: trained `sae.pt`, activation caches and metadata, atlas artifacts, and nested configs from Task 1.
- Produces: importable package modules `evaluation.sae.feature_atlas`, `evaluation.sae.sae_temporal_spectrum`, `evaluation.sae.plot_sae_spatial_maps`, and `evaluation.sae.forecast_sae`; output formats remain unchanged.

- [ ] **Step 1: Write failing evaluation-workflow ownership tests**

Append to `tests/test_sae_reorganization.py`:

```python
EVALUATION_WORKFLOW_MODULES = (
    "feature_atlas",
    "sae_temporal_spectrum",
    "plot_sae_spatial_maps",
    "forecast_sae",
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
```

Mechanically replace imports in the behavior tests before moving the code:

```text
scripts.sae_temporal_spectrum -> evaluation.sae.sae_temporal_spectrum
scripts.plot_sae_spatial_maps -> evaluation.sae.plot_sae_spatial_maps
```

Change `tests/test_flow_migration.py` to:

```python
from evaluation.sae import forecast_sae
```

- [ ] **Step 2: Run focused tests and verify they fail**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py::test_post_training_modules_live_only_in_evaluation_package \
  tests/test_sae_temporal_spectrum.py::test_area_weights_are_normalized_cosine_latitude \
  tests/test_sae_spatial_maps.py::test_total_scores_equal_explicit_time_token_sum \
  tests/test_flow_migration.py::test_sae_forecast_uses_flow_runtime \
  -v
```

Expected: FAIL because `evaluation/sae/` and its modules do not exist.

- [ ] **Step 3: Create the evaluation package and move the four modules**

Because `evaluation` is a symlink outside the Git worktree, use filesystem moves rather than `git mv`:

```bash
mkdir -p evaluation/sae
mv scripts/feature_atlas.py evaluation/sae/feature_atlas.py
mv scripts/sae_temporal_spectrum.py evaluation/sae/sae_temporal_spectrum.py
mv scripts/plot_sae_spatial_maps.py evaluation/sae/plot_sae_spatial_maps.py
mv scripts/forecast_sae.py evaluation/sae/forecast_sae.py
```

Create `evaluation/sae/__init__.py` with no eager imports:

```python
# -*- coding: utf-8 -*-
r'''Post-training evaluation workflows for sparse autoencoders.'''
```

Use `config_path="../../configs/"` in all four Hydra decorators and these exact config names:

```text
feature_atlas.py             -> sae/sae_atlas
sae_temporal_spectrum.py     -> sae/sae_spectrum
plot_sae_spatial_maps.py     -> sae/sae_spatial_maps
forecast_sae.py              -> sae/forecast_sae
```

Update module examples and checkpoint provenance to the new module names, including `MyModel.interpret.train_sae` as the checkpoint writer.

- [ ] **Step 4: Update the two evaluation launchers**

Apply these substitutions and leave both shell files in `scripts/`:

```text
scripts.feature_atlas -> evaluation.sae.feature_atlas
scripts.forecast_sae -> evaluation.sae.forecast_sae
```

- [ ] **Step 5: Run behavior, import, Hydra, and launcher checks**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  evaluation/sae/feature_atlas.py \
  evaluation/sae/sae_temporal_spectrum.py \
  evaluation/sae/plot_sae_spatial_maps.py \
  evaluation/sae/forecast_sae.py
bash -n scripts/run_feature_atlas_tmux.sh
bash -n scripts/run_forecast_sae_tmux.sh
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.feature_atlas --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.sae_temporal_spectrum --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_spatial_maps --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.forecast_sae --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py \
  tests/test_sae_temporal_spectrum.py \
  tests/test_sae_spatial_maps.py \
  tests/test_flow_migration.py::test_sae_forecast_uses_flow_runtime \
  -v
```

Expected: all checks PASS and no evaluation job or forecast starts.

- [ ] **Step 6: Commit the tracked half of the evaluation-workflow migration**

Do not attempt to add files below the `evaluation` symlink. Record their external status, then commit the tracked deletions and reference changes:

```bash
git ls-files evaluation/sae
git add \
  scripts/run_feature_atlas_tmux.sh \
  scripts/run_forecast_sae_tmux.sh \
  tests/test_sae_temporal_spectrum.py \
  tests/test_sae_spatial_maps.py \
  tests/test_flow_migration.py \
  tests/test_sae_reorganization.py
git add -u \
  scripts/feature_atlas.py \
  scripts/sae_temporal_spectrum.py \
  scripts/plot_sae_spatial_maps.py \
  scripts/forecast_sae.py
git commit -m "refactor: move SAE analysis into evaluation"
```

Expected: `git ls-files evaluation/sae` prints nothing; the commit records old tracked-file removals and tracked callers/tests, while the moved implementations remain present through the external symlink.

---

### Task 4: Move the existing standalone SAE evaluation scripts and preserve paths

**Files:**
- Move externally: `evaluation/eval_sae_forecast_fidelity.py` -> `evaluation/sae/eval_sae_forecast_fidelity.py`
- Move externally: `evaluation/plot_sae_atlas_comparison.py` -> `evaluation/sae/plot_sae_atlas_comparison.py`
- Move externally: `evaluation/plot_sae_feature_frequency.py` -> `evaluation/sae/plot_sae_feature_frequency.py`
- Move externally: `evaluation/plot_sae_feature_maps.py` -> `evaluation/sae/plot_sae_feature_maps.py`
- Move externally: `evaluation/plot_sae_forecast_fidelity.py` -> `evaluation/sae/plot_sae_forecast_fidelity.py`
- Move externally: `evaluation/plot_sae_reconstruction.py` -> `evaluation/sae/plot_sae_reconstruction.py`
- Move externally: `evaluation/plot_sae_timescales.py` -> `evaluation/sae/plot_sae_timescales.py`
- Modify: `tests/test_sae_reorganization.py`

**Interfaces:**
- Consumes: repository data under `data/sae` and `data/forecasts`, plus shared `evaluation/rmse_test_style.py`.
- Produces: the same PNG/CSV filenames in the parent `evaluation/` directory and the same forecast-fidelity metrics under `data/forecasts/evaluation/`.

- [ ] **Step 1: Write failing standalone-evaluation layout and path tests**

Append to `tests/test_sae_reorganization.py`:

```python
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
```

- [ ] **Step 2: Run the new standalone layout test and verify it fails**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py::test_existing_sae_evaluations_live_only_in_sae_subdirectory \
  -v
```

Expected: FAIL because the existing scripts are still directly under `evaluation/`.

- [ ] **Step 3: Move the seven scripts inside the external evaluation tree**

Run:

```bash
mv evaluation/eval_sae_forecast_fidelity.py evaluation/sae/eval_sae_forecast_fidelity.py
mv evaluation/plot_sae_atlas_comparison.py evaluation/sae/plot_sae_atlas_comparison.py
mv evaluation/plot_sae_feature_frequency.py evaluation/sae/plot_sae_feature_frequency.py
mv evaluation/plot_sae_feature_maps.py evaluation/sae/plot_sae_feature_maps.py
mv evaluation/plot_sae_forecast_fidelity.py evaluation/sae/plot_sae_forecast_fidelity.py
mv evaluation/plot_sae_reconstruction.py evaluation/sae/plot_sae_reconstruction.py
mv evaluation/plot_sae_timescales.py evaluation/sae/plot_sae_timescales.py
```

- [ ] **Step 4: Correct symlink-sensitive roots and preserve output locations**

In all seven scripts, replace the old path block with:

```python
SCRIPT_DIR = Path(__file__).absolute().parent
EVALUATION_DIR = SCRIPT_DIR.parent
REPO_ROOT = EVALUATION_DIR.parent
```

In the six plotting scripts, use:

```python
MPLCONFIGDIR = EVALUATION_DIR / ".mplconfig"
```

Replace only the default `OUTPUT_PATH` base from `SCRIPT_DIR` to
`EVALUATION_DIR`. Leave environment-variable overrides and generated filenames
unchanged. `SUMMARY_PATH` and the timescale feature table continue to derive
from `OUTPUT_PATH`.

In `eval_sae_forecast_fidelity.py`, replace the sibling import path with:

```python
sys.path.insert(0, str(EVALUATION_DIR))
import rmse_test_style as rts  # noqa: E402
```

- [ ] **Step 5: Compile and test all standalone evaluation scripts**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  evaluation/sae/eval_sae_forecast_fidelity.py \
  evaluation/sae/plot_sae_atlas_comparison.py \
  evaluation/sae/plot_sae_feature_frequency.py \
  evaluation/sae/plot_sae_feature_maps.py \
  evaluation/sae/plot_sae_forecast_fidelity.py \
  evaluation/sae/plot_sae_reconstruction.py \
  evaluation/sae/plot_sae_timescales.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_reorganization.py -v
```

Expected: compilation and all reorganization tests PASS. No plotting `main()` function is executed.

- [ ] **Step 6: Commit the tracked regression contract**

The moved implementations are outside Git; commit the tracked tests that guard their required runtime layout:

```bash
git add tests/test_sae_reorganization.py
git commit -m "test: guard SAE evaluation layout"
```

---

### Task 5: Remove stale live references and run final verification

**Files:**
- Modify: `docs/migration/flow-framework-migration-report.md:98-99`
- Verify: `docs/superpowers/specs/2026-09-17-sae-workflow-reorganization-design.md`
- Verify: all files changed in Tasks 1-4

**Interfaces:**
- Consumes: all new module and config paths established by Tasks 1-4.
- Produces: a self-consistent live repository with no stale executable references and an evidence-backed validation record.

- [ ] **Step 1: Write the expected live-reference scan and run it before cleanup**

Run:

```bash
rg -n \
  'scripts\.(cache_activations|train_sae|feature_atlas|sae_temporal_spectrum|plot_sae_spatial_maps|forecast_sae)|scripts/(cache_activations|train_sae|feature_atlas|sae_temporal_spectrum|plot_sae_spatial_maps|forecast_sae)\.py|configs/(sae_cache|sae_train|sae_atlas|sae_spectrum|sae_spatial_maps|forecast_sae)\.yaml' \
  scripts tests MyModel configs docs/migration
```

Expected: FAIL the zero-match expectation by printing any remaining stale live references. References inside historical `docs/superpowers/plans/` and `docs/superpowers/specs/` are intentionally outside this scan.

- [ ] **Step 2: Update the operational migration report and remaining live comments**

In `docs/migration/flow-framework-migration-report.md`, change the smoke commands to:

```text
python -m MyModel.interpret.cache_activations --help
python -m evaluation.sae.forecast_sae --help
```

For every other match in the Task 5 scan, replace the stale path with its approved target from the spec. Do not rewrite historical plans/specifications.

- [ ] **Step 3: Verify the live-reference scan is clean**

Run the same `rg` command from Step 1.

Expected: exit code 1 with no output, meaning no stale live references remain.

- [ ] **Step 4: Run static and shell verification for the complete migration**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  MyModel/interpret/cache_activations.py \
  MyModel/interpret/train_sae.py \
  evaluation/sae/*.py
for launcher in \
  scripts/run_cache_activations_tmux.sh \
  scripts/run_train_sae_tmux.sh \
  scripts/run_sae_sweep_tmux.sh \
  scripts/run_feature_atlas_tmux.sh \
  scripts/run_forecast_sae_tmux.sh; do
  bash -n "${launcher}"
done
```

Expected: all Python files compile and all launchers parse successfully.

- [ ] **Step 5: Run focused and full pytest verification**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_sae_reorganization.py \
  tests/test_sae_temporal_spectrum.py \
  tests/test_sae_spatial_maps.py \
  tests/test_flow_migration.py \
  -v
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q
```

Expected: both the focused set and the full suite PASS.

- [ ] **Step 6: Prove existing generated artifacts were not changed**

Run:

```bash
sha256sum -c /tmp/sae-evaluation-artifacts.before.sha256
```

Expected: every pre-existing `evaluation/sae_*.png` and
`evaluation/sae_*.csv` reports `OK`.

- [ ] **Step 7: Inspect tracked and external final state**

Run:

```bash
git status --short
git diff --check
find -L evaluation/sae -maxdepth 1 -type f -name '*.py' -printf '%f\n' | sort
git ls-files evaluation/sae
```

Expected: `git diff --check` is clean; the filesystem inventory lists twelve
Python files including `__init__.py`; `git ls-files evaluation/sae` is empty
because the directory is below the external symlink. `git status` contains
only intentional tracked changes not yet committed.

- [ ] **Step 8: Commit final live documentation changes**

```bash
git add docs/migration/flow-framework-migration-report.md
git commit -m "docs: update SAE workflow entrypoints"
```

- [ ] **Step 9: Record completion evidence**

Run:

```bash
git status --short
git log -5 --oneline
```

Expected: the tracked worktree is clean and the recent history contains the
config, training, evaluation, regression-contract, and documentation commits.
The completion report must separately list the external `evaluation/sae/`
files because Git cannot include them.
