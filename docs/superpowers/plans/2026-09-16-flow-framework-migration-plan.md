# Flow Framework Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate MyModel from vendored legacy surrogate-template code to pinned Flow-ESM submodules without changing its deterministic/flow training, forecast, evaluation-compatibility, or SAE behavior.

**Architecture:** Generic data loading, pipelines, training bases, inference, and forecast orchestration move to `flow-core`, `flow-train`, and `flow-forecast`. Project-specific behavior remains in focused adapters under `MyModel`, with lightweight legacy namespace exports for historical Hydra configs and the external evaluation tree. Work is isolated in `/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel-flow-framework` on `migrate-to-flow-framework`.

**Tech Stack:** Python 3.12, PyTorch, Lightning/Fabric, Hydra/OmegaConf, Dask, Zarr, pytest/pytest-cov, Git submodules.

---

### Task 1: Isolate the runtime and make project tests reproducible

**Files:**
- Modify: `.gitignore`
- Add: fourteen self-contained files copied from the original checkout into `tests/`
- Keep untracked: twenty-seven evaluation-dependent `tests/*.py` files
- Create locally: `.venv/`, `evaluation` symlink

- [ ] **Step 1: Verify isolation and create the local runtime**

Run:

```bash
test "$(git branch --show-current)" = "migrate-to-flow-framework"
test "$(git rev-parse HEAD^)" = "498269edbff4e8ebdc046191e6a76eecf3987f4e" || \
  test "$(git merge-base HEAD origin/my-dev)" = \
  "498269edbff4e8ebdc046191e6a76eecf3987f4e"
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m venv --system-site-packages .venv
ln -s /net/libre/camelot/chaopeng.ji/MyModel/evaluation evaluation
```

Expected: branch check succeeds, `.venv/bin/python` exists, and `evaluation`
resolves to the existing external source directory.

- [ ] **Step 2: Copy all local tests without modifying their source checkout**

Run:

```bash
cp /cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel/tests/test_*.py tests/
```

Expected: 41 previously ignored Python tests are now present in the isolated
clone in addition to the 27 tracked legacy tests.

- [ ] **Step 3: Replace the broad test ignore with explicit local-only tests**

Remove `/tests/` from `.gitignore` and add exactly:

```gitignore
# Tests whose source code lives under the external evaluation symlink.
/tests/test_build_laf_lime_perturbations.py
/tests/test_build_laf_perturbations_for_blocking_events.py
/tests/test_det_crps_ens4_ensemble_metrics_config.py
/tests/test_det_crps_forecast_evaluation_config.py
/tests/test_estimate_importance_flow003.py
/tests/test_group_shap_flow_ensemble_binx.py
/tests/test_group_shap_flow_ensemble_binx_uncertainty.py
/tests/test_identify_ural_blocking_binx.py
/tests/test_lime_variable_grouping.py
/tests/test_lime_z500_fullfield_common.py
/tests/test_lime_z500_fullfield_fit.py
/tests/test_lime_z500_fullfield_forecasts.py
/tests/test_lime_z500_fullfield_viz.py
/tests/test_lon_rope_forecast_evaluation_config.py
/tests/test_plot_continuous_mask_lime_binx_events_summary.py
/tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py
/tests/test_plot_group_shap_flow_ensemble_binx.py
/tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py
/tests/test_plot_importance_flow003.py
/tests/test_plot_lime_official_binx_events_summary.py
/tests/test_plot_lime_official_binx_fit_scatter.py
/tests/test_plot_lime_official_binx_single_event.py
/tests/test_plot_ural_blocking_event_binx_forecasts.py
/tests/test_run_continuous_mask_lime_binx_single_member.py
/tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
/tests/test_run_group_shap_flow_ensemble_binx_uncertainty.py
/tests/test_run_lime_official_binx_single_event.py
```

- [ ] **Step 4: Verify the tracking boundary**

Run:

```bash
git status --short tests
git ls-files --others --exclude-standard 'tests/*.py' | sort
git ls-files --others --ignored --exclude-standard 'tests/*.py' | sort
```

Expected: the following fourteen files are untracked and visible, while the
twenty-seven listed above remain ignored:

```text
tests/test_branch_fusion_transformer.py
tests/test_det_crps_train_submit_config.py
tests/test_interpret_activation_data.py
tests/test_interpret_hooks.py
tests/test_interpret_sae.py
tests/test_interpret_substitution.py
tests/test_lon_rope_lat_pe_configs.py
tests/test_lon_rope_lat_pe_transformer.py
tests/test_same_arch_bilinear_config_removal.py
tests/test_same_arch_det_crps.py
tests/test_same_arch_flow_forecast_full_field.py
tests/test_same_arch_flow_utils.py
tests/test_spectral_det_crps_sources.py
tests/test_spectral_lonrope_source.py
```

- [ ] **Step 5: Commit the reproducible test boundary**

```bash
git add .gitignore tests
git commit -m "test: track self-contained project coverage"
```

### Task 2: Preserve project-owned files and apply the official structure migration

**Files:**
- Move: `MyModel/data/data_module.py` -> `MyModel/modules/data_module.py`
- Move: `MyModel/pipelines/single_state.py` -> `MyModel/modules/single_state_processing.py`
- Move: `MyModel/forecast/training_config.py` -> `MyModel/forecast_config.py`
- Remove through official migration: vendored framework packages and legacy generic CLIs
- Create through official migration: `.gitmodules`, `flow-core/`, `flow-train/`, `flow-forecast/`, `MyModel/_testing.py`
- Modify through official migration: `requirements.txt`, `pyproject.toml`
- Remove through official migration: `setup.py`

- [ ] **Step 1: Move project-owned implementations out of deletion targets**

Run:

```bash
git mv MyModel/data/data_module.py MyModel/modules/data_module.py
git mv MyModel/pipelines/single_state.py \
  MyModel/modules/single_state_processing.py
git mv MyModel/forecast/training_config.py MyModel/forecast_config.py
```

Expected: Git records three renames; generic vendored files remain available
for the official helper to detect.

- [ ] **Step 2: Commit the preservation moves so the helper sees a clean tree**

Run:

```bash
git add MyModel/modules/data_module.py \
  MyModel/modules/single_state_processing.py MyModel/forecast_config.py
git commit -m "refactor: preserve project migration extensions"
```

Expected: `git status --short` is empty. The official helper refuses an apply
against a dirty worktree, so this checkpoint is required before the migration.

- [ ] **Step 3: Run the official helper in dry-run mode**

Run:

```bash
python /tmp/flow-template-migration-reference/migrate.py . --no-rewrite
```

Expected: it proposes `flow-core`, `flow-train`, and `flow-forecast`, does not
propose `flow-assimilate`, and does not mention `.worktrees` rewrites.

- [ ] **Step 4: Apply structural migration without source rewriting**

Run:

```bash
python /tmp/flow-template-migration-reference/migrate.py \
  . --apply --yes --no-rewrite
```

Expected: exact submodule commits are added; vendored generic directories and
legacy `scripts/train.py`, `scripts/forecast.py`, `scripts/sync-template.sh`
are removed; project-owned moved files remain.

- [ ] **Step 5: Install the pinned packages only in the isolated virtualenv**

Run:

```bash
.venv/bin/python -m pip install --no-deps -e ./flow-core
.venv/bin/python -m pip install --no-deps -e ./flow-train
.venv/bin/python -m pip install --no-deps -e ./flow-forecast
.venv/bin/python -m pip install --no-deps -e .
```

Expected: `.venv/bin/flow-train`, `.venv/bin/flow-forecast`, and
`.venv/bin/flow-test` exist.

- [ ] **Step 6: Commit the structural migration separately**

```bash
git add -A
git commit -m "build: add Flow framework submodules"
```

### Task 3: Migrate the project data-module adapter

**Files:**
- Modify: `MyModel/modules/data_module.py`
- Create: `MyModel/data/__init__.py`
- Modify: `MyModel/modules/__init__.py`
- Test: `tests/test_data_module.py`
- Test: `tests/test_flow_migration.py`

- [ ] **Step 1: Write failing adapter and compatibility tests**

Add to `tests/test_flow_migration.py`:

```python
from flow_train.data import TrainDataset

from MyModel.data import TrainDataModule
from MyModel.modules.data_module import (
    MyModelTrainDataModule,
    _ReplicatedDistributedSampler,
)


def test_legacy_data_export_points_to_project_adapter() -> None:
    assert TrainDataModule is MyModelTrainDataModule


def test_project_data_adapter_uses_flow_dataset() -> None:
    module = MyModelTrainDataModule(
        data_path="root",
        train_path="train.zarr",
        val_path="val.zarr",
        test_path="test.zarr",
        stats_path="stats.pt",
        state_variables=["truth"],
        n_workers=0,
    )
    assert module.dataset_class is TrainDataset
    assert module._resolve_split_path("train") == "train.zarr"
    assert module._resolve_split_path("val") == "val.zarr"
    assert module.test_path == "test.zarr"
    assert module.stats_path == "stats.pt"


def test_replicated_sampler_remains_project_owned() -> None:
    assert _ReplicatedDistributedSampler.__module__ == (
        "MyModel.modules.data_module"
    )
```

- [ ] **Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_flow_migration.py -q \
  -o addopts='' --no-cov
```

Expected: FAIL because `MyModel.data` and `MyModelTrainDataModule` do not yet
exist after structural migration.

- [ ] **Step 3: Adapt the moved data module**

In `MyModel/modules/data_module.py`:

```python
from flow_train.data import TrainDataset


class MyModelTrainDataModule(pl.LightningDataModule):
    dataset_class = TrainDataset
```

Rename the existing `TrainDataModule` class to `MyModelTrainDataModule`, keep
its existing constructor, `_resolve_split_path`, replicated sampler, and
`drop_last=False`, and replace both dataset constructions with
`self.dataset_class(...)`.

Create `MyModel/data/__init__.py`:

```python
from MyModel.modules.data_module import MyModelTrainDataModule

TrainDataModule = MyModelTrainDataModule

__all__ = ["MyModelTrainDataModule", "TrainDataModule"]
```

Export `MyModelTrainDataModule` from `MyModel/modules/__init__.py`.

- [ ] **Step 4: Verify GREEN and existing data behavior**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_flow_migration.py tests/test_data_module.py tests/test_dataset.py \
  -q -o addopts='' --no-cov
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add MyModel/data MyModel/modules/data_module.py \
  MyModel/modules/__init__.py tests/test_flow_migration.py
git commit -m "refactor: adapt project data module to flow-train"
```

### Task 4: Migrate custom preprocessing and postprocessing

**Files:**
- Modify: `MyModel/modules/single_state_processing.py`
- Create: `MyModel/pipelines/__init__.py`
- Modify: `configs/pre_pipeline/*.yaml`
- Modify: `configs/post_pipeline/*.yaml`
- Test: `tests/test_pipelines.py`
- Test: `tests/test_single_state_residual.py`
- Test: `tests/test_flow_migration.py`

- [ ] **Step 1: Write the failing Flow-base test**

Add:

```python
from flow_core.post_processing.module import PostModule
from flow_core.pre_processing.module import PreModule

from MyModel.modules.single_state_processing import (
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)


def test_single_state_processors_use_flow_bases() -> None:
    assert issubclass(SingleStateSelectionNormalization, PreModule)
    assert issubclass(SingleStateResidualPrediction, PostModule)
```

- [ ] **Step 2: Verify RED**

Run the new test and expect import failure from the removed legacy
`pre_module.py`/`post_module.py`.

- [ ] **Step 3: Replace only the base imports and add compatibility exports**

Use:

```python
from flow_core.post_processing.module import PostModule
from flow_core.pre_processing.module import PreModule
```

Create `MyModel/pipelines/__init__.py`:

```python
from flow_core.post_processing import PostPipeline
from flow_core.post_processing.bounding import LowerBoundPrediction
from flow_core.post_processing.module import PostModule
from flow_core.post_processing.tendency import TendencyPrediction
from flow_core.pre_processing import PreNormalization, PrePipeline
from flow_core.pre_processing.module import PreModule

from MyModel.modules.single_state_processing import (
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)

__all__ = [
    "LowerBoundPrediction",
    "PostModule",
    "PostPipeline",
    "PreModule",
    "PreNormalization",
    "PrePipeline",
    "SingleStateResidualPrediction",
    "SingleStateSelectionNormalization",
    "TendencyPrediction",
]
```

New Hydra targets use `flow_core.*` for generic pipelines and
`MyModel.modules.single_state_processing.*` for project processors; the
compatibility exports keep old saved configs loadable.

- [ ] **Step 4: Verify GREEN and tensor equivalence**

Run:

```bash
.venv/bin/python -m pytest tests/test_flow_migration.py \
  tests/test_pipelines.py tests/test_single_state_residual.py \
  -q -o addopts='' --no-cov
```

Expected: PASS with the existing channel/tendency assertions unchanged.

- [ ] **Step 5: Commit**

```bash
git add MyModel/modules/single_state_processing.py MyModel/pipelines \
  configs/pre_pipeline configs/post_pipeline tests
git commit -m "refactor: migrate project pipelines to flow-core"
```

### Task 5: Migrate project training and inference modules

**Files:**
- Modify: `MyModel/modules/__init__.py`
- Modify: every `MyModel/modules/*train_module.py`
- Modify: every `MyModel/modules/*forecast_module.py`
- Modify: `MyModel/modules/single_state_residual.py`
- Modify: `configs/train_module/*.yaml`
- Test: `tests/test_modules.py`
- Test: `tests/test_same_arch_det_crps.py`
- Test: `tests/test_flow_migration.py`

- [ ] **Step 1: Add failing inheritance and optimizer tests**

```python
from flow_core.inference import InferenceModule
from flow_train import TrainingModule

from MyModel.modules import (
    GeoArchesDetForecastModule,
    GeoArchesDetTrainModule,
    SameArchForecastModule,
    SameArchTrainModule,
)


def test_project_modules_use_flow_bases() -> None:
    assert issubclass(SameArchTrainModule, TrainingModule)
    assert issubclass(GeoArchesDetTrainModule, TrainingModule)
    assert issubclass(SameArchForecastModule, InferenceModule)
    assert issubclass(GeoArchesDetForecastModule, InferenceModule)
```

Extend the existing optimizer tests to assert `(0.9, 0.99)` for deterministic
modules and `(0.9, 0.999)` for configured flow modules.

- [ ] **Step 2: Verify RED**

Run the focused module tests. Expected: import failures because local base
modules were removed, followed by unsupported `betas` failures after imports
are corrected.

- [ ] **Step 3: Replace base imports and bases**

Training files use:

```python
from flow_train import TrainingModule
```

Inference files use:

```python
from flow_core.inference import InferenceModule
```

Change base occurrences from `ForecastModule` to `InferenceModule`, while
retaining public project class names such as `SameArchForecastModule`.

- [ ] **Step 4: Preserve optimizer semantics**

For modules with a custom `configure_optimizers`, stop forwarding `betas` to
Flow and retain:

```python
self.betas = (float(betas[0]), float(betas[1]))
```

For deterministic modules that rely on Flow's base optimizer, remove the
unsupported `betas` constructor/config argument only when it equals Flow's
existing `(0.9, 0.99)` behavior. Do not change learning rate, warmup,
total-steps, weight decay, EMA, or epsilon values.

- [ ] **Step 5: Verify GREEN**

Run:

```bash
.venv/bin/python -m pytest tests/test_flow_migration.py \
  tests/test_modules.py tests/test_single_state_residual.py \
  tests/test_same_arch_det_crps.py tests/test_same_arch_flow_utils.py \
  -q -o addopts='' --no-cov
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add MyModel/modules configs/train_module tests
git commit -m "refactor: migrate model modules to Flow bases"
```

### Task 6: Preserve historical forecast configuration and namespaces

**Files:**
- Modify: `MyModel/forecast_config.py`
- Create: `MyModel/forecast/__init__.py`
- Create: `MyModel/forecast/checkpoint.py`
- Create: `MyModel/forecast/forecast_model.py`
- Create: `MyModel/forecast/training_config.py`
- Rename: `configs/forecast_module/` -> `configs/inference_module/`
- Modify: `configs/forecast.yaml`
- Modify: forecast experiment YAML files
- Test: `tests/test_forecast_training_config.py`
- Test: `tests/test_flow_migration.py`

- [ ] **Step 1: Write failing dual-key and legacy-import tests**

```python
from flow_forecast.forecast.checkpoint import load_forecast_model
from flow_forecast.forecast.forecast_model import ForecastModel

from MyModel.forecast.checkpoint import (
    load_forecast_model as compatibility_loader,
)
from MyModel.forecast.forecast_model import (
    ForecastModel as CompatibilityForecastModel,
)
from MyModel.forecast.training_config import resolve_forecast_config


def test_forecast_namespace_forwards_to_flow() -> None:
    assert compatibility_loader is load_forecast_model
    assert CompatibilityForecastModel is ForecastModel
    assert callable(resolve_forecast_config)
```

Add resolver fixtures for one saved config containing `forecast_module` and
one containing `inference_module`; both returned configs must contain a linked
`inference_module` with `network`, `pre_pipeline`, and `post_pipeline`.

- [ ] **Step 2: Verify RED**

Run `tests/test_forecast_training_config.py` and the compatibility test.
Expected: missing namespace and missing `inference_module` failures.

- [ ] **Step 3: Generalize the resolver**

Add helpers:

```python
def _get_inference_config(cfg: DictConfig) -> DictConfig | None:
    return cfg.get("inference_module") or cfg.get("forecast_module")


def _link_inference_config(cfg: DictConfig) -> None:
    node = _get_inference_config(cfg)
    if node is None:
        node = OmegaConf.create({})
    node.network = _clone_node(cfg.network)
    node.pre_pipeline = _clone_node(cfg.pre_pipeline)
    node.post_pipeline = _clone_node(cfg.post_pipeline)
    cfg.inference_module = node
    cfg.forecast_module = node
```

Use the helpers throughout the resolver and preserve runtime overrides from
either key.

- [ ] **Step 4: Add lightweight compatibility modules**

`MyModel/forecast/checkpoint.py`:

```python
from flow_forecast.forecast.checkpoint import load_forecast_model

__all__ = ["load_forecast_model"]
```

`MyModel/forecast/forecast_model.py`:

```python
from flow_forecast.forecast.forecast_model import ForecastModel

__all__ = ["ForecastModel"]
```

`MyModel/forecast/training_config.py` re-exports
`resolve_forecast_config` from `MyModel.forecast_config`. The package
`__init__.py` exports only these compatibility symbols.

- [ ] **Step 5: Move canonical configs to `inference_module`**

Run:

```bash
git mv configs/forecast_module configs/inference_module
```

Change Hydra defaults and experiment overrides to `inference_module`. Keep a
top-level `forecast_module` alias in `configs/forecast.yaml` for legacy CLI
overrides, and have the project resolver normalize it before Flow is invoked.
Add `dask.n_persist_flush: 128`, required by the Flow runner.

- [ ] **Step 6: Verify GREEN and compose every forecast config**

Run focused tests, then a Hydra composition loop over every forecast
experiment. Expected: each resolved config has a valid `inference_module` and
no unresolved mandatory value other than deliberately runtime-supplied dates.

- [ ] **Step 7: Commit**

```bash
git add MyModel/forecast MyModel/forecast_config.py configs tests
git commit -m "feat: preserve legacy forecast configuration on Flow"
```

### Task 7: Add thin project forecast entry points and update launchers

**Files:**
- Create: `MyModel/forecast_cli.py`
- Create: `MyModel/trusted_forecast_cli.py`
- Modify: `pyproject.toml`
- Modify: `scripts/run_forecast_tmux.sh`
- Modify: forecast submit scripts
- Modify: training launch scripts
- Test: `tests/test_forecast_script.py`
- Test: `tests/test_det_crps_train_submit_config.py`

- [ ] **Step 1: Write failing entry-point tests**

Test that `mymodel-forecast` resolves the project config before calling
`flow_forecast.__main__._launch_forecast`, and that the trusted entry point
changes `weights_only=True` to `False` only for local `.ckpt` paths.

- [ ] **Step 2: Verify RED**

Run the two focused test files. Expected: missing project entry points.

- [ ] **Step 3: Implement the thin forecast wrapper**

The wrapper imports `resolve_forecast_config`, writes the resolved Hydra config,
and delegates to:

```python
from flow_forecast.__main__ import _launch_forecast
```

The trusted wrapper installs the existing path-scoped `torch.load` adaptation
before importing/calling the same project entry point. Register:

```toml
[project.scripts]
flow-test = "MyModel._testing:main"
mymodel-forecast = "MyModel.forecast_cli:main"
mymodel-forecast-trusted = "MyModel.trusted_forecast_cli:main"
```

- [ ] **Step 4: Update shell launchers**

Use the installed `flow-train` command for ordinary training and
`mymodel-forecast-trusted` for existing local checkpoint forecasts, keeping
the launchers portable across environments rather than embedding the clone's
`.venv` path. Replace `forecast_module.*` overrides in tracked launchers with
`inference_module.*`.

- [ ] **Step 5: Verify GREEN and CLI help**

Run:

```bash
.venv/bin/python -m pytest tests/test_forecast_script.py \
  tests/test_det_crps_train_submit_config.py -q -o addopts='' --no-cov
.venv/bin/flow-train --help
.venv/bin/mymodel-forecast --help
.venv/bin/mymodel-forecast-trusted --help
```

Expected: tests pass and all help commands exit zero.

- [ ] **Step 6: Commit**

```bash
git add MyModel pyproject.toml scripts tests
git commit -m "feat: add Flow-backed project forecast entry points"
```

### Task 8: Migrate SAE and interpretability workflows

**Files:**
- Modify: `scripts/cache_activations.py`
- Modify: `scripts/forecast_sae.py`
- Modify: `scripts/run_forecast_sae_tmux.sh`
- Modify: `configs/sae_cache.yaml`
- Modify: `configs/forecast_sae.yaml`
- Test: `tests/test_interpret_activation_data.py`
- Test: `tests/test_interpret_hooks.py`
- Test: `tests/test_interpret_sae.py`
- Test: `tests/test_interpret_substitution.py`

- [ ] **Step 1: Add failing SAE Flow-integration tests**

Test that activation-cache loading uses
`flow_core.inference.checkpoint._prepare_checkpoint_state_dict` with the
`inference_module` argument, and that SAE forecast imports environment, restart,
runner, and model loading from Flow rather than deleted vendored modules.

- [ ] **Step 2: Verify RED**

Run all four interpret tests plus the new integration assertions. Expected:
legacy import failures.

- [ ] **Step 3: Migrate imports and config keys**

Use:

```python
from flow_core.inference.checkpoint import _prepare_checkpoint_state_dict
from flow_forecast.forecast.checkpoint import load_forecast_model
from flow_forecast.forecast.restart import check_written_regions
from flow_forecast.forecast.runner import initialize_io, run_forecast
from flow_core.inference.environment import initialize_client, setup_environment
```

Use `cfg.inference_module` for instantiation and pass
`inference_module=module` to checkpoint preparation. Preserve all SAE hook,
normalization, substitution, statistics, and identity-mode code.

- [ ] **Step 4: Verify GREEN**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_interpret_activation_data.py tests/test_interpret_hooks.py \
  tests/test_interpret_sae.py tests/test_interpret_substitution.py \
  -q -o addopts='' --no-cov
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add MyModel/interpret scripts configs tests
git commit -m "refactor: run SAE workflows through Flow"
```

### Task 9: Audit and remove obsolete duplicated framework tests

**Files:**
- Review/remove: root tests of deleted generic framework code
- Preserve/adapt: project-specific assertions from those files
- Modify: documentation references to old commands/imports

- [ ] **Step 1: Compare each legacy framework test with submodule ownership**

For each tracked `test_data_*`, `test_dataset`, `test_forecast_*`,
`test_modules`, `test_pipelines`, and `test_train_script`, identify whether the
asserted symbol now belongs to Flow or to a project adapter. Do not delete a
test until its generic equivalent is present in a submodule or its project
assertion has moved into `tests/test_flow_migration.py`.

- [ ] **Step 2: Run the project suite without coverage to expose import gaps**

```bash
.venv/bin/python -m pytest tests -q -o addopts='' --no-cov
```

Expected: no collection errors. Fix every migration-related failure before
continuing; retain a list of unrelated evaluation/local baseline failures.

- [ ] **Step 3: Update user documentation and command examples**

Replace legacy generic commands with `flow-train`, `mymodel-forecast`, and
`git submodule update --remote`. Document the compatibility entry points and
the external evaluation prerequisite.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "test: align project suite with Flow ownership"
```

### Task 10: Full verification and migration report

**Files:**
- Create: `docs/migration/flow-framework-migration-report.md`

- [ ] **Step 1: Verify repository structure and forbidden legacy imports**

Run:

```bash
git status --short
git submodule status
rg -n 'MyModel\.(data\.dataset|data\.data_module|pipelines\.(bounding|normalization|pipelines|pre_module|post_module|tendency|utils)|modules\.(train_module|forecast_module|utils))' \
  MyModel configs scripts tests
```

Expected: clean status before test artifacts, three pinned submodules, and no
forbidden generic legacy imports. Compatibility namespace imports are allowed.

- [ ] **Step 2: Run all tracked project tests with configured coverage**

```bash
.venv/bin/python -m pytest -q
```

Record exact pass/fail count and total branch coverage. A coverage-only failure
is reported separately from behavioral failures.

- [ ] **Step 3: Run the aggregated project and framework suites**

```bash
.venv/bin/flow-test
```

Record exact project, `flow-core`, `flow-train`, and `flow-forecast` results.

- [ ] **Step 4: Run all 27 local evaluation-dependent tests separately**

```bash
.venv/bin/python -m pytest -q -o addopts='' --no-cov \
  tests/test_build_laf_lime_perturbations.py \
  tests/test_build_laf_perturbations_for_blocking_events.py \
  tests/test_det_crps_ens4_ensemble_metrics_config.py \
  tests/test_det_crps_forecast_evaluation_config.py \
  tests/test_estimate_importance_flow003.py \
  tests/test_group_shap_flow_ensemble_binx.py \
  tests/test_group_shap_flow_ensemble_binx_uncertainty.py \
  tests/test_identify_ural_blocking_binx.py \
  tests/test_lime_variable_grouping.py \
  tests/test_lime_z500_fullfield_common.py \
  tests/test_lime_z500_fullfield_fit.py \
  tests/test_lime_z500_fullfield_forecasts.py \
  tests/test_lime_z500_fullfield_viz.py \
  tests/test_lon_rope_forecast_evaluation_config.py \
  tests/test_plot_continuous_mask_lime_binx_events_summary.py \
  tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py \
  tests/test_plot_group_shap_flow_ensemble_binx.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_importance_flow003.py \
  tests/test_plot_lime_official_binx_events_summary.py \
  tests/test_plot_lime_official_binx_fit_scatter.py \
  tests/test_plot_lime_official_binx_single_event.py \
  tests/test_plot_ural_blocking_event_binx_forecasts.py \
  tests/test_run_continuous_mask_lime_binx_single_member.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_uncertainty.py \
  tests/test_run_lime_official_binx_single_event.py
```

Record results as local-only validation; do not add these files or the external
evaluation tree to Git.

- [ ] **Step 5: Run scientific compatibility smoke tests**

Using available existing artifacts, run:

1. deterministic config instantiation for every deterministic experiment;
2. ordinary and EMA load of an existing deterministic checkpoint;
3. fixed-input one-step prediction compared with the legacy baseline;
4. a short forecast whose Zarr dimensions, coordinates, and values are
   compared to the corresponding legacy result;
5. SAE identity mode compared to the ordinary deterministic forecast.

For any unavailable artifact, capture the exact missing path and mark that
check unverified rather than passed.

- [ ] **Step 6: Write the short migration report**

The report contains:

- pinned submodule commits;
- project-owned modules translated and compatibility choices;
- exact project/framework/local-evaluation test results;
- deterministic checkpoint/forecast/SAE smoke-test evidence;
- coverage percentage and uncovered files;
- pre-existing failures versus new migration regressions;
- remaining work, including a prioritized plan to reach 100% branch coverage;
- explicit confirmation that the external evaluation source and original
  checkout were not modified.

- [ ] **Step 7: Final verification and commit**

Run fresh:

```bash
git diff --check
git status --short
.venv/bin/python -m pytest -q -o addopts='' --no-cov
.venv/bin/flow-test
```

Then commit only after reading the complete outputs:

```bash
git add docs/migration/flow-framework-migration-report.md
git commit -m "docs: report Flow framework migration"
```

Do not merge. Present the report to the user. After the user confirms
satisfaction, ask the user to merge `migrate-to-flow-framework` into the
default branch. Only after the merge may the migration and template-update
branches be deleted.
