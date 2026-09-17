# SAE Workflow Reorganization Design

**Date:** 2026-09-17

## Objective

Reorganize the SAE workflow so that training implementation, post-training
evaluation, and configuration have clear homes while preserving the existing
runtime behavior:

- SAE training implementation lives in `MyModel/interpret/`.
- Post-training SAE evaluation implementation lives in `evaluation/sae/`.
- SAE configuration lives in `configs/sae/`.
- Shell launchers remain in `scripts/` and call the new Python module paths.
- Existing data products and evaluation figures are not moved or overwritten.

The migration is direct. The old Python module paths will not retain
compatibility wrappers.

## Current Workflow and Classification

The files in `scripts/` form a three-stage SAE workflow followed by
post-training interventions and diagnostics.

### Training and data preparation

`cache_activations.py` is stage 1. It runs a frozen forecast model, records one
transformer block's residual-stream activations, normalizes them, and writes
activation caches plus metadata containing normalization statistics, time, and
token coordinates.

`train_sae.py` is stage 2. It reads the activation cache, trains the TopK SAE,
and writes `sae.pt` and `history.json`.

These files belong in `MyModel/interpret/` because they construct the SAE and
already depend on the reusable SAE implementation in that package.

### Post-training evaluation

`feature_atlas.py` is stage 3. It runs a trained SAE over the cached model
activations and produces usage statistics, per-feature time series, and spatial
atlas fields.

`sae_temporal_spectrum.py` calculates area-weighted global-mean feature time
series and their temporal power spectra.

`plot_sae_spatial_maps.py` ranks features by total summed activation and plots
the time-mean spatial maps of the top features.

`forecast_sae.py` installs a trained SAE into the forecast model and generates
reconstruction, identity, observation, or matched-noise forecasts used by the
fidelity evaluation.

All four consume a completed SAE or its derived atlas and therefore belong in
`evaluation/sae/`.

## Target Layout

```text
MyModel/interpret/
├── __init__.py
├── activation_data.py
├── sae.py
├── substitution.py
├── cache_activations.py
└── train_sae.py

evaluation/sae/
├── __init__.py
├── feature_atlas.py
├── sae_temporal_spectrum.py
├── plot_sae_spatial_maps.py
├── forecast_sae.py
├── eval_sae_forecast_fidelity.py
├── plot_sae_atlas_comparison.py
├── plot_sae_feature_frequency.py
├── plot_sae_feature_maps.py
├── plot_sae_forecast_fidelity.py
├── plot_sae_reconstruction.py
└── plot_sae_timescales.py

configs/sae/
├── sae_cache.yaml
├── sae_train.yaml
├── sae_atlas.yaml
├── sae_spectrum.yaml
├── sae_spatial_maps.yaml
└── forecast_sae.yaml
```

The following launchers remain in `scripts/`:

```text
scripts/run_cache_activations_tmux.sh
scripts/run_train_sae_tmux.sh
scripts/run_sae_sweep_tmux.sh
scripts/run_feature_atlas_tmux.sh
scripts/run_forecast_sae_tmux.sh
```

No generated `evaluation/sae_*.png`, `evaluation/sae_*.csv`, activation cache,
SAE checkpoint, atlas, or forecast output is moved.

## Python Module Entrypoints

The launchers and live documentation will use these module names:

```text
MyModel.interpret.cache_activations
MyModel.interpret.train_sae
evaluation.sae.feature_atlas
evaluation.sae.sae_temporal_spectrum
evaluation.sae.plot_sae_spatial_maps
evaluation.sae.forecast_sae
```

The corresponding old `scripts.*` module paths are removed. All invocations in
the five shell launchers are updated, including both occurrences of the
training module in the sweep launcher.

The moved Python files update their examples, checkpoint provenance comments,
and related live path references. `MyModel/interpret/__init__.py` and
`MyModel/interpret/substitution.py` are updated for the new training paths.
Current operational migration documentation is updated, while historical
plans and specifications retain their original paths as an audit record.

## Hydra Configuration Design

Hydra continues to search from the repository's top-level `configs/`
directory. This is required because the SAE configurations reuse sibling
groups such as `hydra`, `data`, `network`, `logger`, and the primary
`forecast.yaml` configuration.

Entrypoints select nested configuration names such as:

```python
@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_train",
)
```

The precise number of `..` components is set from each moved file's location.
The search root remains `configs/`; it is not changed to `configs/sae/`.

Each moved configuration receives:

```yaml
# @package _global_
```

This preserves the existing root-level schema even though the primary config
now lives in the `sae` group. Defaults that refer to shared top-level config
groups become absolute, for example:

```yaml
defaults:
  - /hydra: default
  - /logger: wandb
  - _self_
```

The cache configuration similarly uses absolute references for `data`,
`pre_pipeline`, `post_pipeline`, `network`, `inference_module`, and optional
`experiments`. The forecast SAE configuration uses the top-level
`forecast.yaml` as an absolute default. Existing field names and interpolation
semantics remain unchanged.

Tests and programmatic composition use names such as
`sae/sae_spatial_maps`, rather than the former flat names.

## Evaluation Symlink and Path Handling

`evaluation` is a symbolic link to an external directory. Consequently,
`evaluation/sae/` is intentionally the canonical runtime location but is not
tracked by the current repository's Git metadata.

Evaluation scripts must not call `Path(__file__).resolve()` to infer the
current repository root, because resolving the symlink changes the path to the
external physical tree. They use the lexical path instead:

```python
SCRIPT_DIR = Path(__file__).absolute().parent
EVALUATION_DIR = SCRIPT_DIR.parent
REPO_ROOT = EVALUATION_DIR.parent
```

This contract assumes evaluation modules are launched through the current
repository path, as the shell launchers already do after changing to
`REPO_DIR`.

For the existing standalone plotting and evaluation scripts, generated PNG and
CSV defaults continue to target `EVALUATION_DIR`, not the new source-code
subdirectory. Existing generated results remain in place.

`eval_sae_forecast_fidelity.py` currently imports the shared sibling module
`evaluation/rmse_test_style.py`. After the move it adds `EVALUATION_DIR`, not
`SCRIPT_DIR`, to `sys.path` before importing that module.

## Tests and Validation

The migration is verified without starting a full cache build, SAE training
run, or forecast.

### Structure checks

- The six SAE Python workflow files are absent from `scripts/`.
- The five shell launchers remain in `scripts/`.
- Training and evaluation Python files exist in their approved locations.
- All six configs exist under `configs/sae/` and not at their former paths.
- Existing PNG, CSV, cache, model, and forecast products are unchanged.

### Static checks

- Compile every moved Python file with `py_compile`.
- Parse all five SAE shell launchers with `bash -n`.
- Search live code, tests, and operational documentation for stale module and
  config references. Historical specifications and plans are excluded from
  this failure condition.

### Hydra checks

Compose all six nested configs:

```text
sae/sae_cache
sae/sae_train
sae/sae_atlas
sae/sae_spectrum
sae/sae_spatial_maps
sae/forecast_sae
```

Assertions verify that the original fields remain at the root, shared groups
resolve successfully, and critical interpolations such as `cache_dir`,
`dict_dir`, `sae_path`, and `out_dir` retain their values.

### Entrypoint checks

Run `--help` for all six moved workflow modules. These smoke tests validate
imports and Hydra loading without executing the expensive workflow.

### Regression tests

Update and run the existing temporal-spectrum, spatial-map, and Flow migration
tests with the new module/config paths. Add focused migration regressions for
the target layout and nested Hydra configs, then run the full test suite.

### Symlink checks

- Import `evaluation.sae.*` from the current repository root.
- Verify evaluation path derivation identifies the current repository root.
- Verify existing standalone scripts retain `evaluation/` as their default
  output directory.
- Report clearly that files under `evaluation/sae/` are external to this Git
  worktree even though they are part of the runtime migration.

## Non-goals

- No SAE algorithm, ranking definition, plotting style, or forecast behavior
  changes.
- No compatibility wrappers remain under the old Python paths.
- No shell launcher is moved.
- No generated artifact is reorganized.
- No expensive cache, training, or forecast job is launched as validation.
