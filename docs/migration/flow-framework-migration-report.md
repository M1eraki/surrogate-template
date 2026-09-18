# Flow framework migration report

Date: 2026-09-16

## Outcome

The project is migratable to the Flow framework. The migration is implemented
in the separate clone
`/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel-flow-framework`
on branch `migrate-to-flow-framework`. The original
`/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel` checkout remains
on commit `498269edbff4e8ebdc046191e6a76eecf3987f4e` and was not modified.

The migrated project pins:

- `flow-core`: `655ddf38f6066e509b771db51436dbd0724ec2cd`
- `flow-train`: `5401783c1fcee5819fc0fdd90405b252eff4d04d`
- `flow-forecast`: `ffe98842e8675909b17fe826ad837057b101eec4`

`flow-assimilate` was not added because the project has no assimilation
workflow.

## Main changes

- Replaced legacy generic dataset, pipeline, training-module, inference, and
  forecast-runner implementations with the three Flow submodules.
- Preserved project-owned behavior in `MyModel.modules.data_module`,
  `single_state_processing`, residual/CRPS modules, tensor utilities, all
  network architectures, and compatibility exports.
- Preserved configured AdamW `betas`, replicated distributed sampling,
  explicit train/validation/test paths, residual targets, and full-field
  deterministic/flow forecast behavior.
- Renamed the canonical forecast config group from `forecast_module` to
  `inference_module`. The resolver still accepts historical
  `forecast_module.*` overrides so saved launch commands remain usable.
- Added `flow-train`, `mymodel-forecast`, and
  `mymodel-forecast-trusted` entry points. The trusted entry point limits
  `weights_only=False` to local `.ckpt` files.
- Migrated activation caching and SAE-substituted forecasting to Flow
  checkpoint, environment, runner, and `inference_module` APIs. All
  `MyModel/interpret` source was preserved.
- Updated tmux, submission, and Jean Zay launchers to the Flow commands.
- Removed 15 duplicated legacy-template tests after moving project-specific
  assertions to `tests/test_flow_migration.py`. Generic behavior is now tested
  by the Flow submodules.
- Fixed the generated `flow-test` runner to execute each top-level `tests`
  package in an isolated pytest process.
- Removed the last stale standalone Flow bilinear config. The corresponding
  implementation and experiment configs had already been removed before this
  migration. This does not remove the U-Net bilinear decoder option.
- Updated installation, command, API, and migration documentation.

## Compatibility and behavior impact

No intentional change was made to the current deterministic model's network
math, state ordering, normalization, residual prediction, loss, optimizer, or
forecast iteration. Existing training-run configs and checkpoints are resolved
through the compatibility layer. Flow and SAE project modules keep their
project-specific logic while inheriting the new framework bases.

This statement is supported by config, module, forward, optimizer, checkpoint,
SAE, and forecast tests. A new full GPU training job or destructive rewrite of
an existing forecast store was deliberately not launched during migration.

## Verification

### Project suite

`python -m pytest -q`:

- 248 tests passed.
- No behavioral failures.
- Branch coverage: 57.99%.
- Exit status is non-zero only because the existing 100% coverage gate remains
  enabled.

The most important coverage gaps are the GeoArches modules/networks, flow
training modules, forecast config error branches, data-module edge cases, and
CLI/compatibility wrappers.

### Flow suites

`flow-test` completed successfully and continued across all four isolated
suites:

- project: 248 passed, 57.99% branch coverage
- `flow-core`: 287 passed, 100% coverage
- `flow-forecast`: 252 passed, 100% coverage
- `flow-train`: 102 passed, 100% coverage

Total: 889 passed.

### Configuration and entry points

- `flow-train experiments=same_arch_det_train --help`: passed
- `mymodel-forecast --help`: passed
- `mymodel-forecast-trusted --help`: passed
- `python -m MyModel.interpret.cache_activations --help`: passed
- `python -m evaluation.sae.forecast_sae --help`: passed
- all tracked shell launchers pass `bash -n`
- all 10 forecast experiment YAML files compose
- 4 self-contained forecast configs resolve fully:
  `geoarches_det_forecast`, `same_arch_det_crps_forecast`,
  `same_arch_det_forecast`, and `same_arch_det_forecast_unet`
- 6 configs compose but require their training-run artifact to supply data,
  network, and pipeline nodes: branch deterministic/flow, longitude-circular,
  longitude-RoPE/latitude-PE, flow, and flow U-Net forecasts

### Local evaluation tests

The following 27 ignored tests remain local and are excluded from default
pytest discovery. They can be run explicitly with
`pytest -q -o addopts='' --no-cov <paths>`:

1. `test_build_laf_lime_perturbations.py`
2. `test_build_laf_perturbations_for_blocking_events.py`
3. `test_det_crps_ens4_ensemble_metrics_config.py`
4. `test_det_crps_forecast_evaluation_config.py`
5. `test_estimate_importance_flow003.py`
6. `test_group_shap_flow_ensemble_binx.py`
7. `test_group_shap_flow_ensemble_binx_uncertainty.py`
8. `test_identify_ural_blocking_binx.py`
9. `test_lime_variable_grouping.py`
10. `test_lime_z500_fullfield_common.py`
11. `test_lime_z500_fullfield_fit.py`
12. `test_lime_z500_fullfield_forecasts.py`
13. `test_lime_z500_fullfield_viz.py`
14. `test_lon_rope_forecast_evaluation_config.py`
15. `test_plot_continuous_mask_lime_binx_events_summary.py`
16. `test_plot_flow_forecast_003_ens10_ensemble_metrics.py`
17. `test_plot_group_shap_flow_ensemble_binx.py`
18. `test_plot_group_shap_flow_ensemble_binx_all_2020.py`
19. `test_plot_importance_flow003.py`
20. `test_plot_lime_official_binx_events_summary.py`
21. `test_plot_lime_official_binx_fit_scatter.py`
22. `test_plot_lime_official_binx_single_event.py`
23. `test_plot_ural_blocking_event_binx_forecasts.py`
24. `test_run_continuous_mask_lime_binx_single_member.py`
25. `test_run_group_shap_flow_ensemble_binx_all_2020.py`
26. `test_run_group_shap_flow_ensemble_binx_uncertainty.py`
27. `test_run_lime_official_binx_single_event.py`

Result: 175 passed and 6 failed. The failures are outside the framework
migration:

- one deterministic-CRPS plotting source-order expectation
- two LIME ensemble defaults expecting two members while the external source
  currently defaults to one
- three grouped-SHAP plotting tests expecting missing
  `DEFAULT_FIGURE_DPI`/`DEFAULT_INPUT_GLOB` compatibility constants

`evaluation` remains an untouched symlink to
`/net/libre/camelot/chaopeng.ji/MyModel/evaluation`.

## Remaining work

1. Add automated unit and integration tests until project branch coverage
   reaches the configured 100% gate. Prioritize low-coverage training and
   GeoArches paths before cosmetic compatibility wrappers.
2. Reconcile the six local evaluation failures by deciding whether the local
   tests or the external `evaluation` checkout represents the desired current
   behavior. Do this outside the framework migration branch.
3. Submit a non-destructive scheduler smoke job using a new output directory:
   one deterministic training batch/checkpoint resume and one short
   deterministic forecast. Compare its first-step tensor and forecast store
   against the original checkout before a production run.
4. Add CI that initializes pinned submodules and runs `flow-test`, plus a
   separate optional job for the local evaluation suite when its external
   prerequisites are available.
5. Re-save trusted legacy checkpoints in the safe weights-only format when
   practical, then retire `mymodel-forecast-trusted`.

After review and acceptance, merge `migrate-to-flow-framework` into the
repository's default branch. Only after a successful merge should the migration
branch and any obsolete surrogate-template update branch be deleted.
