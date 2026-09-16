# Flow Framework Migration Design

## Context

MyModel was generated from the legacy monolithic `surrogate-template`. It
currently vendors generic framework code under `MyModel/data`,
`MyModel/forecast`, `MyModel/pipelines`, and the base classes in
`MyModel/modules`. The new Flow-ESM layout provides that code through the
`flow-core`, `flow-train`, and `flow-forecast` repositories while the project
retains only model-specific networks, modules, configuration, interpretation,
and compatibility code.

The migration starts from `my-dev` commit
`498269edbff4e8ebdc046191e6a76eecf3987f4e` and is developed on
`migrate-to-flow-framework` in the independent clone
`/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel-flow-framework`.
The existing `MyModel` checkout must remain unchanged.

## Goals

- Replace vendored generic framework implementations with pinned
  `flow-core`, `flow-train`, and `flow-forecast` Git submodules.
- Translate every project-owned data, processing, training, inference, SAE,
  and configuration extension to the new Flow APIs.
- Preserve deterministic and flow-model training semantics, including data
  split paths, batch construction, DDP replicated sampling, optimizer betas,
  schedulers, EMA behavior, and checkpoint compatibility.
- Preserve deterministic and ensemble forecast semantics, including
  training-run config resolution, trusted local checkpoints, restart behavior,
  output schema, and project launchers.
- Keep the external `evaluation` source tree intact and maintain compatibility
  with its existing imports and `forecast_module` overrides.
- Keep `MyModel/interpret` behavior intact and migrate the surrounding SAE
  cache and forecast workflows.
- Run project and framework tests, compare against the recorded pre-migration
  baseline, and report remaining failures and coverage gaps honestly.

## Non-goals

- Do not add `flow-assimilate`; this project currently has no assimilation
  workflow.
- Do not delete, move, edit, or commit the external `evaluation` source tree.
- Do not change network architectures, model tensor layouts, loss formulas,
  trained checkpoint values, or forecast scientific definitions.
- Do not attempt to raise project coverage to 100% as part of the structural
  migration. Missing tests will be itemized as follow-up work.
- Do not merge into the default branch. The user performs that merge after
  reviewing the completed migration.

## Isolation and Repository Layout

The migration uses a full clone instead of a Git worktree so the original
checkout's files and Git metadata are not changed. The new clone uses the
requested `migrate-to-flow-framework` branch.

The migrated repository contains these pinned submodules:

- `flow-core`: preprocessing, postprocessing, inference abstractions, shared
  inference IO, environment, validation, and checkpoint helpers.
- `flow-train`: dataset, base training module, and training CLI.
- `flow-forecast`: forecast model, forecast IO, runner, restart handling, and
  forecast CLI.

An isolated `.venv` in the new clone is created from the existing MyModel
Python with system site packages enabled. Editable installations of the three
submodules and migrated project are confined to this virtual environment.

The tracked `data` symlink continues to point to the existing external model
data directory. A local, untracked `evaluation` symlink points to the existing
external evaluation directory. Neither target is copied or modified.

## Migration Strategy

Use the official `flow-template/migrate.py` only for deterministic structural
work, with automatic source rewriting disabled. Before its deletion phase,
project-owned files inside vendored directories are identified and represented
by failing characterization tests. After the structural migration, those
features are restored as project-owned adapters. Import and Hydra target
changes are applied manually so `.worktrees` and external evaluation sources
cannot be rewritten accidentally.

The legacy generic implementations are then removed. Lightweight compatibility
packages may retain the old namespace, but they only re-export new Flow APIs or
project adapters; they do not duplicate framework implementations.

## Project-Owned Data Behavior

The current `TrainDataModule` contains behavior that is absent from the new
framework implementation:

- explicit `train_path`, `val_path`, `test_path`, and `stats_path` fields;
- stored time units and calendar metadata;
- replicated DDP sampling for ensemble CRPS training;
- `drop_last=False` training batches.

A project data-module adapter retains those behaviors while using
`flow_train.data.TrainDataset` for generic Zarr sample loading. New project
configs target the adapter directly. A minimal `MyModel.data` compatibility
export preserves historical Hydra configs that target
`MyModel.data.TrainDataModule`.

CRPS experiment configs explicitly enable replicated batches and disable
Lightning's automatic distributed sampler. Ordinary deterministic and flow
training keep replicated batches disabled.

## Processing Modules

The generic legacy pipelines are replaced with `flow_core.pre_processing` and
`flow_core.post_processing`.

`SingleStateSelectionNormalization` and `SingleStateResidualPrediction` are
project-owned and therefore move out of the vendored pipeline implementation
into a project module. They inherit Flow's `PreModule` and `PostModule` while
retaining the existing channel extraction, statistics broadcasting, residual
encoding, and residual decoding formulas.

A minimal `MyModel.pipelines` compatibility export provides Flow's pipeline
classes plus these two project classes so historical run configs remain
loadable. New configs use the canonical Flow or project-module targets.

## Training Modules

Project training modules inherit `flow_train.TrainingModule`. Network forward
paths, losses, latitude weighting, flow matching, CRPS calculations, and EMA
behavior remain project code.

The Flow base currently hard-codes AdamW betas. Project classes that require
configurable betas retain their existing optimizer implementations and store
their configured betas locally. Classes whose configured betas equal the Flow
default stop forwarding the unsupported argument. Tests assert optimizer
parameter groups, betas, scheduler structure, and state-dict compatibility.

The general training path uses the Flow training CLI. Project-specific CRPS
sampler behavior is expressed through the data and trainer configuration so a
forked copy of the framework CLI is unnecessary. Existing submit and tmux
launchers are updated to invoke the installed Flow command from the isolated
environment.

## Inference and Forecast Configuration

Project forecast classes retain their public `*ForecastModule` names but
inherit `flow_core.inference.InferenceModule`. Keeping project class names
preserves historical `_target_` values and checkpoint state-dict keys.

The project-owned training-run resolver is retained in a project module. It
continues to load saved Hydra configs, infer the forecast class from the
training class, apply runtime overrides, and select the default checkpoint.
It accepts both legacy `forecast_module` and new `inference_module` nodes and
always supplies `inference_module` before calling Flow.

A thin project forecast entry point resolves the project config and then
delegates execution to `flow_forecast`. It also preserves writing the resolved
config beside Hydra outputs. A trusted-checkpoint entry point retains the
existing opt-in `weights_only=False` behavior only for local `.ckpt` files.

New configs expose `inference_module` as the canonical Flow key while keeping a
legacy `forecast_module` alias where required by external scripts. Launchers
are updated to use canonical overrides. The compatibility layer translates old
overrides before framework instantiation.

## Evaluation Compatibility

The `evaluation` path is an untracked symbolic link to
`/net/libre/camelot/chaopeng.ji/MyModel/evaluation`. The migration neither
removes nor edits that link target.

Existing evaluation programs import `MyModel.forecast.training_config`,
`MyModel.forecast.checkpoint`, and `MyModel.forecast.forecast_model`, and some
emit `forecast_module.*` command-line overrides. A lightweight
`MyModel.forecast` compatibility package forwards those imports to the project
resolver or Flow implementation and translates legacy config keys. This keeps
the external source usable without mutating it.

The 27 local tests that depend on `evaluation` are copied into the isolated
clone for validation but remain ignored and untracked. Their results are
reported separately from the reproducible tracked suite.

## Interpretability and SAE

`MyModel/interpret` contains no direct import of the vendored framework and is
retained unchanged unless a test exposes a migration compatibility issue.

The surrounding workflows are migrated:

- activation caching uses Flow checkpoint preparation and the project config
  resolver;
- SAE forecast substitution uses Flow environment, IO, runner, restart, and
  checkpoint APIs;
- SAE configs receive the same legacy/new inference-node compatibility;
- tmux launchers invoke the migrated project forecast entry point.

An identity-substitution forecast must match the corresponding ordinary
deterministic forecast within the established numerical tolerance.

## Tests and Version Control

The broad `/tests/` ignore rule is removed. Fourteen currently ignored,
self-contained project tests are added to version control. The 27 tests that
depend on the external evaluation tree remain explicitly ignored. The
evaluation source itself remains untouched.

Framework-owned legacy tests are audited before removal. Tests already owned by
the new submodules are run from those submodules rather than maintained as
stale duplicate copies. Any project-specific assertion embedded in a legacy
framework test is moved into a focused project test before the duplicate is
removed.

Implementation follows red-green-refactor cycles:

1. Add characterization tests for project adapters and legacy config
   compatibility and verify they fail against the unadapted Flow layout.
2. Implement the smallest adapter or rewrite needed for each test.
3. Run focused tests after every migration unit.
4. Run the full tracked project suite.
5. Run all three framework submodule suites through `flow-test`.
6. Run the 27 local evaluation-dependent tests separately.
7. Run configuration composition for every train and forecast experiment.
8. Run checkpoint-load, one-step deterministic prediction, short rollout, and
   SAE identity smoke tests when their external artifacts are available.

The recorded legacy baseline is 745 passed and 49 failed with 65.74% coverage.
Migration acceptance is based on no migration-related failures, not on hiding
pre-existing failures. If obsolete legacy framework tests account for a prior
failure, the report maps that test to the corresponding passing Flow submodule
test rather than counting deletion alone as a fix.

## Error Handling and Rollback

Every destructive structural step occurs only in the independent clone and is
committed in reviewable units. The original checkout and external evaluation
tree remain the rollback source. Submodules are pinned to exact commits so the
migration can be reproduced. A failed adapter or framework update can be
reverted without affecting the original project.

Compatibility failures are surfaced early through config composition and
checkpoint-loading tests. Missing external data or checkpoints are reported as
unverified smoke tests rather than treated as passing.

## Acceptance Criteria

- The migration branch is based on `my-dev@498269e` in the independent clone.
- The repository pins `flow-core`, `flow-train`, and `flow-forecast` and no
  longer vendors their generic implementations.
- All project-owned modules use Flow base classes or explicit project adapters.
- Deterministic training configs instantiate with unchanged scientific and
  optimizer settings.
- Existing deterministic checkpoints load for ordinary and EMA inference.
- Forecast configs support historical training runs and current launchers.
- `MyModel/interpret`, SAE caching, and SAE substitution pass focused tests.
- External evaluation source remains untouched and its local tests are run
  separately.
- The tracked project suite and framework suites are run in full, with exact
  pass/fail counts and coverage included in the migration report.
- Remaining work, including tests required to reach 100% branch coverage, is
  itemized.
- No merge is performed. After user approval, the user is asked to merge the
  migration branch into the repository's default branch and may then delete
  migration/template-update branches.
