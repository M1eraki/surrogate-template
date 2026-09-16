# MyModel 100% Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reach 100% line and branch coverage for the active MyModel implementation while retaining, but excluding, the independent GeoArches architecture and external evaluation checkout from the main gate.

**Architecture:** Keep `pytest-cov` focused on `MyModel`, add two explicit GeoArches omit patterns, and close coverage gaps with deterministic CPU unit tests organized by responsibility. Test upstream Flow packages independently so their 100% results cannot mask MyModel gaps; do not change model mathematics to satisfy coverage.

**Tech Stack:** Python 3.12, pytest, pytest-cov/coverage.py, PyTorch, Lightning, Hydra/OmegaConf, NumPy, Zarr.

---

## Working rules

- Run commands from `/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel` in the `MyModel` conda environment.
- Use `/tmp/mymodel-strict.coverage` instead of the repository `.coverage` file.
- Keep the 27 evaluation tests ignored by the default suite.
- Do not delete or rewrite GeoArches.
- Do not add broad `pragma: no cover` markers.
- A test may monkeypatch I/O, distributed state, logging, and random-number generation; it must not mock the unit whose behavior it asserts.
- If a new test reveals incorrect production behavior, stop that task, record the failing test, and review the behavior change before modifying implementation code.
- Commit after every task that leaves the focused tests passing.

## File map

**Configuration**

- Modify: `pyproject.toml` — define the approved GeoArches coverage exclusion.

**Compatibility and forecast tests**

- Create: `tests/test_testing_entrypoint.py`
- Create: `tests/test_forecast_compatibility_helpers.py`
- Modify: `tests/test_forecast_training_config.py`
- Modify: `tests/test_same_arch_flow_forecast_full_field.py`
- Modify: `tests/test_same_arch_det_crps.py`

**Processing and training tests**

- Modify: `tests/test_data_module.py`
- Modify: `tests/test_single_state_residual.py`
- Modify: `tests/test_same_arch_flow_utils.py`
- Create: `tests/test_same_arch_flow_train_module.py`
- Create: `tests/test_same_arch_flow_crps_train_module.py`

**Network tests**

- Modify: `tests/test_branch_fusion_transformer.py`
- Modify: `tests/test_factorised_rope_transformer.py`
- Modify: `tests/test_lon_rope_lat_pe_transformer.py`
- Modify: `tests/test_longitude_circular_padding.py`
- Modify: `tests/test_same_arch_unet_transformer.py`
- Create: `tests/test_transformer_core_coverage.py`

**Documentation**

- Modify: `docs/migration/flow-framework-migration-report.md` — record the final strict scope and verified result.

### Task 1: Establish the approved coverage boundary

**Files:**

- Modify: `pyproject.toml:59-60`
- Create: `tests/test_coverage_scope.py`

- [ ] **Step 1: Add a test that locks the exact omit list**

Create `tests/test_coverage_scope.py` with a TOML-level assertion. The test must assert equality, not a subset, so future unrelated exclusions require review:

```python
from pathlib import Path
import tomllib


def test_main_coverage_excludes_only_geoarches() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)

    assert config["tool"]["coverage"]["run"]["omit"] == [
        "MyModel/modules/geoarches_*.py",
        "MyModel/networks/geoarches_*.py",
    ]
```

- [ ] **Step 2: Run the new test and confirm the missing configuration**

Run:

```bash
python -m pytest -q -o addopts='' --no-cov tests/test_coverage_scope.py
```

Expected: FAIL with `KeyError: 'omit'`.

- [ ] **Step 3: Add the approved omit patterns**

Change the coverage section to:

```toml
[tool.coverage.run]
branch = true
omit = [
    "MyModel/modules/geoarches_*.py",
    "MyModel/networks/geoarches_*.py",
]
```

- [ ] **Step 4: Verify the scope and baseline**

Run:

```bash
python -m pytest -q -o addopts='' --no-cov tests/test_coverage_scope.py
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m pytest -q
```

Expected: scope test PASS; all 249 project tests PASS; strict command fails only on coverage with a baseline near 68%.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml tests/test_coverage_scope.py
git commit -m "test: scope coverage to active MyModel architectures"
```

### Task 2: Cover the test runner and compatibility helpers

**Files:**

- Create: `tests/test_testing_entrypoint.py`
- Create: `tests/test_forecast_compatibility_helpers.py`
- Test: `MyModel/_testing.py`
- Test: `MyModel/forecast/output.py`
- Test: `MyModel/forecast/validation.py`
- Test: `MyModel/pipelines/utils.py`

- [ ] **Step 1: Add complete test-runner branch tests**

Implement these exact tests in `tests/test_testing_entrypoint.py`:

- `test_project_root_is_package_parent`
- `test_discover_targets_without_project_tests`
- `test_discover_targets_orders_only_valid_flow_submodules`
- `test_build_command_sets_package_and_zero_gate`
- `test_main_returns_one_when_no_targets`
- `test_main_returns_last_nonzero_suite_code`
- `test_main_returns_zero_when_all_suites_pass`

Use real temporary directories for discovery. For `main`, replace `subprocess.run` with a function returning `SimpleNamespace(returncode=code)` from an iterator such as `iter([0, 3, 0])`. Assert all suites are still invoked and the final result is nonzero.

- [ ] **Step 2: Add compatibility-helper tests**

Implement these exact tests in `tests/test_forecast_compatibility_helpers.py`:

- `test_zarr_region_write_delegates_to_basic_selection`
- `test_create_output_store_forwards_every_builder_argument`
- `test_validate_output_store_uses_store_as_data_path`
- `test_pipeline_utils_exports_flow_pipeline_classes`

For the Zarr helper, use a `MagicMock` and assert:

```python
array.set_basic_selection.assert_called_once_with(
    (slice(0, 1), slice(1, 3)),
    data,
)
```

For validation wrappers, replace `MyModel.forecast.validation.ForecastStoreBuilder` with a recording fake class and assert `create_store(recreate=False)` and `validate_store()` are called exactly once.

- [ ] **Step 3: Run focused tests**

```bash
python -m pytest -q -o addopts='' --no-cov \
  tests/test_testing_entrypoint.py \
  tests/test_forecast_compatibility_helpers.py
```

Expected: all new tests PASS without real Zarr or forecast-store I/O.

- [ ] **Step 4: Confirm the six target files are 100%**

```bash
COVERAGE_FILE=/tmp/task2.coverage python -m pytest -q -o addopts='' \
  tests/test_testing_entrypoint.py \
  tests/test_forecast_compatibility_helpers.py \
  --cov=MyModel._testing \
  --cov=MyModel.forecast.output \
  --cov=MyModel.forecast.validation \
  --cov=MyModel.pipelines.utils \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: TOTAL 100%, with no missing or partial branches.

- [ ] **Step 5: Commit**

```bash
git add tests/test_testing_entrypoint.py tests/test_forecast_compatibility_helpers.py
git commit -m "test: cover Flow compatibility entrypoints"
```

### Task 3: Complete forecast configuration and CLI coverage

**Files:**

- Modify: `tests/test_forecast_training_config.py`
- Create: `tests/test_forecast_cli.py`
- Test: `MyModel/forecast_config.py`
- Test: `MyModel/forecast_cli.py`
- Test: `MyModel/trusted_forecast_cli.py`

- [ ] **Step 1: Add forecast resolver branch cases**

Extend `tests/test_forecast_training_config.py` with parameterized tests for
these exact cases and names:

- `test_clone_node_handles_none_dictconfig_and_plain_values`
- `test_synchronize_aliases_accepts_only_inference_module`
- `test_synchronize_aliases_accepts_only_legacy_forecast_module`
- `test_find_training_config_prefers_hydra_directory`
- `test_find_training_config_accepts_direct_yaml_path`
- `test_resolve_training_config_rejects_missing_path`
- `test_infer_forecast_target_replaces_train_suffix`
- `test_infer_forecast_target_rejects_unimportable_target`
- `test_build_forecast_module_drops_training_only_keys`
- `test_default_checkpoint_prefers_best_then_last`
- `test_checkpoint_replacement_rules_cover_null_default_and_explicit`
- `test_resolver_preserves_runtime_forecast_overrides`
- `test_resolver_rejects_incomplete_config_without_training_artifact`

Use `OmegaConf.create` objects and the existing `_write_training_config` helper. Every error test must match a stable message fragment with `pytest.raises`.

- [ ] **Step 2: Add normal and trusted CLI tests**

Create `tests/test_forecast_cli.py` with these exact tests:

- `test_write_resolved_config_is_noop_without_hydra`
- `test_write_resolved_config_creates_hydra_yaml`
- `test_normal_launch_resolves_writes_then_delegates`
- `test_is_local_checkpoint_accepts_only_local_ckpt_paths`
- `test_trusted_torch_load_forces_false_only_for_local_ckpt`
- `test_trusted_context_restores_torch_load_after_success`
- `test_trusted_context_restores_torch_load_after_exception`
- `test_trusted_launch_wraps_normal_launch`

For Hydra output, monkeypatch `HydraConfig.initialized` to return `True` and `HydraConfig.get` to return `SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path)))`. Read `tmp_path / "hydra/resolved_config.yaml"` and assert it contains the resolved marker.

- [ ] **Step 3: Run focused behavior tests**

```bash
python -m pytest -q -o addopts='' --no-cov \
  tests/test_forecast_training_config.py \
  tests/test_forecast_cli.py
```

Expected: all tests PASS and no real forecast is launched.

- [ ] **Step 4: Run strict focused coverage**

```bash
COVERAGE_FILE=/tmp/task3.coverage python -m pytest -q -o addopts='' \
  tests/test_forecast_training_config.py tests/test_forecast_cli.py \
  --cov=MyModel.forecast_config \
  --cov=MyModel.forecast_cli \
  --cov=MyModel.trusted_forecast_cli \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: all three modules report 100%. Add parameter rows only for any concrete missing branch printed by this command; do not exclude it.

- [ ] **Step 5: Commit**

```bash
git add tests/test_forecast_training_config.py tests/test_forecast_cli.py
git commit -m "test: cover forecast resolution and CLI branches"
```

### Task 4: Complete project-owned forecast-module coverage

**Files:**

- Modify: `tests/test_same_arch_flow_forecast_full_field.py`
- Modify: `tests/test_same_arch_det_crps.py`
- Test: `MyModel/modules/same_arch_flow_forecast_module.py`
- Test: `MyModel/modules/same_arch_det_crps_forecast_module.py`

- [ ] **Step 1: Add Flow forecast validation and integration tests**

Extend `tests/test_same_arch_flow_forecast_full_field.py` with these exact
tests:

- `test_flow_forecast_rejects_nonpositive_integration_steps`
- `test_flow_forecast_rejects_nonpositive_noise_variance`
- `test_flow_forecast_rejects_stats_channel_mismatch`
- `test_flow_forecast_rejects_network_input_mismatch`
- `test_flow_forecast_rejects_network_output_mismatch`
- `test_flow_forecast_requires_truth_key`
- `test_flow_forecast_requires_six_dimensions`
- `test_flow_forecast_rejects_empty_time_axis`
- `test_flow_forecast_normalizes_and_denormalizes_channels`
- `test_flow_forecast_euler_loop_calls_network_for_each_step`

The Euler-loop fake network records `pseudo_time`; for `integration_steps=2`, assert values `[0.0, 0.5]`, two calls, concatenated input width `2 * condition_channels`, and output shape `(B, 1, V, L, X, Y)`.

- [ ] **Step 2: Add deterministic CRPS forecast error cases**

Extend `tests/test_same_arch_det_crps.py` with
`test_det_crps_forecast_requires_state_key` and
`test_det_crps_forecast_preserves_unselected_state_slots`.

The second test fills an unselected surface level with `9.0` and asserts it is unchanged after forecast reconstruction.

- [ ] **Step 3: Verify behavior and focused coverage**

```bash
python -m pytest -q -o addopts='' --no-cov \
  tests/test_same_arch_flow_forecast_full_field.py \
  tests/test_same_arch_det_crps.py

COVERAGE_FILE=/tmp/task4.coverage python -m pytest -q -o addopts='' \
  tests/test_same_arch_flow_forecast_full_field.py \
  tests/test_same_arch_det_crps.py \
  --cov=MyModel.modules.same_arch_flow_forecast_module \
  --cov=MyModel.modules.same_arch_det_crps_forecast_module \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: both modules 100%; all tests CPU-only.

- [ ] **Step 4: Commit**

```bash
git add tests/test_same_arch_flow_forecast_full_field.py tests/test_same_arch_det_crps.py
git commit -m "test: cover project forecast adapters"
```

### Task 5: Cover flow utilities and state processing

**Files:**

- Modify: `tests/test_same_arch_flow_utils.py`
- Modify: `tests/test_single_state_residual.py`
- Test: `MyModel/modules/same_arch_flow_utils.py`
- Test: `MyModel/modules/single_state_processing.py`
- Test: `MyModel/modules/single_state_residual.py`

- [ ] **Step 1: Expand utility edge cases**

Add tests for raw and nested state dictionaries, absent stat keys, scalar/1-D/4-D broadcast statistics, invalid truth rank, invalid channel rank, insufficient variable/level dimensions, channel-count mismatch, untouched template positions, deterministic uniform-time bounds, and seeded random uniform time. Include the exact names `test_load_stats_accepts_nested_state_dict`, `test_broadcast_stats_rejects_incompatible_width`, `test_flatten_truth_rejects_wrong_rank`, `test_channels_to_truth_rejects_wrong_channel_count`, and `test_sample_uniform_time_uses_generator`.

- [ ] **Step 2: Expand preprocessing/postprocessing tests**

Add cases for stats loaded from path versus inline values, dict/list/tensor resolution, 1-D and 4-D buffer preparation, duplicate/negative/out-of-range indices, single-time versus multi-time input, inferred and explicit level counts, incompatible prediction widths, and preservation of unselected slots.

- [ ] **Step 3: Expand residual training tests**

Use a zero network and `MagicMock` logger to cover latitude weights from tensor/path, invalid latitude length, `loss_pow` 1 and 2, level/surface split metrics, absent split indices, optimizer warmup/no-warmup, EMA on/off, and residual forecast missing-key behavior.

- [ ] **Step 4: Verify the three modules independently**

```bash
COVERAGE_FILE=/tmp/task5.coverage python -m pytest -q -o addopts='' \
  tests/test_same_arch_flow_utils.py tests/test_single_state_residual.py \
  --cov=MyModel.modules.same_arch_flow_utils \
  --cov=MyModel.modules.single_state_processing \
  --cov=MyModel.modules.single_state_residual \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: all three modules 100% with no missing branches.

- [ ] **Step 5: Commit**

```bash
git add tests/test_same_arch_flow_utils.py tests/test_single_state_residual.py
git commit -m "test: cover state processing and flow utilities"
```

### Task 6: Cover the project data adapter and replicated sampler

**Files:**

- Modify: `tests/test_data_module.py`
- Test: `MyModel/modules/data_module.py`

- [ ] **Step 1: Add sampler branch tests**

Create parameterized tests covering explicit `num_replicas/rank`, distributed initialized/uninitialized, invalid replica/rank/sample counts, shuffle on/off, `drop_last` on/off, padding/truncation, deterministic epoch behavior, `set_epoch`, and `__len__`.

Use a ten-element `TensorDataset` and monkeypatch only `torch.distributed.is_available`, `is_initialized`, `get_world_size`, and `get_rank`. Assert concrete index lists for non-shuffled cases and equal/different sequences for equal/different epochs.

- [ ] **Step 2: Add data-module construction and sampler-selection cases**

Cover explicit train/validation/test paths, relative-path fallback, replicated sampler enabled/disabled, CUDA pin-memory behavior, setup stages `fit`, `validate`, `test`, `predict`, and dataloader calls before setup.

- [ ] **Step 3: Run strict module coverage**

```bash
COVERAGE_FILE=/tmp/task6.coverage python -m pytest -q -o addopts='' \
  tests/test_data_module.py \
  --cov=MyModel.modules.data_module \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: module 100%; tests use only temporary synthetic stores.

- [ ] **Step 4: Commit**

```bash
git add tests/test_data_module.py
git commit -m "test: cover MyModel data adapter branches"
```

### Task 7: Complete deterministic CRPS training coverage

**Files:**

- Modify: `tests/test_same_arch_det_crps.py`
- Test: `MyModel/modules/same_arch_det_crps_train_module.py`

- [ ] **Step 1: Cover checkpoint-state selection and tokenizer adaptation**

Add parameterized tests for compiled prefixes, top-level and nested state dictionaries, model/network prefixes, unmatched keys, invalid tokenizer ranks/shapes, `noise_init` values `zero`, `copy`, and invalid strings, plus preservation of condition and auxiliary channels.

- [ ] **Step 2: Cover constructor and checkpoint loading paths**

Use temporary checkpoints and fake networks to cover no warm-start path, existing/missing checkpoint, strict/non-strict loads, unexpected/missing keys, compatible and adapted tokenizer weights, and invalid ensemble counts.

- [ ] **Step 3: Cover distributed ensemble and CRPS paths**

Monkeypatch `torch.distributed` for world size one and two, cover local ensemble sizing, no-op gather, all-gather concatenation, latitude-weight broadcasting, fair-CRPS computation, and auxiliary-loss logging with and without level/surface variables.

- [ ] **Step 4: Cover optimizer lifecycle**

Test AdamW betas/weight decay, zero and nonzero warmup, cosine schedule boundaries, EMA disabled/enabled, and `on_train_end` restoring the EMA weights.

- [ ] **Step 5: Verify strict module coverage**

```bash
COVERAGE_FILE=/tmp/task7.coverage python -m pytest -q -o addopts='' \
  tests/test_same_arch_det_crps.py \
  --cov=MyModel.modules.same_arch_det_crps_train_module \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: deterministic CRPS training module 100%.

- [ ] **Step 6: Commit**

```bash
git add tests/test_same_arch_det_crps.py
git commit -m "test: cover deterministic CRPS training"
```

### Task 8: Cover flow training

**Files:**

- Create: `tests/test_same_arch_flow_train_module.py`
- Test: `MyModel/modules/same_arch_flow_train_module.py`

- [ ] **Step 1: Build local fake network and synthetic batch helpers**

Define a trainable fake network with `n_input=10`, `n_output=5`, a scalar parameter, recorded inputs, and a forward method returning a tensor shaped like the first five input channels. Save five-channel `in_mean`, `in_std`, `res_mean`, and `res_std` tensors in `tmp_path`.

- [ ] **Step 2: Cover constructor validation and tensor construction**

Add tests for invalid stats width, invalid network input/output widths, input/residual normalization, truth-window length validation, flattened condition/target shapes, forced time/noise values, and exact flow interpolation/velocity targets.

- [ ] **Step 3: Cover losses and optimizer schedules**

Test L1/L2 flow loss, training and validation prefixes, logger calls, EMA paths, AdamW fields, warmup boundaries, cosine decay midpoint/end, and `on_train_end`.

- [ ] **Step 4: Verify strict module coverage**

```bash
COVERAGE_FILE=/tmp/task8.coverage python -m pytest -q -o addopts='' \
  tests/test_same_arch_flow_train_module.py \
  --cov=MyModel.modules.same_arch_flow_train_module \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: flow training module 100%, CPU-only.

- [ ] **Step 5: Commit**

```bash
git add tests/test_same_arch_flow_train_module.py
git commit -m "test: cover same-architecture flow training"
```

### Task 9: Cover flow-CRPS training

**Files:**

- Create: `tests/test_same_arch_flow_crps_train_module.py`
- Test: `MyModel/modules/same_arch_flow_crps_train_module.py`

- [ ] **Step 1: Cover constructor validation helpers**

Parameterize every rejected value in `_validate_crps_init_args`: nonpositive ensemble/integration counts, nonpositive noise variance, invalid loss powers, invalid CRPS settings, and incompatible warm-start configuration. Test `_validate_network_channels` for correct, missing, and mismatched `n_input`/`n_output` attributes.

- [ ] **Step 2: Cover warm-start loading and normalization**

Use temporary raw/nested/compiled-prefix checkpoints to exercise exact loads, prefix stripping, missing/unexpected keys, absent checkpoint, channel-stat selection, normalization, and denormalization.

- [ ] **Step 3: Cover deterministic seeded sampling and distributed gather**

Monkeypatch rank/world size and use explicit `torch.Generator` seeds. Assert repeatability for equal seeds, rank separation for different ranks, integration-step network call counts, ensemble shapes, world-size-one no-op gather, and world-size-two concatenation.

- [ ] **Step 4: Cover AFCRPS and loss reporting**

Use two-member hand-computable tensors to assert the weighted forecast-error and pairwise-spread terms. Cover global/channel-specific statistics, level/surface metrics, train/validation/test prefixes, and logger calls.

- [ ] **Step 5: Cover optimizer and EMA lifecycle**

Assert optimizer parameters, warmup/cosine lambda values, EMA enabled/disabled branches, and end-of-training restoration.

- [ ] **Step 6: Verify strict module coverage**

```bash
COVERAGE_FILE=/tmp/task9.coverage python -m pytest -q -o addopts='' \
  tests/test_same_arch_flow_crps_train_module.py \
  --cov=MyModel.modules.same_arch_flow_crps_train_module \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: flow-CRPS training module 100%.

- [ ] **Step 7: Commit**

```bash
git add tests/test_same_arch_flow_crps_train_module.py
git commit -m "test: cover flow CRPS training"
```

### Task 10: Complete active network coverage

**Files:**

- Modify: `tests/test_branch_fusion_transformer.py`
- Modify: `tests/test_factorised_rope_transformer.py`
- Modify: `tests/test_lon_rope_lat_pe_transformer.py`
- Modify: `tests/test_longitude_circular_padding.py`
- Modify: `tests/test_same_arch_unet_transformer.py`
- Create: `tests/test_transformer_core_coverage.py`
- Test: all non-GeoArches files under `MyModel/networks/`

- [ ] **Step 1: Cover wrapper validation and factory forwarding**

For every `same_arch_*` wrapper, monkeypatch its factory and assert derived versus explicit `n_input`/`n_output`, forwarded block/head/feature settings, and validation of channel counts, token grids, decoder mode, and unsupported keyword combinations.

- [ ] **Step 2: Cover Transformer core branches**

In `tests/test_transformer_core_coverage.py`, instantiate the smallest valid attention/tokenizer/decoder components. Parameterize attention masks present/absent, QKV bias on/off, rotated/non-rotated paths, auxiliary channels present/absent, and invalid head/channel divisibility. Run one backward pass and assert every trainable parameter receives a finite gradient.

- [ ] **Step 3: Cover decoder variants**

Test ConvPixelShuffle ICNR initialization, normal versus longitude-circular padding, U-Net bilinear versus transpose-convolution upsampling, skip-size alignment, and invalid decoder modes. Use spatial shapes no larger than `8 x 4` unless the implementation requires a larger valid downsampling multiple.

- [ ] **Step 4: Cover RoPE variants**

Exercise valid and invalid token-grid shapes, cached/non-cached frequencies, factorised zonal and meridional rotations, longitude-RoPE with learned latitude encoding, and the ConvPixelShuffle wrappers. Assert shapes and selected analytically invariant values, not only absence of exceptions.

- [ ] **Step 5: Cover branch-fusion paths**

Test index normalization, expected-channel calculations, flat-channel split/merge, level-only/surface-only/mixed inputs, fusion block optional paths, and wrapper factory forwarding. Assert reconstruction order explicitly.

- [ ] **Step 6: Run strict network-only coverage**

```bash
COVERAGE_FILE=/tmp/task10.coverage python -m pytest -q -o addopts='' \
  tests/test_branch_fusion_transformer.py \
  tests/test_factorised_rope_transformer.py \
  tests/test_lon_rope_lat_pe_transformer.py \
  tests/test_longitude_circular_padding.py \
  tests/test_same_arch_unet_transformer.py \
  tests/test_transformer_core_coverage.py \
  --cov=MyModel.networks \
  --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: every measured non-GeoArches network file is 100%. Confirm the configured omit patterns prevent GeoArches files from entering the report.

- [ ] **Step 7: Commit**

```bash
git add tests/test_branch_fusion_transformer.py \
  tests/test_factorised_rope_transformer.py \
  tests/test_lon_rope_lat_pe_transformer.py \
  tests/test_longitude_circular_padding.py \
  tests/test_same_arch_unet_transformer.py \
  tests/test_transformer_core_coverage.py
git commit -m "test: complete active network branch coverage"
```

### Task 11: Close residual gaps and verify the complete project

**Files:**

- Modify: only the test file owning each residual missing branch
- Modify: `docs/migration/flow-framework-migration-report.md`

- [ ] **Step 1: Run the complete strict project gate**

```bash
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m pytest -q
```

Expected before final gap closure: all tests PASS; coverage may remain below 100 only for concrete lines/branches printed in the report.

- [ ] **Step 2: Produce machine-readable evidence**

```bash
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m coverage json \
  -o /tmp/mymodel-strict.json
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m coverage report -m
```

For every file whose report is below 100%, add a test to the existing responsibility-specific file. Name the test after the printed branch condition, rerun that single test, then rerun the owning task's focused 100% command. Do not modify the omit list.

- [ ] **Step 3: Verify each upstream Flow package independently**

```bash
COVERAGE_FILE=/tmp/flow-core-strict.coverage python -m pytest -q \
  -o addopts='' flow-core/tests --cov=flow_core --cov-branch \
  --cov-report=term-missing --cov-fail-under=100

COVERAGE_FILE=/tmp/flow-forecast-strict.coverage python -m pytest -q \
  -o addopts='' flow-forecast/tests --cov=flow_forecast --cov-branch \
  --cov-report=term-missing --cov-fail-under=100

COVERAGE_FILE=/tmp/flow-train-strict.coverage python -m pytest -q \
  -o addopts='' flow-train/tests --cov=flow_train --cov-branch \
  --cov-report=term-missing --cov-fail-under=100
```

Expected: all three commands exit zero and report 100% independently.

- [ ] **Step 4: Re-run the framework aggregation smoke test**

```bash
COVERAGE_FILE=/tmp/mymodel-flow-test.coverage flow-test
```

Expected: all four functional suites pass. This is a smoke check; the strict evidence remains the four independent `--cov-fail-under=100` commands.

- [ ] **Step 5: Update the migration report**

Replace the historical 57.99% status only after recording:

```text
MyModel active scope: 100% line and branch coverage
Excluded architecture: MyModel/modules/geoarches_*.py and MyModel/networks/geoarches_*.py
flow-core: 100%
flow-forecast: 100%
flow-train: 100%
External evaluation suite: independent and unchanged
```

Retain the earlier result as migration history rather than deleting it.

- [ ] **Step 6: Final verification**

```bash
git diff --check
git status --short
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m pytest -q
```

Expected: `git diff --check` prints nothing; only intended test/config/report files are modified; project tests exit zero with TOTAL 100%, `Miss 0`, and `BrPart 0`.

- [ ] **Step 7: Commit**

```bash
git add tests pyproject.toml docs/migration/flow-framework-migration-report.md
git commit -m "test: reach full coverage for active MyModel code"
```

## Completion evidence

Before claiming completion, save the console output or CI artifact for:

1. strict MyModel coverage;
2. strict `flow-core` coverage;
3. strict `flow-forecast` coverage;
4. strict `flow-train` coverage;
5. final `flow-test` functional run.

The acceptance claim must state that GeoArches and the external evaluation
checkout are outside the active MyModel coverage denominator, while their
source and existing tests remain untouched.
