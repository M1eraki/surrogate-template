# Online SAE Feature Maps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a direct online path to `plot_sae_feature_maps.py` that computes strict-SAE statistics over all 1,464 six-hourly 2020 test snapshots and plots the leading 20 features without writing an activation cache or atlas.

**Architecture:** Keep the current atlas loader as the default. The online path reuses the deterministic test loader and exact block-7 forward helper from `cache_activations`, normalizes each captured hidden batch according to the SAE checkpoint, and reduces activations into an in-memory atlas-compatible dictionary before entering the existing ranking and plotting path.

**Tech Stack:** Python 3.12, PyTorch, NumPy, Hydra/OmegaConf model configuration, Lightning-compatible forecast modules, Matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-10-02-online-sae-feature-maps-design.md`

## Global Constraints

- `MODE=atlas` remains the default and preserves all existing atlas commands.
- Online mode processes `SPLIT=test`, selects `[2020-01-01, 2021-01-01)` before inference, and requires exactly 1,464 selected snapshots.
- The target strict checkpoint is `data/sae/layer7_graphcast_strict/dict_m4096_k64/sae_best.pt`.
- The online SAE input must use the checkpoint-declared normalization mode and matching metadata.
- No activation cache, `atlas.npz`, or `series.npy` may be written.
- Only the requested PNG and its CSV companion are output.
- Existing ranking, map restoration, layout, and colorbar code is shared by both modes.
- `evaluation` is a workspace symlink outside the main Git index; production edits are made there, while tracked tests and documents are committed from this repository.

## Review Focus

- A test store with a missing or extra snapshot must fail before a misleading annual map is written; Task 2 tests counts 1,463 and 1,465.
- Hidden activations with token count other than 512 or width other than `sae.n_input` must fail; Task 2 tests both dimensions.
- SAE and metadata normalization modes must match; Task 2 tests a strict/uncentered mismatch.
- Non-finite normalized activations or SAE activations must fail with the batch location; Task 2 tests NaN input and output.
- Atlas mode must not initialize Torch, a forecast model, or a DataLoader; Task 3 tests lazy routing with those entry points patched to fail.

---

### Task 1: Online activation reductions

**Files:**
- Modify: `evaluation/sae/plot_sae_feature_maps.py`
- Create: `tests/test_sae_feature_maps_online.py`

**Interfaces:**
- Consumes: encoded SAE activations shaped `(batch, 512, n_dict)`.
- Produces: `_new_online_totals(n_dict: int, n_tokens: int) -> dict[str, np.ndarray]`, `_update_online_totals(totals: dict[str, np.ndarray], activations: object) -> int`, and `_finalize_online_atlas(totals: dict[str, np.ndarray], n_snapshots: int, token_lon: np.ndarray, token_lat: np.ndarray, sae_path: Path) -> dict[str, np.ndarray]`.

- [ ] **Step 1: Write failing synthetic reduction tests**

Add tests that compare `fire_count`, `act_sum`, `act_max`, `geo_sum`, `geo_fire`, `fire_rate`, conditional `mean_act`, `max_act`, `geo_mean`, and `geo_rate` against direct NumPy calculations for two small batches. Assert final map shapes `(n_dict, 32, 16)` with 512 tokens and exact `n_snapshots`.

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest -q -o addopts='' tests/test_sae_feature_maps_online.py`

Expected: collection failure because the three reduction helpers do not exist.

- [ ] **Step 3: Implement the three reduction helpers**

Use float64 CPU sums and counts, float32 maxima, nonzero firing semantics identical to `feature_atlas._accumulate_atlas`, and no temporal-series allocation. Reject ranks other than three, token count changes, dictionary width changes, and non-finite values.

- [ ] **Step 4: Run focused tests and verify pass**

Run the Step 2 command.

Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit the tracked tests**

```bash
git add tests/test_sae_feature_maps_online.py
git commit -m "test: cover online SAE feature reductions"
```

### Task 2: Batched forecast-to-SAE online atlas

**Files:**
- Modify: `evaluation/sae/plot_sae_feature_maps.py`
- Modify: `tests/test_sae_feature_maps_online.py`

**Interfaces:**
- Consumes: Task 1 reduction helpers; `TRAINING_RUN_DIR`, `CKPT_PATH`, `LOAD_EMA`, `SAE_PATH`, `META_PATH`, `SPLIT`, `ONLINE_BATCH_SIZE`, `ONLINE_NUM_WORKERS`, `DEVICE`, and `LAYER_INDEX`.
- Produces: `_build_online_atlas() -> dict[str, np.ndarray]` with the same keys used by `_load_atlas`, plus `_validate_online_batch(hidden: object, sae: object) -> None` and `_require_snapshot_count(actual: int, expected: int = 1464) -> None`.

- [ ] **Step 1: Write failing orchestration and validation tests**

Use mock loaders, forecast modules, recorders, normalizers, and SAEs to assert:

- every batch is normalized before `sae.encode`;
- batch outputs are streamed through Task 1 helpers;
- the 2020 interval is selected before inference and 1,464 selected snapshots succeed;
- 1,463 and 1,465 snapshots fail;
- token counts other than 512 fail;
- hidden width differing from `sae.n_input` fails;
- metadata and SAE normalization mismatches fail;
- NaN hidden or encoded activations fail and report the batch index;
- no NumPy save function is called.

- [ ] **Step 2: Run Task 2 tests and verify failure**

Run: `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest -q -o addopts='' tests/test_sae_feature_maps_online.py`

Expected: failures for the missing online orchestration interfaces.

- [ ] **Step 3: Implement online configuration and batched acquisition**

Build an OmegaConf input containing the forecast run, checkpoint, EMA flag, batch size, worker count, and device; resolve it with `resolve_forecast_config`; instantiate the configured data module; build the deterministic test loader with `_build_loader`; load the module with `_load_module`; and capture block 7 with `ActivationRecorder` plus `_forward_activations`.

Load normalization metadata with `load_normalisation`, load the SAE with `load_sae_checkpoint`, and validate modes using `_metadata_normalisation_mode` and `_validate_sae_cache_mode`. Select batch samples in `[2020-01-01, 2021-01-01)` before forecast inference. Normalize raw hidden states with `normalise_activations(..., mode=sae.normalisation_mode)`, flatten only for `sae.encode`, restore `(batch, 512, n_dict)`, update Task 1 totals, and finalize only after `_require_snapshot_count` accepts 1,464.

Keep Torch, Hydra, Lightning, data-module, and model imports inside `_build_online_atlas` so atlas mode stays lightweight.

- [ ] **Step 4: Add progress and provenance logs**

Log forecast checkpoint and EMA flag, SAE checkpoint and normalization mode, split, device, batch size, processed/expected snapshots, and final atlas shapes. Include the first and last test timestamp when the dataset exposes timestamp metadata.

- [ ] **Step 5: Run Task 2 tests and verify pass**

Run the Step 2 command.

Expected: every orchestration and failure-mode test passes.

- [ ] **Step 6: Commit the tracked tests**

```bash
git add tests/test_sae_feature_maps_online.py
git commit -m "test: cover online forecast SAE atlas"
```

### Task 3: Mode routing and shared plotting path

**Files:**
- Modify: `evaluation/sae/plot_sae_feature_maps.py`
- Modify: `tests/test_sae_feature_maps_online.py`
- Test: `tests/test_sae_feature_map_axes.py`
- Test: `tests/test_sae_reorganization.py`

**Interfaces:**
- Consumes: `_load_atlas(ATLAS)` and Task 2 `_build_online_atlas()`.
- Produces: `_load_feature_statistics(mode: str) -> dict[str, np.ndarray]`; `main()` routes `MODE=atlas` or `MODE=online` into the unchanged selection and rendering path.

- [ ] **Step 1: Write failing routing tests**

Assert `MODE` defaults to `atlas`, `_load_feature_statistics("atlas")` calls only `_load_atlas`, `_load_feature_statistics("online")` calls only `_build_online_atlas`, invalid values fail with the accepted choices, and atlas routing does not initialize any online dependency.

- [ ] **Step 2: Run routing tests and verify failure**

Run: `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest -q -o addopts='' tests/test_sae_feature_maps_online.py`

Expected: routing tests fail before implementation.

- [ ] **Step 3: Implement mode variables and routing**

Add the environment-backed online configuration with spec defaults. Replace `atlas = _load_atlas(ATLAS)` in `main()` with `_load_feature_statistics(MODE)`. Keep all downstream `FIELD`, ranking, interpolation, color scaling, plot, and CSV logic unchanged.

- [ ] **Step 4: Update module documentation and runtime messages**

Document both modes and add the approved online command. Print either `Atlas: <path>` or `Online statistics: test, 1464 snapshots` without claiming an atlas was written.

- [ ] **Step 5: Run focused and related regression tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest -q -o addopts='' \
  tests/test_sae_feature_maps_online.py \
  tests/test_sae_feature_map_axes.py \
  tests/test_sae_reorganization.py
```

Expected: all selected tests pass.

- [ ] **Step 6: Syntax and command-interface verification**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/sae/plot_sae_feature_maps.py
```

Then import the module with `MODE=atlas` and assert no CUDA context or forecast-model load occurs. Verify that the documented environment variables resolve to their stated defaults.

- [ ] **Step 7: Real online smoke test**

Run the online path against the real strict `sae_best.pt` and test DataLoader with a development-only batch cap injected below the production orchestration boundary. Confirm a real block-7 hidden batch is normalized, encoded, accumulated, and rendered to a temporary PNG/CSV without creating `.npy` or `.npz` files.

Do not claim the final 2020 figure exists unless the uncapped run reaches and reports all 1,464 snapshots.

- [ ] **Step 8: Commit the tracked routing tests**

```bash
git add tests/test_sae_feature_maps_online.py
git commit -m "test: verify online SAE feature-map routing"
```

### Task 4: Final verification and user command

**Files:**
- Verify: `evaluation/sae/plot_sae_feature_maps.py`
- Verify: `tests/test_sae_feature_maps_online.py`
- Verify: `docs/superpowers/specs/2026-10-02-online-sae-feature-maps-design.md`

**Interfaces:**
- Consumes: completed online mode.
- Produces: verified implementation and the exact uncapped 2020 command for the user.

- [ ] **Step 1: Run the complete relevant suite**

Run every test returned by `rg -l "plot_sae_feature_maps|feature_atlas|cache_activations" tests`, with `-o addopts=''` to avoid the repository-wide coverage threshold for this focused verification.

Expected: all selected tests pass; only pre-existing dependency deprecation warnings are acceptable.

- [ ] **Step 2: Review final diffs and file writes**

Confirm no unrelated tracked files changed during implementation, no persistent cache or atlas write exists in the online path, and the existing atlas path is unchanged apart from routing through `_load_feature_statistics`.

- [ ] **Step 3: Present the production command**

Give the user the exact `MODE=online` command from the spec and explain that it performs all 1,464 forecast forward passes before writing the PNG and CSV.
