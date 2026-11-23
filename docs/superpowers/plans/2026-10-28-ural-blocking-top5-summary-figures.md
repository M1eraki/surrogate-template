# Ural Blocking Top-Five Summary Figures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read five existing per-feature blocking CSV pairs and create two ordered 2-by-3, 300 dpi PNG summary figures per event without rerunning forecasts.

**Architecture:** Extend `evaluation.sae.feature_modification_blocking` with an ordered loader, strict cross-feature validation, reusable axes-level drawing functions, two figure assemblers, and an early `--summary-only` CLI branch. Add focused TDD coverage to the existing feature-modification test module.

**Tech Stack:** Python, pandas, NumPy, matplotlib Agg, pytest, Pillow.

---

## File map

- Modify `evaluation/sae/feature_modification_blocking.py`: production implementation and CLI documentation.
- Modify `tests/test_sae_feature_modification.py`: synthetic inputs, validation, rendering, DPI, and bypass tests.
- Generate two PNGs in each `evaluation/sae_feature_modification_blocking_m8192_k128/event_<id>_top5_features` directory.
- Leave the one-feature forecast runner unchanged; summary creation is post-processing.

### Task 1: Ordered input loading

**Files:**
- Modify: `tests/test_sae_feature_modification.py`
- Modify: `evaluation/sae/feature_modification_blocking.py:85-235`

- [ ] **Step 1: Add synthetic CSV inputs**

Define `SUMMARY_FEATURES = [7652, 3270, 3495, 6242, 4208]`. Add `_write_blocking_summary_inputs(root, event_id=1)` that creates five feature directories. Each gets a four-day `binx.csv` with columns `source,date,lead_days,binx` for `-0.5,0,0.5,ERA5`, and a `binx_response.csv` with `gamma,lead_3d,lead_5d,lead_8d,window_mean`.

- [ ] **Step 2: Write the ordered-load test**

```python
series, responses, start = fmb.load_summary_tables(
    tmp_path, 1, SUMMARY_FEATURES,
)
assert list(series) == SUMMARY_FEATURES
assert list(responses) == SUMMARY_FEATURES
assert start == pd.Timestamp("2020-05-24")
```

- [ ] **Step 3: Verify the test fails**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py::TestFeatureModificationUnittest::test_load_blocking_summary_tables_preserves_rank_order -q`.

Expected: FAIL because `load_summary_tables` is undefined.

- [ ] **Step 4: Add error tests**

Test these failures independently: not exactly five distinct non-negative features; missing feature-3495 response file; changed feature-3270 date/source/lead key; changed response-column set; changed gamma array. Assert messages identify the mismatch and offending feature/file.

- [ ] **Step 5: Implement the loader**

Add `SUMMARY_FEATURE_COUNT = 5`, `SUMMARY_DPI = 300`, and `SUMMARY_FIGSIZE = (7.2, 5.0)`. Implement and export:

```python
def load_summary_tables(
        output_dir: Path | str,
        event_id: int,
        features: Sequence[int],
) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame], pd.Timestamp]:
```

Read sources as strings and dates as timestamps. Require all base columns and at least one `lead_` response column. Compare ordered time keys, response columns, gamma arrays, and the unique `lead_days == 0` initialization date across features. Preserve the supplied feature order.

- [ ] **Step 6: Verify loader tests pass**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py -k 'blocking_summary' -q`.

Expected: all loader and validation tests PASS.

### Task 2: Summary figure assembly

**Files:**
- Modify: `tests/test_sae_feature_modification.py`
- Modify: `evaluation/sae/feature_modification_blocking.py:299-370`

- [ ] **Step 1: Write the render test**

Call `plot_summary_figures(tmp_path, 1, SUMMARY_FEATURES, threshold=0.5)`. Assert the returned filenames are `binx_timeseries_top5.png` and `binx_response_top5.png`. Capture each figure before close and assert ordered titles `(a) Feature #7652` through `(e) Feature #4208`, one legend-only sixth axes, one shared legend, and identical x/y limits among the five data axes. Use Pillow to assert approximately 300 dpi.

- [ ] **Step 2: Verify the render test fails**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py::TestFeatureModificationFunctional::test_blocking_summary_writes_two_300dpi_pngs -q`.

Expected: FAIL because `plot_summary_figures` is undefined.

- [ ] **Step 3: Extract axes primitives**

Implement `_draw_binx_series_axis(axis, table, gammas, threshold, *, legend)` and `_draw_binx_response_axis(axis, response, *, legend)`. Move the current curves, palettes, reference lines, formatting, and spine logic into them. Retain existing single-feature figure sizes, labels, filenames, and `PLOT_DPI`; keep `window_mean` CSV-only.

- [ ] **Step 4: Implement `plot_summary_figures`**

Create two `plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True, sharey=True)` figures. Draw five features in the supplied order, turn off axes 6, and place the shared legend there. Use sans-serif fonts; 10 pt suptitle, 9 pt panel titles, 8.5 pt shared axis labels, and 7-8 pt ticks/legend. Use `subplots_adjust(left=0.09, right=0.985, bottom=0.13, top=0.91, wspace=0.20, hspace=0.30)`. Save only the two specified files at 300 dpi under `event_<id>_top5_features`, then close both figures.

- [ ] **Step 5: Verify plots and legacy helpers**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py -k 'blocking' -q`.

Expected: all selected tests PASS.

### Task 3: CLI and forecast bypass

**Files:**
- Modify: `tests/test_sae_feature_modification.py`
- Modify: `evaluation/sae/feature_modification_blocking.py:1-60, 466-590`

- [ ] **Step 1: Write the bypass test**

Monkeypatch `_check_gamma_zero`, `_forecast_daily_z500`, and `binx.open_dataset` to raise. Invoke `main` with `--summary-only --event-id 1 --summary-features 7652 3270 3495 6242 4208 --output-dir <tmp>`. Assert it returns the two summary PNG paths.

- [ ] **Step 2: Verify the test fails**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py::TestFeatureModificationFunctional::test_blocking_summary_only_bypasses_forecast_paths -q`.

Expected: parser failure because the summary options do not exist.

- [ ] **Step 3: Add CLI options and early branch**

Add `--summary-only` as `store_true` and `--summary-features` as `type=int, nargs='+'`. Immediately after parsing and before `_validate_gammas`, require the feature list and call `plot_summary_figures(args.output_dir, args.event_id, args.summary_features, args.binx_threshold)`. Update the return annotation, docstring, and module example. Do not alter normal single-feature execution.

- [ ] **Step 4: Run the complete related test file**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_sae_feature_modification.py -q`.

Expected: all tests PASS; only pre-existing dependency skips are acceptable.

### Task 4: Production rendering and visual QA

**Files:**
- Generate: `evaluation/sae_feature_modification_blocking_m8192_k128/event_*_top5_features/binx_timeseries_top5.png`
- Generate: `evaluation/sae_feature_modification_blocking_m8192_k128/event_*_top5_features/binx_response_top5.png`

- [ ] **Step 1: Compile**

Run `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile evaluation/sae/feature_modification_blocking.py`.

Expected: exit 0 and no output.

- [ ] **Step 2: Render events 1-7**

For each event ID 1 through 7, run the module with `--summary-only --event-id <id> --summary-features 7652 3270 3495 6242 4208 --output-dir evaluation/sae_feature_modification_blocking_m8192_k128`.

Expected: fourteen PNG write messages and no forecast/Zarr work.

- [ ] **Step 3: Check output metadata**

Confirm exactly fourteen summary PNGs. Use Pillow to verify approximately 300 dpi and common pixel dimensions within each plot type.

- [ ] **Step 4: Perform visual QA**

Inspect both event-01 figures and both figures from the event with the largest absolute response. Check feature order, common limits, one legend-only cell, readable ticks/legend, no clipping, and compact title spacing. If necessary, adjust only size, fonts, margins, tick rotation, or legend columns; rerun tests and regenerate.

- [ ] **Step 5: Final verification**

Run the complete related pytest file again, then run `git diff --check` on the source, test, design, and plan files. Expected: tests PASS and no whitespace errors.

## Commit checkpoints

After Tasks 1, 2, and 3, stage only the source and related test file and use commit messages `feat: load blocking feature summary inputs`, `feat: plot blocking top5 summary figures`, and `feat: add blocking summary-only CLI`. The current managed environment has read-only `.git`; if `index.lock` cannot be created, retain verified working-tree edits and do not change Git permissions.
