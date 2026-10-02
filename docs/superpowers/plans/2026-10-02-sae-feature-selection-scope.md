# SAE Feature Selection Scope Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a shared `global`/`region` command-line selection scope to both daily-event SAE plotting scripts while preserving global selection as the default.

**Architecture:** Keep the existing global helper unchanged, add a coordinate-aware regional helper and one scope dispatcher in the blocking script, then reuse them from the heatwave script. Thread the selected scope from each parser to daily processing and record it in every CSV row.

**Tech Stack:** Python, NumPy, argparse, pandas, pytest, Matplotlib/Cartopy.

---

## File structure

- `evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py`: shared global/regional selection helpers, CLI option, event processing, CSV provenance.
- `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`: imports shared dispatcher, exposes the same CLI option, threads it into event processing and CSV records.
- `tests/test_sae_ural_blocking_daily_max_feature.py`: unit tests for selection semantics, longitude normalization, empty-region validation, and parser default.
- `tests/test_sae_european_heatwave_daily_max_feature.py`: parser parity test for the heatwave script.

### Task 1: Specify shared scope behavior with failing tests

**Files:**
- Modify: `tests/test_sae_ural_blocking_daily_max_feature.py`
- Modify: `tests/test_sae_european_heatwave_daily_max_feature.py`

- [ ] **Step 1: Add parser and selection tests**

Add tests asserting:

```python
args = build_parser().parse_args([])
assert args.feature_selection_scope == "global"
assert build_parser().parse_args([
    "--feature-selection-scope", "region",
]).feature_selection_scope == "region"
```

Add a regional selection fixture in which token 300 outside the map has activation 9 and token 10 inside the map has activation 5. Assert global selection returns token 300 while regional selection returns token 10. Add a `[0, 360)` longitude case where `355` is accepted by the `[-10, 60]` map, plus a no-token case that raises `ValueError`.

- [ ] **Step 2: Run tests and verify they fail for missing scope support**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_sae_ural_blocking_daily_max_feature.py \
  tests/test_sae_european_heatwave_daily_max_feature.py \
  -k 'selection_scope or regional_daily_winner'
```

Expected: failures because the parser has no `feature_selection_scope` and the regional/dispatch helpers do not exist.

### Task 2: Implement scope selection and thread it through both scripts

**Files:**
- Modify: `evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py`
- Modify: `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`

- [ ] **Step 1: Add the shared helpers**

Implement:

```python
def select_regional_daily_winner(
    activations: np.ndarray,
    token_lon: np.ndarray,
    token_lat: np.ndarray,
    map_extent: tuple[float, float, float, float],
) -> tuple[int, int, float, np.ndarray]:
    # Validate (512, n_dict) and coordinate arrays.
    # Normalize longitudes to [-180, 180), mask inclusively,
    # select over masked token-feature pairs, and return the full
    # selected-feature map reshaped to (32, 16).
```

Implement the dispatcher:

```python
def select_daily_winner_for_scope(
    activations: np.ndarray,
    scope: str,
    token_lon: np.ndarray,
    token_lat: np.ndarray,
    map_extent: tuple[float, float, float, float],
) -> tuple[int, int, float, np.ndarray]:
    if scope == "global":
        return select_daily_winner(activations)
    if scope == "region":
        return select_regional_daily_winner(
            activations, token_lon, token_lat, map_extent,
        )
    raise ValueError(f"Unknown feature selection scope: {scope!r}")
```

- [ ] **Step 2: Add the identical CLI option to both parsers**

```python
parser.add_argument(
    "--feature-selection-scope",
    choices=("global", "region"),
    default="global",
    help=(
        "Select the daily maximum over all tokens or only tokens "
        "inside the plotted map region."
    ),
)
```

- [ ] **Step 3: Thread the scope through processing**

Add `feature_selection_scope: str` to both `_process_event()` signatures, replace direct calls to `select_daily_winner()` with the dispatcher, and add:

```python
"selection_scope": feature_selection_scope,
```

to each CSV record. Pass `args.feature_selection_scope` from each `main()` and print the selected scope in the run summary.

- [ ] **Step 4: Run focused tests**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_sae_ural_blocking_daily_max_feature.py \
  tests/test_sae_european_heatwave_daily_max_feature.py
```

Expected: all tests pass.

### Task 3: Verify compatibility and end-to-end argument flow

**Files:**
- Verify: both production scripts and focused tests.

- [ ] **Step 1: Run syntax and related regression checks**

```bash
python -m py_compile \
  evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py \
  evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py

python -m pytest --no-cov -q \
  tests/test_sae_ural_blocking_daily_max_feature.py \
  tests/test_sae_european_heatwave_daily_max_feature.py \
  tests/test_sae_feature_map_axes.py
```

Expected: syntax succeeds and all focused tests pass.

- [ ] **Step 2: Smoke-test both scope modes without changing checkpoint defaults**

Run a single selected event from each script with `--feature-selection-scope global` and `--feature-selection-scope region`, directing outputs to `/tmp`. Verify logs and CSVs report the requested scope and that regional peak coordinates lie inside the active map extent.

- [ ] **Step 3: Commit tracked tests**

```bash
git add \
  tests/test_sae_ural_blocking_daily_max_feature.py \
  tests/test_sae_european_heatwave_daily_max_feature.py
git commit -m "test: cover SAE feature selection scopes"
```

The `evaluation` directory is an external symlink in this workspace, so production script edits are verified in place while the tracked regression tests record the behavior in the repository.
