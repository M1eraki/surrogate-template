# Flow003 UVW Joint Permutation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a shared-index U/V/W conditioning permutation to Flow003 importance estimation and show it as one `UVW` plot column.

**Architecture:** Resolve U, V, and W from the selected pressure-level variable names, derive their flattened channel blocks, and apply the existing one-sample batch roll to all three blocks in one group callable. Extend the plot's explicit group ordering and labels without changing score aggregation or normalization.

**Tech Stack:** Python, PyTorch, NumPy, pytest, Matplotlib

---

### Task 1: Lock down joint UVW permutation behavior

**Files:**
- Modify: `tests/test_estimate_importance_flow003.py`
- Modify: `evaluation/estimate_importance_flow003.py`

- [ ] **Step 1: Write the failing estimator test**

Add a test that constructs two samples with distinguishable conditioning
channels, builds groups with selected level names containing U, V, and W, and
asserts that `level_vars_uvw` rolls all three complete level blocks while
leaving unrelated channels unchanged.

- [ ] **Step 2: Run test to verify it fails**

Run:
`pytest -q tests/test_estimate_importance_flow003.py`

Expected: failure because `build_permutation_groups` does not accept variable
names and does not create `level_vars_uvw`.

- [ ] **Step 3: Implement minimal estimator support**

Pass selected level-variable names into `build_permutation_groups`, resolve the
required canonical names `u_component_of_wind`, `v_component_of_wind`, and
`vertical_velocity`, and add a callable that rolls their complete channel
blocks with the existing `_roll` operation.

- [ ] **Step 4: Run estimator tests**

Run:
`pytest -q tests/test_estimate_importance_flow003.py`

Expected: all tests pass.

### Task 2: Add the UVW plot column

**Files:**
- Modify: `tests/test_plot_importance_flow003.py`
- Modify: `evaluation/plot_importance_flow003.py`

- [ ] **Step 1: Write failing plot tests**

Update plot-fixture expectations so the group order includes
`level_vars_uvw`, and assert `_build_plot_labels` maps it to `UVW`.

- [ ] **Step 2: Run tests to verify they fail**

Run:
`pytest -q tests/test_plot_importance_flow003.py`

Expected: failures because the current plot reconstructs neither the group nor
its label.

- [ ] **Step 3: Implement minimal plot support**

Insert `level_vars_uvw` after `all_conditioning` in the plot group order and
add the `UVW` label.

- [ ] **Step 4: Run plot tests**

Run:
`pytest -q tests/test_plot_importance_flow003.py`

Expected: all tests pass.

### Task 3: Verify the integrated change

**Files:**
- Verify: `evaluation/estimate_importance_flow003.py`
- Verify: `evaluation/plot_importance_flow003.py`
- Verify: `tests/test_estimate_importance_flow003.py`
- Verify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Compile modified Python modules**

Run:
`python -m py_compile evaluation/estimate_importance_flow003.py evaluation/plot_importance_flow003.py`

Expected: exit code 0 with no output.

- [ ] **Step 2: Run both focused test modules**

Run:
`pytest -q tests/test_estimate_importance_flow003.py tests/test_plot_importance_flow003.py`

Expected: all tests pass.

- [ ] **Step 3: Review the final diff**

Run:
`git diff -- tests/test_estimate_importance_flow003.py tests/test_plot_importance_flow003.py`
and compare temporary evaluation-file diffs against their repository copies.
Confirm only the approved UVW group and plot integration are present.
