# SAE Raw-Space Normalisation Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Compare centered, uncentered RMS, and token-centered SAE sweeps on the same 2020 raw residual-stream targets, with one shared raw-space PCA baseline in a 2 x 3 figure.

**Architecture:** Recover one canonical raw residual stream from the centered activation cache and its training metadata. For every normalisation scheme, transform that identical raw tensor into the scheme's SAE space, reconstruct it, invert the scheme transform, and compute reconstruction FVE against the same raw target and denominator. Fit PCA once on the canonical raw training cache, evaluate it once on the common 2020 target, and reuse those scores in all three top panels.

**Tech Stack:** Python, NumPy, PyTorch, Matplotlib, pytest.

---

### Task 1: Common raw-space transforms and validation

**Files:**
- Create: `evaluation/sae/plot_sae_normalisation_comparison.py`
- Create: `tests/test_sae_normalisation_comparison.py`

- [x] Write failing tests for vector and token-conditioned normalisation round trips, 2020 timestamp selection, and mismatch rejection.
- [x] Run the focused tests and confirm failure because the comparison module does not exist.
- [x] Implement metadata loading, normalise/denormalise helpers, timestamp interval selection, and shape/mode validation.
- [x] Re-run the focused tests.

### Task 2: Raw-space SAE and shared PCA metrics

**Files:**
- Modify: `evaluation/sae/plot_sae_normalisation_comparison.py`
- Modify: `tests/test_sae_normalisation_comparison.py`

- [x] Write failing synthetic tests showing that all schemes compare against one denominator, raw reconstruction FVE is invariant for exact reconstructions, and a single PCA score mapping is reusable for all columns.
- [x] Implement streamed raw statistics, per-SAE reconstruction/dead-feature accumulation, one canonical PCA fit, and one PCA evaluation per k.
- [x] Validate common `(m,k)` sweep points, checkpoint/metadata modes, time alignment, and finite outputs.
- [x] Re-run focused tests.

### Task 3: 2 x 3 comparison figure and CSV

**Files:**
- Modify: `evaluation/sae/plot_sae_normalisation_comparison.py`
- Modify: `tests/test_sae_normalisation_comparison.py`

- [x] Write a failing layout test for two rows, three scheme columns, shared row scales, repeated identical PCA baselines, and one common legend.
- [x] Implement publication-style plotting: raw-space FVE on row one, dead-feature percentage on row two, dictionary size encoded consistently by colour/marker, and shared PCA drawn as a black dashed line.
- [x] Write one combined CSV with scheme, m, k, empirical L0, raw FVE, raw loss, dead fraction, and shared PCA FVE.
- [x] Re-run focused tests.

### Task 4: Verification

**Files:**
- Verify all files above.

- [x] Run the focused test file and related SAE tests.
- [x] Compile the new module.
- [x] Dry-run input discovery against all three completed sweeps and confirm 2020 contains exactly 1464 aligned snapshots.
- [x] Report the plotting command and output paths without launching the expensive full evaluation unless explicitly requested.
