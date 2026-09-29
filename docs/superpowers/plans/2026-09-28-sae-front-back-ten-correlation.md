# SAE Front/Back Ten Correlation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second token-correlation map for reconstructions using ranks 11-20 of the leading SAE features.

**Architecture:** Load 20 ranked IDs, split them into two groups, encode every cache batch once, and decode both groups independently. Compute both correlation products against a shared hidden mean and render them in one two-panel figure with a shared scale.

**Tech Stack:** Python, NumPy, PyTorch, Matplotlib, Cartopy, pytest

---

### Task 1: Test grouped streaming reconstruction

**Files:**
- Modify: `tests/test_sae_top10_mean_correlation.py`
- Modify: `evaluation/sae/compute_sae_top10_mean_correlation.py`

- [ ] Add a focused test with two disjoint feature groups and compare both streamed means against independently zero-masked decoder outputs.
- [ ] Run `pytest -q --no-cov tests/test_sae_top10_mean_correlation.py` and verify that the new test fails before implementation.
- [ ] Add a grouped streaming function that validates the groups, calls `sae.encode` once per batch, and accumulates one reconstruction sum per group plus the shared original sum.
- [ ] Keep `stream_reconstruction_means` as a compatibility wrapper for one group.
- [ ] Run the focused tests and verify they pass.

### Task 2: Test and implement the comparison figure

**Files:**
- Modify: `tests/test_sae_top10_mean_correlation.py`
- Modify: `evaluation/sae/compute_sae_top10_mean_correlation.py`

- [ ] Add a test that supplies two `(512,)` correlation fields and verifies a non-empty PNG is written.
- [ ] Run that test and verify it fails before implementation.
- [ ] Generalize map rendering to two panels with titles identifying ranks 1-10 and ranks 11-20, fixed limits `[-1, 1]`, longitude and latitude labels, and a shared full-height colorbar.
- [ ] Preserve the existing one-field plotting wrapper for callers and focused tests.
- [ ] Run the focused tests and verify they pass.

### Task 3: Connect main output and verify 2020 analysis

**Files:**
- Modify: `evaluation/sae/compute_sae_top10_mean_correlation.py`

- [ ] Load 20 IDs and split them at `N_TOP=10`.
- [ ] Compute global and tokenwise correlations for both groups against the same `mu`.
- [ ] Save explicit front/back fields while retaining the legacy top-10 keys.
- [ ] Run `python -m py_compile evaluation/sae/compute_sae_top10_mean_correlation.py`.
- [ ] Run `pytest -q --no-cov tests/test_sae_top10_mean_correlation.py`.
- [ ] Run the script for the full 2020 test interval on GPU and inspect array shapes, finite correlation summaries, NPZ keys, and the PNG dimensions.
