# Cached Heatwave Activation Source Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the European heatwave daily-feature plot use an exact persisted activation cache, while preserving the existing forecast-forward path as the default.

**Architecture:** Add an `ACTIVATION_SOURCE` selector with `forecast` as the unchanged default and `cache` as an opt-in path. Cache mode memory-maps `CACHE_PATH`, decodes timestamps from `META_PATH`, selects exact daily 00 UTC rows, and sends the stored `(day, 512, 1024)` hidden states through the configured SAE. Forecast checkpoint validation and model loading remain exclusive to forecast mode.

**Tech Stack:** Python, NumPy memmap, PyTorch, pytest, existing SAE and plotting helpers.

---

### Task 1: Specify isolated activation-source behavior

**Files:**
- Modify: `tests/test_sae_european_heatwave_daily_max_feature.py`

- [ ] Add tests proving `forecast` remains the default, cache metadata with `ckpt_path=None` is accepted only in cache mode, exact timestamps select the intended cached rows, and cached hidden states are encoded to `(day, 512, n_dict)`.
- [ ] Run the focused tests and confirm they fail because cache-source helpers do not exist.

### Task 2: Implement cache-backed event activations

**Files:**
- Modify: `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`

- [ ] Add `ACTIVATION_SOURCE` and `CACHE_PATH` environment settings with `forecast` as the default.
- [ ] Add validation and loading helpers for `(time, 512, n_input)` caches and exact metadata timestamps.
- [ ] Encode selected cached rows in float32 without applying external normalization; strict online SAE normalization remains inside `TopKSAE.encode()`.
- [ ] Route `_process_event` through either existing forecast capture or cached activations.
- [ ] In cache mode, skip forecast checkpoint validation/loading; in forecast mode, preserve every existing check and call.

### Task 3: Verify compatibility

**Files:**
- Test: `tests/test_sae_european_heatwave_daily_max_feature.py`
- Test: `tests/test_sae_cache_mode_validation.py`

- [ ] Run the focused heatwave tests.
- [ ] Run the cache-normalization regression tests.
- [ ] Compile the modified script.
- [ ] Inspect the final diff to ensure no default graphcast-strict behavior changed.

