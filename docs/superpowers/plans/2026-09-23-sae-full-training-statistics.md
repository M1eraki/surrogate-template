# SAE Full-Training Statistics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Compute SAE activation normalisation from the complete 1979--2018 training split and require validation/test caches to reuse it.

**Architecture:** Replace the bounded, materialising statistics pass with two streaming full-loader passes: one for the feature mean and one for the existing mean-L2-norm scale. Keep the cache format unchanged and make missing training metadata fatal for non-training splits.

**Tech Stack:** Python, PyTorch, NumPy, Hydra/OmegaConf, pytest

---

### Task 1: Specify full-loader statistics behavior

**Files:**
- Create: `tests/test_sae_cache_statistics.py`
- Test: `tests/test_sae_cache_statistics.py`

- [x] **Step 1: Write a failing full-traversal test**

Create a re-iterable loader containing three small activation batches, patch
`_forward_activations` to return each batch, and assert that `_estimate_stats`
matches `compute_activation_stats(torch.cat(...))` and iterates the loader
twice.

- [x] **Step 2: Run the test and verify RED**

Run:

```bash
pytest -q --no-cov tests/test_sae_cache_statistics.py::test_estimate_stats_uses_every_batch_in_two_passes
```

Expected: failure because the current `_estimate_stats` API is bounded by
`stats_batches` and does not implement the full two-pass traversal.

### Task 2: Implement streaming full-training statistics

**Files:**
- Modify: `MyModel/interpret/cache_activations.py:274`
- Test: `tests/test_sae_cache_statistics.py`

- [x] **Step 1: Stream the complete mean pass**

Accumulate each batch's feature sum into a CPU float64 vector and divide by the
total token count. Reject an empty loader and inconsistent feature widths.

- [x] **Step 2: Stream the complete scale pass**

Re-iterate the loader, accumulate every token's centred L2 norm, and compute
`sqrt(n_features) / mean_norm`. Verify that both passes see the same vector
count.

- [x] **Step 3: Run the focused test and verify GREEN**

Run:

```bash
pytest -q --no-cov tests/test_sae_cache_statistics.py::test_estimate_stats_uses_every_batch_in_two_passes
```

Expected: one passing test.

### Task 3: Enforce training-statistics reuse

**Files:**
- Modify: `MyModel/interpret/cache_activations.py:327`
- Modify: `configs/sae/sae_cache.yaml:57`
- Test: `tests/test_sae_cache_statistics.py`

- [x] **Step 1: Write failing non-training split tests**

Assert that `stats_from=auto` raises `FileNotFoundError` when
`train_meta.npz` is absent, and that `stats_from=null` is rejected for a
validation split.

- [x] **Step 2: Run the tests and verify RED**

Run:

```bash
pytest -q --no-cov tests/test_sae_cache_statistics.py -k non_training
```

Expected: the current fallback attempts to estimate independent validation
statistics instead of raising the required errors.

- [x] **Step 3: Implement strict reuse**

Make `auto` resolve to `train_meta.npz` for validation/test and raise when it
does not exist. Reject a null statistics source for non-training splits. Remove
the obsolete `stats_batches` option and document the three training traversals.

- [x] **Step 4: Run the focused tests and verify GREEN**

Run:

```bash
pytest -q --no-cov tests/test_sae_cache_statistics.py
```

Expected: all cache-statistics tests pass.

### Task 4: Regression verification

**Files:**
- Verify: `MyModel/interpret/cache_activations.py`
- Verify: `configs/sae/sae_cache.yaml`
- Verify: `tests/test_sae_cache_statistics.py`

- [x] **Step 1: Compile the modified Python files**

```bash
python -m py_compile MyModel/interpret/cache_activations.py tests/test_sae_cache_statistics.py
```

Expected: exit code 0.

- [x] **Step 2: Run related tests**

```bash
pytest -q --no-cov tests/test_sae_cache_statistics.py tests/test_interpret_sae.py tests/test_interpret_substitution.py tests/test_sae_temporal_spectrum.py
```

Expected: all selected tests pass.

- [x] **Step 3: Review the diff**

```bash
git diff --check
git diff -- MyModel/interpret/cache_activations.py configs/sae/sae_cache.yaml tests/test_sae_cache_statistics.py
```

Expected: no whitespace errors and only the approved statistics behavior is
changed.

