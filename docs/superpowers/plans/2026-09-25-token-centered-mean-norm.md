# Token-Centered Mean Normalisation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `token_centered_mean_norm`, which subtracts a `(n_tokens, n_input)` training-time mean before applying the existing scalar mean-norm scale, and support it through caching, SAE checkpointing, raw-hidden analysis, and forecast substitution.

**Architecture:** Activation caching owns the statistical definition and writes already-normalised `(snapshot, token, feature)` arrays. The SAE continues to train on shuffled feature vectors and keeps the position-dependent mean only as checkpoint metadata/buffer. Any path operating on raw hidden states must centre while the token axis is intact, flatten only for SAE encoding, then restore shape and add the token mean back.

**Tech Stack:** Python, PyTorch, NumPy, Hydra/OmegaConf, pytest.

---

### Task 1: Streaming token-conditioned statistics

**Files:**
- Modify: `MyModel/interpret/cache_activations.py`
- Modify: `configs/sae/sae_cache.yaml`
- Test: `tests/test_sae_cache_statistics.py`

- [ ] Add a failing test using batches shaped `(B, P, D)` that requests `token_centered_mean_norm`, expects a `(P,D)` mean equal to the time-only mean, two loader traversals, and `E_{t,p} ||x||_2 = sqrt(D)`.
- [ ] Run `pytest -q --no-cov tests/test_sae_cache_statistics.py -k token_centered` and confirm it fails because the mode is rejected.
- [ ] Add `_TOKEN_CENTERED_MEAN_NORM`, include it in `_NORMALISATION_MODES`, accumulate `acts.sum(dim=0)` divided by snapshot count, and compute the existing mean-norm scalar over all snapshot-token vectors after position-wise centring.
- [ ] Document the third mode in `sae_cache.yaml` and retain `centered_mean_norm` as the default.
- [ ] Re-run the focused test and the complete cache-statistics test file.

### Task 2: Shape-safe activation normalisation and SAE checkpoint buffers

**Files:**
- Modify: `MyModel/interpret/activation_data.py`
- Modify: `MyModel/interpret/sae.py`
- Modify: `MyModel/interpret/substitution.py`
- Test: `tests/test_interpret_activation_data.py`
- Test: `tests/test_interpret_sae.py`
- Test: `tests/test_interpret_substitution.py`

- [ ] Add failing tests proving `(P,D)` means broadcast across `(B,P,D)`, mismatched token axes fail clearly, `TopKSAE` stores and round-trips a `(P,D)` mean, and checkpoint loading resizes the mean buffer before `load_state_dict`.
- [ ] Run the focused tests and confirm failures stem from the current one-dimensional mean restriction.
- [ ] Allow means shaped `(D,)` or `(P,D)`, validate token-axis compatibility, replace the registered mean buffer safely in `set_normalisation`, and prepare the checkpoint mean-buffer shape before loading state.
- [ ] Preserve all old `(D,)` behaviour and re-run the three complete test files.

### Task 3: Token-aware forecast substitution

**Files:**
- Modify: `MyModel/interpret/substitution.py`
- Test: `tests/test_interpret_substitution.py`

- [ ] Add a failing reconstruction test with a nonconstant `(P,D)` mean and manual expected output that centres before flattening.
- [ ] Add error tests for token-count mismatch.
- [ ] Update validation to accept `(D,)` or `(P,D)`, centre hidden tensors before flattening, reshape reconstruction before denormalising, and keep reconstruction statistics in normalised vector space.
- [ ] Run the full substitution tests.

### Task 4: Train/cache metadata validation and raw-hidden analysis

**Files:**
- Modify: `MyModel/interpret/train_sae.py`
- Modify: `evaluation/sae/plot_sae_single_feature.py`
- Test: `tests/test_sae_cache_statistics.py`
- Test: `tests/test_interpret_substitution.py`

- [ ] Add validation that a token mean matches the cached `(n_tokens,n_features)` shape and that vector means still match `(n_features,)`.
- [ ] Update the single-feature event analysis to call normalisation on `(B,P,D)` hidden activations and flatten only after centring.
- [ ] Preserve the `normalisation_mode` value in logs/checkpoints and keep validation/test caches tied to training metadata.
- [ ] Run focused tests and compile the changed modules.

### Task 5: Regression verification

**Files:**
- Verify all files above.

- [ ] Run `pytest -q --no-cov tests/test_sae_cache_statistics.py tests/test_interpret_activation_data.py tests/test_interpret_sae.py tests/test_interpret_substitution.py`.
- [ ] Run related SAE evaluation tests that import the changed modules.
- [ ] Run `python -m py_compile` on every modified Python module.
- [ ] Inspect the diff for accidental changes and confirm existing two modes retain their formulas and default selection.
