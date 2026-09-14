# Deterministic Longitude-Circular Forecast Configuration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated FP32 forecast experiment for the completed
deterministic longitude-circular model.

**Architecture:** Keep the experiment thin and use `training_run_dir` as the
single source of truth for training-time data, pipelines, network, and
checkpoint. Reuse the existing deterministic forecast wrapper.

**Tech Stack:** Hydra, OmegaConf, pytest, YAML

---

### Task 1: Add and verify the circular forecast experiment

**Files:**
- Create: `configs/experiments/same_arch_det_lon_circular_forecast.yaml`
- Modify: `tests/test_lon_rope_lat_pe_configs.py`

- [x] **Step 1: Write the failing Hydra composition test**

Add a test that composes `same_arch_det_lon_circular_forecast` and asserts the
expected experiment name, training run, EMA, deterministic forecast module,
one GPU, and true FP32 settings.

- [x] **Step 2: Run the focused test and verify it fails**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_lon_rope_lat_pe_configs.py::test_circular_forecast_experiment_defaults
```

Expected: failure because the experiment does not yet exist.

- [x] **Step 3: Add the minimal experiment configuration**

Create the experiment with `training_run_dir` set to
`data/models/det_lon_circular_001`, EMA enabled, one GPU, true FP32, one
ensemble member, and the established six-hour ten-day forecast defaults.

- [x] **Step 4: Run focused and related configuration tests**

Run:

```bash
python -m pytest --no-cov -q tests/test_lon_rope_lat_pe_configs.py \
  tests/test_forecast_training_config.py
```

Expected: all selected tests pass.

- [x] **Step 5: Verify final training-run resolution**

Compose and resolve the experiment against the completed training run. Assert
the final network is `SameArchTransformerLonCircular`, the checkpoint is
`data/models/det_lon_circular_001/best.ckpt`, and inference uses true FP32 on
one GPU.
