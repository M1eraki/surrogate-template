# Deterministic LonRoPE Forecast Configuration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated, FP32 deterministic LonRoPE forecast experiment.

**Architecture:** Keep the experiment thin and use `training_run_dir` as the
single source of truth for the trained data, pipelines, network, and
checkpoint. The existing deterministic forecast module remains the inference
wrapper.

**Tech Stack:** Hydra, OmegaConf, pytest, YAML

---

### Task 1: Add and verify the forecast experiment

**Files:**
- Create: `configs/experiments/same_arch_det_lon_rope_lat_pe_forecast.yaml`
- Modify: `tests/test_lon_rope_lat_pe_configs.py`

- [x] **Step 1: Write the failing Hydra composition test**

Add a forecast composition helper and a test asserting the experiment selects
`data/models/det_lonrope`, EMA loading, one GPU, and `32-true` precision.

- [x] **Step 2: Run the test to verify it fails**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_lon_rope_lat_pe_configs.py::test_deterministic_forecast_experiment_defaults
```

Expected: failure because the experiment config does not exist.

- [x] **Step 3: Add the minimal experiment configuration**

Create a thin forecast experiment with `same_arch_det` forecast module,
`training_run_dir: data/models/det_lonrope`, `load_ema: true`, one GPU,
`32-true` precision, and the established deterministic forecast defaults.

- [x] **Step 4: Run focused and related tests**

Run:

```bash
python -m pytest --no-cov -q tests/test_lon_rope_lat_pe_configs.py \
  tests/test_forecast_training_config.py
```

Expected: all selected tests pass.

- [x] **Step 5: Verify final training-run resolution**

Compose the forecast config and pass it through `resolve_forecast_config`.
Confirm the resolved network is
`MyModel.networks.SameArchLonRopeLatPETransformer`, the checkpoint is
`data/models/det_lonrope/best.ckpt`, and precision remains `32-true`.
