# SAE Peak-Weather Composite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build a calendar-2020 SAE atlas and plot the Rank-1 feature's six strongest 24-hour-separated states with T2m, U850, and Z500.

**Architecture:** Add optional period filtering to the reusable atlas builder, including robust decoding of cached nanosecond timestamps. Add a standalone plotting module that derives Rank 1 from the filtered atlas, streams the normalized cache through the SAE, selects separated peaks, aligns exact analysis times, and renders the 4 by 6 figure.

**Tech Stack:** Python, NumPy, PyTorch, Xarray, Matplotlib, Cartopy, Hydra, pytest

---

### Task 1: Period-aware atlas construction

**Files:**
- Modify: `evaluation/sae/feature_atlas.py`
- Modify: `configs/sae/sae_atlas.yaml`
- Test: `tests/test_sae_peak_weather.py`

- [x] Write failing tests for rounding float nanosecond cache times and selecting a half-open 2020 interval.
- [x] Run the focused tests and confirm they fail because the helpers are absent.
- [x] Implement timestamp decoding, contiguous cache slicing, and `start_time`/`end_time` configuration.
- [x] Run the focused tests and confirm they pass.

### Task 2: Peak selection and Rank-1 agreement

**Files:**
- Create: `evaluation/sae/plot_sae_peak_feature_weather.py`
- Test: `tests/test_sae_peak_weather.py`

- [x] Write failing tests for total-activation Rank 1 and greedy peak selection with a 24-hour exclusion interval.
- [x] Run the focused tests and confirm the expected failures.
- [x] Implement pure ranking and separated-peak helpers.
- [x] Run the focused tests and confirm they pass.

### Task 3: Data loading and 4 by 6 plotting

**Files:**
- Modify: `evaluation/sae/plot_sae_peak_feature_weather.py`
- Test: `tests/test_sae_peak_weather.py`

- [x] Write failing tests for token reshaping and exact cache-to-analysis time alignment.
- [x] Implement batched SAE encoding, T2m/U850/Z500 extraction, plotting, and CSV output.
- [x] Run focused tests, compile both modules, and run the related SAE test subset.
- [x] Provide separate commands to build the 2020 atlas, redraw the leading-20 map, and generate the peak-weather figure.
