# Jet Difference Map Typography Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Increase all `jet_difference_maps.png` text to a readable Nature-style double-column size while preserving its data, panel structure, and PNG-only output.

**Architecture:** Keep the existing inch-based layout and centralized `DIFFERENCE_*` constants. Add focused contract tests that convert source font sizes to their effective size at 7.2-inch placement, then enlarge typography and only the margins/gaps needed to prevent crowding.

**Tech Stack:** Python, Matplotlib, pytest, existing saved NetCDF/CSV plotting inputs.

---

### Task 1: Lock the publication-size typography and spacing contract

**Files:**
- Create: `tests/test_sae_jet_difference_typography.py`
- Read: `evaluation/sae/analyze_sae_jet_response.py:240-272`

- [ ] **Step 1: Write failing typography tests**

```python
from evaluation.sae import analyze_sae_jet_response as jet


def test_difference_fonts_are_readable_at_double_column_width():
    layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 3, 4)
    scale = 7.2 / layout["size"][0]
    final = {name: size * scale
             for name, size in jet.DIFFERENCE_FONTS.items()}

    assert final["title"] >= 9.5
    assert final["tick"] >= 8.0
    assert final["label"] >= 8.0
    assert final["legend"] >= 7.5
    assert final["title"] > final["column"] >= final["row"]
    assert final["column"] >= final["series"] >= final["label"]


def test_difference_layout_reserves_space_for_larger_text():
    layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 3, 4)
    maps = layout["maps"]
    series = layout["series"]

    assert maps[0][0][0] >= 1.8
    assert maps[-1][0][1] - (series[0][1] + series[0][3]) >= 1.4
    assert series[0][1] >= 1.15
    assert layout["size"][0] <= 24.0
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
MPLCONFIGDIR=/tmp/matplotlib \
PYTHONPYCACHEPREFIX=/tmp/jet_pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q tests/test_sae_jet_difference_typography.py
```

Expected: both tests fail because the current effective tick/label size is below 8 pt and the existing left, bottom, and inter-row clearances are smaller than the new contract.

### Task 2: Enlarge the difference figure without changing its evidence

**Files:**
- Modify: `evaluation/sae/analyze_sae_jet_response.py:240-272`
- Test: `tests/test_sae_jet_difference_typography.py`

- [ ] **Step 1: Apply the minimal style update**

Use these constants:

```python
DIFFERENCE_PANEL_WIDTH_IN = 4.3
DIFFERENCE_LEFT_IN = 1.85
DIFFERENCE_ROW_LABEL_X_IN = 1.4
DIFFERENCE_TOP_IN = 1.55
DIFFERENCE_TITLE_Y_IN = 0.15
DIFFERENCE_GAPS_IN = (0.45, 0.40)
DIFFERENCE_BAR_IN = (0.4, 0.32, 2.0)
DIFFERENCE_SERIES_IN = (1.45, 3.75, 1.2, 1.65)
DIFFERENCE_FONTS = {
    "title": 32.0,
    "column": 30.0,
    "row": 28.0,
    "tick": 26.0,
    "bar": 28.0,
    "series": 28.0,
    "label": 26.0,
    "legend": 25.0,
}
DIFFERENCE_KEY_DROP_IN = 0.5
```

Do not change data selection, colour normalization, line semantics, panel order, or output formats.

- [ ] **Step 2: Run the focused tests and verify GREEN**

Run the Task 1 pytest command. Expected: `2 passed`.

- [ ] **Step 3: Run existing jet-response tests and compilation**

```bash
MPLCONFIGDIR=/tmp/matplotlib \
PYTHONPYCACHEPREFIX=/tmp/jet_pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q tests/test_sae_analyze_sae_jet_response.py

PYTHONPYCACHEPREFIX=/tmp/jet_pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile evaluation/sae/analyze_sae_jet_response.py
```

Expected: the existing focused suite passes and compilation exits with status 0.

### Task 3: Replot and visually verify one representative case

**Files:**
- Regenerate: `evaluation/sae_jet_response/<run>/<date>/jet_difference_maps.png`

- [ ] **Step 1: Replot from saved fields**

Run the target analysis module with its existing run/output arguments plus `--replot`. This must read `jet_fields.nc`, `jet_diagnostics.nc`, and existing CSV inputs; it must not call forecast rollout inference.

- [ ] **Step 2: Inspect the representative PNG**

Check the full image and an approximately 183 mm-wide view for:

- no clipped title, row labels, map coordinates, colour-bar label, series labels, legend, or vector key;
- readable 8 pt-or-larger ticks/labels after width scaling;
- retained map-first hierarchy and balanced white space;
- unchanged data, colours, panel order, and PNG-only output.

- [ ] **Step 3: Run final verification**

Re-run both focused pytest files, Python compilation, and `git diff --check` for the writable test/plan files. Report regenerated output dimensions and state explicitly that `--replot` reused saved forecasts.
