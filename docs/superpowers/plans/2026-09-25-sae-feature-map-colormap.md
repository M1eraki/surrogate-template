# SAE Feature Map Colormap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render all SAE feature-map panels with Matplotlib's `YlGnBu` colormap.

**Architecture:** Change the colormap at the shared map-rendering boundary so both Cartopy and plain Matplotlib paths produce identical colors. Preserve all data processing, normalization, layout, and colorbar behavior.

**Tech Stack:** Python, Matplotlib, Cartopy (optional)

---

### Task 1: Change and verify the map colormap

**Files:**
- Modify: `evaluation/sae/plot_sae_feature_maps.py:507-530`

- [x] **Step 1: Change the Cartopy map branch**

Replace `cmap="Blues"` with `cmap="YlGnBu"` in the Cartopy `pcolormesh` call.

- [x] **Step 2: Change the fallback map branch**

Replace `cmap="Blues"` with `cmap="YlGnBu"` in the plain Matplotlib `pcolormesh` call.

- [x] **Step 3: Verify the implementation**

Run:

```bash
python -m py_compile evaluation/sae/plot_sae_feature_maps.py
python - <<'PY'
from pathlib import Path
source = Path("evaluation/sae/plot_sae_feature_maps.py").read_text()
assert source.count('cmap="YlGnBu"') == 2
assert 'cmap="Blues"' not in source
PY
```

Expected: both commands exit successfully without output.

- [x] **Step 4: Provide the regeneration command**

Give the environment assignments and module invocation as separate shell lines so the user can regenerate `evaluation/sae_feature_maps_k64_test2020.png`.
