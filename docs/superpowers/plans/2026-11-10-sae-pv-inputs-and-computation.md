# SAE PV Inputs and Computation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement strict input inspection/standardization and complete pressure-coordinate Ertel PV plus isentropic interpolation for the existing top-10 blocking and non-blocking SAE swap experiments.

**Architecture:** The two CLI stages resolve real experiment paths from YAML and write source-separated artifacts below `outputs/sae_pv/<init_group>/<case>/<run_id>/`. `pv_utils.py` contains numerical kernels independent of project/model imports. The current split-level exports are inspected honestly and rejected for PV because they lack temperature and at least three common pressure levels; no model rollout is started.

**Tech Stack:** Python, NumPy, xarray, pandas, PyYAML, netCDF4, pytest.

---

### Task 1: Define analytic contracts before implementation

**Files:**
- Create: `tests/test_sae_pv.py`
- Create: `evaluation/sae/pv_utils.py`

- [ ] Write tests for strict Pa/hPa and K/degC conversion.
- [ ] Write the spherical-vorticity test for `u=U0*cos(phi)` with relative RMS error below 1%.
- [ ] Write the resting stable-atmosphere PV sign/unit test.
- [ ] Write the complete-PV shear-term test whose expected result includes `du/dp*dtheta/dy`.
- [ ] Write isentropic interpolation tests for a unique crossing, exact hit, deduplicated shared hit, multiple crossings, no crossing, plateau, missing layer, and no extrapolation.
- [ ] Run the focused test file and verify collection fails because `pv_utils.py` does not yet exist.

### Task 2: Implement numerical PV utilities

**Files:**
- Create: `evaluation/sae/pv_utils.py`
- Test: `tests/test_sae_pv.py`

- [ ] Add documented constants `a`, `Omega`, `g`, `Rd`, `cp`, `p0`, and `kappa`.
- [ ] Implement explicit unit conversion without magnitude guessing.
- [ ] Implement masked coordinate derivatives, periodic global longitude handling, scalar spherical gradients, and full spherical relative vorticity.
- [ ] Implement the three-term pressure-coordinate Ertel PV in PVU, returning each term for validation.
- [ ] Implement column-wise isentropic interpolation without reordering theta, extrapolation, missing-layer bridging, arbitrary multi-crossing selection, or platform division.
- [ ] Implement cell areas and Original-only automatic theta selection using fixed-box area weighting and the documented tie rule.
- [ ] Run the focused analytic tests and verify they pass.

### Task 3: Add real experiment configuration and input inspection

**Files:**
- Create: `configs/sae_pv.yaml`
- Create: `evaluation/sae/01_prepare_inputs.py`
- Test: `tests/test_sae_pv.py`

- [ ] Record the actual blocking/non-blocking top-10 lifecycle run paths, current dynamics files, actual source names/gammas, event dates, variable mappings, units, regions, theta candidates, and 6-hour step.
- [ ] Implement `--config`, `--init-group`, optional `--case`, `--inspect-only`, and `--help`.
- [ ] Inspect source dimensions, coordinates, variables, units, pressure coverage, source metadata, and run provenance; write `inputs_manifest.json` even when required fields are missing.
- [ ] Support both current split-level mappings and future pressure-dimension exports without guessing variable names.
- [ ] On normal execution require temperature, U, and V from the same source at at least three identical levels, exact 6-hour valid times, and exact case/source selection.
- [ ] Standardize successful inputs to `(time, pressure, latitude, longitude)` float64 with K, m/s, Pa, sorted coordinates, and source-separated `normalized.nc` files without overwriting inputs.
- [ ] Run `--inspect-only` for both init groups and verify it reports the real missing temperature and insufficient two-level coverage without creating normalized data.

### Task 4: Compute complete PV and interpolate to an Original-selected isentrope

**Files:**
- Create: `evaluation/sae/02_compute_pv.py`
- Test: `tests/test_sae_pv.py`

- [ ] Implement the same common CLI and source/case discovery from stage-1 outputs.
- [ ] Require exact Original/Steered time, pressure, latitude, and longitude coordinate equality.
- [ ] Compute theta and the complete three-term PV on all pressure levels before interpolation.
- [ ] In auto mode score configured candidates from Original only inside the fixed analysis box and 150--500 hPa; apply the documented tie rule and limited-applicability flag.
- [ ] Use the selected theta for Original and every Steered source, write per-source `pv_isentropic.nc`, and write per-case `theta_selection.json` with candidate scores and pressure quantiles.
- [ ] Refuse cleanly when stage-1 normalized inputs do not exist; never substitute ERA5 temperature or generate synthetic results.
- [ ] Verify both scripts compile and expose `--help` without starting forecasts.

### Task 5: Final verification and honest data report

**Files:**
- Verify: `evaluation/sae/pv_utils.py`
- Verify: `evaluation/sae/01_prepare_inputs.py`
- Verify: `evaluation/sae/02_compute_pv.py`
- Verify: `configs/sae_pv.yaml`
- Verify: `tests/test_sae_pv.py`

- [ ] Re-run all focused analytic tests from the MyModel environment.
- [ ] Run input inspection for blocking and non-blocking and read the generated manifests.
- [ ] Confirm no `normalized.nc`, `pv_isentropic.nc`, or simulated forecast figure was created from incomplete inputs.
- [ ] Report actual variable provenance, missing fields, minimal exporter extension, and that theta/pressure range remain unavailable until same-source multilevel forecast T/U/V are exported.
