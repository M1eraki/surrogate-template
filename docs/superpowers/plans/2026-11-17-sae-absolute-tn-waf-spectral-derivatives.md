# SAE Absolute T-N WAF Spectral Derivatives Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the absolute 250 hPa T-N WAF finite differences with full-spectrum windspharm gradient and divergence operators while preserving all existing inputs, masks, outputs, and figures.

**Architecture:** Keep the public xarray interface and stack arbitrary leading dimensions into windspharm's `(latitude, longitude, sample)` layout. Use one `VectorWind` object as the scalar-gradient transform workspace, construct the T-N flux from physical spectral gradients, then create a second `VectorWind` from the raw flux components to calculate spectral divergence before the existing final mask.

**Tech Stack:** Python 3.12, NumPy, xarray, windspharm/pyspharm, pytest.

---

## File map

- Modify `evaluation/sae/analyze_sae_absolute_tn_waf.py`: spectral layout helpers, streamfunction configuration, gradient-based T-N tensor, flux-vector divergence, and metadata.
- Modify `tests/test_sae_analyze_sae_absolute_tn_waf.py`: operator-call contract, layout round trip, post-divergence mask, real windspharm smoke test, and removal of the finite-difference contract.
- Verify `tests/test_sae_export_sae_dynamics_6hourly.py`, `tests/test_sae_plot_sae_absolute_tn_waf.py`, `tests/test_sae_analyze_sae_tn_waf.py`, and `tests/test_sae_plot_sae_dynamics.py`: unchanged integration behavior.

`evaluation` is a workspace symlink to
`/net/libre/camelot/chaopeng.ji/MyModel/evaluation` and is not tracked by this
Git repository. Edits must use the resolved target path with `apply_patch`;
never replace or rewrite the symlink.

### Task 1: Lock the spectral operator contract with failing tests

**Files:**
- Modify: `tests/test_sae_analyze_sae_absolute_tn_waf.py:75-150`

- [ ] **Step 1: Update the streamfunction stub to require the agreed spectral configuration**

Replace the existing `VectorWindStub` in
`test_streamfunction_preserves_leading_dimensions` with:

```python
class VectorWindStub:
    settings = []

    def __init__(self, u, v, *, gridtype, rsphere):
        self.u = u
        self.v = v
        self.settings.append((gridtype, rsphere))

    def streamfunction(self, truncation=None):
        assert truncation is None
        return self.u + self.v
```

After the existing dimension/value assertions, add:

```python
assert VectorWindStub.settings == [("regular", absolute.EARTH_RADIUS_M)]
```

- [ ] **Step 2: Replace the finite-difference derivative test with a spectral call-order test**

Delete `test_periodic_longitude_derivative_matches_sine` and add:

```python
def test_raw_flux_uses_spectral_gradients_and_flux_divergence(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingVectorWind:
        instances = []

        def __init__(self, u, v, *, gridtype, rsphere):
            self.u = np.asarray(u)
            self.v = np.asarray(v)
            self.gradient_inputs = []
            self.divergence_calls = []
            self.settings = (gridtype, rsphere)
            self.instances.append(self)

        def gradient(self, scalar, truncation=None):
            assert truncation is None
            scalar = np.asarray(scalar)
            self.gradient_inputs.append(scalar.copy())
            return scalar + 1.0, scalar + 2.0

        def divergence(self, truncation=None):
            assert truncation is None
            self.divergence_calls.append(True)
            return self.u + self.v

    monkeypatch.setattr(absolute, "VectorWind", RecordingVectorWind)
    u = _field(3.0)
    v = _field(4.0)
    psi = _field(2.0)

    result = absolute.raw_tn_flux(u, v, psi)

    assert len(RecordingVectorWind.instances) == 2
    derivative_wind, flux_wind = RecordingVectorWind.instances
    assert len(derivative_wind.gradient_inputs) == 3
    assert derivative_wind.divergence_calls == []
    assert flux_wind.gradient_inputs == []
    assert flux_wind.divergence_calls == [True]
    assert derivative_wind.settings == ("regular", absolute.EARTH_RADIUS_M)
    assert flux_wind.settings == ("regular", absolute.EARTH_RADIUS_M)
    np.testing.assert_allclose(
        np.asarray(result["waf_divergence"]),
        np.asarray(result["waf_x"] + result["waf_y"]),
    )
```

This test proves that divergence belongs to a second object initialized from
`Wx_raw` and `Wy_raw`; it prevents the invalid attachment call
`vw.divergence(Wx_raw, Wy_raw)`.

- [ ] **Step 3: Add a test that requires removal of the finite-difference path**

```python
def test_absolute_waf_has_no_finite_difference_derivative_path() -> None:
    assert not hasattr(absolute, "_d_dlon")
    assert not hasattr(absolute, "_d_dlat")
```

- [ ] **Step 4: Run the three focused tests and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  -k 'streamfunction_preserves or spectral_gradients or no_finite_difference' \
  -q --no-cov
```

Expected: the streamfunction stub rejects missing `gridtype/rsphere`, the
spectral-call test observes no `gradient`/flux `VectorWind`, and the removal
test finds `_d_dlon` and `_d_dlat`.

### Task 2: Add reusable windspharm layout conversion

**Files:**
- Modify: resolved `evaluation/sae/analyze_sae_absolute_tn_waf.py:35-165`
- Test: `tests/test_sae_analyze_sae_absolute_tn_waf.py`

- [ ] **Step 1: Add spectral constants**

Near `EARTH_RADIUS_M`, add:

```python
SPECTRAL_GRIDTYPE = "regular"
SPECTRAL_TRUNCATION = None
```

- [ ] **Step 2: Add stack and restore helpers**

Add before `streamfunction`:

```python
def _stack_spectral(
        *fields: xr.DataArray,
) -> tuple[list[np.ndarray], xr.DataArray, tuple[str, ...], bool]:
    if not fields:
        raise ValueError("At least one spectral field is required.")
    aligned = xr.align(
        *(standardize_grid(field) for field in fields), join="exact"
    )
    original_dims = tuple(aligned[0].dims)
    leading = [dim for dim in original_dims
               if dim not in ("latitude", "longitude")]
    added = not leading
    if added:
        aligned = tuple(
            field.expand_dims(_single_sample=[0]) for field in aligned
        )
        leading = ["_single_sample"]
    stacked = [
        field.stack(sample=leading).transpose(
            "latitude", "longitude", "sample"
        )
        for field in aligned
    ]
    arrays = [np.asarray(field.values, dtype=float) for field in stacked]
    return arrays, stacked[0], original_dims, added


def _restore_spectral(
        values: np.ndarray,
        template: xr.DataArray,
        original_dims: tuple[str, ...],
        added: bool,
        name: str,
) -> xr.DataArray:
    result = xr.DataArray(
        np.asarray(values), dims=template.dims, coords=template.coords,
        name=name,
    ).unstack("sample")
    if added:
        result = result.isel(_single_sample=0, drop=True)
    return result.transpose(*original_dims)
```

- [ ] **Step 3: Configure streamfunction with the same sphere and full spectrum**

Refactor `streamfunction` to use the helpers and call:

```python
(arrays, template, original_dims, added) = _stack_spectral(u, v)
values = VectorWind(
    arrays[0], arrays[1],
    gridtype=SPECTRAL_GRIDTYPE,
    rsphere=EARTH_RADIUS_M,
).streamfunction(truncation=SPECTRAL_TRUNCATION)
result = _restore_spectral(
    values, template, original_dims, added, "streamfunction"
)
```

Keep the existing units and long name and change the method attribute to:

```python
"windspharm.standard.VectorWind.streamfunction; regular grid; full spectrum"
```

- [ ] **Step 4: Run the streamfunction test and verify GREEN**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  -k 'streamfunction_preserves' -q --no-cov
```

Expected: PASS with the arbitrary leading dimensions restored and one recorded
regular-grid, 6371000 m `VectorWind` instance.

### Task 3: Replace the T-N finite differences with spectral gradients

**Files:**
- Modify: resolved `evaluation/sae/analyze_sae_absolute_tn_waf.py:153-238`
- Test: `tests/test_sae_analyze_sae_absolute_tn_waf.py`

- [ ] **Step 1: Remove `_d_dlon` and `_d_dlat`**

Delete both helper definitions. No finite-difference derivative remains in this
module.

- [ ] **Step 2: Replace the derivative core of `raw_tn_flux`**

Keep grid standardization, broadcasting, units, finite-value validation, and
the separate final mask. Replace the NumPy derivative block with:

```python
arrays, template, original_dims, added = _stack_spectral(
    u_base, v_base, psi_prime
)
U, V, psi = arrays
lat_rad = np.deg2rad(np.asarray(template["latitude"], dtype=float))
cos_lat = np.cos(lat_rad)[:, None, None]
speed = np.hypot(U, V)

derivative_wind = VectorWind(
    U, V,
    gridtype=SPECTRAL_GRIDTYPE,
    rsphere=EARTH_RADIUS_M,
)
gx, gy = derivative_wind.gradient(
    psi, truncation=SPECTRAL_TRUNCATION
)
dgx_dx, _ = derivative_wind.gradient(
    gx, truncation=SPECTRAL_TRUNCATION
)
dgy_dx, dgy_dy = derivative_wind.gradient(
    gy, truncation=SPECTRAL_TRUNCATION
)

term_xx = gx ** 2 - psi * dgx_dx
term_xy = gx * gy - psi * dgy_dx
term_yy = gy ** 2 - psi * dgy_dy
coefficient = PRESSURE_FACTOR * cos_lat / (
    2.0 * np.maximum(speed, 1.0e-6)
)
waf_x = coefficient * (U * term_xx + V * term_xy)
waf_y = coefficient * (U * term_xy + V * term_yy)
if not np.isfinite(waf_x).all() or not np.isfinite(waf_y).all():
    raise AbsoluteTnWafError(
        "Raw T-N flux is non-finite before spectral divergence."
    )

divergence = VectorWind(
    waf_x, waf_y,
    gridtype=SPECTRAL_GRIDTYPE,
    rsphere=EARTH_RADIUS_M,
).divergence(truncation=SPECTRAL_TRUNCATION)
```

Restore all three arrays with `_restore_spectral` rather than manually
constructing them from raw dimensions:

```python
result = xr.Dataset({
    "waf_x": _restore_spectral(
        waf_x, template, original_dims, added, "waf_x"
    ),
    "waf_y": _restore_spectral(
        waf_y, template, original_dims, added, "waf_y"
    ),
    "waf_divergence": _restore_spectral(
        divergence, template, original_dims, added, "waf_divergence"
    ),
})
```

Retain the existing whole-dataset finite-value check after restoration.

- [ ] **Step 3: Add method metadata to the raw fields**

For every WAF variable add:

```python
"derivative_method": "windspharm spherical-harmonic operators",
"spectral_gridtype": SPECTRAL_GRIDTYPE,
"spectral_truncation": "none",
"spectral_rsphere_m": EARTH_RADIUS_M,
```

- [ ] **Step 4: Run the spectral call and existing mask tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  -k 'spectral_gradients or no_finite_difference or raw_flux or common_background or final_mask' \
  -q --no-cov
```

Expected: PASS. The recording stub observes three scalar gradients, a separate
flux-vector divergence object, and post-divergence masking.

### Task 4: Verify the real windspharm path and provenance

**Files:**
- Modify: `tests/test_sae_analyze_sae_absolute_tn_waf.py`
- Modify: resolved `evaluation/sae/analyze_sae_absolute_tn_waf.py:472-505`

- [ ] **Step 1: Add a real 32 x 64 spectral smoke test**

Add a test that does not monkeypatch `VectorWind`:

```python
def test_real_windspharm_spectral_flux_is_finite_on_production_grid() -> None:
    absolute.require_windspharm()
    u = _field(20.0)
    v = _field(0.0)
    lon2d, lat2d = np.meshgrid(
        np.deg2rad(LONGITUDE), np.deg2rad(LATITUDE)
    )
    psi = u.copy(data=(
        2.0e7 * np.cos(lat2d) * np.sin(6.0 * lon2d)
    )[None])

    raw = absolute.raw_tn_flux(u, v, psi)

    assert raw["waf_x"].dims == psi.dims
    assert bool(np.isfinite(raw.to_array()).all())
    assert float(abs(raw["waf_divergence"]).max()) > 0.0
```

- [ ] **Step 2: Run the smoke test before metadata changes**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py::test_real_windspharm_spectral_flux_is_finite_on_production_grid \
  -q --no-cov
```

Expected: PASS only after Task 3; this validates the installed compiled
windspharm/pyspharm implementation rather than a mock.

- [ ] **Step 3: Replace global derivative metadata**

In `_global_attrs`, replace the finite-difference description with:

```python
"derivatives": (
    "windspharm spherical-harmonic gradient and divergence; "
    "regular grid; full spectrum"
),
"spectral_gridtype": SPECTRAL_GRIDTYPE,
"spectral_truncation": "none",
"spectral_rsphere_m": EARTH_RADIUS_M,
```

Keep `mask_stage` unchanged.

- [ ] **Step 4: Extend the output contract test**

In `test_write_outputs_records_contract_and_respects_overwrite`, add:

```python
with xr.open_dataset(paths[0]) as stored:
    assert "spherical-harmonic" in stored.attrs["derivatives"]
    assert stored.attrs["spectral_gridtype"] == "regular"
    assert stored.attrs["spectral_truncation"] == "none"
    assert stored.attrs["spectral_rsphere_m"] == pytest.approx(
        absolute.EARTH_RADIUS_M
    )
```

- [ ] **Step 5: Run the complete calculator test file**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py -q --no-cov
```

Expected: all calculator tests pass.

### Task 5: Full regression and delivery checks

**Files:**
- Verify all files listed in the file map.

- [ ] **Step 1: Compile the changed modules**

Run:

```bash
PYTHONPYCACHEPREFIX=/tmp/mymodel-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/analyze_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py
```

Expected: exit code 0.

- [ ] **Step 2: Run the complete related regression suite**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_export_sae_dynamics_6hourly.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py \
  -q --no-cov
```

Expected: zero failures. Report deprecation or binary-compatibility warnings
separately from failures.

- [ ] **Step 3: Check formatting and finite-difference removal**

Run:

```bash
rg -n "_d_dlon|_d_dlat|periodic centered longitude|numpy gradient" \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/analyze_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py

rg -n "[[:blank:]]+$" \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/analyze_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py
```

Expected: both searches return no matches.

- [ ] **Step 4: Verify the production preflight remains explicit**

Run:

```bash
MPLCONFIGDIR=/tmp/mymodel-mplconfig \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m \
  evaluation.sae.analyze_sae_absolute_tn_waf \
  --init-group blocking --n-top 10
```

Expected in the current workspace: the existing export is rejected because it
lacks `u250/v250`, with an instruction to rerun
`evaluation.sae.export_sae_dynamics_6hourly --overwrite`. No partial WAF output
is written.

- [ ] **Step 5: Record the implementation state without touching unrelated work**

Run:

```bash
git status --short
```

Do not stage, restore, or delete any unrelated user changes. Because the
production module is outside the Git worktree through the `evaluation`
symlink, report its resolved path explicitly in the handoff rather than
claiming it is included in a repository commit.
