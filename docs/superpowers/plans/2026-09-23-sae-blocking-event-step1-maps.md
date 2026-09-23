# SAE Blocking-Event Step-1 Maps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `evaluation.sae.plot_sae_single_feature` to draw one selected SAE feature during the first six-hour forward pass for every Ural blocking event, using seven panels with independent color scales.

**Architecture:** Keep the existing atlas path behind `MODE=atlas` and add an event path behind default `MODE=events`. Event mode loads raw analysis states, runs the existing deterministic preprocessing and network once per event under `ActivationRecorder`, normalizes the captured block output with cache metadata, SAE-encodes it, and sends the selected token map to a dedicated renderer.

**Tech Stack:** Python, PyTorch, NumPy, pandas, xarray/zarr, Matplotlib/Cartopy, Hydra/OmegaConf, pytest.

---

### Task 1: Event metadata and analysis-state selection

**Files:**
- Modify: `evaluation/sae/plot_sae_single_feature.py`
- Create: `tests/test_plot_sae_single_feature.py`

- [ ] **Step 1: Write failing tests for event parsing and state lookup**

```python
def test_load_events_preserves_order_and_adds_initialization_hour(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame({
        "event_id": [2, 1],
        "start_date": ["2020-06-06", "2020-05-24"],
    }).to_csv(path, index=False)

    events = _load_events(path, init_hour=6)

    assert events["event_id"].tolist() == [2, 1]
    assert events["init_time"].tolist() == [
        pd.Timestamp("2020-06-06T06:00:00"),
        pd.Timestamp("2020-05-24T06:00:00"),
    ]


def test_select_analysis_state_requires_one_exact_timestamp():
    ds = _tiny_analysis_dataset()
    state = _select_analysis_state(
        ds, "truth", pd.Timestamp("2020-05-24T00:00:00")
    )
    assert state.shape == (2, 3, 4, 2)
    with pytest.raises(KeyError, match="not found"):
        _select_analysis_state(
            ds, "truth", pd.Timestamp("2020-05-25T00:00:00")
        )
```

- [ ] **Step 2: Run the focused tests and confirm RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_plot_sae_single_feature.py -q
```

Expected: collection or assertion failure because `_load_events`, `_open_analysis`, and `_select_analysis_state` do not exist.

- [ ] **Step 3: Implement the parsing and lookup helpers**

Add helpers with these contracts:

```python
def _load_events(path: Path, init_hour: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Events CSV not found: {path}")
    events = pd.read_csv(path)
    required = {"event_id", "start_date"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Events CSV is missing columns: {sorted(missing)}")
    start = pd.to_datetime(events["start_date"], errors="raise")
    events = events.copy()
    events["init_time"] = start + pd.to_timedelta(init_hour, unit="h")
    return events


def _select_analysis_state(
        dataset: xr.Dataset,
        state_var: str,
        init_time: pd.Timestamp,
) -> np.ndarray:
    times = pd.DatetimeIndex(pd.to_datetime(dataset["time"].values))
    matches = np.flatnonzero(times == init_time)
    if matches.size != 1:
        reason = "not found" if matches.size == 0 else "appears more than once"
        raise KeyError(f"init_time={init_time.isoformat()} {reason} in analysis")
    return np.asarray(
        dataset[state_var].isel(time=int(matches[0])).load().values,
        dtype=np.float32,
    )
```

`_open_analysis` must check the path, open consolidated or unconsolidated zarr, prefer the `truth` data variable, and reject a dataset without a packed state variable or time coordinate.

- [ ] **Step 4: Run the focused tests and confirm GREEN**

Run the same pytest command. Expected: event parsing and state-selection tests pass.

- [ ] **Step 5: Commit Task 1**

```bash
git add evaluation/sae/plot_sae_single_feature.py tests/test_plot_sae_single_feature.py
git commit -m "test: define SAE event input handling"
```

### Task 2: First-forward SAE activation extraction

**Files:**
- Modify: `evaluation/sae/plot_sae_single_feature.py`
- Modify: `tests/test_plot_sae_single_feature.py`

- [ ] **Step 1: Write failing tests for token encoding and one forward call**

Use a tiny real `TopKSAE`, a recorder-compatible network containing one block,
and a fake forecast module whose preprocessing is the identity:

```python
def test_capture_event_feature_runs_network_once_and_keeps_token_order():
    module, counter = _fake_forecast_module()
    sae = _identity_topk_sae(n_input=2, n_dict=2, k=2)
    raw_state = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)

    field = _capture_event_feature(
        module=module,
        sae=sae,
        mean=torch.zeros(2),
        scale=1.0,
        raw_state=raw_state,
        feature=0,
        layer_index=0,
        device=torch.device("cpu"),
        token_grid_shape=(2, 2),
    )

    assert counter["calls"] == 1
    assert field.shape == (2, 2)
    np.testing.assert_array_equal(field.ravel(), [0.0, 1.0, 2.0, 3.0])
```

Add rejection tests for a wrong SAE width, wrong token count, and non-finite
captured activations.

- [ ] **Step 2: Run the new test and confirm RED**

Expected: failure because `_capture_event_feature` is missing.

- [ ] **Step 3: Implement one-forward capture**

The helper must follow the same normalization path as cache construction:

```python
def _capture_event_feature(...):
    state = torch.as_tensor(raw_state, dtype=torch.float32, device=device)
    state = state.unsqueeze(0).unsqueeze(0)
    input_tensor = module.pre_pipeline[module.pipeline_key](state)
    recorder = ActivationRecorder(
        module.network, layer_index=layer_index, keep_on_cpu=False
    )
    with torch.no_grad(), recorder:
        module.network(input_tensor)
    residual = recorder.activations
    normal = normalise_activations(residual, mean.to(residual), scale)
    acts, _ = sae.encode(normal.reshape(-1, normal.shape[-1]))
    selected = acts[:, feature].reshape(token_grid_shape)
    if not torch.isfinite(selected).all():
        raise ValueError("Captured SAE feature contains non-finite values")
    return selected.float().cpu().numpy()
```

Validate widths and token counts before reshape. The helper must never feed the
network output back into a second call.

- [ ] **Step 4: Run the tests and confirm GREEN**

Run the focused test file. Expected: all first-forward extraction tests pass.

- [ ] **Step 5: Commit Task 2**

```bash
git add evaluation/sae/plot_sae_single_feature.py tests/test_plot_sae_single_feature.py
git commit -m "feat: capture event-step SAE activations"
```

### Task 3: Seven-panel independent-scale rendering

**Files:**
- Modify: `evaluation/sae/plot_sae_single_feature.py`
- Modify: `tests/test_plot_sae_single_feature.py`

- [ ] **Step 1: Write a failing renderer test**

```python
def test_render_event_maps_uses_independent_color_limits(monkeypatch):
    fields = np.stack([
        np.full((2, 2), value, dtype=float)
        for value in (1, 2, 3, 4, 5, 6, 20)
    ])
    events = pd.DataFrame({
        "event_id": np.arange(1, 8),
        "init_time": pd.date_range("2020-01-01", periods=7),
    })

    figure, map_axes = _render_event_maps(
        fields, events, feature=9, atlas=_tiny_atlas(), upsample=False,
        show_colorbar=True,
    )

    assert len(map_axes) == 7
    assert [axis.collections[0].norm.vmax for axis in map_axes] == [
        1, 2, 3, 4, 5, 6, 20,
    ]
    assert all("Event" in axis.get_title() for axis in map_axes)
```

- [ ] **Step 2: Run the renderer test and confirm RED**

Expected: failure because `_render_event_maps` is missing.

- [ ] **Step 3: Implement the renderer**

Create a three-column grid using the existing Cartopy projection and
`_draw_map`. For each event, calculate its own `panel_max` and call
`figure.colorbar(mesh, ax=axis, fraction=0.035, pad=0.025)`. Hide unused map
axes, add a figure title naming the feature, and return both the figure and the
seven populated map axes so the independent scales remain directly testable.

- [ ] **Step 4: Run focused tests and confirm GREEN**

Expected: all renderer and earlier tests pass.

- [ ] **Step 5: Commit Task 3**

```bash
git add evaluation/sae/plot_sae_single_feature.py tests/test_plot_sae_single_feature.py
git commit -m "feat: render blocking-event SAE panels"
```

### Task 4: Mode dispatch, model loading, and end-to-end validation

**Files:**
- Modify: `evaluation/sae/plot_sae_single_feature.py`
- Modify: `tests/test_plot_sae_single_feature.py`

- [ ] **Step 1: Write failing mode and metadata-validation tests**

```python
def test_main_rejects_unknown_mode(monkeypatch):
    monkeypatch.setattr(single, "MODE", "unknown")
    with pytest.raises(ValueError, match="events or atlas"):
        single.main()


def test_validate_model_metadata_rejects_layer_checkpoint_and_ema_mismatch():
    with pytest.raises(ValueError, match="layer"):
        _validate_model_metadata(
            {"layer_index": 6, "ckpt_path": "best.ckpt", "load_ema": True},
            layer_index=7, ckpt_path=Path("best.ckpt"), load_ema=True,
        )
```

Add a dispatch test that monkeypatches `_events_main` and `_atlas_main` and
proves only the selected path runs.

- [ ] **Step 2: Run the mode tests and confirm RED**

Expected: failure because the dispatcher and metadata validator do not exist.

- [ ] **Step 3: Implement configuration, model loading, and dispatch**

Add environment constants for the approved defaults. Build the model config
with `OmegaConf.create`, resolve it through `resolve_forecast_config`, and load
the module with the existing `_load_module` helper:

```python
cfg = OmegaConf.create({
    "training_run_dir": str(TRAINING_RUN_DIR),
    "ckpt_path": str(CKPT_PATH),
    "load_ema": LOAD_EMA,
    "compile": False,
    "n_in_steps": 1,
    "n_out_steps": 1,
})
cfg = resolve_forecast_config(cfg)
module = _load_module(cfg).to(device)
```

`_events_main` loads atlas metadata for feature selection and coordinates,
loads SAE and normalization once, processes each event once, renders the
figure, and writes the approved default output. Move the old body into
`_atlas_main`. `main` validates `MODE` and dispatches.

- [ ] **Step 4: Run the focused suite and repository-adjacent tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_plot_sae_single_feature.py \
  tests/test_interpret_activation_data.py \
  tests/test_interpret_hooks.py \
  tests/test_interpret_sae.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Run static verification**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/sae/plot_sae_single_feature.py \
  tests/test_plot_sae_single_feature.py
git diff --check
```

Expected: both commands exit zero without diagnostics.

- [ ] **Step 6: Run one-event real-data smoke validation**

Create a temporary one-row events CSV copied from event 1 and run:

```bash
MODE=events FEATURE=3179 \
EVENTS_CSV=/tmp/ural_event_1.csv \
OUTPUT_PATH=/tmp/sae_feature_3179_event1_step1.png \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_single_feature
```

Expected: exactly one network forward call is reported, the timestamp is
`2020-05-24 00:00`, and the PNG exists with nonzero size.

- [ ] **Step 7: Run full seven-event output validation**

```bash
MODE=events FEATURE=3179 \
OUTPUT_PATH=evaluation/sae_feature_3179_ural_blocking_step1_l7.png \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_single_feature
```

Expected: seven event peaks are reported and the final PNG contains seven map
panels with separate colorbars.

- [ ] **Step 8: Commit Task 4**

```bash
git add evaluation/sae/plot_sae_single_feature.py tests/test_plot_sae_single_feature.py
git commit -m "feat: plot SAE activations for blocking events"
```
