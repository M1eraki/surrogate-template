# Ural Blocking Daily Maximum SAE Feature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate one two-row daily evolution figure per Ural blocking event, independently selecting the globally strongest strict-SAE feature at every 00 UTC state.

**Architecture:** Keep date parsing, event filtering, winner selection, unit conversion, and title formatting as pure functions. Reuse the established forecast-loading and layer-7 activation-capture helpers, the packed-analysis field reader, and the periodic bilinear map helper. The orchestration layer loads the model and SAE once, processes daily states sequentially, writes one PNG per event, and records changing feature identities in one CSV.

**Tech Stack:** Python, NumPy, pandas, xarray, PyTorch, Matplotlib, Cartopy, pytest

---

## File structure

- Create evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py for configuration, event processing, strict SAE encoding, plotting, and output.
- Create tests/test_sae_ural_blocking_daily_max_feature.py for pure behavior tests.
- Reuse evaluation/sae/plot_sae_single_feature.py for model loading, analysis-state selection, and first-forward activation capture.
- Reuse evaluation/sae/plot_sae_peak_feature_weather.py for packed Z500 reading and map decoration.
- Reuse evaluation/sae/plot_sae_feature_maps.py for periodic bilinear token-map restoration.

### Task 1: Specify pure event and winner behavior

**Files:**
- Create: tests/test_sae_ural_blocking_daily_max_feature.py
- Create later: evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py

- [ ] **Step 1: Write failing tests**

Add tests with these behaviors:

    def test_daily_times_include_start_and_end():
        actual = daily_times("2020-05-24", "2020-05-28")
        assert actual.astype("datetime64[D]").astype(str).tolist() == [
            "2020-05-24", "2020-05-25", "2020-05-26",
            "2020-05-27", "2020-05-28",
        ]
        assert np.all(
            actual.astype("datetime64[h]").astype(int) % 24 == 0
        )

    def test_select_daily_winner_uses_global_token_feature_maximum():
        acts = np.zeros((512, 4), dtype=np.float32)
        acts[9, 1] = 4.0
        acts[300, 3] = 7.0
        feature, token, peak, token_map = select_daily_winner(acts)
        assert (feature, token, peak) == (3, 300, 7.0)
        np.testing.assert_array_equal(token_map, acts[:, 3].reshape(32, 16))

    def test_filter_events_accepts_requested_ids_and_preserves_order():
        events = pd.DataFrame({"event_id": [1, 2, 7]})
        actual = filter_events(events, "7,1")
        assert actual["event_id"].tolist() == [1, 7]

    def test_geopotential_height_divides_by_standard_gravity():
        geopotential = np.asarray([0.0, 9806.65], dtype=np.float64)
        np.testing.assert_allclose(
            geopotential_to_height(geopotential), [0.0, 1000.0]
        )

    def test_restore_feature_map_uses_bilinear_model_grid():
        token_map = np.full((32, 16), 2.5, dtype=np.float32)
        actual = restore_feature_map(token_map)
        assert actual.shape == (64, 32)
        np.testing.assert_allclose(actual, 2.5)

    def test_panel_title_contains_only_the_date():
        assert panel_title(np.datetime64("2020-05-24T00")) == "2020-05-24"

- [ ] **Step 2: Verify RED**

Run:

    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python         -m pytest --no-cov -q         tests/test_sae_ural_blocking_daily_max_feature.py

Expected: collection fails because the new module does not exist.

- [ ] **Step 3: Commit the failing tests only**

    git add tests/test_sae_ural_blocking_daily_max_feature.py
    git commit -m "test: specify daily blocking SAE feature evolution"

### Task 2: Implement data selection and daily strict-SAE analysis

**Files:**
- Create: evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py
- Test: tests/test_sae_ural_blocking_daily_max_feature.py

- [ ] **Step 1: Add configuration defaults**

Set defaults for:

- EVENTS_CSV: evaluation/lime/ural_blocking_events_2020.csv
- ANALYSIS_PATH: wb2_test_same_arch_64_32.zarr
- TRAINING_RUN_DIR: data/models/det_train_001
- CKPT_PATH: best.ckpt
- CACHE_DIR: data/sae/layer7_graphcast_strict
- META_PATH: train_meta.npz
- SAE_PATH: dict_m4096_k64/sae_best.pt
- OUTPUT_DIR: evaluation/sae_ural_blocking_daily_max_feature_graphcast_strict
- LAYER_INDEX=7, LOAD_EMA=1, EVENT_IDS empty, PLOT_DPI=200

- [ ] **Step 2: Implement the pure helpers**

Implement:

    def daily_times(start_date, end_date):
        start = pd.Timestamp(start_date).normalize()
        end = pd.Timestamp(end_date).normalize()
        if pd.isna(start) or pd.isna(end) or end < start:
            raise ValueError("Event dates must be valid and ordered.")
        return pd.date_range(start, end, freq="1D").to_numpy()

    def filter_events(events, requested):
        if not requested.strip():
            return events.reset_index(drop=True)
        ids = {int(value.strip()) for value in requested.split(",")}
        missing = sorted(ids.difference(events["event_id"]))
        if missing:
            raise ValueError("Unknown EVENT_IDS: " + ", ".join(map(str, missing)))
        return events.loc[events["event_id"].isin(ids)].reset_index(drop=True)

    def select_daily_winner(activations):
        values = np.asarray(activations)
        if values.ndim != 2 or values.shape[0] != 512:
            raise ValueError("Expected activations shaped (512, n_dict).")
        flat = int(np.argmax(values))
        token, feature = np.unravel_index(flat, values.shape)
        return (
            int(feature), int(token), float(values[token, feature]),
            values[:, feature].reshape(32, 16),
        )

    def geopotential_to_height(values):
        return np.asarray(values, dtype=np.float64) / 9.80665

    def restore_feature_map(token_map):
        values = np.asarray(token_map)
        if values.shape != (32, 16):
            raise ValueError("Expected a token map shaped (32, 16).")
        return _to_model_grid(values[None], method="bilinear")[0]

    def panel_title(timestamp):
        return pd.Timestamp(timestamp).strftime("%Y-%m-%d")

- [ ] **Step 3: Implement input validation and orchestration**

Validate CSV columns event_id, start_date, and end_date. Load training
normalisation metadata and requested SAE checkpoint. Require the metadata and
SAE normalization modes to match and require the strict online mode. Load the
forecast model once.

For each inclusive event day, select the exact 00 UTC truth state, call
_capture_event_activations, select the daily winner, and bilinearly restore its
token map with:

    _to_model_grid(token_map[None], method="bilinear")[0]

Read geopotential at 500 hPa for the same exact timestamps with _read_field and
convert it to height.

- [ ] **Step 4: Verify GREEN for pure tests**

Run the Task 1 test command. Expected: all tests pass.

### Task 3: Implement two-row event figures and summaries

**Files:**
- Modify: evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py
- Test: tests/test_sae_ural_blocking_daily_max_feature.py

- [ ] **Step 1: Implement event plotting**

Create 2 by N projected axes. Use YlGnBu for nonnegative activations and
viridis for geopotential height. Compute one Normalize per row from all dates
in the event. Draw coastlines, suppress grid lines, show longitude labels only
on the lower row and latitude labels only in the first column.

Call panel_title for every axis title so each title contains only YYYY-MM-DD.
Use row labels outside the first column and one shared colorbar at the right of
each row. Save a white-background PNG whose filename contains the event ID,
start date, and end date.

- [ ] **Step 2: Write the combined summary CSV**

Accumulate event_id, date, selected_feature, max_activation, peak_token,
peak_lon, peak_lat, and output_file for all processed days. Write
daily_max_features.csv in OUTPUT_DIR.

- [ ] **Step 3: Run focused and related tests**

    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python         -m pytest --no-cov -q         tests/test_sae_ural_blocking_daily_max_feature.py         tests/test_sae_feature_map_axes.py

Expected: all tests pass.

- [ ] **Step 4: Compile the new files**

    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python         -m py_compile         evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py         tests/test_sae_ural_blocking_daily_max_feature.py

Expected: exit code zero with no output.

- [ ] **Step 5: Run a one-event smoke test**

Run the module with EVENT_IDS=1 and a temporary output directory. Confirm one
PNG and one CSV are written, five daily columns are used, every activation map
has shape (64, 32), and every title is a date.

- [ ] **Step 6: Commit tracked tests without touching unrelated changes**

The evaluation directory is an external symbolic-link target and is not tracked
by this repository. Commit only the tracked test file:

    git add tests/test_sae_ural_blocking_daily_max_feature.py
    git commit -m "feat: add daily blocking SAE feature evolution plots"
