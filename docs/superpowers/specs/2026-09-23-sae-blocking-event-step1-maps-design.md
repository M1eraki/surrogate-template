# SAE Blocking-Event Step-1 Maps Design

## Goal

Extend `evaluation.sae.plot_sae_single_feature` so its default event mode
plots one selected SAE feature during the first model forward pass for each
Ural blocking event listed in
`evaluation/lime/ural_blocking_events_2020.csv`.

The figure answers where the feature activates while the deterministic model
uses the event start state to produce its first six-hour forecast. It does not
show the feature activation obtained by feeding the six-hour forecast back
into the model.

## User-visible modes

The script supports two explicit modes through `MODE`:

- `MODE=events` is the default. It runs the model on the blocking-event
  initial states and draws seven instantaneous activation maps in one figure.
- `MODE=atlas` preserves the existing behavior. It reads `atlas.npz` and
  draws the selected feature's long-term mean activation map without running
  the forecast model.

`FEATURE` keeps its current meaning. A supplied integer selects that SAE
dictionary feature. An empty value uses the existing reproducible random
selection from features whose atlas firing rate is at least `MIN_FIRE_RATE`.

## Event-mode inputs and defaults

Event mode uses the following environment-configurable paths and settings:

- `EVENTS_CSV` defaults to
  `evaluation/lime/ural_blocking_events_2020.csv`.
- `ANALYSIS_PATH` defaults to
  `/net/libre/camelot/chaopeng.ji/data/more_level_val_data/wb2_test_same_arch_64_32.zarr`.
- `TRAINING_RUN_DIR` defaults to `data/models/det_train_001`.
- `CKPT_PATH` defaults to `<TRAINING_RUN_DIR>/best.ckpt`.
- `META_PATH` defaults to `data/sae/layer7/train_meta.npz`.
- `SAE_PATH` defaults to `<DICT_DIR>/sae.pt`.
- `LOAD_EMA` defaults to true, matching the activation cache metadata.
- `DEVICE` defaults to CUDA when available and CPU otherwise.
- `EVENT_INIT_HOUR` defaults to 0, so a CSV date means 00 UTC.

The CSV must contain `event_id` and `start_date`. Rows retain their file order.
Each start date must resolve to exactly one timestamp in the analysis store.

## Model and SAE data flow

The implementation resolves the model and preprocessing pipeline from the
training run, then loads the deterministic checkpoint with the same EMA choice
used to build the SAE activation cache. It opens the analysis zarr once and
loads the raw state at each event's `start_date + EVENT_INIT_HOUR`.

Each event follows this path:

1. Add batch and one-step time dimensions to the raw analysis state.
2. Apply the forecast module's existing preprocessing pipeline.
3. Attach `ActivationRecorder` to `blocks[LAYER_INDEX]` and run the network
   once. The network completes the first six-hour prediction while the hook
   retains the block output computed from the true initial state.
4. Normalize the captured residual stream with the `mean` and `scale` from
   `META_PATH`, exactly as in activation-cache construction.
5. Encode all 512 token vectors with the trained TopK SAE.
6. Select `acts[:, FEATURE]` and reshape the flat token order to `(32, 16)`,
   corresponding to `(longitude, latitude)`.

The model, SAE, and analysis store are loaded once. Events may be processed
one at a time to keep peak device memory independent of the number of events.
No forecast zarr or intermediate activation cache is written.

Before inference, event mode validates that the cache metadata layer matches
`LAYER_INDEX`, that its checkpoint and EMA metadata match the selected model,
and that the SAE input width matches the captured residual width. A layer or
width mismatch is an error. Checkpoint or EMA disagreement is also an error in
this plotting workflow because comparing activations from another model would
make the map uninterpretable.

## Figure

Event mode creates one multi-panel figure in CSV row order. Seven events use a
three-column layout, leaving unused axes hidden. Every panel shows the same SAE
feature and includes:

- coastlines and geographic grid labels through the existing `_draw_map`
  helper;
- the event ID and start timestamp;
- the event-specific activation peak and its longitude/latitude;
- its own color normalization from zero to that event's peak;
- its own colorbar labelled `SAE activation`.

The color scales are deliberately independent. This makes each event's
footprint visible even when activation magnitudes differ substantially; panel
colors therefore cannot be compared as absolute magnitudes without reading
their colorbars.

`UPSAMPLE=1` retains the current display behavior by repeating each `32 x 16`
token value over its corresponding `2 x 2` cells on the model's `64 x 32`
grid. This changes display resolution only and adds no spatial information.

The default event output is
`evaluation/sae_feature_<FEATURE>_ural_blocking_step1_l<LAYER_INDEX>.png`.
`OUTPUT_PATH` and `SHOW_COLORBAR` remain configurable, and output stays at the
current 200 DPI. Atlas mode retains its current default output name and title.

## Error handling

The script fails with a specific message when:

- `MODE` is neither `events` nor `atlas`;
- an input path is missing;
- required CSV columns are absent, an event date is invalid, or a requested
  timestamp is not present exactly once in the analysis data;
- the selected feature is outside the dictionary;
- the checkpoint, EMA, layer, residual width, token count, or token grid does
  not match the SAE metadata and model assumptions;
- a captured activation contains non-finite values.

An all-zero feature map remains drawable by using the existing positive
fallback color ceiling, while the title reports a zero peak.

## Test strategy

Tests exercise small units without loading the real checkpoint or full zarr:

- event CSV parsing preserves row order and combines dates with the requested
  initialization hour;
- missing columns, invalid dates, duplicate analysis timestamps, and absent
  timestamps produce clear errors;
- captured `(1, 512, n_input)` residuals are normalized, SAE-encoded, selected,
  and reshaped to `(32, 16)` without changing token order;
- seven synthetic event fields create seven visible panels, hide unused axes,
  and give each panel an independent color limit and colorbar;
- atlas mode continues to select and draw the stored atlas field;
- a lightweight fake module, recorder-compatible block, and fake SAE verify
  that event mode captures the first forward call rather than encoding the
  forecast state in a second call.

A real-data smoke run uses one event and one explicitly selected feature on the
available device, then verifies that the PNG exists, is non-empty, and reports
the expected event timestamp. The full seven-event command is the final
end-to-end validation when the checkpoint and analysis store are available.

## Scope

This change visualizes the unmodified model's SAE activations. It does not
substitute the SAE reconstruction into the forecast, write forecast fields,
rank features by blocking relevance, compute event composites, or compare
activation magnitudes using a shared color scale.
