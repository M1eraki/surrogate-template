# Online 2020 SAE feature-map design

## Goal

Extend `evaluation/sae/plot_sae_feature_maps.py` with an online mode that uses the trained forecast model and
`data/sae/layer7_graphcast_strict/dict_m4096_k64/sae_best.pt` to calculate SAE activations for all 1,464 six-hourly test snapshots in 2020. The script then ranks features and draws the leading 20 maps without writing an activation cache, atlas, or temporal series.

The existing atlas-backed behavior remains the default so current commands and figures remain reproducible.

## User interface

The script accepts an environment variable `MODE`:

- `MODE=atlas` is the default and retains the existing `ATLAS` workflow.
- `MODE=online` runs the forecast model and SAE directly over the requested split.

Online mode uses these environment variables:

- `SAE_PATH`: trained SAE checkpoint; defaults to the strict GraphCast `m=4096, k=64` `sae_best.pt`.
- `META_PATH`: matching strict training metadata, used to validate normalization provenance and load any normalization metadata required by the SAE mode.
- `TRAINING_RUN_DIR`: original trained forecast-model run.
- `CKPT_PATH`: forecast checkpoint; defaults to `<TRAINING_RUN_DIR>/best.ckpt`.
- `LOAD_EMA`: whether to load forecast EMA weights; defaults to enabled.
- `SPLIT`: dataset split; online mode initially supports `test` and defaults to `test`.
- `ONLINE_BATCH_SIZE`: number of forecast snapshots per forward pass; defaults to 16.
- `ONLINE_NUM_WORKERS`: DataLoader worker count; defaults to 8.
- `DEVICE`: optional explicit Torch device; otherwise CUDA is used when available.
- `ONLINE_START_TIME` and `ONLINE_END_TIME`: half-open analysis-time interval; default to `2020-01-01` and `2021-01-01`.

Existing plotting variables such as `N_FEATURES`, `RANK_BY`, `FIELD`, `UPSAMPLE`, `UPSAMPLE_METHOD`, and `OUTPUT_PATH` apply identically in both modes.

The intended command is:

```bash
MODE=online \
SAE_PATH=data/sae/layer7_graphcast_strict/dict_m4096_k64/sae_best.pt \
META_PATH=data/sae/layer7_graphcast_strict/train_meta.npz \
SPLIT=test \
N_FEATURES=20 \
RANK_BY=total \
FIELD=geo_mean \
UPSAMPLE=1 \
UPSAMPLE_METHOD=bilinear \
OUTPUT_PATH=evaluation/sae_feature_maps_k64_test2020_graphcast_strict_best_online.png \
python -m evaluation.sae.plot_sae_feature_maps
```

## Data and model path

Online mode resolves the original forecast run configuration so it uses the same data variables, preprocessing pipeline, network architecture, and test Zarr as forecast-model training and activation caching. It reuses the deterministic test DataLoader construction and the exact forward-input construction from `MyModel.interpret.cache_activations`:

1. Instantiate the configured data module and build the test dataset.
2. Iterate it without shuffling or dropping the final batch.
3. Load the original forecast checkpoint with the requested EMA setting.
4. Attach `ActivationRecorder` to zero-based block index 7.
5. For each batch, preprocess `state[:, :-1]`, execute the first forecast-network forward pass, and capture the residual stream shaped `(batch, 512, 1024)`.

The configured test store contains both 2020 and 2021. Online mode decodes each sample's last input-state timestamp, selects the half-open interval `[2020-01-01, 2021-01-01)` before forecast inference, and then requires exactly 1,464 selected snapshots. It reports the first and last selected timestamps. A different selected count is treated as an input error rather than silently producing a partial-year figure.

## SAE normalization and encoding

The SAE checkpoint and metadata must declare the same normalization mode. For the strict GraphCast checkpoint, the expected mode is `sample_centered_unit_norm_online`.

Each raw hidden batch is normalized with `normalise_activations` using the SAE checkpoint's declared mode before flattening to `(batch * 512, 1024)`. The normalized vectors are passed to `sae.encode`, then reshaped to `(batch, 512, 4096)`. This preserves the same mathematical input space used by strict SAE training and cached evaluation.

Online mode rejects mismatched layer width, token count, normalization metadata, dictionary width, checkpoint provenance, or non-finite activations with a clear error.

## Streaming accumulation

The complete `(1464, 512, 4096)` activation tensor is never retained. For each encoded batch, the script updates CPU accumulators equivalent to `feature_atlas.py`:

- `act_sum (4096,)`: activation sum over time and tokens;
- `fire_count (4096,)`: nonzero count over time and tokens;
- `act_max (4096,)`: maximum activation over time and tokens;
- `geo_sum (4096, 512)`: activation sum over time at each token;
- `geo_fire (4096, 512)`: firing count over time at each token.

After all 1,464 snapshots:

- `geo_mean = geo_sum / 1464`, reshaped to `(4096, 32, 16)`;
- `geo_rate = geo_fire / 1464`, reshaped to `(4096, 32, 16)`;
- `fire_rate = fire_count / (1464 * 512)`;
- `mean_act = act_sum / fire_count` where `fire_count > 0`;
- `max_act = act_max`.

The resulting in-memory dictionary has the same keys and shapes used by the current atlas plotting path. `RANK_BY=total` therefore remains exactly

\[
S_j = \sum_t \sum_p A(t,p,j),
\]

and selects the 20 features with the largest total activation over all 2020 six-hourly times and all 512 tokens.

No `test.npy`, `atlas.npz`, or `series.npy` is written. Only the requested PNG and its existing CSV companion are saved.

## Compatibility and structure

Online acquisition and accumulation are isolated behind a function that returns the same atlas-like dictionary as `_load_atlas`. The existing selection, interpolation, layout, colorbar, PNG, and CSV code then follows a shared path. This avoids maintaining separate ranking or plotting implementations.

`MODE=atlas` must not import or initialize Torch, Lightning, the forecast model, or the data module. Existing atlas commands retain their current performance and outputs.

## Progress and resource behavior

The script logs:

- forecast checkpoint and EMA setting;
- SAE checkpoint and normalization mode;
- split, expected number of snapshots, batch size, and device;
- processed snapshot count at regular intervals;
- final atlas-like tensor shapes and selected features.

All large batch tensors stay on the selected compute device only until their reductions are formed. Accumulators remain on CPU, matching `feature_atlas.py`, so GPU memory is dominated by one forecast batch, its block-7 hidden state, and one sparse SAE activation batch.

## Validation

Tests cover:

1. `MODE=atlas` remains the default.
2. Invalid modes fail clearly.
3. Online accumulation produces the same statistics as a reference full-tensor calculation on a small synthetic example.
4. Samples outside `[2020-01-01, 2021-01-01)` are excluded before inference and the 1,464 selected-snapshot requirement is enforced.
5. SAE and metadata normalization mismatches fail.
6. Ranking an online atlas-like dictionary uses the existing `RANK_BY=total` logic.
7. Online mode does not call `np.save`, `np.savez`, or create cache/atlas outputs.

A lightweight integration test uses mocked model, loader, recorder, and SAE objects. A real smoke command may cap the loader for development, but the production online command must process and report all 1,464 test snapshots before the figure is considered valid.
