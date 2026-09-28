# SAE activation frequency and magnitude diagnostic

## Objective

Add a standalone analysis script for the trained layer-7 TopK SAE using the
'uncentered_rms' normalisation scheme, dictionary size 4096, and k=64. The
script diagnoses whether a feature has high total activation because it fires
frequently or because it fires strongly when active.

The analysis is restricted to calendar year 2020 in the test cache. Every
time-token vector has equal weight; no cosine-latitude weighting is applied.

## Inputs and validation

Defaults:

- cache: data/sae/layer7_uncentered_rms/test.npy
- metadata: data/sae/layer7_uncentered_rms/test_meta.npz
- checkpoint: data/sae/layer7_uncentered_rms/dict_m4096_k64/sae.pt
- interval: [2020-01-01T00, 2021-01-01T00)

The script will use load_sae_checkpoint, _decode_cache_times, and
_period_bounds from existing project code. It will verify:

- cache shape is (n_time, 512, 1024);
- metadata timestamps match the cache;
- metadata and checkpoint both record uncentered_rms;
- checkpoint dimensions are n_input=1024, n_dict=4096, and k=64;
- the selected period contains the expected 2020 snapshots.

The cache is already stored in the exact scalar-only normalised space used for
training. The script will not subtract a mean or apply any additional scaling.

## Streaming statistics

The script memory-maps the cache and processes a configurable number of
snapshots per batch. Each batch is reshaped from (B, 512, 1024) to
(B * 512, 1024) and passed to sae.encode under torch.no_grad().

For every feature, CPU float64 accumulators store:

- total activation;
- active count using the exact predicate acts > 0;
- maximum activation.

The full (n_time, 512, 4096) activation tensor is never materialised.

After processing, with N = n_snapshots * 512, the script computes:

- activation_frequency = n_active / N;
- conditional_mean_activation = total_activation / n_active;
- mean_activation = total_activation / N;
- max_activation.

Dead features remain in the output with zero frequency and
conditional_mean_activation = NaN.

## Ranking and outputs

Features are ranked in descending order of total activation with zero-based
feature IDs. The complete table and the leading 20 rows are deterministic.

The script writes:

- evaluation/sae_feature_activation_statistics_uncentered_rms_test2020.csv;
- evaluation/sae_activation_frequency_magnitude_uncentered_rms_test2020.png;
- evaluation/sae_top20_activation_decomposition_uncentered_rms_test2020.png.

No PDF files are produced.

The CSV contains rank, feature ID, total activation, activation frequency,
conditional mean activation, mean activation, maximum activation, active
count, and sample count for all 4096 features.

## Figures

The main figure contains every non-dead feature:

- logarithmic x-axis: activation frequency;
- y-axis: conditional mean activation;
- colour: log10(mean_activation);
- small transparent markers for all features;
- larger open markers with black outlines for the top 20;
- zero-based feature annotations with staggered offsets, using adjustText
  only if it is already installed;
- data-derived axis limits, light scientific grid, and a labelled colour bar;
- PNG output at at least 300 dpi.

The secondary figure has two vertically stacked panels and one shared
Rank-1-to-Rank-20 feature ordering:

- panel (a): activation frequency;
- panel (b): conditional mean activation;
- x-axis labels: feature IDs.

## Numerical diagnostics

The script prints the top-20 table and verifies for every non-dead feature:

mean_activation = activation_frequency * conditional_mean_activation.

It reports maximum absolute and relative differences, dead-feature count,
counts above firing rates 0.99 and 0.9, counts below 0.1 and 0.01, and the
requested quantiles for firing rate and non-dead conditional activation.

## Configuration and testing

Paths, time bounds, batch size, device, output paths, and plotting DPI use
environment variables consistent with the existing evaluation scripts.
Defaults select CUDA when available and otherwise CPU.

Unit tests will cover streaming accumulation, dead-feature handling, ranking,
the decomposition identity, 2020 interval selection, and rejection of
normalisation/checkpoint mismatches. A dry run on the real cache will validate
paths, shapes, metadata, checkpoint identity, and selected sample count without
performing full inference.
