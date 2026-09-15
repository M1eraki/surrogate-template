# SAE Area-Weighted Temporal Spectrum Design

## Goal

Determine whether the learned features of the main layer-7 sparse
autoencoder contain concentrated temporal power at atmospheric daily and
seasonal timescales. The primary result is a Figure 2A-style population
spectrum of area-weighted global-mean feature activation.

The analysis is restricted to the trained `n_dict=4096`, `k=32` SAE under
`data/sae/layer7/dict_m4096_k32`. It does not include the C1 random-model
control, the C2 frozen-dictionary control, or an unweighted replication.

The supported scientific claim is deliberately limited: periodic structure
is present in the trained model's internal feature representation. Without
the excluded controls, the result will not be described as evidence that the
periodicity was created uniquely by model training or is absent from the
input data.

## Components

Add these files:

```text
configs/sae_spectrum.yaml
scripts/sae_temporal_spectrum.py
tests/test_sae_temporal_spectrum.py
```

The Hydra configuration defines the activation cache, cache metadata, SAE
checkpoint, output directory, encoding batch size, six-hour sample interval,
period limits, target periods, and output controls. The script contains two
separable stages: construction of the area-weighted feature time series and
calculation and plotting of the temporal spectra.

The new workflow does not modify or consume the existing unweighted
`atlas/series.npy`. It re-encodes the normalized activation cache because the
stored unweighted time series does not retain enough spatial information to
apply latitude weights after the fact.

## Area-Weighted Global Mean

Load the normalized cache, its token coordinates, and the trained SAE. For
each cache batch, encode all token vectors and reshape the feature
activations to:

```text
(snapshot, token, feature)
```

For token latitude `phi_i`, define the normalized cell-area weight:

```text
w_i = cos(phi_i) / sum_j cos(phi_j)
```

Longitudes are uniformly spaced, so no additional longitude factor is
needed. Validate that every latitude is finite, every raw weight is positive,
and the normalized weights sum to one. The feature series is:

```text
global_activation[t, f] = sum_i w_i * activation[t, i, f]
```

Write the transposed float32 array with shape
`(n_features, n_snapshots)` to:

```text
data/sae/layer7/dict_m4096_k32/spectrum/
    area_weighted_series.npy
```

Write through a temporary sibling and atomically rename it after all
snapshots have been encoded. Refuse to replace an existing completed series
unless `overwrite=true`. The encoding stage never computes or writes an
unweighted series.

## Time Axis

Use a configured physical sampling interval of six hours, equivalent to four
samples per day. Validate that metadata contains one timestamp per snapshot,
that the values are finite and strictly increasing, and that every adjacent
timestamp difference lies within 5% of the median adjacent difference. This
relative check detects a missing sample without requiring the quantized raw
timestamp values to be interpreted in a particular time unit.

The current metadata timestamps were quantized through float32 and must not
be converted with the existing CF-hours assumption. Frequency construction
therefore uses the validated sample order and `sample_interval_hours=6`, not
the derived `stamps` values. Record this choice in the spectrum metadata.

At this cadence the 12-hour period is exactly the Nyquist boundary. Retain
that bin but mark it explicitly as a boundary-frequency result in the saved
metadata and figure interpretation.

## Spectrum Definition

For each feature series:

1. Convert to float64 for spectral calculation and reject non-finite values.
2. Subtract its full-record temporal mean; do not remove a linear trend.
3. Apply one full-record Hann window.
4. Calculate the one-sided real FFT periodogram.
5. Remove the zero-frequency component.
6. Divide the positive-frequency power by its sum so that every feature has
   unit total spectral power.
7. Convert positive frequency in cycles per day to period in days and retain
   periods from 0.5 through 1,000 days, inclusive.

Features with zero temporal variance cannot be normalized. Report their
indices, exclude them from population quantiles and rankings, and store the
exclusion count rather than silently adding an epsilon that would create an
artificial spectrum.

The full-record periodogram is the primary estimator. Welch averaging is not
used because segmenting the record would unnecessarily reduce resolution at
the semiannual and annual frequencies.

## Feature-Level Timescale Scores

For every valid feature, save:

- the dominant period and normalized power within 0.5 to 1,000 days;
- power near the semidiurnal, diurnal, semiannual, and annual targets;
- a local peak-to-background ratio for each target;
- the strongest of the four named target bands.

The target periods are 0.5, 1.0, 182.62125, and 365.2425 days. Target-band
power uses a common frequency half-width of 0.05 cycles per year so the four
scores are based on comparable frequency widths. The semidiurnal band is
clipped at Nyquist. Local background is the median of the nearest 20 valid
frequency bins on each available side after excluding the target band. The
peak-to-background ratio is undefined and stored as NaN if no valid local
background exists.

Save one row per feature, including excluded zero-variance features, to:

```text
feature_timescale_scores.csv
```

Use explicit columns for each target's band power and peak-to-background
ratio so later feature selection does not need to parse nested fields.

## Population Spectrum and Figure

At every retained period, calculate the 25th percentile, median, and 75th
percentile of normalized power across valid features. Save the period axis,
frequency axis, three population curves, target definitions, feature count,
excluded-feature indices, sample interval, source paths, and weight definition
to:

```text
spectrum_summary.npz
```

The figure is a single quantitative hero panel modeled on the cited Figure
2A:

- logarithmic period axis increasing from 0.5 to 1,000 days;
- logarithmic normalized-power axis;
- dark-blue median curve;
- light-blue 25th-to-75th-percentile band;
- restrained vertical guides and direct labels at the four target periods;
- explicit note that 0.5 days is the Nyquist boundary;
- white background and readable sans-serif text at approximately 89 mm
  single-column width.

Only this raster figure is exported:

```text
figure_sae_timescales.png
```

Use 600 dpi. Do not produce SVG, PDF, or TIFF files.

## Output Directory

All outputs live under:

```text
data/sae/layer7/dict_m4096_k32/spectrum/
```

The complete output set is:

```text
area_weighted_series.npy
feature_timescale_scores.csv
spectrum_summary.npz
figure_sae_timescales.png
```

Numerical source data are kept separately from the PNG so the result remains
auditable and can be replotted without re-encoding the activation cache.

## Error Handling

Fail before expensive encoding when:

- the cache, metadata, or SAE checkpoint is missing;
- cache width does not equal `sae.n_input`;
- token coordinate count does not equal the cache token count;
- metadata and cache snapshot counts differ;
- timestamps are non-finite, unordered, duplicated, or indicate a gap;
- latitude weights are invalid;
- the configured period interval is outside the resolvable range;
- an output already exists and overwrite was not explicitly enabled.

Validate all generated arrays before finalizing output. A partial temporary
series is never treated as a completed result.

## Verification

Focused tests use synthetic data and cover:

- cosine-latitude weights and their normalization;
- a spatial field whose weighted mean has a known value;
- cache, coordinate, and timestamp validation failures;
- full-record spectra of synthetic 12-hour cosine, 24-hour cosine,
  semiannual, and annual signals;
- the special Nyquist handling of the 12-hour component;
- per-feature spectral normalization;
- zero-variance feature exclusion;
- dominant-period and target-band score calculation;
- CSV and NPZ schemas;
- a PNG smoke export with no vector-format side products.

After focused unit tests pass, run the analysis on the main dictionary. Check
that the weighted-series shape is `(4096, 58439)`, all retained spectra are
finite and unit-normalized, the saved quantiles are ordered, the PNG is
readable at final size, and the output directory contains no SVG, PDF, or TIFF
figure.

## Reference Method and Interpretation

The design follows the population summary shown in Figure 2A of MacMillan and
Ouellette, *Towards mechanistic understanding in a data-driven weather model:
internal activations reveal interpretable physical features* (arXiv:2512.24440),
while adapting the global mean to this model's regular longitude-latitude
token grid. The paper and current public analysis repository do not specify
all periodogram normalization details, so the exact normalization and window
above are explicit project choices rather than claims of byte-for-byte
reproduction.
