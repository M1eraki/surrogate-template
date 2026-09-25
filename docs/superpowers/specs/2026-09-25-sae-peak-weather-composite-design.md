# SAE peak-weather composite design

## Goal

Restrict the uncentered-RMS test analysis to calendar year 2020, rebuild the
leading-feature atlas, and relate the leading feature's six strongest separated
activation times to T2m, U850, and Z500 fields.

## Data and ranking

Use the normalized residual-stream cache at
`data/sae/layer7_uncentered_rms/test.npy` and its metadata. Decode the stored
floating-point nanosecond timestamps by rounding to their nearest six-hour
boundary, then retain the half-open interval from 2020-01-01 through
2021-01-01. This produces 1,464 snapshots. Build a separate 2020 atlas with the
trained `m=4096, k=64` dictionary and rank features by total activation, exactly
as `plot_sae_feature_maps.py` does.

## Peak-time selection

The new weather-composite script reads Rank 1 from the 2020 atlas unless
`FEATURE` explicitly overrides it. For the selected feature, encode every 2020
snapshot and compute the maximum over its 512 spatial tokens. Sort these values
descending and greedily accept candidates whose timestamps are at least 24
hours from every previously accepted timestamp, stopping after six selections.

## Physical fields and figure

Match cache indices to the exact timestamps in
`wb2_test_same_arch_64_32.zarr`. Read T2m at the surface, U at 850 hPa, and
geopotential at 500 hPa in native units. Reshape each instantaneous feature map
from 512 tokens to 32 by 16 patches, then repeat every patch 2 by 2 onto the 64
by 32 model grid.

Draw a 4 by 6 global map figure. Columns are the six selected times; rows are
T2m, U850, Z500, and the instantaneous SAE feature. All six panels within a row
share one range and one row colorbar. U850 uses a zero-centered diverging scale;
the feature uses `YlGnBu`. Write a CSV with selection rank, timestamp, peak
activation, peak token, and peak coordinates.

## Validation

Unit-test timestamp decoding, half-open period selection, Rank-1 total-activation
selection, greedy 24-hour separation, and token-grid reshaping. Compile both
scripts and inspect the generated command-line configuration without running
the full GPU atlas build during tests.
