# Ural blocking daily maximum SAE feature design

## Goal

Create one figure per Ural blocking event showing the daily 00 UTC evolution
of the independently selected maximum SAE feature and the corresponding truth
500 hPa geopotential height. Use the strict GraphCast layer-7 SAE checkpoint
at data/sae/layer7_graphcast_strict/dict_m4096_k64/sae_best.pt.

## Event and time selection

Read evaluation/lime/ural_blocking_events_2020.csv. For every selected event,
construct a daily sequence from start_date through end_date inclusive at
00 UTC. The seventh event continues into January 2021; the analysis dataset
covers this interval.

EVENT_IDS optionally selects a comma-separated subset. An empty value processes
all events.

## Daily feature selection

For each daily 00 UTC truth state:

1. Run the trained deterministic forecast model for one step.
2. Capture the layer-7 residual-stream activation from the first forward call,
   shaped (1, 512, 1024).
3. Encode all token vectors with the requested strict SAE. Its
   sample_centered_unit_norm_online normalization remains inside the SAE.
4. Obtain nonnegative TopK activations A shaped (512, 4096).
5. Select the daily winner by the global maximum over token and feature:
   (p_star, j_star) = argmax over p,j of A[p,j].
6. Retain the complete token map A[:,j_star], not only the winning token.

The winner is recomputed independently every day, so feature identifiers can
change within an event.

## Physical field

Read truth geopotential at 500 hPa for every selected daily timestamp. Convert
geopotential from square metres per square second to geopotential height in
metres by dividing by standard gravity, 9.80665 square metres per square
second.

## Spatial restoration

Reshape the 512 activation values from token order to (32, 16). Call the
bilinear mode in plot_sae_feature_maps to restore (64, 32). Longitude wraps
periodically across 0/360 degrees and latitude clamps at the outer token
centres.

Z500 already occupies the physical (64, 32) model grid and is not interpolated.

## Figure layout

Write one PNG per event with two rows and one column per event day:

- top row: that day's independently selected maximum feature activation map;
- bottom row: truth 500 hPa geopotential height at 00 UTC.

Every subplot title contains only YYYY-MM-DD. Feature identifiers and peak
values do not appear in panel titles. Maps have coastlines and no grid lines.
Only outer coordinate labels are shown.

Use one event-wide activation scale for the top row and one event-wide Z500
scale for the bottom row. Attach one shared colorbar to each row. Figure width
scales with event duration so the 5-day through 18-day events remain legible.
A figure title may identify the event and row labels may identify the fields;
these do not add annotations to individual subplots.

## Outputs

Default output directory:
evaluation/sae_ural_blocking_daily_max_feature_graphcast_strict

Create seven PNG files named with event identifier and inclusive date range.
Create one combined CSV containing event ID, date, selected feature, maximum
activation, peak token, peak longitude, peak latitude, and output filename.
The CSV is the authoritative record of feature identities because subplot
titles contain dates only.

## Validation

Focused tests cover:

1. inclusive daily timestamp generation;
2. stable global token-feature argmax and extraction of the winning feature map;
3. event filtering;
4. geopotential-to-height conversion;
5. bilinear output shape and use of the existing interpolation helper;
6. strict date-only panel title formatting.

A Python compilation check and a one-event smoke run complete verification.
