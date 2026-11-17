# Absolute T-N WAF Regional-Series Figure Design

## Figure contract

**Core conclusion:** The spatial propagation of absolute 250 hPa T-N
wave-activity flux and its divergence is accompanied by a distinct Lead Day
1-7 evolution of box-mean flux divergence in ERA5, the original forecast, and
the maximum-gamma intervention.

**Figure archetype:** Asymmetric mixed-modality figure: a 3 x 7 spatial map
grid provides localization and propagation evidence, followed by one dominant
regional time-series panel.

**Target/output:** Python/matplotlib, publication PNG at the existing default
300 dpi. Existing filenames and per-event plus event-mean outputs are
preserved.

**Evidence hierarchy:**

1. The first three rows show where flux vectors and divergence occur for ERA5,
   Original, and the maximum-gamma intervention at Lead Days 1-7.
2. The merged fourth/fifth row quantifies whether those spatial structures
   produce convergence or divergence averaged over the outlined blocking box.
3. A dedicated legend column preserves an uncluttered quantitative panel and
   uses the same source colors as the response-overview figures.

**Reviewer risks:** The spatial and temporal panels must use the same selected
sources and lead days; the box mean must be latitude-area weighted; missing
masked cells must not be treated as zeros; and the response-overview and WAF
map outlines must have explicitly identical widths rather than relying on
different matplotlib style contexts.

## Spatial rows

The existing 3 x 7 maps remain unchanged in scientific content:

- row 1: ERA5;
- row 2: Original;
- row 3: the numerically largest finite intervention gamma;
- columns: Lead Day 1 through 7;
- shading: horizontal T-N flux divergence;
- vectors: horizontal T-N flux;
- dashed box: 0-60 E, 35-85 N.

The third-row label becomes only `gamma = <value>` in mathematical notation.
The word `Steered` is removed from the figure.

The shared map colorbar remains aligned to the three map rows. It does not
extend into the time-series section.

## Regional divergence series

One line-chart axis spans map columns 1-6. It occupies the combined vertical
height of nominal rows 4 and 5. A separate legend-only axis occupies column 7
over the same height.

For every displayed source and lead day, calculate:

```text
sum(divergence * cos(latitude)) / sum(cos(latitude))
```

over finite grid cells inside 0-60 E and 35-85 N. Longitude cells have equal
width, so no additional longitude factor is needed. NaN cells from the final
physical mask are omitted from both numerator and denominator. If a
source/lead combination has no finite cell in the box, plotting fails with an
explicit error instead of silently drawing zero.

The displayed values are multiplied by `1e5`; the y-axis label states
`Box-mean divergence (10^-5 m s^-2)`. The x-axis is Lead Day 1-7 and includes
all seven integer ticks. A horizontal zero line and a restrained light-gray
grid make convergence/divergence sign changes visible.

For event-mean figures, the existing event-mean spatial fields are used first,
then the same box-mean calculation is applied. Thus the line and maps are
derived from exactly the same plotted dataset.

## Source style and legend

Use `analyze_sae_jet_response._source_colors` exactly as
`plot_sae_response_overview` does:

- ERA5: black, dashed;
- Original: Okabe-Ito blue, solid;
- maximum gamma: Okabe-Ito orange, solid.

All series use circular markers and publication-scale line widths. The
legend-only seventh-column axis has no frame or ticks and vertically centers
the three source entries. Its intervention label is only `gamma = <value>`;
it does not use `Steered`.

## Layout

The map panel widths, column gaps, title, colorbar, and arrow style are
preserved. The canvas grows downward by:

- a map-to-series gap large enough for the common quiver key;
- a series height equal to two map heights plus one row gap;
- a bottom margin for the x-axis label.

The regional line axis begins at the left edge of column 1 and ends at the
right edge of column 6. The legend axis uses the exact column-7 map bounds.
This produces a strong quantitative summary without compressing the maps or
placing the legend over data.

## Explicit map-line consistency

Extend the shared rectangular map decorator with optional `frame_width` and
`box_width` arguments while preserving its current defaults for all other
callers. Both `plot_sae_absolute_tn_waf` and the rectangular map path in
`plot_sae_response_overview` explicitly pass:

```text
frame_width = 1.5 pt
box_width = 2.0 pt
```

This changes the response-overview rectangular frame from its inherited
0.8 pt to 1.5 pt. Its dashed box is already nominally 2.0 pt, but passing the
value explicitly locks it to the WAF map contract. Polar response-overview
maps keep their dedicated circular-frame and box widths because the WAF figure
has no polar counterpart.

## Error handling and compatibility

- Existing daily NetCDF files remain the only plotting input.
- The plotter still requires ERA5, Original, a finite intervention gamma, and
  Lead Days 1-7.
- Existing output paths, overwrite behavior, map scales, vector scales, and
  event aggregation remain unchanged.
- The regional mean rejects a missing box, an empty latitude/longitude
  selection, or an all-NaN source/lead result.
- The shared decorator gains optional keyword arguments, so existing callers
  continue to behave as before.

## Verification

Tests must be written before implementation and cover:

1. cosine-latitude-weighted regional means with NaNs omitted;
2. rejection of an all-NaN box mean;
3. a layout with 21 map panels, one map colorbar, one six-column series axis,
   and one seventh-column legend axis;
4. the third map-row label and legend containing gamma but not `Steered`;
5. ERA5 black dashed, Original blue solid, and gamma orange solid;
6. explicit 1.5 pt frames and 2.0 pt dashed boxes in both rectangular map
   scripts;
7. rendering of per-event and event-mean PNGs without overlap;
8. existing WAF calculation, response-overview, and plotting regression tests.
