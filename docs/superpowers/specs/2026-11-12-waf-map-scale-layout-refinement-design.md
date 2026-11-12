# WAF map scale and colour-bar refinement

## Objective

Make the 500 hPa TN wave-activity-flux maps reveal the spatial structure of
each event without clipping its displayed values.  Preserve the scientific
encoding: filled colours show TN-flux divergence, arrows show horizontal WAF,
and the bottom row shows the steered-minus-original response.

## Scale contract

- Compute the two WAF-map colour scales separately for every event and the
  selected gamma, using only the four displayed lead days and the displayed
  map region.
- The absolute scale covers ERA5, Original, and Steered.  The response scale
  covers the bottom response row.
- Use the finite maximum absolute value, then obtain round, zero-symmetric
  contour boundaries with the existing 16-bin `MaxNLocator` rule.  Values are
  therefore never percentile-clipped.
- For the 2020-08-18 case this should reduce the rounded limits from about
  +/-70 for both bars to about +/-56 for the absolute rows and +/-24 for the
  response row.
- Keep labelled ticks on contour boundaries.  Use five or fewer labels on the
  three-row absolute bar and exactly three labels (negative endpoint, zero,
  positive endpoint) on the one-row response bar.

## Vector contract

- Compute arrow reference speeds per event from the displayed vectors rather
  than from all events.
- Use the 95th percentile before rounding to a 1/2/5 reference value.  This
  lengthens typical arrows while retaining a readable reference key.
- For 2020-08-18 the expected references are approximately 50 m2 s-2 for WAF
  and 20 m2 s-2 for delta WAF.
- Keep both reference arrows inside their corresponding rightmost panels.

## Colour-bar layout

- Follow the onset-feature map convention: attach the long divergence title
  directly to the upper colour bar with a small label pad.
- Keep the lower response colour bar marked with a compact delta symbol; do
  not repeat the long units label beside the one-row bar.
- Retain dedicated colour-bar axes whose heights exactly match the associated
  row blocks.  Reduce the unused right margin after moving the title closer.
- Preserve large publication typography, the left-aligned figure title, and
  PNG-only output.

## Scope and compatibility

- Change only WAF-map scale selection, arrow-reference selection, colour-bar
  ticks, and right-side layout in `plot_sae_dynamics.py`.
- Do not change the 500 hPa TN-WAF calculation or regenerate model forecasts.
- Existing command-line `--limit` overrides remain authoritative when the
  user supplies them.

## Verification

- Add regression tests for event-local limits, unclipped symmetric levels,
  95th-percentile arrow references, sparse response ticks, and colour-bar
  label placement.
- Re-run the plotting command for the non-blocking group.
- Inspect the 2020-08-18 PNG and verify all five WAF-map PNG dimensions,
  clipping, and absence of SVG output.
