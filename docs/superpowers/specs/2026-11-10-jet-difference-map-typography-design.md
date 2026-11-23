# Jet difference map typography design

## Goal

Make `jet_difference_maps.png` legible when placed at Nature-style
double-column width without changing its scientific content, panel order,
data, colour scale, or output format.

## Figure contract

- Core conclusion: the map grid and aligned time series show how increasing
  steering strength changes the 300 hPa zonal-wind response and its blocking
  diagnostics through lead time.
- Archetype: quantitative grid with map panels as the primary evidence and
  the time-series row as supporting evidence.
- Backend: Python with Matplotlib only.
- Target: PNG at the existing configured DPI, intended for approximately
  183 mm double-column placement.
- Source data and statistics: unchanged; the task is presentation-only.

## Typography and layout

- Increase every text class in the difference figure by approximately
  15--20%, preserving the hierarchy: figure title, map-column titles,
  row labels and colour-bar label, series titles, axis labels, ticks, then
  legend.
- Increase the physical canvas only where required to prevent collisions.
  Keep map panels dominant and retain the current map aspect ratio.
- Expand margins and panel gaps selectively so the enlarged map ticks,
  vertical row labels, colour bar, series labels, legend, and vector key do
  not overlap or appear crowded.
- Retain the white background, restrained diverging colour map, frameless
  legend, aligned panels, and existing line and marker semantics.
- Continue writing PNG only; do not add SVG, PDF, or TIFF outputs.

## Verification

- Add focused assertions for the typography hierarchy and minimum physical
  clearances that are important to the enlarged layout.
- Run the focused jet-response plotting tests and Python compilation.
- Replot from saved fields so forecast inference is not repeated.
- Inspect at least one regenerated PNG at full layout and at an approximation
  of final double-column size, checking clipping, overlap, hierarchy, and
  readability.

## Scope

Only the difference-figure constants and their focused tests are in scope.
Other jet figures, analysis calculations, forecast outputs, and unrelated
working-tree changes remain untouched.
