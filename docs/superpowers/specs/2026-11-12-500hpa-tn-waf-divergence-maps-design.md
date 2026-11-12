# 500 hPa TN-WAF and divergence-map design

## Objective

Replace the existing 300 hPa Takaya-Nakamura diagnostic with a 500 hPa-only
diagnostic and make the corresponding `waf_maps.png` a publication-readable
map grid. The map must show the horizontal stationary TN wave-activity flux as
vectors and its horizontal divergence as filled colour.

## Scientific figure contract

- **Core conclusion:** the figure shows how 500 hPa stationary TN wave-activity
  flux propagation and flux divergence evolve in ERA5, the original forecast,
  the steered forecast, and the steered-minus-original response.
- **Archetype:** quantitative map grid.
- **Backend:** Python with matplotlib only.
- **Output:** 300 dpi PNG only, named `waf_maps.png`.
- **Panel map:** four lead-time columns (Day +1, +3, +5, +7) and four rows
  (ERA5, Original, Steered, Steered minus Original).
- **Primary evidence:** arrows give the 500 hPa horizontal TN flux or flux
  response; zero-centred filled colour gives divergence or divergence response.
- **Review risks:** misleading pressure metadata, mixing divergence and
  convergence signs, unequal scales across comparable panels, colour-bar ticks
  displaced from bin edges, undersized type after manuscript downscaling, and
  colour bars whose height differs from their panel blocks.

## 500 hPa calculation contract

`evaluation.sae.analyze_sae_tn_waf` becomes a 500 hPa-only analysis:

- `LEVEL_HPA = 500.0`, hence the TN pressure factor is `P = 500 / 1000 = 0.5`.
- The exported inputs are `z500`, `u500`, and `v500` from
  `dynamics_6hourly.nc`.
- The common background is the matched ERA5 climatology `z500_clim`,
  `u500_clim`, and `v500_clim`.
- The perturbation streamfunction remains `psi = g (Z500 - Z500_clim) / f`.
- All derivative, weak-wind masking, global-before-band computation,
  divergence, convergence, regional averaging, and self-check semantics remain
  unchanged.
- The stored semantic names become `z500_prime`, `delta_z500`, and
  `z500_clim`; no field with a `z300` name may contain 500 hPa data.
- Add `delta_waf_divergence = waf_divergence(steered) -
  waf_divergence(original)` point by point. Keep convergence fields for the
  existing time-series diagnostics.
- Use level-specific output names: `tn_waf_500hpa.nc`,
  `tn_waf_500hpa_smooth24h.nc`, `tn_waf_500hpa_regional.csv`, and
  `tn_waf_500hpa_checks.json`. Existing 300 hPa artifacts are not rewritten.

## `waf_maps.png` visual design

### Encodings

- ERA5, Original, and Steered rows:
  - fill: `waf_divergence`;
  - arrows: `waf_x`, `waf_y`.
- Steered-minus-Original row:
  - fill: `delta_waf_divergence`;
  - arrows: `delta_waf_x`, `delta_waf_y`.
- Divergence is displayed in scaled units of `10^-5 m s^-2`, while the stored
  NetCDF values remain in SI units.
- Absolute divergence uses one zero-symmetric scale shared by all ERA5,
  Original, and Steered panels across every case and selected gamma.
- Divergence response uses a separate zero-symmetric scale shared by every
  response panel across every case and selected gamma.
- Weak-background cells retain the existing hatch, and the European blocking
  box remains visible.

### Layout and typography

- Use an explicit `GridSpec` with four map columns and a narrow dedicated
  colour-bar column. Do not use `shrink` to approximate colour-bar height.
- The absolute colour bar spans exactly rows 1-3; the response colour bar
  spans exactly row 4. Their axes share the same top and bottom boundaries as
  the corresponding map blocks.
- Colour bars use the same discrete boundaries as the filled contours and draw
  divider lines. Every displayed tick is selected from the boundary array;
  first and last boundaries are included, and zero is included for symmetric
  scales.
- Build a roughly 19 x 7 inch 300 dpi master figure. Use approximately
  18-24 pt master sizes for ticks, row labels, lead titles, colour-bar labels,
  and the main title so that downscaling to a two-column manuscript width keeps
  text around 7-9 pt.
- Keep geographic panel proportions based on the requested map region. Increase
  horizontal and vertical gutters only enough to prevent labels and arrow keys
  from colliding.
- Left-align the main title with the map grid. The title states 500 hPa,
  divergence fill, TN-flux arrows, initial date, and gamma.
- Remove the bottom explanatory `supxlabel` entirely.
- Keep arrow keys concise and clear of data and neighbouring rows.
- Export only PNG, preserving the requested filename `waf_maps.png`.

## Downstream compatibility

Update `plot_sae_dynamics.py` to read `tn_waf_500hpa.nc` through the analysis
module constants and require the 500 hPa field names. Update its scale keys,
titles, labels, and notes to use divergence rather than Z300 shading. Update
`validate_sae_dynamics.py` so its independent checks use `z500`,
`z500_prime`, `delta_z500`, and the 500 hPa pressure factor.

No forecast inference or dynamics export is rerun. The existing
`dynamics_6hourly.nc` already contains the required 500 hPa height and wind
fields.

## Verification

1. Add tests that fail against the 300 hPa constants, field names, and output
   names before implementation.
2. Test the 500 hPa pressure coefficient and output metadata.
3. Test that the response divergence is the pointwise difference of complete
   divergences, not the divergence diagnosed from a height-difference shortcut.
4. Test the plotting input contract and two symmetric divergence scales.
5. Test that colour-bar ticks are members of contour boundaries and that the
   two colour-bar axes align with their associated row blocks.
6. Test large typography, left title alignment, absence of the bottom
   explanatory line, and PNG-only export.
7. Run the focused analysis, validation, and plotting tests.
8. Recompute the non-blocking 500 hPa diagnostic, regenerate `waf_maps.png`,
   inspect at least one rendered figure visually, and verify dimensions and
   nonzero output sizes.
