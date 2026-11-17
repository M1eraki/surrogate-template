# Spectral Derivatives for Absolute 250 hPa T-N WAF

## Objective

Replace every finite-difference derivative in
`evaluation.sae.analyze_sae_absolute_tn_waf` with the spherical-harmonic
operators provided by `windspharm.standard.VectorWind`. The change must remove
the centered-difference attenuation of synoptic zonal wavenumbers 4-7 and the
latitude-grid distortion of finite meridional differences while preserving the
existing climatology, mask, temporal aggregation, NetCDF, and plotting
contracts.

## Selected approach

Use a spectral-only implementation. There is no finite-difference fallback and
no command-line method switch. The WeatherBench grid is treated as a regular
latitude-longitude grid with:

- `gridtype="regular"`;
- `truncation=None`, retaining the full resolvable spherical-harmonic spectrum;
- `rsphere=6371000.0` m, matching the existing calculation metadata.

This keeps every output attributable to one numerical method and avoids two
implementations silently producing different diagnostics.

## Spectral data layout

The public calculation continues to accept xarray fields with arbitrary
leading dimensions such as `(init, source, time, latitude, longitude)`.
Before calling windspharm:

1. Standardize longitude to increasing `[-180, 180)` and latitude to
   north-to-south order.
2. Broadcast the common climatological wind onto the source dimension of the
   perturbation streamfunction.
3. Stack all leading dimensions into one `sample` dimension.
4. Transpose arrays to windspharm's
   `(latitude, longitude, sample)` convention.

After calculation, unstack `sample` and restore the exact dimension order and
coordinates of the perturbation streamfunction.

## Spectral T-N calculation

Let the common basic flow be `(U, V)` and the perturbation streamfunction be
`psi_prime = psi_source - psi_climatology`. A `VectorWind(U, V)` instance
provides the transform workspace and the scalar gradient operator:

```text
(gx, gy)       = gradient(psi_prime)
(dgx_dx, _)    = gradient(gx)
(dgy_dx, dgy_dy) = gradient(gy)
```

These are physical spherical gradients, already including Earth-radius and
latitude metric factors. The T-N quadratic terms are therefore:

```text
term_xx = gx**2    - psi_prime * dgx_dx
term_xy = gx * gy  - psi_prime * dgy_dx
term_yy = gy**2    - psi_prime * dgy_dy
```

The unmasked flux is assembled with the existing pressure coefficient and
zero-speed protection:

```text
coefficient = p_norm * cos(latitude) / (2 * maximum(speed, 1e-6))
Wx_raw = coefficient * (U * term_xx + V * term_xy)
Wy_raw = coefficient * (U * term_xy + V * term_yy)
```

The installed windspharm API exposes `VectorWind.divergence()` without wind
arguments. Consequently, the divergence must be calculated from a second
object initialized with the raw flux components:

```python
flux_wind = VectorWind(
    Wx_raw,
    Wy_raw,
    gridtype="regular",
    rsphere=6371000.0,
)
div_W_raw = flux_wind.divergence(truncation=None)
```

This spectral divergence differentiates fluxes that already contain second
derivatives of `psi_prime`, so the final diagnostic contains the required
third-order spatial derivatives without explicitly constructing third-
derivative arrays.

## Mask and finite-value ordering

The existing ordering is mandatory:

1. Use `maximum(speed, 1e-6)` only to prevent division by zero.
2. Calculate global `Wx_raw`, `Wy_raw`, and `div_W_raw` without a mask.
3. Reject the calculation if any raw output contains NaN or infinity.
4. Apply the common final mask only after spectral divergence:
   `speed >= 5 m s-1` and `latitude >= 15 degrees N`.

There is no upper-latitude mask.

## Preserved behavior

The following behavior does not change:

- 250 hPa pressure level;
- common ERA5 basic state and streamfunction climatology;
- same UTC hour and circular plus/minus 15-day climatological window;
- ERA5, Original, and every intervention gamma in the calculation output;
- four exact 6-hourly samples for each Lead Day 1-7;
- per-event and event-mean plotting;
- output filenames, variables, dimensions, units, and plotting interface.

Only derivative-method metadata changes. It will identify the windspharm
spherical-harmonic gradient and divergence, regular grid, full spectrum, and
Earth radius.

## Error handling

- Missing windspharm continues to fail before any output is written.
- Non-finite spectral gradient, flux, or divergence values fail before masking.
- Coordinate and dimension restoration are checked against the input template.
- Partial NetCDF outputs continue to be removed on failure.

## Verification

Tests will be changed before production code and must first fail against the
finite-difference implementation. They will verify:

1. `VectorWind.gradient` is used for first and second derivatives.
2. A new `VectorWind(Wx_raw, Wy_raw)` instance supplies divergence.
3. `gridtype="regular"`, `rsphere=6371000.0`, and no spectral truncation are
   passed consistently.
4. Arbitrary leading dimensions and source broadcasting survive the spectral
   layout round trip.
5. Raw flux and divergence are finite before the final mask.
6. The speed and latitude mask remains post-divergence only.
7. A real windspharm smoke test succeeds on the production 32 x 64 grid.
8. Existing exporter, calculation, plotter, and legacy WAF regression suites
   remain green.
