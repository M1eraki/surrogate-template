# TN-WAF without a weak-background-wind mask

## Objective

Compute the 500 hPa Takaya-Nakamura wave-activity flux with the actual
background wind speed at every non-zero-wind grid point.  Do not discard WAF
where the background wind speed is below 5 m s-1.

## Numerical rule

The stationary horizontal TN-WAF denominator remains

`M = sqrt(Ubar**2 + Vbar**2)`.

Use `M` directly wherever `M > 0`.  Set the coefficient and resulting WAF to
NaN only where `M == 0`, because the formula is singular there.  Do not replace
small values of `M` with a floor and do not mask on `Ubar` alone.

Apply the same rule in the xarray implementation, the independent NumPy
reference implementation, synthetic self-checks, stored-field checks, and the
standalone dynamics validator.

## Interface and compatibility

- Change the default minimum-wind threshold from 5 m s-1 to 0 m s-1.
- Retain the `--min-wind` command-line option for command compatibility, but
  require its value to be exactly zero.  A positive value raises a clear error
  rather than silently restoring the removed scientific mask.
- Retain the `weak_background_wind` output variable so existing plotting and
  validation readers continue to work.  Its new compatibility meaning is
  exactly `M == 0`; update its attributes and global metadata accordingly.
- Keep the latitude-band mask unchanged.  This request affects only the
  background-wind denominator mask.

## Downstream behaviour

The plotting script may continue reading `weak_background_wind`.  Hatching and
masked-area warnings will now occur only at exactly zero background speed, not
throughout weak-wind regions.  Existing 500 hPa files retain their old mask;
the analysis script must be rerun with `--overwrite` to produce the new
semantics.

## Verification

- A synthetic non-zero weak wind, including values below 5 m s-1, must yield
  finite WAF.
- An exactly zero background wind must yield NaN WAF and a true compatibility
  mask.
- The xarray and independent NumPy implementations must retain their existing
  numerical agreement.
- Run focused regression tests, regenerate the requested analysis output, and
  run `validate_sae_dynamics` before reporting completion.
