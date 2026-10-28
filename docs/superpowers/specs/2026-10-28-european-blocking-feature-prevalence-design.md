# European blocking SAE feature prevalence design

## Goal

Extend `evaluation.sae.european_blocking_feature_area_amplitude` with the
fraction of valid 6-hourly times on which every SAE feature is active in the
blocking and non-blocking groups, their difference, and a blocking-versus-
non-blocking prevalence scatter plot. Preserve the script's existing
`|delta_A_adj|` candidate ranking and area-amplitude decomposition.

## Statistical unit and activity definition

The statistical unit remains one 6-hourly time. The existing instantaneous TM
label is used without daily averaging or persistence. Missing times remain
excluded by the existing `valid` mask.

For time `t` and feature `j`, define

```text
I[t, j] = 1(q[t, j] > 0)
```

where `q[t, j]` is the cosine-latitude-weighted share of region tokens with
`z[t, token, j] > activation_threshold`. Thus a feature is active at a time if
at least one selected region token exceeds the threshold. Token area weights
affect `q`, but not the binary indicator once `q > 0` has been evaluated.

## Prevalence and seasonal weighting

Add `--season-adjust {none,month,season}`, default `none`. This option controls
only the new prevalence calculation; the existing `--season-strata` option and
the existing adjusted `A`, `q`, and `C` calculations remain unchanged.

For group `g` in `{blocking, non_blocking}`:

```text
p[g, j] = sum_t w[g, t] I[t, j] / sum_t w[g, t]
p_diff[j] = p[blocking, j] - p[non_blocking, j]
```

- `none`: every valid time in its group has weight 1.
- `month` or `season`: let `pi_s` be the fraction of blocking times in stratum
  `s`. Within each group and stratum, give every time weight
  `pi_s / n[g, s]`. This is equivalent to standardising both groups to the
  blocking group's month or season composition.
- If a stratum has positive blocking weight but no non-blocking control time,
  set all adjusted non-blocking prevalences and differences to NaN. This
  follows the existing seasonal-adjustment failure rule instead of silently
  dropping or filling that stratum.

## Output columns and candidate compatibility

Add these columns to `feature_summary.csv` and, by inheritance, to
`candidates.csv`:

- `p_blocking`
- `p_non_blocking`
- `p_diff`
- `p_direction`

`p_direction` is `blocking_higher`, `non_blocking_higher`, `no_difference`, or
`undefined`, based on the sign of `p_diff`.

The existing candidate order remains the descending magnitude of
`delta_A_adj`, with the current raw-difference and feature-ID tie breaks. The
new prevalence values describe the selected features but do not change which
features are selected. There is no significance claim or minimum event-support
filter in this change.

Non-default prevalence adjustment modes are included in the run-directory tag
so runs using different prevalence definitions cannot overwrite one another.
The selected mode and definition are also recorded in `run_parameters.json`
and the generated README.

## Figure

Write `activation_proportion_scatter.png` using all features with finite
prevalence values:

- x axis: `p_non_blocking`
- y axis: `p_blocking`
- both axes fixed to `[0, 1]`
- dashed 1:1 reference line
- red: `p_diff > 0`
- blue: `p_diff < 0`
- grey: `p_diff == 0`
- annotate the `--scatter-labels` features with largest finite `|p_diff|`

The title and caption state the 6-hourly unit, activity threshold, region,
group sample counts, and prevalence season-adjustment mode. If no finite pair
exists, still write a valid figure containing an explanatory message.

## Implementation boundaries

Keep prevalence calculation and plotting in small independently tested helper
functions. Reuse the already computed `q`, valid labels, and time strata; do
not re-encode the SAE or reload Z500. Do not change instantaneous blocking
labels, missing-data handling, existing scatter plots, Z500 composites,
candidate ranking, or the area-amplitude decomposition.

## Tests

Add focused tests before production changes for:

1. equal-weight blocking and non-blocking prevalence;
2. binary activity as `q > 0`, including features silent in either group;
3. month and season standardisation to the blocking composition;
4. a weighted stratum lacking non-blocking controls, producing NaN rather than
   silently dropping the stratum;
5. direction labels for positive, negative, zero, and undefined differences;
6. scatter axes, 1:1 line, colour directions, annotations, and output file;
7. CLI default and run-directory isolation for non-default adjustment modes;
8. integration into both summary CSV files without changing the existing
   `|delta_A_adj|` candidate order.
