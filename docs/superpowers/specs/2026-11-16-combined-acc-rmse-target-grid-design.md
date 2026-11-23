# Combined ACC/RMSE target-grid design

## Objective

Combine the eight-variable ACC and RMSE target figures into one coordinated
4 x 4 publication figure.

## Panel hierarchy

- Main part `(A)` is ACC and occupies the first two rows.
- Its variable subparts are `(Aa)` through `(Ah)` in row-major target order.
- Main part `(B)` is RMSE and occupies the last two rows.
- Its variable subparts are `(Ba)` through `(Bh)` in the same target order.
- Main-part group headings `(A) ACC` and `(B) RMSE` are left aligned above
  their respective two-row blocks.
- Every label is bold and every variable title is left aligned.

## Layout and output

- Use a 4 x 4 canvas of approximately 32 x 27 inches.
- Preserve the enlarged publication typography, shared bottom legend, model
  colours, line styles, and two-model `FORECAST_NAMES` selection.
- Show metric y-axis titles only in the first column of each row.
- Show lead-time tick labels and x-axis titles only on the last row.
- Save the combined target figure as
  `acc_rmse_test_style_multi_source_targets_<loss-type>.png`.
- Continue generating the existing standalone ACC and RMSE target figures for
  backward compatibility.

## Verification

- Test the 16 subpart labels and their row-major order.
- Test the main-part group headings, shared axis labels, and 4 x 4 layout.
- Render the real two-model figure and inspect spacing, typography, legend,
  and label overlap.
