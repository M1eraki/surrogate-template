"""Lightweight plotting checks; run directly without forecast dependencies."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_CACHE = tempfile.TemporaryDirectory(prefix="sae-plot-tests-")
os.environ["MPLCONFIGDIR"] = _CACHE.name
_SCRIPT = Path(__file__).absolute().parents[1] / "evaluation/sae/plot_sae_forecast_fidelity.py"
_SPEC = importlib.util.spec_from_file_location("sae_skill_plot", _SCRIPT)
plot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plot)


def table():
    return plot.pd.DataFrame({
        "target": ["T2m"], "lead_time_hours": [6], "n_init": [1464],
        "acc_original": [0.98], "acc_sae": [0.96],
        "rmse_original": [0.4], "rmse_sae": [0.6],
        "delta_rmse": [0.2], "acc_recovery": [0.99],
        "rmse_recovery": [0.1], "rmse_zero_recovery": [0.5],
    })


class SkillPlotTests(unittest.TestCase):
    def test_defaults_include_k16_k32_k64_in_order(self):
        self.assertEqual(plot.DEFAULT_EXPS.split(","), [
            f"det_forecast_001_sae_l7_m4096_k{k}_lead6h" for k in (16, 32, 64)
        ])

    def test_sae_colors_stay_bound_to_configuration(self):
        for order in ((16, 32, 64), (64, 16, 32), (32, 64)):
            names = [f"det_forecast_001_sae_l7_m4096_k{k}_lead6h" for k in order]
            with patch.object(plot, "SAE_EXPS", names):
                for index, k in enumerate(order):
                    self.assertEqual(plot._sae_color(index), {
                        16: "#009E73", 32: "#0072B2", 64: "#D55E00",
                    }[k])

    def test_three_sae_runs_appear_in_both_panels(self):
        tables = [table().assign(rmse_sae=value) for value in (0.7, 0.6, 0.5)]
        figure, axes = plot.plt.subplots(1, 2)
        try:
            right = plot._draw_panel(axes[0], tables, "T2m")
            self.assertEqual(len(axes[0].patches), 4)
            self.assertEqual(len(right.patches), 4)
            plot._draw_relative_rmse_panel(axes[1], tables, ["T2m"], ["k16", "k32", "k64"])
            plot.np.testing.assert_allclose([p.get_height() for p in axes[1].patches], [75, 50, 25])
            for index, bar in enumerate(axes[1].patches):
                self.assertEqual(bar.get_facecolor(), right.patches[index + 1].get_facecolor())
        finally:
            plot.plt.close(figure)

    def test_selects_six_hours_not_earliest_lead(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run").mkdir()
            early = table().assign(lead_time_hours=0)
            plot.pd.concat([early, table()]).to_csv(root / "run/metrics_L1.csv", index=False)
            with patch.object(plot, "METRICS_ROOT", root):
                result = plot._load_single_step("run")
            self.assertEqual(result.lead_time_hours.tolist(), [6])

    def test_rejects_missing_six_hours(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run").mkdir()
            table().assign(lead_time_hours=12).to_csv(root / "run/metrics_L1.csv", index=False)
            with patch.object(plot, "METRICS_ROOT", root):
                with self.assertRaisesRegex(ValueError, "6 h"):
                    plot._load_single_step("run")

    def test_two_metric_groups_use_separate_axes_without_annotations(self):
        figure, axis = plot.plt.subplots()
        try:
            tables = [table(), table().assign(acc_sae=0.97, rmse_sae=0.5)]
            right = plot._draw_panel(axis, tables, "T2m")
            self.assertEqual(len(figure.axes), 2)
            self.assertEqual(axis.get_ylabel(), "ACC")
            self.assertEqual(right.get_ylabel(), "RMSE (K)")
            self.assertEqual([p.get_height() for p in axis.patches], [0.98, 0.96, 0.97])
            self.assertEqual([p.get_height() for p in right.patches], [0.4, 0.6, 0.5])
            self.assertEqual([t.get_text() for t in axis.get_xticklabels()], ["ACC", "RMSE"])
            self.assertEqual(len(axis.texts) + len(right.texts), 0)
            for left_bar, right_bar in zip(axis.patches, right.patches):
                self.assertEqual(left_bar.get_facecolor(), right_bar.get_facecolor())
                self.assertLess(left_bar.get_x(), 0.5)
                self.assertGreater(right_bar.get_x(), 0.5)
        finally:
            plot.plt.close(figure)

    def test_rejects_different_original_scores(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            plot._validate_tables([table(), table().assign(rmse_original=0.9)])

    def test_rejects_different_sample_counts(self):
        with self.assertRaisesRegex(ValueError, "n_init"):
            plot._validate_tables([table(), table().assign(n_init=100)])

    def test_rejects_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            plot._validate_tables([table().assign(acc_sae=float("nan"))])

    def test_accepts_consistent_tables(self):
        plot._validate_tables([table(), table().assign(rmse_sae=0.5)])

    def test_relative_rmse_is_percentage_increase_not_ratio(self):
        rows = plot.pd.concat([
            table(), table().assign(target="U10", rmse_sae=0.2),
            table().assign(target="V10", rmse_sae=0.4),
        ])
        values = plot._relative_rmse_percent(rows, ["V10", "U10", "T2m"])
        plot.np.testing.assert_allclose(values, [0, -50, 50])

    def test_relative_rmse_rejects_zero_baseline(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            plot._relative_rmse_percent(table().assign(rmse_original=0), ["T2m"])

    def test_zero_ablation_ratio_uses_forecast_displacements(self):
        rows = plot.pd.concat([
            table(),
            table().assign(
                target="U10", rmse_recovery=0.4,
                rmse_zero_recovery=0.5,
            ),
        ])
        values = plot._zero_ablation_percent(rows, ["U10", "T2m"])
        plot.np.testing.assert_allclose(values, [80, 20])

    def test_zero_ablation_ratio_rejects_zero_denominator(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            plot._zero_ablation_percent(
                table().assign(rmse_zero_recovery=0), ["T2m"]
            )

    def test_zero_ablation_panel_draws_one_series_per_sae(self):
        figure, axis = plot.plt.subplots()
        try:
            plot._draw_zero_ablation_panel(
                axis,
                [table(), table().assign(rmse_recovery=0.2)],
                ["T2m"], ["k32", "k64"],
            )
            plot.np.testing.assert_allclose(
                [bar.get_height() for bar in axis.patches], [20, 40]
            )
            self.assertEqual(
                axis.get_legend_handles_labels()[1],
                ["k32", "k64"],
            )
            self.assertIn("Zero block 8", axis.get_ylabel())
        finally:
            plot.plt.close(figure)

    def test_relative_rmse_panel_has_only_sae_bars_without_annotations(self):
        figure, axis = plot.plt.subplots()
        try:
            plot._draw_relative_rmse_panel(
                axis, [table(), table().assign(rmse_sae=0.5)],
                ["T2m"], ["k32", "k64"],
            )
            plot.np.testing.assert_allclose([bar.get_height() for bar in axis.patches], [50, 25])
            self.assertEqual(len(figure.axes), 1)
            self.assertEqual(len(axis.texts), 0)
            self.assertIn("%", axis.get_ylabel())
            self.assertEqual([text.get_text() for text in axis.get_xticklabels()], ["T2m"])
            self.assertEqual(axis.get_legend_handles_labels()[1], ["k32", "k64"])
        finally:
            plot.plt.close(figure)


if __name__ == "__main__":
    unittest.main()
