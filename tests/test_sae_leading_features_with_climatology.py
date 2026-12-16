"""Check native composition and alignment of the two SAE evidence blocks."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from evaluation.sae import plot_sae_leading_feature_coverage as leading
from evaluation.sae import plot_sae_leading_features_with_climatology as combined


def _table():
    # Reverse feature order to check that the compositor aligns by feature ID.
    return pd.DataFrame([
        {"feature": feature, "label": f"#{feature}", "short": name,
         "level": level, "r": value}
        for feature in (2, 1)
        for name, level, value in (("Z", 100, 0.3), ("Z", 1000, -0.5),
                                   ("T2m", None, 0.2))
    ])


def test_native_composition_keeps_values_and_continuous_letters(tmp_path: Path):
    times = pd.date_range("2020-01-01", periods=4, freq="MS").to_numpy()
    coverage = np.array([[0.2, 0.5], [0.3, 0.4], [0.4, 0.3], [0.5, 0.2]])
    lon, lat = leading.patch_edges()
    source = _table()
    original = source.copy(deep=True)
    fig = combined.plot_combined(
        [1, 2], ["#1 (1st)", "#2 (2nd)"],
        np.ones((2, 32, 16)), np.full((2, 32, 16), 0.5), coverage,
        times, lon, lat, source, tmp_path / "combined.png", dpi=30,
    )
    try:
        left, right, coverage_block = fig.subfigs
        coverage_axis = coverage_block.axes[0]
        assert len(fig.axes) == 9
        assert len(left.axes) == 4  # two mean maps and their colour bars
        assert len(right.axes) == 4
        assert coverage_axis.get_subplotspec().rowspan.stop - coverage_axis.get_subplotspec().rowspan.start == 1
        assert not any("Firing" in text.get_text() for axis in left.axes for text in axis.texts)
        assert coverage_axis.get_title(loc="left") == "(g) Global coverage"
        assert [a.get_title(loc="left") for a in right.axes] == [
            "(c) #1 (1st)", "(d) #2 (2nd)", "(e) #1 (1st)", "(f) #2 (2nd)",
        ]
        np.testing.assert_array_equal(coverage_axis.lines[0].get_ydata(), coverage[:, 0])
        np.testing.assert_allclose(right.axes[0].lines[0].get_xdata(), [0.3, -0.5])
        assert right.axes[0].yaxis_inverted()
        assert right.axes[0].get_yscale() == "log"
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert coverage_axis.get_tightbbox(renderer).y1 < min(a.get_tightbbox(renderer).y0 for a in right.axes[2:])
        assert right.axes[0].get_tightbbox(renderer).y1 < min(a.get_tightbbox(renderer).y0 for a in left.axes[:2])
        assert right.axes[0].get_xticklabels()[0].get_fontsize() >= 40
        assert right.axes[0].lines[0].get_linewidth() >= 5
        assert fig.legends[0].get_texts()[0].get_fontsize() >= 40
        assert fig._suptitle is None
        pd.testing.assert_frame_equal(source, original)
        assert (tmp_path / "combined.png").exists()
    finally:
        plt.close(fig)


def test_missing_feature_is_rejected_before_rendering(tmp_path: Path):
    with pytest.raises(ValueError, match="missing feature 99"):
        combined.plot_combined(
            [99], ["#99"], None, None, None, None, None, None,
            _table(), tmp_path / "missing.png",
        )
