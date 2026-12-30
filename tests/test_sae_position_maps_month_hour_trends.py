"""Validate the appended trend rows against the six-hourly source values."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.sae import plot_sae_position_maps_month_hour_trends as combined
from evaluation.sae import plot_sae_position_feature_composites as position
from evaluation.sae import plot_sae_leading_feature_coverage as leading


def test_trend_rows_preserve_hourly_values_and_original_running_mean(tmp_path):
    short_times = pd.date_range('2020-01-01', periods=4, freq='6h').to_numpy()
    table = position.month_hour_table(np.array([6242, 4208, 6242, 4208]),
                                    short_times, [6242, 4208])
    lon, lat = leading.patch_edges()
    data = dict(features=np.array([6242, 4208]), counts=np.array([2, 2]),
                mean_maps=np.ones((2, 32, 16)), month_hour=table.to_records(index=False),
                lon_edges=lon, lat_edges=lat,
                stem=np.asarray('position4_composites_sum_20200101_20201231'))
    times = pd.date_range('2020-01-01', periods=248, freq='6h')
    series = pd.DataFrame({'time': times, 'S_6242': np.arange(248.) / 10,
                           'S_4208': 30 - np.arange(248.) / 20})
    original = series.copy(deep=True)
    fig = combined.plot_with_trends(data, series, tmp_path / 'combined.png', dpi=30)
    try:
        assert len(fig.axes) == 7  # four upper panels, shared bar, two trends
        top, bottom = fig.subfigs
        assert len(top.axes) == 5
        assert [a.get_title(loc='left') for a in top.axes[:4] + bottom.axes] == [
            '(a) #6242 (4th-1)', '(b) #4208 (4th-2)',
            '(c) #6242 (4th-1)', '(d) #4208 (4th-2)',
            '(e) #6242 (4th-1)', '(f) #4208 (4th-2)',
        ]
        for axis, feature in zip(bottom.axes, [6242, 4208]):
            for scatter, hour in zip(axis.collections, [0, 6, 12, 18]):
                np.testing.assert_array_equal(scatter.get_offsets()[:, 1],
                                              series.loc[times.hour == hour, f'S_{feature}'])
            expected = series[f'S_{feature}'].rolling(120, center=True, min_periods=60).mean()
            np.testing.assert_allclose(axis.lines[0].get_ydata(), expected, equal_nan=True)
        assert len(bottom.legends) == 1
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_box = bottom.legends[0].get_window_extent(renderer)
        assert legend_box.y1 < min(t.get_window_extent(renderer).y0
                                   for t in bottom.axes[-1].get_xticklabels())
        assert fig._suptitle is None
        pd.testing.assert_frame_equal(series, original)
        assert (tmp_path / 'combined.png').exists()
    finally:
        plt.close(fig)
