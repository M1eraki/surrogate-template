"""Check that the combined figure preserves activation maps and counts."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from evaluation.sae import plot_sae_position_maps_month_hour as combined
from evaluation.sae import plot_sae_position_feature_composites as position
from evaluation.sae import plot_sae_leading_feature_coverage as leading


def test_combined_preserves_maps_and_occurrence_values(tmp_path):
    times = pd.to_datetime(['2020-01-01T00', '2020-01-01T06',
                            '2020-02-01T00', '2020-02-01T06']).to_numpy()
    table = position.month_hour_table(np.array([4, 7, 4, 7]), times, [4, 7])
    original = table.copy(deep=True)
    lon, lat = leading.patch_edges()
    maps = np.arange(1024, dtype=float).reshape(2, 32, 16) / 1000
    output = tmp_path / 'combined.png'
    fig = combined.plot_maps_month_hour([4, 7], [2, 2], maps, table,
                                       lon, lat, output, dpi=35)
    try:
        assert len(fig.axes) == 5
        assert [a.get_title(loc='left') for a in fig.axes[:4]] == [
            '(a) #4 (4th)', '(b) #7 (4th)', '(c) #4 (4th)', '(d) #7 (4th)',
        ]
        np.testing.assert_array_equal(fig.axes[0].collections[0].get_array(), maps[0].T)
        np.testing.assert_array_equal(fig.axes[2].images[0].get_array(), [[1, 1], [0, 0]])
        assert [t.get_text() for t in fig.axes[2].texts] == ['1', '1', '0', '0']
        assert fig.axes[4]._colorbar.vmin == 0
        assert fig.axes[4]._colorbar.vmax == maps.max()
        assert fig.axes[0].collections[0].norm is fig.axes[1].collections[0].norm
        for top, bottom in zip(fig.axes[:2], fig.axes[2:4]):
            assert bottom.get_position().width == pytest.approx(top.get_position().width)
            assert bottom.get_position().height == pytest.approx(top.get_position().height)
        assert fig._suptitle is None
        pd.testing.assert_frame_equal(table, original)
        assert output.exists()
    finally:
        plt.close(fig)


def test_counts_must_match_the_maps_group(tmp_path):
    table = position.month_hour_table(np.array([4]),
                                    np.array(['2020-01-01T00'], dtype='datetime64[h]'), [4])
    with pytest.raises(ValueError, match='counts do not match'):
        combined.plot_maps_month_hour([4], [2], np.zeros((1, 32, 16)), table,
                                      None, None, tmp_path / 'invalid.png')
