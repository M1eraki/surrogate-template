import matplotlib.pyplot as plt
import numpy as np
import pytest

import evaluation.sae.plot_sae_feature_maps as feature_maps


@pytest.mark.skipif(
    not feature_maps.HAS_CARTOPY,
    reason="Cartopy is required to verify geographic tick labels.",
)
def test_draw_map_labels_outer_coordinates_without_grid_lines():
    figure = plt.figure()
    axis = figure.add_subplot(
        111,
        projection=feature_maps.ccrs.PlateCarree(central_longitude=180),
    )

    feature_maps._draw_map(
        axis=axis,
        field=np.zeros((4, 3), dtype=np.float32),
        lon_edges=np.linspace(0.0, 360.0, 5),
        lat_edges=np.linspace(-90.0, 90.0, 4),
        vmax=1.0,
        show_left=True,
        show_bottom=True,
    )
    figure.canvas.draw()

    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "0°", "60°E", "120°E", "180°", "120°W", "60°W",
    ]
    assert [label.get_text() for label in axis.get_yticklabels()] == [
        "60°S", "30°S", "0°", "30°N", "60°N",
    ]
    assert not any(
        line.get_visible()
        for line in axis.get_xgridlines() + axis.get_ygridlines()
    )
    plt.close(figure)
