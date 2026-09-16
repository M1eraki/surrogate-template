"""Compatibility exports for forecast output writing."""

import numpy as np
import zarr

from flow_forecast.forecast.output import OutputWriter


def _zarr_region_write(
    zarr_array: zarr.Array,
    data: np.ndarray,
    region: tuple,
) -> None:
    r'''Preserve the historical private helper used by local tests.'''
    zarr_array.set_basic_selection(region, data)

__all__ = ["OutputWriter", "_zarr_region_write"]
