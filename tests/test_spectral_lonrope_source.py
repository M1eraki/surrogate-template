from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_spectral_module(monkeypatch):
    opened_paths: list[Path] = []
    coord_checks: list[tuple[str, str]] = []

    dependency = types.ModuleType("spatial_power_spectrum")
    dependency.LEAD_HOURS = [24]
    dependency.TARGETS = []
    dependency.ds_flow_mean = object()
    dependency.ds_flow_member0 = object()
    dependency.ds_geoarches_det = object()
    dependency.ds_geoarches = object()
    dependency.ds_lonrope_det = object()
    dependency.ds_mymodel = object()
    dependency.ds_truth = object()
    dependency.geoarches_local_lead_indices = {}
    dependency.lead_plans = {}
    dependency.mymodel_local_lead_indices = {}
    dependency.selected_geoarches_leads = []
    dependency.selected_mymodel_leads = []

    def open_zarr(path):
        opened_paths.append(Path(path))
        return object()

    def assert_matching_coord(_reference, _other, coord_name, **labels):
        coord_checks.append((coord_name, str(labels.get("other_label"))))

    dependency.open_zarr = open_zarr
    dependency.assert_matching_coord = assert_matching_coord
    for name in (
        "_load_forecast_numpy",
        "_load_truth_numpy",
        "select_geoarches_block",
        "select_mymodel_block",
        "select_packed_forecast_block",
        "select_truth_block",
        "target_title",
        "lead_title",
    ):
        setattr(dependency, name, lambda *args, **kwargs: None)

    monkeypatch.setitem(sys.modules, "spatial_power_spectrum", dependency)
    module_path = REPO_ROOT / "evaluation" / "spectral_fidelity_era5.py"
    spec = importlib.util.spec_from_file_location(
        "spectral_fidelity_era5",
        module_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "spectral_fidelity_era5", module)
    spec.loader.exec_module(module)
    return module, opened_paths, coord_checks


def test_spectral_fidelity_registers_lonrope_forecast(monkeypatch) -> None:
    module, opened_paths, coord_checks = _load_spectral_module(monkeypatch)

    expected_path = (
        REPO_ROOT
        / "data/forecasts/det_forecast_lonrope_fp32/forecast.zarr"
    ).resolve()
    assert expected_path not in opened_paths
    assert module.MODEL_STYLES["lonrope_det"]["label"] == (
        "XuanJi-Det-LonRoPE"
    )
    assert ("init_time", "det_forecast_lonrope_fp32") not in coord_checks
    assert ("lead_time", "det_forecast_lonrope_fp32") not in coord_checks


def test_spectral_plot_draws_lonrope_curve(monkeypatch, tmp_path) -> None:
    spectral_module, _, _ = _load_spectral_module(monkeypatch)
    plot_path = REPO_ROOT / "evaluation" / "plot_spectral_fidelity_era5.py"
    spec = importlib.util.spec_from_file_location(
        "plot_spectral_fidelity_era5_test",
        plot_path,
    )
    assert spec is not None and spec.loader is not None
    plot_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_module)

    cache = {
        "wavelength_1e3_km": np.asarray([10.0, 1.0]),
        "lead_hours": np.asarray([24]),
        "target_labels": np.asarray(["Z500"]),
        "model_keys": np.asarray(["mymodel", "lonrope_det"]),
        "truth_power_by_model": np.ones((1, 1, 2, 2)),
        "model_power": np.asarray([[[[1.0, 0.9], [1.0, 0.8]]]]),
        "ratio": np.asarray([[[[1.0, 0.9], [1.0, 0.8]]]]),
    }
    monkeypatch.setattr(plot_module, "load_cache", lambda _path: cache)
    monkeypatch.setattr(plot_module, "SAVE_PATH", tmp_path / "ratio.png")
    monkeypatch.setattr(
        plot_module,
        "SAVE_RAW_POWER_PATH",
        tmp_path / "raw.png",
    )

    plot_module.main()

    labels = {
        line.get_label()
        for figure_number in plt.get_fignums()
        for axis in plt.figure(figure_number).axes
        for line in axis.get_lines()
    }
    assert spectral_module.MODEL_STYLES["lonrope_det"]["label"] in labels
    assert (tmp_path / "ratio.png").exists()
    assert (tmp_path / "raw.png").exists()
    plt.close("all")


def test_spectral_plot_rejects_cache_without_lonrope(
        monkeypatch,
        tmp_path,
) -> None:
    _load_spectral_module(monkeypatch)
    plot_path = REPO_ROOT / "evaluation" / "plot_spectral_fidelity_era5.py"
    spec = importlib.util.spec_from_file_location(
        "plot_spectral_fidelity_era5_stale_cache_test",
        plot_path,
    )
    assert spec is not None and spec.loader is not None
    plot_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_module)

    stale_cache = {
        "wavelength_1e3_km": np.asarray([10.0, 1.0]),
        "lead_hours": np.asarray([24]),
        "target_labels": np.asarray(["Z500"]),
        "model_keys": np.asarray(["mymodel"]),
        "truth_power_by_model": np.ones((1, 1, 1, 2)),
        "model_power": np.ones((1, 1, 1, 2)),
        "ratio": np.ones((1, 1, 1, 2)),
    }
    monkeypatch.setattr(
        plot_module,
        "load_cache",
        lambda _path: stale_cache,
    )
    monkeypatch.setattr(plot_module, "SAVE_PATH", tmp_path / "ratio.png")
    monkeypatch.setattr(
        plot_module,
        "SAVE_RAW_POWER_PATH",
        tmp_path / "raw.png",
    )

    with pytest.raises(ValueError, match="lonrope_det.*spectral_fidelity_era5.py"):
        plot_module.main()
    plt.close("all")
