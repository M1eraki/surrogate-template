#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np


CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_ensemble_metrics_cache.npz")
SAVE_PREFIX = Path(__file__).with_name("flow_forecast_003_ens10_ensemble_metrics")

# Plot only selected targets from the cached full evaluation.
TARGET_SPECS = [
    ("2m_temperature@surface", "T2m"),
    ("10m_u_component_of_wind@surface", "U10"),
    ("10m_v_component_of_wind@surface", "V10"),
    ("mean_sea_level_pressure@surface", "MSLP"),
    ("specific_humidity@700", "Q700"),
    ("temperature@500", "T500"),
    ("u_component_of_wind@250", "U250"),
    ("geopotential@500", "Z500"),
]

BASE_FONT_SIZE = 22
AXIS_LABEL_FONT_SIZE = 24
TITLE_FONT_SIZE = 24
LEGEND_FONT_SIZE = 20
LINE_WIDTH = 3.0
MARKER_SIZE = 7.0
FIGSIZE = (22, 18)
DPI = 220
GRID_ALPHA = 0.25
LEAD_TICKS_DAYS = np.arange(0.0, 10.0 + 1e-9, 2.0)
N_COLS = 4
LINEAR_METRIC_YLIM: dict[str, tuple[float, float] | None] = {
    "spread_skill_ratio": None,
    "ensemble_mean_rmse": None,
    "ensemble_spread": None,
    "crps": None,
}

METRIC_ORDER = [
    ("ensemble_mean_rmse", "Ensemble Mean RMSE", "#1B9E77", "ensemble_mean_rmse"),
    ("ensemble_spread", "Ensemble Spread", "#7570B3", "ensemble_spread"),
    ("spread_skill_ratio", "Spread-Skill Ratio", "#D95F02", "spread_skill_ratio"),
    ("crps", "CRPS", "#E7298A", "crps"),
]

SOURCE_STYLES = {
    "flow_forecast_003_ens10": {
        "label": "Flow 003 ens10",
        "color": "#6A3D9A",
        "lw": LINE_WIDTH,
        "ls": "-",
    },
    "flow_forecast_nemb512_ens10_seed1": {
        "label": "nemb512 ens10 seed1",
        "color": "#193E8F",
        "lw": LINE_WIDTH,
        "ls": "--",
    },
}
DEFAULT_SOURCE_STYLE = {
    "color": "#1B9E77",
    "lw": LINE_WIDTH,
    "ls": "-",
}


plt.rcParams.update(
    {
        "font.size": BASE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "xtick.labelsize": BASE_FONT_SIZE,
        "ytick.labelsize": BASE_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


def load_cache(path: Path = CACHE_PATH) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _parse_var_level(var_level: str) -> tuple[str, float | None]:
    if "@" not in var_level:
        raise ValueError(f"Invalid TARGET_SPECS entry {var_level!r}; expected 'var@level'.")
    var_name, level_str = var_level.split("@", 1)
    level_str = level_str.strip()
    if level_str == "surface":
        return var_name, None
    return var_name, float(level_str)


def _target_selection(cache: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    var_names = [str(v) for v in cache["target_var_names"]]
    levels = np.asarray(cache["target_levels"], dtype=np.float64)

    key_to_index: dict[tuple[str, float | None], int] = {}
    for idx, (var_name, level_value) in enumerate(zip(var_names, levels, strict=True)):
        level_key = None if np.isnan(level_value) else float(level_value)
        key_to_index[(var_name, level_key)] = idx

    selected_indices: list[int] = []
    selected_titles: list[str] = []
    for var_level, title in TARGET_SPECS:
        key = _parse_var_level(str(var_level))
        if key in key_to_index:
            selected_indices.append(key_to_index[key])
            selected_titles.append(str(title))

    if not selected_indices:
        raise RuntimeError("No cached targets match TARGET_SPECS.")

    return np.asarray(selected_indices, dtype=np.int64), selected_titles


def _metric_values_by_source(
    cache: dict[str, np.ndarray],
    metric_key: str,
    selected_indices: np.ndarray,
) -> tuple[np.ndarray, list[str], list[str]]:
    values = np.asarray(cache[metric_key], dtype=np.float64)
    if values.ndim == 2:
        source_keys = ["flow_forecast_003_ens10"]
        source_labels = ["Flow 003 ens10"]
        values = values[np.newaxis, selected_indices, :]
        return values, source_keys, source_labels
    if values.ndim != 3:
        raise ValueError(
            f"Expected metric array {metric_key!r} to have 2 or 3 dims, "
            f"got shape {values.shape}."
        )

    if "source_keys" in cache:
        source_keys = [str(value) for value in cache["source_keys"]]
    else:
        source_keys = [f"source_{idx}" for idx in range(values.shape[0])]
    if "source_labels" in cache:
        source_labels = [str(value) for value in cache["source_labels"]]
    else:
        source_labels = source_keys
    return values[:, selected_indices, :], source_keys, source_labels


def _source_style(source_key: str, source_label: str) -> dict[str, object]:
    style = dict(DEFAULT_SOURCE_STYLE)
    style.update(SOURCE_STYLES.get(source_key, {}))
    style.pop("label", None)
    style["label"] = SOURCE_STYLES.get(source_key, {}).get(
        "label",
        source_label,
    )
    return style


def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cache file not found: {CACHE_PATH}. "
            "Run flow_forecast_003_ens10_ensemble_metrics.py first."
        )

    cache = load_cache(CACHE_PATH)
    selected_indices, selected_titles = _target_selection(cache)
    target_labels = np.asarray(selected_titles, dtype=object)
    lead_days = cache["lead_days"]
    ntargets = int(len(target_labels))
    ncols = min(max(1, N_COLS), ntargets)
    nrows = int(np.ceil(ntargets / ncols))

    for metric_key, metric_label, color, filename_suffix in METRIC_ORDER:
        metric_values, source_keys, source_labels = _metric_values_by_source(
            cache,
            metric_key,
            selected_indices,
        )
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(6.0 * ncols, 4.0 * nrows),
            dpi=DPI,
            sharex=True,
            sharey=False,
        )
        axes = np.atleast_1d(axes).reshape(nrows, ncols)

        for itarget, target_label in enumerate(target_labels):
            row = itarget // ncols
            col = itarget % ncols
            ax = axes[row, col]
            for isource, (source_key, source_label) in enumerate(
                zip(source_keys, source_labels, strict=True)
            ):
                style = _source_style(source_key, source_label)
                legend_label = style.pop("label")
                ax.plot(
                    lead_days,
                    metric_values[isource, itarget],
                    label=legend_label if itarget == 0 else None,
                    **style,
                )
            ax.grid(True, which="major", ls="--", alpha=GRID_ALPHA)
            ax.set_xlim(0.0, 10.0)
            ax.set_xticks(LEAD_TICKS_DAYS)
            y_lim = LINEAR_METRIC_YLIM.get(metric_key)
            if y_lim is not None:
                ax.set_ylim(*y_lim)
            ax.set_title(str(target_label), pad=8)
            if metric_key == "spread_skill_ratio":
                ax.axhline(1.0, color="black", lw=1.1, alpha=0.4)
            if row == nrows - 1:
                ax.set_xlabel("Lead time (days)")
            if col == 0:
                ax.set_ylabel(metric_label)

        for iax in range(ntargets, nrows * ncols):
            row = iax // ncols
            col = iax % ncols
            axes[row, col].axis("off")

        fig.suptitle(
            f"{metric_label} | Flow Forecast Ensemble Metrics",
            y=0.995,
        )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=max(1, len(handles)),
                frameon=False,
                bbox_to_anchor=(0.5, 0.975),
            )
        fig.tight_layout(rect=(0.02, 0.02, 1.0, 0.97))
        save_path = SAVE_PREFIX.with_name(f"{SAVE_PREFIX.name}_{filename_suffix}.png")
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        print(f"Saved figure to: {save_path}")


if __name__ == "__main__":
    main()
