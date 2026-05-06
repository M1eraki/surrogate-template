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


CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_rankhist_cache.npz")
SAVE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_rankhist.png")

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
PLOT_LEAD_DAYS = [3, 5, 7, 10]

BASE_FONT_SIZE = 28
AXIS_LABEL_FONT_SIZE = 28
TITLE_FONT_SIZE = 28
LEGEND_FONT_SIZE = 20
LINE_WIDTH = 4.0
FIGSIZE = (58, 20)
DPI = 220
GRID_ALPHA = 0.25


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


def _lead_selection(cache: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    lead_days = np.asarray(cache["lead_days"], dtype=np.float64)
    if not PLOT_LEAD_DAYS:
        indices = np.arange(lead_days.shape[0], dtype=np.int64)
        labels = [f"{int(round(day))} day" if int(round(day)) == 1 else f"{int(round(day))} days" for day in lead_days]
        return indices, labels

    selected_indices: list[int] = []
    selected_labels: list[str] = []
    for day in PLOT_LEAD_DAYS:
        matches = np.where(np.isclose(lead_days, float(day)))[0]
        if matches.size == 0:
            continue
        selected_indices.append(int(matches[0]))
        selected_labels.append(f"{int(day)} day" if int(day) == 1 else f"{int(day)} days")

    if not selected_indices:
        raise RuntimeError("No cached lead times match PLOT_LEAD_DAYS.")

    return np.asarray(selected_indices, dtype=np.int64), selected_labels


def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cache file not found: {CACHE_PATH}. "
            "Run flow_forecast_003_ens10_rankhist.py first."
        )

    cache = load_cache(CACHE_PATH)
    target_indices, target_titles = _target_selection(cache)
    lead_indices, lead_labels = _lead_selection(cache)

    rank_x = np.asarray(cache["rank_normalized"], dtype=np.float64)
    rankhist = np.asarray(cache["rankhist"], dtype=np.float64)
    uniform_frequency = 1.0 / float(np.asarray(cache["rank_bins"]).shape[0])

    nrows = len(lead_indices)
    ncols = len(target_indices)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=FIGSIZE,
        dpi=DPI,
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    for row, (lead_idx, lead_label) in enumerate(zip(lead_indices, lead_labels, strict=True)):
        for col, (target_idx, target_title) in enumerate(zip(target_indices, target_titles, strict=True)):
            ax = axes[row, col]
            values = rankhist[target_idx, lead_idx]
            ax.plot(
                rank_x,
                values,
                color="#6A3D9A",
                lw=LINE_WIDTH,
            )
            ax.grid(True, which="major", ls="--", alpha=GRID_ALPHA)
            ax.axhline(uniform_frequency, color="black", lw=1.1, alpha=0.4)
            ax.set_xlim(0.0, 1.0)
            ax.set_xticks([0.0, 0.5, 1.0])
            if row == 0:
                ax.set_title(target_title, pad=8)
            if col == 0:
                ax.set_ylabel(lead_label)
            if row == nrows - 1:
                ax.set_xlabel("Rank (normalized)")

    fig.supylabel("Frequency")
    fig.suptitle(
        f"Flow Forecast Rank Histogram (n={int(cache['nmembers'][0])} members)",
        y=0.995,
    )
    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.97))
    fig.savefig(SAVE_PATH, dpi=DPI, bbox_inches="tight")
    print(f"Saved figure to: {SAVE_PATH}")


if __name__ == "__main__":
    main()
