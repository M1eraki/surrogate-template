#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_brier_skill_score_cache.npz")
SAVE_HIGH_PATH = Path(__file__).with_name("flow_forecast_003_ens10_brier_skill_score_high.png")
SAVE_LOW_PATH = Path(__file__).with_name("flow_forecast_003_ens10_brier_skill_score_low.png")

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

FIGSIZE = (18, 8)
DPI = 200
TITLE_FONT_SIZE = 18
TARGET_TITLE_FONT_SIZE = 11
AXIS_LABEL_FONT_SIZE = 12
TICK_FONT_SIZE = 10
LINE_WIDTH = 2.0
GRID_ALPHA = 0.25
LEAD_TIME_TICKS_DAYS = np.arange(0.0, 10.0 + 1e-9, 2.0)


def _target_selection(
    cache_target_labels: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    label_to_index = {str(label): idx for idx, label in enumerate(cache_target_labels.tolist())}
    selected_indices: list[int] = []
    selected_titles: list[str] = []
    for target_label, alias in TARGET_SPECS:
        idx = label_to_index.get(target_label)
        if idx is None:
            continue
        selected_indices.append(idx)
        selected_titles.append(alias)
    if not selected_indices:
        raise RuntimeError("None of TARGET_SPECS were found in the brier skill score cache.")
    return np.asarray(selected_indices, dtype=np.int64), selected_titles


def plot_side(
    metric: np.ndarray,
    lead_days: np.ndarray,
    quantile_labels: np.ndarray,
    quantile_sides: np.ndarray,
    target_labels: np.ndarray,
    side: str,
    save_path: Path,
) -> None:
    target_indices, titles = _target_selection(target_labels)
    quantile_indices = np.flatnonzero(quantile_sides == side)
    if quantile_indices.size == 0:
        raise RuntimeError(f"No quantiles found for side={side!r}.")

    fig, axes = plt.subplots(len(quantile_indices), len(target_indices), figsize=FIGSIZE, sharex=True, sharey=False)
    axes = np.asarray(axes)
    if axes.ndim == 1:
        if len(quantile_indices) == 1:
            axes = axes[None, :]
        else:
            axes = axes[:, None]

    fig.suptitle(f"Flow Forecast 003 Ens10 Brier Skill Score ({side} extremes)", fontsize=TITLE_FONT_SIZE, y=0.98)
    fig.supylabel("Brier skill score", fontsize=AXIS_LABEL_FONT_SIZE, x=0.01)
    fig.supxlabel("Lead time (days)", fontsize=AXIS_LABEL_FONT_SIZE, y=0.04)

    for row, qidx in enumerate(quantile_indices):
        qlabel = str(quantile_labels[qidx])
        axes[row, 0].set_ylabel(qlabel, fontsize=AXIS_LABEL_FONT_SIZE)
        for col, tidx in enumerate(target_indices):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(titles[col], fontsize=TARGET_TITLE_FONT_SIZE)
            ax.plot(
                lead_days,
                metric[tidx, qidx, :],
                linewidth=LINE_WIDTH,
                color="#5B8FF9",
            )
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
            ax.grid(True, alpha=GRID_ALPHA)
            ax.set_xticks(LEAD_TIME_TICKS_DAYS)
            ax.set_xlim(float(lead_days.min()), float(lead_days.max()))
            ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)

    fig.tight_layout(rect=(0.03, 0.06, 1.0, 0.95))
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {save_path}")


def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Brier skill score cache not found: {CACHE_PATH}\n"
            "Run evaluation/flow_forecast_003_ens10_brier_skill_score.py first."
        )

    cache = np.load(CACHE_PATH, allow_pickle=False)
    plot_side(
        metric=cache["brierskillscore"],
        lead_days=cache["lead_days"],
        quantile_labels=cache["quantile_labels"],
        quantile_sides=cache["quantile_sides"],
        target_labels=cache["target_labels"],
        side="high",
        save_path=SAVE_HIGH_PATH,
    )
    plot_side(
        metric=cache["brierskillscore"],
        lead_days=cache["lead_days"],
        quantile_labels=cache["quantile_labels"],
        quantile_sides=cache["quantile_sides"],
        target_labels=cache["target_labels"],
        side="low",
        save_path=SAVE_LOW_PATH,
    )


if __name__ == "__main__":
    main()
