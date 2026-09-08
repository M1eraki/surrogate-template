# Continuous-Mask LIME BINX Events Plot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone plotting script for all continuous grouped-mask LIME BINX event/lead outputs, with summary heatmaps, weighted-fit diagnostics, and per-event coefficient bars.

**Architecture:** A continuous-result loader validates the new JSON/CSV schema and adapts weighted diagnostics to the column names consumed by the existing plotting helpers. The new script reuses established heatmap and bar rendering functions while owning continuous-specific paths, labels, filenames, and CLI behavior; the binary-LIME scripts remain unchanged.

**Tech Stack:** Python 3.12, pandas, NumPy, matplotlib Agg, pytest.

---

## File Structure

- Create `evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`: continuous output loader, plotting adapters, CLI, and main entry point.
- Create `tests/test_plot_continuous_mask_lime_binx_events_summary.py`: schema, CLI, matrix, and rendering tests with temporary files.
- Reuse without modification `evaluation/lime/plot_lime_official_binx_events_summary.py`: heatmap, metric-line, matrix, and bar primitives.

The workspace path `evaluation` is a symlink outside the Git worktree and
`tests/` is ignored. Implementation files therefore cannot be committed from
this checkout; verification must explicitly report their filesystem paths and
test results.

### Task 1: Continuous Output Loader

**Files:**
- Create: `tests/test_plot_continuous_mask_lime_binx_events_summary.py`
- Create: `evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`

- [ ] **Step 1: Write failing loader tests**

Create a fixture writer and tests for nested output paths, sorting, diagnostic
aliases, and sibling-file fallback:

```python
import json

import pandas as pd
import pytest

from evaluation.lime.plot_continuous_mask_lime_binx_events_summary import (
    EXPLANATION_TYPE,
    load_continuous_lime_events_outputs,
)


def _write_case(tmp_path, event_id, lead_day, *, member_seed=1001, nested_path=True):
    stem = (
        f"continuous_mask_lime_binx_single_member_event{event_id:02d}_"
        f"lead{lead_day}d_seed{member_seed}"
    )
    weights_path = tmp_path / f"{stem}_weights.csv"
    pd.DataFrame(
        {
            "feature_index": range(10),
            "feature_name": ["Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP"],
            "weight": [0.1] * 10,
            "abs_weight": [0.1] * 10,
            "normalized_importance": [0.1] * 10,
            "rank": range(1, 11),
        }
    ).to_csv(weights_path, index=False)
    summary = {
        "explanation_type": EXPLANATION_TYPE,
        "event_id": event_id,
        "start_date": "2020-01-01",
        "lead_day": lead_day,
        "valid_date": "2020-01-02",
        "weighted_r2": 0.8,
        "weighted_rmse": 0.04,
        "original_black_box_binx": 1.2,
        "surrogate_binx_at_q0": 1.1,
        "original_local_error": 0.1,
        "experiment_settings": {"member_seed": member_seed},
    }
    if nested_path:
        summary["output_paths"] = {"weights_csv": str(weights_path)}
    (tmp_path / f"{stem}_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_loader_reads_continuous_outputs_and_adds_plot_aliases(tmp_path):
    _write_case(tmp_path, 2, 1)
    _write_case(tmp_path, 1, 3)
    summaries, weights = load_continuous_lime_events_outputs(
        tmp_path, event_ids=[1, 2], member_seed=1001
    )
    assert summaries[["event_id", "lead_day"]].to_records(index=False).tolist() == [(1, 3), (2, 1)]
    assert summaries["lime_score_r2"].tolist() == [0.8, 0.8]
    assert summaries["lime_rmse"].tolist() == [0.04, 0.04]
    assert set(weights["feature_name"]) == {"Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP"}


def test_loader_falls_back_to_sibling_weights_file(tmp_path):
    _write_case(tmp_path, 1, 1, nested_path=False)
    summaries, weights = load_continuous_lime_events_outputs(
        tmp_path, event_ids=[1], member_seed=1001
    )
    assert summaries["lead_day"].tolist() == [1]
    assert len(weights) == 10


def test_loader_rejects_wrong_explanation_type(tmp_path):
    _write_case(tmp_path, 1, 1)
    summary_path = next(tmp_path.glob("*_summary.json"))
    summary = json.loads(summary_path.read_text())
    summary["explanation_type"] = "binary_lime"
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="explanation_type"):
        load_continuous_lime_events_outputs(tmp_path, event_ids=[1], member_seed=1001)
```

- [ ] **Step 2: Run tests and confirm the module is missing**

Run:

```bash
env MPLCONFIGDIR=/tmp/mymodel_matplotlib_cache \
  PYTHONPYCACHEPREFIX=/tmp/mymodel_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q tests/test_plot_continuous_mask_lime_binx_events_summary.py
```

Expected: collection fails with `ModuleNotFoundError` for the new plotting
module.

- [ ] **Step 3: Implement constants, path resolution, and loader**

Create the new module with these interfaces and validations:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mymodel_matplotlib_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

SCRIPT_DIR = Path(__file__).absolute().parent
REPO_DIR = SCRIPT_DIR.parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from evaluation.lime.plot_lime_official_binx_events_summary import (
    _parse_int_list,
)

EXPLANATION_TYPE = "continuous_group_mask_lime_single_member_binx"
GROUP_NAMES = ["Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP"]
DEFAULT_INPUT_DIR = SCRIPT_DIR / "continuous_mask_lime_binx_single_member"
SUMMARY_REQUIRED = {
    "event_id", "start_date", "lead_day", "weighted_r2", "weighted_rmse",
    "original_black_box_binx", "surrogate_binx_at_q0", "original_local_error",
}
WEIGHT_REQUIRED = {
    "feature_index", "feature_name", "weight", "abs_weight",
    "normalized_importance", "rank",
}


def _summary_pattern(event_id: int, member_seed: int) -> str:
    return (
        f"continuous_mask_lime_binx_single_member_event{event_id:02d}_"
        f"lead*d_seed{member_seed}_summary.json"
    )


def _weights_path(summary_path: Path, summary: dict) -> Path:
    value = summary.get("output_paths", {}).get("weights_csv")
    if value:
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = summary_path.parent / candidate
        if candidate.exists():
            return candidate
    fallback = summary_path.with_name(summary_path.name.replace("_summary.json", "_weights.csv"))
    if not fallback.exists():
        raise FileNotFoundError(f"Missing weights CSV for {summary_path}: {fallback}")
    return fallback


def load_continuous_lime_events_outputs(input_dir, *, event_ids, member_seed=1001):
    summaries = []
    weight_frames = []
    seen = set()
    for requested_event_id in map(int, event_ids):
        paths = sorted(Path(input_dir).glob(_summary_pattern(requested_event_id, int(member_seed))))
        if not paths:
            raise FileNotFoundError(f"No continuous-mask summary files for event {requested_event_id}")
        for summary_path in paths:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            missing = SUMMARY_REQUIRED.difference(summary)
            if missing:
                raise KeyError(f"{summary_path} is missing summary fields: {sorted(missing)}")
            if summary.get("explanation_type") != EXPLANATION_TYPE:
                raise ValueError(f"Unexpected explanation_type in {summary_path}")
            event_id = int(summary["event_id"])
            lead_day = int(summary["lead_day"])
            if event_id != requested_event_id:
                raise ValueError(f"Event mismatch in {summary_path}")
            key = (event_id, lead_day)
            if key in seen:
                raise ValueError(f"Duplicate event/lead summary: {key}")
            seen.add(key)
            settings = summary.get("experiment_settings", {})
            if int(settings.get("member_seed", member_seed)) != int(member_seed):
                raise ValueError(f"Member seed mismatch in {summary_path}")
            row = dict(summary)
            row["member_seed"] = int(member_seed)
            row["lime_score_r2"] = float(summary["weighted_r2"])
            row["lime_rmse"] = float(summary["weighted_rmse"])
            summaries.append(row)

            weights = pd.read_csv(_weights_path(summary_path, summary))
            missing_weights = WEIGHT_REQUIRED.difference(weights.columns)
            if missing_weights:
                raise KeyError(f"Weights are missing columns: {sorted(missing_weights)}")
            if set(weights["feature_name"].astype(str)) != set(GROUP_NAMES) or len(weights) != 10:
                raise ValueError(f"Weights for {key} must contain each of the 10 groups once")
            weights = weights.copy()
            weights["event_id"] = event_id
            weights["lead_day"] = lead_day
            weights["start_date"] = str(summary["start_date"])
            weight_frames.append(weights)
    summary_df = pd.DataFrame(summaries).sort_values(["event_id", "lead_day"]).reset_index(drop=True)
    weights_df = pd.concat(weight_frames, ignore_index=True).sort_values(
        ["event_id", "lead_day", "abs_weight"], ascending=[True, True, False]
    )
    return summary_df, weights_df.reset_index(drop=True)
```

- [ ] **Step 4: Run loader tests**

Run the command from Step 2. Expected: the loader tests pass.

### Task 2: Continuous Plot Adapters

**Files:**
- Modify: `tests/test_plot_continuous_mask_lime_binx_events_summary.py`
- Modify: `evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`

- [ ] **Step 1: Add failing rendering tests**

Add tests which build two-event DataFrames and require all output types:

```python
def _frames():
    summaries = pd.DataFrame({
        "event_id": [1, 1, 2, 2],
        "lead_day": [1, 3, 1, 3],
        "start_date": ["2020-01-01"] * 2 + ["2020-02-01"] * 2,
        "weighted_r2": [0.9, 0.8, 0.85, 0.75],
        "weighted_rmse": [0.02, 0.04, 0.03, 0.05],
        "lime_score_r2": [0.9, 0.8, 0.85, 0.75],
        "lime_rmse": [0.02, 0.04, 0.03, 0.05],
    })
    rows = []
    for event_id in (1, 2):
        for lead_day in (1, 3):
            for feature_i, name in enumerate(GROUP_NAMES):
                weight = (feature_i + 1) * 0.01 * (-1 if feature_i % 2 else 1)
                rows.append({
                    "event_id": event_id, "lead_day": lead_day,
                    "feature_name": name, "weight": weight,
                    "abs_weight": abs(weight), "start_date": "2020-01-01",
                })
    return summaries, pd.DataFrame(rows)


def test_all_continuous_plot_modes_write_nonempty_pngs(tmp_path):
    summaries, weights = _frames()
    summary_path = plot_continuous_events_summary(
        summaries, weights, event_ids=[1, 2], output_path=tmp_path / "summary.png",
        top_n=10, dpi=60, shared_colorbar=False,
    )
    combined_path = plot_continuous_combined_summary(
        summaries, weights, event_ids=[1, 2], output_path=tmp_path / "combined.png",
        top_n=10, dpi=60, shared_colorbar=True,
    )
    r2_path = plot_continuous_r2_events(
        summaries, event_ids=[1, 2], output_path=tmp_path / "r2.png", dpi=60,
    )
    bar_paths = plot_continuous_event_bar_plots(
        summaries, weights, event_ids=[1, 2], output_dir=tmp_path / "bars",
        top_n=10, dpi=60, member_seed=1001,
    )
    for path in [summary_path, combined_path, r2_path, *bar_paths]:
        assert path.exists()
        assert path.stat().st_size > 0
```

- [ ] **Step 2: Run the rendering test and verify missing functions fail**

Run:

```bash
env MPLCONFIGDIR=/tmp/mymodel_matplotlib_cache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q \
  tests/test_plot_continuous_mask_lime_binx_events_summary.py::test_all_continuous_plot_modes_write_nonempty_pngs
```

Expected: import or attribute failure for continuous plotting wrappers.

- [ ] **Step 3: Implement wrappers around existing plot primitives**

Import and wrap the stable functions:

```python
from plot_lime_official_binx_events_summary import (
    EventBarPanel,
    build_event_bar_panels,
    plot_lime_bar_panel,
    plot_lime_combined_r2_summary,
    plot_lime_events_summary,
    plot_lime_r2_events,
)


def plot_continuous_events_summary(summaries, weights, **kwargs):
    return plot_lime_events_summary(
        summaries,
        weights,
        title="Continuous grouped-mask LIME BINX coefficients",
        colorbar_label="Ridge beta (BINX per unit q)",
        **kwargs,
    )


def plot_continuous_combined_summary(summaries, weights, **kwargs):
    return plot_lime_combined_r2_summary(
        summaries,
        weights,
        r2_title=r"Weighted $R^2$",
        rmse_title="Weighted RMSE",
        colorbar_label="Ridge beta (BINX per unit q)",
        **kwargs,
    )


def plot_continuous_r2_events(summaries, **kwargs):
    return plot_lime_r2_events(
        summaries,
        title=r"Weighted $R^2$",
        **kwargs,
    )


def plot_continuous_event_bar_plots(
    summaries, weights, *, event_ids, output_dir, top_n, dpi, member_seed=1001
):
    panels = build_event_bar_panels(
        summaries,
        weights,
        event_ids=event_ids,
        top_n=top_n,
        lead_days=sorted(summaries["lead_day"].astype(int).unique()),
        member_seed=member_seed,
        feature_mode="grouped",
    )
    output_dir = Path(output_dir)
    paths = []
    for panel_i, panel in enumerate(panels):
        if panel_i < len(event_ids):
            suffix = f"event{int(event_ids[panel_i]):02d}"
        else:
            suffix = "events_mean"
        renamed = EventBarPanel(
            title=panel.title.replace("LIME beta", "continuous-mask Ridge beta"),
            matrix=panel.matrix,
            file_stem=(
                f"continuous_mask_lime_binx_single_member_{suffix}_"
                f"seed{int(member_seed)}"
            ),
        )
        path = output_dir / f"{renamed.file_stem}_beta_bars.png"
        paths.append(plot_lime_bar_panel(renamed, output_path=path, dpi=int(dpi)))
    return paths
```

- [ ] **Step 4: Run rendering tests**

Run the command from Step 2 without the test selector. Expected: all loader
and rendering tests pass.

### Task 3: CLI And End-to-End Main Flow

**Files:**
- Modify: `tests/test_plot_continuous_mask_lime_binx_events_summary.py`
- Modify: `evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`

- [ ] **Step 1: Add failing CLI tests**

```python
from evaluation.lime.plot_continuous_mask_lime_binx_events_summary import (
    DEFAULT_INPUT_DIR,
    _parse_args,
    _resolve_output_paths,
)


def test_cli_defaults_are_continuous_group_defaults():
    args = _parse_args([])
    assert args.input_dir == DEFAULT_INPUT_DIR
    assert args.event_ids == "1,2,3,4,5,6,7"
    assert args.member_seed == 1001
    assert args.top_n == 10
    assert args.bar_top_n == 10
    assert not hasattr(args, "feature_mode")


def test_default_output_names_are_continuous(tmp_path):
    args = _parse_args(["--input-dir", str(tmp_path), "--member-seed", "123"])
    main_path, bar_dir = _resolve_output_paths(args)
    assert main_path.name == "continuous_mask_lime_binx_single_member_events_seed123_summary.png"
    assert bar_dir.name == "continuous_mask_lime_binx_single_member_events_seed123_beta_bars"
```

- [ ] **Step 2: Run CLI tests and verify missing interfaces fail**

Run the focused test file. Expected: failure for `_parse_args` or
`_resolve_output_paths`.

- [ ] **Step 3: Implement parser, output naming, and main**

```python
def _parse_args(argv=None):
    parser = argparse.ArgumentParser("Plot continuous grouped-mask LIME BINX event summaries.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--event-ids", default="1,2,3,4,5,6,7")
    parser.add_argument("--member-seed", type=int, default=1001)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--bar-top-n", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--bar-output-dir", type=Path, default=None)
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--r2-only", action="store_true")
    parser.add_argument("--no-bar-plots", action="store_true")
    parser.add_argument("--shared-colorbar", action="store_true")
    return parser.parse_args(argv)


def _resolve_output_paths(args):
    mode = "combined" if args.combined else "r2" if args.r2_only else "summary"
    stem = f"continuous_mask_lime_binx_single_member_events_seed{int(args.member_seed)}"
    output_path = args.output_path or args.input_dir / f"{stem}_{mode}.png"
    bar_dir = args.bar_output_dir or args.input_dir / f"{stem}_beta_bars"
    return Path(output_path), Path(bar_dir)


def main(argv=None):
    args = _parse_args(argv)
    if args.combined and args.r2_only:
        raise ValueError("--combined and --r2-only are mutually exclusive")
    if args.top_n <= 0 or args.bar_top_n <= 0 or args.dpi <= 0:
        raise ValueError("top-n, bar-top-n, and dpi must be positive")
    event_ids = _parse_int_list(args.event_ids, name="event_ids")
    output_path, bar_output_dir = _resolve_output_paths(args)
    summaries, weights = load_continuous_lime_events_outputs(
        args.input_dir, event_ids=event_ids, member_seed=args.member_seed
    )
    if args.r2_only:
        print(plot_continuous_r2_events(
            summaries, event_ids=event_ids, output_path=output_path, dpi=args.dpi
        ))
        return 0
    if args.combined:
        print(plot_continuous_combined_summary(
            summaries, weights, event_ids=event_ids, output_path=output_path,
            top_n=args.top_n, dpi=args.dpi, shared_colorbar=args.shared_colorbar,
        ))
        return 0
    print(plot_continuous_events_summary(
        summaries, weights, event_ids=event_ids, output_path=output_path,
        top_n=args.top_n, dpi=args.dpi, shared_colorbar=args.shared_colorbar,
    ))
    if not args.no_bar_plots:
        for path in plot_continuous_event_bar_plots(
            summaries, weights, event_ids=event_ids, output_dir=bar_output_dir,
            top_n=args.bar_top_n, dpi=args.dpi, member_seed=args.member_seed,
        ):
            print(path)
    return 0
```

- [ ] **Step 4: Run all new tests**

Run:

```bash
env MPLCONFIGDIR=/tmp/mymodel_matplotlib_cache \
  PYTHONPYCACHEPREFIX=/tmp/mymodel_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q tests/test_plot_continuous_mask_lime_binx_events_summary.py
```

Expected: all tests pass.

### Task 4: Regression And Artifact Verification

**Files:**
- Verify: `evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`
- Verify: `tests/test_plot_continuous_mask_lime_binx_events_summary.py`

- [ ] **Step 1: Compile the new script**

```bash
env PYTHONPYCACHEPREFIX=/tmp/mymodel_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py
```

Expected: exit code 0 and no output.

- [ ] **Step 2: Run new and existing plotting tests together**

```bash
env MPLCONFIGDIR=/tmp/mymodel_matplotlib_cache \
  PYTHONPYCACHEPREFIX=/tmp/mymodel_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q \
  tests/test_plot_continuous_mask_lime_binx_events_summary.py \
  tests/test_plot_lime_official_binx_events_summary.py
```

Expected: all tests pass; warnings may include the existing xarray NumPy
timedelta deprecation.

- [ ] **Step 3: Check the command-line interface**

```bash
env MPLCONFIGDIR=/tmp/mymodel_matplotlib_cache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py --help
```

Expected: all designed flags are listed and `--feature-mode` is absent.

- [ ] **Step 4: Render real outputs when available**

First check:

```bash
find evaluation/lime/continuous_mask_lime_binx_single_member \
  -maxdepth 1 -name '*_summary.json' -print -quit
```

If a path is returned, run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py \
  --event-ids 1,2,3,4,5,6,7 --member-seed 1001 --combined
```

Expected: a nonempty combined PNG is printed. If no summary exists, report
that integration rendering was skipped rather than fabricating output.

- [ ] **Step 5: Inspect generated smoke-test images**

Open at least the summary and combined smoke-test PNGs with the local image
viewer and verify readable labels, no overlap, a nonblank heatmap, and visible
metric lines. If pytest temporary files have already been removed, rerun one
rendering test with a stable `/tmp/continuous_lime_plot_review` output path.

- [ ] **Step 6: Report completion**

Report the new script path, test counts, whether real-output rendering ran,
and these example commands:

```bash
python plot_continuous_mask_lime_binx_events_summary.py
python plot_continuous_mask_lime_binx_events_summary.py --combined --shared-colorbar
python plot_continuous_mask_lime_binx_events_summary.py --r2-only
```
