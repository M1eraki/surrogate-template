# European Blocking Feature Prevalence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Add blocking/non-blocking 6-hourly feature-active proportions, their difference, and a prevalence scatter plot without changing the existing candidate ranking.

**Architecture:** Reuse the already computed valid-time q array and define activity as q > 0. A focused helper computes equal-time or blocking-composition-standardised prevalence, its result is merged into the existing per-feature summary, and a focused plotting helper renders all finite feature pairs. Existing delta_A_adj sorting, decomposition, TM labels, and SAE encoding stay unchanged.

**Tech Stack:** Python, NumPy, pandas, matplotlib, pytest, MyModel Python environment.

---

## File structure

- Modify evaluation/sae/european_blocking_feature_area_amplitude.py: CLI, prevalence helper, summary integration, scatter, metadata, README, and run tag.
- Modify tests/test_sae_european_blocking_feature_area_amplitude.py: unit, plotting, CLI, and synthetic integration coverage.
- Do not add another production module because the feature reuses this script's private data model.
- evaluation resolves outside the Git worktree and the existing test is user-owned/untracked. Do not stage implementation files; preserve unrelated workspace state and use diff/hash checkpoints.

### Task 1: Add and isolate the prevalence-adjustment option

**Files:**
- Modify: tests/test_sae_european_blocking_feature_area_amplitude.py
- Modify: evaluation/sae/european_blocking_feature_area_amplitude.py:148-160,265-341,2291-2309

- [x] **Step 1: Write failing parser and run-tag tests**

Add to TestAreaAmplitudeUnittest:

    def test_prevalence_season_adjust_defaults_to_none(self) -> None:
        args = area.build_parser().parse_args([])
        assert args.season_adjust == "none"

    @pytest.mark.parametrize("mode", ["month", "season"])
    def test_run_tag_isolates_prevalence_adjustment(self, mode: str) -> None:
        args = area.build_parser().parse_args(["--season-adjust", mode])
        assert area._run_tag(args).endswith(f"_prevalence-{mode}")

- [x] **Step 2: Run the tests and verify RED**

Run from /cerea_raid/users/chaopeng.ji/workspace/GenWeaModel:

    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sae_prevalence_mpl \
    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
      MyModel/tests/test_sae_european_blocking_feature_area_amplitude.py \
      -p no:cacheprovider -p no:cov -o addopts= \
      --basetemp=/tmp/sae_prevalence_red -q \
      -k 'prevalence_season_adjust_defaults or run_tag_isolates'

Expected: failures because Namespace has no season_adjust and the tag has no prevalence suffix.

- [x] **Step 3: Add the option and tag isolation**

Add:

    PREVALENCE_ADJUSTMENTS = ("none", "month", "season")

Add to the analysis arguments:

    analysis.add_argument(
        "--season-adjust", choices=PREVALENCE_ADJUSTMENTS, default="none",
        help=(
            "Seasonal weighting of active-time proportions only: none "
            "(equal times), month, or season standardised to the "
            "blocking-time composition."
        ),
    )

Extend _run_tag:

    prevalence_adjust = getattr(args, "season_adjust", "none")
    if prevalence_adjust != "none":
        tag += f"_prevalence-{prevalence_adjust}"

- [x] **Step 4: Repeat Step 2 and verify GREEN**

Expected: 3 passed.

- [x] **Step 5: Checkpoint without staging user files**

Run git status --short and git diff --check. Confirm no unrelated file changed.

### Task 2: Compute 6-hourly active-feature prevalence

**Files:**
- Modify: tests/test_sae_european_blocking_feature_area_amplitude.py
- Modify: evaluation/sae/european_blocking_feature_area_amplitude.py:1008-1094,1183-1307

- [x] **Step 1: Write the failing equal-weight test**

    def test_feature_prevalence_equal_times_and_directions(self) -> None:
        q = np.array([
            [0.2, 0.0, 0.1, 0.0],
            [0.4, 0.0, 0.0, 0.0],
            [0.0, 0.3, 0.1, 0.0],
            [0.0, 0.2, 0.0, 0.0],
        ])
        labels = np.array([
            "blocking", "blocking", "non_blocking", "non_blocking",
        ], dtype=object)

        table, missing = area.feature_prevalence(
            q, labels, season_adjust="none",
        )

        assert missing == []
        np.testing.assert_allclose(
            table["p_blocking"], [1.0, 0.0, 0.5, 0.0],
        )
        np.testing.assert_allclose(
            table["p_non_blocking"], [0.0, 1.0, 0.5, 0.0],
        )
        np.testing.assert_allclose(table["p_diff"], [1.0, -1.0, 0.0, 0.0])
        assert table["p_direction"].tolist() == [
            "blocking_higher", "non_blocking_higher",
            "no_difference", "no_difference",
        ]

- [x] **Step 2: Write failing seasonal and missing-control tests**

    def test_feature_prevalence_targets_blocking_months(self) -> None:
        q = np.array([[1.0], [1.0], [1.0], [1.0],
                      [1.0], [0.0], [0.0]])
        labels = np.array(["blocking"] * 4 + ["non_blocking"] * 3, object)
        times = pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-02-02", "2020-02-03",
            "2020-01-02", "2020-01-03", "2020-02-04",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="month",
        )

        assert missing == []
        assert table.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert table.loc[0, "p_non_blocking"] == pytest.approx(0.125)

    def test_feature_prevalence_missing_control_is_undefined(self) -> None:
        q = np.ones((3, 2))
        labels = np.array(["blocking", "blocking", "non_blocking"], object)
        times = pd.to_datetime([
            "2020-03-01", "2020-04-01", "2020-04-02",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="month",
        )

        assert missing == ["03"]
        assert table["p_non_blocking"].isna().all()
        assert table["p_diff"].isna().all()
        assert set(table["p_direction"]) == {"undefined"}

    def test_feature_prevalence_standardises_seasons(self) -> None:
        q = np.array([[1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
        labels = np.array(["blocking"] * 3 + ["non_blocking"] * 4, object)
        times = pd.to_datetime([
            "2020-01-01", "2020-01-02", "2020-07-01",
            "2020-02-01", "2020-02-02", "2020-08-01", "2020-08-02",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="season",
        )

        assert missing == []
        assert table.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert table.loc[0, "p_non_blocking"] == pytest.approx(1.0 / 3.0)

- [x] **Step 3: Run -k feature_prevalence and verify RED**

Use the Task 1 pytest command with -k feature_prevalence.
Expected: failure because feature_prevalence is absent.

- [x] **Step 4: Implement feature_prevalence**

Add after seasonal_adjustment:

    def feature_prevalence(
            q: np.ndarray,
            labels: np.ndarray,
            times: pd.DatetimeIndex | None = None,
            season_adjust: str = "none",
    ) -> tuple[pd.DataFrame, list[str]]:
        """Active 6-hourly-time proportions of every feature by TM group."""
        share = np.asarray(q, dtype=np.float64)
        group = np.asarray(labels, dtype=object)
        if share.ndim != 2 or share.shape[0] != group.size:
            raise ValueError("q must be (time, feature) and align with labels.")
        if not np.isfinite(share).all():
            raise ValueError("q must be finite on the valid times.")
        if season_adjust not in PREVALENCE_ADJUSTMENTS:
            raise ValueError(
                f"season_adjust must be one of {PREVALENCE_ADJUSTMENTS}."
            )
        active = share > 0.0
        for name in GROUPS:
            if not np.any(group == name):
                raise ValueError(f"No valid {name} time.")

        missing: list[str] = []
        if season_adjust == "none":
            p_b = active[group == "blocking"].mean(axis=0)
            p_n = active[group == "non_blocking"].mean(axis=0)
        else:
            if times is None or len(times) != group.size:
                raise ValueError(
                    "times must align with labels for seasonal prevalence."
                )
            strata = stratum_keys(pd.DatetimeIndex(times), season_adjust)
            blocking_rows = group == "blocking"
            p_b = np.zeros(share.shape[1], dtype=np.float64)
            p_n = np.zeros(share.shape[1], dtype=np.float64)
            for key in STRATUM_ORDER[season_adjust]:
                b_rows = blocking_rows & (strata == key)
                if not b_rows.any():
                    continue
                weight = b_rows.sum() / blocking_rows.sum()
                n_rows = (group == "non_blocking") & (strata == key)
                p_b += weight * active[b_rows].mean(axis=0)
                if not n_rows.any():
                    missing.append(key)
                else:
                    p_n += weight * active[n_rows].mean(axis=0)
            if missing:
                p_n[:] = np.nan

        difference = p_b - p_n
        return pd.DataFrame({
            "feature": np.arange(share.shape[1]),
            "p_blocking": p_b,
            "p_non_blocking": p_n,
            "p_diff": difference,
            "p_direction": _direction(difference),
        }), missing

- [x] **Step 5: Run helper and existing statistics tests**

Run the full test module with:

    -k 'feature_prevalence or seasonal_adjustment or summarize_features'

Expected: zero failures.

### Task 3: Add the prevalence scatter

**Files:**
- Modify: tests/test_sae_european_blocking_feature_area_amplitude.py
- Modify: evaluation/sae/european_blocking_feature_area_amplitude.py:1786-1897

- [x] **Step 1: Write the failing plot test**

    def test_plot_activation_proportion_scatter(
            self, tmp_path: pathlib.Path,
    ) -> None:
        table = pd.DataFrame({
            "feature": [4, 7, 9, 11],
            "p_blocking": [0.8, 0.1, 0.4, np.nan],
            "p_non_blocking": [0.2, 0.7, 0.4, 0.5],
            "p_diff": [0.6, -0.6, 0.0, np.nan],
            "p_direction": [
                "blocking_higher", "non_blocking_higher",
                "no_difference", "undefined",
            ],
        })

        figure = area.plot_activation_proportion_scatter(
            table, "title", tmp_path / "prevalence.png",
            n_labels=2, dpi=30,
        )

        axis = figure.axes[0]
        assert axis.get_xlabel() == "Non-blocking active-time proportion"
        assert axis.get_ylabel() == "Blocking active-time proportion"
        assert axis.get_xlim() == pytest.approx((0.0, 1.0))
        assert axis.get_ylim() == pytest.approx((0.0, 1.0))
        assert {text.get_text() for text in axis.texts} >= {"#4", "#7"}
        assert (tmp_path / "prevalence.png").exists()
        plt.close(figure)

- [x] **Step 2: Run -k plot_activation_proportion_scatter and verify RED**

Expected: failure because the helper is absent.

- [x] **Step 3: Implement plot_activation_proportion_scatter**

Add beside plot_group_scatter:

    def plot_activation_proportion_scatter(
            table: pd.DataFrame,
            title: str,
            output_path: Path,
            n_labels: int = 10,
            dpi: int = 200,
    ) -> plt.Figure:
        r'''Blocking against non-blocking active 6-hourly-time proportions.'''
        if int(n_labels) < 0 or int(dpi) < 1:
            raise ValueError("n_labels must be >= 0 and dpi must be >= 1.")
        x = table["p_non_blocking"].to_numpy(dtype=np.float64)
        y = table["p_blocking"].to_numpy(dtype=np.float64)
        difference = table["p_diff"].to_numpy(dtype=np.float64)
        features = table["feature"].to_numpy(dtype=np.int64)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(difference)
        order = np.lexsort((features, np.where(
            finite, -np.abs(difference), np.inf,
        )))
        labelled = set(features[order[:min(int(n_labels), int(finite.sum()))]])
        figure, axis = plt.subplots(figsize=(8.2, 8.0), constrained_layout=True)
        names = {
            1: "Higher on blocking times",
            -1: "Higher on non-blocking times",
            0: "No difference",
        }
        sign = np.sign(np.where(finite, difference, 0.0)).astype(int)
        for value in (1, -1, 0):
            pick = finite & (sign == value)
            if pick.any():
                axis.scatter(
                    x[pick], y[pick], s=20, color=DIRECTION_COLORS[value],
                    alpha=0.7, linewidths=0, label=names[value],
                )
        for feature, x_value, y_value, valid in zip(features, x, y, finite):
            if valid and int(feature) in labelled:
                axis.annotate(
                    f"#{int(feature)}", (x_value, y_value), xytext=(4, 4),
                    textcoords="offset points", fontsize=FEATURE_FONT_SIZE,
                    color=DIRECTION_COLORS[int(np.sign(y_value - x_value))],
                )
        axis.plot([0.0, 1.0], [0.0, 1.0], "--", color=INK, linewidth=1.2)
        axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(
            "Non-blocking active-time proportion", fontsize=LABEL_FONT_SIZE,
        )
        axis.set_ylabel(
            "Blocking active-time proportion", fontsize=LABEL_FONT_SIZE,
        )
        axis.tick_params(labelsize=TICK_FONT_SIZE)
        axis.grid(alpha=0.3)
        if finite.any():
            axis.legend(loc="lower right", fontsize=TICK_FONT_SIZE - 1)
        else:
            axis.text(
                0.5, 0.5, "No finite blocking/non-blocking prevalence pair",
                transform=axis.transAxes, ha="center", va="center",
                fontsize=TICK_FONT_SIZE,
            )
        figure.suptitle(title, fontsize=TITLE_FONT_SIZE)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path, dpi=int(dpi), bbox_inches="tight", facecolor="white",
        )
        print(f"Wrote {output_path}")
        return figure

- [x] **Step 4: Run prevalence and existing scatter tests**

Run:

    -k 'plot_activation_proportion_scatter or plot_group_scatter'

Expected: zero failures. Inspect a retained synthetic image for overlaps.

### Task 4: Integrate prevalence without changing candidate selection

**Files:**
- Modify: tests/test_sae_european_blocking_feature_area_amplitude.py
- Modify: evaluation/sae/european_blocking_feature_area_amplitude.py:2053-2238

- [x] **Step 1: Extend integration assertions**

Require activation_proportion_scatter.png in test_main_writes_every_output.
In test_main_summary_values_and_both_signs add:

    assert rows.loc[0, "p_blocking"] == pytest.approx(1.0)
    assert rows.loc[0, "p_non_blocking"] == pytest.approx(0.0)
    assert rows.loc[0, "p_diff"] == pytest.approx(1.0)
    assert rows.loc[0, "p_direction"] == "blocking_higher"
    assert rows.loc[1, "p_direction"] == "non_blocking_higher"
    assert rows.loc[3, "p_diff"] == pytest.approx(0.0)

Load candidates.csv and require all four prevalence columns while keeping the
existing candidate feature order [0, 1].

- [x] **Step 2: Run the two functional tests and verify RED**

Expected: missing columns and figure; the old candidate-order assertion passes.

- [x] **Step 3: Merge prevalence before ranking**

After summarize_features in main:

    valid_times = pd.DatetimeIndex(table.loc[valid, "time"])
    valid_labels = table.loc[valid, "label"].to_numpy(dtype=object)
    prevalence, prevalence_missing = feature_prevalence(
        values["q"], valid_labels, valid_times, args.season_adjust,
    )
    summary = summary.merge(
        prevalence, on="feature", how="left", validate="one_to_one",
    )

Do this before ranked is created. Do not add p_diff to sorting keys.

After the existing group scatter, call the new plot helper, write
activation_proportion_scatter.png, and close the figure:

    n_blocking = int((valid_labels == "blocking").sum())
    n_non_blocking = int((valid_labels == "non_blocking").sum())
    figure = plot_activation_proportion_scatter(
        summary,
        "Feature-active proportions: blocking vs non-blocking 6-hourly "
        f"times\nSAE {dictionary}; {region_text}; z > "
        f"{args.activation_threshold:g}; {n_blocking} blocking vs "
        f"{n_non_blocking} non-blocking; season adjustment "
        f"{args.season_adjust}",
        run_dir / "activation_proportion_scatter.png",
        args.scatter_labels, args.dpi,
    )
    plt.close(figure)
    if prevalence_missing:
        print(
            f"Warning: prevalence strata {prevalence_missing} have blocking "
            "times but no non-blocking control; p_non_blocking and p_diff "
            "are undefined."
        )

- [x] **Step 4: Run the functional tests and verify GREEN**

Expected: both pass and candidate order remains [0, 1].

### Task 5: Record provenance and definitions

**Files:**
- Modify: tests/test_sae_european_blocking_feature_area_amplitude.py
- Modify: evaluation/sae/european_blocking_feature_area_amplitude.py:8-100,1964-2048,2188-2236

- [x] **Step 1: Add failing metadata and README assertions**

    parameters = json.loads((run_dir / "run_parameters.json").read_text())
    assert parameters["arguments"]["season_adjust"] == "none"
    checks = json.loads((run_dir / "data_checks.json").read_text())
    assert checks["prevalence"]["season_adjust"] == "none"
    assert checks["prevalence"]["missing_controls"] == []
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "p_blocking" in readme
    assert "p_non_blocking" in readme
    assert "q(t) > 0" in readme

- [x] **Step 2: Run test_main_writes_every_output and verify RED**

Expected: prevalence metadata and README text are absent.

- [x] **Step 3: Add provenance**

Add to data_checks.json:

    "prevalence": {
        "unit": "valid 6-hourly time",
        "active_definition": "I[t,j] = 1(q[t,j] > 0)",
        "season_adjust": args.season_adjust,
        "missing_controls": prevalence_missing,
        "weight_rule": (
            "equal valid times" if args.season_adjust == "none" else
            "both groups standardised to blocking-time composition"
        ),
    },

Pass the value with:

    "prevalence_missing": prevalence_missing,

Add these README statements using the existing formatted-text style:

    - I(t,j) = 1(q(t,j) > 0); p_blocking and p_non_blocking are the
      weighted fractions of valid 6-hourly times with I = 1.
    - p_diff = p_blocking - p_non_blocking; prevalence season adjustment:
      {args.season_adjust}; missing prevalence controls:
      {info["prevalence_missing"]}.
    - activation_proportion_scatter.png uses non-blocking proportions on x
      and blocking proportions on y. candidates.csv remains ranked by
      |delta_A_adj|, not by p_diff.

Update the module docstring output list with the same definitions.

- [x] **Step 4: Run the functional test and verify GREEN**

Expected: pass.

### Task 6: Full verification

**Files:**
- Verify: evaluation/sae/european_blocking_feature_area_amplitude.py
- Verify: tests/test_sae_european_blocking_feature_area_amplitude.py

- [x] **Step 1: Run the full focused test module**

    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sae_prevalence_mpl \
    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
      MyModel/tests/test_sae_european_blocking_feature_area_amplitude.py \
      -p no:cacheprovider -p no:cov -o addopts= \
      --basetemp=/tmp/sae_prevalence_full -q

Expected: zero failures.

- [x] **Step 2: Run syntax and whitespace checks**

    PYTHONDONTWRITEBYTECODE=1 \
    /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
      -m py_compile \
      MyModel/evaluation/sae/european_blocking_feature_area_amplitude.py

    git diff --check

Expected: both exit 0.

- [x] **Step 3: Verify synthetic outputs**

Confirm feature_summary.csv and candidates.csv contain p_blocking,
p_non_blocking, p_diff, and p_direction; activation_proportion_scatter.png is
non-empty; candidate order is unchanged; run_parameters records season_adjust;
and README states the 6-hourly q > 0 definition.

- [x] **Step 4: Inspect scope and report evidence**

Run git status --short and git diff --check. Report the exact test count and
pre-existing unrelated workspace changes. Do not claim completion without the
fresh outputs from Steps 1-3.

