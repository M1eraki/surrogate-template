from pathlib import Path

from matplotlib.figure import Figure
import pandas as pd

import evaluation.plot_rmse_test_style_multi_source as plot_mod


def _frame(models: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        for var_level, _ in plot_mod.TARGET_SPECS:
            rows.append({
                "forecast_name": model,
                "var_level": var_level,
                "lead_time_hours": 24.0,
                "rmse": 1.0,
                "acc": 0.9,
            })
    return pd.DataFrame(rows)


def _capture_figures(monkeypatch) -> list[Figure]:
    figures: list[Figure] = []
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    monkeypatch.setattr(plot_mod.plt, "close", figures.append)
    return figures


def test_science_panel_title_supports_main_parts_and_subparts() -> None:
    assert plot_mod._science_panel_title(0, "T2m") == (
        r"$\mathbf{(A)}$ T2m"
    )
    assert plot_mod._science_panel_title(0, "T2m", subpart=1) == (
        r"$\mathbf{(Ab)}$ T2m"
    )


def test_target_figures_use_bold_capital_labels_a_through_h(
        tmp_path: Path,
        monkeypatch,
) -> None:
    figures = _capture_figures(monkeypatch)
    monkeypatch.setattr(plot_mod, "MODEL_ORDER", ["model"])

    plot_mod._plot_targets_2x2(_frame(["model"]), "rmse",
                               tmp_path / "targets.png")

    titles = [axis.get_title(loc="left") for axis in figures[-1].axes]
    assert titles == [
        plot_mod._science_panel_title(index, title)
        for index, (_, title) in enumerate(plot_mod.TARGET_SPECS)
    ]


def test_target_figures_share_y_label_on_first_column_and_use_large_fonts(
        tmp_path: Path,
        monkeypatch,
) -> None:
    figures = _capture_figures(monkeypatch)
    monkeypatch.setattr(plot_mod, "MODEL_ORDER", ["model"])

    plot_mod._plot_targets_2x2(_frame(["model"]), "acc",
                               tmp_path / "targets.png")

    figure = figures[-1]
    assert [axis.get_ylabel() for axis in figure.axes] == [
        "ACC", "", "", "", "ACC", "", "", "",
    ]
    assert figure.axes[0]._left_title.get_fontsize() == 42
    assert figure.axes[4].xaxis.label.get_fontsize() == 42
    assert figure.axes[0].yaxis.label.get_fontsize() == 42
    assert figure.axes[0].get_yticklabels()[0].get_fontsize() == 38
    assert figure.legends[0].get_texts()[0].get_fontsize() == 34


def test_forecast_names_filter_selects_only_requested_models_in_command_order(
) -> None:
    frame = pd.DataFrame({
        "forecast_name": [
            "geoarches_det_001_forecast",
            "det_factorised_rope_forecast_001_fp32",
            "det_forecast_001",
        ],
    })

    selected = plot_mod._ordered_sources_from_summary(
        frame,
        "det_forecast_001,geoarches_det_001_forecast",
    )

    assert selected == [
        "det_forecast_001",
        "geoarches_det_001_forecast",
    ]


def test_combined_target_figure_uses_acc_and_rmse_main_parts_with_subparts(
        tmp_path: Path,
        monkeypatch,
) -> None:
    figures = _capture_figures(monkeypatch)
    monkeypatch.setattr(plot_mod, "MODEL_ORDER", ["model"])

    plot_mod._plot_combined_targets_4x4(
        _frame(["model"]), tmp_path / "combined.png",
    )

    figure = figures[-1]
    assert len(figure.axes) == 16
    titles = [axis.get_title(loc="left") for axis in figure.axes]
    assert titles[:8] == [
        plot_mod._science_panel_title(0, title, subpart=index)
        for index, (_, title) in enumerate(plot_mod.TARGET_SPECS)
    ]
    assert titles[8:] == [
        plot_mod._science_panel_title(1, title, subpart=index)
        for index, (_, title) in enumerate(plot_mod.TARGET_SPECS)
    ]
    assert [text.get_text() for text in figure.texts] == [
        plot_mod._science_panel_title(0, "ACC"),
        plot_mod._science_panel_title(1, "RMSE"),
    ]
    assert [axis.get_ylabel() for axis in figure.axes] == [
        "ACC", "", "", "",
        "ACC", "", "", "",
        "RMSE", "", "", "",
        "RMSE", "", "", "",
    ]
    assert [axis.get_xlabel() for axis in figure.axes] == [
        "", "", "", "",
        "", "", "", "",
        "", "", "", "",
        plot_mod.LEAD_TIME_LABEL,
        plot_mod.LEAD_TIME_LABEL,
        plot_mod.LEAD_TIME_LABEL,
        plot_mod.LEAD_TIME_LABEL,
    ]
    assert tuple(figure.get_size_inches()) == (32.0, 27.0)


def test_two_panel_figures_restart_labels_at_a_and_b(
        tmp_path: Path,
        monkeypatch,
) -> None:
    figures = _capture_figures(monkeypatch)
    models = ["base", "model"]
    monkeypatch.setattr(plot_mod, "MODEL_ORDER", models)
    monkeypatch.setattr(plot_mod, "BASELINE_MODEL", "base")
    frame = _frame(models)

    plot_mod._plot_common_average_1x2(frame, tmp_path / "average.png")
    plot_mod._plot_delta_vs_archweather_1x2(frame, tmp_path / "delta.png")

    for figure in figures[-2:]:
        titles = [axis.get_title(loc="left") for axis in figure.axes]
        assert titles[0].startswith(r"$\mathbf{(A)}$")
        assert titles[1].startswith(r"$\mathbf{(B)}$")


def test_delta_titles_wrap_and_use_the_model_display_name(
        tmp_path: Path,
        monkeypatch,
) -> None:
    figures = _capture_figures(monkeypatch)
    base = "det_factorised_rope_forecast_001_fp32"
    model = "det_forecast_001"
    monkeypatch.setattr(plot_mod, "MODEL_ORDER", [base, model])
    monkeypatch.setattr(plot_mod, "BASELINE_MODEL", base)

    plot_mod._plot_delta_vs_archweather_1x2(
        _frame([base, model]), tmp_path / "delta.png",
    )

    titles = [axis.get_title(loc="left") for axis in figures[-1].axes]
    assert titles[0] == plot_mod._science_panel_title(
        0,
        "Average RMSE difference vs\n"
        "XuanJi-Det-FactorisedRoPE (8 common variables)",
    )
    assert titles[1] == plot_mod._science_panel_title(
        1,
        "Average ACC difference vs\n"
        "XuanJi-Det-FactorisedRoPE (8 common variables)",
    )
