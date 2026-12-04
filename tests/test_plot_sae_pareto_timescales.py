# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_pareto_timescales.py.

Covers reading the Pareto summary table and the spectrum archive of
sae_temporal_spectrum, the title and period marks of panel (c), the
two legends kept outside every axes and a full run on a synthetic
table and archive.
'''

# System modules
import pathlib

# External modules
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np
import pytest

# Internal modules
from evaluation.sae import plot_sae_pareto_timescales as combined


SIZES = (2048, 4096)
SPARSITIES = (16, 32)
TARGET_NAMES = ("semidiurnal", "diurnal", "semiannual", "annual")
TARGET_PERIODS = (0.5, 1.0, 182.62125, 365.2425)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_summary_csv(
        path: pathlib.Path,
        with_pca: bool = True,
        sizes: tuple = SIZES,
) -> pathlib.Path:
    r'''Write a small Pareto summary table and return its path.'''
    columns = ["n_dict", "k", "l0", "fve", "dead_frac", "pca_fve"]
    lines = [",".join(columns)]
    for size in sizes:
        for k in SPARSITIES:
            pca = f"{0.6 + k / 1000:.6f}" if with_pca else ""
            fve = 0.8 + size / 1.0e5
            lines.append(f"{size},{k},{k:.4f},{fve:.6f},0.000100,{pca}")
    path.write_text("\n".join(lines) + "\n")
    return path


def _ns_times(stamps: list) -> np.ndarray:
    r'''Encode timestamps as cache times: Unix nanoseconds in float64.'''
    values = np.array(stamps, dtype="datetime64[ns]")
    return values.astype(np.int64).astype(np.float64)


def _create_meta(path: pathlib.Path) -> pathlib.Path:
    r'''Write cache metadata spanning 1979 to 2018.'''
    np.savez(
        path, times=_ns_times(["1979-01-01T00", "2018-12-31T18"]),
    )
    return path


def _make_spectrum(
        meta_path: str = "/absent_meta.npz",
        n_bins: int = 300,
) -> dict:
    r'''Build a spectrum archive with a red spectrum and zero tails.'''
    rng = np.random.default_rng(seed=19921225)
    period = np.logspace(np.log10(0.5), 3.0, n_bins)
    median = 1.0e-6 * period ** 0.6 * rng.uniform(0.8, 1.2, n_bins)
    q25 = 0.5 * median
    # A zero quartile must be drawn at the floor, not dropped.
    q25[:3] = 0.0
    return {
        "period_days": period,
        "power_q25": q25,
        "power_median": median,
        "power_q75": 2.0 * median,
        "target_names": np.asarray(TARGET_NAMES),
        "target_period_days": np.asarray(TARGET_PERIODS),
        "n_valid_features": np.int64(16),
        "source_sae_path": np.asarray(
            "data/sae/x/dict_m8192_k128/sae_best.pt"
        ),
        "source_meta_path": np.asarray(meta_path),
    }


def _create_spectrum_dir(directory: pathlib.Path) -> pathlib.Path:
    r'''Write spectrum_summary.npz with its cache metadata beside it.'''
    directory.mkdir(parents=True)
    meta_path = _create_meta(directory / "train_meta.npz")
    np.savez(
        directory / combined.SPECTRUM_FILE,
        **_make_spectrum(meta_path=str(meta_path)),
    )
    return directory


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestParetoTimescalesFunctional:
    r'''End-to-end tests for the combined figure.'''

    def test_main_writes_figure(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main renders the table and archive into OUTPUT_PATH.'''
        output = tmp_path / "combined.png"
        monkeypatch.setattr(
            combined, "PARETO_CSV",
            _create_summary_csv(tmp_path / "sae_pareto_test.csv"),
        )
        monkeypatch.setattr(
            combined, "SPECTRUM_DIR",
            _create_spectrum_dir(tmp_path / "spectrum"),
        )
        monkeypatch.setattr(combined, "OUTPUT_PATH", output)
        monkeypatch.setattr(combined, "PLOT_DPI", 20)

        combined.main()

        # A legend left behind by the tight crop runs off the bottom
        # edge, so the last pixel row would cut through its text.
        image = matplotlib.image.imread(output)
        np.testing.assert_array_equal(image[-1, :, :3], 1.0)

    def test_build_figure_keeps_legends_outside_axes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Neither legend overlaps any axes of the figure.'''
        rows, pca = combined._load_pareto_summary(
            _create_summary_csv(tmp_path / "summary.csv")
        )
        figure = combined._build_figure(rows, pca, _make_spectrum(), "(c)")

        figure.canvas.draw()

        renderer = figure.canvas.get_renderer()
        assert len(figure.legends) == 2
        for legend in figure.legends:
            box = legend.get_window_extent(renderer)
            for axis in figure.axes:
                assert not box.overlaps(axis.get_window_extent(renderer))
        plt.close(figure)

    def test_build_figure_hangs_legends_under_their_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Each legend sits LEGEND_GAP_IN under its row's lowest label.'''
        rows, pca = combined._load_pareto_summary(
            _create_summary_csv(tmp_path / "summary.csv")
        )
        figure = combined._build_figure(rows, pca, _make_spectrum(), "(c)")

        figure.canvas.draw()

        renderer = figure.canvas.get_renderer()
        gap = combined.LEGEND_GAP_IN * figure.dpi
        boxes = [axis.get_tightbbox(renderer) for axis in figure.axes]
        row_one_bottom = min(box.y0 for box in boxes[:2])
        row_two_top = max(box.y1 for box in boxes[2:])
        pareto_box = figure.legends[0].get_window_extent(renderer)
        spectrum_box = figure.legends[1].get_window_extent(renderer)
        assert pareto_box.y1 == pytest.approx(row_one_bottom - gap, abs=2.0)
        assert pareto_box.y0 - row_two_top == pytest.approx(
            combined.ROW_GAP_IN * figure.dpi, abs=0.1 * figure.dpi,
        )
        assert spectrum_box.y1 == pytest.approx(
            boxes[2].y0 - gap, abs=2.0,
        )
        plt.close(figure)

    def test_build_figure_labels_panels(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Panels carry titles (a) to (c), the FVE and period labels.'''
        rows, pca = combined._load_pareto_summary(
            _create_summary_csv(tmp_path / "summary.csv")
        )

        figure = combined._build_figure(
            rows, pca, _make_spectrum(), "(c) spectrum",
        )

        titles = [axis.get_title(loc="left") for axis in figure.axes[:3]]
        assert titles[0].startswith("(a)")
        assert titles[1].startswith("(b)")
        assert titles[2] == "(c) spectrum"
        assert figure.axes[0].get_ylabel() == "FVE"
        assert figure.axes[2].get_xlabel() == "Period (days)"
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestParetoTimescalesUnittest:
    r'''Isolated tests of the table, archive, title and mark helpers.'''

    def test_load_pareto_summary_reads_rows_and_pca(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every table row is read and PCA is keyed by k.'''
        path = _create_summary_csv(tmp_path / "summary.csv")

        rows, pca = combined._load_pareto_summary(path)

        assert len(rows) == len(SIZES) * len(SPARSITIES)
        assert rows[0]["n_dict"] == 2048
        assert rows[0]["l0"] == pytest.approx(16.0)
        assert sorted(pca) == list(SPARSITIES)
        assert pca[32] == pytest.approx(0.632)

    def test_load_pareto_summary_without_pca_is_empty(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Empty pca_fve cells give an empty PCA mapping.'''
        path = _create_summary_csv(
            tmp_path / "summary.csv", with_pca=False,
        )

        _, pca = combined._load_pareto_summary(path)

        assert pca == {}

    def test_series_styles_keeps_full_sweep_hues(self) -> None:
        r'''A partial sweep keeps each size's hue from the full one.'''
        rows = [{"n_dict": 8192}, {"n_dict": 4096}]

        colors, markers = combined._series_styles(rows)

        assert colors == {4096: "#009E73", 8192: "#D55E00"}
        assert markers == {4096: "^", 8192: "s"}

    def test_load_spectrum_summary_reads_arrays(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The archive's quartiles and targets are read back.'''
        directory = _create_spectrum_dir(tmp_path / "spectrum")

        summary = combined._load_spectrum_summary(
            directory / combined.SPECTRUM_FILE
        )

        np.testing.assert_allclose(
            summary["power_median"],
            _make_spectrum()["power_median"],
        )
        assert list(summary["target_names"]) == list(TARGET_NAMES)
        assert int(summary["n_valid_features"]) == 16

    def test_spectrum_title_names_dictionary_and_years(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The title names m, k and the years of the cache.'''
        meta_path = _create_meta(tmp_path / "train_meta.npz")

        title = combined._spectrum_title(
            _make_spectrum(meta_path=str(meta_path))
        )

        assert title == (
            "(c) Feature power spectrum, m = 8192, k = 128 (1979–2018)"
        )

    def test_mark_targets_names_three_periods(self) -> None:
        r'''24 h, 6 months and 1 year are marked; 12 h is not.'''
        figure, axis = plt.subplots()
        axis.set_xscale("log")
        axis.set_xlim(0.5, 1000.0)

        top = combined._mark_targets(axis, _make_spectrum())
        figure.canvas.draw()

        labels = [text.get_text() for text in top.get_xticklabels()]
        assert labels == ["24 h", "6 months", "1 year"]
        assert len(axis.get_lines()) == 3
        plt.close(figure)

    def test_plot_spectrum_floors_zero_quartiles(self) -> None:
        r'''Zero quartiles are drawn at half the smallest positive.'''
        figure, axis = plt.subplots()
        summary = _make_spectrum()

        handles, labels = combined._plot_spectrum(axis, summary, "(c)")

        median = handles[0].get_ydata()
        assert np.all(median > 0.0)
        assert labels == ["Median over 16 features", "25-75th percentile"]
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestParetoTimescalesErrors:
    r'''Error conditions of the table, archive and style helpers.'''

    def test_load_pareto_summary_raises_on_missing_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing table points at plot_sae_pareto.'''
        with pytest.raises(FileNotFoundError, match="plot_sae_pareto"):
            combined._load_pareto_summary(tmp_path / "absent.csv")

    def test_load_pareto_summary_raises_on_missing_column(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A table without fve or dead_frac is refused.'''
        path = tmp_path / "summary.csv"
        path.write_text("n_dict,k\n2048,16\n")

        with pytest.raises(ValueError, match="lacks column"):
            combined._load_pareto_summary(path)

    def test_series_styles_raises_on_too_many_sizes(self) -> None:
        r'''More dictionary sizes than hues are refused.'''
        rows = [{"n_dict": 1024 * (2 ** i)} for i in range(5)]

        with pytest.raises(ValueError, match="hues"):
            combined._series_styles(rows)

    def test_load_spectrum_summary_raises_on_missing_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing archive points at sae_temporal_spectrum.'''
        with pytest.raises(
                FileNotFoundError, match="sae_temporal_spectrum",
        ):
            combined._load_spectrum_summary(tmp_path / "absent.npz")

    def test_load_spectrum_summary_raises_on_missing_key(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An archive without the quartiles is refused.'''
        path = tmp_path / "summary.npz"
        np.savez(path, period_days=np.ones(3))

        with pytest.raises(ValueError, match="lacks"):
            combined._load_spectrum_summary(path)

    def test_plot_spectrum_raises_without_positive_power(self) -> None:
        r'''A spectrum with no positive quartile cannot be drawn.'''
        figure, axis = plt.subplots()
        summary = _make_spectrum()
        summary["power_q25"] = np.zeros(300)
        summary["power_median"] = np.zeros(300)

        with pytest.raises(ValueError, match="no positive power"):
            combined._plot_spectrum(axis, summary, "(c)")
        plt.close(figure)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestParetoTimescalesEdgeCases:
    r'''Boundary conditions of the table, title and period helpers.'''

    def test_load_pareto_summary_raises_on_header_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A table with a header and no rows is refused.'''
        path = tmp_path / "summary.csv"
        path.write_text("n_dict,k,l0,fve,dead_frac\n")

        with pytest.raises(ValueError, match="no configuration"):
            combined._load_pareto_summary(path)

    def test_spectrum_title_without_metadata_omits_years(self) -> None:
        r'''A missing cache metadata file leaves the years out.'''
        title = combined._spectrum_title(_make_spectrum())

        assert title == "(c) Feature power spectrum, m = 8192, k = 128"

    def test_dictionary_label_falls_back_to_directory(self) -> None:
        r'''A checkpoint outside dict_m<m>_k<k> is named by its folder.'''
        summary = {"source_sae_path": np.asarray("runs/c2/sae.pt")}

        assert combined._dictionary_label(summary) == "c2"

    def test_period_of_times_single_year(self) -> None:
        r'''Times inside one year are named by that year only.'''
        times = np.array([534_000.0, 534_006.0])

        assert combined._period_of_times(times) == "2019"
