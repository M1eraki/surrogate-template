# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/plot_sae_flow_step_fve.py.

Writes strict flow caches (train and test) with the stubs of the flow
cache tests and a small strict online SAE, then scores the SAE at every
Euler step end to end: FVE and PCA FVE against snapshots integrated one
by one, the cache check, the configuration handed to the model loader,
the outputs, PLOT_ONLY, the stride and a second dictionary drawn with
COMPARE_STATS; plus the metrics, the figure and the error conditions.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

# Internal modules
from MyModel.flow_sae import plot_sae_flow_step_fve as step_fve
from evaluation.sae import plot_sae_pareto as pareto
from MyModel.interpret import (
    TopKSAE,
    initialise_sae,
    load_sae_checkpoint,
    sample_normalisation,
)
from MyModel.interpret import cache_flow_activations as cfm
from tests.test_interpret_cache_flow_activations import (
    N_FEATURES,
    N_STEPS,
    N_TEST,
    N_TOKENS,
    _DataModuleStub,
    _FlowModuleStub,
    _SnapshotDataset,
    _make_cfg,
    _reference_rows,
)


SEED = 19921225
ONLINE = "sample_centered_unit_norm_online"
N_DICT = 16
K = 2
DICT_NAME = f"dict_m{N_DICT}_k{K}"
STUB_DATA = {"data": {"_target_": "tests.stub.DataModule"}}
CLOSE = {"rtol": 1e-4, "atol": 1e-6}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_sae_checkpoint(
        path: pathlib.Path,
        mode: str = ONLINE,
        n_dict: int = N_DICT,
) -> pathlib.Path:
    r'''Write a randomly initialised strict SAE checkpoint.'''
    sae = TopKSAE(
        n_input=N_FEATURES, n_dict=n_dict, k=K, k_aux=4,
        encoder_bias=False, unit_norm_decoder=True,
        normalisation_mode=mode,
    )
    initialise_sae(sae, generator=torch.Generator().manual_seed(SEED))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "n_input": N_FEATURES,
            "n_dict": n_dict,
            "k": K,
            "k_aux": 4,
            "encoder_bias": False,
            "unit_norm_decoder": True,
            "normalisation_mode": mode,
        },
        path,
    )
    return path


def _load_npz(path: pathlib.Path) -> dict:
    r'''Return the arrays of an npz file.'''
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _read_csv(path: pathlib.Path) -> tuple:
    r'''Return the header and the rows of a CSV file.'''
    lines = path.read_text().splitlines()
    return lines[0].split(","), [line.split(",") for line in lines[1:]]


def _expected_scores(flow_run: dict) -> tuple:
    r'''Per-step SAE and PCA FVE of snapshots integrated one by one.'''
    dataset = flow_run["data_module"].dataset_class("test.zarr")
    rows = _reference_rows(
        flow_run["module"], dataset, tuple(range(N_STEPS)),
    ).reshape(N_STEPS, N_TEST * N_TOKENS, N_FEATURES)
    sae = load_sae_checkpoint(
        str(flow_run["cache_dir"] / DICT_NAME / "sae_best.pt"),
    )
    train = np.load(flow_run["cache_dir"] / "train.npy", mmap_mode="r")
    basis, mean = pareto._fit_pca(train, torch.device("cpu"), ONLINE)
    basis = basis[:, :K].double()
    fve, pca = [], []
    with torch.no_grad():
        for step in range(N_STEPS):
            raw = torch.from_numpy(np.array(rows[step]))
            x = sample_normalisation(raw)[0].double()
            recon = sae(raw)[0].double()
            variance = (x - x.mean(dim=0)).pow(2).sum()
            fve.append(float(1.0 - (x - recon).pow(2).sum() / variance))
            centred = x - mean.double()
            residual = (centred - centred @ basis @ basis.T).pow(2).sum()
            pca.append(float(1.0 - residual / variance))
    return np.asarray(fve), np.asarray(pca)


def _make_metrics(n_steps: int = 25, with_pca: bool = True) -> dict:
    r'''Return step metrics with the first and last step trained.'''
    stats = {
        "n_vectors": np.full(n_steps, 4.0),
        "residual": np.linspace(1.0, 2.0, n_steps),
        "energy": np.full(n_steps, 4.0),
        "active": np.full(n_steps, 8.0),
        "pca_residual": (
            np.linspace(2.0, 3.0, n_steps) if with_pca
            else np.full(n_steps, np.nan)
        ),
        "feature_sum": np.zeros((n_steps, 2)),
        "t_grid": np.arange(n_steps) / float(n_steps),
        "trained_steps": np.array([0, n_steps - 1]),
    }
    return step_fve.step_metrics(stats)


def _make_record(**changes: object) -> dict:
    r'''Return the comparison records of a run, some replaced.'''
    record = {
        "eval_cache": np.asarray("/data/test.npy"),
        "noise_seed": np.int64(1),
        "eval_indices": np.arange(4),
        "trained_steps": np.array([0, 2]),
        "t_grid": np.array([0.0, 1.0, 2.0]) / 3.0,
        "sae_path": np.asarray("/data/dict/sae_best.pt"),
    }
    record.update(changes)
    return record


def _make_stats(**changes: object) -> dict:
    r'''Return running sums of three steps with comparison records.'''
    stats = {
        "n_vectors": np.full(3, 4.0),
        "residual": np.array([1.0, 1.5, 2.0]),
        "energy": np.full(3, 4.0),
        "active": np.full(3, 8.0),
        "pca_residual": np.array([2.0, 2.5, 3.0]),
        "feature_sum": np.zeros((3, 2)),
        "k": np.int64(K),
        "n_dict": np.int64(N_DICT),
        **_make_record(),
    }
    stats.update(changes)
    return stats


def _point_output(
        monkeypatch: pytest.MonkeyPatch,
        output: pathlib.Path,
) -> None:
    r'''Point figure, table and npz of the script at one figure path.'''
    monkeypatch.setattr(step_fve, "OUTPUT_PATH", output)
    monkeypatch.setattr(step_fve, "SUMMARY_PATH", output.with_suffix(".csv"))
    monkeypatch.setattr(step_fve, "STATS_PATH", output.with_suffix(".npz"))


def _record_handles(monkeypatch: pytest.MonkeyPatch) -> list:
    r'''Record the legend handles of every figure drawn by the script.'''
    recorded = []
    original = step_fve.plot_step_fve

    def _record(*args: object, **kwargs: object) -> list:
        handles = original(*args, **kwargs)
        recorded.append(handles)
        return handles

    monkeypatch.setattr(step_fve, "plot_step_fve", _record)
    return recorded


@pytest.fixture()
def flow_run(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> dict:
    r'''
    Write the flow caches and an SAE, and point the script at them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for attribute patching.

    Returns
    -------
    dict
        The flow ``module``, the ``data_module``, the ``cache_dir``,
        the figure ``output`` and the configurations ``resolved`` by
        the script.
    '''
    test_store = tmp_path / "test.zarr"
    test_store.mkdir()
    data_module = _DataModuleStub(str(test_store))
    module = _FlowModuleStub()
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(cfm, "resolve_forecast_config", lambda cfg: cfg)
    monkeypatch.setattr(cfm, "instantiate", lambda node: data_module)
    monkeypatch.setattr(cfm, "_load_module", lambda cfg: module)
    cfm.flow_cache_task(_make_cfg(cache_dir, splits=["train", "test"]))
    _create_sae_checkpoint(cache_dir / DICT_NAME / "sae_best.pt")

    resolved = []

    def _resolve(cfg: object) -> object:
        resolved.append(cfg)
        return OmegaConf.merge(cfg, STUB_DATA)

    monkeypatch.setattr(step_fve, "resolve_forecast_config", _resolve)
    monkeypatch.setattr(step_fve, "instantiate", lambda node: data_module)
    monkeypatch.setattr(step_fve, "_load_module", lambda cfg: module)
    output = tmp_path / "figures" / "step_fve.png"
    settings = {
        "CACHE_DIR": cache_dir,
        "DICT_NAME": DICT_NAME,
        "SAE_CHECKPOINT": "sae_best.pt",
        "EVAL_CACHE": cache_dir / "test.npy",
        "RESULTS_DIR": tmp_path / "outputs",
        "ALL_STEPS_CACHE": "auto",
        "TRAIN_CACHE": cache_dir / "train.npy",
        "TRAINING_RUN_DIR": "",
        "OUTPUT_PATH": output,
        "SUMMARY_PATH": output.with_suffix(".csv"),
        "STATS_PATH": output.with_suffix(".npz"),
        "BATCH_SIZE": 2,
        "NUM_WORKERS": 0,
        "EVAL_STRIDE": 1,
        "WITH_PCA": True,
        "PLOT_ONLY": False,
        "DEVICE": "cpu",
        "LOG_EVERY": 1,
        "PLOT_DPI": 40,
        "COMPARE_STATS": (),
    }
    for name, value in settings.items():
        monkeypatch.setattr(step_fve, name, value)
    return {
        "module": module,
        "data_module": data_module,
        "cache_dir": cache_dir,
        "output": output,
        "resolved": resolved,
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

@pytest.fixture
def all_steps(flow_run: dict) -> pathlib.Path:
    """Use the production cache writer on the same small test trajectory."""
    out = step_fve.RESULTS_DIR / flow_run["cache_dir"].name / "all_steps"
    cfm.flow_cache_task(_make_cfg(
        out, split="test", splits=["test"], euler_steps=list(range(N_STEPS)),
    ))
    return out / "test.npy"


@pytest.mark.parametrize("stride,with_pca", [(1, True), (2, False)])
def test_cached_matches_live_without_flow(
        all_steps, flow_run, monkeypatch, stride, with_pca,
):
    monkeypatch.setattr(step_fve, "EVAL_STRIDE", stride)
    monkeypatch.setattr(step_fve, "WITH_PCA", with_pca)
    monkeypatch.setattr(step_fve, "ALL_STEPS_CACHE", "off")
    step_fve.main()
    live = step_fve.load_stats(step_fve.STATS_PATH)
    monkeypatch.setattr(step_fve, "ALL_STEPS_CACHE", "auto")
    monkeypatch.setattr(step_fve, "load_flow_setup",
                        lambda *args: pytest.fail("unnecessary Flow integration"))
    step_fve.main()
    cached = step_fve.load_stats(step_fve.STATS_PATH)
    assert str(cached["all_steps_cache"]) == str(all_steps)
    step_fve._validate_comparable(live, cached)
    for key in ("n_vectors", "residual", "feature_sum", "active", "energy",
                "pca_residual", "check_errors", "trained_steps"):
        np.testing.assert_allclose(cached[key], live[key], **CLOSE)


@pytest.mark.parametrize("key", ["noise_seed", "times", "cached_euler_steps",
                                 "euler_step", "layer_index", "load_ema"])
def test_full_cache_rejects_mismatched_metadata(all_steps, key):
    path = all_steps.with_name("test_meta.npz")
    meta = _load_npz(path)
    meta[key] = meta[key] + 1
    np.savez(path, **meta)
    with pytest.raises(ValueError, match=key):
        step_fve.main()


def test_full_cache_checks_endpoint_values(all_steps):
    cache = np.load(all_steps, mmap_mode="r+")
    cache[-N_TEST] *= 2
    cache.flush()
    with pytest.raises(RuntimeError, match=f"Euler step {N_STEPS} differs"):
        step_fve.main()


def test_partial_or_explicitly_missing_cache_is_not_used(all_steps, monkeypatch):
    all_steps.with_name("test_meta.npz").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        step_fve._all_steps_path()
    monkeypatch.setattr(step_fve, "ALL_STEPS_CACHE", str(all_steps.with_name("missing.npy")))
    with pytest.raises(FileNotFoundError, match="missing.npy"):
        step_fve._all_steps_path()


class TestStepFveFunctional:
    r'''End-to-end tests of the per-step scoring.'''

    def test_main_matches_snapshots_integrated_alone(
            self,
            flow_run: dict,
    ) -> None:
        r'''Per-step SAE and PCA FVE equal those of lone trajectories.'''
        step_fve.main()

        metrics = step_fve.step_metrics(
            step_fve.load_stats(flow_run["output"].with_suffix(".npz"))
        )
        fve, pca = _expected_scores(flow_run)
        np.testing.assert_allclose(metrics["fve"], fve, **CLOSE)
        np.testing.assert_allclose(metrics["pca_fve"], pca, **CLOSE)
        assert not np.allclose(metrics["fve"][0], metrics["fve"][-1])

    def test_main_counts_every_test_vector_at_every_step(
            self,
            flow_run: dict,
    ) -> None:
        r'''Every step sees all test tokens; cached steps are checked.'''
        step_fve.main()

        stats = _load_npz(flow_run["output"].with_suffix(".npz"))
        np.testing.assert_array_equal(
            stats["n_vectors"], np.full(N_STEPS, N_TEST * N_TOKENS),
        )
        assert int(stats["n_snapshots"]) == N_TEST
        np.testing.assert_array_equal(
            stats["trained_steps"], [0, N_STEPS - 1],
        )
        assert stats["check_errors"].shape == (2,)
        assert float(stats["check_errors"].max()) < 1e-5
        assert int(stats["k"]) == K
        assert int(stats["n_dict"]) == N_DICT

    def test_main_writes_figure_and_one_row_per_step(
            self,
            flow_run: dict,
    ) -> None:
        r'''The figure exists and the CSV has one row per Euler step.'''
        step_fve.main()

        header, rows = _read_csv(flow_run["output"].with_suffix(".csv"))
        assert flow_run["output"].stat().st_size > 0
        assert header[:4] == ["step", "euler_index", "t", "trained"]
        assert [row[0] for row in rows] == ["1", "2", "3"]
        assert [row[3] for row in rows] == ["1", "0", "1"]
        assert all(row[header.index("pca_fve")] for row in rows)

    def test_main_loads_the_model_recorded_in_the_cache(
            self,
            flow_run: dict,
    ) -> None:
        r'''Checkpoint, EMA and sampler come from the cache metadata.'''
        step_fve.main()

        cfg = flow_run["resolved"][0]
        ckpt = step_fve.REPO_ROOT / "data/models/flow_stub/best.ckpt"
        assert cfg.ckpt_path == str(ckpt)
        assert cfg.training_run_dir == str(ckpt.parent)
        assert cfg.load_ema is True
        assert cfg.forecast_module.integration_steps == N_STEPS
        assert cfg.forecast_module.noise_variance == pytest.approx(1.0)

    def test_plot_only_redraws_without_the_model(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''PLOT_ONLY rebuilds figure and table from the npz alone.'''
        step_fve.main()
        summary = flow_run["output"].with_suffix(".csv").read_text()
        flow_run["output"].unlink()

        def _refuse(cfg: object) -> None:
            raise AssertionError("PLOT_ONLY must not load the model.")

        monkeypatch.setattr(step_fve, "_load_module", _refuse)
        monkeypatch.setattr(step_fve, "PLOT_ONLY", True)
        step_fve.main()

        assert flow_run["output"].exists()
        assert flow_run["output"].with_suffix(".csv").read_text() == summary

    def test_stride_evaluates_every_other_snapshot(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''EVAL_STRIDE=2 scores snapshots 0 and 2 and still checks.'''
        monkeypatch.setattr(step_fve, "EVAL_STRIDE", 2)

        step_fve.main()

        stats = _load_npz(flow_run["output"].with_suffix(".npz"))
        np.testing.assert_array_equal(stats["eval_indices"], [0, 2])
        np.testing.assert_array_equal(
            stats["n_vectors"], np.full(N_STEPS, 2 * N_TOKENS),
        )
        assert float(stats["check_errors"].max()) < 1e-5

    def test_compare_stats_draws_a_second_dictionary(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''COMPARE_STATS adds the curve of another scored dictionary.'''
        step_fve.main()
        summary = flow_run["output"].with_suffix(".csv").read_text()
        other_name = f"dict_m{2 * N_DICT}_k{K}"
        _create_sae_checkpoint(
            flow_run["cache_dir"] / other_name / "sae_best.pt",
            n_dict=2 * N_DICT,
        )
        other_output = flow_run["output"].with_name("other.png")
        other_stats = other_output.with_suffix(".npz")
        monkeypatch.setattr(step_fve, "DICT_NAME", other_name)
        _point_output(monkeypatch, other_output)
        step_fve.main()
        recorded = _record_handles(monkeypatch)
        _point_output(monkeypatch, flow_run["output"])
        monkeypatch.setattr(step_fve, "PLOT_ONLY", True)
        monkeypatch.setattr(step_fve, "COMPARE_STATS", (str(other_stats),))

        step_fve.main()

        other = step_fve.step_metrics(step_fve.load_stats(other_stats))
        labels = [handle.get_label() for handle in recorded[0]]
        assert labels == [
            f"SAE, m = {N_DICT}, k = {K}",
            f"SAE, m = {2 * N_DICT}, k = {K}",
            f"PCA, {K} components",
            "SAE training steps",
        ]
        np.testing.assert_allclose(recorded[0][1].get_ydata(), other["fve"])
        assert flow_run["output"].exists()
        assert flow_run["output"].with_suffix(".csv").read_text() == summary


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestStepFveUnittest:
    r'''Isolated tests of the metrics, ticks and figure.'''

    def test_step_metrics_use_each_step_mean(self) -> None:
        r'''FVE divides by the variance about the step's own mean.'''
        stats = {
            "n_vectors": np.array([2.0, 2.0]),
            "residual": np.array([0.25, 1.0]),
            "energy": np.array([2.0, 2.0]),
            "active": np.array([3.0, 4.0]),
            "pca_residual": np.array([0.5, 1.5]),
            # step 0: (1, 0) and (0, 1); step 1: (1, 0) and (-1, 0)
            "feature_sum": np.array([[1.0, 1.0], [0.0, 0.0]]),
            "t_grid": np.array([0.0, 0.5]),
            "trained_steps": np.array([1]),
        }

        metrics = step_fve.step_metrics(stats)

        np.testing.assert_allclose(metrics["variance"], [1.0, 2.0])
        np.testing.assert_allclose(metrics["fve"], [0.75, 0.5])
        np.testing.assert_allclose(metrics["ev_energy"], [0.875, 0.5])
        np.testing.assert_allclose(metrics["recon_loss"], [0.125, 0.5])
        np.testing.assert_allclose(metrics["l0"], [1.5, 2.0])
        np.testing.assert_allclose(metrics["pca_fve"], [0.5, 0.25])
        np.testing.assert_array_equal(metrics["step"], [1, 2])
        np.testing.assert_array_equal(metrics["trained"], [False, True])

    def test_step_ticks_hold_first_multiples_of_five_and_last(self) -> None:
        r'''Ticks are step 1, the multiples of 5 and the last step.'''
        assert step_fve._step_ticks(25) == [1, 5, 10, 15, 20, 25]
        assert step_fve._step_ticks(12) == [1, 5, 10, 12]
        assert step_fve._step_ticks(3) == [1, 3]

    def test_eval_indices_take_every_stride(self) -> None:
        r'''Indices start at 0 and advance by the stride.'''
        np.testing.assert_array_equal(
            step_fve._eval_indices(5, 2), [0, 2, 4],
        )
        np.testing.assert_array_equal(
            step_fve._eval_indices(3, 1), [0, 1, 2],
        )

    def test_plot_shades_trained_steps_and_labels_pseudo_time(
            self,
    ) -> None:
        r'''Trained steps are shaded; the top axis gives t per tick.'''
        figure, axis = plt.subplots()

        handles = step_fve.plot_step_fve(axis, _make_metrics(), K, N_DICT)
        figure.canvas.draw()

        labels = [handle.get_label() for handle in handles]
        assert labels == [
            f"SAE, m = {N_DICT}, k = {K}",
            f"PCA, {K} components",
            "SAE training steps",
        ]
        assert len(axis.patches) == 2
        np.testing.assert_array_equal(
            axis.get_xticks(), [1, 5, 10, 15, 20, 25],
        )
        top = axis.child_axes[0]
        assert [text.get_text() for text in top.get_xticklabels()] == [
            "0.00", "0.16", "0.36", "0.56", "0.76", "0.96",
        ]
        plt.close(figure)

    def test_check_against_cache_accepts_the_cached_rows(
            self,
            flow_run: dict,
    ) -> None:
        r'''The cached rows themselves pass with zero error.'''
        cache = np.load(flow_run["cache_dir"] / "test.npy")
        meta = step_fve._load_meta(flow_run["cache_dir"] / "test.npy")
        activations = [
            torch.from_numpy(cache[:N_TEST]),
            torch.zeros(N_TEST, N_TOKENS, N_FEATURES),
            torch.from_numpy(cache[N_TEST:]),
        ]

        errors = step_fve._check_against_cache(
            activations, np.arange(N_TEST), meta["times"][:N_TEST],
            cache, meta,
        )

        assert errors == [0.0, 0.0]

    def test_sae_styles_keep_the_pareto_hue_of_each_size(self) -> None:
        r'''Sizes of the Pareto sweep keep its hue; markers differ.'''
        sizes = list(pareto.SWEEP_SIZES)

        styles = step_fve._sae_styles([8192, 16384])

        assert styles == [
            (pareto.SWEEP_COLORS[sizes.index(8192)], "o"),
            (pareto.SWEEP_COLORS[sizes.index(16384)], "s"),
        ]

    def test_sae_styles_give_a_repeated_size_a_free_hue(self) -> None:
        r'''A size drawn twice takes the first free fallback hue.'''
        styles = step_fve._sae_styles([16384, 16384, N_DICT])

        colors = [color for color, _ in styles]
        assert len(set(colors)) == 3
        assert colors[1] == step_fve.FALLBACK_COLORS[0]
        assert [marker for _, marker in styles] == ["o", "s", "D"]

    def test_plot_draws_one_curve_per_dictionary_and_pca_per_k(
            self,
    ) -> None:
        r'''Each dictionary adds a curve; PCA is drawn once per k.'''
        figure, axis = plt.subplots()
        others = [
            (_make_metrics(), K, 2 * N_DICT),
            (_make_metrics(), 2 * K, 2 * N_DICT),
        ]

        handles = step_fve.plot_step_fve(
            axis, _make_metrics(), K, N_DICT, others,
        )

        assert [handle.get_label() for handle in handles] == [
            f"SAE, m = {N_DICT}, k = {K}",
            f"SAE, m = {2 * N_DICT}, k = {K}",
            f"SAE, m = {2 * N_DICT}, k = {2 * K}",
            f"PCA, {K} components",
            f"PCA, {2 * K} components",
            "SAE training steps",
        ]
        assert len({handle.get_color() for handle in handles[:3]}) == 3
        assert handles[3].get_linestyle() != handles[4].get_linestyle()
        plt.close(figure)

    def test_validate_comparable_accepts_equal_records(self) -> None:
        r'''Runs on the same snapshots, noise and steps are comparable.'''
        step_fve._validate_comparable(_make_record(), _make_record())

    def test_load_compare_stats_without_paths_is_empty(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''No COMPARE_STATS reads nothing.'''
        assert step_fve._load_compare_stats((), tmp_path / "own.npz") == []

    def test_render_keeps_the_table_of_its_own_run(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A compared run changes the figure but not the table.'''
        monkeypatch.setattr(step_fve, "PLOT_DPI", 20)
        alone, both = tmp_path / "alone.csv", tmp_path / "both.csv"
        other = _make_stats(n_dict=np.int64(2 * N_DICT))

        step_fve.render(_make_stats(), tmp_path / "alone.png", alone)
        step_fve.render(
            _make_stats(), tmp_path / "both.png", both, [other],
        )

        assert both.read_text() == alone.read_text()
        assert (tmp_path / "both.png").stat().st_size > 0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestStepFveErrors:
    r'''Error conditions of the per-step scoring.'''

    def test_tampered_cache_stops_the_run(self, flow_run: dict) -> None:
        r'''Activations unlike the cached ones raise before scoring.'''
        cache = np.load(flow_run["cache_dir"] / "test.npy", mmap_mode="r+")
        cache[:N_TEST] *= 2.0
        cache.flush()
        del cache

        with pytest.raises(RuntimeError, match="Euler step 1 differs"):
            step_fve.main()

    def test_shifted_timestamps_stop_the_run(self, flow_run: dict) -> None:
        r'''A test store with other timestamps is refused.'''
        meta_path = flow_run["cache_dir"] / "test_meta.npz"
        meta = _load_npz(meta_path)
        meta["times"] = meta["times"] + 6.0
        np.savez(meta_path, **meta)

        with pytest.raises(RuntimeError, match="timestamps differ"):
            step_fve.main()

    def test_deterministic_cache_is_refused(self, flow_run: dict) -> None:
        r'''A cache without model_kind "flow" is refused.'''
        meta_path = flow_run["cache_dir"] / "test_meta.npz"
        meta = _load_npz(meta_path)
        del meta["model_kind"]
        np.savez(meta_path, **meta)

        with pytest.raises(ValueError, match="not a flow cache"):
            step_fve.main()

    def test_other_normalisation_mode_is_refused(self) -> None:
        r'''A flow cache in a normalised mode is refused.'''
        meta = {
            "model_kind": np.asarray("flow"),
            "normalisation_mode": np.asarray("centered_mean_norm"),
        }

        with pytest.raises(ValueError, match="strict"):
            step_fve._validate_flow_meta(meta, pathlib.Path("test.npy"))

    def test_sampler_mismatch_is_refused(self, flow_run: dict) -> None:
        r'''A module with another number of Euler steps is refused.'''
        flow_run["module"].integration_steps = N_STEPS + 1

        with pytest.raises(ValueError, match="integrates"):
            step_fve.main()

    def test_checkpoint_mismatch_is_refused(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A training run resolving to another checkpoint is refused.'''
        monkeypatch.setattr(
            step_fve, "resolve_forecast_config",
            lambda cfg: OmegaConf.merge(
                cfg, STUB_DATA, {"ckpt_path": "/elsewhere/best.ckpt"},
            ),
        )

        with pytest.raises(ValueError, match="resolves to"):
            step_fve.main()

    def test_dataset_size_mismatch_is_refused(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A test store with another number of snapshots is refused.'''
        monkeypatch.setattr(
            flow_run["data_module"], "dataset_class",
            lambda path, **kwargs: _SnapshotDataset(N_TEST + 1, 2.0e5),
        )

        with pytest.raises(ValueError, match="snapshots, the cache"):
            step_fve.main()

    def test_sae_of_another_mode_is_refused(self, flow_run: dict) -> None:
        r'''An SAE trained in another normalisation mode is refused.'''
        _create_sae_checkpoint(
            flow_run["cache_dir"] / DICT_NAME / "sae_best.pt",
            mode="centered_mean_norm",
        )

        with pytest.raises(ValueError, match="normalisation mode"):
            step_fve.main()

    def test_stride_below_one_is_refused(self) -> None:
        r'''EVAL_STRIDE must be at least 1.'''
        with pytest.raises(ValueError, match="EVAL_STRIDE"):
            step_fve._eval_indices(5, 0)

    def test_plot_only_without_stats_raises(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''PLOT_ONLY needs the npz of an earlier run.'''
        monkeypatch.setattr(step_fve, "PLOT_ONLY", True)

        with pytest.raises(FileNotFoundError, match="without PLOT_ONLY"):
            step_fve.main()

    def test_stats_of_another_version_are_refused(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An npz of another version is refused.'''
        path = tmp_path / "old.npz"
        np.savez(path, stats_version=np.int64(0))

        with pytest.raises(ValueError, match="version 0"):
            step_fve.load_stats(path)

    def test_missing_metadata_raises(self, tmp_path: pathlib.Path) -> None:
        r'''A cache without metadata cannot be scored.'''
        with pytest.raises(FileNotFoundError, match="test_meta.npz"):
            step_fve._load_meta(tmp_path / "test.npy")

    def test_missing_compare_stats_fail_before_the_model(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing COMPARE_STATS file raises before the model loads.'''
        missing = flow_run["output"].with_name("missing.npz")

        def _refuse(cfg: object) -> None:
            raise AssertionError("The model must not load.")

        monkeypatch.setattr(step_fve, "_load_module", _refuse)
        monkeypatch.setattr(step_fve, "COMPARE_STATS", (str(missing),))

        with pytest.raises(FileNotFoundError, match="COMPARE_STATS"):
            step_fve.main()

    def test_compare_stats_repeating_own_npz_is_refused(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''This run's own npz cannot be compared with itself.'''
        own = step_fve.save_stats(tmp_path / "own.npz", _make_stats())

        with pytest.raises(ValueError, match="repeats"):
            step_fve._load_compare_stats((str(own),), own)

    def test_compare_with_other_noise_seed_is_refused(self) -> None:
        r'''A run integrated from other noise is not comparable.'''
        other = _make_record(noise_seed=np.int64(2))

        with pytest.raises(ValueError, match="noise_seed"):
            step_fve._validate_comparable(_make_record(), other)

    def test_compare_without_record_is_refused(self) -> None:
        r'''A run that did not record its snapshots is refused.'''
        other = _make_record()
        del other["eval_indices"]

        with pytest.raises(ValueError, match="not recorded"):
            step_fve._validate_comparable(_make_record(), other)

    def test_render_refuses_incomparable_run_before_writing(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An incomparable run raises before figure or table exist.'''
        other = _make_stats(eval_indices=np.arange(0, 8, 2))

        with pytest.raises(ValueError, match="eval_indices"):
            step_fve.render(
                _make_stats(), tmp_path / "fve.png", tmp_path / "fve.csv",
                [other],
            )

        assert not (tmp_path / "fve.csv").exists()
        assert not (tmp_path / "fve.png").exists()

    def test_plot_with_other_step_count_is_refused(self) -> None:
        r'''A compared dictionary must cover the same Euler steps.'''
        figure, axis = plt.subplots()
        others = [(_make_metrics(n_steps=24), K, 2 * N_DICT)]

        with pytest.raises(ValueError, match="24 steps"):
            step_fve.plot_step_fve(axis, _make_metrics(), K, N_DICT, others)
        plt.close(figure)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestStepFveEdgeCases:
    r'''Boundary conditions of the per-step scoring.'''

    def test_without_pca_leaves_the_reference_out(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''WITH_PCA=0 stores NaN and an empty PCA column.'''
        monkeypatch.setattr(step_fve, "WITH_PCA", False)

        step_fve.main()

        stats = _load_npz(flow_run["output"].with_suffix(".npz"))
        header, rows = _read_csv(flow_run["output"].with_suffix(".csv"))
        assert np.all(np.isnan(stats["pca_residual"]))
        assert int(stats["pca_components"]) == 0
        assert all(row[header.index("pca_fve")] == "" for row in rows)

    def test_plot_without_pca_draws_sae_and_shading_only(self) -> None:
        r'''Without PCA the legend holds the SAE and the shading.'''
        figure, axis = plt.subplots()

        handles = step_fve.plot_step_fve(
            axis, _make_metrics(with_pca=False), K, N_DICT,
        )

        assert len(handles) == 2
        assert len(axis.lines) == 1
        plt.close(figure)

    def test_plot_skips_pca_of_a_dictionary_without_it(self) -> None:
        r'''A compared run scored without PCA adds no PCA curve.'''
        figure, axis = plt.subplots()
        others = [(_make_metrics(with_pca=False), 2 * K, 2 * N_DICT)]

        handles = step_fve.plot_step_fve(
            axis, _make_metrics(), K, N_DICT, others,
        )

        assert [handle.get_label() for handle in handles] == [
            f"SAE, m = {N_DICT}, k = {K}",
            f"SAE, m = {2 * N_DICT}, k = {2 * K}",
            f"PCA, {K} components",
            "SAE training steps",
        ]
        assert len(axis.lines) == 3
        plt.close(figure)


def test_fixed_trajectory_uses_training_steps_and_own_noise(flow_run, monkeypatch):
    folder = step_fve.RESULTS_DIR / "fixed"
    cfm.flow_cache_task(_make_cfg(
        folder, split="test", splits=["test"], euler_steps=list(range(N_STEPS)),
        fixed_noise=True, noise_seed=17,
    ))
    path = folder / "test.npy"
    monkeypatch.setattr(step_fve, "ALL_STEPS_CACHE", str(path))
    step_fve.main()
    stats = step_fve.load_stats(step_fve.STATS_PATH)
    assert stats["fixed_noise"] and int(stats["noise_seed"]) == 17
    assert str(stats["eval_cache"]) == str(path)
    assert stats["check_errors"].size == 0
    np.testing.assert_array_equal(stats["trained_steps"], [0, N_STEPS-1])
    meta = _load_npz(folder / "test_meta.npz")
    meta["times"] += 1
    np.savez(folder / "test_meta.npz", **meta)
    with pytest.raises(ValueError, match="times"):
        step_fve.main()
