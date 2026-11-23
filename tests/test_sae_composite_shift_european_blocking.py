# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/composite_shift_european_blocking.py.

Covers the composite of the SAE code over blocking and non-blocking
snapshots, the composite shift hook, the run settings, the selection of
initial times, the token maps and the argument checks.
'''

# System modules
import argparse
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import composite_shift_european_blocking as shiftmod
from MyModel.interpret import TopKSAE, initialise_sae


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _LinearSAEStub:
    r'''Encoder ``relu(x W)`` exposing what ``peaks._encode`` uses.'''

    def __init__(self, weight: np.ndarray) -> None:
        self.weight = torch.as_tensor(weight, dtype=torch.float32)
        self.n_input, self.n_dict = self.weight.shape

    def encode(self, values: torch.Tensor) -> tuple:
        r'''Activations and a placeholder, as ``TopKSAE.encode``.'''
        return torch.relu(values @ self.weight), None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_substitution_parts() -> dict:
    r'''One-block identity network, small SAE and a hidden state.'''
    torch.manual_seed(19921225)
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    sae = TopKSAE(n_input=4, n_dict=6, k=3)
    initialise_sae(sae)
    sae.eval()
    return {"network": network, "sae": sae, "mean": torch.zeros(4),
            "scale": 2.0, "hidden": torch.randn(1, 5, 4)}


def _make_days() -> pd.DataFrame:
    r'''Two blocking days, one non-blocking and one excluded day.'''
    return pd.DataFrame({
        "time": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        "group": ["blocking", "blocking", "non_blocking", "excluded"],
        "blocking_event_id": [1, 1, 0, 0],
    })


def _atom(sae: TopKSAE, feature: int) -> torch.Tensor:
    r'''Decoder row of ``feature`` as the hook uses it.'''
    atom = sae.w_dec[feature].detach()
    if sae.unit_norm_decoder:
        atom = atom / atom.norm().clamp_min(1e-8)
    return atom


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestCompositeShiftFunctional:
    r'''Composite sums from a stub encoder and the token maps.'''

    def test_encode_group_sums_matches_manual_means(self) -> None:
        r'''Group sums, firing counts and both means match by hand.'''
        weight = np.array([[1.0, -1.0], [0.0, 1.0]], dtype=np.float32)
        cache = np.array([
            [[1.0, 0.0], [0.0, 2.0]],
            [[3.0, 0.0], [0.0, 0.0]],
            [[2.0, 5.0], [1.0, 1.0]],
            [[9.0, 9.0], [9.0, 9.0]],
        ], dtype=np.float32)
        groups = np.array(["blocking", "blocking", "non_blocking",
                           "excluded"], dtype=object)

        sums, active, counts = shiftmod.encode_group_sums(
            _LinearSAEStub(weight), cache, groups, "cpu", 1,
        )
        with_zeros = shiftmod.composite_mean(
            sums["blocking"], active["blocking"], counts["blocking"],
        )
        nonzero = shiftmod.composite_mean(
            sums["blocking"], active["blocking"], counts["blocking"],
            "nonzero",
        )

        assert counts == {"blocking": 2, "non_blocking": 1}
        np.testing.assert_allclose(
            sums["blocking"], np.array([[4.0, 0.0], [0.0, 2.0]]),
        )
        np.testing.assert_array_equal(
            active["blocking"], np.array([[2, 0], [0, 1]]),
        )
        np.testing.assert_allclose(
            sums["non_blocking"], np.array([[2.0, 3.0], [1.0, 0.0]]),
        )
        np.testing.assert_allclose(
            with_zeros, np.array([[2.0, 0.0], [0.0, 1.0]]),
        )
        np.testing.assert_allclose(
            nonzero, np.array([[2.0, 0.0], [0.0, 2.0]]),
        )

    def test_composite_maps_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Token maps of the composite are saved.'''
        rng = np.random.default_rng(seed=19921225)
        lon = np.repeat(np.arange(4) * 90.0 + 45.0, 2)
        lat = np.tile([-45.0, 45.0], 4)
        panels = [
            ("sum", rng.normal(size=8), "RdBu_r", True),
            ("norm", np.abs(rng.normal(size=8)), "viridis", False),
            ("third", rng.normal(size=8), "RdBu_r", True),
        ]

        figure = shiftmod.plot_composite_maps(
            panels, lon, lat, "title", tmp_path / "maps.png",
            [(0.0, 60.0, 35.0, 85.0)], dpi=30,
        )

        assert (tmp_path / "maps.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestCompositeShiftUnittest:
    r'''Isolated tests of the hook, groups and settings.'''

    def test_zero_coefficient_returns_hidden(self) -> None:
        r'''coefficient = 0 leaves the block output bit for bit.'''
        parts = _make_substitution_parts()
        shift = torch.randn(5, 6)

        with shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], shift, 0.0,
        ) as shifting:
            output = shifting.modify(parts["hidden"])

        torch.testing.assert_close(output, parts["hidden"], atol=0, rtol=0)

    def test_positive_shift_adds_scaled_atom(self) -> None:
        r'''A positive shift adds c Delta d_f / scale on its token.'''
        parts = _make_substitution_parts()
        shift = torch.zeros(5, 6)
        shift[2, 4] = 0.5

        with shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], shift, 0.7,
        ) as shifting:
            output = shifting.modify(parts["hidden"])
        expected = parts["hidden"].clone()
        expected[0, 2] += 0.7 * 0.5 * _atom(parts["sae"], 4) / 2.0

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        assert shifting.shift_summary()["applied_fraction"] == (
            pytest.approx(1.0)
        )

    def test_token_mask_keeps_other_tokens(self) -> None:
        r'''Tokens outside the mask are untouched.'''
        parts = _make_substitution_parts()
        shift = torch.full((5, 6), 0.3)
        mask = np.array([False, True, False, False, False])

        with shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], shift, 1.0, mask,
        ) as shifting:
            output = shifting.modify(parts["hidden"])

        unchanged = [0, 2, 3, 4]
        torch.testing.assert_close(
            output[0, unchanged], parts["hidden"][0, unchanged],
            atol=0, rtol=0,
        )
        assert not torch.equal(output[0, 1], parts["hidden"][0, 1])
        assert shifting.shift_summary()["n_token_steps"] == 1

    def test_negative_shift_floored_at_zero(self) -> None:
        r'''A large negative shift removes the code, never reverses it.'''
        parts = _make_substitution_parts()
        shift = torch.full((5, 6), 100.0)

        with shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], shift, -1.0,
        ) as shifting:
            output = shifting.modify(parts["hidden"])
        hidden = parts["hidden"].reshape(-1, 4)
        _, acts, _ = parts["sae"](hidden * parts["scale"])
        atoms = parts["sae"].w_dec.detach()
        if parts["sae"].unit_norm_decoder:
            atoms = atoms / atoms.norm(dim=1, keepdim=True)
        expected = hidden - (acts @ atoms) / parts["scale"]
        summary = shifting.shift_summary()

        torch.testing.assert_close(
            output.reshape(-1, 4), expected, atol=1e-5, rtol=1e-5,
        )
        assert summary["n_clamped"] == 30
        assert summary["applied_fraction"] < 1.0

    def test_snapshot_groups_by_day_and_hour(self) -> None:
        r'''Snapshots take their day's group at the kept hours only.'''
        stamps = pd.date_range("2020-01-01", periods=16, freq="6h")

        groups = shiftmod.snapshot_groups(stamps.values, _make_days(),
                                          [0, 6, 12, 18])
        noon = shiftmod.snapshot_groups(stamps.values, _make_days(), [12])

        assert groups.tolist() == (
            ["blocking"] * 8 + ["non_blocking"] * 4 + ["excluded"] * 4
        )
        assert noon[[2, 6, 10]].tolist() == [
            "blocking", "blocking", "non_blocking",
        ]
        assert (noon[[0, 1, 3, 8]] == "excluded").all()

    def test_composite_mean_nonzero_without_firing(self) -> None:
        r'''A feature that never fires has a nonzero mean of 0.'''
        mean = shiftmod.composite_mean(
            np.zeros((2, 2)), np.zeros((2, 2), dtype=np.int64), 3,
            "nonzero",
        )

        np.testing.assert_array_equal(mean, np.zeros((2, 2)))

    @pytest.mark.parametrize(
        "experiment, labels, signed",
        [("add", ["shift=+0.4", "shift=+1"], [0.4, 1.0]),
         ("subtract", ["shift=-0.4", "shift=-1"], [-0.4, -1.0])],
    )
    def test_experiment_settings(
            self,
            experiment: str,
            labels: list[str],
            signed: list[float],
    ) -> None:
        r'''add shifts by +c, subtract by -c.'''
        settings = shiftmod.experiment_settings(experiment, [0.4, 1.0])

        assert [label for label, _ in settings] == labels
        np.testing.assert_allclose(
            [value for _, value in settings], signed,
        )

    @pytest.mark.parametrize(
        "mode, region, clamp, tag",
        [("with_zeros", None, True, "composite-with_zeros"),
         ("nonzero", None, False, "composite-nonzero_no-clamp")],
    )
    def test_run_tag(
            self,
            mode: str,
            region: list[float] | None,
            clamp: bool,
            tag: str,
    ) -> None:
        r'''The directory names the mean mode and the clamp.'''
        args = argparse.Namespace(mean_mode=mode, shift_region=region,
                                  clamp_negative=clamp)

        assert shiftmod.run_tag(args) == tag

    def test_run_tag_names_region(self) -> None:
        r'''A shift region is part of the directory name.'''
        args = argparse.Namespace(mean_mode="with_zeros",
                                  shift_region=[0.0, 60.0, 35.0, 85.0],
                                  clamp_negative=True)

        assert shiftmod.run_tag(args).startswith("composite-with_zeros_")
        assert shiftmod.run_tag(args) != "composite-with_zeros"

    def test_candidate_inits_per_experiment(self) -> None:
        r'''add starts non-blocking runs, subtract blocking events.'''
        days = pd.DataFrame({
            "time": pd.date_range("2020-01-01", periods=6),
            "group": ["non_blocking", "non_blocking", "blocking",
                      "blocking", "non_blocking", "blocking"],
            "blocking_event_id": [0, 0, 1, 1, 0, 2],
        })
        args = shiftmod.build_parser().parse_args([])

        add = shiftmod.candidate_inits(days, "add", args)
        subtract = shiftmod.candidate_inits(days, "subtract", args)

        assert [f"{day:%d}" for day in add] == ["01", "05"]
        assert [f"{day:%d}" for day in subtract] == ["03", "06"]

    def test_keep_inits_per_experiment(self) -> None:
        r'''add keeps unblocked inits, subtract blocked ones.'''
        counts = pd.DataFrame({
            "init_date": pd.to_datetime(["2020-01-06", "2020-02-08"]),
            "analysis_blocking_days": [3, 0],
            "original_blocking_days": [2, 0],
        })
        args = shiftmod.build_parser().parse_args([])

        add = shiftmod.keep_inits(counts, "add", args)
        subtract = shiftmod.keep_inits(counts, "subtract", args)

        assert add["kept"].tolist() == [False, True]
        assert subtract["kept"].tolist() == [True, False]

    def test_top_feature_table_directions(self) -> None:
        r'''Positive differences rank first, negative ones apart.'''
        composite = {
            "blocking_mean": np.array([[3.0, 0.0, 1.0, 2.0],
                                       [1.0, 0.0, 0.0, 0.0]]),
            "non_blocking_mean": np.array([[1.0, 2.0, 1.0, 1.0],
                                           [0.0, 5.0, 0.0, 0.0]]),
            "difference": np.array([[2.0, -2.0, 0.0, 1.0],
                                    [1.0, -5.0, 0.0, 0.0]]),
        }

        table = shiftmod.top_feature_table(
            composite, np.array([True, False]), 5,
        )

        assert table["direction"].tolist() == [
            "blocking", "blocking", "non_blocking",
        ]
        assert table["feature"].tolist() == [0, 3, 1]
        assert table["rank"].tolist() == [1, 2, 1]
        np.testing.assert_allclose(
            table["global_sum_difference"], [3.0, 1.0, -7.0],
        )

    def test_token_image_places_tokens(self) -> None:
        r'''Token values land on their longitude and latitude.'''
        lon, lat, grid = shiftmod.token_image(
            np.array([1.0, 2.0, 3.0]), np.array([90.0, 0.0, 90.0]),
            np.array([45.0, -45.0, -45.0]),
        )

        np.testing.assert_allclose(lon, [0.0, 90.0])
        np.testing.assert_allclose(lat, [-45.0, 45.0])
        np.testing.assert_allclose(
            grid, np.array([[2.0, 3.0], [np.nan, 1.0]]),
        )

    def test_parser_defaults(self) -> None:
        r'''Both experiments, default coefficients, composite with zeros.'''
        args = shiftmod.build_parser().parse_args([])

        assert args.experiments == ["add", "subtract"]
        assert args.coefficients == list(shiftmod.DEFAULT_COEFFICIENTS)
        assert args.mean_mode == "with_zeros"
        assert args.require_no_blocking == "both"
        assert args.require_blocking == "both"
        assert args.shift_region is None
        assert args.clamp_negative is True
        assert args.hours == [0, 6, 12, 18]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestCompositeShiftErrors:
    r'''Invalid shifts, composites and arguments.'''

    def test_shift_of_wrong_width_rejected(self) -> None:
        r'''A shift must have one column per feature.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="shift must be"):
            shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], torch.zeros(5, 3), 1.0,
            )

    def test_empty_token_mask_rejected(self) -> None:
        r'''The mask must select some token.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="token_mask"):
            shiftmod.CompositeShift(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], torch.zeros(5, 6), 1.0,
                np.zeros(5, dtype=bool),
            )

    def test_token_axis_mismatch_rejected(self) -> None:
        r'''A block output with other tokens is rejected.'''
        parts = _make_substitution_parts()
        shifting = shiftmod.CompositeShift(
            parts["network"], parts["sae"], parts["mean"],
            parts["scale"], torch.zeros(3, 6), 1.0,
        )

        with pytest.raises(ValueError, match="token axis"):
            shifting.modify(parts["hidden"])

    def test_composite_mean_rejects_empty_group(self) -> None:
        r'''A group without snapshots has no mean.'''
        with pytest.raises(ValueError, match="no snapshot"):
            shiftmod.composite_mean(np.zeros((1, 1)), np.zeros((1, 1)), 0)

    def test_composite_mean_rejects_unknown_mode(self) -> None:
        r'''Only the two mean modes exist.'''
        with pytest.raises(ValueError, match="mean_mode"):
            shiftmod.composite_mean(np.zeros((1, 1)), np.zeros((1, 1)), 1,
                                    "median")

    def test_load_composite_rejects_other_mode(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A stored composite must have the requested mean mode.'''
        path = tmp_path / "c.npz"
        np.savez(
            path, blocking_mean=np.zeros((2, 3)),
            non_blocking_mean=np.zeros((2, 3)), difference=np.zeros((2, 3)),
            n_snapshots_blocking=4, n_snapshots_non_blocking=8,
            mean_mode="nonzero",
        )

        composite = shiftmod.load_composite(path, "nonzero")
        with pytest.raises(ValueError, match="mean-mode"):
            shiftmod.load_composite(path, "with_zeros")

        assert composite["difference"].shape == (2, 3)

    @pytest.mark.parametrize(
        "argv, message",
        [(["--coefficients", "0.4", "0.4"], "coefficients"),
         (["--coefficients", "-0.4"], "coefficients"),
         (["--hours", "0", "24"], "hours"),
         (["--max-inits", "0"], "max-inits"),
         (["--min-blocking-days", "0"], "min-blocking-days"),
         (["--shift-region", "60", "0", "35", "85"], "extent")],
    )
    def test_validate_args(self, argv: list[str], message: str) -> None:
        r'''Unusable arguments are rejected.'''
        args = shiftmod.build_parser().parse_args(argv)

        with pytest.raises(ValueError, match=message):
            shiftmod._validate_args(args)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestCompositeShiftEdgeCases:
    r'''Boundary behaviour of the hook and the group sums.'''

    def test_shift_summary_without_calls_is_nan(self) -> None:
        r'''No forward call gives NaN means and zero counts.'''
        parts = _make_substitution_parts()
        shifting = shiftmod.CompositeShift(
            parts["network"], parts["sae"], parts["mean"],
            parts["scale"], torch.zeros(5, 6), 1.0,
        )

        summary = shifting.shift_summary()

        assert summary["n_token_steps"] == 0
        assert np.isnan(summary["mean_applied_l1"])
        assert np.isnan(summary["applied_fraction"])

    def test_encode_group_sums_rejects_misaligned_groups(self) -> None:
        r'''One group per snapshot is required.'''
        stub = _LinearSAEStub(np.eye(2, dtype=np.float32))

        with pytest.raises(ValueError, match="groups for"):
            shiftmod.encode_group_sums(
                stub, np.zeros((3, 1, 2), dtype=np.float32),
                np.array(["blocking"], dtype=object), "cpu",
            )
