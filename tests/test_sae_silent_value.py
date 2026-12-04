# -*- coding: utf-8 -*-
r'''Tests for the ``--silent-value`` option of the onset feature swap.

Covers ``silent_activation``, ``silent_options`` and
``run_hook_options`` of
``evaluation/sae/feature_swap_maintenance_european_blocking.py``, the
value ``RegionalFeatureScaling`` forces where an amplified feature is
silent, and the parser, checks and run name of
``evaluation/sae/feature_swap_onset_european_blocking.py``.
'''

# System modules
import argparse

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.sae import feature_swap_maintenance_european_blocking as fswap
from evaluation.sae import feature_swap_onset_european_blocking as onset


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _record_forcing(monkeypatch: pytest.MonkeyPatch) -> dict:
    r'''Replace the forcing base class constructor by a recorder.'''
    recorded: dict = {}

    def _fake_init(
            self: object,
            network: object,
            sae: object,
            mean: object,
            scale: float,
            feature_indices: list[int],
            value: float,
            token_mask: np.ndarray,
            **kwargs: object,
    ) -> None:
        recorded["value"] = value
        recorded.update(kwargs)

    monkeypatch.setattr(fswap.fmod.RegionalFeatureForcing, "__init__",
                        _fake_init)
    return recorded


def _build_scaling(gamma: float, **options: object) -> object:
    r'''RegionalFeatureScaling on four tokens, one amplified feature.'''
    return fswap.RegionalFeatureScaling(
        None, None, None, 1.0, [3], np.ones(4, dtype=bool), gamma, [5],
        **options,
    )


def _roles() -> dict[str, tuple[str, list[int]]]:
    r'''Amplified and zeroed colours of a non-blocking run.'''
    return {"amplify": ("red", [3]), "zero": ("blue", [1])}


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSilentValueFunctional:
    r'''From the command line to the value the hook forces.'''

    def test_command_line_value_reaches_the_hook(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--silent-value is checked, named and forced by the hook.'''
        recorded = _record_forcing(monkeypatch)
        args = onset.build_parser().parse_args(
            ["--silent-value", "0.5", "--gammas", "0.05", "0.1"],
        )

        onset._validate_args(args)
        scaling = _build_scaling(
            0.1, **fswap.run_hook_options(args),
        )

        assert onset._run_tag(args, _roles()).endswith("_region_silent0.5")
        assert recorded["value"] == pytest.approx(0.5)
        assert recorded["gamma"] == pytest.approx(0.1)
        assert scaling.silent_value == pytest.approx(0.5)
        assert scaling.increase == pytest.approx(0.1)

    def test_default_run_forces_gamma(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without --silent-value the silent features are set to gamma.'''
        recorded = _record_forcing(monkeypatch)
        args = onset.build_parser().parse_args([])

        onset._validate_args(args)
        scaling = _build_scaling(0.1, **fswap.run_hook_options(args))

        assert fswap.run_hook_options(args) == {}
        assert recorded["value"] == pytest.approx(0.1)
        assert scaling.silent_value is None
        assert "_silent" not in onset._run_tag(args, _roles())


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSilentValueUnittest:
    r'''Isolated checks of the silent-value helpers.'''

    def test_silent_activation_keeps_gamma_by_default(self) -> None:
        r'''silent_activation returns gamma without a silent value.'''
        assert fswap.silent_activation(0.3) == pytest.approx(0.3)

    def test_silent_activation_uses_the_value(self) -> None:
        r'''silent_activation returns the silent value for any gamma.'''
        values = [fswap.silent_activation(gamma, silent_value=0.7)
                  for gamma in (0.01, 0.1, 1.0)]

        np.testing.assert_allclose(values, [0.7, 0.7, 0.7])

    def test_silent_activation_zero_mode_gives_zero(self) -> None:
        r'''silent_activation returns 0 with silent='zero'.'''
        assert fswap.silent_activation(0.3, "zero") == 0.0

    def test_silent_options_add_the_value(self) -> None:
        r'''silent_options records the silent value only when given.'''
        assert fswap.silent_options() == {}
        assert fswap.silent_options(silent_value=0.2) == {
            "silent_value": 0.2,
        }

    def test_run_hook_options_read_the_run_value(self) -> None:
        r'''run_hook_options passes the recorded silent value on.'''
        run_args = argparse.Namespace(weaken="scale", silent="gamma",
                                      silent_value=0.4)

        assert fswap.run_hook_options(run_args) == {
            "weaken": "scale", "silent_value": 0.4,
        }

    def test_run_hook_options_ignore_a_null_value(self) -> None:
        r'''run_hook_options leaves out a run's null silent value.'''
        run_args = argparse.Namespace(weaken="zero", silent="gamma",
                                      silent_value=None)

        assert fswap.run_hook_options(run_args) == {}

    def test_parser_reads_the_value(self) -> None:
        r'''The parser reads --silent-value as a float, default None.'''
        parser = onset.build_parser()

        assert parser.parse_args([]).silent_value is None
        assert parser.parse_args(
            ["--silent-value", "0.25"],
        ).silent_value == pytest.approx(0.25)

    def test_run_tag_names_the_value(self) -> None:
        r'''_run_tag ends the run name with _silent<V>.'''
        args = argparse.Namespace(lead=1, init_group="blocking",
                                  blocking_inits="pre-onset",
                                  scope="global", silent_value=0.05)

        name = onset._run_tag(args, {"amplify": ("blue", [1, 2]),
                                     "zero": ("red", [3, 4])})

        assert name == ("lead1_from-blocking-day-minus1_amplify-blue2"
                        "_zero-red2_global_silent0.05")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSilentValueErrors:
    r'''Invalid silent values are refused.'''

    def test_validate_rejects_value_with_silent_zero(self) -> None:
        r'''_validate_args refuses --silent-value with --silent zero.'''
        args = onset.build_parser().parse_args(
            ["--silent", "zero", "--silent-value", "0.5"],
        )

        with pytest.raises(ValueError, match="--silent zero"):
            onset._validate_args(args)

    def test_validate_rejects_negative_value(self) -> None:
        r'''_validate_args refuses a negative --silent-value.'''
        args = onset.build_parser().parse_args(["--silent-value=-0.5"])

        with pytest.raises(ValueError, match="finite and >= 0"):
            onset._validate_args(args)

    def test_validate_rejects_nan_value(self) -> None:
        r'''_validate_args refuses a NaN --silent-value.'''
        args = onset.build_parser().parse_args(["--silent-value", "nan"])

        with pytest.raises(ValueError, match="finite and >= 0"):
            onset._validate_args(args)

    def test_silent_activation_rejects_negative_value(self) -> None:
        r'''silent_activation refuses a negative silent value.'''
        with pytest.raises(ValueError, match="finite and >= 0"):
            fswap.silent_activation(0.1, silent_value=-1.0)

    def test_silent_activation_rejects_value_with_zero_mode(self) -> None:
        r'''silent_activation refuses a silent value with silent='zero'.'''
        with pytest.raises(ValueError, match="one or the other"):
            fswap.silent_activation(0.1, "zero", 0.5)

    def test_scaling_rejects_value_with_zero_mode(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''RegionalFeatureScaling refuses silent_value with 'zero'.'''
        _record_forcing(monkeypatch)

        with pytest.raises(ValueError, match="one or the other"):
            _build_scaling(0.1, silent="zero", silent_value=0.5)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSilentValueEdgeCases:
    r'''Boundary values of the silent value.'''

    def test_zero_gamma_leaves_silent_features_at_zero(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''gamma 0, the zero control, forces 0 whatever the value.'''
        recorded = _record_forcing(monkeypatch)

        _build_scaling(0.0, silent_value=0.5)

        assert recorded["value"] == 0.0

    def test_zero_value_is_allowed_and_named(self) -> None:
        r'''A silent value of 0 is valid and names the run _silent0.'''
        args = onset.build_parser().parse_args(["--silent-value", "0"])

        onset._validate_args(args)

        assert fswap.silent_activation(0.1, silent_value=0.0) == 0.0
        assert onset._run_tag(args, _roles()).endswith("_silent0")
