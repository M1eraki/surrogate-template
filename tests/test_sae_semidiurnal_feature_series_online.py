# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_feature_series_online.py.

Covers the batched online encoding of analysis states, the comparison
with the cache-based series and the full run on stubs.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import semidiurnal_feature_series_online as online


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _NetworkStub(torch.nn.Module):
    r'''Tokens are the 512 grid cells; channels are the variables.'''

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        tokens = state[:, 0].reshape(state.shape[0], 2, 512)
        return self.blocks[0](tokens.transpose(1, 2))


class _ModuleStub(torch.nn.Module):
    r'''Forecast module exposing ``network`` and ``state_key``.'''

    state_key = "state"

    def __init__(self) -> None:
        super().__init__()
        self.network = _NetworkStub()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class _ModelStub:
    r'''Forecast wrapper with ``module`` and ``device``.'''

    def __init__(self) -> None:
        self.module = _ModuleStub()
        self.device = torch.device("cpu")


class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the channels.'''

    n_input = 2
    n_dict = 2

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_states(n_times: int) -> np.ndarray:
    r'''States ``(time, 2, 1, 32, 16)``: channel c at time t is t + c.'''
    states = np.zeros((n_times, 2, 1, 32, 16), dtype=np.float32)
    states += np.arange(n_times, dtype=np.float32)[:, None, None, None,
                                                   None]
    states[:, 1] += 1.0
    return states


def _identity_normalise(
        hidden: torch.Tensor,
        mean: object,
        scale: float,
        normalisation_mode: str = "",
) -> torch.Tensor:
    r'''Flatten tokens without rescaling.'''
    return hidden.reshape(-1, hidden.shape[-1])


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSeriesOnlineUnittest:
    r'''Isolated tests of encoding and comparison.'''

    def test_encode_states_keeps_features_per_token(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Each state's chosen channels come back per token.'''
        monkeypatch.setattr(online.single, "_normalise_hidden_for_sae",
                            _identity_normalise)

        acts = online.encode_states(
            _ModelStub(), _IdentitySAEStub(), _make_states(3), None, 1.0,
            [1, 0], layer_index=0,
        )

        assert acts.shape == (3, 2, 512)
        np.testing.assert_allclose(acts[:, 0, 7], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(acts[:, 1, 7], [0.0, 1.0, 2.0])

    def test_online_series_batches_all_positions(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Batches cover every requested time in order.'''
        monkeypatch.setattr(online.single, "_normalise_hidden_for_sae",
                            _identity_normalise)
        monkeypatch.setattr(online, "encode_states", _encode_layer0)
        dataset = xr.Dataset({"state": (
            ("time", "var", "level", "lon", "lat"), _make_states(5),
        )})

        series = online.online_series(
            _ModelStub(), _IdentitySAEStub(), dataset, "state",
            np.array([4, 1, 2, 0, 3]), None, 1.0, [0], 2, read_size=3,
        )

        np.testing.assert_allclose(series[:, 0, 0], [4.0, 1.0, 2.0, 0.0,
                                                     3.0])

    def test_compare_with_cache_reports_differences(self) -> None:
        r'''Differences and correlation over the common times.'''
        times = pd.date_range("2020-01-01", periods=4, freq="6h")
        live = pd.DataFrame({"time": times, "S_5": [1.0, 2.0, 3.0, 5.0]})
        cache = pd.DataFrame({"time": times[1:], "S_5": [2.0, 3.0, 4.0]})

        check = online.compare_with_cache(live, cache, [5]).iloc[0]

        assert check["n_times"] == 3
        assert check["max_abs_diff"] == pytest.approx(1.0)
        assert check["max_rel_diff"] == pytest.approx(0.25)


_ORIGINAL_ENCODE = online.encode_states


def _encode_layer0(
        model: object,
        sae: object,
        states: np.ndarray,
        mean: object,
        scale: float,
        features: list[int],
) -> np.ndarray:
    r'''encode_states probing block 0 of the stub network.'''
    return _ORIGINAL_ENCODE(model, sae, states, mean, scale, features, 0)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSeriesOnlineFunctional:
    r'''Full run with stubbed model, SAE and analysis.'''

    def test_main_writes_series_check_and_figure(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''CSV, activations, cache check and figure are written.'''
        n_times = 4 * 40
        times = pd.date_range("2020-01-01", periods=n_times, freq="6h")
        dataset = xr.Dataset(
            {"state": (("time", "var", "level", "lon", "lat"),
                       _make_states(n_times))},
            coords={"time": times},
        )
        monkeypatch.setattr(
            online, "_load",
            lambda args: (_ModelStub(), _IdentitySAEStub(), None, 1.0),
        )
        monkeypatch.setattr(online.single, "_open_analysis",
                            lambda path: (dataset, "state"))
        monkeypatch.setattr(online.single, "_normalise_hidden_for_sae",
                            _identity_normalise)
        monkeypatch.setattr(online, "encode_states", _encode_layer0)
        reference = tmp_path / "cache.csv"
        pd.DataFrame({
            "time": times[:8], "S_0": 512.0 * np.arange(8.0),
            "S_1": 512.0 * np.arange(1.0, 9.0),
        }).to_csv(reference, index=False)

        online.main([
            "--features", "0", "1", "--output-dir", str(tmp_path),
            "--reference-csv", str(reference), "--dpi", "40",
            "--window-days", "3",
        ])

        stem = "semidiurnal_trends_0_1_six_hourly_S_online_20200101_20200209"
        table = pd.read_csv(tmp_path / f"{stem}.csv")
        np.testing.assert_allclose(table["S_0"], 512.0 * np.arange(n_times))
        check = pd.read_csv(tmp_path / f"{stem}_cache_check.csv")
        np.testing.assert_allclose(check["max_abs_diff"], 0.0)
        assert (tmp_path / f"{stem}.png").exists()
        with np.load(tmp_path / f"{stem}_activations.npz") as saved:
            assert saved["activations"].shape == (n_times, 2, 512)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSeriesOnlineErrors:
    r'''Invalid inputs.'''

    def test_encode_states_rejects_wrong_width(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A block width differing from the SAE input raises.'''
        class _WideSAE(_IdentitySAEStub):
            n_input = 3

        with pytest.raises(ValueError, match="expected"):
            online.encode_states(
                _ModelStub(), _WideSAE(), _make_states(1), None, 1.0, [0],
                layer_index=0,
            )

    def test_online_series_rejects_zero_batch(self) -> None:
        r'''A non-positive batch size raises.'''
        with pytest.raises(ValueError, match="must be positive"):
            online.online_series(None, None, None, "state",
                                 np.array([0]), None, 1.0, [0], 0)
