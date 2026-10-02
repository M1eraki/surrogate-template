from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.sae.plot_sae_feature_maps import (
    _batch_analysis_times,
    _finalize_online_atlas,
    _new_online_totals,
    _require_complete_time_grid,
    _require_snapshot_count,
    _select_online_time_window,
    _stream_online_loader,
    _update_online_totals,
    _validate_online_batch,
    _validate_online_metadata,
    _validate_online_normalisation,
)


def _activation_batches() -> list[torch.Tensor]:
    first = torch.zeros((1, 512, 3), dtype=torch.float32)
    first[0, 0] = torch.tensor([1.0, 0.0, 2.0])
    first[0, 1] = torch.tensor([0.0, 3.0, 0.0])

    second = torch.zeros((2, 512, 3), dtype=torch.float32)
    second[0, 0] = torch.tensor([4.0, 0.0, 1.0])
    second[0, 2] = torch.tensor([0.0, 5.0, 0.0])
    second[1, 1] = torch.tensor([2.0, 1.0, 0.0])
    return [first, second]


def test_online_reductions_match_full_tensor_calculation():
    batches = _activation_batches()
    full = torch.cat(batches, dim=0).numpy()
    totals = _new_online_totals(n_dict=3, n_tokens=512)

    seen = sum(_update_online_totals(totals, batch) for batch in batches)

    fired = full != 0.0
    assert seen == 3
    np.testing.assert_array_equal(
        totals["fire_count"], fired.sum(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        totals["act_sum"], full.sum(axis=(0, 1), dtype=np.float64),
    )
    np.testing.assert_allclose(
        totals["act_max"], full.max(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        totals["geo_sum"], full.sum(axis=0, dtype=np.float64).T,
    )
    np.testing.assert_array_equal(
        totals["geo_fire"], fired.sum(axis=0).T,
    )


def test_finalize_online_atlas_matches_reference_statistics():
    batches = _activation_batches()
    full = torch.cat(batches, dim=0).numpy()
    totals = _new_online_totals(n_dict=3, n_tokens=512)
    for batch in batches:
        _update_online_totals(totals, batch)
    token_lon = np.repeat(np.arange(32, dtype=np.float64), 16)
    token_lat = np.tile(np.arange(16, dtype=np.float64), 32)

    atlas = _finalize_online_atlas(
        totals,
        n_snapshots=3,
        token_lon=token_lon,
        token_lat=token_lat,
        sae_path=Path("dict/sae_best.pt"),
    )

    fired = full != 0.0
    fire_count = fired.sum(axis=(0, 1))
    act_sum = full.sum(axis=(0, 1), dtype=np.float64)
    conditional_mean = np.divide(
        act_sum,
        fire_count,
        out=np.zeros(3, dtype=np.float64),
        where=fire_count > 0,
    )
    np.testing.assert_allclose(
        atlas["fire_rate"], fire_count / float(3 * 512),
    )
    np.testing.assert_allclose(atlas["mean_act"], conditional_mean)
    np.testing.assert_allclose(
        atlas["max_act"], full.max(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        atlas["geo_mean"],
        (full.sum(axis=0, dtype=np.float64).T / 3.0).reshape(3, 32, 16),
    )
    np.testing.assert_allclose(
        atlas["geo_rate"],
        (fired.sum(axis=0).T / 3.0).reshape(3, 32, 16),
    )
    assert atlas["geo_mean"].shape == (3, 32, 16)
    assert atlas["geo_rate"].shape == (3, 32, 16)
    assert int(atlas["n_snapshots"]) == 3
    assert int(atlas["n_dict"]) == 3
    assert str(atlas["sae_path"]) == "dict/sae_best.pt"


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros((512, 3)),
        torch.zeros((1, 511, 3)),
        torch.zeros((1, 512, 4)),
        torch.full((1, 512, 3), float("nan")),
    ],
)
def test_online_reductions_reject_invalid_activation_batches(bad):
    totals = _new_online_totals(n_dict=3, n_tokens=512)

    with pytest.raises(ValueError):
        _update_online_totals(totals, bad)


class _FakeSAE:
    n_input = 4
    n_dict = 3
    k = 2
    normalisation_mode = "sample_centered_unit_norm_online"

    def __init__(self, encoded_nonfinite: bool = False):
        self.encoded_nonfinite = encoded_nonfinite
        self.inputs = []

    def encode(self, flat):
        self.inputs.append(flat.detach().clone())
        encoded = torch.zeros(
            (flat.shape[0], self.n_dict),
            dtype=flat.dtype,
            device=flat.device,
        )
        encoded[:, 0] = flat[:, 0]
        encoded[:, 1] = flat[:, 1]
        if self.encoded_nonfinite:
            encoded[0, 0] = float("nan")
        return encoded, None


def _identity_forward(module, batch, recorder, device):
    del module, recorder
    return batch.to(device)


def test_stream_online_loader_normalizes_every_batch_before_encoding():
    loader = [
        torch.zeros((2, 512, 4), dtype=torch.float32),
        torch.ones((1, 512, 4), dtype=torch.float32),
    ]
    sae = _FakeSAE()
    normalized = []

    def normalise(hidden, mean, scale, mode):
        normalized.append((hidden.detach().clone(), mean, scale, mode))
        return hidden + 1.0

    token_lon = np.repeat(np.arange(32, dtype=np.float64), 16)
    token_lat = np.tile(np.arange(16, dtype=np.float64), 32)
    atlas = _stream_online_loader(
        loader=loader,
        module=object(),
        recorder=object(),
        sae=sae,
        mean=torch.zeros(4),
        scale=1.0,
        device=torch.device("cpu"),
        forward_activations=_identity_forward,
        normalise_activations=normalise,
        token_lon=token_lon,
        token_lat=token_lat,
        sae_path=Path("dict/sae_best.pt"),
        expected_snapshots=3,
    )

    assert len(normalized) == 2
    assert len(sae.inputs) == 2
    assert all(call[3] == sae.normalisation_mode for call in normalized)
    assert all(torch.all(encoded_input >= 1.0) for encoded_input in sae.inputs)
    assert int(atlas["n_snapshots"]) == 3
    assert atlas["geo_mean"].shape == (3, 32, 16)


@pytest.mark.parametrize("actual", [1463, 1465])
def test_require_snapshot_count_rejects_partial_or_extra_year(actual):
    with pytest.raises(ValueError, match=r"1,464"):
        _require_snapshot_count(actual)


def test_require_snapshot_count_accepts_all_2020_six_hourly_times():
    _require_snapshot_count(1464)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((2, 511, 4), "512 tokens"),
        ((2, 512, 5), "input width 4"),
    ],
)
def test_validate_online_batch_rejects_wrong_hidden_dimensions(shape, message):
    with pytest.raises(ValueError, match=message):
        _validate_online_batch(torch.zeros(shape), _FakeSAE())


def test_validate_online_normalisation_rejects_metadata_mismatch():
    sae = _FakeSAE()
    info = {"normalisation_mode": "uncentered_rms"}

    with pytest.raises(ValueError, match="uncentered_rms"):
        _validate_online_normalisation(sae, info, Path("train_meta.npz"))


@pytest.mark.parametrize("source", ["hidden", "encoded"])
def test_stream_online_loader_reports_nonfinite_batch(source):
    hidden = torch.zeros((1, 512, 4), dtype=torch.float32)
    sae = _FakeSAE(encoded_nonfinite=(source == "encoded"))
    if source == "hidden":
        hidden[0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match=r"batch 1.*non-finite"):
        _stream_online_loader(
            loader=[hidden],
            module=object(),
            recorder=object(),
            sae=sae,
            mean=torch.zeros(4),
            scale=1.0,
            device=torch.device("cpu"),
            forward_activations=_identity_forward,
            normalise_activations=lambda value, mean, scale, mode: value,
            token_lon=np.repeat(np.arange(32), 16),
            token_lat=np.tile(np.arange(16), 32),
            sae_path=Path("dict/sae_best.pt"),
            expected_snapshots=1,
        )


def test_stream_online_loader_never_writes_cache_or_atlas(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("online statistics must not be persisted")

    monkeypatch.setattr(np, "save", forbidden)
    monkeypatch.setattr(np, "savez", forbidden)
    _stream_online_loader(
        loader=[torch.zeros((1, 512, 4))],
        module=object(),
        recorder=object(),
        sae=_FakeSAE(),
        mean=torch.zeros(4),
        scale=1.0,
        device=torch.device("cpu"),
        forward_activations=_identity_forward,
        normalise_activations=lambda value, mean, scale, mode: value,
        token_lon=np.repeat(np.arange(32), 16),
        token_lat=np.tile(np.arange(16), 32),
        sae_path=Path("dict/sae_best.pt"),
        expected_snapshots=1,
    )



def test_batch_analysis_times_use_last_input_state_time():
    batch = {
        "time": torch.tensor([
            [10.0, 16.0],
            [22.0, 28.0],
        ])
    }

    np.testing.assert_array_equal(_batch_analysis_times(batch), [10.0, 22.0])
    assert _batch_analysis_times(torch.zeros(1)) is None


def test_mode_defaults_to_atlas(monkeypatch):
    monkeypatch.delenv("MODE", raising=False)
    import importlib
    import evaluation.sae.plot_sae_feature_maps as feature_maps

    reloaded = importlib.reload(feature_maps)
    assert reloaded.MODE == "atlas"


def test_load_feature_statistics_routes_atlas_without_online_initialization(
        monkeypatch,
):
    import evaluation.sae.plot_sae_feature_maps as feature_maps

    sentinel = {"source": "atlas"}
    monkeypatch.setattr(feature_maps, "_load_atlas", lambda path: sentinel)

    def forbidden():
        raise AssertionError("atlas mode initialized online dependencies")

    monkeypatch.setattr(feature_maps, "_build_online_atlas", forbidden)

    assert feature_maps._load_feature_statistics("atlas") is sentinel


def test_load_feature_statistics_routes_online_without_loading_atlas(
        monkeypatch,
):
    import evaluation.sae.plot_sae_feature_maps as feature_maps

    sentinel = {"source": "online"}
    monkeypatch.setattr(feature_maps, "_build_online_atlas", lambda: sentinel)

    def forbidden(path):
        raise AssertionError(f"online mode loaded atlas {path}")

    monkeypatch.setattr(feature_maps, "_load_atlas", forbidden)

    assert feature_maps._load_feature_statistics("online") is sentinel


def test_load_feature_statistics_rejects_unknown_mode():
    import evaluation.sae.plot_sae_feature_maps as feature_maps

    with pytest.raises(ValueError, match=r"atlas.*online"):
        feature_maps._load_feature_statistics("cached")



def _unix_ns_float(timestamp: str) -> float:
    return float(np.datetime64(timestamp, "ns").astype(np.int64))


def test_select_online_time_window_keeps_only_2020_samples():
    batch = {
        "time": torch.tensor([
            [_unix_ns_float("2019-12-31T18"), _unix_ns_float("2020-01-01T00")],
            [_unix_ns_float("2020-12-31T18"), _unix_ns_float("2021-01-01T00")],
            [_unix_ns_float("2021-01-01T00"), _unix_ns_float("2021-01-01T06")],
        ], dtype=torch.float64),
        "hidden": torch.arange(3 * 512 * 4, dtype=torch.float32).reshape(
            3, 512, 4,
        ),
    }

    selected, stamps = _select_online_time_window(
        batch, "2020-01-01", "2021-01-01",
    )

    assert selected["hidden"].shape == (1, 512, 4)
    assert torch.equal(selected["hidden"], batch["hidden"][1:2])
    np.testing.assert_array_equal(
        stamps, np.asarray([np.datetime64("2020-12-31T18", "h")]),
    )


def test_stream_online_loader_filters_period_before_forward():
    times = torch.tensor([
        [_unix_ns_float("2020-01-01T00"), _unix_ns_float("2020-01-01T06")],
        [_unix_ns_float("2020-01-01T06"), _unix_ns_float("2020-01-01T12")],
        [_unix_ns_float("2020-01-01T12"), _unix_ns_float("2020-01-01T18")],
        [_unix_ns_float("2021-01-01T00"), _unix_ns_float("2021-01-01T06")],
    ], dtype=torch.float64)
    batch = {
        "time": times,
        "hidden": torch.ones((4, 512, 4), dtype=torch.float32),
    }
    forwarded_sizes = []

    def forward(module, selected, recorder, device):
        del module, recorder, device
        forwarded_sizes.append(int(selected["hidden"].shape[0]))
        return selected["hidden"]

    atlas = _stream_online_loader(
        loader=[batch],
        module=object(),
        recorder=object(),
        sae=_FakeSAE(),
        mean=torch.zeros(4),
        scale=1.0,
        device=torch.device("cpu"),
        forward_activations=forward,
        normalise_activations=lambda value, mean, scale, mode: value,
        token_lon=np.repeat(np.arange(32), 16),
        token_lat=np.tile(np.arange(16), 32),
        sae_path=Path("dict/sae_best.pt"),
        expected_snapshots=3,
        start_time="2020-01-01",
        end_time="2020-01-01T18",
    )

    assert forwarded_sizes == [3]
    assert int(atlas["n_snapshots"]) == 3



@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"layer_index": 6}, "layer 6"),
        ({"load_ema": False}, "load_ema=False"),
        ({"ckpt_path": "data/models/other/best.ckpt"}, "checkpoint"),
    ],
)
def test_validate_online_metadata_rejects_forecast_provenance_mismatch(
        changed, message,
):
    metadata = {
        "normalisation_mode": "sample_centered_unit_norm_online",
        "layer_index": 7,
        "load_ema": True,
        "ckpt_path": "data/models/det_train_001/best.ckpt",
    }
    metadata.update(changed)

    with pytest.raises(ValueError, match=message):
        _validate_online_metadata(
            sae=_FakeSAE(),
            metadata=metadata,
            meta_path=Path("train_meta.npz"),
            layer_index=7,
            checkpoint_path=Path("data/models/det_train_001/best.ckpt"),
            load_ema=True,
        )


def test_validate_online_metadata_accepts_matching_forecast_provenance():
    mode = _validate_online_metadata(
        sae=_FakeSAE(),
        metadata={
            "normalisation_mode": "sample_centered_unit_norm_online",
            "layer_index": 7,
            "load_ema": True,
            "ckpt_path": "data/models/det_train_001/best.ckpt",
        },
        meta_path=Path("train_meta.npz"),
        layer_index=7,
        checkpoint_path=Path("data/models/det_train_001/best.ckpt"),
        load_ema=True,
    )

    assert mode == "sample_centered_unit_norm_online"



def test_require_complete_time_grid_rejects_duplicate_and_missing_step():
    stamps = np.asarray([
        np.datetime64("2020-01-01T00", "h"),
        np.datetime64("2020-01-01T06", "h"),
        np.datetime64("2020-01-01T06", "h"),
        np.datetime64("2020-01-01T18", "h"),
    ])

    with pytest.raises(ValueError, match="continuous 6-hour grid"):
        _require_complete_time_grid(
            stamps, "2020-01-01", "2020-01-02",
        )


def test_require_complete_time_grid_accepts_exact_half_open_interval():
    stamps = np.arange(
        np.datetime64("2020-01-01T00", "h"),
        np.datetime64("2020-01-02T00", "h"),
        np.timedelta64(6, "h"),
    )

    _require_complete_time_grid(stamps, "2020-01-01", "2020-01-02")
