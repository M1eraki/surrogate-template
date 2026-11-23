# -*- coding: utf-8 -*-
r'''Tests for scripts/rechunk_zarr_time.py.

Checks that the time-only rechunk copies values, coordinates and
attributes exactly, writes the requested chunks, records progress,
resumes after an interruption and rejects invalid options.
'''

# System modules
import importlib.util
import json
import pathlib
import types

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules


_SCRIPT_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "scripts" / "rechunk_zarr_time.py"
)
_DIMS = ("time", "var_name", "level", "longitude", "latitude")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _load_script_module() -> types.ModuleType:
    r'''Import the rechunk script from its file path.'''
    spec = importlib.util.spec_from_file_location(
        "rechunk_zarr_time", _SCRIPT_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rechunk = _load_script_module()


def _make_dataset(
        n_times: int = 10,
        n_vars: int = 3,
        n_levels: int = 2,
        n_lon: int = 8,
        n_lat: int = 5,
        start: str = "2000-01-01",
) -> xr.Dataset:
    r'''Build a synthetic dataset laid out like the WB2 stores.'''
    rng = np.random.default_rng(seed=19921225)
    data = rng.normal(
        size=(n_times, n_vars, n_levels, n_lon, n_lat),
    ).astype(np.float32)
    return xr.Dataset(
        {"truth": (_DIMS, data, {"long_name": "truth"})},
        coords={
            "time": pd.date_range(start, periods=n_times, freq="6h"),
            "var_name": [f"var_{idx}" for idx in range(n_vars)],
            "level": np.arange(1, n_levels + 1) * 100,
            "longitude": np.linspace(
                0.0, 360.0, n_lon, endpoint=False,
            ),
            "latitude": np.linspace(-90.0, 90.0, n_lat),
        },
        attrs={"title": "synthetic"},
    )


def _create_source_store(
        path: pathlib.Path,
        time_chunk: int = 4,
        **kwargs: object,
) -> xr.Dataset:
    r'''Write a synthetic source store chunked like the WB2 data.'''
    ds = _make_dataset(**kwargs)
    chunks = (time_chunk, 1) + ds["truth"].shape[2:]
    ds.to_zarr(
        str(path),
        mode="w",
        encoding={"truth": {"chunks": chunks}},
        consolidated=True,
    )
    return ds


def _read_progress(
        dst: pathlib.Path,
) -> dict:
    r'''Read the progress file that belongs to a target store.'''
    path = pathlib.Path(rechunk._progress_path(str(dst)))
    return json.loads(path.read_text(encoding="utf-8"))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestRechunkFunctional:
    r'''End-to-end tests for rechunk_store and main.'''

    def test_rechunk_store_preserves_values_and_coords(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Rechunked store holds identical values and coordinates.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)

        rechunk.rechunk_store(str(src), str(dst), n_workers=2)

        actual = xr.open_zarr(str(dst))
        np.testing.assert_array_equal(
            actual["truth"].values, expected["truth"].values,
        )
        for name in expected.coords:
            np.testing.assert_array_equal(
                actual[name].values, expected[name].values,
            )

    def test_rechunk_store_keeps_attributes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Dataset and variable attributes survive the copy.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)

        rechunk.rechunk_store(str(src), str(dst), n_workers=2)

        actual = xr.open_zarr(str(dst))
        assert actual.attrs["title"] == "synthetic"
        assert actual["truth"].attrs["long_name"] == "truth"

    def test_rechunk_store_writes_time_only_chunks(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Target chunks hold one time step and full other dims.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)

        rechunk.rechunk_store(str(src), str(dst), n_workers=2)

        chunks = xr.open_zarr(str(dst))["truth"].encoding["chunks"]
        assert tuple(chunks) == (1, 3, 2, 8, 5)

    def test_rechunk_store_honours_time_chunk(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''time_chunk sets the target chunk length along time.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)

        rechunk.rechunk_store(
            str(src), str(dst), time_chunk=2, n_workers=2,
        )

        actual = xr.open_zarr(str(dst))
        assert tuple(actual["truth"].encoding["chunks"])[0] == 2
        np.testing.assert_array_equal(
            actual["truth"].values, expected["truth"].values,
        )

    def test_rechunk_store_records_all_blocks(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Progress file lists every block and the run options.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)

        rechunk.rechunk_store(str(src), str(dst), n_workers=2)

        progress = _read_progress(dst)
        assert progress["completed"] == [0, 1, 2]
        assert progress["block_size"] == 4
        assert progress["time_chunk"] == 1
        assert progress["variables"] == ["truth"]

    def test_rechunk_store_resumes_after_interruption(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Resume copies only the blocks missing after a crash.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)
        real_copy_block = rechunk._copy_block
        calls: list = []

        def _crash_after_first(*args: object) -> None:
            if calls:
                raise RuntimeError("simulated crash")
            calls.append(args[3])
            real_copy_block(*args)

        monkeypatch.setattr(rechunk, "_copy_block", _crash_after_first)
        with pytest.raises(RuntimeError, match="simulated crash"):
            rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        resumed: list = []

        def _record(*args: object) -> None:
            resumed.append(args[3])
            real_copy_block(*args)

        monkeypatch.setattr(rechunk, "_copy_block", _record)
        rechunk.rechunk_store(
            str(src), str(dst), resume=True, n_workers=2,
        )

        assert resumed == [4, 8]
        np.testing.assert_array_equal(
            xr.open_zarr(str(dst))["truth"].values,
            expected["truth"].values,
        )

    def test_main_runs_from_cli_arguments(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''main parses arguments, copies the store and returns 0.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)

        code = rechunk.main([
            str(src), str(dst),
            "--n-workers", "2", "--verify-samples", "3",
        ])

        assert code == 0
        np.testing.assert_array_equal(
            xr.open_zarr(str(dst))["truth"].values,
            expected["truth"].values,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRechunkUnittest:
    r'''Isolated unit tests for the rechunk helpers.'''

    def test_progress_path_appends_suffix(self) -> None:
        r'''_progress_path appends .progress.json to the store.'''
        assert rechunk._progress_path("/data/out.zarr/") == (
            "/data/out.zarr.progress.json"
        )

    def test_block_slices_cover_all_times(self) -> None:
        r'''_block_slices splits time into contiguous blocks.'''
        assert rechunk._block_slices(10, 4) == [
            (0, 4), (4, 8), (8, 10),
        ]

    def test_target_chunks_keep_full_extent_except_time(
            self,
    ) -> None:
        r'''_target_chunks sets time_chunk on time only.'''
        ds = _make_dataset()

        chunks = rechunk._target_chunks(ds["truth"], time_chunk=2)

        assert chunks == (2, 3, 2, 8, 5)

    def test_resolve_block_size_defaults_to_source_chunk(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Default block size equals the source time chunk.'''
        src = tmp_path / "src.zarr"
        _create_source_store(src, time_chunk=4)
        ds = xr.open_zarr(str(src))

        size = rechunk._resolve_block_size(ds, ["truth"], None, 1)

        assert size == 4

    def test_resolve_block_size_uses_lcm_with_time_chunk(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Default block size is lcm(source chunk, time_chunk).'''
        src = tmp_path / "src.zarr"
        _create_source_store(src, time_chunk=4)
        ds = xr.open_zarr(str(src))

        size = rechunk._resolve_block_size(ds, ["truth"], None, 3)

        assert size == 12

    def test_resolve_block_size_accepts_explicit_value(
            self,
    ) -> None:
        r'''An explicit block size that fits time_chunk is kept.'''
        ds = _make_dataset()

        size = rechunk._resolve_block_size(ds, ["truth"], 6, 2)

        assert size == 6

    def test_resolve_variables_defaults_to_all_data_vars(
            self,
    ) -> None:
        r'''_resolve_variables returns every data variable.'''
        ds = _make_dataset()

        assert rechunk._resolve_variables(ds, None) == ["truth"]

    def test_safe_encoding_keeps_only_neutral_keys(self) -> None:
        r'''_safe_encoding drops codec and chunk settings.'''
        coord = xr.DataArray(np.arange(3), dims="time")
        coord.encoding = {
            "units": "hours since 2000-01-01",
            "calendar": "proleptic_gregorian",
            "chunks": (3,),
            "compressor": None,
        }

        encoding = rechunk._safe_encoding(coord)

        assert encoding == {
            "units": "hours since 2000-01-01",
            "calendar": "proleptic_gregorian",
        }

    def test_build_template_sets_target_chunks(self) -> None:
        r'''_build_template gives data variables target chunks.'''
        ds = _make_dataset()

        template, encoding = rechunk._build_template(
            ds, ["truth"], time_chunk=1,
        )

        assert encoding["truth"] == {"chunks": (1, 3, 2, 8, 5)}
        assert template["truth"].shape == ds["truth"].shape
        np.testing.assert_array_equal(
            template["time"].values, ds["time"].values,
        )

    def test_load_progress_returns_empty_state_when_missing(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_load_progress returns no completed blocks for no file.'''
        path = tmp_path / "missing.progress.json"

        assert rechunk._load_progress(str(path)) == {"completed": []}

    def test_save_progress_round_trips(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_save_progress writes a state _load_progress reads.'''
        path = str(tmp_path / "out.zarr.progress.json")
        state = {"completed": [0, 2], "block_size": 4}

        rechunk._save_progress(path, state)

        assert rechunk._load_progress(path) == state

    def test_parse_args_defaults(self) -> None:
        r'''parse_args fills the documented defaults.'''
        args = rechunk.parse_args(["in.zarr", "out.zarr"])

        assert args.time_chunk == 1
        assert args.block_size is None
        assert args.n_workers == 8
        assert args.verify_samples == 8
        assert args.variables is None
        assert not args.resume
        assert not args.overwrite


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRechunkErrors:
    r'''Error condition tests for the rechunk script.'''

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"time_chunk": 0}, "time_chunk"),
            ({"n_workers": 0}, "n_workers"),
            ({"verify_samples": -1}, "verify_samples"),
        ],
    )
    def test_validate_options_raises_on_bad_values(
            self,
            options: dict,
            message: str,
    ) -> None:
        r'''_validate_options rejects out-of-range options.'''
        values = {"time_chunk": 1, "n_workers": 1, "verify_samples": 0}
        values.update(options)

        with pytest.raises(ValueError, match=message):
            rechunk._validate_options(**values)

    def test_rechunk_store_raises_on_missing_source(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''rechunk_store raises when the source store is missing.'''
        with pytest.raises(FileNotFoundError, match="Source"):
            rechunk.rechunk_store(
                str(tmp_path / "missing.zarr"),
                str(tmp_path / "dst.zarr"),
            )

    def test_rechunk_store_raises_on_same_paths(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''rechunk_store refuses to write onto its own source.'''
        src = tmp_path / "src.zarr"
        _create_source_store(src)

        with pytest.raises(ValueError, match="different paths"):
            rechunk.rechunk_store(str(src), str(src))

    def test_rechunk_store_raises_on_resume_with_overwrite(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''rechunk_store rejects resume and overwrite together.'''
        src = tmp_path / "src.zarr"
        _create_source_store(src)

        with pytest.raises(ValueError, match="mutually exclusive"):
            rechunk.rechunk_store(
                str(src), str(tmp_path / "dst.zarr"),
                resume=True, overwrite=True,
            )

    def test_rechunk_store_raises_when_target_exists(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''rechunk_store raises if the target exists already.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        dst.mkdir()

        with pytest.raises(FileExistsError, match="already exists"):
            rechunk.rechunk_store(str(src), str(dst))

    def test_rechunk_store_raises_on_resume_without_target(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''rechunk_store cannot resume a missing target store.'''
        src = tmp_path / "src.zarr"
        _create_source_store(src)

        with pytest.raises(FileNotFoundError, match="Cannot resume"):
            rechunk.rechunk_store(
                str(src), str(tmp_path / "dst.zarr"), resume=True,
            )

    def test_resolve_variables_raises_on_unknown_name(self) -> None:
        r'''_resolve_variables raises KeyError for unknown names.'''
        ds = _make_dataset()

        with pytest.raises(KeyError, match="not found"):
            rechunk._resolve_variables(ds, ["missing"])

    def test_resolve_variables_raises_without_time_dim(self) -> None:
        r'''_resolve_variables rejects variables without time.'''
        ds = _make_dataset()
        ds["orography"] = (("longitude", "latitude"),
                           np.zeros((8, 5), dtype=np.float32))

        with pytest.raises(ValueError, match="time"):
            rechunk._resolve_variables(ds, ["orography"])

    def test_resolve_variables_raises_on_empty_dataset(self) -> None:
        r'''_resolve_variables raises when nothing is selected.'''
        with pytest.raises(ValueError, match="No data variables"):
            rechunk._resolve_variables(xr.Dataset(), None)

    @pytest.mark.parametrize(
        "block_size, message",
        [(0, ">= 1"), (5, "multiple")],
    )
    def test_resolve_block_size_raises_on_bad_value(
            self,
            block_size: int,
            message: str,
    ) -> None:
        r'''_resolve_block_size rejects non-positive or misaligned.'''
        ds = _make_dataset()

        with pytest.raises(ValueError, match=message):
            rechunk._resolve_block_size(ds, ["truth"], block_size, 2)

    def test_validate_resume_raises_on_block_size_change(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_validate_resume rejects a different block size.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        ds = xr.open_zarr(str(src))

        with pytest.raises(ValueError, match="block_size"):
            rechunk._validate_resume(
                ds, ["truth"], str(dst), 2, {"block_size": 4},
            )

    def test_validate_resume_raises_on_shape_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_validate_resume rejects a target of another shape.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        other = _make_dataset(n_times=6)

        with pytest.raises(ValueError, match="shape"):
            rechunk._validate_resume(
                other, ["truth"], str(dst), 4, {"completed": []},
            )

    def test_validate_resume_raises_on_missing_variable(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_validate_resume rejects a target without the variable.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        other = _make_dataset().rename({"truth": "forecast"})

        with pytest.raises(ValueError, match="missing from target"):
            rechunk._validate_resume(
                other, ["forecast"], str(dst), 4, {"completed": []},
            )

    def test_verify_samples_raises_on_value_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_verify_samples detects corrupted target values.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        zeros = xr.Dataset(
            {"truth": (_DIMS, np.zeros_like(expected["truth"].values))}
        )
        zeros.to_zarr(
            str(dst), mode="r+", region={"time": slice(0, 10)},
        )
        ds = xr.open_zarr(str(src))

        with pytest.raises(RuntimeError, match="truth"):
            rechunk._verify_samples(ds, ["truth"], str(dst), 10)

    def test_verify_samples_raises_on_coordinate_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''_verify_samples detects differing time coordinates.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        other = _make_dataset(start="2001-01-01")

        with pytest.raises(RuntimeError, match="Coordinate 'time'"):
            rechunk._verify_samples(other, ["truth"], str(dst), 0)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestRechunkEdgeCases:
    r'''Boundary condition tests for the rechunk script.'''

    def test_rechunk_store_overwrite_replaces_target(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''overwrite deletes an old target and copies afresh.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        expected = _create_source_store(src)
        dst.mkdir()
        (dst / "stale.txt").write_text("old", encoding="utf-8")

        rechunk.rechunk_store(
            str(src), str(dst), overwrite=True, n_workers=2,
        )

        assert not (dst / "stale.txt").exists()
        np.testing.assert_array_equal(
            xr.open_zarr(str(dst))["truth"].values,
            expected["truth"].values,
        )

    def test_prepare_target_path_removes_stale_progress_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A fresh run deletes a progress file left from before.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        progress_path = pathlib.Path(rechunk._progress_path(str(dst)))
        rechunk._save_progress(
            str(progress_path),
            {"completed": [0, 1, 2], "block_size": 4},
        )

        rechunk._prepare_target_path(
            str(src), str(dst), resume=False, overwrite=False,
        )

        assert not progress_path.exists()

    def test_rechunk_store_single_block_when_block_is_large(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A block larger than the time axis copies in one go.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)

        rechunk.rechunk_store(
            str(src), str(dst), block_size=20, n_workers=2,
        )

        assert _read_progress(dst)["completed"] == [0]

    def test_resume_without_progress_file_copies_all_blocks(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Resume with no progress file copies every block.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)
        rechunk.rechunk_store(str(src), str(dst), n_workers=2)
        pathlib.Path(rechunk._progress_path(str(dst))).unlink()
        real_copy_block = rechunk._copy_block
        starts: list = []

        def _record(*args: object) -> None:
            starts.append(args[3])
            real_copy_block(*args)

        monkeypatch.setattr(rechunk, "_copy_block", _record)
        rechunk.rechunk_store(
            str(src), str(dst), resume=True, n_workers=2,
        )

        assert starts == [0, 4, 8]

    def test_verify_samples_zero_checks_only_coordinates(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''verify_samples=0 skips the value comparison.'''
        src = tmp_path / "src.zarr"
        dst = tmp_path / "dst.zarr"
        _create_source_store(src)

        rechunk.rechunk_store(
            str(src), str(dst), verify_samples=0, n_workers=2,
        )

        assert _read_progress(dst)["completed"] == [0, 1, 2]
