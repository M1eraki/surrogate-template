# -*- coding: utf-8 -*-
r'''Tests for the TrainDataset class in src/data/dataset.py.

The tests aim for 100% coverage of dataset.py.
'''

# System modules
import logging

# External modules
import numpy as np
import xarray as xr
import zarr
import pytest

# Internal modules
from {{cookiecutter.project_slug}}.data.dataset import TrainDataset
from tests.conftest import _create_test_zarr


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestDatasetFunctional:
    r'''End-to-end tests for TrainDataset.'''

    def test_variables_property(
            self,
            zarr_store: zarr.Group,
    ) -> None:
        r'''variables property returns state + forcing names.'''
        ds = TrainDataset(
            str(zarr_store.store.path),
            state_variables=["states_surface"],
            forcing_variables=["states_levels"],
        )
        assert ds.variables == [
            "states_surface",
            "states_levels",
        ]

    def test_getitem_returns_keys(
            self,
            tmp_path: object,
    ) -> None:
        r'''__getitem__ returns variable arrays and time.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            forcing_variables=["states_levels"],
            n_steps=2,
            n_step_size=1,
        )
        sample = ds[1]
        assert "states_surface" in sample
        assert "states_levels" in sample
        assert "time" in sample
        assert sample["states_surface"].shape == (
            2, 2, 4, 8,
        )

    def test_auxiliary_loaded(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''Auxiliary variables loaded and in each sample.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=None, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=aux_path,
            auxiliary_variables=["mask", "mesh"],
        )
        assert "mask" in ds.auxiliary_variables
        assert "mesh" in ds.auxiliary_variables
        samp = ds[0]
        assert "mask" in samp
        assert "mesh" in samp
        assert samp["mask"].shape == (4, 8)
        assert samp["mesh"].shape == (2, 4, 8)

    def test_item_shape_with_ensemble(
            self,
            tmp_path: object,
    ) -> None:
        r'''After ensemble indexing, no ensemble axis.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        sample = ds[0]
        assert sample["states_surface"].ndim == 4

    def test_different_ensemble_members_differ(
            self,
            tmp_path: object,
    ) -> None:
        r'''Different ensemble indices produce different data.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        s0 = ds[0]   # ens=0
        s1 = ds[1]   # ens=1 (same time)
        assert not np.allclose(
            s0["states_surface"],
            s1["states_surface"],
        )

    def test_aux_ensemble_slicing(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''Auxiliary with ensemble is sliced on first axis.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=3, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=aux_path,
            auxiliary_variables=["mask", "mesh"],
            n_steps=1,
        )
        s0 = ds[0]   # ens=0
        s1 = ds[1]   # ens=1 (same time)
        assert not np.array_equal(
            s0["mask"], s1["mask"],
        )
        assert s0["mask"].shape == (4, 8)
        assert s0["mesh"].shape == (2, 4, 8)

    def test_aux_no_ensemble_not_sliced(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''Auxiliary without ensemble returned as-is.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=None, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=aux_path,
            auxiliary_variables=["mask", "mesh"],
            n_steps=1,
        )
        s0 = ds[0]
        s1 = ds[1]
        assert np.array_equal(
            s0["mask"], s1["mask"],
        )
        assert s0["mask"].shape == (4, 8)

    def test_train_dataset_with_fixture(
            self,
            zarr_store: zarr.Group,
    ) -> None:
        r'''TrainDataset works with prebuilt zarr_store.'''
        store_path = str(zarr_store.store.path)
        ds = TrainDataset(
            store_path,
            state_variables=["states_surface"],
        )
        assert ds.n_times == zarr_store["time"].shape[0]
        assert isinstance(ds._dataset, zarr.Group)

    def test_full_iteration_large_dataset(
            self,
            tmp_path: object,
    ) -> None:
        r'''Iterating 50-step dataset with forcing works.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=50)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            forcing_variables=["states_levels"],
            n_steps=5,
            n_step_size=1,
        )
        for _ in ds:
            pass
        assert len(ds) == 46

    def test_full_iteration_with_ensemble(
            self,
            tmp_path: object,
    ) -> None:
        r'''Iterating with ensemble gives correct count.'''
        n_times, n_ens = 5, 2
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(
            path, n_times=n_times, n_ens=n_ens,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        samples = list(ds)
        assert len(samples) == (n_times - 1) * n_ens


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestDatasetUnittest:
    r'''Isolated unit tests for TrainDataset helpers.'''

    def test_n_times_and_len(
            self,
            tmp_path: object,
    ) -> None:
        r'''n_times equals total steps; len accounts shift.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=6)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        assert ds.n_times == 6
        assert len(ds) == 6 - (2 - 1) * 1

    def test_get_var_slicing(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_var returns correct shape via n_steps.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(
            path, n_times=5, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=3,
            n_step_size=2,
        )
        arr = ds._get_var(
            "states_surface", time_idx=0,
        )
        assert arr.shape == (3, 2, 4, 8)

    def test_n_steps_one(
            self,
            tmp_path: object,
    ) -> None:
        r'''n_steps=1 gives one sample per time step.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
            n_step_size=1,
        )
        assert len(ds) == 3
        samp = ds[2]
        assert samp["states_surface"].shape == (
            1, 2, 4, 8,
        )

    def test_step_size_two(
            self,
            tmp_path: object,
    ) -> None:
        r'''n_step_size=2 doubles spacing between steps.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=2,
        )
        # length = 5 - (2-1)*2 = 3
        assert len(ds) == 3
        samp = ds[0]
        assert samp["states_surface"].shape == (
            2, 2, 4, 8,
        )

    def test_time_value_is_numeric(
            self,
            tmp_path: object,
    ) -> None:
        r'''time value is a numeric scalar (CF-encoded).'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        s0 = ds[0]
        s1 = ds[1]
        assert isinstance(
            s0["time"], (int, float, np.generic, np.ndarray),
        )
        assert s0["time"] != s1["time"]

    def test_len_with_ensemble(
            self,
            tmp_path: object,
    ) -> None:
        r'''len = total_time_steps * ensemble_size.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=6, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        assert len(ds) == 5 * 3

    def test_len_without_ensemble_unchanged(
            self,
            tmp_path: object,
    ) -> None:
        r'''No ensemble means len unchanged.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=6)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        assert len(ds) == 5

    def test_ensemble_size_attribute(
            self,
            tmp_path: object,
    ) -> None:
        r'''n_ensemble is set correctly.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        assert ds.n_ensemble == 3

    def test_no_ensemble_defaults_to_one(
            self,
            tmp_path: object,
    ) -> None:
        r'''n_ensemble defaults to 1 without ensemble.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        assert ds.n_ensemble == 1

    def test_idx_decomposition_same_time(
            self,
            tmp_path: object,
    ) -> None:
        r'''Consecutive ensemble indices share time value.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        s0 = ds[0]   # time=0, ens=0
        s1 = ds[1]   # time=0, ens=1
        s3 = ds[3]   # time=1, ens=0
        assert s0["time"] == s1["time"]
        assert s3["time"] != s0["time"]

    def test_get_var_slices_ensemble(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_var with different ens_idx picks members.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        arr0 = ds._get_var(
            "states_surface",
            time_idx=0,
            ens_idx=0,
        )
        arr1 = ds._get_var(
            "states_surface",
            time_idx=0,
            ens_idx=1,
        )
        assert not np.allclose(arr0, arr1)

    def test_get_var_ens_idx_zero_default(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_var defaults to ens_idx=0.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        arr_default = ds._get_var(
            "states_surface", time_idx=0,
        )
        arr_ens0 = ds._get_var(
            "states_surface",
            time_idx=0,
            ens_idx=0,
        )
        assert np.array_equal(arr_default, arr_ens0)

    def test_idx_ensemble_decomposition_correct(
            self,
            tmp_path: object,
    ) -> None:
        r'''ensemble_idx = idx % n_ensemble selects right.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        # idx=5 -> time_idx=1, ensemble_idx=2
        sample = ds[5]
        expected = ds._get_var(
            "states_surface",
            time_idx=1,
            ens_idx=2,
        )
        assert np.array_equal(
            sample["states_surface"], expected,
        )

    def test_infer_dimensions_sets_n_times(
            self,
            tmp_path: object,
    ) -> None:
        r'''_infer_dataset_dimensions sets n_times.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=7)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        assert ds.n_times == 7

    def test_infer_dimensions_sets_use_ensemble_false(
            self,
            tmp_path: object,
    ) -> None:
        r'''use_ensemble False when no ensemble coord.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        assert ds.use_ensemble is False
        assert ds.n_ensemble == 1

    def test_infer_dimensions_sets_use_ensemble_true(
            self,
            tmp_path: object,
    ) -> None:
        r'''use_ensemble True when ensemble in data.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=1,
        )
        assert ds.use_ensemble is True
        assert ds.n_ensemble == 5

    def test_check_variables_passes_for_valid(
            self,
            tmp_path: object,
    ) -> None:
        r'''_check_variables_in_dataset ok for present vars.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        with xr.open_zarr(
            path,
            consolidated=True,
            decode_times=False,
            decode_cf=False,
            decode_coords=False,
        ) as meta:
            ds._check_variables_in_dataset(
                meta,
                ["states_surface"],
                ["time"],
            )

    def test_load_auxiliary_dataset_populates(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''_load_auxiliary_dataset stores xr.Dataset.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=None, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=aux_path,
            auxiliary_variables=["mask", "mesh"],
        )
        assert ds._auxiliary_dataset is not None
        assert "mask" in ds._auxiliary_dataset
        assert "mesh" in ds._auxiliary_dataset

    def test_warns_path_only(
            self,
            tmp_path: object,
            caplog: pytest.LogCaptureFixture,
    ) -> None:
        r'''Warns when path given but no variables.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        caplog.set_level(logging.WARNING)
        TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=(
                "/some/nonexistent/path.nc"
            ),
            auxiliary_variables=None,
        )
        assert "Auxiliary path provided" in caplog.text

    def test_warns_vars_only(
            self,
            tmp_path: object,
            caplog: pytest.LogCaptureFixture,
    ) -> None:
        r'''Warns when variables given but no path.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        caplog.set_level(logging.WARNING)
        TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=None,
            auxiliary_variables=["mask"],
        )
        assert (
            "Auxiliary variables specified"
            in caplog.text
        )

    def test_get_data_sample_returns_all_vars(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_data_sample returns state + forcing vars.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            forcing_variables=["states_levels"],
            n_steps=2,
        )
        samp = ds._get_data_sample(time_idx=0)
        assert "states_surface" in samp
        assert "states_levels" in samp
        assert samp["states_surface"].shape == (
            2, 2, 4, 8,
        )

    def test_get_auxiliary_sample_empty(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_auxiliary_sample empty without aux.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        assert ds._get_auxiliary_sample() == {}

    def test_get_auxiliary_sample_returns_values(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''_get_auxiliary_sample returns array values.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=None, n_lat=4, n_lon=8,
        )
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            auxiliary_path=aux_path,
            auxiliary_variables=["mask"],
        )
        samp = ds._get_auxiliary_sample()
        assert "mask" in samp
        assert isinstance(samp["mask"], np.ndarray)

    def test_get_time_value(
            self,
            tmp_path: object,
    ) -> None:
        r'''_get_time_value returns CF-encoded time.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=5)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        val0 = ds._get_time_value(0)
        val1 = ds._get_time_value(1)
        assert isinstance(
            val0, (int, float, np.generic, np.ndarray),
        )
        assert val1 > val0

    def test_no_auxiliary_logs_info(
            self,
            tmp_path: object,
            caplog: pytest.LogCaptureFixture,
    ) -> None:
        r'''No auxiliary data logs info message.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        caplog.set_level(logging.INFO)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        assert ds._auxiliary_dataset is None
        assert (
            "No auxiliary data will be included"
            in caplog.text
        )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestDatasetErrors:
    r'''Error condition tests for TrainDataset.'''

    def test_missing_aux_variable_raises(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''Absent auxiliary variable raises ValueError.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=3)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=None, n_lat=4, n_lon=8,
        )
        with pytest.raises(
            ValueError, match="not found in dataset",
        ):
            TrainDataset(
                path,
                state_variables=["states_surface"],
                auxiliary_path=aux_path,
                auxiliary_variables=["missing_var"],
            )

    def test_missing_state_raises(
            self,
            tmp_path: object,
    ) -> None:
        r'''Unknown state variable raises ValueError.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=3)
        with pytest.raises(
            ValueError, match="not found in dataset",
        ):
            TrainDataset(
                path, state_variables=["nope"],
            )

    def test_missing_forcing_raises(
            self,
            tmp_path: object,
    ) -> None:
        r'''Unknown forcing variable raises ValueError.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=3)
        with pytest.raises(
            ValueError, match="not found in dataset",
        ):
            TrainDataset(
                path,
                state_variables=["states_surface"],
                forcing_variables=["bad_forcing"],
            )

    def test_infer_dimensions_raises_too_short(
            self,
            tmp_path: object,
    ) -> None:
        r'''ValueError when too few time steps.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=2)
        with pytest.raises(
            ValueError, match="require at least",
        ):
            TrainDataset(
                path,
                state_variables=["states_surface"],
                n_steps=3,
                n_step_size=2,
            )

    def test_check_variables_raises_for_missing(
            self,
            tmp_path: object,
    ) -> None:
        r'''_check_variables raises for absent variables.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        with xr.open_zarr(
            path,
            consolidated=True,
            decode_times=False,
            decode_cf=False,
            decode_coords=False,
        ) as meta:
            with pytest.raises(
                ValueError,
                match="not found in dataset",
            ):
                ds._check_variables_in_dataset(
                    meta,
                    ["no_such_var"],
                    ["time"],
                )

    def test_check_variables_raises_for_wrong_dims(
            self,
            tmp_path: object,
    ) -> None:
        r'''_check_variables raises for wrong leading dims.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
        )
        with xr.open_zarr(
            path,
            consolidated=True,
            decode_times=False,
            decode_cf=False,
            decode_coords=False,
        ) as meta:
            with pytest.raises(
                ValueError,
                match="expected leading dimensions",
            ):
                ds._check_variables_in_dataset(
                    meta,
                    ["states_surface"],
                    ["time", "ensemble"],
                )

    def test_aux_ensemble_size_mismatch_raises(
            self,
            tmp_path: object,
            mocked_auxiliary_netcdf: object,
    ) -> None:
        r'''Wrong auxiliary ensemble size raises ValueError.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=4, n_ens=3)
        aux_path = mocked_auxiliary_netcdf(
            n_ens=5, n_lat=4, n_lon=8,
        )
        with pytest.raises(
            ValueError, match="ensemble size",
        ):
            TrainDataset(
                path,
                state_variables=["states_surface"],
                auxiliary_path=aux_path,
                auxiliary_variables=["mask"],
                n_steps=1,
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestDatasetEdgeCases:
    r'''Boundary condition tests for TrainDataset.'''

    def test_zero_length_dataset(
            self,
            tmp_path: object,
    ) -> None:
        r'''Dataset with minimum length (1 sample) works.'''
        path = str(tmp_path / "t.zarr")
        _create_test_zarr(path, n_times=2)
        ds = TrainDataset(
            path,
            state_variables=["states_surface"],
            n_steps=2,
            n_step_size=1,
        )
        assert len(ds) == 1
        _ = ds[0]
