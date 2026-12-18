#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Rechunk a zarr store along time for random-access training.

The 1.5 degree WeatherBench2 stores are chunked as
``(100, 1, 13, 240, 121)`` along ``(time, var_name, level,
longitude, latitude)``. A training sample needs only two time
steps, but every read decompresses whole 100-step chunks of
every variable. This script copies a store into a new one whose
chunks hold ``time_chunk`` time steps and the full extent of all
other dimensions, e.g. ``(1, 10, 13, 240, 121)``.

The copy runs block by block along time. Each block is loaded
into memory once, rechunked and written with a zarr region
write, so peak memory stays near one block (about 1.5 GB for a
100-step block of the 1.5 degree store). Finished blocks are
recorded in a JSON progress file next to the target store, so an
interrupted run can continue with ``--resume``. After the copy,
the coordinates and a random sample of time steps are compared
with the source.

Examples
--------
>>> python scripts/rechunk_zarr_time.py \
...     /data/wb2_train_same_arch_240_121.zarr \
...     /data/wb2_train_same_arch_240_121_t1.zarr
'''

# System modules
import argparse
import json
import logging
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# External modules
import dask
import dask.array as da
import numpy as np
import xarray as xr

# Internal modules


main_logger = logging.getLogger(__name__)

__all__ = [
    "main",
    "parse_args",
    "rechunk_store",
]


TIME_DIM = "time"
PROGRESS_SUFFIX = ".progress.json"
SAFE_COORD_ENCODING_KEYS = ("units", "calendar", "dtype")
DEFAULT_VERIFY_SEED = 19921225


def _progress_path(
        dst: str,
) -> str:
    r'''
    Return the progress file path that belongs to a target store.

    Parameters
    ----------
    dst : str
        Path to the target zarr store.

    Returns
    -------
    str
        ``dst`` with ``.progress.json`` appended.

    Examples
    --------
    >>> _progress_path("/data/out.zarr")
    '/data/out.zarr.progress.json'
    '''
    return dst.rstrip(os.sep) + PROGRESS_SUFFIX


def _validate_options(
        time_chunk: int,
        n_workers: int,
        verify_samples: int,
) -> None:
    r'''
    Check the numeric rechunk options.

    Parameters
    ----------
    time_chunk : int
        Number of time steps per target chunk.
    n_workers : int
        Number of dask threads.
    verify_samples : int
        Number of random time steps compared after the copy.

    Raises
    ------
    ValueError
        If ``time_chunk`` or ``n_workers`` is below 1, or if
        ``verify_samples`` is negative.

    Examples
    --------
    >>> _validate_options(time_chunk=1, n_workers=8, verify_samples=8)
    '''
    if time_chunk < 1:
        raise ValueError(
            f"time_chunk must be >= 1, got {time_chunk}."
        )
    if n_workers < 1:
        raise ValueError(
            f"n_workers must be >= 1, got {n_workers}."
        )
    if verify_samples < 0:
        raise ValueError(
            f"verify_samples must be >= 0, got {verify_samples}."
        )


def _prepare_target_path(
        src: str,
        dst: str,
        resume: bool,
        overwrite: bool,
) -> None:
    r'''
    Validate source and target paths before copying.

    A fresh run removes a stale progress file. With ``overwrite``
    an existing target store is deleted first.

    Parameters
    ----------
    src : str
        Path to the source zarr store.
    dst : str
        Path to the target zarr store.
    resume : bool
        If True, the target store must already exist.
    overwrite : bool
        If True, an existing target store is deleted.

    Raises
    ------
    FileNotFoundError
        If ``src`` is missing, or if ``resume`` is set and
        ``dst`` is missing.
    FileExistsError
        If ``dst`` exists and neither ``resume`` nor
        ``overwrite`` is set.
    ValueError
        If ``src`` and ``dst`` are the same path, or if both
        ``resume`` and ``overwrite`` are set.

    Examples
    --------
    >>> _prepare_target_path(
    ...     "in.zarr", "out.zarr", resume=False, overwrite=False,
    ... )
    '''
    if not os.path.exists(src):
        raise FileNotFoundError(f"Source store not found: {src}")
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError(
            "Source and target stores must be different paths."
        )
    if resume and overwrite:
        raise ValueError(
            "resume and overwrite are mutually exclusive."
        )
    if resume:
        if not os.path.exists(dst):
            raise FileNotFoundError(
                f"Cannot resume, target store not found: {dst}"
            )
        return
    if os.path.exists(dst):
        if not overwrite:
            raise FileExistsError(
                f"Target store already exists: {dst}. "
                "Use --resume to continue or --overwrite to "
                "replace it."
            )
        main_logger.warning("Removing existing target %s", dst)
        shutil.rmtree(dst)
    progress_path = _progress_path(dst)
    if os.path.exists(progress_path):
        os.remove(progress_path)


def _resolve_variables(
        ds: xr.Dataset,
        variables: Optional[Sequence[str]],
) -> List[str]:
    r'''
    Return the data variables to rechunk.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str or None
        Requested variable names. ``None`` selects every data
        variable.

    Returns
    -------
    List[str]
        Validated variable names.

    Raises
    ------
    ValueError
        If no variable is selected or a variable has no time
        dimension.
    KeyError
        If a requested variable is missing from ``ds``.

    Examples
    --------
    >>> _resolve_variables(ds, None)
    ['truth']
    '''
    names = (
        list(ds.data_vars)
        if variables is None
        else [str(name) for name in variables]
    )
    if not names:
        raise ValueError("No data variables to rechunk.")
    for name in names:
        if name not in ds.data_vars:
            raise KeyError(
                f"Variable {name!r} not found. "
                f"Found: {list(ds.data_vars)}"
            )
        if TIME_DIM not in ds[name].dims:
            raise ValueError(
                f"Variable {name!r} has dims {ds[name].dims}, "
                f"expected a {TIME_DIM!r} dimension."
            )
    return names


def _resolve_block_size(
        ds: xr.Dataset,
        variables: Sequence[str],
        block_size: Optional[int],
        time_chunk: int,
) -> int:
    r'''
    Return the number of time steps copied per block.

    The default is the least common multiple of the source time
    chunk and ``time_chunk``. Each source chunk is then read
    exactly once and every block fills whole target chunks.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset opened with ``xr.open_zarr``.
    variables : sequence of str
        Variables to rechunk; the first one sets the default.
    block_size : int or None
        Requested block size. ``None`` selects the default.
    time_chunk : int
        Number of time steps per target chunk.

    Returns
    -------
    int
        Block size in time steps.

    Raises
    ------
    ValueError
        If ``block_size`` is below 1 or not a multiple of
        ``time_chunk``.

    Examples
    --------
    >>> _resolve_block_size(ds, ["truth"], None, time_chunk=1)
    100
    '''
    if block_size is None:
        source = ds[variables[0]]
        axis = source.dims.index(TIME_DIM)
        source_chunk = int(source.chunks[axis][0])
        return math.lcm(source_chunk, int(time_chunk))
    resolved = int(block_size)
    if resolved < 1:
        raise ValueError(
            f"block_size must be >= 1, got {resolved}."
        )
    if resolved % time_chunk != 0:
        raise ValueError(
            f"block_size={resolved} must be a multiple of "
            f"time_chunk={time_chunk}."
        )
    return resolved


def _target_chunks(
        source: xr.DataArray,
        time_chunk: int,
) -> Tuple[int, ...]:
    r'''
    Return target chunks: ``time_chunk`` on time, full elsewhere.

    Parameters
    ----------
    source : xr.DataArray
        Source variable.
    time_chunk : int
        Number of time steps per target chunk.

    Returns
    -------
    Tuple[int, ...]
        Chunk sizes ordered like ``source.dims``.

    Examples
    --------
    >>> _target_chunks(ds["truth"], time_chunk=1)
    (1, 10, 13, 240, 121)
    '''
    return tuple(
        int(time_chunk) if dim == TIME_DIM else int(size)
        for dim, size in zip(source.dims, source.shape)
    )


def _safe_encoding(
        coord: xr.DataArray,
) -> Dict[str, Any]:
    r'''
    Keep only the coordinate encodings that are format-neutral.

    Codec settings are dropped so the target store can be written
    with the zarr format of the current environment.

    Parameters
    ----------
    coord : xr.DataArray
        Source coordinate.

    Returns
    -------
    Dict[str, Any]
        Encoding restricted to ``units``, ``calendar`` and
        ``dtype``.

    Examples
    --------
    >>> _safe_encoding(ds["time"])
    {'units': 'hours since 1979-01-01', 'dtype': dtype('int64')}
    '''
    return {
        key: coord.encoding[key]
        for key in SAFE_COORD_ENCODING_KEYS
        if key in coord.encoding
    }


def _build_template(
        ds: xr.Dataset,
        variables: Sequence[str],
        time_chunk: int,
) -> Tuple[xr.Dataset, Dict[str, Dict[str, Any]]]:
    r'''
    Build a lazy template dataset and the target encodings.

    Data variables are backed by empty dask arrays, so writing
    the template only creates metadata and coordinates.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str
        Variables to rechunk.
    time_chunk : int
        Number of time steps per target chunk.

    Returns
    -------
    template : xr.Dataset
        Dataset with the source coordinates and attributes.
    encoding : Dict[str, Dict[str, Any]]
        Encodings for ``to_zarr``.

    Examples
    --------
    >>> template, encoding = _build_template(ds, ["truth"], 1)
    >>> encoding["truth"]["chunks"]
    (1, 10, 13, 240, 121)
    '''
    coords: Dict[str, xr.Variable] = {}
    encoding: Dict[str, Dict[str, Any]] = {}
    for name, coord in ds.coords.items():
        coords[name] = xr.Variable(
            coord.dims, coord.values, attrs=dict(coord.attrs),
        )
        coord_encoding = _safe_encoding(coord)
        if coord_encoding:
            encoding[name] = coord_encoding

    data_vars: Dict[str, xr.Variable] = {}
    for name in variables:
        source = ds[name]
        chunks = _target_chunks(source, time_chunk)
        data_vars[name] = xr.Variable(
            source.dims,
            da.empty(source.shape, chunks=chunks, dtype=source.dtype),
            attrs=dict(source.attrs),
        )
        encoding[name] = {"chunks": chunks}

    template = xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=dict(ds.attrs),
    )
    return template, encoding


def _create_target_store(
        template: xr.Dataset,
        encoding: Dict[str, Dict[str, Any]],
        dst: str,
) -> None:
    r'''
    Write target metadata and coordinates without data chunks.

    Parameters
    ----------
    template : xr.Dataset
        Template from :func:`_build_template`.
    encoding : Dict[str, Dict[str, Any]]
        Encodings from :func:`_build_template`.
    dst : str
        Path to the target zarr store.

    Examples
    --------
    >>> _create_target_store(template, encoding, "out.zarr")
    '''
    template.to_zarr(
        dst,
        mode="w-",
        compute=False,
        encoding=encoding,
        consolidated=True,
    )


def _load_progress(
        path: str,
) -> Dict[str, Any]:
    r'''
    Load the progress file, or return an empty state.

    Parameters
    ----------
    path : str
        Path to the progress JSON file.

    Returns
    -------
    Dict[str, Any]
        Progress state with at least a ``completed`` list.

    Examples
    --------
    >>> _load_progress("missing.progress.json")
    {'completed': []}
    '''
    if not os.path.exists(path):
        return {"completed": []}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_progress(
        path: str,
        state: Dict[str, Any],
) -> None:
    r'''
    Write the progress file atomically.

    Parameters
    ----------
    path : str
        Path to the progress JSON file.
    state : Dict[str, Any]
        Progress state to store.

    Examples
    --------
    >>> _save_progress("out.zarr.progress.json", {"completed": [0]})
    '''
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
    os.replace(tmp_path, path)


def _validate_resume(
        ds: xr.Dataset,
        variables: Sequence[str],
        dst: str,
        block_size: int,
        progress: Dict[str, Any],
) -> None:
    r'''
    Check that an existing target store can be resumed.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str
        Variables to rechunk.
    dst : str
        Path to the existing target zarr store.
    block_size : int
        Block size of the current run.
    progress : Dict[str, Any]
        Loaded progress state.

    Raises
    ------
    ValueError
        If a variable is missing or has another shape in the
        target, or if the block size differs from the previous
        run.

    Examples
    --------
    >>> _validate_resume(ds, ["truth"], "out.zarr", 100, progress)
    '''
    target = xr.open_zarr(dst)
    for name in variables:
        if name not in target.data_vars:
            raise ValueError(
                f"Variable {name!r} missing from target {dst}."
            )
        if target[name].shape != ds[name].shape:
            raise ValueError(
                f"Variable {name!r} has shape "
                f"{target[name].shape} in target, expected "
                f"{ds[name].shape}."
            )
    previous = int(progress.get("block_size", block_size))
    if previous != block_size:
        raise ValueError(
            f"Previous run used block_size={previous}, "
            f"got {block_size}."
        )


def _block_slices(
        n_times: int,
        block_size: int,
) -> List[Tuple[int, int]]:
    r'''
    Split the time axis into ``[start, stop)`` blocks.

    Parameters
    ----------
    n_times : int
        Length of the time axis.
    block_size : int
        Number of time steps per block.

    Returns
    -------
    List[Tuple[int, int]]
        Block bounds; the last block may be shorter.

    Examples
    --------
    >>> _block_slices(10, 4)
    [(0, 4), (4, 8), (8, 10)]
    '''
    return [
        (start, min(start + block_size, n_times))
        for start in range(0, n_times, block_size)
    ]


def _copy_block(
        ds: xr.Dataset,
        variables: Sequence[str],
        dst: str,
        start: int,
        stop: int,
        time_chunk: int,
) -> None:
    r'''
    Copy one time block into the target store.

    Source encodings are cleared so that xarray checks the dask
    chunks against the target zarr chunks, not the source ones.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str
        Variables to copy.
    dst : str
        Path to the target zarr store.
    start : int
        First time index of the block.
    stop : int
        Time index after the block.
    time_chunk : int
        Number of time steps per target chunk.

    Examples
    --------
    >>> _copy_block(ds, ["truth"], "out.zarr", 0, 100, 1)
    '''
    block = ds[list(variables)].isel(
        {TIME_DIM: slice(start, stop)}
    ).load()
    block = block.drop_vars(list(block.coords))
    for name in block.data_vars:
        block[name].encoding = {}
    block = block.chunk({TIME_DIM: time_chunk})
    block.to_zarr(
        dst,
        mode="r+",
        region={TIME_DIM: slice(start, stop)},
    )


def _copy_blocks(
        ds: xr.Dataset,
        variables: Sequence[str],
        dst: str,
        block_size: int,
        time_chunk: int,
        progress: Dict[str, Any],
) -> None:
    r'''
    Copy every pending block and record progress after each.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str
        Variables to copy.
    dst : str
        Path to the target zarr store.
    block_size : int
        Number of time steps per block.
    time_chunk : int
        Number of time steps per target chunk.
    progress : Dict[str, Any]
        Progress state, updated in place.

    Examples
    --------
    >>> _copy_blocks(ds, ["truth"], "out.zarr", 100, 1, progress)
    '''
    blocks = _block_slices(ds.sizes[TIME_DIM], block_size)
    completed = {int(index) for index in progress["completed"]}
    pending = [
        index for index in range(len(blocks))
        if index not in completed
    ]
    main_logger.info(
        "%d of %d blocks pending (block_size=%d)",
        len(pending), len(blocks), block_size,
    )
    progress_path = _progress_path(dst)
    start_time = time.monotonic()
    for count, index in enumerate(pending, start=1):
        start, stop = blocks[index]
        _copy_block(ds, variables, dst, start, stop, time_chunk)
        completed.add(index)
        progress["completed"] = sorted(completed)
        _save_progress(progress_path, progress)
        elapsed = time.monotonic() - start_time
        remaining = elapsed / count * (len(pending) - count)
        main_logger.info(
            "Block %d/%d (time %d:%d) done; elapsed %.0f s, "
            "remaining about %.0f s",
            index + 1, len(blocks), start, stop,
            elapsed, remaining,
        )


def _verify_samples(
        ds: xr.Dataset,
        variables: Sequence[str],
        dst: str,
        n_samples: int,
        seed: int = DEFAULT_VERIFY_SEED,
) -> None:
    r'''
    Compare coordinates and random time steps with the source.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset.
    variables : sequence of str
        Variables to compare.
    dst : str
        Path to the target zarr store.
    n_samples : int
        Number of random time steps to compare. Zero checks only
        the coordinates.
    seed : int, optional, default = 19921225
        Seed for choosing the time steps.

    Raises
    ------
    RuntimeError
        If a coordinate or a sampled time step differs.

    Examples
    --------
    >>> _verify_samples(ds, ["truth"], "out.zarr", n_samples=8)
    '''
    target = xr.open_zarr(dst)
    for name in ds.coords:
        if not np.array_equal(ds[name].values, target[name].values):
            raise RuntimeError(
                f"Coordinate {name!r} differs between source "
                f"and target {dst}."
            )
    if n_samples == 0:
        return
    n_times = ds.sizes[TIME_DIM]
    rng = np.random.default_rng(seed)
    indices = np.sort(
        rng.choice(n_times, size=min(n_samples, n_times),
                   replace=False)
    )
    for name in variables:
        expected = ds[name].isel({TIME_DIM: indices}).values
        actual = target[name].isel({TIME_DIM: indices}).values
        if not np.array_equal(expected, actual, equal_nan=True):
            raise RuntimeError(
                f"Variable {name!r} differs between source and "
                f"target {dst} at time indices {indices.tolist()}."
            )
    main_logger.info(
        "Verified coordinates and %d time steps", len(indices),
    )


def rechunk_store(
        src: str,
        dst: str,
        variables: Optional[Sequence[str]] = None,
        time_chunk: int = 1,
        block_size: Optional[int] = None,
        resume: bool = False,
        overwrite: bool = False,
        n_workers: int = 8,
        verify_samples: int = 8,
) -> None:
    r'''
    Copy a zarr store into one chunked along time only.

    Parameters
    ----------
    src : str
        Path to the source zarr store.
    dst : str
        Path to the target zarr store.
    variables : sequence of str, optional, default = None
        Variables to copy. ``None`` copies every data variable.
    time_chunk : int, optional, default = 1
        Number of time steps per target chunk.
    block_size : int, optional, default = None
        Time steps copied per block. ``None`` uses the least
        common multiple of the source time chunk and
        ``time_chunk``.
    resume : bool, optional, default = False
        If True, continue a previous run on an existing target.
    overwrite : bool, optional, default = False
        If True, delete an existing target store first.
    n_workers : int, optional, default = 8
        Number of dask threads for reading and writing.
    verify_samples : int, optional, default = 8
        Number of random time steps compared after the copy.

    Raises
    ------
    FileNotFoundError
        If the source is missing, or the target is missing when
        resuming.
    FileExistsError
        If the target exists without ``resume`` or
        ``overwrite``.
    ValueError
        If an option is invalid or a resume does not match.
    KeyError
        If a requested variable is missing.
    RuntimeError
        If the verification finds a difference.

    Examples
    --------
    >>> rechunk_store(
    ...     "wb2_train_same_arch_240_121.zarr",
    ...     "wb2_train_same_arch_240_121_t1.zarr",
    ... )
    '''
    _validate_options(time_chunk, n_workers, verify_samples)
    _prepare_target_path(src, dst, resume, overwrite)
    ds = xr.open_zarr(src)
    names = _resolve_variables(ds, variables)
    size = _resolve_block_size(ds, names, block_size, time_chunk)
    progress_path = _progress_path(dst)

    if resume:
        progress = _load_progress(progress_path)
        _validate_resume(ds, names, dst, size, progress)
    else:
        template, encoding = _build_template(ds, names, time_chunk)
        _create_target_store(template, encoding, dst)
        progress = {"completed": []}
    progress.update(
        source=os.path.abspath(src),
        variables=names,
        time_chunk=int(time_chunk),
        block_size=size,
    )
    _save_progress(progress_path, progress)

    with dask.config.set(scheduler="threads", num_workers=n_workers):
        _copy_blocks(ds, names, dst, size, time_chunk, progress)
        _verify_samples(ds, names, dst, verify_samples)
    main_logger.info("Rechunked %s -> %s", src, dst)


def parse_args(
        argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    r'''
    Parse command-line arguments.

    Parameters
    ----------
    argv : sequence of str, optional, default = None
        Arguments without the program name. ``None`` reads
        ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.

    Examples
    --------
    >>> args = parse_args(["in.zarr", "out.zarr"])
    >>> args.time_chunk
    1
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Copy a zarr store into one chunked along time only."
        ),
    )
    parser.add_argument("src", help="Source zarr store.")
    parser.add_argument("dst", help="Target zarr store.")
    parser.add_argument(
        "--variables", nargs="+", default=None,
        help="Data variables to copy (default: all).",
    )
    parser.add_argument(
        "--time-chunk", type=int, default=1,
        help="Time steps per target chunk (default: 1).",
    )
    parser.add_argument(
        "--block-size", type=int, default=None,
        help=(
            "Time steps copied per block (default: source time "
            "chunk). Keep it a multiple of the source chunk."
        ),
    )
    parser.add_argument(
        "--n-workers", type=int, default=8,
        help="Dask threads for reading and writing (default: 8).",
    )
    parser.add_argument(
        "--verify-samples", type=int, default=8,
        help="Random time steps compared afterwards (default: 8).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true",
        help="Continue a previous run on an existing target.",
    )
    mode.add_argument(
        "--overwrite", action="store_true",
        help="Delete an existing target store first.",
    )
    return parser.parse_args(argv)


def main(
        argv: Optional[Sequence[str]] = None,
) -> int:
    r'''
    Run the rechunk from the command line.

    Parameters
    ----------
    argv : sequence of str, optional, default = None
        Arguments without the program name.

    Returns
    -------
    int
        Exit code, 0 on success.

    Examples
    --------
    >>> main(["in.zarr", "out.zarr", "--n-workers", "16"])
    0
    '''
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args(argv)
    rechunk_store(
        src=args.src,
        dst=args.dst,
        variables=args.variables,
        time_chunk=args.time_chunk,
        block_size=args.block_size,
        resume=args.resume,
        overwrite=args.overwrite,
        n_workers=args.n_workers,
        verify_samples=args.verify_samples,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
