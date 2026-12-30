"""Inspect truth chunk coverage in unpacked Zarr stores and uncompressed tar archives."""
import argparse
import json
import math
import os
import re
import statistics
import tarfile
from pathlib import Path


def entries(path):
    metadata = {".zarray", ".zattrs", "zarr.json"}
    if path.is_dir():
        truth = path / "truth"
        if truth.is_symlink():
            raise ValueError(f"Unexpected symlink: {truth}")
        for root, dirs, files in os.walk(truth, onerror=raise_error):
            for name in dirs + files:
                item = Path(root) / name
                if item.is_symlink():
                    raise ValueError(f"Unexpected symlink: {item}")
            for name in files:
                item = Path(root) / name
                key = item.relative_to(truth).as_posix()
                yield key, json.loads(item.read_bytes()) if key in metadata else item.stat().st_size
    else:
        # A versioned .tar still contains the original experiment directory.
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                _, sep, key = member.name.partition("/forecast.zarr/truth/")
                if not sep:
                    continue
                if key in metadata:
                    with archive.extractfile(member) as f:
                        yield key, json.load(f)
                else:
                    yield key, member.size


def raise_error(exc):
    raise exc


def inspect(path):
    print(f"\n{path}", flush=True)
    meta, attrs, sizes, keys = {}, {}, {}, {}
    duplicates = 0
    for key, value in entries(path):
        if key == ".zattrs":
            attrs = value
        elif key in (".zarray", "zarr.json"):
            if meta:
                raise ValueError("Multiple truth arrays")
            meta = value
        elif re.fullmatch(r"(?:c[./])?\d+(?:[./]\d+)*", key):
            index = tuple(map(int, re.findall(r"\d+", key)))
            duplicates += index in sizes
            sizes[index] = value
            keys[index] = key
        else:
            raise ValueError(f"Unexpected truth entry: {key}")
    if not meta:
        raise ValueError(f"No truth metadata in {path}")
    shape = meta["shape"]
    chunks = meta.get("chunks") or meta["chunk_grid"]["configuration"]["chunk_shape"]
    dims = (attrs.get("_ARRAY_DIMENSIONS") or meta.get("dimension_names")
            or meta.get("attributes", {}).get("_ARRAY_DIMENSIONS"))
    if not dims or len(dims) != len(shape) or len(chunks) != len(shape) or min(shape + chunks) <= 0:
        raise ValueError("Invalid truth dimensions or chunk sizes")
    if not {"init_time", "lead_time", "ensemble"}.issubset(dims):
        raise ValueError(f"Missing forecast dimensions: {dims}")
    grid = tuple(math.ceil(n / c) for n, c in zip(shape, chunks))
    encoding = meta.get("chunk_key_encoding", {})
    default_v3 = meta.get("zarr_format") == 3 and encoding.get("name", "default") == "default"
    separator = encoding.get("configuration", {}).get(
        "separator", meta.get("dimension_separator", "/" if default_v3 else ".")
    )
    prefix = "c" + separator if default_v3 else ""
    valid = {
        k for k in sizes if len(k) == len(grid) and all(i < n for i, n in zip(k, grid))
        and keys[k] == prefix + separator.join(map(str, k))
    }
    print("dimensions", dims, "shape", shape, "chunks", chunks)
    print("dtype", meta.get("dtype", meta.get("data_type")),
          "compression", meta.get("compressor", meta.get("codecs")), "filters", meta.get("filters"))
    print(f"truth chunks {len(valid)}/{math.prod(grid)}, missing={math.prod(grid)-len(valid)}, "
          f"unexpected={len(sizes)-len(valid)}, duplicates={duplicates}")
    print(f"truth payload {sum(sizes.values()) / 2**30:.2f} GiB")
    if sizes:
        values = sizes.values()
        print("chunk bytes min/median/max", min(values), statistics.median(values), max(values))
    for axis, name in enumerate(dims):
        if name in ("init_time", "lead_time"):
            seen = {k[axis] for k in valid}
            missing = sorted(set(range(grid[axis])) - seen)
            print(name, "fully absent chunk indices", len(missing), "first 10", missing[:10])
    if len(valid) != math.prod(grid) or len(valid) != len(sizes) or duplicates or not all(sizes.values()):
        raise ValueError("Incomplete, empty or invalid truth chunks")
    return dict(zip(dims, shape))


def check_config(path, shape):
    # Only needed on the forecast node, where the model environment is active.
    import pandas as pd
    import yaml

    cfg = yaml.safe_load((path.parent / "hydra/resolved_config.yaml").read_text())
    expected = {
        "init_time": len(pd.date_range(cfg["init_start"], cfg["init_end"], freq=cfg["init_freq"])),
        "lead_time": len(pd.timedelta_range(start=cfg["step_freq"], end=cfg["lead_time"],
                                            freq=cfg["step_freq"])),
        "ensemble": cfg["ensemble_size"],
    }
    for key, count in expected.items():
        if shape[key] != count:
            raise ValueError(f"{key}: expected {count}, found {shape[key]}")


def check_status(path):
    marker = path.parent / ".forecast-status"
    job = os.getenv("EXPECTED_FORECAST_JOB")
    if not marker.exists() and not job and os.getenv("ALLOW_LEGACY_FORECAST") == "1":
        print("Legacy forecast: verified chunk coverage only")
        return
    status = marker.read_text().strip()
    if not re.fullmatch(r"complete [0-9]+", status) or (job and status != f"complete {job}"):
        raise ValueError(f"Forecast completion mismatch: {status!r}, expected job {job}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    paths = args.archives or [
        Path(os.environ["STORE"]) / "XuanJi/forecasts" / f"XuanJi_det_swin_1p5_{i:03}.tar"
        for i in (1, 2)
    ]
    failed = False
    for path in paths:
        try:
            shape = inspect(path)
            if args.check_config:
                check_config(path, shape)
            if args.require_complete:
                check_status(path)
        except (ValueError, KeyError, OSError, tarfile.TarError) as exc:
            print(f"ERROR {path}: {exc}")
            failed = True
    raise SystemExit(int(failed))
