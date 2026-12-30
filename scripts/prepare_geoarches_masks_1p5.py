"""Convert GeoArches static fields to the south-pole-cropped WB2 1.5° grid."""

import argparse
from pathlib import Path

import netCDF4
import numpy as np
import torch
import zarr

ROOT = Path("/net/libre/camelot/chaopeng.ji")
DATA = ROOT / "data/more_level_val_data"
SOURCE = ROOT / "geoarches/geoarches/stats/archesweather_constant_masks.pt"
TRAIN = DATA / "wb2_train_same_arch_240_121.zarr"
REFERENCE = ROOT / "data/CNN_MJO/land_sea_mask_0p25.nc"
OUTPUT = DATA / "archesweather_constant_masks_unrolled_lonlat_240x120.pt"


def convert(source, train):
    masks = torch.load(source, map_location="cpu", weights_only=True)
    if masks.shape != (3, 1, 120, 240) or not torch.isfinite(masks).all():
        raise ValueError(f"Invalid source masks, shape {masks.shape}")

    grid = zarr.open_group(str(train), mode="r")
    lon = grid["longitude"][:]
    lat = grid["latitude"][:]
    if grid["truth"].shape[-2:] != (240, 121):
        raise ValueError("Unexpected training grid")

    # GeoArches rolls longitude by half a globe, orders latitude north
    # to south and drops the south pole. The tensor has no coordinate labels.
    src_lon = np.arange(-180, 180, 1.5)
    src_lat = np.arange(90, -90, -1.5)
    np.testing.assert_allclose(np.roll(src_lon, -120) % 360, lon, atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.r_[-90.0, src_lat[::-1]], lat, atol=1e-8, rtol=0)
    result = masks.roll(-120, dims=-1).flip(-2).transpose(-2, -1).contiguous()
    return result, lon, lat[1:]


def check_alignment(masks, lon, lat, reference):
    if masks.shape != (3, 1, len(lon), len(lat)):
        raise ValueError(f"Unexpected output shape {masks.shape}")
    # Sample independent ERA5 land fractions at the actual training coordinates.
    with netCDF4.Dataset(reference) as ds:
        x = ds["longitude"][:]
        y = ds["latitude"][:]
        ix = np.searchsorted(x, np.round(lon, 8))
        iy = np.searchsorted(y, np.round(lat, 8))
        np.testing.assert_allclose(x[ix], lon, atol=1e-8, rtol=0)
        np.testing.assert_allclose(y[iy], lat, atol=1e-8, rtol=0)
        land = ds["land_sea_mask"][:].filled(np.nan)[np.ix_(iy, ix)].T

    field = masks[0, 0].numpy()
    # Correlation is insensitive to the normalization of the static channel.
    def corr(a, b):
        return np.corrcoef(a.ravel(), b.ravel())[0, 1]

    score = corr(field, land)
    alternatives = {
        "lon -1": corr(np.roll(field, -1, axis=0), land),
        "lon +1": corr(np.roll(field, 1, axis=0), land),
        "lat -1": corr(field[:, 1:], land[:, :-1]),
        "lat +1": corr(field[:, :-1], land[:, 1:]),
        "reversed latitude": corr(field[:, ::-1], land),
        "180 degree shift": corr(np.roll(field, 120, axis=0), land),
    }
    print(f"WB2 longitude {lon[0]} to {lon[-1]}, latitude {lat[0]} to {lat[-1]}")
    print(f"Land fraction correlation {score:.6f}")
    for name, value in alternatives.items():
        print(f"  {name}: {value:.6f}")
    if not (score > 0.95 and all(score > v for v in alternatives.values())):
        raise ValueError("Land mask does not confirm grid alignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    masks, lon, lat = convert(args.source, args.train)
    check_alignment(masks, lon, lat, args.reference)
    print(f"Validated {tuple(masks.shape)} {masks.dtype}")
    if args.check_only:
        return
    if not args.output.exists():
        with args.output.open("xb") as f:
            torch.save(masks, f)
    saved = torch.load(args.output, map_location="cpu", weights_only=True)
    torch.testing.assert_close(saved, masks, rtol=0, atol=0)
    print(f"Verified saved tensor at {args.output}")


if __name__ == "__main__":
    main()
