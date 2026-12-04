# -*- coding: utf-8 -*-
r'''Tests for the noise experiment of evaluation/sae/wave_flow/.

Covers the standard deviations, draws, noised states, case loop and run
of ``compute_lwa_noise``, and the case assembly, setting checks, shared
difference scales, figures and run of ``plot_lwa_noise_hovmoller``,
which draws through ``analyze_lwa_budget._plot_hovmoller`` with its
title, label and scale options.
'''

# System modules
import argparse
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import eval_legendre

# Internal modules
from evaluation.sae.wave_flow import common
from evaluation.sae.wave_flow import compute_lwa
from evaluation.sae.wave_flow import compute_lwa_noise as noise
from evaluation.sae.wave_flow import plot_lwa_noise_hovmoller as plot


SEED = 19921225
# The 64 x 32 model grid, for the spectral noise.
MODEL_LATITUDE = np.linspace(-87.1875, 87.1875, 32)
MODEL_LONGITUDE = np.arange(64) * 5.625
SPECTRAL = {"noise_structure": "spectral", "spectrum": "gaussian",
            "corr_length_km": 1000.0, "corr_time_hours": 24.0}
# A band the 4 x 8 test grid resolves (lmax 3).
SPECTRAL_BAND = {"noise_structure": "spectral", "spectrum": "band",
                 "wavenumbers": "1-3", "corr_time_hours": 24.0}
LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
PRESSURE = np.array([50.0, 500.0, 1000.0])
INIT = pd.Timestamp("2020-08-18")
GROUPS = list(noise.GROUPS)
STEERED = "swap,gamma=0.1"
TOKEN_BOX = (0.0, 60.0, 35.0, 85.0)
BAND = (40.0, 70.0)
# Noised minus original of every field drawn, per group (figure data).
OFFSETS = {"u": 1.0, "v": 2.0, "temperature": 3.0, "all": 6.0}
SETTINGS = {"kmax": 21, "dz_m": 1000.0, "refine": 4, "npart": "default"}
NOISE_SETTINGS = {"std_key": "in_std", "noise_scale": 1.0}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stats() -> dict:
    r'''Statistics laid out as the torch file, channels shuffled.

    in_std is 1 (T), 2 (u), 3 (v) or 100 (z) plus level / 1000; res_std
    is a tenth of it.
    '''
    base = {"temperature": 1.0, "u_component_of_wind": 2.0,
            "v_component_of_wind": 3.0, "geopotential": 100.0}
    names, values = [], []
    for variable, value in base.items():
        for level in (50, 500, 1000):
            names.append(f"{variable}_{level}")
            values.append(value + level / 1000.0)
    names.append("2m_temperature_sfc")
    values.append(5.0)
    order = np.random.default_rng(SEED).permutation(len(names))
    in_std = np.asarray(values)[order]
    return {"channel_names": [names[k] for k in order],
            "in_std": in_std, "res_std": in_std / 10.0}


def _make_std() -> xr.DataArray:
    r'''in_std of the test statistics on the test levels.'''
    return noise.noise_std(_make_stats(), "in_std", PRESSURE)


def _make_export(n_times: int = 3) -> xr.Dataset:
    r'''One export case: ERA5, original, steered; constant fields.

    u is 1 (ERA5), 10 (original) or 20 (steered) m/s, v 5 m/s and T
    250 K; labels and gamma lie along ``source``.
    '''
    sources = [common.ANALYSIS, common.ORIGINAL, STEERED]
    shape = (1, len(sources), n_times, PRESSURE.size, LATITUDE.size,
             LONGITUDE.size)
    u = np.broadcast_to(np.array([1.0, 10.0, 20.0])[
        None, :, None, None, None, None], shape).astype(np.float32)
    lead = pd.to_timedelta(np.arange(n_times) * 6, unit="h")
    dims = noise.EXPORT_DIMS
    return xr.Dataset(
        {"u": (dims, u), "v": (dims, np.full(shape, 5.0, np.float32)),
         "temperature": (dims, np.full(shape, 250.0, np.float32))},
        coords={"init": [INIT], "source": sources, "time": lead,
                "lead_hours": ("time", np.arange(n_times) * 6),
                "valid_time": (("init", "time"),
                               (INIT + lead).values[None, :]),
                "source_label": ("source", ["ERA5", "Original",
                                            "Steered"]),
                "gamma": ("source", [np.nan, np.nan, 0.1]),
                "pressure": PRESSURE, "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


def _mean_terms(lon: np.ndarray, lat: np.ndarray, plev: np.ndarray,
                u: np.ndarray, v: np.ndarray, t: np.ndarray, kmax: int,
                dz: float, refine: int, npart: int | None) -> dict:
    r'''falwa stand-in: lwa, u_baro and zonal_flux are means of u, v, T.'''
    shape = (lat.size, lon.size)
    fields = {name: np.zeros(shape) for name in compute_lwa.OUTPUT_FIELDS}
    fields["lwa"] = np.full(shape, np.mean(u))
    fields["u_baro"] = np.full(shape, np.mean(v))
    fields["zonal_flux"] = np.full(shape, np.mean(t))
    return fields


def _make_context(tmp_path: Path) -> dict:
    r'''resolve_run stand-in: one case of an induction run.'''
    return {"run_dir": tmp_path / "run", "inits": [INIT],
            "output_dir": tmp_path / "out" / "run",
            "init_group": "non_blocking", "sources": {STEERED: 0.1},
            "run_args": argparse.Namespace(token_region=list(TOKEN_BOX))}


def _make_lwa(n_times: int = 9) -> xr.Dataset:
    r'''compute_lwa output of one case: random fields, its settings.'''
    rng = np.random.default_rng(SEED)
    sources = [common.ANALYSIS, common.ORIGINAL, STEERED]
    shape = (1, len(sources), n_times, LATITUDE.size, LONGITUDE.size)
    hours = np.arange(n_times) * 6
    dims = ("init", "source", "time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, rng.uniform(10.0, 20.0, size=shape))
         for name in plot.FIELDS},
        coords={"init": [INIT], "source": sources,
                "time": pd.to_timedelta(hours, unit="h"),
                "lead_hours": ("time", hours), "latitude": LATITUDE,
                "longitude": LONGITUDE},
        attrs=dict(SETTINGS),
    )


def _make_noised(lwa: xr.Dataset, groups: list[str] = GROUPS,
                 **attrs: object) -> xr.Dataset:
    r'''compute_lwa_noise output: the original plus OFFSETS[group].'''
    original = lwa[list(plot.FIELDS)].sel(source=common.ORIGINAL,
                                          drop=True)
    # Labels from a list, as compute_lwa_noise sets them: a pd.Index of
    # str would become a numpy StringDType that netCDF4 cannot write.
    data = xr.concat([original + OFFSETS[group] for group in groups],
                     dim="perturbation")
    data = data.assign_coords(perturbation=list(groups)).transpose(
        "init", "perturbation", "time", "latitude", "longitude")
    data["noise_std"] = _make_std()
    data.attrs = {**SETTINGS, **NOISE_SETTINGS, "seed": SEED, **attrs}
    return data


def _write_inputs(context: dict, lwa: bool = True,
                  noised: xr.Dataset | None = None,
                  folder_name: str = noise.NOISE_SUBDIR) -> Path:
    r'''Write the case files of compute_lwa and compute_lwa_noise.'''
    data = _make_lwa()
    if lwa:
        path = common.lwa_path(context["output_dir"], INIT)
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_netcdf(path)
    folder = context["output_dir"] / folder_name
    path = noise.noise_path(folder, INIT)
    path.parent.mkdir(parents=True, exist_ok=True)
    (_make_noised(data) if noised is None else noised).to_netcdf(path)
    return folder


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestLwaNoiseFunctional:
    r'''End-to-end tests of the noise computation and its figures.'''

    def test_compute_noise_case_noises_only_its_fields(self) -> None:
        r'''Each group moves its fields only; all reuses their draws.'''
        std = _make_std()

        data, failed = noise.compute_noise_case(
            _make_export(), std, GROUPS, terms=_mean_terms)

        assert failed == []
        assert data["lwa"].dims == ("init", "perturbation", "time",
                                    "latitude", "longitude")
        assert data["perturbation"].values.tolist() == GROUPS
        means = {name: data[field].isel(init=0, latitude=0, longitude=0)
                 for name, field in (("u", "lwa"), ("v", "u_baro"),
                                     ("temperature", "zonal_flux"))}
        clean = {"u": 10.0, "v": 5.0, "temperature": 250.0}
        for name, mean in means.items():
            for group in GROUPS:
                values = mean.sel(perturbation=group).values
                if name in noise.GROUPS[group]:
                    assert not np.allclose(values, clean[name], atol=1e-6)
                else:
                    np.testing.assert_allclose(values, clean[name])
            np.testing.assert_allclose(
                mean.sel(perturbation="all").values,
                mean.sel(perturbation=name).values)
        np.testing.assert_allclose(data["noise_std"].values, std.values)

    def test_main_writes_keeps_and_recomputes(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''A case file is written, kept, then redone for a new scale.'''
        export = tmp_path / "export.nc"
        _make_export().to_netcdf(export)
        context = _make_context(tmp_path)
        monkeypatch.setattr(common, "resolve_run", lambda args: context)
        monkeypatch.setattr(noise, "_load_stats", lambda path: _make_stats())
        monkeypatch.setattr(compute_lwa, "falwa_terms", _mean_terms)
        argv = ["--input", str(export), "--groups", "u", "all"]
        folder = context["output_dir"] / noise.NOISE_SUBDIR
        target = noise.noise_path(folder, INIT)

        written = noise.main(argv)
        kept = noise.main(argv)
        redone = noise.main([*argv, "--noise-scale", "0.5"])

        assert written == kept == redone == [target]
        output = capsys.readouterr().out
        assert f"Kept {target}" in output
        assert f"Recomputing {target}" in output
        with xr.open_dataset(target, decode_timedelta=True) as stored:
            assert stored["perturbation"].values.tolist() == ["u", "all"]
            assert stored.attrs["std_key"] == "in_std"
            assert float(stored.attrs["noise_scale"]) == 0.5
            assert int(stored.attrs["seed"]) == SEED
            assert int(stored.attrs["refine"]) == compute_lwa.DEFAULT_REFINE
            np.testing.assert_allclose(
                stored["noise_std"].sel(noise_variable="u").values,
                0.5 * np.array([2.05, 2.5, 3.0]))
        record = json.loads((folder / noise.RECORD_FILE).read_text())
        assert record["groups"] == ["u", "all"]
        assert record["noise_std"]["u"]["500"] == pytest.approx(1.25)
        assert record["cases"]["2020-08-18"]["failed"] == []

    def test_draw_case_shares_difference_scales(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Four figures in the hovmoller.png layout, one Delta scale.'''
        lwa = _make_lwa()
        noised = _make_noised(lwa)
        cases = {group: plot.assemble(lwa, noised, group).sel(init=INIT)
                 for group in GROUPS}
        # Delta <A>cos(phi) drawn per unit offset: the cos-weighted
        # mean of cos(phi) over 45 and 60 N.
        weights = np.cos(np.deg2rad(LATITUDE[1:3]))
        unit = np.sum(weights ** 2) / np.sum(weights)

        figures = plot.draw_case(cases, BAND, TOKEN_BOX, "non_blocking",
                                 INIT, NOISE_SETTINGS, tmp_path, 10)

        for group, figure in figures.items():
            name = plot.FIGURE_NAME.format(tag=plot.FILE_TAGS[group])
            assert (tmp_path / name).is_file()
            assert [axis.get_title() for axis in figure.axes[:4]] == [
                "ERA5", "Original", plot.COLUMN_TITLES[group],
                plot.DELTA_TITLE]
            assert figure.axes[15].get_ylabel() == plot.TERMS_LABEL
            assert [text.get_text() for text in figure.texts] == [
                plot.figure_title("non_blocking", INIT, group,
                                  NOISE_SETTINGS)]
        # Delta <A>, Delta F_lambda and Delta F1: one scale per row.
        for k in (3, 7, 12):
            bounds = [figures[group].axes[k].collections[0].norm.boundaries
                      for group in GROUPS]
            for other in bounds[1:]:
                np.testing.assert_allclose(other, bounds[0])
        mesh = figures["u"].axes[3].collections[0]
        assert mesh.norm.vmax >= 6.0 * unit
        np.testing.assert_allclose(np.asarray(mesh.get_array()), unit)

    def test_main_draws_cases_and_event_mean(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''One figure per group in the case folder and in event_mean.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(context)
        monkeypatch.setattr(common, "resolve_run", lambda args: context)

        written = plot.main(["--groups", "u", "all", "--dpi", "10"])

        assert written == [
            folder / "2020-08-18" / "hovmoller_noise_u.png",
            folder / "2020-08-18" / "hovmoller_noise_uvt.png",
            folder / "event_mean" / "hovmoller_noise_u.png",
            folder / "event_mean" / "hovmoller_noise_uvt.png"]
        assert all(path.is_file() for path in written)

    def test_compute_noise_case_spectral_noises_only_its_fields(
            self,
    ) -> None:
        r'''Spectral noise moves its fields only; all reuses the draws.'''
        data, failed = noise.compute_noise_case(
            _make_export(), _make_std(), GROUPS, terms=_mean_terms,
            structure=SPECTRAL_BAND)

        assert failed == []
        lwa = data["lwa"].isel(init=0, latitude=0, longitude=0)
        np.testing.assert_allclose(lwa.sel(perturbation="v").values, 10.0)
        assert not np.allclose(lwa.sel(perturbation="u").values, 10.0,
                               atol=1e-6)
        np.testing.assert_allclose(lwa.sel(perturbation="all").values,
                                   lwa.sel(perturbation="u").values)

    def test_main_writes_spectral_noise_to_its_folder(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Spectral noise goes to its own folder, recording its scales.'''
        export = tmp_path / "export.nc"
        _make_export().to_netcdf(export)
        context = _make_context(tmp_path)
        monkeypatch.setattr(common, "resolve_run", lambda args: context)
        monkeypatch.setattr(noise, "_load_stats", lambda path: _make_stats())
        monkeypatch.setattr(compute_lwa, "falwa_terms", _mean_terms)
        argv = ["--input", str(export), "--groups", "u",
                "--noise-structure", "spectral", "--spectrum", "band",
                "--wavenumbers", "1", "3"]
        folder = context["output_dir"] / "lwa_noise_sh-band1-3_tau24h"

        written = noise.main(argv)
        kept = noise.main(argv)

        assert written == kept == [noise.noise_path(folder, INIT)]
        assert "Kept" in capsys.readouterr().out
        with xr.open_dataset(written[0], decode_timedelta=True) as stored:
            assert stored.attrs["noise_structure"] == "spectral"
            assert stored.attrs["wavenumbers"] == "1-3"
            assert float(stored.attrs["corr_time_hours"]) == 24.0
        record = json.loads((folder / noise.RECORD_FILE).read_text())
        assert record["spectrum"] == "band"

    def test_main_writes_column_noise_to_its_folder(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''One perturbation per column: own folder, one sigma a field.'''
        export = tmp_path / "export.nc"
        _make_export().to_netcdf(export)
        context = _make_context(tmp_path)
        monkeypatch.setattr(common, "resolve_run", lambda args: context)
        monkeypatch.setattr(noise, "_load_stats", lambda path: _make_stats())
        monkeypatch.setattr(compute_lwa, "falwa_terms", _mean_terms)
        argv = ["--input", str(export), "--groups", "u",
                "--level-amplitude", "column"]
        folder = context["output_dir"] / "lwa_noise_column"

        written = noise.main(argv)
        kept = noise.main(argv)

        assert written == kept == [noise.noise_path(folder, INIT)]
        assert "Kept" in capsys.readouterr().out
        with xr.open_dataset(written[0], decode_timedelta=True) as stored:
            assert stored.attrs["level_amplitude"] == "column"
            np.testing.assert_allclose(
                stored["noise_std"].sel(noise_variable="temperature").values,
                1.525)
        record = json.loads((folder / noise.RECORD_FILE).read_text())
        assert record["noise_std"]["u"]["50"] == pytest.approx(2.525)

    def test_plot_main_reads_the_spectral_folder(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The structure options lead the figures to their folder.'''
        context = _make_context(tmp_path)
        name = noise.noise_subdir(SPECTRAL)
        folder = _write_inputs(
            context, noised=_make_noised(_make_lwa(), **SPECTRAL),
            folder_name=name)
        monkeypatch.setattr(common, "resolve_run", lambda args: context)

        written = plot.main(["--groups", "u", "--dpi", "10",
                             "--noise-structure", "spectral"])

        assert written == [folder / "2020-08-18" / "hovmoller_noise_u.png",
                           folder / "event_mean" / "hovmoller_noise_u.png"]
        assert all(path.is_file() for path in written)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestLwaNoiseUnittest:
    r'''Isolated unit tests of the noise and its assembly.'''

    def test_noise_std_reads_channels_by_name_and_level(self) -> None:
        r'''Shuffled channels land at their field and level.'''
        std = _make_std()

        assert std.dims == ("noise_variable", "pressure")
        assert std["noise_variable"].values.tolist() == list(
            noise.NOISE_VARIABLES)
        assert float(std.sel(noise_variable="u", pressure=500.0)) == (
            pytest.approx(2.5))
        assert float(std.sel(noise_variable="temperature",
                             pressure=50.0)) == pytest.approx(1.05)
        assert float(std.sel(noise_variable="v", pressure=1000.0)) == (
            pytest.approx(4.0))

    def test_noise_std_takes_the_requested_key(self) -> None:
        r'''res_std gives the increment spread of the same channel.'''
        std = noise.noise_std(_make_stats(), "res_std", PRESSURE)

        assert float(std.sel(noise_variable="u", pressure=500.0)) == (
            pytest.approx(0.25))

    def test_draw_noise_has_the_level_spread(self) -> None:
        r'''Mean 0 and scale times sigma at every level and field.'''
        std = _make_std()

        drawn = noise.draw_noise(std, 40, 32, 64, SEED, INIT, scale=0.5)

        for name in noise.NOISE_VARIABLES:
            sigma = 0.5 * std.sel(noise_variable=name).values
            sample = drawn[name].transpose(1, 0, 2, 3).reshape(
                PRESSURE.size, -1)
            assert drawn[name].shape == (40, PRESSURE.size, 32, 64)
            np.testing.assert_allclose(sample.std(axis=1), sigma,
                                       rtol=0.02)
            np.testing.assert_allclose(sample.mean(axis=1), 0.0,
                                       atol=0.02 * sigma.max())

    def test_draw_noise_is_fixed_by_seed_and_case(self) -> None:
        r'''The same case redraws its noise; another case differs.'''
        std = _make_std()

        first = noise.draw_noise(std, 2, 4, 8, SEED, INIT)
        again = noise.draw_noise(std, 2, 4, 8, SEED, INIT)
        other = noise.draw_noise(std, 2, 4, 8, SEED,
                                 INIT + pd.Timedelta(days=1))
        zero = noise.draw_noise(std, 2, 4, 8, SEED, INIT, scale=0.0)

        for name in noise.NOISE_VARIABLES:
            np.testing.assert_array_equal(first[name], again[name])
            assert not np.allclose(first[name], other[name])
            np.testing.assert_array_equal(zero[name], 0.0)

    def test_perturbed_case_adds_noise_to_group_fields(self) -> None:
        r'''u, v and T get 1, 2 and 3 in their groups, all three in all.'''
        shape = (3, PRESSURE.size, LATITUDE.size, LONGITUDE.size)
        added = {name: np.full(shape, value) for name, value in
                 zip(noise.NOISE_VARIABLES, (1.0, 2.0, 3.0))}

        noised = noise.perturbed_case(_make_export(), added, GROUPS)

        assert noised["source"].values.tolist() == GROUPS
        assert "source_label" not in noised.coords
        assert "gamma" not in noised.coords
        np.testing.assert_allclose(noised["u"].sel(source="u").values,
                                   11.0)
        np.testing.assert_allclose(noised["v"].sel(source="u").values, 5.0)
        np.testing.assert_allclose(
            noised["temperature"].sel(source="temperature").values, 253.0)
        np.testing.assert_allclose(
            noised["u"].sel(source="temperature").values, 10.0)
        for name, value in (("u", 11.0), ("v", 7.0),
                            ("temperature", 253.0)):
            np.testing.assert_allclose(
                noised[name].sel(source="all").values, value)

    def test_noise_path_names_the_case(self) -> None:
        r'''One file per case, named by its date.'''
        path = noise.noise_path(Path("out"), INIT)

        assert path == Path("out") / "lwa_noise_2020-08-18.nc"

    def test_assemble_orders_era5_original_noised(self) -> None:
        r'''ERA5, original, noised original; noise_std is left out.'''
        lwa = _make_lwa()

        case = plot.assemble(lwa, _make_noised(lwa), "temperature")

        assert case["source"].values.tolist() == [
            common.ANALYSIS, common.ORIGINAL, "noise_temperature"]
        assert "pressure" not in case.coords
        assert "lead_hours" in case.coords
        np.testing.assert_allclose(
            case["lwa"].sel(source="noise_temperature").values,
            lwa["lwa"].sel(source=common.ORIGINAL).values + 3.0)

    def test_check_settings_counts_legacy_files_as_refine_one(self) -> None:
        r'''An LWA file without refine and npart reads as refine 1.'''
        legacy = {"kmax": 21, "dz_m": 1000.0}

        plot.check_settings(legacy, {**legacy, "refine": 1,
                                     "npart": "default"}, "files")

        with pytest.raises(ValueError, match="refine"):
            plot.check_settings(legacy, {**legacy, "refine": 4,
                                         "npart": "default"}, "files")

    def test_load_cases_joins_groups_and_settings(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Every group of every case, and the shared noise settings.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(context)

        cases, settings = plot.load_cases(context, folder, ["v", "all"])

        assert sorted(cases) == ["all", "v"]
        assert cases["v"]["lwa"].dims == ("init", "source", "time",
                                          "latitude", "longitude")
        assert settings == {"std_key": "in_std", "noise_scale": 1.0}

    def test_load_cases_reads_the_spectral_structure(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Spectral files give their scales, which the title names.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(
            context, noised=_make_noised(_make_lwa(), **SPECTRAL),
            folder_name=noise.noise_subdir(SPECTRAL))

        _, settings = plot.load_cases(context, folder, ["u"])

        assert settings == {"std_key": "in_std", "noise_scale": 1.0,
                            **SPECTRAL}
        assert plot.figure_title("blocking", INIT, "u", settings).endswith(
            "noise on u, σ = state std, L = 1000 km, τ = 24 h")

    def test_legendre_basis_obeys_the_addition_theorem(self) -> None:
        r'''Sum over m of the squares is (2l + 1) / (4 pi) everywhere.'''
        basis = noise.legendre_basis(MODEL_LATITUDE, 31)
        degrees = np.arange(32)

        total = (basis ** 2).sum(axis=0)

        np.testing.assert_allclose(
            total, np.broadcast_to(((2 * degrees + 1) / (4 * np.pi))[:, None],
                                   total.shape), rtol=1e-8)

    def test_legendre_basis_is_orthonormal(self) -> None:
        r'''The harmonics of one order are orthonormal on the sphere.'''
        nodes, weights = np.polynomial.legendre.leggauss(64)
        basis = noise.legendre_basis(np.rad2deg(np.arcsin(nodes)), 31)

        for order in (0, 1, 7, 20):
            # The ring integral of cos^2(m lambda): 2 pi for m = 0, pi.
            ring = 2.0 * np.pi if order == 0 else np.pi
            gram = ring * np.einsum("la,ka,a->lk", basis[order],
                                    basis[order], weights)

            np.testing.assert_allclose(
                gram, np.diag((np.arange(32) >= order).astype(float)),
                atol=1e-10)

    def test_spectrum_variance_gaussian_decays_to_unit_variance(
            self,
    ) -> None:
        r'''No global mean, decreasing with l, unit point variance.'''
        degrees = np.arange(32)

        power = noise.spectrum_variance(31, "gaussian", 1000.0)

        assert power[0] == 0.0
        assert np.all(np.diff(power[1:]) < 0.0)
        assert float(np.sum(power * (2 * degrees + 1) / (4 * np.pi))) == (
            pytest.approx(1.0))

    def test_spectral_noise_keeps_level_spread_and_time_correlation(
            self,
    ) -> None:
        r'''Unit pattern times sigma per level; lag correlation phi.'''
        std = _make_std()
        leads = np.arange(400) * 6.0

        drawn = noise.spectral_noise(std, MODEL_LATITUDE, MODEL_LONGITUDE,
                                     leads, SEED, INIT, scale=0.5,
                                     structure=SPECTRAL)

        phi = np.exp(-6.0 / 24.0)
        for name in noise.NOISE_VARIABLES:
            sigma = 0.5 * std.sel(noise_variable=name).values
            unit = drawn[name] / sigma[None, :, None, None]
            assert drawn[name].shape == (400, PRESSURE.size, 32, 64)
            np.testing.assert_allclose(unit[:, 1], unit[:, 0], rtol=1e-10)
            pattern = unit[:, 0]
            assert float(np.sqrt(np.mean(pattern ** 2))) == pytest.approx(
                1.0, rel=0.1)
            lag = float(np.sum(pattern[1:] * pattern[:-1]) / np.sqrt(
                np.sum(pattern[1:] ** 2) * np.sum(pattern[:-1] ** 2)))
            assert lag == pytest.approx(phi, abs=0.05)

    def test_spectral_noise_follows_the_spectrum_in_space(self) -> None:
        r'''Neighbour correlation is sum_l C_l (2l+1)/(4pi) P_l(cos t).'''
        structure = {**SPECTRAL, "corr_time_hours": 0.0}
        drawn = noise.spectral_noise(
            _make_std(), MODEL_LATITUDE, MODEL_LONGITUDE,
            np.arange(400) * 6.0, SEED, INIT, structure=structure)
        pattern = drawn["u"][:, 0] / _make_std().sel(
            noise_variable="u").values[0]
        # The row next to the equator and its eastern neighbours.
        row = 15
        first = pattern[:, row]
        second = np.roll(first, -1, axis=-1)
        lat = np.deg2rad(MODEL_LATITUDE[row])
        cosine = (np.sin(lat) ** 2
                  + np.cos(lat) ** 2 * np.cos(np.deg2rad(5.625)))
        power = noise.spectrum_variance(31, "gaussian", 1000.0)
        degrees = np.arange(32)

        expected = float(np.sum(power * (2 * degrees + 1) / (4 * np.pi)
                                * eval_legendre(degrees, cosine)))
        found = float(np.sum(first * second) / np.sqrt(
            np.sum(first ** 2) * np.sum(second ** 2)))

        assert 0.0 < expected < 1.0
        assert found == pytest.approx(expected, abs=0.05)

    def test_spectral_noise_is_fixed_by_seed_and_case(self) -> None:
        r'''The same case redraws its pattern; zero scale gives zeros.'''
        std = _make_std()
        leads = np.array([0.0, 6.0, 12.0])

        first = noise.spectral_noise(std, MODEL_LATITUDE, MODEL_LONGITUDE,
                                     leads, SEED, INIT, structure=SPECTRAL)
        again = noise.spectral_noise(std, MODEL_LATITUDE, MODEL_LONGITUDE,
                                     leads, SEED, INIT, structure=SPECTRAL)
        zero = noise.spectral_noise(std, MODEL_LATITUDE, MODEL_LONGITUDE,
                                    leads, SEED, INIT, scale=0.0,
                                    structure=SPECTRAL)

        for name in noise.NOISE_VARIABLES:
            np.testing.assert_array_equal(first[name], again[name])
            np.testing.assert_array_equal(zero[name], 0.0)
        assert not np.allclose(first["u"], first["v"])

    @pytest.mark.parametrize(
        "options, folder",
        [(["--noise-structure", "white"], "lwa_noise"),
         (["--noise-structure", "spectral"],
          "lwa_noise_sh-gauss1000km_tau24h"),
         (["--noise-structure", "spectral", "--spectrum", "band",
           "--corr-time-hours", "6"], "lwa_noise_sh-band4-15_tau6h"),
         (["--level-amplitude", "column"], "lwa_noise_column"),
         (["--noise-structure", "spectral", "--level-amplitude", "column"],
          "lwa_noise_sh-gauss1000km_tau24h_column")],
    )
    def test_structure_options_name_the_folder(
            self,
            options: list[str],
            folder: str,
    ) -> None:
        r'''Each structure has its folder; white keeps lwa_noise.'''
        args = noise.build_parser().parse_args(options)

        name = noise.noise_subdir(noise.structure_settings(args))

        assert name == folder

    def test_column_std_is_the_mass_weighted_mean(self) -> None:
        r'''Linear sigma(p): the column mean is sigma at mid-pressure.'''
        std = _make_std()

        column = noise.column_std(std)

        # sigma = base + p / 1000 at 50, 500 and 1000 hPa: trapezoid
        # weights 225, 475, 250 give the value at 525 hPa.
        assert column.dims == std.dims
        for name, base in (("u", 2.0), ("v", 3.0), ("temperature", 1.0)):
            np.testing.assert_allclose(
                column.sel(noise_variable=name).values, base + 0.525)

    def test_draw_noise_shared_levels_gives_one_field(self) -> None:
        r'''One draw per state on every level, of the column sigma.'''
        column = noise.column_std(_make_std())

        drawn = noise.draw_noise(column, 40, 32, 64, SEED, INIT,
                                 shared_levels=True)

        for name in noise.NOISE_VARIABLES:
            field = drawn[name]
            for level in range(1, PRESSURE.size):
                np.testing.assert_array_equal(field[:, level],
                                              field[:, 0])
            assert float(field[:, 0].std()) == pytest.approx(
                float(column.sel(noise_variable=name).values[0]),
                rel=0.02)

    @pytest.mark.parametrize(
        "structure",
        [{"noise_structure": "white", "level_amplitude": "column"},
         {**SPECTRAL_BAND, "level_amplitude": "column"}],
    )
    def test_compute_noise_case_column_noises_every_level_alike(
            self,
            structure: dict,
    ) -> None:
        r'''The noise added to u is the same on every level.'''
        added = []

        def _record(lon: np.ndarray, lat: np.ndarray, plev: np.ndarray,
                    u: np.ndarray, v: np.ndarray, t: np.ndarray,
                    kmax: int, dz: float, refine: int,
                    npart: int | None) -> dict:
            r'''Keep the noise of u, then the mean stand-in.'''
            added.append(np.asarray(u) - 10.0)
            return _mean_terms(lon, lat, plev, u, v, t, kmax, dz, refine,
                               npart)

        data, _ = noise.compute_noise_case(
            _make_export(), _make_std(), ["u"], terms=_record,
            structure=structure)

        assert len(added) == 3
        for field in added:
            assert np.abs(field).max() > 0.0
            for level in range(1, PRESSURE.size):
                np.testing.assert_allclose(field[level], field[0],
                                           atol=1e-12)
        np.testing.assert_allclose(
            data["noise_std"].sel(noise_variable="u").values, 2.525)

    def test_figure_title_names_the_column_amplitude(self) -> None:
        r'''One perturbation for the column is named in the title.'''
        settings = {"std_key": "in_std", "noise_scale": 1.0,
                    "level_amplitude": "column"}

        title = plot.figure_title("blocking", INIT, "temperature",
                                  settings)

        assert title.endswith("noise on T, σ = state std (column mean), "
                              "same on every level")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestLwaNoiseErrors:
    r'''Error conditions of the noise computation and figures.'''

    def test_noise_std_raises_on_missing_level(self) -> None:
        r'''A level without a channel raises KeyError.'''
        with pytest.raises(KeyError, match="no channel"):
            noise.noise_std(_make_stats(), "in_std", np.array([850.0]))

    def test_noise_std_raises_on_unknown_key(self) -> None:
        r'''A standard-deviation key not in the file raises KeyError.'''
        with pytest.raises(KeyError, match="not in the statistics"):
            noise.noise_std(_make_stats(), "out_std", PRESSURE)

    def test_noise_std_raises_on_zero_spread(self) -> None:
        r'''A standard deviation of 0 raises ValueError.'''
        stats = _make_stats()
        stats["in_std"] = np.where(
            np.asarray(stats["channel_names"]) == "temperature_500", 0.0,
            stats["in_std"])

        with pytest.raises(ValueError, match="finite and positive"):
            noise.noise_std(stats, "in_std", PRESSURE)

    def test_noise_std_raises_on_count_mismatch(self) -> None:
        r'''Fewer values than channel names raises ValueError.'''
        stats = _make_stats()
        stats["in_std"] = stats["in_std"][:-1]

        with pytest.raises(ValueError, match="channel names"):
            noise.noise_std(stats, "in_std", PRESSURE)

    def test_draw_noise_raises_on_negative_scale(self) -> None:
        r'''A negative noise scale raises ValueError.'''
        with pytest.raises(ValueError, match="noise-scale"):
            noise.draw_noise(_make_std(), 2, 4, 8, SEED, INIT, scale=-1.0)

    def test_perturbed_case_raises_on_unknown_group(self) -> None:
        r'''A group outside GROUPS raises KeyError.'''
        added = noise.draw_noise(_make_std(), 3, LATITUDE.size,
                                 LONGITUDE.size, SEED, INIT)

        with pytest.raises(KeyError, match="Unknown"):
            noise.perturbed_case(_make_export(), added, ["w"])

    def test_perturbed_case_raises_on_noise_shape(self) -> None:
        r'''Noise of other states than the case raises ValueError.'''
        added = noise.draw_noise(_make_std(), 2, LATITUDE.size,
                                 LONGITUDE.size, SEED, INIT)

        with pytest.raises(ValueError, match="shape"):
            noise.perturbed_case(_make_export(), added, ["u"])

    def test_compute_noise_case_raises_on_other_levels(self) -> None:
        r'''Standard deviations of other levels raise ValueError.'''
        std = noise.noise_std(_make_stats(), "in_std",
                              np.array([50.0, 500.0]))

        with pytest.raises(ValueError, match="levels"):
            noise.compute_noise_case(_make_export(), std, ["u"],
                                     terms=_mean_terms)

    def test_compute_noise_case_reports_failed_states(self) -> None:
        r'''A failing state stops the case unless skip_failed is set.'''

        def _failing(*args: object) -> dict:
            raise ZeroDivisionError("singular")

        with pytest.raises(RuntimeError, match="falwa failed"):
            noise.compute_noise_case(_make_export(), _make_std(), ["v"],
                                     terms=_failing)
        data, failed = noise.compute_noise_case(
            _make_export(), _make_std(), ["v"], skip_failed=True,
            terms=_failing)

        assert len(failed) == 3
        assert failed[0]["perturbation"] == "v"
        assert "source" not in failed[0]
        assert np.isnan(data["lwa"].values).all()

    def test_main_raises_on_negative_scale(self) -> None:
        r'''A negative --noise-scale stops before the run is read.'''
        with pytest.raises(ValueError, match="noise-scale"):
            noise.main(["--noise-scale", "-0.5"])

    def test_load_cases_raises_without_noise_file(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A missing compute_lwa_noise file names that script.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(context)
        noise.noise_path(folder, INIT).unlink()

        with pytest.raises(FileNotFoundError, match="compute_lwa_noise"):
            plot.load_cases(context, folder, ["u"])

    def test_load_cases_raises_without_group(self, tmp_path: Path) -> None:
        r'''A group the noise file lacks raises KeyError.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(context,
                               noised=_make_noised(_make_lwa(), ["u"]))

        with pytest.raises(KeyError, match="no group"):
            plot.load_cases(context, folder, ["all"])

    def test_load_cases_raises_on_other_falwa_settings(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Files of different refine raise ValueError.'''
        context = _make_context(tmp_path)
        folder = _write_inputs(
            context, noised=_make_noised(_make_lwa(), refine=1))

        with pytest.raises(ValueError, match="refine"):
            plot.load_cases(context, folder, ["u"])

    @pytest.mark.parametrize(
        "options, match",
        [(["--corr-length-km", "0"], "corr-length-km"),
         (["--corr-time-hours", "-6"], "corr-time-hours"),
         (["--spectrum", "band", "--wavenumbers", "5", "3"], "L1 <= L2")],
    )
    def test_structure_settings_reject_bad_scales(
            self,
            options: list[str],
            match: str,
    ) -> None:
        r'''Lengths > 0, time scales >= 0 and ordered bands only.'''
        args = noise.build_parser().parse_args(
            ["--noise-structure", "spectral", *options])

        with pytest.raises(ValueError, match=match):
            noise.structure_settings(args)

    def test_spectrum_variance_rejects_a_band_beyond_lmax(self) -> None:
        r'''A band the grid cannot resolve is refused.'''
        with pytest.raises(ValueError, match="lmax 3"):
            noise.spectrum_variance(3, "band", wavenumbers=(4, 15))

    def test_spectral_noise_rejects_unordered_leads(self) -> None:
        r'''The AR(1) needs increasing leads.'''
        with pytest.raises(ValueError, match="leads must increase"):
            noise.spectral_noise(_make_std(), LATITUDE, LONGITUDE,
                                 np.array([0.0, 6.0, 6.0]), SEED, INIT,
                                 structure=SPECTRAL_BAND)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestLwaNoiseEdgeCases:
    r'''Boundary conditions of the noise experiment.'''

    def test_zero_scale_keeps_the_original(self) -> None:
        r'''With --noise-scale 0 every group equals the original.'''
        data, _ = noise.compute_noise_case(
            _make_export(), _make_std(), GROUPS, scale=0.0,
            terms=_mean_terms)

        np.testing.assert_allclose(data["lwa"].values, 10.0)
        np.testing.assert_allclose(data["zonal_flux"].values, 250.0)
        np.testing.assert_allclose(data["noise_std"].values, 0.0)

    def test_figure_title_names_a_scaled_spread(self) -> None:
        r'''A scale other than 1 is written before the spread.'''
        title = plot.figure_title("non_blocking", "Mean of 2 cases", "v",
                                  {"std_key": "res_std",
                                   "noise_scale": 2.0})

        assert title == ("Forecasts from non-blocking days (Mean of 2 "
                         "cases): noise on v, σ = 2 × 6-hourly increment "
                         "std")
