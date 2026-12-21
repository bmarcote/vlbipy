"""The --scratch reset: the columns a run adds are removed and the weights are those the import gives."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vlbipy.casacore_format.table import Table
from vlbipy.casacore_format.writer import array_column, create_table, scalar_column
from vlbipy.solvers.idi_import import convert_block
from vlbipy.solvers.reset import reset_to_import

NCHAN, NROW, WIDTH, INTTIM = 4, 6, 5.0e5, 2.0
#: Rows 2 and 5 are autocorrelations.
CROSS = np.array([True, True, False, True, True, False])
CUBES = ("DATA", "FLAG", "CORRECTED_DATA", "MODEL_DATA", "WEIGHT_SPECTRUM", "SIGMA_SPECTRUM")


def imported_block() -> dict:
    """What the native importer writes for six rows of one subband: correlator weight 1 on every sample but a
    correlation of row 1 and one channel of row 3, which the correlator gave weight 0 (flagged by the import)."""
    rng = np.random.default_rng(1)
    flux = np.ones((NROW, 1, NCHAN, 4, 3), np.float32)
    flux[..., :2] = rng.normal(size=(NROW, 1, NCHAN, 4, 2))
    flux[1, 0, :, 2, :] = 0.0
    flux[3, 0, 1, 0, :] = 0.0
    setup = {"corr_index": [0, 1, 2, 3], "corr_swap_index": [0, 2, 1, 3], "vis_scale": 1.0,
             "eff_chan_bw": np.array([WIDTH]), "uv_data_has_weights": True, "correlator": "SFXC", "weightyp": ""}
    return convert_block(flux, 0, np.zeros(NROW, bool), CROSS, np.full(NROW, INTTIM, np.float32), setup, 0)


def make_ms(path: Path, block: dict, *, spectra: bool = True) -> Path:
    """A main table as a previous run leaves it: the import's DATA and FLAG, junk weights and calibration columns."""
    cubes = [name for name in CUBES if spectra or name not in ("WEIGHT_SPECTRUM", "SIGMA_SPECTRUM")]
    kinds = {"DATA": "complex", "CORRECTED_DATA": "complex", "MODEL_DATA": "complex", "FLAG": "boolean"}
    main = [scalar_column(name, "int") for name in ("ANTENNA1", "ANTENNA2", "DATA_DESC_ID")]
    main += [scalar_column("EXPOSURE", "double")]
    main += [array_column(name, kinds.get(name, "float"), shape=(NCHAN, 4)) for name in cubes]
    main += [array_column(name, "float", shape=(4,)) for name in ("WEIGHT", "SIGMA")]
    values = {"ANTENNA1": np.zeros(NROW, np.int32), "ANTENNA2": np.where(CROSS, 1, 0).astype(np.int32),
              "DATA_DESC_ID": np.zeros(NROW, np.int32), "EXPOSURE": np.full(NROW, INTTIM)}
    tiled = {name: (NCHAN, 4) for name in cubes} | {"WEIGHT": (4,), "SIGMA": (4,)}
    create_table(path, main, NROW, values, tiled=tiled)
    junk = {"DATA": block["DATA"], "FLAG": block["FLAG"], "CORRECTED_DATA": block["DATA"] * 3,
            "MODEL_DATA": np.ones_like(block["DATA"]), "WEIGHT_SPECTRUM": np.full((NROW, NCHAN, 4), 7.0, np.float32),
            "SIGMA_SPECTRUM": np.full((NROW, NCHAN, 4), 0.3, np.float32),
            "WEIGHT": np.full((NROW, 4), 7.0, np.float32), "SIGMA": np.full((NROW, 4), 0.3, np.float32)}
    with Table(path, readonly=False) as table:
        for name in [*cubes, "WEIGHT", "SIGMA"]:
            table.putcol(name, junk[name])
    create_table(path / "SPECTRAL_WINDOW", [array_column("CHAN_WIDTH", "double", shape=(NCHAN,))], 1,
                 {"CHAN_WIDTH": np.full((1, NCHAN), WIDTH)})
    create_table(path / "DATA_DESCRIPTION", [scalar_column("SPECTRAL_WINDOW_ID", "int")], 1,
                 {"SPECTRAL_WINDOW_ID": np.zeros(1, np.int32)})
    return path


def read(path: Path, names) -> dict:
    with Table(path) as table:
        return {"colnames": list(table.colnames()),
                **{name: np.asarray(table.getcol(name)) for name in names if name in table.colnames()}}


@pytest.mark.parametrize("zero_from", ["flag", "data"])
def test_the_reset_gives_the_weights_of_the_native_import(tmp_path, zero_from):
    """Removed: CORRECTED_DATA and MODEL_DATA. Every weight column equal to what the importer wrote for the same
    samples (autocorrelations half the weight of cross-correlations; zero where the correlator recorded nothing)."""
    block = imported_block()
    ms = make_ms(tmp_path / "x.ms", block)
    report = reset_to_import(ms, spectra=True, zero_from=zero_from, workers=1)
    got = read(ms, ("WEIGHT", "SIGMA", "WEIGHT_SPECTRUM", "SIGMA_SPECTRUM", "FLAG"))
    assert "CORRECTED_DATA" not in got["colnames"] and "MODEL_DATA" not in got["colnames"]
    assert report["removed"] == ["CORRECTED_DATA", "MODEL_DATA"] and report["spectra"]
    for name in ("WEIGHT_SPECTRUM", "SIGMA_SPECTRUM", "WEIGHT", "SIGMA"):
        np.testing.assert_array_equal(got[name], block[name], err_msg=name)
    np.testing.assert_array_equal(got["FLAG"], block["FLAG"])
    # The spectra that hold their WEIGHT / SIGMA in every channel are recorded for the native reader.
    from vlbipy.casacore_format.flatspectra import PAIRS, flat_spectra, repeats
    with Table(ms) as table:
        assert flat_spectra(table) == {name for name in PAIRS if repeats(block[name], block[PAIRS[name]])}
    assert got["WEIGHT_SPECTRUM"][0, 0, 0] == 2 * WIDTH * INTTIM and got["WEIGHT_SPECTRUM"][2, 0, 0] == WIDTH * INTTIM


def test_the_reset_of_a_casa_import_removes_the_channel_weights(tmp_path):
    """CASA's importfitsidi writes no per-channel weights: they go, and WEIGHT = 2 x width x integration on every
    correlation with any sample of weight (0 on the one the correlator did not record)."""
    block = imported_block()
    ms = make_ms(tmp_path / "x.ms", block)
    reset_to_import(ms, spectra=False, workers=1)
    got = read(ms, ("WEIGHT", "SIGMA"))
    assert not {"WEIGHT_SPECTRUM", "SIGMA_SPECTRUM", "CORRECTED_DATA", "MODEL_DATA"} & set(got["colnames"])
    expected = np.full((NROW, 4), 2 * WIDTH * INTTIM, np.float32)
    expected[1, 2] = 0.0
    np.testing.assert_array_equal(got["WEIGHT"], expected)
    np.testing.assert_allclose(got["SIGMA"], np.where(expected > 0, 1 / np.sqrt(np.maximum(expected, 1)), 1.0),
                               rtol=1e-6)


def test_every_part_of_a_multi_ms_is_reset(tmp_path):
    """A Multi-MS is reset part by part (casacore's ConcatTable cannot remove a column)."""
    block = imported_block()
    mms = tmp_path / "x.mms"
    parts = [make_ms(mms / "SUBMSS" / f"x.mms.000{i}.ms", block) for i in range(2)]
    report = reset_to_import(mms, spectra=True, workers=1)
    assert report["parts"] == 2 and report["rows"] == 2 * NROW
    for part in parts:
        got = read(part, ("WEIGHT",))
        assert "CORRECTED_DATA" not in got["colnames"]
        np.testing.assert_array_equal(got["WEIGHT"], block["WEIGHT"])


@pytest.mark.parametrize("backend_class, spectra", [("CasaDataOps", False), ("DaskMsDataOps", True)])
@pytest.mark.parametrize("saved", [True, False])
def test_reset_calibration_restores_the_import_flags_before_the_weights(tmp_path, monkeypatch, backend_class,
                                                                        spectra, saved):
    """Backup, then the import's flags, then the weights from them (each backend after its importer); without an
    as-imported version every flag is cleared and the zero visibilities decide."""
    from types import SimpleNamespace
    from vlbipy.backends import casa, dask_ms
    from vlbipy.solvers import reset

    ms = tmp_path / "X.mms"
    ms.mkdir()
    if saved:
        (tmp_path / "X.mms.flagversions" / "flags.as_imported").mkdir(parents=True)
    calls = []
    tasks = SimpleNamespace(flagmanager=lambda **kw: calls.append(("flagmanager", kw["mode"], kw.get("versionname"))),
                            flagdata=lambda **kw: calls.append(("flagdata", kw["mode"])))
    backend = SimpleNamespace(ms_path=lambda code: ms, tasks=tasks,
                              flag=SimpleNamespace(flagged_fraction=lambda code: 0.25))
    monkeypatch.setattr(reset, "reset_to_import",
                        lambda path, **kw: calls.append(("reset", kw["spectra"], kw["zero_from"])) or {})
    cls = getattr(casa if backend_class == "CasaDataOps" else dask_ms, backend_class)
    ops = cls.__new__(cls)
    ops._backend = backend
    out = ops.reset_calibration("X")
    restore = [("flagmanager", "restore", "as_imported")] if saved else [("flagdata", "unflag")]
    assert calls == [("flagmanager", "delete", "X_before_reset"), ("flagmanager", "save", "X_before_reset"),
                     *restore, ("reset", spectra, "flag" if saved else "data")]
    assert out["backup"] == "X_before_reset"
