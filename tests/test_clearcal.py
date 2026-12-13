"""Native clearcal: what casatasks.clearcal writes, without CASA (projects can reset side by side)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vlbipy.casacore_format.table import Table
from vlbipy.casacore_format.writer import array_column, create_table, scalar_column
from vlbipy.solvers.clearcal import clearcal, has_virtual_model

NCHAN, NROW = 4, 6
#: RR, RL, LR, LL in data description 0 and RR, LL in data description 1.
CORR_TYPES = ([5, 6, 7, 8], [5, 8, 0, 0])


def make_ms(path: Path, keywords: dict = None) -> Path:
    """A main table with junk CORRECTED_DATA and MODEL_DATA, two data descriptions of different polarizations."""
    ddid = np.array([0, 1, 0, 1, 0, 1], np.int32)
    data = (np.arange(NROW * NCHAN * 4).reshape(NROW, NCHAN, 4) + 1j).astype(np.complex64)
    cube = (NCHAN, 4)
    main = [scalar_column("DATA_DESC_ID", "int")]
    main += [array_column(name, "complex", shape=cube) for name in ("DATA", "CORRECTED_DATA", "MODEL_DATA")]
    main += [array_column("FLAG", "boolean", shape=cube), array_column("WEIGHT", "float", shape=(4,))]
    values = {"DATA_DESC_ID": ddid, "DATA": data, "CORRECTED_DATA": data * 3 + 7j, "MODEL_DATA": data * 2,
              "FLAG": np.zeros((NROW, NCHAN, 4), bool), "WEIGHT": np.full((NROW, 4), 5.0, np.float32)}
    create_table(path, main, NROW, values, keywords=keywords or {})
    create_table(path / "DATA_DESCRIPTION", [scalar_column("POLARIZATION_ID", "int")], 2,
                 {"POLARIZATION_ID": np.array([0, 1], np.int32)})
    create_table(path / "POLARIZATION", [array_column("CORR_TYPE", "int", shape=(4,))], 2,
                 {"CORR_TYPE": np.array(CORR_TYPES, np.int32)})
    return path


def test_clearcal_resets_corrected_and_writes_the_unpolarized_unit_model(tmp_path):
    """CORRECTED_DATA = DATA; MODEL_DATA = 1 in the parallel hands and 0 in the cross hands (CASA's model);
    flags and weights untouched."""
    ms = make_ms(tmp_path / "x.ms")
    report = clearcal(ms, workers=1)
    with Table(ms) as table:
        data, corrected, model = (np.asarray(table.getcol(name)) for name in ("DATA", "CORRECTED_DATA", "MODEL_DATA"))
        weight, flag = np.asarray(table.getcol("WEIGHT")), np.asarray(table.getcol("FLAG"))
    assert report["rows"] == NROW and report["model"]
    np.testing.assert_array_equal(corrected, data)
    expected = np.zeros_like(model)
    expected[0::2, :, 0] = expected[0::2, :, 3] = 1            # RR, LL of data description 0 (RL, LR stay 0)
    expected[1::2, :, 0] = expected[1::2, :, 1] = 1            # RR, LL of data description 1
    np.testing.assert_array_equal(model, expected)
    assert (weight == 5.0).all() and not flag.any()


def test_a_virtual_model_is_detected_so_casa_removes_it(tmp_path):
    """CASA keeps a scratch-less model in main-table keywords; its clearcal removes them and the native one does
    not, so such a measurement set must be recognised (and handed to CASA)."""
    assert not has_virtual_model(make_ms(tmp_path / "plain.ms"))
    assert has_virtual_model(make_ms(tmp_path / "virtual.ms", {"definedmodel_field_0": "model_0"}))
