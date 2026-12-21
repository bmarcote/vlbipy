"""The casacore table format without casacore (:mod:`vlbipy.casacore_format`) and the native flag versions.

Pure-native round trips run everywhere; where python-casacore, casatools or casatasks are installed the same
tables are cross-checked against them (they are the reference implementation of the format).
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

try:                       # casatools must load before python-casacore (both register the same TaQL functions)
    import casatools  # noqa: F401
except ImportError:
    pass

from vlbipy.casacore_format.aipsio import AipsReader, AipsWriter, TableRef
from vlbipy.casacore_format.table import Table
from vlbipy.casacore_format.tabledat import UnsupportedTable, read_table_dat, serialize_table_dat
from vlbipy.casacore_format.writer import array_column, copy_table, create_table, rewrite_table, scalar_column

NROW = 300


def _values(rng):
    """Values for every kind of column the writer supports (C-order cells)."""
    return {"I": rng.integers(-100, 100, NROW).astype(np.int32), "D": rng.random(NROW),
            "B": rng.random(NROW) < 0.5, "S": ["x" * int(k) for k in rng.integers(0, 20, NROW)],
            "C": (rng.random(NROW) + 1j * rng.random(NROW)).astype(np.complex64),
            "FA": rng.random((NROW, 1, 8)).astype(np.float32), "BA": rng.random((NROW, 3, 5)) < 0.5,
            "V": [None if k % 7 == 0 else rng.random(k % 5 + 1) for k in range(NROW)],
            "SA": np.array([[f"a{k}", "b"] for k in range(NROW)], dtype=object),
            "SV": [np.array(["p", "qq", "rrr"][:k % 3 + 1], dtype=object) for k in range(NROW)],
            "DATA": (rng.standard_normal((NROW, 16, 4)) + 1j * rng.standard_normal((NROW, 16, 4))).astype(np.complex64),
            "FLAG": rng.random((NROW, 16, 4)) < 0.2}


def _columns():
    return [scalar_column("I", "int"), scalar_column("D", "double", keywords={"QuantumUnits": ["s"]}),
            scalar_column("B", "boolean"), scalar_column("S", "string"), scalar_column("C", "complex"),
            array_column("FA", "float", shape=(1, 8)), array_column("BA", "boolean", shape=(3, 5), direct=True),
            array_column("V", "double"), array_column("SA", "string", shape=(2,)), array_column("SV", "string"),
            array_column("DATA", "complex", shape=(16, 4)), array_column("FLAG", "boolean", shape=(16, 4))]


def _same(a, b) -> bool:
    if isinstance(a, dict) and "array" in a:                         # python-casacore's string arrays
        a = np.array(a["array"], dtype=object).reshape(a["shape"])
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "OUS" or b.dtype.kind in "OUS":
        return a.shape == b.shape and all(str(x) == str(y) for x, y in zip(a.reshape(-1), b.reshape(-1)))
    return a.shape == b.shape and np.array_equal(a, b)


@pytest.fixture
def written(tmp_path):
    rng = np.random.default_rng(5)
    values = _values(rng)
    path = create_table(tmp_path / "t.tab", _columns(), NROW, values,
                        keywords={"VisCal": "G Jones", "ANTENNA": TableRef("././ANTENNA")},
                        info=("Calibration", "G Jones"), tiled={"DATA": (16, 4), "FLAG": (16, 4)})
    return path, values


def test_aipsio_round_trips_nested_records():
    record = {"a": 1, "b": 2.5, "s": "text", "arr": np.arange(6, dtype=np.float64).reshape(2, 3),
              "names": ["x", "y"], "empty": [], "sub": {"flag": True, "c": complex(1, 2)},
              "table": TableRef("././SUB")}
    writer = AipsWriter()
    writer.table_record(record)
    reader = AipsReader(writer.getvalue())
    back = reader.table_record()
    assert back["a"] == 1 and back["b"] == 2.5 and back["s"] == "text" and back["names"] == ["x", "y"]
    np.testing.assert_array_equal(back["arr"], record["arr"])
    assert back["empty"] == [] and back["sub"] == {"flag": True, "c": complex(1, 2)}
    assert back["table"] == TableRef("././SUB")
    again = AipsWriter()
    again.table_record(back)
    assert again.getvalue() == writer.getvalue()                      # the remembered description is reused


def test_native_tables_read_back_natively(written):
    path, values = written
    with Table(path) as table:
        assert table.nrows() == NROW
        assert table.info() == {"type": "Calibration", "subType": "G Jones", "readme": ""}
        assert table.getkeywords()["ANTENNA"] == f"Table: {(path / 'ANTENNA').absolute()}"
        assert table.getcolkeywords("D") == {"QuantumUnits": ["s"]}
        for name, expected in values.items():
            got = table.getcol(name)
            if isinstance(expected, list):
                assert all(_same(g, e) for g, e in zip(got, expected)), name
            else:
                assert _same(got, expected), name
        np.testing.assert_array_equal(table.getcolslice("DATA", [2, 1], [9, 3], [3, 2], 10, 20),
                                      values["DATA"][10:30, 2:10:3, 1:4:2])
        np.testing.assert_array_equal(table.getcolslice("DATA", [0, 0], [-1, -1], None, 0, 5), values["DATA"][:5])


def test_table_dat_round_trips_byte_for_byte(written):
    path, _ = written
    raw = (path / "table.dat").read_bytes()
    assert serialize_table_dat(read_table_dat(path)) == raw


def test_in_place_writes_and_added_columns(written):
    path, values = written
    rng = np.random.default_rng(9)
    flag = rng.random((NROW, 16, 4)) < 0.5
    data = values["DATA"][50:80] * 2
    with Table(path, readonly=False) as table:
        table.putcol("FLAG", flag[:100], 0)
        table.putcol("FLAG", flag[100:], 100)
        table.putcol("DATA", data, 50)
        table.putcol("B", np.ones(10, dtype=bool), 7)
        table.add_column_like("CORRECTED_DATA", "DATA")         # tiled template: tiling copied
        table.add_column_like("FA_COPY", "FA")                  # StandardStMan template: new TiledShapeStMan
        table.putcol("CORRECTED_DATA", values["DATA"][:3], 297)
    with Table(path) as table:
        np.testing.assert_array_equal(table.getcol("FLAG"), flag)
        np.testing.assert_array_equal(table.getcol("DATA", 50, 30), data)
        np.testing.assert_array_equal(table.getcol("DATA", 0, 50), values["DATA"][:50])
        assert table.getcol("B", 7, 10).all()
        corrected = table.getcol("CORRECTED_DATA")
        assert corrected.shape == values["DATA"].shape and not corrected[:297].any()
        np.testing.assert_array_equal(corrected[297:], values["DATA"][:3])
        assert table.getcol("FA_COPY").shape == (NROW, 1, 8)


def test_copy_and_rewrite_subtables(written, tmp_path):
    path, values = written
    copy = copy_table(path, tmp_path / "copy.tab")
    rewrite_table(copy, lambda v, n: ({k: (c[::2] if isinstance(c, np.ndarray) else c[::2]) for k, c in v.items()},
                                      (n + 1) // 2))
    with Table(copy) as table:
        assert table.nrows() == NROW // 2
        np.testing.assert_array_equal(table.getcol("I"), values["I"][::2])
        assert table.getcol("S") == values["S"][::2]


def test_casacore_reads_native_tables(written):
    ct = pytest.importorskip("casacore.tables")
    path, values = written
    table = ct.table(str(path), ack=False)
    try:
        assert table.nrows() == NROW
        for name, expected in values.items():
            if isinstance(expected, list):
                got = [table.getcell(name, r) if table.iscelldefined(name, r) else None for r in range(NROW)]
                assert all(_same(g, e) for g, e in zip(got, expected)), name
            else:
                assert _same(table.getcol(name), expected), name
        assert table.info()["subType"] == "G Jones"
    finally:
        table.close()


def test_native_reads_casacore_tables(tmp_path):
    ct = pytest.importorskip("casacore.tables")
    rng = np.random.default_rng(2)
    desc = ct.maketabdesc([ct.makescacoldesc("TIME", 0.0), ct.makescacoldesc("ANT", 0),
                           ct.makescacoldesc("NAME", "x"),
                           ct.makearrcoldesc("DATA", 0j, shape=[8, 2], valuetype="complex"),
                           ct.makearrcoldesc("FLAG", False, shape=[8, 2]),
                           ct.makearrcoldesc("UVW", 0.0, shape=[3])])
    dminfo = {"*1": {"TYPE": "IncrementalStMan", "NAME": "ism", "SPEC": {}, "COLUMNS": ["TIME", "ANT"]},
              "*2": {"TYPE": "TiledShapeStMan", "NAME": "tsm", "SPEC": {"DEFAULTTILESHAPE": np.array([2, 8, 37])},
                     "COLUMNS": ["DATA"]},
              "*3": {"TYPE": "TiledShapeStMan", "NAME": "tflag", "SPEC": {"DEFAULTTILESHAPE": np.array([2, 8, 50])},
                     "COLUMNS": ["FLAG"]}}
    path = tmp_path / "cc.tab"
    table = ct.table(str(path), desc, dminfo=dminfo, nrow=NROW, ack=False)
    time = np.repeat(np.arange(NROW // 10, dtype=np.float64), 10)
    data = (rng.standard_normal((NROW, 8, 2)) + 1j * rng.standard_normal((NROW, 8, 2))).astype(np.complex64)
    flag = rng.random((NROW, 8, 2)) < 0.3
    table.putcol("TIME", time)
    table.putcol("ANT", np.arange(NROW, dtype=np.int32) % 4)
    table.putcol("NAME", [f"n{k}" for k in range(NROW)])
    table.putcol("DATA", data)
    table.putcol("FLAG", flag)
    table.putcol("UVW", rng.random((NROW, 3)))
    uvw = table.getcol("UVW")
    table.close()
    with Table(path) as native:
        np.testing.assert_array_equal(native.getcol("TIME"), time)
        np.testing.assert_array_equal(native.getcol("ANT", 5, 20), np.arange(5, 25) % 4)
        assert native.getcol("NAME", 3, 2) == ["n3", "n4"]
        np.testing.assert_array_equal(native.getcol("DATA", 30, 100), data[30:130])
        np.testing.assert_array_equal(native.getcol("FLAG"), flag)
        np.testing.assert_array_equal(native.getcol("UVW"), uvw)
    with Table(path, readonly=False) as native:
        native.putcol("FLAG", ~flag[60:70], 60)
        native.putcol("DATA", data[:5] * 3, 200)
    table = ct.table(str(path), ack=False)
    np.testing.assert_array_equal(table.getcol("FLAG", 60, 10), ~flag[60:70])
    np.testing.assert_array_equal(table.getcol("FLAG", 0, 60), flag[:60])
    np.testing.assert_array_equal(table.getcol("DATA", 200, 5), data[:5] * 3)
    table.close()


def test_casatools_compatible_tool(written):
    casatools = pytest.importorskip("casatools")
    from vlbipy.casacore_format.compat import table as native_tool
    path, _ = written
    reference, native = casatools.table(), native_tool()
    reference.open(str(path))
    native.open(str(path))
    try:
        for name in ("I", "D", "B", "S", "C", "FA", "BA", "SA", "DATA", "FLAG"):
            a, b = reference.getcol(name), native.getcol(name)
            assert a.shape == b.shape and (a.dtype == b.dtype or a.dtype.kind == b.dtype.kind == "U"), name
            assert np.array_equal(a, b), name
            a, b = reference.getcell(name, 3), native.getcell(name, 3)
            assert np.array_equal(np.asarray(a), np.asarray(b)), name
        assert reference.iscelldefined("V", 0) == native.iscelldefined("V", 0) is False
        assert reference.info() == native.info()
    finally:
        reference.close()
        native.close()


def test_selections_and_rows_like_casatools(written):
    """``query`` with integer comparisons, and reads of scattered rows."""
    casatools = pytest.importorskip("casatools")
    from vlbipy.casacore_format.compat import table as native_tool
    path, values = written
    chosen = int(values["I"][5])
    reference, native = casatools.table(), native_tool()
    reference.open(str(path))
    native.open(str(path))
    try:
        for query in (f"I=={chosen}", f"I!={chosen} && I!=0", "I==1000"):
            a, b = reference.query(query), native.query(query)
            assert a.nrows() == b.nrows() and np.array_equal(a.rownumbers(), b.rownumbers()), query
            for name in ("D", "DATA", "FA") if a.nrows() else ():
                assert np.array_equal(a.getcol(name), b.getcol(name)), (query, name)
            a.close()
            b.close()
    finally:
        reference.close()
        native.close()
    with Table(path) as table:
        for rows in ([3], [0, 1, 2], [0, 90, 91, 299], list(range(1, NROW, 8))):
            np.testing.assert_array_equal(table.getrows("DATA", rows), values["DATA"][rows])


def test_tables_created_through_the_tool_open_in_casatools(tmp_path):
    from vlbipy.casacore_format.compat import table as native_tool
    scalar = {"dataManagerType": "StandardStMan", "dataManagerGroup": "MSMTAB", "option": 5, "maxlen": 0,
              "comment": ""}
    desc = {"TIME": {"valueType": "double", **scalar}, "ANTENNA1": {"valueType": "int", **scalar},
            "CPARAM": {"valueType": "complex", **scalar, "option": 0, "ndim": -1}}
    gains = (np.arange(8) + 1j).reshape(2, 1, 4).astype(np.complex64)

    def write(tool, name):
        tool.create(str(tmp_path / name), desc)
        tool.addrows(4)
        tool.putcol("TIME", np.arange(4.0))
        tool.putcol("CPARAM", gains)
        tool.putkeyword("ParType", "Complex")
        tool.putcolkeyword("TIME", "QuantumUnits", ["s"])
        tool.putcolkeyword("TIME", "MEASINFO", {"Ref": "UTC", "type": "epoch"})
        tool.putinfo({"type": "Calibration", "subType": "G Jones", "readme": ""})
        tool.close()

    def read(tool, name):
        tool.open(str(tmp_path / name))
        found = (tool.nrows(), tool.getcol("TIME").tolist(), tool.getcol("ANTENNA1").tolist(),
                 tool.getcol("CPARAM").tolist(), tool.getkeywords(), tool.getcolkeyword("TIME", "MEASINFO"),
                 list(tool.getcolkeyword("TIME", "QuantumUnits")), tool.info())
        tool.close()
        return found

    write(native_tool(), "native.G")
    found = read(native_tool(), "native.G")
    assert found[0] == 4 and np.array_equal(found[3], gains) and found[4] == {"ParType": "Complex"}
    casatools = pytest.importorskip("casatools")
    write(casatools.table(), "casa.G")
    assert read(casatools.table(), "native.G") == read(casatools.table(), "casa.G") == found


def test_flag_versions_save_restore_delete(written, tmp_path):
    from vlbipy.solvers import flagmanager
    vis = tmp_path / "vis.ms"
    path, values = written
    create_table(vis, [array_column("FLAG", "boolean", shape=(16, 4)), scalar_column("FLAG_ROW", "boolean")], NROW,
                 {"FLAG_ROW": np.zeros(NROW, dtype=bool)}, tiled={"FLAG": (16, 4)})
    with Table(vis, readonly=False) as table:
        table.putcol("FLAG", values["FLAG"])
    flagmanager.flagmanager(vis=str(vis), mode="save", versionname="v1", comment="first")
    with Table(vis, readonly=False) as table:
        table.putcol("FLAG", np.ones((NROW, 16, 4), dtype=bool))
    assert flagmanager.flagmanager(vis=str(vis), mode="list")[0] == {"name": "v1", "comment": "first"}
    flagmanager.flagmanager(vis=str(vis), mode="restore", versionname="v1")
    with Table(vis) as table:
        np.testing.assert_array_equal(table.getcol("FLAG"), values["FLAG"])
    flagmanager.flagmanager(vis=str(vis), mode="save", versionname="v1", comment="again")   # old one renamed
    names = [name for name, _ in flagmanager.list_versions(vis)]
    assert names[-1] == "v1" and names[0].startswith("v1.old.")
    flagmanager.flagmanager(vis=str(vis), mode="delete", versionname="v1")
    assert [name for name, _ in flagmanager.list_versions(vis)] == names[:1]


def test_flag_versions_interoperate_with_casa(tmp_path):
    """CASA restores a version saved natively and the other way round (on a real split Multi-MS, when the
    repository's RSM07 test data are present)."""
    import shutil
    from pathlib import Path

    casatasks = pytest.importorskip("casatasks")
    from vlbipy.solvers import flagmanager
    source = Path(__file__).resolve().parent.parent / "test" / "e2e_daskms" / "calibrated_data" / "RSM07_3C345.ms"
    if not source.is_dir():
        pytest.skip("RSM07 test data not present")
    vis = tmp_path / source.name
    shutil.copytree(source, vis)
    parts = flagmanager._parts(vis)

    def set_flags(value=None):
        for part in parts:
            with Table(part, readonly=False) as table:
                shape = (table.nrows(),) + table.getcol("FLAG", 0, 1).shape[1:]
                table.putcol("FLAG", np.full(shape, value, dtype=bool))

    with Table(vis) as table:
        original = table.getcol("FLAG")
    flagmanager.save_version(vis, "native")
    casatasks.flagmanager(vis=str(vis), mode="save", versionname="casa")
    set_flags(True)
    casatasks.flagmanager(vis=str(vis), mode="restore", versionname="native")      # CASA reads ours
    with Table(vis) as table:
        np.testing.assert_array_equal(table.getcol("FLAG"), original)
    set_flags(False)
    flagmanager.restore_version(vis, "casa")                                       # we read CASA's
    with Table(vis) as table:
        np.testing.assert_array_equal(table.getcol("FLAG"), original)
    assert [n for n, _ in flagmanager.list_versions(vis)] == ["native", "casa"]


def test_tiled_column_without_defined_cells_opens_in_casacore(tmp_path):
    casatools = pytest.importorskip("casatools")
    columns = [scalar_column("TIME", "double"), array_column("DATA", "complex", ndim=2),
               array_column("FLAG_CATEGORY", "boolean", ndim=3)]
    create_table(tmp_path / "t.ms", columns, 3, {"TIME": np.arange(3.0)},
                 tiled={"DATA": (8, 2), "FLAG_CATEGORY": [None] * 3})
    tb = casatools.table()
    tb.open(str(tmp_path / "t.ms"))
    try:
        assert tb.nrows() == 3 and not tb.iscelldefined("FLAG_CATEGORY", 0)
        assert np.asarray(tb.getcol("DATA")).shape == (2, 8, 3)
    finally:
        tb.close()


def test_tiled_header_records_files_and_offsets_beyond_4_gib(tmp_path):
    from vlbipy.casacore_format.tsm import Cube, TiledManager, write_header
    columns = [scalar_column("TIME", "double"), array_column("DATA", "complex", ndim=2)]
    create_table(tmp_path / "t.ms", columns, 3, {"TIME": np.arange(3.0)}, tiled={"DATA": (8, 2)})
    with Table(tmp_path / "t.ms") as table:
        desc = table.coldesc("DATA")
        manager = table._manager(desc.seqnr)
        big_endian = table.dat.big_endian
    # Lengths/offsets past 2 GiB take casacore's 64-bit version-2 records (a 5 GiB EVN part overflowed the uInt).
    files = {1: 5 * 2 ** 30, 2: 1000}
    cubes = [Cube((), (), -1, 0), Cube((2, 8, 3), (2, 8, 3), 1, 0, True), Cube((2, 8, 3), (2, 8, 3), 2, 3 * 2 ** 30)]
    write_header(tmp_path / "t.ms", desc.seqnr, "TiledShapeStMan", [desc], big_endian, 3, cubes, files,
                 desc.dm_group, manager.default_tile_shape, manager.row_map, manager.cube_map, manager.pos_map)
    reread = TiledManager(tmp_path / "t.ms", desc.seqnr, "TiledShapeStMan", [desc], big_endian, 3)
    assert reread.files == files
    assert [cube.offset for cube in reread.cubes] == [0, 0, 3 * 2 ** 30]


def test_release_maps_between_block_writes_keeps_the_table_identical(tmp_path):
    """Writing in blocks with the output flushed and unmapped after each (as the native import does, so written
    pages do not stay mapped and dirty in the worker) gives the same table as one mapped write."""
    rng = np.random.default_rng(3)
    data = (rng.random((NROW, 16, 4)) + 1j * rng.random((NROW, 16, 4))).astype(np.complex64)
    flag = rng.random((NROW, 16, 4)) < 0.3
    columns = [array_column("DATA", "complex", shape=(16, 4)), array_column("FLAG", "boolean", shape=(16, 4))]
    paths = []
    for name, release in (("once.ms", False), ("blocks.ms", True)):
        path = create_table(tmp_path / name, columns, NROW, {}, tiled={"DATA": (16, 4), "FLAG": (16, 4)})
        with Table(path, readonly=False) as table:
            for start in range(0, NROW, 70):
                table.putcol("DATA", data[start:start + 70], start)
                table.putcol("FLAG", flag[start:start + 70], start)
                if release:
                    table.release_maps()
                    assert all(not getattr(m, "_maps", None) for m in table._managers.values())
        paths.append(path)
    for path in paths:
        with Table(path) as table:
            np.testing.assert_array_equal(table.getcol("DATA"), data)
            np.testing.assert_array_equal(table.getcol("FLAG"), flag)
    files = sorted(p.name for p in paths[0].glob("table.f*_TSM*"))
    assert files and files == sorted(p.name for p in paths[1].glob("table.f*_TSM*"))
    for name in files:
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()


def test_columns_are_removed_with_their_files(written):
    path, values = written
    with Table(path, readonly=False) as table:
        table.add_column_like("CORRECTED_DATA", "DATA")
    files = {p.name for p in path.iterdir()}
    with Table(path, readonly=False) as table:
        with pytest.raises(UnsupportedTable):
            table.remove_columns(["CORRECTED_DATA", "I"])              # I shares its storage manager
        assert "CORRECTED_DATA" in table.colnames() and "I" in table.colnames()
        table.remove_columns(["CORRECTED_DATA", "DATA"])
    with Table(path) as table:
        assert "DATA" not in table.colnames() and "CORRECTED_DATA" not in table.colnames()
        assert _same(table.getcol("FLAG"), values["FLAG"]) and _same(table.getcol("I"), values["I"])
        assert not any(key.startswith("Hypercolumn") and "DATA" in value["data"]
                       for key, value in table.dat.private_keywords.items())
    assert {p.name for p in path.iterdir()} < files
    with Table(path, readonly=False) as table:                          # and the name can be used again
        table.add_column_like("CORRECTED_DATA", "FLAG")


def test_casa_opens_a_table_with_removed_columns(written):
    casatools = pytest.importorskip("casatools")
    path, values = written
    with Table(path, readonly=False) as table:
        table.remove_columns(["DATA"])
    tb = casatools.table()
    assert tb.open(str(path), nomodify=False)
    assert "DATA" not in tb.colnames()
    assert np.array_equal(tb.getcol("FLAG").T, values["FLAG"]) and np.array_equal(tb.getcol("I"), values["I"])
    tb.close()


def test_the_table_tool_edits_rows_of_small_tables_natively(tmp_path, monkeypatch):
    """Rows added, removed and copied, strings and arrays of another shape: what the calibration tables need,
    with the subtables left alone and without CASA."""
    from vlbipy.casacore_format import compat

    def no_casa(self, reason=""):
        raise AssertionError(f"went to casatools for {reason}")
    monkeypatch.setattr(compat.table, "_promote_to_casatools", no_casa)
    columns = [scalar_column("ANTENNA1", "int"), scalar_column("NAME", "string"), array_column("GAIN", "complex")]
    gain = np.arange(24, dtype=np.complex64).reshape(4, 3, 2)
    for name in ("a.tab", "b.tab"):
        create_table(tmp_path / name, columns, 4, {"ANTENNA1": np.arange(4, dtype=np.int32),
                                                   "NAME": ["w", "x", "y", "a long station name"], "GAIN": gain},
                     keywords={"ANTENNA": TableRef("././ANTENNA")}, info=("Calibration", "G Jones"))
        create_table(tmp_path / name / "ANTENNA", [scalar_column("NAME", "string")], 1, {"NAME": ["EF"]})
    tb = compat.table()
    tb.open(str(tmp_path / "a.tab"), nomodify=False)
    tb.removerows([1, 3])
    assert tb.nrows() == 2 and list(tb.getcol("NAME")) == ["w", "y"]
    assert np.array_equal(tb.getcol("GAIN").T, gain[[0, 2]])
    tb.putcol("NAME", np.array(["EFFELSBERG", "y"]))
    antennas = compat.table()
    antennas.open(str(tmp_path / "a.tab" / "ANTENNA"), nomodify=False)
    copied = antennas.copy(str(tmp_path / "ANTENNA.copy"), deep=True, valuecopy=True)
    assert list(copied.getcol("NAME")) == ["EF"]
    copied.close()
    antennas.close()
    shutil.rmtree(tmp_path / "ANTENNA.copy")
    tb.copyrows(str(tmp_path / "b.tab"))
    tb.addrows(1)
    assert tb.nrows() == 3 and list(tb.getcol("NAME")) == ["EFFELSBERG", "y", ""]
    tb.close()
    with Table(tmp_path / "b.tab") as table:
        assert table.getcol("NAME") == ["w", "x", "y", "a long station name", "EFFELSBERG", "y"]
        assert np.array_equal(table.getcol("GAIN"), gain[[0, 1, 2, 3, 0, 2]])
        assert table.info()["subType"] == "G Jones"
        with Table(table.subtable("ANTENNA")) as antennas:
            assert antennas.getcol("NAME") == ["EF"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.tab", "b.tab"]


def test_a_column_in_an_incremental_manager_is_written_natively(tmp_path, monkeypatch):
    """FLAG_ROW of a measurement set CASA wrote: its storage manager becomes a StandardStMan at the first write."""
    casatools = pytest.importorskip("casatools")
    from vlbipy.solvers import msio
    monkeypatch.setenv(msio.ENGINE_ENV, "native")
    monkeypatch.setattr(msio, "_compiled_table", None)                    # the casacore library is not called
    tb = casatools.table()
    described = {name: {"valueType": kind, "dataManagerType": manager, "dataManagerGroup": manager, "option": 0,
                        "maxlen": 0, "comment": "", "keywords": {}}
                 for name, kind, manager in (("FLAG_ROW", "boolean", "IncrementalStMan"),
                                             ("TIME", "double", "IncrementalStMan"),
                                             ("STATE", "string", "IncrementalStMan"),
                                             ("SCAN", "int", "StandardStMan"))}
    tb.create(str(tmp_path / "t.tab"), described, nrow=6)
    tb.putcol("FLAG_ROW", np.zeros(6, dtype=bool))
    tb.putcol("SCAN", np.arange(6))
    tb.putcol("TIME", np.repeat([5.0, 7.0], 3))
    tb.putcol("STATE", np.array(["on"] * 4 + ["a longer state"] * 2))
    tb.close()
    with msio.open_table(tmp_path / "t.tab", readonly=False) as table:
        table.putcol("SCAN", np.arange(6, dtype=np.int32) + 10)          # native
        table.putcol("FLAG_ROW", np.ones(3, dtype=bool), 3)
        table.putcol("SCAN", np.full(1, 99, dtype=np.int32), 0)
    with msio.open_table(tmp_path / "t.tab") as table:
        assert table.getcol("FLAG_ROW").tolist() == [False] * 3 + [True] * 3
        assert table.getcol("SCAN").tolist() == [99, 11, 12, 13, 14, 15]
    assert tb.open(str(tmp_path / "t.tab"), nomodify=False)               # and casacore reads and writes the result
    assert tb.getcol("FLAG_ROW").tolist() == [False] * 3 + [True] * 3
    assert tb.getcol("TIME").tolist() == [5.0] * 3 + [7.0] * 3
    assert list(tb.getcol("STATE")) == ["on"] * 4 + ["a longer state"] * 2
    tb.addrows(1)
    tb.putcell("TIME", 6, 9.0)
    tb.close()
    with Table(tmp_path / "t.tab") as table:
        assert table.getcol("TIME").tolist() == [5.0] * 3 + [7.0] * 3 + [9.0]


def test_scattered_rows_of_a_multi_ms_are_written_in_one_call(tmp_path):
    """putrows: rows of both parts, between others that keep their values; a column added to every part."""
    from vlbipy.casacore_format.tabledat import write_concat_dat
    ms = tmp_path / "x.mms"
    (ms / "SUBMSS").mkdir(parents=True)
    for k in range(2):
        create_table(ms / "SUBMSS" / f"{k}.ms", [array_column("DATA", "complex", ndim=2), scalar_column("ROW", "int")],
                     200, {"ROW": np.arange(200, dtype=np.int32) + 200 * k}, tiled={"DATA": (3, 2)})
    write_concat_dat(ms, 400, ["SUBMSS/0.ms", "SUBMSS/1.ms"])
    rows = np.r_[np.arange(5, 260, 4), 390]
    values = (np.arange(rows.size * 6).reshape(rows.size, 3, 2) + 1j).astype(np.complex64)
    with Table(ms, readonly=False) as table:
        table.add_column_like("CORRECTED_DATA", "DATA")
        table.putrows("CORRECTED_DATA", rows, values)
        table.putrows("ROW", rows, -rows.astype(np.int32))
    expected = np.zeros((400, 3, 2), np.complex64)
    expected[rows] = values
    with Table(ms) as table:
        assert np.array_equal(table.getcol("CORRECTED_DATA"), expected)
        assert np.array_equal(table.getrows("CORRECTED_DATA", rows), values)
        assert not np.any(table.getcol("DATA"))
        assert np.array_equal(table.getcol("ROW"), np.where(np.isin(np.arange(400), rows), -1, 1) * np.arange(400))


@pytest.mark.parametrize("maker", ["native", "casa"])
def test_arrays_outside_the_buckets_are_written_in_place(tmp_path, maker):
    """FPARAM, SNR and FLAG of a calibration table: rewritten by the AI Tsys repair, the flaggers, ..."""
    casatools = pytest.importorskip("casatools")
    rng = np.random.default_rng(2)
    nrow, path = 300, tmp_path / "t.tab"
    fparam, flag = rng.random((nrow, 4, 2)).astype(np.float32), rng.random((nrow, 4, 2)) > 0.5
    create_table(path, [array_column("FPARAM", "float"), array_column("FLAG", "boolean"),
                        array_column("NEW", "complex"), scalar_column("ROW", "int")], nrow,
                 {"FPARAM": fparam, "FLAG": flag, "NEW": [None] * nrow, "ROW": np.arange(nrow, dtype=np.int32)})
    tb = casatools.table()
    if maker == "casa":                                              # the same table in casacore's own layout
        tb.open(str(path))
        tb.copy(str(tmp_path / "casa.tab"), deep=True, valuecopy=True).close()
        tb.close()
        path = tmp_path / "casa.tab"
    new = np.arange(7 * 6, dtype=np.float32).reshape(7, 3, 2).astype(np.complex64)
    size = (path / "table.f0i").stat().st_size
    with Table(path, readonly=False) as table:
        table.putcol("FPARAM", fparam[50:250] * 2, 50)
        table.putcol("FLAG", ~flag[:10], 0)
        assert np.array_equal(table.getcol("FPARAM", 50, 200), fparam[50:250] * 2)          # before the flush
    assert (path / "table.f0i").stat().st_size == size                                      # overwritten, not added
    with Table(path, readonly=False) as table:
        table.putcol("NEW", new, 290)                                                       # undefined until now
        table.putcol("FLAG", np.ones((2, 1, 1), dtype=bool), 100)                           # another shape
    fparam[50:250] *= 2
    flag[:10] = ~flag[:10]
    assert tb.open(str(path), nomodify=False)
    assert np.array_equal(tb.getcol("FPARAM").T, fparam)
    assert all(np.array_equal(tb.getcell("FLAG", row).T, flag[row]) for row in (0, 9, 10, 99, 102, 299))
    assert tb.getcell("FLAG", 101).shape == (1, 1) and tb.getcell("FLAG", 101).all()
    assert np.array_equal(tb.getcell("NEW", 296).T, new[6]) and not tb.iscelldefined("NEW", 297)
    tb.putcell("NEW", 298, new[0].T)                                                        # casacore appends after it
    tb.close()
    with Table(path) as table:
        assert np.array_equal(table.getcell("NEW", 298), new[0]) and np.array_equal(table.getcell("NEW", 290), new[0])
        assert np.array_equal(table.getcol("FPARAM"), fparam)
        assert np.array_equal(table.getcol("ROW"), np.arange(nrow))


@pytest.mark.parametrize("big_endian", [False, True])
@pytest.mark.parametrize("dtype_code, cells", [
    ("float", np.arange(40 * 2 * 3, dtype=np.float32).reshape(40, 2, 3)),
    ("complex", (np.arange(40 * 4) + 1j).astype(np.complex64).reshape(40, 4, 1)),
    ("bool", (np.arange(40 * 3 * 5) % 3 == 0).reshape(40, 3, 5)),          # 15 bits: cells not byte multiples
    ("double", np.arange(40, dtype=np.float64))])                          # cells of no axes
def test_indirect_cells_of_one_shape_are_read_and_written_at_once(tmp_path, big_endian, dtype_code, cells):
    """Calibration tables keep CPARAM, FLAG, SNR, ... as indirect arrays: 293 k cells of ES116A's autolevel table
    took 0.9 s a column cell by cell. All at once they must give the same values and the same bytes."""
    from vlbipy.casacore_format.aipsio import dtype_code_of
    from vlbipy.casacore_format.arrayfile import ArrayFile, ArrayFileWriter
    code = dtype_code_of(cells.dtype)
    one, many = ArrayFileWriter(big_endian), ArrayFileWriter(big_endian)
    one.append(np.zeros(3, dtype=np.int32), dtype_code_of(np.dtype(np.int32)))     # 12 data bytes: next is padded
    many.append(np.zeros(3, dtype=np.int32), dtype_code_of(np.dtype(np.int32)))
    singles = [one.append(cell, code) for cell in cells]
    offsets = many.append_many(cells, code)
    assert list(offsets) == singles and one.getvalue() == many.getvalue()
    path = tmp_path / "table.f0i"
    path.write_bytes(many.getvalue())
    arrays = ArrayFile(path, big_endian)
    stacked = arrays.read_many(offsets, code)
    assert stacked.dtype.isnative and np.array_equal(stacked, cells)
    assert np.array_equal(stacked, np.stack([arrays.read(int(o), code) for o in offsets]))
    assert np.array_equal(arrays.read_many(offsets[::-3], code), cells[::-3])         # gathered, not strided
    writable = ArrayFile(path, big_endian, writable=True)
    changed = ~cells[5:9] if cells.dtype == bool else cells[5:9] * 3
    assert writable.write_many(offsets[5:9], code, changed)
    writable.flush()
    expected = cells.copy()
    expected[5:9] = changed
    assert np.array_equal(ArrayFile(path, big_endian).read_many(offsets, code), expected)


def test_indirect_cells_fall_back_to_one_by_one(tmp_path):
    """Undefined cells, cells of other shapes, strings and arrays two cells share are left to the per-cell code."""
    from vlbipy.casacore_format.aipsio import TP_STRING, dtype_code_of
    from vlbipy.casacore_format.arrayfile import ArrayFile, ArrayFileWriter
    code = dtype_code_of(np.dtype(np.float32))
    writer = ArrayFileWriter(False)
    a, b = writer.append(np.ones((2, 2), np.float32), code), writer.append(np.ones((3, 2), np.float32), code)
    c = writer.append(np.ones((2, 2), np.float32), code)
    path = tmp_path / "table.f0i"
    path.write_bytes(writer.getvalue())
    arrays = ArrayFile(path, False, writable=True)
    assert arrays.read_many([a, b], code) is None and arrays.read_many([a, 0], code) is None
    assert arrays.read_many([a, c], TP_STRING) is None
    assert not arrays.write_many([a, c], code, np.zeros((2, 3, 2), np.float32))         # another shape
    arrays.data[c:c + 4] = (2).to_bytes(4, "little")                                   # shared by two cells
    assert not arrays.write_many([a, c], code, np.zeros((2, 2, 2), np.float32))
    assert np.array_equal(arrays.read(a, code), np.ones((2, 2)))                        # nothing was changed


def _weights_table(path, *, repeat_weight: bool = True):
    """A table with WEIGHT, SIGMA (nrow, 4) and tiled spectra (nrow, 8, 4); SIGMA_SPECTRUM repeats SIGMA in every
    channel, WEIGHT_SPECTRUM repeats WEIGHT when ``repeat_weight``."""
    rng = np.random.default_rng(9)
    nrow = 120
    weight = rng.uniform(1, 5, (nrow, 4)).astype(np.float32)
    sigma = (1 / np.sqrt(weight)).astype(np.float32)
    spectrum = np.repeat(weight[:, None, :], 8, axis=1)
    if not repeat_weight:
        spectrum[7, 3, 1] *= 2
    values = {"WEIGHT": weight, "SIGMA": sigma, "WEIGHT_SPECTRUM": spectrum,
              "SIGMA_SPECTRUM": np.repeat(sigma[:, None, :], 8, axis=1), "ROW": np.arange(nrow, dtype=np.int32)}
    create_table(path, [array_column("WEIGHT", "float", shape=(4,)), array_column("SIGMA", "float", shape=(4,)),
                        array_column("WEIGHT_SPECTRUM", "float", shape=(8, 4)),
                        array_column("SIGMA_SPECTRUM", "float", shape=(8, 4)), scalar_column("ROW", "int")],
                 nrow, values, tiled={"WEIGHT_SPECTRUM": (8, 4), "SIGMA_SPECTRUM": (8, 4)})
    return values


def test_recorded_spectra_are_read_from_the_per_row_weights(tmp_path):
    """The reweighted ES116A rows hold WEIGHT and SIGMA in every channel: read from them, the spectra are the same
    values for a hundredth of the bytes; a write of the weights through a handle, by casacore or by anything that
    changes their files ends it."""
    import os
    from vlbipy.casacore_format import flatspectra
    path = tmp_path / "w.tab"
    values = _weights_table(path)
    flatspectra.mark(path, ["WEIGHT_SPECTRUM", "SIGMA_SPECTRUM", "DATA"])
    with Table(path) as table:
        assert flatspectra.flat_spectra(table) == {"WEIGHT_SPECTRUM", "SIGMA_SPECTRUM"}
        for name in ("WEIGHT_SPECTRUM", "SIGMA_SPECTRUM"):
            read = table.getcol(name, 5, 100)
            assert read.flags.writeable and read.dtype == np.float32 and np.array_equal(read, values[name][5:105])
            assert np.array_equal(table.getcolslice(name, [1, 0], [6, -1], [2, 3], 3, 50), values[name][3:53, 1:7:2, ::3])
        manager = table._manager(table.dat.column("WEIGHT_SPECTRUM").seqnr)
        manager.read = None                                          # the spectra were not read from their files
        table.getcol("WEIGHT_SPECTRUM", 0, 10)
    with Table(path, readonly=False) as table:
        table.getcol("SIGMA_SPECTRUM", 0, 1)
        table.putcol("WEIGHT", values["WEIGHT"][10:20] * 2, 10)              # WEIGHT_SPECTRUM no longer repeats it
        assert not (path / flatspectra.MARKER).exists()
        assert np.array_equal(table.getcol("WEIGHT_SPECTRUM", 0, 30), values["WEIGHT_SPECTRUM"][:30])   # from disk
        assert np.array_equal(table.getcol("SIGMA_SPECTRUM", 40, 10), values["SIGMA_SPECTRUM"][40:50])
    with Table(path) as table:
        assert flatspectra.flat_spectra(table) == frozenset()
    flatspectra.mark(path, ["SIGMA_SPECTRUM"])
    sigma_file = path / f"table.f{Table(path).dat.column('SIGMA').seqnr}"
    with Table(path) as table:
        assert flatspectra.flat_spectra(table) == {"SIGMA_SPECTRUM"}
    os.utime(sigma_file, ns=(0, os.stat(sigma_file).st_mtime_ns + 1))         # changed by another program
    with Table(path) as table:
        assert flatspectra.flat_spectra(table) == frozenset()
        assert np.array_equal(table.getcol("SIGMA_SPECTRUM"), values["SIGMA_SPECTRUM"])
    flatspectra.mark(path, [])
    assert not (path / flatspectra.MARKER).exists()


def test_spectra_repeat_only_when_every_channel_holds_the_per_row_value():
    from vlbipy.casacore_format.flatspectra import repeats
    weight = np.arange(12, dtype=np.float32).reshape(3, 4)
    spectrum = np.repeat(weight[:, None, :], 5, axis=1)
    assert repeats(spectrum, weight)
    spectrum[2, 4, 0] = np.nextafter(spectrum[2, 4, 0], np.float32(100))          # the last bit
    assert not repeats(spectrum, weight) and not repeats(spectrum[:, :, :2], weight)
    assert not repeats(np.full((3, 5, 4), np.nan, np.float32), np.full((3, 4), np.nan, np.float32))
