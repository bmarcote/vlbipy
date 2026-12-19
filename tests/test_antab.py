"""Tsys and gain curves of an .antab loaded into an imported measurement set (:mod:`vlbipy.solvers.antab`)."""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pytest

try:                       # casatools must load before python-casacore (both register the same TaQL functions)
    import casatools  # noqa: F401
except ImportError:
    pass

from test_emerlin_solve import DT, NTIME, T0, make_ms

from vlbipy.casacore_format.table import Table
from vlbipy.casacore_format.tabledat import write_concat_dat
from vlbipy.solvers import antab

DAY = 86400.0


def _stamp(seconds: float, offset: float = 0.0) -> str:
    """``ddd hh:mm:ss`` of an MJD in seconds."""
    when = dt.datetime(1858, 11, 17) + dt.timedelta(seconds=seconds + offset)
    return when.strftime("%j %H:%M:%S")


def _write_antab(path, *, start=T0, ft="FT = 2.5") -> str:
    path.write_text(f"""! a comment
GAIN A0 ELEV DPFU = 0.1, 0.2 POLY = 1.0, 0.001, -2.0e-5 /
TSYS A0
{ft}
TIMEOFF = 0
INDEX = 'R1', 'L1'
/
{_stamp(start, 2)} 40.0 50.0
! 001 00:00:00 1.0 1.0
{_stamp(start, 4)} 999.9 60.0
{_stamp(start, -3600)} 70.0 70.0
/
GAIN A1 ALTAZ DPFU = 0.3 POLY = 1.0 /
TSYS A1 FT = 1.0 INDEX = 'L1', 'R1|R2' /
{_stamp(start, 2)} 30.0 -1.0 /
GAIN XX ELEV DPFU = 1, 1 POLY = 1 /
TSYS XX FT = 1 INDEX = 'R1' /
{_stamp(start, 2)} 10.0
/
""")
    return str(path)


def _multi_ms(path, tmp_path):
    """A Multi-MS of two parts whose second part and top level link to the subtables of the first."""
    parts = [path / "SUBMSS" / f"{path.name}.{k:04d}.ms" for k in range(2)]
    parts[0].parent.mkdir(parents=True)
    for part in parts:
        make_ms(part)
    import shutil
    for sub in [p.name for p in parts[0].iterdir() if p.is_dir()]:
        shutil.rmtree(parts[1] / sub)
        (parts[1] / sub).symlink_to(f"../{parts[0].name}/{sub}")
        (path / sub).symlink_to(f"SUBMSS/{parts[0].name}/{sub}")
    write_concat_dat(path, 2 * Table(parts[0]).nrows(), [f"SUBMSS/{part.name}" for part in parts])
    return path


def test_ft_multiplies_the_measurements_and_nothing_else(tmp_path):
    groups, gains = antab.read_antab(_write_antab(tmp_path / "x.antab"))
    assert [(g["antenna"], g["ft"]) for g in groups] == [("A0", 2.5), ("A1", 1.0), ("XX", 1.0)]
    rows, report = antab.tsys_rows(groups, ["A0", "A1", "A2"], 1, T0, T0 + NTIME * DT)
    assert report["ft"] == {"A0": 2.5} and report["unknown"] == ["XX"] and report["outside"] == 1
    assert report["antennas"] == ["A0", "A1"]
    np.testing.assert_allclose(rows["TSYS"], [[100.0, 125.0], [-999.9, 150.0], [-1.0, 30.0]])
    np.testing.assert_allclose(rows["TIME"] - T0, [2, 4, 2])
    assert [(g["antenna"], g["dpfu"], g["type"]) for g in gains[:2]] == [
        ("A0", [0.1, 0.2], "POWER(EL)"), ("A1", [0.3, 0.3], "POWER(ZA)")]


def test_the_rows_are_those_of_the_fitsidi_route(tmp_path):
    """casavlbitools' converter (whose FT handling the CASA backend relies on) gives the same Tsys."""
    from types import SimpleNamespace

    from vlbipy.casavlbitools import fitsidi as cvt, key
    path = _write_antab(tmp_path / "x.antab")
    unix = T0 - 40587 * DAY
    idi = SimpleNamespace(reftime=unix - unix % DAY, antenna_map={"A0": 0, "A1": 1}, n_band=1,
                          find_source=lambda t: 1 if 0 <= t - unix <= NTIME * DT else -1)
    data, pols = cvt.TSysTable(), []
    with open(path) as lines:
        from io import StringIO
        header = ""
        for line in lines:
            if line.startswith("!"):
                continue
            header += line
            if line.strip().endswith("/"):
                group, header = key.read_keyfile(StringIO(header)), ""
                if group[0][0][0] == "TSYS":
                    cvt.process_values(lines, group, pols, idi, data)
    rows, _ = antab.tsys_rows(antab.read_antab(path)[0], ["A0", "A1"], 1, T0, T0 + NTIME * DT)
    expected = np.stack([np.ravel(data.tsys_1), np.ravel(data.tsys_2)], axis=1)
    np.testing.assert_allclose(rows["TSYS"], expected, rtol=1e-6)
    np.testing.assert_allclose(rows["TIME"], np.array(data.time) * DAY + idi.reftime + 40587 * DAY, atol=1e-4)


def test_an_observation_over_new_year_keeps_the_second_day(tmp_path):
    evening = (dt.date(2023, 12, 31).toordinal() - dt.date(1858, 11, 17).toordinal()) * DAY + 82800.0    # 23:00
    groups, _ = antab.read_antab(_write_antab(tmp_path / "x.antab", start=evening + 7200.0))               # 1 Jan 01:00
    rows, report = antab.tsys_rows(groups, ["A0"], 1, evening, evening + 4 * 3600.0)
    np.testing.assert_allclose(rows["TIME"] - evening, [7202, 7204, 3600])
    assert report["outside"] == 0


@pytest.mark.parametrize("multi", [True, False])
def test_load_antab_writes_the_subtables_in_place(tmp_path, multi):
    ms = _multi_ms(tmp_path / "sim.mms", tmp_path) if multi else make_ms(tmp_path / "sim.ms")
    parts = sorted((ms / "SUBMSS").glob("*.ms")) if multi else [ms]
    before = [np.asarray(Table(part).getcol("DATA")) for part in parts]
    path = _write_antab(tmp_path / "sim.antab")
    report = antab.load_antab(ms, path)
    assert report["written"] == ["SYSCAL", "GAIN_CURVE"]
    assert report["without_tsys"] == ["A2", "A3"] and report["without_gain"] == ["A2", "A3"]
    for folder in {ms, *parts}:
        assert (folder / "SYSCAL" / "table.dat").is_file() and (folder / "GAIN_CURVE" / "table.dat").is_file()
        assert (folder / "SYSCAL").is_symlink() == (folder != parts[0])
    for part, data in zip(parts, before):
        with Table(part) as table:
            assert {"ANTENNA", "SYSCAL", "GAIN_CURVE"} <= set(table.getkeywords())
            assert table.subtable("SYSCAL") == part / "SYSCAL"
            np.testing.assert_array_equal(table.getcol("DATA"), data)
    assert not list(tmp_path.rglob(".*.partial"))
    with Table(ms / "SYSCAL") as table:
        np.testing.assert_allclose(table.getcol("TSYS"), [[100.0, 125.0], [-999.9, 150.0], [-1.0, 30.0]])
    # again: replaces (not appends); with replace=False only a missing table is written
    _write_antab(tmp_path / "sim.antab", ft="FT = 1")
    assert antab.load_antab(ms, path, replace=False)["written"] == []
    antab.load_antab(ms, path)
    with Table(ms / "SYSCAL") as table:
        np.testing.assert_allclose(table.getcol("TSYS"), [[40.0, 50.0], [-999.9, 60.0], [-1.0, 30.0]])
    tools = pytest.importorskip("casatools")
    tool = tools.table()
    tool.open(os.path.join(str(ms), "SYSCAL"))
    assert tool.getcol("TSYS").shape == (2, 3)
    tool.close()
    tool.open(str(ms))
    assert tool.getkeyword("SYSCAL").endswith("SYSCAL") and tool.nrows() == sum(len(d) for d in before)
    tool.close()


def test_a_file_without_tsys_leaves_the_measurement_set_alone(tmp_path):
    ms = make_ms(tmp_path / "sim.ms")
    (tmp_path / "x.antab").write_text("GAIN A0 ELEV DPFU = 1, 1 POLY = 1 /\n")
    with pytest.raises(ValueError, match="no Tsys"):
        antab.load_antab(ms, tmp_path / "x.antab")
    assert not (ms / "SYSCAL").exists() and not (ms / "GAIN_CURVE").exists()


def test_the_dask_ms_backend_loads_a_missing_antab_at_the_a_priori_step(tmp_path):
    """No re-import: the calibration step finds SYSCAL empty and fills it from the .antab on disk."""
    from vlbipy.backends.dask_ms import DaskMsBackend
    from vlbipy.errors import BackendError
    backend = DaskMsBackend(str(tmp_path))
    backend.register_ms("sim", make_ms(tmp_path / "sim.ms"))
    with pytest.raises(BackendError, match="no new import is needed"):
        backend.calibrate._verify_apriori_inputs("sim")
    report = backend.calibrate._verify_apriori_inputs("sim", antab=_write_antab(tmp_path / "sim.antab"))
    assert report["has_tsys"] and report["has_gc"] and report["antennas_with_tsys"] == ["A0", "A1"]
