"""Tests of the phase-reference gap flags (:mod:`vlbipy.solvers.phaseref_gaps`).

A synthetic schedule like V589's - two references A and B around every target scan T (``F B T B A T A B T B A T A
F F B T``) - is written as calibrated splits, one per field, without casacore. Antennas lose reference scans in
the ways that matter: one scan whose other reference in the run still has data, a whole run, one hand, one
subband, the run cut short by fringe-finder scans, the end of the observation. The target scans must be flagged
exactly where no reference scan next to them on one side is usable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vlbipy.casacore_format.table import Table
from vlbipy.casacore_format.writer import array_column, create_table, scalar_column
from vlbipy.solvers import phaseref_gaps as pg
from vlbipy.solvers.flagdata import apply_flag_selections, compile_flagdata, read_flag_setup

NANT, NSPW, NCHAN = 4, 2, 4
NAMES = [f"A{i}" for i in range(NANT)]
SCHEDULE = "FBTBATABTBATAFFBT"                     # scan fields in time order: targets at 2, 5, 8, 11, 16
FIELDS = {"F": "FF", "A": "REFA", "B": "REFB", "T": "TGT"}
T0 = 5.0e9
SCAN, GAP, NINT = 100.0, 20.0, 5                   # scan length, slew gap [s], integrations per scan
# Reference data lost, per (scan index in SCHEDULE, antenna) -> (hands, spws) or everything.
LOST = {
    (3, 1): None,                                   # A1 loses B3; A4, in the same run (after T2, before T5), has it
    (6, 2): None, (7, 2): None,                     # A2 loses the whole run A6 B7 between T5 and T8
    (9, 3): ("LL", None), (10, 3): ("LL", None),    # A3 loses LL of the run B9 A10 between T8 and T11
    (12, 0): (None, [1]),                           # A0 loses spw 1 of A12, alone in its run (fringe finders follow)
}


def scans() -> list[dict]:
    out, start = [], T0
    for index, code in enumerate(SCHEDULE):
        out.append({"source": FIELDS[code], "time_start": start, "time_end": start + SCAN, "index": index})
        start += SCAN + GAP
    return out


def _write_split(path: Path, field: str) -> None:
    pairs = [(i, j) for i in range(NANT) for j in range(i + 1, NANT)]
    rows = []
    for scan in scans():
        if scan["source"] != field:
            continue
        for k in range(NINT):
            t = scan["time_start"] + (k + 0.5) * SCAN / NINT
            for spw in range(NSPW):
                for i, j in pairs:
                    rows.append((scan["index"], t, spw, i, j))
    index, time, ddid, ant1, ant2 = (np.array(c) for c in zip(*rows))
    nrow = len(rows)
    flag = np.zeros((nrow, NCHAN, 2), dtype=bool)
    for (scan_index, antenna), lost in LOST.items():
        mine = (index == scan_index) & ((ant1 == antenna) | (ant2 == antenna))
        hands, spws = lost if lost else (None, None)
        if spws is not None:
            mine &= np.isin(ddid, spws)
        columns = [0, 1] if hands is None else [{"RR": 0, "LL": 1}[hands]]
        for c in columns:
            flag[mine, :, c] = True
    create_table(path, [scalar_column("TIME", "double"), scalar_column("ANTENNA1", "int"),
                        scalar_column("ANTENNA2", "int"), scalar_column("FIELD_ID", "int"),
                        scalar_column("SCAN_NUMBER", "int"),
                        scalar_column("DATA_DESC_ID", "int"), array_column("DATA", "complex", shape=(NCHAN, 2)),
                        array_column("FLAG", "boolean", shape=(NCHAN, 2))], nrow,
                 {"TIME": time, "ANTENNA1": ant1.astype(np.int32), "ANTENNA2": ant2.astype(np.int32),
                  "FIELD_ID": np.zeros(nrow, np.int32), "SCAN_NUMBER": (index + 1).astype(np.int32),
                  "DATA_DESC_ID": ddid.astype(np.int32),
                  "DATA": np.ones((nrow, NCHAN, 2), np.complex64), "FLAG": flag},
                 tiled={"DATA": (NCHAN, 2), "FLAG": (NCHAN, 2)})
    create_table(path / "ANTENNA", [scalar_column("NAME", "string"), array_column("POSITION", "double", shape=(3,)),
                                    scalar_column("MOUNT", "string")], NANT,
                 {"NAME": NAMES, "POSITION": np.arange(3.0 * NANT).reshape(NANT, 3) * 1e6, "MOUNT": ["ALT-AZ"] * NANT})
    create_table(path / "FIELD", [scalar_column("NAME", "string"), array_column("PHASE_DIR", "double", shape=(1, 2))],
                 1, {"NAME": [field], "PHASE_DIR": np.array([[[0.1, 0.5]]])})
    create_table(path / "SPECTRAL_WINDOW", [array_column("CHAN_FREQ", "double", shape=(NCHAN,))], NSPW,
                 {"CHAN_FREQ": np.array([8.4e9 + 16e6 * s + 1e6 * np.arange(NCHAN) for s in range(NSPW)])})
    create_table(path / "DATA_DESCRIPTION", [scalar_column("SPECTRAL_WINDOW_ID", "int"),
                                             scalar_column("POLARIZATION_ID", "int")], NSPW,
                 {"SPECTRAL_WINDOW_ID": np.arange(NSPW, dtype=np.int32), "POLARIZATION_ID": np.zeros(NSPW, np.int32)})
    create_table(path / "POLARIZATION", [scalar_column("NUM_CORR", "int"),
                                         array_column("CORR_TYPE", "int", shape=(2,))], 1,
                 {"NUM_CORR": np.array([2], np.int32), "CORR_TYPE": np.array([[5, 8]], np.int32)})


@pytest.fixture
def splits(tmp_path, monkeypatch):
    monkeypatch.setenv("VLBIPY_TABLE_ENGINE", "native")
    out = {}
    for field in ("REFA", "REFB", "TGT"):
        out[field] = tmp_path / f"{field}.ms"
        _write_split(out[field], field)
    return out


def _flagged(report) -> dict:
    """(target scan index, antenna) -> {hand: spws}."""
    starts = {s["time_start"]: s["index"] for s in scans()}
    out: dict = {}
    for cell in report["cells"]:
        out.setdefault((starts[cell["scan_start"]], cell["antenna"]), {})[cell["hand"]] = cell["spws"]
    return out


def test_runs_are_the_reference_scans_between_the_receiver_scans():
    sources = [FIELDS[c] for c in SCHEDULE]
    runs = pg.reference_runs(sources, ["REFA", "REFB"], ["TGT"])
    assert runs[2] == ([1], [3, 4])
    assert runs[5] == ([4, 3], [6, 7])
    # Fringe-finder scans end a run once it has begun: after T11 only A12, before T16 only B15; nothing after T16.
    assert runs[11] == ([10, 9], [12])
    assert runs[16] == ([15], [])


def test_receivers_before_the_first_reference_are_passed_over():
    sources = ["REFA", "CHK", "TGT", "CHK", "REFB", "TGT"]
    runs = pg.reference_runs(sources, ["REFA", "REFB"], ["TGT", "CHK"])
    assert runs[2] == ([0], [4])
    assert runs[5] == ([4], [])                     # the end of the observation: nothing after


def test_one_usable_scan_in_the_run_is_enough_by_default(splits):
    report = pg.find(scans(), splits, {"TGT": ["REFA", "REFB"]})
    flagged = _flagged(report)
    assert (2, "A1") not in flagged and (5, "A1") not in flagged     # B3 lost, A4 in the same run has it
    # A2 lost the run A6 B7: the target scans on both sides of it.
    assert flagged[(5, "A2")] == {"RR": [0, 1], "LL": [0, 1]}
    assert flagged[(8, "A2")] == {"RR": [0, 1], "LL": [0, 1]}
    # A3 lost LL of the run B9 A10: LL only, on both sides.
    assert flagged[(8, "A3")] == {"LL": [0, 1]}
    assert flagged[(11, "A3")] == {"LL": [0, 1]}
    # A0 lost spw 1 of A12, alone in its run after T11: spw 1 of T11, both hands.
    assert flagged[(11, "A0")] == {"RR": [1], "LL": [1]}
    # The last target scan has no reference after it: every antenna.
    assert all(flagged[(16, a)] == {"RR": [0, 1], "LL": [0, 1]} for a in NAMES)
    assert set(flagged) == {(5, "A2"), (8, "A2"), (8, "A3"), (11, "A3"), (11, "A0")} | {(16, a) for a in NAMES}


def test_every_reference_rule_flags_a_target_next_to_any_lost_scan(splits):
    flagged = _flagged(pg.find(scans(), splits, {"TGT": ["REFA", "REFB"]}, require="every"))
    assert flagged[(2, "A1")] == {"RR": [0, 1], "LL": [0, 1]}    # B3 lost: T2 and T5 are next to it
    assert flagged[(5, "A1")] == {"RR": [0, 1], "LL": [0, 1]}


def test_commands_flag_exactly_the_lost_cells_of_the_target(splits, tmp_path):
    report = pg.find(scans(), splits, {"TGT": ["REFA", "REFB"]})
    ms = splits["TGT"]
    setup = read_flag_setup(ms)
    apply_flag_selections(ms, compile_flagdata({"mode": "list", "inpfile": report["commands"]}, setup),
                          setup=setup, workers=1)
    with Table(str(ms)) as table:
        flag = np.asarray(table.getcol("FLAG"))
        time = np.asarray(table.getcol("TIME"))
        a1, a2 = np.asarray(table.getcol("ANTENNA1")), np.asarray(table.getcol("ANTENNA2"))
        spw = np.asarray(table.getcol("DATA_DESC_ID"))
    all_scans = scans()
    index = pg.assign_scans(time, [s["time_start"] for s in all_scans], [s["time_end"] for s in all_scans])
    expected = np.zeros(flag.shape[0:1] + (2,), dtype=bool)
    for (scan, antenna), hands in _flagged(report).items():
        a = NAMES.index(antenna)
        for hand, spws in hands.items():
            rows = (index == scan) & ((a1 == a) | (a2 == a)) & np.isin(spw, spws)
            expected[rows, {"RR": 0, "LL": 1}[hand]] = True
    got = flag.all(axis=1)
    assert np.array_equal(got, expected)
    assert got.any() and not got.all()


def test_assign_scans_keeps_averaged_rows_past_an_edge_in_their_scan():
    starts, ends = np.array([0.0, 120.0]), np.array([100.0, 220.0])
    idx = pg.assign_scans(np.array([-3.0, 50.0, 103.0, 110.0, 118.0, 221.0, 400.0]), starts, ends)
    assert list(idx) == [0, 0, 0, -1, 1, 1, -1]
