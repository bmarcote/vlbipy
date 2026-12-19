"""The e-MERLIN flux-calibrator solve on data a phase-referencing chain leaves rough: noise measured through an
uncorrected delay, stretches an outstation spent off source, and the delay solved before the gains."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vlbipy.casacore_format.aipsio import TableRef
from vlbipy.casacore_format.writer import array_column, columns_from_desc, create_table, scalar_column
from vlbipy.models import CalTable
from vlbipy.solvers.gaincurve import SUBTABLE_DESCS

NANT, NCHAN, NCORR, NTIME, DT = 4, 32, 4, 120, 2.0
T0, SIGMA, ARRIVAL = 5.0e9, 0.1, 100.0        # A1 is off source for the first ARRIVAL seconds
CHAN_FREQ = 1.6e9 + 1e6 * np.arange(NCHAN)
DELAY = np.array([0.0, 31e-9, -12e-9, 5e-9])  # 31 ns: one turn of phase across the 32-MHz subband
SIGNAL = np.array([1.0, 1.0, 1.0, 0.1])       # A3 sees the source at a tenth: its baselines are weak throughout


def visibilities(rng: np.random.Generator) -> tuple:
    """Rows (time, i<j) of the four antennas: the source times each pair's delay phase, plus noise of SIGMA."""
    rows = [(k, i, j) for k in range(NTIME) for i in range(NANT) for j in range(i + 1, NANT)]
    step, ant1, ant2 = (np.array(column) for column in zip(*rows))
    time = T0 + DT * step
    on = np.ones((step.size, NANT))
    on[:, 1] = np.where(time - T0 < ARRIVAL, 0.0, 1.0)
    amplitude = SIGNAL[ant1] * SIGNAL[ant2] * on[np.arange(step.size), ant1] * on[np.arange(step.size), ant2]
    phase = 2 * np.pi * (DELAY[ant1] - DELAY[ant2])[:, None] * CHAN_FREQ[None, :]
    source = amplitude[:, None] * np.exp(1j * phase)
    noise = SIGMA * (rng.standard_normal((step.size, NCHAN, NCORR)) + 1j * rng.standard_normal((step.size, NCHAN,
                                                                                                   NCORR)))
    data = (source[:, :, None] + noise).astype(np.complex64)
    data[:, :, 1:3] = noise[:, :, 1:3]
    return time, ant1, ant2, data


def make_ms(path: Path, *, seed: int = 3) -> Path:
    """One scan of field CAL, one 32-channel subband, 2-s integrations; SIGMA is 1, not the noise in the data."""
    time, ant1, ant2, data = visibilities(np.random.default_rng(seed))
    nrow = time.size
    main = [scalar_column(name, kind) for name, kind in (
        ("TIME", "double"), ("TIME_CENTROID", "double"), ("INTERVAL", "double"), ("EXPOSURE", "double"),
        ("ANTENNA1", "int"), ("ANTENNA2", "int"), ("FIELD_ID", "int"), ("SCAN_NUMBER", "int"),
        ("DATA_DESC_ID", "int"), ("OBSERVATION_ID", "int"), ("ARRAY_ID", "int"), ("FLAG_ROW", "boolean"))]
    main += [array_column("SIGMA", "float", shape=(NCORR,)), array_column("WEIGHT", "float", shape=(NCORR,)),
             array_column("UVW", "double", shape=(3,))]
    cube = (NCHAN, NCORR)
    main += [array_column(name, kind, shape=cube) for name, kind in (("DATA", "complex"), ("FLAG", "boolean"))]
    zeros = np.zeros(nrow, np.int32)
    values = {"TIME": time, "TIME_CENTROID": time, "INTERVAL": np.full(nrow, DT), "EXPOSURE": np.full(nrow, DT),
              "ANTENNA1": ant1.astype(np.int32), "ANTENNA2": ant2.astype(np.int32), "FIELD_ID": zeros,
              "SCAN_NUMBER": zeros + 1, "DATA_DESC_ID": zeros, "OBSERVATION_ID": zeros, "ARRAY_ID": zeros,
              "FLAG_ROW": np.zeros(nrow, bool), "SIGMA": np.ones((nrow, NCORR), np.float32),
              "WEIGHT": np.ones((nrow, NCORR), np.float32), "UVW": np.zeros((nrow, 3)),
              "DATA": data, "FLAG": np.zeros(data.shape, bool)}
    names = ("ANTENNA", "FIELD", "OBSERVATION", "SPECTRAL_WINDOW", "DATA_DESCRIPTION", "POLARIZATION")
    create_table(path, main, nrow, values, keywords={name: TableRef(f"././{name}") for name in names},
                 tiled={name: cube for name in ("DATA", "FLAG")})
    antennas = [f"A{i}" for i in range(NANT)]
    create_table(path / "ANTENNA", columns_from_desc(SUBTABLE_DESCS["ANTENNA"]), NANT, {
        "OFFSET": np.zeros((NANT, 3)), "POSITION": np.ones((NANT, 3)), "TYPE": ["GROUND-BASED"] * NANT,
        "DISH_DIAMETER": np.full(NANT, 25.0), "FLAG_ROW": np.zeros(NANT, bool), "MOUNT": ["ALT-AZ"] * NANT,
        "NAME": antennas, "STATION": antennas})
    create_table(path / "FIELD", columns_from_desc(SUBTABLE_DESCS["FIELD"]), 1, {
        "DELAY_DIR": [np.zeros((1, 2))], "PHASE_DIR": [np.zeros((1, 2))], "REFERENCE_DIR": [np.zeros((1, 2))],
        "CODE": [""], "FLAG_ROW": np.zeros(1, bool), "NAME": ["CAL"], "NUM_POLY": np.zeros(1, np.int32),
        "SOURCE_ID": np.zeros(1, np.int32), "TIME": np.array([T0])})
    create_table(path / "OBSERVATION", columns_from_desc(SUBTABLE_DESCS["OBSERVATION"]), 1, {
        "TIME_RANGE": np.array([[T0, T0 + NTIME * DT]]), "LOG": [np.array([""], dtype=object)],
        "SCHEDULE": [np.array([""], dtype=object)], "FLAG_ROW": np.zeros(1, bool), "OBSERVER": ["me"],
        "PROJECT": ["SIM"], "RELEASE_DATE": np.zeros(1), "SCHEDULE_TYPE": [""], "TELESCOPE_NAME": ["EVN"]})
    width = np.full((1, NCHAN), 1e6)
    create_table(path / "SPECTRAL_WINDOW", columns_from_desc(SUBTABLE_DESCS["SPECTRAL_WINDOW"]), 1, {
        "MEAS_FREQ_REF": np.full(1, 5, np.int32), "CHAN_FREQ": CHAN_FREQ[None, :], "REF_FREQUENCY": CHAN_FREQ[:1],
        "CHAN_WIDTH": width, "EFFECTIVE_BW": width, "RESOLUTION": width, "FLAG_ROW": np.zeros(1, bool),
        "FREQ_GROUP": np.zeros(1, np.int32), "FREQ_GROUP_NAME": [""], "IF_CONV_CHAIN": np.zeros(1, np.int32),
        "NAME": ["IF0"], "NET_SIDEBAND": np.ones(1, np.int32), "NUM_CHAN": np.full(1, NCHAN, np.int32),
        "TOTAL_BANDWIDTH": np.full(1, NCHAN * 1e6)})
    create_table(path / "DATA_DESCRIPTION", [scalar_column("SPECTRAL_WINDOW_ID", "int"),
                                             scalar_column("POLARIZATION_ID", "int")], 1,
                 {"SPECTRAL_WINDOW_ID": np.zeros(1, np.int32), "POLARIZATION_ID": np.zeros(1, np.int32)})
    create_table(path / "POLARIZATION", [scalar_column("NUM_CORR", "int"),
                                         array_column("CORR_TYPE", "int", shape=(NCORR,))], 1,
                 {"NUM_CORR": np.array([NCORR], np.int32), "CORR_TYPE": np.array([[5, 6, 7, 8]], np.int32)})
    return path


@pytest.fixture
def native_engine(monkeypatch):
    """Read the synthetic tables with the native engine."""
    monkeypatch.setenv("VLBIPY_TABLE_ENGINE", "native")


def test_statwt_weights_a_bright_source_with_an_uncorrected_delay_by_its_noise(tmp_path):
    """statwt over the synthetic scan: every row of a baseline with the source - a turn of phase across the band
    or not - gets the weight of the noise in it (1/0.1**2); the classic scatter gives those rows a fraction."""
    from vlbipy.solvers.statwt import statwt
    from vlbipy.casacore_format.table import Table
    ms = make_ms(tmp_path / "noise.ms")
    report = statwt(ms, column="DATA", workers=1)
    assert report["estimator"] == "differences"
    with Table(ms) as table:
        weight = np.asarray(table.getcol("WEIGHT"))
        a1, a2 = np.asarray(table.getcol("ANTENNA1")), np.asarray(table.getcol("ANTENNA2"))
    bright = (a1 == 0) & (a2 == 2)                          # 12 ns apart: a third of a turn across the band
    assert np.median(weight[bright][:, [0, 3]]) == pytest.approx(1 / SIGMA ** 2, rel=0.1)
    classic = make_ms(tmp_path / "classic.ms")
    statwt(classic, column="DATA", workers=1, estimator="classic")
    with Table(classic) as table:
        assert np.median(np.asarray(table.getcol("WEIGHT"))[bright][:, [0, 3]]) < 0.2 / SIGMA ** 2


def test_the_stretches_an_antenna_spent_off_source_are_found_and_flagged(tmp_path, native_engine):
    """A1 arrives after 100 s: its baselines carry noise until then and are flagged for exactly that long; A0-A2
    keeps everything, and A3's baselines, weak throughout, are never judged noise."""
    from vlbipy.solvers.flagdata import apply_flag_selections, compile_flagdata, read_flag_setup
    from vlbipy.solvers.fluxcheck import no_signal_stretches
    ms = make_ms(tmp_path / "sim.ms")
    found = no_signal_stretches(ms, "CAL", ["A0", "A1", "A2", "A3"])
    assert found["judged"] == 6
    assert set(found["baselines"]) == {"A0-A1", "A1-A2"}
    assert all(seconds == pytest.approx(ARRIVAL) for seconds in found["baselines"].values())
    assert found["antennas"] == {"A0": pytest.approx(ARRIVAL), "A1": pytest.approx(ARRIVAL),
                                 "A2": pytest.approx(ARRIVAL)}
    setup = read_flag_setup(ms)
    apply_flag_selections(ms, compile_flagdata({"mode": "list", "inpfile": found["commands"]}, setup), setup=setup,
                          workers=1)
    from vlbipy.casacore_format.table import Table
    with Table(ms) as table:
        flag = np.asarray(table.getcol("FLAG")).any(axis=(1, 2))
        time, ant1, ant2 = (np.asarray(table.getcol(name)) for name in ("TIME", "ANTENNA1", "ANTENNA2"))
    noise = ((ant1 == 1) | (ant2 == 1)) & (ant1 != 3) & (ant2 != 3) & (time - T0 < ARRIVAL)
    assert np.array_equal(flag, noise)
    assert no_signal_stretches(ms, "CAL", ["A0", "A1", "A2"])["commands"] == []   # nothing left to find
    assert no_signal_stretches(ms, "ELSEWHERE", ["A0", "A1"])["judged"] == 0


def _ops(monkeypatch, tmp_path):
    """CasaCalibrationOps with its tasks recorded; each creates the table it was asked for."""
    from vlbipy.backends.casa import CasaCalibrationOps
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = SimpleNamespace(ms_path=lambda code: tmp_path / "X.ms", caldir=lambda: tmp_path)
    calls = []
    monkeypatch.setattr(ops, "_set_model_column", lambda ms, field, model: calls.append(("model", field)))
    monkeypatch.setattr(ops, "_prior_callib", lambda code, tables, path, field="", callib=False:
                        {"gaintable": [t.path if isinstance(t, CalTable) else t for t in tables or []]})

    def task(kind):
        def run(params):
            calls.append((kind, dict(params)))
            Path(params["caltable"]).mkdir()
        return run

    monkeypatch.setattr(ops, "_run_gaincal_task", task("gaincal"))
    monkeypatch.setattr(ops, "_run_fringefit_task", task("fringefit"))
    monkeypatch.setattr(ops, "_complete_emerlin_table",
                        lambda path, solved: {"spws": {0}, "factors": {"DA": {"0": [1.1, 1.2]}}, "filled": {}})
    return ops, calls


def test_the_gains_are_solved_on_the_fringe_solutions_of_the_chain(tmp_path, monkeypatch):
    """No fringe fit of its own: the calibrator's delays and rates come with the chain (the fringe fit solves every
    calibrator); phases on every integration, then amplitudes on top of them. The phase table is deleted: only the
    amplitudes reach other sources."""
    ops, calls = _ops(monkeypatch, tmp_path)
    table = ops.emerlin_scale("X", "3C286", ["DA", "KN"], "JB", model="m.tt0", gaintable=["a.tsys", "mbd@3C286"],
                              nspw=1)
    assert [kind for kind, _ in calls] == ["model", "gaincal", "gaincal"]
    phase, amplitude = (params for _, params in calls[1:])
    assert phase["calmode"] == "p" and phase["solint"] == "int" and phase["gaintable"] == ["a.tsys", "mbd@3C286"]
    assert phase["field"] == "3C286" and phase["antenna"] == "DA,KN,JB&"
    assert amplitude["calmode"] == "a" and amplitude["gaintable"] == ["a.tsys", "mbd@3C286", phase["caltable"]]
    assert not Path(phase["caltable"]).exists()
    assert table.cal_type == "emgain" and Path(table.path).exists()


def _namespace(calls, *, files: bool = True):
    from vlbipy.namespaces import CalibrateNamespace
    namespace = object.__new__(CalibrateNamespace)
    namespace._obs = SimpleNamespace(project_code="X", _backend=SimpleNamespace(
        requires_data_files=files, ms_path=lambda code: Path("X.ms"),
        tasks=SimpleNamespace(flagdata=lambda **kwargs: calls.append(kwargs))))
    return namespace


@pytest.mark.parametrize("found", [["field='3C286' antenna='DA&KN' spw='7' timerange='a~b'"], []])
def test_the_step_flags_what_it_finds_before_it_counts_the_data(monkeypatch, found):
    """Only the subbands with e-MERLIN data are read, and the commands found are applied as they are."""
    from vlbipy.solvers import fluxcheck
    calls, asked = [], {}
    monkeypatch.setattr(fluxcheck, "coverage", lambda ms, field, members: {"spws": {8: 10, 7: 5, 0: 0}})
    monkeypatch.setattr(fluxcheck, "no_signal_stretches", lambda ms, field, members, spws=None: asked.update(
        field=field, members=members, spws=spws) or {"commands": found, "antennas": {"DA": 350.0}, "judged": 4})
    report = _namespace(calls)._flag_without_signal("3C286", ["DA", "KN", "JB"])
    assert asked == {"field": "3C286", "members": ["DA", "KN", "JB"], "spws": [7, 8]}
    assert report["commands"] == found
    assert calls == ([{"vis": "X.ms", "mode": "list", "inpfile": found, "flagbackup": False, "action": "apply"}]
                     if found else [])
    assert _namespace(calls, files=False)._flag_without_signal("3C286", ["DA", "JB"]) == {}


@pytest.mark.parametrize("types, expected", [([5, 6, 7, 8], [True, False, False, True]), ([9, 10, 11, 12],
                                             [True, False, False, True]), ([5, 8], [True, True]), ([9, 12], [True, True]),
                                             ([1, 2, 3, 4], [True, False, False, False]), ([], [True, False, False, True])])
def test_the_parallel_hands_are_found_for_circular_and_linear_feeds(types, expected):
    from vlbipy.solvers.setjy import _corr_parallel
    assert _corr_parallel(types, len(expected)).tolist() == expected
