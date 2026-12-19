"""Relayed fringe solutions: an antenna solved through a nearby antenna the reference antenna does detect."""
from __future__ import annotations

import numpy as np
import pytest

from vlbipy.relays import RELAY_FILE, compose, describe, read_relays, relay_candidates, write_relays

from test_backends import _FakeCalTables, _fringe_store

try:
    from test_solvers_tasks import sim  # noqa: F401 - the synthetic measurement set fixture
except BaseException:  # noqa: BLE001 - casatools missing: the module skips itself on import
    @pytest.fixture
    def sim():
        pytest.skip("casatools is needed for the simulated measurement set")

#: AA (reference) and BB far apart; CC (unsolved) 800 km from DD (solved), thousands of km from AA and BB.
POSITIONS = {"AA": (6.4e6, 0.0, 0.0), "BB": (6.4e6, 1.0e6, 0.0), "CC": (0.0, 6.4e6, 0.0), "DD": (0.0, 6.4e6, 8.0e5)}


def test_relay_candidates_are_the_nearest_solved_antennas_within_reach():
    solved = {"AA": {1, 2, 3, 4}, "BB": {1, 2, 3, 4}, "DD": {1, 2, 3}, "EE": {1}}
    positions = dict(POSITIONS, EE=(0.0, 6.4e6, 1.0e5))
    # EE is the nearest, but solved on 1 of the 4 scans only; AA and BB are too far.
    assert relay_candidates("CC", {1, 2, 3, 4}, positions, solved, {"CC"}, max_km=3000.0, keep_fraction=0.5,
                            limit=3) == [(800.0, "DD")]
    assert relay_candidates("CC", {1, 2, 3, 4}, positions, solved, {"CC", "DD"}, max_km=3000.0,
                            keep_fraction=0.5, limit=3) == []
    assert [n for _, n in relay_candidates("CC", {1, 2, 3, 4}, positions, solved, set(), max_km=1e5,
                                           keep_fraction=0.0, limit=2)] == ["EE", "DD"]
    assert relay_candidates("CC", set(), {"CC": (0, 0, 0), "DD": POSITIONS["DD"]}, solved, set(), max_km=1e5,
                            keep_fraction=0.0, limit=3) == []               # CC has no known position


def test_relays_are_recorded_in_the_table_directory(tmp_path):
    table = tmp_path / "X.mbd"
    table.mkdir()
    write_relays(table, {"PC": {"HH": "ME"}, "FF": {}})
    assert read_relays(table) == {"PC": {"HH": "ME"}} and describe(read_relays(table)) == "PC: HH via ME"
    write_relays(table, {})
    assert not (table / RELAY_FILE).exists() and read_relays(table) == {}


def _columns(antennas, scans, refant, fparam, flag, time=None):
    nrow = len(antennas)
    return {"ANTENNA1": np.asarray(antennas), "ANTENNA2": np.full(nrow, refant), "SCAN_NUMBER": np.asarray(scans),
            "FIELD_ID": np.zeros(nrow, int), "SPECTRAL_WINDOW_ID": np.zeros(nrow, int),
            "TIME": np.asarray(time if time is not None else np.asarray(scans, float) * 600.0),
            "INTERVAL": np.zeros(nrow), "FPARAM": np.asarray(fparam, float).reshape(8, 1, nrow),
            "PARAMERR": np.full((8, 1, nrow), 0.1), "SNR": np.full((8, 1, nrow), 50.0),
            "FLAG": np.broadcast_to(np.asarray(flag, bool), (8, 1, nrow)).copy()}


def test_compose_adds_the_relay_solution_term_by_term_and_keeps_direct_solutions():
    # Main table (reference 0): antenna 1 (the relay) solved on scans 1-2, antenna 2 solved directly on scan 2 only.
    fpar = np.zeros((8, 6))
    fpar[:, [0, 1]] = np.array([0.5, 2.0, 1e-13, 0.0] * 2)[:, None]          # relay: phase, delay, rate, disp
    fpar[:, 3] = 9.0
    main = _columns([0, 0, 1, 1, 2, 2], [1, 2, 1, 2, 1, 2], 0, np.roll(fpar, 2, axis=1),
                    [False, False, False, False, True, False])
    main["ANTENNA2"][:] = 0
    # Relay table (reference 1): antenna 2 against 1 on both scans, 30 s later than the main interval on scan 1.
    rel = np.array([3.0, -1.0, 2e-13, 0.1] * 2)[:, None].repeat(2, axis=1)
    relay = _columns([2, 2], [1, 2], 1, rel, [False, False], time=[600.0 + 30.0, 1200.0])
    out, filled, _ = compose(main, relay, 2, 1, {1, 2}, {0: 1.6e9})
    assert filled == 1                                                       # scan 2 was solved directly
    params = out["FPARAM"][:, 0, 4]
    shift = 2 * np.pi * 1.6e9 * (-30.0) * 2e-13                              # back to the main interval's time
    expected_phase = (3.0 + shift + 0.5 + np.pi) % (2 * np.pi) - np.pi
    assert np.allclose(params[[0, 4]], expected_phase) and np.allclose(params[[1, 5]], 1.0)
    assert np.allclose(params[[2, 6]], 3e-13) and np.allclose(params[[3, 7]], 0.1)
    assert not out["FLAG"][..., 4].any() and out["ANTENNA2"][4] == 0
    assert np.allclose(out["PARAMERR"][:, 0, 4], np.hypot(0.1, 0.1))
    assert np.allclose(out["FPARAM"][:, 0, 5], 9.0)                          # the direct solution is untouched
    # A relay flagged in the main table on a scan leaves the antenna flagged there.
    main["FLAG"][..., 2] = True
    out, filled, _ = compose(main, relay, 2, 1, {1, 2}, {0: 1.6e9})
    assert filled == 0 and out["FLAG"][..., 4].all()


def test_relay_composition_equals_the_direct_solution_on_simulated_data(sim, tmp_path):
    """A3 sees the source only on its baseline to A4: solved through A4 it matches a solve on intact data."""
    casatools = pytest.importorskip("casatools")
    import shutil

    from vlbipy.solvers.fringefit import fringefit
    ms = sim["ms"]
    intact = tmp_path / "intact.ms"
    shutil.copytree(ms, intact)
    tb = casatools.table()
    tb.open(str(ms), nomodify=False)
    data = tb.getcol("DATA")                                                 # (ncorr, nchan, nrow)
    a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
    resolved = ((a1 == 3) | (a2 == 3)) & ~(((a1 == 3) & (a2 == 4)) | ((a1 == 4) & (a2 == 3)))
    rng = np.random.default_rng(5)
    data[..., resolved] = (rng.standard_normal(data[..., resolved].shape)
                           + 1j * rng.standard_normal(data[..., resolved].shape)) * 0.5
    tb.putcol("DATA", data)
    tb.close()
    common = dict(field="CAL", solint="inf", minsnr=5.0, zerorates=True, workers=1)
    main = fringefit(str(ms), str(tmp_path / "main.sbd"), refant="A0", **common)
    relay = fringefit(str(ms), str(tmp_path / "relay.sbd"), refant="A4", antenna="A3,A4&", **common)
    direct = fringefit(str(intact), str(tmp_path / "direct.sbd"), refant="A0", **common)

    def read(path):
        tb.open(str(path))
        try:
            return {c: np.asarray(tb.getcol(c)) for c in ("ANTENNA1", "ANTENNA2", "SCAN_NUMBER", "FIELD_ID",
                                                           "SPECTRAL_WINDOW_ID", "TIME", "INTERVAL", "FPARAM",
                                                           "PARAMERR", "SNR", "FLAG")}
        finally:
            tb.close()

    main_cols, relay_cols, direct_cols = read(main), read(relay), read(direct)
    a3 = main_cols["ANTENNA1"] == 3
    assert main_cols["FLAG"][..., a3].all()                                  # not seen from A0
    out, filled, _ = compose(main_cols, relay_cols, 3, 4, {1, 2}, {0: 1.6e9, 1: 1.7e9})
    assert filled == int(a3.sum())                                           # every scan and subband
    for row in np.flatnonzero(a3):
        match = np.flatnonzero((direct_cols["ANTENNA1"] == 3)
                               & (direct_cols["SCAN_NUMBER"] == main_cols["SCAN_NUMBER"][row])
                               & (direct_cols["SPECTRAL_WINDOW_ID"] == main_cols["SPECTRAL_WINDOW_ID"][row]))[0]
        got, want = out["FPARAM"][:, 0, row], direct_cols["FPARAM"][:, 0, match]
        for pol in range(2):
            assert abs(np.angle(np.exp(1j * (got[4 * pol] - want[4 * pol])))) < 0.05      # rad
            assert abs(got[4 * pol + 1] - want[4 * pol + 1]) < 0.3                        # ns
        assert out["ANTENNA2"][row] == 0


def test_a_much_stronger_relay_replaces_a_marginal_direct_solution_but_not_a_real_one():
    fpar = np.zeros((8, 6))
    main = _columns([0, 0, 1, 1, 2, 2], [1, 2, 1, 2, 1, 2], 0, fpar, False)
    main["FPARAM"][[1, 5], 0, 4] = -27.0                                    # antenna 2, scan 1: a noise peak at SNR 6
    main["SNR"][..., 4] = 6.0
    main["SNR"][..., 5] = 400.0                                              # scan 2: a real detection
    relay = _columns([2, 2], [1, 2], 1, np.zeros((8, 2)), [False, False])
    relay["FPARAM"][[1, 5], 0, :] = 0.3
    relay["SNR"][:] = 1000.0
    out, filled, replaced = compose(main, relay, 2, 1, {1, 2}, {0: 1.6e9})
    assert (filled, replaced) == (0, 0) and np.allclose(out["FPARAM"][[1, 5], 0, 4], -27.0)
    out, filled, replaced = compose(main, relay, 2, 1, {1, 2}, {0: 1.6e9}, replace_ratio=5.0)
    assert (filled, replaced) == (0, 1)
    assert np.allclose(out["FPARAM"][[1, 5], 0, 4], 0.3) and np.allclose(out["SNR"][..., 4], 1000.0)
    assert np.allclose(out["FPARAM"][[1, 5], 0, 5], 0.0) and np.allclose(out["SNR"][..., 5], 400.0)


def _relay_case(tmp_path, monkeypatch, cc_delays, positions=POSITIONS, retry_cc=None, relay_snr=9.0, direct_cc=None):
    """AA (reference) and BB, DD detect CAL; CC is seen by nobody from AA but by DD, 800 km away.

    ``retry_cc``: CC's delays on scans 1-3 in the SNR-3 re-solve (SNR 4), else that re-solve finds nothing;
    ``relay_snr``: the SNR of the relay fringes (the main solutions have 9). ``direct_cc``: CC's delays in the main
    solve, on every scan (SNR 5.5).
    """
    from vlbipy.backends.casa import CasaCalibrationOps
    from vlbipy.models import Antenna, ObsMetadata, Scan
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeCalTables)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA", "BB", "CC", "DD"])
    main, retry, relay = tmp_path / "X.mbd", tmp_path / "X.mbd.retry", tmp_path / "X.mbd.relay_DD"
    main.mkdir()
    scans = [1, 2, 3, 4]
    antennas = np.repeat([0, 1, 2, 3], 4)
    store = _fringe_store(antennas, scans * 4, [1] * 8 + [0] * 4 + [1] * 4, fparam=1.0,
                          delays=[0.0] * 4 + [1.0] * 4 + [0.0] * 4 + [5.0, 5.1, 5.2, 5.1])
    store["FPARAM"][[0, 4], 0, 12:] = 0.25                                  # DD's phases against AA
    if direct_cc is not None:
        store["FLAG"][..., 8:12], store["SNR"][..., 8:12] = False, 5.5
        store["FPARAM"][[1, 5], 0, 8:12] = direct_cc
    _FakeCalTables.stores = {str(main): store}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB", "CC", "DD"]) for n in scans]
    meta.antennas = {name: Antenna(name=name, position=xyz, observed=True) for name, xyz in positions.items()}
    calls = []

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        calls.append(dict(params))
        if params["caltable"] == str(retry):                            # the SNR-3 retry finds nothing more
            retry.mkdir()
            if retry_cc is None:
                _FakeCalTables.stores[str(retry)] = _fringe_store(antennas, scans * 4, [0] * 16)
                return
            found = _fringe_store(antennas, scans * 4, [0] * 8 + [1, 1, 1, 0] + [0] * 4, fparam=0.1,
                                  delays=[0.0] * 8 + list(retry_cc) + [0.0] * 5)
            found["SNR"] = np.where(found["FLAG"], 0.0, 4.0)
            _FakeCalTables.stores[str(retry)] = found
            return
        assert params["caltable"] == str(relay)
        relay.mkdir()
        rel = _fringe_store(antennas, scans * 4, [0] * 8 + [1] * 4 + [1] * 4, fparam=0.5,
                            delays=[0.0] * 8 + list(cc_delays) + [0.0] * 4)
        rel["ANTENNA2"] = np.full(16, 3)                                # referenced to DD
        rel["FPARAM"][:, 0, 12:] = 0.0
        rel["SNR"] = np.where(rel["FLAG"], 0.0, relay_snr)
        _FakeCalTables.stores[str(relay)] = rel

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    adopted = ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0, "refant": "AA,BB,CC,DD",
                                             "field": "CAL"}, [], meta, field="CAL", callib=False, minsnr=3.0,
                                       keep_fraction=0.5, max_delay_step=2.0, subarray_km=300.0,
                                       relay_km=3000.0, relay_candidates=3)
    return adopted, calls, _FakeCalTables.stores[str(main)], main, relay


def test_an_antenna_the_reference_does_not_see_is_solved_through_a_nearby_one(tmp_path, monkeypatch):
    adopted, calls, store, main, relay = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1])
    assert calls[-1]["refant"] == "DD" and calls[-1]["antenna"] == "CC,DD&" and calls[-1]["field"] == "CAL"
    assert calls[-1]["scan"] == "1,2,3,4"
    cc = slice(8, 12)
    assert not store["FLAG"][..., cc].any()                             # CC now solved everywhere
    assert np.allclose(store["FPARAM"][[1, 5], 0, cc], [[8.0, 8.2, 8.4, 8.2]] * 2)   # CC-DD + DD-AA delays
    assert np.allclose(store["FPARAM"][[0, 4], 0, cc], 0.75)            # and phases
    assert list(store["ANTENNA2"][cc]) == [0] * 4                       # on the main reference
    assert read_relays(main) == {"CAL": {"CC": "DD"}} and not relay.exists()
    assert not any(str(c.get("caltable", "")).endswith(".subarray") for c in calls)


def test_a_strong_relay_replaces_the_noise_peaks_the_lower_snr_retry_adopted(tmp_path, monkeypatch):
    """The SNR-3 re-solve finds CC on 3 of 4 scans with delays coherent enough to adopt (-27 ns, steps 0.5): noise
    peaks on a resolved calibrator. DD sees CC at SNR 500: its relayed solutions replace them and fill scan 4."""
    adopted, calls, store, main, relay = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1],
                                                     retry_cc=[-27.0, -26.5, -27.2], relay_snr=500.0)
    assert "CC" in adopted and calls[-1]["refant"] == "DD" and calls[-1]["antenna"] == "CC,DD&"
    cc = slice(8, 12)
    assert not store["FLAG"][..., cc].any()
    assert np.allclose(store["FPARAM"][[1, 5], 0, cc], [[8.0, 8.2, 8.4, 8.2]] * 2)   # CC-DD + DD-AA, no -27 ns left
    assert np.allclose(store["SNR"][..., cc], 500.0) and read_relays(main) == {"CAL": {"CC": "DD"}}


def test_a_relay_no_stronger_than_the_adopted_solutions_leaves_them(tmp_path, monkeypatch):
    adopted, calls, store, main, relay = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1],
                                                     retry_cc=[2.0, 2.5, 2.2], relay_snr=9.0)
    assert "CC" in adopted
    assert np.allclose(store["FPARAM"][[1, 5], 0, 8:11], [[2.0, 2.5, 2.2]] * 2)    # the direct ones stay
    assert np.allclose(store["FPARAM"][[1, 5], 0, 11], 8.2)                      # scan 4 filled through DD


def test_noise_peaks_on_every_scan_do_not_hide_an_undetected_antenna(tmp_path, monkeypatch):
    """CC is "solved" at SNR 5.5 on all scans, its delays jumping by 60-190 ns: the relay is tried, and takes over."""
    _, calls, store, main, _ = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1],
                                           direct_cc=[0.9, 60.7, -28.2, -127.8])
    cc = slice(8, 12)
    assert calls[-1]["refant"] == "DD" and read_relays(main) == {"CAL": {"CC": "DD"}}
    assert not store["FLAG"][..., cc].any() and np.allclose(store["FPARAM"][[1, 5], 0, cc], [[8.0, 8.2, 8.4, 8.2]] * 2)


def test_jumping_delays_no_relay_can_replace_are_flagged(tmp_path, monkeypatch):
    far = dict(POSITIONS, DD=(0.0, 6.4e6, 4.0e6))
    _, _, store, main, _ = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1], positions=far,
                                       direct_cc=[0.9, 60.7, -28.2, -127.8])
    assert store["FLAG"][..., 8:12].all() and read_relays(main) == {}


def test_steady_direct_solutions_are_not_solved_again(tmp_path, monkeypatch):
    _, calls, store, main, _ = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1], direct_cc=[2.0, 2.5, 2.2, 2.4])
    assert not calls and np.allclose(store["FPARAM"][[1, 5], 0, 8:12], [[2.0, 2.5, 2.2, 2.4]] * 2)


def test_a_relay_that_finds_only_noise_is_not_adopted(tmp_path, monkeypatch):
    adopted, calls, store, main, relay = _relay_case(tmp_path, monkeypatch, [80.0, -120.0, 30.0, 140.0])
    assert calls[-1]["refant"] == "DD"
    assert store["FLAG"][..., 8:12].all() and read_relays(main) == {} and not relay.exists()


def test_no_relay_is_tried_beyond_reach(tmp_path, monkeypatch):
    far = dict(POSITIONS, DD=(0.0, 6.4e6, 4.0e6))                       # 4000 km
    adopted, calls, store, main, relay = _relay_case(tmp_path, monkeypatch, [3.0, 3.1, 3.2, 3.1], positions=far)
    assert not any(c.get("refant") == "DD" for c in calls) and store["FLAG"][..., 8:12].all()


def test_the_sbd_relay_tries_only_the_selected_antennas_and_stops_where_there_is_no_data(tmp_path, monkeypatch):
    """An antenna outside the stage's selection is not tried; one with no data on the scan is tried once, quietly."""
    from vlbipy.backends.casa import BackendError, CasaCalibrationOps
    from vlbipy.models import Antenna, ObsMetadata, Scan
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    table = tmp_path / "X.sbd"
    table.mkdir()
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=7, source="CAL", antennas=["AA", "BB", "CC", "DD"])]
    meta.antennas = {name: Antenna(name=name, position=xyz, observed=True) for name, xyz in POSITIONS.items()}
    monkeypatch.setattr(ops, "_solved_scans", lambda path: {"AA": {7}, "DD": {7}, "BB": set(), "CC": set()})
    monkeypatch.setattr(ops, "_stage_window", lambda *args, **kwargs: "")
    calls = []

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        calls.append(params["antenna"])
        raise BackendError(f"X: fringefit produced no table at {params['caltable']}.new")

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    done = ops._relay_sbd("X", meta, {"field": "CAL"}, table, [], 7, 0.0, "sbd", max_km=3000.0, candidates=3,
                          selected=["AA", "CC", "DD"])
    assert done == []
    assert calls == ["CC,DD&"]                   # BB is outside the selection; CC has no data: one try, no more
