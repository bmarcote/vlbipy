"""time_amplitude_selfcal: difmap is left calibrated with the table it exports, not with the raw solve."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vlbipy.backends import difmap

NT, NIF, NANT = 6, 2, 3
NAMES = ["AT", "HH", "PA"]


class FakeObs:
    source = "J1346-6024"
    antennas = NAMES

    def __init__(self):
        self.snapshot = {"amp": np.full((NT, NIF, NANT), 2.0), "phs": np.full((NT, NIF, NANT), 0.3),
                         "used": np.ones((NT, NIF, NANT), bool)}
        self.set_gains_calls = []

    def gain_snapshot(self):
        return {k: v.copy() for k, v in self.snapshot.items()}

    def copy(self):
        return self

    def selfant(self, *args, **kwargs):
        pass

    def selfcal(self, **kwargs):
        return {"fit_before": {"chisq": 100.0}, "fit_after": {"chisq": 50.0}, "nbadsol": 0, "nbins": NT}

    def savecaltable(self, path, **kwargs):
        self.saved = kwargs
        return {"path": path}

    def set_gains(self, amp, phs=None, bad=None):
        self.set_gains_calls.append((np.asarray(amp), np.asarray(phs), np.asarray(bad)))


def test_the_difmap_state_follows_the_normalised_table_and_a_runaway_station_is_reported(monkeypatch, tmp_path):
    # The raw solve: AT and PA wander +-20% around 1, HH (model ~0 on its baselines) was scaled down x1e-4.
    shape = np.array([1.0, 1.2, 0.8, 1.0, 1.1, 0.9])
    raw = np.ones((NT, NIF, NANT))
    raw[:, :, 0] = shape[:, None]
    raw[:, :, 1] = 1e-4
    raw[:, :, 2] = 1.0
    sol = SimpleNamespace(amp=raw.copy(), phs=np.zeros_like(raw), used=np.ones_like(raw, bool),
                          bad=np.zeros_like(raw, bool), ref_mjd=59342.0, times=np.arange(NT) * 60.0,
                          interval=np.full(NT, 60.0))
    import difmapy.io.solutions as solutions
    monkeypatch.setattr(solutions, "from_gain_table", lambda obs, since=None: sol)
    obs = FakeObs()
    trial, report = difmap.time_amplitude_selfcal(obs, str(tmp_path / "x"), "parent.ms")
    assert report["accepted"]
    assert len(obs.set_gains_calls) == 1
    amp, phs, bad = obs.set_gains_calls[0]
    # What difmap is calibrated with = the snapshot times the exported (median-normalised) curve.
    assert np.allclose(amp, obs.snapshot["amp"] * sol.amp)
    assert np.allclose(amp[:, :, 1], 2.0)                     # HH: x1, not x1e-4
    assert np.allclose(amp[:, 0, 0], 2.0 * shape / np.median(shape))
    assert np.allclose(phs, 0.3)
    assert not bad.any()
    assert set(report["runaway"]) == {"HH"}
    # A time a station has no data is written flagged, not as a unity gain (V589D HB, read by solvers/ampcal).
    assert obs.saved.get("flag_uncalibrated") is True


def test_the_phase_ladder_runs_again_after_the_amplitude_calibration(monkeypatch, tmp_path):
    """V589D 1057-797: with a-priori amplitude errors dominating (AT x0.39, TI x2.5) no phase step showed a gain; once
    the amplitudes are levelled the ladder must run again, and the exported phase table must contain that retry."""
    events = []

    class Obs:
        antennas = ["AT", "PA"]
        source = "1057-797"
        model = []

        def gain_snapshot(self):
            return {}

        def modelfit(self, **kwargs):
            events.append("modelfit")
            return {"converged": True, "rchisq": 1.0, "components": []}

        def savecaltable(self, path, **kwargs):
            return {"path": path}

        def auto_mapsize(self, **kwargs):
            pass

        def station_gains(self):
            return {}

    obs = Obs()

    def phase(o, ladder, **kwargs):
        events.append("phase")
        accepted = events.count("phase") == 2          # only the retry improves the fit
        return o, [{"solint": "30min", "accepted": accepted}]

    monkeypatch.setattr(difmap, "load", lambda *a, **k: obs)
    monkeypatch.setattr(difmap, "locate_source", lambda *a, **k: ({}, (0.0, 0.0)))
    monkeypatch.setattr(difmap, "fit_starting_model", lambda o: {"components": [], "rchisq": 1.0})
    monkeypatch.setattr(difmap, "phase_selfcal", phase)
    monkeypatch.setattr(difmap, "_checked_modelfit", lambda result: result)
    monkeypatch.setattr(difmap, "amplitude_calibration", lambda *a, **k: events.append("amplitude") or {"caltable": ""})
    monkeypatch.setattr(difmap, "write_gain_record", lambda *a, **k: {"gain_per_if": {}})
    monkeypatch.setattr(difmap, "export_phase_table", lambda *a, **k: events.append("export_phase") or {"path": "p"})
    def time_amplitude(o, *args, **kwargs):
        events.append("time_amp")
        return o, {"accepted": False, "table": ""}

    monkeypatch.setattr(difmap, "time_amplitude_selfcal", time_amplitude)
    monkeypatch.setattr(difmap, "image_all_robust", lambda *a, **k: {})
    monkeypatch.setattr(difmap, "measure_structure", lambda *a, **k: {})
    report = difmap.calibrate_source("split.ms", "parent.ms", str(tmp_path / "x"), solints=["30min"])
    assert events.index("amplitude") < [i for i, e in enumerate(events) if e == "phase"][1] < events.index("export_phase")
    assert report["phase_table"] == "p"
    assert [r.get("stage") for r in report["rounds"]] == [None, "after amplitude"]


def test_a_station_up_for_part_of_the_run_is_levelled_on_the_times_it_was(monkeypatch, tmp_path):
    """V589D HB had no data for the first 6.5 h: the solve left unity there, unsolved. Its median is taken over the
    times it was solved only, and the times without data are null in the record (flagged in the table)."""
    import json
    raw = np.ones((NT, NIF, NANT))
    raw[3:, :, 2] = (1.3 * np.array([1.0, 1.1, 0.9]))[:, None]
    used = np.ones_like(raw, bool)
    used[:3, :, 2] = False
    sol = SimpleNamespace(amp=raw.copy(), phs=np.zeros_like(raw), used=used, bad=np.zeros_like(raw, bool),
                          ref_mjd=59342.0, times=np.arange(NT) * 60.0, interval=np.full(NT, 60.0))
    import difmapy.io.solutions as solutions
    monkeypatch.setattr(solutions, "from_gain_table", lambda obs, since=None: sol)
    obs = FakeObs()
    trial, report = difmap.time_amplitude_selfcal(obs, str(tmp_path / "x"), "parent.ms")
    assert report["accepted"]
    assert np.allclose(sol.amp[3:, 0, 2], [1.0, 1.1, 0.9])
    assert not sol.used[:3, :, 2].any()                       # flag_uncalibrated flags them
    record = json.loads((tmp_path / "x.ampt.json").read_text())
    assert record["gain"]["PA"][:3] == [None, None, None]
    assert np.allclose(record["gain"]["PA"][3:], [1.0, 1.1, 0.9])
    assert report["range"]["PA"] == pytest.approx([0.9, 1.1])
