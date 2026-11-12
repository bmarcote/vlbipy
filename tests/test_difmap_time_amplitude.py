"""time_amplitude_selfcal: difmap is left calibrated with the table it exports, not with the raw solve."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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
