"""Phase self-calibration of bright targets on themselves: when it is done, when it is kept, where it is applied."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vlbipy.backends import difmap
from vlbipy.namespaces import SelfcalNamespace


class Core:
    """Visibilities of a source of ``flux`` (Jy) on short baselines, ``far`` on long ones; 0.1 Jy noise each."""

    def __init__(self, flux, far, nscan=4, nint=10, nif=2):
        east = np.array([0.0, 3e5, 6e5, 9e5, 7e6, 8e6])                      # m: four stations together, two far away
        a, b = np.triu_indices(6, 1)
        times = np.concatenate([600.0 * s + 10.0 * np.arange(nint) for s in range(nscan)])
        self.t, self.a, self.b = np.repeat(times, len(a)), np.tile(a, len(times)), np.tile(b, len(times))
        self.u = (east[self.a] - east[self.b]) / 3e8
        level = np.where(np.abs(self.u) * 5e9 > 5e7, far, flux)
        rng = np.random.default_rng(1)
        shape = (len(self.t), nif)
        self.vis = level[:, None] + 0.1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        self.weight, self.nif = np.full(shape, 100.0), nif

    def stream_vis(self):
        return self.vis, self.weight

    def rows(self):
        return self.t, self.a, self.b, self.u, 0 * self.u, 0 * self.u

    def selection(self):
        return {"if_used": [True] * self.nif, "if_freq": [5e9] * self.nif}


def test_the_long_baselines_decide():
    # 10 integrations x 2 IFs: 1 Jy over 0.1 Jy each is 10 sqrt(20) = 45 per scan.
    bright = difmap.long_baseline_snr(SimpleNamespace(_core=Core(1.0, 1.0)))
    assert bright["snr"] == pytest.approx(45, rel=0.1) and bright["baselines"] == 8
    resolved = difmap.long_baseline_snr(SimpleNamespace(_core=Core(1.0, 0.01)))
    assert resolved["snr"] < 3 and resolved["all"] < 45
    core = Core(1.0, 1.0)
    core.weight[:] = 0
    assert difmap.long_baseline_snr(SimpleNamespace(_core=core))["snr"] == 0


def test_one_dead_baseline_does_not_decide():
    core = Core(1.0, 1.0)
    core.vis[(core.a == 0) & (core.b == 4)] = 0.0
    assert difmap.long_baseline_snr(SimpleNamespace(_core=core))["snr"] > 40


def test_a_faint_target_is_measured_and_left_alone(tmp_path, monkeypatch):
    obs = SimpleNamespace(source="T", _core=Core(1.0, 0.01))
    monkeypatch.setattr(difmap, "load", lambda *a, **k: obs)
    monkeypatch.setattr(difmap, "locate_source", lambda *a, **k: pytest.fail("nothing more is done on a faint target"))
    prefix = str(tmp_path / "x.T")
    Path(difmap.target_model_path(prefix)).write_text("old")
    report = difmap.calibrate_target("s.ms", "p.ms", prefix)
    assert not report["used"] and "20 needed" in report["reason"]
    assert not Path(difmap.target_model_path(prefix)).exists()               # nothing left from an earlier run
    assert json.loads(Path(f"{prefix}.target.json").read_text())["snr"]["snr"] < 3


@pytest.mark.parametrize("value, mode", [("auto", "auto"), (True, True), ("on", True), (False, False), ("off", False)])
def test_the_modes(value, mode):
    obs = SimpleNamespace(config={"selfcal": {"targets": value}}, _backend=None, project_code="x")
    namespace = SelfcalNamespace.__new__(SelfcalNamespace)
    namespace._obs = obs
    assert namespace._targets_mode() is mode or namespace._targets_mode() == mode


def test_an_unknown_mode_is_refused():
    namespace = SelfcalNamespace.__new__(SelfcalNamespace)
    namespace._obs = SimpleNamespace(config={"selfcal": {"targets": "maybe"}})
    with pytest.raises(ValueError, match="targets"):
        namespace._targets_mode()


class Observation:
    """The parts of an observation the target step uses."""

    def __init__(self, tmp_path, targets, mode="auto"):
        self.work_dir, self.project_code, self.gaintables, self.calls = tmp_path, "x", [], []
        self.config = {"selfcal": {"targets": mode}, "imaging": {}}
        named = [SimpleNamespace(name=n) for n in targets]
        self.sources = SimpleNamespace(targets=named)
        self._state = SimpleNamespace(mark_complete=lambda step, outputs=(): self.calls.append(("done", step)),
                                      mark_failed=lambda step, error: self.calls.append(("failed", step)))
        self.calibrate = SimpleNamespace(apply=lambda **k: self.calls.append(("apply", k.get("field"))))
        self.clean = SimpleNamespace(split_ms=lambda name, force=False: self.calls.append(("split", name, force)) or name)
        self.export = SimpleNamespace(per_source=lambda **k: self.calls.append(("update", tuple(k["sources"]), k["update"])))

    def claim_products(self, directory, source):
        return self.work_dir / directory / f"x_target_{source}"

    def drop_gaintables(self, steps):
        gone = [t for t in self.gaintables if t.step in steps]
        self.gaintables = [t for t in self.gaintables if t.step not in steps]
        return gone

    def add_gaintable(self, table, step):
        table.step = step
        self.gaintables.append(table)


def namespace_of(obs):
    namespace = SelfcalNamespace.__new__(SelfcalNamespace)
    namespace._obs = obs
    return namespace


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(SelfcalNamespace, "_backend", property(lambda self: SimpleNamespace(ms_path=lambda code: "p.ms")),
                        raising=False)
    monkeypatch.setattr(SelfcalNamespace, "_code", property(lambda self: "x"), raising=False)
    monkeypatch.setattr(SelfcalNamespace, "_resolve_source_name", lambda self, name: name, raising=False)


def test_a_bright_target_gets_its_own_phases_and_nobody_else(tmp_path, monkeypatch, backend):
    (tmp_path / "t.phase").mkdir()
    monkeypatch.setattr(difmap, "calibrate_target", lambda split, *a, **k: {
        "used": split == "BRIGHT", "reason": "r", "table": str(tmp_path / "t.phase"), "phase_stability": {}})
    obs = Observation(tmp_path, ["BRIGHT", "FAINT", "REFERENCE"])
    reports = namespace_of(obs)._self_calibrate_targets({"BRIGHT", "FAINT", "REFERENCE"}, ["REFERENCE"])
    assert set(reports) == {"BRIGHT", "FAINT"}
    assert [(t.cal_type, t.apply_to, t.step) for t in obs.gaintables] == [("selfcal_BRIGHT", "BRIGHT", "targetcal_BRIGHT")]
    assert ("update", ("BRIGHT",), True) in obs.calls
    # Solved again: the split is made anew, without its own table.
    obs.calls.clear()
    namespace_of(obs).target("BRIGHT", mode="auto", update=False)
    assert ("split", "BRIGHT", True) in obs.calls and len(obs.gaintables) == 1


def test_off_does_nothing_and_a_failure_keeps_the_target(tmp_path, monkeypatch, backend):
    obs = Observation(tmp_path, ["T"], mode=False)
    assert namespace_of(obs)._self_calibrate_targets({"T"}, []) == {} and obs.calls == []

    def fail(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(difmap, "calibrate_target", fail)
    obs = Observation(tmp_path, ["T"])
    assert namespace_of(obs)._self_calibrate_targets({"T"}, []) == {}
    assert ("failed", "targetcal_T") in obs.calls and obs.gaintables == []


def test_the_position_is_that_of_the_phase_referenced_image():
    from vlbipy.campaign_dashboard import SourceEpoch
    model = {"components": [{"flux": 1.0}], "positions": [{"ra_deg": 2.0}]}
    search = {"search": {"detected": True}, "images": {"0.0": {"model": model}}}
    assert SourceEpoch("e", {}, search).position() == {"ra_deg": 2.0}
    search["self_calibration"] = {"phase_referenced": {"model": {"components": [{"flux": 0.1}, {"flux": 0.5}],
                                                                 "positions": [{"ra_deg": 0.0}, {"ra_deg": 1.0}]}}}
    assert SourceEpoch("e", {}, search).position() == {"ra_deg": 1.0}


def test_the_report_says_so():
    from vlbipy import comments
    entry = {"source": "T", "role": "target", "search": None,
             "images": [{"robust": 0.0, "peak": 0.67, "rms": 6e-3, "dynamic_range": 107.0}],
             "self_calibration": {"snr": 167.0, "solint": "1min", "dynamic_range": 28.0}}
    text = comments.source_comments({"source_results": [entry]})[0]["text"]
    assert "self-calibrated on the source itself (signal-to-noise 167 per scan on its long baselines), SNR 28 " \
           "before; its position is that of the phase-referenced image" in text
    found = {"phase_rms": 15.0, "phase_range": 48.0, "start": 0, "stop": 300, "scans_over": 1, "scans": 2}
    assert comments.fast_phase_text("T", found, "1min", target=True).endswith("It was followed with 1min solutions")
