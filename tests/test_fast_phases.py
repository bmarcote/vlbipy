"""Phases within the scans: followed on a source that keeps them, reported either way; components that must repeat."""
import pytest

from vlbipy.backends import difmap


class Obs:
    """Stand-in: chi-squared after a phase step per interval, and what the difmapy checks return."""
    antennas = ("EF", "WB", "HH")
    source = "S"

    def __init__(self, chisq, start=100.0, bad=None, variations=(), checks=()):
        self.chisq, self.now, self.bad, self.variations = chisq, start, bad or {}, list(variations)
        self.checks, self.model, self.solved = [list(c) for c in checks], [], []

    def copy(self):
        twin = Obs(self.chisq, self.now, self.bad, self.variations, self.checks)
        twin.model, twin.solved = list(self.model), list(self.solved)
        return twin

    def selfcal(self, solint, **_):
        before, self.now = self.now, self.chisq[solint]
        self.solved.append(solint)
        return {"fit_before": {"chisq": before}, "fit_after": {"chisq": self.now, "nvis": 1000}, "nbins": 10,
                "nbadsol": self.bad.get(solint, 0)}

    def modelfit(self, **_):
        return {}

    def station_variations(self, **_):
        return self.variations

    def component_check(self, **_):
        return [c for c in self.checks[0] if c["flux"] in [m["flux"] for m in self.model]]

    def _replace_model(self, model):
        self.model = list(model)


@pytest.fixture(autouse=True)
def any_fit(monkeypatch):
    monkeypatch.setattr(difmap, "_checked_modelfit", lambda result, *_: result)


def test_every_interval_is_tried_and_kept_only_beyond_what_noise_gives():
    # 10 bins x 2 free stations over 2000 numbers, twice: 2%, plus min_improvement.
    obs, rounds = difmap.fast_phase_selfcal(Obs({"2min": 99.0, "1min": 60.0, "30s": 59.0}))
    assert [r["accepted"] for r in rounds] == [False, True, False]      # 1%: noise; 40%; 1.7% of the rest
    assert obs.solved == ["1min"] and obs.now == 60.0
    assert {r["stage"] for r in rounds} == {"within the scans"}


def test_failed_solutions_end_the_series():
    obs, rounds = difmap.fast_phase_selfcal(Obs({"2min": 50.0, "1min": 10.0, "30s": 5.0}, bad={"1min": 5}))
    assert [r["solint"] for r in rounds] == ["2min", "1min"] and obs.now == 50.0


def row(station, start, rms, error=0.1):
    return {"station": station, "start": start, "stop": start + 300.0, "bins": 15, "phase_rms": rms,
            "phase_range": 3 * rms, "phase_error": error, "amp_rms": 0.01}


def test_phase_stability_names_the_worst_scan_and_not_the_noise():
    rows = [row("HH", 86400.0 + 3600.0, 12.0), row("HH", 90000.0 + 7200.0, 15.0), row("EF", 90000.0, 4.0),
            row("WB", 90000.0, 14.0, error=6.0)]
    found = difmap.phase_stability(Obs({}, variations=rows))
    assert list(found["stations"]) == ["HH"]
    assert found["stations"]["HH"] == {"phase_rms": 15.0, "phase_range": 45.0, "start": 10800.0, "stop": 11100.0,
                                       "scans_over": 2, "scans": 2}
    assert difmap.phase_stability(object()) == {}                       # an older difmapy


def test_components_that_do_not_repeat_leave_the_model():
    parts = {"x": 0.0, "y": 0.0, "parts": [0.0]}
    checks = [[{"flux": 1.0, "repeat": 5.0, **parts}, {"flux": 0.3, "repeat": 40.0, **parts},
               {"flux": 0.01, "repeat": 11.0, **parts}]]
    obs = Obs({}, checks=checks)
    obs.model = [{"flux": 1.0}, {"flux": 0.3}, {"flux": 0.01}]
    kept, dropped = difmap.drop_unrepeated(obs)
    assert [c["flux"] for c in kept.model] == [1.0, 0.3] and [d["flux"] for d in dropped] == [0.01]
