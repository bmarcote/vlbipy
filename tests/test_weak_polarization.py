"""A receptor much weaker than the other one of its antenna is flagged before any solve."""
from __future__ import annotations

import math

from vlbipy import VLBIObs
from vlbipy.models import ScanSNRSurvey

NAN = float("nan")


def _survey(rr, ll):
    """Three antennas (AA is the reference, nan), one row per scan."""
    return ScanSNRSurvey(project_code="TS01", scan_numbers=list(range(1, len(rr) + 1)),
                         scan_sources=["CAL"] * len(rr), antennas=["AA", "BB", "CC"],
                         snr={"RR": rr, "LL": ll}, refant="AA")


def test_weak_and_dead_hands():
    # BB: LL eleven times weaker (V589A's CD); CC: RR never solved while LL is detected (dead).
    rr = [[NAN, 110.0, NAN], [NAN, 90.0, NAN], [NAN, 100.0, NAN], [NAN, 4.0, NAN]]
    ll = [[NAN, 10.0, 60.0], [NAN, 8.0, 50.0], [NAN, 9.0, 70.0], [NAN, 3.0, 40.0]]
    weak = _survey(rr, ll).weak_hands(5.0)
    assert weak["BB"][0] == "LL" and 10.0 < weak["BB"][1] < 12.0
    assert weak["CC"][0] == "RR" and math.isinf(weak["CC"][1])
    assert "AA" not in weak


def test_a_hand_with_only_noise_fringes_is_dead():
    # BB: LL at the noise floor while RR is detected (V589A's KE); CC: LL never solved (V589D's TI).
    rr = [[NAN, 17.0, 110.0], [NAN, 12.0, 75.0], [NAN, 15.0, 100.0], [NAN, 4.0, 90.0]]
    ll = [[NAN, 3.3, NAN], [NAN, 4.8, NAN], [NAN, 5.4, NAN], [NAN, 3.5, NAN]]
    dead = _survey(rr, ll).dead_hands(detection=7.0)
    assert dead["BB"][0] == "LL" and dead["BB"][1] < 7.0
    assert dead["CC"] == ("LL", 0.0, 95.0)            # median of 110, 75, 100, 90
    assert "AA" not in dead


def test_detected_hands_are_not_judged_on_their_snr():
    """V589A's CD (LL fringe SNR ~18 against ~75) and V589D's MP (LL SNR 3-7 times that of an RR
    of the same amplitude): both hands detected, so nothing is decided here."""
    rr = [[NAN, 75.0, 70.0], [NAN, 80.0, 105.0], [NAN, 63.0, 77.0]]
    ll = [[NAN, 18.0, 300.0], [NAN, 22.0, 480.0], [NAN, 15.0, 415.0]]
    assert _survey(rr, ll).dead_hands(detection=7.0) == {}


def test_comparable_hands_or_too_few_detections_are_left_alone():
    rr = [[NAN, 40.0, 8.0], [NAN, 35.0, 2.0], [NAN, 30.0, 2.0]]
    ll = [[NAN, 12.0, NAN], [NAN, 10.0, NAN], [NAN, 9.0, NAN]]      # BB: x3.3; CC: one detection only
    assert _survey(rr, ll).weak_hands(5.0) == {}
    assert _survey(rr, ll).weak_hands(3.0)["BB"][0] == "LL"


def _observation(monkeypatch):
    obs = VLBIObs("TS01", network="EVN", backend="dummy", target="SRC", phasecal="CAL")["TS01"]
    calls = []
    monkeypatch.setattr(obs._backend.flag, "run", lambda code, kind, **sel: calls.append((kind, sel)) or 0.0)
    return obs, calls


def test_the_step_flags_a_dead_receptor_and_its_cross_hands(monkeypatch):
    obs, calls = _observation(monkeypatch)
    survey = _survey([[NAN, 110.0, 50.0]] * 3, [[NAN, 3.0, 45.0]] * 3)        # BB: LL only noise peaks
    monkeypatch.setattr(type(obs.calibrate), "scan_snr", lambda self, **kwargs: survey)
    assert obs.flag.weak_polarizations(force=True) == {"BB": "LL"}
    assert calls == [("manual", {"antenna": "BB", "correlation": "LL,RL,LR"})]
    assert obs._state.status("flag_weak_polarization") == "done"
    obs.config["flagging"]["weak_polarization_ratio"] = 0       # off
    calls.clear()
    assert obs.flag.weak_polarizations(force=True) == {} and calls == []


def test_the_step_leaves_a_detected_hand_to_the_amplitude_check(monkeypatch):
    """V589D: MP's RCP had a fringe SNR 5.2 times below its LCP in the band-combined survey of the raw data
    (its instrumental subband phases), yet the same SNR in every subband: flagging it threw away half of MP."""
    obs, calls = _observation(monkeypatch)
    survey = _survey([[NAN, 150.0, 50.0]] * 3, [[NAN, 780.0, 45.0]] * 3)       # BB: RR detected, 5.2x lower
    monkeypatch.setattr(type(obs.calibrate), "scan_snr", lambda self, **kwargs: survey)
    assert obs.flag.weak_polarizations(force=True) == {} and calls == []


def test_amplitudes_of_the_scalar_bandpass_decide_a_weak_receptor(monkeypatch):
    obs, calls = _observation(monkeypatch)
    levels = {"CD": {"ratio": None, "pairs": 0, "solved": {"RR": 16, "LL": 0}},      # LCP never solved
              "WK": {"ratio": 0.15, "pairs": 16, "solved": {"RR": 16, "LL": 16}},    # RCP 6.7x weaker
              "MP": {"ratio": 1.02, "pairs": 16, "solved": {"RR": 16, "LL": 16}},    # fine
              "KE": {"ratio": None, "pairs": 0, "solved": {"RR": 0, "LL": 0}}}       # nothing: not this rule
    assert obs.flag.weak_polarizations_from_gains(levels) == {"CD": "LL", "WK": "RR"}
    assert ("manual", {"antenna": "WK", "correlation": "RR,RL,LR"}) in calls
    obs.config["flagging"]["weak_polarization_ratio"] = 8.0
    assert obs.flag.weak_polarizations_from_gains(levels) == {"CD": "LL"}


def test_a_hand_the_fringe_survey_detects_is_not_flagged_for_lacking_scalar_bandpass_solutions(monkeypatch):
    """V589C: KE's LCP had no scalar-bandpass solution on the phase calibrators (its RCP only a few), while the fringe
    survey detects it on the fringe finder in every scan: weak there, not dead."""
    obs, calls = _observation(monkeypatch)
    survey = _survey([[NAN, 110.0, 50.0]] * 3, [[NAN, 100.0, 45.0]] * 3)
    obs._snr_surveys["FF"] = survey
    levels = {"BB": {"ratio": None, "pairs": 0, "solved": {"RR": 4, "LL": 0}}}
    assert obs.flag.weak_polarizations_from_gains(levels) == {}
    assert calls == []
    # Not detected in the survey either: flagged as before.
    obs._snr_surveys["FF"] = _survey([[NAN, 110.0, 50.0]] * 3, [[NAN, 2.0, 45.0]] * 3)
    assert obs.flag.weak_polarizations_from_gains(levels) == {"BB": "LL"}


def test_a_hand_too_weak_to_solve_but_once_is_flagged_on_that_solution(monkeypatch):
    """V589A: CD's LCP solved in 1 of the 16 (subband, calibrator) solutions its RCP solved, 14 times weaker there.
    Asking for three pairs left it in: Stokes I on CD baselines came out at about half of RR."""
    obs, calls = _observation(monkeypatch)
    obs._snr_surveys["FF"] = _survey([[NAN, 110.0, 50.0]] * 3, [[NAN, 25.0, 45.0]] * 3)   # detected, weakly
    levels = {"CD": {"ratio": 14.0, "pairs": 1, "solved": {"RR": 16, "LL": 1}},
              "KE": {"ratio": 6.0, "pairs": 2, "solved": {"RR": 4, "LL": 2}},     # half solved: two pairs prove little
              "WA": {"ratio": 1.1, "pairs": 1, "solved": {"RR": 16, "LL": 1}}}    # rarely solved, yet as strong
    assert obs.flag.weak_polarizations_from_gains(levels) == {"CD": "LL"}
    assert calls == [("manual", {"antenna": "CD", "correlation": "LL,RL,LR"})]


def test_the_instrumental_fringe_fit_keeps_a_hand_alive_once_the_surveys_are_gone(monkeypatch):
    """V589C: the third pass drops the fringe surveys and does not survey the flagged data again; KE's LCP then had no
    scalar-bandpass solution and was flagged, while the instrumental (sbd) fit had it at SNR ~45 in all 8 subbands."""
    from types import SimpleNamespace

    import numpy as np

    import vlbipy.solvers.apply as apply_module
    from vlbipy.models import CalTable

    obs, calls = _observation(monkeypatch)
    obs._snr_surveys.clear()
    obs.gaintables[:] = [CalTable(cal_type="sbd", path="/nowhere/TS01.sbd")]
    snr = np.full((16, 1, 8), 45.0)                     # 2 antennas x 8 subbands; params: 4 per hand
    snr[8:, :, 4:] = 2.0                                # BB's LCP: noise only
    table = SimpleNamespace(antenna_names=np.array(["AA", "BB"]), antenna1=np.repeat([0, 1], 8), snr=snr,
                            flag=np.zeros_like(snr, dtype=bool))
    monkeypatch.setattr(apply_module, "load_caltable", lambda path: table)
    levels = {"AA": {"ratio": None, "pairs": 0, "solved": {"RR": 8, "LL": 0}},
              "BB": {"ratio": None, "pairs": 0, "solved": {"RR": 8, "LL": 0}}}
    assert obs.flag.weak_polarizations_from_gains(levels) == {"BB": "LL"}     # AA's LCP: detected, left alone
    assert calls == [("manual", {"antenna": "BB", "correlation": "LL,RL,LR"})]
