"""AI mode (vlbipy.ai): antenna decomposition, noise estimation, Tsys assessment and repair plan,
distribution tests, the decision forest and the rule base - on synthetic data with known answers."""
import numpy as np
import pytest

from vlbipy.ai import antenna, distributions, features, knowledge, model, tsys, visstats


def test_solve_antenna_terms_recovers_gains_and_rejects_a_bad_baseline():
    rng = np.random.default_rng(1)
    nant = 6
    truth = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05])
    a1, a2 = np.triu_indices(nant, 1)
    values = truth[a1] + truth[a2] + rng.normal(0, 0.01, a1.size)
    values[3] += 1.0                                       # one baseline-based problem
    res = antenna.solve_antenna_terms(values, np.full(a1.size, 1e4), a1, a2, nant)
    assert np.allclose(res["x"], truth, atol=0.03)
    assert np.nanargmax(np.abs(res["resid"])) == 3         # reported, not forced onto the stations


def _cube(nscan=6, nbin=10, nant=4, nspw=2, amp=1.0, sigma=0.05, gains=None, hand_ratio=None, seed=0):
    """A calibrated cube: point source of ``amp``, antenna amplitude gains (per scan) and hand ratios."""
    rng = np.random.default_rng(seed)
    a1, a2 = np.triu_indices(nant, 1)
    rows = []
    for s in range(nscan):
        for b in range(a1.size):
            for spw in range(nspw):
                for t in range(nbin):
                    rows.append((s, a1[b], a2[b], spw, t))
    rows = np.array(rows)
    n = rows.shape[0]
    g = np.ones((nscan, nant)) if gains is None else np.asarray(gains)
    hr = np.zeros(nant) if hand_ratio is None else np.asarray(hand_ratio)
    signal = amp * g[rows[:, 0], rows[:, 1]] * g[rows[:, 0], rows[:, 2]]
    vec = np.stack([signal * np.exp(0.5 * (hr[rows[:, 1]] + hr[rows[:, 2]])),
                    signal * np.exp(-0.5 * (hr[rows[:, 1]] + hr[rows[:, 2]]))], axis=1).astype(complex)
    vec += sigma * (rng.normal(size=vec.shape) + 1j * rng.normal(size=vec.shape)) / np.sqrt(2)
    count = np.full((n, 2), 100.0)
    return {"field": np.zeros(n, int), "scan": rows[:, 0], "ant1": rows[:, 1], "ant2": rows[:, 2], "spw": rows[:, 3],
            "tbin": rows[:, 0] * 1000 + rows[:, 4], "time": rows[:, 0] * 600.0 + rows[:, 4] * 10.0,
            "uvw": np.zeros((n, 3)), "vec": vec, "power": np.abs(vec) ** 2 + sigma ** 2, "count": count,
            "noise2": np.full((n, 2), sigma ** 2 * 100), "noise2_avg": np.full((n, 2), sigma ** 2),
            "antennas": np.array([f"A{i}" for i in range(nant)]), "field_names": np.array(["CAL"]),
            "spw_freq": np.arange(nspw) * 32e6 + 5e9, "hands": np.array(["RR", "LL"]),
            "column": np.array("CORRECTED_DATA"), "binsec": np.array(10.0), "rho1": np.array([0.0, 0.0])}


def test_gains_vs_time_finds_a_sensitivity_drop_and_hand_ratios():
    gains = np.ones((6, 4))
    gains[3:, 2] = 0.5                                     # antenna 2 loses sensitivity half way
    cube = _cube(gains=gains, hand_ratio=[0.0, 0.1, 0.0, 0.0])
    g = antenna.gains_vs_time(cube, coherent=True)["CAL"]
    x2 = np.nanmean(g["x"][:, 2, :], axis=1)
    assert np.allclose(np.exp(x2[3:] - x2[:3].mean()), 0.5, atol=0.03)
    hr = antenna.hand_ratios(cube, coherent=True, per_spw=False)
    assert hr["x"][0, 1] == pytest.approx(0.1, abs=0.01) and abs(hr["x"][0, 0]) < 0.01


def test_noise_from_time_differences_handles_correlated_channels():
    """Adjacent-channel correlation 0.5 (SFXC): time differences give the per-sample variance, rho1 the rest."""
    rng = np.random.default_rng(2)
    nrow, nchan = 400, 40
    white = (rng.normal(size=(nrow, nchan + 1, 1)) + 1j * rng.normal(size=(nrow, nchan + 1, 1))) / np.sqrt(2)
    v = (white[:, 1:] + white[:, :-1]) / np.sqrt(2)          # unit variance, rho1 = 0.5
    keys = np.repeat(np.arange(20), 20)
    unique = np.arange(20)
    moments = visstats._time_differences(v, np.ones(v.shape, bool), keys, unique)
    sums = {"t1sum": moments["t1sum"], "t1n": moments["t1n"], "t2sum": moments["t2sum"], "t2n": moments["t2n"],
            "d2sum": np.ones((20, 1)), "d2n": np.ones((20, 1))}
    noise2 = visstats._noise2(sums, "DATA")
    assert np.median(noise2) == pytest.approx(1.0, rel=0.1)
    rho1 = np.median((moments["t1c"] / moments["t1cn"]) / (moments["t1sum"] / moments["t1n"]))
    assert rho1 == pytest.approx(0.5, abs=0.05)


def _syscal():
    """Two antennas, two subbands: AA steady both hands; BB RCP noisy, BB spw 1 a nominal constant."""
    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n) * 60.0
    rows = []
    for antenna_id in (0, 1):
        for spw in (0, 1):
            base = 50 + 5 * np.sin(t / 5000.0)
            r = base * (1 + 0.003 * rng.normal(size=n))
            ll = base * (1 + 0.003 * rng.normal(size=n))
            if antenna_id == 1 and spw == 0:
                r = base * (1 + 0.15 * rng.normal(size=n))
            if antenna_id == 1 and spw == 1:
                r = np.full(n, 26.0)
                ll = np.full(n, 26.0)
            rows.append((np.full(n, antenna_id), np.full(n, spw), t, np.stack([r, ll], 1)))
    return {"antenna": np.concatenate([r[0] for r in rows]), "spw": np.concatenate([r[1] for r in rows]),
            "time": np.concatenate([r[2] for r in rows]), "tsys": np.concatenate([r[3] for r in rows]),
            "scan": np.concatenate([np.repeat(np.arange(30), 10)] * 4),
            "field": np.concatenate([np.repeat(np.arange(30) % 2, 10)] * 4), "antennas": np.array(["AA", "BB"])}


def test_tsys_assess_and_plan():
    syscal = _syscal()
    findings = tsys.assess(syscal)
    labels = {(f["antenna"], f["spw"], f["hand"]): set(f["labels"]) for f in findings}
    assert "noisy_hand" in labels[("BB", 0, "R")] and "noisy_hand" not in labels[("BB", 0, "L")]
    assert "nominal" in labels[("BB", 1, "R")] and "nominal" in labels[("BB", 1, "L")]
    assert not labels[("AA", 0, "R")]
    checks = {("BB", 0, 0): {"slope": 0.0, "corr": 0.0, "fast_slope": 0.01, "fast_corr": 0.0, "fast_rms": 0.06}}
    plan = tsys.plan(syscal, findings, checks)
    assert plan[("BB", 0, 0)]["action"] == "substitute" and plan[("BB", 0, 0)]["source_hand"] == 1
    assert plan[("BB", 1, 0)]["window"] == 0.0             # nominal: nothing to smooth
    assert plan[("AA", 0, 0)]["combine_fields"]            # a faint source does not raise the Tsys


def test_tsys_rules_opacity_and_spurious_subband():
    real = {"slope": 2.1, "corr": 0.98}
    assert any(r["label"] == "tsys_undercorrects" for r in knowledge.label(real, "tsys"))
    spurious = {"labels": ["high_subband"], "tsys_real": False}
    assert [r["action"] for r in knowledge.label(spurious, "tsys")] == ["rescale_subband"]


def test_distribution_test_is_calibrated_on_noise_and_finds_injected_problems():
    cube = _cube(amp=0.0, sigma=0.05, seed=5)              # pure noise: no outlier, chi2r ~ 1
    found = distributions.assess(cube)
    assert len(found["bins"]) == 0 and len(found["scans"]) == 0
    assert np.median([b["chi2r"] for b in found["baselines"]]) == pytest.approx(1.0, abs=0.15)
    cube = _cube(amp=1.0, sigma=0.05, seed=6)
    spike = np.flatnonzero((cube["scan"] == 2) & (cube["ant1"] == 0) & (cube["ant2"] == 1) & (cube["spw"] == 0))[4]
    cube["vec"][spike, 0] *= 0.3                            # a dropout
    jump = (cube["scan"] == 4) & (cube["ant1"] == 1) & (cube["ant2"] == 2) & (cube["spw"] == 1)
    cube["vec"][jump, 1] *= np.exp(1j * np.random.default_rng(7).uniform(-np.pi, np.pi, jump.sum()))
    found = distributions.assess(cube)
    assert any(b["scan"] == 2 and b["ant1"] == 0 and b["ant2"] == 1 and b["hand"] == 0 for b in found["bins"])
    assert any(s["scan"] == 4 and s["ant1"] == 1 and s["ant2"] == 2 and s["spw"] == 1 and s["hand"] == 1
               for s in found["scans"])
    commands = distributions.flag_commands(found, cube)
    assert any("scan='4'" in c and "A1&A2" in c and "correlation='LL'" in c for c in commands)


def test_forest_learns_threshold_rules_and_round_trips(tmp_path):
    rng = np.random.default_rng(8)
    X = rng.uniform(0, 1, size=(300, 3))
    X[rng.random(X.shape) < 0.05] = np.nan                 # some missing features
    labels = ["noisy" if (x[0] > 0.6 and not x[1] > 0.5) else "ok" for x in X]
    forest = model.Forest.fit(X, labels, "tsys", n_trees=25)
    accuracy = np.mean([p == lab for p, lab in zip(forest.predict(X), labels)])
    assert accuracy > 0.9
    again = model.Forest.from_dict(forest.to_dict())
    assert again.predict(X[:20]) == forest.predict(X[:20])


def test_feature_rows_and_annotation():
    report = {"per_antenna": {"T6": {"fields": {"PC": {"n": 60, "scan_scatter": 0.01, "trend": -0.9,
                                                       "max_drop": -0.3, "max_rise": 0.9, "range": 1.2}},
                                     "trend_consistent_fields": 1}},
              "array_scan_scatter": {"PC": 0.01}, "tsys": {"findings": []}}
    rows = features.prediagnostic_rows("TEST", report)
    assert rows[0]["label"] == "antenna_sensitivity_trend"
    rows = features.annotate(rows, {"T6@PC": "antenna_sensitivity_drop"}, reviewer="test")
    assert rows[0]["label"] == "antenna_sensitivity_drop" and rows[0]["reviewed_by"] == "test"


def test_scalar_bandpass_levels_the_two_hands(tmp_path, monkeypatch):
    """With level_hands, RCP 10% below LCP on an antenna comes out level; the antenna's Stokes I level stays."""
    from vlbipy.backends.casa import CasaCalibrationOps

    class FakeTable:
        store: dict = {}

        def open(self, path, nomodify=True):
            return True

        def getcol(self, name):
            return FakeTable.store[name].copy()

        def putcol(self, name, value):
            FakeTable.store[name] = np.array(value)

        def close(self):
            pass

    rcp = np.array([0.45, 0.45, 0.45, 0.45])
    lcp = rcp / 0.9
    FakeTable.store.update(CPARAM=np.stack([rcp, lcp])[:, None, :].astype(complex), FLAG=np.zeros((2, 1, 4), bool),
                           ANTENNA1=np.zeros(4, int), SPECTRAL_WINDOW_ID=np.arange(4))
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(FakeTable)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA"])
    ops._normalise_per_antenna(tmp_path, level_hands=True)
    g = np.abs(FakeTable.store["CPARAM"][:, 0, 0])
    corrected = np.array([rcp[0], lcp[0]]) / g                 # CASA divides the data by the gains
    assert corrected[0] == pytest.approx(corrected[1])          # hands level
    assert np.sqrt(g[0] * g[1]) == pytest.approx(1.0)           # Stokes I level untouched


def test_review_patterns_and_shipped_review_file():
    """A review file's patterns (``tsys/UR:*:R``, ``prediagnostic/T6@*``) override the rule labels; the EB104G
    review that ships with vlbipy parses and names labels the feature sets know."""
    import json
    rows = [{"stage": "tsys", "unit": f"UR:{s}:{h}", "label": "ok"} for s in range(3) for h in "RL"]
    rows.append({"stage": "prediagnostic", "unit": "T6@J1031+7441", "label": "ok"})
    review = {"reviewer": "test", "labels": {"tsys/UR:*:R": "noisy_tsys_hand",
                                             "prediagnostic/T6@*": "antenna_sensitivity_trend"}}
    rows = features.apply_review(rows, review)
    assert [r["label"] for r in rows if r["unit"].endswith(":R")] == ["noisy_tsys_hand"] * 3
    assert all(r["label"] == "ok" for r in rows if r["unit"].endswith(":L"))
    assert rows[-1]["label"] == "antenna_sensitivity_trend" and rows[-1]["reviewed_by"] == "test"
    shipped = json.loads((model.DATA_DIR / "EB104G.review.json").read_text())
    assert shipped["experiment"] == "EB104G" and "tsys/SR:5:R" in shipped["labels"]


def test_shipped_model_loads_and_predicts():
    forests = model.load()
    if not forests:
        pytest.skip("no trained model in vlbipy/data/ai")
    rows = features.read_rows(model.DATA_DIR / "EB104G.features.jsonl")
    rows = model.predict_rows(rows, forests)
    tsys_rows = [r for r in rows if r["stage"] == "tsys" and "model_label" in r]
    assert tsys_rows and all(0.0 <= r["model_p"] <= 1.0 for r in tsys_rows)
    noisy = [r for r in tsys_rows if r["unit"] in ("SR:5:R", "SR:6:R", "SR:7:R")]
    assert all(r["model_label"] == "noisy_tsys_hand" for r in noisy)     # it learnt the review


def test_tsys_fill_gaps_from_neighbours():
    """Flagged Tsys samples near good ones are filled (RM015 WB spw1: unphysical values on the bandpass scan)."""
    times = np.arange(0.0, 3600.0, 15.0)
    n = times.size
    fparam = np.full((n, 1, 1), 50.0)
    fparam[:, 0, 0] += times / 360.0                 # 50 -> 60 K ramp
    flags = np.zeros((n, 1, 1), bool)
    flags[:8, 0, 0] = True                           # start of the run: only good samples after
    flags[100:105, 0, 0] = True                      # short gap: interpolated
    flags[150:200, 0, 0] = True                      # 750 s gap: every sample within 375 s of a good one
    fparam[0:8, 0, 0] = 0.7
    rows = np.arange(n)
    expected = 50.0 + times / 360.0
    filled = tsys._fill_gaps(fparam, flags, rows, times, 0)
    assert filled == 8 + 5 + 50
    assert not flags.any()
    assert np.allclose(fparam[:8, 0, 0], expected[8])
    assert np.allclose(fparam[100:105, 0, 0], expected[100:105])
    # A gap longer than twice the limit keeps its middle flagged.
    flags = np.zeros((n, 1, 1), bool)
    flags[10:200, 0, 0] = True                       # 2850 s
    filled = tsys._fill_gaps(fparam, flags, rows, times, 0, max_gap=600.0)
    assert 0 < filled < 190
    assert flags[100, 0, 0]


def test_amplitude_departure_with_flagged_neighbours_is_judged_against_the_whole_observation():
    """An antenna back for one scan between flagged ones, with no signal (EF in RM015 scan 38), is still found,
    and an antenna departing on three baselines in one scan is flagged there as a whole."""
    from vlbipy.ai import distributions
    nscan = 14
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    rows = {"scan": [], "ant1": [], "ant2": [], "vec": []}
    for scan in range(1, nscan + 1):
        for a1, a2 in pairs:
            value = 0.32
            if 0 in (a1, a2) and scan in (4, 5, 6, 8, 9, 10):
                value = np.nan                               # antenna 0 flagged around scan 7
            elif 0 in (a1, a2) and scan == 7:
                value = 0.02                                 # ... and back for scan 7 without signal
            rows["scan"].append(scan)
            rows["ant1"].append(a1)
            rows["ant2"].append(a2)
            rows["vec"].append(value)
    vec = np.asarray(rows["vec"], dtype=np.complex128)
    n = vec.size
    cube = {"field": np.zeros(n, int), "field_names": ["CAL"], "antennas": ["A", "B", "C", "D"],
            "ant1": np.asarray(rows["ant1"]), "ant2": np.asarray(rows["ant2"]), "scan": np.asarray(rows["scan"]),
            "vec": np.stack([vec, vec], axis=1), "noise2_avg": np.full((n, 2), 1e-6),
            "noise2": np.full((n, 2), 1e-6), "count": np.ones((n, 2)), "power": np.abs(np.stack([vec, vec], 1)) ** 2,
            "column": "CORRECTED_DATA", "hands": ["RR", "LL"], "binsec": 10.0}
    found = distributions.amplitude_departures(cube, fields=["CAL"])
    assert {(f["scan"], f["ant1"], f["ant2"]) for f in found} == {(7, 0, 1), (7, 0, 2), (7, 0, 3)}
    commands = distributions.flag_commands({"bins": [], "scans": [], "spws": []}, cube, departures=found)
    assert sorted(commands) == sorted(f"mode='manual' scan='7' antenna='A' correlation='{h}' "
                                      "reason='AI_AMPLITUDE_DEPARTURE'" for h in ("RR", "LL"))


def test_subband_only_tsys_excursion_the_data_do_not_follow_is_levelled_across_subbands():
    """RM015 WB spw1: one subband's Tsys rises x30 for hours, the raw amplitudes do not move -> level it."""
    from vlbipy.ai import tsys
    ntime, nspw = 60, 4
    time = np.repeat(np.arange(ntime) * 60.0, nspw)
    spw = np.tile(np.arange(nspw), ntime)
    common = np.repeat(np.linspace(1.0, 1.4, ntime), nspw)
    level = np.array([30.0, 40.0, 50.0, 60.0])[spw]
    value = level * common
    value[(spw == 1) & (time >= 1200) & (time < 2400)] *= 30.0
    syscal = {"time": time, "antenna": np.zeros(time.size, int), "spw": spw,
              "tsys": np.stack([value, value], axis=1), "scan": np.ones(time.size, int),
              "field": np.zeros(time.size, int), "antennas": np.array(["WB"])}
    findings = {(f["spw"], f["hand"]): f for f in tsys.assess(syscal)}
    assert "subband_excursion" in findings[(1, "R")]["labels"]
    assert np.exp(findings[(1, "R")]["subband_excursion"]) == pytest.approx(30.0, rel=1e-6)
    assert "subband_excursion" not in findings[(0, "R")]["labels"]
    checks = {("WB", 1, h): {"slope": 0.01, "corr": 0.05, "fast_slope": 0.0, "fast_corr": 0.0, "fast_rms": 0.2}
              for h in (0, 1)}
    decisions = tsys.plan(syscal, list(findings.values()), checks)
    assert decisions[("WB", 1, 0)].get("level_across_subbands") is True
    assert "tsys.subband_excursion_not_in_data" in decisions[("WB", 1, 0)]["rules"]
    # Followed by the raw data (slope ~1): real, not levelled.
    checks = {("WB", 1, h): {"slope": 0.95, "corr": 0.97, "fast_slope": 0.9, "fast_corr": 0.9, "fast_rms": 0.2}
              for h in (0, 1)}
    assert not tsys.plan(syscal, list(findings.values()), checks)[("WB", 1, 0)].get("level_across_subbands")


def test_one_opacity_exponent_per_antenna_and_hand():
    """V589B AT: exponents fitted subband by subband (1.58-1.86) put ~20 % steps between subbands at a Tsys six
    times its quiet level; the median of the antenna's subbands applies to all of them."""
    from vlbipy.ai import tsys
    ntime, nspw = 120, 4
    time = np.repeat(np.arange(ntime) * 60.0, nspw)
    spw = np.tile(np.arange(nspw), ntime)
    value = 60.0 * np.repeat(np.linspace(1.0, 6.0, ntime), nspw)
    syscal = {"time": time, "antenna": np.zeros(time.size, int), "spw": spw, "tsys": np.stack([value, value], 1),
              "scan": np.ones(time.size, int), "field": np.zeros(time.size, int), "antennas": np.array(["AT"])}
    findings = tsys.assess(syscal)
    slopes = {0: 1.58, 1: 1.64, 2: 1.80, 3: 1.86}
    checks = {("AT", s, h): {"slope": slopes[s], "corr": 0.98, "fast_slope": 0.5, "fast_corr": 0.9, "fast_rms": 0.1}
              for s in range(nspw) for h in (0, 1)}
    decisions = tsys.plan(syscal, findings, checks)
    exponents = [decisions[("AT", s, 0)]["exponent"] for s in range(nspw)]
    assert exponents == [pytest.approx(1.72)] * nspw
    # The rule fired in one subband of four only: not applied.
    checks = {key: dict(c, slope=1.0 if key[1] else 1.8) for key, c in checks.items()}
    decisions = tsys.plan(syscal, findings, checks)
    assert all("exponent" not in decisions[("AT", s, 0)] for s in range(nspw))
