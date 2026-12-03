"""Amplitude corrections the calibrators agree on (vlbipy.solvers.ampcal) and the Tsys-excess flags."""
import numpy as np
import pytest

from vlbipy.flag_cmd import tsys_excess_commands, tsys_excess_ranges
from vlbipy.solvers import ampcal


def _scan(gains, *, flux=1.0, noise=0.0, seed=0, structure=None):
    """One scan of every baseline and subband: |V| = flux * structure(baseline) * exp(g_i,s + g_j,s)."""
    rng = np.random.default_rng(seed)
    nant, nspw = gains.shape
    a1, a2, sp, vis, w = [], [], [], [], []
    for i in range(nant):
        for j in range(i + 1, nant):
            level = flux * (structure[i, j] if structure is not None else 1.0)
            for s in range(nspw):
                amp = level * np.exp(gains[i, s] + gains[j, s]) * (1 + noise * rng.normal())
                a1.append(i); a2.append(j); sp.append(s); vis.append(amp * np.exp(0.3j)); w.append(1e4)
    return np.array(a1), np.array(a2), np.array(sp), np.array(vis), np.array(w)


def test_subband_gains_of_one_scan_whatever_the_flux_and_structure():
    rng = np.random.default_rng(1)
    truth = rng.normal(0, 0.05, (5, 4))
    truth -= truth.mean(axis=1, keepdims=True)
    structure = rng.uniform(0.2, 1.0, (5, 5))
    x, sigma = ampcal.scan_subband_gains(*_scan(truth, flux=3.0, structure=structure), nant=5, nspw=4)
    assert np.allclose(x, truth, atol=1e-6) and np.all(sigma > 0)


def test_static_levels_keep_only_significant_offsets_and_centre_them():
    truth = np.zeros((4, 4)); truth[1] = [0.05, -0.05, 0.03, -0.03]
    scans = [ampcal.scan_subband_gains(*_scan(truth, noise=0.002, seed=k), nant=4, nspw=4) for k in range(20)]
    measured = {"R": {"time": np.arange(20.0), "x": np.array([s[0] for s in scans]),
                      "sigma": np.array([s[1] for s in scans])}}
    level = ampcal.static_levels([measured])["R"]
    assert np.allclose(level[1], truth[1], atol=0.005)
    assert np.allclose(level.sum(axis=1), 0) and np.all(np.abs(level[[0, 2, 3]]) < 0.005)


def test_consensus_keeps_the_smallest_common_departure():
    a = np.array([0.20, 0.10, -0.05, 0.02, np.nan])
    b = np.array([0.18, -0.10, -0.08, 0.025, 0.1])
    out = ampcal.consensus([a, b], min_change=0.03)
    assert out.tolist() == [pytest.approx(0.18), 0.0, pytest.approx(-0.05), 0.0, 0.0]
    assert np.all(ampcal.consensus([a], min_change=0.0) == 0)        # one calibrator: nothing to agree on


def test_smooth_is_a_weighted_running_mean():
    t = np.arange(10) * 100.0
    out = ampcal.smooth(t, np.arange(10.0), np.ones(10), np.array([450.0, 5000.0]), window=300.0)
    assert out[0] == pytest.approx(4.5) and np.isnan(out[1])


def test_interpolate_between_scans_and_not_across_gaps():
    t = np.array([0.0, 600.0, 1200.0, 5000.0])
    v = np.array([0.0, 0.6, 1.2, 5.0])
    out, err = ampcal.interpolate(t, v, np.ones(4), np.array([300.0, 600.0, 1500.0, 2500.0, 4500.0, 9000.0]),
                                  max_gap=1800.0, error=True)
    assert out[:2].tolist() == [pytest.approx(0.3), pytest.approx(0.6)]
    assert err[0] == pytest.approx(np.sqrt(0.5)) and err[1] == pytest.approx(1.0)
    # 1200 -> 5000 s is a gap: 1500 s takes the scan at 1200 s, 4500 s the one at 5000 s, 2500 s nothing
    assert out[2] == pytest.approx(1.2) and np.isnan(out[3]) and out[4] == pytest.approx(5.0)
    assert np.isnan(out[5])                                              # long after the last scan


def test_an_episode_is_corrected_from_its_first_scans():
    """V589B AT, 7.97 h: the half-band step starts between two scans. Each calibrator interpolated between its own
    scans and the two combined, the correction is complete from the second scan inside the episode on (at the first,
    half: the other calibrator's interpolation), not 13 min late as with smoothed curves."""
    nant, nspw = 3, 4
    step = np.array([0.2, 0.2, -0.2, -0.2])
    static = {"R": np.zeros((nant, nspw))}

    def measured(times):
        x = np.zeros((times.size, nant, nspw))
        x[times >= 3550, 0] = step
        return {"R": {"time": times, "x": x, "sigma": np.full(x.shape, 0.01)}}
    a, b = np.arange(0, 7200, 600.0), np.arange(300, 7200, 600.0)
    grid = np.unique(np.concatenate([a, b]))
    shape = ampcal.subband_time_behaviour([measured(a), measured(b)], static, grid, window=1800.0,
                                          min_change=0.01)["R"]
    assert np.allclose(shape[grid >= 3900, 0], step)
    # at the first scan inside, the other calibrator's interpolation (half the step) disagrees: the smaller
    assert np.allclose(shape[grid == 3600, 0], step / 2)
    assert np.allclose(shape[grid < 2700, 0], 0) and np.allclose(shape[:, 1:], 0)


def test_combine_averages_what_agrees_and_limits_what_does_not():
    a = np.array([0.20, 0.25, 0.25, 0.10, np.nan])
    b = np.array([0.22, 0.50, -0.30, -0.11, 0.1])
    e = np.full(5, 0.02)
    out = ampcal.combine([a, b], [e, e])
    assert out[0] == pytest.approx(0.21)                  # within the errors: the mean
    assert out[1] == pytest.approx(0.25)                  # x1.25 vs x1.6 (V589D KE): the smaller
    assert out[2] == 0.0 and out[3] == 0.0                # opposite ways
    assert np.isnan(out[4])


def test_solutions_collapse_repeated_rows():
    t = np.arange(8.0)
    v = np.array([1, 1, 1, 2, 2, 3, 3, 3], dtype=float)
    times, values = ampcal.solutions(t, v)
    assert times.tolist() == [1.0, 3.5, 6.0] and values.tolist() == [1.0, 2.0, 3.0]


def test_an_episode_one_calibrator_sees_twice_as_large_is_not_cut():
    """V589D KE: x1.25 on J1355, x1.6 on J1346 for hours; a ratio test closed the gate for 40 min of it."""
    grid = np.arange(0, 14400, 300.0)
    bump = np.where((grid > 3600) & (grid < 10800), 1.0, 0.0)
    trends = np.stack([0.22 * bump, 0.47 * bump])
    errors = np.full(trends.shape, 0.01)
    gate = ampcal.episodes(trends, errors, grid, window=1800.0, min_change=0.03)
    inside = (grid > 3600) & (grid < 10800)
    assert gate[inside].all()
    assert np.allclose(np.where(gate, ampcal.combine(trends, errors), 0)[inside], 0.22)


def test_covered_keeps_only_scans_where_the_antenna_has_data():
    """V589D HB: the selfampt tables hold 1.000 at every scan HB missed; only scans with its data count."""
    x = np.zeros((4, 2, 8))
    x[1, 1] = np.nan                                     # HB absent from the second scan
    measured = {"antennas": ["AT", "HB"], "R": {"time": np.array([0.0, 600.0, 1200.0, 1800.0]), "x": x}}
    t = np.array([10.0, 590.0, 610.0, 1210.0, 3000.0])
    assert ampcal.covered(t, "HB", measured).tolist() == [True, False, False, True, False]
    assert ampcal.covered(t, "AT", measured).tolist() == [True, True, True, True, False]
    assert not ampcal.covered(t, "KE", measured).any()
    assert ampcal.covered(t, "HB", None).all()


def test_episode_gate_needs_half_the_subbands_and_widens():
    grid = np.arange(0, 6000, 300.0)
    trends = np.zeros((2, grid.size, 1, 4))
    trends[:, 10:12, 0, :3] = 0.1                       # 3 of 4 subbands, both calibrators, 3000-3300 s
    errors = np.full(trends.shape, 0.01)
    gate = ampcal.episodes(trends, errors, grid, window=1200.0, min_change=0.01, subband_axis=2)
    assert gate[:, 0].tolist() == [abs(t - 3000) <= 600 or abs(t - 3300) <= 600 for t in grid]
    trends[:, 10:12, 0, 1:3] = 0.0                      # 1 of 4: no episode
    assert not ampcal.episodes(trends, errors, grid, window=1200.0, min_change=0.01, subband_axis=2).any()


def test_subband_time_behaviour_needs_both_calibrators():
    """V589B AT in the rain: the lower subbands up, the upper down, on both phase calibrators; a third antenna's
    departure seen by one calibrator only (its model) is not kept."""
    grid = np.arange(0, 7200, 600.0)
    static = {"R": np.zeros((3, 4))}

    def measured(rain_sign, odd):
        x = np.zeros((grid.size, 3, 4)); late = grid >= 3600
        x[late, 0] = [0.07, 0.07, -0.07, -0.07]
        x[:, 2] = odd
        return {"R": {"time": grid, "x": x, "sigma": np.full(x.shape, 0.01)}}
    refs = [measured(1, [0.05, -0.05, 0.0, 0.0]), measured(1, [-0.05, 0.05, 0.0, 0.0])]
    shape = ampcal.subband_time_behaviour(refs, static, grid, window=1.0, min_change=0.01)["R"]
    assert np.allclose(shape[grid >= 3600, 0], [0.07, 0.07, -0.07, -0.07])
    assert np.allclose(shape[grid < 3600, 0], 0) and np.allclose(shape[:, 2], 0)


def _syscal(values, antennas=("AT", "PA")):
    t = np.arange(values.shape[1]) * 60.0
    rows = [(a, s, t, values[a]) for a in range(len(antennas)) for s in range(2)]
    return {"time": np.concatenate([r[2] for r in rows]), "antenna": np.concatenate([np.full(t.size, r[0]) for r in rows]),
            "spw": np.concatenate([np.full(t.size, r[1]) for r in rows]),
            "tsys": np.concatenate([np.stack([r[3], r[3]], 1) for r in rows]), "antennas": np.array(antennas)}


def test_tsys_excess_ranges_and_commands():
    at = np.full(120, 60.0); at[60:90] = 400.0                    # rain: x6.7 for 30 min
    pa = np.full(120, 1.0)                                         # nominal: never departs
    ranges = tsys_excess_ranges(_syscal(np.array([at, pa])), factor=4.0)
    assert len(ranges) == 1 and ranges[0][0] == "AT"
    assert ranges[0][1] == pytest.approx(60 * 60.0 - 30.0) and ranges[0][2] == pytest.approx(89 * 60.0 + 30.0)
    command = tsys_excess_commands(ranges, ["TGT", "CHK"])[0]
    assert "antenna='AT'" in command and "field='TGT,CHK'" in command and "reason='TSYS_EXCESS'" in command
    assert tsys_excess_ranges(_syscal(np.array([at, pa])), factor=10.0) == []
