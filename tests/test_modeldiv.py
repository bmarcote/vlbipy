"""Model division: a source model judged by how point-like the visibilities become once divided by it."""
from __future__ import annotations

import numpy as np
import pytest

from vlbipy.modeldiv import (MAS, Visibilities, apply_gains, closure_amplitude_stats, closure_phase_stats, divide,
                             evaluate, noise_scale, point_metrics, point_selfcal, residual_size, solve_point_gains)

FREQS = np.array([1.60e9, 1.64e9])


def gaussian(u, v, flux, x_mas, y_mas, fwhm_mas):
    """Visibility of a circular Gaussian at (x east, y north) mas; difmap's sign: exp(+2 pi i (u x + v y))."""
    x, y, theta = x_mas / MAS, y_mas / MAS, fwhm_mas / MAS
    q2 = u * u + v * v
    return flux * np.exp(-(np.pi * theta) ** 2 * q2 / (4 * np.log(2))) * np.exp(2j * np.pi * (u * x + v * y))


def simulate(components, *, nant=7, nscan=6, nint=10, sigma=0.02, seed=1, gains=True):
    """Earth-rotation tracks of ``nant`` stations at 50 deg declination; per-integration random phases and per-scan
    amplitude errors when ``gains``. Returns (data, truth model visibilities, true gains)."""
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-4e6, 4e6, (nant, 3))
    xyz[:, 2] *= 0.5
    dec = np.radians(50.0)
    rows = []
    for s in range(nscan):
        for i in range(nint):
            hour = -5.0 + 10.0 * (s + i / (nint * 1.5)) / nscan
            h = np.radians(15.0 * hour)
            for a in range(nant):
                for b in range(a + 1, nant):
                    bx, by, bz = xyz[b] - xyz[a]
                    u = np.sin(h) * bx + np.cos(h) * by
                    v = -np.sin(dec) * np.cos(h) * bx + np.sin(dec) * np.sin(h) * by + np.cos(dec) * bz
                    rows.append((s, s * 1000.0 + 30.0 * i, a, b, u, v))
    scan, time, a1, a2, u_m, v_m = (np.array(col) for col in zip(*rows))
    u = u_m[:, None] * FREQS[None, :] / 2.998e8
    v = v_m[:, None] * FREQS[None, :] / 2.998e8
    truth = sum(gaussian(u, v, *c) for c in components)
    nt = len(np.unique(time))
    tindex = np.unique(time, return_inverse=True)[1]
    g = np.ones((nt, len(FREQS), nant), dtype=complex)
    if gains:
        g = np.exp(1j * rng.uniform(-np.pi, np.pi, (nt, len(FREQS), nant)))
        amp = 1.0 + 0.15 * rng.standard_normal((nscan, len(FREQS), nant))
        g = g * amp[np.array([scan[tindex == t][0] for t in range(nt)])]
    corrupted = g[tindex, :, a1] * np.conj(g[tindex, :, a2]) * truth
    noise = sigma * (rng.standard_normal(truth.shape) + 1j * rng.standard_normal(truth.shape))
    data = Visibilities(vis=corrupted + noise, weight=np.full(truth.shape, 1.0 / sigma ** 2), time=time,
                        ant1=a1, ant2=a2, u=u, v=v, scan=scan, antennas=[f"A{i}" for i in range(nant)])
    return data, truth, g


CORE_JET = [(1.0, 0.0, 0.0, 1.0), (0.3, 3.0, 2.0, 1.5)]


def model_of(data, components):
    return sum(gaussian(data.u, data.v, *c) for c in components)


def test_the_right_model_leaves_a_unit_point_and_noise_only_closures():
    data, truth, _ = simulate(CORE_JET)
    report = evaluate(data, model_of(data, CORE_JET), noise=1.0)
    assert 0.7 < report["closure_phase"]["chi2_reduced"] < 1.4
    assert 0.6 < report["closure_amplitude"]["chi2_reduced"] < 1.5
    point = report["point"]
    assert point["coherence"] > 0.97 and abs(point["flux_ratio"] - 1.0) < 0.05
    assert abs(point["size"]["theta_mas"]) < 0.3 and point["max_offpeak"] < 0.05
    assert max(abs(x) for x in point["peak_offset_mas"]) < 0.5 * point["resolution_mas"]


def test_a_model_missing_the_jet_shows_in_the_gain_free_closures_and_off_the_peak():
    data, truth, _ = simulate(CORE_JET)
    good = evaluate(data, model_of(data, CORE_JET), noise=1.0)
    core_only = evaluate(data, model_of(data, CORE_JET[:1]), noise=1.0)
    assert core_only["closure_phase"]["chi2_reduced"] > 20 * good["closure_phase"]["chi2_reduced"]
    assert core_only["closure_amplitude"]["chi2_reduced"] > 5 * good["closure_amplitude"]["chi2_reduced"]
    assert core_only["point"]["max_offpeak"] > 4 * good["point"]["max_offpeak"]


def test_a_too_compact_model_leaves_the_missing_size_in_the_residual_gaussian():
    source = [(1.0, 0.0, 0.0, 2.0)]
    data, truth, _ = simulate(source, sigma=0.005)
    ratio = divide(data, model_of(data, [(1.0, 0.0, 0.0, 1.2)]))
    # Fitted with an amplitude gain per antenna and scan (closure-amplitude information): the 15% gain errors of
    # the simulation neither bias nor absorb it.
    size = residual_size(ratio)
    assert size["theta_mas"] == pytest.approx(np.sqrt(2.0 ** 2 - 1.2 ** 2), rel=0.05)
    assert size["chi2_reduced"] < 1.5
    # Without the gains, their errors read as structure; an amplitude self-cal against a point absorbs the size.
    assert residual_size(ratio, gains=False)["chi2_reduced"] > 100
    calibrated, _ = point_selfcal(ratio)
    assert 0 < residual_size(calibrated, gains=False)["theta_mas"] < 0.95 * size["theta_mas"]
    assert closure_amplitude_stats(ratio)["chi2_reduced"] > 10
    # Too extended: the residual "size" is imaginary (theta^2 < 0).
    ratio = divide(data, model_of(data, [(1.0, 0.0, 0.0, 2.5)]))
    assert residual_size(ratio)["theta2_mas2"] == pytest.approx(2.0 ** 2 - 2.5 ** 2, rel=0.05)


def test_point_selfcal_of_the_divided_data_is_selfcal_against_the_model():
    """sum w|M|^2 |V/M - g g*|^2 = sum w |V - g g* M|^2: the same gains and the same residual."""
    data, truth, _ = simulate(CORE_JET, seed=3)
    model = model_of(data, CORE_JET[:1])                         # a wrong model: what matters is the identity
    ratio = divide(data, model)
    gains = solve_point_gains(ratio, solint=0.0, amplitude=True)
    groups = np.unique(data.time, return_inverse=True)[1]
    product = gains[groups, :, data.ant1] * np.conj(gains[groups, :, data.ant2])
    direct = np.sum(data.weight * np.abs(data.vis - product * model) ** 2)
    divided = np.sum(ratio.weight * np.abs(ratio.vis - product) ** 2)
    assert divided == pytest.approx(direct, rel=1e-9)
    # And a gain perturbation increases both identically: the minimum is the same.
    bumped = product * np.exp(0.05j)
    assert np.sum(ratio.weight * np.abs(ratio.vis - bumped) ** 2) > divided


def test_closures_do_not_depend_on_the_gains():
    clean, _, _ = simulate(CORE_JET, gains=False, seed=4)
    dirty, _, _ = simulate(CORE_JET, gains=True, seed=4)
    model = model_of(clean, CORE_JET[:1])
    a = closure_phase_stats(divide(clean, model))
    b = closure_phase_stats(divide(dirty, model))
    assert a["rms_deg"] == pytest.approx(b["rms_deg"], rel=0.15)
    a = closure_amplitude_stats(divide(clean, model))
    b = closure_amplitude_stats(divide(dirty, model))
    assert a["rms"] == pytest.approx(b["rms"], rel=0.2)


def test_noise_scale_reads_the_noise_from_time_differences():
    data, _, _ = simulate(CORE_JET, gains=False, sigma=0.02)
    assert noise_scale(data) == pytest.approx(1.0, abs=0.08)
    wrong = Visibilities(**{**data.__dict__, "weight": data.weight * 4.0})
    assert noise_scale(wrong) == pytest.approx(2.0, rel=0.08)


def test_a_shifted_model_moves_the_peak_of_the_divided_image():
    source = [(1.0, 0.0, 0.0, 0.5)]
    data, _, _ = simulate(source, gains=False, sigma=0.005)
    ratio = divide(data, model_of(data, [(1.0, -1.0, 0.0, 0.5)]))  # model 1 mas west of the source
    # No self-cal: a shift is antenna-separable, so any phase self-cal would absorb it.
    metrics = point_metrics(ratio, npix=64, oversample=6.0)
    assert metrics["peak_offset_mas"][0] == pytest.approx(1.0, abs=metrics["resolution_mas"] / 6.0 + 0.05)
    assert abs(metrics["peak_offset_mas"][1]) <= metrics["resolution_mas"] / 6.0 + 0.05


def test_convolving_a_model_with_the_residual_gaussian_gives_the_source_size():
    from vlbipy.modelstudy import convolve_model
    source = [(1.0, 0.0, 0.0, 2.0)]
    data, _, _ = simulate(source, sigma=0.005)
    model = [{"type": "gauss", "flux": 1.0, "x": 0.0, "y": 0.0, "major": 1.2, "ratio": 1.0, "phi": 0.0}]
    size = residual_size(divide(data, model_of(data, [(1.0, 0.0, 0.0, 1.2)])))
    refined = convolve_model(model, np.asarray(size["quad"]))
    assert refined[0]["major"] == pytest.approx(2.0, rel=0.03) and refined[0]["ratio"] == pytest.approx(1.0, abs=0.1)
    # A delta becomes the residual Gaussian itself; an elliptical kernel keeps its orientation.
    kernel = np.array([[4.0, 0.0], [0.0, 1.0]]) * 1e-16
    out = convolve_model([{"type": "delta", "flux": 1.0, "x": 0.0, "y": 0.0}], kernel)[0]
    assert out["type"] == "gauss" and out["ratio"] == pytest.approx(0.5, rel=1e-6)
    assert abs(abs(out["phi"]) - 90.0) < 1e-6                               # major axis east-west (along u)
    # Deconvolution stops at a delta.
    shrunk = convolve_model(model, -np.asarray(size["quad"]) * 10)
    assert shrunk[0]["type"] == "delta"


def test_model_shift_finds_the_offset_between_model_and_truth():
    from vlbipy.modelstudy import model_shift
    truth = [(1.0, 0.0, 0.0, 0.5), (0.4, 3.0, -2.0, 1.0)]
    data, _, _ = simulate(truth, sigma=0.01)
    moved = [(f, x - 7.3, y + 12.1, s) for f, x, y, s in truth]
    dx, dy = model_shift(model_of(data, truth), model_of(data, moved), data)[0]
    assert dx == pytest.approx(7.3, abs=0.05) and dy == pytest.approx(-12.1, abs=0.05)
