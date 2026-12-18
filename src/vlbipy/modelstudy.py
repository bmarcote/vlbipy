"""Which calibrator model is reliable? Candidate models judged by model division, in and out of sample.

``python -m vlbipy.modelstudy SPLIT.ms [SPLIT.ms ...] --out DIR`` builds, for each calibrated single-source split,
the models the pipeline can make with difmapy, plus one refined by division:

* ``point``: a delta at the phase centre (flux: the median amplitude of the shortest tenth of the baselines);
* ``gauss1``: one circular Gaussian, phase self-calibrated down the pipeline's ladder (its starting model);
* ``gaussN``: up to :data:`MAX_COMPONENTS` Gaussians (``fit_image_model``, the pipeline's structured model);
* ``clean``: hybrid mapping (windowed CLEAN + phase self-cal cycles, ``clean_selfcal``);
* ``<model>+div``: ``gaussN`` and ``clean`` convolved with the residual Gaussian that division leaves
  (:func:`vlbipy.modeldiv.residual_size`, gain-free), repeated until it is below a tenth of the resolution: a model
  error of size is the one error division measures directly, and a convolution corrects it (``M <- M x R`` with
  ``R`` the fitted Gaussian).

Every model is then judged on the data it was built from (closure phases and amplitudes of ``V/M``, residual
size, point-likeness after a point-source self-cal of ``V/M``) and, as the benchmark of reliability, out of sample:
built on the even scans and judged on the odd ones, and the other way round (2-fold cross-validation of the
gain-free closure statistics; leave one scan out with two or three scans). A model that is right fits data it has
not seen; one that only absorbed noise or calibration errors does not. The question the study answers is whether
the in-sample division metrics rank the models the way the held-out data do - better than the self-cal residual
(``point.excess``, which by the identity of :mod:`vlbipy.modeldiv` is the self-cal chi-squared against ``M``) does.

:func:`truth_study` repeats it on a synthetic copy of a split that holds a known structure (:func:`synthesize`),
where each model's real damage is known: the gain errors it imprints on the fields that take its calibration
(:func:`induced_errors`).

Writes ``<out>/<split stem>.modelstudy.json`` and a summary table on stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .modeldiv import MAS, Visibilities, evaluate, closure_amplitude_stats, closure_phase_stats, divide, \
    noise_scale, residual_size, resolution_mas

#: Most Gaussians of the ``gaussN`` model (the pipeline's ``[selfcal].model_components`` default).
MAX_COMPONENTS = 5
#: Division refinement stops once the residual Gaussian is below this fraction of the resolution.
REFINE_STOP = 0.1
REFINE_MAX_ITER = 6


def _difmap():
    from .backends import difmap
    return difmap


def load(split_ms: str):
    """The split in difmapy as the pipeline loads it (IF-averaged, robust 0, default map)."""
    return _difmap().load(str(split_ms), average_channels=True)


def components(obs) -> list[dict]:
    """The model of a session as plain dicts (difmapy's own)."""
    return [dict(c) for c in obs.model]


def set_model(obs, model: list[dict]) -> None:
    """Replace the model of ``obs`` by ``model`` (difmapy component dicts)."""
    obs.clrmod()
    rows = [(c.get("type", "delta"), float(c["flux"]), float(c.get("x", 0.0)), float(c.get("y", 0.0)),
             float(c.get("major", 0.0)), float(c.get("ratio", 1.0)), float(c.get("phi", 0.0)),
             float(c.get("freq0", 0.0)), float(c.get("spcind", 0.0))) for c in model]
    core = obs._core
    if hasattr(core, "set_model"):
        try:
            core.set_model(rows)
            return
        except Exception:  # noqa: BLE001 - another binding: add them one by one
            obs.clrmod()
    for kind, flux, x, y, major, ratio, phi, *_ in rows:
        obs.addcmp(flux, x, y, type=kind, major=major, ratio=ratio, phi=phi)


def flag_scans(obs, keep: set[int]) -> int:
    """Flag every row of ``obs`` outside the scans ``keep`` (difmapy's scan numbering); returns how many."""
    data = Visibilities.from_difmapy(obs)
    rows = np.flatnonzero(~np.isin(data.scan, sorted(keep)))
    if rows.size:
        obs._core.edit_rows(rows.astype(np.int64), True)
    return int(rows.size)


# ---------------------------------------------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------------------------------------------
def _point_model(obs) -> list[dict]:
    data = Visibilities.from_difmapy(obs)
    q = np.hypot(data.u, data.v)
    ok = data.weight > 0
    short = ok & (q <= np.quantile(q[ok], 0.1))
    flux = float(np.median(np.abs(data.vis[short]))) if short.any() else 1.0
    return [{"type": "delta", "flux": flux, "x": 0.0, "y": 0.0}]


def build_candidates(split_ms: str, *, keep_scans: Optional[set[int]] = None, clean: bool = True,
                     log=print) -> dict[str, list[dict]]:
    """The candidate models of a split (see the module docstring), built on ``keep_scans`` only when given."""
    dm = _difmap()
    out: dict[str, list[dict]] = {}
    obs = load(split_ms)
    if keep_scans is not None:
        flag_scans(obs, keep_scans)
    out["point"] = _point_model(obs)
    ladder = dm.selfcal_ladder(dm.scan_lengths(obs))
    dm.fit_starting_model(obs)
    obs, _ = dm.phase_selfcal(obs, ladder)
    out["gauss1"] = components(obs)
    try:
        structured, _ = dm.fit_image_model(obs.copy(), max_components=MAX_COMPONENTS)
        structured, _ = dm.phase_selfcal(structured, ladder)
        out["gaussN"] = components(structured)
    except Exception as exc:  # noqa: BLE001 - keep the others
        log(f"  gaussN failed: {exc}")
    if clean:
        try:
            hybrid, _, info = dm.clean_selfcal(obs.copy(), ladder)
            out["clean"] = components(hybrid)
        except Exception as exc:  # noqa: BLE001
            log(f"  clean failed: {exc}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Division refinement: convolve the model with the residual Gaussian
# ---------------------------------------------------------------------------------------------------------------
def _covariance(component: dict) -> np.ndarray:
    """Image-plane covariance [mas^2] of a difmap component (x east, y north; phi = PA of the major axis, N->E)."""
    if component.get("type", "delta") != "gauss" or not float(component.get("major", 0.0)) > 0:
        return np.zeros((2, 2))
    to_sigma = 1.0 / math.sqrt(8.0 * math.log(2.0))
    s_major = float(component["major"]) * to_sigma
    s_minor = s_major * float(component.get("ratio", 1.0))
    phi = math.radians(float(component.get("phi", 0.0)))
    axis = np.array([math.sin(phi), math.cos(phi)])            # major axis direction (east, north)
    perp = np.array([math.cos(phi), -math.sin(phi)])
    return s_major ** 2 * np.outer(axis, axis) + s_minor ** 2 * np.outer(perp, perp)


def _component_from_covariance(component: dict, cov: np.ndarray) -> dict:
    """``component`` with the Gaussian of covariance ``cov`` (a delta when it collapses)."""
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.clip(values, 0.0, None)
    if values[1] <= 1e-12:
        return {**component, "type": "delta", "major": 0.0, "ratio": 1.0, "phi": 0.0}
    major_axis = vectors[:, 1]
    fwhm = math.sqrt(8.0 * math.log(2.0))
    phi = math.degrees(math.atan2(major_axis[0], major_axis[1]))
    phi = (phi + 90.0) % 180.0 - 90.0
    return {**component, "type": "gauss", "major": fwhm * math.sqrt(values[1]),
            "ratio": math.sqrt(values[0] / values[1]), "phi": phi}


def convolve_model(model: list[dict], quad: np.ndarray) -> list[dict]:
    """``model`` convolved with the Gaussian whose visibility is ``exp(-q^T quad q)`` (``quad`` in wavelength^2;
    negative directions deconvolve, down to deltas). Its image covariance is ``quad / (2 pi^2)`` [rad^2]."""
    delta = np.asarray(quad, dtype=float) / (2.0 * math.pi ** 2) * MAS ** 2
    return [_component_from_covariance(c, _covariance(c) + delta) for c in model]


def refine_by_division(split_ms: str, model: list[dict], *, keep_scans: Optional[set[int]] = None,
                       guarded: bool = True, log=print) -> tuple[list[dict], list[dict]]:
    """Convolve ``model`` with the residual Gaussian of ``V/M`` until it is below :data:`REFINE_STOP` of the
    resolution (or :data:`REFINE_MAX_ITER` times). With ``guarded`` (default) a step is kept only when it lowers the
    closure-amplitude chi-squared of ``V/M`` on the same data: the residual Gaussian also takes up non-closing
    errors and structure no Gaussian describes, and following it blindly made models worse (1013+2449, 3C454.3's
    CLEAN model) where it fixed a modelfit that amplitude self-cal had kept too compact (3C454.3: 577 -> 61).
    Returns the refined model and the history (residual size and closure-amplitude chi-squared per step)."""
    obs = load(split_ms)
    if keep_scans is not None:
        flag_scans(obs, keep_scans)
    data = Visibilities.from_difmapy(obs)
    res = resolution_mas(data)
    history = []
    current = [dict(c) for c in model]
    for _ in range(REFINE_MAX_ITER + 1):
        set_model(obs, current)
        ratio = divide(data, Visibilities.from_difmapy(obs, model=True).vis)
        size = residual_size(ratio)
        chi2 = closure_amplitude_stats(ratio).get("chi2_reduced", float("nan"))
        step = {**{k: v for k, v in size.items() if k != "quad"}, "ca_chi2_reduced": chi2}
        if guarded and history and not chi2 < history[-1]["ca_chi2_reduced"]:
            history.append({**step, "rejected": True})
            current = previous
            break
        history.append(step)
        if len(history) > REFINE_MAX_ITER or not np.isfinite(size.get("theta2_mas2", np.nan)) or \
                max(abs(a) for a in size["axes_mas"]) < REFINE_STOP * res:
            break
        previous, current = current, convolve_model(current, size["quad"])
    return current, history


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------
def model_visibilities(obs, model: list[dict]) -> np.ndarray:
    set_model(obs, model)
    return Visibilities.from_difmapy(obs, model=True).vis


def score_in_sample(split_ms: str, models: dict[str, list[dict]]) -> dict:
    obs = load(split_ms)
    data = Visibilities.from_difmapy(obs)
    noise = noise_scale(data)
    out = {}
    for name, model in models.items():
        report = evaluate(data, model_visibilities(obs, model), noise=noise)
        report["size"] = residual_size(divide(data, model_visibilities(obs, model)))
        report["ncomponents"] = len(model)
        report["model_flux"] = float(sum(c["flux"] for c in model))
        out[name] = report
    return out


def score_held_out(split_ms: str, models: dict[str, list[dict]], scans: set[int], noise: float) -> dict:
    obs = load(split_ms)
    data = Visibilities.from_difmapy(obs)
    rows = np.isin(data.scan, sorted(scans))
    held = data.select(rows)
    held = Visibilities(**{**held.__dict__, "weight": held.weight / noise ** 2})
    out = {}
    for name, model in models.items():
        mvis = model_visibilities(obs, model)[rows]
        ratio = divide(held, mvis)
        out[name] = {"closure_phase": {k: v for k, v in closure_phase_stats(ratio).items() if k != "triangles"},
                     "closure_amplitude": closure_amplitude_stats(ratio),
                     "size": residual_size(ratio)}
    return out


def study(split_ms: str, *, clean: bool = True, cross_validate: bool = True, log=print,
          extra_models: Optional[dict] = None) -> dict:
    t0 = time.time()
    split_ms = str(split_ms)
    log(f"== {Path(split_ms).name}")
    obs = load(split_ms)
    base = Visibilities.from_difmapy(obs)
    scans = sorted(set(int(s) for s in np.unique(base.scan[(base.weight > 0).any(axis=1)])))
    noise = noise_scale(base)
    report = {"split": split_ms, "source": getattr(obs, "source", ""), "antennas": base.antennas,
              "nscans": len(scans), "resolution_mas": resolution_mas(base), "noise_scale": noise}
    models = build_candidates(split_ms, clean=clean, log=log)
    for name in [n for n in ("gaussN", "clean") if n in models]:
        refined, history = refine_by_division(split_ms, models[name], log=log)
        models[f"{name}+div"] = refined
        report.setdefault("refinement", {})[name] = history
    models.update(extra_models or {})
    report["models"] = models
    report["in_sample"] = score_in_sample(split_ms, models)
    log(f"   in-sample done ({time.time() - t0:.0f} s)")
    if cross_validate and len(scans) >= 2:
        # Two folds of alternate scans; with three scans or fewer, leave one scan out.
        nfold = 2 if len(scans) >= 4 else len(scans)
        tests = [set(scans[i::nfold]) for i in range(nfold)]
        report["cross_validation"] = []
        for test in tests:
            train = set(scans) - test
            trained = build_candidates(split_ms, keep_scans=train, clean=clean, log=log)
            for name in [n for n in ("gaussN", "clean") if n in trained]:
                trained[f"{name}+div"], _ = refine_by_division(split_ms, trained[name], keep_scans=train, log=log)
            trained.update(extra_models or {})
            report["cross_validation"].append({"train": sorted(train), "test": sorted(test),
                                               "scores": score_held_out(split_ms, trained, test, noise)})
        log(f"   cross-validation done ({time.time() - t0:.0f} s)")
    report["seconds"] = time.time() - t0
    return report


# ---------------------------------------------------------------------------------------------------------------
# Synthetic truth: a known structure on a real split's coverage, weights, flags and noise
# ---------------------------------------------------------------------------------------------------------------
C_LIGHT = 299792458.0


def predict(model: list[dict], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Visibilities of difmap components at ``u, v`` [wavelengths], difmap's convention
    ``V = sum F exp(+2 pi i (u x + v y))`` (x east, y north, mas) times the Gaussian envelope."""
    out = np.zeros(np.broadcast(u, v).shape, dtype=np.complex128)
    for c in model:
        x, y = float(c.get("x", 0.0)) / MAS, float(c.get("y", 0.0)) / MAS
        term = float(c["flux"]) * np.exp(2j * np.pi * (u * x + v * y))
        major = float(c.get("major", 0.0)) / MAS
        if c.get("type", "delta") == "gauss" and major > 0:
            phi = math.radians(float(c.get("phi", 0.0)))
            along = u * math.sin(phi) + v * math.cos(phi)
            across = u * math.cos(phi) - v * math.sin(phi)
            minor = major * float(c.get("ratio", 1.0))
            term = term * np.exp(-np.pi ** 2 / (4.0 * math.log(2.0)) * ((major * along) ** 2 + (minor * across) ** 2))
        out += term
    return out


def synthesize(split_ms: str, out_ms: str, truth: list[dict], *, seed: int = 1, amp_scan: float = 0.10,
               amp_if: float = 0.03, phase_scan_deg: float = 30.0, phase_step_deg: float = 3.0,
               nonclosing: float = 0.0, nonclosing_static: float = 0.0,
               noise: Optional[float] = None, gains: bool = True) -> dict:
    """Copy ``split_ms`` to ``out_ms`` with ``DATA`` = ``truth`` x antenna gains (+ non-closing errors) + noise.

    The gains: a phase per antenna that starts at an offset of ``phase_scan_deg`` rms in each scan (residuals of
    a fringe fit: uniform random phases leave the first map incoherent and self-cal settles on a source shifted by
    ~180 mas) and walks by ``phase_step_deg`` per integration (smooth, so time differences still measure the
    noise), an amplitude per antenna and scan
    (lognormal ``amp_scan``) and per antenna and spw (``amp_if``), the same in both hands. ``nonclosing``: a complex
    factor ``1 + eps`` per baseline, scan and spw (``eps`` of that rms) - the errors no antenna gain describes;
    ``nonclosing_static``: the same per baseline and spw, constant over the observation (real splits show
    persistent per-baseline offsets of 2-5 %).
    Noise per part ``s / sqrt(WEIGHT_SPECTRUM)``, ``s`` chosen so that difmapy's :func:`noise_scale` of the copy
    equals the real split's (or ``noise`` when given). Cross hands carry noise only. Returns what was done.
    """
    import shutil
    from casacore.tables import table
    rng = np.random.default_rng(seed)
    out_ms = str(out_ms)
    if Path(out_ms).exists():
        shutil.rmtree(out_ms)
    shutil.copytree(split_ms, out_ms)
    with table(out_ms, readonly=False, ack=False) as t:
        uvw = t.getcol("UVW")
        a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
        time_, scan, ddid = t.getcol("TIME"), t.getcol("SCAN_NUMBER"), t.getcol("DATA_DESC_ID")
        shape = t.getcell("DATA", 0).shape
        weight = t.getcol("WEIGHT_SPECTRUM") if "WEIGHT_SPECTRUM" in t.colnames() else \
            np.repeat(t.getcol("WEIGHT")[:, None, :], shape[0], axis=1)
    with table(out_ms + "/DATA_DESCRIPTION", ack=False) as t:
        spw_of = t.getcol("SPECTRAL_WINDOW_ID")
    with table(out_ms + "/SPECTRAL_WINDOW", ack=False) as t:
        freqs = t.getcol("CHAN_FREQ")
    with table(out_ms + "/POLARIZATION", ack=False) as t:
        corr = t.getcol("CORR_TYPE")[0]
    parallel = np.isin(corr, [5, 8, 9, 12])                      # RR LL XX YY
    spw = spw_of[ddid]
    nrow, nchan, ncorr = len(a1), shape[0], shape[1]
    nant = int(max(a1.max(), a2.max())) + 1
    lam = C_LIGHT / freqs[spw]                                   # (nrow, nchan)
    u, v = uvw[:, 0:1] / lam, uvw[:, 1:2] / lam
    truth_vis = predict(truth, u, v)                             # (nrow, nchan)
    # Gains.
    times = np.unique(time_)
    tindex = np.searchsorted(times, time_)
    scans = np.unique(scan)
    sindex = np.searchsorted(scans, scan)
    phase = np.zeros((times.size, nant))
    step = np.radians(phase_step_deg) * rng.standard_normal((times.size, nant))
    scan_of_time = scan[np.unique(time_, return_index=True)[1]]
    for sc in scans:
        idx = np.flatnonzero(scan_of_time == sc)
        phase[idx] = np.radians(phase_scan_deg) * rng.standard_normal(nant) + np.cumsum(step[idx], axis=0)
    amp_s = np.exp(amp_scan * rng.standard_normal((scans.size, nant)))
    nspw = freqs.shape[0]
    amp_i = np.exp(amp_if * rng.standard_normal((nspw, nant)))
    g1 = amp_s[sindex, a1] * amp_i[spw, a1] * np.exp(1j * phase[tindex, a1])
    g2 = amp_s[sindex, a2] * amp_i[spw, a2] * np.exp(1j * phase[tindex, a2])
    signal = truth_vis * (g1 * np.conj(g2))[:, None] if gains else truth_vis
    if nonclosing > 0:
        bkey = (sindex * nspw + spw) * nant * nant + a1 * nant + a2
        ukey, inv = np.unique(bkey, return_inverse=True)
        eps = nonclosing / np.sqrt(2) * (rng.standard_normal(ukey.size) + 1j * rng.standard_normal(ukey.size))
        signal = signal * (1.0 + eps[inv])[:, None]
    if nonclosing_static > 0:
        bkey = spw * nant * nant + a1 * nant + a2
        ukey, inv = np.unique(bkey, return_inverse=True)
        eps = nonclosing_static / np.sqrt(2) * (rng.standard_normal(ukey.size) + 1j * rng.standard_normal(ukey.size))
        signal = signal * (1.0 + eps[inv])[:, None]
    unit = (rng.standard_normal((nrow, nchan, ncorr)) + 1j * rng.standard_normal((nrow, nchan, ncorr)))
    unit /= np.sqrt(np.where(weight > 0, weight, 1.0))

    def write(scale_noise: float, with_signal: bool) -> None:
        data = unit * scale_noise
        if with_signal:
            data[:, :, parallel] += signal[:, :, None]
        with table(out_ms, readonly=False, ack=False) as t:
            t.putcol("DATA", data.astype(np.complex64))

    if noise is None:
        write(1.0, False)
        sim_scale = noise_scale(Visibilities.from_difmapy(load(out_ms)))
        real_scale = noise_scale(Visibilities.from_difmapy(load(split_ms)))
        noise = real_scale / sim_scale
    write(float(noise), True)
    return {"split": str(split_ms), "seed": seed, "amp_scan": amp_scan, "amp_if": amp_if,
            "phase_scan_deg": phase_scan_deg, "phase_step_deg": phase_step_deg, "nonclosing": nonclosing,
            "nonclosing_static": nonclosing_static,
            "noise": float(noise), "truth": truth}


def model_shift(truth_vis: np.ndarray, model_vis: np.ndarray, data: Visibilities, *, npix: int = 1024,
                peaks: int = 1) -> list[tuple[float, float]]:
    """Shifts ``(dx, dy)`` [mas] that align ``model`` with ``truth``: the highest ``peaks`` local maxima of the
    cross-correlation image ``Re sum w T M* exp(-2 pi i (u x + v y))`` (an FFT of the gridded products at a quarter
    of the resolution, each refined by a direct sum on a fine grid around it), best first.
    ``M exp(2 pi i (u dx + v dy))`` is the aligned model. The dirty beam of a few scans has sidelobes within a few
    per cent of its peak, so the highest maximum is not always the right one (3C454.3: 4.5 mas off in y)."""
    from scipy.ndimage import maximum_filter
    ok = data.weight > 0
    u, v = data.u[ok], data.v[ok]
    prod = data.weight[ok] * truth_vis[ok] * np.conj(model_vis[ok])
    cell = resolution_mas(data) / 4.0
    du = 1.0 / (npix * cell / MAS)
    ku = np.rint(np.concatenate([u, -u]) / du).astype(np.int64) % npix
    kv = np.rint(np.concatenate([v, -v]) / du).astype(np.int64) % npix
    grid = np.zeros((npix, npix), dtype=np.complex128)
    np.add.at(grid, (ku, kv), np.concatenate([prod, np.conj(prod)]))
    image = np.fft.fft2(grid).real
    local = (image == maximum_filter(image, size=5, mode="wrap")) & (image > 0)
    order = np.argsort(image[local])[::-1][:max(int(peaks), 1)]
    found = []
    for nx, ny in np.argwhere(local)[order]:
        x0 = (nx if nx < npix // 2 else nx - npix) * cell
        y0 = (ny if ny < npix // 2 else ny - npix) * cell
        for step in (cell / 5.0, cell / 50.0):
            offsets = np.arange(-6, 7) * step
            best = -np.inf
            for dx in offsets:
                for dy in offsets:
                    value = float(np.sum(prod * np.exp(-2j * np.pi * (u * (x0 + dx) + v * (y0 + dy)) / MAS)).real)
                    if value > best:
                        best, bx, by = value, x0 + dx, y0 + dy
            x0, y0 = bx, by
        found.append((float(x0), float(y0), best))
    found.sort(key=lambda f: -f[2])
    return [(x, y) for x, y, _ in found]


def induced_errors(truth_vis: np.ndarray, model_vis: np.ndarray, data: Visibilities) -> dict:
    """The calibration error a model imprints: self-calibrate the noise-free truth against ``model`` (point-source
    self-cal of ``T/M``: phases per integration, amplitudes per scan, the data's weights) and read the baseline gains
    ``h_a h_b*`` it applies, which a target would receive. Returns the flux-scale error (``exp`` of the weighted
    mean of ``ln|h_a h_b|``), the rms of ``ln|h_a h_b|`` about it (~fractional amplitude error per baseline) and the
    rms baseline phase error (deg), after aligning the model on the truth (:func:`model_shift`, reported as
    ``shift_mas``: a position error, which self-cal cannot see and moves the fields that take the phases): of the
    five best cross-correlation peaks, the alignment with the smallest phase error."""
    from .modeldiv import point_selfcal
    truth = Visibilities(**{**data.__dict__, "vis": truth_vis})
    best = None
    for dx, dy in model_shift(truth_vis, model_vis, data, peaks=5):
        aligned = model_vis * np.exp(2j * np.pi * (data.u * dx + data.v * dy) / MAS)
        ratio = divide(truth, aligned)
        calibrated, _ = point_selfcal(ratio)
        ok = (ratio.weight > 0) & (np.abs(calibrated.vis) > 0)
        applied = ratio.vis[ok] / calibrated.vis[ok]
        w = data.weight[ok] * np.abs(truth_vis[ok]) ** 2
        ln = np.log(np.abs(applied))
        mean = float(np.average(ln, weights=w))
        phase = np.angle(applied)
        result = {"flux_scale": float(np.exp(mean)),
                  "amp_rms": float(np.sqrt(np.average((ln - mean) ** 2, weights=w))),
                  "phase_rms_deg": float(np.degrees(np.sqrt(np.average(phase ** 2, weights=w)))),
                  "shift_mas": [dx, dy]}
        if best is None or result["phase_rms_deg"] < best["phase_rms_deg"]:
            best = result
    return best


def truth_study(split_ms: str, truth: list[dict], workdir: str, *, label: str, seed: int = 1,
                nonclosing: float = 0.0, nonclosing_static: float = 0.0, clean: bool = True,
                cross_validate: bool = True, log=print) -> dict:
    """:func:`study` on a synthetic copy of ``split_ms`` holding ``truth``, plus each model's induced errors and
    the truth's own scores (the floor every metric reaches with the right model)."""
    import shutil
    out_ms = str(Path(workdir) / f"{Path(split_ms).stem}.{label}.ms")
    # The predictor writing DATA and difmapy's model must agree (sign and units of x, y, major, phi).
    check_ms = out_ms.replace(".ms", ".check.ms")
    synthesize(split_ms, check_ms, truth, noise=0.0, gains=False)
    obs = load(check_ms)
    written = Visibilities.from_difmapy(obs)
    expected = model_visibilities(obs, truth)
    ok = written.weight > 0
    predict_check = float(np.median(np.abs(written.vis[ok] - expected[ok])) / np.median(np.abs(expected[ok])))
    shutil.rmtree(check_ms)
    if not predict_check < 1e-3:
        raise RuntimeError(f"synthetic DATA and difmapy's model disagree ({predict_check:.3g}): convention error")
    sim = synthesize(split_ms, out_ms, truth, seed=seed, nonclosing=nonclosing,
                     nonclosing_static=nonclosing_static)
    report = study(out_ms, clean=clean, cross_validate=cross_validate, log=log, extra_models={"truth": truth})
    obs = load(out_ms)
    data = Visibilities.from_difmapy(obs)
    truth_vis = model_visibilities(obs, truth)
    report["synthetic"] = {**sim, "predict_check": predict_check}
    report["induced"] = {name: induced_errors(truth_vis, model_visibilities(obs, model), data)
                         for name, model in report["models"].items()}
    return report


def summary_rows(report: dict) -> list[dict]:
    """One row per model: the in-sample metrics and the cross-validated closure chi-squared."""
    rows = []
    for name, ins in report.get("in_sample", {}).items():
        row = {"model": name, "ncomp": ins["ncomponents"], "flux": ins["model_flux"],
               "cp_chi2r": ins["closure_phase"]["chi2_reduced"], "cp_rms_deg": ins["closure_phase"]["rms_deg"],
               "ca_chi2r": ins["closure_amplitude"]["chi2_reduced"], "ca_rms": ins["closure_amplitude"]["rms"],
               "size_mas": ins["size"]["theta_mas"], "selfcal_excess": ins["point"]["excess"],
               "coherence": ins["point"]["coherence"], "offpeak": ins["point"]["max_offpeak"]}
        cv = report.get("cross_validation") or []
        if cv:
            cp = [f["scores"][name]["closure_phase"] for f in cv if name in f["scores"]]
            ca = [f["scores"][name]["closure_amplitude"] for f in cv if name in f["scores"]]
            if len(cp) == len(cv):
                row["cv_cp_chi2r"] = sum(c["chi2"] for c in cp) / max(sum(c["n"] for c in cp), 1)
                row["cv_ca_chi2r"] = sum(c["chi2"] for c in ca) / max(sum(c["n"] for c in ca), 1)
        rows.append(row)
    return rows


def format_rows(rows: list[dict]) -> str:
    keys = ["model", "ncomp", "flux", "cp_chi2r", "cv_cp_chi2r", "ca_chi2r", "cv_ca_chi2r", "cp_rms_deg", "ca_rms",
            "size_mas", "selfcal_excess", "coherence", "offpeak"]
    lines = ["  ".join(f"{k:>12}" for k in keys)]
    for row in rows:
        cells = []
        for k in keys:
            value = row.get(k, "")
            cells.append(f"{value:>12.4g}" if isinstance(value, (int, float)) and not isinstance(value, bool)
                         else f"{str(value):>12}")
        lines.append("  ".join(cells))
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--no-cv", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        try:
            report = study(split, clean=not args.no_clean, cross_validate=not args.no_cv)
        except Exception as exc:  # noqa: BLE001 - go on with the next split
            print(f"   FAILED: {exc!r}")
            continue
        path = out / f"{Path(split).stem}.modelstudy.json"
        path.write_text(json.dumps(report, indent=1, default=float))
        print(format_rows(summary_rows(report)), flush=True)


if __name__ == "__main__":
    main()
