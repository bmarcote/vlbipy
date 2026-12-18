"""Model division: judge a source model by how point-like the visibilities become once divided by it.

Geodetic VLBI corrects source structure by dividing the observed visibilities by those of a source model: with
the right model, ``R = V / M`` is a unit point source at the phase centre, corrupted only by the antenna gains and
the noise. Whatever is not point-like in ``R`` (after the gains are taken out) is an error of the model. This
module measures it.

What division does and does not change
--------------------------------------
Self-calibrating ``V`` against ``M`` minimises ``sum w |V - g_a g_b* M|^2``; self-calibrating ``R`` against a
unit point source with the weights ``w |M|^2`` (the weights of ``R``: its noise is ``sigma / |M|``) minimises
``sum w |M|^2 |V/M - g_a g_b*|^2``, the same sum. The gains, and the chi-squared after them, are identical:
division gives no new calibration, and a point-source self-cal of ``R`` cannot judge a model better than the
self-cal residuals of ``V`` against ``M`` do. What division gives is a common frame in which every model error
looks the same, whatever the source:

* **closure quantities of R** (:func:`closure_phase_stats`, :func:`closure_amplitude_stats`): ``arg R_ab R_bc R_ca``
  is the data's closure phase minus the model's, and does not depend on the gains at all. A model the data
  support leaves them at zero (unit closure amplitudes) within the noise; self-calibration cannot hide what it
  misses there, however short its solution interval;
* **point-likeness after self-calibration** (:func:`point_metrics`): an error the gains could absorb is gone, what
  is left is structure of ``R`` around the origin. A model that is too compact or too extended leaves a Gaussian
  (of either sign of ``theta^2``) in ``|R|`` versus uv distance: its size in mas (:func:`residual_size`) says by
  how much; a misplaced model leaves a phase gradient (the offset of the peak of the image of ``R``); a missing
  component leaves ripples whose dirty image (:func:`ratio_image`) shows what is missing relative to the model.

All of it works on :class:`Visibilities` - one complex sample per (integration, baseline, IF), Stokes I - and so
on any loader; :meth:`Visibilities.from_difmapy` reads a difmapy session (the data with the session's gains, the
model from its components).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

#: Samples whose model amplitude is below this fraction of the largest are not divided (a model null).
MODEL_FLOOR = 1e-3
#: mas per radian.
MAS = 180.0 / np.pi * 3600e3
FOUR_LN2 = 4.0 * np.log(2.0)


@dataclass
class Visibilities:
    """Stokes-I visibilities, one row per (integration, baseline), one column per IF.

    ``weight`` is ``1 / sigma^2`` of the real (and of the imaginary) part, 0 where flagged; ``u, v`` are in
    wavelengths per IF; ``scan`` numbers the scans (0, 1, ...).
    """
    vis: np.ndarray            # complex (n, nif)
    weight: np.ndarray         # (n, nif)
    time: np.ndarray           # (n,) s
    ant1: np.ndarray           # (n,)
    ant2: np.ndarray           # (n,)
    u: np.ndarray              # (n, nif) wavelengths
    v: np.ndarray              # (n, nif)
    scan: np.ndarray           # (n,)
    antennas: list = field(default_factory=list)

    @property
    def nant(self) -> int:
        """Number of antennas (largest index + 1, at least the names given)."""
        top = int(max(self.ant1.max(initial=-1), self.ant2.max(initial=-1))) + 1
        return max(top, len(self.antennas))

    @property
    def nif(self) -> int:
        """Number of IFs."""
        return self.vis.shape[1]

    def select(self, rows) -> "Visibilities":
        """A copy holding ``rows`` only (a boolean mask or indices)."""
        return replace(self, vis=self.vis[rows], weight=self.weight[rows], time=self.time[rows],
                       ant1=self.ant1[rows], ant2=self.ant2[rows], u=self.u[rows], v=self.v[rows],
                       scan=self.scan[rows])

    @classmethod
    def from_difmapy(cls, obs, *, model: bool = False) -> "Visibilities":
        """The data of a difmapy session (its gains applied), or with ``model`` its model visibilities.

        The weights are difmapy's (``1/sigma^2`` of each part). IFs the selection does not use get weight 0.
        """
        core = obs._core
        time, a1, a2, u_sec, v_sec, _ = (np.asarray(x) for x in core.rows())
        if model:
            vis = np.asarray(core.stream_model(), dtype=np.complex128)
            _, weight = core.stream_vis()
        else:
            vis, weight = core.stream_vis()
        vis = np.asarray(vis, dtype=np.complex128)
        weight = np.asarray(weight, dtype=np.float64).copy()
        selection = core.selection()
        used = np.asarray(selection.get("if_used", [True] * vis.shape[1]), dtype=bool)
        weight[:, ~used] = 0.0
        weight[~np.isfinite(weight) | (weight < 0)] = 0.0
        freq = np.asarray(selection["if_freq"], dtype=np.float64)
        scans = np.zeros(time.shape, dtype=np.int64)
        tindex = np.asarray(core.time_index())
        for number, (first, last) in enumerate(core.scans()):
            scans[(tindex >= first) & (tindex <= last)] = number
        return cls(vis=vis, weight=weight, time=time.astype(np.float64), ant1=a1.astype(np.int64),
                   ant2=a2.astype(np.int64), u=u_sec[:, None] * freq[None, :], v=v_sec[:, None] * freq[None, :],
                   scan=scans, antennas=list(core.antenna_names() if callable(core.antenna_names)
                                                                  else core.antenna_names))


# ---------------------------------------------------------------------------------------------------------------
# Division and point-source gains
# ---------------------------------------------------------------------------------------------------------------
def divide(data: Visibilities, model: np.ndarray, *, floor: float = MODEL_FLOOR) -> Visibilities:
    """``R = V / M`` with the weights ``w |M|^2``; samples where ``|M|`` is below ``floor`` of its largest are
    flagged (weight 0). The model is not normalised: a model with the wrong total flux leaves ``|R| != 1``."""
    model = np.asarray(model, dtype=np.complex128)
    amplitude = np.abs(model)
    usable = (data.weight > 0) & np.isfinite(model) & (amplitude > 0)
    top = float(amplitude[usable].max()) if usable.any() else 0.0
    usable &= amplitude > floor * top
    ratio = np.where(usable, data.vis / np.where(usable, model, 1.0), 0.0)
    return replace(data, vis=ratio, weight=np.where(usable, data.weight * amplitude ** 2, 0.0))


def solution_groups(data: Visibilities, solint: Optional[float]) -> np.ndarray:
    """Group index of every row: one group per scan (``solint`` None or inf), per integration (0) or per
    ``solint`` seconds within a scan."""
    if solint is None or not np.isfinite(solint):
        return np.unique(data.scan, return_inverse=True)[1]
    if solint <= 0:
        return np.unique(data.time, return_inverse=True)[1]
    groups = np.zeros(data.time.shape, dtype=np.int64)
    offset = 0
    for scan in np.unique(data.scan):
        rows = data.scan == scan
        start = data.time[rows].min()
        bins = np.floor((data.time[rows] - start) / solint).astype(np.int64)
        groups[rows] = offset + bins
        offset += int(bins.max()) + 1
    return np.unique(groups, return_inverse=True)[1]


def solve_point_gains(data: Visibilities, *, solint: Optional[float] = 0.0, amplitude: bool = False,
                      niter: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Antenna gains ``g`` (n_groups, nif, nant) that fit ``data`` with a unit point source: minimise
    ``sum w |R_ab - g_a conj(g_b)|^2`` per group (:func:`solution_groups`) and IF.

    The iteration is StEFCal's (Salvini & Wijnholds 2014): ``g_a <- sum_b w R_ab g_b / sum_b w |g_b|^2``, averaged
    with the previous estimate every second step; a phase-only solve keeps ``|g| = 1``. Antennas without data in a
    group keep ``g = 1``. Phases are referenced to the antenna with most weight in the group.
    """
    groups = solution_groups(data, solint)
    ngroup, nant = int(groups.max(initial=-1)) + 1, data.nant
    gains = np.ones((ngroup, data.nif, nant), dtype=np.complex128)
    order = np.argsort(groups, kind="stable")
    bounds = np.searchsorted(groups[order], np.arange(ngroup + 1))
    for g in range(ngroup):
        rows = order[bounds[g]:bounds[g + 1]]
        a1, a2 = data.ant1[rows], data.ant2[rows]
        for k in range(data.nif):
            w = data.weight[rows, k]
            ok = (w > 0) & (a1 != a2)
            if not ok.any():
                continue
            gains[g, k] = _stefcal(data.vis[rows, k][ok], w[ok], a1[ok], a2[ok], nant, amplitude, niter, tol)
    return gains


def _stefcal(r, w, a1, a2, nant, amplitude, niter, tol):
    """One StEFCal solve on the samples of a group (see :func:`solve_point_gains`)."""
    # Hermitian completion: every sample counts for both of its antennas.
    ant = np.concatenate([a1, a2])
    other = np.concatenate([a2, a1])
    vis = np.concatenate([r, np.conj(r)])
    wt = np.concatenate([w, w])
    present = np.bincount(ant, weights=wt, minlength=nant) > 0
    g = np.ones(nant, dtype=np.complex128)
    for it in range(niter):
        num = np.bincount(ant, weights=(wt * vis * g[other]).real, minlength=nant) \
            + 1j * np.bincount(ant, weights=(wt * vis * g[other]).imag, minlength=nant)
        den = np.bincount(ant, weights=wt * np.abs(g[other]) ** 2, minlength=nant)
        new = np.where(den > 0, num / np.where(den > 0, den, 1.0), g)
        if not amplitude:
            new = np.exp(1j * np.angle(new))
        new[~present] = 1.0
        if it % 2:
            new = 0.5 * (new + g)
            if not amplitude:
                new = np.exp(1j * np.angle(new))
        change = np.max(np.abs(new - g)) if present.any() else 0.0
        g = new
        if change < tol:
            break
    weights = np.bincount(ant, weights=wt, minlength=nant)
    ref = int(np.argmax(weights))
    if abs(g[ref]) > 0:
        g = g * np.exp(-1j * np.angle(g[ref]))
    return g


def apply_gains(data: Visibilities, gains: np.ndarray, *, solint: Optional[float] = 0.0) -> Visibilities:
    """Divide the gains of :func:`solve_point_gains` out of ``data`` (weights times ``|g_a g_b|^2``)."""
    groups = solution_groups(data, solint)
    product = gains[groups, :, data.ant1] * np.conj(gains[groups, :, data.ant2])     # (n, nif)
    ok = np.abs(product) > 0
    vis = np.where(ok, data.vis / np.where(ok, product, 1.0), 0.0)
    return replace(data, vis=vis, weight=np.where(ok, data.weight * np.abs(product) ** 2, 0.0))


def point_selfcal(data: Visibilities, *, phase_solint: Optional[float] = 0.0,
                  amplitude_solint: Optional[float] = None) -> tuple[Visibilities, dict]:
    """Phase self-calibration against a unit point source (``phase_solint`` s; 0 = per integration), then
    amplitude-and-phase per ``amplitude_solint`` (None = per scan; ``False`` skips it). Returns the calibrated data
    and the gains."""
    phase = solve_point_gains(data, solint=phase_solint)
    out = apply_gains(data, phase, solint=phase_solint)
    report = {"phase": phase}
    if amplitude_solint is not False:
        amp = solve_point_gains(out, solint=amplitude_solint, amplitude=True)
        out = apply_gains(out, amp, solint=amplitude_solint)
        report["amplitude"] = amp
    return out, report


# ---------------------------------------------------------------------------------------------------------------
# Gain-free tests: closure phases and amplitudes of R
# ---------------------------------------------------------------------------------------------------------------
def _baseline_lookup(data: Visibilities, rows: np.ndarray, k: int) -> dict:
    """``{(a, b): (vis, var)}`` of the unflagged samples of ``rows`` in IF ``k``, both orientations."""
    out = {}
    for r in rows:
        w = data.weight[r, k]
        if w <= 0:
            continue
        a, b, value = int(data.ant1[r]), int(data.ant2[r]), data.vis[r, k]
        out[(a, b)] = (value, 1.0 / w)
        out[(b, a)] = (np.conj(value), 1.0 / w)
    return out


def _windows(data: Visibilities, window: Optional[float]) -> np.ndarray:
    """Averaging window of every row: per scan (None) or per ``window`` seconds within it."""
    return solution_groups(data, window)


def closure_phase_stats(data: Visibilities, *, window: Optional[float] = None, min_snr: float = 3.0) -> dict:
    """Closure phases of ``data`` (radians), from the bispectrum averaged over each ``window`` (default: a scan).

    Triangles are the independent set through the antenna with most data in each integration, ``(r, b, c)``. The
    averaged bispectrum is unbiased in phase at any SNR; its phase error is the noise of its component
    perpendicular to it (first-order propagation of every sample's noise, plus the second- and third-order terms
    that matter at low SNR). Only window-triangles of bispectrum SNR >= ``min_snr`` are used.

    Returns
    -------
    dict
        ``n``, ``chi2`` (sum of (phase/sigma)^2), ``chi2_reduced``, ``rms_deg`` (weighted rms of the closure
        phases), ``median_abs_deg``, and per-triangle values under ``triangles``.
    """
    windows = _windows(data, window)
    sums: dict[tuple, list] = {}
    for t in np.unique(data.time):
        rows = np.flatnonzero(data.time == t)
        win = int(windows[rows[0]])
        for k in range(data.nif):
            look = _baseline_lookup(data, rows, k)
            ants = sorted({a for a, _ in look})
            if len(ants) < 3:
                continue
            counts = {a: sum(1 for (x, _) in look if x == a) for a in ants}
            ref = max(ants, key=lambda a: (counts[a], -a))
            others = [a for a in ants if a != ref]
            for b, c in combinations(others, 2):
                if (ref, b) not in look or (b, c) not in look or (c, ref) not in look:
                    continue
                (x, vx), (y, vy), (z, vz) = look[(ref, b)], look[(b, c)], look[(c, ref)]
                bisp = x * y * z
                ax, ay, az = abs(x) ** 2, abs(y) ** 2, abs(z) ** 2
                var = (ay * az * vx + ax * az * vy + ax * ay * vz
                       + 2 * (az * vx * vy + ay * vx * vz + ax * vy * vz) + 4 * vx * vy * vz)
                key = (win, k, ref, b, c)
                entry = sums.setdefault(key, [0j, 0.0, 0])
                entry[0] += bisp
                entry[1] += var
                entry[2] += 1
    phases, sigmas, keys = [], [], []
    for key, (bsum, var, count) in sums.items():
        amplitude = abs(bsum)
        noise = np.sqrt(max(var, 0.0))         # var is already that of one part (perpendicular)
        if noise <= 0 or amplitude / noise < min_snr:
            continue
        phases.append(np.angle(bsum))
        sigmas.append(noise / amplitude)
        keys.append(key)
    phases, sigmas = np.asarray(phases), np.asarray(sigmas)
    if not phases.size:
        return {"n": 0, "chi2": float("nan"), "chi2_reduced": float("nan"), "rms_deg": float("nan"),
                "median_abs_deg": float("nan"), "triangles": {}}
    weights = 1.0 / sigmas ** 2
    chi2 = float(np.sum((phases / sigmas) ** 2))
    per_triangle: dict[str, list] = {}
    for (win, k, a, b, c), phase in zip(keys, phases):
        per_triangle.setdefault(f"{a}-{b}-{c}", []).append(float(np.degrees(phase)))
    return {"n": int(phases.size), "chi2": chi2, "chi2_reduced": chi2 / phases.size,
            "rms_deg": float(np.degrees(np.sqrt(np.sum(weights * phases ** 2) / np.sum(weights)))),
            "median_abs_deg": float(np.degrees(np.median(np.abs(phases)))),
            "triangles": {key: float(np.sqrt(np.mean(np.square(v)))) for key, v in per_triangle.items()}}


def closure_amplitude_stats(data: Visibilities, *, window: Optional[float] = None, min_snr: float = 3.0) -> dict:
    """Log closure amplitudes ``ln(|R_ab||R_cd| / (|R_ac||R_bd|))`` of ``data``, from the amplitudes averaged over
    each ``window`` (default: a scan) as debiased powers ``<|R|^2> - 2 sigma^2``.

    Quadrangles are ``(r, s, b, c)`` with ``r, s`` the two antennas with most data in the window and ``b < c``
    any other two: ``ln |R_rb||R_sc| - ln |R_rc||R_sb|``. Each amplitude needs SNR >= ``min_snr``.

    Returns
    -------
    dict
        ``n``, ``chi2``, ``chi2_reduced``, ``rms`` (weighted rms of the log closure amplitudes, ~fractional error).
    """
    windows = _windows(data, window)
    power: dict[tuple, list] = {}
    for r in range(len(data.time)):
        a, b = int(data.ant1[r]), int(data.ant2[r])
        if a == b:
            continue
        key_base = (int(windows[r]),)
        for k in range(data.nif):
            w = data.weight[r, k]
            if w <= 0:
                continue
            key = key_base + (k, min(a, b), max(a, b))
            entry = power.setdefault(key, [0.0, 0.0, 0])
            entry[0] += abs(data.vis[r, k]) ** 2
            entry[1] += 1.0 / w
            entry[2] += 1
    amplitudes: dict[tuple, tuple[float, float]] = {}
    for (win, k, a, b), (p, var, count) in power.items():
        mean_power = p / count - 2.0 * var / count
        if mean_power <= 0:
            continue
        amp = np.sqrt(mean_power)
        sigma = np.sqrt(var) / count               # noise of the mean of `count` samples, per part
        if amp / sigma < min_snr:
            continue
        amplitudes[(win, k, a, b)] = (amp, sigma / amp)        # amplitude and its fractional (log) error
    values, sigmas = [], []
    by_window: dict[tuple, dict] = {}
    for (win, k, a, b), entry in amplitudes.items():
        by_window.setdefault((win, k), {})[(a, b)] = entry
    for (win, k), found in by_window.items():
        counts: dict[int, int] = {}
        for a, b in found:
            counts[a] = counts.get(a, 0) + 1
            counts[b] = counts.get(b, 0) + 1
        if len(counts) < 4:
            continue
        r, s = sorted(counts, key=lambda x: (-counts[x], x))[:2]
        others = sorted(set(counts) - {r, s})

        def get(x, y):
            return found.get((min(x, y), max(x, y)))
        for b, c in combinations(others, 2):
            parts = [get(r, b), get(s, c), get(r, c), get(s, b)]
            if any(p is None for p in parts):
                continue
            (arb, erb), (asc, esc), (arc, erc), (asb, esb) = parts
            values.append(np.log(arb) + np.log(asc) - np.log(arc) - np.log(asb))
            sigmas.append(np.sqrt(erb ** 2 + esc ** 2 + erc ** 2 + esb ** 2))
    values, sigmas = np.asarray(values), np.asarray(sigmas)
    if not values.size:
        return {"n": 0, "chi2": float("nan"), "chi2_reduced": float("nan"), "rms": float("nan")}
    weights = 1.0 / sigmas ** 2
    chi2 = float(np.sum((values / sigmas) ** 2))
    return {"n": int(values.size), "chi2": chi2, "chi2_reduced": chi2 / values.size,
            "rms": float(np.sqrt(np.sum(weights * values ** 2) / np.sum(weights)))}


# ---------------------------------------------------------------------------------------------------------------
# Point-likeness of self-calibrated R
# ---------------------------------------------------------------------------------------------------------------
def residual_size(data: Visibilities, *, gains: bool = True, solint: Optional[float] = None,
                  min_snr: float = 5.0) -> dict:
    """The elliptical Gaussian left in ``|R|``: ``|R_ab| = A |g_a| |g_b| exp(-(a u^2 + b v^2 + 2 c u v))``.

    The amplitudes are debiased powers ``<|R|^2> - 2 sigma^2`` averaged per baseline, IF and ``solint`` (default:
    a scan; the same windows as the gains), kept at SNR > ``min_snr`` of that average. Per-sample amplitudes cut at
    an SNR read the noise as structure: low-SNR long baselines keep their upward fluctuations, and ``E|V| > |V|``,
    so the long baselines look brighter than the model (a negative size of ~0.6 mas on a 0.5 Jy calibrator, for
    every model including a 443-component CLEAN one).

    ``ln |R|`` is linear in the log antenna gains, ``ln A`` and the quadratic form, so this is one weighted linear
    least-squares solve (weights ``(|R| / sigma)^2`` of the averages) - with ``gains`` (default), one log-gain per
    antenna, IF and window, which makes it the fit of the closure amplitudes: amplitude gain errors neither bias it
    nor absorb it (an amplitude self-cal against a point would take part of a size error into the gains, a fit
    without gains takes their errors as structure). ``a, b, c`` may be negative: a model more extended than the
    source.

    Returns ``theta2_mas2`` (equivalent circular FWHM squared, signed: ``4 ln2 (a + b) / (2 pi^2)``),
    ``theta_mas`` (its signed root), ``axes_mas`` (major, minor of the ellipse, signed), ``flux_ratio`` (``A``), the
    reduced chi-squared of the fit and ``quad`` (``[[a, c], [c, b]]``, wavelength^2).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    window = solution_groups(data, solint)
    good = data.weight > 0
    rows, ifs = np.nonzero(good)
    a1, a2 = data.ant1[rows], data.ant2[rows]
    key = ((window[rows].astype(np.int64) * data.nif + ifs) * data.nant + np.minimum(a1, a2)) * data.nant + \
        np.maximum(a1, a2)
    unique, inverse = np.unique(key, return_inverse=True)
    count = np.bincount(inverse).astype(float)
    power = np.bincount(inverse, np.abs(data.vis[rows, ifs]) ** 2) / count
    var = np.bincount(inverse, 1.0 / data.weight[rows, ifs]) / count ** 2        # per part, of the mean
    power -= 2.0 * var * count                                                    # <|R|^2> - 2 <sigma^2>
    u2 = np.bincount(inverse, data.u[rows, ifs] ** 2) / count
    v2 = np.bincount(inverse, data.v[rows, ifs] ** 2) / count
    uv = np.bincount(inverse, data.u[rows, ifs] * data.v[rows, ifs]) / count
    amplitude = np.sqrt(np.clip(power, 0.0, None))
    sigma = np.sqrt(var)
    ok = amplitude > min_snr * sigma
    nsamp = int(ok.sum())
    if nsamp < 5:
        return {"n": nsamp, "theta2_mas2": float("nan"), "theta_mas": float("nan")}
    y = np.log(amplitude[ok])
    w = (amplitude[ok] / sigma[ok]) ** 2
    uu, vv_, uvp = u2[ok], v2[ok], uv[ok]
    k = unique[ok]
    ant2_, rest = k % data.nant, k // data.nant
    ant1_, group_if = rest % data.nant, rest // data.nant
    # Scale the quadratic unknowns to order one for the solver. With gains, the log gains carry the overall level
    # (sum over the two antennas of a sample), so there is no ln A column.
    qscale = float(np.max(uu + vv_))
    columns = ([] if gains else [np.ones(nsamp)]) + [-uu / qscale, -vv_ / qscale, -2.0 * uvp / qscale]
    nfixed = len(columns)
    rr = [np.repeat(np.arange(nsamp), nfixed)]
    cc = [np.tile(np.arange(nfixed), nsamp)]
    vv = [np.stack(columns, axis=1).reshape(-1)]
    ngain = 0
    if gains:
        index1, index2 = group_if * data.nant + ant1_, group_if * data.nant + ant2_
        gain_ids, inverse = np.unique(np.concatenate([index1, index2]), return_inverse=True)
        ngain = gain_ids.size
        rr += [np.arange(nsamp), np.arange(nsamp)]
        cc += [nfixed + inverse[:nsamp], nfixed + inverse[nsamp:]]
        vv += [np.ones(nsamp), np.ones(nsamp)]
    sw = np.sqrt(w)
    rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv)
    matrix = coo_matrix((vv * sw[rr], (rr, cc)), shape=(nsamp, nfixed + ngain)).tocsr()
    rhs = y * sw
    solution = lsqr(matrix, rhs, atol=1e-14, btol=1e-14, iter_lim=50000)[0]
    if gains:
        # The level the gains carry (mean of ln g_a + ln g_b over the samples): A of a model of the wrong flux.
        lnA = float(np.average(solution[nfixed + inverse[:nsamp]] + solution[nfixed + inverse[nsamp:]], weights=w))
        a, b, c = solution[0] / qscale, solution[1] / qscale, solution[2] / qscale
    else:
        lnA, a, b, c = solution[0], solution[1] / qscale, solution[2] / qscale, solution[3] / qscale
    fitted = matrix @ solution
    chi2 = float(np.sum((rhs - fitted) ** 2))
    eig = np.linalg.eigvalsh(np.array([[a, c], [c, b]]))
    # exp(-pi^2 theta^2 q^2 / (4 ln 2)) for a circular Gaussian of FWHM theta [rad]: a = pi^2 theta^2 / (4 ln 2).
    theta2 = FOUR_LN2 * (a + b) / 2.0 / np.pi ** 2 * MAS ** 2
    axes = np.sign(eig) * np.sqrt(FOUR_LN2 * np.abs(eig)) / np.pi * MAS
    return {"n": nsamp, "flux_ratio": float(np.exp(lnA)), "theta2_mas2": float(theta2),
            "theta_mas": float(np.sign(theta2) * np.sqrt(abs(theta2))), "axes_mas": [float(axes[1]), float(axes[0])],
            "chi2_reduced": chi2 / max(nsamp - nfixed - ngain, 1), "gains": bool(gains),
            "quad": [[float(a), float(c)], [float(c), float(b)]]}


def ratio_image(data: Visibilities, *, cell_mas: float, npix: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Naturally weighted dirty image of ``data`` (Jy-like units of R: 1 at the centre for a perfect model), by a
    direct Fourier sum on an ``npix`` x ``npix`` grid of ``cell_mas`` around the phase centre; and its beam."""
    ok = data.weight > 0
    u, v, w, vis = data.u[ok], data.v[ok], data.weight[ok], data.vis[ok]
    axis = (np.arange(npix) - npix // 2) * cell_mas / MAS
    image = np.zeros((npix, npix))
    beam = np.zeros((npix, npix))
    # difmap's visibilities are sum F exp(+2 pi i (u x + v y)) (checked against difmapy's model): the image
    # takes the opposite sign. x = east (RA offset), y = north.
    ex = np.exp(-2j * np.pi * np.outer(axis, u))           # (npix, nsample)
    wsum = w.sum()
    for j, y in enumerate(axis):
        ey = np.exp(-2j * np.pi * v * y)
        image[j] = (ex * (w * vis * ey)[None, :]).real.sum(axis=1) / wsum
        beam[j] = (ex * (w * ey)[None, :]).real.sum(axis=1) / wsum
    return image, beam


def resolution_mas(data: Visibilities) -> float:
    """``1 / max uv distance`` in mas (the finest fringe spacing of the data)."""
    q = np.hypot(data.u, data.v)[data.weight > 0]
    return float(MAS / q.max()) if q.size else float("nan")


def point_metrics(data: Visibilities, *, npix: int = 64, oversample: float = 3.0) -> dict:
    """How point-like self-calibrated ``R`` is: see the module docstring.

    Returns ``coherence`` (``|sum w R| / sum w |R|``, 1 for a point at the centre at high SNR), ``flux_ratio``
    (``Re sum w R / sum w``, 1 when the model's total flux is right), ``phase_rms_deg`` (of the samples at SNR > 3),
    ``excess`` (``sum w |R - 1|^2 / sum 2`` - the reduced chi-squared against a unit point, 1 for noise only),
    the residual size (:func:`residual_size`) and from the dirty image of ``R`` (:func:`ratio_image`, cell
    resolution / ``oversample``): ``peak``, the peak's offset in mas, and ``max_offpeak`` - the largest
    |image| beyond one resolution element from the peak, after the beam scaled to the peak is subtracted (the
    structure the model misses, as a fraction of the point).
    """
    ok = data.weight > 0
    w, r = data.weight[ok], data.vis[ok]
    if not w.size:
        return {"n": 0}
    snr = np.abs(r) * np.sqrt(w)
    good = snr > 3.0
    phase_rms = float(np.degrees(np.sqrt(np.average(np.angle(r[good]) ** 2, weights=w[good])))) if good.any() \
        else float("nan")
    res = resolution_mas(data)
    image, beam = ratio_image(data, cell_mas=res / oversample, npix=npix)
    peak_index = np.unravel_index(np.argmax(image), image.shape)
    peak = float(image[peak_index])
    centre = npix // 2
    offset = ((peak_index[1] - centre) * res / oversample, (peak_index[0] - centre) * res / oversample)
    shifted = np.roll(np.roll(beam, peak_index[0] - centre, axis=0), peak_index[1] - centre, axis=1)
    residual = image - peak * shifted
    yy, xx = np.mgrid[:npix, :npix]
    far = np.hypot(yy - peak_index[0], xx - peak_index[1]) * res / oversample > res
    return {"n": int(w.size), "coherence": float(abs(np.sum(w * r)) / np.sum(w * np.abs(r))),
            "flux_ratio": float(np.sum(w * r).real / np.sum(w)), "phase_rms_deg": phase_rms,
            "excess": float(np.sum(w * np.abs(r - 1.0) ** 2) / (2.0 * w.size)),
            "size": residual_size(data), "peak": peak, "peak_offset_mas": [float(offset[0]), float(offset[1])],
            "max_offpeak": float(np.max(np.abs(residual[far])) / peak) if peak > 0 and far.any() else float("nan"),
            "resolution_mas": res}


def noise_scale(data: Visibilities) -> float:
    """Ratio of the measured to the nominal noise: the scatter of time differences of consecutive integrations
    on each baseline and IF (structure and slow gains cancel; never channel differences), over what the weights
    predict. 1 when the weights are right."""
    ratios = []
    key = data.ant1 * (data.nant + 1) + data.ant2
    for k in range(data.nif):
        for b in np.unique(key):
            rows = np.flatnonzero(key == b)
            rows = rows[np.argsort(data.time[rows])]
            w = data.weight[rows, k]
            good = w > 0
            rows, w = rows[good], w[good]
            if rows.size < 3:
                continue
            same_scan = data.scan[rows[1:]] == data.scan[rows[:-1]]
            diff = np.diff(data.vis[rows, k])[same_scan]
            var = (1.0 / w[1:] + 1.0 / w[:-1])[same_scan]
            if diff.size:
                ratios.append(np.concatenate([diff.real / np.sqrt(var), diff.imag / np.sqrt(var)]))
    if not ratios:
        return float("nan")
    values = np.concatenate(ratios)
    # Robust: the median absolute deviation of a unit normal is 0.6745.
    return float(np.median(np.abs(values)) / 0.6745)


def evaluate(data: Visibilities, model: np.ndarray, *, phase_solint: Optional[float] = 0.0,
             amplitude_solint: Optional[float] = None, window: Optional[float] = None,
             noise: Optional[float] = None) -> dict:
    """Every model test of this module on ``data`` divided by ``model``.

    ``noise`` (default: :func:`noise_scale` of the data) rescales the weights so that the chi-squared values are
    against the measured noise. Returns ``closure_phase``, ``closure_amplitude`` (gain-free), ``point_phase`` (after
    a phase-only point-source self-cal of the divided data, per ``phase_solint``) and ``point`` (then amplitudes as
    well, per ``amplitude_solint``). Amplitude gains absorb part of a size error of the model (a model too compact by
    1.6 mas reads 1.4 mas after them on a 7-station array): ``point_phase`` and the closure amplitudes show it whole.
    """
    scale = noise_scale(data) if noise is None else float(noise)
    scaled = replace(data, weight=data.weight / scale ** 2) if np.isfinite(scale) and scale > 0 else data
    ratio = divide(scaled, model)
    phased, _ = point_selfcal(ratio, phase_solint=phase_solint, amplitude_solint=False)
    calibrated, _ = point_selfcal(ratio, phase_solint=phase_solint, amplitude_solint=amplitude_solint)
    return {"noise_scale": scale, "closure_phase": closure_phase_stats(ratio, window=window),
            "closure_amplitude": closure_amplitude_stats(ratio, window=window),
            "point_phase": point_metrics(phased), "point": point_metrics(calibrated), "flagged_by_model": float(
                np.mean((ratio.weight == 0) & (data.weight > 0)) if (data.weight > 0).any() else 0.0)}
