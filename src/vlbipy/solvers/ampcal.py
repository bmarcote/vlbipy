"""Amplitude calibration the phase calibrators agree on: subband levels and time behaviour, without a model.

The a-priori amplitude calibration of an LBA epoch rests on a Tsys measured at three stations only, one value per
64-MHz IF; the others carry a nominal value. What it misses, the self-calibration of each calibrator absorbs for
that calibrator alone - together with the errors of its model. Two calibrators observed minutes apart see the same
antenna gains but different model errors, so only what both agree on is a gain to correct elsewhere
(V589B, 2026-12-02: in the rain at the ATCA the per-scan amplitude self-cal of AT was x0.83 / x0.81, x0.91 / x0.91
and x1.31 / x1.34 on the two phase calibrators, the target got none of it; the other stations' curves disagreed
between the calibrators, correlation -0.8 to +0.4: model errors, not gains).

Three corrections, measured on the calibrated split of each calibrator after its self-calibration:

* **subband levels** (all fields): per antenna, hand and subband, the amplitude of the subband against the mean of
  the subbands of each baseline, solved per scan (:func:`scan_subband_gains`) - a ratio of subbands of one
  baseline at one time, so neither the source structure (<= 1 % across 128 MHz at 8.4 GHz) nor the flux scale
  enters. Their SNR-weighted mean over every scan of every calibrator is the static level (:func:`static_levels`;
  V589: +-1-1.5 % on AT, PA, MP, up to 3-9 % in the edge subbands of the stations without Tsys, which the scalar
  bandpass and the Bayesian per-IF gains had left);
* **subband time behaviour** (all fields): what departs from that level on each phase calibrator, interpolated
  between its scans, where the phase calibrators agree (:func:`consensus`; V589B AT in the rain: its lower four
  subbands against its upper four +15..+25 % from 7.97 h, +5..+11 % around 9.1-9.8 h, the same on both
  calibrators scan after scan);
* **band time behaviour** (receivers only: targets, check sources): the calibrators' per-scan amplitude
  self-calibration (their ``selfampt`` tables), interpolated and kept where they agree. The calibrators keep their own.

A time behaviour is corrected only during an episode every phase calibrator sees (:func:`episodes`): their curves
smoothed over ``window`` correlate over the observation and, at that time, depart the same way, significantly
(:func:`consensus`) - in at least half of the antenna's subbands for the subband part - widened by ``window / 2``,
which the smoothing blurs. Its values are then each calibrator's scans interpolated in time (:func:`interpolate`),
as a phase calibrator's gains are, and combined (:func:`combine`): averaged by their errors where the calibrators
agree within them, else the smallest departure (``minmod``: a gain all of them see, never more than any of them
saw - V589D KE: x1.25 on one, x1.6 on the other).

V589B AT (the half-band step above, varying by 5-10 % from one scan to the next on both calibrators): smoothed
values with the smallest departure (first version) began 13 min late, ended 6 min early and moved in steps of up to
20 % (the window of one calibrator still held pre-episode scans, so the two disagreed at the edges); per-scan
values tested subband by subband (second version) failed the agreement test in some subbands and not in others,
and re-centring the subbands halved the correction. Predicting each calibrator scan from the others, the
smoothed, interpolated and pooled estimates all leave 4-5 % (the per-scan noise; 15 % uncorrected): the gate
decides, not the estimator.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger

logger = get_logger()

#: Time scale of the time behaviour [s]: the smoothing on which the calibrators' correlation is measured, and the
#: longest gap between two scans of a calibrator that its interpolation bridges.
WINDOW = 1800.0
#: Smallest band (whole-subband-set) change transferred to the receivers, and smallest subband change kept.
MIN_BAND_CHANGE = 0.03
MIN_SUBBAND_CHANGE = 0.01
#: A static subband level is corrected when it departs from zero by this many standard errors.
STATIC_SIGMA = 2.0
#: The calibrators agree on an antenna's (or subband's) time behaviour only when their smoothed curves correlate at
#: least this well over the observation (V589B: AT +0.80, every other station -0.8..+0.37 - model errors) ...
MIN_CORRELATION = 0.5
#: ... and, at a time, when each departure is this many of its standard errors from zero and they differ by at most
#: this fraction of the largest.
SIGNIFICANCE = 2.0
AGREEMENT = 0.5
#: Within an episode, the calibrators' values are averaged where they differ by at most this many standard errors of
#: the difference; elsewhere the smaller departure is taken (:func:`combine`).
CONSISTENCY = 2.0
#: A calibrator's amplitude solution belongs to a scan whose centre is at most this far away [s].
COVERAGE_TOLERANCE = 300.0
_PARALLEL = {"R": (5, 9), "L": (8, 12)}           # RR/XX, LL/YY


# ---------------------------------------------------------------------------------------------------------------
# Subband gains per scan
# ---------------------------------------------------------------------------------------------------------------
def scan_subband_gains(ant1, ant2, spw, vis, wsum, nant: int, nspw: int) -> tuple:
    """Antenna-based log amplitude of each subband against the antenna's mean over its subbands, for one scan.

    ``vis``/``wsum`` are the weighted vector average of each row (one baseline and subband over the scan) and its
    summed weight. Per baseline seen in every subband, ``log|V_s| - mean_s log|V_s| = x_i,s + x_j,s`` with
    ``sum_s x_a,s = 0`` per antenna, solved by least squares weighted by the SNR squared of ``log|V|``
    (``|V|^2 sum w``). Returns ``(x, sigma)``, both (nant, nspw), NaN for antennas the scan does not constrain.
    """
    ant1, ant2, spw = (np.asarray(a, dtype=np.int64) for a in (ant1, ant2, spw))
    vis, wsum = np.asarray(vis), np.asarray(wsum, dtype=np.float64)
    amp = np.full((nant, nant, nspw), np.nan)
    weight = np.zeros((nant, nant, nspw))
    good = (wsum > 0) & np.isfinite(vis) & (np.abs(vis) > 0)
    amp[ant1[good], ant2[good], spw[good]] = np.abs(vis[good])
    weight[ant1[good], ant2[good], spw[good]] = np.abs(vis[good]) ** 2 * wsum[good]
    rows, values, weights = [], [], []
    for i in range(nant):
        for j in range(i + 1, nant):
            a = amp[i, j]
            if not np.all(np.isfinite(a)):
                continue
            log = np.log(a)
            centred = log - log.mean()
            for s in range(nspw):
                rows.append((i, j, s))
                values.append(centred[s])
                weights.append(weight[i, j, s])
    x = np.full((nant, nspw), np.nan)
    sigma = np.full((nant, nspw), np.nan)
    if len(rows) < 2 * nspw:
        return x, sigma
    antennas = sorted({r[0] for r in rows} | {r[1] for r in rows})
    index = {a: k for k, a in enumerate(antennas)}
    npar = len(antennas) * nspw
    design = np.zeros((len(rows) + len(antennas), npar))
    for n, (i, j, s) in enumerate(rows):
        design[n, index[i] * nspw + s] = 1.0
        design[n, index[j] * nspw + s] = 1.0
    for k in range(len(antennas)):
        design[len(rows) + k, k * nspw:(k + 1) * nspw] = 1.0
    w = np.concatenate([np.asarray(weights), np.full(len(antennas), max(np.max(weights), 1.0) * 1e3)])
    y = np.concatenate([np.asarray(values), np.zeros(len(antennas))])
    sw = np.sqrt(w)
    solution, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    try:
        covariance = np.linalg.pinv((design * w[:, None]).T @ design)
        errors = np.sqrt(np.clip(np.diag(covariance), 0, None))
    except np.linalg.LinAlgError:
        errors = np.full(npar, np.nan)
    for a, k in index.items():
        x[a] = solution[k * nspw:(k + 1) * nspw]
        sigma[a] = errors[k * nspw:(k + 1) * nspw]
    return x, sigma


def subband_gains(ms_path, *, scan_gap: float = 60.0) -> dict:
    """:func:`scan_subband_gains` of every scan of a calibrated single-source measurement set, per hand.

    Returns ``{"antennas": names, "nspw": n, "R"/"L": {"time": (nscan,), "x": (nscan, nant, nspw),
    "sigma": (nscan, nant, nspw)}}``.
    """
    from ..casacore_format.table import Table

    with Table(ms_path) as table:
        first = table.parts[0] if table.parts else table
        with Table(first.subtable("ANTENNA")) as handle:
            names = [str(n) for n in handle.getcol("NAME")]
        with Table(first.subtable("DATA_DESCRIPTION")) as handle:
            spw_of = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            pol_of = np.asarray(handle.getcol("POLARIZATION_ID"))
        with Table(first.subtable("POLARIZATION")) as handle:
            corr = [np.asarray(c).reshape(-1) for c in handle.getcol("CORR_TYPE")]
        ant1, ant2 = np.asarray(table.getcol("ANTENNA1")), np.asarray(table.getcol("ANTENNA2"))
        time = np.asarray(table.getcol("TIME"), dtype=np.float64)
        ddid = np.asarray(table.getcol("DATA_DESC_ID"))
        data = np.asarray(table.getcol("DATA"))
        flag = np.asarray(table.getcol("FLAG"), dtype=bool)
        weight = np.asarray(table.getcol("WEIGHT"), dtype=np.float64)
        if "FLAG_ROW" in table.colnames():
            flag |= np.asarray(table.getcol("FLAG_ROW"), dtype=bool)[:, None, None]
    nant, nspw = len(names), int(spw_of.max()) + 1
    spw = spw_of[ddid]
    times = np.unique(time)
    scan_of_time = np.concatenate([[0], np.cumsum(np.diff(times) > scan_gap)])
    scan = scan_of_time[np.searchsorted(times, time)]
    out = {"antennas": names, "nspw": nspw}
    for hand, codes in _PARALLEL.items():
        column = np.full(ddid.size, -1)
        for dd in np.unique(ddid):
            types = list(corr[int(pol_of[dd])])
            match = [types.index(c) for c in codes if c in types]
            if match:
                column[ddid == dd] = match[0]
        usable = column >= 0
        rows = np.flatnonzero(usable)
        v = data[rows, :, column[rows]]
        f = flag[rows, :, column[rows]]
        w = np.where(f, 0.0, weight[rows, column[rows]][:, None])
        row_v = (np.where(w > 0, v, 0).astype(np.complex128) * w).sum(axis=1)
        row_w = w.sum(axis=1)
        result_t, result_x, result_s = [], [], []
        for number in np.unique(scan[rows]):
            m = scan[rows] == number
            key = (ant1[rows][m] * nant + ant2[rows][m]) * nspw + spw[rows][m]
            uniq, inverse = np.unique(key, return_inverse=True)
            vs = np.bincount(inverse, weights=row_v[m].real) + 1j * np.bincount(inverse, weights=row_v[m].imag)
            ws = np.bincount(inverse, weights=row_w[m])
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(ws > 0, vs / np.where(ws > 0, ws, 1), np.nan)
            base, s = np.divmod(uniq, nspw)
            a1, a2 = np.divmod(base, nant)
            x, sigma = scan_subband_gains(a1, a2, s, mean, ws, nant, nspw)
            if np.isfinite(x).any():
                result_t.append(float(np.median(time[rows][m])))
                result_x.append(x)
                result_s.append(sigma)
        out[hand] = {"time": np.asarray(result_t), "x": np.asarray(result_x).reshape(-1, nant, nspw),
                     "sigma": np.asarray(result_s).reshape(-1, nant, nspw)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Static levels, time behaviour, consensus
# ---------------------------------------------------------------------------------------------------------------
def static_levels(measured: list, *, min_sigma: float = STATIC_SIGMA) -> dict:
    """Per hand: (nant, nspw) static log level of each subband from every scan of every calibrator.

    ``measured`` holds :func:`subband_gains` results with the same antennas. The inverse-variance mean over all
    scans; a level within ``min_sigma`` standard errors of zero is set to zero, and each antenna's levels are
    centred again (the flux scale of the antenna is not this table's business).
    """
    out = {}
    for hand in _PARALLEL:
        num, den = None, None
        for result in measured:
            block = result.get(hand)
            if block is None or not block["x"].size:
                continue
            x, sigma = block["x"], block["sigma"]
            w = np.where(np.isfinite(x) & np.isfinite(sigma) & (sigma > 0), 1.0 / np.where(sigma > 0, sigma, 1) ** 2, 0)
            contribution = (np.where(w > 0, x, 0) * w).sum(axis=0)
            num = contribution if num is None else num + contribution
            den = w.sum(axis=0) if den is None else den + w.sum(axis=0)
        if num is None:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            level = np.where(den > 0, num / den, 0.0)
            error = np.where(den > 0, 1.0 / np.sqrt(den), np.inf)
        level = np.where(np.abs(level) >= min_sigma * error, level, 0.0)
        out[hand] = level - level.mean(axis=1, keepdims=True)
    return out


def smooth(times, values, weights, grid, window: float = WINDOW, *, error: bool = False):
    """Weighted running mean of ``values`` over +-window/2 around each of ``grid`` (NaN without samples).

    With ``error``, also its standard error ``1 / sqrt(sum w)`` (the weights being inverse variances)."""
    times, values, weights, grid = (np.asarray(a, dtype=np.float64) for a in (times, values, weights, grid))
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    times, values, weights = times[ok], values[ok], weights[ok]
    out = np.full(grid.shape, np.nan)
    err = np.full(grid.shape, np.nan)
    if not times.size:
        return (out, err) if error else out
    order = np.argsort(times)
    times, values, weights = times[order], values[order], weights[order]
    cw = np.concatenate([[0.0], np.cumsum(weights)])
    cv = np.concatenate([[0.0], np.cumsum(weights * values)])
    lo = np.searchsorted(times, grid - window / 2.0, side="left")
    hi = np.searchsorted(times, grid + window / 2.0, side="right")
    has = hi > lo
    total = cw[hi[has]] - cw[lo[has]]
    out[has] = (cv[hi[has]] - cv[lo[has]]) / total
    err[has] = 1.0 / np.sqrt(total)
    return (out, err) if error else out


def interpolate(times, values, weights, grid, max_gap: float = WINDOW, *, error: bool = False):
    """``values`` at ``times`` (one per scan) linearly interpolated onto ``grid``, as a calibrator's gains are.

    Samples with a non-positive or non-finite weight (inverse variance) are left out; a grid time between two
    samples more than ``max_gap`` apart takes the nearer one if it lies within ``max_gap / 2``, as does one before
    the first sample or after the last; anything farther is NaN. With ``error``, also the standard error of the
    interpolation, ``sqrt((1 - f)**2 / w0 + f**2 / w1)``.
    """
    times, values, weights, grid = (np.asarray(a, dtype=np.float64) for a in (times, values, weights, grid))
    ok = np.isfinite(times) & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    times, values, weights = times[ok], values[ok], weights[ok]
    out = np.full(grid.shape, np.nan)
    err = np.full(grid.shape, np.nan)
    if not times.size:
        return (out, err) if error else out
    # One sample per time (the inverse-variance mean of any repeated time).
    times, inverse = np.unique(times, return_inverse=True)
    wsum = np.bincount(inverse, weights=weights)
    values = np.bincount(inverse, weights=weights * values) / wsum
    variance = 1.0 / wsum
    right = np.clip(np.searchsorted(times, grid, side="left"), 0, times.size - 1)
    left = np.clip(right - 1, 0, times.size - 1)
    exact = times[right] == grid
    left = np.where(exact | (grid < times[0]), right, left)
    span = times[right] - times[left]
    f = np.where(span > 0, (grid - times[left]) / np.where(span > 0, span, 1.0), 0.0)
    f = np.clip(f, 0.0, 1.0)
    bridged = span <= max_gap
    value = (1.0 - f) * values[left] + f * values[right]
    sigma = np.sqrt((1.0 - f) ** 2 * variance[left] + f ** 2 * variance[right])
    # Not bridged (a gap, or beyond either end): the nearer sample, if close enough.
    near = np.where(np.abs(grid - times[left]) <= np.abs(times[right] - grid), left, right)
    close = np.abs(grid - times[near]) <= max_gap / 2.0
    use_near = ~bridged | (grid < times[0]) | (grid > times[-1])
    out = np.where(use_near, np.where(close, values[near], np.nan), value)
    err = np.where(use_near, np.where(close, np.sqrt(variance[near]), np.nan), sigma)
    return (out, err) if error else out


def consensus(curves: list, *, min_change: float, errors: Optional[list] = None, significance: float = SIGNIFICANCE,
              agreement: float = AGREEMENT, min_correlation: float = MIN_CORRELATION) -> np.ndarray:
    """What every curve agrees on (the curves run along the first axis after the curve index: time).

    Kept where all curves depart from zero the same way, each by ``significance`` of its error (``errors``; none
    given: no test), and differ by at most ``agreement`` of the largest departure - then by the smallest departure
    (minmod); and only along a series whose curves correlate at ``min_correlation`` over time (an episode both
    see, not two model errors that share a sign by chance). Elsewhere, and below ``min_change``, zero. NaN in a
    curve counts as no agreement.
    """
    stack = np.asarray(curves, dtype=np.float64)
    if stack.shape[0] < 2:
        return np.zeros(stack.shape[1:])
    finite = np.all(np.isfinite(stack), axis=0)
    filled = np.where(np.isfinite(stack), stack, 0.0)
    magnitude = np.abs(filled)
    same = finite & (np.all(filled > 0, axis=0) | np.all(filled < 0, axis=0))
    same &= (magnitude.max(axis=0) - magnitude.min(axis=0)) <= agreement * magnitude.max(axis=0)
    if errors is not None:
        err = np.asarray(errors, dtype=np.float64)
        same &= np.all(np.isfinite(err) & (magnitude >= significance * err), axis=0)
    if min_correlation > -1 and stack.shape[1] > 2:
        flat = filled.reshape(stack.shape[0], stack.shape[1], -1)
        ok = finite.reshape(stack.shape[1], -1)
        correlated = np.zeros(flat.shape[2], dtype=bool)
        for k in range(flat.shape[2]):
            m = ok[:, k]
            if m.sum() < 3:
                continue
            series = flat[:, m, k]
            if np.any(np.std(series, axis=1) == 0):
                continue
            c = np.corrcoef(series)
            correlated[k] = np.min(c[np.triu_indices(c.shape[0], 1)]) >= min_correlation
        same &= correlated.reshape(stack.shape[2:])[None] if stack.ndim > 2 else correlated[0]
    smallest = np.sign(filled[0]) * magnitude.min(axis=0)
    out = np.where(same, smallest, 0.0)
    return np.where(np.abs(out) >= min_change, out, 0.0)


def widen(mask, grid, half: float) -> np.ndarray:
    """``mask`` (time along the first axis, at ``grid``) true also within ``half`` of any time where it is."""
    mask = np.asarray(mask, dtype=bool)
    grid = np.asarray(grid, dtype=np.float64)
    out = np.zeros_like(mask)
    for k, t in enumerate(grid):
        out[k] = mask[np.abs(grid - t) <= half].any(axis=0)
    return out


def pooled(curves, errors) -> np.ndarray:
    """Inverse-variance mean of the calibrators' ``curves`` (first axis) where any is finite, NaN elsewhere."""
    curves, errors = np.asarray(curves, dtype=np.float64), np.asarray(errors, dtype=np.float64)
    weight = np.where(np.isfinite(curves) & np.isfinite(errors) & (errors > 0),
                      1.0 / np.where(errors > 0, errors, 1.0) ** 2, 0.0)
    total = weight.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (np.where(weight > 0, curves, 0.0) * weight).sum(axis=0) / total, np.nan)


def combine(curves, errors, *, consistency: float = CONSISTENCY) -> np.ndarray:
    """One value from the calibrators' ``curves`` (first axis) at each point: their inverse-variance mean where every
    pair differs by at most ``consistency`` standard errors of the difference (they measure the same gain); else the
    smallest departure where all depart the same way (minmod: the model errors of one calibrator are not
    transferred), else zero. NaN where a curve is NaN."""
    stack, err = np.asarray(curves, dtype=np.float64), np.asarray(errors, dtype=np.float64)
    finite = np.all(np.isfinite(stack) & np.isfinite(err), axis=0)
    filled = np.where(np.isfinite(stack), stack, 0.0)
    consistent = np.ones(stack.shape[1:], dtype=bool)
    for i in range(stack.shape[0]):
        for j in range(i + 1, stack.shape[0]):
            spread = np.sqrt(np.where(np.isfinite(err[i]), err[i], np.inf) ** 2
                             + np.where(np.isfinite(err[j]), err[j], np.inf) ** 2)
            consistent &= np.abs(filled[i] - filled[j]) <= consistency * spread
    same = np.all(filled > 0, axis=0) | np.all(filled < 0, axis=0)
    smallest = np.sign(filled[0]) * np.abs(filled).min(axis=0)
    out = np.where(consistent, pooled(stack, err), np.where(same, smallest, 0.0))
    return np.where(finite, out, np.nan)


def episodes(trends, trend_errors, grid, *, window: float, min_change: float, subband_axis: Optional[int] = None):
    """Where the calibrators see the same episode: their smoothed curves (``trends``) correlate over the observation
    and depart the same way, each significantly (:func:`consensus`, with no limit on how much more one departs:
    V589D KE rose x1.25 on one calibrator and x1.6 on the other, and a ratio test cut 40 min out of the episode),
    in at least half of the subbands along ``subband_axis`` (of one curve) when given, widened by ``window / 2``."""
    gate = consensus(list(trends), errors=list(trend_errors), min_change=min_change, agreement=1.0) != 0
    if subband_axis is not None:
        gate = gate.mean(axis=subband_axis) >= 0.5
    return widen(gate, grid, window / 2.0)


def subband_time_behaviour(references: list, static: dict, grid, *, window: float = WINDOW,
                           min_change: float = MIN_SUBBAND_CHANGE) -> dict:
    """Per hand: (ngrid, nant, nspw) log departure from the static level during the episodes every phase calibrator
    sees (:func:`episodes`), from their scans interpolated and pooled (:func:`interpolate`, :func:`pooled`)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # antennas a calibrator never saw: all NaN
        return _subband_time_behaviour(references, static, grid, window=window, min_change=min_change)


def _subband_time_behaviour(references: list, static: dict, grid, *, window: float, min_change: float) -> dict:
    grid = np.asarray(grid, dtype=np.float64)
    out = {}
    for hand in _PARALLEL:
        level = static.get(hand)
        blocks = [r.get(hand) for r in references]
        if level is None or any(b is None or not b["x"].size for b in blocks):
            continue
        nant, nspw = level.shape
        curves, errors, trends, trend_errors = [], [], [], []
        for block in blocks:
            residual = block["x"] - level[None]
            weight = np.where(np.isfinite(block["sigma"]) & (block["sigma"] > 0),
                              1.0 / np.where(block["sigma"] > 0, block["sigma"], 1) ** 2, 0)
            # The formal errors of the per-scan solution miss what changes from scan to scan without being a gain
            # (V589: 2-14 % beyond the thermal noise, not shared by the calibrators): scaled to the scatter seen.
            # Robust scan-to-scan scatter: from the differences of consecutive scans (a real step is one outlier).
            scatter = 1.4826 * np.nanmedian(np.abs(np.diff(residual, axis=0)), axis=0) / np.sqrt(2.0) \
                if residual.shape[0] > 2 else np.zeros(residual.shape[1:])
            formal = np.nanmedian(np.where(weight > 0, 1.0 / np.sqrt(np.where(weight > 0, weight, 1)), np.nan), axis=0)
            inflate = np.where(np.isfinite(scatter / formal), np.maximum(scatter / formal, 1.0), 1.0) ** 2
            curve = np.full((grid.size, nant, nspw), np.nan)
            error = np.full((grid.size, nant, nspw), np.nan)
            trend = np.full((grid.size, nant, nspw), np.nan)
            trend_error = np.full((grid.size, nant, nspw), np.nan)
            for a in range(nant):
                for s in range(nspw):
                    w = weight[:, a, s] / inflate[a, s]
                    curve[:, a, s], error[:, a, s] = interpolate(block["time"], residual[:, a, s], w, grid, window,
                                                                 error=True)
                    trend[:, a, s], trend_error[:, a, s] = smooth(block["time"], residual[:, a, s], w, grid, window,
                                                                  error=True)
            curves.append(curve)
            errors.append(error)
            trends.append(trend)
            trend_errors.append(trend_error)
        gate = episodes(trends, trend_errors, grid, window=window, min_change=min_change, subband_axis=2)
        values = combine(curves, errors)
        agreed = np.where(gate[:, :, None] & np.isfinite(values), values, 0.0)
        out[hand] = agreed - agreed.mean(axis=2, keepdims=True)
    return out


def solutions(times, values) -> tuple:
    """One sample per solution: a run of identical consecutive ``values`` (a scan's solution repeated on every
    integration of the table) becomes its mean time and value. Their differences are then scan-to-scan: repeated
    rows made the noise estimate zero and every departure significant (V589D)."""
    times, values = np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if not values.size:
        return times, values
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    counts = np.diff(np.r_[starts, values.size])
    return np.add.reduceat(times, starts) / counts, values[starts]


def covered(times, antenna: str, measured: Optional[dict], *, tolerance: float = COVERAGE_TOLERANCE) -> np.ndarray:
    """Which of ``times`` fall in a scan of ``measured`` (:func:`subband_gains` of that calibrator) where ``antenna``
    has data: the nearest scan within ``tolerance`` has a finite subband solution for it in either hand. Without
    ``measured``, all of them."""
    times = np.asarray(times, dtype=np.float64)
    if measured is None:
        return np.ones(times.shape, dtype=bool)
    if antenna not in measured.get("antennas", []):
        return np.zeros(times.shape, dtype=bool)
    a = list(measured["antennas"]).index(antenna)
    out = np.zeros(times.shape, dtype=bool)
    for hand in _PARALLEL:
        block = measured.get(hand)
        if block is None or not np.asarray(block["time"]).size:
            continue
        scans = np.asarray(block["time"], dtype=np.float64)
        order = np.argsort(scans)
        scans, has = scans[order], np.isfinite(np.asarray(block["x"])[order, a, :]).any(axis=1)
        right = np.clip(np.searchsorted(scans, times), 0, scans.size - 1)
        left = np.clip(right - 1, 0, scans.size - 1)
        nearest = np.where(np.abs(scans[left] - times) <= np.abs(scans[right] - times), left, right)
        out |= has[nearest] & (np.abs(scans[nearest] - times) <= tolerance)
    return out


def band_time_behaviour(tables: list, grid, *, window: float = WINDOW, min_change: float = MIN_BAND_CHANGE,
                        coverage: Optional[list] = None) -> dict:
    """``{antenna: (ngrid,) log gain}`` of the calibrators' per-scan amplitude self-calibration (``selfampt``) tables
    during the episodes all of them see (:func:`episodes`), their scans interpolated and combined; antennas without
    one are left out.

    ``coverage`` (one :func:`subband_gains` result per table, or None) keeps only the solutions of scans where the
    antenna has data on that calibrator: the tables hold a unity gain wherever it has none (V589D HB, not up until
    6.5 h: half its rows were 1.000, read as measured "no change" between real x0.78 solutions, steps of 23 %).
    """
    from .apply import load_caltable

    grid = np.asarray(grid, dtype=np.float64)
    loaded = [load_caltable(str(path)) for path in tables]
    names = sorted(set.intersection(*[{str(a) for a in t.antenna_names} for t in loaded])) if loaded else []
    out = {}
    for name in names:
        curves, errors, trends, trend_errors = [], [], [], []
        for index, table in enumerate(loaded):
            antenna = [str(a) for a in table.antenna_names].index(name)
            rows = np.flatnonzero((table.antenna1 == antenna) & (table.spw_id == np.min(table.spw_id))
                                  & ~table.flag[:, 0, 0])
            rows = rows[covered(table.time[rows], name, coverage[index] if coverage else None)]
            if rows.size < 2:
                for store in (curves, errors, trends, trend_errors):
                    store.append(np.full(grid.size, np.nan))
                continue
            order = np.argsort(table.time[rows])
            times, log_gain = solutions(table.time[rows[order]], np.log(np.abs(table.param[rows[order], 0, 0])))
            # Per-scan noise from the scan-to-scan differences, as inverse-variance weights.
            noise = 1.4826 * np.median(np.abs(np.diff(log_gain))) / np.sqrt(2.0) if log_gain.size > 2 else 0.0
            weight = np.full(log_gain.size, 1.0 / max(noise, 1e-3) ** 2)
            curve, error = interpolate(times, log_gain, weight, grid, window, error=True)
            trend, trend_error = smooth(times, log_gain, weight, grid, window, error=True)
            curves.append(curve)
            errors.append(error)
            trends.append(trend)
            trend_errors.append(trend_error)
        gate = episodes(trends, trend_errors, grid, window=window, min_change=min_change)
        values = combine(curves, errors)
        agreed = np.where(gate & np.isfinite(values), values, 0.0)
        if np.any(agreed != 0):
            out[name] = agreed
    return out


# ---------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------
def _spw_setup(ms_path) -> tuple:
    """(names, mean frequency (nspw,), total width (nspw,)) of the parent measurement set."""
    from ..casacore_format.table import Table

    with Table(ms_path) as table:
        first = table.parts[0] if table.parts else table
        with Table(first.subtable("ANTENNA")) as handle:
            names = [str(n) for n in handle.getcol("NAME")]
        with Table(first.subtable("SPECTRAL_WINDOW")) as handle:
            freq = np.array([np.mean(np.asarray(f, dtype=np.float64)) for f in handle.getcol("CHAN_FREQ")])
            width = np.array([np.sum(np.abs(np.asarray(w, dtype=np.float64))) for w in handle.getcol("CHAN_WIDTH")])
    return names, freq, width


def write_amplitude_table(path, parent_ms, times, gains: dict, antennas: list) -> int:
    """Write a ``G Jones`` amplitude table: ``gains[hand]`` is (ntime, nant, nspw) log gain (the factor the data
    are too high by), antennas named by ``antennas``. Returns the number of rows."""
    from .caltable import write_jones_table

    names, freq, width = _spw_setup(parent_ms)
    times = np.asarray(times, dtype=np.float64)
    nspw = freq.size
    rows_t, rows_a, rows_s, values = [], [], [], []
    for k, t in enumerate(times):
        for a, name in enumerate(antennas):
            if name not in names:
                continue
            for s in range(nspw):
                pair = [np.exp(gains[h][k, a, s]) if h in gains and s < gains[h].shape[2] else 1.0 for h in ("R", "L")]
                rows_t.append(t)
                rows_a.append(names.index(name))
                rows_s.append(s)
                values.append(pair)
    cparam = np.asarray(values, dtype=np.complex64).reshape(-1, 1, 2)
    nrow = cparam.shape[0]
    path = Path(path)
    if path.exists():
        import shutil
        shutil.rmtree(path)
    write_jones_table(path, parent_ms, viscal="G Jones", times=np.asarray(rows_t), field_ids=np.zeros(nrow, int),
                      spw_ids=np.asarray(rows_s), antenna_ids=np.asarray(rows_a), scan_numbers=np.zeros(nrow, int),
                      cparam=cparam, flag=np.zeros(cparam.shape, bool), snr=np.ones(cparam.shape, np.float32),
                      spw_chan_freq=freq, spw_chan_width=width)
    return nrow


def solve(parent_ms, references: dict, calibrators: dict, ampt_tables, out_dir, code: str, *,
          window: float = WINDOW, min_band_change: float = MIN_BAND_CHANGE,
          min_subband_change: float = MIN_SUBBAND_CHANGE, static_sigma: float = STATIC_SIGMA) -> dict:
    """Measure the three corrections (module docstring) and write their tables.

    ``references`` / ``calibrators`` map source names to their calibrated splits: the phase calibrators (two or
    more for the time behaviour) and every calibrator (for the static levels); ``ampt_tables`` maps phase
    calibrators to their ``selfampt`` tables (a plain list of paths: no check of which scans had data). Returns
    ``{"subband": path or "", "band": path or "", "report": dict}``.
    """
    out_dir = Path(out_dir)
    measured = {name: subband_gains(path) for name, path in calibrators.items()}
    antennas = next(iter(measured.values()))["antennas"] if measured else []
    measured = {name: m for name, m in measured.items() if m["antennas"] == antennas}
    static = static_levels(list(measured.values()), min_sigma=static_sigma)
    refs = [measured[name] for name in references if name in measured]
    grid = np.unique(np.concatenate([np.asarray(m[h]["time"]) for m in refs for h in _PARALLEL if h in m]
                                    or [np.zeros(0)]))
    report = {"static_percent": {}, "subband_time_percent": {}, "band_percent": {}, "references": list(references)}
    for hand, level in static.items():
        for a, name in enumerate(antennas):
            if np.any(level[a] != 0):
                report["static_percent"].setdefault(name, {})[hand] = [round(100 * (np.exp(v) - 1), 2) for v in level[a]]
    result = {"subband": "", "band": "", "report": report}
    if not static:
        return result
    shape = subband_time_behaviour(refs, static, grid, window=window, min_change=min_subband_change) \
        if len(refs) >= 2 and grid.size else {}
    times = grid if shape else np.array([0.0])
    gains = {}
    for hand, level in static.items():
        g = np.repeat(level[None], times.size, axis=0)
        if hand in shape:
            g = g + shape[hand]
            for a, name in enumerate(antennas):
                peak = np.max(np.abs(shape[hand][:, a, :]))
                if peak > 0:
                    report["subband_time_percent"].setdefault(name, {})[hand] = round(100 * float(peak), 1)
        gains[hand] = g
    if not shape:
        times = np.array([0.0, 1e12])                         # one level for the whole observation
        gains = {h: np.repeat(g[:1], 2, axis=0) for h, g in gains.items()}
    path = out_dir / f"{code}.ampcal_subband"
    write_amplitude_table(path, parent_ms, times, gains, antennas)
    result["subband"] = str(path)
    if isinstance(ampt_tables, dict):
        coverage = [measured.get(name) for name in ampt_tables]
        ampt_tables = list(ampt_tables.values())
    else:
        coverage = None
    if len(ampt_tables) >= 2 and grid.size:
        band = band_time_behaviour(ampt_tables, grid, window=window, min_change=min_band_change, coverage=coverage)
        if band:
            nspw = next(iter(static.values())).shape[1]
            g = np.zeros((grid.size, len(antennas), nspw))
            for a, name in enumerate(antennas):
                if name in band:
                    g[:, a, :] = band[name][:, None]
                    report["band_percent"][name] = round(100 * float(np.max(np.abs(np.exp(band[name]) - 1))), 1)
            path = out_dir / f"{code}.ampcal_band"
            write_amplitude_table(path, parent_ms, grid, {"R": g, "L": g}, antennas)
            result["band"] = str(path)
    return result
