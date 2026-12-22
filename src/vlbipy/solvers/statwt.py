"""Visibility weights from the noise measured in the data (the dask-ms backend's ``statwt``).

:func:`statwt` writes, for every row and correlation, the weight of one integration over one subband
(``chanbin='spw'``). With ``estimator="classic"`` that is exactly what ``casatasks.statwt`` writes with its default
binning (one integration per bin, correlations separately, ``statalg='classic'``): the population variances of the
real and imaginary parts over the unflagged channels, and the weight ``2 / (var_re + var_im)`` (checked against
CASA on GL048, relative difference 6e-8).

That scatter counts everything that is not constant across the subband as noise: on a bright source, a residual
delay (a calibrator without fringe solutions of its own: a phase slope of a turn across the band), the bandpass
ripple or the source's structure. Weights hundreds of times too low followed on such a field. The default estimator
(``"differences"``) measures the noise from the second differences across the channels instead,
``V[c+1] - 2 V[c] + V[c-1]``, which cancel anything smooth in frequency, with a mean that ignores RFI spikes (values
beyond ten times the median). A phase that winds across the channels is not smooth: a residual delay of hundreds of ns
(a station clock that jumped between scans, a fringe solution found in noise) turns the phase by a large fraction of a
turn per channel, and the second differences of a bright source then hold its signal (seen: weights 200x too low on
an antenna's 3C286 baselines). Such a delay is taken out first (:func:`residual_phase_steps`): the delay spectrum is
summed over the rows of each baseline, subband, hand and scan, and where its peak stands clear of what noise reaches,
every row of the group is derotated by it. The group's own delay is not fitted to any one row's noise, and the
channel-noise correlation is rotated with the data, so the noise is measured without bias either way.

Correlator channels are not independent: a window function makes the noise of neighbouring channels correlated (an
EVN correlator gives rho1 ~ +0.5 next door, ~0 beyond). Both estimators then go wrong in absolute terms: the second
differences cancel part of the noise (their variance is ``6 - 8 rho1 + 2 rho2`` times the channel's, not 6), and the
sum of the channel weights - what averaging the channels (split, the gain solves) relies on - overstates the weight
of the average by ``1 + 2 sum (1 - k/N) rho_k`` (about 1.9). The correlation is therefore measured on noise-like rows
of every subband (:func:`channel_correlation`) and both factors are taken out: the weight of every channel is the one
whose sum over the subband gives the measured noise of the subband average.

A row/correlation with fewer than ``minsamp`` unflagged channels gets weight 0 and is flagged. WEIGHT_SPECTRUM (when
present) holds the weight on every channel, WEIGHT the same value per correlation, FLAG_ROW whether a row is now
entirely flagged.

Unlike CASA, SIGMA (and SIGMA_SPECTRUM) is updated too, by the ratio of the old to the new weight: ``sigma *
sqrt(w_old / w_new)``. Every later applycal rebuilds the weights from SIGMA, so CASA's statwt on the corrected column
only lasts until the chain is applied again - and the pipeline re-solves and applies after reweighting (third pass,
self-calibration). Carrying the measured excess noise in SIGMA instead keeps it through any later chain: an antenna
noisier than its Tsys says (x6 off) otherwise returns to its nominal weight and dominates the faint-target image with
its noise.

Every row is independent, so the parts of a Multi-MS are processed by parallel worker processes, each reading and
writing its own table. When the calibration of a field was deferred (:mod:`vlbipy.solvers.corrected`), its corrected
data are computed from DATA as they are read.
"""
from __future__ import annotations

import time as _time
import warnings as pywarnings
from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from .calblock import sigma_to_weight
from .corrected import begin_write, mark_written, view as corrected_view, weights_set
from .msio import open_table, read_layout, table_engine
from .workers import run_jobs

logger = get_logger()

#: Rows per read/write block (64 channels x 4 correlations: 40 MB of visibilities).
STATWT_ROWS = 50_000


#: Estimators of :func:`row_weights`.
ESTIMATORS = ("differences", "classic")
#: Unflagged second differences a row and correlation needs for the ``differences`` estimator; with fewer it
#: falls back to the classic scatter (corrected for the channel correlation).
MIN_SECOND_DIFFERENCES = 4
#: Second differences beyond this many times the row's median are left out of its mean (RFI spikes).
CLIP_MEDIANS = 10.0
#: Mean of an exponential variable kept below ``CLIP_MEDIANS`` medians, over its full mean: divides the clipped mean.
_CLIPPED_MEAN = (1.0 - np.exp(-CLIP_MEDIANS * np.log(2.0)) * (1.0 + CLIP_MEDIANS * np.log(2.0))) \
    / (1.0 - np.exp(-CLIP_MEDIANS * np.log(2.0)))
#: Lags of the channel-noise correlation measured and used.
CORRELATION_LAGS = 3
#: A residual delay is taken out of a group of rows when the peak of their summed delay spectrum exceeds its mean
#: over the lags by ``shape * (1 + DELAY_PEAK_MARGIN / sqrt(rows))``, ``shape`` being where the spectrum of the
#: correlated channel noise peaks (``1 + 2 sum |rho_k|``): noise stays below it (one row: ~2% of groups at most).
DELAY_PEAK_MARGIN = 5.0
#: Rows transformed at once by :func:`residual_phase_steps` (bounds its memory: 4096 x 128 x 4 float32, 8 MB).
DELAY_BLOCK_ROWS = 4096


def residual_phase_steps(values: np.ndarray, flags: np.ndarray, groups: Optional[np.ndarray] = None,
                         rho=None) -> np.ndarray:
    """The phase step per channel (radians) of a significant residual delay, per row and correlation; 0 elsewhere.

    ``values``/``flags`` are ``(nrow, nchan, ncorr)``; ``groups`` labels the rows that share one delay (a baseline,
    subband and scan; every row its own without it); ``rho`` the channel-noise lag correlations (``(lags,)`` or
    ``(nrow, lags)``). The power of the delay spectrum (``|FFT|^2`` across the channels, zero-padded twice) is
    summed over the rows of each group; a peak above ``shape * (1 + DELAY_PEAK_MARGIN / sqrt(rows))`` times the mean
    over the lags (:data:`DELAY_PEAK_MARGIN`) is a delay, its position refined between the lags by a parabola.
    """
    nrow, nchan, ncorr = values.shape
    steps = np.zeros((nrow, ncorr))
    if nchan < 8 or nrow == 0:
        return steps
    nfft = 2 * nchan
    good = ~flags
    labels = np.arange(nrow) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
    ngroup = int(labels.max()) + 1
    order = np.argsort(labels, kind="stable")
    ordered = labels[order]
    power = np.zeros((ngroup, nfft, ncorr), dtype=np.float32)
    rows = np.zeros((ngroup, ncorr))
    for lo in range(0, nrow, DELAY_BLOCK_ROWS):
        pick = order[lo:lo + DELAY_BLOCK_ROWS]
        lab = ordered[lo:lo + DELAY_BLOCK_ROWS]
        spectrum = np.fft.fft(np.where(good[pick], values[pick], 0).astype(np.complex64), n=nfft, axis=1)
        runs = np.r_[0, np.flatnonzero(np.diff(lab)) + 1]
        power[lab[runs]] += np.add.reduceat((spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32), runs,
                                            axis=0)
        rows[lab[runs]] += np.add.reduceat((good[pick].sum(axis=1) >= 4).astype(np.float64), runs, axis=0)
    mean = power.mean(axis=1, dtype=np.float64)
    peak_at = power.argmax(axis=1)                                           # (ngroup, ncorr)
    pick = lambda k: np.take_along_axis(power, (k % nfft)[:, None, :], axis=1)[:, 0, :].astype(np.float64)
    peak, below, above = pick(peak_at), pick(peak_at - 1), pick(peak_at + 1)
    lags = np.zeros((nrow, 1)) if rho is None else np.asarray(rho, dtype=np.float64)
    lags = np.broadcast_to(lags if lags.ndim == 2 else lags[None, :], (nrow, lags.shape[-1]))
    first = np.zeros(ngroup, dtype=np.int64)
    first[ordered[::-1]] = order[::-1]                                       # a row of every group
    shape = 1.0 + 2.0 * np.abs(lags[first]).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        significant = (rows > 0) & (peak > shape * (1.0 + DELAY_PEAK_MARGIN / np.sqrt(np.maximum(rows, 1.0))) * mean)
        curvature = below - 2.0 * peak + above
        shift = np.where(curvature < 0, 0.5 * (below - above) / np.where(curvature < 0, curvature, -1.0), 0.0)
    cycles = (peak_at + np.clip(shift, -0.5, 0.5)) / nfft
    cycles = (cycles + 0.5) % 1.0 - 0.5                                      # cycles per channel, [-0.5, 0.5)
    group_steps = np.where(significant, 2.0 * np.pi * cycles, 0.0)
    return group_steps[labels]


def noise_factors(rho, nchan: int) -> tuple[float, float]:
    """``(kappa, inflation)`` of channel noise with lag correlations ``rho`` (lags 1, 2, ...) over ``nchan`` channels.

    ``kappa``: the variance of a second difference across channels over the variance of one channel
    (``6 - 8 rho1 + 2 rho2``; 6 for independent channels). ``inflation``: the variance of the mean of ``nchan``
    channels over that of as many independent ones (``1 + 2 sum (1 - k/N) rho_k``). Both are kept away from zero.
    """
    rho = [float(r) for r in (list(rho) + [0.0] * 3)[:max(3, len(list(rho)))]]
    kappa = 6.0 - 8.0 * rho[0] + 2.0 * rho[1]
    n = max(int(nchan), 1)
    inflation = 1.0 + 2.0 * sum((1.0 - k / n) * r for k, r in enumerate(rho, start=1) if k < n)
    return max(kappa, 0.5), max(inflation, 0.2)


def row_weights(values: np.ndarray, flags: np.ndarray, minsamp: int = 2, *, estimator: str = "differences",
                rho=None, inflation=1.0, groups: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """The weight of every row and correlation from ``(nrow, nchan, ncorr)`` values and flags.

    ``estimator="classic"``: casatasks.statwt's, ``2 / (var_re + var_im)`` from the scatter across the channels.
    ``"differences"``: ``1 / (sigma^2 inflation)``, with ``sigma^2`` (per real/imaginary part) from the second
    differences across the channels (``E|d2|^2 = 2 kappa sigma^2``; a mean without the spikes beyond
    :data:`CLIP_MEDIANS` medians); a row with fewer than :data:`MIN_SECOND_DIFFERENCES` of them uses the classic
    scatter. ``rho`` (lag correlations of the channel noise, ``(lags,)`` or ``(nrow, lags)``; independent channels
    without it) and ``inflation`` (:func:`noise_factors`; a number or an ``(nrow, 1)`` array) describe the
    correlation of neighbouring channels: the variance of a second difference is ``6 - 8 rho1 + 2 rho2`` times
    a channel's. A significant residual delay of the rows a ``groups`` label shares (a baseline, subband and scan)
    is taken out first (:func:`residual_phase_steps`); the noise turns with it, so a phase step ``theta`` per channel
    makes that ``6 - 8 rho1 cos(theta) + 2 rho2 cos(2 theta)``.

    Returns
    -------
    (weight, starved)
        ``weight`` float32 (nrow, ncorr), 0 where there are fewer than ``minsamp`` unflagged channels or no
        scatter; ``starved`` bool (nrow, ncorr), those same cells (to be flagged).
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"statwt estimator must be one of {', '.join(ESTIMATORS)}, not {estimator!r}")
    good = ~flags
    count = good.sum(axis=1)
    safe = np.maximum(count, 1)
    real = np.where(good, values.real, 0).astype(np.float64)
    imag = np.where(good, values.imag, 0).astype(np.float64)
    variance = np.zeros(count.shape, dtype=np.float64)
    for part in (real, imag):
        mean = part.sum(axis=1) / safe
        variance += (np.where(good, part - mean[:, None, :], 0) ** 2).sum(axis=1) / safe
    # No scatter (e.g. constant or zero-filled channels) cannot be weighted either: flagged like too few samples,
    # since a weight of 0 alone is undone by a later step that rebuilds the weight from SIGMA.
    starved = (count < int(minsamp)) | (variance <= 0)
    if estimator == "classic":
        with np.errstate(divide="ignore"):
            weight = np.where(starved, 0.0, 2.0 / np.where(variance > 0, variance, 1.0))
        return weight.astype(np.float32), starved
    sigma2 = variance / 2.0
    if values.shape[1] >= 3:
        # A phase step of phi per channel (a residual delay) leaves |2 sin(phi / 2)|^2 A in every second difference:
        # a delay the chain left (hundreds of ns: a clock jump, a fringe solution found in noise) makes a bright
        # source's second differences mostly signal. The delay a group of rows shares is taken out when it stands
        # clear of the noise; fitting each spectrum's own delay would fit part of its noise (15% low on pure noise).
        lags = np.zeros((values.shape[0], 2)) if rho is None else np.asarray(rho, dtype=np.float64)
        lags = np.broadcast_to(lags if lags.ndim == 2 else lags[None, :], (values.shape[0], lags.shape[-1]))
        lags = np.pad(lags, ((0, 0), (0, max(0, 2 - lags.shape[1]))))
        steps = residual_phase_steps(values, flags, groups, lags)
        if steps.any():
            values = values * np.exp(-1j * steps[:, None, :] * np.arange(values.shape[1])[None, :, None]).astype(
                np.complex64 if values.dtype == np.complex64 else np.complex128)
        kappa = np.maximum(6.0 - 8.0 * lags[:, :1] * np.cos(steps) + 2.0 * lags[:, 1:2] * np.cos(2.0 * steps), 0.5)
        second = values[:, 2:] - 2.0 * values[:, 1:-1] + values[:, :-2]
        usable = good[:, 2:] & good[:, 1:-1] & good[:, :-2]
        power = np.where(usable, np.abs(second.astype(np.complex128)) ** 2, np.nan)
        enough = usable.sum(axis=1) >= MIN_SECOND_DIFFERENCES
        if enough.any():
            with np.errstate(invalid="ignore"), pywarnings.catch_warnings():
                pywarnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(np.where(enough[:, None, :], power, 0.0), axis=1)
                kept = np.where(power <= CLIP_MEDIANS * median[:, None, :], power, np.nan)
                mean_power = np.nanmean(np.where(enough[:, None, :], kept, 0.0), axis=1) / _CLIPPED_MEAN
            sigma2 = np.where(enough, mean_power / (2.0 * kappa), sigma2)
            starved |= enough & ~(sigma2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(starved, 0.0,
                          1.0 / (np.where(sigma2 > 0, sigma2, 1.0) * np.asarray(inflation, dtype=np.float64)))
    return weight.astype(np.float32), starved


#: A weight this many times the median of its baseline, subband and scan is not one: the row has (nearly) no data and
#: so no scatter. RSM07: three rows of DE, 5e-4 Jy on a source of 2 Jy, weighed 1700-4300 times their baselines' others
#: and one of them was 45% of the chi-squared of the target. The largest honest ratio in 13 data sets: below 10.
MAX_WEIGHT_RATIO = 100.0


def outlying_weights(weight: np.ndarray, groups: np.ndarray, ratio: float = MAX_WEIGHT_RATIO) -> np.ndarray:
    """bool ``(nrow, ncorr)``: the weights more than ``ratio`` times the median of the positive ones of their group."""
    outlying = np.zeros(weight.shape, dtype=bool)
    for corr in range(weight.shape[1]):
        rows = np.flatnonzero(weight[:, corr] > 0)
        if not rows.size:
            continue
        order = rows[np.lexsort((weight[rows, corr], groups[rows]))]
        first = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
        count = np.diff(np.r_[first, order.size])
        median = weight[order[first + (count - 1) // 2], corr]
        outlying[order, corr] = weight[order, corr] > ratio * np.repeat(median, count)
    return outlying


#: Rows per subband read to measure the channel correlation, and the most row ranges they are taken from.
CORRELATION_ROWS = 60_000
CORRELATION_RUNS = 64
#: A row/correlation is noise-like when the mean of its amplitudes over their scatter is below this: Rayleigh noise
#: gives sqrt(pi / (4 - pi)) = 1.91 (scatter ~0.1 over 50 channels), a signal of SNR 0.7 per channel 2.3.
NOISE_LIKE_RATIO = 2.15


def lag_correlation(values: np.ndarray, flags: np.ndarray, lags: int = CORRELATION_LAGS) -> np.ndarray:
    """``(nrow, ncorr, lags)`` correlation of the mean-subtracted values with themselves ``k`` channels away, for
    the rows/correlations whose channels are all unflagged and noise-like (:data:`NOISE_LIKE_RATIO`); NaN elsewhere.
    The ``-F/N`` bias the subtracted mean leaves is taken out."""
    nrow, nchan, ncorr = values.shape
    out = np.full((nrow, ncorr, lags), np.nan)
    if nchan < lags + 4:
        return out
    complete = ~flags.any(axis=1)
    amplitude = np.abs(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = amplitude.mean(axis=1) / amplitude.std(axis=1)
    use = complete & (ratio < NOISE_LIKE_RATIO) & np.isfinite(ratio)
    if not use.any():
        return out
    centred = values - values.mean(axis=1, keepdims=True)
    power = (np.abs(centred) ** 2).mean(axis=1)
    raw = np.stack([np.real((centred[:, k:] * np.conj(centred[:, :nchan - k])).mean(axis=1))
                    for k in range(1, lags + 1)], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = raw / power[..., None]
    bias = (1.0 + 2.0 * np.nansum(rho, axis=-1, keepdims=True)) / nchan
    out[use] = (rho + bias)[use]
    return out


def _consecutive_differences(ant1, ant2, time, interval, values, flags) -> tuple[np.ndarray, np.ndarray]:
    """The differences of every baseline's consecutive integrations (``(npair, nchan, ncorr)``) and their flags: a
    source steady over an integration cancels, the noise keeps its channel correlation (twice its variance).
    ``interval`` (INTERVAL per row) may be None: the median time step between a baseline's rows stands for it."""
    key = np.asarray(ant1, dtype=np.int64) * 100_000 + np.asarray(ant2, dtype=np.int64)
    order = np.lexsort((time, key))
    k, t = key[order], np.asarray(time)[order]
    gap = np.diff(t)
    same = (k[1:] == k[:-1]) & (gap > 0)
    if interval is None:
        step = np.full(gap.shape, np.median(gap[same]) if same.any() else 0.0)
    else:
        step = np.asarray(interval)[order][1:]
    pair = same & (gap < 1.5 * np.maximum(step, 1e-3))
    later, earlier = order[1:][pair], order[:-1][pair]
    return values[later] - values[earlier], flags[later] | flags[earlier]


def channel_correlation(ms, layout: dict, *, engine: str, rows: int = CORRELATION_ROWS,
                        runs: int = CORRELATION_RUNS) -> dict:
    """The correlation of the noise of neighbouring channels in every subband of ``ms``, from DATA.

    Up to ``rows`` cross-correlation rows of every subband, from up to ``runs`` row ranges spread over the data set,
    differenced between consecutive integrations of each baseline (a source that is steady over one cancels, weak
    ones with a phase slope across the band included: those look like noise and would correlate the channels); the
    median over the noise-like differences of each (:func:`lag_correlation`; the band edges, the first and last
    sixteenth of the channels, left out). A subband without any falls back to the median of the others, and to
    independent channels without any at all.

    Returns
    -------
    dict
        ``{ddid: {"rho": [rho1, rho2, ...], "rows": rows used, "nchan": channels}}`` and ``"all"`` (the median
        of every subband's).
    """
    found: dict = {}
    by_ddid: dict = {}
    for index in range(len(layout["start"])):
        by_ddid.setdefault(int(layout["ddid"][index]), []).append(index)
    for ddid, indices in sorted(by_ddid.items()):
        spread = np.unique(np.linspace(0, len(indices) - 1, min(runs, len(indices))).round())
        picks = [indices[int(i)] for i in spread]
        per_run = max(rows // max(len(picks), 1), 200)
        samples, nchan = [], 0
        for index in picks:
            path = layout["parts"][int(layout["part"][index])]
            start, nrow = int(layout["start"][index]), min(int(layout["nrow"][index]), per_run)
            handle = open_table(path, readonly=True, engine=engine)
            try:
                a1 = np.asarray(handle.getcol("ANTENNA1", start, nrow))
                a2 = np.asarray(handle.getcol("ANTENNA2", start, nrow))
                cross = np.flatnonzero(a1 != a2)
                if cross.size < 2:
                    continue
                time = np.asarray(handle.getcol("TIME", start, nrow))[cross]
                try:
                    interval = np.asarray(handle.getcol("INTERVAL", start, nrow))[cross]
                except Exception:  # noqa: BLE001 - a table without it: the data's own time step decides
                    interval = None
                values = np.asarray(handle.getcol("DATA", start, nrow))[cross]
                flags = np.asarray(handle.getcol("FLAG", start, nrow), dtype=bool)[cross]
            finally:
                handle.close()
            values, flags = _consecutive_differences(a1[cross], a2[cross], time, interval, values, flags)
            if not values.shape[0]:
                continue
            nchan = max(nchan, int(values.shape[1]))
            edge = max(values.shape[1] // 16, 1)
            inner = slice(edge, values.shape[1] - edge)
            rho = lag_correlation(values[:, inner], flags[:, inner])
            samples.append(rho.reshape(-1, rho.shape[-1]))
        stacked = np.concatenate(samples) if samples else np.empty((0, CORRELATION_LAGS))
        usable = stacked[np.isfinite(stacked).all(axis=1)]
        if usable.shape[0] >= 50:
            found[ddid] = {"rho": [float(v) for v in np.median(usable, axis=0)], "rows": int(usable.shape[0]),
                           "nchan": nchan}
    measured = [entry["rho"] for entry in found.values()]
    overall = [float(v) for v in np.median(measured, axis=0)] if measured else [0.0] * CORRELATION_LAGS
    for ddid in by_ddid:
        found.setdefault(ddid, {"rho": overall, "rows": 0})
    found["all"] = {"rho": overall, "rows": int(sum(entry["rows"] for key, entry in found.items() if key != "all")),
                    "nchan": max([entry.get("nchan", 0) for entry in found.values()] or [0])}
    return found


def rescaled_sigma(sigma: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """``sigma * sqrt(old / new)`` where both weights are positive, ``sigma`` unchanged elsewhere.

    ``sigma`` is (nrow, ncorr) or (nrow, nchan, ncorr); ``old`` and ``new`` are (nrow, ncorr).
    """
    sigma = np.asarray(sigma, dtype=np.float32)
    old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    usable = (old > 0) & (new > 0)
    factor = np.sqrt(np.divide(old, new, out=np.ones_like(old), where=usable))
    if sigma.ndim == 3:
        factor = factor[:, None, :]
    return (sigma * factor).astype(np.float32)


def statwt_part_job(*, path: str, segments: list[dict], engine: str, column: str, minsamp: int,
                    has_weight_spectrum: bool, chunk_rows: int, view: Optional[dict] = None,
                    has_sigma_spectrum: bool = False, write_corrected: bool = False,
                    keep_flags: bool = False, estimator: str = "classic",
                    correlation: Optional[dict] = None) -> dict:
    """Worker job: reweight the row ranges ``segments`` of one table part in place.

    With ``view`` (:func:`vlbipy.solvers.corrected.view`), the segments of its fields are read from DATA and
    corrected as applycal would have written CORRECTED_DATA; with ``write_corrected`` they are also written
    there (and their calibration flags to FLAG), so the column holds the chain afterwards. SIGMA (and
    SIGMA_SPECTRUM) is rescaled by the ratio of the weights before and after (:func:`rescaled_sigma`).
    ``estimator`` and ``correlation`` (``{ddid: [rho1, rho2, ...]}``, :func:`channel_correlation`) go to
    :func:`row_weights`.
    With ``keep_flags``, the stored FLAG and FLAG_ROW of every chunk whose flags change are returned under
    ``originals`` (``[(start, flag, flag_row)]``), for the flag version (see :func:`statwt`).
    """
    from ..casacore_format import flatspectra
    from .applycal import corrected_chunks
    stats = {"rows": 0, "flagged_before": 0, "flagged_after": 0, "samples": 0,
             "wsum": 0.0, "wsum2": 0.0, "wcount": 0, "originals": []}
    # WEIGHT_SPECTRUM is written as WEIGHT in every channel; SIGMA_SPECTRUM keeps repeating SIGMA where it did. The
    # spectra known to do so in every row afterwards are recorded (:mod:`vlbipy.casacore_format.flatspectra`).
    flat = {"before": _recorded_flat_spectra(path), "repeats": True, "rows": 0}
    live = set(view["entries_by_field"]) if view is not None else set()

    def reweight(start: int, nrow: int, values: np.ndarray, flags: np.ndarray, old: np.ndarray,
                 on_disk: Optional[int] = None, sigma_spectrum: Optional[np.ndarray] = None) -> None:
        """``on_disk``: flagged samples of the chunk as stored, when ``flags`` may already differ from it;
        ``sigma_spectrum``: SIGMA_SPECTRUM of the chunk when the caller has already read it (the column is as
        large as half of DATA: reading it again cost an EVN experiment 12 GB per reweighting)."""
        before = int(np.count_nonzero(flags)) if on_disk is None else int(on_disk)
        rho, inflation = None, 1.0
        if estimator != "classic":
            ddids = np.asarray(handle.getcol("DATA_DESC_ID", start, nrow), dtype=np.int64)
            lags = {int(d): list((correlation or {}).get(int(d), [0.0, 0.0])) for d in np.unique(ddids)}
            width = max(len(v) for v in lags.values())
            rho = np.array([lags[int(d)] + [0.0] * (width - len(lags[int(d)])) for d in ddids])
            inflation = np.array([noise_factors(lags[int(d)], values.shape[1])[1] for d in ddids])[:, None]
        # The rows that share one residual delay and one noise level: a baseline, subband and scan.
        groups = np.unique(np.column_stack([np.asarray(handle.getcol(name, start, nrow), dtype=np.int64) for name in
                                            ("DATA_DESC_ID", "ANTENNA1", "ANTENNA2", "SCAN_NUMBER")]), axis=0,
                           return_inverse=True)[1].ravel()
        weight, starved = row_weights(values, flags, minsamp, estimator=estimator, rho=rho, inflation=inflation,
                                      groups=groups)
        starved |= outlying_weights(weight, groups)
        weight = np.where(starved, 0.0, weight).astype(np.float32)
        sigma = rescaled_sigma(handle.getcol("SIGMA", start, nrow), old, weight)
        if has_sigma_spectrum and sigma_spectrum is None:
            sigma_spectrum = handle.getcol("SIGMA_SPECTRUM", start, nrow)        # before these rows' weights change
        handle.putcol("SIGMA", sigma, start)
        if has_sigma_spectrum:
            spectrum = rescaled_sigma(sigma_spectrum, old, weight)
            flat["repeats"] = flat["repeats"] and flatspectra.repeats(spectrum, sigma)
            handle.putcol("SIGMA_SPECTRUM", spectrum, start)
        flat["rows"] += nrow
        flags |= starved[:, None, :]
        after = int(np.count_nonzero(flags))
        flag_row = flags.all(axis=(1, 2))
        stored_row = np.asarray(handle.getcol("FLAG_ROW", start, nrow), dtype=bool)
        row_changed = not np.array_equal(flag_row, stored_row)
        # Only a change of FLAG calls for the backup: a FLAG_ROW brought in line with FLAG (writers that set
        # FLAG alone leave fully flagged rows unmarked) changes no visibility's flag, and on an LBA epoch it
        # made every chunk look changed — a full flag version and the whole FLAG column sent back for nothing.
        if keep_flags and after != before:
            stats["originals"].append((start, np.asarray(handle.getcol("FLAG", start, nrow), dtype=bool),
                                       stored_row))
        if after != before:
            handle.putcol("FLAG", flags, start)
        if row_changed:
            handle.putcol("FLAG_ROW", flag_row, start)
        handle.putcol("WEIGHT", weight, start)
        if has_weight_spectrum:
            handle.putcol("WEIGHT_SPECTRUM", np.ascontiguousarray(np.broadcast_to(weight[:, None, :], flags.shape)),
                          start)
        # CASA's summary counts every unflagged sample (channel) a weight was computed from.
        nonzero = weight > 0
        used = weight[nonzero].astype(np.float64)
        samples = (~flags).sum(axis=1)[nonzero]
        stats["rows"] += nrow
        stats["samples"] += int(flags.size)
        stats["flagged_before"] += before
        stats["flagged_after"] += after
        stats["wsum"] += float((used * samples).sum())
        stats["wsum2"] += float((used * used * samples).sum())
        stats["wcount"] += int(samples.sum())

    handle = open_table(path, readonly=False, engine=engine)
    try:
        for segment in segments:
            if int(segment.get("field", -1)) in live:
                continue
            for offset in range(0, segment["nrow"], chunk_rows):
                start, nrow = segment["start"] + offset, min(chunk_rows, segment["nrow"] - offset)
                reweight(start, nrow, handle.getcol(column, start, nrow),
                         np.asarray(handle.getcol("FLAG", start, nrow), dtype=bool),
                         np.asarray(handle.getcol("WEIGHT", start, nrow), dtype=np.float32))
        corrected = [s for s in segments if int(s.get("field", -1)) in live]
        if corrected:
            sigma_column = "SIGMA_SPECTRUM" if has_sigma_spectrum else "SIGMA"
            for start, nrow, vis, flag, cube, weighted, flagged_before, sigma in corrected_chunks(
                    handle, corrected, entries_by_field=view["entries_by_field"], setup=view["setup"],
                    columns=view["columns"], parang=view["parang"], chunk_rows=chunk_rows, weights="sigma",
                    calflags=view["write_flags"], keep_sigma=True):
                # The weights the deferred applycal would write: calibrated where its chain scales them,
                # rebuilt from SIGMA elsewhere.
                if sigma is None:
                    sigma = handle.getcol(sigma_column, start, nrow)
                old = sigma_to_weight(sigma)
                old = old.mean(axis=1) if old.ndim == 3 else old
                if cube is not None:
                    rows = slice(None) if weighted is None else np.asarray(weighted, dtype=bool)
                    old[rows] = cube.mean(axis=1)[rows]
                if write_corrected:
                    handle.putcol("CORRECTED_DATA", vis, start)
                reweight(start, nrow, vis, flag, old, on_disk=flagged_before if write_corrected else None,
                         sigma_spectrum=sigma if has_sigma_spectrum else None)
        every_row = flat["rows"] >= handle.nrows()
    finally:
        handle.close()
    flat_after = set()
    if has_weight_spectrum and (every_row or "WEIGHT_SPECTRUM" in flat["before"]):
        flat_after.add("WEIGHT_SPECTRUM")
    if has_sigma_spectrum and flat["repeats"] and (every_row or "SIGMA_SPECTRUM" in flat["before"]):
        flat_after.add("SIGMA_SPECTRUM")
    flatspectra.mark(path, flat_after)
    return stats


def _recorded_flat_spectra(path) -> frozenset:
    """The spectra table part ``path`` records as one value per row (none when the native engine cannot open it)."""
    from ..casacore_format import flatspectra
    from ..casacore_format.table import Table
    from ..casacore_format.tabledat import UnsupportedTable
    try:
        with Table(path) as table:
            return flatspectra.flat_spectra(table)
    except (OSError, UnsupportedTable):
        return frozenset()


def _save_flags_before(ms, versionname: str, originals_by_part: list) -> None:
    """Save flag version ``versionname`` as the flags were before statwt changed the ``originals`` rows.

    ``originals_by_part``: ``[(part path, [(start, flag, flag_row), ...]), ...]`` from the jobs.
    """
    from ..casacore_format.table import Table
    from .flagmanager import _parts, save_version
    changed = [(path, item) for path, items in originals_by_part for item in items]
    if not changed:
        logger.info("statwt: no flag changed; flag version {!r} not needed", versionname)
        return
    # A version table holds the rows of every part in the order of the set: each part follows the previous ones.
    offsets, row = {}, 0
    for part in _parts(ms):
        offsets[str(Path(part).resolve())] = row
        with Table(part) as table:
            row += table.nrows()
    target = save_version(ms, versionname, comment="flags before statwt")
    with Table(target, readonly=False) as table:
        for path, (start, flag, flag_row) in changed:
            first = offsets[str(Path(path).resolve())] + int(start)
            table.putcol("FLAG", flag, first)
            table.putcol("FLAG_ROW", flag_row, first)


def statwt(ms, *, column: str = "CORRECTED_DATA", minsamp: int = 2, workers: Optional[int] = None,
              chunk_rows: int = STATWT_ROWS, write_corrected: bool = False,
              flagbackup: Optional[str] = None, estimator: str = "differences") -> dict:
    """Recompute WEIGHT (and WEIGHT_SPECTRUM) of every row of ``ms`` from the noise of ``column``.

    ``estimator``: ``"differences"`` (default) measures the noise from second differences across the channels and
    corrects it for the correlation of neighbouring channels, measured first (:func:`channel_correlation`);
    ``"classic"`` is casatasks.statwt's scatter about the mean (see the module docstring).

    SIGMA (and SIGMA_SPECTRUM) is rescaled to match, so that the weights a later applycal rebuilds from it
    keep the measured noise (see the module docstring).

    ``write_corrected``: the fields whose calibration is deferred (:mod:`vlbipy.solvers.corrected`) are
    corrected while read anyway; write that to CORRECTED_DATA in the same pass. Writing the column first and
    reading it back for statwt moved the whole data set through the disk twice more (and wrote calibrated
    weights only to overwrite them): 17 s -> ~10 s for the reweighting of an LBA epoch.

    ``flagbackup``: the name of a flag version holding the flags as they were before (as CASA's ``statwt``
    saves). It is only written when statwt changed a flag — usually it changes none, and copying the whole
    FLAG column for nothing cost 2 s an epoch — from the current flags with the changed rows put back.

    Returns
    -------
    dict
        ``mean`` and ``variance`` of the new non-zero weights over the unflagged samples (as CASA reports them),
        ``estimator``, ``correlation`` (per subband, for ``"differences"``), ``rows``,
        ``flagged_before``/``flagged_after`` sample counts and ``seconds``.
    """
    if int(minsamp) < 2:
        raise ValueError("minsamp must be >= 2")
    if estimator not in ESTIMATORS:
        raise ValueError(f"statwt estimator must be one of {', '.join(ESTIMATORS)}, not {estimator!r}")
    started = _time.perf_counter()
    engine = table_engine()
    layout = read_layout(ms, engine=engine)
    correlation = {}
    measured = None
    if estimator == "differences" and len(layout["start"]):
        try:
            measured = channel_correlation(ms, layout, engine=engine)
        except Exception as exc:  # noqa: BLE001 - the weights can still be measured, only less accurately
            logger.warning("statwt[dask-ms]: could not measure the channel-noise correlation ({}); the channels are "
                           "taken as independent, so the weights of channel averages may be up to ~2x too high", exc)
    if measured is not None:
        correlation = {ddid: entry["rho"] for ddid, entry in measured.items() if ddid != "all"}
        overall = measured["all"]
        logger.info("statwt[dask-ms]: channel-noise correlation {} (median of {} subband(s), {} noise-like "
                    "spectra); per channel kappa {:.2f}, inflation of the subband average {:.2f}",
                    " ".join(f"rho{k}={v:+.3f}" for k, v in enumerate(overall["rho"], start=1)),
                    sum(1 for key, entry in measured.items() if key != "all" and entry["rows"]), overall["rows"],
                    *noise_factors(overall["rho"], overall.get("nchan", 0) or 64))
        if not overall["rows"]:
            logger.warning("statwt[dask-ms]: no noise-like spectrum to measure the channel correlation on; the "
                           "channels are taken as independent")
    view = corrected_view(ms, column, columns=layout["columns"])
    if column not in layout["columns"] and (view is None or set(np.unique(layout["field"]).tolist())
                                            - set(view["entries_by_field"])):
        raise RuntimeError(f"{Path(ms).name} has no {column} column")
    write_through = bool(write_corrected) and view is not None and column == "CORRECTED_DATA"
    if write_through:
        from .applycal import ensure_column
        ensure_column(ms, "CORRECTED_DATA", "DATA", engine=engine)
        begin_write(ms, list(view["entries_by_field"]))
    jobs = []
    for part_index, path in enumerate(layout["parts"]):
        runs = np.flatnonzero(layout["part"] == part_index)
        if not runs.size:
            continue
        jobs.append({"path": path, "engine": engine, "column": column, "minsamp": int(minsamp),
                     "has_weight_spectrum": "WEIGHT_SPECTRUM" in layout["columns"], "chunk_rows": int(chunk_rows),
                     "has_sigma_spectrum": "SIGMA_SPECTRUM" in layout["columns"], "write_corrected": write_through,
                     "keep_flags": bool(flagbackup), "estimator": estimator, "correlation": correlation,
                     "segments": [{"start": int(layout["start"][i]), "nrow": int(layout["nrow"][i]),
                                   "field": int(layout["field"][i]), "ddid": int(layout["ddid"][i])} for i in runs],
                     "view": view})
    results = run_jobs("vlbipy.solvers.statwt:statwt_part_job", jobs, workers)
    if write_through:
        mark_written(ms, list(view["entries_by_field"]))
    if flagbackup:
        _save_flags_before(ms, flagbackup, [(job["path"], r.pop("originals")) for job, r in zip(jobs, results)])
    for result in results:
        result.pop("originals", None)
    # A deferred calibration (vlbipy.solvers.corrected) now weighs its data with these weights, as an applycal
    # written before statwt would.
    weights_set(ms, np.unique(layout["field"]).tolist())
    total = {name: sum(r[name] for r in results) for name in results[0]} if results else {}
    count = max(total.get("wcount", 0), 1)
    mean = total.get("wsum", 0.0) / count
    variance = (total.get("wsum2", 0.0) - count * mean * mean) / max(count - 1, 1)
    report = {"mean": mean, "variance": variance, "estimator": estimator,
              "correlation": {str(k): v for k, v in correlation.items()},
              "rows": total.get("rows", 0), "flagged_before": total.get("flagged_before", 0),
              "flagged_after": total.get("flagged_after", 0), "seconds": _time.perf_counter() - started}
    logger.info("statwt[dask-ms]: {} — {} row(s) in {} part(s), flagged {:.1%} -> {:.1%}, {:.1f}s",
                Path(ms).name, report["rows"], len(jobs),
                report["flagged_before"] / max(total.get("samples", 0), 1),
                report["flagged_after"] / max(total.get("samples", 0), 1), report["seconds"])
    return report
