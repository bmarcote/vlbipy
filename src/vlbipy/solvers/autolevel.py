"""Correlator-normalisation losses from the autocorrelation spectra, and Tsys excursions the data do not see.

The correlator (SFXC, DiFX) normalises every integration of every subband by the autocorrelation power: the
autocorrelation spectrum averages exactly 1 across the subband, and a cross-correlation is a coefficient. Power
the astronomical signal does not share - RFI - lowers the coefficient of every channel, also of the clean ones
the calibration keeps. The a-priori calibration multiplies by sqrt(Tsys_1 Tsys_2), which restores the amplitude
only when the measured Tsys rises with exactly that power. Measured on RM015 (L band, 1 s integrations):

* at the stations with nominal Tsys (JB, EF, T6, the e-MERLIN telescopes) nothing compensates: in the subbands
  with GLONASS and Iridium, 20-40% of the integrations lose more than 5% of their clean-channel power and
  5-16% more than 20%, and the calibrated amplitudes follow sqrt(clean-channel level) (correlation 0.65-0.94,
  slope ~1);
* at the stations with measured Tsys, the subband-specific Tsys excursions were mostly *not* seen by the
  correlated signal (WB subband 1: 19-653 K while its autocorrelation shape and cross-correlation coefficient
  stayed put), so the applied sqrt(Tsys) moved the amplitudes by up to 50%.

Two corrections, applied together (``[calibration.autocorr_level]``):

:func:`autolevel` writes a time-dependent ``G Jones`` amplitude table: per antenna, subband, hand and time bin,
``sqrt(r / r_ref)`` where ``r`` is the median of the inner channels of the autocorrelation over its mean over
the subband (the share of the power in the clean part of the band; the bandpass shape sets its RFI-free value)
and ``r_ref`` its RFI-free level (a high percentile over the observation). It is measured on every scan of
every source, so a target scan is corrected by its own autocorrelations, not by interpolation between
calibrator scans: RFI changes on seconds, far faster than any calibrator cycle. Source power passes the same
bandpass as the system noise, so it does not change ``r``.

:func:`level_tsys_subbands` keeps, of each subband's Tsys, its own level times the time behaviour common to all
subbands of that antenna and hand (elevation, weather, a receiver change): an excursion of one subband alone is
dropped. Its in-band RFI part is what :func:`autolevel` measures from the data themselves, so a station whose
Tsys did follow its RFI (TR on RM015) is not corrected twice. Broadband interference filling a whole subband
evenly would be invisible to both: that remains the job of the flagging.

On the RM015 phase calibrator the two together brought the residual subband x time amplitude scatter from 3.7%
to 2.3% (median over antennas) and the worst subbands from 24% to 3.4% (WB), 15% to 5.9% (HH), 12% to 4.9% (MC).
"""
from __future__ import annotations

import time as _time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from .msio import ms_parts, open_table, table_engine
from .workers import run_jobs

logger = get_logger()

#: Rows spanned by one read of a worker (the autocorrelations are read out of this many consecutive rows).
READ_ROWS = 25_000
#: Fewest subbands with a Tsys at one time for their common behaviour to replace a subband's own.
MIN_SUBBANDS = 3


def clean_fraction(spectrum: np.ndarray, edge: int) -> np.ndarray:
    """Median of the inner channels over the mean of all channels, per row and hand.

    ``spectrum`` is the real part of the autocorrelations, (nrow, nchan, nhand). NaN where the mean is not
    positive (no data).
    """
    nchan = spectrum.shape[1]
    edge = int(min(max(edge, 0), max((nchan - 1) // 2, 0)))
    inner = spectrum[:, edge:nchan - edge] if nchan - 2 * edge > 0 else spectrum
    mean = spectrum.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.median(inner, axis=1) / mean
    return np.where(mean > 0, ratio, np.nan).astype(np.float64)


def autolevel_part_job(*, path: str, engine: str, solint: float, edge_fraction: float,
                       read_rows: int = READ_ROWS) -> dict:
    """Worker job: the clean-channel fraction of every autocorrelation of one part, averaged per time bin.

    Returns
    -------
    dict
        One entry per (antenna, data description, scan, field, time bin): ``antenna``, ``ddid``, ``scan``,
        ``field`` (int arrays), ``time`` (mean TIME), ``ratio`` (nbin, nhand) mean clean fraction (NaN without
        data), ``count`` (rows averaged).
    """
    from .accor import _read_rows, _row_blocks
    empty = {"antenna": np.zeros(0, np.int64), "ddid": np.zeros(0, np.int64), "scan": np.zeros(0, np.int64),
             "field": np.zeros(0, np.int64), "time": np.zeros(0), "ratio": np.zeros((0, 2)),
             "count": np.zeros(0, np.int64)}
    handle = open_table(path, engine=engine)
    try:
        if handle.nrows() == 0:
            return empty
        a1 = np.asarray(handle.getcol("ANTENNA1"))
        auto = np.flatnonzero(a1 == np.asarray(handle.getcol("ANTENNA2")))
        if not auto.size:
            return empty
        index = {name: np.asarray(handle.getcol(name))[auto]
                 for name in ("TIME", "SCAN_NUMBER", "FIELD_ID", "DATA_DESC_ID")}
        ratios = []
        for block in _row_blocks(auto, read_rows):
            data = np.asarray(_read_rows(handle, "DATA", block))
            ncorr = data.shape[2]
            hands = [0, ncorr - 1] if ncorr > 1 else [0, 0]
            spectrum = data[:, :, hands].real.astype(np.float32)
            ratios.append(clean_fraction(spectrum, int(round(edge_fraction * spectrum.shape[1]))))
    finally:
        handle.close()
    ratio = np.concatenate(ratios)
    time = index["TIME"].astype(np.float64)
    keys = np.stack([a1[auto].astype(np.int64), index["DATA_DESC_ID"].astype(np.int64),
                     index["SCAN_NUMBER"].astype(np.int64), index["FIELD_ID"].astype(np.int64),
                     np.floor(time / solint).astype(np.int64)], axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = np.bincount(inverse, minlength=unique.shape[0])
    mean_time = np.bincount(inverse, time, minlength=unique.shape[0]) / count
    out_ratio = np.full((unique.shape[0], 2), np.nan)
    for hand in range(2):
        good = np.isfinite(ratio[:, hand])
        total = np.bincount(inverse[good], ratio[good, hand], minlength=unique.shape[0])
        number = np.bincount(inverse[good], minlength=unique.shape[0])
        with np.errstate(invalid="ignore", divide="ignore"):
            out_ratio[:, hand] = np.where(number > 0, total / np.maximum(number, 1), np.nan)
    return {"antenna": unique[:, 0], "ddid": unique[:, 1], "scan": unique[:, 2], "field": unique[:, 3],
            "time": mean_time, "ratio": out_ratio, "count": count}


def level_gains(ratio: np.ndarray, antenna: np.ndarray, spw: np.ndarray, *, percentile: float = 90.0,
                min_gain: float = 0.3, max_gain: float = 1.2) -> tuple[np.ndarray, dict]:
    """Amplitude gains ``sqrt(r / r_ref)`` per bin and hand, ``r_ref`` the ``percentile`` of each (antenna,
    subband, hand) series. 1 where there is no measurement; clipped to [``min_gain``, ``max_gain``].

    Returns
    -------
    (gains, summary)
        ``gains`` (nbin, 2); ``summary`` maps (antenna, spw, hand) to ``{"reference", "below_5", "below_20",
        "min", "clipped"}`` (fractions of bins whose gain is below 0.95 / 0.8 in power terms, i.e. whose
        clean-channel level dropped by more than 5% / 20%).
    """
    gains = np.ones(ratio.shape)
    summary = {}
    for a in np.unique(antenna):
        for s in np.unique(spw[antenna == a]):
            rows = np.flatnonzero((antenna == a) & (spw == s))
            for hand in range(ratio.shape[1]):
                values = ratio[rows, hand]
                good = np.isfinite(values) & (values > 0)
                if good.sum() < 3:
                    continue
                reference = float(np.percentile(values[good], percentile))
                if not reference > 0:
                    continue
                level = values[good] / reference
                gain = np.sqrt(level)
                clipped = int(np.count_nonzero((gain < min_gain) | (gain > max_gain)))
                gains[rows[good], hand] = np.clip(gain, min_gain, max_gain)
                summary[(int(a), int(s), hand)] = {
                    "reference": reference, "below_5": float(np.mean(level < 0.95)),
                    "below_20": float(np.mean(level < 0.8)), "min": float(np.min(gain)), "clipped": clipped}
    return gains, summary


def autolevel(vis, caltable, *, solint: float = 10.0, edge_fraction: float = 0.1, percentile: float = 90.0,
              min_gain: float = 0.3, max_gain: float = 1.2, workers: Optional[int] = None) -> dict:
    """Write the ``G Jones`` amplitude table of the correlator-normalisation losses (see the module docstring).

    Every antenna and subband of the measurement set gets rows (gain 1 where it has no autocorrelation), so the
    table never flags data on apply. The autocorrelations are read whatever their flags (they are flagged once
    the a-priori flagging has run; their DATA is still there).

    Parameters
    ----------
    vis, caltable : str or pathlib.Path
        The measurement set or Multi-MS (only read) and the table to write (replaced).
    solint : float
        Time bin [s] (bins never cross a scan).
    edge_fraction : float
        Fraction of the channels at each subband edge left out of the clean-channel median.
    percentile : float
        Percentile of each series over the observation taken as its RFI-free level.
    min_gain, max_gain : float
        Bounds on the amplitude gain (a gain of 0.3 is 90% of the power in RFI: the data are worthless and
        left to the flagging).

    Returns
    -------
    dict
        ``rows``, ``bins``, ``seconds``, ``summary`` (per (antenna name, spw, hand) as :func:`level_gains`).
    """
    from .caltable import write_jones_table
    started = _time.perf_counter()
    vis, caltable = Path(vis), Path(caltable)
    engine = table_engine()
    parts = ms_parts(vis)
    jobs = [{"path": str(part), "engine": engine, "solint": float(solint), "edge_fraction": float(edge_fraction)}
            for part in parts]
    results = [r for r in run_jobs("vlbipy.solvers.autolevel:autolevel_part_job", jobs, workers) if r["antenna"].size]
    handle = open_table(vis / "DATA_DESCRIPTION", engine=engine)
    try:
        ddid_to_spw = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"), dtype=np.int64)
    finally:
        handle.close()
    handle = open_table(vis / "SPECTRAL_WINDOW", engine=engine)
    try:
        chan_freq = list(np.asarray(handle.getcol("CHAN_FREQ"), dtype=np.float64))
        chan_width = list(np.asarray(handle.getcol("CHAN_WIDTH"), dtype=np.float64))
        nspw = len(chan_freq)
    finally:
        handle.close()
    handle = open_table(vis / "ANTENNA", engine=engine)
    try:
        names = [str(n) for n in handle.getcol("NAME")]
    finally:
        handle.close()
    if results:
        merged = {key: np.concatenate([r[key] for r in results]) for key in results[0]}
    else:
        merged = {"antenna": np.zeros(0, np.int64), "ddid": np.zeros(0, np.int64), "scan": np.zeros(0, np.int64),
                  "field": np.zeros(0, np.int64), "time": np.zeros(0), "ratio": np.zeros((0, 2))}
    spw = ddid_to_spw[merged["ddid"]] if merged["ddid"].size else np.zeros(0, np.int64)
    gains, summary = level_gains(merged["ratio"], merged["antenna"], spw, percentile=percentile,
                                 min_gain=min_gain, max_gain=max_gain)
    # A row of gain 1 for every antenna and subband without autocorrelations: a missing one would flag its data.
    present = set(zip(merged["antenna"].tolist(), spw.tolist()))
    first_time = float(merged["time"].min()) if merged["time"].size else 0.0
    extra = [(a, s) for a in range(len(names)) for s in range(nspw) if (a, s) not in present]
    antenna = np.concatenate([merged["antenna"], np.array([a for a, _ in extra], dtype=np.int64)])
    spws = np.concatenate([spw, np.array([s for _, s in extra], dtype=np.int64)])
    times = np.concatenate([merged["time"], np.full(len(extra), first_time)])
    fields = np.concatenate([merged["field"], np.zeros(len(extra), dtype=np.int64)])
    scans = np.concatenate([merged["scan"], np.zeros(len(extra), dtype=np.int64)])
    gains = np.concatenate([gains, np.ones((len(extra), 2))])
    order = np.lexsort((antenna, times, spws))
    nrow = order.size
    write_jones_table(caltable, vis, viscal="G Jones", times=times[order], field_ids=fields[order],
                      spw_ids=spws[order], antenna_ids=antenna[order], scan_numbers=scans[order],
                      intervals=np.full(nrow, float(solint)),
                      cparam=gains[order][:, None, :].astype(np.complex64), flag=np.zeros((nrow, 1, 2), bool),
                      snr=np.ones((nrow, 1, 2), np.float32),
                      spw_chan_freq=[float(f.mean()) for f in chan_freq],
                      spw_chan_width=[float(np.abs(w).sum()) for w in chan_width])
    report = {"rows": int(nrow), "bins": int(merged["time"].size), "seconds": _time.perf_counter() - started,
              "summary": {(names[a] if a < len(names) else f"#{a}", s, h): v for (a, s, h), v in summary.items()}}
    logger.info("autocorr_level: {} -> {} ({} row(s), {} time bin(s) of {:g} s, {} part(s)) in {:.1f}s",
                vis.name, caltable.name, nrow, report["bins"], solint, len(parts), report["seconds"])
    return report


def summarise(summary: dict, *, min_fraction: float = 0.05, limit: int = 12) -> str:
    """The (antenna, subband, hand) series most often hit, as ``"WB spw1 R 24%>5% (5%>20%)"`` (worst first)."""
    hit = sorted(((v["below_5"], v["below_20"], key) for key, v in summary.items() if v["below_5"] >= min_fraction),
                 reverse=True)
    text = [f"{k[0]} spw{k[1]} {'RL'[k[2]]} {f5:.0%}>5% ({f20:.0%}>20%)" for f5, f20, k in hit[:limit]]
    return ", ".join(text) + (f" and {len(hit) - limit} more" if len(hit) > limit else "") if text else "none"


def subband_departures(grid: np.ndarray, *, min_subbands: int = MIN_SUBBANDS) -> np.ndarray:
    """How far each value of one antenna and hand departs from its subband's level times the common behaviour.

    ``grid`` is the log Tsys, (ntime, nspw), NaN where there is none. With ``c(t)`` the median over the subbands
    of ``L(t, s) - k_s`` and ``k_s`` the median over time of ``L(t, s) - c(t)`` (iterated from the plain median:
    a plain median is pulled by an excursion wherever the common Tsys also changes), returns
    ``k_s + c(t) - L(t, s)``, 0 where there is no value or fewer than ``min_subbands`` subbands at that time.
    """
    if not np.isfinite(grid).any():
        return np.zeros(grid.shape)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        own = np.nanmedian(grid, axis=0)
        for _ in range(3):
            common = np.nanmedian(grid - own[None, :], axis=1)
            own = np.nanmedian(grid - common[:, None], axis=0)
        common = np.nanmedian(grid - own[None, :], axis=1)
    enough = np.sum(np.isfinite(grid), axis=1) >= min_subbands
    target = own[None, :] + common[:, None]
    return np.where(enough[:, None] & np.isfinite(grid) & np.isfinite(target), target - grid, 0.0)


def level_tsys_subbands(caltable, *, min_subbands: int = MIN_SUBBANDS, report_factor: float = 1.25,
                        only: Optional[set] = None) -> dict:
    """Replace each subband's Tsys by its own level times the behaviour common to its antenna's subbands, in place.

    Per antenna and hand, the new log Tsys is ``k_s + c(t)`` (:func:`subband_departures`). Only times where at
    least ``min_subbands`` subbands have a value are changed; flagged values stay flagged. Times are matched to
    0.5 s. ``only`` limits the change to those ``(antenna name, spw, hand index)`` series (the others still define
    the common behaviour).

    Returns
    -------
    dict
        ``changed`` (values replaced) and ``excursions``: ``{(antenna, spw, hand): largest factor removed}`` for
        the series where a factor beyond ``report_factor`` (either way) was removed.
    """
    path = Path(caltable)
    handle = open_table(path / "ANTENNA")
    try:
        names = [str(n) for n in handle.getcol("NAME")]
    finally:
        handle.close()
    handle = open_table(path, readonly=False)
    changed, excursions = 0, {}
    try:
        original = np.asarray(handle.getcol("FPARAM"))                              # (nrow, nchan, npol)
        dtype = original.dtype
        fparam = original.astype(np.float64)
        flags = np.asarray(handle.getcol("FLAG"), dtype=bool)
        ant = np.asarray(handle.getcol("ANTENNA1"))
        spw = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
        tkey = np.round(np.asarray(handle.getcol("TIME"), dtype=np.float64) * 2).astype(np.int64)
        npol = fparam.shape[2]
        for a in np.unique(ant):
            name = names[int(a)] if int(a) < len(names) else f"#{int(a)}"
            rows = np.flatnonzero(ant == a)
            spws = np.unique(spw[rows])
            if spws.size < min_subbands:
                continue
            times, tindex = np.unique(tkey[rows], return_inverse=True)
            sindex = np.searchsorted(spws, spw[rows])
            for p in range(npol):
                values = np.where(flags[rows, :, p] | ~(fparam[rows, :, p] > 0), np.nan, fparam[rows, :, p])
                with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    level = np.log(np.nanmedian(values, axis=1))
                grid = np.full((times.size, spws.size), np.nan)
                grid[tindex, sindex] = level
                delta = subband_departures(grid, min_subbands=min_subbands)
                if only is not None:
                    keep = np.array([(name, int(s), p) in only for s in spws])
                    delta = np.where(keep[None, :], delta, 0.0)
                if not np.any(delta):
                    continue
                factor = np.exp(delta[tindex, sindex])
                use = np.isfinite(level) & (factor != 1.0)
                fparam[rows[use], :, p] *= factor[use, None]
                changed += int(use.sum())
                for k, s in enumerate(spws):
                    worst = float(np.exp(np.max(np.abs(delta[:, k])))) if delta[:, k].size else 1.0
                    if worst > report_factor:
                        excursions[(name, int(s), p)] = worst
        if changed:
            handle.putcol("FPARAM", fparam.astype(dtype))
    finally:
        handle.close()
    return {"changed": changed, "excursions": excursions}
