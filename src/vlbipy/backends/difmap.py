"""Imaging and self-calibration with difmapy (pure difmapy; no CASA here).

The sequence for a calibrator follows the standard interactive difmap session:

1. load the single-source split measurement set (averaged in time and frequency
   by ``[export]``); Briggs weighting;
2. **modelfit** one circular Gaussian at the phase centre (the only starting
   model ever used: flux, position and size free);
3. **phase-only self-calibration** from long to short solution intervals
   (``30min -> 10min -> 5min -> scan`` and ``2min`` when the scans are longer
   than 5 min). Every step is checked - the weighted chi-squared must drop by
   ``min_improvement`` and no more than ``max_bad_fraction`` of the solutions
   may fail - and rejected steps are reverted (the observation is cloned
   before each attempt). The model is re-fitted after every accepted step;
4. **amplitude calibration** with the Bayesian gscale (``gscale(bayes=True)``), which
   compares source models, leaves each station out in turn and shrinks the
   corrections towards the a-priori calibration;
5. **visibility-domain model fitting**, starting with one circular Gaussian; the fitted model plus untouched
   residuals are restored at the requested Briggs robust values and written as FITS. CLEAN is explicit opt-in only.

The phase and amplitude gains are exported as CASA "G Jones" tables that
refer to the *parent* multi-source measurement set, so the CASA side can apply
them to the other fields (``vlbipy.namespaces.SelfcalNamespace``).

A target or check source is only imaged (:func:`image_source`).

Every source is first looked for in a wide dirty map (:func:`locate_source`).
The phase centre is moved onto the peak only when that peak is significant *and*
far from the centre (more than ``recentre_min_beams`` synthesized beams), i.e.
when the regular map could miss it. A source that is merely a little off-centre
is left where it is.
"""
from __future__ import annotations

import json
import math
import re
import warnings
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from ..errors import BackendError
from ..logging_utils import get_logger

logger = get_logger()

#: Default phase-only self-cal ladder (difmapy solint strings), long to short.
DEFAULT_SOLINTS = ("30min", "10min", "5min", "scan")
#: Shorter intervals tried after the ladder on a source whose phases stay its own (:func:`fast_phase_selfcal`).
FAST_SOLINTS = ("2min", "1min", "30s")
#: A station whose phase moves by more than this (deg rms) within a scan is reported: 1.5% of the amplitude of a scan
#: is lost, and what is left puts stripes across the image (RSM07 3C345: HH 15 deg, half of the image noise).
FAST_PHASE_RMS = 10.0
#: A component of a model whose flux, measured in independent parts of the data, is less than this many times its
#: error is not of the source (difmapy ``component_check``). On six EVN calibrators the components VLBA images do not
#: show reached 4 to 13, those they confirm 18 to 300 but for a faint one at 10.
MIN_REPEAT = 15.0
#: A closure model with a larger chi-squared per closure (1% error floor) is not used.
CLOSURE_MAX_RCHISQ = 5.0
#: difmap's mask of the free parameters of a circular Gaussian: flux (1), position (2) and width (4).
MODEL_FREE = 7
#: Added at the end of the ladder when the median scan is longer than this many seconds.
LONG_SCAN_SEC = 300.0
SHORT_SOLINT = "2min"
#: CLEAN stops (and undoes its last batch) when the residual rms grows by more than this fraction.
DIVERGENCE_TOLERANCE = 0.02
#: Pixels per resolution element in the wide dirty map searched for a target. difmap grids only |u|, |v| below
#: 1/(4 cell) x (1 - 8/npix) (difmap-core ``uv_limits``), so a cell of resolution/3 dropped every baseline longer
#: than ~0.7 of the longest, and all of the data when they lie on one baseline (RSM06B: EF-WB only -> "no data
#: with the current selection/uv range"). 5 keeps the longest baseline down to the smallest (64-pixel) map.
SEARCH_OVERSAMPLE = 5.0
#: Largest side (pixels) of that map; the cell grows instead when the field needs more.
SEARCH_MAX_PIXELS = 16384


#: Width in pixels of the map the final images are made on (difmapy's own default is 4096). Only the inner
#: half along each axis is valid and kept in the FITS file, so the images are IMAGE_PIXELS / 2 wide on disk.
IMAGE_PIXELS = 8192
MODEL_RESIDUAL_PRECISION = 8 * np.finfo(np.float32).eps


def _load_difmapy():
    """Import difmapy when it is first needed; plots go off-screen."""
    import os
    os.environ.setdefault("DIFMAPY_PLOT_MODE", "inline")
    try:
        import difmapy  # noqa: WPS433 - not before it is needed
    except ImportError as exc:
        raise BackendError("imaging and self-calibration need difmapy: "
                           "pip install git+https://github.com/bmarcote/difmapy") from exc
    # A directory called "difmapy" on sys.path (a source checkout next to the project) imports as an empty
    # namespace package: say so instead of failing later with "module has no attribute 'load'".
    if not hasattr(difmapy, "load"):
        where = ", ".join(str(p) for p in getattr(difmapy, "__path__", [])) or "an unknown location"
        raise BackendError(f"difmapy is not installed: 'import difmapy' found only the directory {where}, not the "
                           "package. Install it: pip install git+https://github.com/bmarcote/difmapy, or 'pip install -e' "
                           "on its checkout")
    _read_and_write_natively()
    return difmapy


def _read_and_write_natively() -> None:
    """Make difmapy read and write measurement sets and gain tables through vlbipy's native table tool, under the
    native table engine.

    difmapy takes it through ``difmapy.io.tables.use``. A difmapy without that module imports casatools, for its
    ``table`` only, in the two functions vlbipy uses: those are wrapped instead.
    """
    import importlib

    from ..casacore_format.compat import NativeTools, with_native_tables
    from ..solvers.msio import table_engine
    try:
        from difmapy.io import tables
    except ImportError:
        pass
    else:
        tables.use(NativeTools() if table_engine() == "native" else None)
        return
    for module_name, name in (("difmapy.io.ms", "load_ms"), ("difmapy.io.caltable", "save_caltable")):
        module = importlib.import_module(module_name)
        function = getattr(module, name)
        if not hasattr(function, "native_tables"):
            setattr(module, name, with_native_tables(function))


def selfcal_ladder(scan_seconds: list[float], base: tuple = DEFAULT_SOLINTS) -> list[str]:
    """Return the phase self-cal solution intervals for these scan lengths (long to short).

    ``2min`` is appended when the median scan exceeds :data:`LONG_SCAN_SEC`;
    intervals longer than the whole track are dropped since they equal ``inf``.
    """
    ladder = list(base)
    if scan_seconds and float(np.median(scan_seconds)) > LONG_SCAN_SEC:
        ladder.append(SHORT_SOLINT)
    return ladder


def load(split_ms: str, *, robust: float = 0.0, mapsize: Optional[int] = None,
         cell_mas: Optional[float] = None, average_channels: bool = False):
    """Load a single-source measurement set into difmapy with Stokes I and Briggs weighting.

    The map size defaults to difmapy's ``auto_mapsize`` (resolution / 10 per pixel).
    ``average_channels`` collapses every IF to one channel while loading: difmapy
    images and self-calibrates per IF anyway, and the copies its self-cal makes
    (one per thread of the Bayesian ``gscale``) are then that many times smaller.
    """
    difmapy = _load_difmapy()
    obs = difmapy.load(str(split_ms), freqavg="all") if average_channels else difmapy.load(str(split_ms))
    if mapsize and cell_mas:
        obs.mapsize(int(mapsize), float(cell_mas))
    else:
        obs.auto_mapsize()
    obs.uvweight(robust=float(robust))
    _flag_heavy_samples(obs)
    logger.info("difmapy: loaded {} ({} antennas, {} IFs, {:.0%} flagged)", Path(split_ms).name,
                len(obs.antennas), obs.nif, obs.flagged_fraction)
    return obs


#: A visibility weighing this many times the median of its baseline and IF is flagged on loading.
MAX_WEIGHT_RATIO = 100.0


def _flag_heavy_samples(obs, ratio: float = MAX_WEIGHT_RATIO) -> int:
    """Flag the visibilities whose weight is more than ``ratio`` times the median of their baseline and IF.

    Data of (nearly) nothing have no scatter, and a reweighting from the scatter (statwt, here or in CASA) then gives
    them an enormous weight: one such 10-s sample was 45% of the chi-squared of RSM07's target and bent every fit.
    Returns how many were flagged.
    """
    try:
        weight = np.asarray(obs._core.stream_vis()[1])
        time, ant1, ant2 = (np.asarray(x) for x in obs._core.rows()[:3])
    except AttributeError:                                     # a stand-in without visibilities
        return 0
    ant1, ant2 = ant1.astype(int), ant2.astype(int)
    pair = np.minimum(ant1, ant2) * 1000 + np.maximum(ant1, ant2)
    names, flagged = obs.antennas, []
    for baseline in np.unique(pair[ant1 != ant2]):
        rows = np.flatnonzero(pair == baseline)
        for k in range(weight.shape[1]):
            good = rows[weight[rows, k] > 0]
            if good.size < 5:
                continue
            for row in good[weight[good, k] > ratio * np.median(weight[good, k])]:
                a, b = names[baseline // 1000], names[baseline % 1000]
                obs.flag(baseline=(a, b), tmin=float(time[row]) - 0.01, tmax=float(time[row]) + 0.01, if_index=k)
                flagged.append(f"{a}-{b}")
    if flagged:
        logger.info("difmapy: {} visibilit{} of {} with a weight over {:g} times the median of the baseline flagged ({}): "
                    "no data behind it", len(flagged), "y" if len(flagged) == 1 else "ies", obs.source, ratio,
                    ", ".join(dict.fromkeys(flagged)))
    return len(flagged)


def scan_lengths(obs) -> list[float]:
    """Scan durations in seconds as difmapy delimits them."""
    return [float(s["tmax"] - s["tmin"]) for s in obs.scans()]


def fit_starting_model(obs) -> dict:
    """Fit a single circular Gaussian (flux, position, size free), seeded at the dirty-map peak.

    This is always the starting model: with no model difmapy seeds exactly that
    component at the residual peak (``seed_model``) and ``modelfit`` refines it.
    """
    obs.clrmod()
    result = _checked_modelfit(obs.modelfit(quiet=False, verbose=False))
    comp = result["components"][0]
    logger.info("difmapy modelfit: {:.3f} Jy circular Gaussian, FWHM {:.2f} mas at ({:+.2f}, {:+.2f}) mas, "
                "rchisq {:.3g}, converged={}", comp.get("flux", float("nan")), comp.get("major", float("nan")),
                comp.get("x", 0.0), comp.get("y", 0.0), result.get("rchisq", float("nan")),
                result.get("converged"))
    return result


def _bad_fraction(report: dict) -> float:
    """Fraction of solution bins the self-cal could not solve."""
    nbins = max(int(report.get("nbins", 0)), 1)
    return float(report.get("nbadsol", 0)) / nbins


def phase_selfcal(obs, solints: list[str], *, min_improvement: float = 0.002,
                  max_bad_fraction: float = 0.25, refit: bool = True) -> tuple[object, list[dict]]:
    """Phase-only self-calibration down the ``solints`` ladder with accept/revert per step.

    A step is accepted when the weighted chi-squared of the model fit drops by at
    least ``min_improvement`` (fractional; small on purpose, a 1% gain is worth keeping) and at most ``max_bad_fraction`` of
    the solution bins failed; the model is then re-fitted. A rejected step is
    reverted by discarding the attempt (the observation is cloned first) and
    ends the ladder: shorter intervals only add noise once the data stop asking
    for them. With ``refit=False`` the model is left exactly as it is (a model
    brought in from elsewhere, see :func:`refine_against_model`).

    Returns
    -------
    (observation, rounds)
        The (possibly replaced) observation object and one dict per attempted
        round: ``solint, chisq_before, chisq_after, improvement, nbins, nbadsol,
        bad_fraction, accepted``.
    """
    rounds: list[dict] = []
    for solint in solints:
        trial = obs.copy()
        report = trial.selfcal(phase=True, amp=False, solint=solint, quiet=False, verbose=False)
        before, after = float(report["fit_before"]["chisq"]), float(report["fit_after"]["chisq"])
        improvement = (before - after) / before if before > 0 else 0.0
        bad = _bad_fraction(report)
        accepted = improvement >= min_improvement and bad <= max_bad_fraction and math.isfinite(after)
        rounds.append({"solint": solint, "chisq_before": before, "chisq_after": after,
                       "improvement": improvement, "nbins": int(report.get("nbins", 0)),
                       "nbadsol": int(report.get("nbadsol", 0)), "bad_fraction": bad, "accepted": accepted})
        logger.info("difmapy selfcal phase solint={}: chisq {:.4g} -> {:.4g} ({:+.1%}), {} bad of {} bins -> {}",
                    solint, before, after, -improvement, rounds[-1]["nbadsol"], rounds[-1]["nbins"],
                    "accepted" if accepted else "rejected")
        if not accepted:
            break
        if refit:
            try:
                _checked_modelfit(trial.modelfit(quiet=False, verbose=False))
            except BackendError:
                rounds[-1].update(accepted=False, reason="modelfit refit failed")
                logger.warning("difmapy selfcal phase solint={}: model refit failed; keeping the previous round", solint)
                break
        obs = trial
    return obs, rounds


def _solint_seconds(solint: str) -> float:
    """Seconds of a difmapy solution interval ("2min", "30s"); 0 for one that is not a time ("scan")."""
    match = re.fullmatch(r"\s*([\d.]+)\s*(s|sec|min|h)\s*", str(solint))
    return float(match.group(1)) * {"s": 1.0, "sec": 1.0, "min": 60.0, "h": 3600.0}[match.group(2)] if match else 0.0


def _phases_solved(obs, solint: str) -> int:
    """How many phases a self-calibration at ``solint`` solves: in every interval and IF, one per station with data
    but the reference."""
    seconds = _solint_seconds(solint)
    weight = np.asarray(obs._core.stream_vis()[1])
    time, ant1, ant2 = (np.asarray(x) for x in obs._core.rows()[:3])
    ant1, ant2 = ant1.astype(int), ant2.astype(int)
    interval = np.floor(time / seconds).astype(np.int64) if seconds > 0 else np.zeros(len(time), np.int64)
    interval -= interval.min() if len(interval) else 0
    solved = 0
    for k in range(weight.shape[1]):
        good = (weight[:, k] > 0) & (ant1 != ant2)
        cells = np.concatenate([interval[good] * 1000 + ant1[good], interval[good] * 1000 + ant2[good]])
        present = np.unique(cells)
        solved += len(present) - len(np.unique(present // 1000))
    return int(solved)


def fast_phase_selfcal(obs, solints=FAST_SOLINTS, *, min_improvement: float = 0.002, max_bad_fraction: float = 0.25,
                       refit: bool = True, limit: float = FAST_PHASE_RMS) -> tuple[object, list[dict]]:
    """Phase self-calibration within the scans, for a source whose phases are applied to itself only.

    :func:`phase_selfcal` ends with one solution per scan, and at the first step that brings nothing: a phase that is
    right on average but moves within the scan is never followed (RSM07 3C345: HH went from -31 to +20 and back to -29
    deg in one 5-min scan; half of the image noise). Here every interval is tried whatever the one before gave. As
    more solutions always lower chi-squared, also on noise, a step has to lower it by ``min_improvement`` plus twice
    the share of the data its solutions use up; once that share while a station still moves by more than ``limit``
    within the scans (:func:`phase_stability`). A step with too many failed solutions ends the series.
    """
    rounds: list[dict] = []
    margin = None
    for solint in solints:
        if margin is None:                                      # measured again whenever the phases have changed
            margin = 1.0 if phase_stability(obs, limit).get("stations") else 2.0
        trial = obs.copy()
        report = trial.selfcal(phase=True, amp=False, solint=solint, quiet=False, verbose=False)
        before, after = float(report["fit_before"]["chisq"]), float(report["fit_after"]["chisq"])
        improvement = (before - after) / before if before > 0 else 0.0
        bad, nbins = _bad_fraction(report), int(report.get("nbins", 0))
        numbers = float(report["fit_after"].get("nvis", 0) or 0) * 2.0
        needed = min_improvement + (margin * _phases_solved(obs, solint) / numbers if numbers else 0.0)
        accepted = improvement >= needed and bad <= max_bad_fraction and math.isfinite(after)
        rounds.append({"solint": solint, "chisq_before": before, "chisq_after": after, "improvement": improvement,
                       "nbins": nbins, "nbadsol": int(report.get("nbadsol", 0)), "bad_fraction": bad,
                       "accepted": accepted, "stage": "within the scans"})
        logger.info("difmapy selfcal phase solint={} within the scans: chisq {:.4g} -> {:.4g} ({:+.1%}, {:.1%} needed), "
                    "{} bad of {} bins -> {}", solint, before, after, -improvement, needed, rounds[-1]["nbadsol"],
                    nbins, "accepted" if accepted else "rejected")
        if bad > max_bad_fraction:
            break
        if not accepted:
            continue
        if refit:
            try:
                _checked_modelfit(trial.modelfit(quiet=False, verbose=False))
            except BackendError:
                rounds[-1].update(accepted=False, reason="modelfit refit failed")
                continue
        obs, margin = trial, None
    return obs, rounds


def phase_stability(obs, limit: float = FAST_PHASE_RMS) -> dict:
    """The stations whose phase moves by more than ``limit`` (deg rms) within a scan, against the model of ``obs``.

    What one solution per scan cannot follow. Returns ``limit``, ``scans`` (compared) and ``stations``: per station,
    of its worst scan ``phase_rms`` and ``phase_range`` (deg), ``start`` and ``stop`` (seconds of the day, UTC), and
    ``scans_over`` / ``scans``. Empty with a difmapy without ``station_variations`` or data without closures.
    """
    if not hasattr(obs, "station_variations"):
        return {}
    try:
        found = obs.station_variations(quiet=False, verbose=False)
    except ValueError as exc:
        logger.info("difmapy: the phases of {} within its scans were not measured ({})", obs.source, exc)
        return {}
    stations: dict[str, dict] = {}
    for name in dict.fromkeys(row["station"] for row in found):
        rows = [row for row in found if row["station"] == name]
        # A faint source shows its noise: the variation has to stand well above that of one value.
        over = [row for row in rows if row["phase_rms"] > max(float(limit), 3.0 * row["phase_error"])]
        if over:
            worst = max(over, key=lambda row: row["phase_rms"])
            stations[name] = {"phase_rms": worst["phase_rms"], "phase_range": worst["phase_range"],
                              "start": worst["start"] % 86400.0, "stop": worst["stop"] % 86400.0,
                              "scans_over": len(over), "scans": len(rows)}
    return {"limit": float(limit), "scans": len({row["start"] for row in found}), "stations": stations}


def amplitude_calibration(obs, prefix: str, parent_ms: str, *, models=("current", "gauss1", "gauss2", "gauss3"),
                          prior_sigma: float = 0.1, workers: Optional[int] = None, allow_clean: bool = False,
                          per_if: bool = True, if_sigma: Optional[float] = 0.1, fixed=()) -> dict:
    """Bayesian station amplitude calibration; writes ``<prefix>.json``, ``.png`` and the CASA table.

    The table refers to ``parent_ms`` (the multi-source measurement set), so
    CASA can apply the corrections to every field. Returns the JSON-able summary
    with the table path under ``"caltable"``.

    The corrections are per station and subband (``per_if``, the default). With ``if_sigma`` (default 0.1) each
    station's level is decided once, on its subbands together, and every subband follows its own estimate around
    that level, shrunk by a Gaussian prior of that width: a subband step measured to much better than 10% is
    levelled in full (EM178, fringe finders: WB 0.88-1.06 across the IFs at 1%, left by a scalar bandpass that the
    weak phase calibrator could not solve), while the per-IF estimates of a weak station, which are noise the
    table would carry to every field, collapse to its one level (EB104G: T6 x13-24 across IFs at sigma ~0.7).
    ``if_sigma=None`` judges every IF on its own; ``per_if=False`` gives one correction per station.

    ``fixed`` stations (the e-MERLIN antennas set against 3C286's model) get no correction and hold the flux scale
    of every IF: the other stations are scaled to them.
    """
    models = tuple(models)
    if not allow_clean:
        models = tuple(model for model in models if not str(getattr(model, "kind", model)).strip().lower().startswith("clean"))
        models = models or ("current", "gauss1", "gauss2", "gauss3")
    result = obs.gscale(bayes=True, models=models, prior_sigma=prior_sigma, prefix=str(prefix), per_if=per_if,
                        if_sigma=if_sigma if per_if and if_sigma else None, fixed=list(fixed) or None,
                        outformat="CASA", ms=str(parent_ms), workers=workers, plot=False, quiet=False,
                        verbose=False)
    raw_files = dict(getattr(result, "files", {}) or {})
    files = {k: [str(x) for x in v] if isinstance(v, (list, tuple)) else str(v) for k, v in raw_files.items()}
    table = files.get("caltable") or files.get("casa") or f"{prefix}.G"
    table = table[0] if isinstance(table, list) else table
    summary = {"best_model": getattr(result, "best_model", None), "caltable": str(table), "files": files,
               "summary": result.summary() if callable(getattr(result, "summary", None)) else str(result)}
    try:
        summary["report"] = result.to_dict()
    except Exception:  # noqa: BLE001 - the JSON report on disk has the details anyway
        summary["report"] = {}
    logger.info("difmapy Bayesian gscale: best model {}; table {}", summary["best_model"], table)
    stuck = [f"{run['model']}{'' if run.get('exclude') is None else ' without ' + str(run['exclude'])} -> "
             f"{run['fallback']}" for run in (summary["report"].get("runs") or []) if run.get("fallback")]
    if stuck:
        logger.info("difmapy Bayesian gscale: {} model fit(s) stuck above a simpler model of their family, replaced "
                    "by it: {}", len(stuck), ", ".join(stuck))
    return summary


#: The furthest [fraction] holding the ``fixed`` stations may move the flux scale of the rest of the array in a
#: subband (the median correction of the stations not held) before the hold is refused and the scale left to the
#: median station: a held station whose own a-priori calibration is off drags every other station with it (Jb
#: alone held 14 of the 16 subbands, its ANTAB 3x off in power, and every other station was scaled x0.57).
MAX_ANCHOR_SHIFT = 0.2


def anchor_shift(report: dict, fixed) -> Optional[float]:
    """How far [fraction] the held stations moved the flux scale of the others: the largest ``|median - 1|`` over
    the subbands of the corrections of the stations with data that were not held. None without them."""
    held = {str(name).lower() for name in fixed}
    stations = {s.get("station"): s for s in report.get("stations") or []}
    per_if = report.get("corrections_per_if") or {}
    columns = [np.asarray(v, dtype=float) for name, v in per_if.items()
               if str(name).lower() not in held and (stations.get(name) or {}).get("has_data", True)]
    if not columns:
        return None
    values = np.vstack(columns)
    medians = np.nanmedian(np.where(values > 0, values, np.nan), axis=0)
    medians = medians[np.isfinite(medians)]
    return float(np.max(np.abs(medians - 1.0))) if medians.size else None


#: A time-dependent amplitude correction more than this factor from the station's median flags the data instead:
#: the station had (almost) no signal then (EB104G: T6 asked for x124 in its weakest scans).
TIME_AMPLITUDE_MAX = 5.0


def time_amplitude_selfcal(obs, prefix: str, parent_ms: str, *, solint: str = "scan", min_improvement: float = 0.01,
                           max_factor: float = TIME_AMPLITUDE_MAX, max_bad_fraction: float = 0.25,
                           fixed=()) -> tuple[object, dict]:
    """Amplitude self-calibration in time, normalised so that only the time dependence is corrected.

    The Bayesian gscale (:func:`amplitude_calibration`) gives every station one level for the whole run, which is
    right for a station whose a-priori calibration is merely scaled wrong, and wrong for one whose sensitivity
    changes during the run in a way its Tsys does not follow: a nominal Tsys (EB104G: T6 fell x4 on both
    calibrators, JB wandered +-30% and jumped 9-11% from scan to scan), an elevation-dependent gain the gain curve
    misses (UR -30% over the track), an absorbing atmosphere (YS, last 1.5 h). This step solves amplitude gains per
    ``solint`` against the converged model, keeps them only when the fit improves by ``min_improvement``, and then
    reduces them to one curve per station (median over the IFs, which the Bayesian gscale has levelled) divided by
    its own median over time - so the level stays the Bayesian one and only the shape is added. A correction more
    than ``max_factor`` from that median is written flagged: the station had no usable signal then; so is a time
    the station has no data (this solve applied no solution there: difmapy's export since the snapshot marks only
    what was solved after it, so the gscale applied to every integration before does not count). Those times take
    no part in the median either: a station up for only part of the run is levelled on the times it was.

    The solve lets the flux scale float (``float_scale=True``): difmap otherwise holds the *mean* gain of every IF
    at one, so a station that needs a large correction drags all the others with it - on EB104G T6 (median x2.8,
    up to x12.7) pulled every other station to x0.65-0.8 and the fit got 60x worse. The median normalisation per
    station makes the scale irrelevant anyway.

    ``fixed`` stations are held (difmap ``selfant``) during the solve, phases are not solved here, and keep a flat
    curve: their amplitudes are already right (the e-MERLIN antennas set against 3C286).

    Returns
    -------
    (observation, report)
        The observation with the corrections applied when accepted (else the input), and ``table`` (CASA table of
        the normalised corrections, or ""), ``accepted``, ``improvement``, ``range`` (per station: lowest and
        highest correction).
    """
    from difmapy.io.solutions import from_gain_table
    snapshot = obs.gain_snapshot()
    trial = obs.copy()
    held = [name for name in fixed if name in trial.antennas]
    if held:
        trial.selfant(held, fix=True, verbose=False)
    try:
        result = trial.selfcal(amp=True, phase=False, solint=solint, float_scale=True, quiet=False, verbose=False)
    finally:
        if held:
            trial.selfant(held, fix=False, verbose=False)
    before, after = float(result["fit_before"]["chisq"]), float(result["fit_after"]["chisq"])
    improvement = (before - after) / before if before > 0 else 0.0
    bad = _bad_fraction(result)
    accepted = improvement >= min_improvement and bad <= max_bad_fraction and math.isfinite(after)
    logger.info("difmapy selfcal amplitude solint={}: chisq {:.4g} -> {:.4g} ({:+.1%}), {} bad of {} bins -> {}",
                solint, before, after, -improvement, int(result.get("nbadsol", 0)), int(result.get("nbins", 0)),
                "accepted" if accepted else "rejected")
    report = {"solint": solint, "accepted": accepted, "improvement": improvement, "table": "", "range": {}}
    if not accepted:
        return obs, report
    sol = from_gain_table(trial, since=snapshot)
    # `used`: solved by this solve (difmapy >= the solution counts); the times a station had no data are not, and
    # they neither enter its median nor are written as a measured gain.
    amp = np.where(sol.used & ~sol.bad & (sol.amp > 0), sol.amp, np.nan)            # (ntime, nif, nant)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                # all-NaN: no data then
        curve = np.nanmedian(amp, axis=1)                                              # (ntime, nant)
        level = np.nanmedian(curve, axis=0)                                            # (nant,)
        curve = curve / np.where(np.isfinite(level) & (level > 0), level, 1.0)[None, :]
    solved = np.isfinite(curve)
    curve = np.where(solved, curve, 1.0)
    names = list(trial.antennas)
    for name in held:
        if names.index(name) < curve.shape[1]:
            curve[:, names.index(name)] = 1.0
    dead = (curve > max_factor) | (curve < 1.0 / max_factor)
    sol.amp = np.repeat(np.where(dead, 1.0, curve)[:, None, :], amp.shape[1], axis=1)
    sol.phs = np.zeros_like(sol.phs)
    sol.bad = sol.bad | np.repeat(dead[:, None, :], amp.shape[1], axis=1)
    # Calibrate the difmap data with the table that is exported, not with the raw solve: the solve leaves every
    # station at its own floating level, and a station the model cannot constrain runs away. V589B J1346-6024:
    # its 1.7 mas Gaussian predicts ~0 Jy on HH's 9500 km baselines, so the solve scaled HH's noise down by orders of
    # magnitude; the table (median-normalised) said HH x1, but difmap kept the solve, raised HH's weights by 1/g^2
    # and every image after it had HH's fringe spacing as its beam (0.76 x 0.29 mas, peak 98 mJy of a 1.4 Jy
    # source, rms 3.8 uJy) - and those numbers went into the summary.
    trial.set_gains(snapshot["amp"] * sol.amp, snapshot["phs"], sol.bad)
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = level / np.nanmedian(level[np.isfinite(level) & (level > 0)]) if np.isfinite(level).any() else level
    runaway = {names[a]: float(relative[a]) for a in range(min(len(names), relative.size))
               if names[a] not in held and np.isfinite(relative[a]) and relative[a] > 0
               and (relative[a] > max_factor or relative[a] < 1.0 / max_factor)}
    if runaway:
        logger.info("difmapy: the time-dependent amplitude solve moved {} by {} against the array as a whole (the model "
                    "does not constrain them: no signal, or a model that is ~0 on their baselines); they keep their "
                    "Bayesian level", ", ".join(runaway), ", ".join(f"x{v:.3g}" for v in runaway.values()))
    curve = np.where(dead | ~solved, np.nan, curve)
    # A station without data at a time (V589D HB: not up until 6.5 h) has no solution there: written flagged, not as a
    # unity gain that the amplitude transfer (solvers/ampcal) would read as a measured "no change" between real ones.
    info = trial.savecaltable(f"{prefix}.ampt", outformat="CASA", ms=str(parent_ms), solutions=sol, quiet=False,
                              verbose=False, flag_uncalibrated=True)
    report["table"] = str(info.get("path", f"{prefix}.ampt"))
    report["range"] = {names[a]: [float(np.nanmin(curve[:, a])), float(np.nanmax(curve[:, a]))]
                       for a in range(min(len(names), curve.shape[1]))
                       if np.isfinite(curve[:, a]).any() and np.nanmax(curve[:, a]) - np.nanmin(curve[:, a]) > 0.02}
    report["runaway"] = runaway
    report["flagged"] = {names[a]: int(dead[:, a].sum()) for a in range(min(len(names), dead.shape[1])) if dead[:, a].any()}
    record = {"source": obs.source, "solint": solint, "improvement": improvement,
              "convention": "amplitude factor the visibilities of the station were multiplied by, normalised to its "
                            "median over time (the level is the Bayesian gscale one); null = flagged (no signal, or "
                            "no data then). "
                            "CASA tables store the reciprocal.",
              "times_mjd": [float(sol.ref_mjd + t / 86400.0) for t in np.asarray(sol.times, dtype=float)],
              "interval_sec": [float(v) for v in np.asarray(sol.interval, dtype=float)],
              "gain": {names[a]: [float(v) if np.isfinite(v) else None for v in curve[:, a]]
                       for a in range(min(len(names), curve.shape[1]))}}
    report["json"] = f"{prefix}.ampt.json"
    Path(report["json"]).write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info("difmapy: time-dependent amplitude corrections -> {} ({}){}", Path(report["table"]).name,
                ", ".join(f"{n} {lo:.2f}-{hi:.2f}" for n, (lo, hi) in report["range"].items()) or "all within 2%",
                "; flagged (no signal): " + ", ".join(f"{n} {k} integration(s)" for n, k in report["flagged"].items())
                if report["flagged"] else "")
    return trial, report


def write_gain_record(obs, path: str, amplitude: Optional[dict] = None) -> dict:
    """Write the amplitude gain correction every station needed, per IF, as a small JSON record.

    The Bayesian report (``<prefix>.amp.json``) holds the same numbers among its diagnostics; this file is
    the plain answer to "what did each antenna need": one value per station and IF.

    Parameters
    ----------
    obs : difmapy Observation
        The self-calibrated observation (its accumulated gains are read with ``station_gains``).
    path : str
        Output JSON path.
    amplitude : dict, optional
        Summary of :func:`amplitude_calibration`; adds the per-station uncertainty and the probability that
        a correction was needed, when its report has them.

    Returns
    -------
    dict
        The record written: ``source``, ``antennas``, ``if_freqs_hz``, ``convention``, ``gain_per_if``
        (station -> list over IFs), ``gain_median`` (station -> float) and, when known, ``sigma`` and
        ``p_correction`` (station -> float).
    """
    per_if = {name: [float(v) for v in values] for name, values in obs.station_gains(per_if=True).items()}
    record = {"source": obs.source, "antennas": list(per_if),
              "if_freqs_hz": [float(f) for f in ((amplitude or {}).get("report", {}).get("if_freqs_hz") or [])],
              "convention": "amplitude factor the visibilities of the station were multiplied by; 1.0 = no "
                            "correction (or no solution). CASA tables store the reciprocal.",
              "gain_per_if": per_if,
              "gain_median": {name: float(np.median(values)) for name, values in per_if.items()}}
    stations = (amplitude or {}).get("report", {}).get("stations") or []
    for key in ("sigma", "p_correction"):
        # A station without a solution has no uncertainty: null in the file, not NaN (which is not JSON).
        values = {s["station"]: (float(s[key]) if math.isfinite(float(s[key])) else None)
                  for s in stations if s.get("station") and s.get(key) is not None}
        if values:
            record[key] = values
    Path(path).write_text(json.dumps(record, indent=2), encoding="utf-8")
    changed = {name: value for name, value in record["gain_median"].items() if abs(value - 1.0) > 0.005}
    logger.info("difmapy: station gain corrections of {} -> {} ({})", obs.source, Path(path).name,
                ", ".join(f"{name} {value:.3f}" for name, value in changed.items()) or "none above 0.5%")
    return record


def export_phase_table(obs, path: str, parent_ms: str, since) -> dict:
    """Write the phase corrections accumulated since ``since`` as a CASA table for ``parent_ms``.

    Only the phases: the amplitudes accumulated meanwhile (the Bayesian gscale, when the phase ladder ran again
    after it) have their own table, and would be applied twice.
    """
    from difmapy.io.solutions import from_gain_table
    solutions = from_gain_table(obs, since=since)
    solutions.amp = np.ones_like(solutions.amp)
    info = obs.savecaltable(str(path), outformat="CASA", ms=str(parent_ms), solutions=solutions, quiet=False,
                            verbose=False)
    logger.info("difmapy: phase self-cal table {} ({} rows)", info.get("path", path), info.get("nrows"))
    return dict(info)


def refine_from_check_source(split_ms: str, parent_ms: str, prefix: str, *, solint: str = "30min",
                             min_snr: float = 20.0, robust: float = 0.0, max_components: int = 5,
                             component_sigma: float = 5.0, component_improvement: float = 0.01) -> dict:
    """Phase-self-calibrate a phase-referenced check source bright enough, for its phases to refine the targets'.

    The source is fitted (:func:`fit_starting_model`, then :func:`fit_image_model`) on its phase-referenced data;
    when the peak of its robust-``robust`` image reaches ``min_snr`` times the thermal noise the weights predict, its
    phases are self-calibrated
    once at ``solint`` and the corrections written as a CASA table for ``parent_ms``
    (``<prefix>.check.phase``). They are what the phase referencing left wrong in its direction, close to the
    target's: V589A (2026-12-02), J1417-5950's phases at 30 min raised the target's natural-weighted SNR from 13.6
    to 17.5 (by scan or at 90 min alike). Nothing is imaged here: the check source's images stay
    phase-referenced.

    Returns
    -------
    dict
        ``snr`` (peak / thermal noise), ``peak``, ``rms``, ``thermal_noise``, ``dynamic_range``, ``used`` (the
        table was written), ``table``, ``rchisq_before`` /
        ``rchisq_after`` and ``components`` (also written to ``<prefix>.check.json``).
    """
    obs = load(split_ms, robust=robust, average_channels=True)
    fit_starting_model(obs)
    obs, model = fit_image_model(obs, max_components=max_components, component_sigma=component_sigma,
                                 component_improvement=component_improvement)
    obs.uvweight(robust=float(robust))
    thermal = float((obs.invert(verbose=False, quiet=False) or {}).get("noise", 0.0))
    rms = float(obs.noise_stats().get("rms", 0.0))
    obs.restore(verbose=False)
    peak = float(np.nanmax(np.asarray(obs.restored_map)[obs.valid_slice]))
    # Brightness against the noise the weights predict: the rms of a bright phase-referenced source's image is
    # its phase errors, so peak/rms is a dynamic range (V589A: J1417-5950, 0.3 Jy/beam, read 19.6 and 22.6 in two
    # passes either side of the cut) and says nothing about whether self-calibration can solve.
    noise = thermal if thermal > 0 else rms
    snr = peak / noise if noise > 0 else 0.0
    report = {"source": obs.source, "split_ms": str(split_ms), "snr": snr, "peak": peak, "rms": rms,
              "thermal_noise": thermal, "dynamic_range": peak / rms if rms > 0 else 0.0,
              "min_snr": float(min_snr), "solint": str(solint), "used": False, "table": "",
              "rchisq_before": float(model["rchisq"]), "components": list(model["components"])}
    if snr >= float(min_snr):
        snapshot = obs.gain_snapshot()
        obs.selfcal(phase=True, solint=solint, verbose=False)
        after = _checked_modelfit(obs.modelfit(quiet=False, verbose=False))
        info = export_phase_table(obs, f"{prefix}.check.phase", parent_ms, snapshot)
        report.update(used=True, table=str(info.get("path", f"{prefix}.check.phase")),
                      rchisq_after=float(after["rchisq"]))
        logger.info("difmapy: check source {} detected at SNR {:.0f} (>= {:g}); phases self-calibrated at {}, "
                    "rchisq {:.4g} -> {:.4g}: they refine the targets", obs.source, snr, min_snr, solint,
                    report["rchisq_before"], report["rchisq_after"])
    else:
        logger.info("difmapy: check source {} at SNR {:.1f} (< {:g}): too faint to refine the targets", obs.source,
                    snr, min_snr)
    Path(f"{prefix}.check.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


#: Signal-to-noise a target needs on its long baselines, in one scan, to be self-calibrated (``[selfcal].targets`` "auto").
TARGET_MIN_SNR = 20.0
#: Gap (s) between two integrations that starts another scan.
SCAN_GAP_SEC = 60.0


def long_baseline_snr(obs) -> dict:
    """The signal-to-noise of one scan on the long baselines of ``obs``: what a phase solution per scan has there.

    Per baseline, the median over its scans of ``|sum(w V)| / sqrt(sum(w))`` over the scan and the IFs (Stokes I). The
    long baselines are those beyond half of the longest one with data; ``snr`` is reached by three quarters of them,
    so one dead station does not decide, but a source the long baselines resolve out does not pass on its short
    ones (ES123A PKS1830B: 14 over all baselines, 1 on the long ones). Also ``median`` (long baselines), ``all``
    (every baseline), ``baselines`` (long ones) and ``longest`` (Mega-wavelengths).
    """
    vis, weight = (np.asarray(x) for x in obs._core.stream_vis())
    time, ant1, ant2, u, v, _ = (np.asarray(x) for x in obs._core.rows())
    selection = obs._core.selection()
    used = np.asarray(selection["if_used"], bool)
    weight = np.where(used[None, :], np.maximum(weight, 0.0), 0.0).astype(float)
    frequency = float(np.mean(np.asarray(selection["if_freq"], float)[used])) if used.any() else 0.0
    keep = (ant1 != ant2) & (weight.sum(axis=1) > 0)
    nothing = {"snr": 0.0, "median": 0.0, "all": 0.0, "baselines": 0, "longest": 0.0}
    if not keep.any():
        return nothing
    vis, weight, time, ant1, ant2 = vis[keep], weight[keep], time[keep], ant1[keep].astype(int), ant2[keep].astype(int)
    length = np.hypot(u, v)[keep] * frequency / 1e6
    times = np.unique(time)
    scan = np.cumsum(np.r_[0, np.diff(times) > SCAN_GAP_SEC])[np.searchsorted(times, time)]
    pair = np.minimum(ant1, ant2) * 1000 + np.maximum(ant1, ant2)
    vis = np.where((ant1 > ant2)[:, None], np.conj(vis), vis)
    pairs, which = np.unique(pair, return_inverse=True)
    cell = which * (int(scan.max()) + 1) + scan
    cells, at = np.unique(cell, return_inverse=True)
    total, power = np.zeros(len(cells), complex), np.zeros(len(cells))
    np.add.at(total, at, (weight * vis).sum(axis=1))
    np.add.at(power, at, weight.sum(axis=1))
    snr, owner = np.abs(total) / np.sqrt(power), cells // (int(scan.max()) + 1)
    per_baseline = np.array([np.median(snr[owner == k]) for k in range(len(pairs))])
    distance = np.array([length[which == k].mean() for k in range(len(pairs))])
    far = distance > 0.5 * distance.max()
    return {"snr": float(np.percentile(per_baseline[far], 25)), "median": float(np.median(per_baseline[far])),
            "all": float(np.median(per_baseline)), "baselines": int(far.sum()), "longest": float(distance.max())}


def target_model_path(prefix: str) -> str:
    """Where :func:`calibrate_target` leaves the model a target was self-calibrated against, for its images."""
    return f"{prefix}.target.mod"


def calibrate_target(split_ms: str, parent_ms: str, prefix: str, *, mode="auto", min_snr: float = TARGET_MIN_SNR,
                     image: str = "", fast_solints=FAST_SOLINTS, fast_phase_rms: float = FAST_PHASE_RMS,
                     min_improvement: float = 0.002, max_bad_fraction: float = 0.25, max_components: int = 5,
                     component_sigma: float = 5.0, component_improvement: float = 0.01, search_fov_mas: float = 0.0,
                     search_sigma: float = 8.0, recentre_min_beams: float = 10.0, mapsize: int = 8192,
                     amplitude: bool = True, prior_sigma: float = 0.1, if_sigma: Optional[float] = 0.1, fixed=(),
                     workers: Optional[int] = None) -> dict:
    """Self-calibration of a bright phase-referenced target on itself; its solutions go to nothing else.

    ``mode`` "auto" does it when the target has ``min_snr`` on its long baselines in one scan
    (:func:`long_baseline_snr`), True always, and it is kept only when it helps. The steps:

    1. the phase-referenced data are model-fitted and imaged as they are (``image``, robust 0): the position of the
       target is that of this image, self-calibration moves it onto its model;
    2. the source model is fitted with the station gains eliminated (:func:`closure_model`), whatever
       ``[selfcal].model`` says for the calibrators. The phases left by the phase referencing (RSM07 3C395: 20-45 deg,
       100 on HH) are in any model fitted to the visibilities, and self-calibration then keeps them: a dynamic range
       of 86, and the pair of 3C395 at 10.9 mas and 139 deg instead of the published 15-16 mas and 118 (closures:
       reduced chi-squared 33). From the closure model: 107, 15.1 mas and 121 deg;
    3. phases per scan against that model, held, then within the scans (:func:`fast_phase_selfcal`);
    4. with ``amplitude``, one amplitude per station and IF (the Bayesian gscale of the calibrators), when that beats
       the phases alone. What the calibrators left wrong in one station's amplitude otherwise bends the image model:
       3C395 with six sets of 15% station errors came out wrong twice with phases only, and at 14.6 mas and 121 deg
       every time with the amplitudes (dynamic range 71-345 against 281-427).

    It is kept when the dynamic range of the image rises and its model fits the closures no worse than the
    phase-referenced one. Writes ``<prefix>.target.json`` and, when kept, the CASA table ``<prefix>.target.G`` and
    the model (:func:`target_model_path`). Returns the report: ``used``, ``reason``, ``snr``, ``table``, ``rounds``,
    ``amplitudes`` (the factors per station), ``phase_referenced`` (that image and its model, with positions),
    ``dynamic_range``, ``phase_stability``.
    """
    model_file = Path(target_model_path(prefix))
    model_file.unlink(missing_ok=True)
    report = {"mode": mode, "min_snr": float(min_snr), "used": False, "reason": "", "table": "", "rounds": []}

    def done(reason: str) -> dict:
        report["reason"] = reason
        logger.info("difmapy: target {} {}self-calibrated: {}", report["source"],
                    "" if report["used"] else "not ", reason)
        Path(f"{prefix}.target.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return report

    obs = load(split_ms, average_channels=True)
    report.update(source=obs.source, split_ms=str(split_ms), snr=long_baseline_snr(obs))
    snr = report["snr"]["snr"]
    measured = f"signal-to-noise {snr:.3g} per scan on the long baselines"
    if mode == "auto" and not snr > float(min_snr):
        return done(f"{measured}, {min_snr:g} needed")
    search, shift = locate_source(obs, prefix, search_fov_mas=search_fov_mas, search_sigma=search_sigma,
                                  recentre_min_beams=recentre_min_beams)
    report.update(search=search, shift_mas=list(shift))
    components = {"max_components": int(max_components), "component_sigma": component_sigma,
                  "component_improvement": component_improvement}
    snapshot = obs.gain_snapshot()
    trial = obs.copy()

    def measure(data) -> dict:
        data.uvweight(robust=0.0)
        data.invert(verbose=False)
        rms = float(data.noise_stats()["rms"])
        closures = float(data.closure_stats(verbose=False)["rchisq"])
        data.restore(verbose=False)
        peak = float(np.nanmax(np.asarray(data.restored_map)[data.valid_slice]))
        return {"peak": peak, "rms": rms, "dynamic_range": peak / rms if rms > 0 else 0.0, "closure_rchisq": closures}

    fit_starting_model(obs)
    obs, _ = fit_image_model(obs, **components)
    try:
        before = measure(obs.copy())
    except ValueError as exc:                                  # fewer than four stations at a time
        return done(f"its closures cannot be checked ({exc})")
    if closure_model(trial, int(max_components)) is None:
        return done("no model describes its closures")
    held = list(trial.model)
    trial, rounds = phase_selfcal(trial, ["scan"], min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
                                  refit=False)
    stability = phase_stability(trial, fast_phase_rms)
    if rounds[-1]["accepted"]:
        trial, fast = fast_phase_selfcal(trial, fast_solints, min_improvement=min_improvement,
                                         max_bad_fraction=max_bad_fraction, refit=False, limit=fast_phase_rms)
        rounds += fast
        if stability.get("stations"):
            stability["followed"] = next((r["solint"] for r in reversed(fast) if r["accepted"]), "")
    report.update(rounds=rounds, phase_stability=stability, before=before)
    if not rounds[0]["accepted"]:
        return done("its phases per scan do not improve on the phase referencing")

    def imaged(data) -> dict:
        data = data.copy()
        data._replace_model([{**component, "freepar": MODEL_FREE} for component in held])
        data, _ = fit_image_model(data, **components)
        return measure(data)

    after = imaged(trial)
    report["amplitudes"] = {}
    if amplitude:
        levelled = trial.copy()
        try:
            known = {name.lower(): name for name in levelled.antennas}
            amplitude_calibration(levelled, f"{prefix}.target.amp", parent_ms, models=("current",), prior_sigma=prior_sigma,
                                  workers=workers, per_if=True, if_sigma=if_sigma,
                                  fixed=[known[name.lower()] for name in fixed if name.lower() in known])
            better = imaged(levelled)
        except Exception as exc:  # noqa: BLE001 - the phases stand without the amplitudes
            logger.warning("difmapy: no station amplitudes for the target {} ({})", obs.source, exc)
        else:
            if better["dynamic_range"] > after["dynamic_range"] and better["closure_rchisq"] <= before["closure_rchisq"]:
                report["phases_only"], after, trial = after, better, levelled
                report["amplitudes"] = {name: float(value) for name, value in levelled.station_gains().items()
                                        if abs(float(value) - 1.0) > 0.005}
    report["after"] = after
    if after["dynamic_range"] <= before["dynamic_range"] or after["closure_rchisq"] > before["closure_rchisq"]:
        return done(f"it does not help (dynamic range {before['dynamic_range']:.0f} -> {after['dynamic_range']:.0f}, closures "
                    f"{before['closure_rchisq']:.3g} -> {after['closure_rchisq']:.3g})")
    if image:
        obs.auto_mapsize(npix=int(mapsize))
        obs, info = modelfit_image(obs, image, robust=0.0, **components)
        if any(shift):
            _record_shift(info["fits"], shift[0], shift[1])
        report["phase_referenced"] = info
    trial.wmodel(str(model_file))
    table = trial.savecaltable(f"{prefix}.target.G", outformat="CASA", ms=str(parent_ms), since=snapshot, quiet=False,
                               verbose=False)
    solint = next(r["solint"] for r in reversed(rounds) if r["accepted"])
    report.update(used=True, table=str(table.get("path", f"{prefix}.target.G")), solint=solint,
                  dynamic_range=after["dynamic_range"])
    levels = ", ".join(f"{name} x{value:.2f}" for name, value in report["amplitudes"].items() if abs(value - 1) > 0.05)
    levels = f" and station amplitudes ({levels or 'all within 5%'})" if report["amplitudes"] else ""
    return done(f"{measured}; phases down to {solint}{levels}, dynamic range {before['dynamic_range']:.0f} -> "
                f"{after['dynamic_range']:.0f}, closures {before['closure_rchisq']:.3g} -> {after['closure_rchisq']:.3g}")


#: CLEAN windows (a calibrator's hybrid mapping and every CLEAN image): a box this many beam major axes wide opens
#: around each residual peak of at least ``window_sigma`` times the rms that no window covers yet (difmap's
#: ``peakwin``), and CLEAN looks for components only inside the windows.
CLEAN_WINDOW_BEAMS = 3.0
#: Most windows one map opens: an extended calibrator (V589 J1346-6024: emission 50-60 mas south-west of the core,
#: beam ~5 mas) needs a string of them; past this the residual peaks are noise.
CLEAN_MAX_WINDOWS = 30
#: Most CLEAN + phase self-calibration cycles of a calibrator's hybrid mapping (:func:`clean_selfcal`).
CLEAN_MAX_CYCLES = 10
#: A hybrid-mapping cycle that accepts no phase step goes on only while CLEAN still adds this fraction of the flux.
CLEAN_MIN_FLUX_GAIN = 0.01


def _map_axes(obs) -> tuple:
    """The residual map and the east / north offsets [mas] of its columns / rows, as :func:`_residual_peaks`."""
    image = np.asarray(obs.dmap)
    ny, nx = image.shape
    extent = obs.extent
    cell_x, cell_y = 2.0 * float(extent[0]) / nx, 2.0 * float(extent[3]) / ny
    return image, (np.arange(nx) - nx / 2) * cell_x, (np.arange(ny) - ny / 2) * cell_y


def _window_mask(windows, east, north) -> np.ndarray:
    """Pixels inside any of the CLEAN ``windows`` ``(xmin, xmax, ymin, ymax)`` [mas]."""
    mask = np.zeros((north.size, east.size), bool)
    for xmin, xmax, ymin, ymax in windows:
        cols = (east >= min(xmin, xmax)) & (east <= max(xmin, xmax))
        rows = (north >= min(ymin, ymax)) & (north <= max(ymin, ymax))
        mask |= rows[:, None] & cols[None, :]
    return mask


def windowed_clean(obs, *, threshold_sigma: float = 3.0, window_sigma: float = 5.0, gain: float = 0.05,
                   niter: int = 4000, batch: int = 500) -> tuple[object, dict]:
    """CLEAN the residual map of ``obs`` inside windows that open on the emission; its model is kept and extended.

    Before each batch the residual peaks outside the windows that reach ``window_sigma`` times the residual rms
    get a window each (:data:`CLEAN_WINDOW_BEAMS` beams wide, difmap's ``peakwin``); the batch of up to ``batch``
    Högbom iterations stops by itself at ``threshold_sigma`` times the rms (difmap's ``clean`` cutoff). CLEAN ends
    when the residual peak inside the windows is below that and no new window opens, when the rms rises (the
    batch is undone), or after ``niter`` iterations. The windows stay on ``obs`` (``obs.windows``) for the next
    call. Unwindowed CLEAN on an 8192-pixel map spent 7.6 s per 100 iterations scanning 16.7 Mpix and spread
    components over the sidelobes of sparse VLBI coverage; each batch here costs one residual update (~1 s).

    Returns ``(observation, info)`` (the observation may be the pre-divergence clone); ``info``: ``ncomponents``
    added, ``iterations``, ``windows``, ``rms`` of the residual, ``stopped``.
    """
    half = 0.5 * CLEAN_WINDOW_BEAMS * float(obs.estimated_beam[0])
    rms = float(obs.imstat().get("rms", 0.0))
    start, done, stopped = len(obs.model), 0, f"{niter} iterations"
    while done < niter:
        image, east, north = _map_axes(obs)
        sy, sx = obs.valid_slice
        image, east, north = image[sy, sx], east[sx], north[sy]
        windowed = _window_mask(obs.windows, east, north)
        for _ in range(CLEAN_MAX_WINDOWS):                # every significant peak no window covers yet
            if len(obs.windows) >= CLEAN_MAX_WINDOWS:
                break
            outside = np.where(windowed, -np.inf, image)
            iy, ix = np.unravel_index(int(np.argmax(outside)), outside.shape)
            if not outside[iy, ix] >= window_sigma * rms:
                break
            obs.add_window(east[ix] - half, east[ix] + half, north[iy] - half, north[iy] + half)
            windowed |= _window_mask(obs.windows[-1:], east, north)
        if not obs.windows:
            stopped = f"no residual peak at {window_sigma:g} sigma"
            break
        inside = float(np.max(np.where(windowed, image, -np.inf)))
        if rms > 0 and inside < threshold_sigma * rms:
            stopped = f"residual peak in the windows below {threshold_sigma:g} sigma"
            break
        checkpoint = obs.copy()
        report = obs.clean(min(batch, niter - done), gain, cutoff=threshold_sigma * rms, quiet=False, verbose=False)
        done += int(report.get("niter", batch))
        new_rms = float(report.get("residual_rms") or obs.imstat().get("rms", 0.0))
        if new_rms > rms * (1.0 + DIVERGENCE_TOLERANCE):
            obs = checkpoint
            stopped = f"residual rms rose ({rms:.3g} -> {new_rms:.3g})"
            break
        if not int(report.get("niter", 0)):
            stopped = f"residual peak in the windows below {threshold_sigma:g} sigma"
            break
        rms = new_rms
    info = {"ncomponents": len(obs.model) - start, "iterations": done, "windows": len(obs.windows), "rms": rms,
            "stopped": stopped}
    return obs, info


def clean_selfcal(obs, solints: list[str], *, min_improvement: float = 0.002, max_bad_fraction: float = 0.25,
                  robust: float = 0.0, threshold_sigma: float = 3.0, window_sigma: float = 5.0, gain: float = 0.05,
                  niter: int = 4000, cycles: int = CLEAN_MAX_CYCLES) -> tuple[object, list[dict], dict]:
    """Hybrid mapping of a calibrator: replace its model by a windowed CLEAN model, self-calibrate the phases
    against it, CLEAN deeper, and again (difmap practice, ``[imaging].calibrator_method = "clean"``).

    The model is cleared once; each cycle extends it (:func:`windowed_clean`, weighting ``robust``) and runs the
    phase ladder against it with no refit (CLEAN components have no free parameters). The cycles end when one
    accepts no phase step and CLEAN added less than :data:`CLEAN_MIN_FLUX_GAIN` of the model flux, or after
    ``cycles``. The windows stay on ``obs`` for its images.

    Returns ``(observation, rounds, info)``: the rounds as :func:`phase_selfcal`'s (``stage`` "clean cycle N"),
    ``info`` with ``cycles``, ``ncomponents``, ``windows``, ``model_flux`` and ``rchisq`` of the final model.
    """
    obs.clrmod()
    obs.clear_windows()
    obs.uvweight(robust=float(robust))
    rounds: list[dict] = []
    cycle = 0
    for cycle in range(1, int(cycles) + 1):
        flux_before = float(obs.model_flux)
        obs.invert(verbose=False)
        obs, cleaned = windowed_clean(obs, threshold_sigma=threshold_sigma, window_sigma=window_sigma, gain=gain,
                                      niter=niter)
        obs, steps = phase_selfcal(obs, solints, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
                                   refit=False)
        for step in steps:
            step["stage"] = f"clean cycle {cycle}"
        rounds += steps
        flux = float(obs.model_flux)
        logger.info("difmapy hybrid mapping cycle {}: +{} CLEAN components in {} window(s) ({}), model {:.4g} Jy "
                    "(+{:.3g}); {} of {} phase step(s) accepted", cycle, cleaned["ncomponents"], cleaned["windows"],
                    cleaned["stopped"], flux, flux - flux_before, sum(bool(s["accepted"]) for s in steps), len(steps))
        # As difmap's clean/selfcal loop: on while either CLEAN still finds emission (the residual rms falls with
        # every phase step, so the windows reach fainter emission) or the phases still improve against the model.
        if not any(step["accepted"] for step in steps) and abs(flux - flux_before) < CLEAN_MIN_FLUX_GAIN * flux:
            break
    fit = obs.moddif()
    ndata = float(fit.get("ndata", 0) or 0)
    info = {"cycles": cycle, "ncomponents": len(obs.model), "windows": len(obs.windows),
            "model_flux": float(obs.model_flux),
            "rchisq": float(fit["chisq"]) / ndata if ndata > 0 else float("nan")}
    logger.info("difmapy: self-calibrated against a CLEAN model of {} components, {:.4g} Jy (rchisq {:.4g})",
                info["ncomponents"], info["model_flux"], info["rchisq"])
    return obs, rounds, info


def clean_image(obs, fits_path: str, *, robust: float, niter: int = 4000, gain: float = 0.05,
                threshold_sigma: float = 3.0, window_sigma: float = 5.0, batch: int = 500) -> tuple[object, dict]:
    """CLEAN the current (calibrated) data at one robust value and write a restored FITS image.

    Returns ``(observation, info)``: the observation may be the pre-divergence clone.

    The model is cleared first (the CLEAN image should not inherit the modelfit component, nor the self-calibration
    model made at another weighting), then :func:`windowed_clean` runs from the windows already on ``obs`` (a
    calibrator's hybrid mapping), opening new ones on the residual peaks. Returns peak / rms / dynamic range /
    model flux / beam and the FITS path.
    """
    obs.clrmod()
    obs.uvweight(robust=float(robust))
    obs.invert(verbose=False)
    obs, cleaned = windowed_clean(obs, threshold_sigma=threshold_sigma, window_sigma=window_sigma, gain=gain,
                                  niter=niter, batch=batch)
    done, rms, stopped = cleaned["ncomponents"], cleaned["rms"], cleaned["stopped"]
    obs.restore(verbose=False)
    obs.wmap(str(fits_path), overwrite=True)
    _crop_to_valid(fits_path, obs.valid_slice)
    valid = obs.valid_slice
    peak = float(np.nanmax(np.asarray(obs.restored_map)[valid]))
    final = obs.imstat()
    noise = _image_noise(obs, float(final.get("rms", rms)) or rms, peak)
    beam = obs.estimated_beam
    info = {"fits": str(fits_path), "robust": float(robust), "peak": peak, "rms": noise,
            "dynamic_range": peak / noise if noise > 0 else 0.0, "model_flux": float(obs.model_flux),
            "ncomponents": done, "beam": [float(b) for b in np.atleast_1d(beam)] if beam is not None else []}
    info["stopped"] = stopped or "niter reached"
    logger.info("difmapy clean robust={:+g}: peak {:.4g} Jy/beam, rms {:.3g}, DR {:.0f}, {:.4g} Jy in {} comps ({}) -> {}",
                robust, peak, noise, info["dynamic_range"], info["model_flux"], done, info["stopped"],
                Path(fits_path).name)
    return obs, info


def _crop_to_valid(fits_path: str, valid: tuple) -> None:
    """Keep only difmapy's valid inner quarter of the map in the FITS file (CRPIX shifted to match)."""
    from astropy.io import fits
    with fits.open(str(fits_path), mode="update") as hdul:
        hdu = hdul[0]
        data = hdu.data
        ys, xs = valid
        if data.ndim == 2:
            hdu.data = data[ys, xs]
        else:
            hdu.data = data[..., ys, xs]
        hdu.header["CRPIX1"] = float(hdu.header.get("CRPIX1", 0.0)) - xs.start
        hdu.header["CRPIX2"] = float(hdu.header.get("CRPIX2", 0.0)) - ys.start
        hdu.header["HISTORY"] = "vlbipy: cropped to the difmapy inner quarter (the valid map area)"
        hdul.flush()


def _model_field(obs) -> Optional[tuple[float, float]]:
    """Half-widths (east, north) in mas of the area a fitted component may occupy: the valid inner half of the map
    along each axis (``obs.valid_slice``), where the residual peaks that seed components are searched; None when
    the observation has no map geometry."""
    extent = getattr(obs, "extent", None)
    try:
        return 0.5 * abs(float(extent[0])), 0.5 * abs(float(extent[3]))
    except (TypeError, IndexError, ValueError):
        return None


def _checked_modelfit(result: dict, field: Optional[tuple[float, float]] = None) -> dict:
    """Reject failed or nonphysical visibility fits rather than replacing them with CLEAN.

    ``field`` (:func:`_model_field`) also rejects a fit that moved a component out of the map's valid area: no
    residual peak there seeded it, so it fits noise or sidelobes - V589D J1355-6326 kept a 43 mJy Gaussian 0.9"
    south of the core, and a component 100" east once made difmapy's restore loop for ever.
    """
    components = result.get("components") or []
    valid = bool(components) and result.get("converged", False) and math.isfinite(float(result.get("rchisq", math.nan)))
    for component in components:
        valid = valid and all(math.isfinite(float(component.get(key, 0.0)))
                              for key in ("flux", "x", "y", "major"))
        valid = valid and float(component.get("flux", 0.0)) > 0 and float(component.get("major", 0.0)) >= 0
    # A component the fit sent beyond the celestial sphere has no sky position (V589A, J1346-6024: a fourth
    # Gaussian diverged; difmapy reports its position as NaN where it used to stop the whole session).
    for position in result.get("positions") or []:
        valid = valid and all(math.isfinite(float(position.get(key, 0.0))) for key in ("ra_deg", "dec_deg"))
    if valid and field is not None:
        valid = all(abs(float(c.get("x", 0.0))) <= field[0] and abs(float(c.get("y", 0.0))) <= field[1]
                    for c in components)
    if not valid:
        raise BackendError("difmapy modelfit did not produce a converged, finite positive-flux model; no CLEAN fallback")
    return result


#: Further residual peaks a new component is seeded at when the brightest one gives no acceptable fit.
SEED_ALTERNATIVES = 4
#: Peaks closer than this many beam major axes to a brighter one are the same feature.
SEED_SEPARATION_BEAMS = 2.0


def _residual_peaks(obs, threshold: float, count: int) -> list:
    """The brightest local maxima of the residual map, brightest first: ``[(east, north, value)]`` [mas, Jy/beam].

    Found CLEAN-like in the valid map area: each peak blanks :data:`SEED_SEPARATION_BEAMS` beam major axes around
    it before the next is looked for; peaks below ``threshold`` end the list. Empty when the observation has no
    map to read (``dmap``, ``extent``).
    """
    image, extent = getattr(obs, "dmap", None), getattr(obs, "extent", None)
    if image is None or extent is None:
        return []
    ny, nx = np.shape(image)
    cell_x, cell_y = 2.0 * float(extent[0]) / nx, 2.0 * float(extent[3]) / ny
    sy, sx = obs.valid_slice
    work = np.array(np.asarray(image)[sy, sx], dtype=np.float32)
    radius = SEED_SEPARATION_BEAMS * float(obs.estimated_beam[0])
    ry, rx = int(np.ceil(radius / abs(cell_y))), int(np.ceil(radius / abs(cell_x)))
    peaks = []
    for _ in range(int(count)):
        iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
        value = float(work[iy, ix])
        if not np.isfinite(value) or value < threshold:
            break
        peaks.append(((ix + (sx.start or 0) - nx / 2) * cell_x, (iy + (sy.start or 0) - ny / 2) * cell_y, value))
        work[max(0, iy - ry):iy + ry + 1, max(0, ix - rx):ix + rx + 1] = -np.inf
    return peaks


def fit_image_model(obs, *, max_components: int = 1, component_sigma: float = 5.0,
                    component_improvement: float = 0.01) -> tuple[object, dict]:
    """Fit one Gaussian first; add components only above noise and float32 visibility precision, with fit gains."""
    if int(max_components) < 1 or component_sigma <= 0 or not 0 <= component_improvement < 1:
        raise ValueError("invalid modelfit component limit, significance or improvement threshold")
    field = _model_field(obs)
    try:
        fit = _checked_modelfit(obs.modelfit(quiet=False, verbose=False), field)
    except BackendError:
        # A multi-component model carried over from an earlier stage can turn nonphysical once the gains have
        # changed (amplitude self-calibration); rebuild it from one Gaussian rather than give up on the source.
        if len(obs.model) <= 1:
            raise
        logger.warning("difmapy modelfit: the {}-component model no longer fits; starting again from one Gaussian",
                       len(obs.model))
        fit = fit_starting_model(obs)
    stopped = "component limit reached"
    while len(obs.model) < int(max_components):
        obs.invert(verbose=False)
        rms = float(obs.noise_stats().get("rms", 0.0))
        _, peak = obs.peak_offset()
        floor = MODEL_RESIDUAL_PRECISION * abs(float(obs.model_flux))
        threshold = max(component_sigma * rms, floor)
        if not math.isfinite(rms) or rms <= 0 or not math.isfinite(float(peak)) or float(peak) < threshold:
            stopped = "no significant positive residual component"
            break
        # The brightest residual first (difmapy's seed); when its fit is rejected or gains nothing, the next local
        # maxima: the brightest residual pixel can be a sidelobe of emission no component describes yet. V589C
        # J1355-6326: a point at the 8.9-sigma peak 3 mas from the core fitted to zero flux, the 8.7-sigma one at
        # 25 mas (the halo's) took the reduced chi-squared from 9.1 to 5.7 - without it the image DR was 149, not 1169.
        accepted, outcomes = None, []
        seeds = [None] + _residual_peaks(obs, threshold, SEED_ALTERNATIVES + 1)[1:]
        for number, seed in enumerate(seeds):
            trial = obs.copy()
            if seed is None:
                trial.seed_model(type="gauss", free=("flux", "pos", "major"))
            else:
                trial.addcmp(float(seed[2]), seed[0], seed[1], type="gauss", major=0.0, ratio=1.0,
                             free=("flux", "pos", "major"))
            try:
                candidate = _checked_modelfit(trial.modelfit(quiet=False, verbose=False), field)
            except BackendError:
                outcomes.append("rejected")
                continue
            before, after = float(fit["rchisq"]), float(candidate["rchisq"])
            if before <= 0 or (before - after) / before < component_improvement:
                outcomes.append("no gain")
                continue
            accepted = (trial, candidate)
            if number:
                logger.info("difmapy modelfit: component {} seeded at residual peak {} ({:.1f} sigma at {:+.1f}, "
                            "{:+.1f} mas) after {}", len(trial.model), number + 1, seed[2] / rms, seed[0], seed[1],
                            ", ".join(outcomes))
            break
        if accepted is None:
            stopped = "additional component fit rejected" if "no gain" not in outcomes else \
                "additional component did not improve the fit"
            break
        obs, fit = accepted
    report = {**fit, "components": list(obs.model), "method": "modelfit", "stopped": stopped}
    logger.info("difmapy modelfit model: {} component(s), rchisq {:.4g}, {}",
                len(report["components"]), float(fit["rchisq"]), stopped)
    return obs, report


#: No VLBI image reaches this dynamic range: a residual rms that low means the model fits every visibility left.
MAX_DYNAMIC_RANGE = 1e5


def _image_noise(obs, measured: float, peak: float) -> float:
    """The residual rms of an image, or the thermal noise the weights predict when that rms measures nothing.

    With nearly every visibility flagged (EM178: J1832-1035, 99%) the model can fit the few left exactly and the
    residual map is zero to rounding: rms 1e-14 Jy/beam, dynamic range 1e12. Then the noise the visibility
    weights predict for the map stands in for it.
    """
    if measured > 0 and abs(peak) < MAX_DYNAMIC_RANGE * measured:
        return measured
    try:
        expected = float((obs.invert(verbose=False, quiet=False) or {}).get("noise", 0.0))
    except Exception:  # noqa: BLE001 - keep what was measured
        return measured
    if expected > measured:
        logger.info("difmapy: residual rms {:.3g} Jy/beam is below the {:.3g} Jy/beam the weights predict (the "
                    "model fits the few visibilities left exactly); using the expected noise", measured, expected)
        return expected
    return measured


def modelfit_image(obs, fits_path: str, *, robust: float, model_report: Optional[dict] = None,
                   max_components: int = 1, component_sigma: float = 5.0,
                   component_improvement: float = 0.01) -> tuple[object, dict]:
    """Restore the visibility-fitted model plus untouched residuals, without deconvolving the residual map."""
    if model_report is None:
        obs, model_report = fit_image_model(obs, max_components=max_components, component_sigma=component_sigma,
                                            component_improvement=component_improvement)
    obs.uvweight(robust=float(robust))
    obs.invert(verbose=False)
    stats = obs.imstat()
    noise = float(obs.noise_stats().get("rms", stats.get("rms", 0.0)))
    obs.restore(no_residual=False, verbose=False)
    obs.wmap(str(fits_path), overwrite=True)
    _crop_to_valid(fits_path, obs.valid_slice)
    peak = float(np.nanmax(np.asarray(obs.restored_map)[obs.valid_slice]))
    noise = _image_noise(obs, noise, peak)
    beam = obs.estimated_beam
    info = {"fits": str(fits_path), "robust": float(robust), "peak": peak, "rms": noise,
            "dynamic_range": peak / noise if noise > 0 else 0.0, "model_flux": float(obs.model_flux),
            "ncomponents": len(obs.model), "beam": [float(b) for b in np.atleast_1d(beam)] if beam is not None else [],
            "stopped": model_report["stopped"], "method": "modelfit", "model": model_report,
            "image_kind": "fitted model plus residuals"}
    logger.info("difmapy modelfit robust={:+g}: {:.4g} Jy in {} component(s), peak {:.4g} Jy/beam, rms {:.3g} -> {}",
                robust, info["model_flux"], info["ncomponents"], peak, noise, Path(fits_path).name)
    return obs, info


def image_all_robust(obs, imagename: str, robust_values, *, method: str = "modelfit", niter: int = 4000,
                     gain: float = 0.05, threshold_sigma: float = 3.0, max_components: int = 1,
                     component_sigma: float = 5.0, component_improvement: float = 0.01) -> dict[float, dict]:
    """Fit once in the visibility domain and render at each robustness; CLEAN requires an explicit opt-in."""
    method = str(method).strip().lower()
    if method not in ("modelfit", "clean"):
        raise ValueError(f"unknown imaging method {method!r}; choose modelfit or explicitly request clean")
    robust_values = list(robust_values)
    if not robust_values:
        return {}
    model_report = None
    if method == "modelfit":
        obs, model_report = fit_image_model(obs, max_components=max_components, component_sigma=component_sigma,
                                            component_improvement=component_improvement)
    images = {}
    for robust in robust_values:
        robust = float(robust)
        path = f"{imagename}.robust{robust:g}.fits"
        if method == "modelfit":
            obs, images[robust] = modelfit_image(obs, path, robust=robust, model_report=model_report)
        else:
            obs, images[robust] = clean_image(obs, path, robust=robust, niter=niter, gain=gain,
                                             threshold_sigma=threshold_sigma, window_sigma=component_sigma)
    return images


def measure_structure(obs, max_components: int, images: dict, imaging_kwargs: dict) -> dict:
    """Fit up to ``max_components`` Gaussians to the self-calibrated data, on a copy: how structured the source is.

    Returns ``components``, ``rchisq``, ``stopped`` and ``used_rchisq`` (the reduced chi-squared of the model the
    session used, from its images), or ``{}`` when not asked for or the fit fails. A model that already has that
    many components is reported as it is.
    """
    if int(max_components) < 2:
        return {}
    used = next(iter(images.values()), {}).get("model") or {}
    try:
        if str(imaging_kwargs.get("method", "modelfit")).strip().lower() == "clean":
            # A CLEAN model (hybrid mapping) has no parameters to measure: Gaussians fitted from one, on a copy.
            trial = obs.copy()
            fit_starting_model(trial)
            component_keys = {k: imaging_kwargs[k] for k in ("component_sigma", "component_improvement")
                              if k in imaging_kwargs}
            _, fit = fit_image_model(trial, max_components=int(max_components), **component_keys)
        elif len(obs.model) >= int(max_components):
            fit = {"components": list(obs.model), "rchisq": used.get("rchisq"), "stopped": "model in use"}
        else:
            component_keys = {k: imaging_kwargs[k] for k in ("component_sigma", "component_improvement")
                              if k in imaging_kwargs}
            _, fit = fit_image_model(obs.copy(), max_components=int(max_components), **component_keys)
    except BackendError as exc:
        logger.warning("difmapy: structure model fit failed ({})", exc)
        return {}
    return {"components": [dict(c) for c in fit["components"]], "rchisq": fit.get("rchisq"),
            "stopped": fit.get("stopped", ""), "used_rchisq": used.get("rchisq")}


def model_misfit(obs) -> Optional[float]:
    """How far the model is from the calibrated data, as a fraction of the model's amplitude.

    ``sqrt((chisq - ndata) / sum(w |M|^2))``: the weighted rms of the data-model difference beyond the noise,
    over the weighted rms of the model visibilities (unflagged samples of the IFs in use, as ``moddif``). Unlike
    the reduced chi-squared it does not grow with the source's brightness: a model that leaves 10% of the
    amplitude unexplained reads 0.1 on a 50 mJy and on a 5 Jy source alike. Measured after the self-calibration,
    it is what the station gains could not absorb, the part of the model's error that is not the same on every
    baseline of a station. A calibrator whose model is that far from its data gives station gains biased by a
    similar amount, which then go wherever its table is applied (EVN + VLBA, 3C286 at 5 GHz, which the VLBA's
    long baselines resolve: 9% after the session, station corrections of 0.80-1.62 that the phase calibrator
    had to undo). None when it cannot be computed.
    """
    try:
        vis, wt = obs._core.stream_vis()
        model = np.asarray(obs._core.stream_model())
        used = np.asarray(obs._core.selection()["if_used"], dtype=bool)
    except Exception:  # noqa: BLE001 - a difmapy without these accessors: no measure
        return None
    vis, wt = np.asarray(vis), np.asarray(wt, dtype=np.float64)
    good = (wt > 0) & used[None, :]
    if not good.any():
        return None
    residual = float(np.sum(wt[good] * np.abs(vis[good].astype(np.complex128) - model[good]) ** 2))
    power = float(np.sum(wt[good] * np.abs(model[good]) ** 2))
    if not power > 0:
        return None
    return float(np.sqrt(max(residual - 2.0 * int(good.sum()), 0.0) / power))


def closure_model_path(prefix: str) -> str:
    """Where :func:`calibrate_source` leaves the closure model of a calibrator, for its images to start from."""
    return f"{prefix}.closure.mod"


def _better_start(obs, start_model: str, options: dict):
    """``obs`` with the better of two model fits: from one Gaussian, and from ``start_model`` (a ``.mod`` file: the
    closure model the source was self-calibrated against). One component at a time ends in poor solutions on a
    structured source: on the same data of 3C345 a dynamic range of 98 instead of 386."""
    trial = obs.copy()
    fit_starting_model(obs)
    obs, plain = fit_image_model(obs, **options)
    try:
        trial.clrmod()
        trial.rmodel(str(start_model))
        trial._replace_model([{**component, "freepar": MODEL_FREE} for component in trial.model])
        trial, given = fit_image_model(trial, **options)
    except (BackendError, ValueError, OSError) as exc:
        logger.warning("difmapy: the closure model of {} could not start its image fit ({})", obs.source, exc)
        return obs
    better = float(given["rchisq"]) < float(plain["rchisq"])
    logger.info("difmapy: model fit of {} from one Gaussian: rchisq {:.4g}; from its closure model: {:.4g}; the {} is "
                "kept", obs.source, float(plain["rchisq"]), float(given["rchisq"]), "second" if better else "first")
    return trial if better else obs


def drop_unrepeated(obs, minimum: float = MIN_REPEAT) -> tuple[object, list[dict]]:
    """``obs`` without the model components that are not in all of its data, the rest fitted again.

    A fit of the visibilities puts components also where an error asks for them. Each one's flux is measured on its
    own in independent parts of the data (difmapy ``component_check``: blocks of time, halves of the IFs, the station
    gains free); one whose mean is less than ``minimum`` times its error, as the scatter between the parts gives it,
    goes, the worst first. The brightest always stays. RSM07 J1848+3219: the jet component 8 mas north has 20-31 mJy
    in every part (19 sigma), the "component" 9 mas east -0.3 to 6.7 mJy (6.5 sigma; not in VLBA images).
    Returns the observation and the components taken out.
    """
    dropped: list[dict] = []
    while hasattr(obs, "component_check") and len(obs.model) > 1:
        try:
            checked = obs.component_check(quiet=False, verbose=False)
        except ValueError as exc:
            logger.info("difmapy: the components of {} were not compared between parts of its data ({})", obs.source, exc)
            break
        brightest = max(range(len(checked)), key=lambda i: checked[i]["flux"])
        worst = min((i for i in range(len(checked)) if i != brightest), key=lambda i: checked[i]["repeat"])
        if not checked[worst]["repeat"] < minimum:
            break
        trial = obs.copy()
        trial._replace_model([component for i, component in enumerate(obs.model) if i != worst])
        try:
            _checked_modelfit(trial.modelfit(quiet=False, verbose=False))
        except BackendError:
            break
        dropped.append(checked[worst])
        logger.info("difmapy: component of {:.3g} Jy at ({:+.1f}, {:+.1f}) mas of {} left out: its flux is not the same "
                    "in all parts of the data ({} mJy)", checked[worst]["flux"], checked[worst]["x"], checked[worst]["y"],
                    obs.source, ", ".join(f"{1e3 * value:.3g}" for value in checked[worst]["parts"]))
        obs = trial
    return obs, dropped


def closure_model(obs, max_components: int) -> Optional[dict]:
    """Give ``obs`` the model difmapy fits with the station gains eliminated (``closurefit``), held fixed: the gains
    solved next are then those of a model they had no part in. None (and the model as it was) when the data have no
    closures to fit: fewer than three stations at a time."""
    if not hasattr(obs, "closurefit"):
        raise BackendError("[selfcal].model = \"closure\" needs a difmapy with Observation.closurefit: update difmapy")
    before = list(obs.model)
    try:
        fit = obs.closurefit(ncomp=max(int(max_components), 1), quiet=False, verbose=False)
    except ValueError as exc:
        logger.warning("difmapy: no closure model of {} ({}); self-calibrating against its model fit", obs.source, exc)
        obs._replace_model(before)
        return None
    if float(fit["rchisq"]) > CLOSURE_MAX_RCHISQ:
        # The gains of a model this far from the closures would absorb what it misses (3C345 with three components:
        # reduced chi-squared 20, T6 x5.8).
        logger.warning("difmapy: the closure model of {} does not describe its closures (reduced chi-squared {:.3g}); "
                       "self-calibrating against its model fit", obs.source, float(fit["rchisq"]))
        obs._replace_model(before)
        return None
    obs._replace_model([{**component, "freepar": 0} for component in obs.model])
    logger.info("difmapy closurefit: {} component(s), {:.4g} Jy, reduced chi-squared of the closures {:.3g}; station "
                "amplitudes asked for: {}", len(obs.model), float(obs.model_flux), float(fit["rchisq"]),
                ", ".join(f"{name} x{float(np.nanmedian(v)):.2f}" for name, v in fit["corrections"].items()))
    return fit


def calibrate_source(split_ms: str, parent_ms: str, prefix: str, *, robust_values=(-2.0, 0.0, 2.0),
                     solints: Optional[list[str]] = None, min_improvement: float = 0.002,
                     max_bad_fraction: float = 0.25, bayes_models=("current", "gauss1", "gauss2", "gauss3"),
                     prior_sigma: float = 0.1, workers: Optional[int] = None, imagename: Optional[str] = None,
                     search_fov_mas: float = 0.0, search_sigma: float = 8.0, recentre_min_beams: float = 10.0,
                     mapsize: int = IMAGE_PIXELS, fixed_antennas: tuple = (), deferred_antennas: tuple = (),
                     fix_stage1: bool = True, bayes_per_if: bool = True, bayes_if_sigma: Optional[float] = 0.1,
                     time_amplitude: str = "scan",
                     time_amplitude_min_improvement: float = 0.01, model_components: int = 1,
                     self_model: str = "modelfit", structure_components: int = 0,
                     max_anchor_shift: float = MAX_ANCHOR_SHIFT, fast_solints=(), fast_phase_rms: float = FAST_PHASE_RMS,
                     **imaging_kwargs) -> dict:
    """Full difmapy calibrator sequence: model, phase ladder, amplitude gains, phase ladder again, images, tables.

    Products (``prefix`` is a path stem, e.g. ``<work_dir>/selfcal/<code>.<source>``):
    ``<prefix>.phase.G`` (CASA table of the phase self-cal), ``<prefix>.amp.G`` (+``.json``,
    ``.png`` from the Bayesian gscale), ``<prefix>.gains.json`` (the amplitude correction of every
    station and IF, see :func:`write_gain_record`) and ``<imagename>.robust<r>.fits``. Returns a
    JSON-able report with the rounds, both table paths and the image statistics.

    The self-calibration itself runs on difmapy's default map; the final images are made on a map
    ``mapsize`` pixels wide (same cell), since that is where a larger clean field pays off.

    The channels the split keeps are averaged per IF on load (see :func:`load`):
    a calibrator sits at the phase centre, so nothing is lost. The source is
    located first (:func:`locate_source`) and re-centred only when it lies far
    from the phase centre.

    ``model_components`` > 1 self-calibrates against a structured model: once the phase ladder has run against the
    single Gaussian, up to that many components are fitted (:func:`fit_image_model`) and the ladder runs again
    against them, so the phases (and the amplitude gains after them) no longer absorb the structure of the source.
    ``structure_components`` > 1 fits such a model at the end without using it, as a measurement of the structure
    (``report["structure_model"]``: its components, reduced chi-squared and that of the model used).

    ``fast_solints`` are the intervals tried within the scans at the end (:func:`fast_phase_selfcal`): for a source
    whose phases are applied to itself only. ``report["phase_stability"]`` names the stations whose phase moves within
    the scans (:func:`phase_stability`), measured before those solutions and, as ``left``, after them.
    """
    obs = load(split_ms, average_channels=True)
    known = {a.lower(): a for a in obs.antennas}
    fixed = [known[n] for n in (a.lower() for a in fixed_antennas) if n in known]
    deferred = [known[n] for n in (a.lower() for a in deferred_antennas) if n in known]
    if fixed:
        # Amplitudes only: their phases self-calibrate like everyone's (difmap's selfant would hold both).
        logger.info("difmapy: amplitudes of {} held in self-calibration (set against the flux calibrator's model); "
                    "the other stations are scaled to them", ", ".join(fixed))
    search, shift = locate_source(obs, imagename or prefix, search_fov_mas=search_fov_mas, search_sigma=search_sigma,
                                  recentre_min_beams=recentre_min_beams)
    # Stage 1 ignores the longest-baseline antennas: they see a resolved source and would bias the
    # model while it is still coarse. They join for stage 2, when the model is good enough to hold them.
    if deferred and len(deferred) < len(obs.antennas):
        obs.ignore(*deferred)
        logger.info("difmapy: stage 1 ignores the longest-baseline antenna(s): {}", ", ".join(deferred))
    model = fit_starting_model(obs)
    ladder = solints or selfcal_ladder(scan_lengths(obs))
    snapshot = obs.gain_snapshot()
    rounds: list[dict] = []
    obs, stage1 = phase_selfcal(obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction)
    rounds += stage1
    if deferred and len(deferred) < len(obs.antennas):
        obs.unignore(*deferred)
        obs.modelfit(verbose=False)            # the model now has to describe the long baselines too
        if fix_stage1:
            stage1_names = [a for a in obs.antennas if a not in deferred]
            obs.selfant(stage1_names, fix=True, verbose=False)
        obs, stage2 = phase_selfcal(obs, ladder, min_improvement=min_improvement,
                                    max_bad_fraction=max_bad_fraction)
        for r in stage2:
            r["stage"] = "long-baselines"
        rounds += stage2
        if fix_stage1:
            obs.selfant(stage1_names, fix=False, verbose=False)
    method = str(imaging_kwargs.get("method", "modelfit")).strip().lower()
    clean_options = {"threshold_sigma": float(imaging_kwargs.get("threshold_sigma", 3.0)),
                     "window_sigma": float(imaging_kwargs.get("component_sigma", 5.0)),
                     "gain": float(imaging_kwargs.get("gain", 0.05)), "niter": int(imaging_kwargs.get("niter", 4000))}
    hybrid, stability = {}, {}
    closure = None
    if str(self_model).strip().lower() == "closure" and method != "clean":
        closure = closure_model(obs, int(model_components))
    if closure is not None:
        obs, stage3 = phase_selfcal(obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
                                    refit=False)
        for r in stage3:
            r["stage"] = "closure model"
        rounds += stage3
        stability = phase_stability(obs, fast_phase_rms)
        # The model is not the gains', so faster phases cannot spoil it, and the amplitudes are solved on coherent data.
        obs, fast = fast_phase_selfcal(obs, fast_solints, min_improvement=min_improvement,
                                       max_bad_fraction=max_bad_fraction, refit=False, limit=fast_phase_rms)
        rounds += fast
        bayes_models = ("current",)
    elif method == "clean":
        # Hybrid mapping instead of a structured Gaussian model: the starting Gaussian above only brought the
        # phases close; the CLEAN model replaces it and the amplitudes, phases and time curve below solve against it.
        obs, stage3, hybrid = clean_selfcal(obs, ladder, min_improvement=min_improvement,
                                            max_bad_fraction=max_bad_fraction, **clean_options)
        rounds += stage3
    elif int(model_components) > 1:
        component_keys = {k: imaging_kwargs[k] for k in ("component_sigma", "component_improvement")
                          if k in imaging_kwargs}
        obs, structured = fit_image_model(obs, max_components=int(model_components), **component_keys)
        obs, stage3 = phase_selfcal(obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction)
        for r in stage3:
            r["stage"] = "structured model"
        rounds += stage3
        logger.info("difmapy: self-calibrated against a {}-component model (rchisq {:.4g})",
                    len(obs.model), float(structured["rchisq"]))
    amplitude_options = dict(models=bayes_models, prior_sigma=prior_sigma, workers=workers,
                             allow_clean=imaging_kwargs.get("method", "modelfit") == "clean", per_if=bayes_per_if,
                             if_sigma=bayes_if_sigma)
    amplitude = amplitude_calibration(obs, f"{prefix}.amp", parent_ms, fixed=fixed, **amplitude_options)
    moved = anchor_shift(amplitude.get("report") or {}, fixed) if fixed else None
    if moved is not None and max_anchor_shift and moved > float(max_anchor_shift):
        # Only phases were self-calibrated before: resetting the amplitudes returns to the data before the solve.
        logger.warning("difmapy: holding {} would move the flux scale of the other stations by up to {:.0%} (more "
                       "than {:.0%}): their own amplitudes are off; the median station keeps the scale instead",
                       ", ".join(fixed), moved, float(max_anchor_shift))
        obs.uncalib(amp=True, phase=False)
        refused = list(fixed)
        fixed = []
        amplitude = amplitude_calibration(obs, f"{prefix}.amp", parent_ms, fixed=(), **amplitude_options)
        amplitude["anchor_refused"] = {"stations": refused, "shift": moved}
    gains = write_gain_record(obs, f"{prefix}.gains.json", amplitude)
    # The phase ladder always runs again once the station amplitudes are levelled: while a-priori amplitude errors
    # dominate the chi-squared, a phase step cannot show its gain (V589D 1057-797: AT x0.39, TI x2.5, reduced
    # chi-squared 1.4e4; the 30-min phase step gained 0.2% and the ladder stopped without any phase correction).
    if closure is not None:
        pass                                   # the model stays as the closures gave it: no gain can change it
    elif method == "clean":
        # The levelled amplitudes show what the CLEAN model still misses: CLEAN deeper, then the phases against it.
        obs.invert(verbose=False)
        obs, cleaned = windowed_clean(obs, **clean_options)
        logger.info("difmapy: after the amplitude calibration +{} CLEAN components ({}), model {:.4g} Jy",
                    cleaned["ncomponents"], cleaned["stopped"], float(obs.model_flux))
    else:
        try:
            _checked_modelfit(obs.modelfit(quiet=False, verbose=False))
        except BackendError as exc:
            logger.warning("difmapy: model refit after the amplitude calibration failed ({}); phases retried against "
                           "the previous model", exc)
    obs, retry = phase_selfcal(obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
                               refit=method != "clean" and closure is None)
    for r in retry:
        r["stage"] = "after amplitude"
    rounds += retry
    stability = stability or phase_stability(obs, fast_phase_rms)
    obs, fast = fast_phase_selfcal(obs, fast_solints, min_improvement=min_improvement,
                                   max_bad_fraction=max_bad_fraction, refit=method != "clean" and closure is None,
                                   limit=fast_phase_rms)
    rounds += fast
    if stability.get("stations"):
        stability["followed"] = next((r["solint"] for r in reversed(rounds)
                                      if r["accepted"] and r.get("stage") == "within the scans"), "")
        stability["left"] = phase_stability(obs, fast_phase_rms).get("stations", {})
    phase_table = export_phase_table(obs, f"{prefix}.phase", parent_ms, snapshot) if any(r["accepted"] for r in rounds) \
        else {}
    # One accumulated table (phase + amplitude corrections since the first model) is what
    # gets transferred to the targets and check sources.
    accumulated = ""
    try:
        info = obs.savecaltable(f"{prefix}.all", outformat="CASA", ms=str(parent_ms), since=snapshot,
                                quiet=False, verbose=False)
        accumulated = str(info.get("path", f"{prefix}.all"))
    except Exception as exc:  # noqa: BLE001 - the separate phase/amp tables still cover it
        logger.warning("difmapy: could not export the accumulated gain table ({})", exc)
    time_amp = {"accepted": False, "table": ""}
    if time_amplitude:
        try:
            if method != "clean" and closure is None:              # a CLEAN model has nothing to refit
                obs.modelfit(verbose=False)
            obs, time_amp = time_amplitude_selfcal(obs, prefix, parent_ms, solint=time_amplitude,
                                                   min_improvement=time_amplitude_min_improvement, fixed=fixed)
        except Exception as exc:  # noqa: BLE001 - the constant amplitude calibration stands without it
            logger.warning("difmapy: time-dependent amplitude self-calibration failed ({})", exc)
    unrepeated: list[dict] = []
    if closure is not None:                    # calibrated: the images' model fit may go on from it
        obs.wmodel(closure_model_path(prefix))
        obs._replace_model([{**component, "freepar": MODEL_FREE} for component in obs.model])
        obs.modelfit(verbose=False)
        obs, unrepeated = drop_unrepeated(obs)
        imaging_kwargs["max_components"] = len(obs.model)      # the images add none back
    misfit = model_misfit(obs)
    if misfit is not None:
        logger.info("difmapy: the model of {} misses the calibrated data by {:.1%} of its amplitude", obs.source,
                    misfit)
    obs.auto_mapsize(npix=int(mapsize))
    images = image_all_robust(obs, imagename or prefix, robust_values, **imaging_kwargs)
    if any(shift):
        for info in images.values():
            _record_shift(info["fits"], shift[0], shift[1])
    structure = measure_structure(obs, int(structure_components), images, imaging_kwargs)
    report = {"source": obs.source, "split_ms": str(split_ms), "model": model.get("components", []),
              "search": search, "shift_mas": list(shift),
              "model_rchisq": model.get("rchisq"), "closure_model": closure or {}, "ladder": ladder, "rounds": rounds,
              "phase_table": phase_table.get("path", ""), "amplitude": amplitude, "images": images,
              "accumulated_table": accumulated, "time_amplitude": time_amp,
              "image_model": next(iter(images.values()), {}).get("model", {}),
              "station_gains": {k: float(v) for k, v in obs.station_gains().items()},
              "station_gains_per_if": gains["gain_per_if"], "gains_file": f"{prefix}.gains.json",
              "structure_model": structure, "method": method, "hybrid_mapping": hybrid, "model_misfit": misfit,
              "phase_stability": stability, "unrepeated_components": unrepeated}
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def joint_model(combined_ms: str, prefix: str, *, robust_values=(-2.0, 0.0, 2.0), model_robust: float = 0.0,
                solints: Optional[list[str]] = None, min_improvement: float = 0.002,
                max_bad_fraction: float = 0.25, mapsize: int = IMAGE_PIXELS,
                model_rounds: int = 3, **imaging_kwargs) -> dict:
    """Model a calibrator from the data of several epochs together; write ``<prefix>.mod``.

    ``combined_ms`` is the concatenation of the calibrated per-epoch splits of
    one source, brought to a common flux level. The joint uv coverage is what
    one epoch lacks: structure that no single epoch constrains is fixed here.
    The sequence is the calibrator one (single Gaussian, phase self-cal ladder)
    without amplitude calibration - the stations kept their names but not
    their gains from one epoch to the next - followed by a visibility-domain
    modelfit. Up to ``model_rounds`` cycles alternate the phase ladder with deeper
    Gaussian fitting, so newly constrained structure enters the next solve. The
    default joint component limit is ten, independent of the target's one-component
    policy. Iteration stops when neither phase gains nor component count improve.
    Its parametric components are the joint model; CLEAN is never an automatic fallback.

    Returns a JSON-able report with ``model`` (the ``.mod`` file), ``model_flux``,
    the self-cal ``rounds`` and the ``images`` (one per robust value).
    """
    if int(model_rounds) < 1:
        raise ValueError("model_rounds must be at least one")
    method = str(imaging_kwargs.get("method", "modelfit")).strip().lower()
    if method not in ("modelfit", "clean"):
        raise ValueError(f"unknown imaging method {method!r}")
    options = {"max_components": int(imaging_kwargs.get("max_components", 10)),
               "component_sigma": float(imaging_kwargs.get("component_sigma", 5.0)),
               "component_improvement": float(imaging_kwargs.get("component_improvement", 0.01))}
    obs = load(combined_ms, average_channels=True)
    fit_starting_model(obs)
    ladder = solints or selfcal_ladder(scan_lengths(obs))
    image_model, rounds, history = {}, [], []
    if method == "clean":
        # Hybrid mapping on the epochs together, as each epoch's calibrator session does (:func:`clean_selfcal`).
        obs, clean_rounds, hybrid = clean_selfcal(
            obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
            threshold_sigma=float(imaging_kwargs.get("threshold_sigma", 3.0)),
            window_sigma=float(imaging_kwargs.get("component_sigma", 5.0)),
            gain=float(imaging_kwargs.get("gain", 0.05)), niter=int(imaging_kwargs.get("niter", 4000)))
        rounds.extend(dict(round_, model_round=1) for round_ in clean_rounds)
        history.append({"round": 1, "ncomponents": hybrid["ncomponents"], "rchisq": hybrid["rchisq"],
                        "accepted_phase_steps": sum(bool(r["accepted"]) for r in clean_rounds),
                        "clean_cycles": hybrid["cycles"]})
    for iteration in range(int(model_rounds) if method == "modelfit" else 0):
        before = len(obs.model)
        obs, phase_rounds = phase_selfcal(obs, ladder, min_improvement=min_improvement,
                                          max_bad_fraction=max_bad_fraction)
        rounds.extend(dict(round_, model_round=iteration + 1) for round_ in phase_rounds)
        obs, image_model = fit_image_model(obs, **options)
        accepted = sum(bool(round_["accepted"]) for round_ in phase_rounds)
        history.append({"round": iteration + 1, "ncomponents": len(obs.model),
                        "rchisq": image_model.get("rchisq"), "accepted_phase_steps": accepted})
        logger.info("difmapy joint model round {}: {} component(s), {} accepted phase steps",
                    iteration + 1, len(obs.model), accepted)
        if not accepted and len(obs.model) == before:
            break
    obs.auto_mapsize(npix=int(mapsize))
    # The model image goes last so that its CLEAN components are the ones left in the observation.
    requested = [float(r) for r in robust_values]
    order = [r for r in requested if r != float(model_robust)]
    if float(model_robust) in requested or method == "clean":
        order.append(float(model_robust))
    images = {}
    for robust in order:
        if method == "modelfit":
            obs, images[robust] = modelfit_image(obs, f"{prefix}.robust{robust:g}.fits", robust=robust,
                                                model_report=image_model)
        else:
            options = {key: imaging_kwargs[key] for key in ("niter", "gain", "threshold_sigma") if key in imaging_kwargs}
            obs, images[robust] = clean_image(obs, f"{prefix}.robust{robust:g}.fits", robust=robust, **options)
    model_path = f"{prefix}.mod"
    obs.wmodel(model_path)
    report = {"source": obs.source, "combined_ms": str(combined_ms), "model": model_path,
              "model_flux": float(obs.model_flux), "ladder": ladder, "rounds": rounds,
              "image_model": image_model, "method": method, "model_rounds": len(history),
              "model_iterations": history,
              "images": {robust: images[robust] for robust in sorted(images)}}
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("difmapy joint model of {}: {:.4g} Jy in {} components -> {}", obs.source, report["model_flux"],
                method, Path(model_path).name)
    return report


def scale_model_file(model_path: str, out_path: str, factor: float) -> str:
    """Write a copy of a difmap ``.mod`` file with every component flux multiplied by ``factor``."""
    lines = []
    for line in Path(model_path).read_text().splitlines():
        fields = line.split()
        if not fields or line.lstrip().startswith("!"):
            lines.append(line)
            continue
        # The flux is the first column; a trailing "v" marks it as free in modelfit.
        token = fields[0]
        suffix = "v" if token.endswith("v") else ""
        value = float(token.rstrip("v")) * float(factor)
        lines.append(line.replace(token, f"{value:.9g}{suffix}", 1))
    Path(out_path).write_text("\n".join(lines) + "\n")
    return str(out_path)


def refine_against_model(split_ms: str, parent_ms: str, prefix: str, model_path: str, *,
                         solints: Optional[list[str]] = None, min_improvement: float = 0.002,
                         max_bad_fraction: float = 0.25, amplitude: bool = True, prior_sigma: float = 0.1,
                         outlier_sigma: float = 1.0, model_sigma: Optional[dict] = None,
                         workers: Optional[int] = None) -> dict:
    """Self-calibrate one epoch of a calibrator against a fixed model; write ``<prefix>.G``.

    The model (a ``.mod`` file, e.g. the multi-epoch one of :func:`joint_model`
    scaled to this epoch's flux density) is not touched: only the antenna gains
    move. Phases go down the same accept/revert ladder as the calibrator
    sequence; then Bayesian station/IF amplitude corrections against that same
    fixed parametric model are kept if they improve the fit. The gains
    accumulated here are exported as one CASA table for ``parent_ms``.

    Returns a JSON-able report: ``caltable`` ("" when no step was accepted),
    ``rounds``, ``amplitude`` (the accepted station factors) and the fit
    ``chisq_before`` / ``chisq_after``.
    """
    obs = load(split_ms, average_channels=True)
    obs.clrmod()
    obs.rmodel(str(model_path))
    parametric = bool(obs.model) and all(component.get("type") in ("gauss", "gaussian") or component.get("freepar", 0)
                                        for component in obs.model)
    model_policy = {"method": "modelfit" if parametric else "unverified", "revision": MODELFIT_REVISION}
    start = float(obs.moddif()["chisq"])
    snapshot = obs.gain_snapshot()
    ladder = solints or selfcal_ladder(scan_lengths(obs))
    obs, rounds = phase_selfcal(obs, ladder, min_improvement=min_improvement, max_bad_fraction=max_bad_fraction,
                                refit=False)
    gains: dict = {}
    amplitude_files: dict = {}
    if amplitude:
        trial = obs.copy()
        trial._replace_model([{**component, "freepar": 0} for component in trial.model])
        before = float(trial.moddif()["chisq"])
        result = trial.gscale(bayes=True, models=("current",), prior_sigma=prior_sigma, outlier_sigma=outlier_sigma,
                              model_sigma=model_sigma, workers=workers, nloop=0, apply=True,
                              prefix=f"{prefix}.amp", outformat="CASA", ms=str(parent_ms), plot=False, quiet=False,
                              verbose=False)
        amplitude_files = dict(getattr(result, "files", {}) or {})
        after = float(trial.moddif()["chisq"])
        accepted = math.isfinite(after) and before > 0 and (before - after) / before >= min_improvement
        logger.info("difmapy Bayesian amplitudes against the joint model: chisq {:.4g} -> {:.4g} -> {}", before, after,
                    "accepted" if accepted else "rejected")
        if accepted:
            obs = trial
            gains = {row["station"]: float(row["correction"]) for row in result.station_table()
                     if row.get("has_data") and math.isfinite(float(row.get("correction", math.nan)))}
            # As in calibrate_source: once the amplitudes are levelled the phase ladder runs again.
            obs, retry = phase_selfcal(obs, ladder, min_improvement=min_improvement,
                                       max_bad_fraction=max_bad_fraction, refit=False)
            rounds += [dict(r, stage="after amplitude") for r in retry]
    table = ""
    if gains or any(r["accepted"] for r in rounds):
        info = obs.savecaltable(f"{prefix}", outformat="CASA", ms=str(parent_ms), since=snapshot, quiet=False,
                                verbose=False)
        table = str(info.get("path", f"{prefix}"))
    report = {"source": obs.source, "split_ms": str(split_ms), "model": str(model_path), "caltable": table,
              "ladder": ladder, "rounds": rounds, "amplitude": gains, "amplitude_files": amplitude_files,
              "model_policy": model_policy, "chisq_before": start, "chisq_after": float(obs.moddif()["chisq"])}
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def find_peak(obs, *, fov_mas: float = 1000.0, threshold_sigma: float = 8.0, fits_path: str = "") -> dict:
    """Search a wide dirty map (no CLEAN) for the brightest point and judge its significance.

    The map is naturally weighted for sensitivity and twice ``fov_mas`` wide,
    because only the inner half of a difmapy map along each axis is valid. The
    noise is the sigma-clipped rms left after removing the dirty beam scaled to
    the peak: in a dirty map the sidelobes of a real source would otherwise
    pass for noise and hide the very detection being tested.

    The map size and weighting of ``obs`` are changed; callers set them again.

    Parameters
    ----------
    fov_mas : float
        Width of the searched field in mas.
    threshold_sigma : float
        Peak-to-noise ratio above which the peak counts as a detection.
    fits_path : str
        Write the dirty map here when given.

    Returns
    -------
    dict
        ``x, y`` (mas east / north of the phase centre), ``peak`` (Jy/beam),
        ``rms``, ``snr``, ``detected``, ``fov_mas``, ``cell_mas``, ``npix``, ``fits``.
    """
    cell = obs.estimated_resolution() / SEARCH_OVERSAMPLE
    npix = int(math.ceil(2.0 * float(fov_mas) / cell / 64.0)) * 64
    if npix > SEARCH_MAX_PIXELS:
        npix, cell = SEARCH_MAX_PIXELS, 2.0 * float(fov_mas) / SEARCH_MAX_PIXELS
    obs.clrmod()
    obs.uvweight(robust=2.0)
    obs.mapsize(npix, cell)
    obs.invert(verbose=False)
    (x, y), peak = obs.peak_offset()
    dirty, beam = np.asarray(obs.dmap), np.asarray(obs.dbeam)
    iy, ix = int(round(y / cell)) + npix // 2, int(round(x / cell)) + npix // 2
    by, bx = np.unravel_index(int(np.argmax(beam)), beam.shape)
    residual = dirty - peak * np.roll(beam, (iy - by, ix - bx), axis=(0, 1))
    rms = float(obs.noise_stats(image=residual[obs.valid_slice]).get("rms", 0.0))
    snr = peak / rms if rms > 0 else 0.0
    if fits_path:
        obs.wdmap(str(fits_path), overwrite=True)
    result = {"x": float(x), "y": float(y), "peak": float(peak), "rms": rms, "snr": float(snr),
              "detected": bool(snr >= threshold_sigma), "fov_mas": float(fov_mas), "cell_mas": float(cell),
              "npix": npix, "fits": str(fits_path)}
    logger.info("difmapy search: {:.0f} mas field ({} px of {:.2f} mas): peak {:.4g} Jy/beam at ({:+.1f}, {:+.1f}) mas, "
                "rms {:.3g}, {:.1f} sigma -> {}", fov_mas, npix, cell, peak, x, y, rms, snr,
                "detected" if result["detected"] else f"below {threshold_sigma:g} sigma")
    return result


def _record_shift(fits_path: str, east_mas: float, north_mas: float) -> None:
    """Note in a FITS image's history that its phase centre was moved by (``east_mas``, ``north_mas``).

    The coordinates are left alone: difmapy (since 45b5690) writes the original phase centre as CRVAL and puts
    CRPIX on it wherever ``shift`` moved it, so the header is already right. Moving CRVAL as well, as was done
    for the older difmapy that left CRPIX at the map centre, counted the shift twice: the re-centred target
    of V589C and of the V589 combined image came out labelled twice as far from the phase centre (2026-11-13).
    """
    from astropy.io import fits
    with fits.open(str(fits_path), mode="update") as hdul:
        hdul[0].header["HISTORY"] = (f"vlbipy: phase centre moved {east_mas:+.3f} mas east, {north_mas:+.3f} mas "
                                     f"north (CRPIX marks the original one)")
        hdul.flush()


def locate_source(obs, imagename: str, *, search_fov_mas: float = 1000.0, search_sigma: float = 8.0,
                  recentre_min_beams: float = 10.0, robust: float = 0.0) -> tuple[dict, tuple[float, float]]:
    """Find the source in a wide dirty map and re-centre on it only when it is far from the phase centre.

    The phase centre moves onto the peak when the peak is above ``search_sigma``
    *and* further than ``recentre_min_beams`` synthesized beams (major axis of the
    search map) from the centre. Closer than that the regular map already contains
    the source, and an undetected source keeps the original centre. The map size
    and weighting are put back (``auto_mapsize``, Briggs ``robust``) afterwards.

    Returns
    -------
    (search, shift)
        The :func:`find_peak` report, extended with ``beam_mas``, ``offset_mas``,
        ``offset_beams`` and ``recentred``; and the applied (east, north) shift in
        mas, ``(0, 0)`` when nothing moved. ``({}, (0, 0))`` when the search is off.
    """
    if not search_fov_mas or search_fov_mas <= 0:
        return {}, (0.0, 0.0)
    search = find_peak(obs, fov_mas=float(search_fov_mas), threshold_sigma=float(search_sigma),
                       fits_path="")     # the dirty search map is not kept on disk
    beam = float(max(obs.estimated_beam[:2]))
    offset = math.hypot(search["x"], search["y"])
    beams = offset / beam if beam > 0 else 0.0
    recentre = bool(search["detected"] and beams > recentre_min_beams)
    search.update(beam_mas=beam, offset_mas=offset, offset_beams=beams, recentred=recentre)
    shift = (search["x"], search["y"]) if recentre else (0.0, 0.0)
    if recentre:
        obs.shift(-shift[0], -shift[1])     # the map contents move with the shift: this centres the peak
        logger.info("difmapy: {} re-centred on the peak, {:+.1f} mas east, {:+.1f} mas north ({:.0f} beams of {:.2f} mas "
                    "from the phase centre)", obs.source, shift[0], shift[1], beams, beam)
    elif search["detected"]:
        logger.info("difmapy: {} is {:.1f} mas ({:.1f} beams of {:.2f} mas) from the phase centre, within {:g} beams; "
                    "keeping the original phase centre", obs.source, offset, beams, beam, recentre_min_beams)
    else:
        logger.info("difmapy: {} has no peak above the detection limit in the search map; keeping the original phase "
                    "centre", obs.source)
    obs.auto_mapsize()
    obs.uvweight(robust=float(robust))
    return search, shift


def image_source(split_ms: str, imagename: str, *, robust_values=(-2.0, 0.0, 2.0), search_fov_mas: float = 0.0,
                 search_sigma: float = 8.0, recentre_min_beams: float = 10.0, average_channels: bool = True,
                 mapsize: int = IMAGE_PIXELS, start_model: str = "", **imaging_kwargs) -> dict:
    """Fit one Gaussian to an already-calibrated target/check source first, without self-calibration or CLEAN fallback.

    ``start_model``: a ``.mod`` file to try as the start of the model fit as well; the better fit is imaged.

    ``average_channels`` (default on) collapses every IF to one channel while loading, as the
    self-calibration path does: visibility fitting then works on a fraction of the visibilities. The price is
    bandwidth smearing of emission far from the phase centre, which is small inside the ~1 arcsec the
    source search covers; turn it off (``[imaging].average_channels = false``) for wider fields.
    The images are made on a map ``mapsize`` pixels wide (``[imaging].mapsize``), of which the FITS
    file keeps the valid inner half.

    With ``search_fov_mas`` > 0 the source is first located (:func:`locate_source`;
    the dirty search map is not written to disk) and the phase centre moved
    onto it when it lies far outside the regular map. The report carries the
    search under ``"search"`` and the applied ``"shift_mas"`` (east, north).
    """
    obs = load(split_ms, average_channels=average_channels)
    search, shift = locate_source(obs, imagename, search_fov_mas=search_fov_mas, search_sigma=search_sigma,
                                  recentre_min_beams=recentre_min_beams)
    if str(imaging_kwargs.get("method", "modelfit")).strip().lower() == "modelfit":
        if start_model and not any(shift) and Path(start_model).is_file():
            obs = _better_start(obs, start_model, {k: imaging_kwargs[k] for k in ("max_components", "component_sigma",
                                                                                 "component_improvement") if k in imaging_kwargs})
            obs, _ = drop_unrepeated(obs)
            imaging_kwargs["max_components"] = len(obs.model)
        else:
            fit_starting_model(obs)
    obs.auto_mapsize(npix=int(mapsize))
    images = image_all_robust(obs, imagename, robust_values, **imaging_kwargs)
    if any(shift):
        for info in images.values():
            _record_shift(info["fits"], shift[0], shift[1])
    return {"source": obs.source, "split_ms": str(split_ms), "images": images, "search": search,
            "image_model": next(iter(images.values()), {}).get("model", {}), "shift_mas": list(shift)}


#: Revision tag recorded in the image report with the modelfit settings (bump when the defaults change).
MODELFIT_REVISION = 5
#: Revision of the CLEAN imaging: 2 is the windowed CLEAN of :func:`windowed_clean` (1, unrecorded: unwindowed).
CLEAN_REVISION = 2

#: Most Gaussians a source's model takes by default (``[imaging].max_components``, ``[selfcal].model_components``).
#: Each one past the first is kept only when the data ask for it (:func:`fit_image_model`): a residual peak of
#: ``component_sigma`` times the rms and a reduced chi-squared ``component_improvement`` lower. One Gaussian left
#: the structure of V589's phase calibrators (J1346-6024: emission 50-60 mas south-west, reduced chi-squared
#: 24-237; J1355-6326: a halo the long baselines see 6-20x above the model) in residual sidelobes and rings.
DEFAULT_MAX_COMPONENTS = 5
#: Peak memory of one imaging job per map pixel: 3.5 GB measured for an 8192-pixel map (the map, its beam and
#: the FFT grid, plus the double-precision copies the noise statistics make).
IMAGE_BYTES_PER_PIXEL = 52
#: Share of the free memory the imaging jobs running together may take.
IMAGE_MEMORY_FRACTION = 0.6


def imaging_settings(img_cfg: dict, role: str = "target") -> dict:
    """The difmapy imaging keywords of an ``[imaging]`` table: the ``method`` and its limits.

    ``role`` "calibrator" (the sources self-calibrated - fringe finders, phase-reference sources - and their joint
    models) takes ``[imaging].calibrator_method`` when it is set: ``"clean"`` self-calibrates and images them by
    hybrid mapping (:func:`clean_selfcal`) while the targets and check sources keep ``method``.
    """
    method = str(img_cfg.get("method", "modelfit")).strip().lower()
    if role == "calibrator":
        method = str(img_cfg.get("calibrator_method") or method).strip().lower()
    return {"method": method,
            "niter": int(img_cfg.get("niter", 4000)), "gain": float(img_cfg.get("clean_gain", 0.05)),
            "threshold_sigma": float(img_cfg.get("threshold_sigma", 3.0)),
            "max_components": int(img_cfg.get("max_components", DEFAULT_MAX_COMPONENTS)),
            "component_sigma": float(img_cfg.get("component_sigma", 5.0)),
            "component_improvement": float(img_cfg.get("component_improvement", 0.01))}


def source_imaging_settings(img_cfg: dict, calibrators, source: str) -> dict:
    """:func:`imaging_settings` of ``source``: the calibrator role when it is one of ``calibrators``."""
    return imaging_settings(img_cfg, "calibrator" if source in set(calibrators) else "target")


def method_keywords(settings: dict) -> dict:
    """What makes images with ``settings`` what they are: the keywords of :func:`imaging_settings` its method
    takes (all of them for modelfit, with :data:`MODELFIT_REVISION`)."""
    if settings.get("method", "modelfit") == "clean":
        # component_sigma opens the CLEAN windows (:func:`windowed_clean`); revision 2: windowed CLEAN.
        return {**{key: settings[key] for key in ("method", "niter", "gain", "threshold_sigma", "component_sigma")
                   if key in settings}, "revision": CLEAN_REVISION}
    return {**settings, "revision": MODELFIT_REVISION}


def image_in_worker(*, log: dict, **kwargs) -> dict:
    """The job run by each subprocess of :func:`run_image_jobs` (the module ``__main__``):
    :func:`image_source`, logging to the parent's run log."""
    from ..logging_utils import attach_logging
    attach_logging(log)
    return image_source(**kwargs)


def _image_subprocess(spec_path: str, result_path: str, threads: int) -> subprocess.Popen:
    """Start one ``image_in_worker`` subprocess (``threads`` CPUs for its numerics) on the spec file."""
    env = dict(os.environ)
    # The shared worker pool pins these to 1, which is what made difmapy crawl: its clean/bayes work is
    # threaded through BLAS, FFTW and ThreadPoolExecutors. Here each concurrent image gets its share.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS",
                 "VLBIPY_FFT_WORKERS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(threads)
    return subprocess.Popen([sys.executable, "-m", "vlbipy.backends.difmap", spec_path, result_path],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def run_image_jobs(jobs: list[dict], *, max_workers: Optional[int] = None) -> list:
    """Run :func:`image_source` for every job (its keyword arguments), several at once in subprocesses.

    As many at a time as there are CPUs and as fit together in :data:`IMAGE_MEMORY_FRACTION` of the
    free memory (:data:`IMAGE_BYTES_PER_PIXEL` per map pixel), at most ``max_workers``; each running
    job gets all usable CPUs for its numerical work. These do not go through the
    worker pool: its processes pin the numerical libraries to one thread, which difmapy needs.
    One job, or room for only one, runs here.

    Returns
    -------
    list
        One entry per job, in order: its report, or the exception it raised (a failed image must not
        lose the others).
    """
    import pickle
    import tempfile

    from ..logging_utils import logging_setup
    from ..resources import available_memory, usable_cpus
    if not jobs:
        return []
    per_job = IMAGE_BYTES_PER_PIXEL * max(int(job.get("mapsize", IMAGE_PIXELS)) for job in jobs) ** 2
    free = available_memory()
    fit = max(1, int(free * IMAGE_MEMORY_FRACTION // per_job)) if free is not None else len(jobs)
    workers = max(1, min(len(jobs), usable_cpus(), fit, int(max_workers) if max_workers else len(jobs)))
    if workers > 1:
        threads = usable_cpus()
        logger.info("difmapy: imaging {} source(s), {} at a time, {} thread(s) each ({:.1f} GB each, {} free)",
                    len(jobs), workers, threads, per_job / 1e9,
                    f"{free / 1e9:.1f} GB" if free is not None else "unknown")
        log = logging_setup()
        results: list = [None] * len(jobs)
        for first in range(0, len(jobs), workers):
            running = []
            for index, job in enumerate(jobs[first:first + workers], start=first):
                spec = tempfile.NamedTemporaryFile("wb", prefix="vlbipy_img_", suffix=".pickle", delete=False)
                pickle.dump(dict(job, log=log), spec)
                spec.close()
                result_path = spec.name + ".result"
                running.append((index, spec.name, result_path,
                                _image_subprocess(spec.name, result_path, threads)))
            for index, spec_path, result_path, proc in running:
                _, stderr = proc.communicate()
                try:
                    with open(result_path, "rb") as handle:
                        results[index] = pickle.load(handle)
                except OSError:
                    errors = stderr.decode(errors="replace").strip().splitlines() if stderr else []
                    results[index] = RuntimeError(f"imaging subprocess failed "
                                                  f"({errors[-1] if errors else f'exit status {proc.returncode}'})")
                for path in (spec_path, result_path):
                    os.unlink(path) if os.path.exists(path) else None
        return results
    results = []
    for job in jobs:
        try:
            results.append(image_source(**job))
        except Exception as exc:  # noqa: BLE001 - reported per source by the caller
            results.append(exc)
    return results


if __name__ == "__main__":
    # The one-image runner of :func:`run_image_jobs`: a clean process whose numerical libraries get a
    # fair thread share, unlike the worker pool that pins them to one thread.
    import pickle

    spec = pickle.load(open(sys.argv[1], "rb"))
    result = image_in_worker(**spec)
    with open(sys.argv[2], "wb") as handle:
        pickle.dump(result, handle)
