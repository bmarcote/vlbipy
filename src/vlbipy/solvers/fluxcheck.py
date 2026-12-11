"""How well a flux calibrator's calibrated amplitudes match its model, per antenna, subband and hand.

The e-MERLIN flux scale (:meth:`vlbipy.namespaces.CalibrateNamespace.emerlin_scale`) puts the e-MERLIN antennas on
the absolute scale of a modelled calibrator (3C286). This module checks the result where it matters: the calibrated
visibilities of the calibrator (CORRECTED_DATA, computed on the fly when the calibration is deferred) on the
baselines among those antennas, against the model predicted at each row and channel
(:func:`vlbipy.solvers.setjy.predict`, scaled to the catalogue spectrum). The amplitude ratio of a baseline is
``sum |V| |M| / sum |M|^2`` over its unflagged cells - phase-blind, so a residual phase error does not read as a flux
error - and the antenna ratios follow from ``log r_ij = x_i + x_j`` by least squares, per subband and hand.
"""
from __future__ import annotations

import time as _time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from .applycal import read_view_runs
from .corrected import view as corrected_view
from .msio import open_table, read_layout, read_setup, run_specs, select_runs, split_rows, table_engine
from .setjy import _corr_parallel, model_components, predict, spectral_scale

logger = get_logger()

#: Rows read at a time.
CHECK_ROWS = 20000


def antenna_ratios(baselines: dict[tuple[int, int], tuple[float, float]]) -> dict[int, float]:
    """Antenna amplitude ratios from baseline ones: ``{(i, j): (ratio, weight)}`` -> ``{i: ratio}``.

    Solves ``log r_ij = x_i + x_j`` by weighted least squares. Needs a baseline graph with an odd cycle (three
    antennas in a triangle at least); otherwise the split between two antennas is not determined and nothing is
    returned.
    """
    pairs = [(i, j, r, w) for (i, j), (r, w) in baselines.items() if r > 0 and np.isfinite(r) and w > 0]
    antennas = sorted({i for i, *_ in pairs} | {j for _, j, *_ in pairs})
    if len(antennas) < 3:
        return {}
    index = {a: k for k, a in enumerate(antennas)}
    design = np.zeros((len(pairs), len(antennas)))
    target = np.zeros(len(pairs))
    weight = np.zeros(len(pairs))
    for row, (i, j, r, w) in enumerate(pairs):
        design[row, index[i]] = design[row, index[j]] = 1.0
        target[row], weight[row] = np.log(r), np.sqrt(w)
    if np.linalg.matrix_rank(design) < len(antennas):
        return {}
    solution, *_ = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)
    return {a: float(np.exp(solution[index[a]])) for a in antennas}


def model_check(ms, field: str, antennas: list[str], image, *, standard: bool = True,
                engine: Optional[str] = None, max_rows: int = CHECK_ROWS) -> dict:
    """Calibrated amplitude over model amplitude of ``field`` on the baselines among ``antennas``.

    Returns
    -------
    dict
        ``field``, ``antennas`` (the names checked), ``spws`` (subband -> hand label -> ``antennas`` {name: ratio},
        ``baselines`` {"A-B": ratio}, ``median`` (of the baselines)), ``rows`` (rows used) and ``seconds``.
        A ratio of 1 is a perfect match; 1.05 means the calibrated data are 5% above the model.
    """
    started = _time.perf_counter()
    ms = str(ms)
    engine = engine or table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    if field not in setup["field_names"]:
        raise ValueError(f"{Path(ms).name} has no field {field!r}")
    field_id = setup["field_names"].index(field)
    names = list(setup["antenna_names"])
    wanted = {name.lower() for name in antennas}
    ids = np.array([k for k, name in enumerate(names) if name.lower() in wanted], dtype=np.int64)
    flux, l, m, _ = model_components(image)
    ncorr = int(setup["ncorr"])
    corr_types = setup.get("corr_types") or _corr_types(ms, engine)
    hands = np.flatnonzero(_corr_parallel(corr_types, ncorr))
    labels = _hand_labels(corr_types, hands)
    view = corrected_view(ms, "CORRECTED_DATA", {field_id}, setup=setup, columns=layout["columns"])
    # (spw, hand, a1, a2) -> [sum |V||M|, sum |M|^2, cells]
    sums: dict[tuple[int, int, int, int], np.ndarray] = {}
    rows_used = 0
    selected = select_runs(layout, fields={field_id})
    for chunk in split_rows(run_specs(layout, selected), max_rows):
        block = read_view_runs(chunk, ["CORRECTED_DATA", "FLAG", "UVW", "ANTENNA1", "ANTENNA2"], engine=engine,
                               view=view)
        if not block:
            continue
        a1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
        a2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
        keep = np.isin(a1, ids) & np.isin(a2, ids) & (a1 != a2)
        if not keep.any():
            continue
        ddid = np.asarray(block["DATA_DESC_ID"], dtype=np.int64)
        uvw = np.asarray(block["UVW"], dtype=np.float64)
        data = np.asarray(block["CORRECTED_DATA"])
        flags = np.asarray(block["FLAG"], dtype=bool)
        for desc in np.unique(ddid[keep]):
            rows = np.flatnonzero(keep & (ddid == desc))
            spw = int(setup["ddid_to_spw"][int(desc)])
            freqs = np.asarray(setup["chan_freq"][spw], dtype=np.float64)
            amp_model = np.abs(predict(uvw[rows], freqs, flux, l, m,
                                       scale=spectral_scale(freqs, flux, field, standard=standard)))
            keys = a1[rows] * len(names) + a2[rows]
            unique, inverse = np.unique(keys, return_inverse=True)
            for hand in hands:
                values = data[rows, :, hand]
                good = ~flags[rows, :, hand] & np.isfinite(values) & (amp_model > 0)
                cross = np.where(good, np.abs(values) * amp_model, 0.0).sum(axis=1)
                power = np.where(good, amp_model ** 2, 0.0).sum(axis=1)
                cells = good.sum(axis=1).astype(np.float64)
                per = [np.bincount(inverse, weights=w, minlength=unique.size) for w in (cross, power, cells)]
                for k, key in enumerate(unique):
                    if per[2][k] <= 0:
                        continue
                    slot = (spw, int(hand), int(key) // len(names), int(key) % len(names))
                    sums[slot] = sums.get(slot, np.zeros(3)) + np.array([per[0][k], per[1][k], per[2][k]])
            rows_used += rows.size
    report: dict = {"field": field, "antennas": [names[k] for k in ids], "spws": {}, "rows": int(rows_used)}
    for spw in sorted({key[0] for key in sums}):
        for hand in hands:
            baselines = {(i, j): (float(v[0] / v[1]), float(v[2])) for (s, h, i, j), v in sums.items()
                         if s == spw and h == hand and v[1] > 0}
            if not baselines:
                continue
            ratios = antenna_ratios(baselines)
            report["spws"].setdefault(str(spw), {})[labels[int(hand)]] = {
                "antennas": {names[a]: r for a, r in sorted(ratios.items())},
                "baselines": {f"{names[i]}-{names[j]}": r for (i, j), (r, _) in sorted(baselines.items())},
                "median": float(np.median([r for r, _ in baselines.values()])),
            }
    report["seconds"] = _time.perf_counter() - started
    return report


def _corr_types(ms, engine: str) -> list[int]:
    """CORR_TYPE of the first POLARIZATION row (casacore Stokes codes); empty when it cannot be read."""
    try:
        handle = open_table(str(Path(ms) / "POLARIZATION"), engine=engine)
        try:
            return [int(code) for code in np.ravel(np.asarray(handle.getcol("CORR_TYPE", start=0, nrow=1)))]
        finally:
            handle.close()
    except Exception:  # noqa: BLE001 - the hands are then labelled by their slot
        return []


def _hand_labels(corr_types, hands) -> dict[int, str]:
    """Label (RR, LL, XX, YY) of each parallel-hand correlation slot."""
    codes = {5: "RR", 8: "LL", 9: "XX", 12: "YY", 1: "I"}
    types = list(corr_types or [])
    return {int(h): codes.get(int(types[h]), f"corr{int(h)}") if h < len(types) else f"corr{int(h)}" for h in hands}


def worst(report: dict) -> tuple[str, str, str, float]:
    """The antenna ratio furthest from 1 in a :func:`model_check` report: (antenna, subband, hand, ratio)."""
    found = ("", "", "", 1.0)
    for spw, per_hand in report.get("spws", {}).items():
        for hand, entry in per_hand.items():
            for name, ratio in entry.get("antennas", {}).items():
                if abs(np.log(ratio)) > abs(np.log(found[3])):
                    found = (name, spw, hand, float(ratio))
    return found


def coverage(ms, field: str, antennas: list[str], *, engine: Optional[str] = None,
             max_rows: int = CHECK_ROWS) -> dict:
    """Unflagged cells (row x channel x correlation) of ``field`` on the baselines among ``antennas``, as the
    flags stand: ``{"antennas": {name: cells}, "spws": {spw: cells}, "total": cells}``. Whether the flux scale of
    those antennas can be solved on ``field`` at all, asked before solving it (once every visibility of 3C286
    had been flagged, and the solve left a table of unit gains that self-calibration then held)."""
    ms = str(ms)
    engine = engine or table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    names = list(setup["antenna_names"])
    out: dict = {"antennas": {}, "spws": {}, "total": 0}
    if field not in setup["field_names"]:
        return out
    field_id = setup["field_names"].index(field)
    wanted = {name.lower() for name in antennas}
    ids = np.array([k for k, name in enumerate(names) if name.lower() in wanted], dtype=np.int64)
    per_antenna = np.zeros(len(names), dtype=np.int64)
    for chunk in split_rows(run_specs(layout, select_runs(layout, fields={field_id})), max_rows):
        block = read_view_runs(chunk, ["FLAG", "ANTENNA1", "ANTENNA2"], engine=engine)
        if not block:
            continue
        a1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
        a2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
        keep = np.isin(a1, ids) & np.isin(a2, ids) & (a1 != a2)
        if not keep.any():
            continue
        flags = np.asarray(block["FLAG"], dtype=bool)[keep]
        good = (~flags).reshape(flags.shape[0], -1).sum(axis=1)
        np.add.at(per_antenna, a1[keep], good)
        np.add.at(per_antenna, a2[keep], good)
        spws = np.asarray(setup["ddid_to_spw"])[np.asarray(block["DATA_DESC_ID"], dtype=np.int64)[keep]]
        for spw in np.unique(spws):
            out["spws"][int(spw)] = out["spws"].get(int(spw), 0) + int(good[spws == spw].sum())
        out["total"] += int(good.sum())
    out["antennas"] = {names[k]: int(per_antenna[k]) for k in ids}
    return out


#: Mean over standard deviation of the amplitude of complex Gaussian noise (Rayleigh): sqrt(pi / (4 - pi)).
RAYLEIGH_RATIO = float(np.sqrt(np.pi / (4.0 - np.pi)))


#: Where the delay spectrum of correlator noise can peak, over its mean (``1 + 2 sum |rho_k|``: correlated neighbouring
#: channels, rho1 ~ 0.5, give ~2; taken generously, since the raw data's correlation is not measured here).
NOISE_SPECTRUM_SHAPE = 2.5
#: A bin's delay-spectrum peak counts as noise below ``NOISE_SPECTRUM_SHAPE * (1 + NOISE_PEAK_MARGIN / sqrt(rows))``
#: times its mean (one row: what noise exceeds in ~1% of bins; many rows: closer to the shape).
NOISE_PEAK_MARGIN = 5.0


def _delay_power(data: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """``|FFT|^2`` across the channels (zero-padded twice) of every row and hand: ``(nrow, 2 nchan, nhand)``."""
    nchan = data.shape[1]
    spectrum = np.fft.fft(np.where(flags | ~np.isfinite(data), 0, data).astype(np.complex64), n=2 * nchan, axis=1)
    return (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)


def no_signal_stretches(ms, field: str, antennas: list[str], *, spws: Optional[list[int]] = None,
                        bin_seconds: float = 10.0, noise_level: float = 2.5, signal_level: float = 5.0,
                        coherent_signal: float = 2.0, engine: Optional[str] = None,
                        max_rows: int = CHECK_ROWS) -> dict:
    """The stretches of ``field`` on the baselines among ``antennas`` that carry nothing but noise.

    Stations without a slew log (the e-MERLIN outstations) leave their off-source time unflagged, and on a flux
    calibrator that no fringe solution of its own has flattened a channel-averaged amplitude cannot tell that
    from a residual delay. Per baseline, subband, hand and channel, over the integrations of ``bin_seconds``, the
    raw amplitude's mean over its standard deviation is blind to phase and to the correlator's channel
    response: ``sqrt(pi / (4 - pi)) = 1.91`` for noise (Rayleigh), the SNR of one sample for a source. Its
    median over the channels and hands is the bin's amplitude ratio. That cannot tell noise from a source of SNR
    ~2 per sample (an antenna whose correlated amplitude is several times low: 2.5-2.9 on source, 1.9 off), so the
    bin is also judged coherently across the channels: the delay spectrum (``|FFT|^2`` across the channels of
    every row, summed over the bin's rows) peaks at the source's delay, whatever it is, up to the number of
    channels times its mean, while noise stays near :data:`NOISE_SPECTRUM_SHAPE`; the bin's coherent score is its
    peak over ``NOISE_SPECTRUM_SHAPE * (1 + NOISE_PEAK_MARGIN / sqrt(rows))`` times the mean, the larger of the
    two hands (1 is the most noise reaches; seen: noise 0.4-0.9, a source of SNR 2 per sample 3-6, the ceiling
    for 64 channels ~8). A bin is noise when both say so: an amplitude ratio below
    ``noise_level`` and a coherent score below 1. Only a baseline that elsewhere shows a source is judged: its
    amplitude ratio reaches ``signal_level`` or its coherent score ``coherent_signal`` (90th percentiles), so a
    baseline without any signal throughout is never flagged. ``spws`` limits the read to the subbands that have
    data on those baselines.

    Returns
    -------
    dict
        ``commands`` (flagdata list lines), ``baselines`` ({"A-B": seconds flagged}), ``antennas`` ({name: the
        longest stretch on any of its baselines, seconds}), ``judged`` (baseline-subbands measured), ``seconds``.
    """
    from ..tools import mjdsec2datetime
    started = _time.perf_counter()
    ms = str(ms)
    engine = engine or table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    out: dict = {"commands": [], "baselines": {}, "antennas": {}, "judged": 0, "seconds": 0.0}
    if field not in setup["field_names"]:
        return out
    field_id = setup["field_names"].index(field)
    names = list(setup["antenna_names"])
    wanted = {name.lower() for name in antennas}
    ids = np.array([k for k, name in enumerate(names) if name.lower() in wanted], dtype=np.int64)
    ncorr = int(setup["ncorr"])
    corr_types = setup.get("corr_types") or _corr_types(ms, engine)
    hands = np.flatnonzero(_corr_parallel(corr_types, ncorr))
    ddids = None if spws is None else {d for d, s in enumerate(setup["ddid_to_spw"]) if int(s) in set(spws)}
    parts: dict[str, list] = {"key": [], "time": [], "interval": [], "amp": [], "power": []}
    for chunk in split_rows(run_specs(layout, select_runs(layout, fields={field_id}, ddids=ddids)), max_rows):
        block = read_view_runs(chunk, ["DATA", "FLAG", "TIME", "INTERVAL", "ANTENNA1", "ANTENNA2"], engine=engine)
        if not block:
            continue
        a1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
        a2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
        keep = np.isin(a1, ids) & np.isin(a2, ids) & (a1 != a2)
        if not keep.any():
            continue
        data = np.asarray(block["DATA"])[keep][:, :, hands]
        flags = np.asarray(block["FLAG"], dtype=bool)[keep][:, :, hands]
        spw = np.asarray(setup["ddid_to_spw"])[np.asarray(block["DATA_DESC_ID"], dtype=np.int64)[keep]]
        parts["key"].append(np.column_stack([a1[keep], a2[keep], spw]))
        parts["time"].append(np.asarray(block["TIME"], dtype=np.float64)[keep])
        parts["interval"].append(np.asarray(block["INTERVAL"], dtype=np.float64)[keep])
        parts["amp"].append(np.where(flags | ~np.isfinite(data), np.nan, np.abs(data)).astype(np.float32))
        parts["power"].append(_delay_power(data, flags))
    if not parts["key"]:
        out["seconds"] = _time.perf_counter() - started
        return out
    keys, time, interval = (np.concatenate(parts[k]) for k in ("key", "time", "interval"))
    amp = np.concatenate(parts["amp"])
    power = np.concatenate(parts["power"])
    origin = float(time.min())
    step = float(np.median(interval)) if interval.size else 1.0
    width = max(float(bin_seconds), 5.0 * step)

    def when(seconds: float) -> str:
        return mjdsec2datetime(float(seconds)).strftime("%Y/%m/%d/%H:%M:%S.%f")[:-4]

    longest: dict[str, float] = {}
    for key in np.unique(keys, axis=0):
        i, j, s = (int(v) for v in key)
        sel = np.flatnonzero((keys == key).all(axis=1))
        bins = np.floor((time[sel] - origin) / width).astype(np.int64)
        unique, inverse = np.unique(bins, return_inverse=True)
        ratio = np.full(unique.size, np.nan)
        score = np.full(unique.size, np.nan)
        for k in range(unique.size):
            members = sel[inverse == k]
            values = amp[members]                                   # (n_time, nchan, nhand)
            if values.shape[0] < 3:
                continue
            with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                count = np.isfinite(values).sum(axis=0)
                mean = np.nanmean(values, axis=0)
                spread = np.nanstd(values, axis=0, ddof=1)
                cell = np.where((count >= 3) & (spread > 0), mean / spread, np.nan)
                ratio[k] = np.nanmedian(cell) if np.isfinite(cell).any() else np.nan
                rows = np.isfinite(values).any(axis=1).sum(axis=0)    # (nhand,)
                summed = power[members].sum(axis=0, dtype=np.float64)  # (nfft, nhand)
                level = summed.mean(axis=0)
                ceiling = NOISE_SPECTRUM_SHAPE * (1.0 + NOISE_PEAK_MARGIN / np.sqrt(np.maximum(rows, 1)))
                hands = np.where((rows > 0) & (level > 0), summed.max(axis=0) / (ceiling * level), np.nan)
                score[k] = np.nanmax(hands) if np.isfinite(hands).any() else np.nan
        judged = np.isfinite(ratio)
        if judged.sum() < 2:
            continue
        out["judged"] += 1
        coherent = np.isfinite(score) & judged
        if np.percentile(ratio[judged], 90) < signal_level and \
                not (coherent.any() and np.percentile(score[coherent], 90) >= coherent_signal):
            continue
        quiet = judged & (ratio < noise_level) & ~(score >= 1.0)
        label = f"{names[i]}-{names[j]}"
        k = 0
        while k < unique.size:
            if not quiet[k]:
                k += 1
                continue
            end = k
            while end + 1 < unique.size and quiet[end + 1] and unique[end + 1] == unique[end] + 1:
                end += 1
            members = sel[(inverse >= k) & (inverse <= end)]
            half = 0.5 * float(np.median(interval[members]))
            first, last = float(time[members].min()) - half, float(time[members].max()) + half
            out["commands"].append(f"field='{field}' antenna='{names[i]}&{names[j]}' spw='{s}' "
                                   f"timerange='{when(first)}~{when(last)}'")
            out["baselines"][label] = out["baselines"].get(label, 0.0) + (last - first)
            for name in (names[i], names[j]):
                longest[name] = max(longest.get(name, 0.0), last - first)
            k = end + 1
    out["antennas"] = longest
    out["seconds"] = _time.perf_counter() - started
    return out


def model_plot(ms, field: str, antennas: list[str], image, path, *, title: str = "", standard: bool = True,
               engine: Optional[str] = None, max_rows: int = CHECK_ROWS) -> Optional[Path]:
    """Plot the calibrated visibilities of ``field`` on the baselines among ``antennas`` against its model.

    One row per baseline: amplitude and phase against time (each integration averaged over the channels of a
    subband) and against frequency (each channel averaged over the observation), both hands, with the model
    predicted the same way (:func:`vlbipy.solvers.setjy.predict`, scaled to the catalogue spectrum) drawn in
    black. Data on the model mean a correct flux scale (amplitudes) and a correct phase calibration (phases;
    a slope against frequency is a residual delay). Returns the PNG written, or None with nothing to plot.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = str(ms)
    engine = engine or table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    if field not in setup["field_names"]:
        return None
    field_id = setup["field_names"].index(field)
    names = list(setup["antenna_names"])
    wanted = {name.lower() for name in antennas}
    ids = np.array([k for k, name in enumerate(names) if name.lower() in wanted], dtype=np.int64)
    flux, l, m, _ = model_components(image)
    ncorr = int(setup["ncorr"])
    corr_types = setup.get("corr_types") or _corr_types(ms, engine)
    hands = np.flatnonzero(_corr_parallel(corr_types, ncorr))
    labels = _hand_labels(corr_types, hands)
    view = corrected_view(ms, "CORRECTED_DATA", {field_id}, setup=setup, columns=layout["columns"])
    series: dict = {}          # (a1, a2, hand) -> list of (time, spw, data, model)
    spectra: dict = {}         # (a1, a2, hand, spw) -> [sum data, sum model, count] per channel
    for chunk in split_rows(run_specs(layout, select_runs(layout, fields={field_id})), max_rows):
        block = read_view_runs(chunk, ["CORRECTED_DATA", "FLAG", "UVW", "ANTENNA1", "ANTENNA2", "TIME"],
                               engine=engine, view=view)
        if not block:
            continue
        a1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
        a2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
        keep = np.isin(a1, ids) & np.isin(a2, ids) & (a1 != a2)
        if not keep.any():
            continue
        ddid = np.asarray(block["DATA_DESC_ID"], dtype=np.int64)
        uvw = np.asarray(block["UVW"], dtype=np.float64)
        times = np.asarray(block["TIME"], dtype=np.float64)
        data = np.asarray(block["CORRECTED_DATA"])
        flags = np.asarray(block["FLAG"], dtype=bool)
        for desc in np.unique(ddid[keep]):
            rows = np.flatnonzero(keep & (ddid == desc))
            spw = int(setup["ddid_to_spw"][int(desc)])
            freqs = np.asarray(setup["chan_freq"][spw], dtype=np.float64)
            model = predict(uvw[rows], freqs, flux, l, m,
                            scale=spectral_scale(freqs, flux, field, standard=standard))
            for hand in hands:
                values = data[rows, :, hand]
                good = ~flags[rows, :, hand] & np.isfinite(values)
                count = good.sum(axis=1)
                mean_data = np.where(good, values, 0).sum(axis=1) / np.maximum(count, 1)
                mean_model = np.where(good, model, 0).sum(axis=1) / np.maximum(count, 1)
                for row in np.flatnonzero(count > 0):
                    key = (int(a1[rows[row]]), int(a2[rows[row]]), int(hand))
                    series.setdefault(key, []).append((times[rows[row]], spw, mean_data[row], mean_model[row]))
                for pair in set(zip(a1[rows].tolist(), a2[rows].tolist())):
                    sel = (a1[rows] == pair[0]) & (a2[rows] == pair[1])
                    g = good[sel]
                    slot = spectra.setdefault((pair[0], pair[1], int(hand), spw),
                                              [np.zeros(freqs.size, complex), np.zeros(freqs.size, complex),
                                               np.zeros(freqs.size), freqs])
                    slot[0] += np.where(g, values[sel], 0).sum(axis=0)
                    slot[1] += np.where(g, model[sel], 0).sum(axis=0)
                    slot[2] += g.sum(axis=0)
    baselines = sorted({(a, b) for a, b, _ in series})
    if not baselines:
        return None
    start = min(t for points in series.values() for t, *_ in points)
    colours = ["tab:blue", "tab:red"]
    fig, axes = plt.subplots(len(baselines), 4, figsize=(16, 1.9 * len(baselines) + 1.0), squeeze=False,
                             sharex="col")
    for row, (a, b) in enumerate(baselines):
        for k, hand in enumerate(hands):
            colour = colours[k % len(colours)]
            points = series.get((a, b, int(hand)), [])
            if points:
                t = (np.array([p[0] for p in points]) - start) / 3600.0
                d = np.array([p[2] for p in points])
                mo = np.array([p[3] for p in points])
                axes[row, 0].plot(t, np.abs(d), ".", ms=2, color=colour, label=labels[int(hand)])
                axes[row, 0].plot(t, np.abs(mo), ".", ms=1, color="k")
                axes[row, 1].plot(t, np.degrees(np.angle(d)), ".", ms=2, color=colour)
                axes[row, 1].plot(t, np.degrees(np.angle(mo)), ".", ms=1, color="k")
            for (x, y, h, spw), (sd, sm, n, freqs) in sorted(spectra.items()):
                if (x, y, h) != (a, b, int(hand)):
                    continue
                ok = n > 0
                f = freqs[ok] / 1e9
                axes[row, 2].plot(f, np.abs(sd[ok] / n[ok]), ".", ms=2, color=colour)
                axes[row, 2].plot(f, np.abs(sm[ok] / n[ok]), "-", lw=0.8, color="k")
                axes[row, 3].plot(f, np.degrees(np.angle(sd[ok])), ".", ms=2, color=colour)
                axes[row, 3].plot(f, np.degrees(np.angle(sm[ok])), "-", lw=0.8, color="k")
        axes[row, 0].set_ylabel(f"{names[a]}-{names[b]}\namp (Jy)")
        for col in (1, 3):
            axes[row, col].set_ylim(-180, 180)
            axes[row, col].set_yticks([-180, -90, 0, 90, 180])
        for col in (0, 2):
            axes[row, col].set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper right", fontsize=7, markerscale=4)
    for col, name in enumerate(("amplitude vs time", "phase (deg) vs time", "amplitude vs frequency",
                                "phase (deg) vs frequency")):
        axes[0, col].set_title(name, fontsize=9)
    axes[-1, 0].set_xlabel("hours from the first integration")
    axes[-1, 1].set_xlabel("hours from the first integration")
    axes[-1, 2].set_xlabel("frequency (GHz)")
    axes[-1, 3].set_xlabel("frequency (GHz)")
    fig.suptitle(title or f"{field}: calibrated data (colour) and model (black)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path
