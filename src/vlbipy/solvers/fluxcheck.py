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
    those antennas can be solved on ``field`` at all, asked before solving it (GG087A: every visibility of 3C286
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
