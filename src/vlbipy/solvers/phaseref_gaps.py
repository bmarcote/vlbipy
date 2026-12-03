"""Receiver scans the phase reference does not reach: flagged where no reference scan next to them is usable.

A receiver (a target or check source) takes its phases from the solutions of the reference sources on either side
of it in time (:mod:`vlbipy.phaseref`). The reference scans *next to* a receiver scan, on each side, are the run of
reference scans between it and the neighbouring receiver scan: ``B T B A T A`` (V589) gives the first target ``B``
before it and ``B A`` after it. Other fields in the way (a fringe finder) end a run once it has begun; receiver
scans before the first reference scan are passed over (``A K T K B``: the target's runs are ``A`` and ``B``).

When an antenna has no usable data in any scan of the run on one side, in a hand and subband, the solutions the
receiver scan gets there come from a whole cycle further away, or are extrapolated past the end of the
observation, and the scan is flagged for that antenna, hand and subband. "Usable" is read on the calibrated split
of each reference: every flag counts, whichever step set it (a-priori, Tsys excess, outlier passes, the AI flags,
the calibration's own flags: a failed fringe solution, a per-scan amplitude solution without signal), and so does
an antenna that did not observe the scan. One unflagged visibility on one of its baselines is enough: the
solutions are antenna-based. A baseline flagged on a reference while both its antennas have data on others
leaves both antennas solved, and is not carried to the receivers.

``require="any"`` (default): one usable scan in the run is enough. With two references in the run, the receiver's
phase is connected through the solutions of both, each moved to the receiver's direction (``interpolate``), or
takes the one observed closer in time (``time``): the other reference, two minutes further, still brackets it.
``require="every"``: the nearest scan of every reference in the run has to be usable (the smart outlier pass's
original rule, :func:`vlbipy.solvers.smart_outliers.receiver_commands`).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..logging_utils import get_logger
from .smart_outliers import CORR_LABELS, PARALLEL, _hand_correlations, stamp

logger = get_logger()

#: Margin [s] around a receiver scan's time range in the flag commands; scans are tens of seconds apart.
MARGIN = 1.0
REQUIRE = ("any", "every")


def assign_scans(times, starts, ends, tolerance: float = 5.0) -> np.ndarray:
    """Index of the scan (``starts``/``ends`` [s], sorted by start) each time falls in, -1 for none.

    ``tolerance`` [s] widens every scan, so that a time-averaged row centred just past a scan edge stays in it;
    it is capped at half the gap to the next scan.
    """
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    times = np.asarray(times, dtype=float)
    if not starts.size:
        return np.full(times.shape, -1)
    gaps = np.concatenate([starts[1:] - ends[:-1], [np.inf]])
    slack = np.minimum(tolerance, np.maximum(gaps, 0.0) / 2.0)
    lead = np.concatenate([[tolerance], slack[:-1]])
    index = np.searchsorted(starts - lead, times, side="right") - 1
    clipped = np.clip(index, 0, None)
    inside = (index >= 0) & (times <= ends[clipped] + slack[clipped])
    return np.where(inside, index, -1)


def read_cells(ms_path, starts, ends) -> tuple[set, list[str]]:
    """The (antenna name, parallel hand, scan index, spw) with an unflagged visibility in ``ms_path``.

    Returns the set and the correlation labels of the measurement set (``["RR", "RL", "LR", "LL"]``).
    """
    from ..casacore_format.table import Table

    def subtable(table, name):
        try:
            return table.subtable(name)
        except KeyError:                                 # a table written without the keywords
            return Path(table.path) / name

    with Table(str(ms_path)) as table:
        first = table.parts[0] if table.parts else table
        with Table(subtable(first, "ANTENNA")) as sub:
            names = [str(name) for name in sub.getcol("NAME")]
        with Table(subtable(first, "DATA_DESCRIPTION")) as sub:
            spw_of = np.asarray(sub.getcol("SPECTRAL_WINDOW_ID"))
        with Table(subtable(first, "POLARIZATION")) as sub:
            corr_types = [int(c) for c in np.asarray(sub.getcol("CORR_TYPE"))[0]]
        ant1 = np.asarray(table.getcol("ANTENNA1"))
        ant2 = np.asarray(table.getcol("ANTENNA2"))
        time = np.asarray(table.getcol("TIME"))
        ddid = np.asarray(table.getcol("DATA_DESC_ID"))
        flag = np.asarray(table.getcol("FLAG"))
        flag_row = np.asarray(table.getcol("FLAG_ROW")) if "FLAG_ROW" in table.colnames() else None
    labels = [CORR_LABELS.get(c, str(c)) for c in corr_types]
    scan = assign_scans(time, starts, ends)
    spw = spw_of[ddid]
    keep = scan >= 0
    if flag_row is not None:
        keep &= ~flag_row.astype(bool)
    cells: set = set()
    for column, label in enumerate(labels):
        if label not in PARALLEL:
            continue
        good = keep & ~flag[:, :, column].all(axis=1)
        for side in (ant1, ant2):
            found = np.unique(np.stack([side[good], scan[good], spw[good]], axis=1), axis=0)
            cells.update((names[a], label, int(s), int(p)) for a, s, p in found)
    return cells, labels


def reference_runs(sources: list[str], references: Iterable[str], receivers: Iterable[str]) -> dict:
    """Per receiver scan (index into ``sources``, the field of every scan in time order): the reference scans next
    to it before and after (indices, nearest first), as the module docstring defines them."""
    references, receivers = set(references), set(receivers)
    runs = {}
    for index, name in enumerate(sources):
        if name not in receivers:
            continue
        sides = []
        for step in (-1, 1):
            run, position = [], index + step
            while 0 <= position < len(sources):
                other = sources[position]
                if other in references:
                    run.append(position)
                elif run:
                    break                               # the run of references ended
                position += step
            sides.append(run)
        runs[index] = (sides[0], sides[1])
    return runs


def side_usable(run: list[int], usable, sources: list[str], require: str = "any") -> bool:
    """Whether a receiver scan has a usable reference scan on one side (``run``, nearest first): ``usable(scan
    index)`` for one antenna, hand and subband; ``require`` as in the module docstring."""
    if not run:
        return False
    if require == "any":
        return any(usable(position) for position in run)
    nearest = {}
    for position in run:                                 # nearest first
        nearest.setdefault(sources[position], position)
    return all(usable(position) for position in nearest.values())


def find(scans: list[dict], splits: dict, references_of: dict, *, require: str = "any") -> dict:
    """The receiver data to flag, and the ``flagdata`` commands that do it.

    Parameters
    ----------
    scans : list of dict
        Every scan: ``source``, ``time_start``, ``time_end`` [MJD s].
    splits : dict
        Field name -> calibrated split measurement set, for every reference and receiver.
    references_of : dict
        Receiver -> the references its phases come from.
    require : {"any", "every"}

    Returns
    -------
    dict
        ``commands``; ``cells`` (receiver, scan start, antenna, hand, spws) flagged, only where the receiver
        still had data; ``per_antenna`` (number of receiver scan x hand x subband cells); ``receivers``.
    """
    if require not in REQUIRE:
        raise ValueError(f"require must be one of {REQUIRE}, got {require!r}")
    scans = sorted(scans, key=lambda s: float(s["time_start"]))
    starts = np.array([float(s["time_start"]) for s in scans])
    ends = np.array([float(s["time_end"]) for s in scans])
    sources = [str(s["source"]) for s in scans]
    present: dict = {}
    labels: list[str] = []
    for name, path in splits.items():
        if path and Path(path).is_dir():
            present[name], own_labels = read_cells(path, starts, ends)
            labels = labels or own_labels
    cells_by_ref: set = set()
    for name in {r for refs in references_of.values() for r in refs}:
        cells_by_ref |= present.get(name, set())
    commands, flagged = [], []
    per_antenna: dict = defaultdict(int)
    for receiver, references in references_of.items():
        own = present.get(receiver)
        if not own:
            continue
        runs = reference_runs(sources, references, [r for r in references_of])
        by_scan = defaultdict(list)
        for antenna, hand, scan, spw in own:
            if sources[scan] == receiver and scan in runs:
                by_scan[scan].append((antenna, hand, spw))
        for scan, keys in sorted(by_scan.items()):
            before, after = runs[scan]
            lost = defaultdict(set)                      # (antenna, hand) -> spws
            for antenna, hand, spw in keys:
                def usable(position, a=antenna, h=hand, p=spw):
                    return (a, h, position, p) in cells_by_ref
                if not (side_usable(before, usable, sources, require) and side_usable(after, usable, sources, require)):
                    lost[(antenna, hand)].add(spw)
            by_antenna = defaultdict(dict)
            for (antenna, hand), spws in lost.items():
                by_antenna[antenna][hand] = spws
                per_antenna[antenna] += len(spws)
            for antenna, hands in sorted(by_antenna.items()):
                timerange = f"{stamp(starts[scan] - MARGIN)}~{stamp(ends[scan] + MARGIN)}"
                base = f"antenna='{antenna}' field='{receiver}' timerange='{timerange}'"
                both = len(hands) == len([h for h in labels if h in PARALLEL]) and \
                    len({frozenset(s) for s in hands.values()}) == 1
                if both:
                    spws = sorted(next(iter(hands.values())))
                    commands.append(f"{base} spw='{','.join(map(str, spws))}'")
                else:
                    for hand, spws in sorted(hands.items()):
                        commands.append(f"{base} spw='{','.join(map(str, sorted(spws)))}' "
                                        f"correlation='{_hand_correlations(hand, labels)}'")
                for hand, spws in sorted(hands.items()):
                    flagged.append({"receiver": receiver, "scan_start": float(starts[scan]), "antenna": antenna,
                                    "hand": hand, "spws": sorted(spws),
                                    "before": [sources[p] for p in before], "after": [sources[p] for p in after]})
    return {"commands": commands, "cells": flagged, "per_antenna": dict(per_antenna),
            "receivers": sorted({c["receiver"] for c in flagged}), "require": require}


def summary(report: dict, t0: Optional[float] = None) -> str:
    """One line per antenna: receiver scan x hand x subband cells flagged and the hours of the scans."""
    if not report["cells"]:
        return "none"
    t0 = min(c["scan_start"] for c in report["cells"]) if t0 is None else t0
    hours = defaultdict(set)
    for cell in report["cells"]:
        hours[cell["antenna"]].add(round((cell["scan_start"] - t0) / 3600.0, 2))
    return "; ".join(f"{a} {report['per_antenna'][a]} (scans at {', '.join(f'{h:.2f}' for h in sorted(hours[a]))} h)"
                     for a in sorted(report["per_antenna"]))
