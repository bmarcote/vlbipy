"""The correlator flags of a FITS-IDI file, as ``flagdata`` list-mode commands.

``importfitsidi`` (and the native import, :mod:`vlbipy.solvers.idi_subtables`) copies the FITS-IDI ``FLAG``
table into the ``FLAG_CMD`` subtable of the measurement set, one row per flag, with ``APPLIED = False``: the
visibilities themselves stay unflagged. VLBA data carry their a-priori flags (off-source, slewing, recorder
problems) only there, so they have to be applied after the import.

CASA's ``flagcmd(inpmode='table')`` cannot do it: it applies the ``COMMAND`` string of each row as it is,
and the filler writes the time of a flag only in the ``TIME`` / ``INTERVAL`` columns, never into the
command, so every flag would cover the whole observation. :func:`commands_from_flag_cmd` builds complete
commands instead:

* ``timerange`` from ``TIME - INTERVAL / 2`` to ``TIME + INTERVAL / 2`` (MJD seconds, UTC);
* antenna and field IDs replaced by their names, which both CASA and the native flagger
  (:mod:`vlbipy.solvers.flagdata`) accept;
* the stray closing quote casacore writes after a channel range (``spw='0:3~5''``) removed.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np

from .logging_utils import get_logger
from .tools import mjdsec2datetime

logger = get_logger()

#: ``key='value'`` pairs of a FLAG_CMD command (the filler always quotes its values).
_PAIR = re.compile(r"(\w+)\s*=\s*'([^']*)'")


def format_time(mjd_seconds: float) -> str:
    """MJD seconds -> ``YYYY/MM/DD/hh:mm:ss.sss`` (CASA time selection, UTC)."""
    moment = mjdsec2datetime(mjd_seconds)
    return moment.strftime("%Y/%m/%d/%H:%M:%S.") + f"{moment.microsecond // 1000:03d}"


def _antenna_names(text: str, names: list[str]) -> str:
    """``'3'`` / ``'3&5'`` (MS antenna IDs) -> ``'PT'`` / ``'PT&LA'``; raises ``ValueError`` on an unknown ID."""
    return "&".join(names[int(token)] for token in text.split("&"))


def command_from_row(time: float, interval: float, command: str, antenna_names: list[str],
                     field_names: list[str]) -> str:
    """One FLAG_CMD row -> one ``flagdata`` list-mode command with its time range and names.

    Parameters
    ----------
    time, interval : float
        ``TIME`` (centre, MJD seconds) and ``INTERVAL`` (seconds) of the row.
    command : str
        ``COMMAND`` of the row, as the FITS-IDI filler wrote it (IDs, no time range).
    antenna_names, field_names : list of str
        The ANTENNA and FIELD names of the measurement set, indexed by ID.

    Raises
    ------
    ValueError
        An antenna or field ID that the measurement set does not have.
    """
    text = str(command).replace("''", "'")
    parts = []
    for key, value in _PAIR.findall(text):
        if key == "antenna":
            value = _antenna_names(value, antenna_names)
        elif key == "field":
            value = ",".join(field_names[int(token)] for token in value.split(","))
        parts.append(f"{key}='{value}'")
    half = 0.5 * float(interval)
    parts.append(f"timerange='{format_time(time - half)}~{format_time(time + half)}'")
    return " ".join(parts)


def commands_from_flag_cmd(times: Iterable[float], intervals: Iterable[float], commands: Iterable[str],
                           antenna_names: list[str], field_names: list[str]) -> dict:
    """Every FLAG_CMD row -> ``flagdata`` list-mode commands (:func:`command_from_row`).

    Rows that cannot be converted (an ID the measurement set does not have) and rows without a positive
    interval are left out and counted, never applied over the whole observation.

    Returns
    -------
    dict
        ``commands`` (list of str), ``skipped`` (rows left out, with the reason) and ``per_antenna``
        (commands per antenna name; ``"all"`` for flags without an antenna).
    """
    out, skipped, per_antenna = [], [], {}
    for row, (time, interval, command) in enumerate(zip(times, intervals, commands)):
        if not float(interval) > 0.0:
            skipped.append(f"row {row}: interval {interval} s ({command!r})")
            continue
        try:
            line = command_from_row(time, interval, command, antenna_names, field_names)
        except (ValueError, IndexError) as exc:
            skipped.append(f"row {row}: {exc} ({command!r})")
            continue
        out.append(line)
        match = re.search(r"antenna='([^']*)'", line)
        for name in (match.group(1).split("&") if match else ["all"]):
            per_antenna[name] = per_antenna.get(name, 0) + 1
    return {"commands": out, "skipped": skipped, "per_antenna": per_antenna}


#: An antenna's data are flagged on the targets while its measured Tsys is above this many times its quiet level.
TSYS_EXCESS_FACTOR = 4.0


def tsys_excess_ranges(syscal: dict, *, factor: float = TSYS_EXCESS_FACTOR) -> list[tuple[str, float, float]]:
    """Time ranges where an antenna's measured Tsys is above ``factor`` times its quiet level.

    ``syscal`` is :func:`vlbipy.ai.tsys.read_syscal`. Per antenna and sample time, the larger hand of the median
    over subbands; its quiet level is the median over the observation. Consecutive samples above it closer than
    twice the median sampling interval make one range, padded by half that interval. A nominal (constant) Tsys
    never departs. V589B (2026-12-02): rain at the ATCA took AT from 60 K to 250-430 K for ~2 h; its SNR fell 2-6x
    and its amplitudes, which no Tsys power law followed, were off by 20-30 %.

    Returns
    -------
    list of (antenna name, start, end)
        MJD seconds.
    """
    times = np.asarray(syscal["time"], dtype=np.float64)
    antenna = np.asarray(syscal["antenna"])
    tsys = np.asarray(syscal["tsys"], dtype=np.float64).reshape(times.size, -1)
    names = [str(n) for n in syscal["antennas"]]
    out = []
    for a in np.unique(antenna):
        rows = antenna == a
        t = times[rows]
        values = np.where(tsys[rows] > 0, tsys[rows], np.nan)
        unique, inverse = np.unique(t, return_inverse=True)
        per_time = np.full((unique.size, values.shape[1]), np.nan)
        # median over the subbands of each sample time, per hand; then the larger hand
        order = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[order], np.arange(unique.size + 1))
        for k in range(unique.size):
            chunk = values[order[bounds[k]:bounds[k + 1]]]
            if chunk.size and np.isfinite(chunk).any():
                per_time[k] = np.nanmedian(chunk, axis=0)
        series = np.nanmax(per_time, axis=1) if per_time.size else np.zeros(0)
        finite = np.isfinite(series)
        if finite.sum() < 3:
            continue
        quiet = float(np.median(series[finite]))
        if quiet <= 0 or np.nanstd(series[finite]) < 1e-6 * quiet:
            continue
        high = finite & (series > factor * quiet)
        if not high.any():
            continue
        step = float(np.median(np.diff(unique))) if unique.size > 1 else 0.0
        index = np.flatnonzero(high)
        groups = np.split(index, np.flatnonzero(np.diff(unique[index]) > 2.0 * step) + 1)
        for group in groups:
            out.append((names[int(a)], float(unique[group[0]] - step / 2.0), float(unique[group[-1]] + step / 2.0)))
    return out


def tsys_excess_commands(ranges, fields: list[str]) -> list[str]:
    """``flagdata`` list commands for :func:`tsys_excess_ranges` on ``fields``."""
    selection = ",".join(fields)
    return [f"antenna='{name}' timerange='{format_time(start)}~{format_time(end)}' field='{selection}' "
            f"reason='TSYS_EXCESS'" for name, start, end in ranges]
