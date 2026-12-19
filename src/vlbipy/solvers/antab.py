"""Tsys and gain curves of an ``.antab`` file, written straight into an imported measurement set.

:func:`load_antab` replaces the SYSCAL and GAIN_CURVE subtables of a (Multi-)MS in place: the FITS-IDI files are not
touched and nothing is imported again. The rows are those casavlbitools' ``append_tsys`` / ``append_gc`` followed
by the import give, with three differences:

* the gain curves span the whole observation, not the first FITS-IDI file only;
* an observation that runs over New Year keeps the Tsys of the second year (day 1 after day 365);
* a gain curve with one DPFU gets it for both hands.

Tsys values are multiplied by the group's ``FT``, as AIPS ANTAB does (CASA's converter ignores it). 999.9 and
values that are not positive mean "no measurement" and are not scaled.
"""
from __future__ import annotations

import os
import shutil
import time as _time
from io import StringIO
from pathlib import Path

import numpy as np

from ..casacore_format.table import Table
from ..casavlbitools import key
from ..casavlbitools.fitsidi import fill_missing_bands, find_antenna, gain_keys, get_timetuple, update_map
from ..logging_utils import get_logger
from .idi_subtables import DAY, MJD0_ORDINAL, _write
from .msio import ms_parts

logger = get_logger()

#: What the ANTAB files and casavlbitools write for "no measurement".
NO_TSYS = -999.9


def read_antab(path) -> tuple[list[dict], list[dict]]:
    """The TSYS and GAIN groups of an ``.antab`` file.

    Returns ``(tsys, gain)``. A TSYS group has ``antenna``, ``ft``, ``timeoff`` [s], ``index`` (the INDEX and INDEX2
    labels), ``day`` (day of year), ``seconds`` (of that day) and ``values`` (one list of fields per line, as
    text); a GAIN group ``antenna``, ``dpfu`` (R, L), ``poly`` and ``type`` (``"POWER(EL)"`` / ``"POWER(ZA)"``).
    """
    tsys, gain = [], []
    header: list[str] = []
    with open(path) as lines:
        for line in lines:
            if line.startswith("!"):
                continue
            header.append(line)
            if not line.strip().endswith("/"):
                continue
            try:
                group = key.read_keyfile(StringIO("".join(header)))
            except RuntimeError as exc:
                raise ValueError(f"{path}: cannot read the group {''.join(header)!r}") from exc
            header = []
            if not group or not group[0]:
                continue
            kind, values = group[0][0][0], dict(group[0])
            if kind == "TSYS":
                antenna = find_antenna(group[0], ["SRC/SYS"])
                index = [label for name in ("INDEX", "INDEX2") if name in values
                         for label in (values[name] if isinstance(values[name], (list, tuple)) else [values[name]])]
                tsys.append({"antenna": antenna, "ft": float(values.get("FT", 1.0)),
                             "timeoff": float(values.get("TIMEOFF", 0.0)), "index": index, **_read_rows(lines)})
            elif kind == "GAIN":
                dpfu, poly = values["DPFU"], values["POLY"]
                dpfu = list(dpfu) if isinstance(dpfu, (list, tuple)) else [dpfu]
                gain.append({"antenna": find_antenna(group[0], gain_keys), "dpfu": (dpfu + dpfu)[:2],
                             "poly": list(poly) if isinstance(poly, (list, tuple)) else [poly],
                             "type": "POWER(EL)" if "ELEV" in values or "EQUAT" in values else
                             "POWER(ZA)" if "ALTAZ" in values else ""})
    return tsys, gain


def _read_rows(lines) -> dict:
    """The measurements after a TSYS header, up to the line that ends in ``/``."""
    day, seconds, values = [], [], []
    for line in lines:
        if line.startswith("!"):
            continue
        fields = line.split()
        if len(fields) > 1:
            hour, minute, second = get_timetuple(fields[1])
            day.append(int(fields[0]))
            seconds.append(3600 * hour + 60 * minute + second)
            values.append(fields[2:])
        if line.strip().endswith("/"):
            break
    return {"day": np.array(day, dtype=float), "seconds": np.array(seconds, dtype=float), "values": values}


def _number(fields: list, column: int) -> float:
    try:
        value = float(fields[column])
    except (IndexError, ValueError):
        return NO_TSYS
    return NO_TSYS if value == 999.9 else value


def tsys_rows(groups: list[dict], antennas: list[str], nspw: int, first: float, last: float,
              fill_bands: bool = False) -> tuple[dict, dict]:
    """SYSCAL columns for the TSYS ``groups``: ``(columns, report)``.

    ``antennas`` are the names in the ANTENNA table, ``first`` and ``last`` the times of the first and last
    integration [MJD s]: measurements outside them are dropped. ``fill_bands`` gives the subbands an antenna has no
    Tsys for the level of its others. The report names the antennas with Tsys, the ``FT`` of those that have
    one other than 1, the unknown antennas and the subbands filled.
    """
    import datetime as dt
    ids = {name.strip().upper(): number for number, name in enumerate(antennas)}
    year = dt.date.fromordinal(MJD0_ORDINAL + int(first // DAY)).year
    starts = [(dt.date(y, 1, 1).toordinal() - MJD0_ORDINAL) * DAY for y in (year, year + 1)]
    report = {"antennas": [], "ft": {}, "unknown": [], "outside": 0, "filled": {}}
    pols: list[str] = []
    times, antenna, values = [], [], []
    for group in groups:
        name = str(group["antenna"] or "").upper()
        if name not in ids:
            report["unknown"].append(name or "?")
            continue
        columns: dict = {}
        update_map(pols, [], columns, group["index"])
        table = np.array([[[_number(fields, columns[pol, spw]) if (pol, spw) in columns else NO_TSYS
                            for pol in "RL"] for spw in range(nspw)] for fields in group["values"]],
                         dtype=float).reshape(-1, nspw, 2)
        table[table > 0] *= group["ft"]
        if group["ft"] != 1.0:
            report["ft"][name] = group["ft"]
        time = DAY * (group["day"] - 1) + group["seconds"] + group["timeoff"]
        time = np.where(starts[0] + time < first - 180 * DAY, starts[1], starts[0]) + time
        inside = (time >= first) & (time <= last)
        report["outside"] += int((~inside).sum())
        times.append(time[inside])
        antenna.append(np.full(int(inside.sum()), ids[name], dtype=np.int32))
        values.append(table[inside])
    if not times or not sum(map(len, times)):
        return {}, report
    time, antenna_id, tsys = np.concatenate(times), np.concatenate(antenna), np.concatenate(values)
    if fill_bands:
        for hand, label in enumerate("RL"):
            tsys[..., hand], filled = fill_missing_bands(tsys[..., hand], antenna_id)
            for number, bands in filled.items():
                report["filled"].setdefault(antennas[number], {})[label] = [band + 1 for band in bands]
    report["antennas"] = [antennas[number] for number in np.unique(antenna_id[(tsys > 0).any(axis=(1, 2))])]
    if len(pols) == 1:                                                    # a single-polarization observation
        tsys = tsys[..., ["RL".index(pols[0])]]
    nrow = time.size * nspw
    return {"ANTENNA_ID": np.repeat(antenna_id, nspw), "FEED_ID": np.zeros(nrow, np.int32),
            "INTERVAL": np.zeros(nrow), "SPECTRAL_WINDOW_ID": np.tile(np.arange(nspw, dtype=np.int32), time.size),
            "TIME": np.repeat(time, nspw), "TSYS": tsys.reshape(nrow, -1).astype(np.float32)}, report


def gain_curve_rows(groups: list[dict], antennas: list[str], nspw: int, first: float, last: float) -> dict:
    """GAIN_CURVE columns for the GAIN ``groups`` (see :func:`tsys_rows`), valid from ``first`` to ``last``."""
    ids = {name.strip().upper(): number for number, name in enumerate(antennas)}
    rows = []
    for group in groups:
        name = str(group["antenna"] or "").upper()
        if name not in ids:
            logger.warning("antab: gain curve of {}, which is not in the data, left out", name or "?")
        elif not group["type"]:
            logger.warning("antab: the gain curve of {} is neither ELEV, ALTAZ nor EQUAT; left out", name)
        else:
            rows.extend((ids[name], spw, group) for spw in range(nspw))
    count = len(rows)
    if not count:
        return {}
    gains = [np.repeat(np.array(group["poly"], dtype=np.float32)[:, None], 2, axis=1) for *_, group in rows]
    return {"ANTENNA_ID": np.array([row[0] for row in rows], np.int32), "FEED_ID": np.full(count, -1, np.int32),
            "SPECTRAL_WINDOW_ID": np.array([row[1] for row in rows], np.int32),
            "TIME": np.full(count, (first + last) / 2), "INTERVAL": np.full(count, last - first),
            "TYPE": [group["type"] for *_, group in rows],
            "NUM_POLY": np.array([len(group["poly"]) for *_, group in rows], np.int32), "GAIN": gains,
            "SENSITIVITY": [np.array(group["dpfu"], dtype=np.float32) for *_, group in rows]}


def replace_subtable(ms, name: str, columns: dict) -> None:
    """Write the subtable ``name`` of ``ms`` (a plain or Multi-MS) with these columns, replacing the one there.

    The table is written aside and renamed, so an interrupted write leaves the old one. In a Multi-MS it
    lives in the first part and the other parts and the top level link to it, as the importers lay it out.
    """
    ms = Path(ms)
    parts = [Path(part) for part in ms_parts(ms)]
    first = parts[0]
    aside = first / f".{name}.partial"
    shutil.rmtree(aside, ignore_errors=True)
    aside.mkdir()
    _write(aside, name, len(columns["TIME"]), columns)
    for folder in dict.fromkeys([first, *parts, ms]):
        table = folder / name
        if folder != first and table.is_symlink():
            continue
        if table.is_symlink():
            table.unlink()
        elif table.exists():
            shutil.rmtree(table)
        if folder == first:
            (aside / name).rename(table)
        else:
            table.symlink_to(os.path.relpath(first / name, folder))
    aside.rmdir()
    for part in parts:
        with Table(part, readonly=False) as table:
            if name not in table.getkeywords():
                table.put_keywords({name: f"Table: {part / name}"})


def _rows_of(path: Path) -> int:
    if not (path / "table.dat").is_file():
        return 0
    with Table(path) as table:
        return table.nrows()


def load_antab(ms, antab, *, replace: bool = True, fill_bands: bool = False) -> dict:
    """Put the Tsys and gain curves of ``antab`` into the SYSCAL and GAIN_CURVE subtables of ``ms``, in place.

    Parameters
    ----------
    ms : path
        The imported (Multi-)MS.
    antab : path
        The ``.antab`` file.
    replace : bool
        Replace the tables ``ms`` has (default); ``False`` only writes one that is missing or empty.
    fill_bands : bool
        Give the subbands an antenna has no Tsys for the level of its other subbands (LBA).

    Returns
    -------
    dict
        ``syscal_rows``, ``gain_rows``, ``written`` (the subtables replaced), ``seconds``, ``antennas_in_ms``,
        ``without_tsys`` and ``without_gain`` (those the file says nothing about), plus the report of
        :func:`tsys_rows`.

    Raises
    ------
    ValueError
        When the file cannot be read, or has no Tsys or no gain curve for this observation. The measurement set is
        not changed then.
    """
    started = _time.perf_counter()
    ms, antab = Path(ms), Path(antab)
    with Table(ms / "ANTENNA") as table:
        antennas = [str(name) for name in table.getcol("NAME")]
    with Table(ms / "SPECTRAL_WINDOW") as table:
        nspw = table.nrows()
    first, last, end = np.inf, -np.inf, -np.inf
    for part in ms_parts(ms):
        with Table(part) as table:
            if table.nrows():
                time = np.asarray(table.getcol("TIME"))
                first, last = min(first, float(time.min())), max(last, float(time.max()))
                end = max(end, float((time + np.asarray(table.getcol("INTERVAL"))).max()))
    tsys, gain = read_antab(antab)
    syscal, report = tsys_rows(tsys, antennas, nspw, first, last, fill_bands)
    curves = gain_curve_rows(gain, antennas, nspw, first, end)
    for what, found in (("Tsys", syscal), ("gain curve", curves)):
        if not found:
            raise ValueError(f"{antab.name} has no {what} for {ms.name}")
    written = [name for name in ("SYSCAL", "GAIN_CURVE") if replace or not _rows_of(ms / name)]
    for name in written:
        replace_subtable(ms, name, syscal if name == "SYSCAL" else curves)
    with_gain = {antennas[number] for number in curves["ANTENNA_ID"]}
    report.update(syscal_rows=len(syscal["TIME"]), gain_rows=len(curves["TIME"]), written=written,
                  antennas_in_ms=antennas,
                  without_tsys=[name for name in antennas if name not in report["antennas"]],
                  without_gain=[name for name in antennas if name not in with_gain],
                  seconds=_time.perf_counter() - started)
    scaled = ", ".join(f"{name} x{factor:g}" for name, factor in report["ft"].items())
    logger.info("{} -> {} of {}: {} Tsys row(s) of {} antenna(s), {} gain-curve row(s) in {:.1f}s{}", antab.name,
                " and ".join(written) or "nothing", ms.name, report["syscal_rows"], len(report["antennas"]),
                report["gain_rows"], report["seconds"], f"; Tsys scaled by FT: {scaled}" if scaled else "")
    return report
