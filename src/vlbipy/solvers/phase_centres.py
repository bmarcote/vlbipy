"""Experiments correlated at several phase centres: one measurement set each, all calibrated as the target.

The correlator can process the same recording several times, with the delays of a different position in the primary
beam each time (EVN: ``<code>_1_1.IDI*``, ``<code>_2_1.IDI*``...). Every pass repeats the calibrator scans, which
are the same visibilities, and gives the target scans at its own position. Importing all the files together counts
the calibrators once per pass and mixes sources that were observed at the same time.

* :func:`divide_rows`, used by the import (:func:`vlbipy.solvers.idi_import.import_fitsidi`), keeps every
  visibility once, leaves one source per pointing in ``<code>.mms`` (the *reference*: the target) and sends each
  other phase centre to its own ``<code>_<role>_<source>.mms``, listed in :data:`RECORD_FILENAME`.
* :func:`separate_passes` is what the CASA backend uses instead: ``importfitsidi`` cannot leave rows out, so every
  pass becomes a measurement set of its own, calibrators included. They are then repeated between sets, never
  inside one.
* :func:`follow_reference`, used once the calibration is final, gives such a set the flags, the weights and the
  calibration of its reference. The recording, the antennas, the times and the baselines are the same: nothing is
  solved or flagged again.

A source away from the pointing centre is attenuated by the primary beam of each antenna. **Not corrected yet**:
the correction is one more table per phase centre, to be appended to the chain :func:`follow_reference` records.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger, warnings

logger = get_logger()

#: In the working directory: ``{source: {"ms", "reference", "ra_deg", "dec_deg", "separation_arcsec"}}``.
RECORD_FILENAME = ".phase_centres.json"
#: Two visibilities of a baseline closer than this [s] are the same integration.
TIME_TOLERANCE = 0.01
#: A source is another phase centre of a pointing when at least this share of its visibilities is simultaneous with
#: those of the reference.
MIN_OVERLAP = 0.5
#: Repeated visibilities compared, spread over all of them, to make sure that they are the same data.
COMPARED_ROWS = 64
#: Two correlator passes that share less than this [s] are consecutive parts of one observation.
MIN_SHARED_TIME = 60.0
#: Rows read per UV_DATA table to find out whether a pass has a source.
SAMPLED_ROWS = 64
#: Rows whose flags and weights are copied at a time (~100 MB with 64 channels and 4 correlations).
BLOCK_ROWS = 16384
#: Columns that flagging and reweighting change.
STATE_COLUMNS = ("WEIGHT", "SIGMA", "WEIGHT_SPECTRUM", "SIGMA_SPECTRUM")


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------
def load_record(work_dir) -> dict:
    """The phase centres of the project in ``work_dir`` that have a measurement set of their own (``{}``: none)."""
    path = Path(work_dir) / RECORD_FILENAME
    if not path.is_file():
        return {}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        logger.warning("cannot read {} ({}); its phase centres are left out", path, exc)
        return {}


def save_record(work_dir, record: dict) -> None:
    """Write :data:`RECORD_FILENAME` (removed when ``record`` is empty)."""
    path = Path(work_dir) / RECORD_FILENAME
    if not record:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def remove_sets(work_dir) -> None:
    """Delete the measurement sets (and their flag versions) and the record of an earlier import."""
    for centre in load_record(work_dir).values():
        own = Path(work_dir) / centre["ms"]
        for stale in (own, own.with_name(f"{own.name}.flagversions")):
            if stale.is_dir():
                logger.warning("removing existing {}", stale)
                shutil.rmtree(stale)
    save_record(work_dir, {})


def separation_arcsec(direction, origin) -> float:
    """Angle between two nearby directions ``(ra, dec)`` [deg]."""
    east = ((direction[0] - origin[0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(origin[1]))
    return 3600.0 * float(np.hypot(east, direction[1] - origin[1]))


# ---------------------------------------------------------------------------
# Import by pass (CASA): which file goes where
# ---------------------------------------------------------------------------
def separate_passes(files: list, *, prefer=()) -> list[list[str]]:
    """The FITS-IDI ``files`` grouped so that no group has the same recording twice, the one of the target first.

    Every correlator pass (:func:`pass_names`) starts a group unless it shares no observing time with the passes of
    an earlier one: those are consecutive parts of one observation. Passes of other arrays than the EVN, whose names
    say nothing, also stay together when they are simultaneous but have other frequencies (the bands of an
    experiment). ``prefer`` (the declared targets, in order) chooses the first group; else it is that of the first
    file. One group, the files as they came, when there is nothing to separate.
    """
    from .idi_subtables import _first, _spectral_windows, scan_idi_file
    files, stems = [str(f) for f in files], pass_names(files)
    passes = list(dict.fromkeys(stems))
    if len(passes) == 1:
        return [files]
    times, bands = {name: [] for name in passes}, {name: [] for name in passes}
    for path, name in zip(files, stems):
        scanned = scan_idi_file(path)
        times[name] += [entry["times"][:2] for entry in scanned["hdus"] if entry["name"] == "UV_DATA"]
        bands[name] += [(float(min(f)), float(max(f))) for f in _spectral_windows(_first(scanned, "FREQUENCY"))["chan_freq"]]
    evn = all(re.search(r"_\d+_\d+$", name) for name in passes)

    def shared(a: list, b: list) -> float:
        return sum(max(0.0, min(x[1], y[1]) - max(x[0], y[0])) for x in a for y in b)

    def conflict(a: str, b: str) -> bool:
        same_bands = any(min(x[1], y[1]) >= max(x[0], y[0]) for x in bands[a] for y in bands[b])
        return shared(times[a], times[b]) > MIN_SHARED_TIME and (evn or same_bands)

    groups: list[list[str]] = []
    for name in passes:
        group = next((g for g in groups if not any(conflict(name, other) for other in g)), None)
        if group is None:
            groups.append([name])
        else:
            group.append(name)
    out = [[path for path, name in zip(files, stems) if name in group] for group in groups]
    if len(out) > 1 and prefer:
        holding = next((k for target in prefer for k, group in enumerate(out) if has_source(group, target)), None)
        if holding is not None:
            out.insert(0, out.pop(holding))
        else:
            logger.warning("none of {} was found in a sample of the FITS-IDI files; taking {} as the pass of the target",
                           ", ".join(prefer), pass_names(out[0])[0])
    return out


def has_source(files: list, name: str) -> bool:
    """Whether ``name`` is the source of one of :data:`SAMPLED_ROWS` rows spread over each UV_DATA table of ``files``
    (the SOURCE table lists every source of the experiment in every pass)."""
    from .idi_import import _column, _rows, uv_tables
    from .idi_subtables import read_idi_setup
    names = read_idi_setup([str(files[0])])["field_names"]
    if name not in names:
        return False
    for table in uv_tables([str(f) for f in files]):
        rows = _rows(table)
        column = _column(rows, "SOURCE_ID", "SOURCE")
        if any(int(rows[column][k]) == names.index(name) + 1
               for k in np.linspace(0, len(rows) - 1, SAMPLED_ROWS).astype(np.int64)):
            return True
    return False


def describe_sets(main: dict, others: dict) -> tuple[dict, list[str]]:
    """The record (:data:`RECORD_FILENAME`) of measurement sets imported by pass, from their summaries
    (:func:`vlbipy.solvers.ms_metadata.ms_summary`).

    A source that only one of ``others`` (``{name of the set: summary}``) has is a phase centre; its reference is
    the source that only ``main`` has and that was observed at the same times. Also returns the sources without one
    (``"<source> in <set>"``) and the sets that bring no source of their own (their names).
    """
    def observed(summary: dict) -> dict:
        ticks: dict = {}
        for scan in summary["scans"].values():
            for field in scan["fields"]:
                ticks.setdefault(summary["field_names"][int(field)], []).append(np.rint(np.asarray(scan["times"]) * 10))
        return {name: np.unique(np.concatenate(times)) for name, times in ticks.items()}

    def direction(summary: dict, name: str) -> tuple:
        ra, dec = np.degrees(summary["phase_dirs"][summary["field_names"].index(name)])
        return float(ra % 360.0), float(dec)

    ours, record, alone = observed(main), {}, []
    for ms, summary in others.items():
        theirs = observed(summary)
        new = [name for name in theirs if name not in ours]
        if not new:
            alone.append(ms)
        for name in new:
            share = {own: float(np.isin(theirs[name], times).mean()) for own, times in ours.items() if own not in theirs}
            reference = max(share, key=share.get, default=None)
            if reference is None or share[reference] < MIN_OVERLAP:
                alone.append(f"{name} in {ms}")
                continue
            at, origin = direction(summary, name), direction(main, reference)
            record[name] = {"ms": ms, "reference": reference, "ra_deg": at[0], "dec_deg": at[1],
                            "separation_arcsec": separation_arcsec(at, origin)}
    return record, alone


def simultaneous_sources(scans: list) -> list[tuple[str, str]]:
    """Pairs of sources that the same antennas observed at the same time, from the :class:`~vlbipy.models.Scan` list of
    one measurement set: an import that did not separate the phase centres (nor drop what they repeat)."""
    ordered, pairs = sorted(scans, key=lambda s: s.time_start), set()
    for k, scan in enumerate(ordered):
        for other in ordered[k + 1:]:
            if other.time_start >= scan.time_end:
                break
            shared = min(scan.time_end, other.time_end) - other.time_start
            if (other.source != scan.source and len(set(scan.antennas) & set(other.antennas)) > 1
                    and shared >= MIN_OVERLAP * min(scan.time_end - scan.time_start, other.time_end - other.time_start)):
                pairs.add(tuple(sorted((scan.source, other.source))))
    return sorted(pairs)


# ---------------------------------------------------------------------------
# Import by row (native): which row goes where
# ---------------------------------------------------------------------------
def pass_names(files: list) -> list[str]:
    """The correlator pass of every FITS-IDI file: its name without the ``.IDI<n>`` ending."""
    return [re.sub(r"\.idi\d*$", "", Path(f).name, flags=re.IGNORECASE) for f in files]


def _visibility_keys(index: dict) -> np.ndarray:
    """One integer per row of ``index``, equal for the rows of one integration, baseline, frequency setup and array."""
    tick = np.rint((index["time"] - index["time"].min()) / TIME_TOLERANCE).astype(np.int64)
    key = tick
    for name in ("ant1", "ant2", "freqid", "array"):
        values = index[name].astype(np.int64)
        key = key * (int(values.max()) + 1) + values
    return key


def divide_rows(index: dict, passes: np.ndarray, names: list[str], *, prefer=(), keep=()) -> dict:
    """Decide which rows of a FITS-IDI ``index`` (:func:`vlbipy.solvers.idi_import.read_index`) go where.

    Parameters
    ----------
    passes : ndarray of int
        Correlator pass of every row.
    names : list of str
        Field names, by field id.
    prefer : iterable of str
        The sources to take first as the reference of their pointing (the declared targets, in order). Otherwise
        it is the one that comes first in the files.
    keep : iterable of str
        Sources that stay in the main set although they are simultaneous with the reference (an in-beam source
        declared as a calibrator has to be there to be solved on).

    Returns
    -------
    dict
        ``main`` (row numbers), ``centres`` (``{field: row numbers}``), ``reference`` (``{field: field of the
        main set}``) and ``repeated`` (``(dropped rows, the rows kept instead)``).
    """
    nothing = np.zeros(0, dtype=np.int64)
    everything = np.arange(index["time"].size, dtype=np.int64)
    if not everything.size:
        return {"main": everything, "centres": {}, "reference": {}, "repeated": (nothing, nothing)}
    key, field = _visibility_keys(index), index["field"].astype(np.int64)
    order = np.lexsort((everything, passes, field, key))
    k, f, p = key[order], field[order], np.asarray(passes)[order]
    starts = np.r_[True, (k[1:] != k[:-1]) | (f[1:] != f[:-1])]
    first = np.maximum.accumulate(np.where(starts, np.arange(order.size), 0))
    again = p != p[first]                                # the same visibility, in a later pass
    repeated = (order[again], order[first[again]])
    order, k, f = order[~again], k[~again], f[~again]

    # Different fields at the same time on the same baseline: phase centres of one pointing.
    group = {int(n): int(n) for n in np.unique(f)}

    def root(n: int) -> int:
        while group[n] != n:
            n = group[n]
        return n

    together = np.flatnonzero((k[1:] == k[:-1]) & (f[1:] != f[:-1]))
    for a, b in np.unique(np.stack([f[together], f[together + 1]], axis=1), axis=0):
        group[root(int(b))] = root(int(a))
    appearance = {n: int(order[f == n].min()) for n in group}
    rank = {name: r for r, name in reversed(list(enumerate(prefer)))}
    label = {n: names[n] if n < len(names) else str(n) for n in group}
    centres, reference = {}, {}
    for member in sorted({root(n) for n in group}):
        fields = sorted((n for n in group if root(n) == member),
                        key=lambda n: (rank.get(label[n], len(rank)), label[n] in keep, appearance[n]))
        for n in fields[1:]:
            if label[n] in keep:
                continue
            share = float(np.isin(k[f == n], k[f == fields[0]]).mean())
            if share >= MIN_OVERLAP:
                centres[n], reference[n] = np.sort(order[f == n]), fields[0]
            else:
                logger.info("{} is simultaneous with {} in {:.0%} of its data only: it stays in the main measurement "
                            "set", label[n], label[fields[0]], share)
    main = np.sort(order[~np.isin(f, list(centres))]) if centres else np.sort(order)
    return {"main": main, "centres": centres, "reference": reference, "repeated": repeated}


def check_repeated(tables: list[dict], index: dict, repeated: tuple, files: list[str]) -> int:
    """Compare :data:`COMPARED_ROWS` of the dropped rows with those kept instead; returns how many differ.

    Passes that differ in something else than the phase centre (a pulsar gate, another correlation) also repeat
    the times and baselines, with other values: only the first is imported, and that must not go unnoticed.
    """
    from .idi_import import _column, _rows
    dropped, kept = repeated
    if not dropped.size:
        return 0
    maps: dict = {}

    def cell(row: int) -> np.ndarray:
        number = int(index["table"][row])
        if number not in maps:
            maps[number] = _rows(tables[number])
        return np.array(maps[number][_column(maps[number], "FLUX")][int(index["row"][row])])

    chosen = np.unique(np.linspace(0, dropped.size - 1, COMPARED_ROWS).astype(np.int64))
    different = [int(dropped[i]) for i in chosen
                 if not np.array_equal(cell(int(dropped[i])), cell(int(kept[i])), equal_nan=True)]
    if different:
        where = sorted({Path(files[int(index["table"][row])]).name for row in different})
        warnings.anomaly(f"{len(different)} of {chosen.size} visibilities compared have the time, baseline and source "
                         f"of others in an earlier correlator pass but other values ({', '.join(where)}): another "
                         "pulsar gate, or another correlation? Only the earlier pass is imported; give the files to "
                         "use in [import].files to choose")
    return len(different)


# ---------------------------------------------------------------------------
# Calibration: the state of the reference, row by row
# ---------------------------------------------------------------------------
def _row_keys(time: np.ndarray, ant1: np.ndarray, ant2: np.ndarray, origin: float) -> np.ndarray:
    tick = np.rint((np.asarray(time, dtype=np.float64) - origin) / TIME_TOLERANCE).astype(np.int64)
    return (tick * 4096 + np.asarray(ant1, dtype=np.int64)) * 4096 + np.asarray(ant2, dtype=np.int64)


def copy_state_job(*, path: str, segments: list[dict], reference: list[dict], columns: list[str], engine: str) -> dict:
    """Worker job: give the rows ``segments`` of one part the flags (added to its own) and weights of the same
    integrations and baselines of the ``reference`` runs. A row the reference does not have is flagged."""
    from .msio import open_table, read_run
    small = ["TIME", "ANTENNA1", "ANTENNA2"]
    stats = {"rows": 0, "unmatched": 0, "samples": 0, "flagged_before": 0, "flagged_after": 0}
    handles: dict = {}
    out = open_table(path, readonly=False, engine=engine)

    def opened(run: dict):
        if run["path"] not in handles:
            handles[run["path"]] = open_table(run["path"], engine=engine)
        return handles[run["path"]]

    try:
        for segment in segments:
            origin = float(segment["t_min"])
            runs = [r for r in reference if r["ddid"] == segment["ddid"] and r["t_min"] <= segment["t_max"] + 1.0
                    and r["t_max"] >= segment["t_min"] - 1.0]
            # Where each integration and baseline of the reference is; the large columns are read block by block.
            places = []
            for number, run in enumerate(runs):
                ids = read_run(opened(run), int(run["start"]), int(run["nrow"]), small)
                places.append((_row_keys(ids["TIME"], ids["ANTENNA1"], ids["ANTENNA2"], origin),
                               np.full(int(run["nrow"]), number), np.arange(int(run["nrow"]))))
            keys, number, row = (np.concatenate(p) for p in zip(*places)) if places else (np.zeros(0, np.int64),) * 3
            order = np.argsort(keys, kind="stable")
            keys, number, row = keys[order], number[order], row[order]
            end = int(segment["start"]) + int(segment["nrow"])
            for start in range(int(segment["start"]), end, BLOCK_ROWS):
                _copy_block(out, start, min(BLOCK_ROWS, end - start), origin, (keys, number, row), runs, opened,
                            columns, stats)
    finally:
        out.close()
        for handle in handles.values():
            handle.close()
    return stats


def _copy_block(out, start: int, nrow: int, origin: float, places: tuple, runs: list[dict], opened, columns: list[str],
                stats: dict) -> None:
    """:func:`copy_state_job` for ``nrow`` consecutive rows; ``places`` is the sorted key, the run and the row in it
    of every row of the reference."""
    from .msio import read_run
    keys, number, row = places
    own = read_run(out, start, nrow, ["TIME", "ANTENNA1", "ANTENNA2", "FLAG"])
    flag = np.array(own["FLAG"], dtype=bool)
    stats["flagged_before"] += int(flag.sum())
    wanted = _row_keys(own["TIME"], own["ANTENNA1"], own["ANTENNA2"], origin)
    position = np.minimum(np.searchsorted(keys, wanted), max(keys.size - 1, 0))
    matched = keys[position] == wanted if keys.size else np.zeros(nrow, dtype=bool)
    values: dict = {}
    if matched.any() and not matched.all():              # rows without a counterpart keep their weights
        values = {c: np.array(v) for c, v in read_run(out, start, nrow, columns).items() if c in columns}
    for n in np.unique(number[position[matched]]):
        mine = np.flatnonzero(matched & (number[position] == n)) if keys.size else np.zeros(0, int)
        there = row[position[mine]]
        first, last = int(there.min()), int(there.max())
        theirs = read_run(opened(runs[n]), int(runs[n]["start"]) + first, last - first + 1, ["FLAG"] + columns)
        flag[mine] |= np.asarray(theirs["FLAG"], dtype=bool)[there - first]
        for column in columns:
            source = np.asarray(theirs[column])
            if column not in values:
                values[column] = np.zeros((nrow,) + source.shape[1:], dtype=source.dtype)
            values[column][mine] = source[there - first]
    flag[~matched] = True
    for column, data in values.items():
        out.putcol(column, data, start)
    out.putcol("FLAG", flag, start)
    out.putcol("FLAG_ROW", flag.reshape(nrow, -1).all(axis=1), start)
    stats["rows"] += nrow
    stats["unmatched"] += int((~matched).sum())
    stats["samples"] += int(flag.size)
    stats["flagged_after"] += int(flag.sum())


def follow_reference(ms, main_ms, source: str, reference: str, *, flag_version: str = "",
                     workers: Optional[int] = None) -> dict:
    """Give the phase centre ``source`` in ``ms`` the flags, weights and calibration ``reference`` has in ``main_ms``.

    The flags of the reference are added to those the import gave ``ms`` (``flag_version``, restored first, so that
    the call can be repeated), the weight columns are copied, and the chain recorded for the reference
    (:mod:`vlbipy.solvers.corrected`) is recorded for ``source`` with the table fields already chosen: the readers
    and the split of ``ms`` then calibrate it with the tables of the reference.

    Returns
    -------
    dict
        ``tables`` (names, in order), ``rows``, ``unmatched`` rows (flagged: the reference does not have them),
        ``samples``, ``flagged_before`` and ``flagged_after``.
    """
    from . import corrected
    from .apply import normalise_entries
    from .flagmanager import list_versions, restore_version
    from .msio import read_setup
    ms, main_ms = Path(ms), Path(main_ms)
    main_setup = read_setup(main_ms)
    field, main_field = read_setup(ms)["field_names"].index(source), main_setup["field_names"].index(reference)
    chain = corrected.load_record(main_ms)["fields"].get(main_field)
    if not chain or not chain.get("entries"):
        raise ValueError(f"no calibration is recorded for {reference} in {main_ms.name}")
    if flag_version and flag_version in [name for name, _ in list_versions(ms)]:
        restore_version(ms, flag_version)
    stats = copy_state(ms, main_ms, source, reference, workers=workers)
    # The table fields ("nearest" included) are resolved for the reference, not for the position of this source.
    entries = normalise_entries(corrected.frozen_entries(main_ms, chain), calwt=True, field_dirs=main_setup["field_dirs"],
                                target_field=main_field)
    corrected.record_deferred(ms, {field: entries}, parang=bool(chain["parang"]), write_flags=bool(chain["write_flags"]))
    if not chain.get("weights", True):
        corrected.weights_set(ms, [field])
    stats["tables"] = [Path(e["path"]).name for e in chain["entries"]]
    return stats


def copy_state(ms, main_ms, source: str, reference: str, *, workers: Optional[int] = None) -> dict:
    """Add the flags of ``reference`` in ``main_ms`` to those of ``source`` in ``ms`` and copy its weights, integration
    by integration and baseline by baseline; returns the counts of :func:`follow_reference`."""
    from .msio import read_layout, read_setup, select_runs, table_engine
    from .workers import run_jobs
    ms, main_ms = Path(ms), Path(main_ms)
    engine = table_engine()
    setup, main_setup = read_setup(ms), read_setup(main_ms)
    for key in ("antenna_names", "ddid_to_spw"):
        if list(setup[key]) != list(main_setup[key]):
            raise ValueError(f"{ms.name} and {main_ms.name} differ in {key}")
    field, main_field = setup["field_names"].index(source), main_setup["field_names"].index(reference)
    layout, main_layout = read_layout(ms), read_layout(main_ms)
    columns = [c for c in STATE_COLUMNS if c in layout["columns"] and c in main_layout["columns"]]

    def runs(of: dict, wanted: int) -> list[dict]:
        chosen = select_runs(of, fields={wanted})
        return [{"path": of["parts"][int(of["part"][i])], **{c: of[c][i].item() for c in ("start", "nrow", "ddid",
                                                                                        "t_min", "t_max")}}
                for i in chosen]

    theirs, by_part = runs(main_layout, main_field), {}
    for run in runs(layout, field):
        by_part.setdefault(run["path"], []).append(run)
    reports = run_jobs("vlbipy.solvers.phase_centres:copy_state_job",
                       [{"path": path, "segments": segments, "reference": theirs, "columns": columns, "engine": engine}
                        for path, segments in sorted(by_part.items())], workers,
                       desc=f"{source}: flags and weights of {reference}")
    return {name: sum(r[name] for r in reports) for name in ("rows", "unmatched", "samples", "flagged_before",
                                                             "flagged_after")}


def reference_signature(main_ms, reference: str, split) -> list:
    """Changes whenever the calibration of ``reference`` or its split does: the phase centres are then made again."""
    from . import corrected
    from .msio import read_setup
    field = read_setup(main_ms)["field_names"].index(reference)
    chain = corrected.load_record(main_ms)["fields"].get(field) or {}
    files = [p for p in Path(split).rglob("*") if p.is_file() and p.name != "table.lock"] if split else []
    return [str(chain.get("digest", "")), max((p.stat().st_mtime_ns for p in files), default=0)]
