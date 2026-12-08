"""What the DATA of a per-source split holds: the calibration chain it was split with, and what was applied since.

A source is split once (:func:`vlbipy.solvers.split.split`, calibrated while read). The tables solved after it —
the self-calibration of the calibrators, the amplitude corrections they agree on, the joint models of a
campaign — are gains with one value per subband, which apply to the averaged rows as they would have to the
rows averaged into them. So instead of splitting the source again from the parent measurement set (a pass over
all of its rows: about 50 minutes for a 400 GB global epoch on a disk array), the split is brought up to date in
place with those tables alone (:func:`vlbipy.solvers.applycal.apply_in_place`).

The record (:data:`RECORD`, inside the split) keeps the parent, its field, the averaging, and the identity of
every table of the chain the data hold. :func:`update` applies the tables the current chain of the field has
and the record lacks, when it can:

* the parent and the averaging are the same;
* every table of the recorded chain is still in the current one, unchanged (a table re-solved or removed
  needs the data as they were before it: a new split);
* every new table has no frequency axis (G or T Jones with one value per subband) — a delay, a bandpass or a
  dispersive term cannot be applied once the channels are averaged.

The flags of the parent are not compared: what flags the parent after the split must flag the split as well
(:meth:`vlbipy.namespaces.FlagNamespace.phaseref_gaps` does), and the calibration flags of the new tables are
written to the split by the application itself. A record cut short by a failure (``state`` "updating") is never
trusted: the source is split again.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Optional

from ..logging_utils import get_logger

logger = get_logger()

#: The record, inside the split.
RECORD = ".vlbipy_split.json"
#: Table kinds that apply after the channels are averaged (when they have one value per subband).
AVERAGED_KINDS = ("G Jones", "T Jones")


def _path(split) -> Path:
    return Path(split) / RECORD


def load(split) -> Optional[dict]:
    """The record of ``split``, or None."""
    try:
        return json.loads(_path(split).read_text())
    except (OSError, ValueError):
        return None


def _save(split, record: dict) -> None:
    path = _path(split)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1))
    os.replace(temporary, path)


def forget(split) -> None:
    """Drop the record (the data are not known to hold any recorded chain)."""
    try:
        _path(split).unlink()
    except FileNotFoundError:
        pass


def _identity(ms, entry: dict) -> str:
    """One table of a chain, as applied: its version (the frozen copy, else path and file signature) and options."""
    from .corrected import table_signature
    if entry.get("frozen"):
        version = Path(entry["frozen"]).parent.name
    else:
        version = hashlib.blake2b(json.dumps([entry["path"], table_signature(entry["path"])]).encode(),
                                  digest_size=8).hexdigest()
    options = [entry.get("interp"), entry.get("spwmap"), entry.get("gainfield"), entry.get("calwt")]
    return f"{version}:{json.dumps(options, sort_keys=True)}"


def _field_chain(ms, field_id: int) -> Optional[dict]:
    """The chain the corrected data of ``field_id`` of ``ms`` hold or are read with (None when not known)."""
    from .corrected import load_record
    chain = load_record(ms)["fields"].get(int(field_id))
    if not chain or str(chain.get("digest", "")).startswith("external:"):
        return None
    return chain


def record_split(split, ms, field_id: int, *, chanbin: int, timebin: float) -> Optional[dict]:
    """Note that ``split`` was just made from field ``field_id`` of ``ms`` (its corrected data) with this averaging.

    When the calibration of that field is not known (no record in ``ms``, or written by something else) the
    split gets no record, and is split again whenever it has to change.
    """
    chain = _field_chain(ms, field_id)
    if chain is None:
        forget(split)
        return None
    record = {"ms": str(Path(ms).absolute()), "field_id": int(field_id), "chanbin": int(chanbin),
              "timebin": float(timebin), "parang": bool(chain.get("parang")),
              "write_flags": bool(chain.get("write_flags")),
              "tables": [_identity(ms, e) for e in chain["entries"]], "state": "ok"}
    _save(split, record)
    return record


def _averaged_kind(path) -> bool:
    """Whether the table at ``path`` applies to channel-averaged data (no frequency axis)."""
    from .apply import load_caltable
    table = load_caltable(str(path))
    return table.kind in AVERAGED_KINDS and table.param.shape[1] == 1


def plan(split, ms, field_id: int, *, chanbin: int, timebin: float) -> tuple[Optional[list], str]:
    """The entries to apply to bring ``split`` up to the current chain of its field: ``(entries, why)``.

    ``entries`` is ``[]`` when the split is up to date, a list of chain entries (as in the record of ``ms``,
    frozen tables resolved) to apply, or None when it has to be split again; ``why`` says why not.
    """
    from .corrected import frozen_entries
    record = load(split)
    if record is None:
        return None, "it has no record of its calibration"
    if record.get("state") != "ok":
        return None, "its last update did not finish"
    if record.get("ms") != str(Path(ms).absolute()) or int(record.get("field_id", -1)) != int(field_id):
        return None, "it was split from another measurement set or field"
    if int(record.get("chanbin", -1)) != int(chanbin) or float(record.get("timebin", -1)) != float(timebin):
        return None, "the averaging changed"
    chain = _field_chain(ms, field_id)
    if chain is None:
        return None, "the calibration of its field is not known"
    if bool(chain.get("parang")) != record["parang"] or bool(chain.get("write_flags")) != record["write_flags"]:
        return None, "the application options changed"
    current = [_identity(ms, e) for e in chain["entries"]]
    missing = Counter(record["tables"]) - Counter(current)
    if missing:
        return None, "a table it was calibrated with changed or was removed"
    extra = Counter(current) - Counter(record["tables"])
    entries = []
    for identity, entry in zip(current, frozen_entries(ms, chain)):
        if extra[identity] > 0:
            extra[identity] -= 1
            entries.append(entry)
    for entry in entries:
        if not _averaged_kind(entry["path"]):
            return None, f"{Path(entry['path']).name} does not apply to averaged channels"
    return entries, ""


def update(split, ms, field_id: int, *, chanbin: int, timebin: float, workers: Optional[int] = None) -> Optional[dict]:
    """Bring ``split`` up to the current chain of its field in place; None when it has to be split again.

    Returns the statistics of :func:`vlbipy.solvers.applycal.apply_in_place` plus ``tables`` (the names of the
    tables applied; none when it was up to date) and ``why`` (when None is returned, as a log line).
    """
    from .apply import normalise_entries
    from .applycal import apply_in_place
    from .msio import read_layout, read_setup
    entries, why = plan(split, ms, field_id, chanbin=chanbin, timebin=timebin)
    if entries is None:
        logger.info("split: {} is split again: {}", Path(split).name, why)
        return None
    names = [Path(e["path"]).name for e in entries]
    if not entries:
        return {"rows": 0, "tables": [], "seconds": 0.0}
    setup = read_setup(ms)
    # Resolved against the parent ("nearest" table fields are those nearest the source there).
    tuples = normalise_entries(entries, calwt=True, field_dirs=setup["field_dirs"], target_field=int(field_id))
    record = load(split)
    record["state"] = "updating"
    _save(split, record)
    fields = sorted({int(f) for f in read_layout(split)["field"]})
    write_flags = record["write_flags"]
    stats = apply_in_place(split, {f: tuples for f in fields}, applymode="calflagstrict" if write_flags else "calonly",
                           workers=workers)
    chain = _field_chain(ms, field_id)
    record.update(tables=[_identity(ms, e) for e in chain["entries"]], state="ok")
    _save(split, record)
    stats["tables"] = names
    return stats
