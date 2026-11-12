"""The flags as every pipeline step found them, so a re-run from a step can start from the same flags.

Flags only accumulate: ``--from-step fringefit`` re-runs the fringe fit and everything after it, but on the
flags the *last* run left, so every flagging step after it flags a second time on top of its own earlier output
(and a fix to a flagging step cannot be judged at all). So at the start of each step of
:data:`vlbipy.observation.STEP_ORDER` the pipeline keeps the flags of the measurement set as a CASA flag
version (``<vis>.flagversions/flags.pipeline_<step>``, restorable by CASA's ``flagmanager`` too), and
``--restore-flags`` puts back the version of the step the run starts from.

Most steps do not change a flag (the calibration solves), so a snapshot identical to the previous one is not
written again: ``pipeline_snapshots.json`` next to the versions maps each step to the version that holds its flags
and the content digest that decides it. A snapshot costs one read of FLAG (a few seconds, 360 MB on disk for
an 11.8-million-row EVN Multi-MS), and only steps that flagged something cost the disk space.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .logging_utils import get_logger

logger = get_logger()

#: Prefix of the flag versions written here (the rest of the name is the step).
PREFIX = "pipeline_"
#: The map of step -> version and digest, inside ``<vis>.flagversions``.
INDEX_NAME = "pipeline_snapshots.json"
#: Rows read at a time while hashing.
_BLOCK_ROWS = 100_000


def _index_path(vis) -> Path:
    from .solvers.flagmanager import versions_dir
    return versions_dir(vis) / INDEX_NAME


def load_index(vis) -> dict:
    """``{step: {"version": name, "digest": hex, "time": iso}}`` for ``vis`` (empty when none)."""
    path = _index_path(vis)
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read {} ({}); flag snapshots are ignored", path, exc)
        return {}


def _write_index(vis, index: dict) -> None:
    path = _index_path(vis)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(index, indent=1, sort_keys=True))
    temporary.replace(path)


def flag_digest(vis) -> str:
    """Content digest of FLAG and FLAG_ROW of every row of ``vis`` (the parts of a Multi-MS in order)."""
    from .casacore_format.table import Table
    from .solvers.flagmanager import _parts
    hasher = hashlib.blake2b(digest_size=20)
    for part in _parts(vis):
        with Table(part) as table:
            nrow = table.nrows()
            for start in range(0, nrow, _BLOCK_ROWS):
                count = min(_BLOCK_ROWS, nrow - start)
                block = np.ascontiguousarray(table.getcol("FLAG", start, count), dtype=bool)
                hasher.update(str(block.shape).encode())
                hasher.update(np.packbits(block.reshape(-1)).tobytes())
                hasher.update(np.packbits(np.asarray(table.getcol("FLAG_ROW", start, count), dtype=bool)).tobytes())
    return hasher.hexdigest()


def snapshot(vis, step: str) -> Optional[str]:
    """Keep the flags of ``vis`` as they are at the start of ``step``; returns the version holding them.

    When they equal those of the snapshot taken last, the step points at that version and nothing is written.
    Never raises: a snapshot that cannot be taken is logged and the step runs without one (None).
    """
    from .solvers import flagmanager
    vis = Path(vis)
    if not vis.is_dir():
        return None
    started = time.perf_counter()
    try:
        index = load_index(vis)
        digest = flag_digest(vis)
        existing = {name for name, _ in flagmanager.list_versions(vis)}
        same = next((entry["version"] for entry in sorted(index.values(), key=lambda e: e.get("time", ""),
                                                           reverse=True)
                     if entry.get("digest") == digest and entry.get("version") in existing), None)
        version = same or f"{PREFIX}{step}"
        if same is None:
            if version in existing:
                # Another step's entry may point to it (deduplicated): never rewrite a version under it.
                if any(entry.get("version") == version for name, entry in index.items() if name != step):
                    number = 2
                    while f"{version}.{number}" in existing:
                        number += 1
                    version = f"{version}.{number}"
                else:
                    flagmanager.delete_version(vis, version)
            flagmanager.save_version(vis, version, f"flags at the start of pipeline step {step}")
        index[step] = {"version": version, "digest": digest,
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _write_index(vis, index)
        logger.info("flag snapshot before {}: {} ({:.1f} s)", step,
                    f"unchanged since {same.removeprefix(PREFIX)}" if same else f"saved as {version}",
                    time.perf_counter() - started)
        return version
    except Exception as exc:  # noqa: BLE001 - a snapshot is a safety net; the step must still run
        logger.warning("could not keep the flags before {} ({}); --restore-flags cannot return to them",
                       step, exc)
        return None


def version_for(vis, step: str, order: list[str]) -> tuple[Optional[str], str]:
    """The flag version to restore for a run starting at ``step``, and the step it was taken at.

    That is the snapshot of ``step`` itself, else of the closest step before it that has one (the steps between
    them did not run with snapshots: their flags are lost, so the earlier ones are the best available), else
    the as-imported flags when ``step`` comes before any flagging. ``(None, "")`` when there is nothing.
    """
    from .backends.casa import IMPORT_FLAG_VERSION
    from .solvers import flagmanager
    index = load_index(vis)
    existing = {name for name, _ in flagmanager.list_versions(vis)}
    candidates = order[:order.index(step) + 1] if step in order else [step]
    for name in reversed(candidates):
        version = index.get(name, {}).get("version")
        if version in existing:
            return version, name
    if IMPORT_FLAG_VERSION in existing:
        return IMPORT_FLAG_VERSION, "import_data"
    return None, ""


def forget_after(vis, step: str, order: list[str]) -> list[str]:
    """Drop the snapshots of the steps after ``step`` (they describe a run that is being redone); returns the
    versions deleted. ``step``'s own is kept: it is what ``--restore-flags`` returns to. A version still
    referenced by a kept step stays.
    """
    from .solvers import flagmanager
    if not Path(vis).is_dir():
        return []
    index = load_index(vis)
    if not index:
        return []
    later = set(order[order.index(step) + 1:]) if step in order else set()
    dropped = {name: index.pop(name) for name in list(index) if name in later}
    kept_versions = {entry["version"] for entry in index.values()}
    deleted = []
    for entry in dropped.values():
        version = entry.get("version")
        if version and version.startswith(PREFIX) and version not in kept_versions and version not in deleted:
            try:
                flagmanager.delete_version(vis, version)
                deleted.append(version)
            except (OSError, ValueError) as exc:
                logger.debug("could not delete flag version {}: {}", version, exc)
    _write_index(vis, index)
    return deleted


def forget_all(vis) -> list[str]:
    """Drop every pipeline snapshot of ``vis`` (a ``--scratch`` run starts a new history)."""
    from .solvers import flagmanager
    if not Path(vis).is_dir():
        return []
    deleted = []
    for name, _ in flagmanager.list_versions(vis):
        if name.startswith(PREFIX):
            flagmanager.delete_version(vis, name)
            deleted.append(name)
    path = _index_path(vis)
    if path.is_file():
        path.unlink()
    return deleted


#: Temporary flag version: the flags as ``flag.apriori`` found them.
APRIORI_START = "apriori_start"


def record_apriori(vis, start: Optional[str] = APRIORI_START) -> Optional[str]:
    """Save the a-priori flags of ``vis`` as :data:`~vlbipy.solvers.flagdata.APRIORI_FLAG_VERSION`.

    They are the flags of the import plus what ``flag.apriori`` newly flagged (the current flags that the
    version ``start``, saved just before it, did not have). Flags a previous run left in place (a re-run
    without ``--restore-flags``) are therefore not counted as a priori. Without ``start`` the current flags are
    taken as they are. Returns the version name, or None when it could not be saved (logged; the flag
    statistics then count over all recorded data).
    """
    from .backends.casa import IMPORT_FLAG_VERSION
    from .casacore_format.table import Table
    from .solvers import flagmanager
    from .solvers.flagdata import APRIORI_FLAG_VERSION
    vis = Path(vis)
    if not vis.is_dir():
        return None
    folder = flagmanager.versions_dir(vis)
    existing = {name for name, _ in flagmanager.list_versions(vis)}
    try:
        if APRIORI_FLAG_VERSION in existing:
            flagmanager.delete_version(vis, APRIORI_FLAG_VERSION)
        target = flagmanager.save_version(vis, APRIORI_FLAG_VERSION,
                                          "a-priori flags (import + observatory flag file): left out of the "
                                          "flag statistics")
        sources = [Table(folder / f"flags.{name}") for name in (start, IMPORT_FLAG_VERSION)
                   if name and name in existing]
        before = sources[0] if start and start in existing else None
        imported = next((t for t in sources if t is not before), None)
        if before is None and imported is None:
            return APRIORI_FLAG_VERSION
        try:
            with Table(target, readonly=False) as out:
                nrow = out.nrows()
                for row in range(0, nrow, _BLOCK_ROWS):
                    count = min(_BLOCK_ROWS, nrow - row)
                    flag = np.asarray(out.getcol("FLAG", row, count), dtype=bool)
                    flag_row = np.asarray(out.getcol("FLAG_ROW", row, count), dtype=bool)
                    if before is not None:
                        flag &= ~np.asarray(before.getcol("FLAG", row, count), dtype=bool)
                        flag_row &= ~np.asarray(before.getcol("FLAG_ROW", row, count), dtype=bool)
                    if imported is not None:
                        flag |= np.asarray(imported.getcol("FLAG", row, count), dtype=bool)
                        flag_row |= np.asarray(imported.getcol("FLAG_ROW", row, count), dtype=bool)
                    out.putcol("FLAG", flag, row)
                    out.putcol("FLAG_ROW", flag_row, row)
        finally:
            for table in sources:
                table.close()
        return APRIORI_FLAG_VERSION
    except Exception as exc:  # noqa: BLE001 - statistics only: the flags themselves are applied already
        logger.warning("could not save the a-priori flags of {} ({}); the flag statistics will include them",
                       vis.name, exc)
        return None
    finally:
        if start == APRIORI_START and APRIORI_START in {name for name, _ in flagmanager.list_versions(vis)}:
            flagmanager.delete_version(vis, APRIORI_START)
