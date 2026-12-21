"""Weight and sigma spectra that hold one value per row: read from WEIGHT and SIGMA instead.

A measurement set's WEIGHT_SPECTRUM and SIGMA_SPECTRUM are as large as half of DATA each, and as vlbipy writes them
(the importer, ``statwt``, the weight reset) every channel of a row usually holds the row's WEIGHT and SIGMA: ES116A,
ES123A and RSM07 after their reweighting, every row; after the import, SIGMA_SPECTRUM (WEIGHT, the inverse square of
SIGMA, then differs from the spectrum in the last bit). A writer that has checked this records which spectra do in
the table (:func:`mark`); the native reader then answers a read of one with its per-row column repeated over the
channels (:class:`vlbipy.casacore_format.table.Table`): the same values, a hundredth of the bytes from disk.

The record holds the size, modification time and inode of every file of the four columns' data managers, and is
honoured only while they are unchanged (:func:`flat_spectra`): any write to one of those columns - by vlbipy, by CASA
or by anything else - makes the spectra be read from disk again until a writer records them anew. A table
copied file by file gets new inodes and loses the record with them.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

#: The spectrum columns and the per-row column each one repeats when the table records it.
PAIRS = {"WEIGHT_SPECTRUM": "WEIGHT", "SIGMA_SPECTRUM": "SIGMA"}
#: The record, in the table directory (casacore ignores the files it does not know).
MARKER = "vlbipy_flat_spectra.json"


def _manager_files(table) -> list[Path]:
    """The files of the data managers that store WEIGHT, SIGMA and the spectra of ``table``."""
    names = set(table.colnames())
    seqnrs = sorted({table.dat.column(name).seqnr for name in (*PAIRS, *PAIRS.values()) if name in names})
    files = []
    for seqnr in seqnrs:
        pattern = re.compile(rf"table\.f{seqnr}(i|_TSM\d+)?")
        files += sorted(p for p in table.path.iterdir() if pattern.fullmatch(p.name))
    return files


def _stamp(table) -> dict:
    """Size, modification time [ns] and inode of each of those files, and the row count."""
    stamp = {"nrow": int(table.nrows())}
    for path in _manager_files(table):
        info = os.stat(path)
        stamp[path.name] = [int(info.st_size), int(info.st_mtime_ns), int(info.st_ino)]
    return stamp


def flat_spectra(table) -> frozenset:
    """The spectra that ``table`` (a plain native :class:`~vlbipy.casacore_format.table.Table`) records as holding one
    value per row, when none of the files of the weights changed since; empty otherwise."""
    if getattr(table, "parts", None) or not any(name in table.colnames() for name in PAIRS):
        return frozenset()
    try:
        record = json.loads((table.path / MARKER).read_text())
        if record.get("stamp") != _stamp(table):
            return frozenset()
    except (OSError, ValueError, AttributeError):
        return frozenset()
    return frozenset(name for name in record.get("spectra", []) if name in PAIRS and name in table.colnames())


def mark(path, spectra) -> None:
    """Record that every row of each of ``spectra`` (names in :data:`PAIRS`) of table ``path`` holds its WEIGHT or
    SIGMA in every channel; nothing recorded when ``spectra`` is empty.

    Called by a writer that has made sure of it, after closing the table (its files are then final)."""
    from .table import Table
    spectra = sorted(set(spectra) & set(PAIRS))
    if not spectra:
        clear(path)
        return
    with Table(path) as table:
        if table.parts or not set(spectra) <= set(table.colnames()):
            return
        record = {"spectra": spectra, "stamp": _stamp(table)}
    target = Path(path) / MARKER
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(record))
    os.replace(temporary, target)


def clear(path) -> None:
    """Forget the record of table ``path`` (the spectra are read from disk)."""
    (Path(path) / MARKER).unlink(missing_ok=True)


def repeats(spectrum: np.ndarray, per_row: np.ndarray) -> bool:
    """Whether the cells ``spectrum`` ``(nrow, nchan, ncorr)`` hold ``per_row`` ``(nrow, ncorr)`` in every channel."""
    spectrum, per_row = np.asarray(spectrum), np.asarray(per_row)
    if spectrum.ndim != 3 or per_row.shape != (spectrum.shape[0], spectrum.shape[2]):
        return False
    return bool(np.array_equal(spectrum, np.broadcast_to(per_row[:, None, :], spectrum.shape)))
