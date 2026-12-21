"""Put a measurement set back to the state its import left it in (the ``--scratch`` reset), without CASA.

What a run added to the main table is taken away rather than rewritten:

* CORRECTED_DATA and MODEL_DATA are removed. No import writes them, and every step that needs one creates it
  (:func:`vlbipy.solvers.applycal.ensure_column`; a solver with no model column uses a 1 Jy point source, as
  CASA's do). Rewriting them instead, as ``clearcal`` does, writes twice the size of DATA: 70 minutes for a
  250 GB Multi-MS, and three epochs reset side by side took more than two hours.
* the weights (WEIGHT, SIGMA and, where the import writes them, WEIGHT_SPECTRUM and SIGMA_SPECTRUM) are
  computed again by the import's rule. ``applycal`` and ``statwt`` leave them holding the previous run's
  calibration and noise, and the fringe fit and the bandpass, which come before the reweighting, would
  otherwise solve with them.

The flags must already be those of the import (the ``as_imported`` flag version restored, ``zero_from="flag"``):
a sample flagged there gets weight 0, any other the nominal weight. Without them (``zero_from="data"``) a sample
that holds no data (a zero visibility) gets weight 0 instead, at the cost of a read of DATA.

Two conventions, after the importer that wrote the measurement set:

* ``spectra=True``, vlbipy's importer (:func:`vlbipy.solvers.idi_import.convert_block`): WEIGHT_SPECTRUM =
  VIS_SCAL x integration time x channel width x 2 for a cross-correlation (x 1 for an autocorrelation),
  SIGMA_SPECTRUM = 1 / sqrt(WEIGHT_SPECTRUM) (1 where that is 0), SIGMA the lower median of SIGMA_SPECTRUM over
  the channels (casacore's median, which ``partition`` uses) and WEIGHT = 1 / SIGMA^2. The correlator's weight of
  each sample (the fraction of the integration with valid data) and VIS_SCAL are not kept in the measurement set:
  both are taken as 1 (an EVN integration the correlator filled only in part gets the full weight).
* ``spectra=False``, CASA's ``importfitsidi``: no WEIGHT_SPECTRUM or SIGMA_SPECTRUM (removed), WEIGHT = 2 x
  channel width x integration time on a correlation with any sample of weight, 0 otherwise, SIGMA =
  1 / sqrt(WEIGHT) (1 where it is 0).

The parts of a Multi-MS are reset by parallel worker processes, each on its own table: casacore's ConcatTable,
which is what a Multi-MS is, cannot remove a column, and the Multi-MS's columns are those of its parts.
"""
from __future__ import annotations

import time as _time
from pathlib import Path
from typing import Optional

import numpy as np

from ..casacore_format import flatspectra
from ..logging_utils import get_logger
from .msio import compiled_engine, ms_parts, open_table, table_engine
from .workers import run_jobs

logger = get_logger()

#: Rows per read/write block (64 channels x 4 correlations: 13 MB of flags, 2 x 51 MB of weights).
RESET_ROWS = 50_000
#: Columns no import writes: removed.
SCRATCH_COLUMNS = ("CORRECTED_DATA", "MODEL_DATA")
#: Per-channel weights, kept (and rewritten) only for an importer that writes them.
SPECTRUM_COLUMNS = ("WEIGHT_SPECTRUM", "SIGMA_SPECTRUM")


def remove_columns(path, names, *, engine: Optional[str] = None) -> list[str]:
    """Remove the columns ``names`` that table ``path`` has; returns those removed. A column with a storage
    manager of its own takes its files with it. The native engine removes only such columns (all that vlbipy and
    CASA add are); one sharing its storage manager is removed with the casacore library."""
    if (engine or table_engine()) == "native":
        from ..casacore_format.table import Table
        from ..casacore_format.tabledat import UnsupportedTable
        try:
            with Table(path, readonly=False) as table:
                present = [name for name in names if name in table.colnames()]
                if present:
                    table.remove_columns(present)
            return present
        except UnsupportedTable as exc:
            logger.debug("reset: {}; removing the columns with {}", exc, compiled_engine())
    if compiled_engine() == "casacore":
        from .msio import casacore_tables
        table = casacore_tables().table(str(path), readonly=False, ack=False)
        try:
            present = [name for name in names if name in table.colnames()]
            if present:
                table.removecols(present)
        finally:
            table.close()
        return present
    import casatools
    table = casatools.table()
    if not table.open(str(path), nomodify=False):
        raise OSError(f"could not open {path} to remove columns")
    try:
        present = [name for name in names if name in table.colnames()]
        if present and table.removecols(present) is False:
            raise OSError(f"could not remove {', '.join(present)} from {path}")
    finally:
        table.close()
    return present


def channel_widths_by_ddid(path, *, engine: str) -> np.ndarray:
    """Channel width in Hz of every DATA_DESC_ID of table ``path`` (the first channel of its spectral window)."""
    path = Path(path)
    handle = open_table(path / "SPECTRAL_WINDOW", engine=engine)
    try:
        widths = np.array([abs(float(np.ravel(handle.getcol("CHAN_WIDTH", row, 1))[0]))
                           for row in range(handle.nrows())])
    finally:
        handle.close()
    handle = open_table(path / "DATA_DESCRIPTION", engine=engine)
    try:
        spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID")).reshape(-1).astype(int)
    finally:
        handle.close()
    return widths[spw_ids]


def import_weights(recorded: np.ndarray, nominal: np.ndarray, *, spectra: bool) -> dict:
    """The weights an import gives rows of samples.

    Parameters
    ----------
    recorded : numpy.ndarray of bool
        (nrow, nchan, ncorr): the samples that carry weight (not flagged by the import, or not zero).
    nominal : numpy.ndarray
        (nrow,): the weight of one full sample of each row (see the module docstring).
    spectra : bool
        vlbipy's importer (per-channel weights, WEIGHT from their median) or CASA's (WEIGHT only).

    Returns
    -------
    dict
        WEIGHT, SIGMA (nrow, ncorr) and, with ``spectra``, WEIGHT_SPECTRUM, SIGMA_SPECTRUM (nrow, nchan, ncorr),
        all float32.
    """
    if spectra:
        # As convert_block: the weight (here 1) x the factor in float64, then float32.
        spectrum = np.where(recorded, nominal.astype(np.float64)[:, None, None], 0.0).astype(np.float32)
        with np.errstate(divide="ignore"):
            sigma_spectrum = np.where(spectrum > 0.0, np.float32(1.0) / np.sqrt(spectrum),
                                      np.float32(1.0)).astype(np.float32)
        nchan = spectrum.shape[1]
        sigma = np.sort(sigma_spectrum, axis=1)[:, (nchan - 1) // 2, :]           # casacore median: lower middle
        weight = (np.float32(1.0) / (sigma * sigma)).astype(np.float32)
        return {"WEIGHT_SPECTRUM": spectrum, "SIGMA_SPECTRUM": sigma_spectrum, "WEIGHT": weight, "SIGMA": sigma}
    weight = np.where(recorded.any(axis=1), nominal.astype(np.float64)[:, None], 0.0).astype(np.float32)
    with np.errstate(divide="ignore"):
        sigma = np.where(weight > 0, np.float32(1.0) / np.sqrt(weight), np.float32(1.0)).astype(np.float32)
    return {"WEIGHT": weight, "SIGMA": sigma}


def reset_part_job(*, path: str, engine: str, chunk_rows: int, spectra: bool, zero_from: str) -> dict:
    """Worker job: :func:`reset_to_import` on one table part."""
    removed = remove_columns(path, SCRATCH_COLUMNS + (() if spectra else SPECTRUM_COLUMNS), engine=engine)
    widths = channel_widths_by_ddid(path, engine=engine)
    handle = open_table(path, readonly=False, engine=engine)
    empty = cells = 0
    try:
        nrow = handle.nrows()
        written = [name for name in SPECTRUM_COLUMNS if name in handle.colnames()] if spectra else []
        repeating = set(written)            # every row is written: recorded for the native reader if they repeat
        for start in range(0, nrow, chunk_rows):
            count = min(chunk_rows, nrow - start)
            if zero_from == "flag":
                recorded = ~np.asarray(handle.getcol("FLAG", start, count), dtype=bool)
            else:
                recorded = np.asarray(handle.getcol("DATA", start, count)) != 0
            exposure = np.asarray(handle.getcol("EXPOSURE", start, count), dtype=np.float64).reshape(-1)
            ddid = np.asarray(handle.getcol("DATA_DESC_ID", start, count)).reshape(-1).astype(int)
            if spectra:
                cross = (np.asarray(handle.getcol("ANTENNA1", start, count)).reshape(-1)
                         != np.asarray(handle.getcol("ANTENNA2", start, count)).reshape(-1))
                nominal = np.where(cross, 2.0, 1.0) * exposure * widths[ddid]
            else:
                nominal = 2.0 * exposure * widths[ddid]
            weights = import_weights(recorded, nominal, spectra=spectra)
            for name in ("WEIGHT", "SIGMA", *written):
                handle.putcol(name, weights[name], start)
            repeating = {name for name in repeating
                         if flatspectra.repeats(weights[name], weights[flatspectra.PAIRS[name]])}
            # A correlation without any sample of weight: WEIGHT 0 (CASA's import), or 1 (vlbipy's, whose WEIGHT
            # comes from the median SIGMA_SPECTRUM, 1 where the weight is 0); its samples carry weight 0 either way.
            empty += int((~recorded.any(axis=1)).sum())
            cells += int(weights["WEIGHT"].size)
    finally:
        handle.close()
    flatspectra.mark(path, repeating)
    return {"rows": nrow, "removed": removed, "spectra": written, "empty": empty, "cells": cells}


def reset_to_import(ms, *, spectra: bool, zero_from: str = "flag", workers: Optional[int] = None,
                    chunk_rows: int = RESET_ROWS) -> dict:
    """Remove the columns a run added to ``ms`` and give it the weights of its import (see the module docstring).

    Parameters
    ----------
    ms : path
        The measurement set or Multi-MS (modified in place), its flags already those of the import when
        ``zero_from`` is "flag".
    spectra : bool
        Rebuild WEIGHT_SPECTRUM and SIGMA_SPECTRUM by vlbipy's importer's rule (True), or remove them and set
        WEIGHT and SIGMA as CASA's ``importfitsidi`` does (False).
    zero_from : str
        "flag": weight 0 where the import flagged; "data": where the visibility is zero (reads DATA).
    workers : int
        Worker processes (default: the pool's size).
    chunk_rows : int
        Rows per read/write block.

    Returns
    -------
    dict
        ``rows``, ``parts``, ``removed`` (columns), ``spectra`` (whether they were rewritten), ``empty_fraction``
        (of the row/correlation cells without any sample of weight) and ``seconds``.
    """
    from . import corrected
    if zero_from not in ("flag", "data"):
        raise ValueError(f"zero_from must be 'flag' or 'data', not {zero_from!r}")
    started = _time.perf_counter()
    engine = table_engine()
    jobs = [{"path": part, "engine": engine, "chunk_rows": int(chunk_rows), "spectra": bool(spectra),
             "zero_from": zero_from} for part in ms_parts(ms)]
    results = run_jobs("vlbipy.solvers.reset:reset_part_job", jobs, workers, desc=f"reset {Path(ms).name}")
    corrected.forget(ms)
    removed = sorted({name for r in results for name in r["removed"]})
    rewritten = bool(results) and all(r["spectra"] for r in results)
    report = {"rows": int(sum(r["rows"] for r in results)), "parts": len(jobs), "removed": removed,
              "spectra": rewritten,
              "empty_fraction": sum(r["empty"] for r in results) / max(sum(r["cells"] for r in results), 1),
              "seconds": _time.perf_counter() - started}
    logger.info("reset[native]: {} — {}; weights of the import ({}) on {} row(s) in {} part(s), {:.0%} of the "
                "row/correlation cells without a sample of weight ({}), {:.1f}s", Path(ms).name,
                f"removed {', '.join(removed)}" if removed else "no column to remove",
                "per channel, WEIGHT from their median" if rewritten else
                ("WEIGHT and SIGMA; the per-channel weights removed" if not spectra else
                 "WEIGHT and SIGMA; no per-channel weight columns"),
                report["rows"], report["parts"], report["empty_fraction"],
                "flagged by the import" if zero_from == "flag" else "zero visibilities", report["seconds"])
    return report
