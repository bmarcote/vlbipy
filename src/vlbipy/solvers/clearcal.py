"""Reset the corrected (and model) data of a measurement set: what ``casatasks.clearcal`` writes.

:func:`clearcal` repeats ``clearcal(vis, addmodel=...)`` without a selection: CORRECTED_DATA is created
(laid out like DATA) when it is missing and then set to DATA on every row; MODEL_DATA, when the measurement
set has one, is set to an unpolarized 1 Jy point source (1 + 0j in the parallel hands, 0 in the cross hands);
``addmodel=True`` creates it first. Weights and flags are left alone, as CASA's ``initcalset`` does. The parts
of a Multi-MS are copied by parallel worker processes, each on its own table. The record of a deferred
calibration (:mod:`vlbipy.solvers.corrected`) is dropped: the column now holds the uncalibrated data. Unlike
CASA no HISTORY row is written.
"""
from __future__ import annotations

import re
import time as _time
from pathlib import Path
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from .msio import ms_parts, open_table, table_engine
from .workers import run_jobs

logger = get_logger()

#: Rows per read/write block (64 channels x 4 correlations: 40 MB of visibilities).
CLEARCAL_ROWS = 50_000


#: Main-table keywords where CASA keeps a virtual (scratch-less) model of a field (``VisModelData``).
_VIRTUAL_MODEL_KEYWORD = re.compile(r"^(definedmodel_field_\d+|model_\d+)$")


def has_virtual_model(ms) -> bool:
    """Whether ``ms`` (or a part of a Multi-MS) holds a virtual model: CASA's setjy/ft without ``usescratch`` store
    one in main-table keywords or the SOURCE table's SOURCE_MODEL column, and its clearcal removes it. The native
    reset does not, so such a measurement set is left to CASA. A table this cannot read counts as holding one."""
    from ..casacore_format.table import Table
    for part in [str(ms), *[p for p in ms_parts(ms) if Path(p) != Path(ms)]]:
        try:
            with Table(part) as table:
                if any(_VIRTUAL_MODEL_KEYWORD.match(str(key)) for key in table.getkeywords()):
                    return True
            source = Path(part) / "SOURCE"
            if source.is_dir():
                with Table(source) as table:
                    if "SOURCE_MODEL" in table.colnames():
                        return True
        except Exception:  # noqa: BLE001 - unreadable here (a Multi-MS reference table): CASA decides
            if part != str(ms):
                return True
    return False


#: Parallel-hand correlations (MS POLARIZATION CORR_TYPE: I, RR, LL, XX, YY): CASA's model of an unpolarized
#: 1 Jy point source is 1 in these and 0 in the cross hands (RL, LR, XY, YX).
PARALLEL_CORR_TYPES = (1, 5, 8, 9, 12)


def parallel_hands_by_ddid(path, *, engine: str) -> np.ndarray:
    """(nddid, ncorr) bool: which correlations of each data description are parallel hands."""
    path = Path(path)
    handle = open_table(path / "POLARIZATION", engine=engine)
    try:
        rows = handle.nrows()
        corr_types = list(np.asarray(handle.getcol("CORR_TYPE")).reshape(rows, -1))
    finally:
        handle.close()
    handle = open_table(path / "DATA_DESCRIPTION", engine=engine)
    try:
        polarization_ids = np.asarray(handle.getcol("POLARIZATION_ID")).reshape(-1)
    finally:
        handle.close()
    ncorr = max(len(c) for c in corr_types)
    parallel = np.zeros((polarization_ids.size, ncorr), dtype=bool)
    for ddid, pol in enumerate(polarization_ids):
        types = corr_types[int(pol)]
        parallel[ddid, :types.size] = np.isin(types, PARALLEL_CORR_TYPES)
    return parallel


def clearcal_part_job(*, path: str, engine: str, chunk_rows: int) -> dict:
    """Worker job: CORRECTED_DATA = DATA and, when present, MODEL_DATA = the unpolarized 1 Jy point source (1 in
    the parallel hands, 0 in the cross hands, as CASA's clearcal) on every row of one table part."""
    handle = open_table(path, readonly=False, engine=engine)
    try:
        nrow = handle.nrows()
        has_model = "MODEL_DATA" in handle.colnames()
        parallel = parallel_hands_by_ddid(path, engine=engine) if has_model else None
        for start in range(0, nrow, chunk_rows):
            count = min(chunk_rows, nrow - start)
            data = handle.getcol("DATA", start, count)
            handle.putcol("CORRECTED_DATA", data, start)
            if has_model:
                ddid = np.asarray(handle.getcol("DATA_DESC_ID", start, count)).reshape(-1)
                hands = parallel[ddid][:, :data.shape[-1]]                        # (nrow, ncorr)
                model = np.broadcast_to(hands[:, None, :], data.shape).astype(data.dtype)
                handle.putcol("MODEL_DATA", model, start)
    finally:
        handle.close()
    return {"rows": nrow, "model": has_model}


def clearcal(ms, *, addmodel: bool = False, workers: Optional[int] = None,
                chunk_rows: int = CLEARCAL_ROWS) -> dict:
    """Set CORRECTED_DATA to DATA (and MODEL_DATA to 1) on every row of ``ms``.

    Parameters
    ----------
    ms : path
        The measurement set or Multi-MS (modified in place).
    addmodel : bool
        Create MODEL_DATA when it is missing (CASA's ``addmodel``).
    workers : int
        Worker processes (default: the pool's size).
    chunk_rows : int
        Rows per read/write block.

    Returns
    -------
    dict
        ``rows``, ``parts``, ``model`` (whether MODEL_DATA was reset) and ``seconds``.
    """
    from . import corrected
    from .applycal import ensure_column
    started = _time.perf_counter()
    engine = table_engine()
    ensure_column(ms, "CORRECTED_DATA", "DATA", engine=engine)
    if addmodel:
        ensure_column(ms, "MODEL_DATA", "DATA", engine=engine)
    jobs = [{"path": part, "engine": engine, "chunk_rows": int(chunk_rows)} for part in ms_parts(ms)]
    results = run_jobs("vlbipy.solvers.clearcal:clearcal_part_job", jobs, workers)
    corrected.forget(ms)
    report = {"rows": int(sum(r["rows"] for r in results)), "parts": len(jobs),
              "model": bool(results) and all(r["model"] for r in results), "seconds": _time.perf_counter() - started}
    logger.info("clearcal[native]: {} — CORRECTED_DATA = DATA{} on {} row(s) in {} part(s), {:.1f}s", Path(ms).name,
                ", MODEL_DATA = 1" if report["model"] else "", report["rows"], report["parts"], report["seconds"])
    return report
