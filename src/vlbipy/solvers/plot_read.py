"""Parallel readers for the diagnostic plots of the dask-ms backend.

The CASA readers behind the radplot and the per-baseline corner plots read one
subband and a few scans at a time through the ``ms`` tool and then loop in
Python over every baseline and time bin: 22 minutes for a phase calibrator of a
global VLBI track. These readers produce the same products from row blocks of
the table parts, read in parallel worker processes (only the rows of the wanted
fields), and reduce every block by integer keys with numpy (sort once,
``add.reduceat``); the main process only adds the per-block partial sums.

The averages are the same as the CASA readers' (a vector average over channels,
then over the samples of a bin, ignoring flagged samples); only the order of the
floating-point sums differs.

The spectrum, time-series and uv-distance readers also average a component model
(:mod:`vlbipy.solvers.skymodel`) when given one: predicted at every row and channel,
flagged where the data are and averaged exactly like them, so the overlay shows what
the model predicts for the plotted average, decorrelation included.
"""
from __future__ import annotations

import threading

import time as _time
import warnings
from typing import Optional

import numpy as np

from .applycal import read_view_runs
from .corrected import view as corrected_view
from .msio import read_layout, read_runs, read_setup, run_specs, select_runs, split_rows, table_engine
from .skymodel import masked_model, usable
from .workers import run_jobs

#: Rows per worker job: 100k rows x 64 channels x 2 hands of complex64 is ~100 MB.
PLOT_ROWS = 100_000


def _model_kwargs(setup: dict, model: Optional[list[dict]]) -> dict:
    """The job arguments of a model overlay: the components and the frequency grid (none without a model)."""
    if not usable(model):
        return {}
    return {"model": list(model), "chan_freq": np.asarray(setup["chan_freq"], dtype=np.float64).tolist(),
            "ddid_to_spw": [int(spw) for spw in setup["ddid_to_spw"]]}


def _jobs(ms, fields: Optional[list[str]], engine: str, **extra) -> tuple[dict, list[dict]]:
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    field_ids = None
    if fields:
        field_ids = {setup["field_names"].index(name) for name in fields if name in setup["field_names"]}
    selected = select_runs(layout, fields=field_ids)
    view = _view(ms, extra.get("column", ""), field_ids, setup, layout)
    jobs = [dict(extra, specs=chunk, engine=engine, ncorr=int(setup["ncorr"]), view=view)
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
    return setup, jobs


def _view(ms, column: str, field_ids, setup: dict, layout: dict) -> Optional[dict]:
    """How the jobs read ``column``: None, or the deferred calibration to apply to DATA (see
    :mod:`vlbipy.solvers.corrected`)."""
    return corrected_view(ms, column, field_ids, setup=setup, columns=layout["columns"])


def _reduce(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per distinct key: the sum of the finite ``values`` (rows) and how many there were (per column)."""
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    unique, starts = np.unique(keys, return_index=True)
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0), starts, axis=0)
    counts = np.add.reduceat(finite.astype(np.int32), starts, axis=0)
    return unique, sums, counts


def _masked(block: dict, column: str, corrs: Optional[list[int]]) -> np.ndarray:
    """``(nrow, nchan, npol)`` visibilities of the selected hands, ``nan`` where flagged."""
    values = block.pop(column)
    flags = np.asarray(block.pop("FLAG"), dtype=bool)
    if corrs is not None:
        values, flags = values[:, :, corrs], flags[:, :, corrs]
    return np.where(flags, np.nan, values)


# ---------------------------------------------------------------------------
# Shared reads: one pass over the data for every plot of a set
# ---------------------------------------------------------------------------
#: Columns each job reads besides those every run brings (FIELD_ID, SCAN_NUMBER, DATA_DESC_ID), and whether it
#: reads only its correlations (``corrs``) itself (True) or reads them all and selects them afterwards (False).
_JOB_COLUMNS = {
    "dynamic_spectra_job": (lambda column, **kw: [column, "FLAG", "TIME", "ANTENNA1", "ANTENNA2"], False),
    "uvdistance_job": (lambda column, with_model=False, **kw: [column, "FLAG", "UVW", "TIME", "ANTENNA1", "ANTENNA2"]
                       + (["MODEL_DATA"] if with_model else []), False),
    "total_visibility_job": (lambda column, **kw: [column, "FLAG", "TIME", "ANTENNA1", "ANTENNA2"], True),
    "timeseries_job": (lambda column, model=None, **kw: [column, "FLAG", "TIME", "ANTENNA1", "ANTENNA2"]
                       + (["UVW"] if model else []), True),
    "spectrum_job": (lambda column, model=None, **kw: [column, "FLAG", "ANTENNA1", "ANTENNA2"]
                     + (["UVW"] if model else []), True),
    "autocorr_job": (lambda column, **kw: [column, "ANTENNA1", "ANTENNA2"], True),
    "subband_phase_job": (lambda column, **kw: [column, "FLAG", "ANTENNA1", "ANTENNA2"], True),
}
#: Job arguments that describe how the rows are read rather than what is computed from them.
_READ_ARGUMENTS = ("specs", "view", "engine", "ncorr", "column")


def _columns(function: str, column: str, **kwargs) -> list[str]:
    return _JOB_COLUMNS[function][0](column, **kwargs)


class Recorded(BaseException):
    """Raised by a reader while a :class:`SharedReads` records: the read is noted, the plot goes no further.

    A ``BaseException``, so the ``except Exception`` of a reader or a plot method does not take it for a failure.
    """


class SharedReads:
    """Read the data of several plots in one pass (one set of diagnostic plots of one measurement set).

    Every plot reads (and calibrates on the fly) every row of its field(s) once: a set of a dozen plots on two
    or three sources read each source a dozen times (RM015: 27 field reads, 33 min, the disk the limit). Here
    the plots are first run in *record* mode: a reader that would start its worker jobs notes them and raises
    :class:`Recorded` instead. :meth:`run` then reads the union of the rows of all the noted reads once per data
    column, in parallel row blocks, and hands every block to each noted job (:func:`shared_job`), restricted to
    that job's rows. Drawing the plots again (*replay*) gives every reader the results of its own jobs: the same
    partial sums its own pass would have produced, block boundaries aside (only the order of floating-point
    sums differs).
    """

    def __init__(self, ms):
        self.ms = str(ms)
        self.mode = "record"
        self.requests: dict[str, tuple[str, list[dict]]] = {}
        self.results: dict[str, list[dict]] = {}
        self.seconds = 0.0
        self.passes = 0
        self.rows = 0

    def key(self, function: str, jobs: list[dict]) -> str:
        import hashlib
        import pickle
        described = [{k: v for k, v in job.items() if k != "view"} for job in jobs]
        return hashlib.blake2b(pickle.dumps((function, described), protocol=4), digest_size=16).hexdigest()

    def run(self, workers: Optional[int] = None) -> None:
        """Read the noted requests: one pass per data column over the union of their rows."""
        started = _time.perf_counter()
        self.mode = "replay"
        engine = table_engine()
        layout = read_layout(self.ms, engine=engine)
        parts = set(layout["parts"])
        groups: dict[tuple, list[str]] = {}
        for key, (function, jobs) in self.requests.items():
            if not jobs:
                self.results[key] = []
                continue
            if any(spec["path"] not in parts for job in jobs for spec in job["specs"]):
                continue                                  # another measurement set: read on its own at replay
            first = jobs[0]
            groups.setdefault((first["column"], first["engine"], int(first["ncorr"])), []).append(key)
        code = _run_code(layout["field"], layout["scan"], layout["ddid"])
        for (column, job_engine, ncorr), keys in groups.items():
            wanted = []
            for key in keys:
                _, jobs = self.requests[key]
                wanted.append(np.unique([_run_code(s["field"], s["scan"], s["ddid"])
                                         for job in jobs for s in job["specs"]]))
            selected = np.flatnonzero(np.isin(code, np.unique(np.concatenate(wanted))))
            view = _merge_views([self.requests[key][1][0].get("view") for key in keys])
            requests = [{"function": self.requests[key][0], "codes": codes,
                         "kwargs": {k: v for k, v in self.requests[key][1][0].items() if k not in _READ_ARGUMENTS}}
                        for key, codes in zip(keys, wanted)]
            jobs = [{"specs": chunk, "engine": job_engine, "ncorr": ncorr, "view": view, "column": column,
                     "requests": requests} for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
            outcome = run_jobs("vlbipy.solvers.plot_read:shared_job", jobs, workers)
            for index, key in enumerate(keys):
                self.results[key] = [result[index] for result in outcome if result and result[index]]
            self.passes += 1
            self.rows += int(layout["nrow"][selected].sum())
        self.seconds = _time.perf_counter() - started


#: The shared read being recorded or replayed, per thread: the projects of a campaign draw their plot sets side
#: by side (:meth:`vlbipy.vlbiobs.VLBIObs._calibrate_projects`), each its own.
_LOCAL = threading.local()


def _shared() -> Optional[SharedReads]:
    """The shared read of this thread (None: every reader reads for itself)."""
    return getattr(_LOCAL, "shared", None)


def shared_reads(ms) -> SharedReads:
    """Start recording the reads of a set of plots of ``ms`` (see :class:`SharedReads`); end with :func:`end_shared`."""
    _LOCAL.shared = SharedReads(ms)
    return _LOCAL.shared


def end_shared() -> None:
    _LOCAL.shared = None


def _run_code(field, scan, ddid):
    """One integer per (field, scan, data description)."""
    return (np.asarray(field, dtype=np.int64) * 1_000_000 + np.asarray(scan, dtype=np.int64)) * 10_000 \
        + np.asarray(ddid, dtype=np.int64)


def _merge_views(views: list) -> Optional[dict]:
    """One deferred-calibration view for the fields of all ``views`` (each field's entries are its own)."""
    present = [view for view in views if view]
    if not present:
        return None
    merged = dict(present[0])
    for name in ("entries_by_field", "parang", "write_flags", "weights"):
        merged[name] = {}
        for view in present:
            merged[name].update(view.get(name) or {})
    return merged


def _execute(function: str, jobs: list[dict], workers: Optional[int]) -> list:
    """``run_jobs`` of a plot reader, unless a shared read is recording (note the jobs, raise
    :class:`Recorded`) or replaying (return the results of the shared pass)."""
    shared = _shared()
    if shared is not None and function in _JOB_COLUMNS:
        key = shared.key(function, jobs)
        if shared.mode == "record":
            shared.requests.setdefault(key, (function, jobs))
            raise Recorded(key)
        if key in shared.results:
            return shared.results[key]
        from ..logging_utils import get_logger
        get_logger().debug("shared read: no result for a {} read; reading it on its own", function)
    return run_jobs(f"vlbipy.solvers.plot_read:{function}", jobs, workers)


def shared_job(*, specs: list[dict], engine: str, ncorr: int, view: Optional[dict], column: str,
               requests: list[dict]) -> list[dict]:
    """Worker job: read one row block (every correlation) and run each request's job on its own rows of it.

    Returns one result per request, in order (``{}`` where the block has none of its rows).
    """
    import sys
    wanted: list[str] = []
    for request in requests:
        for name in _columns(request["function"], column, **request["kwargs"]):
            if name not in wanted:
                wanted.append(name)
    block = read_view_runs(specs, wanted, engine=engine, view=view)
    if not block:
        return [{} for _ in requests]
    from .msio import CUBE_COLUMNS
    code = _run_code(block["FIELD_ID"], block["SCAN_NUMBER"], block["DATA_DESC_ID"])
    module = sys.modules[__name__]
    out = []
    for request in requests:
        rows = np.isin(code, request["codes"])
        if not rows.any():
            out.append({})
            continue
        every = bool(rows.all())
        sub = {name: values if every else values[rows] for name, values in block.items()}
        kwargs = dict(request["kwargs"])
        corrs = kwargs.get("corrs")
        if corrs is not None and _JOB_COLUMNS[request["function"]][1]:
            index = np.asarray(corrs, dtype=np.int64)
            sub = {name: values[:, :, index] if name in CUBE_COLUMNS and np.ndim(values) == 3 else values
                   for name, values in sub.items()}
        out.append(getattr(module, request["function"])(specs=[], column=column, engine=engine, ncorr=ncorr,
                                                        view=None, block=sub, **kwargs))
    return out


# ---------------------------------------------------------------------------
# Dynamic spectra (corner plots)
# ---------------------------------------------------------------------------
def dynamic_spectra_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                        edges: list[float], nant: int, nddid: int, stokes_i: bool, view: Optional[dict] = None,
                        block: Optional[dict] = None) -> dict:
    """Worker job: per (baseline, subband, time bin), the sum and count of the unflagged samples per channel.
    ``block``: the rows already read (a shared read, :func:`shared_job`), instead of ``specs``."""
    if block is None:
        block = read_view_runs(specs, _columns("dynamic_spectra_job", column), engine=engine, view=view)
    if not block:
        return {}
    values = _masked(block, column, corrs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.nanmean(values, axis=2) if stokes_i else values[:, :, 0]     # I = (RR + LL) / 2
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    low, high = np.minimum(ant1, ant2), np.maximum(ant1, ant2)
    keep = (low != high) & (high < nant)
    n_time = len(edges) - 1
    bins = np.clip(np.digitize(np.asarray(block["TIME"], dtype=np.float64), edges) - 1, 0, n_time - 1)
    keys = ((low * nant + high) * nddid + np.asarray(block["DATA_DESC_ID"], dtype=np.int64)) * n_time + bins
    unique, sums, counts = _reduce(keys[keep], values[keep].astype(np.complex128))
    return {"keys": unique, "sums": sums, "counts": counts}


def read_dynamic_spectra(ms, *, fields: Optional[list[str]], column: str, corrs: Optional[list[int]],
                         edges: np.ndarray, stokes_i: bool = True, workers: Optional[int] = None) -> dict:
    """Time x frequency spectra of every baseline of ``fields``, binned on ``edges`` (MJD seconds).

    Returns
    -------
    dict
        ``spectra`` (``{(a, b): complex (n_time, nddid * nchan)}``, antenna indices, ``nan`` where no sample),
        ``counts`` (same keys and shape, the number of samples averaged into each cell), ``ddid_to_spw`` and
        ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    nant, nddid = len(setup["antenna_names"]), len(setup["ddid_to_spw"])
    nchan = int(setup["chan_freq"].shape[1])
    n_time = len(edges) - 1
    _, jobs = _jobs(ms, fields, engine, column=column, corrs=corrs, edges=list(map(float, edges)), nant=nant,
                    nddid=nddid, stokes_i=stokes_i)
    sums: dict[tuple, np.ndarray] = {}
    counts: dict[tuple, np.ndarray] = {}
    for part in _execute("dynamic_spectra_job", jobs, workers):
        if not part:
            continue
        rest, bins = np.divmod(part["keys"], n_time)
        pairs, ddids = np.divmod(rest, nddid)
        for key, pair, ddid, bin_index, total, count in zip(part["keys"], pairs, ddids, bins, part["sums"],
                                                             part["counts"]):
            baseline = tuple(int(v) for v in divmod(int(pair), nant))
            if baseline not in sums:
                sums[baseline] = np.zeros((n_time, nddid * nchan), dtype=np.complex128)
                counts[baseline] = np.zeros((n_time, nddid * nchan), dtype=np.int64)
            slot = slice(int(ddid) * nchan, (int(ddid) + 1) * nchan)
            sums[baseline][bin_index, slot] += total
            counts[baseline][bin_index, slot] += count
    spectra = {}
    for baseline, total in sums.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            spectra[baseline] = np.where(counts[baseline] > 0, total / np.maximum(counts[baseline], 1), np.nan)
    return {"spectra": spectra, "counts": counts, "ddid_to_spw": setup["ddid_to_spw"],
            "seconds": _time.perf_counter() - started}


# ---------------------------------------------------------------------------
# Amplitude/phase against uv distance (radplot)
# ---------------------------------------------------------------------------
def uvdistance_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                   time_bin: float, scan_starts: dict, nant: int, nddid: int, with_model: bool,
                   view: Optional[dict] = None, model: Optional[list[dict]] = None, chan_freq=None,
                   ddid_to_spw=None, block: Optional[dict] = None) -> dict:
    """Worker job: per (scan, baseline, subband, time bin), mean u, v and the summed channel-averaged values.

    The model averaged alongside is the MODEL_DATA column (``with_model``) or the component ``model``.
    """
    if block is None:
        block = read_view_runs(specs, _columns("uvdistance_job", column, with_model=with_model), engine=engine,
                               view=view)
    if not block:
        return {}
    model_column = block.pop("MODEL_DATA", None)
    flags = np.asarray(block["FLAG"], dtype=bool)
    if corrs is not None:
        flags = flags[:, :, corrs]
    values = _masked(block, column, corrs)
    model_values = masked_model(model, block, flags, chan_freq, ddid_to_spw)
    if model_values is None and model_column is not None:
        model_values = np.where(flags, np.nan, model_column[:, :, corrs] if corrs is not None else model_column)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_row = np.nanmean(values, axis=1)                         # vector average over channels
        if model_values is not None:
            model_row = np.nanmean(model_values, axis=1)
    times = np.asarray(block["TIME"], dtype=np.float64)
    scans = np.asarray(block["SCAN_NUMBER"], dtype=np.int64)
    # Bins count from each scan's start, so a bin never depends on how the rows were split into jobs.
    present, which = np.unique(scans, return_inverse=True)
    origin = np.array([scan_starts.get(int(s), times.min()) for s in present])[which]
    bins = np.floor((times - origin) / max(time_bin, 1e-6)).astype(np.int64)
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    ddid = np.asarray(block["DATA_DESC_ID"], dtype=np.int64)
    keys = (((scans * nant + ant1) * nant + ant2) * nddid + ddid) * 1_000_000 + bins
    uvw = np.asarray(block["UVW"], dtype=np.float64)
    unique, value_sums, value_counts = _reduce(keys, per_row.astype(np.complex128))
    _, uv_sums, uv_counts = _reduce(keys, uvw[:, :2])
    out = {"keys": unique, "sums": value_sums, "counts": value_counts, "uv": uv_sums, "rows": uv_counts[:, 0]}
    if model_values is not None:
        _, out["model_sums"], out["model_counts"] = _reduce(keys, model_row.astype(np.complex128))
    return out


def read_uvdistance(ms, *, fields: Optional[list[str]], column: str, corrs: Optional[list[int]],
                    time_bin: float, scan_starts: dict, with_model: bool = False,
                    workers: Optional[int] = None, model: Optional[list[dict]] = None) -> dict:
    """Channel- and time-averaged visibilities per (scan, baseline, subband, ``time_bin``) with their uv distance.

    ``model`` (components, :mod:`vlbipy.solvers.skymodel`) is averaged alongside instead of the MODEL_DATA
    column of ``with_model``.

    Returns
    -------
    dict
        ``uvdist_mlambda``, ``values`` (``(n, npol)`` complex), ``model`` (or None) and ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    nant, nddid = len(setup["antenna_names"]), len(setup["ddid_to_spw"])
    overlay = _model_kwargs(setup, model)
    _, jobs = _jobs(ms, fields, engine, column=column, corrs=corrs, time_bin=float(time_bin),
                    scan_starts={int(k): float(v) for k, v in scan_starts.items()}, nant=nant, nddid=nddid,
                    with_model=with_model and not overlay, **overlay)
    parts = [p for p in _execute("uvdistance_job", jobs, workers) if p]
    if not parts:
        npol = len(corrs) if corrs is not None else int(setup["ncorr"])
        return {"uvdist_mlambda": np.zeros(0), "values": np.zeros((0, npol), complex), "model": None,
                "seconds": _time.perf_counter() - started}
    keys = np.concatenate([p["keys"] for p in parts])
    # A bin split between two jobs is merged here: add the partial sums (uv positions weighted by rows).
    unique, inverse = np.unique(keys, return_inverse=True)
    sums = np.zeros((unique.size, parts[0]["sums"].shape[1]), dtype=np.complex128)
    counts = np.zeros(sums.shape, dtype=np.int64)
    uv = np.zeros((unique.size, 2))
    weight = np.zeros(unique.size)
    np.add.at(sums, inverse, np.concatenate([p["sums"] for p in parts]))
    np.add.at(counts, inverse, np.concatenate([p["counts"] for p in parts]))
    np.add.at(uv, inverse, np.concatenate([p["uv"] for p in parts]))
    np.add.at(weight, inverse, np.concatenate([p["rows"] for p in parts]))
    uv /= weight[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    model = None
    if "model_sums" in parts[0]:
        model_sums = np.zeros(sums.shape, dtype=np.complex128)
        model_counts = np.zeros(sums.shape, dtype=np.int64)
        np.add.at(model_sums, inverse, np.concatenate([p["model_sums"] for p in parts]))
        np.add.at(model_counts, inverse, np.concatenate([p["model_counts"] for p in parts]))
        with np.errstate(invalid="ignore", divide="ignore"):
            model = np.where(model_counts > 0, model_sums / np.maximum(model_counts, 1), np.nan)
    keep = np.isfinite(values).any(axis=1)
    ddid = (unique // 1_000_000) % nddid
    spw = setup["ddid_to_spw"][ddid]
    frequency = setup["chan_freq"].mean(axis=1)[spw]
    uvdist = np.hypot(uv[:, 0], uv[:, 1]) * frequency / 299792458.0 / 1e6
    return {"uvdist_mlambda": uvdist[keep], "values": values[keep],
            "model": model[keep] if model is not None else None, "seconds": _time.perf_counter() - started}


# ---------------------------------------------------------------------------
# Baselines to one antenna in one subband (time-evolution figures)
# ---------------------------------------------------------------------------
def time_evolution_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                       channels: list[int], nchan: int, refant: int, view: Optional[dict] = None) -> dict:
    """Worker job: rows of ``refant``'s baselines, averaged over the recorded unflagged ``channels``."""
    chans = np.asarray(channels)
    block = read_view_runs(specs, [column, "FLAG", "TIME", "ANTENNA1", "ANTENNA2"], engine=engine, view=view,
                           chans_by_ddid={spec["ddid"]: chans for spec in specs},
                           corrs=None if corrs is None else np.asarray(corrs), nchan=nchan, ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    rows = np.flatnonzero(((ant1 == refant) | (ant2 == refant)) & (ant1 != ant2))
    values = block[column][rows]
    good = ~np.asarray(block["FLAG"], dtype=bool)[rows] & (values != 0)     # recorded and unflagged channels
    count = good.sum(axis=1)
    total = np.where(good, values, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        averaged = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.complex64)
    averaged = np.where((ant2[rows] == refant)[:, None], np.conj(averaged), averaged)   # reference antenna first
    keep = np.isfinite(averaged).any(axis=1)
    rows, averaged = rows[keep], averaged[keep]
    return {"other": np.where(ant1[rows] == refant, ant2[rows], ant1[rows]),
            "time": np.asarray(block["TIME"], dtype=np.float64)[rows],
            "scan": np.asarray(block["SCAN_NUMBER"], dtype=np.int64)[rows], "vis": averaged}


def read_time_evolution_rows(ms, *, column: str, corrs: Optional[list[int]], refant: int, ddids: list[int],
                             scans: Optional[list[int]], channels: list[int],
                             workers: Optional[int] = None) -> tuple:
    """``(other antenna, time, scan, vis)`` of every baseline to ``refant`` in the data descriptions ``ddids``."""
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    selected = select_runs(layout, ddids=set(ddids), scans=None if scans is None else set(scans))
    view = _view(ms, column, None, setup, layout)
    jobs = [{"specs": chunk, "column": column, "corrs": corrs, "ncorr": int(setup["ncorr"]), "engine": engine,
             "channels": list(channels), "nchan": int(setup["chan_freq"].shape[1]), "refant": int(refant),
             "view": view}
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS * 4)]
    parts = [p for p in run_jobs("vlbipy.solvers.plot_read:time_evolution_job", jobs, workers) if p]
    npol = len(corrs) if corrs is not None else int(setup["ncorr"])
    if not parts:
        return (np.zeros(0, dtype=int), np.zeros(0), np.zeros(0, dtype=int), np.zeros((0, npol), np.complex64))
    return tuple(np.concatenate([p[name] for p in parts]) for name in ("other", "time", "scan", "vis"))


# ---------------------------------------------------------------------------
# Coherent sum of every baseline per integration (light curve)
# ---------------------------------------------------------------------------
def total_visibility_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int,
                         engine: str, view: Optional[dict] = None, block: Optional[dict] = None) -> dict:
    """Worker job: per (field, scan, time), the sum and count of the unflagged cross-correlation samples."""
    if block is None:
        block = read_view_runs(specs, _columns("total_visibility_job", column), engine=engine, view=view,
                               corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    cross = np.asarray(block["ANTENNA1"]) != np.asarray(block["ANTENNA2"])
    ok = ~np.asarray(block["FLAG"], dtype=bool)[cross]
    row_sum = np.where(ok, block[column][cross], 0).sum(axis=(1, 2), dtype=np.complex128)
    row_num = ok.sum(axis=(1, 2))
    field = np.asarray(block["FIELD_ID"], dtype=np.int64)[cross]
    scan = np.asarray(block["SCAN_NUMBER"], dtype=np.int64)[cross]
    time = np.asarray(block["TIME"], dtype=np.float64)[cross]
    return _reduce_by_stamp(field, scan, time, row_sum, row_num)


def _reduce_by_stamp(field, scan, time, sums, counts) -> dict:
    """Add ``sums``/``counts`` per distinct (field, scan, time)."""
    if not time.size:
        return {}
    order = np.lexsort((time, scan, field))
    field, scan, time, sums, counts = field[order], scan[order], time[order], sums[order], counts[order]
    starts = np.flatnonzero(np.concatenate([[True], (np.diff(field) != 0) | (np.diff(scan) != 0)
                                            | (np.diff(time) != 0)]))
    return {"field": field[starts], "scan": scan[starts], "time": time[starts],
            "sum": np.add.reduceat(sums, starts), "count": np.add.reduceat(counts, starts)}


def read_total_visibility(ms, *, fields: Optional[list[str]], column: str, corrs: Optional[list[int]],
                          workers: Optional[int] = None) -> dict:
    """The coherent sum of every unflagged cross-correlation sample per field, scan and integration.

    Returns
    -------
    dict
        ``field_names`` and parallel arrays ``field``, ``scan``, ``time``, ``sum`` (complex) and ``count``,
        sorted by time; ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup, jobs = _jobs(ms, fields, engine, column=column, corrs=corrs)
    parts = [p for p in _execute("total_visibility_job", jobs, workers) if p]
    out = {"field_names": setup["field_names"], "seconds": 0.0}
    if parts:
        merged = _reduce_by_stamp(*(np.concatenate([p[name] for p in parts])
                                    for name in ("field", "scan", "time", "sum", "count")))
        order = np.argsort(merged["time"], kind="stable")
        out.update({name: values[order] for name, values in merged.items()})
    else:
        out.update(field=np.zeros(0, np.int64), scan=np.zeros(0, np.int64), time=np.zeros(0),
                   sum=np.zeros(0, complex), count=np.zeros(0, np.int64))
    out["seconds"] = _time.perf_counter() - started
    return out


# ---------------------------------------------------------------------------
# One band-averaged value per baseline and integration (off-source detection)
# ---------------------------------------------------------------------------
def baseline_timeline_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                          nant: int, delay_search: bool, view: Optional[dict] = None) -> dict:
    """Worker job: per (baseline, time), the sum over subbands of the band-averaged value and how many there were.

    The value of a row is its vector average over the channels and hands (or, with ``delay_search``, its
    delay-searched fringe amplitude, see :func:`vlbipy.backends.casa._delay_peak_amplitude`), exactly as the
    CASA reader computes it.
    """
    block = read_view_runs(specs, [column, "FLAG", "TIME", "ANTENNA1", "ANTENNA2"], engine=engine, view=view,
                           corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    good = ~np.asarray(block["FLAG"], dtype=bool)
    count = good.sum(axis=(1, 2))
    keep = (count > 0) & (ant1 != ant2) & (ant1 < nant) & (ant2 < nant)
    values, good, count = block[column][keep], good[keep], count[keep]
    if delay_search:
        from ..backends.casa import _delay_peak_amplitude
        row_values = _delay_peak_amplitude(np.transpose(values, (2, 1, 0)), np.transpose(good, (2, 1, 0)))
    else:
        row_values = np.where(good, values, 0).sum(axis=(1, 2), dtype=np.complex128) / count
    low, high = np.minimum(ant1, ant2)[keep], np.maximum(ant1, ant2)[keep]
    reduced = _reduce_by_stamp(low * nant + high, np.asarray(block["SCAN_NUMBER"], dtype=np.int64)[keep],
                               np.asarray(block["TIME"], dtype=np.float64)[keep],
                               row_values.astype(np.complex128), np.ones(row_values.shape, dtype=np.int64))
    if reduced:
        reduced["baseline"] = reduced.pop("field")
    return reduced


def read_baseline_timeline(ms, *, field: str, column: str, corrs: Optional[list[int]], scans: Optional[list[int]],
                           nant: int, delay_search: bool = False, workers: Optional[int] = None) -> dict:
    """Per (baseline, scan, time): the sum over subbands of the band-averaged value and the number of subbands.

    Returns
    -------
    dict
        Parallel arrays ``baseline`` (``low * nant + high``), ``scan``, ``time``, ``sum``, ``count``; ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    field_ids = {setup["field_names"].index(field)} if field in setup["field_names"] else set()
    selected = select_runs(layout, fields=field_ids, scans=None if scans is None else set(scans))
    view = _view(ms, column, field_ids, setup, layout)
    jobs = [{"specs": chunk, "column": column, "corrs": corrs, "ncorr": int(setup["ncorr"]), "engine": engine,
             "nant": int(nant), "delay_search": bool(delay_search), "view": view}
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
    parts = [p for p in run_jobs("vlbipy.solvers.plot_read:baseline_timeline_job", jobs, workers) if p]
    if not parts:
        return {"baseline": np.zeros(0, np.int64), "scan": np.zeros(0, np.int64), "time": np.zeros(0),
                "sum": np.zeros(0, complex), "count": np.zeros(0, np.int64), "seconds": _time.perf_counter() - started}
    merged = _reduce_by_stamp(*(np.concatenate([p[name] for p in parts])
                                for name in ("baseline", "scan", "time", "sum", "count")))
    merged["baseline"] = merged.pop("field")
    merged["seconds"] = _time.perf_counter() - started
    return merged


# ---------------------------------------------------------------------------
# Baselines to one antenna, averaged over frequency (time series)
# ---------------------------------------------------------------------------
def timeseries_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                   edges: list[float], refant: int, nant: int, view: Optional[dict] = None,
                   model: Optional[list[dict]] = None, chan_freq=None, ddid_to_spw=None,
                   block: Optional[dict] = None) -> dict:
    """Worker job: per (other antenna, time bin), the sum and count of the unflagged samples of ``refant``'s
    baselines over channels and rows, per hand (and of the component ``model`` under the same flags)."""
    if block is None:
        block = read_view_runs(specs, _columns("timeseries_job", column, model=model), engine=engine, view=view,
                               corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    other = np.where(ant1 == refant, ant2, ant1)
    keep = ((ant1 == refant) | (ant2 == refant)) & (ant1 != ant2) & (other < nant)
    if not keep.any():
        return {}
    flags = np.asarray(block["FLAG"], dtype=bool)[keep]
    values = np.where(flags, np.nan, block[column][keep])
    finite = np.isfinite(values)
    row_sums = np.where(finite, values, 0).sum(axis=1, dtype=np.complex128)      # (nrow, npol)
    row_counts = finite.sum(axis=1)
    n_time = len(edges) - 1
    bins = np.clip(np.digitize(np.asarray(block["TIME"], dtype=np.float64)[keep], edges) - 1, 0, n_time - 1)
    keys = other[keep] * n_time + bins
    order = np.argsort(keys, kind="stable")
    unique, starts = np.unique(keys[order], return_index=True)
    out = {"keys": unique, "sums": np.add.reduceat(row_sums[order], starts, axis=0),
           "counts": np.add.reduceat(row_counts[order], starts, axis=0)}
    model_values = masked_model(model, block, flags, chan_freq, ddid_to_spw, rows=keep)
    if model_values is not None:
        model_finite = np.isfinite(model_values)
        out["model_sums"] = np.add.reduceat(np.where(model_finite, model_values, 0).sum(
            axis=1, dtype=np.complex128)[order], starts, axis=0)
        out["model_counts"] = np.add.reduceat(model_finite.sum(axis=1)[order], starts, axis=0)
    return out


def read_timeseries(ms, *, fields: Optional[list[str]], scans: Optional[list[int]], column: str,
                    corrs: Optional[list[int]], refant: int, edges: np.ndarray,
                    workers: Optional[int] = None, model: Optional[list[dict]] = None) -> dict:
    """Vector averages over channels and the rows of each time bin (``edges``, MJD seconds) of every baseline
    to ``refant``, per hand, as the CASA reader computes them.

    Returns
    -------
    dict
        ``{other antenna id: complex (n_time, npol)}`` (``nan`` where a bin has no unflagged sample) under
        ``baselines``, the same for the component ``model`` under ``model_baselines`` (empty without one),
        and ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    field_ids = None
    if fields:
        field_ids = {setup["field_names"].index(name) for name in fields if name in setup["field_names"]}
    selected = select_runs(layout, fields=field_ids, scans=None if not scans else set(int(s) for s in scans))
    view = _view(ms, column, field_ids, setup, layout)
    nant = len(setup["antenna_names"])
    n_time = len(edges) - 1
    jobs = [{"specs": chunk, "column": column, "corrs": corrs, "ncorr": int(setup["ncorr"]), "engine": engine,
             "edges": list(map(float, edges)), "refant": int(refant), "nant": nant, "view": view,
             **_model_kwargs(setup, model)}
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
    accumulated = {"": ({}, {}), "model_": ({}, {})}
    for part in _execute("timeseries_job", jobs, workers):
        if not part:
            continue
        others, bins = np.divmod(part["keys"], n_time)
        for prefix, (sums, counts) in accumulated.items():
            if f"{prefix}sums" not in part:
                continue
            for other, bin_index, total, count in zip(others, bins, part[f"{prefix}sums"], part[f"{prefix}counts"]):
                if int(other) not in sums:
                    sums[int(other)] = np.zeros((n_time, total.size), dtype=np.complex128)
                    counts[int(other)] = np.zeros((n_time, total.size), dtype=np.float64)
                sums[int(other)][bin_index] += total
                counts[int(other)][bin_index] += count
    averages = {}
    for prefix, (sums, counts) in accumulated.items():
        averages[prefix] = {}
        for other, total in sums.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                averages[prefix][other] = np.where(counts[other] > 0, total / np.maximum(counts[other], 1), np.nan)
    return {"baselines": averages[""], "model_baselines": averages["model_"],
            "seconds": _time.perf_counter() - started}


# ---------------------------------------------------------------------------
# Time-averaged spectra: cross-correlations to a reference antenna, autocorrelations; subband phases per scan
# ---------------------------------------------------------------------------
def spectrum_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                 refant: int, nant: int, nddid: int, view: Optional[dict] = None,
                 model: Optional[list[dict]] = None, chan_freq=None, ddid_to_spw=None,
                 block: Optional[dict] = None) -> dict:
    """Worker job: per (other antenna, subband), the sum and count over rows of the unflagged samples of
    ``refant``'s cross-correlations, per channel and hand (and of the component ``model`` under the same flags)."""
    if block is None:
        block = read_view_runs(specs, _columns("spectrum_job", column, model=model), engine=engine, view=view,
                               corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    other = np.where(ant1 == refant, ant2, ant1)
    keep = ((ant1 == refant) | (ant2 == refant)) & (ant1 != ant2) & (other < nant)
    if not keep.any():
        return {}
    flags = np.asarray(block["FLAG"], dtype=bool)[keep]
    values = np.where(flags, np.nan, block[column][keep])
    keys = other[keep] * nddid + np.asarray(block["DATA_DESC_ID"], dtype=np.int64)[keep]
    unique, sums, counts = _reduce(keys, values.astype(np.complex128))
    out = {"keys": unique, "sums": sums, "counts": counts}
    model_values = masked_model(model, block, flags, chan_freq, ddid_to_spw, rows=keep)
    if model_values is not None:
        _, out["model_sums"], out["model_counts"] = _reduce(keys, model_values)
    return out


def autocorr_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                 nant: int, nddid: int, view: Optional[dict] = None, block: Optional[dict] = None) -> dict:
    """Worker job: per (antenna, subband), the sum and count over rows of the autocorrelation amplitudes per
    channel and hand. The flags are ignored (the autocorrelations are all flagged by then); exact zeros (a
    subband the station never recorded) are left out."""
    if block is None:
        block = read_view_runs(specs, _columns("autocorr_job", column), engine=engine, view=view,
                               corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    keep = (ant1 == np.asarray(block["ANTENNA2"], dtype=np.int64)) & (ant1 < nant)
    if not keep.any():
        return {}
    amplitude = np.abs(block[column][keep]).astype(np.float64)
    amplitude = np.where(amplitude == 0, np.nan, amplitude)
    keys = ant1[keep] * nddid + np.asarray(block["DATA_DESC_ID"], dtype=np.int64)[keep]
    unique, sums, counts = _reduce(keys, amplitude)
    return {"keys": unique, "sums": sums, "counts": counts}


def subband_phase_job(*, specs: list[dict], column: str, corrs: Optional[list[int]], ncorr: int, engine: str,
                      refant: int, nant: int, nddid: int, first: int, last: int, view: Optional[dict] = None,
                      block: Optional[dict] = None) -> dict:
    """Worker job: per (other antenna, scan, subband), the sum and count of the unflagged samples of channels
    ``first..last`` of ``refant``'s cross-correlations over rows and channels, per hand."""
    if block is None:
        block = read_view_runs(specs, _columns("subband_phase_job", column), engine=engine, view=view,
                               corrs=None if corrs is None else np.asarray(corrs), ncorr=ncorr)
    if not block:
        return {}
    ant1 = np.asarray(block["ANTENNA1"], dtype=np.int64)
    ant2 = np.asarray(block["ANTENNA2"], dtype=np.int64)
    other = np.where(ant1 == refant, ant2, ant1)
    keep = ((ant1 == refant) | (ant2 == refant)) & (ant1 != ant2) & (other < nant)
    if not keep.any():
        return {}
    values = np.where(np.asarray(block["FLAG"], dtype=bool)[keep], np.nan, block[column][keep])[:, first:last]
    finite = np.isfinite(values)
    row_sums = np.where(finite, values, 0).sum(axis=1, dtype=np.complex128)        # (nrow, npol)
    row_counts = finite.sum(axis=1)
    scans = np.asarray(block["SCAN_NUMBER"], dtype=np.int64)[keep]
    keys = (other[keep] * 1_000_000 + scans) * nddid + np.asarray(block["DATA_DESC_ID"], dtype=np.int64)[keep]
    order = np.argsort(keys, kind="stable")
    unique, starts = np.unique(keys[order], return_index=True)
    return {"keys": unique, "sums": np.add.reduceat(row_sums[order], starts, axis=0),
            "counts": np.add.reduceat(row_counts[order], starts, axis=0)}


def _run_keyed(ms, function: str, *, fields: Optional[list[str]], scans: Optional[list[int]], column: str,
               corrs: Optional[list[int]], workers: Optional[int], **extra) -> tuple[dict, list[dict]]:
    """Run a keyed-sum job over the rows of ``fields``/``scans``; returns the setup and the job results."""
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    field_ids = None
    if fields:
        field_ids = {setup["field_names"].index(name) for name in fields if name in setup["field_names"]}
    selected = select_runs(layout, fields=field_ids, scans=None if not scans else set(int(s) for s in scans))
    view = _view(ms, column, field_ids, setup, layout)
    jobs = [dict(extra, specs=chunk, column=column, corrs=corrs, ncorr=int(setup["ncorr"]), engine=engine,
                 nant=len(setup["antenna_names"]), nddid=len(setup["ddid_to_spw"]), view=view)
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
    return setup, [part for part in _execute(function, jobs, workers) if part]


def _per_key(parts: list[dict], prefix: str = "") -> tuple[dict, dict]:
    """Sums and counts of the job results added up per key (``prefix="model_"``: those of the model)."""
    sums, counts = {}, {}
    for part in parts:
        if f"{prefix}sums" not in part:
            continue
        for key, total, count in zip(part["keys"], part[f"{prefix}sums"], part[f"{prefix}counts"]):
            key = int(key)
            sums[key] = sums.get(key, 0) + total
            counts[key] = counts.get(key, 0) + count
    return sums, counts


def read_spectrum(ms, *, fields: Optional[list[str]], scans: Optional[list[int]], column: str,
                  corrs: Optional[list[int]], refant: int, workers: Optional[int] = None,
                  model: Optional[list[dict]] = None) -> dict:
    """Time-averaged (vector) spectra of the baselines to ``refant``: ``{other antenna: complex (nspw, nchan,
    npol)}`` (``nan`` where no unflagged sample) under ``spectra``, the same for the component ``model`` under
    ``model_spectra`` (empty without one); ``seconds``."""
    started = _time.perf_counter()
    setup = read_setup(ms, engine=table_engine())
    setup, parts = _run_keyed(ms, "spectrum_job", fields=fields, scans=scans, column=column, corrs=corrs,
                              workers=workers, refant=int(refant), **_model_kwargs(setup, model))
    nddid = len(setup["ddid_to_spw"])
    nspw = int(np.max(setup["ddid_to_spw"])) + 1 if nddid else 0
    out = {}
    for prefix in ("", "model_"):
        sums, counts = _per_key(parts, prefix)
        spectra: dict[int, np.ndarray] = {}
        for key, total in sums.items():
            other, ddid = divmod(key, nddid)
            if other not in spectra:
                spectra[other] = np.full((nspw,) + total.shape, np.nan + 0j)
            with np.errstate(invalid="ignore", divide="ignore"):
                spectra[other][int(setup["ddid_to_spw"][ddid])] = np.where(counts[key] > 0, total / counts[key],
                                                                           np.nan)
        out[f"{prefix}spectra"] = spectra
    return dict(out, seconds=_time.perf_counter() - started)


def read_autocorr_spectrum(ms, *, fields: Optional[list[str]], scans: Optional[list[int]], column: str,
                           corrs: Optional[list[int]], workers: Optional[int] = None) -> dict:
    """Time-averaged autocorrelation amplitude spectra: ``{antenna: (nspw, nchan, npol)}`` under ``spectra``."""
    started = _time.perf_counter()
    setup, parts = _run_keyed(ms, "autocorr_job", fields=fields, scans=scans, column=column, corrs=corrs,
                              workers=workers)
    nddid = len(setup["ddid_to_spw"])
    nspw = int(np.max(setup["ddid_to_spw"])) + 1 if nddid else 0
    sums, counts = _per_key(parts)
    spectra: dict[int, np.ndarray] = {}
    for key, total in sums.items():
        antenna, ddid = divmod(key, nddid)
        if antenna not in spectra:
            spectra[antenna] = np.full((nspw,) + total.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            spectra[antenna][int(setup["ddid_to_spw"][ddid])] = np.where(counts[key] > 0, total / counts[key], np.nan)
    return {"spectra": spectra, "seconds": _time.perf_counter() - started}


def read_subband_phases(ms, *, fields: list[str], scans: list[int], column: str, corrs: Optional[list[int]],
                        refant: int, first: int, last: int, workers: Optional[int] = None) -> dict:
    """Mean phase [deg] of channels ``first..last`` per (other antenna, scan, subband) of the baselines to
    ``refant``: ``{other antenna: {scan: (nspw, npol)}}`` under ``phases``."""
    started = _time.perf_counter()
    setup, parts = _run_keyed(ms, "subband_phase_job", fields=fields, scans=scans, column=column, corrs=corrs,
                              workers=workers, refant=int(refant), first=int(first), last=int(last))
    nddid = len(setup["ddid_to_spw"])
    nspw = int(np.max(setup["ddid_to_spw"])) + 1 if nddid else 0
    sums, counts = _per_key(parts)
    phases: dict[int, dict] = {}
    for key, total in sums.items():
        rest, ddid = divmod(key, nddid)
        other, scan = divmod(rest, 1_000_000)
        per_scan = phases.setdefault(other, {})
        if scan not in per_scan:
            per_scan[scan] = np.full((nspw, total.shape[0]), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(counts[key] > 0, total / counts[key], np.nan)
        per_scan[scan][int(setup["ddid_to_spw"][ddid])] = np.degrees(np.angle(mean))
    return {"phases": phases, "seconds": _time.perf_counter() - started}


# ---------------------------------------------------------------------------
# uv coverage
# ---------------------------------------------------------------------------
def uv_coverage_job(*, specs: list[dict], engine: str, ncorr: int, view: Optional[dict] = None) -> dict:
    """Worker job: FIELD_ID, U and V [m] of the cross-correlation rows that are not entirely flagged, in row
    order."""
    block = read_runs(specs, ["UVW", "FLAG", "FLAG_ROW", "ANTENNA1", "ANTENNA2"], engine=engine)
    if not block:
        return {}
    flagged = np.asarray(block["FLAG_ROW"], dtype=bool) | np.asarray(block["FLAG"], dtype=bool).all(axis=(1, 2))
    keep = (np.asarray(block["ANTENNA1"]) != np.asarray(block["ANTENNA2"])) & ~flagged
    uvw = np.asarray(block["UVW"], dtype=np.float64)[keep]
    return {"field": np.asarray(block["FIELD_ID"], dtype=np.int64)[keep], "u": uvw[:, 0], "v": uvw[:, 1]}


def read_uv_coverage(ms, *, fields: Optional[list[str]], max_points: int, workers: Optional[int] = None) -> dict:
    """The sampled (u, v) [m] of the first data description per field, as the CASA reader selects them: the
    cross-correlations not entirely flagged, every k-th row of a field with more than ``max_points``.

    Returns
    -------
    dict
        ``fields`` (``{field id: (u, v)}`` arrays in metres) and ``seconds``.
    """
    started = _time.perf_counter()
    engine = table_engine()
    setup = read_setup(ms, engine=engine)
    layout = read_layout(ms, engine=engine)
    field_ids = None
    if fields:
        field_ids = {setup["field_names"].index(name) for name in fields if name in setup["field_names"]}
    selected = select_runs(layout, fields=field_ids, ddids={0})
    jobs = [{"specs": chunk, "engine": engine, "ncorr": int(setup["ncorr"])}
            for chunk in split_rows(run_specs(layout, selected), PLOT_ROWS)]
    parts = [part for part in run_jobs("vlbipy.solvers.plot_read:uv_coverage_job", jobs, workers) if part]
    coverage: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if parts:
        field = np.concatenate([part["field"] for part in parts])
        u, v = np.concatenate([part["u"] for part in parts]), np.concatenate([part["v"] for part in parts])
        for fid in np.unique(field):
            rows = np.flatnonzero(field == fid)
            rows = rows[::max(1, int(np.ceil(rows.size / max_points)))]
            coverage[int(fid)] = (u[rows], v[rows])
    return {"fields": coverage, "seconds": _time.perf_counter() - started}
