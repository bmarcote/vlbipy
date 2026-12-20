"""Dask-MS backend: the CASA pipeline with the calibration engine replaced by fast numpy solvers.

The measurement set stays the single source of truth, written by the native
FITS-IDI import (:func:`vlbipy.solvers.idi_import.import_fitsidi` — CASA's
``importfitsidi`` + ``partition`` without CASA; a file the native importer does
not cover still goes through the CASA tasks), and flagged, calibrated and exported
natively. What changes most is every step that used to dominate the run time:

* fringe fitting (single-band delay, multi-band delay, the per-scan SNR survey),
* bandpass and gain solves,
* the application of the calibration (``applycal``),
* imaging, which always runs in difmapy on the per-source splits (``imager =
  "difmap"`` on the backend): a request for tclean or WSClean is redirected.

Those read and write the measurement set directly, in parallel worker processes,
through :mod:`vlbipy.solvers` (``fringefit``, ``gain``, ``applycal``),
and write ordinary CASA calibration tables, so the two backends can be mixed
freely on the same working directory. A request the fast engine does not cover
(a cal library, ``bandtype='BPOLY'``, ...) falls back to the CASA task with a
warning.

The visibilities are also exposed as lazy dask-ms datasets (``get_data``), from
the measurement set or, when one was written, from a *dask-ms zarr store*
(``<code>.zarr``: main table partitioned by FIELD_ID/DATA_DESC_ID plus all
subtables). The store is optional (``[import].zarr_store`` or ``vlbipy export``)
and read-only as far as the pipeline is concerned; it is enough on its own to
rebuild the metadata after the measurement set has been deleted.

Every table (measurement set, calibration tables) is read and written by :mod:`vlbipy.casacore_format`, with no
casacore library in the process: creating the backend makes ``native`` the default table engine
(:func:`vlbipy.solvers.msio.set_default_engine`). CASA is not imported at all unless a step has no native version
(``listobs``, ``rflag``, an import the native importer does not cover, ...): casatasks and casatools are then loaded
at that moment, with a line in the log, and only then does a CASA log file appear.

"""
import importlib.util
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..casacore_format.compat import LazyModule, NativeTools
from ..errors import BackendError
from ..logging_utils import get_logger, warnings
from ..models import Antenna, FreqSetup, ObsMetadata, Scan, Stokes
from ..solvers.msio import set_default_engine, table_engine
from ..tools import space_available_gb
from .base import Backend
from .casa import (CASA_LOCK, IMPORT_FLAG_VERSION, is_complete_table, remove_unfinished, unfinished_marker, CasaBackend,
                   CasaCalibrationOps, CasaDataOps, CasaExportOps, CasaFlagOps, SerialTasks)

logger = get_logger()

#: casatools/casatasks are not thread-safe: the CASA fallbacks (a file the native FITS-IDI import does
#: not cover, a plain-MS request, an MS upgrade) go through this lock, so a parallel multi-epoch
#: fan-out runs them one project at a time. The same lock as every casatasks call (:data:`.casa.CASA_LOCK`).
_CASA_LOCK = CASA_LOCK
#: The native FITS-IDI conversions of a campaign run one project at a time (the downloads before them stay
#: parallel): each already keeps the whole worker pool busy on the same disks, and the epochs' file indexes,
#: job lists and subtables held together in the main process got it killed by the kernel (out of memory).
_NATIVE_IMPORT_LOCK = threading.Lock()

#: Main-table columns that can never be stored (variable shape / index-only).
_SKIP_MAIN_COLUMNS = {"FLAG_CATEGORY"}

#: Default number of main-table rows per dask/zarr chunk (~100 MB of DATA for 64ch x 4pol).
_DEFAULT_CHUNK_ROWS = 50_000

#: Standard dask-ms dimension names for well-known main-table columns. All other
#: columns get per-column dimension names ("<column>-1", ...) exactly like dask-ms
#: does, so columns with equal rank but different shapes never conflict.
_DIMS_BY_COLUMN = {
    "UVW": ("row", "uvw"),
    "WEIGHT": ("row", "corr"), "SIGMA": ("row", "corr"),
    "DATA": ("row", "chan", "corr"), "FLAG": ("row", "chan", "corr"),
    "MODEL_DATA": ("row", "chan", "corr"), "CORRECTED_DATA": ("row", "chan", "corr"),
    "WEIGHT_SPECTRUM": ("row", "chan", "corr"), "SIGMA_SPECTRUM": ("row", "chan", "corr"),
}

#: casacore column valueType -> numpy dtype (casatools getcol upcasts, so we cast back).
_VALUETYPE_DTYPES = {"complex": np.complex64, "dcomplex": np.complex128, "float": np.float32,
                     "double": np.float64, "int": np.int32, "uint": np.uint32,
                     "short": np.int16, "boolean": np.bool_}


def _column_dims(name: str, ndim: int) -> tuple[str, ...]:
    """Return the dimension names for a column: standard names for known columns,
    per-column names otherwise (avoids same-rank shape conflicts within a Dataset)."""
    dims = _DIMS_BY_COLUMN.get(name)
    if dims is not None and len(dims) == ndim:
        return dims
    return ("row",) + tuple(f"{name}-{i}" for i in range(1, ndim))


def _zero_pad_cells(cells: list, dtype) -> np.ndarray:
    """Stack variably-shaped row cells into one array, zero-padding to the max shape.

    ``cells`` may contain None for undefined rows (stored as all-zero rows).
    Used for columns like GAIN_CURVE.GAIN whose per-row shape follows NUM_POLY.
    """
    shapes = [cell.shape for cell in cells if cell is not None]
    if not shapes:
        raise ValueError("no readable cells to pad")
    ndim = max(len(s) for s in shapes)
    max_shape = tuple(max(s[i] if i < len(s) else 1 for s in shapes) for i in range(ndim))
    out = np.zeros((len(cells),) + max_shape, dtype=dtype)
    for i, cell in enumerate(cells):
        if cell is not None:
            region = tuple(slice(0, n) for n in cell.shape)
            out[(i,) + region] = cell
    return out


def _read_rows(path: str, column: str, rows: np.ndarray) -> np.ndarray:
    """The cells of ``column`` at the (sorted) row indices ``rows`` of a table, row-major and in the on-disk type."""
    from ..casacore_format.table import Table
    with Table(path) as table:
        return table.getrows(column, rows)


def _table_to_dataset(path: str, rows: Optional[np.ndarray] = None, chunk_rows: int = _DEFAULT_CHUNK_ROWS,
                      attrs: Optional[dict] = None, skip: set = frozenset(), lazy: bool = True):
    """Build a dask-ms Dataset of the rows ``rows`` (None: all) of one (sub)table, read natively.

    With ``lazy=True`` (main table) columns become delayed chunked reads. With
    ``lazy=False`` (subtables, which are small) columns are read fully up front,
    so any read failure surfaces here instead of inside a later dask compute.

    Columns whose first cell is undefined (e.g. HISTORY.APP_PARAMS) are skipped
    (debug log). Columns with variable row shapes (e.g. GAIN_CURVE.GAIN, whose shape
    follows NUM_POLY) are zero-padded to the maximum shape so no data is lost.
    Returns None for an empty selection.
    """
    import dask
    import dask.array as da
    from daskms import Dataset

    from ..casacore_format.table import Table

    table_name = Path(path).name
    probes, eager = {}, {}
    with Table(path) as table:
        rows = np.arange(table.nrows()) if rows is None else np.asarray(rows)
        if rows.size == 0:
            return None
        for name in table.colnames():
            if name in skip:
                continue
            first = table.getcol(name, int(rows[0]), 1)
            if not len(first) or first[0] is None:
                logger.debug("skipping column {} of {}: its first cell is undefined", name, table_name)
                continue
            if lazy:
                probes[name] = np.asarray(first)
                continue
            values = table.getcol(name)
            if isinstance(values, list) and not isinstance(values[0], str):
                cells = [None if cell is None else np.asarray(cell) for cell in values]
                if cells[0].dtype == object:                                        # strings
                    cells = [None if cell is None else cell.astype(str) for cell in cells]
                try:
                    values = _zero_pad_cells(cells, np.result_type(*{c.dtype for c in cells if c is not None}))
                except ValueError:
                    logger.debug("skipping column {} of {}: no readable cells", name, table_name)
                    continue
                logger.debug("{}: column {} has variable row shapes; zero-padded to {}", table_name, name,
                             values.shape[1:])
            eager[name] = np.asarray(values)[rows]

    data_vars = {}
    if not lazy:
        for name, values in eager.items():
            data_vars[name] = (_column_dims(name, values.ndim), da.from_array(values, chunks=values.shape))
        return Dataset(data_vars, attrs=attrs or {}) if data_vars else None

    pieces = [rows[start:start + chunk_rows] for start in range(0, rows.size, chunk_rows)]
    for name, probe in probes.items():
        blocks = [da.from_delayed(dask.delayed(_read_rows)(path, name, piece),
                                  shape=(piece.size,) + probe.shape[1:], dtype=probe.dtype) for piece in pieces]
        data_vars[name] = (_column_dims(name, probe.ndim), da.concatenate(blocks, axis=0))
    return Dataset(data_vars, attrs=attrs or {})


def _main_datasets(ms: Path, chunk_rows: int = _DEFAULT_CHUNK_ROWS) -> list:
    """The main table as lazy dask-ms datasets, one per (FIELD_ID, DATA_DESC_ID) as ``xds_from_ms`` gives them."""
    from ..casacore_format.table import Table
    with Table(ms) as table:
        fields, ddids = (np.asarray(table.getcol(name)) for name in ("FIELD_ID", "DATA_DESC_ID"))
    pairs = sorted(set(zip(fields.tolist(), ddids.tolist())))
    logger.info("  {} partitions (FIELD_ID x DATA_DESC_ID), {} rows", len(pairs), len(fields))
    datasets = [_table_to_dataset(str(ms), np.flatnonzero((fields == field_id) & (ddids == ddid)), chunk_rows,
                                  attrs={"FIELD_ID": int(field_id), "DATA_DESC_ID": int(ddid)},
                                  skip=_SKIP_MAIN_COLUMNS)
                for field_id, ddid in pairs]
    return [dataset for dataset in datasets if dataset is not None]


def _list_subtables(ms: Path) -> list[str]:
    """Return the names of the subtables present in a measurement set directory."""
    return sorted(p.name for p in ms.iterdir() if p.is_dir() and (p / "table.dat").is_file())


def ms_to_daskms(ms, store, chunk_rows: int = _DEFAULT_CHUNK_ROWS) -> Path:
    """Convert a measurement set to a dask-ms zarr store (main table + subtables).

    Parameters
    ----------
    ms : str or pathlib.Path
        The input measurement set.
    store : str or pathlib.Path
        Output zarr store path (created; must not exist).
    chunk_rows : int
        Main-table rows per chunk.

    Returns
    -------
    pathlib.Path
        The store path.
    """
    import dask
    from daskms.experimental.zarr import xds_to_zarr

    ms, store = Path(ms), Path(store)
    if not ms.is_dir():
        raise BackendError(f"measurement set not found: {ms}")
    logger.info("converting {} -> dask-ms store {}", ms.name, store.name)
    dask.compute(xds_to_zarr(_main_datasets(ms, chunk_rows), str(store)))
    # Subtables are converted one by one (they are small and read up front), so a bad table skips just that
    # table, with its partial directory removed, instead of aborting the whole conversion.
    for name in _list_subtables(ms):
        try:
            sub = _table_to_dataset(str(ms / name), lazy=False)
            if sub is not None:
                dask.compute(xds_to_zarr([sub], f"{store}::{name}"))
        except Exception as exc:  # noqa: BLE001 - optional subtables must not abort conversion
            warnings.warn(f"could not convert subtable {name}: {exc}")
            shutil.rmtree(store / name, ignore_errors=True)  # drop any partial write

    logger.info("dask-ms store written: {}", store)
    return store


class DaskMsPlotReads:
    """Parallel replacements of the CASA readers behind the slow diagnostic plots (see
    :mod:`vlbipy.solvers.plot_read`); mixed into :class:`DaskMsDataOps`."""

    def shared_reads(self, project_code: str):
        """Start recording the reads of a set of plots, to make them in one pass
        (:class:`vlbipy.solvers.plot_read.SharedReads`; :func:`vlbipy.plot_jobs.run_plot_jobs` drives it)."""
        from ..solvers.plot_read import shared_reads
        return shared_reads(self.backend.ms_path(project_code))

    def read_dynamic_spectra(self, project_code: str, *, field: str = "", column: str = "corrected",
                             max_time_bins: int = 200, stokes_i: bool = True,
                             metadata: Optional[ObsMetadata] = None) -> dict:
        from ..solvers.plot_read import read_dynamic_spectra
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        wanted = [f for f in field.split(",") if f]
        scans = [s for s in meta.scans if not wanted or s.source in wanted]
        if not scans:
            raise BackendError(f"{project_code}: no scans on {field!r}")
        n_time = max(1, int(max_time_bins))
        edges = np.linspace(min(s.time_start for s in scans), max(s.time_end for s in scans), n_time + 1)
        pol_indices, pol_labels = parallel_hand_indices(meta)
        result = read_dynamic_spectra(self.backend.ms_path(project_code), fields=wanted or None,
                                      column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                      corrs=list(pol_indices), edges=edges, stokes_i=stokes_i)
        names = list(meta.antennas)
        spectra = {(names[a], names[b]): grid for (a, b), grid in result["spectra"].items()}
        counts = {(names[a], names[b]): grid for (a, b), grid in result["counts"].items()}
        present = sorted({name for pair in spectra for name in pair}, key=names.index)
        logger.info("read_dynamic_spectra[dask-ms]: {} baseline(s) over {} time bins x {} channels ({}) in {:.1f}s",
                    len(spectra), n_time, meta.freq_setup.n_subbands * meta.freq_setup.n_channels,
                    "Stokes I" if stokes_i else ",".join(pol_labels), result["seconds"])
        return {"baselines": spectra, "counts": counts, "antennas": present,
                "times": ((edges[:-1] + edges[1:]) / 2.0).tolist(),
                "frequencies_ghz": meta.freq_setup.frequencies_ghz(), "field": field, "column": column,
                "stokes_i": stokes_i}

    def _time_evolution_rows(self, project_code: str, meta: ObsMetadata, scans: list, refant: str,
                             refant_id: int, subband: int, first: int, last: int, column_name: str,
                             pol_indices: list[int]) -> tuple:
        """The same rows as the CASA reader, read in parallel (one subband, the central channels only)."""
        from ..solvers.msio import read_setup
        from ..solvers.plot_read import read_time_evolution_rows
        ms_path = self.backend.ms_path(project_code)
        ddid_to_spw = read_setup(ms_path)["ddid_to_spw"]
        ncorr = len(meta.freq_setup.polarizations)
        return read_time_evolution_rows(
            ms_path, column=column_name.upper(),
            corrs=None if list(pol_indices) == list(range(ncorr)) else list(pol_indices), refant=refant_id,
            ddids=[ddid for ddid, spw in enumerate(ddid_to_spw) if int(spw) == int(subband)],
            scans=[s.scan_number for s in scans], channels=list(range(first, last + 1)))

    def read_uvdistance(self, project_code: str, *, field: str = "", column: str = "corrected",
                        time_bin: float = 10.0, with_model: bool = False,
                        metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Amplitude/phase against uv distance, read in parallel; ``model`` (components) is averaged alongside
        in place of the MODEL_DATA column of ``with_model``."""
        from ..solvers.plot_read import read_uvdistance
        from ..solvers.skymodel import usable
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        pol_indices, pol_labels = parallel_hand_indices(meta)
        ms_path = self.backend.ms_path(project_code)
        model = usable(model) or None
        with_model = bool(model) or (with_model and self._has_column(ms_path, "MODEL_DATA"))
        wanted = [f for f in field.split(",") if f]
        starts = {s.scan_number: s.time_start for s in meta.scans if not wanted or s.source in wanted}
        result = read_uvdistance(ms_path, fields=wanted or None,
                                 column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                 corrs=list(pol_indices), time_bin=time_bin, scan_starts=starts,
                                 with_model=with_model, model=model)
        logger.info("read_uvdistance[dask-ms]: {} averaged point(s) on {} ({} s bins, per subband{}) in {:.1f}s",
                    result["uvdist_mlambda"].size, field or "all fields", time_bin,
                    ", with model" if with_model else "", result["seconds"])
        out = {"uvdist_mlambda": result["uvdist_mlambda"], "values": result["values"], "polarizations": pol_labels,
               "field": field, "column": column, "time_bin": time_bin}
        if with_model and result["model"] is not None:
            out["model"] = {"uvdist_mlambda": result["uvdist_mlambda"], "values": result["model"]}
        return out


    def read_baseline_timeline(self, project_code: str, *, field: str, column: str = "corrected",
                               delay_search: bool = False, scans: Optional[list] = None,
                               metadata: Optional[ObsMetadata] = None) -> dict:
        """The band-averaged amplitude per baseline and integration, read in parallel (same output as
        :meth:`CasaDataOps.read_baseline_timeline`; 26 min there for a phase calibrator of GL048)."""
        from ..solvers.plot_read import read_baseline_timeline
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        wanted = {int(number) for number in scans} if scans else None
        field_scans = [s.scan_number for s in meta.scans if s.source == field and (wanted is None or
                                                                                    s.scan_number in wanted)]
        if not field_scans:
            raise BackendError(f"{project_code}: no scans on {field!r}")
        pol_indices, _ = parallel_hand_indices(meta)
        antenna_names = list(meta.antennas)
        n_antenna = len(antenna_names)
        try:
            result = read_baseline_timeline(self.backend.ms_path(project_code), field=field,
                                            column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                            corrs=list(pol_indices), scans=field_scans, nant=n_antenna,
                                            delay_search=delay_search)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
        if not result["time"].size:
            raise BackendError(f"{project_code}: no unflagged {column} data on {field!r}")
        times = np.unique(result["time"])
        index = np.searchsorted(times, result["time"])
        low, high = np.divmod(result["baseline"], n_antenna)
        sums = np.zeros((n_antenna, n_antenna, times.size), dtype=complex)
        counts = np.zeros((n_antenna, n_antenna, times.size))
        np.add.at(sums, (low, high, index), result["sum"])          # one vote per subband
        np.add.at(counts, (low, high, index), result["count"])
        with np.errstate(invalid="ignore", divide="ignore"):
            amplitude = np.where(counts > 0, np.abs(sums) / np.maximum(counts, 1.0), np.nan)
        amplitude = np.fmax(amplitude, np.transpose(amplitude, (1, 0, 2)))
        scan_of_time = np.zeros(times.size, dtype=int)
        scan_of_time[index] = result["scan"]
        steps = np.diff(times)
        integration = float(np.min(steps[steps > 0])) if (steps > 0).any() else 0.0
        logger.info("read_baseline_timeline[dask-ms]: {} on {}: {} integration(s) of {:.1f} s in {} scan(s), {:.1f}s",
                    column, field, times.size, integration, np.unique(scan_of_time).size, result["seconds"])
        return {"antennas": antenna_names, "times": times, "scans": scan_of_time, "amplitude": amplitude,
                "integration": integration, "field": field, "column": column}

    def read_total_visibility(self, project_code: str, *, fields: Optional[list[str]] = None,
                              column: str = "corrected", metadata: Optional[ObsMetadata] = None) -> dict:
        """The light curve of every source, read in one parallel pass (see :meth:`CasaDataOps.read_total_visibility`).

        The CASA reader selects every scan and subband separately through the ``ms`` tool: 22 000 selections
        and six hours on GL048 (a 22 M-row Multi-MS), against minutes here.
        """
        from ..solvers.plot_read import read_total_visibility
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        wanted = list(fields or meta.source_names)
        pol_indices, _ = parallel_hand_indices(meta)
        try:
            result = read_total_visibility(self.backend.ms_path(project_code), fields=wanted,
                                           column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                           corrs=list(pol_indices))
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
        names = result["field_names"]
        sources = {}
        keep = result["count"] > 0
        for field_id in np.unique(result["field"][keep]):
            rows = keep & (result["field"] == field_id)
            sources[names[int(field_id)]] = {"times": result["time"][rows], "vis_sum": result["sum"][rows],
                                             "n_vis": result["count"][rows].astype(float),
                                             "scans": result["scan"][rows].astype(np.int64)}
        time_start = min((float(e["times"].min()) for e in sources.values()),
                         default=float(meta.time_range[0]) if meta.time_range else 0.0)
        logger.info("read_total_visibility[dask-ms]: {} source(s), {} integration(s) from the {} column in {:.1f}s",
                    len(sources), sum(e["times"].size for e in sources.values()), column, result["seconds"])
        return {"sources": sources, "column": column, "time_start": time_start}


    def read_timeseries(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                        refant: str = "", column: str = "corrected", max_time_bins: int = 300,
                        metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Amplitude/phase against time of the baselines to ``refant``, read in parallel (same output as
        :meth:`CasaDataOps.read_timeseries`, which reads every subband through the ``ms`` tool). With ``model``
        (components) the model averaged the same way is returned under ``model_baselines``."""
        from ..solvers.plot_read import read_timeseries
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        refant = refant or self.backend.calibrate.refant_chain(meta, "").split(",")[0]
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} is not in the array")
        wanted = [f for f in field.split(",") if f]
        wanted_scans = {int(number) for number in (scans or [])}
        selected_scans = [s for s in meta.scans
                          if (not wanted or s.source in wanted)
                          and (not wanted_scans or s.scan_number in wanted_scans)]
        if not selected_scans:
            raise BackendError(f"{project_code}: no scans matching field={field!r}, scans={scans or 'all'}")
        # The bins of the CASA reader: within scans, never across a scan boundary.
        span = max(s.time_end for s in selected_scans) - min(s.time_start for s in selected_scans)
        bin_width = max(span / max(int(max_time_bins), 1), 1.0)
        edges: list[float] = []
        for scan in sorted(selected_scans, key=lambda s: s.time_start):
            n_scan_bins = max(1, int(np.ceil(scan.duration_sec / bin_width)))
            edges.extend(np.linspace(scan.time_start, scan.time_end, n_scan_bins + 1)[:-1])
            edges.append(scan.time_end)
        edges = np.asarray(edges, dtype=float)
        pol_indices, pol_labels = parallel_hand_indices(meta)
        result = read_timeseries(self.backend.ms_path(project_code), fields=wanted or None,
                                 scans=sorted(wanted_scans) or None,
                                 column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                 corrs=list(pol_indices), refant=antenna_names.index(refant), edges=edges,
                                 model=model)
        baselines = {f"{refant}-{antenna_names[other]}": values for other, values in result["baselines"].items()
                     if other < len(antenna_names)}
        model_baselines = {f"{refant}-{antenna_names[other]}": values
                           for other, values in result["model_baselines"].items() if other < len(antenna_names)}
        logger.info("read_timeseries[dask-ms]: {} baseline(s) to {} over {} time bins in {:.1f}s",
                    len(baselines), refant, len(edges) - 1, result["seconds"])
        return {"baselines": dict(sorted(baselines.items())), "times": ((edges[:-1] + edges[1:]) / 2.0).tolist(),
                "polarizations": pol_labels, "refant": refant, "field": field, "column": column,
                "model_baselines": model_baselines}

    # For readers that go through the ``ms`` tool (CASA) rather than the native ones, which correct DATA as
    # they read it: a deferred calibration (vlbipy.solvers.corrected) is written first.
    def _corrected_written(self, project_code: str, column: str) -> None:
        if column == "corrected":
            self.backend.calibrate.ensure_corrected(project_code)

    def _selected_scans(self, meta: ObsMetadata, field: str, scans: Optional[list]) -> tuple[list, list]:
        """The field names and scan numbers a ``field``/``scans`` selection of the CASA readers covers."""
        wanted = [f for f in field.split(",") if f]
        numbers = sorted(int(s) for s in (scans or []))
        return wanted, numbers

    def read_spectrum(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                      refant: str = "", column: str = "corrected", all_pols: bool = False,
                      metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Time-averaged spectra of the baselines to ``refant``, read in parallel (same output as
        :meth:`CasaDataOps.read_spectrum`, which reads through the ``ms`` tool). With ``model`` (components)
        the model averaged the same way is returned under ``model_spectra``."""
        from ..solvers.plot_read import read_spectrum
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        refant = refant or self.backend.calibrate.refant_chain(meta, "").split(",")[0]
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} is not in the array")
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        if all_pols:
            pol_indices = list(range(len(meta.freq_setup.polarizations)))
            pol_labels = [p.name for p in meta.freq_setup.polarizations]
        else:
            pol_indices, pol_labels = parallel_hand_indices(meta)
        wanted, numbers = self._selected_scans(meta, field, scans)
        result = read_spectrum(self.backend.ms_path(project_code), fields=wanted or None,
                               scans=numbers or None,
                               column={"corrected": "CORRECTED_DATA", "data": "DATA",
                                       "model": "MODEL_DATA"}[column],
                               corrs=list(pol_indices), refant=antenna_names.index(refant), model=model)
        spectra = {antenna_names[k]: v for k, v in result["spectra"].items() if k < len(antenna_names)}
        model_spectra = {antenna_names[k]: v for k, v in result["model_spectra"].items() if k < len(antenna_names)}
        logger.info("read_spectrum[dask-ms]: {} baseline(s) to {} from the {} column ({} x {} channels) in {:.1f}s",
                    len(spectra), refant, column, n_spw, n_chan, result["seconds"])
        return {"antennas": sorted(spectra), "spectra": spectra, "refant": refant,
                "n_spw": n_spw, "n_channels": n_chan, "polarizations": pol_labels,
                "frequencies_ghz": [meta.freq_setup.frequencies_ghz(s) for s in range(n_spw)],
                "column": column, "field": field, "scans": list(scans or []), "model_spectra": model_spectra}

    def read_autocorr_spectrum(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                               column: str = "data", metadata: Optional[ObsMetadata] = None) -> dict:
        """Time-averaged autocorrelation amplitude spectra, read in parallel (same output as
        :meth:`CasaDataOps.read_autocorr_spectrum`)."""
        from ..solvers.plot_read import read_autocorr_spectrum
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        antenna_names = list(meta.antennas)
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        pol_indices, pol_labels = parallel_hand_indices(meta)
        wanted, numbers = self._selected_scans(meta, field, scans)
        result = read_autocorr_spectrum(self.backend.ms_path(project_code), fields=wanted or None,
                                        scans=numbers or None,
                                        column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                        corrs=list(pol_indices))
        spectra = {antenna_names[k]: v for k, v in result["spectra"].items() if k < len(antenna_names)}
        logger.info("read_autocorr_spectrum[dask-ms]: {} antenna(s) on {} scan(s) of {} from the {} column in "
                    "{:.1f}s", len(spectra), len(scans or []) or "all", field or "all fields", column,
                    result["seconds"])
        return {"antennas": sorted(spectra, key=antenna_names.index), "spectra": spectra,
                "n_spw": n_spw, "n_channels": n_chan, "polarizations": pol_labels,
                "frequencies_ghz": [meta.freq_setup.frequencies_ghz(s) for s in range(n_spw)],
                "scans": list(scans or []), "field": field, "column": column}

    def read_subband_phases(self, project_code: str, *, fields: list[str], refant: str,
                            column: str = "corrected", channel_fraction: float = 0.8,
                            metadata: Optional[ObsMetadata] = None) -> dict:
        """Per scan and baseline to ``refant`` the mean phase of every subband, read in parallel (same output as
        :meth:`CasaDataOps.read_subband_phases`)."""
        from ..solvers.plot_read import read_subband_phases
        from .casa import parallel_hand_indices
        meta = metadata or self.get_metadata(project_code, [], "")
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} not in the data")
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        pol_indices, pol_labels = parallel_hand_indices(meta)
        scans = [s for s in meta.scans if s.source in set(fields)]
        margin = int(round(n_chan * (1.0 - channel_fraction) / 2.0))
        result = read_subband_phases(self.backend.ms_path(project_code), fields=list(fields),
                                     scans=[s.scan_number for s in scans],
                                     column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                                     corrs=list(pol_indices), refant=antenna_names.index(refant), first=margin,
                                     last=max(margin + 1, n_chan - margin))
        named = {}
        for other, per_scan in result["phases"].items():
            if other >= len(antenna_names):
                continue
            grid = np.full((len(scans), n_spw, len(pol_indices)), np.nan)
            for row, scan in enumerate(scans):
                if scan.scan_number in per_scan:
                    grid[row] = per_scan[scan.scan_number]
            named[antenna_names[other]] = grid
        logger.info("read_subband_phases[dask-ms]: {} baseline(s) to {} over {} scan(s) of {} ({} column) in {:.1f}s",
                    len(named), refant, len(scans), ",".join(fields), column, result["seconds"])
        return {"antennas": sorted(named, key=antenna_names.index), "phases": named, "refant": refant,
                "scans": [{"scan": s.scan_number, "source": s.source,
                           "time": 0.5 * (s.time_start + s.time_end)} for s in scans],
                "polarizations": pol_labels, "n_spw": n_spw, "column": column, "fields": list(fields)}

    def read_uv_coverage(self, project_code: str, *, field: str = "", max_points: int = 200_000,
                         metadata: Optional[ObsMetadata] = None) -> dict:
        """The sampled (u, v) points per source in Mlambda, read in parallel (same output as
        :meth:`CasaDataOps.read_uv_coverage`)."""
        from ..solvers.plot_read import read_uv_coverage
        meta = metadata or self.get_metadata(project_code, [], "")
        names = {fid: name for name, fid in meta.source_ids.items()}
        frequency = float(meta.freq_setup.ref_freq)
        to_mlambda = frequency / 299792458.0 / 1e6
        result = read_uv_coverage(self.backend.ms_path(project_code),
                                  fields=[f for f in field.split(",") if f] or None,
                                  max_points=int(max_points))
        fields = {names.get(fid, f"field{fid}"): {"u": (u * to_mlambda).tolist(), "v": (v * to_mlambda).tolist()}
                  for fid, (u, v) in result["fields"].items()}
        logger.info("read_uv_coverage[dask-ms]: {} field(s), {} point(s) on {} in {:.1f}s", len(fields),
                    sum(len(f["u"]) for f in fields.values()), field or "all fields", result["seconds"])
        return {"fields": fields, "unit": "Mlambda", "freq_ghz": frequency / 1e9}


class DaskMsDataOps(DaskMsPlotReads, CasaDataOps):
    """CASA data operations plus lazy dask-ms access and the optional zarr store."""

    #: The native importer (:mod:`vlbipy.solvers.idi_import`) writes per-channel weights: a reset rebuilds them.
    IMPORT_WRITES_SPECTRA = True

    def _has_ms(self, project_code: str) -> bool:
        """True when the project's measurement set is on disk and complete (an interrupted import's is not)."""
        return (is_complete_table(self.backend.ms_path(project_code))
                and not unfinished_marker(self.work_dir, project_code).exists())

    def is_imported(self, project_code: str) -> bool:
        """Return True if the measurement set or, failing that, the dask-ms store exists."""
        return self._has_ms(project_code) or self.backend.store_path(project_code).is_dir()

    def import_data(self, project_code: str, source_names: list[str], *, scan_gap: int = 15,
                    files: Optional[list[str]] = None, delete: bool = False, mms: bool = True,
                    zarr_store: bool = False, workers: Optional[int] = None, antab: Optional[dict] = None,
                    prefer=(), keep=(), **kwargs) -> None:
        """Import FITS-IDI files natively (:func:`vlbipy.solvers.idi_import.import_fitsidi`) and optionally
        convert the measurement set to a dask-ms store.

        The native import writes the Multi-MS itself (the parts land in ``SUBMSS/`` as the worker
        processes write them), so no CASA task runs at all; a file the native importer does not cover —
        DiFX/VLBA correlator output needing van Vleck or weight corrections — falls back to CASA's
        ``importfitsidi`` + ``partition`` with a warning. Anything else (an existing plain MS to upgrade,
        ``mms=False``) keeps the CASA path.

        Parameters
        ----------
        project_code : str
            Project code (names the MS and the store).
        source_names : list of str
            Passed through to the CASA import (the native one needs no source list).
        scan_gap : int
            Scan-boundary gap in seconds (importfitsidi scanreindexgap_s).
        files : list of str
            The FITS-IDI files, in order.
        delete : bool
            Redo the MS (and the store) if they exist.
        mms : bool
            Write a Multi-MS (default). Its parts are what the calibration application parallelises over, so
            a plain MS makes that step several times slower.
        zarr_store : bool
            Also write ``<code>.zarr`` (``[import].zarr_store``): a compact copy for lazy access and for
            rebuilding the report after the MS is gone. The pipeline itself never reads it.
        workers : int
            Worker processes writing the parts (native import only).
        antab : dict
            Arguments of :meth:`load_antab`: the Tsys and gain curves to load once the visibilities are in.
        prefer, keep : iterable of str
            Of sources correlated at several phase centres of one pointing, those that stay in the measurement set
            of the project; the others get one each (:func:`vlbipy.solvers.phase_centres.divide_rows`).
        """
        from ..solvers.phase_centres import remove_sets
        store = self.backend.store_path(project_code)
        if store.is_dir() and not self._has_ms(project_code) and not delete:
            logger.info("dask-ms store {} already exists and there is no measurement set; skipping import", store)
            return
        kwargs.pop("keep_ms", None)  # legacy option: the measurement set is always kept now
        target = self.work_dir / f"{project_code}.mms"
        plain_ms = self.work_dir / f"{project_code}.ms"
        remove_unfinished(self.work_dir, project_code)                  # of a CASA import (a fall-back, or its backend)
        if mms and files and (delete or not (is_complete_table(target) or is_complete_table(plain_ms))):
            # A previous MMS's flag versions too: they would be restorable over the new import's rows.
            remove_sets(self.work_dir)
            for stale in (target, plain_ms, target.with_name(f"{target.name}.flagversions")):
                if stale.exists():
                    # A leftover plain MS must not divert a fresh import to the CASA partition path
                    # (it may be an interrupted import's corrupt remain); re-import from the files.
                    logger.warning("removing existing {}", stale)
                    shutil.rmtree(stale)
            try:
                with _NATIVE_IMPORT_LOCK:
                    self._import_fitsidi_native(project_code, files, target, float(scan_gap), workers,
                                                prefer=prefer, keep=keep)
            except NotImplementedError as exc:
                warnings.warn(f"{project_code}: {exc}; importing with CASA instead")
                shutil.rmtree(target, ignore_errors=True)          # drop any partial import
                with _CASA_LOCK:
                    super().import_data(project_code, source_names, scan_gap=scan_gap, files=files,
                                        delete=delete, mms=mms, prefer=prefer, keep=keep, **kwargs)
        else:
            # An existing MS to upgrade or skip, a plain-MS request, or no files: casatools is not
            # thread-safe, so a parallel multi-epoch fan-out runs these one project at a time.
            with _CASA_LOCK:
                super().import_data(project_code, source_names, scan_gap=scan_gap, files=files,
                                    delete=delete, mms=mms, prefer=prefer, keep=keep, **kwargs)
        if antab:
            self.load_antab(project_code, **antab)
        if store.is_dir() and delete:
            logger.warning("removing existing dask-ms store {}", store)
            shutil.rmtree(store)
        if zarr_store and not store.is_dir():
            ms_to_daskms(self.backend.ms_path(project_code), store)

    def load_antab(self, project_code: str, antab: str, *, replace: bool = True, fill_bands: bool = False) -> None:
        """Write the Tsys and gain curves of ``antab`` into the SYSCAL and GAIN_CURVE subtables
        (:func:`vlbipy.solvers.antab.load_antab`). Antennas with data the file does not cover are reported; a file
        without Tsys or gain curves for these data changes nothing and is reported too."""
        from ..solvers.antab import load_antab
        ms = self.backend.ms_path(project_code)
        try:
            report = load_antab(ms, antab, replace=replace, fill_bands=fill_bands)
        except ValueError as exc:
            warnings.anomaly(f"{project_code}: {exc}; amplitude calibration will fail")
            return
        if "GAIN_CURVE" in report["written"]:                # what a CASA run set aside before refitting the old curves
            shutil.rmtree(self.backend.caldir() / f"{project_code}.gain_curve.original", ignore_errors=True)
        for antenna, per_hand in report["filled"].items():
            bands = sorted({band for hand in per_hand.values() for band in hand})
            warnings.warn(f"{project_code}: the .antab gives {antenna} no Tsys for subband(s) "
                          f"{', '.join(map(str, bands))}; the level of its other subbands was used")
        observed = self._antennas_with_data(ms, report["antennas_in_ms"])
        for label, names in (("Tsys", report["without_tsys"]), ("gain curve", report["without_gain"])):
            missing = [name for name in names if name in observed]
            if missing:
                warnings.anomaly(f"{project_code}: {Path(antab).name} has no {label} for {', '.join(missing)}; "
                                 "those antennas cannot be amplitude-calibrated (add nominal values to it and "
                                 "run again with --replace-tsys)")

    def _import_fitsidi_native(self, project_code: str, files: list[str], target: Path, scan_gap: float,
                               workers: Optional[int], *, prefer=(), keep=()) -> None:
        """Write ``<code>.mms`` (and one Multi-MS per other phase centre) with the native FITS-IDI import and save
        the as-imported flags."""
        from ..solvers.idi_import import import_fitsidi
        idi_size_gb = sum(Path(f).stat().st_size for f in files) / 1e9
        # The Multi-MS is written once (no transient plain MS): ~the size of the FITS-IDI data.
        needed = 1.5 * idi_size_gb
        if space_available_gb(self.work_dir) < needed:
            raise BackendError(f"not enough disk space in {self.work_dir} to create the MMS "
                               f"(~{needed:.0f} GB needed)")
        report = import_fitsidi([str(f) for f in files], target, scan_gap=scan_gap, workers=workers, prefer=prefer,
                                keep=keep)
        # Keep the flags the import itself made (zero-weight data): a later reset returns to this state.
        for written in [target] + [target.with_name(c["ms"]) for c in report["phase_centres"].values()]:
            try:
                self.backend.tasks.flagmanager(vis=str(written), mode="save", versionname=IMPORT_FLAG_VERSION,
                                               comment="flags as imported", merge="replace")
            except RuntimeError as exc:
                logger.warning("could not save the as-imported flags of {} ({})", written.name, exc)

    # -- data access --
    def _store_datasets(self, project_code: str) -> list:
        """Return the main-table partitions of the zarr store as lazy dask-ms datasets."""
        from daskms.experimental.zarr import xds_from_zarr
        store = self.backend.store_path(project_code)
        if not store.is_dir():
            raise BackendError(f"dask-ms store not found: {store} (run import_data first)")
        return xds_from_zarr(str(store))

    def datasets(self, project_code: str) -> list:
        """Return the visibilities as lazy dask-ms datasets: from the zarr store when there is one, else the MS.

        The store is a snapshot taken at import or export time; the measurement set carries the current flags
        and the corrected data, so read it (delete or re-export the store) when those matter.
        """
        if self.backend.store_path(project_code).is_dir():
            return self._store_datasets(project_code)
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"data not found for {project_code}: neither a dask-ms store nor a measurement "
                               "set exists (run import_data first)")
        return _main_datasets(Path(ms))

    # -- metadata --
    def get_metadata(self, project_code: str, source_names: list[str], observatory: str) -> ObsMetadata:
        """Read the observation metadata from the measurement set, or from the store when the MS is gone."""
        if self._has_ms(project_code):
            return super().get_metadata(project_code, source_names, observatory)
        return self._metadata_from_store(project_code)

    def _ms_summary(self, ms: Path) -> dict:
        """What CASA's msmetadata reports, read natively (:func:`vlbipy.solvers.ms_metadata.ms_summary`)."""
        from ..solvers.ms_metadata import ms_summary
        return ms_summary(ms)

    def get_subband_participation(self, project_code: str, antenna_names: list[str]) -> dict[str, tuple[int, ...]]:
        """``{antenna: (subbands with observable data, ...)}`` as :meth:`CasaDataOps.get_subband_participation`
        defines them, from the native flag counts (:func:`vlbipy.solvers.flagdata.count_flags`)."""
        from ..solvers.flagdata import count_flags
        counts = count_flags(self.backend.ms_path(project_code), exclude_apriori=False)
        valid = counts["observable"] > counts["flagged"]                        # (antenna1, antenna2, ddid)
        recorded = valid.any(axis=1) | valid.any(axis=0)                        # (antenna, ddid)
        logger.info("subband participation of {} antennas counted in {:.1f}s", len(antenna_names), counts["seconds"])
        result = {name: tuple(int(ddid) for ddid in np.flatnonzero(recorded[index])) if index < len(recorded) else ()
                  for index, name in enumerate(antenna_names)}
        for name, ddids in result.items():
            if not ddids:
                logger.warning("antenna {} has no observable data in any subband", name)
        return result

    def _metadata_from_store(self, project_code: str) -> ObsMetadata:
        """Read the full observation metadata from the zarr store (no measurement set needed)."""
        import dask
        import datetime as dt

        antenna_table = self.backend.get_table(project_code, "ANTENNA")
        antenna_names = [str(n) for n in antenna_table.NAME.values]
        stations = [str(s) for s in antenna_table.STATION.values]
        diameters = np.asarray(antenna_table.DISH_DIAMETER.values, dtype=float)
        positions = np.asarray(antenna_table.POSITION.values, dtype=float)
        mounts = ([str(m) for m in antenna_table.MOUNT.values]
                  if hasattr(antenna_table, "MOUNT") else [])

        field_table = self.backend.get_table(project_code, "FIELD")
        field_names = [str(n) for n in field_table.NAME.values]
        phase_dir = np.asarray(field_table.PHASE_DIR.values, dtype=float).reshape(len(field_names), -1)
        source_coords = {name: (float(np.degrees(phase_dir[i, 0]) % 360.0),
                                float(np.degrees(phase_dir[i, 1])))
                         for i, name in enumerate(field_names)}

        spw = self.backend.get_table(project_code, "SPECTRAL_WINDOW")
        chan_freq = np.asarray(spw.CHAN_FREQ.values, dtype=float)
        freq = FreqSetup(ref_freq=float((chan_freq.min() + chan_freq.max()) / 2.0),
                         total_bandwidth=float(np.sum(np.asarray(spw.TOTAL_BANDWIDTH.values))),
                         n_subbands=int(chan_freq.shape[0]), n_channels=int(chan_freq.shape[1]),
                         channel_width=float(abs(np.asarray(spw.CHAN_WIDTH.values).flat[0])),
                         polarizations=[])
        try:
            corr_types = np.asarray(
                self.backend.get_table(project_code, "POLARIZATION").CORR_TYPE.values)[0]
            freq.polarizations = [Stokes(int(c)) for c in corr_types if 0 <= int(c) <= 12]
        except Exception as exc:  # noqa: BLE001 - optional table; metadata proceeds without it
            logger.debug("no POLARIZATION information in the store: {}", exc)

        time_range = (0.0, 0.0)
        obs_date = None
        try:
            obs_table = self.backend.get_table(project_code, "OBSERVATION")
            time_range = tuple(float(v) for v in np.asarray(obs_table.TIME_RANGE.values)[0][:2])
            obs_date = (dt.datetime(1858, 11, 17) + dt.timedelta(seconds=time_range[0])).date()
        except Exception as exc:  # noqa: BLE001 - optional table; metadata proceeds without it
            logger.debug("no OBSERVATION information in the store: {}", exc)

        # Scans from the main-table partitions (small columns only; computed lazily).
        per_scan: dict[int, dict] = {}
        observed_fields: set[int] = set()
        for dataset in self._store_datasets(project_code):
            field_id = int(dataset.attrs.get("FIELD_ID", 0))
            observed_fields.add(field_id)
            scan_no, time, ant1, ant2 = dask.compute(dataset.SCAN_NUMBER.data, dataset.TIME.data,
                                                     dataset.ANTENNA1.data, dataset.ANTENNA2.data)
            spw_id = int(dataset.attrs.get("DATA_DESC_ID", 0))
            for scan in np.unique(scan_no):
                rows = scan_no == scan
                entry = per_scan.setdefault(int(scan), {
                    "source": field_names[field_id] if field_id < len(field_names) else "",
                    "t0": np.inf, "t1": -np.inf, "ants": set(), "spws": set()})
                entry["t0"] = min(entry["t0"], float(time[rows].min()))
                entry["t1"] = max(entry["t1"], float(time[rows].max()))
                entry["ants"].update(int(a) for a in np.unique(ant1[rows]))
                entry["ants"].update(int(a) for a in np.unique(ant2[rows]))
                entry["spws"].add(spw_id)

        observed: set[str] = set()
        scan_counts: dict[str, int] = {}
        scans = []
        for number in sorted(per_scan):
            entry = per_scan[number]
            ants = sorted(antenna_names[i] for i in entry["ants"] if i < len(antenna_names))
            observed.update(ants)
            for ant in ants:
                scan_counts[ant] = scan_counts.get(ant, 0) + 1
            scans.append(Scan(scan_number=number, source=entry["source"], time_start=entry["t0"],
                              time_end=entry["t1"], antennas=ants,
                              subbands=tuple(sorted(entry["spws"]))))

        # The FIELD table lists every scheduled source; keep only those with actual data
        # (a store partition only exists for FIELD_IDs that have rows).
        source_ids = {field_names[i]: i for i in sorted(observed_fields) if i < len(field_names)}
        source_names = list(source_ids)
        source_coords = {name: source_coords[name] for name in source_names if name in source_coords}
        if len(source_names) < len(field_names):
            logger.info("FIELD table lists {} sources but only {} have data; keeping those",
                        len(field_names), len(source_names))

        antennas = {name: Antenna(name=name, fullname=stations[i] if i < len(stations) else "",
                                  diameter=float(diameters[i]) if i < len(diameters) else 0.0,
                                  position=tuple(positions[i]) if i < len(positions) else (0.0, 0.0, 0.0),
                                  observed=name in observed,
                                  mount=mounts[i] if i < len(mounts) else "",
                                  n_scans=scan_counts.get(name, 0))
                    for i, name in enumerate(antenna_names)}
        meta = ObsMetadata(project_code=project_code, obs_date=obs_date, time_range=time_range,
                           antennas=antennas, scans=scans, freq_setup=freq,
                           source_names=source_names, source_coords=source_coords,
                           source_ids=source_ids)
        logger.info("metadata from {}: {} antennas ({} observed), {} scans, {} sources, {:.3f} GHz",
                    self.backend.store_path(project_code).name, len(antennas), len(observed),
                    len(scans), len(source_names), freq.freq_ghz)
        return meta

    # -- inspection --
    def listobs(self, project_code: str, listfile: Optional[str] = None) -> dict:
        """Return the scan listing: CASA's listobs when the MS exists, else one built from the store."""
        if self._has_ms(project_code):
            return super().listobs(project_code, listfile)
        meta = self._metadata_from_store(project_code)
        listing = {f"scan_{s.scan_number}": {"source": s.source, "time_start": s.time_start,
                                             "time_end": s.time_end, "antennas": s.antennas}
                   for s in meta.scans}
        if listfile:
            lines = [f"{s.scan_number:4d}  {s.source:16s} {s.time_start:.1f} - {s.time_end:.1f}  "
                     f"({', '.join(s.antennas)})" for s in meta.scans]
            Path(listfile).write_text("\n".join(lines) + "\n")
            logger.info("listobs written to {}", listfile)
        return listing


def _original_gain_curve(ms: Path, backup: Path) -> Optional[Path]:
    """``backup``, the ``GAIN_CURVE`` rows saved before a CASA-backend refit, when it still describes ``ms``.

    It does when it has the rows of ``ms/GAIN_CURVE`` (same antennas, subbands and times) and only the
    number of coefficients differs; otherwise (no backup, a re-import since) None: ``ms`` itself is read.
    """
    from ..casacore_format.table import Table, is_table
    if not is_table(backup):
        return None
    keys = ("ANTENNA_ID", "SPECTRAL_WINDOW_ID", "TIME")
    try:
        with Table(backup) as saved, Table(ms / "GAIN_CURVE") as current:
            if saved.nrows() != current.nrows() or not saved.nrows():
                return None
            same = all(np.array_equal(saved.getcol(key), current.getcol(key)) for key in keys)
            longer = np.any(np.asarray(saved.getcol("NUM_POLY")) > np.asarray(current.getcol("NUM_POLY")))
    except Exception as exc:  # noqa: BLE001 - an unreadable backup only means reading the MS rows
        logger.debug("gain curve: {} not used ({})", backup, exc)
        return None
    if not (same and longer):
        return None
    logger.info("gain curve: {} was refitted for CASA; the native table is written from the original rows in {}",
                ms.name, backup.name)
    return backup


class DaskMsCalibrationOps(CasaCalibrationOps):
    """CASA calibration operations whose solves and application run on the numpy engine.

    Only the engine hooks are replaced: every public method (``initial_calibration``, ``fringefit``,
    ``bandpass``, ``scalar_bandpass``, ``scan_snr``, ...) is inherited, so selection, table bookkeeping and
    the prior chain are exactly those of the CASA backend.
    """

    #: ``apply`` keywords the fast application understands; anything else is passed to CASA's applycal.
    _FAST_APPLY_KEYWORDS = ("applymode", "workers", "chunk_rows", "flagbackup")

    def _run_fast(self, label: str, function, params: dict, casa_task) -> bool:
        """Run ``function(**params)``; if it does not cover the request, warn and run the CASA task instead.
        Returns whether the native function did it."""
        try:
            function(**params)
        except NotImplementedError as exc:
            warnings.warn(f"{label}: {exc}; running the CASA task instead")
            casa_task(params)
            return False
        return True

    def _run_fringefit_task(self, params: dict) -> None:
        """Fringe fit with :func:`vlbipy.solvers.fringefit.fringefit` (same keywords, same table format)."""
        from ..solvers.fringefit import fringefit
        # Its SNR column tells "no data" (0) from "below minsnr"; the lower-SNR retry relies on that.
        self._fringefit_native = False
        self._fringefit_native = self._run_fast("fringefit", fringefit, params, super()._run_fringefit_task)

    def _usable_rows(self, project_code: str, scan_number: int, ref: int,
                     others: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Time and unflagged fraction of a scan's rows on the baselines to ``ref``, read natively."""
        from ..solvers.msio import read_layout, read_runs, run_specs, select_runs, split_rows
        engine = table_engine()
        layout = read_layout(self.backend.ms_path(project_code), engine=engine)
        times, good = [np.zeros(0)], [np.zeros(0)]
        for specs in split_rows(run_specs(layout, select_runs(layout, scans={scan_number})), _DEFAULT_CHUNK_ROWS):
            block = read_runs(specs, ["TIME", "FLAG", "FLAG_ROW", "ANTENNA1", "ANTENNA2"], engine=engine)
            ant1, ant2 = np.asarray(block["ANTENNA1"]), np.asarray(block["ANTENNA2"])
            keep = ((ant1 == ref) & np.isin(ant2, others)) | ((ant2 == ref) & np.isin(ant1, others))
            unflagged = 1.0 - np.asarray(block["FLAG"], dtype=bool)[keep].mean(axis=(1, 2))
            unflagged[np.asarray(block["FLAG_ROW"], dtype=bool)[keep]] = 0.0
            times.append(np.asarray(block["TIME"], dtype=float)[keep])
            good.append(unflagged)
        return np.concatenate(times), np.concatenate(good)

    def _run_gencal_task(self, params: dict) -> None:
        """``gencal(caltype='tsys')`` with :func:`vlbipy.solvers.apriori.tsys` (22 min -> 26 s on
        GL048) and ``caltype='eop'`` with :func:`vlbipy.solvers.eop.eop` (which also fixes a
        CASA eop.py extrapolation bug); the other caltypes, and a Tsys spectrum, with CASA."""
        caltype = params.get("caltype")
        if caltype == "eop":
            from ..solvers.eop import eop
            return self._run_fast("gencal eop", eop, params, super()._run_gencal_task)
        if caltype != "tsys" or params.get("uniform", True):
            return super()._run_gencal_task(params)
        from ..solvers.apriori import tsys
        self._run_fast("gencal tsys", lambda vis, caltable, **_: tsys(vis, caltable), params,
                       super()._run_gencal_task)

    def _run_gain_curve_task(self, project_code: str, params: dict, *, metadata: Optional[ObsMetadata] = None) -> None:
        """``gencal(caltype='gc')`` with :func:`vlbipy.solvers.gaincurve.gaincurve`, keeping every coefficient.

        CASA's table holds 8 coefficients per polarization, so the CASA backend refits longer ``.antab``
        polynomials; this one writes them whole (``FPARAM`` of ``2 x max(8, longest)`` values, read by the
        numpy application; tables with no polynomial longer than 8 stay identical to CASA's). The polynomials
        come from the ``GAIN_CURVE`` rows saved before an earlier CASA-backend refit when there are some. A
        measurement set the native writer cannot read falls back to the CASA path, refit included.
        """
        from ..solvers.gaincurve import gaincurve
        ms = Path(params["vis"])
        original = _original_gain_curve(ms, self.backend.caldir() / f"{project_code}.gain_curve.original")
        try:
            gaincurve(**params, max_coefficients=None, gain_curve=original)
        except NotImplementedError as exc:
            warnings.warn(f"gencal gc: {exc}; running the CASA task instead (gain curves cut to 8 coefficients)")
            super()._run_gain_curve_task(project_code, params, metadata=metadata)

    def _run_accor_task(self, params: dict) -> None:
        """Solve the correlator amplitude correction with :func:`vlbipy.solvers.accor.accor`."""
        from ..solvers.accor import accor
        self._run_fast("accor", accor, params, super()._run_accor_task)

    def _run_smoothcal_task(self, params: dict) -> None:
        """Smooth a calibration table with :func:`vlbipy.solvers.accor.smoothcal`."""
        from ..solvers.accor import smoothcal
        self._run_fast("smoothcal", smoothcal, params, super()._run_smoothcal_task)

    def _set_model_column(self, ms: Path, field: str, model: str) -> None:
        """Fill MODEL_DATA natively (:func:`vlbipy.solvers.setjy.setjy`)."""
        from ..solvers.setjy import setjy
        setjy(ms, field, model)

    def _run_bandpass_task(self, params: dict) -> None:
        """Solve the bandpass with :func:`vlbipy.solvers.gain.bandpass` (CASA "B Jones" output)."""
        from ..solvers.gain import bandpass
        self._run_fast("bandpass", bandpass, params, super()._run_bandpass_task)

    def _run_gaincal_task(self, params: dict) -> None:
        """Solve gains with :func:`vlbipy.solvers.gain.gaincal` (CASA "G Jones" output)."""
        from ..solvers.gain import gaincal
        self._run_fast("gaincal", gaincal, params, super()._run_gaincal_task)

    def apply(self, project_code: str, field: str, tables: list, *, gainfield: str = "", parang: bool = True,
              flagbackup: bool = False, callib: bool = False, defer: bool = False, **kwargs) -> None:
        """Apply the calibration tables to the measurement set (CORRECTED_DATA, flags, weights) in one pass.

        Same contract as :meth:`CasaCalibrationOps.apply`: ``field`` empty corrects every observed source,
        each with the table chain and field mapping resolved for it. All of them are corrected in a single
        pass over the data by :func:`vlbipy.solvers.applycal.applycal`. A cal library (``callib=True``) or
        an applycal keyword the fast path does not know is handed to CASA instead.

        ``defer=True`` writes only the calibration flags and records the chains
        (:func:`vlbipy.solvers.applycal.defer_to_ms`): the readers of the corrected column then calibrate
        DATA as they read it, and CORRECTED_DATA is written when something needs the column itself
        (:meth:`ensure_corrected`).
        """
        from ..solvers.applycal import APPLY_MODES, apply_to_ms, defer_to_ms
        from ..solvers.fringefit import _prior_entries
        from ..solvers.msio import read_setup

        unknown = sorted(set(kwargs) - set(self._FAST_APPLY_KEYWORDS))
        mode = str(kwargs.get("applymode", "calflagstrict") or "calflagstrict").lower()
        ms = self.backend.ms_path(project_code)
        if callib or unknown or mode not in APPLY_MODES:
            reason = "a cal library" if callib else (f"keyword(s) {', '.join(unknown)}" if unknown
                                                     else f"applymode={mode!r}")
            warnings.warn(f"{project_code}: the dask-ms apply does not cover {reason}; using CASA applycal")
            # backend.tasks writes the deferred chains before CASA's applycal and records what it wrote.
            return super().apply(project_code, field, tables, gainfield=gainfield, parang=parang,
                                 flagbackup=flagbackup, callib=callib,
                                 **{k: v for k, v in kwargs.items() if k not in ("workers", "chunk_rows")})
        usable = [t for t in tables if t.path and Path(t.path).exists()]
        missing = [t.cal_type for t in tables if t not in usable]
        if missing:
            warnings.warn(f"{project_code}: skipping missing calibration table(s): {', '.join(missing)}")
        if not usable:
            raise BackendError(f"{project_code}: no calibration tables to apply")
        if not parang:
            warnings.warn(f"{project_code}: applycal without the parallactic-angle correction")
        setup = read_setup(ms)
        if field:
            apply_fields = [name.strip() for name in field.split(",") if name.strip()]
        else:
            meta = self.backend.data.get_metadata(project_code, [], "")
            apply_fields = sorted({scan.source for scan in meta.scans})
        entries_by_field = {}
        for apply_field in apply_fields:
            if apply_field not in setup["field_names"]:
                raise BackendError(f"{project_code}: unknown field {apply_field!r} in applycal")
            params = self._compile_apply_params(project_code, usable, apply_field, include_calwt=True,
                                                gainfield=gainfield)
            entries = _prior_entries(params["gaintable"], params["gainfield"], params["interp"], params["spwmap"],
                                     setup["field_names"])
            for entry, calwt in zip(entries, params["calwt"]):
                entry["calwt"] = bool(calwt)
            entries_by_field[setup["field_names"].index(apply_field)] = entries
            applied = self._tables_for_field(usable, apply_field)
            logger.info("applycal: {} -> field={} ({} tables: {})", ms.name, apply_field, len(applied),
                        ", ".join(t.cal_type for t in applied))
        if flagbackup or kwargs.get("flagbackup"):
            self.backend.tasks.flagmanager(vis=str(ms), mode="save", versionname="before_applycal", merge="replace")
        if defer:
            defer_to_ms(ms, entries_by_field, parang=parang, applymode=mode, workers=kwargs.get("workers"))
            return
        apply_to_ms(ms, entries_by_field, parang=parang, applymode=mode, workers=kwargs.get("workers"),
                    **({"chunk_rows": int(kwargs["chunk_rows"])} if "chunk_rows" in kwargs else {}))

    #: ``apply(defer=True)`` is understood (see :meth:`apply`).
    defers_apply = True

    def ensure_corrected(self, project_code: str, fields: Optional[list[str]] = None) -> list[int]:
        """Write CORRECTED_DATA of every field (of ``fields``, names) whose calibration was deferred; returns
        those fields.

        For anything that reads the column itself rather than through the native readers: CASA tasks and
        tools, jplotter, a look at the data by hand.
        """
        from ..solvers.corrected import write_pending
        from ..solvers.msio import read_setup
        ms = self.backend.ms_path(project_code)
        if fields is None:
            return write_pending(ms)
        names = read_setup(ms)["field_names"]
        return write_pending(ms, [names.index(name) for name in fields if name in names])

    #: :meth:`reweight` reads a deferred calibration itself (DATA corrected as it is read): CORRECTED_DATA need
    #: not be written first. It does not write the column either: the next deferred apply would make it stale
    #: before anything read it, and every native reader corrects DATA as it reads it. Writing it cost an EVN
    #: experiment (70 GB) 23 GB of writes per reweighting.
    reweight_writes_corrected = True

    def reweight(self, project_code: str, *, column: str = "corrected", timebin: str = "",
                 minsamp: int = 2, flagbackup: bool = True, estimator: str = "differences", **kwargs) -> dict:
        """Weights of one integration over a whole spw, computed natively in parallel (:mod:`vlbipy.solvers.statwt`).

        ``estimator="differences"`` (default) measures the noise from second differences across the channels,
        corrected for the correlation of neighbouring channels; ``"classic"`` gives the same weights, flags and
        report as CASA's statwt (:meth:`CasaCalibrationOps.reweight`). A coarser time binning or any other statwt
        option goes to CASA (classic).
        """
        from ..solvers.statwt import statwt
        options = {k: v for k, v in kwargs.items() if v not in (None, "")}
        single_integration = str(timebin).strip() in ("", "1")
        if options or not single_integration or column not in ("corrected", "data"):
            # CASA's statwt reads the column itself (backend.tasks writes a deferred calibration first).
            return super().reweight(project_code, column=column, timebin=timebin, minsamp=minsamp,
                                    flagbackup=flagbackup, estimator=estimator, **kwargs)
        ms = self.backend.ms_path(project_code)
        logger.info("statwt[dask-ms]: datacolumn={!r} minsamp={} flagbackup={} estimator={}", column, minsamp,
                    flagbackup, estimator)
        backup = None
        if flagbackup:
            # CASA's statwt names its backups statwt_1, statwt_2, ...; written only if statwt changes a flag.
            listing = Path(f"{ms}.flagversions") / "FLAG_VERSION_LIST"
            names = [line.split(":")[0].strip() for line in listing.read_text().splitlines()] if listing.is_file() else []
            number = 1 + max([int(n.split("_")[1]) for n in names if n.startswith("statwt_") and n[7:].isdigit()],
                             default=0)
            backup = f"statwt_{number}"
        try:
            report = statwt(ms, column={"corrected": "CORRECTED_DATA", "data": "DATA"}[column],
                               minsamp=int(minsamp), write_corrected=False, flagbackup=backup,
                               estimator=str(estimator))
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: statwt failed: {exc}") from exc
        logger.info("statwt: new weights mean={} variance={}", report.get("mean"), report.get("variance"))
        return report

    def a_priori(self, project_code: str, field: str, *, needs_eop: bool = False,
                 eop_file: Optional[str] = None, needs_tec: bool = False, **kwargs) -> list:
        """A-priori amplitude calibration (gencal Tsys + GC, + EOP for VLBA/LBA, + TEC below the
        observatory's ionosphere threshold).

        Runs gencal on the measurement set like the CASA backend — except the ionospheric table, which
        CASA gets wrong (its F Jones sign doubles the dispersive delay), so it is computed natively by
        :func:`vlbipy.solvers.tec.tec` from IONEX maps cached under ``<work_dir>/ionex``.
        When only a dask-ms store is left, tables generated earlier are registered as they are; without
        them the step cannot run.
        """
        from ..models import CalTable
        from .casa import APRIORI_TABLE_SPECS
        tec_path = self.backend.caldir() / f"{project_code}{APRIORI_TABLE_SPECS['tec'][0]}"
        if self.backend.ms_path(project_code).is_dir():
            tables = super().a_priori(project_code, field, needs_eop=needs_eop, eop_file=eop_file,
                                      needs_tec=False, **kwargs)
            if needs_tec:
                tables.append(self._tec_table(project_code, field, tec_path))
            return tables
        paths = self.backend.apriori_table_paths(project_code, needs_eop)
        if needs_tec:
            paths["tec"] = tec_path
        if all(path.is_dir() for path in paths.values()):
            logger.info("a_priori: no measurement set; using the existing a-priori caltables")
            return [CalTable(cal_type=cal_type, path=str(path), field=field,
                             interp=APRIORI_TABLE_SPECS[cal_type][1])
                    for cal_type, path in paths.items()]
        missing = ", ".join(t for t, p in paths.items() if not p.is_dir())
        raise BackendError(f"{project_code}: a-priori caltables missing ({missing}) and there is no measurement "
                           "set; re-run import_data(force=True) to regenerate them")

    def _tec_table(self, project_code: str, field: str, tec_path: "Path") -> "CalTable":
        """Write (or reuse) the ionospheric Fringe Jones table and return it as a CalTable."""
        from ..models import CalTable
        from ..solvers.tec import tec
        from .casa import APRIORI_TABLE_SPECS
        ionex_dir = Path(self.work_dir) / "ionex"
        ionex_dir.mkdir(parents=True, exist_ok=True)
        if tec_path.is_dir():
            shutil.rmtree(tec_path)
        report = tec(self.backend.ms_path(project_code), tec_path, ionex_dir=ionex_dir)
        logger.info("a_priori: TEC table {} (IONEX {}, {:.1f}-{:.1f} TECU)", tec_path.name,
                    report["product"], *report["stec_range"])
        return CalTable(cal_type="tec", path=str(tec_path), field=field,
                        interp=APRIORI_TABLE_SPECS["tec"][1])


#: casatasks that never read CORRECTED_DATA: they need no deferred calibration written first.
_TASKS_WITHOUT_CORRECTED = {"flagmanager", "listobs", "gencal", "fringefit", "gaincal", "bandpass", "smoothcal",
                            "accor", "importfitsidi", "importuvfits", "setjy", "ft", "plotants", "applycal",
                            "clearcal", "flagdata"}
#: casatasks whose data column defaults to DATA (the others default to the corrected data).
_TASKS_READING_DATA = {"plotms", "visstat"}


def _reads_corrected(task: str, kwargs: dict) -> bool:
    """Whether a casatasks call may read CORRECTED_DATA (its data column, or its default one)."""
    if task in _TASKS_WITHOUT_CORRECTED:
        return False
    columns = [str(kwargs[key]).lower() for key in ("datacolumn", "xdatacolumn", "ydatacolumn") if kwargs.get(key)]
    if not columns:
        return task not in _TASKS_READING_DATA      # tclean, mstransform, split, exportuvfits, statwt, partition...
    return any(c not in ("data", "model", "model_data", "float_data") for c in columns)


class NativeFlagTasks:
    """``casatasks`` with ``flagdata`` answered natively where it can be (see :mod:`vlbipy.solvers.flagdata`),
    and the deferred calibrations written before a task reads CORRECTED_DATA.

    Every flagging call of the CASA flag operations goes through ``backend.tasks.flagdata``, so wrapping it
    here moves all of them (a-priori file, autocorrelations, quack, band edges, bandpass gaps, off-source and
    outlier commands) off ``casatasks.flagdata`` at once. A call the native engine does not reproduce exactly
    (tfcrop, rflag, an unusual selection) is passed to CASA unchanged; every other attribute is casatasks'.

    A measurement set whose calibration was deferred (:mod:`vlbipy.solvers.corrected`) has a CORRECTED_DATA
    that is out of date: any other task that may read it gets it written first, and after CASA's applycal or
    clearcal the record says what the column holds.
    """

    def __init__(self, tasks) -> None:
        self._tasks = tasks

    def __getattr__(self, name):
        task = getattr(self._tasks, name)
        if not callable(task) or name.startswith("_"):
            return task

        def guarded(*args, **kwargs):
            from ..solvers import corrected
            vis = kwargs.get("vis", args[0] if args else None)
            if not isinstance(vis, (str, Path)) or not (Path(vis) / corrected.RECORD_DIR).is_dir():
                return task(*args, **kwargs)
            if name == "applycal" or _reads_corrected(name, kwargs):
                corrected.write_pending(vis)
            result = task(*args, **kwargs)
            if name == "clearcal":
                corrected.forget(vis)
            elif name == "applycal":
                corrected.record_external(vis, list(corrected.load_record(vis)["fields"]), "casa")
            return result

        return guarded

    def clearcal(self, *args, **kwargs):
        """Run ``clearcal`` natively (:func:`vlbipy.solvers.clearcal.clearcal`) when it resets the whole measurement
        set, which is every call the pipeline makes; a selection (field, spw, intent) or a measurement set holding a
        virtual model (which CASA's clearcal removes) goes to CASA.

        The native reset copies each part in a worker process of its own, so the projects of a campaign can reset
        their data side by side without CASA's table layer, which is not thread-safe.
        """
        vis = kwargs.pop("vis", args[0] if args else None)
        addmodel = bool(kwargs.pop("addmodel", False))
        selection = {key: value for key, value in kwargs.items() if value not in (None, "", [], False)}
        from ..solvers.clearcal import clearcal, has_virtual_model
        if vis is None or selection or not Path(str(vis)).is_dir() or has_virtual_model(vis):
            return self.__getattr__("clearcal")(vis=vis, addmodel=addmodel, **kwargs)     # CASA, guarded
        return clearcal(str(vis), addmodel=addmodel)

    def flagmanager(self, **kwargs):
        """Run ``flagmanager`` natively (:mod:`vlbipy.solvers.flagmanager` — same files), CASA as fallback."""
        from ..solvers.flagmanager import flagmanager
        try:
            return flagmanager(**kwargs)
        except Exception as exc:  # noqa: BLE001 - a broken version table must not stop the pipeline
            logger.debug("flagmanager[native] failed ({}); using casatasks.flagmanager", exc)
            with _CASA_LOCK:
                return self._tasks.flagmanager(**kwargs)

    def flagdata(self, **kwargs):
        """Run ``flagdata`` natively when the call is a supported selection, otherwise through CASA."""
        from ..solvers.flagdata import Unsupported, apply_flag_selections, compile_flagdata, read_flag_setup
        vis = kwargs.get("vis")
        if vis and Path(str(vis)).is_dir():
            try:
                setup = read_flag_setup(vis)
                selections = compile_flagdata(kwargs, setup)
            except Unsupported as exc:
                logger.debug("flagdata: {}; using casatasks.flagdata", exc)
            else:
                if kwargs.get("flagbackup"):
                    self.flagmanager(vis=str(vis), mode="save", versionname=f"flagdata_{int(time.time())}")
                stats = apply_flag_selections(vis, selections, setup=setup)
                logger.info("flagdata[native]: {} command(s) -> {} selection(s), {} of {} row(s) touched, "
                            "{} cell(s) changed in {} part(s), {:.2f}s", len(selections) if kwargs.get("mode")
                            != "list" else _count_commands(kwargs), stats["commands"], stats["rows_touched"],
                            stats["rows"], stats["cells_changed"], stats["parts"], stats["seconds"])
                return {}
            from ..solvers.flagdata import parallel_casa_flagdata
            if "corrected" in str(kwargs.get("datacolumn", "")).lower():
                from ..solvers.corrected import write_pending
                write_pending(vis)
            if kwargs.get("flagbackup"):
                self.flagmanager(vis=str(vis), mode="save", versionname=f"flagdata_{int(time.time())}")
            try:
                logfile = str(self._tasks.casalog.logfile())
            except Exception:  # noqa: BLE001 - the parts then log to their own default file
                logfile = ""
            stats = parallel_casa_flagdata(dict(kwargs, flagbackup=False), logfile=logfile)
            if stats is not None:
                logger.info("flagdata[casa x{}]: mode={} run on every part in parallel, {:.1f}s", stats["parts"],
                            kwargs.get("mode", "manual"), stats["seconds"])
                return {}
        if vis and Path(str(vis)).is_dir() and "corrected" in str(kwargs.get("datacolumn", "")).lower():
            from ..solvers.corrected import write_pending
            write_pending(vis)
        return self._tasks.flagdata(**kwargs)


def _count_commands(kwargs: dict) -> int:
    source = kwargs.get("inpfile")
    if isinstance(source, (list, tuple)):
        return len(source)
    try:
        return sum(1 for line in Path(str(source)).read_text().splitlines() if line.strip())
    except OSError:
        return 0


class DaskMsFlagOps(CasaFlagOps):
    """CASA flag operations with native flag statistics and data reads; the flagdata calls themselves go
    through :class:`NativeFlagTasks`."""

    def _run_flagdata(self, project_code: str, kind: str, *, field: str = "", **kwargs) -> None:
        """``tfcrop`` runs natively (:func:`vlbipy.solvers.tfcrop.tfcrop`); a call it does not cover
        falls back to CASA's flagdata, like :meth:`DaskMsCalibrationOps._run_fast`."""
        if kind != "tfcrop":
            return super()._run_flagdata(project_code, kind, field=field, **kwargs)
        params = {"datacolumn": "data", "timecutoff": 4.0, "freqcutoff": 3.0, "extendflags": False}
        params.update({k: v for k, v in kwargs.items() if v not in (None, "")})
        if field:
            params["field"] = field
        try:
            from ..solvers.tfcrop import tfcrop
            tfcrop(str(self.backend.ms_path(project_code)), **params)
        except NotImplementedError as exc:
            warnings.warn(f"{project_code}: {exc}; running the CASA task instead")
            return super()._run_flagdata(project_code, kind, field=field, **kwargs)
        logger.info("tfcrop[native]: {} done", self.backend.ms_path(project_code).name)

    def _quack_series(self, project_code: str, meta: ObsMetadata, scans: list, wanted: list[str],
                      column_name: str, pol_indices: list[int]) -> dict:
        """Same series as the CASA reader, read in parallel over the table parts (one pass, wanted fields only)."""
        from ..solvers.flagdata import read_row_amplitudes
        if column_name.lower() == "corrected_data":
            self.backend.calibrate.ensure_corrected(project_code)     # read as it is on disk
        ncorr = len(meta.freq_setup.polarizations)
        rows = read_row_amplitudes(self.backend.ms_path(project_code), fields=wanted or None,
                                   column=column_name.upper(),
                                   corrs=None if list(pol_indices) == list(range(ncorr)) else list(pol_indices))
        logger.info("quack: read {} baseline sample(s) in {:.1f}s", rows["time"].size, rows["seconds"])
        starts = np.array([s.time_start for s in scans], dtype=float)
        ends = np.array([s.time_end for s in scans], dtype=float)
        times, ant1, ant2 = rows["time"], rows["ant1"].astype(np.int64), rows["ant2"].astype(np.int64)
        scan_index = np.searchsorted(starts, times, side="right") - 1
        inside = (scan_index >= 0) & (scan_index < len(scans))
        inside[inside] &= times[inside] <= ends[scan_index[inside]]
        keep = np.flatnonzero(inside)
        if not keep.size:
            return {}
        n_ant = max(len(meta.antennas), 1)
        codes = (scan_index[keep].astype(np.int64) * n_ant + ant1[keep]) * n_ant + ant2[keep]
        order = np.argsort(codes, kind="stable")          # keeps subband-then-time order inside each baseline
        keep, codes = keep[order], codes[order]
        unique, first = np.unique(codes, return_index=True)
        series = {}
        for code, group in zip(unique, np.split(keep, first[1:])):
            scan_id, pair = divmod(int(code), n_ant * n_ant)
            series[(scan_id, *divmod(pair, n_ant))] = (times[group] - starts[scan_id],
                                                       rows["amplitude"][group].astype(float))
        return series

    def smart_outliers(self, project_code: str, *, fields: list[str], column: str = "data",
                       settings: Optional[dict] = None, receivers: Optional[dict] = None, dry_run: bool = False,
                       timebin: float = 15.0, channel_blocks: int = 8, full_scan_fraction: float = 0.9,
                       **kwargs) -> dict:
        """Antenna-based outlier flagging of ``fields`` (:func:`vlbipy.solvers.smart_outliers.smart_outliers`).

        The grids are read in the solver worker pool (CORRECTED_DATA through the deferred calibration when it was
        not written); the commands go through the native ``flagdata(mode='list')``. ``dry_run`` finds them only.

        Returns
        -------
        dict
            The solver report (``commands``, per-field ``fields``) and ``flagged_fraction_of_data`` (0 when dry).
        """
        from ..solvers.smart_outliers import smart_outliers
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found")
        report = smart_outliers(ms, fields=list(fields), column=column, settings=settings, timebin=float(timebin),
                                blocks=int(channel_blocks), receivers=receivers,
                                full_scan_fraction=float(full_scan_fraction))
        report["flagged_fraction_of_data"] = 0.0
        if dry_run or not report["commands"]:
            return report
        before = self.flagged_fraction(project_code)
        try:
            self.backend.tasks.flagdata(vis=str(ms), mode="list", inpfile=report["commands"], flagbackup=False,
                                        action="apply")
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: applying the smart-outlier flags failed: {exc}") from exc
        after = self.flagged_fraction(project_code)
        report["flagged_fraction_of_data"] = max(0.0, after - before)
        logger.info("smart outliers: {} command(s) applied, {:.2%} newly flagged ({:.1%} -> {:.1%} {})",
                    len(report["commands"]), report["flagged_fraction_of_data"], before, after,
                    self.statistics_basis(project_code))
        return report

    def flagged_fraction(self, project_code: str, *, where: str = "", exclude_apriori: bool = True) -> float:
        scan = _scan_of(where)
        if where and scan is None:
            return super().flagged_fraction(project_code, where=where, exclude_apriori=exclude_apriori)
        from ..solvers.flagdata import count_flags
        counts = count_flags(self.backend.ms_path(project_code), exclude_apriori=exclude_apriori, scan=scan)
        observable = int(counts["observable"].sum())
        return int(counts["flagged"].sum()) / observable if observable else 0.0

    def summary(self, project_code: str, *, where: str = "", exclude_apriori: bool = True) -> dict:
        scan = _scan_of(where)
        if where and scan is None:
            return super().summary(project_code, where=where, exclude_apriori=exclude_apriori)
        from ..solvers.flagdata import count_flags
        counts = count_flags(self.backend.ms_path(project_code), exclude_apriori=exclude_apriori, scan=scan)
        flagged, observable, apriori = counts["flagged"], counts["observable"], counts["apriori"]
        names = counts["antenna_names"]

        def entry(f: int, o: int, a: int = 0) -> dict:
            return {"flagged": int(f), "observable": int(o), "fraction": f / o if o else 0.0,
                    "apriori": int(a), "apriori_fraction": a / (o + a) if o + a else 0.0}

        report = entry(flagged.sum(), observable.sum(), apriori.sum())
        report["spw"] = {ddid: entry(flagged[:, :, ddid].sum(), observable[:, :, ddid].sum(),
                                     apriori[:, :, ddid].sum())
                         for ddid in range(flagged.shape[2])
                         if observable[:, :, ddid].sum() + apriori[:, :, ddid].sum()}
        # Each baseline is stored once: an antenna's data is its row plus its column.
        per_flag, per_obs, per_apriori = flagged.sum(axis=2), observable.sum(axis=2), apriori.sum(axis=2)

        def per_antenna(cells: np.ndarray) -> np.ndarray:
            return cells.sum(axis=1) + cells.sum(axis=0) - np.diag(cells)

        antenna_f, antenna_o, antenna_a = per_antenna(per_flag), per_antenna(per_obs), per_antenna(per_apriori)
        report["antenna"] = {name: entry(antenna_f[i], antenna_o[i], antenna_a[i]) for i, name in enumerate(names)}
        dead = [i for i, name in enumerate(names) if antenna_o[i] > 0 and antenna_f[i] == antenna_o[i]]
        alive = np.ones(len(names), dtype=bool)
        alive[dead] = False
        keep = alive[:, None] & alive[None, :]
        report["excluding_dead"] = entry(per_flag[keep].sum(), per_obs[keep].sum(), per_apriori[keep].sum())
        report["excluding_dead"]["excluded_antennas"] = [names[i] for i in dead]
        return report


def _scan_of(where: str) -> Optional[int]:
    """The scan a flag-count selection ``SCAN_NUMBER == n`` asks for; None for any other (TaQL, so CASA) selection."""
    match = re.fullmatch(r"\s*SCAN_NUMBER\s*={1,2}\s*(\d+)\s*", where or "")
    return int(match.group(1)) if match else None


def _timebin_seconds(timebin) -> Optional[float]:
    """``"10s"``, ``"1min"``, ``"10"`` or ``""`` in seconds (0 = no averaging); None when not understood."""
    text = str(timebin or "").strip().lower()
    if not text:
        return 0.0
    for unit, factor in (("min", 60.0), ("s", 1.0), ("h", 3600.0)):
        if text.endswith(unit):
            text, scale = text[: -len(unit)].strip(), factor
            break
    else:
        scale = 1.0
    try:
        return float(text) * scale
    except ValueError:
        return None


class DaskMsExportOps(CasaExportOps):
    """CASA export with the per-source split done natively (see :mod:`vlbipy.solvers.split`)."""

    def split_band(self, project_code: str, spws: list[int], target: str) -> str:
        """Split the subbands ``spws`` natively (:func:`vlbipy.solvers.split.split`)."""
        from ..solvers.split import split
        split(self.backend.ms_path(project_code), target, field="", column="DATA", spws=spws)
        return str(target)

    def ms(self, project_code: str, source: str, *, datacolumn: str = "corrected",
           chanbin: int = -1, timebin: str = "", keepflags: bool = True,
           outputvis: str = "", metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Split one source like :meth:`CasaExportOps.ms`, as a plain measurement set written in parallel.

        mstransform took 12 minutes per source on GL048 (one read thread over a 66 GB Multi-MS); the
        averaging here gives the same rows (checked column by column). Options it does not reproduce
        (dropping flagged rows, other columns, extra mstransform keywords) go to mstransform.
        """
        from ..solvers.split import split
        seconds = _timebin_seconds(timebin)
        column = {"corrected": "CORRECTED_DATA", "data": "DATA"}.get(str(datacolumn).lower())
        if kwargs or not keepflags or seconds is None or column is None:
            from ..solvers import split_record
            split_record.forget(Path(outputvis) if outputvis else
                                self.work_dir / "calibrated_data" / f"{project_code}_{source}.ms")
            return super().ms(project_code, source, datacolumn=datacolumn, chanbin=chanbin, timebin=timebin,
                              keepflags=keepflags, outputvis=outputvis, metadata=metadata, **kwargs)
        ms = self.backend.ms_path(project_code)
        outdir = self.work_dir / "calibrated_data"
        outdir.mkdir(parents=True, exist_ok=True)
        target = Path(outputvis) if outputvis else outdir / f"{project_code}_{source}.ms"
        n_channels = (metadata or self.backend.data.get_metadata(project_code, [], "")).freq_setup.n_channels
        chanbin = int(chanbin)
        if chanbin > n_channels:
            logger.info("split: {} has {} channel(s) per subband, fewer than chanbin={}; keeping them all",
                        source, n_channels, chanbin)
            chanbin = 1
        width = n_channels if chanbin == -1 else max(chanbin, 1)
        from ..solvers import split_record
        split_record.forget(target)
        try:
            split(ms, target, source, column=column, chanbin=width, timebin=seconds)
        except (RuntimeError, ValueError) as exc:
            raise BackendError(f"{project_code}: split of {source!r} failed: {exc}") from exc
        if column == "CORRECTED_DATA":
            try:
                split_record.record_split(target, ms, self._field_id(ms, source), chanbin=width, timebin=seconds)
            except Exception as exc:  # noqa: BLE001 - without a record the source is only split again
                logger.debug("could not record the calibration of {}: {}", target, exc)
        try:
            from ..interactive import snapshot_flags
            snapshot_flags(str(target))      # reference for flag.from_split after difmapy editing
        except Exception as exc:  # noqa: BLE001 - the snapshot is a convenience, not a product
            logger.debug("could not snapshot the flags of {}: {}", target, exc)
        return str(target)

    def phase_centre(self, project_code: str, source: str, reference: str, ms: str, *, tables: Optional[list] = None,
                     chanbin: int = -1, timebin: str = "", metadata: Optional[ObsMetadata] = None) -> str:
        """Split the phase centre ``source`` from its own measurement set ``ms`` (a name in the working directory),
        calibrated as ``reference`` (:func:`vlbipy.solvers.phase_centres.follow_reference`): with the chain recorded
        for it, which is that of ``tables``."""
        from ..interactive import snapshot_flags
        from ..solvers.phase_centres import follow_reference
        from ..solvers.split import split
        seconds = _timebin_seconds(timebin)
        if seconds is None:
            raise BackendError(f"{project_code}: cannot average {source} in time by {timebin!r}")
        own, target = self.work_dir / ms, self.work_dir / "calibrated_data" / f"{project_code}_{source}.ms"
        if not is_complete_table(own):
            raise BackendError(f"{project_code}: {own} (phase centre {source}) is missing or incomplete; import again")
        try:
            stats = follow_reference(own, self.backend.ms_path(project_code), source, reference,
                                     flag_version=IMPORT_FLAG_VERSION)
            target.parent.mkdir(parents=True, exist_ok=True)
            split(own, target, source, column="CORRECTED_DATA",
                  chanbin=self._split_width(project_code, chanbin, metadata), timebin=seconds)
        except (RuntimeError, ValueError) as exc:
            raise BackendError(f"{project_code}: could not calibrate the phase centre {source}: {exc}") from exc
        samples = max(stats["samples"], 1)
        logger.info("phase centre {}: flags, weights and {} table(s) of {} ({}); flagged {:.1%} -> {:.1%}", source,
                    len(stats["tables"]), reference, ", ".join(stats["tables"]), stats["flagged_before"] / samples,
                    stats["flagged_after"] / samples)
        if stats["unmatched"]:
            warnings.warn(f"{project_code}: {stats['unmatched']} of {stats['rows']} rows of {source} have no "
                          f"counterpart in {reference}; flagged, their calibration is not known")
        snapshot_flags(str(target))
        return str(target)

    @staticmethod
    def _field_id(ms, source: str) -> int:
        from ..solvers.msio import read_setup
        return read_setup(ms)["field_names"].index(source)

    def _split_width(self, project_code: str, chanbin: int, metadata: Optional[ObsMetadata]) -> int:
        n_channels = (metadata or self.backend.data.get_metadata(project_code, [], "")).freq_setup.n_channels
        chanbin = int(chanbin)
        if chanbin > n_channels:
            chanbin = 1
        return n_channels if chanbin == -1 else max(chanbin, 1)

    def update_split(self, project_code: str, source: str, *, chanbin: int = -1, timebin: str = "",
                     metadata: Optional[ObsMetadata] = None, outputvis: str = "") -> Optional[str]:
        """Bring the split of ``source`` up to the current calibration in place (the tables solved since it was
        split, :mod:`vlbipy.solvers.split_record`); returns its path, or None when it has to be split again."""
        from ..solvers import split_record
        seconds = _timebin_seconds(timebin)
        target = Path(outputvis) if outputvis else self.work_dir / "calibrated_data" / f"{project_code}_{source}.ms"
        if seconds is None or not target.is_dir():
            return None
        ms = self.backend.ms_path(project_code)
        from ..interactive import add_to_flag_snapshot, read_flags
        before = None
        try:
            width = self._split_width(project_code, chanbin, metadata)
            field_id = self._field_id(ms, source)
            entries, _ = split_record.plan(target, ms, field_id, chanbin=width, timebin=seconds)
            if entries and Path(f"{target}.flags0.npz").is_file():
                before = read_flags(str(target))
            stats = split_record.update(target, ms, field_id, chanbin=width, timebin=seconds)
        except Exception as exc:  # noqa: BLE001 - the split is made again
            logger.warning("split: could not update {} in place ({}); splitting it again", target.name, exc)
            split_record.forget(target)
            return None
        if stats is None:
            return None
        if stats["tables"]:
            logger.info("split[dask-ms]: {} brought up to date in place with {} ({} row(s), {:.1f}s)", target.name,
                        ", ".join(stats["tables"]), stats["rows"], stats["seconds"])
            if before is not None:
                try:
                    add_to_flag_snapshot(str(target), before)    # the calibration flags are the parent's too
                except Exception as exc:  # noqa: BLE001 - the snapshot is a convenience, not a product
                    logger.debug("could not update the flag snapshot of {}: {}", target, exc)
        else:
            logger.info("split[dask-ms]: {} already holds the current calibration", target.name)
        return str(target)

    def merge(self, project_codes: list[str], source_names: list[str], *, inputs: Optional[list[str]] = None,
              outputvis: str = "", scales: Optional[list[float]] = None, **kwargs) -> str:
        """Concatenate the per-epoch splits natively (:func:`vlbipy.solvers.concat.concat`), as casatasks.concat
        would; inputs or settings it does not reproduce (Multi-MS, differing setups) go to CASA."""
        from ..solvers.concat import concat
        if not inputs or not outputvis:
            raise BackendError("merge needs the per-epoch measurement sets and an output path")
        missing = [path for path in inputs if not Path(path).is_dir()]
        if missing:
            raise BackendError(f"merge: measurement set(s) not found: {', '.join(missing)}")
        try:
            Path(outputvis).parent.mkdir(parents=True, exist_ok=True)
            report = concat(inputs, outputvis, scales=scales)
        except NotImplementedError as exc:
            logger.info("concat[dask-ms]: {}; using CASA", exc)
            return super().merge(project_codes, source_names, inputs=inputs, outputvis=outputvis, scales=scales,
                                 **kwargs)
        except (RuntimeError, ValueError, OSError) as exc:
            raise BackendError(f"concat of {', '.join(source_names)} failed: {exc}") from exc
        logger.info("concat[dask-ms]: {} [{}] -> {} ({} rows{}) in {:.1f}s", ",".join(source_names),
                    ", ".join(project_codes), Path(outputvis).name, report["rows"],
                    ", epochs scaled" if report.get("scaled") else "", report["seconds"])
        return str(outputvis)


class DaskMsBackend(CasaBackend):
    """CASA backend with numpy/dask-ms calibration (fringe fits, bandpass, gains, applycal) and difmapy imaging.

    Parameters
    ----------
    work_dir : str
        Directory holding the measurement set, the optional store, and products.
    """

    kind = "dask-ms"
    requires_data_files = True
    #: Imaging and self-calibration always run in difmapy on the per-source splits; tclean/WSClean are not used.
    imager = "difmap"

    data_ops = DaskMsDataOps
    calibration_ops = DaskMsCalibrationOps
    flag_ops = DaskMsFlagOps
    export_ops = DaskMsExportOps

    def __init__(self, work_dir: str = ".") -> None:
        if importlib.util.find_spec("daskms") is None:
            raise BackendError("the dask-ms backend requires dask-ms: "
                               "pip install vlbipy[daskms]")
        # CASA is loaded only if a step needs one of its tasks or tools (CasaBackend.__init__ would load it now).
        self._casa_log_redirected = False
        self.tasks = NativeFlagTasks(SerialTasks(LazyModule("casatasks", on_import=self._casa_loaded)))
        self.tools = NativeTools(LazyModule("casatools", on_import=self._casa_loaded))
        self._ms_overrides: dict[str, Path] = {}
        set_default_engine("native")               # every table read and written natively, here and in the workers
        Backend.__init__(self, work_dir)

    def _casa_loaded(self, _module) -> None:
        """Send the log of a CASA that a step just loaded to the project's log directory."""
        if not self._casa_log_redirected:
            self._casa_log_redirected = True
            self.redirect_casa_log()

    def store_path(self, project_code: str) -> Path:
        """Return the zarr-store path for a project (work_dir/<code>.zarr)."""
        return self.work_dir / f"{project_code}.zarr"

    def get_table(self, project_code: str, table: str):
        """Return one subtable of the zarr store (e.g. ``"ANTENNA"``) as a dask-ms dataset."""
        from daskms.experimental.zarr import xds_from_zarr
        datasets = xds_from_zarr(f"{self.store_path(project_code)}::{table}")
        if not datasets:
            raise BackendError(f"subtable {table} not present in {self.store_path(project_code)}")
        return datasets[0]
