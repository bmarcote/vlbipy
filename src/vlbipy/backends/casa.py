"""CASA backend: import, inspection, a-priori calibration and diagnostics.

Implements the :mod:`~vlbipy.backends.base` components with casatools/casatasks.
Recycled from ``casa_pipeline`` (``Importing.evn_fitsidi``,
``Project.get_metadata_from_ms`` and the scan/antenna queries) with two changes:
metadata is read in a *single* msmd session instead of one open/close per query,
and the expensive per-visibility subband check is a separate, explicit call.

casatools/casatasks are imported lazily so the rest of vlbipy works without a
CASA installation; constructing this backend without them raises a clear
:class:`~vlbipy.errors.BackendError`.
"""
from __future__ import annotations

import copy
import datetime as dt
import functools
import json
import math
import os
import shutil
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from ..errors import BackendError, EmptySelectionError
from ..logging_utils import get_logger, warnings
from ..models import (Antenna, CalTable, FreqSetup, ObsMetadata, QualityMetrics, Scan, ScanSNRSurvey,
                      Stokes)
from ..products import find, product_name
from ..results import Image
from ..tools import CASA_LOG_ENV, ensure_casa_data_dir, fetch_eop_file, mjdsec2datetime, space_available_gb
from .base import (TIME_EVOLUTION_CHANNEL_FRACTION, Backend, CalibrationOps, DataOps, ExportOps, FlagOps,
                   ImagingOps, PlotOps)

logger = get_logger()


class _NothingToRetry(Exception):
    """No scan left for the lower-SNR fringe re-solve."""

#: A-priori caltable name suffix and apply-interpolation per calibration type.
APRIORI_TABLE_SPECS = {"accor": (".accor", "nearest"), "tsys": (".tsys", "nearest"),
                       "gc": (".gcal", "nearest"), "eop": (".eop", "nearest"),
                       "tec": (".tec", "linear"), "autolevel": (".autolevel", "linear")}

#: SNR value CASA writes for the reference antenna's own (trivial) solution.
_REFANT_SNR_SENTINEL = 999.0

#: Position of each Fringe Jones parameter inside one polarization's block of FPARAM.
#: CASA writes four per polarization, in this order, with the delay in nanoseconds,
#: the rate dimensionless (s/s) and the phase in radians.
FRINGE_PARAMETERS = {"phase": 0, "delay": 1, "rate": 2, "dispersive": 3}

#: Fringe parameters tested for outliers (and smoothed in ``mode="smooth"``). The phase is
#: deliberately absent — it wraps, and a mean of values either side of a 2-pi jump is
#: meaningless. The rate is NOT a slowly varying quantity (it carries real structure on
#: the scale of a few scans), which is why the default mode only clips and never replaces.
FRINGE_SMOOTH_PARAMETERS = ("delay", "rate")

#: Fringe-table outlier floors (delay in ns, rate in s/s) are measured from the data
#: ("auto") unless set in ``[calibration.mbd_smooth].outlier_floor``.

#: Fringe-fit keywords of the native solver only (:func:`vlbipy.solvers.fringefit.fringefit`), not of CASA's task.
NATIVE_FRINGEFIT_KEYS = ("prior_scans", "prior_delay_window_ns", "prior_rate_window")

#: Fringe SNR at or above which a solution is a detection even when the antenna's other solutions are noise: the
#: highest noise peak of a delay-rate search over a scan stays around SNR 5-6. An antenna judged "not detected" keeps
#: these (RSM06A: HH, IR, O8, TR, WB were noise on the phase calibrator but at SNR > 1000 on the fringe finders, and
#: flagging those too left the bandpass and the second SBD with no data).
RELIABLE_FRINGE_SNR = 20.0

#: A relayed solution replaces an antenna's direct one where the relay fringe is at least this many times stronger.
#: An antenna solved only marginally from the main reference on a calibrator the long baselines resolve has noise
#: peaks for solutions, coherent enough to pass the delay-step test: in ES123A's model pass the fit against the
#: source model "solved" HH from EF on 15 of 27 J1832-2039 scans at SNR >= 3 (delays to -27 ns, steps 3.2 ns), was
#: adopted, and decorrelated the HH-ME baseline it was never tested on (vector/scalar 0.98 -> 0.08), while ME saw HH
#: at SNR ~10,000 with 0.0 ns steps. A real direct detection is not this far below the relay.
RELAY_REPLACE_SNR_RATIO = 5.0

#: Lower-case fragments of the fringe-fit errors (native solver and CASA task) that mean the selection held no
#: usable data: the solve is then retried on another scan instead of failing the step.
EMPTY_SELECTION_PATTERNS = ("no solution interval had data", "no data for field", "selects zero rows",
                            "nullselection", "no unflagged data", "no data selected")


def _no_data(exc: Exception) -> bool:
    """A fringe-fit failure that only means the selection held no unflagged data (no table, or an empty
    selection): a relay can find nothing there, which is not an error worth reporting as one."""
    text = str(exc).lower()
    return "produced no table" in text or any(pattern in text for pattern in EMPTY_SELECTION_PATTERNS)

#: Parallel-hand polarization pairs, by correlation basis.
_PARALLEL_HANDS = {Stokes.RR: "RR", Stokes.LL: "LL", Stokes.XX: "XX", Stokes.YY: "YY"}

#: TaQL condition selecting the rows any flagging statistic is measured over. Autocorrelations
#: are never imaged, so flagging them says nothing about data quality.
_OBSERVABLE_ROWS = "ANTENNA1 != ANTENNA2"
# Scans read per subband at once when measuring the slew ramp: bounds the memory of
# one read to a few hundred MB instead of a whole subband of the experiment.
_QUACK_SCANS_PER_READ = 20
# Scans read per subband at once by the whole-field readers (dynamic spectra, uv distance):
# a full subband of a long target track is tens of GB once unpacked (EM163: 1.2M rows).
_SCANS_PER_READ = 10


#: Name of the flag version saved right after the import (see ``CasaDataOps.reset_calibration``).
IMPORT_FLAG_VERSION = "as_imported"

#: casatasks and casatools are not thread-safe, and the projects of a campaign calibrate in threads of one process
#: (:meth:`vlbipy.vlbiobs.VLBIObs._calibrate_projects`): every casatasks call holds this lock, so two projects never
#: run CASA at the same time. Re-entrant, so a task wrapper that takes it again in the same thread does not block.
#: Two clearcal runs at once on different measurement sets failed in CASA's table layer ("RegularFile::move error
#: ... table.dat_tmp"), which left one project carrying the previous run's flags.
CASA_LOCK = threading.RLock()


class SerialTasks:
    """``casatasks`` with every task call under :data:`CASA_LOCK`; any other attribute (``casalog``) as it is."""

    def __init__(self, tasks) -> None:
        self._tasks = tasks

    def __getattr__(self, name):
        task = getattr(self._tasks, name)
        if not callable(task) or name.startswith("_"):
            return task

        @functools.wraps(task)
        def serial(*args, **kwargs):
            with CASA_LOCK:
                return task(*args, **kwargs)

        return serial


def is_complete_table(path: Path) -> bool:
    """True when ``path`` is a finished casacore table: its ``table.dat`` is written last (the native
    Multi-MS import writes the root one after every part), so a directory without it is the remain of an
    import that was killed (SIGKILL, out of memory) before it could clean up after itself."""
    return (Path(path) / "table.dat").is_file()


def unfinished_marker(work_dir, project_code: str) -> Path:
    """The file that exists while CASA imports the project. The sets of several correlator passes are written side by
    side, and a plain MS has its ``table.dat`` from the start, so the sets cannot tell whether they are complete."""
    return Path(work_dir) / f".{project_code}.importing"


def run_applycal(tasks, **params) -> int:
    """``applycal`` on every part of a Multi-MS, and the number of parts calibrated (1 for a plain MS).

    CASA does the same loop for a Multi-MS, but when a part fails it only writes so to its log and returns as if all
    were well, and the data go on uncalibrated. Here the first error is raised. Parts without the selected data are
    skipped.
    """
    from ..solvers.msio import ms_parts
    vis = Path(params.pop("vis"))
    parts = [Path(part) for part in ms_parts(vis)] if (vis / "SUBMSS").is_dir() else []
    if not parts:
        tasks.applycal(vis=str(vis), **params)
        return 1
    if params.get("flagbackup", True):
        tasks.flagmanager(vis=str(vis), mode="save", versionname=f"before_applycal_{params.get('field') or 'all'}",
                          comment="flags before applycal", merge="replace")
    params["flagbackup"], done = False, 0
    for part in parts:
        try:
            tasks.applycal(vis=str(part), **params)
            done += 1
        except RuntimeError as exc:
            if "NullSelection" not in str(exc):
                raise
    return done


def remove_remains(target: Path) -> None:
    """Delete what an interrupted import of ``target`` left, the temporary names of importfitsidi and partition
    included."""
    plain = target.with_suffix(".ms")
    for stale in (target, target.with_name(f"{target.name}.data"), plain, plain.with_name(f"{plain.name}_tmp")):
        if stale.exists():
            logger.warning("removing {}: its import was interrupted", stale)
            shutil.rmtree(stale)


def remove_unfinished(work_dir, project_code: str) -> bool:
    """Delete what an interrupted CASA import left; whether there was one."""
    marker = unfinished_marker(work_dir, project_code)
    if not marker.is_file():
        return False
    for name in marker.read_text(encoding="utf-8").split():
        remove_remains(Path(work_dir) / name)
    marker.unlink()
    return True


def write_set_job(*, work_dir: str, target: str, files: list[str], scan_gap: int, mms: bool) -> None:
    """Worker job: import one correlator pass (CASA is not thread-safe, so each needs a process)."""
    remove_remains(Path(target))                    # of this same job, if the memory guard stopped it and runs it again
    CasaBackend(work_dir=work_dir).data._write_set(Path(target), files, scan_gap=scan_gap, mms=mms)


#: Telescope names a correlator may write for a network other than the network's own name.
_TELESCOPE_ALIASES = {"LBA": {"VLBA", "ATLBA"}}

#: Metadata read by CasaDataOps.get_metadata: {(ms, sources, observatory): (structure signature, ObsMetadata)}.
_METADATA_CACHE: dict = {}
#: Subtables that tasks append to as they run: their changes say nothing about the structure of the set.
_LOG_SUBTABLES = {"HISTORY", "FLAG_CMD"}


def _structure_signature(ms: Path) -> tuple:
    """What changes when the structure of a measurement set (or Multi-MS) does, and not when its data or flags do.

    casacore rewrites a table's ``table.dat`` whenever the table is flushed after a write, so its time says
    nothing; its size does change with the number of rows and the set of columns. Subtables (ANTENNA, FIELD,
    SPECTRAL_WINDOW, ...) are only written when they are edited, so for them the time counts too. Hidden
    directories are not part of the set: the deferred calibration freezes copies of its tables in one
    (``.vlbipy_corrected``), a new set of them at every apply.
    """
    entries = []
    for path in sorted(ms.rglob("table.dat")):
        table = path.parent
        relative = path.relative_to(ms).parts
        if table.name in _LOG_SUBTABLES or any(part.startswith(".") for part in relative[:-1]):
            continue
        stat = path.stat()
        is_main = table == ms or table.name.endswith((".ms", ".mms"))
        entries.append((str(path.relative_to(ms)), stat.st_size, None if is_main else stat.st_mtime_ns))
    return tuple(entries)


#: Polynomial coefficients per polarization that CASA's gain-curve table (``gencal caltype='gc'``,
#: an "EPowerCurve") can hold. A longer polynomial is cut off there without any message.
_CASA_GC_MAX_COEFFICIENTS = 8


def refit_polynomial(coefficients, lo: float, hi: float, *, max_coefficients: int = _CASA_GC_MAX_COEFFICIENTS,
                     tolerance: float = 1e-3, to_zenith_angle: bool = False,
                     dtype=np.float32) -> tuple[np.ndarray, float]:
    """Approximate a power-series polynomial on ``[lo, hi]`` with at most ``max_coefficients`` terms.

    Parameters
    ----------
    coefficients : sequence of float
        Power-series coefficients ``c_0 .. c_n`` of the original polynomial.
    lo, hi : float
        The interval of its variable (deg) over which the fit must hold.
    max_coefficients : int
        Most terms the fit may have.
    tolerance : float
        Largest relative deviation from the original accepted on the interval.
    to_zenith_angle : bool
        The original is a polynomial in elevation and the fit one in zenith angle ``90 - x``: what a
        ``POWER(ZA)`` row holds, which ``gencal`` copies without its float32 elevation -> zenith-angle
        re-expansion (powers of 90 that turn the rounding of a seven-degree polynomial into percent errors).
    dtype : numpy dtype or None
        Precision the coefficients are stored with (float32 in a ``GAIN_CURVE`` cell). They are rounded from
        the highest degree down, the lower ones fitted again to what the rounded ones leave (in zenith angle,
        far from 0 at low elevation, rounding them all at once costs several times the tolerance), and the
        deviation is measured on the rounded coefficients. None keeps double precision.

    Returns
    -------
    (numpy.ndarray, float)
        The lowest-degree least-squares fit whose largest relative deviation on the interval is within
        ``tolerance`` (the one with the smallest deviation when none is), as power-series coefficients
        rounded to ``dtype``, and that deviation.
    """
    from numpy.polynomial import Polynomial
    x = np.linspace(float(lo), float(hi), 400)
    y = Polynomial(np.asarray(coefficients, dtype=float))(x)
    t = 90.0 - x if to_zenith_angle else x
    scale = np.maximum(np.abs(y), 1e-12)
    best: tuple[np.ndarray, float] = (np.zeros(1), float("inf"))
    for degree in range(0, max_coefficients):
        if dtype is None:
            fit = np.asarray(Polynomial.fit(t, y, degree).convert().coef, dtype=float)
        else:
            fit, residual = np.zeros(degree + 1), y.copy()
            for k in range(degree, -1, -1):
                coef = Polynomial.fit(t, residual, k).convert().coef
                fit[k] = float(np.asarray(coef[k] if coef.size > k else 0.0).astype(dtype))
                residual = residual - fit[k] * t ** k
        deviation = float(np.max(np.abs(np.polynomial.polynomial.polyval(t, fit) - y) / scale))
        if deviation < best[1]:
            best = (fit, deviation)
        if deviation <= tolerance:
            break
    return best


def antenna_elevation_range(metadata, antenna: str, *, pad: float = 2.0,
                            default: Optional[tuple[float, float]] = (8.0, 88.0)) -> Optional[tuple[float, float]]:
    """Lowest and highest elevation (deg) at which ``antenna`` observed, padded by ``pad`` and kept in 1-90.

    Evaluated at the start, middle and end of every scan the antenna took part
    in. Falls back to ``default`` when the antenna position or the source
    coordinates are not known, or the antenna is in no scan; pass ``default=None``
    to tell that case apart from a measured range.
    """
    try:
        from astropy import units as u
        from astropy.coordinates import AltAz, EarthLocation, SkyCoord
        from astropy.time import Time
        entry = metadata.antennas.get(antenna)
        position = entry.position if entry is not None else None
        coords = dict(getattr(metadata, "source_coords", {}) or {})
        if position is None or not any(position):
            return default
        location = EarthLocation.from_geocentric(*position, unit=u.m)
        times, ra, dec = [], [], []
        for scan in metadata.scans:
            if antenna not in scan.antennas or scan.source not in coords:
                continue
            for moment in (scan.time_start, 0.5 * (scan.time_start + scan.time_end), scan.time_end):
                times.append(moment / 86400.0)
                ra.append(coords[scan.source][0])
                dec.append(coords[scan.source][1])
        if not times:
            return default
        frame = AltAz(obstime=Time(np.asarray(times), format="mjd"), location=location)
        elevation = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg).transform_to(frame).alt.deg
        return float(max(1.0, np.min(elevation) - pad)), float(min(90.0, np.max(elevation) + pad))
    except Exception as exc:  # noqa: BLE001 - a missing ephemeris must not stop the calibration
        logger.debug("elevation range of {} not computed ({}); using {}", antenna, exc, default)
        return default


def observed_elevation_ranges(metadata) -> dict[str, tuple[float, float]]:
    """Elevation range (deg) of every antenna that has one: ``{antenna: (lowest, highest)}``.

    Antennas whose range cannot be worked out (no scan, unknown position or source coordinates) are left
    out rather than given a made-up range. See :func:`antenna_elevation_range` for how a range is measured.
    """
    ranges = {}
    for name in getattr(metadata, "antennas", None) or {}:
        span = antenna_elevation_range(metadata, name, default=None)
        if span is not None:
            ranges[name] = span
    return ranges


#: Suffix of the JSON record kept beside a gain-curve caltable (``<code>.gcal.dpfu.json``). ``gencal``
#: multiplies each gain-curve polynomial by the sensitivity (DPFU) of its antenna and stores only the
#: product, so the table alone cannot tell a small dish from a poor gain; the record keeps the DPFUs.
GAIN_CURVE_DPFU_SUFFIX = ".dpfu.json"


def gain_curve_dpfu_path(caltable) -> Path:
    """Path of the DPFU record of a gain-curve caltable: ``<caltable>.dpfu.json``, beside the table."""
    table_path = Path(caltable)
    return table_path.with_name(table_path.name + GAIN_CURVE_DPFU_SUFFIX)


def read_gain_curve_sensitivities(gain_curve_table, antenna_names: list[str], handle) -> dict[str, dict]:
    """Read the sensitivity (DPFU) of every antenna and subband from a ``GAIN_CURVE`` subtable.

    Parameters
    ----------
    gain_curve_table : str or pathlib.Path
        The ``GAIN_CURVE`` subtable of a measurement set.
    antenna_names : list of str
        Antenna names in ``ANTENNA`` table order (``ANTENNA_ID`` indexes it).
    handle : casatools.table
        Table tool used for the read; opened read-only and closed again here.

    Returns
    -------
    dict
        ``{antenna: {"type": TYPE of its first row, "dpfu": {subband: [dpfu_pol0, dpfu_pol1]}}}``. The
        first row of an antenna and subband wins. Values are in K/Jy, rounded to the seven significant
        digits a single-precision column holds, which gives back the number the station wrote.
    """
    if not handle.open(str(gain_curve_table)):
        raise BackendError(f"could not open {gain_curve_table}")
    antennas: dict[str, dict] = {}
    try:
        for row in range(handle.nrows()):
            number, spw = int(handle.getcell("ANTENNA_ID", row)), int(handle.getcell("SPECTRAL_WINDOW_ID", row))
            name = antenna_names[number] if 0 <= number < len(antenna_names) else f"#{number}"
            entry = antennas.setdefault(name, {"type": str(handle.getcell("TYPE", row)), "dpfu": {}})
            if spw not in entry["dpfu"]:
                sensitivity = np.atleast_1d(np.asarray(handle.getcell("SENSITIVITY", row), dtype=float))
                entry["dpfu"][spw] = [float(f"{value:.7g}") for value in sensitivity]
    finally:
        handle.close()
    return antennas


def read_gain_curve_dpfu(caltable) -> dict[str, dict[int, tuple[float, ...]]]:
    """Read the DPFU record written beside a gain-curve caltable (see :data:`GAIN_CURVE_DPFU_SUFFIX`).

    Returns
    -------
    dict
        ``{antenna: {subband: (dpfu_pol0, dpfu_pol1)}}`` in K/Jy. Empty when the table has no record
        (made before the record existed, or by another package) or the record cannot be read: the
        caller then has to do without the sensitivities.
    """
    path = gain_curve_dpfu_path(caltable)
    if not path.is_file():
        return {}
    try:
        antennas = json.loads(path.read_text(encoding="utf-8"))["antennas"]
        return {str(name): {int(spw): tuple(float(v) for v in values) for spw, values in entry["dpfu"].items()}
                for name, entry in antennas.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("gain curve: could not read the DPFU record {} ({}); ignoring it", path, exc)
        return {}


def _scan_chunks(scans, size: int = _SCANS_PER_READ) -> list[list[int]]:
    """Split the scan numbers of ``scans`` into consecutive groups of at most ``size``."""
    numbers = sorted({int(s.scan_number) for s in scans})
    return [numbers[i:i + size] for i in range(0, len(numbers), size)]


def largest_read_rows(metadata: ObsMetadata, *, fields=(), scans=(), baselines: str = "all",
                      scans_per_read: Optional[int] = None) -> int:
    """Rows of the largest single read of one subband, estimated from the metadata alone.

    Parameters
    ----------
    metadata : ObsMetadata
        Scans with their length, integration time and antennas.
    fields, scans : iterable
        Source names and scan numbers read (empty = all).
    baselines : str
        ``"refant"`` (the baselines to one antenna), ``"auto"`` (autocorrelations) or ``"all"`` (every row of
        a scan: cross and auto).
    scans_per_read : int, optional
        Scans read together, in scan-number order like :func:`_scan_chunks`; None reads them all at once.

    Returns
    -------
    int
        Integrations times baselines of the biggest read (0 when nothing is selected).
    """
    wanted, numbers = set(fields or ()), set(scans or ())
    selected = sorted((s for s in metadata.scans if (not wanted or s.source in wanted)
                       and (not numbers or s.scan_number in numbers)), key=lambda s: s.scan_number)
    counts = []
    for scan in selected:
        n = len(scan.antennas)
        per_integration = {"refant": max(n - 1, 0), "auto": n, "all": n * (n + 1) // 2}[baselines]
        integrations = max(1, round((scan.time_end - scan.time_start) / max(float(scan.integration_time), 1e-3)))
        counts.append(integrations * per_integration)
    size = scans_per_read or len(counts) or 1
    return max((sum(counts[i:i + size]) for i in range(0, len(counts), size)), default=0)


def count_query_text(ms: str, column: str, *, where: str = "", groupby: str = "", reference: str = "") -> str:
    """Build the TaQL that counts flagged and observable visibilities.

    Observable means a cross-correlation whose data is not exactly zero: zeros
    were never recorded (a station absent from a scan, or a subband it did not
    observe), so counting them would report the array's schedule rather than the
    quality of the data.

    Parameters
    ----------
    ms : str
        Path to the measurement set.
    column : str
        Data column deciding whether a visibility was recorded (``DATA``).
    where : str, optional
        Extra TaQL condition. It is parenthesised before being ANDed on, because
        TaQL binds ``AND`` tighter than ``OR``: a bare ``"A OR B"`` would
        otherwise re-admit the autocorrelations this statistic must exclude.
    groupby : str, optional
        Column to group by (e.g. ``DATA_DESC_ID``, ``ANTENNA1``).
    reference : str, optional
        A flag version table of ``ms`` (same rows) whose flagged cells are left out of both counts and
        counted as ``NAPRIORI`` instead: the a-priori flags (:data:`vlbipy.solvers.flagdata.APRIORI_FLAG_VERSION`).

    Returns
    -------
    str
        The query, selecting ``NFLAGGED`` and ``NOBSERVABLE`` (plus ``NAPRIORI`` with a reference, and the
        grouping column when grouped).
    """
    condition = _OBSERVABLE_ROWS + (f" AND ({where})" if where else "")
    selected = f"{groupby}, " if groupby else ""
    if reference:
        # Unqualified columns are those of the first table; the version is read row by row alongside.
        return (f"SELECT {selected}gntrue(FLAG && !REF.FLAG && {column} != 0) AS NFLAGGED, "
                f"gntrue(!REF.FLAG && {column} != 0) AS NOBSERVABLE, "
                f"gntrue(REF.FLAG && {column} != 0) AS NAPRIORI FROM {ms}, {reference} REF WHERE {condition}"
                + (f" GROUPBY {groupby}" if groupby else ""))
    return (f"SELECT {selected}gntrue(FLAG && {column} != 0) AS NFLAGGED, "
            f"gntrue({column} != 0) AS NOBSERVABLE FROM {ms} WHERE {condition}"
            + (f" GROUPBY {groupby}" if groupby else ""))


def _model_cube(model: Optional[list], record: dict, frequencies_hz, shape: tuple) -> Optional[np.ndarray]:
    """Visibilities of a component ``model`` (:mod:`vlbipy.solvers.skymodel`) for the rows of an ``ms.getdata``
    record that holds ``uvw``, shaped like its data ``(npol, nchan, nrow)``; None without a model."""
    if not model:
        return None
    from ..solvers.skymodel import predict
    predicted = predict(model, np.asarray(record["uvw"]).T, np.asarray(frequencies_hz, dtype=float)[:shape[1]])
    return np.broadcast_to(predicted.T[None, :, :], shape)


def parallel_hand_indices(metadata: ObsMetadata) -> tuple[list[int], list[str]]:
    """Return the indices and labels of the parallel-hand correlations.

    An MS stores correlations in their own order (typically RR, RL, LR, LL), so
    the parallel hands are not the first N entries. Filtering the label list
    without filtering the data axis renames the cross-hands — RL gets plotted as
    "LL" — which makes a perfectly calibrated dataset look broken.

    Returns
    -------
    tuple
        ``([indices into the correlation axis], [labels])``; falls back to every
        correlation when none is recognised as a parallel hand.
    """
    pairs = [(i, _PARALLEL_HANDS[p]) for i, p in enumerate(metadata.freq_setup.polarizations)
             if p in _PARALLEL_HANDS]
    if not pairs:
        return (list(range(len(metadata.freq_setup.polarizations))),
                [str(p.name) for p in metadata.freq_setup.polarizations])
    return [i for i, _ in pairs], [label for _, label in pairs]


def polarization_labels(metadata: ObsMetadata, n_pol: int) -> list[str]:
    """Return display labels for the parallel-hand polarizations, in solution order.

    Parameters
    ----------
    metadata : ObsMetadata
        Supplies the correlation products actually present.
    n_pol : int
        Number of polarizations to label; unnamed extras become ``P3``, ``P4``, ...
    """
    labels = [_PARALLEL_HANDS[p] for p in metadata.freq_setup.polarizations
              if p in _PARALLEL_HANDS]
    if len(labels) >= n_pol:
        return labels[:n_pol]
    return labels + [f"P{i + 1}" for i in range(len(labels), n_pol)]


def select_ms_rows(ms_tool, *, field: str = "", baseline: str = "", scans: Optional[list] = None) -> None:
    """Restrict an open ms tool (after ``selectinit``) to a field / baseline / scan selection.

    Uses ``ms.msselect`` with CASA selection syntax: ``ms.select`` only knows
    column-style keys (``antenna1``, ``scan_number``) and silently *ignores*
    ``field`` or ``baseline``, which would return every row of the subband.

    Parameters
    ----------
    field : str
        Comma-separated field names (empty = all).
    baseline : str
        CASA baseline selection, e.g. ``"EF&*"`` or ``"*&&&"`` (autocorrelations).
    scans : list, optional
        Scan numbers to keep.
    """
    selection = {}
    if field:
        selection["field"] = ",".join(f for f in str(field).split(",") if f)
    if baseline:
        selection["baseline"] = baseline
    if scans:
        selection["scan"] = ",".join(str(int(s)) for s in scans)
    if selection:
        try:
            ms_tool.msselect(selection)
        except RuntimeError as exc:
            raise BackendError(f"selecting {selection} failed: {exc}") from exc


def _delay_peak_amplitude(values: np.ndarray, good: np.ndarray, *, padding: int = 4,
                          block: int = 20000) -> np.ndarray:
    """Fringe amplitude of every visibility at its own best delay, averaged over the hands.

    Uncalibrated visibilities carry a residual delay, i.e. a phase slope across
    the channels of a subband, and averaging the channels as they are would
    cancel the signal. The Fourier transform over the channels sums them
    coherently at every trial delay; its peak, divided by the number of unflagged
    channels, is the amplitude of the source at the delay that is there.
    Zero-padding (``padding`` times) keeps the loss between two trial delays
    below 3%. Pure noise does not average to zero this way but to roughly three
    times the noise of the channel average, which is the floor of the estimate.

    Parameters
    ----------
    values : numpy.ndarray
        ``(n_hand, n_channel, n_row)`` complex visibilities.
    good : numpy.ndarray
        Same shape, True where unflagged.
    block : int
        Rows transformed at a time (bounds the memory of the padded transform).

    Returns
    -------
    numpy.ndarray
        ``(n_row,)`` amplitudes; 0 where a row has no unflagged channel.
    """
    n_hand, n_channel, n_row = values.shape
    total = np.zeros(n_row)
    hands = np.zeros(n_row)
    for start in range(0, n_row, block):
        rows = slice(start, start + block)
        masked = np.where(good[:, :, rows], values[:, :, rows], 0.0)
        peak = np.abs(np.fft.fft(masked, n=padding * n_channel, axis=1)).max(axis=1)      # (n_hand, rows)
        channels = good[:, :, rows].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            total[rows] = np.where(channels > 0, peak / np.maximum(channels, 1), 0.0).sum(axis=0)
        hands[rows] = (channels > 0).sum(axis=0)
    return total / np.maximum(hands, 1.0)


def _channel_average(values, flags: np.ndarray, pol_indices: list[int]) -> np.ndarray:
    """Vector-average a ``(npol, nchan, nrow)`` block over channels -> ``(nrow, n_selected_pol)``.

    Samples where ``flags`` is True are left out (``nan`` where a row has none left in a hand). Callers
    reading raw data pass ``flag | (data == 0)``: zero-filled rows of a subband an antenna never recorded
    are not data, and the same mask must apply to a model averaged alongside.
    """
    masked = np.where(np.asarray(flags, dtype=bool), np.nan, np.asarray(values))[pol_indices, :, :]
    with np.errstate(invalid="ignore"):
        return np.nanmean(masked, axis=1).T


def _fringe_param_layout(n_param: int) -> tuple[int, int]:
    """``(npol, npar)`` of a Fringe Jones FPARAM column with ``n_param`` rows.

    Each polarization holds phase, delay, rate and optionally a dispersive term: 6 or 8 rows are two
    polarizations of 3 or 4 parameters, anything else is one polarization.
    """
    npol = 2 if n_param in (6, 8) else 1
    return npol, max(n_param // npol, 1)


def _finite_mean(block: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring non-finite entries (``nan`` where a column has none)."""
    finite = np.isfinite(block)
    with np.errstate(invalid="ignore"):
        mean_value = np.where(finite, block, 0.0).sum(axis=0) / np.maximum(finite.sum(axis=0), 1)
    return np.where(finite.any(axis=0), mean_value, np.nan)


def compact_subband_selection(subbands) -> str:
    """Return a CASA spw selection for ``subbands`` as contiguous runs, e.g. ``"1~3,5"``.

    Parameters
    ----------
    subbands : sequence of int
        Subband (spw) indices; empty gives ``""`` (meaning every subband).

    Returns
    -------
    str
    """
    ordered = sorted({int(s) for s in subbands or ()})
    if not ordered:
        return ""
    runs, start, previous = [], ordered[0], ordered[0]
    for spw in ordered[1:]:
        if spw != previous + 1:
            runs.append(f"{start}~{previous}" if previous > start else str(start))
            start = spw
        previous = spw
    runs.append(f"{start}~{previous}" if previous > start else str(start))
    return ",".join(runs)


def central_channel_selection(n_channels: int, fraction: float, subbands=()) -> str:
    """Return a CASA spw selection string for the central ``fraction`` of channels.

    Parameters
    ----------
    n_channels : int
        Channels per subband.
    fraction : float
        Fraction of channels to keep (1.0 or less than 4 channels -> all channels).
    subbands : sequence of int, optional
        Subbands to solve on (empty = every subband). The channel range is repeated for each
        contiguous run of them: CASA applies a channel range only to the subbands of the token
        it is attached to, so ``"1~3,5:4~27"`` would take every channel of subbands 1-3.

    Returns
    -------
    str
        e.g. ``"*:3~28"`` for 32 channels at 0.8, ``"1~6:3~28"`` when only subbands 1-6 are
        selected, or ``"*"`` when nothing is trimmed.
    """
    spw_part = compact_subband_selection(subbands) or "*"
    first, last = central_channel_range(n_channels, fraction)
    if first == 0:
        return spw_part
    return ",".join(f"{run}:{first}~{last}" for run in spw_part.split(","))


def central_channel_range(n_channels: int, fraction: float) -> tuple[int, int]:
    """First and last channel (0-based, inclusive) of the central ``fraction`` of a subband.

    The same window as :func:`central_channel_selection` writes for CASA: every channel when
    ``fraction`` is 1.0 or more, when the subband has fewer than 4 channels, or when the trim rounds
    to less than one channel per edge. However small the fraction, the middle channel(s) remain.
    """
    n_edge = int(round(n_channels * (1.0 - fraction) / 2.0)) if fraction < 1.0 and n_channels >= 4 else 0
    n_edge = min(n_edge, (n_channels - 1) // 2)
    return (n_edge, n_channels - 1 - n_edge) if n_edge >= 1 else (0, max(n_channels - 1, 0))


def average_recorded_channels(values, flags, pol_indices: list[int]) -> np.ndarray:
    """Vector-average ``(n_corr, n_chan, n_row)`` visibilities over the channels that hold data.

    A channel counts when it is unflagged *and* not exactly zero: a station that never recorded a
    subband still has rows there, zero-filled, and before any flagging they look like data.

    Returns
    -------
    numpy.ndarray
        ``(n_row, len(pol_indices))`` complex64, ``nan`` where a row has no such channel in that hand.
    """
    selected = np.asarray(values)[pol_indices, :, :]
    good = ~np.asarray(flags, dtype=bool)[pol_indices, :, :] & (selected != 0)
    count = good.sum(axis=1)
    total = np.where(good, selected, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).T.astype(np.complex64)


class CasaDataOps(DataOps):
    """Import FITS-IDI/UVFITS into a measurement set and read its metadata."""

    def is_imported(self, project_code: str) -> bool:
        """Return True if the project's measurement set exists and is complete (see :func:`is_complete_table`)."""
        return (is_complete_table(self.backend.ms_path(project_code))
                and not unfinished_marker(self.work_dir, project_code).exists())

    def import_data(self, project_code: str, source_names: list[str], *, scan_gap: int = 15,
                    files: Optional[list[str]] = None, delete: bool = False,
                    mms: bool = True, prefer=(), keep=(), **kwargs) -> None:
        """Import FITS-IDI files via importfitsidi, then partition into a Multi-MS.

        The Multi-MS (``<code>.mms``, one sub-MS per scan/spw chunk) enables
        parallel I/O and is transparent to every CASA task and tool. A plain MS
        already present is upgraded in place (partitioned, then removed) without
        re-importing the FITS-IDI files.

        Parameters
        ----------
        project_code : str
            Project code (names the output MS/MMS).
        source_names : list of str
            Unused here (per-source split happens at export time).
        scan_gap : int
            Gap in seconds that defines a new scan boundary (scanreindexgap_s).
        files : list of str
            The FITS-IDI files, in order (required unless a plain MS already exists).
        delete : bool
            Overwrite an existing MS/MMS instead of skipping.
        mms : bool
            Partition into a Multi-MS (default True; ``[import].mms``).
        prefer, keep : iterable of str
            The declared targets and calibrators. An experiment with several correlator passes (one per phase centre)
            gets one measurement set per pass, named as its files (``<code>_2_1.mms``), and the pass of the first
            target becomes the one of the project: the calibrators that the passes repeat are never twice in one set
            (:func:`vlbipy.solvers.phase_centres.separate_passes`). The passes are imported at the same time, in a
            process each, or one after the other when the disk has no room for that.
        """
        from ..solvers.phase_centres import describe_sets, pass_names, remove_sets, save_record, separate_passes
        work_dir = self.work_dir
        target = work_dir / (f"{project_code}.mms" if mms else f"{project_code}.ms")
        plain_ms = work_dir / f"{project_code}.ms"
        remove_unfinished(work_dir, project_code)
        if target.exists():
            if not delete:
                logger.info("{} already exists; skipping import (use force=True to redo)", target)
                return
            logger.warning("removing existing {}", target)
            shutil.rmtree(target)
            if delete and mms and plain_ms.exists():
                shutil.rmtree(plain_ms)

        if not plain_ms.exists():
            if not files:
                raise BackendError(f"{project_code}: no FITS-IDI files provided to import")
            groups = separate_passes(files, prefer=prefer)
            sizes = [sum(Path(f).stat().st_size for f in group) / 1e9 for group in groups]
            # partition transiently doubles the MS it works on: all of them when the passes run side by side
            needed = 2.0 * sum(sizes) + 2.0 * max(sizes) if mms else 2.5 * sum(sizes)
            available = space_available_gb(work_dir)
            together = len(groups) > 1 and available >= (4.0 * sum(sizes) if mms else needed)
            if available < needed:
                raise BackendError(f"not enough disk space in {work_dir} to create the "
                                   f"{'MMS' if mms else 'MS'} (~{needed:.0f} GB needed)")
            remove_sets(work_dir)
            others = [work_dir / f"{pass_names(group)[0]}{target.suffix}" for group in groups[1:]]
            for stale in (path for own in others for path in (own, own.with_suffix(".ms"))):
                if stale.exists():
                    logger.warning("removing existing {}", stale)
                    shutil.rmtree(stale)
            marker = unfinished_marker(work_dir, project_code)
            marker.write_text("\n".join(path.name for path in (target, *others)), encoding="utf-8")
            jobs = [{"target": str(path), "files": group, "scan_gap": scan_gap, "mms": mms}
                    for path, group in zip((target, *others), groups)]
            if together:
                from ..solvers.workers import run_jobs
                logger.info("{}: importing {} correlator passes at the same time", project_code, len(groups))
                run_jobs("vlbipy.backends.casa:write_set_job", [{"work_dir": str(work_dir), **job} for job in jobs],
                         desc="importfitsidi: one measurement set per correlator pass")
            else:
                if len(groups) > 1:
                    logger.info("{}: importing {} correlator passes one after the other ({:.0f} GB free, {:.0f} needed to "
                                "do it at the same time)", project_code, len(groups), available, 4.0 * sum(sizes))
                for job in jobs:
                    self._write_set(Path(job["target"]), job["files"], scan_gap=scan_gap, mms=mms)
            if others:
                record, alone = describe_sets(self._ms_summary(target), {own.name: self._ms_summary(own) for own in others})
                save_record(work_dir, record)
                logger.info("{}: {} correlator passes, one measurement set each: {} ({}), {}", project_code, len(groups),
                            target.name, pass_names(groups[0])[0], ", ".join(own.name for own in others))
                for name, centre in record.items():
                    logger.info("phase centre {} ({:.1f} arcsec from {}) in {}", name, centre["separation_arcsec"],
                                centre["reference"], centre["ms"])
                if alone:
                    warnings.anomaly(f"{project_code}: {', '.join(alone)}: imported, but not calibrated nor imaged (no "
                                     f"source of {target.name} was observed at the same times, or the same sources in "
                                     "another pulsar gate or correlation)")
                lost = [name for name in keep if name in record]
                if lost:
                    warnings.anomaly(f"{project_code}: {', '.join(lost)} declared as calibrator(s), but in the "
                                     "measurement set of another correlator pass: nothing is solved on them (the dask-ms "
                                     "backend can keep them with the target)")
            marker.unlink()
        elif mms:
            logger.info("found existing plain MS {}; partitioning it into a Multi-MS", plain_ms.name)
            self._write_set(target, [], scan_gap=scan_gap, mms=mms)

    def _write_set(self, target: Path, files: list[str], *, scan_gap: int, mms: bool) -> None:
        """Import ``files`` (none: the plain MS is there already) into the (Multi-)MS ``target``."""
        plain_ms = target.with_suffix(".ms")
        if files:
            logger.info("importfitsidi: {} file(s) -> {}", len(files), plain_ms)
            self.backend.tasks.importfitsidi(vis=str(plain_ms), fitsidifile=[str(f) for f in files],
                                             constobsid=True, scanreindexgap_s=float(scan_gap),
                                             specframe="GEO")
        if mms:
            # Flag versions of a previous (deleted) MMS make partition refuse to write.
            for suffix in ("flagversions", "flagmanager"):
                stale_flags = target.with_name(f"{target.name}.{suffix}")
                if stale_flags.exists():
                    shutil.rmtree(stale_flags)
            logger.info("partition: {} -> {} (Multi-MS for parallel I/O)", plain_ms.name, target.name)
            self.backend.tasks.partition(vis=str(plain_ms), outputvis=str(target), createmms=True,
                                         separationaxis="auto", numsubms="auto", flagbackup=False,
                                         datacolumn="all")
            shutil.rmtree(plain_ms)
        self._save_import_flags(target)
        logger.info("created {}", target)

    def _save_import_flags(self, target: Path) -> None:
        """Keep the flags the import itself made (data the correlator gave zero weight): a later reset must be able
        to return to exactly this state. DiFX carries them only in the visibility weights, so nothing else can put
        them back."""
        try:
            self.backend.tasks.flagmanager(vis=str(target), mode="save", versionname=IMPORT_FLAG_VERSION,
                                           comment="flags as imported", merge="replace")
        except RuntimeError as exc:
            logger.warning("could not save the as-imported flags of {} ({})", target.name, exc)

    def import_uvfits(self, project_code: str, uvfits: str, *, delete: bool = False) -> None:
        """Import a UVFITS file into a measurement set, fixing AIPS numeric antenna names."""
        ms = self.backend.ms_path(project_code)
        if ms.exists():
            if not delete:
                logger.info("MS {} already exists; skipping import (use force=True to redo)", ms)
                return
            shutil.rmtree(ms)
        logger.info("importuvfits: {} -> {}", uvfits, ms)
        self.backend.tasks.importuvfits(fitsfile=str(uvfits), vis=str(ms), antnamescheme="new")
        self._fix_antenna_names(ms)

    def adopt_ms(self, project_code: str, ms: str) -> None:
        """Register an already-existing measurement set as this project's MS."""
        ms_path = Path(ms)
        if not ms_path.is_dir():
            raise BackendError(f"measurement set not found: {ms_path}")
        self.backend.register_ms(project_code, ms_path)
        logger.info("adopted existing MS {} for {}", ms_path, project_code)

    #: Whether this backend's importer writes per-channel weights (WEIGHT_SPECTRUM, SIGMA_SPECTRUM), which the
    #: reset then rebuilds; CASA's ``importfitsidi`` does not, so they are removed (:mod:`vlbipy.solvers.reset`).
    IMPORT_WRITES_SPECTRA = False

    def reset_calibration(self, project_code: str, *, unflag: bool = True,
                          backup_flags: bool = True) -> dict:
        """Return an already-imported measurement set to the state of its import.

        Flags only ever accumulate across runs, so without this a re-run inherits every flag a previous attempt
        made and works on a progressively smaller array; and ``applycal`` and the ``statwt`` reweighting leave
        the weights holding that attempt's calibration, which the fringe fit and the bandpass of the next would
        solve with. In order:

        1. the current flags are saved as a version (``backup_flags``), so hand-made flags survive;
        2. a virtual model (CASA's setjy without a scratch column) is removed (``delmod``);
        3. the flags go back to those of the import (``unflag``: the ``as_imported`` version; data the
           correlator gave zero weight stay flagged), not to no flags at all;
        4. CORRECTED_DATA and MODEL_DATA are removed and the weights rebuilt by the import's rule
           (:func:`vlbipy.solvers.reset.reset_to_import`, on the parts of a Multi-MS in parallel).

        Parameters
        ----------
        project_code : str
            Project code.
        unflag : bool
            Put the flags back to the import's (``[import].unflag_existing``).
        backup_flags : bool
            Save a ``flagmanager`` version first (``[import].backup_flags``), so
            hand-made flags survive as a restorable version.

        Returns
        -------
        dict
            ``flagged_before`` / ``flagged_after`` fractions, ``backup`` and the ``reset`` report.
        """
        from ..solvers.clearcal import has_virtual_model
        from ..solvers.reset import reset_to_import
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found")
        before = self.backend.flag.flagged_fraction(project_code)
        backup = ""
        if unflag and backup_flags:
            backup = f"{project_code}_before_reset"
            try:
                self.backend.tasks.flagmanager(vis=str(ms), mode="delete", versionname=backup)
            except RuntimeError:
                pass  # no previous backup of this name; nothing to replace
            self.backend.tasks.flagmanager(vis=str(ms), mode="save", versionname=backup)
            logger.info("saved current flags as version {!r} before resetting", backup)
        if has_virtual_model(ms):
            logger.info("{} holds a virtual model: removing it (delmod)", ms.name)
            self.backend.tasks.delmod(vis=str(ms), otf=True, scr=False)
        zero_from = "data"                  # without the import's flags, the samples without data get weight 0
        if unflag:
            imported = ms.with_name(f"{ms.name}.flagversions") / f"flags.{IMPORT_FLAG_VERSION}"
            try:
                if imported.exists():
                    # Back to the flags of the import (zero-weight data), not to no flags at all.
                    self.backend.tasks.flagmanager(vis=str(ms), mode="restore", versionname=IMPORT_FLAG_VERSION)
                    zero_from = "flag"
                else:
                    logger.warning("{} has no saved as-imported flags (imported by an older version): clearing "
                                   "every flag, including those of data the correlator gave zero weight; "
                                   "re-import to recover them", ms.name)
                    self.backend.tasks.flagdata(vis=str(ms), mode="unflag", flagbackup=False)
            except RuntimeError as exc:
                raise BackendError(f"{project_code}: unflag failed: {exc}") from exc
        try:
            report = reset_to_import(ms, spectra=self.IMPORT_WRITES_SPECTRA, zero_from=zero_from)
        except Exception as exc:  # noqa: BLE001 - reported as the reset's failure
            raise BackendError(f"{project_code}: could not reset the columns and weights of {ms.name}: {exc}") from exc
        after = self.backend.flag.flagged_fraction(project_code)
        logger.info("reset {}: flagged {:.1%} -> {:.1%}; calibration columns removed, weights of the import{}",
                    ms.name, before, after, f" (previous flags kept as {backup!r})" if backup else "")
        return {"flagged_before": before, "flagged_after": after, "backup": backup, "reset": report}

    def _fix_antenna_names(self, ms: Path) -> None:
        """Restore antenna names from the STATION column when AIPS left numbers in NAME."""
        table = self.backend.tools.table()
        if not table.open(str(ms / "ANTENNA"), nomodify=False):
            raise BackendError(f"could not open {ms}/ANTENNA")
        try:
            names = table.getcol("NAME")
            if len(names) and str(names[0]).isnumeric():
                table.putcol("NAME", list(table.getcol("STATION")))
                logger.info("restored antenna names from STATION column in {}", ms)
        finally:
            table.close()

    # -- metadata --
    def get_metadata(self, project_code: str, source_names: list[str], observatory: str) -> ObsMetadata:
        """The observation metadata of :meth:`_read_metadata`, read once per state of the measurement set.

        Every step that needs the metadata asks for it again, and one msmetadata session on an LBA
        Multi-MS takes 1.5 s. The metadata only describe the structure of the set (rows, scans,
        subtables), which flagging and calibration leave alone; so the cache is keyed by the size and
        modification time of every ``table.dat`` in it, which change when rows or subtables do. Each call
        gets its own copy: callers attach results to the metadata.
        """
        ms = Path(self.backend.ms_path(project_code))
        try:
            signature = _structure_signature(ms)
        except OSError:
            signature = None
        key = (str(ms.absolute()), tuple(source_names or ()), str(observatory))
        cached = _METADATA_CACHE.get(key)
        if signature and cached is not None and cached[0] == signature:
            return copy.deepcopy(cached[1])
        metadata = self._read_metadata(project_code, source_names, observatory)
        if signature:
            _METADATA_CACHE[key] = (signature, copy.deepcopy(metadata))
        return metadata

    def _read_metadata(self, project_code: str, source_names: list[str], observatory: str) -> ObsMetadata:
        """Read the full observation metadata from the measurement set (:meth:`_ms_summary` and ANTENNA).

        Reads antennas (position, diameter, mount, scan count), scans (source,
        participating antennas, subbands, integration time), the frequency setup
        and the sources that actually have data. Array geometry (baseline lengths,
        resolution) is derived from this by :class:`~vlbipy.models.ObsMetadata`.
        """
        ms = self.backend.ms_path(project_code)
        summary = self._ms_summary(ms)
        antenna_names = summary["antenna_names"]
        telescope = summary["telescopes"][0] if summary["telescopes"] else ""
        # DiFX labels every array it correlates "VLBA", so an LBA dataset saying so is expected.
        expected = {observatory.upper()} | _TELESCOPE_ALIASES.get(observatory.upper(), set())
        if telescope and observatory and telescope.upper() not in expected:
            logger.warning("observatory mismatch: config says {} but the MS says {}",
                           observatory, telescope)

        field_names = summary["field_names"]
        source_coords: dict[str, tuple[float, float]] = {}
        for name, (ra, dec) in zip(field_names, summary["phase_dirs"]):
            source_coords[name] = (float(ra) * (180.0 / math.pi) % 360.0, float(dec) * (180.0 / math.pi))

        t_start, t_end = summary["time_range"]
        obs_date = (dt.datetime(1858, 11, 17) + dt.timedelta(seconds=t_start)).date()

        chan_freq = summary["chan_freq"]
        n_spw = len(chan_freq)
        freq = FreqSetup(ref_freq=float((np.mean(chan_freq[0]) + np.mean(chan_freq[-1])) / 2.0),
                         total_bandwidth=float(np.sum(summary["bandwidths"])),
                         n_subbands=n_spw, n_channels=len(chan_freq[0]),
                         channel_width=float(abs(summary["chan_width"][0][0])),
                         polarizations=[Stokes(int(c)) for c in summary["corr_types"] if 0 <= int(c) <= 12],
                         channel_freqs=[[float(f) for f in freqs] for freqs in chan_freq])

        scans: list[Scan] = []
        observed: set[str] = set()
        observed_fields: set[int] = set()
        scan_counts: dict[str, int] = {}
        for scan_number in sorted(summary["scans"]):
            entry = summary["scans"][scan_number]
            scan_fields, times = entry["fields"], entry["times"]
            observed_fields.update(int(f) for f in scan_fields)
            ants = [antenna_names[a] for a in entry["antennas"]]
            observed.update(ants)
            for ant in ants:
                scan_counts[ant] = scan_counts.get(ant, 0) + 1
            scans.append(Scan(scan_number=int(scan_number),
                              source=field_names[int(scan_fields[0])] if len(scan_fields) else "",
                              time_start=float(times.min()) if len(times) else 0.0,
                              time_end=float(times.max()) if len(times) else 0.0,
                              antennas=ants, integration_time=float(entry["exposure"]),
                              subbands=tuple(int(s) for s in entry["spws"])))

        # The FIELD table lists every scheduled source; keep only those with actual data.
        source_ids = {field_names[i]: i for i in sorted(observed_fields) if i < len(field_names)}
        source_names = list(source_ids)
        source_coords = {name: source_coords[name] for name in source_names if name in source_coords}
        if len(source_names) < len(field_names):
            logger.info("FIELD table lists {} sources but only {} have data; keeping those",
                        len(field_names), len(source_names))

        antennas = self._read_antenna_table(ms, antenna_names, observed, scan_counts)
        meta = ObsMetadata(project_code=project_code, obs_date=obs_date, time_range=(t_start, t_end),
                           antennas=antennas, scans=scans, freq_setup=freq,
                           source_names=source_names, source_coords=source_coords,
                           source_ids=source_ids)
        logger.info("metadata from {}: {} antennas ({} observed), {} scans, {} sources, {:.3f} GHz",
                    ms.name, len(antennas), len(observed), len(scans), len(source_names),
                    freq.freq_ghz)
        logger.info("array: longest baseline {:.0f} km -> resolution ~{:.2f} mas; "
                    "shortest {:.0f} km -> largest scale ~{:.1f} mas",
                    meta.max_baseline / 1e3, meta.resolution_mas,
                    meta.min_baseline / 1e3, meta.largest_angular_scale_mas)
        return meta

    def _ms_summary(self, ms: Path) -> dict:
        """The quantities :meth:`_read_metadata` needs, in the layout of
        :func:`vlbipy.solvers.ms_metadata.ms_summary`, from one msmd session (engine hook: the dask-ms backend
        reads them natively)."""
        msmd = self.backend.tools.msmetadata()
        if not msmd.open(str(ms)):
            raise BackendError(f"could not open MS {ms}")
        try:
            field_names = [str(name) for name in msmd.fieldnames()]
            phase_dirs = []
            for index in range(len(field_names)):
                center = msmd.phasecenter(index)
                to_rad = 1.0 if center["m0"].get("unit", "rad") == "rad" else math.pi / 180.0
                phase_dirs.append((float(center["m0"]["value"]) * to_rad, float(center["m1"]["value"]) * to_rad))
            timerange = msmd.timerangeforobs(0)
            spws = range(int(msmd.nspw()))
            bandwidths = msmd.bandwidths()
            scans = {int(number): {"fields": np.asarray(msmd.fieldsforscan(number), dtype=int),
                                   "times": np.asarray(msmd.timesforscan(number), dtype=float),
                                   "antennas": np.asarray(msmd.antennasforscan(number), dtype=int),
                                   "spws": np.asarray(msmd.spwsforscan(number), dtype=int),
                                   "exposure": self._exposure_time(msmd, number)}
                     for number in msmd.scannumbers()}
            return {"antenna_names": [str(name) for name in msmd.antennanames()],
                    "telescopes": [str(name) for name in msmd.observatorynames()],
                    "field_names": field_names, "phase_dirs": np.asarray(phase_dirs, dtype=float).reshape(-1, 2),
                    "time_range": tuple(float(timerange[end]["m0"]["value"]) * 86400.0 for end in ("begin", "end")),
                    "chan_freq": [np.asarray(msmd.chanfreqs(spw), dtype=float) for spw in spws],
                    "chan_width": [np.asarray(msmd.chanwidths(spw), dtype=float) for spw in spws],
                    "bandwidths": (np.asarray(bandwidths, dtype=float) if hasattr(bandwidths, "__len__")
                                   else np.full(len(spws), float(bandwidths))),
                    "corr_types": [int(code) for code in msmd.corrtypesforpol(0)], "scans": scans}
        finally:
            msmd.close()

    def _exposure_time(self, msmd, scan_number: int) -> float:
        """Return the correlator integration time of a scan in seconds (0.0 if unavailable)."""
        try:
            return float(msmd.exposuretime(scan=int(scan_number), spwid=0)["value"])
        except (RuntimeError, KeyError, TypeError, IndexError):
            return 0.0

    def _read_antenna_table(self, ms: Path, antenna_names: list[str], observed: set[str],
                            scan_counts: dict[str, int]) -> dict[str, Antenna]:
        """Read positions/diameters/mounts from the ANTENNA subtable into Antenna objects."""
        antennas: dict[str, Antenna] = {}
        table = self.backend.tools.table()
        stations, positions, diameters, mounts = [], [], [], []
        if table.open(str(ms / "ANTENNA")):
            try:
                stations = list(table.getcol("STATION"))
                positions = table.getcol("POSITION").T  # casatools returns (3, n)
                diameters = list(table.getcol("DISH_DIAMETER"))
                mounts = list(table.getcol("MOUNT"))
            finally:
                table.close()
        for i, name in enumerate(antenna_names):
            antennas[name] = Antenna(
                name=name, fullname=str(stations[i]) if i < len(stations) else "",
                diameter=float(diameters[i]) if i < len(diameters) else 0.0,
                position=tuple(float(v) for v in positions[i]) if i < len(positions) else (0.0, 0.0, 0.0),
                observed=name in observed, mount=str(mounts[i]) if i < len(mounts) else "",
                n_scans=scan_counts.get(name, 0))
        return antennas

    def get_subband_participation(self, project_code: str,
                                  antenna_names: list[str]) -> dict[str, tuple[int, ...]]:
        """Return ``{antenna: (subbands with observable data, ...)}`` via one TaQL pass.

        Heterogeneous arrays record different subband subsets per antenna. This
        reads the FLAG and DATA columns, so it is the expensive part of
        inspection and is deliberately kept out of :meth:`get_metadata`.

        A subband only counts when it has *unflagged and recorded* data
        (``DATA != 0``), not merely unflagged rows: an antenna that never
        correlated a subband still has rows there (zero-filled), and after an
        unflag (``data.reset_calibration(unflag=True)``, e.g. a ``--scratch``
        re-run) those rows are indistinguishable from real data by FLAG alone.
        Counting them as "participation" would let an antenna that structurally
        never recorded a subband look like it took part in it.
        """
        ms = self.backend.ms_path(project_code)
        logger.info("inspecting subband participation ({} antennas; reads the FLAG/DATA columns)",
                    len(antenna_names))
        participation: dict[str, set[int]] = {name: set() for name in antenna_names}
        table = self.backend.tools.table()
        if not table.open(str(ms)):
            raise BackendError(f"could not open MS {ms}")
        try:
            # An MS stores each baseline once, with ANTENNA1 < ANTENNA2, so an antenna's data
            # is split across both columns: query each in turn or the highest-numbered
            # antennas look empty.
            for column in ("ANTENNA1", "ANTENNA2"):
                query = (f"SELECT {column}, DATA_DESC_ID, gntrue(!FLAG && DATA != 0) AS NVALID "
                         f"FROM {ms} WHERE ANTENNA1 != ANTENNA2 GROUPBY {column}, DATA_DESC_ID")
                try:
                    result = table.taql(query)
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: subband participation query failed: "
                                       f"{exc}") from exc
                # A GROUPBY result is a calculated table: getcol() raises "Unknown casa
                # DataType", so read it cell by cell. One row per (antenna, subband).
                try:
                    for i in range(result.nrows()):
                        antenna_id = int(result.getcell(column, i))
                        if int(result.getcell("NVALID", i)) <= 0 or antenna_id >= len(antenna_names):
                            continue
                        participation[antenna_names[antenna_id]].add(
                            int(result.getcell("DATA_DESC_ID", i)))
                finally:
                    result.close()
        finally:
            table.close()
        result_map = {name: tuple(sorted(spws)) for name, spws in participation.items()}
        for name, spws in result_map.items():
            if not spws:
                logger.warning("antenna {} has no observable data in any subband", name)
        return result_map

    def read_spectrum(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                      refant: str = "", column: str = "corrected", all_pols: bool = False,
                      metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Read time-averaged visibility spectra on baselines to the reference antenna.

        Vector-averages every baseline over time within the selection, one
        subband at a time so a whole scan never has to sit in memory at once.
        Vector (not scalar) averaging is the point: it keeps the phase, so a
        residual delay shows as a slope across the band instead of averaging away.

        Parameters
        ----------
        field : str
            Field selection (comma-separated names; empty = all).
        scans : list, optional
            Scan numbers to average over (default: all scans on ``field``).
        refant : str
            Reference antenna; only baselines including it are returned.
        column : str
            ``"corrected"`` (post-applycal) or ``"data"`` (raw).
        model : list, optional
            Components of a model (:mod:`vlbipy.solvers.skymodel`) to average alongside, under the
            same flags.

        Returns
        -------
        dict
            ``antennas`` (the other end of each baseline), ``spectra``
            (``{antenna: complex array (n_spw, n_chan, n_pol)}``), ``refant``,
            ``n_spw``, ``n_channels``, ``polarizations``; ``model_spectra`` likewise for ``model``
            (empty without one).
        """
        from ..solvers.skymodel import usable
        model = usable(model)
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        refant = refant or self.backend.calibrate.refant_chain(meta, "").split(",")[0]
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} is not in the array")
        refant_id = antenna_names.index(refant)
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        column_name = {"corrected": "corrected_data", "data": "data", "model": "model_data"}[column]
        if all_pols:
            # Full Stokes is only meaningful on the raw data, where the cross-hands
            # still carry the instrumental polarization signature.
            pol_indices = list(range(len(meta.freq_setup.polarizations)))
            pol_labels = [p.name for p in meta.freq_setup.polarizations]
        else:
            pol_indices, pol_labels = parallel_hand_indices(meta)

        accumulated: dict[int, np.ndarray] = {}
        counts: dict[int, np.ndarray] = {}
        model_accumulated: dict[int, np.ndarray] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw in range(n_spw):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=field, baseline=f"{refant}&*", scans=scans)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for this selection
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2"]
                                             + (["uvw"] if model else []))
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read the {column} column "
                                       f"(has applycal run?): {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                # Zero-filled rows (a subband an antenna never recorded) count as flagged.
                flags = np.asarray(record["flag"], dtype=bool) | (np.asarray(values) == 0)
                predicted = _model_cube(model, record, np.asarray(meta.freq_setup.frequencies_ghz(spw)) * 1e9,
                                        values.shape)
                values = np.where(flags, np.nan, values)          # (npol, nchan, nrow)
                # Cross-hands carry no useful phase on an unpolarized calibrator and
                # would dominate the plot with noise; keep the parallel hands only.
                values = values[pol_indices, :, :]
                if predicted is not None:
                    predicted = np.where(flags, np.nan, predicted)[pol_indices, :, :]
                ant1 = np.asarray(record["antenna1"])
                ant2 = np.asarray(record["antenna2"])
                other = np.where(ant1 == refant_id, ant2, ant1)
                for antenna_id in np.unique(other):
                    if int(antenna_id) == refant_id:
                        continue                                   # autocorrelation
                    rows = other == antenna_id
                    chunk = values[:, :, rows]
                    with np.errstate(invalid="ignore"):
                        summed = np.nansum(chunk, axis=2).T        # -> (nchan, npol)
                        valid = np.sum(np.isfinite(chunk), axis=2).T
                    key = int(antenna_id)
                    if key not in accumulated:
                        accumulated[key] = np.zeros((n_spw, n_chan, summed.shape[1]), dtype=complex)
                        counts[key] = np.zeros((n_spw, n_chan, summed.shape[1]), dtype=float)
                    accumulated[key][spw, :summed.shape[0]] += summed
                    counts[key][spw, :valid.shape[0]] += valid
                    if predicted is not None:
                        model_sum = np.nansum(predicted[:, :, rows], axis=2).T
                        model_accumulated.setdefault(key, np.zeros(accumulated[key].shape, dtype=complex))
                        model_accumulated[key][spw, :model_sum.shape[0]] += model_sum
        finally:
            ms_tool.close()

        spectra, model_spectra = {}, {}
        for antenna_id, total in accumulated.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                spectra[antenna_names[antenna_id]] = np.where(counts[antenna_id] > 0,
                                                              total / counts[antenna_id], np.nan)
                if antenna_id in model_accumulated:     # the model is flagged like the data: same counts
                    model_spectra[antenna_names[antenna_id]] = np.where(
                        counts[antenna_id] > 0, model_accumulated[antenna_id] / counts[antenna_id], np.nan)
        logger.info("read_spectrum: {} baseline(s) to {} from the {} column ({} x {} channels)",
                    len(spectra), refant, column, n_spw, n_chan)
        return {"antennas": sorted(spectra), "spectra": spectra, "refant": refant,
                "n_spw": n_spw, "n_channels": n_chan, "polarizations": pol_labels,
                "frequencies_ghz": [meta.freq_setup.frequencies_ghz(s) for s in range(n_spw)],
                "column": column, "field": field, "scans": list(scans or []), "model_spectra": model_spectra}

    def read_dynamic_spectra(self, project_code: str, *, field: str = "",
                             column: str = "corrected", max_time_bins: int = 200,
                             stokes_i: bool = True,
                             metadata: Optional[ObsMetadata] = None) -> dict:
        """Read a time x frequency array for every antenna pair.

        Reads one subband at a time and bins in time on the fly, so a whole
        observation never sits in memory: at full resolution every baseline of a
        long phase-calibrator track would be gigabytes, while the binned result
        is a few tens of megabytes and shows the same structure.

        Parameters
        ----------
        field : str
            Field to read (normally the phase calibrator).
        column : str
            ``"corrected"`` (post-applycal) or ``"data"``.
        max_time_bins : int
            Time resolution of the output grid.
        stokes_i : bool
            Average the parallel hands into Stokes I; otherwise keep them separate.

        Returns
        -------
        dict
            ``baselines`` (``{(a, b): complex array (n_time, n_freq)}``),
            ``antennas``, ``times`` (MJD seconds, bin centres), ``frequencies_ghz``.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        wanted = [f for f in field.split(",") if f]
        scans = [s for s in meta.scans if not wanted or s.source in wanted]
        if not scans:
            raise BackendError(f"{project_code}: no scans on {field!r}")
        t_start = min(s.time_start for s in scans)
        t_end = max(s.time_end for s in scans)
        n_time = max(1, int(max_time_bins))
        edges = np.linspace(t_start, t_end, n_time + 1)
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        n_freq = n_spw * n_chan
        pol_indices, pol_labels = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        antenna_names = list(meta.antennas)

        sums: dict[tuple[str, str], np.ndarray] = {}
        counts: dict[tuple[str, str], np.ndarray] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw, scan_chunk in ((spw, chunk) for spw in range(n_spw)
                                    for chunk in _scan_chunks(scans)):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=",".join(wanted), scans=scan_chunk)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for these scans
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2", "time"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                ms_tool.reset()
                values = record.pop(column_name, None)
                if values is None or not values.size:
                    continue
                flags = np.asarray(record.pop("flag"), dtype=bool) | (np.asarray(values) == 0)   # zeros: not recorded
                values = np.where(flags[pol_indices, :, :], np.nan, values[pol_indices, :, :])
                del flags
                if stokes_i:                       # I = (RR + LL) / 2
                    values = np.nanmean(values, axis=0, keepdims=True)
                ant1 = np.asarray(record["antenna1"])
                ant2 = np.asarray(record["antenna2"])
                bins = np.clip(np.digitize(np.asarray(record["time"]), edges) - 1, 0, n_time - 1)
                pairs = np.stack([np.minimum(ant1, ant2), np.maximum(ant1, ant2)], axis=1)
                for pair in np.unique(pairs, axis=0):
                    a, b = int(pair[0]), int(pair[1])
                    if a == b or a >= len(antenna_names) or b >= len(antenna_names):
                        continue
                    rows = (pairs[:, 0] == a) & (pairs[:, 1] == b)
                    key = (antenna_names[a], antenna_names[b])
                    if key not in sums:
                        sums[key] = np.zeros((n_time, n_freq), dtype=complex)
                        counts[key] = np.zeros((n_time, n_freq), dtype=float)
                    chunk = values[0, :, rows]          # -> (n_rows, n_chan)
                    slot = slice(spw * n_chan, spw * n_chan + chunk.shape[1])
                    # Accumulate per time bin: the rows of a bin are averaged together.
                    for bin_index in np.unique(bins[rows]):
                        in_bin = bins[rows] == bin_index
                        block = chunk[in_bin]
                        ok = np.isfinite(block)
                        sums[key][bin_index, slot] += np.where(ok, block, 0.0).sum(axis=0)
                        counts[key][bin_index, slot] += ok.sum(axis=0)
        finally:
            ms_tool.close()

        spectra = {}
        for key, total in sums.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                spectra[key] = np.where(counts[key] > 0, total / np.maximum(counts[key], 1), np.nan)
        centres = (edges[:-1] + edges[1:]) / 2.0
        present = sorted({name for pair in spectra for name in pair},
                         key=lambda n: antenna_names.index(n))
        logger.info("read_dynamic_spectra: {} baseline(s) over {} time bins x {} channels ({})",
                    len(spectra), n_time, n_freq, "Stokes I" if stokes_i else ",".join(pol_labels))
        return {"baselines": spectra, "counts": counts, "antennas": present, "times": centres.tolist(),
                "frequencies_ghz": meta.freq_setup.frequencies_ghz(), "field": field,
                "column": column, "stokes_i": stokes_i}

    def read_baseline_timeline(self, project_code: str, *, field: str, column: str = "corrected",
                               delay_search: bool = False, scans: Optional[list] = None,
                               metadata: Optional[ObsMetadata] = None) -> dict:
        """Read one amplitude per baseline and integration, averaged over the whole band.

        Each visibility is vector-averaged over its channels and parallel hands and
        then over the subbands, so on calibrated data of a bright source every
        baseline gets its best signal-to-noise at the native time resolution - what
        is needed to see an antenna arrive on source a few seconds late. Read a few
        scans of one subband at a time, like the other whole-field readers.

        Before the fringe fit the phase still winds across each subband (the delay
        is not removed yet) and a plain channel average would wash the signal out.
        ``delay_search`` takes, per visibility and hand, the peak of the Fourier
        transform over the channels instead (:func:`_delay_peak_amplitude`): the
        fringe amplitude at whatever delay the data has. Hands and subbands are
        then averaged as amplitudes.

        Parameters
        ----------
        field : str
            One field (a bright calibrator).
        column : str
            ``"corrected"`` (post-applycal) or ``"data"``.
        delay_search : bool
            Use the delay-searched amplitude; for data that is not fringe-fitted yet.
        scans : list of int, optional
            Read only these scans of the field (default: all of them).

        Returns
        -------
        dict
            ``antennas`` (every antenna name, the axis order), ``times`` (MJD seconds),
            ``scans`` (scan number per time), ``amplitude``
            (``(n_antenna, n_antenna, n_time)``, symmetric, ``nan`` where flagged) and
            ``integration`` (seconds).
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        wanted = {int(number) for number in scans} if scans else None
        scans = [s for s in meta.scans if s.source == field and (wanted is None or s.scan_number in wanted)]
        if not scans:
            raise BackendError(f"{project_code}: no scans on {field!r}")
        pol_indices, _ = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        antenna_names = list(meta.antennas)
        pieces: list[tuple] = []
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw, scan_chunk in ((spw, chunk) for spw in range(meta.freq_setup.n_subbands)
                                    for chunk in _scan_chunks(scans)):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=field, scans=scan_chunk)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for these scans
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2", "time", "scan_number"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                ms_tool.reset()
                values = record.pop(column_name, None)
                if values is None or not values.size:
                    continue
                good = ~np.asarray(record.pop("flag"), dtype=bool)[pol_indices, :, :] & (values[pol_indices, :, :] != 0)
                count = good.sum(axis=(0, 1))
                if delay_search:
                    row_values = _delay_peak_amplitude(values[pol_indices, :, :], good)
                else:
                    row_values = np.where(good, values[pol_indices, :, :], 0.0).sum(axis=(0, 1)) / np.maximum(count, 1)
                del values, good
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                keep = (count > 0) & (ant1 != ant2)
                pieces.append((ant1[keep], ant2[keep], np.asarray(record["time"], dtype=float)[keep],
                               np.asarray(record["scan_number"])[keep], row_values[keep]))
        finally:
            ms_tool.close()
        if not pieces:
            raise BackendError(f"{project_code}: no unflagged {column} data on {field!r}")
        ant1, ant2, row_time, row_scan, row_value = (np.concatenate([p[k] for p in pieces]) for k in range(5))
        if not row_time.size:       # rows were read, but every one of them is fully flagged
            raise BackendError(f"{project_code}: no unflagged {column} data on {field!r}")
        times = np.unique(row_time)
        index = np.searchsorted(times, row_time)
        n_antenna = len(antenna_names)
        inside = (ant1 < n_antenna) & (ant2 < n_antenna)
        low, high = np.minimum(ant1, ant2)[inside], np.maximum(ant1, ant2)[inside]
        sums = np.zeros((n_antenna, n_antenna, times.size), dtype=complex)
        counts = np.zeros((n_antenna, n_antenna, times.size))
        np.add.at(sums, (low, high, index[inside]), row_value[inside])       # one vote per subband
        np.add.at(counts, (low, high, index[inside]), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            amplitude = np.where(counts > 0, np.abs(sums) / np.maximum(counts, 1.0), np.nan)
        amplitude = np.fmax(amplitude, np.transpose(amplitude, (1, 0, 2)))
        scan_of_time = np.zeros(times.size, dtype=int)
        scan_of_time[index] = row_scan
        steps = np.diff(times)
        integration = float(np.min(steps[steps > 0])) if (steps > 0).any() else 0.0
        logger.info("read_baseline_timeline: {} on {}: {} integration(s) of {:.1f} s in {} scan(s)", column, field,
                    times.size, integration, np.unique(scan_of_time).size)
        return {"antennas": antenna_names, "times": times, "scans": scan_of_time, "amplitude": amplitude,
                "integration": integration, "field": field, "column": column}

    def read_timeseries(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                        refant: str = "", column: str = "corrected", max_time_bins: int = 300,
                        metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Read amplitude/phase vs time per baseline, averaged over frequency.

        The time companion to :meth:`read_spectrum`: same baselines to the
        reference antenna, but collapsed along frequency instead of time, and
        keeping the polarizations separate. Vector-averaged over channels, so a
        residual delay reduces the amplitude rather than being hidden.

        Parameters
        ----------
        field : str
            Field selection (empty = all).
        refant : str
            Reference antenna; only baselines including it are returned.
        max_time_bins : int
            Number of time bins spanning the selection.
        model : list, optional
            Components of a model (:mod:`vlbipy.solvers.skymodel`) to average alongside, under the
            same flags.

        Returns
        -------
        dict
            ``baselines`` (``{name: complex array (n_time, n_pol)}``), ``times``
            (MJD seconds), ``polarizations``, ``refant``; ``model_baselines`` likewise for ``model`` (empty
            without one).
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        refant = refant or self.backend.calibrate.refant_chain(meta, "").split(",")[0]
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} is not in the array")
        refant_id = antenna_names.index(refant)
        wanted = [f for f in field.split(",") if f]
        wanted_scans = {int(number) for number in (scans or [])}
        selected_scans = [s for s in meta.scans
                          if (not wanted or s.source in wanted)
                          and (not wanted_scans or s.scan_number in wanted_scans)]
        if not selected_scans:
            raise BackendError(f"{project_code}: no scans matching field={field!r}, scans={scans or 'all'}")
        # Bin *within* scans. A global time grid puts a bin across each scan boundary,
        # and vector-averaging over the minutes-long gap there collapses the amplitude —
        # which draws a dip at both ends of every scan that is an artefact of the binning,
        # not a property of the data.
        span = max(s.time_end for s in selected_scans) - min(s.time_start for s in selected_scans)
        bin_width = max(span / max(int(max_time_bins), 1), 1.0)
        edges: list[float] = []
        for scan in sorted(selected_scans, key=lambda s: s.time_start):
            n_scan_bins = max(1, int(np.ceil(scan.duration_sec / bin_width)))
            edges.extend(np.linspace(scan.time_start, scan.time_end, n_scan_bins + 1)[:-1])
            edges.append(scan.time_end)
        edges = np.asarray(edges, dtype=float)
        n_time = len(edges) - 1
        pol_indices, pol_labels = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        from ..solvers.skymodel import usable
        model = usable(model)

        sums: dict[str, np.ndarray] = {}
        counts: dict[str, np.ndarray] = {}
        model_sums: dict[str, np.ndarray] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw in range(meta.freq_setup.n_subbands):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=",".join(wanted), baseline=f"{refant}&*",
                                   scans=sorted(wanted_scans))
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for this selection
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2", "time"]
                                             + (["uvw"] if model else []))
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                flags = np.asarray(record["flag"], dtype=bool) | (np.asarray(values) == 0)   # zeros: not recorded
                predicted = _model_cube(model, record, np.asarray(meta.freq_setup.frequencies_ghz(spw)) * 1e9,
                                        values.shape)
                if predicted is not None:
                    predicted = np.where(flags, np.nan, predicted)[pol_indices, :, :]
                values = np.where(flags, np.nan, values)[pol_indices, :, :]
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                other = np.where(ant1 == refant_id, ant2, ant1)
                bins = np.clip(np.digitize(np.asarray(record["time"]), edges) - 1, 0, n_time - 1)
                for antenna_id in np.unique(other):
                    if int(antenna_id) == refant_id or int(antenna_id) >= len(antenna_names):
                        continue
                    rows = other == antenna_id
                    name = f"{refant}-{antenna_names[int(antenna_id)]}"
                    if name not in sums:
                        sums[name] = np.zeros((n_time, len(pol_indices)), dtype=complex)
                        counts[name] = np.zeros((n_time, len(pol_indices)), dtype=float)
                    chunk = values[:, :, rows]                       # (n_pol, n_chan, n_rows)
                    model_chunk = predicted[:, :, rows] if predicted is not None else None
                    for bin_index in np.unique(bins[rows]):
                        in_bin = bins[rows] == bin_index
                        block = chunk[:, :, in_bin]
                        ok = np.isfinite(block)
                        sums[name][bin_index] += np.where(ok, block, 0.0).sum(axis=(1, 2))
                        counts[name][bin_index] += ok.sum(axis=(1, 2))
                        if model_chunk is not None:
                            model_sums.setdefault(name, np.zeros(sums[name].shape, dtype=complex))
                            model_sums[name][bin_index] += np.nansum(model_chunk[:, :, in_bin], axis=(1, 2))
        finally:
            ms_tool.close()

        baselines, model_baselines = {}, {}
        for name, total in sums.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                baselines[name] = np.where(counts[name] > 0, total / np.maximum(counts[name], 1),
                                           np.nan)
                if name in model_sums:                 # the model is flagged like the data: same counts
                    model_baselines[name] = np.where(counts[name] > 0, model_sums[name] / np.maximum(counts[name], 1),
                                                     np.nan)
        centres = (edges[:-1] + edges[1:]) / 2.0
        logger.info("read_timeseries: {} baseline(s) to {} over {} time bins",
                    len(baselines), refant, n_time)
        return {"baselines": dict(sorted(baselines.items())), "times": centres.tolist(),
                "polarizations": pol_labels, "refant": refant, "field": field, "column": column,
                "model_baselines": model_baselines}

    def _time_evolution_rows(self, project_code: str, meta: ObsMetadata, scans: list, refant: str,
                             refant_id: int, subband: int, first: int, last: int, column_name: str,
                             pol_indices: list[int]) -> tuple:
        """Channel-averaged rows of every baseline to ``refant`` in one subband (see :meth:`read_time_evolution`).

        Returns
        -------
        tuple
            ``(other antenna id, time, scan, vis (n_row, n_hand) complex64)``, the reference antenna leading.
        """
        pieces: list[tuple] = []
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code)), nomodify=True):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for scan_chunk in _scan_chunks(scans):
                ms_tool.selectinit(datadescid=subband)
                if not ms_tool.selectchannel(last - first + 1, first, 1, 1):
                    raise BackendError(f"{project_code}: could not select channels {first}-{last} of "
                                       f"subband {subband}")
                try:
                    select_ms_rows(ms_tool, baseline=f"{refant}&*", scans=scan_chunk)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded on these baselines in these scans
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2", "time", "scan_number"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column_name}: {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                averaged = average_recorded_channels(values, record["flag"], pol_indices)     # (n_row, n_hand)
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                # A row is stored once, lower antenna first: turn it so the reference antenna leads.
                averaged = np.where((ant2 == refant_id)[:, np.newaxis], np.conj(averaged), averaged)
                keep = np.isfinite(averaged).any(axis=1) & (ant1 != ant2)
                pieces.append((np.where(ant1 == refant_id, ant2, ant1)[keep],
                               np.asarray(record["time"], dtype=float)[keep],
                               np.asarray(record["scan_number"])[keep], averaged[keep]))
        finally:
            ms_tool.close()

        if pieces:
            return tuple(np.concatenate([piece[k] for piece in pieces]) for k in range(4))
        return (np.zeros(0, dtype=int), np.zeros(0), np.zeros(0, dtype=int),
                np.zeros((0, len(pol_indices)), dtype=np.complex64))

    def read_time_evolution(self, project_code: str, *, refant: str, subband: int, column: str = "data",
                            channel_fraction: float = TIME_EVOLUTION_CHANNEL_FRACTION,
                            metadata: Optional[ObsMetadata] = None, **kwargs) -> dict:
        """Read every baseline to ``refant`` in one subband over the whole observation, per integration.

        The whole-observation companion of :meth:`read_timeseries`, for the "time evolution" figures of
        the report: every source, nothing averaged in time, and only the central ``channel_fraction`` of
        the subband averaged in frequency (a vector average, :func:`average_recorded_channels`). Before
        the fringe fit a residual delay winds the phase across the band and a residual rate winds it in
        time, so a narrow central window at the native integration time is what keeps a detection
        coherent.

        Only the central channels of the baselines to ``refant`` are loaded, a few scans at a time
        (:func:`_scan_chunks`), so a long observation never sits in memory; the measurement set is opened
        read-only. A visibility is conjugated where the reference antenna is the second antenna of its
        row, so every baseline reads ``refant - other``.

        Parameters
        ----------
        refant : str
            Reference antenna: only baselines including it are read.
        subband : int
            Subband (spectral window) index.
        column : str
            ``"data"`` (raw) or ``"corrected"``.
        channel_fraction : float
            Fraction of the channels, in the middle of the subband, that is averaged.
        metadata : ObsMetadata, optional
            Reuse already-loaded metadata instead of re-reading the measurement set.

        Returns
        -------
        dict
            As described in :meth:`DataOps.read_time_evolution`, plus ``read_seconds``. ``antennas`` holds
            every other antenna with data, in antenna-table order, including those with nothing to show
            in this subband (their ``notes`` entry says why).
        """
        from time import monotonic

        started = monotonic()
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} is not in the array")
        subband, n_channels = int(subband), meta.freq_setup.n_channels
        if not 0 <= subband < meta.freq_setup.n_subbands:
            raise BackendError(f"{project_code}: subband {subband} does not exist "
                               f"(the data has {meta.freq_setup.n_subbands})")
        refant_id = antenna_names.index(refant)
        first, last = central_channel_range(n_channels, channel_fraction)
        pol_indices, pol_labels = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        scans = [s for s in meta.scans if refant in s.antennas and (not s.subbands or subband in s.subbands)]

        other, row_time, row_scan, row_vis = self._time_evolution_rows(
            project_code, meta, scans, refant, refant_id, subband, first, last, column_name, pol_indices)
        others = [name for name in antenna_names if name != refant and meta.antennas[name].observed]
        baselines: dict[str, dict] = {}
        notes: dict[str, str] = {}
        for name in others:
            rows = np.flatnonzero(other == antenna_names.index(name))
            rows = rows[np.argsort(row_time[rows], kind="stable")]
            baselines[name] = {"times": row_time[rows], "scans": row_scan[rows].astype(np.int32),
                               "vis": row_vis[rows]}
            if not rows.size:
                recorded = meta.antennas[name].subbands
                notes[name] = "subband not recorded" if recorded and subband not in recorded else "no unflagged data"
        window_ghz = meta.freq_setup.frequencies_ghz(subband)[first:last + 1]
        elapsed = monotonic() - started
        with_data = sorted({int(number) for number in np.unique(row_scan)})
        logger.info("read_time_evolution: {} of subband {} (channels {}-{} of {}): {} baseline(s) to {} with data, "
                    "{} sample(s) in {} scan(s), {:.1f} s", column, subband, first, last, n_channels,
                    len(others) - len(notes), refant, row_time.size, len(with_data), elapsed)
        return {"refant": refant, "subband": subband, "column": column, "polarizations": pol_labels,
                "antennas": others, "baselines": baselines, "notes": notes,
                "scan_sources": {int(s.scan_number): s.source for s in meta.scans},
                "sources": list(meta.source_names), "scans_with_data": with_data,
                "channels": [first, last], "n_channels": n_channels,
                "frequency_ghz": float(np.mean(window_ghz)) if len(window_ghz) else meta.freq_setup.freq_ghz,
                "bandwidth_mhz": (last - first + 1) * meta.freq_setup.channel_width / 1e6,
                "time_range": [float(t) for t in meta.time_range], "n_samples": int(row_time.size),
                "read_seconds": elapsed}

    def read_uvdistance(self, project_code: str, *, field: str = "", column: str = "corrected",
                        time_bin: float = 10.0, with_model: bool = False,
                        metadata: Optional[ObsMetadata] = None, model: Optional[list] = None) -> dict:
        """Read visibilities against uv distance, averaged per subband and in time.

        Channels are averaged within each subband and samples within
        ``time_bin`` seconds are averaged per baseline — both vector averages, so
        a residual delay or phase drift reduces the amplitude instead of being
        hidden. Subbands stay separate because each has its own sky frequency,
        and uv distance is measured in wavelengths: the same physical baseline
        sits at a different uv distance in each subband.

        Parameters
        ----------
        field : str
            Field to read (one source).
        column : str
            ``"corrected"`` (post-applycal) or ``"data"``.
        time_bin : float
            Averaging interval in seconds.
        with_model : bool
            Also bin the MODEL_DATA column (same bins, same flags) when the MS has one.
        model : list, optional
            Components of a model (:mod:`vlbipy.solvers.skymodel`) to average alongside, under the
            same flags.

        Returns
        -------
        dict
            ``uvdist_mlambda`` (1-D), ``values`` (``(n_points, n_pol)`` complex),
            ``polarizations``, ``field``, ``column``, ``time_bin`` and, with a model,
            ``model`` (``{"uvdist_mlambda", "values"}``).
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        pol_indices, pol_labels = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        light_speed = 299792458.0
        ms_path = self.backend.ms_path(project_code)
        from ..solvers.skymodel import usable
        model = usable(model)
        with_model = bool(model) or (with_model and self._has_column(ms_path, "MODEL_DATA"))
        columns = [column_name, "flag", "uvw", "time", "antenna1", "antenna2"]
        if with_model and not model:
            columns.append("model_data")

        distances: list[float] = []
        averaged: list[np.ndarray] = []
        model_averaged: list[np.ndarray] = []
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(ms_path)):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            wanted = [f for f in field.split(",") if f]
            chunks = _scan_chunks([s for s in meta.scans if not wanted or s.source in wanted])
            for spw, scan_chunk in ((spw, chunk) for spw in range(meta.freq_setup.n_subbands)
                                    for chunk in chunks):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=field, scans=scan_chunk)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for these scans
                try:
                    record = ms_tool.getdata(columns)
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                flags = np.asarray(record["flag"], dtype=bool) | (np.asarray(values) == 0)   # zeros: not recorded
                per_row = _channel_average(values, flags, pol_indices)          # (nrow, npol)
                predicted = _model_cube(model, record, np.asarray(meta.freq_setup.frequencies_ghz(spw)) * 1e9,
                                        values.shape)
                model_row = (_channel_average(predicted, flags, pol_indices) if predicted is not None
                             else _channel_average(record["model_data"], flags, pol_indices) if with_model else None)
                uvw = np.asarray(record["uvw"])                    # (3, nrow)
                times = np.asarray(record["time"], dtype=float)
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])

                # Group by baseline and time bin; a bin is one averaged point.
                bins = np.floor((times - times.min()) / max(time_bin, 1e-6)).astype(np.int64)
                keys = (ant1.astype(np.int64) << 40) + (ant2.astype(np.int64) << 24) + bins
                order = np.argsort(keys, kind="stable")
                keys_sorted = keys[order]
                starts = np.flatnonzero(np.r_[True, keys_sorted[1:] != keys_sorted[:-1]])
                groups = np.split(order, starts[1:])

                frequency = float(np.mean(meta.freq_setup.channel_freqs[spw])
                                  if meta.freq_setup.channel_freqs else meta.freq_setup.ref_freq)
                for group in groups:
                    if not np.isfinite(per_row[group]).any():
                        continue
                    u, v = uvw[0, group].mean(), uvw[1, group].mean()
                    distances.append(float(np.hypot(u, v) * frequency / light_speed / 1e6))
                    averaged.append(_finite_mean(per_row[group]))
                    if model_row is not None:
                        model_averaged.append(_finite_mean(model_row[group]))
        finally:
            ms_tool.close()

        uvdist = np.asarray(distances, dtype=float)
        empty = np.empty((0, len(pol_indices)), dtype=complex)
        points = np.asarray(averaged) if averaged else empty
        logger.info("read_uvdistance: {} averaged point(s) on {} ({} s bins, per subband{})",
                    uvdist.size, field or "all fields", time_bin, ", with model" if with_model else "")
        result = {"uvdist_mlambda": uvdist, "values": points, "polarizations": pol_labels,
                  "field": field, "column": column, "time_bin": time_bin}
        if with_model:
            result["model"] = {"uvdist_mlambda": uvdist,
                               "values": np.asarray(model_averaged) if model_averaged else empty}
        return result

    def _has_column(self, ms_path: Path, column: str) -> bool:
        """Return True if the main table of ``ms_path`` has ``column``."""
        table = self.backend.tools.table()
        if not table.open(str(ms_path)):
            return False
        try:
            return column in table.colnames()
        finally:
            table.close()

    def read_autocorr_spectrum(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                               column: str = "data", metadata: Optional[ObsMetadata] = None) -> dict:
        """Read the time-averaged autocorrelation amplitude spectrum of every antenna.

        Autocorrelations (``ANTENNA1 == ANTENNA2``) carry each station's own
        bandpass shape and RFI without depending on a fringe, so they are the
        first place to look at the raw data. Amplitudes (scalar average over
        time) of the parallel hands only, one subband at a time.

        Parameters
        ----------
        field : str
            Field selection (comma-separated names; empty = all).
        scans : list, optional
            Scan numbers to average over (default: all scans on ``field``).
        column : str
            ``"data"`` (raw, the default) or ``"corrected"``.

        Returns
        -------
        dict
            ``antennas``, ``spectra`` (``{antenna: (n_spw, n_chan, n_pol)}`` real
            amplitudes), ``n_spw``, ``n_channels``, ``polarizations``,
            ``frequencies_ghz``, ``scans``, ``field``, ``column``.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        antenna_names = list(meta.antennas)
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        pol_indices, pol_labels = parallel_hand_indices(meta)
        accumulated: dict[int, np.ndarray] = {}
        counts: dict[int, np.ndarray] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw in range(n_spw):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=field, baseline="*&&&", scans=scans)
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for this selection
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                # Autocorrelations are shown unflagged: flag_autocorr marks every one of
                # them, so applying FLAG would blank the diagnostic entirely. Zero-filled
                # rows (a subband a station never recorded) still mask to NaN.
                amplitude = np.where(np.abs(values) == 0, np.nan, np.abs(values))[pol_indices, :, :]
                ant1 = np.asarray(record["antenna1"])
                for antenna_id in np.unique(ant1):
                    key = int(antenna_id)
                    if key >= len(antenna_names):
                        continue
                    chunk = amplitude[:, :, ant1 == antenna_id]          # (npol, nchan, nrow)
                    with np.errstate(invalid="ignore"):
                        summed = np.nansum(chunk, axis=2).T              # (nchan, npol)
                        valid = np.sum(np.isfinite(chunk), axis=2).T
                    if key not in accumulated:
                        accumulated[key] = np.zeros((n_spw, n_chan, summed.shape[1]), dtype=float)
                        counts[key] = np.zeros((n_spw, n_chan, summed.shape[1]), dtype=float)
                    accumulated[key][spw, :summed.shape[0]] += summed
                    counts[key][spw, :valid.shape[0]] += valid
        finally:
            ms_tool.close()

        spectra = {}
        for antenna_id, total in accumulated.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                spectra[antenna_names[antenna_id]] = np.where(counts[antenna_id] > 0,
                                                              total / counts[antenna_id], np.nan)
        logger.info("read_autocorr_spectrum: {} antenna(s) on {} scan(s) of {} from the {} column",
                    len(spectra), len(scans or []) or "all", field or "all fields", column)
        return {"antennas": sorted(spectra, key=antenna_names.index), "spectra": spectra,
                "n_spw": n_spw, "n_channels": n_chan, "polarizations": pol_labels,
                "frequencies_ghz": [meta.freq_setup.frequencies_ghz(s) for s in range(n_spw)],
                "scans": list(scans or []), "field": field, "column": column}

    def read_subband_phases(self, project_code: str, *, fields: list[str], refant: str,
                            column: str = "corrected", channel_fraction: float = 0.8,
                            metadata: Optional[ObsMetadata] = None) -> dict:
        """Per scan and baseline to ``refant``, the mean phase of every subband (parallel hands).

        Vector-averages the central ``channel_fraction`` of each subband over
        time within a scan, so each (scan, antenna, subband, pol) collapses to
        one phase. Differences between subbands are the residual instrumental
        phase jumps the single-band delay should have removed.

        Returns
        -------
        dict
            ``antennas``, ``scans`` (``[{"scan", "source", "time"}, ...]``),
            ``phases`` (``{antenna: (n_scan, n_spw, n_pol)`` degrees, nan = no data),
            ``polarizations``, ``n_spw``, ``refant``, ``column``, ``fields``.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        antenna_names = list(meta.antennas)
        if refant not in antenna_names:
            raise BackendError(f"{project_code}: reference antenna {refant!r} not in the data")
        refant_id = antenna_names.index(refant)
        n_spw, n_chan = meta.freq_setup.n_subbands, meta.freq_setup.n_channels
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        pol_indices, pol_labels = parallel_hand_indices(meta)
        scans = [s for s in meta.scans if s.source in set(fields)]
        scan_index = {s.scan_number: i for i, s in enumerate(scans)}
        margin = int(round(n_chan * (1.0 - channel_fraction) / 2.0))
        channels = slice(margin, max(margin + 1, n_chan - margin))
        phases: dict[int, np.ndarray] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw in range(n_spw):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=",".join(fields), baseline=f"{refant}&*",
                                   scans=[s.scan_number for s in scans])
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for this selection
                try:
                    record = ms_tool.getdata([column_name, "flag", "antenna1", "antenna2", "scan_number"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read the {column} column: {exc}") from exc
                ms_tool.reset()
                values = record.get(column_name)
                if values is None or not values.size:
                    continue
                # Zero-filled rows (a subband an antenna never recorded) count as flagged.
                values = np.where(np.asarray(record["flag"], dtype=bool) | (np.asarray(values) == 0), np.nan, values)
                values = values[pol_indices, channels, :]                 # (npol, nsel, nrow)
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                other = np.where(ant1 == refant_id, ant2, ant1)
                scan_col = np.asarray(record["scan_number"])
                for antenna_id in np.unique(other):
                    if int(antenna_id) == refant_id:
                        continue
                    key = int(antenna_id)
                    if key not in phases:
                        phases[key] = np.full((len(scans), n_spw, len(pol_indices)), np.nan)
                    for scan_number in np.unique(scan_col[other == antenna_id]):
                        rows = (other == antenna_id) & (scan_col == scan_number)
                        chunk = values[:, :, rows]
                        if not np.isfinite(chunk).any():
                            continue
                        with np.errstate(invalid="ignore"):
                            mean = np.nanmean(chunk.reshape(chunk.shape[0], -1), axis=1)
                        phases[key][scan_index[int(scan_number)], spw, :] = np.degrees(np.angle(mean))
        finally:
            ms_tool.close()
        named = {antenna_names[k]: v for k, v in phases.items()}
        logger.info("read_subband_phases: {} baseline(s) to {} over {} scan(s) of {} ({} column)",
                    len(named), refant, len(scans), ",".join(fields), column)
        return {"antennas": sorted(named, key=antenna_names.index), "phases": named, "refant": refant,
                "scans": [{"scan": s.scan_number, "source": s.source, "time": 0.5 * (s.time_start + s.time_end)}
                          for s in scans],
                "polarizations": pol_labels, "n_spw": n_spw, "column": column, "fields": list(fields)}

    def read_total_visibility(self, project_code: str, *, fields: Optional[list[str]] = None,
                              column: str = "corrected", metadata: Optional[ObsMetadata] = None) -> dict:
        """Coherently sum every unflagged cross-correlation per field and integration.

        For each timestamp the visibilities of all baselines, channels and
        parallel hands are added as complex numbers; on a calibrated point
        source that sum divided by the count is the source's flux density, so
        its run against time is the total-power light curve. Read one scan at
        a time so a long track never sits in memory at once.

        Parameters
        ----------
        fields : list of str, optional
            Sources to read (default: every source with scans).
        column : str
            ``"corrected"`` (post-applycal) or ``"data"``.

        Returns
        -------
        dict
            ``sources`` (``{name: {"times", "vis_sum", "n_vis", "scans"}}`` as numpy arrays),
            ``column``, ``time_start`` (MJD seconds of the first integration).
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        wanted = list(fields or meta.source_names)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]
        pol_indices, _ = parallel_hand_indices(meta)
        per_source: dict[str, dict[str, list]] = {}
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for scan in sorted(meta.scans, key=lambda s: s.time_start):
                if scan.source not in wanted:
                    continue
                sums: dict[float, complex] = {}
                nums: dict[float, int] = {}
                for spw in range(meta.freq_setup.n_subbands):
                    ms_tool.selectinit(datadescid=spw)
                    try:
                        select_ms_rows(ms_tool, field=scan.source, scans=[scan.scan_number])
                    except BackendError:
                        ms_tool.reset()
                        continue     # nothing recorded in this subband for this scan
                    try:
                        record = ms_tool.getdata([column_name, "flag", "time", "antenna1", "antenna2"])
                    except RuntimeError as exc:
                        raise BackendError(f"{project_code}: could not read {column}: {exc}") from exc
                    ms_tool.reset()
                    values = record.get(column_name)
                    if values is None or not values.size:
                        continue
                    cross = np.asarray(record["antenna1"]) != np.asarray(record["antenna2"])
                    selected = np.asarray(values)[pol_indices][:, :, cross]
                    # Zero-filled rows (a subband an antenna never recorded) are not data: n_vis skips them.
                    ok = ~np.asarray(record["flag"], dtype=bool)[pol_indices][:, :, cross] & (selected != 0)
                    chunk = np.where(ok, selected, 0.0)
                    times = np.asarray(record["time"], dtype=float)[cross]
                    row_sum, row_num = chunk.sum(axis=(0, 1)), ok.sum(axis=(0, 1))
                    for stamp in np.unique(times):
                        rows = times == stamp
                        sums[stamp] = sums.get(stamp, 0.0) + complex(row_sum[rows].sum())
                        nums[stamp] = nums.get(stamp, 0) + int(row_num[rows].sum())
                entry = per_source.setdefault(scan.source, {"times": [], "vis_sum": [], "n_vis": [],
                                                            "scans": []})
                for stamp in sorted(sums):
                    if nums[stamp] <= 0:
                        continue
                    entry["times"].append(stamp)
                    entry["vis_sum"].append(sums[stamp])
                    entry["n_vis"].append(nums[stamp])
                    entry["scans"].append(int(scan.scan_number))
        finally:
            ms_tool.close()

        sources = {name: {"times": np.asarray(e["times"], dtype=float),
                          "vis_sum": np.asarray(e["vis_sum"], dtype=complex),
                          "n_vis": np.asarray(e["n_vis"], dtype=float),
                          "scans": np.asarray(e["scans"], dtype=np.int64)}
                   for name, e in per_source.items() if e["times"]}
        time_start = min((float(e["times"].min()) for e in sources.values()),
                         default=float(meta.time_range[0]) if meta.time_range else 0.0)
        logger.info("read_total_visibility: {} source(s), {} integration(s) from the {} column",
                    len(sources), sum(e["times"].size for e in sources.values()), column)
        return {"sources": sources, "column": column, "time_start": time_start}

    def read_uv_coverage(self, project_code: str, *, field: str = "", max_points: int = 200_000,
                         metadata: Optional[ObsMetadata] = None) -> dict:
        """Read the sampled (u, v) points per source, in wavelengths.

        The UVW column is per row and identical across subbands, so each baseline and
        integration is kept once, when *any* subband holds unflagged data for it (an antenna
        that did not record, or has flagged, the first subband must not vanish from the plot).
        The metres are converted with a single band-centre frequency (``freq_setup.ref_freq``):
        the per-subband spread in wavelengths is a few percent and irrelevant for a coverage plot.
        Autocorrelations and rows flagged entirely are dropped; fields with more
        than ``max_points`` samples keep every k-th row (deterministic).

        Parameters
        ----------
        field : str
            Comma-separated fields to read; empty means all observed sources.
        max_points : int
            Subsampling threshold per field.

        Returns
        -------
        dict
            ``fields`` (``{name: {"u": [...], "v": [...]}}``), ``unit`` (``"Mlambda"``),
            ``freq_ghz``.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        wanted = [f for f in field.split(",") if f]
        names = {fid: name for name, fid in meta.source_ids.items()}
        frequency = float(meta.freq_setup.ref_freq)
        to_mlambda = frequency / 299792458.0 / 1e6

        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        pieces: list[tuple] = []
        try:
            for spw in range(max(1, meta.freq_setup.n_subbands)):
                ms_tool.selectinit(datadescid=spw)
                try:
                    select_ms_rows(ms_tool, field=",".join(wanted))
                except BackendError:
                    ms_tool.reset()
                    continue     # nothing recorded in this subband for these fields
                try:
                    record = ms_tool.getdata(["uvw", "flag", "flag_row", "antenna1", "antenna2",
                                              "field_id", "time"])
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: could not read uvw: {exc}") from exc
                ms_tool.reset()
                uvw = np.asarray(record.get("uvw", np.empty((3, 0))), dtype=float)
                if not uvw.size:
                    continue
                ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                flagged = np.asarray(record["flag_row"], dtype=bool) | np.asarray(
                    record["flag"], dtype=bool).all(axis=(0, 1))
                keep = (ant1 != ant2) & ~flagged
                pieces.append((uvw[:, keep], ant1[keep], ant2[keep], np.asarray(record["field_id"])[keep],
                               np.asarray(record.get("time", np.zeros(ant1.size)), dtype=float)[keep]))
        finally:
            ms_tool.close()

        fields: dict[str, dict[str, list[float]]] = {}
        if pieces:
            uvw = np.concatenate([p[0] for p in pieces], axis=1)
            ant1, ant2, field_ids, times = (np.concatenate([p[k] for p in pieces]) for k in range(1, 5))
            # One point per (field, time, baseline): the same row appears once per subband with data.
            row_keys = np.stack([field_ids.astype(float), times, ant1.astype(float), ant2.astype(float)], axis=1)
            _, first = np.unique(row_keys, axis=0, return_index=True)
            order = np.sort(first)
            uvw, field_ids = uvw[:, order], field_ids[order]
            keep = np.ones(field_ids.size, dtype=bool)
            for fid in np.unique(field_ids):
                rows = np.flatnonzero(keep & (field_ids == fid))
                step = max(1, int(np.ceil(rows.size / max_points)))
                rows = rows[::step]
                fields[names.get(int(fid), f"field{int(fid)}")] = {
                    "u": (uvw[0, rows] * to_mlambda).tolist(),
                    "v": (uvw[1, rows] * to_mlambda).tolist()}
        logger.info("read_uv_coverage: {} field(s), {} point(s) on {}", len(fields),
                    sum(len(f["u"]) for f in fields.values()), field or "all fields")
        return {"fields": fields, "unit": "Mlambda", "freq_ghz": frequency / 1e9}

    def check_apriori_data(self, project_code: str) -> dict:
        """Report whether the MS carries usable Tsys and gain-curve information.

        ``gencal`` reads these from the MS SYSCAL and GAIN_CURVE subtables, which
        ``importfitsidi`` fills from the FITS-IDI ``SYSTEM_TEMPERATURE`` and
        ``GAIN_CURVE`` tables — themselves usually populated from the ``.antab``
        file before import. Amplitude calibration is meaningless without them, so
        this is checked explicitly before a-priori calibration runs.

        Returns
        -------
        dict
            ``has_tsys`` / ``has_gc`` (bool), ``antennas_with_tsys`` and
            ``antennas_without_tsys`` (lists of names), and ``gc_is_trivial``
            (True when every gain-curve coefficient is 1.0, i.e. a placeholder).
        """
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found")
        table = self.backend.tools.table()
        table.open(str(ms / "ANTENNA"))
        try:
            antenna_names = [str(n) for n in table.getcol("NAME")]
        finally:
            table.close()

        with_tsys: list[str] = []
        n_syscal = 0
        if (ms / "SYSCAL").is_dir():
            table.open(str(ms / "SYSCAL"))
            try:
                n_syscal = table.nrows()
                if n_syscal:
                    antenna_ids = np.asarray(table.getcol("ANTENNA_ID"))
                    tsys = np.asarray(table.getcol("TSYS"))
                    # TSYS is (npol, nrow) or (npol, nchan, nrow): the row axis is last.
                    valid_per_row = np.any(tsys > 0.0, axis=tuple(range(tsys.ndim - 1)))
                    for index, name in enumerate(antenna_names):
                        if np.any(valid_per_row & (antenna_ids == index)):
                            with_tsys.append(name)
            finally:
                table.close()

        n_gc, gc_trivial = 0, False
        if (ms / "GAIN_CURVE").is_dir():
            table.open(str(ms / "GAIN_CURVE"))
            try:
                n_gc = table.nrows()
                if n_gc:
                    # GAIN cells are variable-shaped in imported EVN MSs (the polynomial order differs
                    # between stations), and a getcol that cannot stack them logs a SEVERE "StManIndArray
                    # shapes not conforming" from CASA before raising: read the few rows cell by cell.
                    cells = [np.ravel(table.getcell("GAIN", r)) for r in range(n_gc)]
                    gc_trivial = all(np.all(c == 1.0) for c in cells)
            finally:
                table.close()

        report = {"has_tsys": bool(with_tsys), "has_gc": n_gc > 0,
                  "antennas_with_tsys": with_tsys,
                  "antennas_without_tsys": [n for n in antenna_names if n not in with_tsys],
                  "antennas_with_data": self._antennas_with_data(ms, antenna_names),
                  "gc_is_trivial": gc_trivial, "n_syscal_rows": n_syscal, "n_gc_rows": n_gc}
        logger.info("a-priori data in {}: SYSCAL {} rows ({}/{} antennas with valid Tsys), "
                    "GAIN_CURVE {} rows{}", ms.name, n_syscal, len(with_tsys), len(antenna_names),
                    n_gc, " (all coefficients 1.0 — placeholder)" if gc_trivial else "")
        return report

    def _antennas_with_data(self, ms: Path, antenna_names: list[str]) -> set[str]:
        """Names of the antennas that appear on at least one main-table row (every name on read failure).

        Used to warn only for antennas missing Tsys *while they observed*: a station absent from
        the data or present only on subbands the antenna has no Tsys for is expected, not a defect.
        When the main table cannot be read every antenna counts as observing, so the missing-Tsys
        warning errs on the side of being raised.
        """
        table = self.backend.tools.table()
        try:
            if not table.open(str(ms)):
                raise BackendError(f"could not open {ms}")
        except Exception as exc:  # noqa: BLE001 - every name: warns for everyone, the safe side
            logger.warning("could not read the antennas with data from {}: {}", ms, exc)
            return set(antenna_names)
        try:
            used = np.unique(np.concatenate([np.asarray(table.getcol(c), dtype=np.int32)
                                             for c in ("ANTENNA1", "ANTENNA2")]))
        except Exception as exc:  # noqa: BLE001 - every name: warns for everyone, the safe side
            logger.warning("could not read the antennas with data from {}: {}", ms, exc)
            return set(antenna_names)
        finally:
            table.close()
        return {antenna_names[i] for i in used if i < len(antenna_names)}

    # -- inspection --
    def listobs(self, project_code: str, listfile: Optional[str] = None) -> dict:
        """Run casatasks.listobs on the MS; write to <work_dir>/<code>-listobs.log by default."""
        ms = self.backend.ms_path(project_code)
        listfile = listfile or str(self.work_dir / f"{project_code}-listobs.log")
        Path(listfile).unlink(missing_ok=True)
        result = self.backend.tasks.listobs(vis=str(ms), listfile=listfile, overwrite=True)
        logger.info("listobs written to {}", listfile)
        return result


class CasaCalibrationOps(CalibrationOps):
    """Calibration solves via casatasks (a-priori and the SNR survey so far)."""

    def a_priori(self, project_code: str, field: str, *, needs_eop: bool = False,
                 eop_file: Optional[str] = None, needs_tec: bool = False, **kwargs) -> list[CalTable]:
        """A-priori amplitude calibration: gencal Tsys + gain curve (+ EOP where needed).

        Runs ``gencal(caltype='tsys', uniform=False)`` (from the SYSCAL subtable) and
        ``gencal(caltype='gc')`` (from the GAIN_CURVE subtable) for every network, and
        ``gencal(caltype='eop', infile=usno_finals.erp)`` for networks correlated with
        provisional Earth-orientation parameters (VLBA/LBA; not EVN). With
        ``needs_accor=True`` (DiFX: VLBA/LBA) the correlator amplitude correction
        comes first, see :meth:`accor`; ``accor`` is a dict of its settings.

        Parameters
        ----------
        project_code : str
            Project code (the MS must exist).
        field : str
            Recorded in the returned CalTables (gencal itself is field-independent).
        needs_eop : bool
            Whether EOP corrections apply (from the observatory handler).
        eop_file : str, optional
            Path to a usno_finals.erp file; auto-downloaded if omitted.

        Returns
        -------
        list of CalTable
            The generated calibration tables, in application order.
        """
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found; "
                               "run import_data() before a_priori calibration")
        self._verify_apriori_inputs(project_code, antab=kwargs.get("antab"))
        tables: list[CalTable] = []
        paths = self.backend.apriori_table_paths(project_code, needs_eop)
        if kwargs.get("needs_accor"):
            accor = self.accor(project_code, field, **dict(kwargs.get("accor") or {}))
            if accor is not None:
                tables.append(accor)

        for cal_type, table_path in paths.items():
            if table_path.exists():
                shutil.rmtree(table_path)
            gencal_kwargs = {"vis": str(ms), "caltable": str(table_path), "caltype": cal_type}
            if cal_type == "tsys":
                gencal_kwargs["uniform"] = False
            if cal_type == "eop":
                gencal_kwargs["infile"] = str(eop_file) if eop_file else str(fetch_eop_file(self.work_dir))
            logger.info("gencal caltype='{}' -> {}", cal_type, table_path.name)
            try:
                if cal_type == "gc":
                    self._run_gain_curve_task(project_code, gencal_kwargs, metadata=kwargs.get("metadata"))
                else:
                    self._run_gencal_task(gencal_kwargs)
            except RuntimeError as exc:
                raise BackendError(f"{project_code}: gencal caltype='{cal_type}' failed: {exc}") from exc
            tables.append(CalTable(cal_type=cal_type, path=str(table_path), field=field,
                                   interp=APRIORI_TABLE_SPECS[cal_type][1]))
            if cal_type == "gc":
                self._record_gain_curve_dpfu(ms, table_path)
        if not needs_eop:
            logger.info("EOP corrections not needed for this network; skipped")
        if needs_tec:
            # CASA's ionospheric corrections (gencal 'tecim' / F Jones, as AIPS TECOR's
            # equivalent) carry a sign convention that has been seen to double the
            # ionospheric delay instead of removing it — see vlbipy.solvers.tec.
            # Do not produce one here; the dask-ms backend computes it natively.
            warnings.warn(f"{project_code}: the ionosphere matters at this frequency, but CASA's "
                          "TEC corrections are not reliable (their sign convention can double the "
                          "dispersive delays rather than remove them); skipping the TEC correction. "
                          "The dask-ms backend applies it from IONEX maps")
        return tables

    def _run_gencal_task(self, params: dict) -> None:
        """Run ``gencal`` with ``params`` (engine hook: the dask-ms backend writes the Tsys table natively)."""
        self.backend.tasks.gencal(**params)

    def _run_gain_curve_task(self, project_code: str, params: dict, *, metadata: Optional[ObsMetadata] = None) -> None:
        """``gencal(caltype='gc')``, after shortening the polynomials CASA cannot hold
        (:meth:`_fit_gain_curves_to_casa`). Engine hook: the dask-ms backend keeps every coefficient."""
        self._fit_gain_curves_to_casa(project_code, metadata=metadata)
        self._run_gencal_task(params)

    def _record_gain_curve_dpfu(self, ms: Path, table_path: Path) -> Optional[Path]:
        """Write the antenna sensitivities (DPFU) of ``ms`` beside its gain-curve caltable.

        The record (``<table>.dpfu.json``, read back with :func:`read_gain_curve_dpfu`) is what lets the
        gain-curve plot show normalised curves once the measurement set is gone. Only that plot depends
        on it, so a failure is logged and never stops the calibration.

        Parameters
        ----------
        ms : pathlib.Path
            Measurement set whose ``GAIN_CURVE`` subtable ``gencal`` just read.
        table_path : pathlib.Path
            The gain-curve caltable ``gencal`` wrote.

        Returns
        -------
        pathlib.Path or None
            The record written, or None when it could not be made.
        """
        path = gain_curve_dpfu_path(table_path)
        try:
            # The table was just regenerated: a record left by an earlier import must not outlive it.
            path.unlink(missing_ok=True)
            antennas = read_gain_curve_sensitivities(ms / "GAIN_CURVE", self._table_antenna_names(ms),
                                                     self.backend.tools.table())
            record = {"description": "Sensitivity (DPFU) of every antenna, per subband and polarization, from the "
                                     "GAIN_CURVE subtable of the measurement set. The gain-curve caltable beside this "
                                     "file stores dpfu * polynomial: dividing by these values gives the normalised "
                                     "gain curve.",
                      "unit": "K/Jy", "measurement_set": ms.name, "antennas": antennas}
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - only the normalisation of a plot depends on this file
            logger.warning("gain curve: could not record the antenna sensitivities in {} ({}); the gain-curve plot "
                           "will be normalised by the peak of each curve instead", path.name, exc)
            return None
        logger.info("gain curve: DPFU of {} antenna(s) recorded in {}", len(antennas), path.name)
        return path

    def accor(self, project_code: str, field: str = "", *, solint: str = "30s", smoothtype: str = "median",
              smoothtime: float = 1800.0, **kwargs) -> Optional[CalTable]:
        """Correlator amplitude correction from the autocorrelations (CASA ``accor`` + ``smoothcal``).

        DiFX (VLBA, LBA) does not normalise the cross-correlations by the
        digitiser statistics; the autocorrelations, which should be exactly
        unity, measure that error per antenna, subband and polarization.
        ``accor`` solves for it every ``solint`` into ``<code>.accor``, and
        ``smoothcal`` then smooths the solutions in time (``smoothtype``,
        ``smoothtime`` seconds) into ``<code>.accor_smooth``, the table that is
        applied. It must run while the autocorrelations are still unflagged.

        Parameters
        ----------
        project_code : str
            Project code (the MS must exist).
        field : str
            Recorded in the returned CalTable (the solve uses every field).
        solint : str
            Solution interval of ``accor``.
        smoothtype : str
            ``smoothcal`` filter: ``"median"`` or ``"mean"``.
        smoothtime : float
            ``smoothcal`` filter width in seconds; 0 applies the unsmoothed table.

        Returns
        -------
        CalTable or None
            The table to apply, or ``None`` when the data hold no usable
            autocorrelations (reported as an anomaly, not an error).
        """
        ms = self.backend.ms_path(project_code)
        raw = self.backend.caldir() / f"{project_code}{APRIORI_TABLE_SPECS['accor'][0]}"
        smoothed = raw.with_name(f"{raw.name}_smooth")
        for path in (raw, smoothed):
            if path.exists():
                shutil.rmtree(path)
        logger.info("accor solint='{}' -> {}", solint, raw.name)
        try:
            # corrdepflags: a station with one dead polarization has that autocorrelation flagged
            # (DiFX gives it zero weight). Without this, accor drops the whole row and the working
            # polarization gets no solution either, which then flags the antenna altogether.
            self._run_accor_task({"vis": str(ms), "caltable": str(raw), "solint": str(solint),
                                  "corrdepflags": True})
        except RuntimeError as exc:
            warnings.anomaly(f"{project_code}: accor failed ({exc}); the correlator amplitude correction is "
                             "not applied")
            return None
        if not raw.is_dir() or self._all_flagged(raw):
            warnings.anomaly(f"{project_code}: accor found no usable autocorrelations (flagged or not in the "
                             "data); the correlator amplitude correction is not applied")
            return None
        applied = raw
        if float(smoothtime) > 0:
            logger.info("smoothcal smoothtype='{}' smoothtime={:g} s -> {}", smoothtype, float(smoothtime),
                        smoothed.name)
            try:
                self._run_smoothcal_task({"vis": str(ms), "tablein": str(raw), "caltable": str(smoothed),
                                          "smoothtype": str(smoothtype), "smoothtime": float(smoothtime)})
                applied = smoothed
            except RuntimeError as exc:
                warnings.warn(f"{project_code}: smoothcal of the accor table failed ({exc}); applying it unsmoothed")
        return CalTable(cal_type="accor", path=str(applied), field=field, interp=APRIORI_TABLE_SPECS["accor"][1])

    def autocorr_level(self, project_code: str, field: str, *, tsys: Optional[CalTable] = None,
                       despike_tsys: bool = True, solint: float = 10.0, edge_fraction: float = 0.1,
                       percentile: float = 90.0, min_gain: float = 0.3, max_gain: float = 1.2,
                       **kwargs) -> Optional[CalTable]:
        """Correct the correlator normalisation for the power the signal does not share (RFI), per integration.

        Two parts (:mod:`vlbipy.solvers.autolevel`), applied together:

        * the Tsys table (``tsys``) keeps, per subband, its own level times the time behaviour common to the
          antenna's subbands (``despike_tsys``): a Tsys excursion of one subband alone - which on RM015 the
          correlated signal did not see (WB subband 1: 19-653 K) - is dropped;
        * ``<code>.autolevel``, a time-dependent ``G Jones`` amplitude table: ``sqrt(r / r_ref)`` per antenna,
          subband, hand and ``solint`` bin, ``r`` the share of the autocorrelation power in the inner channels and
          ``r_ref`` its RFI-free level. It is measured on every scan of every source, the targets included.

        Returns
        -------
        CalTable or None
            The amplitude table, or None when the measurement set is gone and no table was made before.
        """
        from ..solvers.autolevel import autolevel, level_tsys_subbands, summarise
        ms = self.backend.ms_path(project_code)
        table_path = self.backend.caldir() / f"{project_code}{APRIORI_TABLE_SPECS['autolevel'][0]}"
        spec = APRIORI_TABLE_SPECS["autolevel"][1]
        if not ms.is_dir():
            if table_path.is_dir():
                return CalTable(cal_type="autolevel", path=str(table_path), field=field, interp=spec)
            return None
        if despike_tsys and tsys is not None and Path(tsys.path).is_dir():
            result = level_tsys_subbands(tsys.path)
            worst = sorted(result["excursions"].items(), key=lambda item: -item[1])
            logger.info("autocorr_level: Tsys levelled across subbands ({} value(s) changed); subband-only "
                        "excursions removed: {}", result["changed"],
                        ", ".join(f"{a} spw{s} {'RL'[p]} x{f:.1f}" for (a, s, p), f in worst[:12])
                        + (f" and {len(worst) - 12} more" if len(worst) > 12 else "") if worst else "none")
        if table_path.exists():
            shutil.rmtree(table_path)
        report = autolevel(ms, table_path, solint=float(solint), edge_fraction=float(edge_fraction),
                           percentile=float(percentile), min_gain=float(min_gain), max_gain=float(max_gain))
        clipped = sum(v["clipped"] for v in report["summary"].values())
        logger.info("autocorr_level: clean-channel power lost to RFI (share of {}-s bins losing >5%, >20%): {}{}",
                    solint, summarise(report["summary"]),
                    f"; {clipped} bin(s) beyond the gain bounds clipped" if clipped else "")
        return CalTable(cal_type="autolevel", path=str(table_path), field=field, interp=spec)

    def _set_model_column(self, ms: Path, field: str, model: str) -> None:
        """Fill MODEL_DATA of ``field`` from the model image (engine hook: native under dask-ms).

        CASA's ``setjy`` reads a CASA image (the ``*.model.tt0`` e-MERLIN models) and scales it, channel by
        channel, to the Perley-Butler 2017 flux density of a standard such as 3C286.
        """
        self.backend.tasks.setjy(vis=str(ms), field=field, model=str(model), standard="Perley-Butler 2017",
                                 scalebychan=True, usescratch=True)

    def emerlin_scale(self, project_code: str, field: str, antennas: list[str], reference: str, *,
                      model: str, hold_reference: bool = False, phase_solint: str = "int", minsnr: float = 3.0,
                      gaintable: Optional[list] = None, callib: bool = False, **kwargs) -> Optional[CalTable]:
        """Amplitude gains of the e-MERLIN antennas from a modelled flux calibrator (3C286).

        The e-MERLIN outstations lack reliable Tsys, so their subband amplitudes are set against the known source, the
        way the e-MERLIN pipeline does it (``setjy`` with the model, ``gaincal``): the model goes into MODEL_DATA
        (scaled to the catalogue flux in every channel), the phases are solved on ``phase_solint`` (every integration
        by default: a bright calibrator gives each one SNR to spare) so that the amplitudes average coherently, and
        one amplitude gain per antenna, subband and hand is solved over every scan of the calibrator
        (``calmode='a'``, ``solint='inf'``, ``combine='scan'``). ``gaintable`` must carry the calibrator's own delays
        and rates (the fringe fit solves every calibrator): a residual delay of tens of ns turns the phase by a turn
        across a subband, and a residual rate of a few degrees per second by a hundred degrees within a 30-s phase
        solution. What a delay and rate per scan leave (the atmosphere on the longest baselines) still decorrelates
        30-s phases by 20-25% at C band, hence the phases on every integration. Only the baselines among the e-MERLIN
        antennas take part: ``antennas`` (the outstations) and ``reference`` (Jb). Jb is solved like the others, so
        every e-MERLIN antenna ends on the model's absolute scale; ``hold_reference`` keeps Jb at its a-priori
        amplitude instead (its gain set to 1, the outstations divided by it). Every other antenna gets unit gain, so
        the table can sit in the apply chain and correct only the e-MERLIN data.

        The phase solutions are only an intermediate and are deleted. Returns the CalTable (cal_type ``emgain``,
        its ``spwmap`` sending a subband without e-MERLIN baselines to the nearest one that has them; see
        :meth:`_complete_emerlin_table`), or None when the solve produced nothing.
        """
        ms = self.backend.ms_path(project_code)
        table_path = self.backend.caldir() / f"{project_code}.emgain"
        phase_path = self.backend.caldir() / f"{project_code}.emgain_phase"
        for path in (table_path, phase_path):
            if path.exists():
                shutil.rmtree(path)
        self._set_model_column(ms, field, model)
        members = [*antennas, reference]
        base = {"vis": str(ms), "field": field, "antenna": ",".join(members) + "&", "refant": reference,
                "minsnr": float(minsnr), "parang": True}
        try:
            priors = list(gaintable or [])
            phase = dict(base, caltable=str(phase_path), calmode="p", solint=str(phase_solint))
            phase.update(self._prior_callib(project_code, priors, phase_path, field=field, callib=callib))
            self._run_gaincal_task(phase)
            if phase_path.is_dir():
                priors.append(CalTable(cal_type="emgain_phase", path=str(phase_path), field=field, gainfield=field,
                                       interp="linear"))
            amplitude = dict(base, caltable=str(table_path), calmode="a", solint="inf", combine="scan")
            amplitude.update(self._prior_callib(project_code, priors, table_path, field=field, callib=callib))
            self._run_gaincal_task(amplitude)
        except (RuntimeError, BackendError, ValueError) as exc:
            warnings.warn(f"{project_code}: e-MERLIN flux-scale gaincal failed ({exc}); "
                          "the e-MERLIN antennas keep their a-priori amplitudes")
            return None
        finally:
            if phase_path.exists():
                shutil.rmtree(phase_path)
        if not table_path.is_dir():
            warnings.warn(f"{project_code}: e-MERLIN flux-scale produced no table")
            return None
        if hold_reference:
            self._normalise_emerlin_table(table_path, antennas, reference)
        solved = antennas if hold_reference else members
        summary = self._complete_emerlin_table(table_path, solved)
        spws = sorted(summary["spws"])
        nspw = int(kwargs.get("nspw", 0) or 0) or (max(spws) + 1 if spws else 0)
        spwmap = [] if not spws or spws == list(range(nspw)) else \
            [s if s in spws else min(spws, key=lambda solved_spw: (abs(solved_spw - s), solved_spw)) for s in range(nspw)]
        Path(f"{table_path}.json").write_text(json.dumps({**summary, "spws": spws, "spwmap": spwmap,
                                                           "model": str(model), "field": field,
                                                           "reference": reference, "hold_reference": hold_reference},
                                                          indent=2), encoding="utf-8")
        logger.info("emgain: amplitude corrections (factors multiply the data) per antenna and subband, both hands: "
                    "{}{}", "; ".join(f"{name} " + " ".join(
                        f"spw{spw} " + "/".join("-" if v is None else f"{v:.3f}" for v in values)
                        for spw, values in sorted(per_spw.items(), key=lambda kv: int(kv[0])))
                        for name, per_spw in summary["factors"].items()),
                    f"; subbands without e-MERLIN baselines take the nearest one's (spwmap {spwmap})" if spwmap else "")
        return CalTable(cal_type="emgain", path=str(table_path), field=field, gainfield=field, interp="nearest",
                        spwmap=spwmap)

    def _complete_emerlin_table(self, table_path: Path, solved: list[str]) -> dict:
        """Make the e-MERLIN amplitude table safe to apply to every field, and summarise it.

        Every gain is made real (its modulus): the table carries amplitudes only, never a phase of the flux
        calibrator's. Antennas outside ``solved`` get unit gain, unflagged. A cell of a solved antenna without a solution
        (flagged, or zero) gets the antenna's median gain over its solved subbands and hands, unflagged: the
        antenna keeps one level rather than having those data flagged at apply time. Returns ``spws`` (the subbands
        the table has rows for), ``factors`` (antenna -> subband -> the correction per hand, 1/|gain|, before
        the filling) and ``filled`` (antenna -> number of cells filled).
        """
        keep = {name.lower() for name in solved}
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path}")
        try:
            ant_ids = np.asarray(handle.getcol("ANTENNA1"))
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            gparam = np.asarray(handle.getcol("CPARAM"))           # (npol, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            names = self._table_antenna_names(table_path)
            factors: dict = {}
            filled: dict = {}
            for antenna in np.unique(ant_ids):
                name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
                rows = np.flatnonzero(ant_ids == antenna)
                if name.lower() not in keep:
                    gparam[:, :, rows] = 1.0 + 0.0j
                    flags[:, :, rows] = False
                    continue
                cells = gparam[:, :, rows]
                good = ~flags[:, :, rows] & (np.abs(cells) > 0) & np.isfinite(cells)
                if not good.any():
                    gparam[:, :, rows] = 1.0 + 0.0j
                    flags[:, :, rows] = False
                    filled[name] = int(good.size)
                    continue
                for row in rows:
                    ok = ~flags[:, :, row] & (np.abs(gparam[:, :, row]) > 0)
                    if ok.any():
                        factors.setdefault(name, {})[str(int(spw_ids[row]))] = [
                            float(1.0 / np.abs(gparam[pol, :, row][ok[pol]]).mean()) if ok[pol].any() else None
                            for pol in range(gparam.shape[0])]
                level = float(np.exp(np.median(np.log(np.abs(cells[good])))))
                if (~good).any():
                    filled[name] = int((~good).sum())
                gparam[:, :, rows] = np.where(good, cells, level + 0.0j)
                flags[:, :, rows] = False
            # Only amplitudes leave the flux calibrator: the table goes to every field, and a phase solved on 3C286
            # is no correction for any other direction. calmode='a' solves none, and none may come through any
            # later step either (the normalisation to the held reference divides complex gains).
            stripped = float(np.degrees(np.abs(np.angle(gparam))).max()) if gparam.size else 0.0
            gparam = np.abs(gparam).astype(gparam.dtype)
            handle.putcol("CPARAM", gparam)
            handle.putcol("FLAG", flags)
            handle.flush()
        finally:
            handle.close()
        if stripped > 0.01:
            logger.info("emgain: phases up to {:.2f} deg removed: the table carries amplitudes only", stripped)
        if filled:
            logger.info("emgain: cells without a solution set to the antenna's median gain: {}",
                        ", ".join(f"{name} {count}" for name, count in filled.items()))
        return {"spws": {int(s) for s in np.unique(spw_ids)}, "factors": factors, "filled": filled}

    def _normalise_emerlin_table(self, table_path: Path, antennas: list[str], fixed: str) -> None:
        """Divide every solution by the ``fixed`` antenna's gain and set unit gain for the rest.

        Per (time, subband) group and per parameter/channel cell, an outstation solution is divided by the
        ``fixed`` antenna's gain. Where that reference cell is flagged, zero, or has no row at all, no ratio is
        known: the outstation cell is set to unit gain, unflagged, so it keeps its a-priori amplitude (the same
        outcome as a failed solve; flagging it would flag the data at applycal). Such cells are counted in a
        warning. Antennas outside ``antennas`` + ``fixed`` get unit gain.
        """
        names = {n.lower() for n in antennas} | {fixed.lower()}
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path}")
        n_unreferenced = 0
        try:
            ant_ids = np.asarray(handle.getcol("ANTENNA1"))
            gparam = np.asarray(handle.getcol("CPARAM"))           # (nparam, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG"))
            ant_names = self._table_antenna_names(table_path)
            fixed_rows = {i for i, a in enumerate(ant_ids) if ant_names[a].lower() == fixed.lower()}
            solved_rows = {i for i, a in enumerate(ant_ids) if ant_names[a].lower() in names}
            # Per (time, spw) group, divide by the fixed antenna's gain.
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            times = np.asarray(handle.getcol("TIME"))
            for key in set(zip(times.tolist(), spw_ids.tolist())):
                rows = np.flatnonzero((times == key[0]) & (spw_ids == key[1]))
                ref = [r for r in rows if r in fixed_rows]
                if ref:
                    ref_ok = ~flags[:, :, ref[0]].astype(bool) & (gparam[:, :, ref[0]] != 0)
                    ref_gain = np.where(ref_ok, gparam[:, :, ref[0]], 1.0)
                else:
                    ref_ok = np.zeros(gparam.shape[:2], dtype=bool)
                    ref_gain = np.ones(gparam.shape[:2], dtype=complex)
                for r in rows:
                    name = ant_names[ant_ids[r]].lower()
                    if r in solved_rows and name != fixed.lower():
                        n_unreferenced += int((~ref_ok & ~flags[:, :, r].astype(bool)).sum())
                        ratio = gparam[:, :, r] / ref_gain
                        gparam[:, :, r] = np.where(ref_ok, ratio, 1.0 + 0.0j)
                        flags[:, :, r] = np.where(ref_ok, flags[:, :, r] | ~np.isfinite(ratio), False)
                    else:
                        gparam[:, :, r] = 1.0 + 0.0j
                        flags[:, :, r] = False
            handle.putcol("CPARAM", gparam)
            handle.putcol("FLAG", flags)
            handle.flush()
        finally:
            handle.close()
        if n_unreferenced:
            warnings.warn(f"emgain: {fixed} has no usable solution for {n_unreferenced} outstation cell(s) of "
                          f"{table_path.name}; those keep their a-priori amplitudes (unit gain)")
        logger.info("emgain: e-MERLIN gains of {} normalised to {}=1; all other antennas set to 1",
                    table_path.name, fixed)

    def _run_accor_task(self, params: dict) -> None:
        """Run ``accor`` with ``params`` (engine hook: the dask-ms backend solves it natively)."""
        self.backend.tasks.accor(**params)

    def _run_smoothcal_task(self, params: dict) -> None:
        """Run ``smoothcal`` with ``params`` (engine hook: the dask-ms backend smooths natively)."""
        self.backend.tasks.smoothcal(**params)

    def _all_flagged(self, table_path: Path) -> bool:
        """True when a calibration table has no row, or no unflagged solution."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to count its solutions")
        try:
            return handle.nrows() == 0 or bool(np.all(handle.getcol("FLAG")))
        finally:
            handle.close()

    def _fit_gain_curves_to_casa(self, project_code: str, *, metadata: Optional[ObsMetadata] = None,
                                 tolerance: float = 1e-3) -> dict[str, dict]:
        """Shorten gain-curve polynomials that are longer than CASA can apply.

        ``gencal(caltype='gc')`` copies at most :data:`_CASA_GC_MAX_COEFFICIENTS`
        coefficients per polarization out of the GAIN_CURVE subtable and silently
        drops the rest. A station whose ``.antab`` polynomial has one term more
        (JB in EM163: nine) is then corrected with a curve that is right at low
        elevation and wrong by orders of magnitude towards the zenith - its
        amplitudes follow the source's elevation over the whole track.

        Such a polynomial is replaced, in the GAIN_CURVE subtable, by the
        lowest-degree fit that reproduces it within ``tolerance`` over the
        elevations at which the antenna actually observed (a high-order
        polynomial is only meaningful where it was fitted, and wild outside). The
        fit is a ``POWER(ZA)`` (``VOLTAGE(ZA)``) polynomial, which ``gencal`` copies as
        it is: its float32 re-expansion of an elevation polynomial in zenith angle
        turns the rounding of the coefficients into percent errors at degree 7. The
        deviation is measured on the float32 coefficients the cell stores, and a
        warning says when no fit reaches ``tolerance``. The untouched subtable is
        saved once as ``<caltables>/<code>.gain_curve.original``.

        Returns
        -------
        dict
            ``{antenna: {"coefficients_before", "coefficients_after", "elevation_range",
            "max_deviation", "truncation_error"}}`` for the antennas that were refitted
            (``truncation_error`` is the largest factor by which CASA's cut-off would
            have changed the amplitudes).
        """
        ms = self.backend.ms_path(project_code)
        if not (ms / "GAIN_CURVE").is_dir():
            return {}
        names = self._table_antenna_names(ms)
        handle = self.backend.tools.table()
        if not handle.open(str(ms / "GAIN_CURVE"), nomodify=False):
            raise BackendError(f"could not open {ms}/GAIN_CURVE")
        report: dict[str, dict] = {}
        try:
            n_poly = np.asarray(handle.getcol("NUM_POLY"))
            too_long = np.flatnonzero(n_poly > _CASA_GC_MAX_COEFFICIENTS)
            if not too_long.size:
                return {}
            backup = self.backend.caldir() / f"{project_code}.gain_curve.original"
            if not backup.exists():
                handle.copy(str(backup), deep=True, valuecopy=True).close()
            antenna_ids = np.asarray(handle.getcol("ANTENNA_ID"))
            meta = metadata or self.backend.data.get_metadata(project_code, [], "")
            for row in too_long:
                number = int(antenna_ids[row])
                name = names[number] if number < len(names) else f"#{number}"
                kind = str(handle.getcell("TYPE", int(row))).upper()
                gain = np.asarray(handle.getcell("GAIN", int(row)), dtype=float)            # (npol, n_poly)
                el_lo, el_hi = antenna_elevation_range(meta, name)
                elevation_kind = "EL" in kind
                lo, hi = (el_lo, el_hi) if elevation_kind else (90.0 - el_hi, 90.0 - el_lo)
                fits = [refit_polynomial(coefficients, lo, hi, tolerance=tolerance, to_zenith_angle=elevation_kind)
                        for coefficients in gain]
                width = max(len(coefficients) for coefficients, _ in fits)
                new_gain = np.zeros((gain.shape[0], width))
                for pol, (coefficients, _) in enumerate(fits):
                    new_gain[pol, :len(coefficients)] = coefficients
                x = np.linspace(lo, hi, 200)
                full = np.polynomial.polynomial.polyval(x, gain[0])
                cut = np.polynomial.polynomial.polyval(x, gain[0, :_CASA_GC_MAX_COEFFICIENTS])
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.sqrt(np.abs(cut / full)) if "POWER" in kind else np.abs(cut / full)
                handle.putcell("GAIN", int(row), new_gain)
                handle.putcell("NUM_POLY", int(row), int(width))
                if elevation_kind:
                    handle.putcell("TYPE", int(row), kind.replace("(EL)", "(ZA)"))
                report[name] = {"coefficients_before": int(gain.shape[1]), "coefficients_after": int(width),
                                "elevation_range": (float(el_lo), float(el_hi)),
                                "max_deviation": float(max(deviation for _, deviation in fits)),
                                "truncation_error": float(np.nanmax(np.maximum(ratio, 1.0 / np.maximum(ratio, 1e-12))))}
        finally:
            handle.close()
        for name, entry in sorted(report.items()):
            message = ("gain curve: {} has a {}-coefficient polynomial but CASA applies only the first {} (amplitudes "
                       "off by up to a factor {:.3g} at the elevations observed); refitted with {} coefficients over "
                       "{:.0f}-{:.0f} deg, within {:.2%} of the original")
            values = (name, entry["coefficients_before"], _CASA_GC_MAX_COEFFICIENTS, entry["truncation_error"],
                      entry["coefficients_after"], *entry["elevation_range"], entry["max_deviation"])
            if entry["max_deviation"] > tolerance:
                logger.warning(message + ", short of the {:.2%} aimed at: its a-priori amplitudes are only that good "
                               "(the dask-ms backend keeps every coefficient)", *values, tolerance)
            else:
                logger.info(message, *values)
        return report

    def smooth(self, project_code: str, table: CalTable, *, threshold: float = 6.0,
               max_passes: int = 3, window: int = 5, time_window: float = 600.0, min_points: int = 3,
               smoothtype: str = "median", **kwargs) -> CalTable:
        """De-spike and smooth a real-valued (FPARAM, e.g. Tsys) calibration table in place, per antenna /
        subband / polarization / field. A complex (CPARAM) table raises :class:`BackendError`.

        Each antenna-subband-polarization time series of one field is tested against its own
        median and MAD: points deviating by more than ``threshold`` robust sigmas
        are replaced with the local running median, repeating until a pass finds
        nothing (or ``max_passes``). The series is then smoothed with a running median (or mean) over
        ``time_window`` seconds (:func:`~vlbipy.statistics.smooth_in_time`), which takes the measurement
        noise out of a system temperature that only changes on the time scale of the elevation and the
        weather. Values that are non-positive to begin with (the -999.9 placeholders correlators write for
        stations without a measurement) cannot be repaired and are flagged instead.

        Every field is a series of its own: the system temperature includes the source, so a bright
        calibrator raises it against a faint target, and a filter across the change of source would
        smear one level into the other (or take the step for a spike).

        Parameters
        ----------
        project_code : str
            Project code (for log messages).
        table : CalTable
            The table to clean; modified on disk and returned.
        threshold : float
            Outlier cut in robust sigmas (``[calibration].tsys_outlier_sigma``).
        max_passes : int
            Maximum de-spiking passes (``[calibration].tsys_smooth_passes``).
        window : int
            Running-median window, in solutions, used for replacement values.
        time_window : float
            Full width (seconds) of the smoothing window; <= 0 only de-spikes
            (``[calibration.tsys_smooth].time_window``).
        min_points : int
            Leave a solution unsmoothed when its window holds fewer usable solutions of the same field.
        smoothtype : str
            ``"median"`` or ``"mean"``.

        Returns
        -------
        CalTable
            The same table, with ``snr`` left untouched.
        """
        from ..statistics import despike, smooth_in_time

        path = Path(table.path)
        if not path.is_dir():
            raise BackendError(f"{project_code}: calibration table {path} not found")
        handle = self.backend.tools.table()
        if not handle.open(str(path), nomodify=False):
            raise BackendError(f"could not open {path} for writing")
        try:
            if "FPARAM" not in handle.colnames():
                # Casting CPARAM to float would drop the imaginary part and write it back.
                raise BackendError(f"{project_code}: smooth() supports real (FPARAM) tables such as Tsys only; "
                                   f"{path.name} is complex")
            param_column = "FPARAM"
            values = np.asarray(handle.getcol(param_column)).astype(float)  # (npar, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            antenna_ids = np.asarray(handle.getcol("ANTENNA1"))
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            field_ids = (np.asarray(handle.getcol("FIELD_ID")) if "FIELD_ID" in handle.colnames()
                         else np.zeros(antenna_ids.shape, dtype=int))
            times = np.asarray(handle.getcol("TIME"))

            # Non-positive Tsys is a placeholder, not a measurement: flag, never smooth.
            invalid = (values <= 0.0) & ~flags
            n_invalid = int(invalid.sum())
            flags |= invalid

            n_replaced = n_smoothed = 0
            groups = np.unique(np.stack([antenna_ids, spw_ids, field_ids]), axis=1).T
            for antenna, spw, field in groups:
                rows = np.where((antenna_ids == antenna) & (spw_ids == spw) & (field_ids == field))[0]
                if rows.size < 3:
                    continue
                order = rows[np.argsort(times[rows], kind="stable")]
                for par in range(values.shape[0]):
                    for chan in range(values.shape[1]):
                        series = values[par, chan, order]
                        usable = ~flags[par, chan, order]
                        if usable.sum() < 3:
                            continue
                        masked = np.where(usable, series, np.nan)
                        cleaned, replaced = despike(masked, threshold=threshold,
                                                    max_passes=max_passes, window=window)
                        fixed = replaced & np.isfinite(cleaned)
                        masked[fixed] = cleaned[fixed]
                        n_replaced += int(fixed.sum())
                        smoothed, changed = smooth_in_time(masked, times[order], window=time_window,
                                                           kind=smoothtype, min_points=min_points)
                        moved = (changed | fixed) & np.isfinite(smoothed)
                        values[par, chan, order[moved]] = smoothed[moved]
                        n_smoothed += int((changed & np.isfinite(smoothed)).sum())
            if n_replaced or n_invalid or n_smoothed:
                handle.putcol(param_column, values)
                handle.putcol("FLAG", flags)
                handle.flush()
        finally:
            handle.close()

        total = values.size
        n_fields = len(np.unique(field_ids))
        logger.info("smooth[{}]: flagged {} non-positive and de-spiked {} of {} solutions (>{:.0f} sigma MAD); "
                    "{} smoothed with a {:.0f} s running {} per antenna, subband, polarization and field "
                    "({} field(s))", table.cal_type, n_invalid, n_replaced, total, threshold, n_smoothed,
                    time_window, smoothtype, n_fields)
        if n_replaced > 0.1 * total:
            warnings.warn(f"{project_code}: {n_replaced / total:.0%} of the {table.cal_type} "
                          "solutions had to be de-spiked; check the table plot")
        return table

    def smooth_fringe(self, project_code: str, table: CalTable, *, mode: str = "clip",
                      window: float = 3600.0,
                      smoothtype: str = "median", parameters: tuple = FRINGE_SMOOTH_PARAMETERS,
                      min_points: int = 4, outlier_sigma: float = 5.0,
                      outlier_floor: Optional[dict] = None, auto_floor_sigma: float = 5.0,
                      outlier_action: str = "interpolate", n_neighbours: int = 2,
                      metadata: Optional[ObsMetadata] = None,
                      **kwargs) -> CalTable:
        """Clean a fringe table in time (outlier rejection, optionally smoothing); return the copy to apply.

        ``mode="clip"`` (default) works like AIPS ``SNSMO`` with only its clipping
        stage: a solution whose delay or rate departs from the local median by more
        than the threshold is rejected (by default *replaced* by a solution
        interpolated from the nearest good ones, see ``outlier_action``), and **every other solution keeps its own
        measured values**. The delay, rate and phase of a fringe solution are
        mutually consistent (the rate extrapolates the phase from the solution
        time), and the residual rate is *not* a slowly varying quantity: it carries
        real structure on the scale of a few scans. Replacing it with a long-window
        median erases the phase trends between calibrator scans.

        ``mode="smooth"`` additionally replaces each good solution of the selected
        ``parameters`` with the median/mean of its ``window`` (opt-in; only sensible
        for a parameter known to be smooth, e.g. the delay). ``mode="none"`` (or
        ``window <= 0``) applies the solved table unchanged.

        Thresholds: a solution is an outlier when it departs from the median of the
        other solutions in its window by more than ``outlier_sigma`` robust sigmas of
        that window **and** by more than a per-parameter floor. A floor given as
        ``"auto"`` (the default) is measured from the data: the leave-one-out
        residuals of every series in the table are pooled and the floor is
        ``auto_floor_sigma`` times their MAD scatter, i.e. the characteristic
        variability of that parameter on this experiment. A number (ns for the delay,
        s/s for the rate) fixes it. Solutions are grouped per antenna, subband,
        polarization *and field* (the residual delay depends on direction); the
        window is widened per series so it always holds enough solutions to judge a
        sparsely sampled field. The phase is never smoothed (it wraps), flagged
        solutions take no part, and the original table stays on disk for comparison.

        Parameters
        ----------
        project_code : str
            Project code (the cleaned table is written next to the original).
        table : CalTable
            The fringe table to clean; not modified.
        mode : str
            ``"clip"``, ``"smooth"`` or ``"none"``.
        window : float
            Full width of the centred window in seconds (``[calibration.mbd_smooth].window``).
        smoothtype : str
            ``"median"`` (default) or ``"mean"``; only used by ``mode="smooth"``.
        parameters : tuple of str
            Fringe Jones parameters to test (and smooth in ``"smooth"`` mode); names
            of :data:`FRINGE_PARAMETERS`. Defaults to the delay and the rate.
        min_points : int
            Minimum number of other usable solutions needed to judge (or smooth) one.
        outlier_sigma : float
            Local robust-sigma cut; <= 0 disables the rejection.
        outlier_floor : dict, optional
            Per parameter name: ``"auto"`` or a minimum departure in table units.
            Missing names are ``"auto"``.
        auto_floor_sigma : float
            Multiple of the pooled residual scatter used for an ``"auto"`` floor.
        outlier_action : str
            ``"interpolate"`` (default) replaces a rejected solution by one interpolated
            from up to ``n_neighbours`` good solutions on each side of it (delay, rate and
            dispersion linearly, phase from the rate-advanced neighbours), so the target
            data it brackets are kept; it stays flagged only when no good neighbour exists.
            ``"flag"`` flags it instead, which also flags the data around it when applied.
        n_neighbours : int
            Good solutions used on each side for the interpolation.
        metadata : ObsMetadata, optional
            Unused; accepted so the call site can forward it like the other steps.

        Returns
        -------
        CalTable
            A table of the same ``cal_type`` pointing at ``<code>.<type>_smooth``
            (kept for the name the rest of the pipeline expects), carrying over the
            field mapping, interpolation and spw map. The input table is returned
            unchanged when nothing was changed or flagged.
        """
        from ..statistics import (auto_outlier_floor, interpolate_fringe_solution, outliers_in_time,
                                  residuals_in_time, smooth_in_time)

        mode = str(mode).lower()
        if mode not in ("clip", "smooth", "none"):
            raise BackendError(f"{project_code}: unknown mbd_smooth mode {mode!r}; use clip, smooth or none")
        source = Path(table.path)
        if not source.is_dir():
            raise BackendError(f"{project_code}: calibration table {source} not found")
        offsets = {name: FRINGE_PARAMETERS[name] for name in parameters if name in FRINGE_PARAMETERS}
        unknown = [name for name in parameters if name not in FRINGE_PARAMETERS]
        if unknown:
            raise BackendError(f"{project_code}: unknown fringe parameter(s) {', '.join(unknown)}; "
                               f"known: {', '.join(FRINGE_PARAMETERS)}")
        if mode == "none" or window <= 0 or not offsets:
            logger.info("smooth_fringe[{}]: disabled (mode={}, window={:g} s, parameters={}); applying the "
                        "unsmoothed table", table.cal_type, mode, window, ",".join(parameters) or "none")
            return table
        target = source.with_name(f"{source.name}_smooth")
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)

        requested = dict(outlier_floor or {})
        action = str(outlier_action).lower()
        if action not in ("interpolate", "flag"):
            raise BackendError(f"{project_code}: outlier_action must be 'interpolate' or 'flag', got {outlier_action!r}")
        f_ref_by_spw = {}
        sub = self.backend.tools.table()
        if sub.open(str(target / "SPECTRAL_WINDOW")):
            try:
                chan_freq = np.asarray(sub.getcol("CHAN_FREQ"), dtype=float)     # (nchan, nspw)
                for spw_index in range(chan_freq.shape[1]):
                    f_ref_by_spw[spw_index] = float(chan_freq[chan_freq.shape[0] // 2, spw_index])
            finally:
                sub.close()

        handle = self.backend.tools.table()
        if not handle.open(str(target), nomodify=False):
            raise BackendError(f"could not open {target} for writing")
        try:
            values = np.asarray(handle.getcol("FPARAM")).astype(float)   # (nparam, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            times = np.asarray(handle.getcol("TIME")).astype(float)
            antenna_ids = np.asarray(handle.getcol("ANTENNA1"))
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            field_ids = np.asarray(handle.getcol("FIELD_ID"))
            try:
                formal = np.asarray(handle.getcol("PARAMERR")).astype(float)
            except Exception:  # noqa: BLE001 - older tables carry no formal errors
                formal = None
            n_param = values.shape[0]
            stride = 4 if n_param % 4 == 0 else n_param
            n_pol = max(1, n_param // stride)

            # Series = one antenna, subband, field, polarization and channel.
            series_list = []
            for antenna in np.unique(antenna_ids):
                for spw in np.unique(spw_ids):
                    for field in np.unique(field_ids):
                        rows = np.flatnonzero((antenna_ids == antenna) & (spw_ids == spw)
                                              & (field_ids == field))
                        if rows.size < 2:
                            continue
                        order = rows[np.argsort(times[rows])]
                        spacing = float(np.median(np.diff(times[order]))) if order.size > 1 else 0.0
                        # Wide enough to hold min_points neighbours of a sparsely sampled field.
                        eff_window = max(float(window), (max(1, int(min_points)) + 1) * spacing)
                        for pol in range(n_pol):
                            for channel in range(values.shape[1]):
                                series_list.append((order, pol, channel, eff_window, int(spw)))

            def column(order, pol, channel, name):
                index = pol * stride + offsets[name]
                if index >= n_param:
                    return index, np.full(order.size, np.nan)
                return index, np.where(flags[index, channel, order], np.nan, values[index, channel, order])

            # Floors: "auto" (default) is learnt from the pooled residuals of every series.
            floors = {}
            for name in offsets:
                setting = requested.get(name, "auto")
                if isinstance(setting, str):
                    if setting.lower() != "auto":
                        raise BackendError(f"{project_code}: outlier_floor.{name} must be a number or 'auto'")
                    residuals = []
                    for order, pol, channel, eff, _spw in series_list:
                        index, series = column(order, pol, channel, name)
                        if index < n_param:
                            residuals.append(residuals_in_time(series, times[order], window=eff,
                                                               min_points=min_points))
                    floors[name] = auto_outlier_floor(residuals, n_sigma=auto_floor_sigma)
                    # Never below a few formal errors of the solver: a residual (second-pass) fit
                    # can scatter far less than its own measurement uncertainty, and a departure
                    # smaller than that is not an outlier but noise.
                    if formal is not None and formal.shape == values.shape:
                        errs = np.concatenate([formal[pol * stride + offsets[name]][~flags[pol * stride + offsets[name]]]
                                               for pol in range(n_pol) if pol * stride + offsets[name] < n_param])
                        errs = errs[np.isfinite(errs) & (errs > 0)]
                        if errs.size:
                            floors[name] = max(floors[name], auto_floor_sigma * float(np.median(errs)))
                    source_note = "auto"
                else:
                    floors[name] = float(setting)
                    source_note = "fixed"
                logger.info("smooth_fringe[{}]: outlier floor {} = {:.3g} ({})", table.cal_type, name,
                            floors[name], source_note)

            n_changed, n_total, n_rejected, n_interpolated = 0, 0, 0, 0
            for order, pol, channel, eff, spw_id in series_list:
                first, last = pol * stride, min(n_param, (pol + 1) * stride)
                bad = np.zeros(order.size, dtype=bool)
                for name in offsets:
                    index, series = column(order, pol, channel, name)
                    if index >= n_param:
                        continue
                    bad |= outliers_in_time(series, times[order], window=eff, threshold=outlier_sigma,
                                            min_points=min_points, floor=floors[name])
                if bad.any():
                    n_rejected += int(bad.sum())
                    if action == "interpolate" and last - first == 4 and spw_id in f_ref_by_spw:
                        block = values[first:last, channel, order].T            # (n, 4) original values
                        usable = ~flags[first, channel, order] & ~bad
                        replaced = {}
                        for position in np.flatnonzero(bad):
                            if flags[first, channel, order[position]]:
                                continue
                            new = interpolate_fringe_solution(
                                int(position), times[order], block, usable,
                                f_ref_hz=f_ref_by_spw[spw_id], n_neighbours=n_neighbours)
                            if new is not None:
                                replaced[position] = new
                        for position, new in replaced.items():
                            values[first:last, channel, order[position]] = new
                            n_interpolated += 1
                        for position in np.flatnonzero(bad):
                            if position not in replaced:
                                flags[first:last, channel, order[position]] = True
                    else:
                        flags[first:last, channel, order[bad]] = True
                for name in offsets:
                    index, series = column(order, pol, channel, name)
                    if index >= n_param:
                        continue
                    n_total += int(np.isfinite(series).sum())
                    if mode != "smooth":
                        continue
                    smoothed, changed = smooth_in_time(series, times[order], window=window,
                                                       kind=smoothtype, min_points=min_points)
                    moved = changed & np.isfinite(smoothed)
                    values[index, channel, order[moved]] = smoothed[moved]
                    n_changed += int(moved.sum())
            handle.putcol("FPARAM", values)
            handle.putcol("FLAG", flags)
            handle.flush()
        finally:
            handle.close()

        logger.info("smooth_fringe[{}]: mode={}; {} outlier solution(s) rejected (> {:g} sigma and above the "
                    "floor), {} replaced by interpolation from {} neighbour(s) per side, the rest flagged; "
                    "{} of {} {} value(s) replaced by a {:g} s {} -> {}", table.cal_type, mode,
                    n_rejected, outlier_sigma, n_interpolated, n_neighbours, n_changed, n_total,
                    "/".join(offsets), window, smoothtype, target.name)
        if not n_total:
            warnings.warn(f"{project_code}: the {table.cal_type} table has no unflagged solution to "
                          "check; applying it unchanged")
            shutil.rmtree(target, ignore_errors=True)
            return table
        if not n_rejected and not n_changed:
            shutil.rmtree(target, ignore_errors=True)
            return table
        return CalTable(cal_type=table.cal_type, path=str(target), field=table.field,
                        gainfield=table.gainfield, interp=table.interp, spwmap=list(table.spwmap),
                        snr=self._median_table_snr(target), calwt=table.calwt,
                        apply_to=table.apply_to)

    def initial_calibration(self, project_code: str, field: str, refant: str, *,
                            scans: Optional[list] = None, gaintable: Optional[list] = None,
                            channel_fraction: float = 0.8, solint: str = "inf",
                            minsnr: float = 20.0, metadata: Optional[ObsMetadata] = None,
                            suffix: str = "sbd", stages: Optional[list] = None,
                            max_window_sec: float = 120.0, callib: bool = False,
                            relay_km: float = 3000.0, relay_candidates: int = 3,
                            **kwargs) -> CalTable:
        """Single-band (instrumental) delay calibration: one time-constant solution per antenna.

        Solves one delay per antenna, subband and polarization with the rates
        forced to zero: the instrumental delay is a fixed property of the signal
        path, so letting the rate float only adds noise. Only the central
        ``channel_fraction`` of each subband is used, since the edges roll off
        and have not been bandpass-corrected yet. The solve uses a *single* scan
        and at most ``max_window_sec`` of it: several scans would give several
        solutions in time and the applied phases would not be continuous. When
        ``stages`` chains more than one scan (no scan detects every antenna), the
        later stages are re-based onto the first reference; see :meth:`_staged_sbd`.

        Parameters
        ----------
        project_code : str
            Project code.
        field : str
            Calibrator field(s) to solve on.
        refant : str
            Reference antenna, or a comma-separated fallback chain.
        scans : list, optional
            Scan numbers to restrict the solve to (from the scan selection).
        gaintable : list, optional
            Prior calibration tables to apply on the fly.
        channel_fraction : float
            Fraction of central channels per subband to use.
        solint : str
            Solution interval; ``"inf"`` gives one solution per scan.
        minsnr : float
            Minimum SNR for a solution to be kept.
        suffix : str
            Table name suffix, so the post-bandpass re-run can be kept separately.
        stages : list of dict, optional
            ``[{"scan", "antennas", "refant"}, ...]`` from ``selection.plan_sbd_stages``.
        max_window_sec : float
            Longest stretch of a scan used for the solve (centred in the scan).
        callib : bool
            Use a CASA cal-library file for the on-the-fly priors instead of
            explicit parallel lists.
        relay_km, relay_candidates
            An antenna that observed the (first) solve scan but has no solution
            in the end is solved on that scan against a nearby antenna that has
            one (the ``relay_candidates`` nearest within ``relay_km``), and
            re-based onto the main reference through it like a later stage
            (:meth:`_relay_sbd`). 0 disables it.

        Returns
        -------
        CalTable
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        spw = self._solve_spw(meta, channel_fraction)
        table_path = self.backend.caldir() / f"{project_code}.{suffix}"
        base = {"field": field, "spw": spw, "solint": solint, "zerorates": True, "minsnr": minsnr,
                "corrdepflags": True, "parang": True}
        if not stages:
            # No plan: one solve over the requested scans (or the whole field).
            params = dict(base, caltable=str(table_path), refant=self.refant_chain(meta, refant))
            if scans:
                params["scan"] = ",".join(str(s) for s in scans)
                params["timerange"] = self._solve_window(meta, scans[0], max_window_sec) if len(scans) == 1 else ""
            logger.info("initial_calibration[{}]: fringefit field={} scans={} timerange={} spw={} minsnr={}",
                        suffix, field, params.get("scan", "all"), params.get("timerange") or "all", spw, minsnr)
            self._fringefit(project_code, params, gaintable, field=field, callib=callib)
        else:
            self._staged_sbd(project_code, meta, stages, base, table_path, gaintable,
                             max_window_sec, suffix, callib=callib)
        first_scan = int(stages[0]["scan"]) if stages else (int(scans[0]) if scans and len(scans) == 1 else None)
        if relay_km and relay_candidates and first_scan is not None:
            self._relay_sbd(project_code, meta, base, table_path, gaintable, first_scan, max_window_sec, suffix,
                            max_km=float(relay_km), candidates=int(relay_candidates), callib=callib,
                            selected=list(stages[0]["antennas"]) if stages and stages[0].get("antennas") else None)
        return CalTable(cal_type=suffix, path=str(table_path), field=field, interp="nearest",
                        snr=self._median_table_snr(table_path))

    def _relay_sbd(self, project_code: str, meta: ObsMetadata, base: dict, table_path: Path,
                   gaintable: Optional[list], scan_number: int, max_window_sec: float, suffix: str, *,
                   max_km: float, candidates: int, callib: bool = False,
                   selected: Optional[list[str]] = None) -> list[str]:
        """Solve the instrumental delay of antennas left without one through a nearby solved antenna.

        The antennas that observed ``scan_number`` (the SBD scan, or the first stage's) but hold no unflagged
        solution in ``table_path`` are fringe-fitted on that scan against each of the ``candidates`` nearest
        antennas within ``max_km`` that have one, on the baselines among them only; the first relay that solves
        an antenna in some subband is re-based onto the main reference with :meth:`_rebase_and_append` (the relay's
        own solution is added, exactly as for a later stage of a staged SBD). ``selected``: the antennas the stage
        solved for (the instrumental selection); the others have no usable data on the scan and are not tried
        (RSM07: three e-MERLIN stations outside the selection took six solves that could only find no data).
        Returns the antennas solved so.
        """
        from ..relays import relay_candidates
        if not table_path.is_dir():
            return []
        scan = next((s for s in meta.scans if s.scan_number == int(scan_number)), None)
        if scan is None:
            return []
        solved = self._solved_scans(table_path)
        have = {name for name, scans in solved.items() if scans}
        missing = sorted(a for a in scan.antennas if a not in have and (selected is None or a in selected))
        if not missing or not have:
            return []
        antennas = meta.antennas.values() if isinstance(meta.antennas, dict) else meta.antennas
        positions = {a.name: a.position for a in antennas}
        field = self._field_of_scan(meta, scan_number) or base.get("field", "")
        done: list[str] = []
        for name in missing:
            options = relay_candidates(name, set(), positions, {a: solved[a] for a in have if a in scan.antennas},
                                       set(missing), max_km=max_km, keep_fraction=0.0, limit=candidates)
            if not options:
                logger.info("initial_calibration[{}]: {} has no solution and no solved antenna within {:g} km to "
                            "relay it", suffix, name, max_km)
                continue
            for distance, relay in options:
                target = table_path.with_name(f"{table_path.name}.relay_{name}")
                params = dict(base, field=field, caltable=str(target), scan=str(scan_number), refant=relay,
                              antenna=f"{name},{relay}&",
                              timerange=self._stage_window(project_code, meta, scan_number, relay, [name],
                                                           max_window_sec))
                try:
                    self._fringefit(project_code, params, gaintable, field=field, callib=callib)
                    real, _ = self._referenced_solutions(target)
                    if not real.get(name):
                        logger.info("initial_calibration[{}]: {} not detected against {} ({:.0f} km) on scan {} "
                                    "either", suffix, name, relay, distance, scan_number)
                        continue
                    added = self._rebase_and_append(table_path, target, meta, relay, [name])
                except BackendError as exc:
                    if _no_data(exc):
                        logger.info("initial_calibration[{}]: {} has no unflagged data on scan {}: nothing to relay",
                                    suffix, name, scan_number)
                        break
                    logger.info("initial_calibration[{}]: relay solve of {} through {} failed ({})", suffix, name,
                                relay, exc)
                    continue
                finally:
                    shutil.rmtree(target, ignore_errors=True)
                if added:
                    done.append(name)
                    logger.info("initial_calibration[{}]: {} had no solution on scan {}; detected against {} "
                                "({:.0f} km away): {} solution row(s) re-based through it onto the main reference",
                                suffix, name, scan_number, relay, distance, added)
                    warnings.warn(f"{project_code}: {name} has no instrumental delay against the reference on scan "
                                  f"{scan_number}; solved through {relay} ({distance:.0f} km away)",
                                  key=(project_code, "sbd-relay", suffix, name))
                    break
        return done

    def _field_of_scan(self, meta: ObsMetadata, scan_number: int) -> str:
        """Return the source observed in a scan ("" when the metadata does not list it)."""
        scan = next((s for s in meta.scans if s.scan_number == int(scan_number)), None)
        return scan.source if scan is not None else ""

    def _solve_window(self, meta: ObsMetadata, scan_number: int, max_window_sec: float) -> str:
        """CASA ``timerange`` for the central ``max_window_sec`` of a scan ("" = whole scan when shorter)."""
        scan = next((s for s in meta.scans if s.scan_number == scan_number), None)
        if scan is None or scan.duration_sec <= max_window_sec or max_window_sec <= 0:
            return ""
        mid = 0.5 * (scan.time_start + scan.time_end)
        start, end = mid - max_window_sec / 2.0, mid + max_window_sec / 2.0
        return self._timerange(start, end)

    @staticmethod
    def _timerange(start: float, end: float) -> str:
        """CASA ``timerange`` string for MJD seconds ``start``-``end``, with fractional seconds (``hh:mm:ss.s``).

        Tenths of a second are kept so a slid solve window (:meth:`_stage_window`) is not truncated; CASA
        accepts ``YYYY/MM/DD/hh:mm:ss.s``.
        """
        epoch = dt.datetime(1858, 11, 17)

        def stamp(seconds: float) -> str:
            moment = epoch + dt.timedelta(seconds=round(float(seconds), 1))
            return f"{moment.strftime('%Y/%m/%d/%H:%M:%S')}.{moment.microsecond // 100_000}"

        return f"{stamp(start)}~{stamp(end)}"

    def _usable_rows(self, project_code: str, scan_number: int, ref: int,
                     others: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Time [MJD s] and unflagged fraction of the rows of a scan on the baselines between antenna ``ref`` and
        ``others`` (antenna ids). Engine hook: the dask-ms backend reads them natively."""
        listed = ",".join(str(i) for i in others)
        query = (f"SCAN_NUMBER=={scan_number} && ANTENNA1!=ANTENNA2 && "
                 f"((ANTENNA1=={ref} && ANTENNA2 IN [{listed}]) || (ANTENNA2=={ref} && ANTENNA1 IN [{listed}]))")
        table = self.backend.tools.table()
        if not table.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"{project_code}: could not open the measurement set to place the solve window")
        try:
            selected = table.query(query, columns="TIME, FLAG_ROW, ntrue(FLAG)/nelements(FLAG) AS FLAGGED")
            try:
                if selected.nrows() == 0:
                    return np.zeros(0), np.zeros(0)
                good = 1.0 - np.asarray(selected.getcol("FLAGGED"), dtype=float)
                good[np.asarray(selected.getcol("FLAG_ROW"), dtype=bool)] = 0.0
                return np.asarray(selected.getcol("TIME"), dtype=float), good
            finally:
                selected.close()
        finally:
            table.close()

    def _stage_window(self, project_code: str, meta: ObsMetadata, scan_number: int, refant: str,
                      antennas: list[str], max_window_sec: float) -> str:
        """CASA ``timerange`` of the ``max_window_sec`` of a scan with most unflagged data on the refant baselines.

        On a staggered schedule the antennas of one scan need not observe all of it (in GL048 scan 362 lasts
        13:08-13:21 for some stations but YY, the reference, stops at 13:12), so the centre of the scan can
        hold no data of the stage's reference antenna at all. The window is slid over the scan to the
        position that keeps most unflagged visibilities on the baselines from ``refant`` to ``antennas``;
        when none of them has data the central window (:meth:`_solve_window`) is kept.
        """
        central = self._solve_window(meta, scan_number, max_window_sec)
        if not central:
            return central
        names = list(meta.antennas)
        if refant not in names:
            return central
        ref = names.index(refant)
        others = sorted({names.index(a) for a in antennas if a in names} - {ref})
        if not others:
            return central
        times, good = self._usable_rows(project_code, int(scan_number), ref, others)
        if not times.size:
            return central
        epochs, inverse = np.unique(times, return_inverse=True)
        weight = np.bincount(inverse, weights=good)
        if weight.sum() <= 0:
            return central
        # Data within [epochs[i], epochs[i] + max_window_sec) for every start i; take the best start.
        cumulative = np.concatenate([[0.0], np.cumsum(weight)])
        ends = np.searchsorted(epochs, epochs + max_window_sec, side="left")
        totals = cumulative[ends] - cumulative[np.arange(len(epochs))]
        best = int(np.argmax(totals))
        scan = next(s for s in meta.scans if s.scan_number == int(scan_number))
        central_start = 0.5 * (scan.time_start + scan.time_end) - max_window_sec / 2.0
        held = weight[(epochs >= central_start) & (epochs < central_start + max_window_sec)].sum()
        if held >= 0.95 * totals[best]:
            return central
        window = self._timerange(epochs[best] - 0.5, epochs[best] + max_window_sec - 0.5)
        logger.info("initial_calibration: scan {} solve window moved to {}: the central window {} holds {:.0%} "
                    "of the unflagged data the best window has on the baselines to {}", scan_number, window,
                    central, held / totals[best], refant)
        return window

    def _staged_sbd(self, project_code: str, meta: ObsMetadata, stages: list[dict], base: dict,
                    table_path: Path, gaintable: Optional[list], max_window_sec: float, suffix: str,
                    *, callib: bool = False) -> None:
        """Solve the single-band delay stage by stage and merge into one table.

        Stage 1 solves on its scan for its antennas, referenced to its refant, and
        becomes ``table_path``. Every later stage solves only the baselines among
        its new antennas plus its refant (an antenna already solved), on its own
        scan, into a temporary table. Those solutions are referenced to that
        stage's refant, so the refant's own stage-1 solution is added to them
        (phase, delay and dispersive delay) before the rows are appended, which
        puts every antenna on the stage-1 reference. A stage marked
        ``independent`` (a sub-array that shares no baseline with the antennas
        solved so far) keeps its own reference and is appended unchanged.
        Nothing is applied to the data in between and nothing is flagged: the
        priors are attached on the fly for all stages alike.
        """
        solved: set[str] = set()
        for index, stage in enumerate(stages):
            first = index == 0
            independent = bool(stage.get("independent")) and not first
            antennas = list(stage["antennas"])
            if not first and not independent:
                # Every antenna already solved that observes this scan joins the solve: its baselines make the
                # global fit of the new antennas stronger (GL048 scan 1240: UR alone with CD, the refant, barely
                # detects; UR to the KVN antennas has SNR ~250). Only the new antennas' rows are kept.
                scan = next((s for s in meta.scans if s.scan_number == int(stage["scan"])), None)
                helpers = [a for a in (scan.antennas if scan else []) if a in solved and a not in antennas]
                stage = dict(stage, refant=self._best_solved_reference(table_path, stage["refant"], helpers))
                antennas += [a for a in helpers if a not in antennas]
            if not first and stage["refant"] not in antennas:
                antennas.append(stage["refant"])
            solved.update(stage["antennas"])
            solved.add(stage["refant"])
            target = table_path if first else table_path.with_name(f"{table_path.name}.stage{index + 1}")
            # The field must match the stage's own scan: stages may come from different
            # sources (the brightest source need not detect every antenna), and a field
            # that excludes the stage's source selects no data at all.
            field = self._field_of_scan(meta, stage["scan"]) or base.get("field", "")
            params = dict(base, field=field, caltable=str(target), scan=str(stage["scan"]),
                          refant=stage["refant"], antenna=",".join(antennas) + "&",
                          timerange=self._stage_window(project_code, meta, stage["scan"], stage["refant"],
                                                       antennas, max_window_sec))
            logger.info("initial_calibration[{}] stage {}/{}: fringefit field={} scan={} timerange={} "
                        "antennas={} refant={}", suffix, index + 1, len(stages), field, stage["scan"],
                        params["timerange"] or "whole scan", ",".join(antennas), stage["refant"])
            self._fringefit(project_code, params, gaintable, field=field, callib=callib)
            if independent:
                added = self._rebase_and_append(table_path, target, meta, stage["refant"], stage["antennas"],
                                                rebase=False)
                shutil.rmtree(target, ignore_errors=True)
                logger.info("initial_calibration[{}] stage {}: {} solution row(s) of a separate sub-array "
                            "(own reference {}) appended", suffix, index + 1, added, stage["refant"])
            elif not first:
                added = self._rebase_and_append(table_path, target, meta, stage["refant"], stage["antennas"])
                shutil.rmtree(target, ignore_errors=True)
                logger.info("initial_calibration[{}] stage {}: {} solution row(s) re-based onto the stage-1 "
                            "reference and appended", suffix, index + 1, added)

    def _best_solved_reference(self, main_path: Path, planned: str, candidates: list[str]) -> str:
        """The already-solved antenna with the fewest flagged solutions in ``main_path`` (``planned`` on a tie).

        The reference of a later stage must have data in every subband it solves: one that records only part
        of the band (CD on GL048: 8 of 16 subbands) leaves the rest of the stage without a reference, and those
        subbands are not solved at all. Its solutions so far tell how much of the band it covers.
        """
        names = [planned] + [c for c in candidates if c != planned]
        if len(names) == 1:
            return planned
        table = self.backend.tools.table()
        table.open(str(main_path / "ANTENNA"))
        try:
            antenna_names = [str(n) for n in table.getcol("NAME")]
        finally:
            table.close()
        table.open(str(main_path))
        try:
            antenna_ids = np.asarray(table.getcol("ANTENNA1"))
            flags = np.asarray(table.getcol("FLAG")).astype(bool)   # (npar, nchan, nrow)
        finally:
            table.close()
        flagged = {}
        for name in names:
            rows = antenna_ids == antenna_names.index(name) if name in antenna_names else np.zeros(0, bool)
            flagged[name] = float(flags[..., rows].mean()) if rows.any() else 1.0
        best = min(names, key=lambda n: (round(flagged[n], 3), names.index(n)))
        if best != planned:
            logger.info("initial_calibration: stage reference {} instead of {} ({:.0%} vs {:.0%} of its solutions "
                        "flagged so far)", best, planned, flagged[best], flagged[planned])
        return best

    def _rebase_and_append(self, main_path: Path, stage_path: Path, meta: ObsMetadata, refant: str,
                           antennas: list[str], *, rebase: bool = True) -> int:
        """Append ``stage_path`` rows for ``antennas`` to ``main_path``, re-based onto the main reference.

        A fringe table stores per row FPARAM ``(4 * npol, 1)`` = (phase, delay,
        rate, dispersive) per polarization, relative to the row's reference
        antenna. Adding the ``refant`` row of the main table (same subband)
        to each stage row expresses it relative to the main table's reference.
        Rows of the stage refant itself (zero by construction) are dropped unless
        it is one of ``antennas``. With ``rebase=False`` (a separate sub-array)
        the rows are appended as solved, on their own reference.
        """
        table = self.backend.tools.table()
        if not table.open(str(main_path / "ANTENNA")):
            raise BackendError(f"could not open {main_path / 'ANTENNA'}")
        try:
            names = [str(n) for n in table.getcol("NAME")]
        finally:
            table.close()
        wanted = {names.index(a) for a in antennas if a in names}
        if refant not in names:
            raise BackendError(f"stage reference antenna {refant!r} is not in the ANTENNA table of {main_path.name} "
                               f"({', '.join(names)})")
        ref_id = names.index(refant)
        if not table.open(str(main_path)):
            raise BackendError(f"could not open {main_path}")
        try:
            main_ant = np.asarray(table.getcol("ANTENNA1"))
            main_spw = np.asarray(table.getcol("SPECTRAL_WINDOW_ID"))
            main_par = np.asarray(table.getcol("FPARAM"))          # (npar, nchan, nrow)
            main_flag = np.asarray(table.getcol("FLAG"))
            main_ref = np.asarray(table.getcol("ANTENNA2"))
        finally:
            table.close()
        offsets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for row in np.where(main_ant == ref_id)[0]:
            offsets[int(main_spw[row])] = (main_par[:, :, row], main_flag[:, :, row])
        if not offsets and rebase:
            raise BackendError(f"stage reference antenna {refant} has no solution in {main_path.name}")
        main_reference = int(np.bincount(main_ref[main_ref >= 0]).argmax()) if np.any(main_ref >= 0) else ref_id

        if not table.open(str(stage_path), nomodify=False):
            raise BackendError(f"could not open {stage_path} for writing")
        try:
            ant = np.asarray(table.getcol("ANTENNA1"))
            spw = np.asarray(table.getcol("SPECTRAL_WINDOW_ID"))
            par = np.asarray(table.getcol("FPARAM"))
            flag = np.asarray(table.getcol("FLAG"))
            npol, npar = _fringe_param_layout(par.shape[0])
            keep = [r for r in range(len(ant)) if int(ant[r]) in wanted and (not rebase or int(spw[r]) in offsets)]
            lost: dict[str, int] = {}          # "ANT spw S pol P" -> cells flagged only because the reference is
            for row in keep if rebase else []:
                ref_par, ref_flag = offsets[int(spw[row])]
                newly = np.asarray(ref_flag, dtype=bool) & ~np.asarray(flag[:, :, row], dtype=bool)
                for index in np.flatnonzero(newly.any(axis=1)):
                    label = f"{names[int(ant[row])]} spw {int(spw[row])} pol {int(index) // npar}"
                    lost[label] = lost.get(label, 0) + int(newly[index].sum())
                par[:, :, row] += ref_par
                flag[:, :, row] |= ref_flag
            if lost:
                logger.warning("{}: {} solution cell(s) flagged because the stage reference {} is flagged in the main "
                               "table there: {}", stage_path.name, sum(lost.values()), refant, ", ".join(sorted(lost)))
            # Wrap the phase terms (the first parameter of each polarization) back into (-pi, pi].
            par[0::npar] = (par[0::npar] + np.pi) % (2 * np.pi) - np.pi
            # An antenna already in the main table is here for the polarization an earlier
            # stage could not give it: fill only what is still flagged there, never replace.
            existing = {(int(a), int(w)): r for r, (a, w) in enumerate(zip(main_ant, main_spw))}
            merged = [row for row in keep if (int(ant[row]), int(spw[row])) in existing]
            for row in merged:
                target = existing[(int(ant[row]), int(spw[row]))]
                fill = main_flag[:, :, target] & ~flag[:, :, row]
                main_par[:, :, target][fill] = par[:, :, row][fill]
                main_flag[:, :, target][fill] = False
            table.putcol("FPARAM", par)
            table.putcol("FLAG", flag)
            if rebase:
                table.putcol("ANTENNA2", np.full(len(ant), main_reference, dtype=main_ref.dtype))
            drop = [r for r in range(len(ant)) if r not in set(keep) or r in set(merged)]
            if drop:
                table.removerows(drop)
            table.flush()
            appended = table.nrows()
            if appended:
                table.copyrows(str(main_path))
        finally:
            table.close()
        if merged:
            if not table.open(str(main_path), nomodify=False):
                raise BackendError(f"could not open {main_path} for writing")
            try:
                # Rows appended above come after the ones read earlier, so those are untouched.
                table.putcol("FPARAM", main_par, 0, main_par.shape[2])
                table.putcol("FLAG", main_flag, 0, main_flag.shape[2])
                table.flush()
            finally:
                table.close()
        return int(appended + len(merged))

    def bandpass(self, project_code: str, field: str, refant: str, *,
                 scans: Optional[list] = None, gaintable: Optional[list] = None,
                 solint: str = "inf", combine: str = "scan,field", minsnr: float = 3.0,
                 solnorm: bool = True, fillgaps: int = 8, bandtype: str = "B",
                 metadata: Optional[ObsMetadata] = None, callib: bool = False,
                 **kwargs) -> CalTable:
        """Bandpass calibration on the same scan(s) used for the instrumental delay.

        Uses every channel (the point is to measure the band shape, including the
        edges) and normalises the result so the bandpass carries the shape but
        not the flux scale.

        Parameters
        ----------
        combine : str
            Axes combined before solving; ``"scan"`` lets several selected scans
            contribute to one solution.
        solnorm : bool
            Normalise each solution to unit mean amplitude.
        fillgaps : int
            Interpolate over flagged channel gaps up to this width (channels), so a
            few RFI-flagged channels do not punch holes in the band shape.
        bandtype : str
            ``"B"`` (per channel) or ``"BPOLY"`` (polynomial).
        callib : bool
            Use a CASA cal-library file for the on-the-fly priors instead of
            explicit parallel lists.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        table_path = self.backend.caldir() / f"{project_code}.bpass"
        # Solve into a temporary table and only swap it in on success. A re-solve
        # (second/third pass) can legitimately produce nothing when cumulative
        # flagging has left the fringe finder with too few unflagged antennas;
        # deleting the existing table up front would then leave the run with no
        # bandpass at all. Keeping the previous table lets the caller fall back.
        new_path = self.backend.caldir() / f"{project_code}.bpass.new"
        if new_path.exists():
            shutil.rmtree(new_path)
        params = {"vis": str(self.backend.ms_path(project_code)), "caltable": str(new_path),
                  "field": field, "solint": solint, "combine": combine, "solnorm": solnorm,
                  "refant": self.refant_chain(meta, refant), "minsnr": minsnr, "bandtype": bandtype,
                  "corrdepflags": True, "parang": True, "fillgaps": int(fillgaps)}
        minblperant = meta.min_baselines_per_antenna()
        if minblperant < 4:
            params["minblperant"] = minblperant
            logger.info("bandpass: minblperant={} (some subbands were recorded by only {} antennas)",
                        minblperant, minblperant + 1)
        if scans:
            params["scan"] = ",".join(str(s) for s in scans)
        params.update(self._prior_callib(project_code, gaintable, new_path,
                                           field=field, callib=callib))
        logger.info("bandpass: field={} scans={} solint={} combine={} (prior: {})",
                    field, params.get("scan", "all"), solint, combine,
                    ", ".join(t.cal_type for t in gaintable or []) or "none")
        try:
            self._run_bandpass_task(params)
        except RuntimeError as exc:
            if new_path.exists():
                shutil.rmtree(new_path)
            raise BackendError(f"{project_code}: bandpass failed (field={field!r}): {exc}") from exc
        if not new_path.is_dir():
            raise BackendError(f"{project_code}: bandpass produced no table (field={field!r}); "
                               "the solve interval had too few unflagged antennas")
        if self._all_flagged(new_path):
            # Checked before the swap: the previous pass's table must survive for the caller's fallback (RSM06A:
            # an all-flagged bandpass replaced the good one and the next fringe fit found no data at all).
            shutil.rmtree(new_path)
            raise BackendError(f"{project_code}: bandpass solved no unflagged solution (field={field!r}); no "
                               "reference antenna of the chain had a solution through the tables applied before it")
        # Success: replace the previous table atomically.
        if table_path.exists():
            shutil.rmtree(table_path)
        new_path.rename(table_path)
        return CalTable(cal_type="bpass", path=str(table_path), field=field,
                        interp="nearest,nearest", snr=self._median_table_snr(table_path))

    def fringefit(self, project_code: str, field: str, refant: str, *,
                  gaintable: Optional[list] = None, solint: str = "inf", combine: str = "spw",
                  minsnr: float = 5.0, zerorates: bool = False, suffix: str = "mbd",
                  dispersive: bool = False, channel_fraction: float = 0.8,
                  retry_minsnr: float = 3.0, retry_below: float = 0.5, max_delay_step: float = 0.0,
                  prior_scans: int = 3, prior_delay_window_ns: float = 2.0, prior_rate_window: float = 1e-12,
                  subarray_km: float = 300.0, relay_km: float = 3000.0, relay_candidates: int = 3,
                  metadata: Optional[ObsMetadata] = None, callib: bool = False,
                  **kwargs) -> CalTable:
        """Global (multi-band delay) fringe fit on the calibrators.

        Solves the time-variable phase, delay and delay rate left after the
        instrumental calibration. Combining the subbands (``combine='spw'``)
        pools the whole bandwidth into one solution, which is what makes weak
        calibrators detectable; the rates are solved for (unlike the SBD) because
        these residuals are atmospheric and vary through the observation.

        Because the solutions then live in a single subband, applying them needs
        an spw map pointing every subband at that one — built here from the table
        itself rather than assumed to be subband 0, since it is whichever subband
        the reference antenna actually had.

        Parameters
        ----------
        field : str
            Calibrator field(s) to solve on.
        refant : str
            Reference antenna or fallback chain.
        gaintable : list, optional
            Prior tables (Tsys, gain curve, SBD, bandpass).
        solint : str
            Solution interval; shorter tracks the atmosphere better but needs SNR.
        combine : str
            Axes combined before solving (``"spw"`` for the multi-band delay).
        minsnr : float
            Minimum SNR to keep a solution.
        dispersive : bool
            Also solve for the dispersive (ionospheric) delay. The ionosphere
            delays low frequencies more than high ones, so below roughly 6 GHz
            the residual is not a single non-dispersive delay and fitting one
            leaves a frequency-dependent phase behind. Adds a third free
            parameter, so it needs more SNR than a plain delay+rate solve.
        channel_fraction : float
            Fraction of central channels per subband used for the solve (the
            solution is applied to the whole band). 1.0 uses every channel.
        retry_minsnr, retry_below : float
            An antenna solved in fewer than ``retry_below`` of the scans of a
            calibrator it observed is fringe-fitted again on its unsolved scans
            with ``minsnr=retry_minsnr`` (see :meth:`_retry_weak_antennas`; each
            calibrator is judged on its own). Its lower-SNR solutions are kept
            only if they then cover at least that fraction of its scans *and*
            are real detections (``max_delay_step``); otherwise its data without
            a solution are flagged on apply. ``retry_minsnr=0`` (or not below
            ``minsnr``) disables the retry.
        max_delay_step : float
            Largest median change of a weak antenna's delay (ns) from one
            solution to the next for its solutions to count as detections; 0
            uses one delay-resolution element, 1 / total bandwidth. Noise peaks
            of the fringe search land anywhere in the search window (GL048: JB
            and UR jump ~130 ns between scans, at SNR 3 and SNR 5 alike, where a
            detected antenna moves by < 0.5 ns).
        prior_scans, prior_delay_window_ns, prior_rate_window
            Re-solve the intervals whose solution departs from the median of the
            antenna's previous ``prior_scans`` solutions on that field, searching
            the fringe peak around that median (+-window, ns and s/s) as well
            (:func:`vlbipy.solvers.fringefit.fringefit`; native engine only, CASA
            ignores them). 0 disables it.
        subarray_km : float
            Antennas still without solutions on a calibrator after the retry,
            within this distance of each other (single linkage), are fringe-fitted
            again among themselves with a reference antenna of their own: a
            calibrator resolved out on every longer baseline (scatter-broadened
            near the Galactic plane) still calibrates their mutual baselines
            (:mod:`vlbipy.subarrays`). 0 disables it.
        relay_km, relay_candidates
            An antenna still without solutions on a calibrator after the retry
            is fringe-fitted against a nearby antenna that *is* solved there
            (within ``relay_km``; the ``relay_candidates`` nearest are tried and
            the one that solves it on most scans is kept), on their mutual
            baselines; if detected on enough scans with consistent delays, the
            relay's own solution is added to its solutions, which puts it on the
            main reference (:mod:`vlbipy.relays`). Tried before the sub-arrays.
            0 disables it.
        callib : bool
            Use a CASA cal-library file for the on-the-fly priors instead of
            explicit parallel lists.
        delaywindow, ratewindow : list, optional
            Search-window limits of the fringe fit ([-w, +w] ns and mHz,
            ``[calibration.mbd]``). Restricting them cuts false detections
            on weak calibrators; unset keeps the whole window.

        Returns
        -------
        CalTable
            With ``spwmap`` filled in ready for apply.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        table_path = self.backend.caldir() / f"{project_code}.{suffix}"
        # Solve on the central channels only, like the SBD: the subband edges roll off and
        # their phase is the least trustworthy part of the band, so letting them into the
        # fit biases the delay. The solution is still applied to every channel.
        spw = self._solve_spw(meta, channel_fraction)
        params = {"caltable": str(table_path), "field": field, "spw": spw, "solint": solint,
                  "combine": combine, "zerorates": zerorates, "corrdepflags": True,
                  "refant": self.refant_chain(meta, refant), "minsnr": minsnr, "parang": True}
        for window in ("delaywindow", "ratewindow"):
            if kwargs.get(window) is not None:
                params[window] = kwargs[window]
        if int(prior_scans) > 0:
            params.update(prior_scans=int(prior_scans), prior_delay_window_ns=float(prior_delay_window_ns),
                          prior_rate_window=float(prior_rate_window))
        if dispersive:
            # paramactive = [delay, rate, dispersive delay]; zerorates is separate,
            # it zeroes the fitted rates in the output rather than not fitting them.
            params["paramactive"] = [True, True, True]
        logger.info("fringefit({}): field={} spw={} solint={} combine={} minsnr={} dispersive={} "
                    "(prior: {})", suffix, field, spw, solint, combine, minsnr, dispersive,
                    ", ".join(t.cal_type for t in gaintable or []) or "none")
        self._fringefit(project_code, params, gaintable, field=field, callib=callib)
        from ..relays import write_relays
        from ..subarrays import write_subarrays
        write_subarrays(table_path, {})
        write_relays(table_path, {})
        if retry_minsnr and float(retry_minsnr) < float(minsnr):
            bandwidth = float(getattr(meta.freq_setup, "total_bandwidth", 0.0) or 0.0)
            step = float(max_delay_step) or (1e9 / bandwidth if bandwidth > 0 else 0.0)
            self._retry_weak_antennas(project_code, params, gaintable, meta, field=field, callib=callib,
                                      minsnr=float(retry_minsnr), keep_fraction=float(retry_below),
                                      max_delay_step=step, subarray_km=float(subarray_km or 0.0),
                                      relay_km=float(relay_km or 0.0), relay_candidates=int(relay_candidates or 0))
        spwmap = self._combined_spwmap(table_path, meta) if "spw" in combine else []
        return CalTable(cal_type=suffix, path=str(table_path), field=field, interp="linear",
                        spwmap=spwmap, snr=self._median_table_snr(table_path))

    def _retry_weak_antennas(self, project_code: str, params: dict, gaintable: Optional[list],
                             meta: ObsMetadata, *, field: str, callib: bool, minsnr: float,
                             keep_fraction: float, max_delay_step: float = 0.0,
                             subarray_km: float = 0.0, relay_km: float = 0.0,
                             relay_candidates: int = 3) -> list[str]:
        """Re-solve antennas that lost most of their fringe solutions on a calibrator at a lower SNR threshold.

        A weak antenna on a weak phase calibrator has the data of every scan it
        has no solution for flagged by ``applycal``. The fringe fit is repeated
        on the scans those antennas have no solution for, with ``minsnr``
        lowered, and an antenna's new solutions are merged into the table only
        when it is then solved on at least ``keep_fraction`` of the scans it
        observed **and** its delays are consistent from one solution to the next
        (median step at most ``max_delay_step`` ns; 0 skips the test).

        The second condition is what tells detections from noise: a fringe
        search always finds *some* peak, and at SNR 3 one is found almost
        everywhere. On GL048 JB and UR went from 25-33% to 100% of their
        J1305-1033 scans "solved" at SNR 3, but their delays jumped by ~130 ns
        between consecutive scans - at SNR 5 as well. When the original
        solutions fail the delay test too, they are flagged (they would only
        transfer random phases to the target), so ``applycal`` flags the data
        they would calibrate rather than calibrating them with noise.

        An antenna solved on enough scans whose delays jump by more than
        ``max_delay_step`` is treated like one solved on few: noise peaks over
        the SNR limit in either hand had added up to 14 of 27 scans for an
        antenna not detected at all (13 the run before), which hid it from the
        re-solve and the relay.

        Every (antenna, calibrator source) pair is judged on its own, and only
        that source's solutions change. An antenna can be detected at SNR 300
        on the fringe finder and not at all on a phase calibrator that is
        resolved at 18 cm (RSM06B: JB, O8 and HH on J1512-0905 and J1832-1035;
        EM178: the e-MERLIN stations at SNR 7,600-154,000 on J2136+0041). Judged
        on all sources together, the phase calibrator's noise flagged their
        fringe-finder solutions as well, and the bandpass was left with too few
        antennas. Fewer than three solutions on a source cannot show a delay
        step, which is no evidence of noise: they are kept.

        An antenna still unsolved on a source, or solved there only by the
        lower-SNR re-solve, is then fringe-fitted against a nearby antenna the
        main solve did detect (``relay_km``, :meth:`_solve_relays`); detected,
        it takes that relay's solutions added to its own where it has none and
        in place of direct ones the relay fringe beats
        :data:`RELAY_REPLACE_SNR_RATIO` times, and stays on the main reference. The antennas still unsolved
        after that are grouped by distance
        (``subarray_km``) and each group is fringe-fitted on its own baselines
        with a reference antenna among them (:meth:`_solve_subarrays`); the
        members it detects take those solutions, and the groups are recorded in
        the table so the baselines between them are flagged downstream.

        Returns
        -------
        list of str
            The antennas whose lower-SNR solutions were adopted (on at least one source).
        """
        table_path = Path(params["caltable"])
        sources = {name for name in field.split(",") if name}
        observed: dict[tuple[str, str], set[int]] = {}
        for scan in meta.scans:
            if not sources or scan.source in sources:
                for name in scan.antennas:
                    observed.setdefault((name, scan.source), set()).add(int(scan.scan_number))
        solved = self._solved_scans(table_path)
        weak = {pair: scans for pair, scans in observed.items()
                if len(solved.get(pair[0], set()) & scans) < keep_fraction * len(scans)}
        # Noise peaks pass the SNR limit on a few scans in each hand: their union can reach keep_fraction of the scans,
        # and one scan more or less then decided whether the antenna was recovered. Delays that jump are noise as well.
        jumping = {}
        for source in sorted({source for _, source in observed}) if max_delay_step else ():
            scans = set().union(*(got for (_, src), got in observed.items() if src == source))
            series = self._delay_series(table_path, scans=scans)
            for name in sorted({key[0] for key in series}):
                step = self._median_delay_step({key: values for key, values in series.items() if key[0] == name})
                if (name, source) in observed and (name, source) not in weak and np.isfinite(step) \
                        and step > max_delay_step:
                    jumping[name, source] = observed[name, source]
                    logger.info("fringefit: on {}, {} is solved at SNR >= {:g} on {} of {} scans, but its delays jump "
                                "by {:.0f} ns between them (a detection: < {:.2f} ns): treated as not detected", source,
                                name, params["minsnr"], len(solved[name] & observed[name, source]),
                                len(observed[name, source]), step, max_delay_step)
        few = dict(weak)
        weak.update(jumping)
        if not weak:
            return []
        weak_sources = sorted({source for _, source in weak})
        for source in sorted({source for _, source in few}):
            logger.info("fringefit: on {}, solved at SNR >= {:g} on few of the scans observed: {}", source,
                        params["minsnr"], ", ".join(f"{name} {len(solved.get(name, set()) & scans)}/{len(scans)}"
                                                    for (name, src), scans in sorted(few.items()) if src == source))
        unsolved = {name: scans - solved.get(name, set()) for (name, _), scans in weak.items()}
        # Where the first solve had no data for an antenna at all (SNR 0: nothing on its baselines to the
        # reference) a lower threshold finds nothing either: only scans it found a peak on are solved again.
        # GG087A: DE, HO and MP, dead in that epoch, made the re-solve 225 of 320 scans, at 40-70% of the cost
        # of the solve itself, three times per fringe table, for no solution.
        peaks = self._peak_scans(table_path) if str(table_path) in self._native_fringe_tables else None
        if peaks is not None:
            empty = sorted(name for name, scans in unsolved.items() if scans and not scans & peaks.get(name, set()))
            if empty:
                logger.info("fringefit: no data to find a fringe in on the unsolved scans of {} (SNR 0): not "
                            "solved again at a lower SNR", ", ".join(empty))
            unsolved = {name: scans & peaks.get(name, set()) for name, scans in unsolved.items()}
        retry_scans = sorted(set().union(*unsolved.values()))
        retry_path = table_path.with_name(table_path.name + ".retry")
        retry = dict(params, caltable=str(retry_path), minsnr=minsnr, scan=",".join(map(str, retry_scans)))
        # Only weak scans are re-solved here: their neighbours in this run are no basis for a prediction.
        for name in NATIVE_FRINGEFIT_KEYS:
            retry.pop(name, None)
        weak_names = sorted({name for name, _ in weak})
        if retry_scans:
            logger.info("fringefit: retrying {} on their {} unsolved scan(s) with minsnr={:g}",
                        ", ".join(sorted(name for name, scans in unsolved.items() if scans)), len(retry_scans),
                        minsnr)
        scans_of = {source: set().union(*(scans for (_, src), scans in observed.items() if src == source))
                    for source in weak_sources}
        original = {source: self._delay_series(table_path, scans=scans_of[source]) for source in weak_sources}
        try:
            try:
                if not retry_scans:
                    raise _NothingToRetry
                self._fringefit(project_code, retry, gaintable, field=field, callib=callib)
                recovered = self._solved_scans(retry_path)
                retried = {source: self._delay_series(retry_path, scans=scans_of[source]) for source in weak_sources}
            except _NothingToRetry:
                recovered, retried = {}, {source: {} for source in weak_sources}
            except BackendError as exc:
                warnings.warn(f"{project_code}: the lower-SNR fringe fit of {', '.join(weak_names)} failed "
                              f"({exc}); judging them on their original solutions")
                recovered, retried = {}, {source: {} for source in weak_sources}
            adopted: dict[str, set[int]] = {}
            adopted_pairs: set[tuple[str, str]] = set()
            lost: dict[str, set[int]] = {}
            lost_on: dict[str, list[tuple[str, str]]] = {}
            kept_on: dict[str, list] = {}
            for (name, source), scans in sorted(weak.items()):
                before = solved.get(name, set()) & scans
                after = before | (recovered.get(name, set()) & scans)
                own = {key: series for key, series in original[source].items() if key[0] == name}
                new = {key: series for key, series in retried[source].items() if key[0] == name}
                # One solution per time: where both solves have one, the original (higher-SNR) one counts.
                merged = {key: list({**dict(new.get(key, [])), **dict(own.get(key, []))}.items())
                          for key in set(own) | set(new)}
                step = self._median_delay_step(merged)
                coherent = not max_delay_step or step <= max_delay_step
                if len(after) > len(before) and len(after) >= keep_fraction * len(scans) and coherent:
                    adopted.setdefault(name, set()).update(scans)
                    adopted_pairs.add((name, source))
                    logger.info("fringefit: {} recovered on {} at SNR >= {:g}: solved on {} of {} scan(s) (was {}), "
                                "delay steps {:.2f} ns; adopting its lower-SNR solutions there", name, source, minsnr,
                                len(after), len(scans), len(before), step)
                    continue
                own_step = self._median_delay_step(own)
                if max_delay_step and np.isfinite(own_step) and own_step > max_delay_step:
                    lost.setdefault(name, set()).update(scans)
                    lost_on.setdefault(source, []).append((name, f"{name} {own_step:.0f} ns"))
                else:
                    kept_on.setdefault(source, []).append((name, len(before), len(after), len(scans)))
            if adopted:
                merged_rows = self._merge_antenna_solutions(table_path, retry_path, adopted)
                logger.info("fringefit: {} solution row(s) of {} taken from the SNR >= {:g} re-solve",
                            merged_rows, ", ".join(sorted(adopted)), minsnr)
            if lost:
                kept = self._flag_antenna_solutions(table_path, lost, keep_snr=RELIABLE_FRINGE_SNR)
                if kept:
                    logger.info("fringefit: {} solution(s) of {} kept at SNR >= {:g} (real detections, e.g. on the "
                                "fringe finders)", kept, ", ".join(sorted(lost)), RELIABLE_FRINGE_SNR)
            recovered: set[tuple[str, str]] = set()
            if relay_km > 0 and relay_candidates > 0:
                # The pairs just adopted from the lower-SNR re-solve go too: their solutions are the marginal
                # ones a much stronger relay replaces (RELAY_REPLACE_SNR_RATIO).
                pending: dict[str, set[str]] = {}
                for name, source in weak:
                    pending.setdefault(source, set()).add(name)
                recovered |= self._solve_relays(project_code, params, gaintable, meta, pending, observed,
                                                callib=callib, keep_fraction=keep_fraction,
                                                max_delay_step=max_delay_step, max_km=relay_km,
                                                candidates=relay_candidates, peaks=peaks,
                                                replace_ratio=RELAY_REPLACE_SNR_RATIO)
            if subarray_km > 0:
                unsolved = {}
                for name, source in weak:
                    if (name, source) not in adopted_pairs and (name, source) not in recovered:
                        unsolved.setdefault(source, set()).add(name)
                recovered |= self._solve_subarrays(project_code, params, gaintable, meta, unsolved, observed,
                                                   callib=callib, keep_fraction=keep_fraction,
                                                   max_delay_step=max_delay_step, max_km=subarray_km)
            lost_on = {source: [text for name, text in items if (name, source) not in recovered]
                       for source, items in lost_on.items()}
            kept_on = {source: [item for item in items if (item[0], source) not in recovered]
                       for source, items in kept_on.items()}
            # Every calibration pass judges the antennas again: the summary keeps the last pass's numbers.
            for source, items in lost_on.items():
                if not items:
                    continue
                warnings.warn(f"{project_code}: not detected on {source} (median delay step between solutions at "
                              f"SNR >= {params['minsnr']:g}: {', '.join(items)}; a detection moves less than "
                              f"{max_delay_step:.2f} ns): their {source} solutions below SNR {RELIABLE_FRINGE_SNR:g} are "
                              "flagged, so the data they would calibrate are flagged on apply", key=(project_code, "fringe-noise", source))
            for source, items in kept_on.items():
                if not items:
                    continue
                if not any(solved_before or solved_after for _, solved_before, solved_after, _ in items):
                    warnings.warn(f"{project_code}: {source} is not detected by {', '.join(n for n, *_ in items)}, "
                                  f"even at SNR >= {minsnr:g}; their data calibrated from it are flagged on apply",
                                  key=(project_code, "fringe-few", source))
                    continue
                listed = ", ".join(f"{name} {solved_before}/{total}" for name, solved_before, _, total in items)
                warnings.warn(f"{project_code}: solved on few {source} scans, even at SNR >= {minsnr:g} "
                              f"(scans solved at SNR >= {params['minsnr']:g}: {listed}); the data without "
                              "a solution are flagged on apply", key=(project_code, "fringe-few", source))
            return sorted(adopted)
        finally:
            if retry_path.exists():
                shutil.rmtree(retry_path)

    def _solve_subarrays(self, project_code: str, params: dict, gaintable: Optional[list], meta: ObsMetadata,
                         unsolved: dict[str, set[str]], observed: dict[tuple[str, str], set[int]], *,
                         callib: bool, keep_fraction: float, max_delay_step: float,
                         max_km: float) -> set[tuple[str, str]]:
        """Fringe-fit the antennas a calibrator is not detected by among themselves, cluster by cluster.

        A calibrator resolved out on every baseline longer than a few hundred km is invisible on the
        baselines to a distant reference antenna, yet detected between nearby stations (EM178,
        J1832-1035 at 18 cm: the e-MERLIN stations at fringe SNR 30-130 among themselves, nothing to EF).
        The unsolved antennas of each source are clustered by distance (``max_km``, single linkage); each
        cluster is solved on its own baselines (``antenna='A,B,...&'``) on every scan of the source, with its
        members as the reference chain. Its members judged as in the retry - solved on ``keep_fraction`` of
        the scans they observed, delays consistent within ``max_delay_step`` - and the reference antennas their
        solutions use form a sub-array: their solutions on that source are replaced by the sub-array's, and
        the group is recorded in the table (:func:`vlbipy.subarrays.write_subarrays`), so the baselines
        between sub-arrays are flagged where these solutions are applied.

        Returns
        -------
        set of tuple
            ``(antenna, source)`` of every antenna that now has sub-array solutions on that source.
        """
        from ..subarrays import read_subarrays, station_clusters, write_subarrays
        table_path = Path(params["caltable"])
        antennas = meta.antennas.values() if isinstance(meta.antennas, dict) else meta.antennas
        positions = {a.name: a.position for a in antennas}
        chain = [name for name in str(params.get("refant", "")).split(",") if name]
        main_ref = chain[0] if chain else "the reference antenna"
        recorded = read_subarrays(table_path)
        recovered: set[tuple[str, str]] = set()
        sub_path = table_path.with_name(f"{table_path.name}.subarray")
        for source in sorted(unsolved):
            clusters = station_clusters({name: positions.get(name, (0.0, 0.0, 0.0)) for name in unsolved[source]},
                                        max_km)
            if not clusters:
                continue
            scans = set().union(*(s for (_, src), s in observed.items() if src == source))
            groups = list(recorded.get(source, []))
            for cluster in clusters:
                order = [name for name in chain if name in cluster] + sorted(set(cluster) - set(chain))
                sub = dict(params, caltable=str(sub_path), field=source, antenna=",".join(order) + "&",
                           refant=",".join(order), scan=",".join(map(str, sorted(scans))))
                try:
                    try:
                        self._fringefit(project_code, sub, gaintable, field=source, callib=callib)
                        real, references = self._referenced_solutions(sub_path)
                        series = self._delay_series(sub_path)
                    except BackendError as exc:
                        logger.info("fringefit: sub-array {} on {} could not be solved ({})", ",".join(order),
                                    source, exc)
                        continue
                    detected = []
                    for name in order:
                        own = observed.get((name, source), set())
                        got = real.get(name, set()) & own
                        step = self._median_delay_step({k: v for k, v in series.items() if k[0] == name})
                        if own and len(got) >= keep_fraction * len(own) and \
                                (not max_delay_step or step <= max_delay_step):
                            detected.append(name)
                    if not detected:
                        logger.info("fringefit: {} not detected on the baselines among {} either", source,
                                    ",".join(order))
                        continue
                    group = sorted(set(detected) | set().union(*(references.get(name, set()) for name in detected)))
                    if len(group) < 2:
                        continue
                    wanted = {name: set(scans) for name in group}
                    # Their solutions referenced to the main array (noise, or flagged) give way to the sub-array's.
                    self._flag_antenna_solutions(table_path, wanted)
                    rows = self._merge_antenna_solutions(table_path, sub_path, wanted)
                    groups.append(group)
                    recovered.update((name, source) for name in group)
                    solved_on = {name: len(real.get(name, set()) & observed.get((name, source), set()))
                                 for name in group}
                    refs = sorted(set().union(*(references.get(name, set()) for name in detected)))
                    logger.info("fringefit: {} is not seen on the baselines to {}, but {} detect it among "
                                "themselves (reference {}); solved as a sub-array: {} ({} solution row(s)). Their "
                                "baselines to the other antennas are flagged in the data calibrated from {}",
                                source, main_ref, ", ".join(group), ",".join(refs) or order[0],
                                ", ".join(f"{name} {solved_on[name]}/{len(observed.get((name, source), ()))}"
                                          for name in group if name not in refs or solved_on[name]),
                                rows, source)
                finally:
                    if sub_path.exists():
                        shutil.rmtree(sub_path)
            if groups:
                recorded[source] = groups
        write_subarrays(table_path, recorded)
        return recovered

    def _solve_relays(self, project_code: str, params: dict, gaintable: Optional[list], meta: ObsMetadata,
                      unsolved: dict[str, set[str]], observed: dict[tuple[str, str], set[int]], *,
                      callib: bool, keep_fraction: float, max_delay_step: float, max_km: float,
                      candidates: int = 3, peaks: Optional[dict[str, set[int]]] = None,
                      replace_ratio: float = 0.0) -> set[tuple[str, str]]:
        """Fringe-fit each antenna the main reference does not detect (or barely does) against a nearby antenna it does.

        A calibrator resolved on the longest baselines gives no fringe from a distant reference to some station,
        while a sensitive station near it still detects the source (ES123A, J1832-2039 at 18 cm: HH not seen from
        EF, strongly from ME ~815 km away). For every unsolved ``(antenna, source)`` the antennas solved on that
        source on at least ``keep_fraction`` of the antenna's scans and within ``max_km`` are relay candidates
        (:func:`vlbipy.relays.relay_candidates`, the ``candidates`` nearest). Each candidate is fringe-fitted as the
        only reference on the baselines among it and the antennas that ask for it (``antenna='X,...,R&'``), on that
        source's scans; an antenna counts as detected through it as in the retry - solved on ``keep_fraction`` of
        the scans it observed, delays consistent within ``max_delay_step``. Of the relays that detect it the one
        solving most scans (then the higher median SNR) is kept, and the relay's own main solution is added to its
        solutions (:func:`vlbipy.relays.compose`): they then fill its flagged rows on the main reference, and replace
        its direct solutions where the relay fringe is ``replace_ratio`` times stronger (0: never). Antennas
        without any data on the source (no fringe peak at all in the main solve, ``peaks``) are not tried.

        Returns
        -------
        set of tuple
            ``(antenna, source)`` of every antenna now solved through a relay on that source.
        """
        from ..relays import compose, read_relays, relay_candidates, write_relays
        table_path = Path(params["caltable"])
        names = self._table_antenna_names(table_path)
        antennas = meta.antennas.values() if isinstance(meta.antennas, dict) else meta.antennas
        positions = {a.name: a.position for a in antennas}
        chain = [name for name in str(params.get("refant", "")).split(",") if name]
        main_ref = chain[0] if chain else "the reference antenna"
        solved = self._solved_scans(table_path)
        recorded = read_relays(table_path)
        recovered: set[tuple[str, str]] = set()
        for source in sorted(unsolved):
            excluded = set(unsolved[source])
            wanted: dict[str, list[tuple[float, str]]] = {}
            for name in sorted(unsolved[source]):
                own = observed.get((name, source), set())
                if not own or (peaks is not None and not own & peaks.get(name, set())):
                    continue
                found = relay_candidates(name, own, positions, solved, excluded, max_km=max_km,
                                         keep_fraction=keep_fraction, limit=candidates)
                if found:
                    wanted[name] = found
                else:
                    logger.info("fringefit: no relay for {} on {}: no antenna solved there within {:g} km", name,
                                source, max_km)
            if not wanted:
                continue
            by_relay: dict[str, list[str]] = {}
            for name, found in wanted.items():
                for _, relay in found:
                    by_relay.setdefault(relay, []).append(name)
            results: dict[str, list[tuple]] = {}
            paths: dict[str, Path] = {}
            try:
                for relay, members in sorted(by_relay.items()):
                    path = table_path.with_name(f"{table_path.name}.relay_{relay}")
                    scans = set().union(*(observed.get((name, source), set()) for name in members))
                    scans &= solved.get(relay, set())
                    if not scans:
                        continue
                    sub = dict(params, caltable=str(path), field=source, refant=relay,
                               antenna=",".join(sorted(members) + [relay]) + "&",
                               scan=",".join(map(str, sorted(scans))))
                    sub.pop("timerange", None)
                    try:
                        self._fringefit(project_code, sub, gaintable, field=source, callib=callib)
                    except BackendError as exc:
                        if _no_data(exc):
                            logger.info("fringefit: no unflagged data of {} on {} on the scans {} solved: nothing to "
                                        "relay through it", ",".join(sorted(members)), source, relay)
                        else:
                            logger.info("fringefit: relay solve of {} through {} on {} failed ({})",
                                        ",".join(sorted(members)), relay, source, exc)
                        continue
                    paths[relay] = path
                    real, _ = self._referenced_solutions(path)
                    series = self._delay_series(path)
                    snrs = self._antenna_median_snr(path)
                    for name in members:
                        own = observed.get((name, source), set())
                        got = real.get(name, set()) & own & solved.get(relay, set())
                        step = self._median_delay_step({k: v for k, v in series.items() if k[0] == name})
                        coherent = not max_delay_step or step <= max_delay_step
                        distance = next(d for d, r in wanted[name] if r == relay)
                        logger.info("fringefit: {} on {} against {} ({:.0f} km): solved on {} of {} scan(s), median "
                                    "SNR {:.1f}, delay steps {:.2f} ns{}", name, source, relay, distance, len(got),
                                    len(own), snrs.get(name, 0.0), step,
                                    "" if coherent else f" (> {max_delay_step:.2f} ns: noise)")
                        if got and len(got) >= keep_fraction * len(own) and coherent:
                            results.setdefault(name, []).append((len(got), snrs.get(name, 0.0), relay, got, distance))
                for name, options in sorted(results.items()):
                    count, snr, relay, got, distance = max(options, key=lambda item: (item[0], item[1]))
                    main_cols = self._read_fringe_columns(table_path)
                    relay_cols = self._read_fringe_columns(paths[relay])
                    updated, filled, replaced = compose(main_cols, relay_cols, names.index(name), names.index(relay),
                                                        got, self._table_reference_frequencies(table_path),
                                                        replace_ratio=replace_ratio)
                    if not filled and not replaced:
                        continue
                    self._write_fringe_columns(table_path, updated)
                    recovered.add((name, source))
                    recorded.setdefault(source, {})[name] = relay
                    logger.info("fringefit: {} is seen weakly or not at all on the baselines to {} on {}, but {} "
                                "({:.0f} km away) detects it at median SNR {:.1f} on {} of {} scan(s): {} unsolved "
                                "row(s) filled and {} weaker direct solution(s) replaced through {} on the main "
                                "reference", name, main_ref, source, relay, distance, snr, count,
                                len(observed.get((name, source), ())), filled, replaced, relay)
                    warnings.warn(f"{project_code}: {name} sees {source} weakly or not at all on its baselines to "
                                  f"{main_ref}, but {relay} ({distance:.0f} km away) detects it (median SNR {snr:.0f}, "
                                  f"{count}/{len(observed.get((name, source), ()))} scans): {name} is solved through "
                                  f"{relay}", key=(project_code, "fringe-relay", source, name))
            finally:
                for path in paths.values():
                    if path.exists():
                        shutil.rmtree(path)
        write_relays(table_path, recorded)
        return recovered

    def _antenna_median_snr(self, table_path: Path) -> dict[str, float]:
        """Per antenna name, the median SNR of its unflagged solutions against another antenna."""
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            return {}
        try:
            antenna1 = np.asarray(handle.getcol("ANTENNA1"))
            antenna2 = np.asarray(handle.getcol("ANTENNA2"))
            snr = np.asarray(handle.getcol("SNR"), dtype=float)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
        finally:
            handle.close()
        out = {}
        for index in np.unique(antenna1):
            rows = (antenna1 == index) & (antenna1 != antenna2)
            values = snr[..., rows][~flags[..., rows]]
            if values.size and 0 <= int(index) < len(names):
                out[names[int(index)]] = float(np.median(values))
        return out

    #: Columns of a Fringe Jones table that :func:`vlbipy.relays.compose` reads.
    _FRINGE_COLUMNS = ("ANTENNA1", "ANTENNA2", "SCAN_NUMBER", "FIELD_ID", "SPECTRAL_WINDOW_ID", "TIME", "INTERVAL",
                       "FPARAM", "PARAMERR", "SNR", "FLAG")

    def _read_fringe_columns(self, table_path: Path) -> dict:
        """The :attr:`_FRINGE_COLUMNS` of a fringe table as numpy arrays."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path}")
        try:
            present = set(handle.colnames())
            columns = {name: np.asarray(handle.getcol(name)) for name in self._FRINGE_COLUMNS if name in present}
        finally:
            handle.close()
        nrow = len(columns["ANTENNA1"])
        columns.setdefault("INTERVAL", np.zeros(nrow))
        columns.setdefault("PARAMERR", np.zeros_like(columns["FPARAM"]))
        columns.setdefault("SNR", np.zeros_like(columns["FPARAM"]))
        return columns

    def _write_fringe_columns(self, table_path: Path, columns: dict) -> None:
        """Write back the solution columns :func:`vlbipy.relays.compose` changes."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path} for writing")
        try:
            present = set(handle.colnames())
            for name in ("FPARAM", "PARAMERR", "SNR", "FLAG", "ANTENNA2"):
                if name in present and name in columns:
                    handle.putcol(name, columns[name])
            if hasattr(handle, "flush"):
                handle.flush()
        finally:
            handle.close()

    def _table_reference_frequencies(self, table_path: Path) -> dict[int, float]:
        """Per subband id, the reference frequency of a fringe table's solutions [Hz] (its SPECTRAL_WINDOW channel)."""
        handle = self.backend.tools.table()
        if not handle.open(str(Path(table_path) / "SPECTRAL_WINDOW")):
            return {}
        try:
            freqs = handle.getcol("CHAN_FREQ")
        finally:
            handle.close()
        freqs = np.asarray(freqs, dtype=float)
        if freqs.ndim == 1:
            freqs = freqs[:, None]
        # casatools returns (nchan, nspw)
        return {spw: float(np.mean(freqs[:, spw])) for spw in range(freqs.shape[1])}

    def _referenced_solutions(self, table_path: Path) -> tuple[dict[str, set[int]], dict[str, set[str]]]:
        """Per antenna, the scans of its unflagged solutions against another antenna, and those reference antennas.

        A fringe table stores the reference antenna of each solution in ANTENNA2; the reference antenna's own
        row (ANTENNA1 = ANTENNA2) is the identity and says nothing about a detection.
        """
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to read its solutions")
        try:
            antenna1 = np.asarray(handle.getcol("ANTENNA1"))
            antenna2 = np.asarray(handle.getcol("ANTENNA2"))
            scans = np.asarray(handle.getcol("SCAN_NUMBER"))
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
        finally:
            handle.close()
        good = ~flags.reshape(-1, flags.shape[-1]).all(axis=0) & (antenna1 != antenna2) & (antenna2 >= 0)

        def name(index) -> str:
            return names[int(index)] if 0 <= int(index) < len(names) else f"#{int(index)}"

        real: dict[str, set[int]] = {}
        references: dict[str, set[str]] = {}
        for a1, a2, scan in zip(antenna1[good], antenna2[good], scans[good]):
            real.setdefault(name(a1), set()).add(int(scan))
            references.setdefault(name(a1), set()).add(name(a2))
        return real, references

    def _delay_series(self, table_path: Path, scans: Optional[set] = None) -> dict[tuple[str, int, int, int],
                                                                                  list[tuple[float, float]]]:
        """Per (antenna name, polarization, field id, reference antenna id), the ``(time, delay)`` of every unflagged
        fringe solution.

        Field and reference antenna are part of the key because delays are only comparable within them: two sources
        differ by their position error and ionosphere, two references by their own delays. Mixing them made every
        switch between the fringe finder and the phase calibrator count as a "jump", and an antenna strongly
        detected on the fringe finder was judged noise (RSM06A).

        ``scans``: only the solutions of these scans (all when ``None``).
        """
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to read its delays")
        try:
            columns = handle.colnames()
            antennas = np.asarray(handle.getcol("ANTENNA1"))
            times = np.asarray(handle.getcol("TIME"))
            params = np.asarray(handle.getcol("FPARAM"))              # (npol * npar, 1, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            fields = np.asarray(handle.getcol("FIELD_ID")) if "FIELD_ID" in columns else np.zeros(antennas.shape, int)
            refants = (np.asarray(handle.getcol("ANTENNA2")) if "ANTENNA2" in columns
                       else np.zeros(antennas.shape, int))
            in_scans = np.isin(np.asarray(handle.getcol("SCAN_NUMBER")), sorted(scans)) if scans is not None \
                else np.ones(antennas.shape, bool)
        finally:
            handle.close()
        npol = 2 if params.shape[0] in (6, 8) else 1                 # phase, delay, rate[, dispersive] per pol
        npar = params.shape[0] // npol
        series: dict[tuple[str, int, int, int], list[tuple[float, float]]] = {}
        for pol in range(npol):
            # The reference antenna's own rows (delay 0 by definition) say nothing about its detection.
            good = ~flags[pol * npar + 1, 0] & (antennas != refants) & in_scans
            for antenna, field, refant, time, delay in zip(antennas[good], fields[good], refants[good], times[good],
                                                           params[pol * npar + 1, 0][good]):
                name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
                series.setdefault((name, pol, int(field), int(refant)), []).append((float(time), float(delay)))
        return series

    @staticmethod
    def _median_delay_step(series: dict) -> float:
        """Median |delay change| (ns) between time-consecutive solutions of each series, over the series given
        (one per antenna, polarization, field and reference antenna: see :meth:`_delay_series`).

        ``inf`` when there are too few solutions to tell (fewer than three in every series).
        """
        steps = []
        for points in series.values():
            if len(points) >= 3:
                delays = np.array([d for _, d in sorted(points)])
                steps.append(np.abs(np.diff(delays)))
        return float(np.median(np.concatenate(steps))) if steps else float("inf")

    def _flag_antenna_solutions(self, table_path: Path, solutions: dict[str, set[int]], *,
                                keep_snr: float = 0.0) -> int:
        """Flag the solutions of each antenna of ``solutions`` on the scans given for it, except those with SNR >=
        ``keep_snr``.

        ``keep_snr`` <= 0 flags every one of those solutions. The SNR is judged per parameter cell (the table's
        own ``SNR`` column, same shape as ``FLAG``); a table without one is flagged entirely, and so are the rows where
        the antenna is its own reference (their SNR is a placeholder).

        Returns
        -------
        int
            Number of those solution rows that still hold an unflagged value.
        """
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path} to flag solutions")
        try:
            antenna1 = np.asarray(handle.getcol("ANTENNA1"))
            scans = np.asarray(handle.getcol("SCAN_NUMBER"))
            rows = np.zeros(antenna1.shape, bool)
            for name, wanted in solutions.items():
                if name in names:
                    rows |= (antenna1 == names.index(name)) & np.isin(scans, sorted(wanted))
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            weak = np.ones(flags.shape, dtype=bool)
            if keep_snr > 0 and "SNR" in handle.colnames():
                snr = np.asarray(handle.getcol("SNR"), dtype=float)
                if snr.shape == flags.shape:
                    weak = ~(np.isfinite(snr) & (snr >= keep_snr))
                # A row where the antenna is its own reference carries a placeholder SNR, not a detection.
                if "ANTENNA2" in handle.colnames():
                    weak[..., antenna1 == np.asarray(handle.getcol("ANTENNA2"))] = True
            flags[..., rows] |= weak[..., rows]
            handle.putcol("FLAG", flags)
            kept = ~flags[..., rows].reshape(-1, int(rows.sum())).all(axis=0) if rows.any() else np.zeros(0, bool)
            return int(kept.sum())
        finally:
            handle.close()

    #: Fringe tables written by the native solver in this process, whose SNR is 0 exactly where an antenna had no
    #: data (:func:`vlbipy.solvers.fringe._fft_snr`); CASA's tables do not say so. Paths are per project.
    _native_fringe_tables: set = set()

    def _peak_scans(self, table_path: Path) -> dict[str, set[int]]:
        """Per antenna name, the scans on which a fringe search found a peak (SNR above 0, flagged or not)."""
        from ..solvers.fringe import REFANT_SNR_SENTINEL
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to read its SNRs")
        try:
            antennas = np.asarray(handle.getcol("ANTENNA1"))
            scans = np.asarray(handle.getcol("SCAN_NUMBER"))
            snr = np.asarray(handle.getcol("SNR"), dtype=float)
        finally:
            handle.close()
        snr = snr.reshape(-1, snr.shape[-1])
        found = ((snr > 0) & (snr != REFANT_SNR_SENTINEL)).any(axis=0)
        peaks: dict[str, set[int]] = {}
        for antenna, scan in zip(antennas[found], scans[found]):
            name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
            peaks.setdefault(name, set()).add(int(scan))
        return peaks

    def _solved_scans(self, table_path: Path) -> dict[str, set[int]]:
        """Per antenna name, the scans holding at least one unflagged solution in a calibration table."""
        names = self._table_antenna_names(table_path)
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to count its solutions")
        try:
            antennas = np.asarray(handle.getcol("ANTENNA1"))
            scans = np.asarray(handle.getcol("SCAN_NUMBER"))
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
        finally:
            handle.close()
        good = ~flags.reshape(-1, flags.shape[-1]).all(axis=0)
        solved: dict[str, set[int]] = {}
        for antenna, scan in zip(antennas[good], scans[good]):
            name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
            solved.setdefault(name, set()).add(int(scan))
        return solved

    def _merge_antenna_solutions(self, table_path: Path, source_path: Path, solutions: dict[str, set[int]]) -> int:
        """Copy the unflagged solutions of each antenna of ``solutions``, on its scans, from ``source_path``.

        Rows are matched on antenna, scan, field and subband; a solution replaces
        the target row only where that row is flagged, so nothing the original
        (higher-SNR) solve found is overwritten. Returns the number of rows copied.
        """
        names = self._table_antenna_names(table_path)
        wanted = {names.index(name): set(scans) for name, scans in solutions.items() if name in names}
        keys = ("ANTENNA1", "SCAN_NUMBER", "FIELD_ID", "SPECTRAL_WINDOW_ID")
        source = self.backend.tools.table()
        if not source.open(str(source_path)):
            raise BackendError(f"could not open {source_path}")
        try:
            columns = [c for c in ("FPARAM", "CPARAM", "PARAMERR", "SNR", "FLAG", "ANTENNA2")
                       if c in source.colnames()]
            index = np.stack([np.asarray(source.getcol(k)) for k in keys], axis=1)
            flags = np.asarray(source.getcol("FLAG")).astype(bool)
            good = ~flags.reshape(-1, flags.shape[-1]).all(axis=0)
            rows = {tuple(int(v) for v in index[r]): r for r in np.where(good)[0]
                    if int(index[r, 1]) in wanted.get(int(index[r, 0]), ())}
            values = {c: np.asarray(source.getcol(c)) for c in columns}
        finally:
            source.close()
        target = self.backend.tools.table()
        if not target.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path} to merge solutions into it")
        try:
            index = np.stack([np.asarray(target.getcol(k)) for k in keys], axis=1)
            flags = np.asarray(target.getcol("FLAG")).astype(bool)
            unsolved = flags.reshape(-1, flags.shape[-1]).all(axis=0)
            merged = {c: np.asarray(target.getcol(c)) for c in columns}
            copied = 0
            for r in np.where(unsolved)[0]:
                match = rows.get(tuple(int(v) for v in index[r]))
                if match is None:
                    continue
                for column in columns:
                    merged[column][..., r] = values[column][..., match]
                copied += 1
            if copied:
                for column in columns:
                    target.putcol(column, merged[column])
        finally:
            target.close()
        return copied

    def _combined_spwmap(self, table_path: Path, metadata: ObsMetadata) -> list[int]:
        """Return the spw map for a table solved with ``combine='spw'``.

        Every subband must point at the one the solutions were written to. That
        is not always subband 0 — it is the first subband the reference antenna
        had — so it is read back from the table.
        """
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path} to build the spw map")
        try:
            spw_ids = np.unique(np.asarray(handle.getcol("SPECTRAL_WINDOW_ID")))
        finally:
            handle.close()
        if spw_ids.size != 1:
            # Solved with combine='spw', every interval should sit in one subband. Intervals written to
            # different ones (CASA stores each in the first subband its reference antenna has) cannot be
            # described by a spw map: each subband would then only find the intervals stored in itself.
            warnings.warn(f"{table_path.name}: combined-subband solutions are stored in {spw_ids.size} subbands "
                          f"({', '.join(map(str, spw_ids))}); no spw map can send every subband to all of them, "
                          "so the subbands without solutions of their own will be flagged on apply")
            return []
        reference = int(spw_ids[0])
        logger.info("fringefit: solutions stored in subband {}; mapping all {} subbands to it",
                    reference, metadata.freq_setup.n_subbands)
        return [reference] * int(metadata.freq_setup.n_subbands)

    def scalar_bandpass(self, project_code: str, field: str, refant: str, *,
                          gaintable: Optional[list] = None, solint: str = "inf",
                          combine: str = "scan", minsnr: float = 3.0, max_factor: float = 10.0,
                          min_snr_fraction: float = 0.25, fill_unsolved: bool = True, metadata: Optional[ObsMetadata] = None,
                          callib: bool = False, level_hands: bool = True, **kwargs) -> CalTable:
        """Solve one amplitude gain per antenna and subband (a "scalar bandpass").

        Even after the bandpass, the subbands of an antenna can sit at slightly
        different amplitude levels: the bandpass is normalised per subband, so it
        removes the *shape* within each one but not a constant offset between
        them. Those steps survive into the combined image as an effective
        mis-weighting of the band.

        Amplitude only (``calmode='a'``), one solution per antenna per subband
        for the whole observation. The solutions are then normalised **per
        antenna across its subbands and both hands** (``level_hands``, the default:
        the geometric mean of the two hands' medians is 1), so the table levels the
        subbands of each antenna *and its two hands* while the Stokes I flux scale
        the a-priori calibration gave that antenna is untouched. The calibrators are
        unpolarized in circular hands (``|RR| = |LL|``), so the ratio of the two hands'
        solutions is the station's own RCP/LCP amplitude ratio - a wrong Tsys or DPFU
        of one receptor (EB104G: UR -8..-15%, O8 -4..-7%, SR up to 9%). Nothing else
        in the chain can correct it: difmap solves one gain per station for both
        hands. ``level_hands=False`` normalises each hand on its own (the former
        behaviour: subband steps only).

        CASA's own ``solnorm`` must not be used for this: it normalises each
        subband across the *antennas*. That keeps each antenna's absolute level
        from a solve against a 1 Jy point model - wrong by the source structure
        on every baseline of a resolved calibrator (EM163: JB 0.40, T6 0.63,
        EF 1.25) - and makes the normalisation itself jump between subbands
        whenever the set of antennas observing them differs, which puts the same
        step into every antenna.

        Whether a subband is broken (no signal: a dead IF, a band edge, RFI) is decided on its *signal*, not on
        its gain: a solution whose SNR is below ``min_snr_fraction`` of the median SNR of the antenna's other
        subbands (same hand, same calibrator) is flagged, so ``applycal`` flags the data. A gain offset alone
        is a calibration error to correct, however large: the SNR of an amplitude solution does not change
        when the data are scaled, so a subband with a wrong Tsys keeps the SNR of its neighbours. On RM015, T6's
        subbands 1-2 sit at 0.44 of its level (nominal Tsys) with coherent signal (SNR as its other subbands;
        AIPS: coherence 0.99) and are corrected; Mc's subband 0 sits at 0.29 with SNR 13-17 against ~155 in
        its other subbands - decorrelated, hand-flagged in the manual reduction - and is flagged. EF's top
        subband is 40% down in one polarization on EM163 and perfectly usable once levelled. ``max_factor``
        only bounds what is physically plausible as an amplitude error (default 10).

        An antenna/subband the solver could not solve (too few baselines or too
        little SNR on the phase calibrator, typical of a weak antenna whose data
        the fringe fit has already thinned) is left at gain 1 and unflagged when
        ``fill_unsolved`` is set: the levelling is a few-percent correction
        (median spread 4% on GL048), so applying none is far better than letting
        ``applycal`` flag every remaining visibility of that antenna.

        Parameters
        ----------
        max_factor : float
            Largest ratio between a subband's gain and its antenna's median gain
            (either way) that is still corrected rather than flagged: a bound on plausibility only.
        min_snr_fraction : float
            A solution with an SNR below this fraction of the median SNR of its antenna's subbands (same hand and
            calibrator) has lost its signal and is flagged.
        fill_unsolved : bool
            Set unsolved antenna/subband solutions to 1 instead of leaving them
            flagged (which would flag the data on apply).
        level_hands : bool
            Normalise both hands of an antenna together, so the table also corrects
            the RCP/LCP amplitude ratio (``[calibration.scalar_bandpass].level_hands``).
        callib : bool
            Use a CASA cal-library file for the on-the-fly priors instead of
            explicit parallel lists.

        Returns
        -------
        CalTable
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        table_path = self.backend.caldir() / f"{project_code}.scalar_bp"
        # Solve into a temporary table and swap only on success: like the bandpass,
        # a re-solve on heavily-flagged data can produce nothing, and destroying the
        # previous table first would leave the run with no scalar bandpass to fall
        # back to (see CasaCalibrationOps.bandpass).
        new_path = self.backend.caldir() / f"{project_code}.scalar_bp.new"
        if new_path.exists():
            shutil.rmtree(new_path)
        params = {"vis": str(self.backend.ms_path(project_code)), "caltable": str(new_path),
                  "field": field, "solint": solint, "combine": combine, "gaintype": "G",
                  "calmode": "a", "solnorm": False, "minsnr": minsnr, "parang": True,
                  "refant": self.refant_chain(meta, refant)}
        if meta.min_baselines_per_antenna() < 4:
            params["minblperant"] = meta.min_baselines_per_antenna()
        params.update(self._prior_callib(project_code, gaintable, new_path,
                                           field=field, callib=callib))
        logger.info("scalar_bandpass: gaincal calmode='a' field={} solint={} combine={} "
                    "(one amplitude per antenna and subband)", field, solint, combine)
        try:
            self._run_gaincal_task(params)
        except RuntimeError as exc:
            if new_path.exists():
                shutil.rmtree(new_path)
            raise BackendError(f"{project_code}: scalar bandpass failed (field={field!r}): "
                               f"{exc}") from exc
        if not new_path.is_dir():
            raise BackendError(f"{project_code}: scalar bandpass produced no table (field={field!r}); "
                               "the solve interval had too few unflagged antennas")
        if self._all_flagged(new_path):
            # fill_unsolved would turn a total failure into "gain 1 everywhere": refuse it instead, so the caller
            # keeps the previous table (or goes on without levelling) and says so.
            shutil.rmtree(new_path)
            raise BackendError(f"{project_code}: scalar bandpass solved no unflagged solution (field={field!r})")
        # Levelled on the new table and swapped in afterwards: a failure here must not leave raw amplitudes (a fit
        # against a 1 Jy point model) where a resumed run would apply them.
        try:
            spread = self._subband_gain_spread(new_path)
            # The normalisation removes each hand's level: compare the two hands first.
            hands = self._hand_levels(new_path)
            dropped, filled = self._normalise_per_antenna(new_path, max_factor=max_factor,
                                                          min_snr_fraction=min_snr_fraction,
                                                          fill_unsolved=fill_unsolved, level_hands=level_hands)
        except Exception:
            shutil.rmtree(new_path, ignore_errors=True)
            raise
        if table_path.exists():
            shutil.rmtree(table_path)
        new_path.rename(table_path)
        (self.backend.caldir() / f"{project_code}.scalar_bp.hands.json").write_text(json.dumps(hands, indent=1))
        if filled:
            logger.info("scalar_bandpass: {} unsolved antenna/subband solution(s) left at gain 1 (not levelled, "
                        "not flagged): {}", len(filled), self._summarise_labels(filled))
        logger.info("scalar_bandpass: subband-to-subband amplitude spread was {:.1%} "
                    "(median over antennas), normalised per antenna", spread)
        if dropped:
            logger.info("scalar_bandpass: {} antenna/subband solution(s) without signal (SNR below {:g} of the "
                        "antenna's other subbands) or more than a factor {:g} off its level were flagged (the data "
                        "will be flagged on apply): {}", len(dropped), min_snr_fraction, max_factor,
                        ", ".join(dropped[:12]) + (" ..." if len(dropped) > 12 else ""))
        return CalTable(cal_type="scalar_bp", path=str(table_path), field=field,
                        interp="nearest", snr=self._median_table_snr(table_path))

    def _normalise_per_antenna(self, table_path: Path, *, max_factor: float = 10.0, min_snr_fraction: float = 0.25,
                               fill_unsolved: bool = False, level_hands: bool = True) -> tuple[list[str], list[str]]:
        """Level each antenna/polarization across its subbands and merge the calibrators into one solution.

        gaincal solves every calibrator field on its own (``combine`` has no
        ``field``) against a 1 Jy point model, so the solutions of each field
        carry that source's flux density and structure on top of the subband
        steps. Each (antenna, polarization, field) set is therefore scaled to
        median amplitude 1 across its subbands on its own; only then are the
        fields comparable. Their SNR-weighted geometric mean is written to every
        row of that antenna/subband/polarization, so the table holds a single
        time-independent level per antenna, subband and polarization and every
        time and field gets the same correction, whatever the interpolation.

        A solution with an SNR below ``min_snr_fraction`` of the median SNR of the
        antenna's subbands in that field and hand (no signal), or more than a
        factor ``max_factor`` above or below its field's level, is not merged; when no field has a usable solution for that
        antenna/subband/polarization it is flagged. Solutions the solver could
        not find in any field are left flagged, or with ``fill_unsolved`` set to
        gain 1 and unflagged. Returns the labels
        (``"<antenna> spw <n> pol <index>"``) of the flagged and of the filled
        solutions.
        """
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            raise BackendError(f"could not open {table_path} to normalise it")
        try:
            gains = np.asarray(handle.getcol("CPARAM"))                 # (npol, 1, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            antennas = np.asarray(handle.getcol("ANTENNA1"))
            spws = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            try:
                fields = np.asarray(handle.getcol("FIELD_ID"))
                snr = np.asarray(handle.getcol("SNR")).astype(float)
            except Exception:  # noqa: BLE001 - tables written without them merge as one field
                fields = np.zeros(gains.shape[2], dtype=int)
                snr = np.ones(gains.shape)
            names = self._table_antenna_names(table_path)
            dropped: set[str] = set()
            filled: set[str] = set()
            for antenna in np.unique(antennas):
                rows = np.where(antennas == antenna)[0]
                name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
                # The level each solution is measured against: the antenna's median over its subbands, in each
                # field - over both hands together with ``level_hands``, so the table also brings RR and LL to
                # one level (an unpolarized calibrator has |RR| = |LL|) while the Stokes I level is untouched.
                all_amp = np.abs(gains[:, 0, rows])
                all_solved = ~flags[:, 0, rows] & np.isfinite(all_amp) & (all_amp > 0)
                joint = {}
                if level_hands and gains.shape[0] > 1:
                    for field in np.unique(fields[rows]):
                        in_field = all_solved & (fields[rows] == field)[None, :]
                        # Each hand's own median first, then their geometric mean: a hand with fewer solved
                        # subbands must not pull the level towards itself.
                        hand_levels = [np.median(all_amp[p][in_field[p]]) for p in range(gains.shape[0])
                                       if in_field[p].any()]
                        if hand_levels:
                            joint[field] = float(np.exp(np.mean(np.log(hand_levels))))
                for pol in range(gains.shape[0]):
                    amplitude = np.abs(gains[pol, 0, rows])
                    solved = ~flags[pol, 0, rows] & np.isfinite(amplitude) & (amplitude > 0)
                    usable = solved.copy()
                    relative = np.full(rows.size, np.nan)
                    for field in np.unique(fields[rows]):
                        in_field = solved & (fields[rows] == field)
                        if not in_field.any():
                            continue
                        level = joint.get(field, float(np.median(amplitude[in_field])))
                        relative[in_field] = amplitude[in_field] / level
                        usable[in_field] = (relative[in_field] <= max_factor) & \
                                           (relative[in_field] >= 1.0 / max_factor)
                        # The signal decides, not the level: an SNR far below the antenna's other subbands.
                        field_snr = snr[pol, 0, rows][in_field]
                        if min_snr_fraction > 0 and np.any(field_snr > 0):
                            typical = float(np.median(field_snr))
                            usable[in_field] &= field_snr >= min_snr_fraction * typical
                    for spw in np.unique(spws[rows]):
                        same = spws[rows] == spw
                        label = f"{name} spw {int(spw)} pol {pol}"
                        merge = same & usable
                        if merge.any():
                            weight = np.where(snr[pol, 0, rows[merge]] > 0, snr[pol, 0, rows[merge]], 1.0)
                            level = float(np.exp(np.sum(weight * np.log(relative[merge])) / np.sum(weight)))
                            gains[pol, 0, rows[same]] = level
                            flags[pol, 0, rows[same]] = False
                        elif (same & solved).any():
                            flags[pol, 0, rows[same]] = True
                            dropped.add(label)
                        elif fill_unsolved:
                            gains[pol, 0, rows[same]] = 1.0
                            flags[pol, 0, rows[same]] = False
                            filled.add(label)
            handle.putcol("CPARAM", gains)
            handle.putcol("FLAG", flags)
        finally:
            handle.close()
        order = lambda label: (label.split()[0], int(label.split()[2]), label.split()[-1])  # noqa: E731
        return sorted(dropped, key=order), sorted(filled, key=order)

    def _hand_levels(self, table_path: Path) -> dict:
        """How the two hands of every antenna compare in the scalar-bandpass solutions, before normalising.

        Each solution is the amplitude of one hand of one antenna in one subband against the 1 Jy model of
        one calibrator, so the ratio of the two hands' solutions of the same subband and calibrator is the
        ratio of their amplitudes, whatever the calibrator's flux density or structure.

        Returns
        -------
        dict
            ``{antenna: {"ratio": median |g_RR| / |g_LL| over the (field, subband) solutions both hands have
            (None without any), "pairs": their number, "solved": {"RR": n, "LL": n}}}``.
        """
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            return {}
        try:
            gains = np.abs(np.asarray(handle.getcol("CPARAM")))[:, 0]   # (npol, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)[:, 0]
            antennas = np.asarray(handle.getcol("ANTENNA1"))
        finally:
            handle.close()
        names = self._table_antenna_names(table_path)
        if gains.shape[0] < 2:
            return {}
        solved = ~flags & np.isfinite(gains) & (gains > 0)
        levels = {}
        for antenna in np.unique(antennas):
            rows = antennas == antenna
            both = rows & solved[0] & solved[1]
            ratios = gains[0, both] / gains[1, both]
            name = names[int(antenna)] if int(antenna) < len(names) else f"#{int(antenna)}"
            levels[name] = {"ratio": float(np.median(ratios)) if ratios.size else None,
                            "pairs": int(both.sum()),
                            "solved": {"RR": int((rows & solved[0]).sum()),
                                       "LL": int((rows & solved[1]).sum())}}
        return levels

    @staticmethod
    def _summarise_labels(labels: list[str], limit: int = 6) -> str:
        """``"<antenna> spw <n> pol <p>"`` labels condensed to ``"<antenna> (<count>)"`` per antenna."""
        counts: dict[str, int] = {}
        for label in labels:
            counts[label.split()[0]] = counts.get(label.split()[0], 0) + 1
        parts = [f"{name} ({count})" for name, count in counts.items()]
        return ", ".join(parts[:limit]) + (" ..." if len(parts) > limit else "")

    def _table_antenna_names(self, table_path: Path) -> list[str]:
        """Antenna names of a calibration table (empty when its ANTENNA subtable cannot be read)."""
        handle = self.backend.tools.table()
        if not handle.open(str(Path(table_path) / "ANTENNA")):
            return []
        try:
            return [str(n) for n in handle.getcol("NAME")]
        finally:
            handle.close()

    def _subband_gain_spread(self, table_path: Path) -> float:
        """Return the median across antennas of the relative spread of gain across subbands."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            return 0.0
        try:
            gains = np.abs(np.asarray(handle.getcol("CPARAM")))
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            antennas = np.asarray(handle.getcol("ANTENNA1"))
        finally:
            handle.close()
        values = np.where(flags, np.nan, gains)
        spreads = []
        for antenna in np.unique(antennas):
            per_antenna = values[..., antennas == antenna]
            finite = per_antenna[np.isfinite(per_antenna)]
            if finite.size > 1 and np.median(finite) > 0:
                spreads.append(float(np.std(finite) / np.median(finite)))
        return float(np.median(spreads)) if spreads else 0.0

    def _fringefit(self, project_code: str, params: dict, gaintable: Optional[list], *,
                   field: str = "", callib: bool = False) -> None:
        """Run casatasks.fringefit with prior tables attached, replacing any existing table only on success.

        The solve writes ``<caltable>.new``, renamed over ``params["caltable"]`` once it exists: a failed re-solve
        leaves the previous table in place, so the apply chain never points at a deleted table. Every solver error
        becomes a :class:`BackendError` (an :class:`EmptySelectionError` when the selection held no usable data).
        """
        table_path = Path(params["caltable"])
        solve_path = table_path.with_name(table_path.name + ".new")
        if solve_path.exists():
            shutil.rmtree(solve_path)
        params = dict(params, caltable=str(solve_path))
        params["vis"] = str(self.backend.ms_path(project_code))
        params.update(self._prior_callib(project_code, gaintable, solve_path,
                                           field=field, callib=callib))
        try:
            self._run_fringefit_task(params)
        except (RuntimeError, ValueError) as exc:
            if solve_path.exists():
                shutil.rmtree(solve_path)
            message = (f"{project_code}: fringefit failed (field={params.get('field')!r}, "
                       f"scan={params.get('scan', 'all')}, refant={params.get('refant')!r}): {exc}")
            if any(pattern in str(exc).lower() for pattern in EMPTY_SELECTION_PATTERNS):
                scan = str(params.get("scan", "")).strip()
                raise EmptySelectionError(message, int(scan) if scan.isdigit() else None) from exc
            raise BackendError(message) from exc
        if not solve_path.is_dir():
            raise BackendError(f"{project_code}: fringefit produced no table at {solve_path}")
        if table_path.exists():
            shutil.rmtree(table_path)
        solve_path.rename(table_path)
        if getattr(self, "_fringefit_native", False):
            self._native_fringe_tables.add(str(table_path))
        else:
            self._native_fringe_tables.discard(str(table_path))

    def _run_fringefit_task(self, params: dict) -> None:
        """Run the fringe-fit engine with CASA ``fringefit`` task parameters (the single override point).

        ``params`` is the complete keyword set of ``casatasks.fringefit`` (vis, caltable,
        selection, solve options and the on-the-fly prior lists). Subclasses that solve
        with another engine replace this method only; everything around it (table paths,
        staging, spw maps, SNR reading) stays shared.
        """
        self.backend.tasks.fringefit(**{k: v for k, v in params.items() if k not in NATIVE_FRINGEFIT_KEYS})

    def _run_bandpass_task(self, params: dict) -> None:
        """Run the bandpass solver (the override point for alternate engines)."""
        self.backend.tasks.bandpass(**params)

    def _run_gaincal_task(self, params: dict) -> None:
        """Run gaincal (the override point for alternate engines)."""
        self.backend.tasks.gaincal(**params)

    def _median_table_snr(self, table_path: Path) -> float:
        """Return the median SNR of the unflagged solutions in a calibration table."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            return 0.0
        try:
            if "SNR" not in handle.colnames() or not handle.nrows():
                return 0.0
            snr = np.asarray(handle.getcol("SNR")).astype(float)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
        finally:
            handle.close()
        usable = snr[~flags & (snr > 0) & (snr != _REFANT_SNR_SENTINEL)]
        return float(np.median(usable)) if usable.size else 0.0

    def reweight(self, project_code: str, *, column: str = "corrected", timebin: str = "",
                 minsamp: int = 2, flagbackup: bool = True, estimator: str = "classic", **kwargs) -> dict:
        """Recompute the visibility weights from the scatter of the calibrated data (statwt).

        The correlator weights only reflect the nominal integration; after the
        a-priori and fringe calibration the real per-baseline noise is known from
        the data itself. Anomalously high or low weights afterwards point at bad
        data that hid until now, so the pipeline flags again and re-solves after
        this step.

        Parameters
        ----------
        column : str
            Data column the scatter is measured on (``"corrected"`` after applycal).
        timebin : str
            Time window per weight estimate; empty keeps CASA statwt's default, one integration (the variance is
            taken across the channels of each row and correlation).
        minsamp : int
            Minimum number of unflagged visibilities per estimate.
        flagbackup : bool
            Save a flag version first (statwt flags what it cannot weight).

        Returns
        -------
        dict
            statwt's own report (``mean`` and ``variance`` of the new weights).
        """
        if str(estimator) != "classic":
            warnings.warn(f"{project_code}: CASA's statwt measures the scatter about the mean (classic): on a bright "
                          f"source it counts residual phase slopes and structure as noise, and it takes the channels "
                          f"as independent; the dask-ms backend measures the noise from second differences instead")
        params = {"vis": str(self.backend.ms_path(project_code)), "datacolumn": column,
                  "minsamp": int(minsamp), "flagbackup": bool(flagbackup)}
        if timebin:
            params["timebin"] = timebin
        params.update({k: v for k, v in kwargs.items() if v not in (None, "")})
        logger.info("statwt: {}", " ".join(f"{k}={v!r}" for k, v in params.items() if k != "vis"))
        try:
            result = self.backend.tasks.statwt(**params)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: statwt failed: {exc}") from exc
        report = dict(result) if isinstance(result, dict) else {"result": result}
        logger.info("statwt: new weights mean={} variance={}", report.get("mean"), report.get("variance"))
        return report

    def solution_coverage(self, project_code: str, table: CalTable,
                          metadata: Optional[ObsMetadata] = None) -> dict[str, set[int]]:
        """Return ``{antenna: {subbands with an unflagged solution}}`` for a calibration table.

        Used to verify that every antenna expected to be detected actually got a
        solution in every subband it recorded — a silent gap here becomes flagged
        data at apply time.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        handle = self.backend.tools.table()
        if not handle.open(str(table.path)):
            raise BackendError(f"could not open calibration table {table.path}")
        try:
            antenna_ids = np.asarray(handle.getcol("ANTENNA1"))
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
        finally:
            handle.close()
        if not handle.open(str(Path(table.path) / "ANTENNA")):
            raise BackendError(f"could not open the ANTENNA subtable of {table.path}")
        try:
            names = [str(n) for n in handle.getcol("NAME")]
        finally:
            handle.close()
        # A row is usable when at least one parameter survived; FLAG is (npar, nchan, nrow).
        usable_row = ~np.all(flags, axis=tuple(range(flags.ndim - 1)))
        coverage: dict[str, set[int]] = {name: set() for name in names}
        for row in np.where(usable_row)[0]:
            index = int(antenna_ids[row])
            if index < len(names):
                coverage[names[index]].add(int(spw_ids[row]))
        return {name: spws for name, spws in coverage.items() if name in meta.antennas}

    def _resolve_table_gainfield(self, table: CalTable, apply_field: str) -> str:
        """Return the ``gainfield`` entry for ``table`` when applying to ``apply_field``.

        Tables without a declared ``table.gainfield`` are not field-mapped; their
        ``table.field`` may contain provenance even when the CASA table itself is
        field-independent. When every requested field was solved into a transferable
        table, CASA's ``nearest`` mapping uses each field's own solution. Otherwise
        the stored ``gainfield`` supplies the phase-reference solution.
        """
        if not table.gainfield or not apply_field:
            return table.gainfield
        requested = {f.strip() for f in apply_field.split(",") if f.strip()}
        solved = {f.strip() for f in table.field.split(",") if f.strip()}
        if requested and requested <= solved:
            return "nearest"
        return table.gainfield

    @staticmethod
    def _resolve_table_interp(table: CalTable, mapping: str) -> str:
        """Return the ``interp`` entry for ``table`` given its resolved field ``mapping``.

        A field corrected with its own per-scan solutions (``mapping == "nearest"``)
        takes each scan's own solution, i.e. ``nearest`` in time. Interpolating
        linearly between scans of the same field instead makes CASA flag an antenna
        that has a single good solution on that field — one that joined only one
        scan of a fringe finder loses that scan, and with it its bandpass and
        instrumental delay (EM163: HH and IB on the only scan with every antenna).
        Phase referencing (a named ``gainfield``) keeps the table's own interpolation.
        """
        interp = [part.strip() for part in str(table.interp or "linear").split(",")]
        if table.gainfield and mapping == "nearest":
            interp[0] = "nearest"
        return ",".join(interp)

    @staticmethod
    def _tables_for_field(tables: list[CalTable], apply_field: str) -> list[CalTable]:
        """Tables that correct ``apply_field``: those without ``apply_to`` or whose ``apply_to`` names it.

        ``apply_to`` restricts a table to some fields (the phase calibrator's
        self-cal gains must not reach the fringe finders). An empty
        ``apply_field`` means no selection, so every table is kept.
        """
        wanted = {f for f in str(apply_field).split(",") if f}
        if not wanted:
            return list(tables)
        return [t for t in tables
                if not getattr(t, "apply_to", "") or wanted & {f for f in t.apply_to.split(",") if f}]

    def _compile_apply_params(self, project_code: str, tables: list[CalTable], apply_field: str, *,
                              include_calwt: bool = False, callib: bool = False,
                              filename: str = "caltables.txt", gainfield: str = "") -> dict:
        """Return the applycal parameters for ``tables`` when correcting ``apply_field``.

        By default (``callib=False``) the returned dict contains the explicit
        parallel ``gaintable``, ``gainfield``, ``interp`` and ``spwmap`` lists, plus
        ``calwt`` when ``include_calwt`` is true.  With ``callib=True`` a CASA cal
        library file is written with the same per-table, per-field resolution and
        the dict contains ``docallib=True`` and ``callib``.
        """
        if callib:
            callib_path = self.write_callib(project_code, tables, field=apply_field,
                                              filename=filename, gainfield=gainfield)
            return {"docallib": True, "callib": str(callib_path)}
        gaintable: list[str] = []
        resolved_gainfield: list[str] = []
        interp: list[str] = []
        spwmap: list[list[int]] = []
        calwt: list[bool] = []
        for table in self._tables_for_field(tables, apply_field):
            gaintable.append(str(table.path))
            mapping = gainfield or self._resolve_table_gainfield(table, apply_field)
            resolved_gainfield.append(mapping)
            interp.append(self._resolve_table_interp(table, mapping))
            spwmap.append(list(table.spwmap))
            if include_calwt:
                calwt.append(bool(getattr(table, "calwt", True)))
        params: dict = {"gaintable": gaintable, "gainfield": resolved_gainfield,
                        "interp": interp, "spwmap": spwmap}
        if include_calwt:
            params["calwt"] = calwt
        return params

    def apply(self, project_code: str, field: str, tables: list[CalTable], *,
              gainfield: str = "", parang: bool = True, flagbackup: bool = False,
              callib: bool = False, **kwargs) -> None:
        """Apply the accumulated calibration tables to a field (applycal).

        By default the explicit parallel ``gaintable``/``gainfield``/``interp``/
        ``spwmap``/``calwt`` lists are built from each :class:`~vlbipy.models.CalTable`
        and passed directly to CASA.  With ``callib=True`` a cal-library file is
        written instead and ``docallib=True`` is used.

        The tables are applied once per field: every name of a comma-separated ``field``,
        or every observed source field when ``field`` is empty, so that ``apply_to``
        restrictions and phase-referencing mappings are resolved per source rather than
        for the group (as the dask-ms backend does).

        Parameters
        ----------
        project_code : str
            Project code.
        field : str
            Field selection to correct (empty = all observed source fields).
        tables : list of CalTable
            Tables to apply, in order.
        gainfield : str
            Optional global field mapping override (empty = resolved per table).
        parang : bool
            Apply the parallactic-angle correction (always on for VLBI).
        callib : bool
            Use a CASA cal-library file instead of explicit parallel lists.
        """
        ms = self.backend.ms_path(project_code)
        usable = [t for t in tables if t.path and Path(t.path).exists()]
        missing = [t.cal_type for t in tables if t not in usable]
        if missing:
            warnings.warn(f"{project_code}: skipping missing calibration table(s): "
                          f"{', '.join(missing)}")
        if not usable:
            raise BackendError(f"{project_code}: no calibration tables to apply")
        if not parang:
            warnings.warn(f"{project_code}: applycal without the parallactic-angle correction")
        if field:
            apply_fields = [name.strip() for name in field.split(",") if name.strip()] or [""]
        else:
            meta = self.backend.data.get_metadata(project_code, [], "")
            apply_fields = sorted({s.source for s in meta.scans})
            if not apply_fields:
                apply_fields = [""]
        for apply_field in apply_fields:
            params = self._compile_apply_params(
                project_code, usable, apply_field, include_calwt=True, callib=callib,
                filename=f"caltables/{apply_field or 'all'}.txt", gainfield=gainfield)
            params.update(kwargs)
            params.update({"vis": str(ms), "parang": parang})
            params.setdefault("flagbackup", flagbackup)
            params.setdefault("applymode", "calflagstrict")
            if apply_field:
                params["field"] = apply_field
            applied = self._tables_for_field(usable, apply_field)
            logger.info("applycal: {} -> field={} ({} tables: {})", ms.name, apply_field or "all",
                        len(applied), ", ".join(t.cal_type for t in applied))
            try:
                if not run_applycal(self.backend.tasks, **params):
                    warnings.warn(f"{project_code}: {ms.name} has no data of {apply_field}: nothing calibrated")
            except RuntimeError as exc:
                raise BackendError(f"{project_code}: applycal failed (field={apply_field!r}, tables="
                                   f"{[t.cal_type for t in usable]}): {exc}") from exc

    def apply_callib(self, project_code: str, callib: str, *, field: str = "", parang: bool = True,
                     **kwargs) -> None:
        """Apply an existing CASA calibration-library file directly to a measurement set."""
        params = dict(kwargs)
        params.update({"vis": str(self.backend.ms_path(project_code)), "docallib": True,
                       "callib": str(callib), "parang": parang})
        params.setdefault("flagbackup", False)
        params.setdefault("applymode", "calflagstrict")
        if field:
            params["field"] = field
        try:
            run_applycal(self.backend.tasks, **params)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: applycal failed (callib={callib!r}): {exc}") from exc

    def _prior_callib(self, project_code: str, tables: Optional[list], table_path: Path, *,
                      field: str = "", callib: bool = False) -> dict:
        """Return the applycal-on-the-fly parameters for a solve's prior tables.

        By default the explicit parallel ``gaintable``/``gainfield``/``interp``/
        ``spwmap`` lists are returned (no ``calwt``: solving tasks do not accept
        it).  With ``callib=True`` a CASA cal library is written instead, named after
        the table it produces, and ``docallib=True``/``callib`` are returned.  The
        ``field`` argument is the current solve field so the per-table mapping can
        resolve ``nearest`` for self-calibration tables.  Returns an empty dict when
        there are no priors.

        Parallel lists cannot restrict a table to some of the fields of one solve, so
        with a multi-field ``field`` a table whose ``apply_to`` does not cover every
        solve field is left out (with a warning): applying a phase calibrator's self-cal
        gains to a fringe finder solved alongside would corrupt it, while leaving them
        out only leaves that residual for the solve to absorb. A cal library applies
        such a table to its own fields (``field=`` on its line), so nothing is dropped there.
        """
        if not tables:
            return {}
        # Interactive callers may pass bare paths; treat those as plain tables.
        tables = [t if isinstance(t, CalTable) else CalTable(Path(str(t)).suffix.lstrip(".") or "prior",
                                                             path=str(t))
                  for t in tables]
        solve_fields = {f.strip() for f in str(field).split(",") if f.strip()}
        if not callib and len(solve_fields) > 1:
            partial = [t for t in tables if getattr(t, "apply_to", "")
                       and not solve_fields <= {f.strip() for f in t.apply_to.split(",") if f.strip()}]
            if partial:
                described = ", ".join(f"{t.cal_type} (apply_to={t.apply_to})" for t in partial)
                warnings.warn(f"{project_code}: {table_path.name}: prior table(s) {described} cover only part of "
                              f"the solve fields {','.join(sorted(solve_fields))}; not applied during the solve")
                tables = [t for t in tables if t not in partial]
            if not tables:
                return {}
        return self._compile_apply_params(
            project_code, tables, field, include_calwt=False, callib=callib,
            filename=f"callibs/{table_path.name}.txt")

    def write_callib(self, project_code: str, tables: list, *, gainfield: str = "",
                     field: str = "", filename: str = "caltables.txt") -> Path:
        """Write a CASA cal-library file listing the tables to apply, and return its path.

        The cal library is applycal's declarative form: one line per table with
        its own interpolation, field mapping and spectral-window mapping. Using
        it instead of parallel ``gaintable``/``interp``/``spwmap``/``gainfield``
        lists means the exact calibration applied is a readable artefact next to
        the data — which is the record you need months later to know what was
        done, and what a reviewer would ask for.

        ``fldmap`` is resolved per table and per ``field``: a table solved on the
        requested field uses ``nearest``, a target field uses the table's own
        ``gainfield`` (phase referencing), and field-independent tables carry no
        ``fldmap`` at all.  A non-empty ``gainfield`` argument overrides that
        resolution for callers that need backward-compatible behaviour.

        ``calwt`` comes from each table and defaults to True, matching CASA's own
        default. Writing False instead would silently stop the weights being
        calibrated — on a heterogeneous VLBI array that misweights every baseline
        to a sensitive antenna, and it changes the solutions themselves, because
        the solvers are weighted fits.

        Parameters
        ----------
        tables : list of CalTable
            Tables in application order.
        gainfield : str
            Optional global field mapping override (empty = resolved per table).
        field : str
            The field being corrected, used to resolve the per-table mapping.
        filename : str
            Output name inside the working directory.

        Returns
        -------
        pathlib.Path
            The written cal-library file.
        """
        path = self.work_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# vlbipy cal library for {project_code}",
                 "# one line per calibration table, in application order",
                 "# tinterp/finterp = time/frequency interpolation; fldmap = solutions to"
                 " transfer from; spwmap = subband mapping"]
        for table in tables:
            mapping = gainfield or self._resolve_table_gainfield(table, field)
            interp = self._resolve_table_interp(table, mapping).split(",")
            entry = [f"caltable='{table.path}'",
                     f"calwt={bool(getattr(table, 'calwt', True))}",
                     f"tinterp='{interp[0] or 'linear'}'"]
            if len(interp) > 1 and interp[1]:
                entry.append(f"finterp='{interp[1]}'")
            if mapping:
                entry.append(f"fldmap='{mapping}'")
            if table.spwmap:
                entry.append(f"spwmap={list(table.spwmap)}")
            if getattr(table, "apply_to", ""):
                entry.insert(1, f"field='{table.apply_to}'")
            lines.append(" ".join(entry))
        path.write_text("\n".join(lines) + "\n")
        logger.info("cal library written: {} ({} table(s))", path, len(tables))
        return path

    def _verify_apriori_inputs(self, project_code: str, antab: Optional[str] = None) -> dict:
        """Fail early unless the MS carries the Tsys / gain-curve data gencal needs.

        Amplitude calibration silently produces garbage when SYSCAL is empty, so
        this refuses to continue instead. The MS is already built by this point,
        so a backend that cannot load an ``.antab`` into it needs the file
        appended to the FITS-IDI files and the data re-imported. This reports
        exactly that, naming the ``.antab`` when one is on disk; a backend that
        can (``data.load_antab``) loads it here.

        Parameters
        ----------
        project_code : str
            Project code.
        antab : str, optional
            Path to the ``.antab`` file, when the caller located one.
        """
        report = self.backend.data.check_apriori_data(project_code)
        in_place = self.backend.supports("data", "load_antab")
        if in_place and antab and not (report["has_tsys"] and report["has_gc"]):
            self.backend.data.load_antab(project_code, antab, replace=False)
            report = self.backend.data.check_apriori_data(project_code)
        if in_place and not (report["has_tsys"] and report["has_gc"]):
            missing = " or ".join(what for what, found in (("system temperatures", report["has_tsys"]),
                                                           ("gain curves", report["has_gc"])) if not found)
            raise BackendError(f"{project_code}: the measurement set has no valid {missing}, so amplitudes cannot be "
                               f"calibrated. Put {project_code}.antab next to the data (EVN: from the archive) and "
                               "run again: it is loaded into the measurement set, no new import is needed.")
        if not report["has_tsys"]:
            hint = (f"append it with casavlbitools and re-import: the file {antab} is on disk"
                    if antab else
                    f"no {project_code}.antab found either — download it from the archive "
                    "(EVN: the .antab lives next to the FITS-IDI files)")
            raise BackendError(
                f"{project_code}: the measurement set has no valid system-temperature data "
                f"(SYSCAL is empty or all-negative), so amplitudes cannot be calibrated. "
                f"Tsys must be in the FITS-IDI before import — {hint}, then re-run "
                f"import_data(force=True).")
        if not report["has_gc"]:
            raise BackendError(
                f"{project_code}: the measurement set has no gain-curve data (GAIN_CURVE is "
                f"empty). Append the .antab gain curves to the FITS-IDI files and re-run "
                f"import_data(force=True).")
        if report["gc_is_trivial"]:
            warnings.warn(f"{project_code}: every gain-curve coefficient is 1.0 — the elevation "
                          "dependence of the antenna gain will not be corrected")
        missing = [n for n in report["antennas_without_tsys"] if n in report["antennas_with_data"]]
        if missing:
            warnings.warn(f"{project_code}: no valid Tsys for {', '.join(missing)}; their "
                          "amplitude scale stays uncalibrated")
        return report

    def scan_snr(self, project_code: str, field: str, *, refant: str = "",
                 channel_fraction: float = 0.8, scans: Optional[list] = None,
                 metadata: Optional[ObsMetadata] = None, gaintable: Optional[list] = None,
                 minsnr: float = 0.0, max_scans: int = 0, callib: bool = False,
                 reuse: bool = False, **kwargs) -> ScanSNRSurvey:
        """Measure fringe SNR per scan, antenna and polarization on the calibrators.

        Runs one ``fringefit`` with ``solint='inf', combine='spw'`` over the central
        ``channel_fraction`` of each subband — one solution per scan, antenna and
        polarization — and reads the SNR column back into a
        :class:`~vlbipy.models.ScanSNRSurvey`. The resulting table is a diagnostic
        product (``<code>.snr``) and is *not* added to the gain-table chain.

        Parameters
        ----------
        project_code : str
            Project code (the MS must exist).
        field : str
            Calibrator field selection (comma-separated source names).
        refant : str
            Reference antenna; its own solutions carry a sentinel SNR and are masked.
        channel_fraction : float
            Fraction of central channels per subband to use (default 0.8).
        scans : list, optional
            Restrict to these scan numbers (default: every scan on ``field``).
        max_scans : int
            Sample at most this many scans, spread evenly over the observation
            (0 = every scan). A fringe fit per scan is the most expensive part of
            inspection, and the survey only needs *relative* SNR to rank
            antennas and scans, so a representative sample is enough.
        metadata : ObsMetadata, optional
            Reuse already-loaded metadata instead of re-reading the MS.
        gaintable : list, optional
            Prior calibration tables to apply on the fly (e.g. Tsys/gain curve).
        minsnr : float
            Minimum SNR for fringefit to keep a solution (0 = keep everything, so
            weak antennas appear in the survey rather than silently vanishing).
        callib : bool
            Use a CASA cal-library file for the on-the-fly priors instead of
            explicit parallel lists.
        reuse : bool
            Read an existing ``<code>.snr`` table instead of solving again (a
            resumed run: the fringe fit is the expensive part).

        Returns
        -------
        ScanSNRSurvey
        """
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found; "
                               "run import_data() before the SNR survey")
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        spw = self._solve_spw(meta, channel_fraction)
        refant = self.refant_chain(meta, refant)
        scans = self._survey_scans(meta, field, scans, max_scans)
        table_path = self.backend.caldir() / f"{project_code}.snr"
        if reuse and table_path.is_dir():
            logger.info("scan_snr: reading the existing survey table {}", table_path.name)
            return self._read_snr_table(table_path, meta, refant, channel_fraction, field)
        if table_path.exists():
            shutil.rmtree(table_path)

        ff_kwargs = {"vis": str(ms), "caltable": str(table_path), "field": field, "spw": spw,
                     "solint": "inf", "combine": "spw", "refant": refant, "zerorates": False,
                     "corrdepflags": True, "minsnr": float(minsnr), "parang": True}
        # The parallel-list form needs the spwmap and gainfield aligned per table;
        # the cal-library path resolves them per table into a file.  Both preserve
        # field-specific mappings (nearest for self-calibration, table.gainfield for
        # phase referencing) instead of a single global override.
        ff_kwargs.update(self._prior_callib(project_code, gaintable, table_path,
                                               field=field, callib=callib))
        if scans:
            ff_kwargs["scan"] = ",".join(str(s) for s in scans)
        logger.info("scan_snr: fringefit over {} (spw={}, refant chain {}, central {:.0%} of channels)",
                    field or "all fields", spw, refant, channel_fraction)
        try:
            self._run_fringefit_task(ff_kwargs)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: scan_snr fringefit failed "
                               f"(field={field!r}, refant={refant!r}): {exc}") from exc

        survey = self._read_snr_table(table_path, meta, refant, channel_fraction, field)
        detected = len(survey.values_for())
        total = len(survey.scan_numbers) * len(survey.antennas) * max(1, len(survey.polarizations))
        logger.info("scan_snr: {} scans x {} antennas x {} pols; {}/{} solutions found",
                    len(survey.scan_numbers), len(survey.antennas), len(survey.polarizations),
                    detected, total)
        for antenna in survey.dead_antennas():
            logger.warning("scan_snr: antenna {} has no usable fringes (median SNR < 3)", antenna)
        return survey

    def _survey_scans(self, metadata: ObsMetadata, field: str, scans: Optional[list],
                      max_scans: int) -> Optional[list]:
        """Return the scan numbers to survey, sampling evenly when there are too many.

        A per-scan fringe fit is the dominant cost of inspection, and the survey
        only needs relative SNR, so beyond ``max_scans`` an evenly spread sample
        over the observation carries the same information for a fraction of the
        time. What was dropped is logged: a silent cap would read as full coverage.
        """
        if scans:
            candidates = list(scans)
        else:
            wanted = [f for f in field.split(",") if f]
            candidates = [s.scan_number for s in metadata.scans
                          if not wanted or s.source in wanted]
        if not candidates or max_scans <= 0 or len(candidates) <= max_scans:
            return scans if scans else None
        step = len(candidates) / float(max_scans)
        sampled = [candidates[min(len(candidates) - 1, int(i * step))] for i in range(max_scans)]
        sampled = sorted(dict.fromkeys(sampled))
        logger.info("scan_snr: sampling {} of {} scan(s) on {} (every ~{:.1f}th; raise "
                    "[calibration].snr_max_scans to survey all)", len(sampled), len(candidates),
                    field or "all fields", step)
        return sampled

    def refant_chain(self, metadata: ObsMetadata, requested: str = "") -> str:
        """Return a comma-separated reference-antenna fallback chain for CASA.

        A single reference antenna is not safe: it may be flagged in exactly the
        scans being solved, and CASA then fails the whole solve with "No valid
        reference antenna supplied". Passing the full ranked chain lets CASA fall
        back per solution interval instead.

        The order is: antennas the caller asked for, then the built-in
        :data:`vlbipy.selection.REFANT_PRIORITY` list, then everything else by scan coverage.
        Dish size is deliberately not the primary key — DISH_DIAMETER is often 0
        in FITS-IDI-derived measurement sets.

        Parameters
        ----------
        metadata : ObsMetadata
            Observation metadata (supplies the observed antennas).
        requested : str
            Preferred antenna(s), comma-separated; unknown names are dropped.
        """
        from ..selection import rank_reference_antennas

        chain = rank_reference_antennas(metadata, requested)
        if not chain:
            raise BackendError("cannot pick a reference antenna: no antenna has data")
        return ",".join(chain)

    def _solve_spw(self, metadata: ObsMetadata, channel_fraction: float) -> str:
        """Return the CASA spw selection every solve uses: central channels of the usable band.

        The usable band is the subbands at least two antennas recorded
        (:attr:`~vlbipy.models.ObsMetadata.usable_subbands`). A subband a single antenna recorded
        has no baseline, so including it gives nothing to fit while widening the band a
        ``combine='spw'`` solve references its delay to. The selection is left as ``"*"`` when
        every subband is usable, which is the homogeneous-array case.

        Parameters
        ----------
        metadata : ObsMetadata
            Observation metadata (supplies the channel count and subband participation).
        channel_fraction : float
            Fraction of central channels of each subband to solve on.
        """
        usable, n_subbands = metadata.usable_subbands, metadata.freq_setup.n_subbands
        # No restriction when every subband is usable, nor when participation left nothing to go on.
        subbands = usable if 0 < len(usable) < n_subbands else ()
        if subbands:
            logger.info("solving on the usable band only: subband(s) {} of {} have at least two antennas",
                        compact_subband_selection(subbands), n_subbands)
        return central_channel_selection(metadata.freq_setup.n_channels, channel_fraction, subbands)

    def read_snr_table(self, project_code: str, metadata: ObsMetadata,
                       refant: str = "") -> Optional[ScanSNRSurvey]:
        """Reload the stored SNR survey table ``<caldir>/<code>.snr`` without re-running fringefit.

        Returns ``None`` when the table does not exist. The survey's field selection is
        not stored in the table, so every scan is kept (rows only exist for the
        surveyed calibrator scans anyway).
        """
        table_path = self.backend.caldir() / f"{project_code}.snr"
        if not table_path.is_dir():
            return None
        return self._read_snr_table(table_path, metadata, refant, channel_fraction=0.8, field="")

    def _read_snr_table(self, table_path: Path, metadata: ObsMetadata, refant: str,
                        channel_fraction: float, field: str) -> ScanSNRSurvey:
        """Read a fringe caltable's SNR column into a ScanSNRSurvey keyed by scan/antenna/pol."""
        table = self.backend.tools.table()
        if not table.open(str(table_path)):
            raise BackendError(f"could not open SNR caltable {table_path}")
        try:
            times = np.asarray(table.getcol("TIME"))
            antenna_ids = np.asarray(table.getcol("ANTENNA1"))
            # ANTENNA2 holds the reference antenna *actually used* for each solution, which
            # varies across scans whenever CASA falls back down the refant chain.
            refant_ids = np.asarray(table.getcol("ANTENNA2"))
            snr = np.asarray(table.getcol("SNR")).T     # -> (nrows, nchan, nparam)
            flags = np.asarray(table.getcol("FLAG")).T  # -> (nrows, nchan, nparam)
        finally:
            table.close()
        if not table.open(str(table_path / "ANTENNA")):
            raise BackendError(f"could not open the ANTENNA subtable of {table_path}")
        try:
            table_antennas = [str(n) for n in table.getcol("NAME")]
        finally:
            table.close()

        n_param = snr.shape[2] if snr.ndim == 3 else 1
        # A Fringe Jones table holds (phase, delay, rate[, disp]) per polarization: 3 or 4 parameters, 6 or 8
        # for two hands. The SNR is replicated across them, so stride to the first parameter of each
        # polarization. Any other width is one parameter per polarization.
        if n_param in (3, 4, 6, 8):
            n_pol, stride = _fringe_param_layout(n_param)
        else:
            n_pol, stride = max(1, n_param), 1
        pol_labels = polarization_labels(metadata, n_pol)

        wanted_sources = [f for f in field.split(",") if f] if field else []
        scans = [s for s in metadata.scans if not wanted_sources or s.source in wanted_sources]
        scan_index = {s.scan_number: i for i, s in enumerate(scans)}
        antennas = [a.name for a in metadata.observed_antennas] or list(metadata.antennas)
        antenna_index = {name: i for i, name in enumerate(antennas)}

        nan = float("nan")
        matrices = {label: [[nan] * len(antennas) for _ in scans] for label in pol_labels}
        refants_used: dict[str, int] = {}
        for row, time in enumerate(times):
            scan = self._scan_for_time(scans, float(time))
            if scan is None:
                continue
            name = (table_antennas[int(antenna_ids[row])]
                    if int(antenna_ids[row]) < len(table_antennas) else "")
            if name not in antenna_index:
                continue
            reference = int(refant_ids[row]) if row < len(refant_ids) else -1
            if 0 <= reference < len(table_antennas):
                refants_used[table_antennas[reference]] = refants_used.get(
                    table_antennas[reference], 0) + 1
            # A solution against itself is the reference antenna's sentinel, not a measurement.
            if reference == int(antenna_ids[row]):
                continue
            for pol in range(n_pol):
                column = pol * stride
                value = float(snr[row, 0, column]) if snr.ndim == 3 else float(snr[row])
                flagged = bool(flags[row, 0, column]) if flags.ndim == 3 else bool(flags[row])
                if flagged or value <= 0.0 or value == _REFANT_SNR_SENTINEL:
                    continue
                matrices[pol_labels[pol]][scan_index[scan.scan_number]][antenna_index[name]] = value

        used = sorted(refants_used, key=lambda n: -refants_used[n])
        if len(used) > 1:
            logger.info("scan_snr: reference antenna varied across scans: {}",
                        ", ".join(f"{n} ({refants_used[n]})" for n in used))
        return ScanSNRSurvey(project_code=metadata.project_code,
                             scan_numbers=[s.scan_number for s in scans],
                             scan_sources=[s.source for s in scans], antennas=antennas,
                             snr=matrices, channel_fraction=channel_fraction,
                             refant=",".join(used) if used else refant.split(",")[0])

    def _scan_for_time(self, scans: list[Scan], time: float) -> Optional[Scan]:
        """Return the scan whose time range contains ``time`` (nearest within a scan length)."""
        for scan in scans:
            if scan.time_start <= time <= scan.time_end:
                return scan
        # Solution timestamps sit at interval centres; fall back to the nearest scan.
        nearest = min(scans, key=lambda s: abs((s.time_start + s.time_end) / 2.0 - time),
                      default=None)
        if nearest is None:
            return None
        midpoint = (nearest.time_start + nearest.time_end) / 2.0
        return nearest if abs(midpoint - time) <= max(nearest.duration_sec, 60.0) else None


def _leading_low_seconds(offsets: np.ndarray, amps: np.ndarray, sigma: float,
                         integration: float, max_seconds: float = 120.0) -> float:
    """Return how many seconds of leading-low data exist in a single baseline/scan timeseries.

    Computes the stable level from samples beyond a guard region (avoiding the ramp itself
    depressing the median), then counts consecutive low samples from the start.

    Parameters
    ----------
    offsets : numpy.ndarray
        Time offsets from scan start (seconds), already sorted ascending.
    amps : numpy.ndarray
        Amplitude values corresponding to *offsets*, same length.
    sigma : float
        Number of MAD-based sigmas below the stable level that counts as "low".
    integration : float
        Integration time (seconds); added to the last low sample's offset to give the stretch.
    max_seconds : float
        Upper bound on the returned value.

    Returns
    -------
    float
        Duration of the leading low stretch in seconds, or 0.0 when none is detected.
    """
    from ..statistics import mad_sigma
    if offsets.size < 5:
        return 0.0
    # Guard region: estimate the stable level from samples well past any plausible ramp.
    scan_span = float(offsets[-1] - offsets[0]) + integration
    guard = max(3.0 * integration, min(max_seconds, scan_span / 4.0))
    stable_mask = offsets > guard
    if np.count_nonzero(stable_mask) >= 5:
        stable = amps[stable_mask]
        level = float(np.median(stable))
        noise = mad_sigma(stable)
    else:
        # Fall back to whole-scan median/MAD when too few stable samples.
        level = float(np.median(amps))
        noise = mad_sigma(amps)
    if not np.isfinite(noise) or noise <= 0:
        return 0.0
    low = amps < level - sigma * noise
    if not low.size or not low[0]:
        return 0.0
    end = 0
    while end < low.size and low[end]:
        end += 1
    return min(float(offsets[end - 1] + integration), max_seconds)


def _scan_consensus(lows: list[float], min_agree: int = 2) -> float:
    """Combine per-baseline leading-low durations into a single scan estimate via median consensus.

    A genuinely off-source antenna drags down *every* baseline it participates in.
    Requiring at least half (and at least *min_agree*) of the baselines to report a
    positive stretch separates "this antenna slewed" from "one far-end baseline had a
    glitch". The median of the positive values is robust to one outlier baseline that
    reports a much shorter or longer ramp.

    Parameters
    ----------
    lows : list[float]
        Per-baseline leading-low durations for one antenna in one scan (may contain zeros).
    min_agree : int
        Minimum number of baselines that must report a positive stretch for consensus.

    Returns
    -------
    float
        Median of the positive values if consensus is reached, otherwise 0.0.
    """
    if not lows:
        return 0.0
    positive = [v for v in lows if v > 0]
    n_pos = len(positive)
    # Require at least half of all baselines AND at least min_agree.
    if n_pos < min_agree or n_pos < len(lows) / 2.0:
        return 0.0
    return float(np.median(positive))


class CasaFlagOps(FlagOps):
    """Flagging via casatasks.flagdata (plus AOFlagger when it is installed)."""

    #: flagdata parameters per mode; ``kind`` -> (mode, extra kwargs).
    # Auto-flaggers must never extend flags across baselines: VLBI antenna sensitivities
    # differ by orders of magnitude, so what is an outlier on one baseline is signal
    # on another. tfcrop/rflag already judge each baseline on its own statistics.
    MODES = {"autocorr": ("manual", {"autocorr": True}),
             "quack": ("quack", {"quackmode": "beg"}),
             "tfcrop": ("tfcrop", {"datacolumn": "data", "timecutoff": 4.0, "freqcutoff": 3.0,
                                   "extendflags": False}),
             "rflag": ("rflag", {"datacolumn": "corrected", "extendflags": False}),
             "manual": ("manual", {}),
             "from_file": ("list", {})}

    def run(self, project_code: str, kind: str, *, field: str = "", **kwargs) -> float:
        """Run one flagging mode and return the fraction of observable data it newly flagged.

        The fraction is measured as the change in the total flagged fraction, so
        it reports the effect of *this* operation rather than the cumulative
        state. See :meth:`flagged_fraction` for what "observable" excludes.
        """
        ms = self.backend.ms_path(project_code)
        if not ms.is_dir():
            raise BackendError(f"{project_code}: measurement set {ms} not found")
        before = self.flagged_fraction(project_code)
        if kind == "aoflagger":
            self._run_aoflagger(project_code, field=field, **kwargs)
        else:
            self._run_flagdata(project_code, kind, field=field, **kwargs)
        after = self.flagged_fraction(project_code)
        delta = max(0.0, after - before)
        if kind == "autocorr":
            # Autocorrelations are outside the statistic by definition, so this step can
            # only ever report 0%; say so rather than let it read as "did nothing".
            logger.info("flag[autocorr]: autocorrelations flagged (they are excluded from "
                        "the flagging statistics, so this reports 0% by construction)")
            return delta
        logger.info("flag[{}]: {:.2%} newly flagged ({:.1%} -> {:.1%} {})",
                    kind, delta, before, after, self.statistics_basis(project_code))
        return delta

    def _run_flagdata(self, project_code: str, kind: str, *, field: str = "", **kwargs) -> None:
        """Translate a vlbipy flagging mode into a casatasks.flagdata call."""
        ms = self.backend.ms_path(project_code)
        if kind not in self.MODES and kind not in ("edges", "fitsidi"):
            raise self._unsupported(f"run[{kind}]", f"known modes: {', '.join(self.MODES)}, edges, fitsidi")
        if kind == "fitsidi":
            self._apply_fitsidi_flags(project_code)
            return
        params: dict = {"vis": str(ms), "flagbackup": False}
        if field:
            params["field"] = field
        if kind == "edges":
            per_antenna = kwargs.pop("per_antenna", None) or {}
            if per_antenna:
                # One command per antenna, so a station with a clean band keeps it.
                commands = []
                for name, (left, right) in sorted(per_antenna.items()):
                    spw = self._edge_spw_selection(project_code, left=left, right=right, **kwargs)
                    if spw:
                        commands.append(f"antenna='{name}' spw='{spw}'")
                if not commands:
                    logger.info("flag[edges]: no antenna needs trimming")
                    return
                logger.info("flagdata edges: {} per-antenna command(s), e.g. {}",
                            len(commands), commands[0])
                try:
                    self.backend.tasks.flagdata(vis=str(ms), mode="list", inpfile=commands,
                                                flagbackup=False, action="apply")
                except RuntimeError as exc:
                    raise BackendError(f"{project_code}: flagdata[edges] failed: {exc}") from exc
                return
            spw = self._edge_spw_selection(project_code, **kwargs)
            if not spw:
                logger.info("flag[edges]: nothing to trim (subbands are too narrow or flat)")
                return
            params.update(mode="manual", spw=spw)
        else:
            mode, extra = self.MODES[kind]
            params["mode"] = mode
            params.update(extra)
            if kind == "quack":
                params["quackinterval"] = float(kwargs.pop("interval", 0.0) or 0.0)
                if kwargs.get("antenna"):
                    params["antenna"] = str(kwargs["antenna"])
                if params["quackinterval"] <= 0.0:
                    logger.info("flag[quack]: interval is 0 s; nothing to do")
                    return
            if kind == "from_file":
                params["inpfile"] = str(kwargs.pop("flagfile"))
            if kind in ("manual", "tfcrop", "rflag"):
                # Caller overrides (e.g. datacolumn='corrected' once calibrated, or a
                # tighter cutoff) win over the mode defaults.
                params.update({k: v for k, v in kwargs.items() if v not in (None, "")})
        logger.info("flagdata {}", " ".join(f"{k}={v!r}" for k, v in params.items() if k != "vis"))
        try:
            self.backend.tasks.flagdata(**params)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: flagdata[{kind}] failed: {exc}") from exc

    def _read_columns(self, table_path: Path, columns: tuple, *, required: bool = True) -> dict:
        """Columns of one table as numpy arrays (empty arrays for an empty table); ``required=False`` gives
        an empty dict when the table does not exist."""
        if not required and not table_path.is_dir():
            return {}
        handle = self.backend.tools.table()
        if not handle.open(str(table_path)):
            raise BackendError(f"could not open {table_path}")
        try:
            if handle.nrows() == 0:
                return {name: np.asarray([]) for name in columns}
            return {name: np.asarray(handle.getcol(name)) for name in columns}
        finally:
            handle.close()

    def _apply_fitsidi_flags(self, project_code: str) -> int:
        """Apply the FLAG_CMD rows the FITS-IDI import wrote (the correlator's FLAG table), then mark them
        APPLIED. Returns the number of commands applied.

        Every row is applied, applied before or not: this runs as the a-priori flag step, after an
        ``--scratch`` reset may have cleared the flags again. Commands are built by
        :func:`vlbipy.flag_cmd.commands_from_flag_cmd` (time range from TIME/INTERVAL, IDs to names).
        """
        from ..flag_cmd import commands_from_flag_cmd
        ms = self.backend.ms_path(project_code)
        rows = self._read_columns(ms / "FLAG_CMD", ("TIME", "INTERVAL", "COMMAND"), required=False)
        if not rows or not len(rows["TIME"]):
            warnings.anomaly(f"{project_code}: the measurement set has no FLAG_CMD rows (the FITS-IDI file carried "
                             "no FLAG table); no a-priori flags were applied")
            return 0
        antennas = [str(n) for n in self._read_columns(ms / "ANTENNA", ("NAME",))["NAME"]]
        fields = [str(n) for n in self._read_columns(ms / "FIELD", ("NAME",))["NAME"]]
        result = commands_from_flag_cmd(rows["TIME"], rows["INTERVAL"], rows["COMMAND"], antennas, fields)
        if result["skipped"]:
            warnings.anomaly(f"{project_code}: {len(result['skipped'])} FLAG_CMD row(s) could not be applied: "
                             + "; ".join(result["skipped"][:5]) + (" ..." if len(result["skipped"]) > 5 else ""))
        commands = result["commands"]
        logger.info("flag[fitsidi]: {} FITS-IDI flag command(s) from FLAG_CMD ({})", len(commands),
                    ", ".join(f"{name} {count}" for name, count in sorted(result["per_antenna"].items())))
        if not commands:
            return 0
        try:
            self.backend.tasks.flagdata(vis=str(ms), mode="list", inpfile=commands, flagbackup=False,
                                        action="apply")
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: flagdata[fitsidi] failed: {exc}") from exc
        self._mark_flag_cmd_applied(ms / "FLAG_CMD")
        return len(commands)

    def _mark_flag_cmd_applied(self, table_path: Path) -> None:
        """Set APPLIED on every FLAG_CMD row (what ``flagcmd(action='apply')`` records)."""
        handle = self.backend.tools.table()
        if not handle.open(str(table_path), nomodify=False):
            logger.warning("could not open {} to mark its rows applied", table_path)
            return
        try:
            handle.putcol("APPLIED", np.ones(handle.nrows(), dtype=bool))
        finally:
            handle.close()

    def _spike_departures(self, amplitude: np.ndarray, finite: np.ndarray, threshold: float,
                          smooth_bins: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the time bins where a baseline's amplitude spikes or drops, and every bin's departure.

        The second array is the fractional departure of each time bin from the local
        level (``nan`` where there is none), for callers that need its size as well.

        The decision is made on the baseline's *level* — the median over channels of
        each time bin — not on individual time/frequency cells. A single cell is one
        baseline, one channel, 25 seconds of data: thermal noise alone moves it by tens
        of percent (on rsm07, 90% of cells sit within 50% of the local level), so no
        per-cell cut can separate noise from defects. Averaging the channels first
        divides that noise by roughly the square root of their number and leaves a
        smooth series in which a real spike or drop stands out.

        The level is compared with its own running median rather than one value for the
        whole track: a baseline's amplitude drifts as the source rises and sets and as
        the gains wander — largest on the long baselines — and judging that drift
        against a single median condemns whole stretches of good data. Frequency
        structure (RFI) is left to the tfcrop/aoflagger steps, which run earlier.

        Parameters
        ----------
        amplitude : numpy.ndarray
            Amplitude array, time x frequency.
        finite : numpy.ndarray
            Boolean mask of usable samples.
        threshold : float
            Robust-sigma cut on the fractional departure from the local level.
        smooth_bins : int
            Window, in time bins, of the running median that tracks the level: long
            enough to average the noise, short enough to follow genuine drifts.

        Returns
        -------
        numpy.ndarray
            Indices of the offending time bins (empty when the baseline is clean).
        """
        from ..statistics import mad_sigma, running_median

        empty = (np.zeros(0, dtype=int), np.full(amplitude.shape[0], np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = np.nanmedian(np.where(finite, amplitude, np.nan), axis=1)
            level = running_median(profile, window=smooth_bins)
            level = np.where(np.isfinite(level) & (level > 0.0), level, np.nan)
            if not np.isfinite(level).any():
                return empty
            relative = profile / level - 1.0
        usable = np.isfinite(relative)
        if usable.sum() < 5:
            return empty[0], relative
        sigma = mad_sigma(relative[usable])
        if not np.isfinite(sigma) or sigma <= 0.0:
            return empty[0], relative
        return np.where(usable & (np.abs(relative) > threshold * sigma))[0], relative

    def _noise_departures(self, amplitude: np.ndarray, counts: np.ndarray, finite: np.ndarray,
                          threshold: float, smooth_bins: int) -> np.ndarray:
        """Return the time bins where a noise-dominated baseline is noisier than its own sample count allows.

        On a baseline that is mostly noise — a faint target — a bin's amplitude is set by
        how many samples went into it, |V| ~ sigma / sqrt(n), so the level of
        :meth:`_spike_departures` swings with the flagging and the bin width and that test
        sees a tenth of a perfectly good baseline as anomalous. Multiplying each channel
        by ``sqrt(n)`` removes that dependence: what is left is the per-sample noise,
        which only drifts slowly (Tsys, elevation) and is tracked by a running median. A
        bin that rises above it by more than ``threshold`` robust sigmas carries noise or
        interference the weights do not account for. Only rises are flagged: a quieter
        bin is not a defect.

        Parameters
        ----------
        amplitude, counts : numpy.ndarray
            Amplitude and number of averaged samples, time x frequency.
        finite : numpy.ndarray
            Boolean mask of usable samples.
        threshold : float
            Robust-sigma cut on the fractional rise above the local per-sample noise.
        smooth_bins : int
            Window, in time bins, of the running median of the per-sample noise.

        Returns
        -------
        numpy.ndarray
            Indices of the offending time bins.
        """
        from ..statistics import mad_sigma, running_median

        usable = finite & (counts > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            noise = np.nanmedian(np.where(usable, amplitude * np.sqrt(counts), np.nan), axis=1)
            level = running_median(noise, window=smooth_bins)
            level = np.where(np.isfinite(level) & (level > 0.0), level, np.nan)
            relative = noise / level - 1.0
        ok = np.isfinite(relative)
        if ok.sum() < 5:
            return np.zeros(0, dtype=int)
        sigma = mad_sigma(relative[ok])
        if not np.isfinite(sigma) or sigma <= 0.0:
            return np.zeros(0, dtype=int)
        return np.where(ok & (relative > threshold * sigma))[0]

    @staticmethod
    def _baseline_coherence(values: np.ndarray) -> float:
        """How much of a baseline's amplitude is signal: 1 for a strong source, towards 0 for noise.

        Per time bin, the amplitude of the channel-averaged visibility over the mean
        channel amplitude; the median over the bins. Noise averages down across the
        channels while a calibrated source does not.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.abs(np.nanmean(values, axis=1)) / np.nanmean(np.abs(values), axis=1)
        ratio = ratio[np.isfinite(ratio)]
        return float(np.median(ratio)) if ratio.size else 0.0

    def _spike_bins(self, amplitude: np.ndarray, finite: np.ndarray, threshold: float, smooth_bins: int) -> np.ndarray:
        """Return only the time bins of :meth:`_spike_departures`."""
        return self._spike_departures(amplitude, finite, threshold, smooth_bins)[0]

    def outliers(self, project_code: str, *, field: str = "", threshold: float = 5.0,
                 column: str = "corrected", max_time_bins: int = 400, dry_run: bool = False,
                 metadata: Optional[ObsMetadata] = None, **kwargs) -> dict:
        """Flag visibilities that break the smoothness of their own baseline.

        Calibrated data varies slowly along both time and frequency, so a point
        that departs from its own baseline's median by more than ``threshold``
        robust sigmas is a defect rather than signal. Judging each baseline
        against *itself* is what makes this safe on real arrays: a short
        eMERLIN spacing legitimately shows amplitudes many times higher than an
        intercontinental one, and a global cut would flag the whole station.

        The decision is made per baseline, per field, on the baseline's channel-averaged
        level against its own running median (see :meth:`_spike_bins`), so what gets
        flagged is a time bin whose amplitude genuinely spikes or drops. Each part of
        that matters. Pooling the fields puts the brightest source far above the faint
        majority's median; judging against one median for the whole track condemns the
        slow drift of a long baseline; and judging individual time/frequency cells
        condemns ordinary thermal noise. Any of the three flags whole stretches of good
        data — and when that data belongs to the scan the instrumental delay is solved
        on, the next pass loses those antennas entirely and applycal then flags them
        across the whole observation.

        Amplitude drives the decision — it is where interference and correlator
        problems show up most cleanly — with the phase scatter reported for
        information.

        Parameters
        ----------
        field : str
            Restrict to one field (empty = all, each judged separately).
        threshold : float
            Robust-sigma cut on amplitude.
        dry_run : bool
            Measure and report without applying any flags.

        Returns
        -------
        dict
            ``n_outliers``, ``fraction``, ``per_baseline`` (worst first) and
            ``flagged_fraction_of_data`` when the flags were applied.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        names = [f for f in field.split(",") if f] or sorted({s.source for s in meta.scans})
        smooth_bins = max(3, int(kwargs.pop("smooth_bins", 9)))
        max_baseline_fraction = float(kwargs.pop("max_baseline_fraction", 0.1))
        gross_departure = float(kwargs.pop("gross_departure", 0.25))
        gross_max_fraction = float(kwargs.pop("gross_max_fraction", 0.35))
        gross_min_bins = int(kwargs.pop("gross_min_bins", 30))
        gross_min_coherence = float(kwargs.pop("gross_min_coherence", 0.5))
        commands: list[str] = []
        per_baseline: list[tuple[str, float]] = []
        suspect: list[tuple[str, float]] = []
        total_points = 0
        total_outliers = 0

        for name in names:
            try:
                spectra = self.backend.data.read_dynamic_spectra(
                    project_code, field=name, column=column, max_time_bins=max_time_bins,
                    stokes_i=True, metadata=meta)
            except BackendError as exc:
                logger.info("outliers: skipping field {} ({})", name, exc)
                continue
            times = np.asarray(spectra["times"], dtype=float)
            half = (times[1] - times[0]) / 2.0 if times.size > 1 else 1.0
            stamp = "%Y/%m/%d/%H:%M:%S.%f"
            sample_counts = spectra.get("counts") or {}
            for (first, second), values in spectra["baselines"].items():
                amplitude = np.abs(values)
                finite = np.isfinite(amplitude)
                if finite.sum() < 20:
                    continue
                total_points += int(finite.sum())
                counts = sample_counts.get((first, second))
                noise_test = counts is not None and self._baseline_coherence(values) < gross_min_coherence
                if noise_test:
                    # Mostly noise: judge the per-sample noise, not the amplitude level (see _noise_departures).
                    bad_bins = self._noise_departures(amplitude, np.asarray(counts), finite, threshold, smooth_bins)
                    relative = None
                else:
                    bad_bins, relative = self._spike_departures(amplitude, finite, threshold, smooth_bins)
                bad_bins = bad_bins[bad_bins < times.size]
                if not bad_bins.size:
                    continue
                # Spikes and drops are rare events. A criterion that wants to remove a
                # large share of one baseline has misfitted it — too few time bins to
                # measure a spread, or a level it cannot follow — and acting on that
                # verdict is how good antennas get erased from the calibration scan.
                # Report the baseline instead of gutting it.
                share = float(finite[bad_bins].sum()) / float(finite.sum())
                if share > max_baseline_fraction and noise_test:
                    logger.info("outliers: {} {}&{} is {:.0%} noisier than its sample count allows — too much "
                                "to be spikes; leaving it untouched", name, first, second, share)
                    suspect.append((f"{name} {first}&{second}", share))
                    continue
                if share > max_baseline_fraction:
                    # Too many for the sigma cut to be trusted - but on a well-sampled baseline the
                    # bins that sit far from the local level in absolute terms (an antenna still
                    # slewing, a dropout) are bad whatever the statistics say. Keep only those.
                    # Only where the source itself sets the amplitude, though: on a baseline that
                    # is mostly noise (a faint target, a long spacing on a weak source) the level
                    # of a bin follows how many samples went into it, and cutting on it would
                    # flag good data and bias what is left.
                    populated = int(np.isfinite(relative).sum())
                    coherence = self._baseline_coherence(values)
                    gross = bad_bins[np.abs(relative[bad_bins]) > gross_departure]
                    gross_share = float(finite[gross].sum()) / float(finite.sum()) if gross.size else 0.0
                    if (populated < gross_min_bins or not gross.size or gross_share > gross_max_fraction
                            or coherence < gross_min_coherence):
                        logger.info("outliers: {} {}&{} looks {:.0%} anomalous — too much to be "
                                    "spikes; leaving it untouched", name, first, second, share)
                        suspect.append((f"{name} {first}&{second}", share))
                        continue
                    logger.info("outliers: {} {}&{} looks {:.0%} anomalous; flagging only the {} bin(s) more than "
                                "{:.0%} off the local level ({:.0%} of it)", name, first, second, share, gross.size,
                                gross_departure, gross_share)
                    bad_bins, share = gross, gross_share
                # One flag command per affected time bin, over the whole bin's width.
                flagged = int(finite[bad_bins].sum())
                total_outliers += flagged
                per_baseline.append((f"{name} {first}&{second}", share))
                for bin_index in bad_bins:
                    start = mjdsec2datetime(float(times[bin_index]) - half)
                    end = mjdsec2datetime(float(times[bin_index]) + half)
                    commands.append(f"antenna='{first}&{second}' field='{name}' "
                                    f"timerange='{start.strftime(stamp)[:-3]}~{end.strftime(stamp)[:-3]}'")

        fraction = (total_outliers / total_points) if total_points else 0.0
        per_baseline.sort(key=lambda item: item[1], reverse=True)
        suspect.sort(key=lambda item: item[1], reverse=True)
        report = {"n_outliers": total_outliers, "n_points": total_points, "fraction": fraction,
                  "per_baseline": per_baseline, "threshold": threshold, "commands": len(commands),
                  "left_untouched": suspect}
        logger.info("outliers: {} of {} points ({:.2%}) beyond {:.0f} sigma on {} baseline(s)",
                    total_outliers, total_points, fraction, threshold, len(per_baseline))
        if suspect:
            logger.info("outliers: {} baseline(s) looked broadly anomalous and were left "
                        "untouched (worst: {})", len(suspect),
                        ", ".join(f"{n} {s:.0%}" for n, s in suspect[:3]))
        for name, share in per_baseline[:5]:
            logger.info("  worst: {} {:.1%} of its points", name, share)
        if dry_run or not commands:
            return report
        before = self.backend.flag.flagged_fraction(project_code)
        try:
            self.backend.tasks.flagdata(vis=str(self.backend.ms_path(project_code)), mode="list",
                                        inpfile=commands, flagbackup=False, action="apply")
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: flagging outliers failed: {exc}") from exc
        after = self.backend.flag.flagged_fraction(project_code)
        report["flagged_fraction_of_data"] = max(0.0, after - before)
        logger.info("outliers: flagged {:.2%} of the data ({:.1%} -> {:.1%})",
                    report["flagged_fraction_of_data"], before, after)
        return report

    def off_source(self, project_code: str, *, fields: list[str], transfer_fields: Optional[list[str]] = None,
                   level: float = 0.8, column: str = "corrected", gapless_seconds: float = 10.0,
                   margin: int = 1, min_share: float = 0.2, dry_run: bool = False,
                   metadata: Optional[ObsMetadata] = None, **kwargs) -> dict:
        """Flag antennas while they are not on source, measured on the calibrated data.

        The station flags that come with the data cover the slewing of most
        antennas, but not of all (no log at all for the e-MERLIN out-stations or
        IB in EM163) and not always to the end (WB arrives 4-14 s after its flag
        ends in nine scans out of ten). Before calibration this cannot be seen on a
        weak calibrator; after it, an antenna that is still slewing drags *all* its
        baselines down together, sample by sample.

        Two parts:

        ``fields`` (bright calibrators) are measured directly. Per integration the
        normalised amplitudes of every baseline are split into one factor per
        antenna (:func:`vlbipy.statistics.detect_off_source`); an antenna below
        ``level`` is flagged for that integration, plus ``margin`` integrations
        while it settles.

        ``transfer_fields`` (targets and other sources too faint to measure) get the
        time each antenna *typically* needs to arrive: the 90th percentile, over the
        calibrator scans of the same kind (starting right after the previous scan,
        i.e. containing the slew, or after a gap), of the time from the scan start
        until the antenna was on source. That time is a property of the slew and is
        tight (EM163: e-MERLIN stations 10-12 s in three scans out of four, WB
        34-38 s in all of them). An antenna that is rarely late (in fewer than
        ``min_share`` of those scans) gets nothing, and one whose own station flags
        already cover its slew is never late in this sense.

        Parameters
        ----------
        fields : list of str
            Fields bright enough to measure on.
        transfer_fields : list of str, optional
            Fields that receive the per-antenna typical times instead.
        level : float
            On-source fraction below which an antenna is flagged.
        gapless_seconds : float
            A scan starting within this many seconds of the previous scan's end contains the slew.
        margin : int
            Integrations flagged after the last off-source one.
        dry_run : bool
            Measure and report without flagging.

        Returns
        -------
        dict
            ``commands``, ``per_antenna`` (seconds flagged directly), ``typical``
            (arrival after the scan start, ``{"gapless": {antenna: seconds}, "gap": {...}}``), ``n_direct``,
            ``n_transfer`` and, when applied, ``flagged_fraction_of_data``.
        """
        from ..statistics import detect_off_source
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        ordered = sorted(meta.scans, key=lambda s: s.time_start)
        previous_end = {s.scan_number: (ordered[k - 1].time_end if k else -np.inf) for k, s in enumerate(ordered)}
        scan_info = {s.scan_number: s for s in meta.scans}
        stamp = "%Y/%m/%d/%H:%M:%S.%f"

        def command(antenna: str, start: float, end: float) -> str:
            first, last = mjdsec2datetime(start), mjdsec2datetime(end)
            return f"antenna='{antenna}' timerange='{first.strftime(stamp)[:-3]}~{last.strftime(stamp)[:-3]}'"

        commands: list[str] = []
        per_antenna: dict[str, float] = {}
        leading: dict[str, dict[str, list[float]]] = {"gapless": {}, "gap": {}}
        for field in fields:
            try:
                data = self.backend.data.read_baseline_timeline(project_code, field=field, column=column, metadata=meta)
            except BackendError as exc:
                logger.info("off source: skipping field {} ({})", field, exc)
                continue
            times, scan_of_time, step = data["times"], data["scans"], data["integration"] or 1.0
            found = detect_off_source(data["amplitude"], scan_of_time, level=level)
            for index, name in enumerate(data["antennas"]):
                judged, off = found["judged"][index], found["off"][index]
                if not judged.any():
                    continue
                for scan_number in np.unique(scan_of_time[judged]):
                    samples = np.flatnonzero((scan_of_time == scan_number) & judged)
                    if samples.size < 5:
                        continue
                    scan = scan_info.get(int(scan_number))
                    follows = bool(scan) and scan.time_start - previous_end[scan.scan_number] <= gapless_seconds
                    kind = "gapless" if follows else "gap"
                    bad = off[samples]
                    lead = int(np.argmin(bad)) if not bad.all() else bad.size        # length of the leading run
                    begin = (scan.time_start if scan else times[samples[0]]) - step / 2.0
                    arrival = (times[samples[lead - 1]] + step / 2.0 - begin) if lead else 0.0
                    leading[kind].setdefault(name, []).append(arrival)
                    # one command per run of consecutive off-source integrations, with the settling margin
                    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
                    for first, last in zip(edges[::2], edges[1::2]):
                        start = times[samples[first]] - step / 2.0
                        if first == 0 and scan:
                            start = min(start, scan.time_start - step / 2.0)
                        end = times[samples[last - 1]] + step / 2.0 + margin * step
                        commands.append(command(name, start, end))
                        per_antenna[name] = per_antenna.get(name, 0.0) + (last - first) * step
        n_direct = len(commands)

        # What each antenna typically needs, for the fields too faint to measure.
        typical: dict[str, dict[str, float]] = {"gapless": {}, "gap": {}}
        for kind, by_antenna in leading.items():
            for name, durations in by_antenna.items():
                values = np.asarray(durations)
                if values.size >= 5 and float((values > 0).mean()) >= min_share:
                    typical[kind][name] = float(np.percentile(values, 90))
        wanted = [f for f in (transfer_fields or []) if f not in fields]
        for scan in meta.scans:
            if scan.source not in wanted:
                continue
            kind = "gapless" if scan.time_start - previous_end[scan.scan_number] <= gapless_seconds else "gap"
            step = scan.integration_time or 2.0
            for name, seconds in typical[kind].items():
                if seconds <= 0 or name not in scan.antennas:
                    continue
                begin = scan.time_start - step / 2.0
                commands.append(command(name, begin, min(begin + seconds + margin * step, scan.time_end + step / 2.0)))
        report = {"commands": commands, "per_antenna": per_antenna, "typical": typical, "n_direct": n_direct,
                  "n_transfer": len(commands) - n_direct, "level": float(level)}
        if per_antenna:
            logger.info("off source: {} stretch(es) flagged on {}: seconds per antenna {}", n_direct, ", ".join(fields),
                        ", ".join(f"{n} {s:.0f}" for n, s in sorted(per_antenna.items(), key=lambda item: -item[1])))
        else:
            logger.info("off source: every antenna is on source throughout {}", ", ".join(fields))
        for kind, label in (("gapless", "scans that contain the slew"), ("gap", "scans that start after a gap")):
            if typical[kind]:
                logger.info("off source: typical arrival after the scan start in {} (applied to {}): {}", label,
                            ", ".join(wanted) or "no other field",
                            ", ".join(f"{n} {s:.0f} s"
                                      for n, s in sorted(typical[kind].items(), key=lambda item: -item[1])))
        if dry_run or not commands:
            return report
        before = self.flagged_fraction(project_code)
        try:
            self.backend.tasks.flagdata(vis=str(self.backend.ms_path(project_code)), mode="list", inpfile=commands,
                                        flagbackup=False, action="apply")
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: flagging the off-source antennas failed: {exc}") from exc
        after = self.flagged_fraction(project_code)
        report["flagged_fraction_of_data"] = max(0.0, after - before)
        logger.info("flag[off source]: {:.2%} newly flagged ({:.1%} -> {:.1%} {}; {} direct, {} "
                    "transferred command(s))", report["flagged_fraction_of_data"], before, after,
                    self.statistics_basis(project_code), n_direct, report["n_transfer"])
        return report

    def _quack_series(self, project_code: str, meta: ObsMetadata, scans: list, wanted: list[str],
                      column_name: str, pol_indices: list[int]) -> dict:
        """Read the channel-averaged amplitude of every baseline in every scan of ``scans``.

        Returns
        -------
        dict
            ``{(scan index, antenna1, antenna2): (seconds since the scan start, amplitudes)}``, the samples of
            each subband after the previous one's (subbands in DATA_DESC_ID order, time order within each);
            empty when nothing usable was read.
        """
        antenna_names = list(meta.antennas)
        starts = np.array([s.time_start for s in scans], dtype=float)
        ends = np.array([s.time_end for s in scans], dtype=float)
        # amplitude[(scan, a, b)] -> (offsets, amplitudes) for one baseline in one scan.
        # Read a few scans of one subband at a time: a whole subband over every field
        # does not fit in memory on a long experiment (EM163: ~9 GB per subband).
        n_ant = max(len(antenna_names), 1)
        pieces: dict[tuple, list] = {}
        scan_numbers = [s.scan_number for s in scans]
        scan_chunks = [scan_numbers[i:i + _QUACK_SCANS_PER_READ]
                       for i in range(0, len(scan_numbers), _QUACK_SCANS_PER_READ)]
        ms_tool = self.backend.tools.ms()
        if not ms_tool.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS for {project_code}")
        try:
            for spw in range(meta.freq_setup.n_subbands):
                for scan_chunk in scan_chunks:
                    ms_tool.selectinit(datadescid=spw)
                    try:
                        select_ms_rows(ms_tool, field=",".join(wanted), scans=scan_chunk)
                    except BackendError:
                        ms_tool.reset()
                        continue     # nothing recorded in this subband for these scans
                    try:
                        record = ms_tool.getdata([column_name, "flag", "time",
                                                  "antenna1", "antenna2"])
                    except RuntimeError as exc:
                        raise BackendError(f"{project_code}: could not read {column_name}: {exc}") from exc
                    ms_tool.reset()
                    values = record.get(column_name)
                    if values is None or not values.size:
                        continue
                    flags = np.asarray(record["flag"], dtype=bool)[pol_indices, :, :]
                    amplitude = np.abs(values[pol_indices, :, :])
                    del values, record["flag"]
                    amplitude[flags] = np.nan
                    with np.errstate(invalid="ignore"):
                        amplitude = np.nanmean(amplitude, axis=(0, 1))
                    times = np.asarray(record["time"], dtype=float)
                    ant1, ant2 = np.asarray(record["antenna1"]), np.asarray(record["antenna2"])
                    scan_index = np.searchsorted(starts, times, side="right") - 1
                    inside = (scan_index >= 0) & (scan_index < len(scans))
                    inside[inside] &= times[inside] <= ends[scan_index[inside]]
                    rows = np.flatnonzero(inside & np.isfinite(amplitude) & (ant1 != ant2))
                    if not rows.size:
                        continue
                    codes = (scan_index[rows].astype(np.int64) * n_ant + ant1[rows]) * n_ant + ant2[rows]
                    order = np.argsort(codes, kind="stable")
                    rows, codes = rows[order], codes[order]
                    unique, first = np.unique(codes, return_index=True)
                    for code, group in zip(unique, np.split(rows, first[1:])):
                        scan_id, pair = divmod(int(code), n_ant * n_ant)
                        key = (scan_id, *divmod(pair, n_ant))
                        pieces.setdefault(key, []).append(
                            (times[group] - starts[scan_id], amplitude[group].astype(np.float32)))
        finally:
            ms_tool.close()
        if not pieces:
            return {}
        series = {key: (np.concatenate([p[0] for p in parts]),
                        np.concatenate([p[1] for p in parts]).astype(float))
                  for key, parts in pieces.items()}
        return series

    def measure_quack(self, project_code: str, *, field: str = "", column: str = "corrected",
                      sigma: float = 2.0, max_seconds: float = 120.0,
                      metadata: Optional[ObsMetadata] = None, **kwargs) -> dict:
        """Measure the per-antenna slew time from calibrated data, one antenna at a time.

        For each scan and each baseline, the stable level is estimated from
        samples beyond a guard region (so the ramp itself cannot depress the
        reference); a sample counts as off-source when it lies more than
        ``sigma`` MADs below that level.

        An antenna's slew in a scan is determined by **median consensus** over
        its baselines: each baseline yields a leading-low duration via
        :func:`_leading_low_seconds`; then :func:`_scan_consensus` requires at
        least half (and at least 2) of the baselines to report a positive
        stretch, returning the median of those values. This preserves the
        "off-source antenna drags down every baseline" invariant while tolerating
        one clean or dead baseline (which would veto detection under the old
        ``min`` rule).

        Antennas are then resolved one at a time, largest first: once an
        antenna's slew is known its samples are masked out, so the antennas
        still to be measured are no longer judged through baselines that were
        contaminated by it. Without that, a slow antenna makes every other
        antenna look slow too.

        The per-antenna result is the **median** over its scans (robust to scans
        where the antenna did not slew, unlike mean which dilutes with zeros)
        and applied uniformly to every scan of every source.

        Parameters
        ----------
        field : str
            Source to measure on — normally the phase calibrator, which is
            observed often enough to average over.
        sigma : float
            MADs below the stable level that count as off-source.
        max_seconds : float
            Refuse to report more than this (a longer ramp is a different fault).

        Returns
        -------
        dict
            ``per_antenna`` (seconds), ``per_scan`` (raw per-antenna lists),
            ``sigma``, ``integration_time``.
        """
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        wanted = [f for f in field.split(",") if f]
        scans = [s for s in meta.scans if not wanted or s.source in wanted]
        if not scans:
            raise BackendError(f"{project_code}: no scans on {field!r}")
        integration = max(0.5, min((s.integration_time for s in scans if s.integration_time),
                                   default=2.0))
        antenna_names = list(meta.antennas)
        pol_indices, _ = parallel_hand_indices(meta)
        column_name = {"corrected": "corrected_data", "data": "data"}[column]

        series = self._quack_series(project_code, meta, scans, wanted, column_name, pol_indices)
        if not series:
            raise BackendError(f"{project_code}: no usable data on {field!r} to measure the slew")
        # (scan, antenna) -> (baseline antenna ids, series) of every baseline of that antenna in that scan
        by_scan_antenna: dict[tuple, list] = {}
        for key, entries in series.items():
            for antenna_id in key[1:]:
                by_scan_antenna.setdefault((key[0], antenna_id), []).append((key[1:], entries))

        def baseline_leading_low(baseline: tuple, entries: tuple, masked: dict) -> float:
            """Leading-low seconds (from scan start) of one baseline in one scan.

            Only the resolved antennas *of this baseline* mask its first seconds: a baseline without them was
            never contaminated, and cutting it would hide a shorter slew of the antenna being measured.
            """
            offsets, amps = entries
            order = np.argsort(offsets, kind="stable")
            offsets, amps = offsets[order], amps[order]
            keep = np.ones(offsets.shape, dtype=bool)
            for antenna_id, secs in masked.items():   # already-resolved antennas
                if antenna_id in baseline and secs > 0:
                    keep &= ~(offsets < secs)
            offsets, amps = offsets[keep], amps[keep]
            return _leading_low_seconds(offsets, amps, sigma, integration, max_seconds)

        scan_antennas: dict[int, set] = {}
        for key in series:
            scan_antennas.setdefault(key[0], set()).update(int(a) for a in key[1:])
        # A baseline's leading-low stretch changes only when an antenna of its scan is masked: cache it per scan
        # and drop a scan's entries when that happens, instead of re-measuring every baseline on every round.
        lows_cache: dict[tuple, list] = {}
        per_scan: dict[str, list] = {}
        per_antenna: dict[str, float] = {}
        masked: dict[int, float] = {}
        candidates = {a for key in series for a in key[1:]}

        while candidates:
            estimates: dict[int, list] = {}
            for antenna_id in candidates:
                for scan in range(len(scans)):
                    baselines = by_scan_antenna.get((scan, antenna_id), [])
                    if len(baselines) < 2:
                        continue     # one baseline cannot separate the two ends
                    # Median consensus: at least half (and >=2) baselines must agree.
                    lows = lows_cache.get((scan, antenna_id))
                    if lows is None:
                        lows = lows_cache[(scan, antenna_id)] = [baseline_leading_low(pair, entries, masked)
                                                                 for pair, entries in baselines]
                    estimates.setdefault(antenna_id, []).append(_scan_consensus(lows))
            # Per-antenna: median over scans (robust to scans where the antenna did not slew).
            aggregated = {a: float(np.median(v)) for a, v in estimates.items() if v}
            if not aggregated:
                break
            worst = max(aggregated, key=lambda a: aggregated[a])
            seconds = min(aggregated[worst], max_seconds)
            name = antenna_names[worst] if worst < len(antenna_names) else str(worst)
            per_scan[name] = estimates.get(worst, [])
            candidates.discard(worst)
            if seconds <= 0:
                continue     # nothing to flag for this one; the rest will be smaller still
            masked[worst] = seconds
            lows_cache = {key: lows for key, lows in lows_cache.items() if worst not in scan_antennas.get(key[0], ())}
            per_antenna[name] = seconds
            logger.info("quack: {} slews for {:.0f}s (median over {} scan(s))",
                        name, seconds, len(estimates.get(worst, [])))

        logger.info("quack: measured on {} over {} scan(s); {} antenna(s) need trimming ({})",
                    field or "all fields", len(scans), len(per_antenna),
                    ", ".join(f"{k} {v:.0f}s" for k, v in sorted(per_antenna.items())) or "none")
        return {"per_antenna": per_antenna, "per_scan": per_scan, "sigma": sigma,
                "integration_time": integration}

    def quack(self, project_code: str, *, per_antenna: Optional[dict] = None,
              interval: float = 0.0, field: str = "", **kwargs) -> float:
        """Flag the start of every scan, per antenna.

        Resolution order: explicit ``per_antenna`` seconds win; otherwise
        ``interval`` (> 0) applies one value to the whole array; otherwise the
        ramp is measured from the data with :meth:`measure_quack`. The
        interval scope is the whole dataset — quacking only the calibrators would
        leave the same slewing data in the target.
        """
        per_antenna = dict(per_antenna or {})
        if not per_antenna and interval and float(interval) > 0:
            per_antenna = {"": float(interval)}
        if not per_antenna:
            per_antenna = self.measure_quack(project_code, field=field, **kwargs)["per_antenna"]
        if not per_antenna:
            logger.info("quack: no antenna shows a settling ramp; nothing to flag")
            return 0.0
        before = self.flagged_fraction(project_code)
        ms = str(self.backend.ms_path(project_code))
        for antenna, seconds in sorted(per_antenna.items()):
            logger.info("quack: flagging the first {:.0f} s of each scan on {}", seconds,
                        antenna or "all antennas")
            try:
                self.backend.tasks.flagdata(vis=ms, mode="quack", quackmode="beg",
                                            quackinterval=float(seconds), antenna=str(antenna),
                                            flagbackup=False)
            except RuntimeError as exc:
                raise BackendError(f"{project_code}: quack flagging of {antenna} failed: "
                                   f"{exc}") from exc
        after = self.flagged_fraction(project_code)
        logger.info("quack: {:.2%} newly flagged ({:.1%} -> {:.1%})", after - before, before, after)
        return max(0.0, after - before)

    def measure_edge_channels(self, project_code: str, table: CalTable, *, threshold: float = 6.0,
                              max_edge_fraction: float = 0.25, min_drop: float = 0.0, **kwargs) -> dict:
        """Measure how many channels roll off at each subband edge, from the bandpass table.

        Builds three per-channel profiles across every antenna, subband and
        polarization — median amplitude, phase scatter, and flagged fraction —
        and finds the flat interior of each. Subband edges show up as amplitude
        roll-off, rising phase scatter, or solutions the solver had to flag; the
        widest trim the three agree on is what needs flagging.

        The same trim is applied to every subband of an antenna: they share a
        signal path shape, and a per-subband trim would leave the band with
        ragged, non-uniform channel coverage. Each *antenna* is measured
        separately though, and reported in ``per_antenna``: stations differ in
        where their band stops being usable, and trimming the whole array to the
        worst one throws away bandwidth the others recorded perfectly well —
        bandwidth the target image needs.

        Parameters
        ----------
        table : CalTable
            The bandpass table to analyse.
        threshold : float
            Deviation in robust sigmas beyond which an edge channel is rejected.
        max_edge_fraction : float
            Never trim more than this fraction of a subband from either edge.

        Returns
        -------
        dict
            ``n_edge`` (widest array-wide trim), ``first``/``last`` (the flat
            range), ``n_channels``, ``per_antenna`` (``{name: (left, right)}``)
            and the three profiles.
        """
        from ..statistics import mad_sigma

        handle = self.backend.tools.table()
        if not handle.open(str(table.path)):
            raise BackendError(f"could not open bandpass table {table.path}")
        try:
            values = np.asarray(handle.getcol("CPARAM"))          # (npol, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            antenna_ids = np.asarray(handle.getcol("ANTENNA1"))
        finally:
            handle.close()
        if values.ndim != 3:
            raise BackendError(f"{project_code}: bandpass table has an unexpected shape "
                               f"{values.shape}; cannot measure the band edges")
        n_channels = values.shape[1]
        # Too few channels to have a measurable roll-off — a single-channel subband has no
        # edge to trim, and a handful cannot support a flat-interior fit. Keep every channel.
        if n_channels < 8:
            logger.info("edge channels: {} channel(s) per subband is too few to measure a "
                        "roll-off; keeping the whole band", n_channels)
            return {"n_edge": 0, "first": 0, "last": max(0, n_channels - 1),
                    "n_channels": int(n_channels), "per_antenna": {}, "method": "narrowband",
                    "amplitude_profile": [], "phase_profile": [], "flagged_fraction": []}

        amplitude = np.abs(values).astype(float)
        phase = np.angle(values)
        amplitude[flags] = np.nan
        phase[flags] = np.nan
        names_handle = self.backend.tools.table()
        antenna_names: list[str] = []
        if names_handle.open(str(Path(table.path) / "ANTENNA")):
            try:
                antenna_names = [str(n) for n in names_handle.getcol("NAME")]
            finally:
                names_handle.close()

        # Collapse polarization and row (= antenna x subband) onto the channel axis.
        per_channel = amplitude.transpose(1, 0, 2).reshape(n_channels, -1)
        phase_channel = phase.transpose(1, 0, 2).reshape(n_channels, -1)
        with np.errstate(invalid="ignore"):
            amp_profile = np.nanmedian(per_channel, axis=1)
            phase_profile = np.array([mad_sigma(row[np.isfinite(row)]) for row in phase_channel])
        flagged_fraction = flags.transpose(1, 0, 2).reshape(n_channels, -1).mean(axis=1)

        max_trim = int(n_channels * max_edge_fraction)
        overall = self._edge_trim(amp_profile, phase_profile, flagged_fraction,
                                  threshold=threshold, max_trim=max_trim, n_channels=n_channels,
                                  min_drop=min_drop)
        logger.info("edge channels: array-wide trim {} left / {} right of {} channels",
                    overall[0], overall[1], n_channels)

        # Per antenna: stations differ in where their band stops being usable, and trimming
        # every one to the worst station's roll-off throws away bandwidth the others have.
        per_antenna: dict[str, tuple[int, int]] = {}
        antenna_profiles: dict[str, np.ndarray] = {}
        for antenna_id in np.unique(antenna_ids):
            rows = antenna_ids == antenna_id
            if not rows.any():
                continue
            name = (antenna_names[int(antenna_id)] if int(antenna_id) < len(antenna_names)
                    else f"#{int(antenna_id)}")
            amp_rows = amplitude[:, :, rows].transpose(1, 0, 2).reshape(n_channels, -1)
            phase_rows = phase[:, :, rows].transpose(1, 0, 2).reshape(n_channels, -1)
            flag_rows = flags[:, :, rows].transpose(1, 0, 2).reshape(n_channels, -1)
            if not np.isfinite(amp_rows).any():
                continue                      # no solutions at all: nothing to measure
            with np.errstate(invalid="ignore"):
                amp_one = np.nanmedian(amp_rows, axis=1)
                phase_one = np.array([mad_sigma(r[np.isfinite(r)]) for r in phase_rows])
            trim = self._edge_trim(amp_one, phase_one, flag_rows.mean(axis=1),
                                   threshold=threshold, max_trim=max_trim, n_channels=n_channels,
                                   min_drop=min_drop)
            per_antenna[name] = trim
            antenna_profiles[name] = amp_one
        if per_antenna:
            logger.info("edge channels per antenna: {}",
                        ", ".join(f"{n} {l}/{r}" for n, (l, r) in sorted(per_antenna.items())))
        n_edge = max(overall)
        return {"n_edge": int(n_edge), "first": int(overall[0]),
                "last": int(n_channels - 1 - overall[1]), "n_channels": int(n_channels),
                "per_antenna": {n: (int(l), int(r)) for n, (l, r) in per_antenna.items()},
                "antennas": {n: {"amplitude_profile": p.tolist(), "n_edge": per_antenna[n]}
                             for n, p in antenna_profiles.items()},
                "amplitude_profile": amp_profile.tolist(),
                "phase_profile": phase_profile.tolist(),
                "flagged_fraction": flagged_fraction.tolist()}

    def bandpass_gaps(self, project_code: str, table: CalTable, *, min_gain: float = 0.5,
                      dry_run: bool = False, **kwargs) -> dict:
        """Flag the data of every antenna/subband/channel the bandpass cannot calibrate.

        Two kinds of channel: those whose bandpass solution is flagged, and those
        where the (per-subband normalised) bandpass amplitude is below ``min_gain``.
        ``applycal`` does not flag the first kind - it interpolates the bandpass in
        frequency and extends the nearest good solution outward - so a band-edge
        roll-off the solver gave up on comes through *partly* corrected and too low
        (EM163: channel 1 of every subband 30-40% down; 23 channels of CM's first
        subband). The second kind is corrected in amplitude but is mostly noise.

        Unlike the edge trim this is per antenna *and* per subband: a station
        whose band starts in the middle of one subband loses those channels only.

        Parameters
        ----------
        table : CalTable
            The bandpass table.
        min_gain : float
            Bandpass amplitude (subband median = 1) below which a channel is flagged.
        dry_run : bool
            Build and report the commands without flagging.

        Returns
        -------
        dict
            ``commands`` (flagdata list-mode strings), ``n_channels_flagged`` (antenna x
            subband x channel cells), ``per_antenna`` (``{name: cells}``) and, when the
            flags were applied, ``flagged_fraction_of_data``.
        """
        handle = self.backend.tools.table()
        if not handle.open(str(table.path)):
            raise BackendError(f"could not open bandpass table {table.path}")
        try:
            values = np.asarray(handle.getcol("CPARAM"))          # (npol, nchan, nrow)
            flags = np.asarray(handle.getcol("FLAG")).astype(bool)
            antenna_ids = np.asarray(handle.getcol("ANTENNA1"))
            spw_ids = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
        finally:
            handle.close()
        names = self.backend.calibrate._table_antenna_names(Path(table.path))
        n_channels = values.shape[1]
        commands: list[str] = []
        per_antenna: dict[str, int] = {}
        dead: dict[str, set[str]] = {}
        correlations = self._correlation_labels(project_code)
        # Feed labels in table order (R, L or X, Y), from the parallel hands of the data.
        hands = [c[0] for c in correlations if len(c) == 2 and c[0] == c[1]]
        for row in range(values.shape[2]):
            solved = ~flags[:, :, row]
            if not solved.any():
                continue                  # the antenna has no solution in this subband: no data to protect
            name = names[int(antenna_ids[row])] if int(antenna_ids[row]) < len(names) else str(int(antenna_ids[row]))
            # A polarization with no solution at all in this subband is a dead receiver
            # channel, not a gap in the band: only the correlations it enters are lost, and it
            # must not take the other polarization's channels with it.
            alive = solved.any(axis=1)
            for pol in np.flatnonzero(~alive):
                products = ",".join(c for c in correlations if hands[pol] in c) if pol < len(hands) else ""
                if products:
                    commands.append(f"antenna='{name}' spw='{int(spw_ids[row])}' correlation='{products}'")
                    dead.setdefault(name, set()).add(hands[pol])
            bad = (~solved | (np.abs(values[:, :, row]) < min_gain))[alive].any(axis=0)   # any live polarization
            if not bad.any():
                continue
            edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
            ranges = ";".join(f"{a}~{b - 1}" for a, b in zip(edges[::2], edges[1::2]))
            commands.append(f"antenna='{name}' spw='{int(spw_ids[row])}:{ranges}'")
            per_antenna[name] = per_antenna.get(name, 0) + int(bad.sum())
        if dead:
            logger.info("bandpass gaps: no solution in one polarization, only its correlations are flagged: {}",
                        ", ".join(f"{name} ({'/'.join(sorted(pols))})" for name, pols in sorted(dead.items())))
        report = {"commands": commands, "n_channels_flagged": int(sum(per_antenna.values())),
                  "per_antenna": per_antenna, "n_channels": int(n_channels), "min_gain": float(min_gain)}
        if not commands:
            logger.info("bandpass gaps: every channel has a usable bandpass solution; nothing to flag")
            return report
        logger.info("bandpass gaps: {} antenna/subband selection(s) without a usable bandpass (flagged solution or "
                    "gain < {:g}); channels per antenna: {}", len(commands), min_gain,
                    ", ".join(f"{n} {c}" for n, c in sorted(per_antenna.items(), key=lambda item: -item[1])))
        if dry_run:
            return report
        before = self.flagged_fraction(project_code)
        try:
            self.backend.tasks.flagdata(vis=str(self.backend.ms_path(project_code)), mode="list", inpfile=commands,
                                        flagbackup=False, action="apply")
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: flagging the bandpass gaps failed: {exc}") from exc
        after = self.flagged_fraction(project_code)
        report["flagged_fraction_of_data"] = max(0.0, after - before)
        logger.info("flag[bandpass gaps]: {:.2%} newly flagged ({:.1%} -> {:.1%} {})",
                    report["flagged_fraction_of_data"], before, after, self.statistics_basis(project_code))
        return report

    def _correlation_labels(self, project_code: str) -> list[str]:
        """Return the correlation products of the data, in order (e.g. ``['RR', 'RL', 'LR', 'LL']``)."""
        codes = {5: "RR", 6: "RL", 7: "LR", 8: "LL", 9: "XX", 10: "XY", 11: "YX", 12: "YY"}
        handle = self.backend.tools.table()
        polarization = self.backend.ms_path(project_code) / "POLARIZATION"
        if not handle.open(str(polarization)):
            raise BackendError(f"{project_code}: could not open {polarization}")
        try:
            types = np.atleast_1d(np.asarray(handle.getcell("CORR_TYPE", 0)))
        finally:
            handle.close()
        return [codes.get(int(code), "") for code in types]

    def _edge_trim(self, amp_profile: np.ndarray, phase_profile: np.ndarray,
                   flagged_fraction: np.ndarray, *, threshold: float, max_trim: int,
                   n_channels: int, min_drop: float = 0.0) -> tuple[int, int]:
        """Return ``(left, right)`` channels to trim, from three independent indicators.

        Amplitude roll-off, rising phase scatter and channels the solver could not solve
        each say where the usable band starts and ends. The amplitude roll-off is enough on
        its own: it is a median over every solution of the antenna, and a strong station
        shows a clean roll-off with flat phases and every channel solved, so a vote of the
        three would let the other two overrule it (EB104D: TR and EF were left untrimmed with
        their outer channels 15-30% down, and those channels came out of the calibration
        low). Phase scatter and unsolved channels only trim further where *both* agree:
        either one alone runs away on a weak antenna (phase scatter is noisy there), and
        every flagged channel costs sensitivity in the final image.

        Parameters
        ----------
        amp_profile, phase_profile, flagged_fraction : numpy.ndarray
            Per-channel median amplitude, phase scatter, and flagged fraction.
        threshold : float
            Deviation in robust sigmas defining the flat interior.
        max_trim : int
            Never trim more than this many channels from either edge.
        n_channels : int
            Channels per subband.
        min_drop : float
            The amplitude roll-off trims only channels at least this fraction below the interior
            (``[flagging].edge_min_drop``; see :func:`vlbipy.statistics.find_flat_range`).

        Returns
        -------
        tuple
            ``(left, right)`` channel counts to flag.
        """
        from ..statistics import find_flat_range

        amp_range = find_flat_range(amp_profile, threshold=threshold,
                                    max_edge_fraction=max_trim / max(n_channels, 1),
                                    min_relative_drop=float(min_drop))
        phase_range = find_flat_range(phase_profile, threshold=threshold,
                                      max_edge_fraction=max_trim / max(n_channels, 1))
        solved = np.where(np.asarray(flagged_fraction) < 0.5)[0]
        solved_range = (int(solved[0]), int(solved[-1])) if solved.size else (0, n_channels - 1)
        left = max(amp_range[0], min(phase_range[0], solved_range[0]))
        right = n_channels - 1 - min(amp_range[1], max(phase_range[1], solved_range[1]))
        return (int(min(max(left, 0), max_trim)), int(min(max(right, 0), max_trim)))

    def _edge_spw_selection(self, project_code: str, *, edge_fraction: float = 0.1,
                            n_channels: int = 0, edge_channels: int = 0,
                            left: int = -1, right: int = -1, **kwargs) -> str:
        """Build the spw selection flagging the outer channels of every subband.

        ``left``/``right`` (asymmetric, measured per antenna) win over
        ``edge_channels`` (a symmetric count from the measured roll-off), which in
        turn wins over the ``edge_fraction`` default. Returns an empty string when
        there is nothing to trim — including a subband too narrow to have an edge,
        as with single-channel spectral windows.
        """
        if not n_channels:
            n_channels = int(self.backend.data.get_metadata(
                project_code, [], "").freq_setup.n_channels)
        if n_channels < 3:
            return ""      # one or two channels: no edge to trim without losing the band
        if left >= 0 or right >= 0:
            n_left, n_right = max(0, int(left)), max(0, int(right))
        else:
            symmetric = int(edge_channels) or int(round(n_channels * float(edge_fraction)))
            n_left = n_right = max(0, symmetric)
        limit = n_channels // 2 - 1
        n_left, n_right = min(n_left, limit), min(n_right, limit)
        parts = []
        if n_left > 0:
            parts.append(f"0~{n_left - 1}")
        if n_right > 0:
            parts.append(f"{n_channels - n_right}~{n_channels - 1}")
        return f"*:{';'.join(parts)}" if parts else ""

    def _run_aoflagger(self, project_code: str, *, field: str = "", strategy: str = "default",
                       **kwargs) -> None:
        """Run the external AOFlagger binary, falling back to tfcrop when it is absent."""
        import shutil as sh
        import subprocess
        binary = sh.which("aoflagger")
        if not binary:
            logger.info("aoflagger not installed; falling back to flagdata(mode='tfcrop')")
            self._run_flagdata(project_code, "tfcrop", field=field)
            return
        command = [binary, "-v"]
        if strategy and strategy != "default":
            command += ["-strategy", str(strategy)]
        command.append(str(self.backend.ms_path(project_code)))
        logger.info("running {}", " ".join(command))
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise BackendError(f"{project_code}: aoflagger failed ({result.returncode}): "
                               f"{result.stderr.strip()[:300]}")

    def _data_column(self, project_code: str) -> str:
        """Return the column that says whether a visibility was ever recorded.

        DATA holds the correlator output, so a zero there means nothing was
        recorded. CORRECTED_DATA is only a fallback for datasets split without
        the raw column.
        """
        table = self.backend.tools.table()
        if not table.open(str(self.backend.ms_path(project_code))):
            raise BackendError(f"could not open MS {self.backend.ms_path(project_code)}")
        try:
            columns = set(table.colnames())
        finally:
            table.close()
        for name in ("DATA", "CORRECTED_DATA"):
            if name in columns:
                return name
        raise BackendError(f"{project_code}: no DATA or CORRECTED_DATA column to inspect")

    def _count_query(self, project_code: str, *, where: str = "", groupby: str = "",
                     exclude_apriori: bool = True) -> list[dict]:
        """Run one TaQL pass counting flagged and observable visibilities.

        Returns one dict per group with ``flagged``, ``observable``, ``apriori`` and (when
        grouped) the grouping column. Reads FLAG and DATA, so it costs a pass
        over the visibilities — a few seconds even on a multi-GB set, which is
        negligible next to the flagdata runs it brackets. With ``exclude_apriori`` and an a-priori
        flag version (:func:`vlbipy.solvers.flagdata.apriori_reference`), the cells flagged a priori are
        counted as ``apriori``, not as observable.
        """
        from ..solvers.flagdata import apriori_reference
        ms = self.backend.ms_path(project_code)
        reference = apriori_reference(ms) if exclude_apriori else None
        query = count_query_text(str(ms), self._data_column(project_code),
                                 where=where, groupby=groupby, reference=str(reference or ""))
        table = self.backend.tools.table()
        if not table.open(str(ms)):
            raise BackendError(f"could not open MS {ms}")
        try:
            try:
                result = table.taql(query)
            except RuntimeError as exc:
                raise BackendError(f"{project_code}: flag statistics query failed: {exc}") from exc
            # A GROUPBY result is a calculated table, so read it cell by cell (getcol raises).
            try:
                rows = []
                for i in range(result.nrows()):
                    row = {"flagged": int(result.getcell("NFLAGGED", i)),
                           "observable": int(result.getcell("NOBSERVABLE", i)),
                           "apriori": int(result.getcell("NAPRIORI", i)) if reference else 0}
                    if groupby:
                        row[groupby] = int(result.getcell(groupby, i))
                    rows.append(row)
                return rows
            finally:
                result.close()
        finally:
            table.close()

    def flagged_fraction(self, project_code: str, *, where: str = "", exclude_apriori: bool = True) -> float:
        """Return the flagged fraction of the *observable* data.

        Autocorrelations and visibilities that were never recorded (exactly zero
        — a station absent from a scan, or a subband it did not observe) are
        excluded from both the numerator and the denominator. Counting them
        would make every fraction a statement about the array's schedule rather
        than about the data: on a typical VLBI set more than half the
        visibilities are zero-filled and already flagged, which pins the
        reported fraction near that floor no matter what the flagging did.
        With ``exclude_apriori`` (default) the a-priori flags (off source,
        slewing, known station problems: :meth:`FlagNamespace.apriori`) are left
        out the same way once they are recorded, so the fraction is what the
        reduction itself flagged.

        Parameters
        ----------
        project_code : str
            Project code.
        where : str, optional
            Extra TaQL condition ANDed onto the selection, e.g.
            ``"ANTENNA1 == 3 OR ANTENNA2 == 3"``.

        Returns
        -------
        float
            Flagged fraction in [0, 1]; 0.0 when there is no observable data.
        """
        rows = self._count_query(project_code, where=where, exclude_apriori=exclude_apriori)
        if not rows or not rows[0]["observable"]:
            return 0.0
        return rows[0]["flagged"] / rows[0]["observable"]

    def statistics_basis(self, project_code: str) -> str:
        """What the flagged fractions are fractions of, for log lines."""
        from ..solvers.flagdata import apriori_reference
        return ("of the data left by the a-priori flags" if apriori_reference(self.backend.ms_path(project_code))
                else "of the recorded data")

    def summary(self, project_code: str, *, where: str = "", exclude_apriori: bool = True) -> dict:
        """Return flagging statistics overall and per antenna and subband.

        Every count is over observable data only, on the same basis as
        :meth:`flagged_fraction` (no autocorrelations, no never-recorded
        visibilities), so an antenna reading 100% really has lost all the data
        it recorded rather than merely not having observed.

        Parameters
        ----------
        project_code : str
            Project code.
        where : str, optional
            Extra TaQL condition ANDed onto the selection.

        exclude_apriori : bool, optional
            Leave the a-priori flags out (default), as :meth:`flagged_fraction`.
            Off for decisions about what data is left (e.g. whether an antenna
            can calibrate a scan), where a-priori flagged data is as lost as any.

        Returns
        -------
        dict
            ``{"flagged", "observable", "fraction", "apriori", "apriori_fraction",
            "antenna": {name: {...}}, "spw": {id: {...}}}``, where each nested
            entry carries the same keys: ``apriori`` counts the recorded cells
            flagged a priori (0 without a recorded a-priori version), and
            ``apriori_fraction`` is their share of the recorded data.
        """
        def entry(flagged: int, observable: int, apriori: int = 0) -> dict:
            recorded = observable + apriori
            return {"flagged": flagged, "observable": observable,
                    "fraction": flagged / observable if observable else 0.0,
                    "apriori": apriori, "apriori_fraction": apriori / recorded if recorded else 0.0}

        def count(**kwargs) -> list[dict]:
            return self._count_query(project_code, where=where, exclude_apriori=exclude_apriori, **kwargs)

        totals = count()
        report = entry(*((totals[0]["flagged"], totals[0]["observable"], totals[0].get("apriori", 0))
                         if totals else (0, 0, 0)))
        report["spw"] = {row["DATA_DESC_ID"]: entry(row["flagged"], row["observable"], row.get("apriori", 0))
                         for row in count(groupby="DATA_DESC_ID")}
        # An MS stores each baseline once with ANTENNA1 < ANTENNA2, so an antenna's data is
        # split across both columns: group by each in turn and add, or the highest-numbered
        # antennas look empty.
        names = self._antenna_names(project_code)
        per_antenna: dict[str, list[int]] = {name: [0, 0, 0] for name in names}
        for column in ("ANTENNA1", "ANTENNA2"):
            for row in count(groupby=column):
                if row[column] < len(names):
                    counts = per_antenna[names[row[column]]]
                    counts[0] += row["flagged"]
                    counts[1] += row["observable"]
                    counts[2] += row.get("apriori", 0)
        report["antenna"] = {name: entry(*counts) for name, counts in per_antenna.items()}

        # Count the surviving baselines directly. Summing per-antenna counts would count
        # every kept baseline twice and is therefore not the baseline-weighted health
        # statistic the report promises.
        dead_ids = [index for index, name in enumerate(names)
                    if per_antenna[name][1] > 0
                    and per_antenna[name][0] == per_antenna[name][1]]
        exclusion = (" AND ".join(
            f"{column} NOT IN [{','.join(str(index) for index in dead_ids)}]"
            for column in ("ANTENNA1", "ANTENNA2")) if dead_ids else "")
        surviving_where = " AND ".join(
            part for part in (f"({where})" if where else "", exclusion) if part)
        surviving = self._count_query(project_code, where=surviving_where, exclude_apriori=exclude_apriori)
        report["excluding_dead"] = entry(*((surviving[0]["flagged"], surviving[0]["observable"],
                                            surviving[0].get("apriori", 0)) if surviving else (0, 0, 0)))
        report["excluding_dead"]["excluded_antennas"] = [names[index] for index in dead_ids]
        return report

    def _antenna_names(self, project_code: str) -> list[str]:
        """Return antenna names in ANTENNA-table order (index = antenna ID)."""
        table = self.backend.tools.table()
        if not table.open(f"{self.backend.ms_path(project_code)}/ANTENNA"):
            raise BackendError(f"{project_code}: could not open the ANTENNA subtable")
        try:
            return [str(name) for name in table.getcol("NAME")]
        finally:
            table.close()


class CasaExportOps(ExportOps):
    """Split calibrated data per source and export it."""

    def split_band(self, project_code: str, spws: list[int], target: str) -> str:
        """Split the subbands ``spws`` (all fields, DATA column) into the measurement set ``target``.

        Used to separate the bands of a multi-band observation (e.g. S/X), each of
        which is calibrated independently afterwards.
        """
        ms = self.backend.ms_path(project_code)
        target = Path(target)
        if target.exists():
            shutil.rmtree(target)
        params = {"vis": str(ms), "outputvis": str(target), "datacolumn": "data",
                  "spw": ",".join(str(s) for s in spws), "keepflags": True}
        logger.info("mstransform: {} spw={} -> {}", ms.name, params["spw"], target.name)
        try:
            self.backend.tasks.mstransform(**params)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: mstransform band split failed: {exc}") from exc
        return str(target)

    def phase_centre(self, project_code: str, source: str, reference: str, ms: str, *, tables: Optional[list] = None,
                     chanbin: int = -1, timebin: str = "", metadata: Optional[ObsMetadata] = None,
                     outputvis: str = "") -> str:
        """Split the phase centre ``source`` from its own measurement set ``ms`` (a name in the working directory),
        calibrated as ``reference``: ``applycal`` with the tables, fields and interpolation that ``reference`` gets
        from ``tables``, then its flags and weights (:func:`vlbipy.solvers.phase_centres.copy_state`)."""
        from ..solvers.msio import ms_parts
        from ..solvers.phase_centres import copy_state
        own, main = self.work_dir / ms, Path(self.backend.ms_path(project_code))
        if not is_complete_table(own):
            raise BackendError(f"{project_code}: {own} (phase centre {source}) is missing or incomplete; import again")
        usable = [t for t in tables or [] if t.path and Path(t.path).exists()]
        if not usable:
            raise BackendError(f"{project_code}: no calibration tables to apply to {source}")
        params = self.backend.calibrate._compile_apply_params(project_code, usable, reference, include_calwt=True)
        tasks, columns = self.backend.tasks, self.backend.data._has_column
        try:
            if (own.with_name(f"{own.name}.flagversions") / f"flags.{IMPORT_FLAG_VERSION}").exists():
                tasks.flagmanager(vis=str(own), mode="restore", versionname=IMPORT_FLAG_VERSION)
            logger.info("applycal: {} -> field={} as {} ({} tables)", own.name, source, reference,
                        len(params["gaintable"]))
            if not run_applycal(tasks, vis=str(own), field=source, parang=True, flagbackup=False,
                                applymode="calflagstrict", **params):
                raise BackendError(f"{project_code}: {own.name} has no data of {source}")
            if columns(main, "WEIGHT_SPECTRUM") and not columns(own, "WEIGHT_SPECTRUM"):
                for part in ms_parts(own):                 # initweights refuses a whole Multi-MS
                    tasks.initweights(vis=str(part), wtmode="weight", dowtsp=True)
            stats = copy_state(own, main, source, reference)
        except (RuntimeError, ValueError) as exc:
            raise BackendError(f"{project_code}: could not calibrate the phase centre {source}: {exc}") from exc
        logger.info("phase centre {}: flags, weights and {} table(s) of {}; flagged {:.1%}", source,
                    len(params["gaintable"]), reference, stats["flagged_after"] / max(stats["samples"], 1))
        if stats["unmatched"]:
            warnings.warn(f"{project_code}: {stats['unmatched']} of {stats['rows']} rows of {source} have no "
                          f"counterpart in {reference}; flagged, their calibration is not known")
        return CasaExportOps.ms(self, project_code, source, chanbin=chanbin, timebin=timebin, metadata=metadata,
                                vis=str(own), outputvis=outputvis)

    def ms(self, project_code: str, source: str, *, datacolumn: str = "corrected",
           chanbin: int = -1, timebin: str = "", keepflags: bool = True,
           outputvis: str = "", metadata: Optional[ObsMetadata] = None, vis: str = "", **kwargs) -> str:
        """Split one source into its own measurement set under ``<work_dir>/calibrated_data``.

        Parameters
        ----------
        project_code : str
            Project code.
        source : str
            Field to split out.
        datacolumn : str
            Column to write into the output DATA column (``corrected`` after applycal).
        chanbin : int
            Channels to average together. ``-1`` (the default) collapses each
            subband to a single channel, which is what continuum work wants and
            what keeps the exported UVFITS small; ``0`` or ``1`` keeps every
            channel. A subband with fewer channels than ``chanbin`` is left
            unaveraged. Matches the ``casa_pipeline`` convention.
        timebin : str
            Time averaging interval (e.g. ``"4s"``; empty = none).
        keepflags : bool
            Keep flagged rows in the output (False drops them).
        outputvis : str
            Output path; defaults to ``<code>_<source>.ms``. ``obs.export`` gives the one with the role of the
            source in its name (:mod:`vlbipy.products`).
        vis : str
            Split from this measurement set instead of the one of the project.

        Returns
        -------
        str
            Path to the split measurement set.
        """
        ms = Path(vis) if vis else self.backend.ms_path(project_code)
        outdir = self.work_dir / "calibrated_data"
        outdir.mkdir(parents=True, exist_ok=True)
        target = Path(outputvis) if outputvis else outdir / f"{product_name(project_code, source)}.ms"
        if target.exists():
            shutil.rmtree(target)
        params = {"vis": str(ms), "outputvis": str(target), "field": source,
                  "datacolumn": datacolumn, "keepflags": keepflags}
        n_channels = (metadata or self.backend.data.get_metadata(
            project_code, [], "")).freq_setup.n_channels
        chanbin = int(chanbin)
        if chanbin > n_channels:
            logger.info("split: {} has {} channel(s) per subband, fewer than chanbin={}; keeping them all",
                        source, n_channels, chanbin)
            chanbin = 1
        if (chanbin == -1 or chanbin > 1) and n_channels > 1:
            params.update(chanaverage=True, chanbin=n_channels if chanbin == -1 else chanbin)
        else:
            params.update(chanaverage=False, chanbin=1)
        if timebin:
            params.update(timeaverage=True, timebin=str(timebin))
        logger.info("mstransform: {} field={} -> {}", ms.name, source, target.name)
        try:
            self.backend.tasks.mstransform(**params)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: split of {source!r} failed: {exc}") from exc
        try:
            from ..interactive import snapshot_flags
            snapshot_flags(str(target))      # reference for flag.from_split after difmapy editing
        except Exception as exc:  # noqa: BLE001 - the snapshot is a convenience, not a product
            logger.debug("could not snapshot the flags of {}: {}", target, exc)
        return str(target)

    def merge(self, project_codes: list[str], source_names: list[str], *, inputs: Optional[list[str]] = None,
              outputvis: str = "", scales: Optional[list[float]] = None, **kwargs) -> str:
        """Concatenate the calibrated per-source measurement sets of several epochs into one.

        Parameters
        ----------
        project_codes : list of str
            Project codes of the epochs, in the order of ``inputs`` (for the log).
        source_names : list of str
            The source the inputs hold (one name; for the log).
        inputs : list of str
            The per-source split measurement sets, one per epoch.
        outputvis : str
            Path of the combined measurement set (replaced when it exists).
        scales : list of float, optional
            One amplitude factor per input: its visibilities are multiplied by it
            (and its weights divided by the square) in the combined file. Used to
            bring epochs in which a variable source had different flux densities
            to a common level, so that one model can describe all of them.

        Returns
        -------
        str
            Path of the combined measurement set.
        """
        if not inputs or not outputvis:
            raise BackendError("merge needs the per-epoch measurement sets and an output path")
        missing = [path for path in inputs if not Path(path).is_dir()]
        if missing:
            raise BackendError(f"merge: measurement set(s) not found: {', '.join(missing)}")
        target = Path(outputvis)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        logger.info("concat: {} [{}] -> {}", ",".join(source_names), ", ".join(project_codes), target.name)
        # A split of a Multi-MS is itself a Multi-MS, and concat cannot append to one: every
        # such input goes through a plain-MS copy first (these are small, averaged files).
        temporary: list[Path] = []
        from ..logging_utils import native_output_to_log
        try:
            # CASA complains when one epoch has an EARTH_ORIENTATION table and the other none (EM178 + RSM06B:
            # SEVERE getcell::TIME, WARN "not fully consistent", "Could not merge EOP subtables"), and its
            # logger prints that on the terminal whatever casalog is told: expected, so it goes to the log.
            with native_output_to_log("concat"):
                plain = []
                for index, path in enumerate(inputs):
                    if (Path(path) / "SUBMSS").is_dir():
                        copy = target.with_name(f"{target.name}.part{index}")
                        if copy.exists():
                            shutil.rmtree(copy)
                        # split(keepmms=False): mstransform on a Multi-MS writes a Multi-MS again.
                        self.backend.tasks.split(vis=str(path), outputvis=str(copy), datacolumn="data",
                                                 keepmms=False)
                        temporary.append(copy)
                        plain.append(str(copy))
                    else:
                        plain.append(str(path))
                if len(plain) == 1:
                    shutil.copytree(plain[0], target)
                else:
                    self.backend.tasks.concat(vis=plain, concatvis=str(target), respectname=True,
                                              copypointing=False)
        except RuntimeError as exc:
            raise BackendError(f"concat of {', '.join(source_names)} failed: {exc}") from exc
        finally:
            for copy in temporary:
                shutil.rmtree(copy, ignore_errors=True)
        if scales and any(abs(float(scale) - 1.0) > 1e-6 for scale in scales):
            self._scale_epochs(target, [str(path) for path in inputs], [float(scale) for scale in scales])
        return str(target)

    def _scale_epochs(self, combined: Path, inputs: list[str], scales: list[float]) -> None:
        """Multiply the visibilities of each epoch inside ``combined`` by its factor (rows found by time)."""
        handle = self.backend.tools.table()
        windows = []
        for path in inputs:
            if not handle.open(path):
                raise BackendError(f"could not open epoch {path} to scale it")
            try:
                times = np.asarray(handle.getcol("TIME"))
            finally:
                handle.close()
            windows.append((float(times.min()) - 1.0, float(times.max()) + 1.0))
        if not handle.open(str(combined), nomodify=False):
            raise BackendError(f"could not open {combined} for writing")
        try:
            times = np.asarray(handle.getcol("TIME"))
            columns = [c for c in ("DATA", "CORRECTED_DATA") if c in handle.colnames()]
            for (start, end), scale in zip(windows, scales):
                rows = np.flatnonzero((times >= start) & (times <= end))
                if scale == 1.0 or rows.size == 0:
                    continue
                query = handle.selectrows(rows.tolist())
                try:
                    for column in columns:
                        query.putcol(column, np.asarray(query.getcol(column)) * scale)
                    for column, power in (("WEIGHT", -2.0), ("SIGMA", 1.0)):
                        query.putcol(column, np.asarray(query.getcol(column)) * scale ** power)
                    if "WEIGHT_SPECTRUM" in handle.colnames():
                        query.putcol("WEIGHT_SPECTRUM", np.asarray(query.getcol("WEIGHT_SPECTRUM")) * scale ** -2.0)
                finally:
                    query.close()
            handle.flush()
        finally:
            handle.close()
        logger.info("concat: epochs scaled to a common flux level ({})", ", ".join(f"{s:.3f}" for s in scales))

    def uvfits(self, project_code: str, source: str, *, multisource: bool = False,
               combinespw: bool = True, padwithflags: bool = True, overwrite: bool = True,
               split_ms: str = "", **kwargs) -> str:
        """Export one source to UVFITS, ready to load in Difmap.

        Uses the parameter combination ``casa_pipeline`` settled on, because it
        is the one that carries the flags across correctly:

        ``combinespw=True``
            merges the subbands into one spectral window, which Difmap expects.
        ``padwithflags=True``
            fills the gaps that leaves with flagged rows instead of dropping
            them — without it a partially-flagged dataset exports a ragged,
            unreadable UVFITS.
        ``multisource=False``
            single-source files, so Difmap needs no source selection.

        The data column is ``data``: the split already wrote the corrected
        visibilities there, and the split product has no CORRECTED column.

        Parameters
        ----------
        split_ms : str
            Use this already-split measurement set instead of splitting again.
        """
        source_ms = Path(split_ms) if split_ms else Path(self.ms(project_code, source, **kwargs))
        target = source_ms.with_suffix(".uvfits")
        if target.exists() and overwrite:
            target.unlink()
        logger.info("exportuvfits: {} -> {} (combinespw={}, padwithflags={})",
                    source_ms.name, target.name, combinespw, padwithflags)
        from ..solvers.uvfits import exportuvfits
        options = dict(vis=str(source_ms), fitsfile=str(target), datacolumn="data", multisource=multisource,
                       combinespw=combinespw, padwithflags=padwithflags, overwrite=overwrite)
        try:
            try:
                exportuvfits(**options)
            except NotImplementedError as exc:
                logger.info("exportuvfits: {}; using CASA", exc)
                self.backend.tasks.exportuvfits(**options)
        except RuntimeError as exc:
            raise BackendError(f"{project_code}: exportuvfits of {source!r} failed: {exc}") from exc
        return str(target)


def robust_tag(robust: float) -> str:
    """Return the filesystem-safe image-name tag for a robust value (``robust-2``, ``robust0``)."""
    return f"robust{float(robust):g}"


def _angle_to_mas(quantity: dict) -> float:
    """Convert a CASA angle quantity (``{"value", "unit"}``) to milliarcseconds."""
    scale = {"mas": 1.0, "arcsec": 1e3, "arcmin": 6e4, "deg": 3.6e6, "rad": math.degrees(1.0) * 3.6e6}
    return float(quantity.get("value", 0.0)) * scale.get(str(quantity.get("unit", "arcsec")), 1e3)


def _angle_to_rad(quantity: dict) -> float:
    """Convert a CASA angle quantity to radians."""
    scale = {"rad": 1.0, "deg": math.pi / 180, "arcmin": math.pi / 10800,
             "arcsec": math.pi / 648000, "mas": math.pi / 6.48e8}
    return float(quantity.get("value", 0.0)) * scale.get(str(quantity.get("unit", "arcsec")), math.pi / 648000)


class CasaImagingOps(ImagingOps):
    """Deconvolution with ``tclean`` and image statistics from the CASA image tools."""

    #: Default image size in pixels when neither the caller nor the config says otherwise.
    DEFAULT_IMSIZE = 1024
    #: Pixels per synthesised beam (resolution / cell).
    PIXELS_PER_BEAM = 5.0

    def image_dir(self) -> Path:
        """Return (and create) the image directory (``<work_dir>/images``)."""
        path = self.work_dir / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _vis_for(self, project_code: str, source: str, split_ms: str = "") -> tuple[str, str, str]:
        """Return ``(vis, field, datacolumn)``: the split calibrated MS when it exists, else the main MS."""
        split = Path(split_ms) if split_ms else find(self.work_dir / "calibrated_data", project_code, source, ".ms")
        if split.is_dir():
            return str(split), "", "data"
        return str(self.backend.ms_path(project_code)), source, "corrected"

    def _cell_mas(self, metadata: Optional[ObsMetadata], imsize: int) -> float:
        """Pixel size: a fifth of the resolution, widened so the field spans twice the largest scale."""
        resolution = float(metadata.resolution_mas) if metadata is not None else 0.0
        if resolution <= 0:
            return 1.0
        cell = resolution / self.PIXELS_PER_BEAM
        largest = float(metadata.largest_angular_scale_mas)
        if largest > 0:
            cell = max(cell, min(2.0 * largest / imsize, resolution / 3.0))
        return cell

    def clean(self, project_code: str, source: str, *, robust: float = 0.0, weighting: str = "briggs",
              niter: int = 4000, threshold_sigma: float = 3.0, imsize: Optional[list[int]] = None,
              cell: Optional[str] = None, produce_fits: bool = True, produce_png: bool = True,
              metadata: Optional[ObsMetadata] = None, savemodel: str = "none", imagename: str = "",
              split_ms: str = "", **kwargs) -> Image:
        """Image one source with tclean (mfs, hogbom, Stokes I) and return its :class:`Image`.

        Uses the split calibrated MS ``<work_dir>/calibrated_data/<code>_<role>_<source>.ms``
        when present (its DATA column is already calibrated), otherwise the main MS
        with ``field=source`` on CORRECTED_DATA. Cleaning stops at ``niter`` or when the
        residual drops below ``threshold_sigma`` times the dirty-map rms.

        Parameters
        ----------
        robust : float
            Briggs robust parameter.
        weighting : str
            tclean weighting scheme.
        niter, threshold_sigma : int, float
            Clean iterations cap and stopping threshold in residual-rms units.
        imsize : list of int, optional
            Image size in pixels (default 1024 x 1024).
        cell : str, optional
            Pixel size as a CASA quantity (default resolution / 5 from the metadata).
        produce_fits : bool
            Export ``<imagename>.robust<r>.fits``.
        produce_png : bool
            Recorded on the Image only; the PNG grid is rendered by the caller per source.
        savemodel : str
            tclean ``savemodel`` (``"none"`` | ``"modelcolumn"`` | ``"virtual"``).
        imagename : str
            Path and name of the images, before ``.robust<r>`` (default ``<work_dir>/images/<code>_<source>``).
        split_ms : str
            The split calibrated MS, wherever it is.

        Returns
        -------
        Image
            ``paths`` has ``image``, ``residual``, ``psf``, ``model`` and (``fits``).
        """
        kwargs.pop("imager", None)
        meta = metadata or self.backend.data.get_metadata(project_code, [], "")
        vis, field, datacolumn = self._vis_for(project_code, source, split_ms)
        size = [int(v) for v in imsize] if imsize else [self.DEFAULT_IMSIZE, self.DEFAULT_IMSIZE]
        if len(size) == 1:
            size = size * 2
        cell_value = cell or f"{self._cell_mas(meta, min(size)):.4g}mas"
        name = Path(f"{imagename or self.image_dir() / product_name(project_code, source)}.{robust_tag(robust)}")
        name.parent.mkdir(parents=True, exist_ok=True)
        for stale in name.parent.glob(f"{name.name}.*"):
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
        params = {"vis": vis, "imagename": str(name), "field": field, "datacolumn": datacolumn,
                  "specmode": "mfs", "deconvolver": "hogbom", "gridder": "standard", "stokes": "I",
                  "weighting": weighting, "robust": float(robust), "imsize": size,
                  "cell": [cell_value], "interactive": False, "parallel": False,
                  "savemodel": savemodel}
        params.update(kwargs)
        # ``nsigma`` makes tclean's minor cycle fail on data where its own noise estimate
        # is degenerate, so measure the dirty-map rms and pass an absolute threshold.
        try:
            self.backend.tasks.tclean(niter=0, **params)
            rms = float(np.max(self.backend.tasks.imstat(imagename=f"{name}.residual").get("rms", [0.0])))
        except Exception:  # noqa: BLE001 - without a dirty map just clean to niter
            rms = 0.0
        threshold = f"{threshold_sigma * rms}Jy" if rms > 0 else ""
        logger.info("tclean: {} field={!r} robust={:g} imsize={} cell={} niter={} threshold={}",
                    Path(vis).name, field or source, float(robust), size, cell_value, niter,
                    threshold or "niter")
        try:
            self.backend.tasks.tclean(niter=int(niter), threshold=threshold, **params)
        except Exception as exc:  # noqa: BLE001 - casatasks raise plain Exceptions
            raise BackendError(f"{project_code}: tclean of {source!r} (robust {robust:g}) failed: {exc}") from exc
        paths = {kind: f"{name}.{kind}" for kind in ("image", "residual", "psf", "model")}
        if not Path(paths["image"]).is_dir():
            raise BackendError(f"{project_code}: tclean produced no image for {source!r}")
        if produce_fits:
            paths["fits"] = f"{name}.fits"
            # tclean leaves an all-false pixel mask (mask0), which exportfits honours by
            # blanking every pixel to NaN. Reset the default mask to all-good first.
            try:
                ia = self.backend.tools.image()
                try:
                    if ia.open(paths["image"]):
                        ia.calcmask(mask="T", asdefault=True)
                finally:
                    ia.done()
            except Exception as exc:  # noqa: BLE001 - fall through and let exportfits try anyway
                logger.debug("could not clear the image mask on {}: {}", paths["image"], exc)
            try:
                self.backend.tasks.exportfits(imagename=paths["image"], fitsimage=paths["fits"],
                                              overwrite=True, dropdeg=True)
            except Exception as exc:  # noqa: BLE001
                raise BackendError(f"{project_code}: exportfits of {source!r} failed: {exc}") from exc
        stats = self.statistics(paths["image"], residual=paths["residual"])
        logger.info("image {}: peak {:.4g} Jy/beam, rms {:.3g} Jy/beam, DR {:.0f}, flux {:.4g} Jy",
                    name.name, stats["peak"], stats["rms"], stats["dynamic_range"], stats["integrated_flux"])
        metrics = QualityMetrics(peak=stats["peak"], rms=stats["rms"], dynamic_range=stats["dynamic_range"],
                                 integrated_flux=stats["integrated_flux"], beam=stats["beam"])
        return Image(source=source, robust=float(robust), weighting=weighting, paths=paths, stats=metrics)

    def statistics(self, image_path: str, *, residual: str = "") -> dict:
        """Return ``peak``, ``rms``, ``dynamic_range``, ``integrated_flux`` (Jy) and ``beam`` (mas, mas, deg).

        The rms comes from the residual image when given (the restored image's
        rms is biased by the source itself); the integrated flux is the ``flux``
        of the restored image above three times that rms.
        """
        # imstat is unreliable on tclean images (empty returns when a mask is present),
        # so the statistics are computed from the pixels directly.
        ia = self.backend.tools.image()
        if not ia.open(image_path):
            raise BackendError(f"could not open image {image_path}")
        try:
            pixels = np.asarray(ia.getchunk(), dtype=float)
            coords = ia.coordsys()
            increment = [abs(v) for v in coords.increment().get("numeric", [])[:2]]
            restoring = ia.restoringbeam() or {}
        finally:
            ia.close()
        pixels = np.squeeze(pixels)
        finite = pixels[np.isfinite(pixels)]
        peak = float(np.max(finite)) if finite.size else 0.0
        rms = peak
        if residual and Path(residual).is_dir():
            if not ia.open(residual):
                raise BackendError(f"could not open residual image {residual}")
            try:
                res_pixels = np.squeeze(np.asarray(ia.getchunk(), dtype=float))
            finally:
                ia.close()
            res_pixels = res_pixels[np.isfinite(res_pixels)]
            if res_pixels.size:
                median = np.median(res_pixels)
                rms = float(1.4826 * np.median(np.abs(res_pixels - median))) or float(np.std(res_pixels))
        beam = (0.0, 0.0, 0.0)
        if "major" in restoring:
            beam = (_angle_to_mas(restoring["major"]), _angle_to_mas(restoring["minor"]),
                    float(restoring.get("positionangle", {}).get("value", 0.0)))
        flux = peak
        if rms > 0 and beam[0] > 0 and len(increment) >= 2 and all(increment):
            # Sum the >3-sigma emission and convert pixel sums to Jy via the beam area.
            bmaj = _angle_to_rad(restoring["major"]); bmin = _angle_to_rad(restoring["minor"])
            pixels_per_beam = math.pi / (4 * math.log(2)) * bmaj * bmin / (increment[0] * increment[1])
            if pixels_per_beam > 0:
                flux = float(np.sum(finite[finite > 3.0 * rms])) / pixels_per_beam
        return {"peak": peak, "rms": rms, "dynamic_range": peak / rms if rms > 0 else 0.0,
                "integrated_flux": flux, "beam": beam}


def _save_read(read: dict, path: str) -> str:
    """Save the output of a plot reader for a later figure (:meth:`CasaPlotOps.antenna_scan_spectra`)."""
    import pickle
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    partial = Path(f"{path}.partial")
    with open(partial, "wb") as handle:
        pickle.dump(read, handle, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)
    return str(path)


class CasaPlotOps(PlotOps):
    """Diagnostic plots rendered from CASA tables with matplotlib."""

    # Memory model of one plot (estimate_memory), fitted on RSM07 with every plot of the calibrated and
    # final sets drawn alone in a fresh process (VmHWM): base 287 MB; above it 104-111 B per visibility of
    # the largest read for corners, radplots, spectra and time series (casatools builds complex128 from
    # the on-disk complex64, then the readers make NaN-masked and parallel-hand copies) plus ~40 MB, and
    # 2.6 B per visibility for the uv coverage, which reads only flags and uvw. Rounded up: an estimate
    # that is too high costs a plot drawn at the same time, one that is too low can exhaust the memory.
    #: Resident size of a worker process once casatools, casatasks and matplotlib are loaded, before any read.
    WORKER_BASE_BYTES = 300_000_000
    #: Fixed cost of drawing one plot above the base (figure, accumulators).
    PLOT_OVERHEAD_BYTES = 60_000_000
    #: Bytes held per visibility (one channel of one correlation of one row) of the largest single read.
    READ_BYTES_PER_VISIBILITY = 120
    #: The same for the uv-coverage plot, which reads only the flags and the uvw of every row.
    FLAG_BYTES_PER_VISIBILITY = 3
    #: How each plot method reads the measurement set: which baselines, and how many scans per read (None =
    #: every selected scan at once). One subband is read at a time in every case.
    READ_PATTERNS = {"spectrum": ("refant", None), "timeseries": ("refant", None),
                     "subband_phases": ("refant", None), "autocorr": ("auto", None),
                     "radplot": ("all", _SCANS_PER_READ), "radplot_data": ("all", _SCANS_PER_READ),
                     "baseline_corner": ("all", _SCANS_PER_READ),
                     "baseline_corners": ("all", _SCANS_PER_READ), "lightcurve": ("all", 1),
                     "diagnostic": ("all", None)}

    def _has_model_column(self, project_code: str) -> bool:
        """Whether the measurement set has a MODEL_DATA column (True when that cannot be told: the safe side)."""
        try:
            return self.backend.data._has_column(self.backend.ms_path(project_code), "MODEL_DATA")
        except Exception as exc:  # noqa: BLE001 - an estimate must never fail a plot set
            logger.debug("{}: MODEL_DATA presence unknown ({}); counting it", project_code, exc)
            return True

    def estimate_memory(self, project_code: str, method: str, kwargs: dict) -> Optional[int]:
        """Peak bytes of a worker drawing ``method``: its base size, a fixed overhead and the largest single read.

        The read is estimated from the metadata in ``kwargs`` (:func:`largest_read_rows` with the method's
        :attr:`READ_PATTERNS`), every correlation and channel of one subband being read; a radplot with the
        model reads the MODEL column too, when the measurement set has one (its table description is the
        only thing opened). None for a method without a known pattern or without metadata.
        """
        metadata = kwargs.get("metadata")
        pattern = self.READ_PATTERNS.get(method)
        if metadata is None or pattern is None or not metadata.scans:
            return None
        baselines, scans_per_read = pattern
        fields = kwargs.get("fields") or [name for name in str(kwargs.get("field") or "").split(",") if name]
        rows = largest_read_rows(metadata, fields=fields, scans=kwargs.get("scans") or (), baselines=baselines,
                                 scans_per_read=scans_per_read)
        visibilities = rows * metadata.freq_setup.n_channels * max(1, len(metadata.freq_setup.polarizations))
        per_visibility = self.FLAG_BYTES_PER_VISIBILITY if method == "diagnostic" else self.READ_BYTES_PER_VISIBILITY
        if method == "radplot" and kwargs.get("with_model") and self._has_model_column(project_code):
            per_visibility *= 2                                  # the MODEL column is read alongside
        return int(self.WORKER_BASE_BYTES + self.PLOT_OVERHEAD_BYTES + visibilities * per_visibility)

    def caltable(self, project_code: str, caltable: str, cal_type: str = "",
                 metadata: Optional[ObsMetadata] = None, **kwargs) -> list[str]:
        """Plot a calibration table to PNG(s) under <work_dir>/plots.

        ``metadata`` gives the bandpass plots their frequency axis and the gain-curve plot the
        elevations every antenna observed at; when it is not passed the measurement set is asked, and
        when that is gone too the table is still plotted, without those. A gain-curve table is drawn
        normalised by the station DPFUs recorded beside it (:func:`read_gain_curve_dpfu`), or by the
        peak of each curve when it has no record.

        Returns
        -------
        list of str
            Paths of the PNG file(s) written.
        """
        from ..plotting import CalTablePlotter, is_gain_curve_table
        meta = metadata if metadata is not None else self._metadata_from_ms(project_code)
        frequencies = {s: meta.freq_setup.frequencies_ghz(s)
                       for s in range(meta.freq_setup.n_subbands)} if meta is not None else {}
        plotter = CalTablePlotter(self.plot_dir("caltables"), frequencies=frequencies)
        elevation_ranges, dpfu = {}, {}
        if is_gain_curve_table(plotter.viscal(caltable)):
            elevation_ranges = observed_elevation_ranges(meta) if meta is not None else {}
            dpfu = read_gain_curve_dpfu(caltable)
        return [str(p) for p in plotter.plot(caltable, cal_type=cal_type, elevation_ranges=elevation_ranges,
                                             dpfu=dpfu)]

    def _metadata_from_ms(self, project_code: str) -> Optional[ObsMetadata]:
        """Metadata read from the measurement set, or None when it cannot be read (e.g. already deleted)."""
        try:
            return self.backend.data.get_metadata(project_code, [], "")
        except Exception as exc:  # noqa: BLE001 - a plot goes without its extras rather than failing
            logger.debug("{}: no metadata for the caltable plot ({})", project_code, exc)
            return None

    def spectrum(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                 refant: str = "", column: str = "corrected", label: str = "",
                 all_pols: bool = False, metadata: Optional[ObsMetadata] = None,
                 data_file: Optional[str] = None, model: Optional[list] = None, **kwargs) -> list[str]:
        """Plot amplitude and phase vs frequency on baselines to the reference antenna.

        With ``data_file`` the spectra are saved there instead (for :meth:`antenna_scan_spectra`) and that
        path is returned. ``model`` (components) is drawn over the data when the reader computes it.
        """
        from ..plotting import plot_corrected_spectrum
        spectrum = self.backend.data.read_spectrum(project_code, field=field, scans=scans,
                                                   refant=refant, column=column,
                                                   all_pols=all_pols, metadata=metadata, model=model)
        if data_file:
            return [_save_read(spectrum, data_file)]
        return [str(p) for p in plot_corrected_spectrum(
            spectrum, self.plot_dir(self.category_for_column(column)), project_code, label=label)]

    def autocorr(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                 column: str = "data", label: str = "", metadata: Optional[ObsMetadata] = None,
                 data_file: Optional[str] = None, **kwargs) -> str:
        """Plot the autocorrelation amplitude spectra (one panel per antenna) for a selection.

        With ``data_file`` the spectra are saved there instead (for :meth:`antenna_scan_spectra`) and that
        path is returned.
        """
        from ..plotting import plot_autocorr_spectrum
        spectrum = self.backend.data.read_autocorr_spectrum(project_code, field=field, scans=scans,
                                                            column=column, metadata=metadata)
        if data_file:
            return _save_read(spectrum, data_file)
        return str(plot_autocorr_spectrum(spectrum, self.plot_dir(self.category_for_column(column)),
                                          project_code, label=label))

    def antenna_scan_spectra(self, project_code: str, *, kind: str, antenna: str, data_files: list[str],
                             label: str = "", column: str = "data", **kwargs) -> Optional[str]:
        """Plot one antenna's spectrum on every diagnostic scan (:func:`~vlbipy.plotting.plot_antenna_scan_spectra`)
        from the reads :meth:`autocorr` / :meth:`spectrum` saved."""
        import pickle

        from ..plotting import plot_antenna_scan_spectra
        entries = []
        for path in data_files:
            with open(path, "rb") as handle:
                entries.append(pickle.load(handle))
        outfile = plot_antenna_scan_spectra(entries, antenna, kind, self.plot_dir(self.category_for_column(column)),
                                            project_code, label=label)
        return str(outfile) if outfile is not None else None

    def radplot(self, project_code: str, *, field: str = "", column: str = "corrected",
                time_bin: float = 10.0, label: str = "", with_model: bool = False,
                metadata: Optional[ObsMetadata] = None, model: Optional[list] = None, reference: str = "",
                **kwargs) -> str:
        """Plot amplitude and phase vs uv distance for one source (model overlaid when asked: the components
        of ``model``, else the MODEL_DATA column). ``reference`` is a :meth:`radplot_data` file (the data before
        self-calibration) drawn underneath in grey; a missing file draws nothing."""
        from ..plotting import load_uvdistance, plot_radplot
        uvdata = self.backend.data.read_uvdistance(project_code, field=field, column=column,
                                                   time_bin=time_bin, with_model=with_model,
                                                   metadata=metadata, model=model)
        if reference:
            uvdata["reference"] = load_uvdistance(reference)
        return str(plot_radplot(uvdata, self.plot_dir(self.category_for_column(column)),
                                project_code, label=label))

    def radplot_data(self, project_code: str, *, field: str = "", output: str = "", column: str = "corrected",
                     time_bin: float = 10.0, metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Read what :meth:`radplot` would plot for ``field`` (no model) and save it to ``output`` (``.npz``,
        :func:`~vlbipy.plotting.save_uvdistance`) instead of drawing it. Returns ``output``."""
        from ..plotting import save_uvdistance
        uvdata = self.backend.data.read_uvdistance(project_code, field=field, column=column, time_bin=time_bin,
                                                   metadata=metadata)
        return str(save_uvdistance(uvdata, output))

    def lightcurve(self, project_code: str, *, fields: Optional[list[str]] = None,
                   column: str = "corrected", label: str = "", averaging_sec=None,
                   metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Plot the total coherent visibility amplitude vs time, one row per source."""
        from ..plotting import plot_total_lightcurve
        data = self.backend.data.read_total_visibility(project_code, fields=fields, column=column,
                                                       metadata=metadata)
        params = {"averaging_sec": tuple(averaging_sec)} if averaging_sec else {}
        return str(plot_total_lightcurve(data, self.plot_dir(self.category_for_column(column)),
                                         project_code, label=label, **params))

    def subband_phases(self, project_code: str, *, fields: list[str], refant: str, column: str = "corrected",
                       label: str = "", metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Plot the per-scan phase offsets between subbands on baselines to ``refant``."""
        from ..plotting import plot_subband_phase_jumps
        data = self.backend.data.read_subband_phases(project_code, fields=fields, refant=refant, column=column,
                                                     metadata=metadata)
        return str(plot_subband_phase_jumps(data, self.plot_dir(self.category_for_column(column)),
                                            project_code, label=label))

    def diagnostic(self, project_code: str, kind: str, *, field: str = "", label: str = "",
                   metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Produce one diagnostic plot; only ``uv_coverage`` (u vs v per source) is implemented."""
        if kind != "uv_coverage":
            raise self._unsupported(f"diagnostic[{kind}]", "only uv_coverage is implemented")
        from ..plotting import plot_uv_coverage
        data = self.backend.data.read_uv_coverage(project_code, field=field, metadata=metadata)
        suffix = f".{label}" if label else ""
        outfile = self.plot_dir("raw") / f"{project_code}{suffix}.uv_coverage.png"
        logger.info("uv coverage plot: {} field(s) -> {}", len(data.get("fields") or {}), outfile)
        return plot_uv_coverage(data, str(outfile), title=f"{project_code} — uv coverage")

    def timeseries(self, project_code: str, *, field: str = "", scans: Optional[list] = None,
                   refant: str = "", column: str = "corrected", label: str = "",
                   metadata: Optional[ObsMetadata] = None, heading: str = "", **kwargs) -> list[str]:
        """Plot amplitude and phase vs time on baselines to the reference antenna (``heading`` opens the title)."""
        from ..plotting import plot_baseline_timeseries
        series = self.backend.data.read_timeseries(project_code, field=field, scans=scans,
                                                   refant=refant, column=column,
                                                   metadata=metadata, **kwargs)
        return [str(p) for p in plot_baseline_timeseries(
            series, self.plot_dir(self.category_for_column(column)), project_code, label=label, heading=heading)]

    def time_evolution(self, project_code: str, *, refant: str, subband: int, column: str = "data",
                       label: str = "raw", series: Optional[dict] = None,
                       metadata: Optional[ObsMetadata] = None, source_roles: Optional[dict] = None,
                       reason: str = "", **kwargs) -> str:
        """Plot amplitude and phase vs time over the whole observation on every baseline to ``refant``.

        One subband, coloured by source (:func:`~vlbipy.plotting.plot_time_evolution`). ``series`` is the
        output of :meth:`CasaDataOps.read_time_evolution` when the caller has read it already; otherwise
        it is read here. ``source_roles`` (``{source: role}``) labels the legend and ``reason`` (why this
        reference antenna and subband) goes under the title.

        Returns
        -------
        str
            Path of the PNG, ``<code>.<label>.time_evolution.ref<ANT>.spw<N>.png``.
        """
        from time import monotonic

        from ..plotting import plot_time_evolution
        if series is None:
            series = self.backend.data.read_time_evolution(project_code, refant=refant, subband=subband,
                                                           column=column, metadata=metadata)
        started = monotonic()
        outfile = plot_time_evolution(series, self.plot_dir(self.category_for_column(column)), project_code,
                                      label=label, source_roles=source_roles, reason=reason)
        logger.info("time evolution figure: refant={} subband={} baselines={} samples={} seconds={:.1f} file={}",
                    series["refant"], series["subband"], len(series["antennas"]) - len(series.get("notes") or {}),
                    series["n_samples"], float(series.get("read_seconds") or 0.0) + monotonic() - started,
                    outfile.name)
        return str(outfile)

    def baseline_corner(self, project_code: str, *, field: str = "", column: str = "corrected",
                        quantity: str = "phase", max_time_bins: int = 200, label: str = "",
                        metadata: Optional[ObsMetadata] = None, **kwargs) -> str:
        """Plot the per-baseline time x frequency corner grid for one field."""
        return self.baseline_corners(project_code, field=field, column=column, quantities=(quantity,),
                                     max_time_bins=max_time_bins, label=label, metadata=metadata, **kwargs)[0]

    def baseline_corners(self, project_code: str, *, field: str = "", column: str = "corrected",
                         quantities=("phase", "amp"), max_time_bins: int = 200, label: str = "",
                         metadata: Optional[ObsMetadata] = None, **kwargs) -> list[str]:
        """Plot the corner grid of one field once per quantity, from a single read of its data.

        The read (:meth:`CasaDataOps.read_dynamic_spectra`, every baseline of every scan of the field) is
        nearly all the cost of a corner plot, and the phase and amplitude grids show the same binned data.

        Returns
        -------
        list of str
            One PNG per quantity, in the order of ``quantities``. ``spectra=`` reuses a read.
        """
        from ..plotting import plot_baseline_corner
        spectra = kwargs.get("spectra") or self.backend.data.read_dynamic_spectra(
            project_code, field=field, column=column, max_time_bins=max_time_bins,
            stokes_i=True, metadata=metadata)
        directory = self.plot_dir(self.category_for_column(column))
        return [str(plot_baseline_corner(spectra, directory, project_code, quantity=quantity, label=label))
                for quantity in quantities]

    def bandpass_profile(self, project_code: str, measurement: dict, **kwargs) -> str:
        """Plot the per-channel band profile that drove the edge-channel decision."""
        from ..plotting import plot_bandpass_profile
        return str(plot_bandpass_profile(measurement, self.plot_dir("caltables"), project_code))

    def image_grid(self, project_code: str, images: dict, **kwargs) -> list[str]:
        """Plot the FITS images of each source side by side into ``<work_dir>/images``."""
        from ..plotting import plot_image_grid
        return [str(p) for p in plot_image_grid(images, self.backend.image.image_dir(), project_code)]

    def scan_snr(self, project_code: str, survey: Optional[ScanSNRSurvey] = None,
                 *, field: str = "", **kwargs) -> list[str]:
        """Plot the scan/antenna fringe-SNR matrix, one PNG per polarization.

        Parameters
        ----------
        survey : ScanSNRSurvey, optional
            An existing survey; computed via
            :meth:`CasaCalibrationOps.scan_snr` when omitted.
        field : str
            Calibrator selection used when the survey has to be computed.
        """
        from ..plotting import ScanSNRPlotter
        if survey is None:
            survey = self.backend.calibrate.scan_snr(project_code, field, **kwargs)
        # The SNR survey measures the data before the main calibration is applied.
        plotter = ScanSNRPlotter(self.plot_dir("raw"))
        return [str(p) for p in plotter.plot(survey)]


class CasaBackend(Backend):
    """Backend using casatools/casatasks (import, metadata, a-priori, diagnostics).

    Parameters
    ----------
    work_dir : str
        Directory holding the measurement set(s) and products.
    """

    kind = "casa"
    requires_data_files = True

    data_ops = CasaDataOps
    calibration_ops = CasaCalibrationOps
    flag_ops = CasaFlagOps
    imaging_ops = CasaImagingOps
    plot_ops = CasaPlotOps
    export_ops = CasaExportOps

    def __init__(self, work_dir: str = ".") -> None:
        ensure_casa_data_dir()                     # casatools does not import without it
        try:
            import casatasks
            import casatools
        except ImportError as exc:
            raise BackendError("the CASA backend requires casatools/casatasks: "
                               "pip install vlbipy[casa]") from exc
        from ..solvers.msio import set_default_engine
        self.tasks = SerialTasks(casatasks)
        self.tools = casatools
        self._ms_overrides: dict[str, Path] = {}
        set_default_engine(None)                   # tables through casacore / casatools
        super().__init__(work_dir)
        self.redirect_casa_log()

    def log_dir(self) -> Path:
        """Return (and create) the log directory (work_dir/logs)."""
        path = self.work_dir / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def redirect_casa_log(self) -> Path:
        """Point CASA's log at ``<work_dir>/logs`` and sweep up any stray logs.

        CASA opens a log named for the moment it starts, in whatever directory
        the process was launched from — and it does so on ``import casatasks``,
        before any of our code runs. So the redirect has to be followed by a
        sweep: the redirect stops new files appearing in the shell's working
        directory, and the sweep moves the one already created (plus any left by
        earlier runs) under the project directory, where the rest of the outputs
        live.

        Returns
        -------
        pathlib.Path
            The log file CASA now writes to.
        """
        from ..tools import collect_casa_logs

        log_dir = self.log_dir()
        previous = ""
        try:
            previous = str(self.tasks.casalog.logfile())
        except Exception as exc:  # noqa: BLE001 - logging must never break the backend
            logger.debug("could not read the current CASA log path: {}", exc)
        target = log_dir / (Path(previous).name if previous else "casa.log")
        try:
            self.tasks.casalog.setlogfile(str(target))
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not redirect the CASA log to {} ({}); it will keep writing "
                           "to the current directory", target, exc)
            return Path(previous or target)

        # The processes this one starts write to the same log (route_casa_log_from_env).
        inherited = os.environ.get(CASA_LOG_ENV)
        os.environ[CASA_LOG_ENV] = os.path.abspath(target)

        # The old file is closed now that the logger moved: fold it in, then sweep.
        # The project directory is swept too — a log loose beside the data is as
        # much clutter as one in the shell's cwd. A log inherited from the parent
        # process is the parent's, and stays where the parent keeps it.
        search_dirs = {Path.cwd(), self.work_dir}
        if previous and not (inherited and Path(previous).resolve() == Path(inherited).resolve()):
            search_dirs.add(Path(previous).parent)
        collect_casa_logs(log_dir, search_dirs=search_dirs)
        logger.info("CASA log -> {}", target)
        return target

    def ms_path(self, project_code: str) -> Path:
        """Return the measurement-set path; the Multi-MS (<code>.mms) wins when present."""
        override = self._ms_overrides.get(project_code)
        if override is not None:
            return override
        mms = self.work_dir / f"{project_code}.mms"
        return mms if mms.is_dir() else self.work_dir / f"{project_code}.ms"

    def register_ms(self, project_code: str, ms_path: Path) -> None:
        """Record an explicit measurement-set path for a project (used by ``data.adopt_ms``)."""
        self._ms_overrides[project_code] = ms_path

    def worker_spec(self, project_code: str) -> Optional[dict]:
        """Class, work directory and measurement set: all a worker process needs to read and plot the same data."""
        return {"backend": f"{type(self).__module__}:{type(self).__qualname__}", "work_dir": str(self.work_dir),
                "project_code": project_code, "ms_path": str(self.ms_path(project_code))}

    @classmethod
    def from_worker_spec(cls, spec: dict) -> "CasaBackend":
        """Rebuild the backend of :meth:`worker_spec`, pointed at the same measurement set (adopted ones included)."""
        backend = cls(work_dir=spec["work_dir"])
        backend.register_ms(spec["project_code"], Path(spec["ms_path"]))
        return backend

    def caldir(self) -> Path:
        """Return (and create) the calibration-table directory (work_dir/caltables)."""
        path = self.work_dir / "caltables"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def apriori_table_paths(self, project_code: str, needs_eop: bool = False) -> dict[str, Path]:
        """Return the expected a-priori caltable paths, keyed by cal type."""
        types = ["tsys", "gc"] + (["eop"] if needs_eop else [])
        return {t: self.caldir() / f"{project_code}{APRIORI_TABLE_SPECS[t][0]}" for t in types}
