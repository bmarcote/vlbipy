"""Static HTML dashboard of a vlbipy reduction.

``build_dashboard(obs)`` writes ``<work_dir>/html/`` with one page per tab
(``index.html`` = overview, ``diagnostics.html``, ``calibration.html``,
``final_data.html``), a shared ``style.css``/``dashboard.js`` and a
``dashboard.json`` snapshot of everything the pages were rendered from. Plots are
referenced relatively (``../plots/...``, ``../images/...``), so the ``html/``
folder must travel together with the rest of the project directory.

The context also carries the general comments of the reduction
(:func:`vlbipy.comments.build_comments`): the Diagnostics page lists the antenna and pipeline comments, the
Calibration and Final-results pages open with the boxes of theirs, and ``build_dashboard`` rewrites
``<work_dir>/summary.md`` with the same list on top.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import date, datetime, timezone
from html import escape
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.time import Time
from loguru import logger

# The thresholds shared with the general comments are defined once, in vlbipy.comments.
from .comments import (FRINGE_DETECTION_SNR, GAIN_BAD_DEVIATION, GAIN_DECIMALS, GAIN_WARN_DEVIATION,
                       NO_DATA_FLAGGED_FRACTION, TENTATIVE_DETECTION_SIGMA, build_comments, group_comments,
                       join_names, load_run_warnings)
from .diagnostics import sexagesimal
from .solvers.phase_centres import load_record as load_phase_centres

#: (file stem, tab title) in display order. ``index`` is the overview.
PAGES: list[tuple[str, str]] = [("index", "Overview"), ("diagnostics", "Diagnostics"),
                                ("calibration", "Calibration"), ("final_data", "Final results")]

#: Fringe-SNR thresholds for the per-antenna chips in the scan table: (upper bound, css class).
SNR_CHIP_CLASSES: list[tuple[float, str]] = [(FRINGE_DETECTION_SNR, "snr-bad"), (6.0, "snr-low"), (10.0, "snr-mid"),
                                             (math.inf, "snr-good")]

#: Cells of the scan overview grid coloured by fringe SNR: (upper bound, css class).
SCAN_CELL_CLASSES: list[tuple[float, str]] = [(FRINGE_DETECTION_SNR, "sg-bad"), (10.0, "sg-mid"), (math.inf, "sg-good")]
#: Cells of the scan overview grid without an SNR: state -> (css class, tooltip text). An antenna that is not in the
#: scan, or has no data in it, leaves its cell empty; a missing fringe solution counts as no detection.
SCAN_CELL_STATES: dict[str, tuple[str, str]] = {
    "absent": ("sg-empty", "not in this scan"),
    "nodata": ("sg-empty", "no data (fully flagged)"),
    "refant": ("sg-ref", "reference antenna of the fringe search (no SNR of its own)"),
    "nofringe": ("sg-bad", "no fringe solution"),
    "unsurveyed": ("sg-data", "data, no fringe search on this scan"),
}

#: Peak-to-noise ratio in the search map from which a source counts as detected; from ``TENTATIVE_DETECTION_SIGMA``
#: up to it, it is a tentative weak detection.
SOURCE_DETECTION_SIGMA = 8.0

#: Display names of the source roles (``SourceType`` values), used as card titles.
ROLE_TITLES: dict[str, str] = {"target": "Target", "phasecal": "Phase calibrator", "fringefinder": "Fringe finder",
                               "checksource": "Check source", "polcal": "Polarization calibrator",
                               "ampcal": "Amplitude calibrator", "other": "Source"}

#: Amplitude-correction cells: (largest ``|gain - 1|`` of the class, css class). ``gain-none`` (no
#: solution) is assigned by :func:`gain_class` and is deliberately absent from this list. The bounds
#: (and ``GAIN_DECIMALS``, the decimals a correction is shown and judged with) come from
#: :mod:`vlbipy.comments`, so the table and the general comments call the same corrections large.
GAIN_CELL_CLASSES: list[tuple[float, str]] = [(GAIN_WARN_DEVIATION, "gain-good"), (GAIN_BAD_DEVIATION, "gain-warn"),
                                              (math.inf, "gain-bad")]

#: Chip class of a general comment per severity (see :mod:`vlbipy.comments`).
COMMENT_CHIP_CLASSES: dict[str, str] = {"problem": "crit", "warning": "warn", "note": "mut"}

#: Diagnostics sub-tabs: glob patterns relative to <work_dir>/plots.
#: ``<code>.raw_ant<ANT>.<kind>.png`` (one figure per antenna, a panel per scan); ``..._scan<N>...`` from older runs.
AUTOCORR_PATTERNS: list[str] = ["raw/*_ant*.autocorr.png", "raw/*_scan*.autocorr.png"]
CROSSCORR_PATTERNS: list[str] = ["raw/*_ant*.spectrum.png", "raw/*_scan*.spectrum.png"]
#: ``<code>.raw.time_evolution.ref<ANT>.spw<N>.png``: one figure per reference antenna and subband.
TIME_EVOLUTION_PATTERNS: list[str] = ["raw/*.time_evolution.*.png"]

#: Title of the calibration group of the fringe-SNR matrices, which are shown in one sub-tab per source.
SNR_SURVEY_TITLE = "Fringe-SNR survey"
#: Title of the calibration group of the SBD-stage data, shown as before/after pairs per stage.
SBD_DATA_TITLE = "SBD selected-scan data"
#: ``<code>.sbd_<when>_stage<N>_scan<S>.timeseries.png`` (``CalibrateNamespace.plot_sbd_stages``), per moment.
SBD_DATA_PATTERNS: dict[str, list[str]] = {"before": ["raw/*.sbd_before_stage*_scan*.timeseries.png"],
                                           "after": ["calibrated/*.sbd_after_stage*_scan*.timeseries.png"]}
#: The same figures as older runs named them (``sbd``/``sbd2`` stage plots, raw or calibrated).
SBD_DATA_LEGACY_PATTERNS: list[str] = ["calibrated/*.sbd_stage*_scan*.timeseries.png",
                                       "raw/*.sbd_stage*_scan*.timeseries.png"]

CALIBRATOR_PLOTS_TITLE = "Calibrator amplitude and phase"

#: Calibration-table plot groups: (title, blurb, glob patterns relative to <work_dir>/plots).
CALIBRATION_GROUPS: list[tuple[str, str, list[str]]] = [
    ("Gain curves", "Gain curve per antenna divided by its DPFU (or by its peak when the DPFU is not on record), "
     "against elevation; the shaded band marks the elevations observed.", ["caltables/*gcal*.png"]),
    ("System temperature", "Tsys vs time per antenna (one colour per polarization).", ["caltables/*tsys*.png"]),
    ("Bandpass", "Amplitude and phase vs frequency per antenna.", ["caltables/*.bpass*.png"]),
    (SBD_DATA_TITLE, "Amplitude and phase versus time on the scan of every SBD stage, one baseline to that stage's "
     "reference antenna per panel: the raw data before the calibration (left) and the calibrated data after it "
     "(right).", SBD_DATA_PATTERNS["before"] + SBD_DATA_PATTERNS["after"]),
    ("Single-band delay (SBD)", "Instrumental phase and delay solutions versus frequency/subband (the rates are not "
     "fitted).", ["caltables/*.sbd.*.png", "caltables/*.sbd2.*.png"]),
    ("Multi-band delay (MBD)",
     "Global fringe-fit delay/phase/rate solutions, as solved and after the time smoothing that is "
     "what actually gets applied (<code>_smooth</code>).",
     ["caltables/*.mbd.*.png", "caltables/*.mbd2.*.png",
      "caltables/*.mbd_smooth.*.png", "caltables/*.mbd2_smooth.*.png"]),
    ("Scalar bandpass", "One amplitude level per antenna, subband and polarization for the whole observation (solved "
     "on every scan of the phase-reference sources together), against frequency.", ["caltables/*scalar_bp*amp*.png"]),
    (SNR_SURVEY_TITLE, "Scan x antenna fringe SNR, one sub-tab per source: only the scans of that source, one after "
     "the other, on a colour scale shared by all the sources; red marks SNR below 3 (no detection).",
     ["raw/*snr_matrix*.png"]),
    (CALIBRATOR_PLOTS_TITLE, "Calibrated amplitude and phase versus frequency and time for every fringe finder, phase calibrator and check source.",
     ["calibrated/*.calibrated_*.spectrum.png", "calibrated/*.calibrated_*.timeseries.png"]),
    ("Subband phase jumps", "Phase of every subband relative to the first, per calibrator scan and baseline to the reference antenna.",
     ["calibrated/*subband_phases*.png"]),
]

#: Final-data plot groups: (title, blurb, glob patterns, fallback patterns).
FINAL_GROUPS: list[tuple[str, str, list[str], list[str]]] = [
    ("UV coverage", "uv-plane sampling per source.", ["raw/*uv_coverage*.png"], []),
    ("Amplitude/phase vs uv distance", "Calibrated visibilities vs baseline length; the source model, averaged "
     "like the data, is the grey dashed line (its phases the grey points).",
     ["calibrated/*.final.radplot.*.png"], ["calibrated/*.calibrated.radplot.*.png"]),
    ("Calibrated spectrum", "Amplitude and phase vs frequency on baselines to the reference antenna; the grey dashed "
     "line is what the source model predicts for the same average.",
     ["calibrated/*final_*.spectrum.png"], ["calibrated/*.calibrated.spectrum.png"]),
    ("Light curve per baseline", "Amplitude and phase vs time per baseline; the grey dashed line is what the source "
     "model predicts for the same average.",
     ["calibrated/*final_*.timeseries.png"], ["calibrated/*calibrated_*.timeseries.png"]),
    ("Total-amplitude light curve", "Coherent sum of all baselines at several time averagings.",
     ["calibrated/*lightcurve*.png"], []),
]


# -- helpers -----------------------------------------------------------------------------------

def mjd_seconds_to_utc(seconds: float) -> str:
    """Format an MJD expressed in seconds as ``YYYY-MM-DD HH:MM:SS`` UTC.

    Returns an empty string for missing/implausible values (0, None, or anything
    before 1970 — a sentinel zero otherwise formats as 1858).
    """
    if not seconds or seconds / 86400.0 < 40587:
        return ""
    return Time(seconds / 86400.0, format="mjd").strftime("%Y-%m-%d %H:%M:%S")


def _time_of_day_utc(seconds: float, start_seconds: float | None = None) -> str:
    """Format an MJD-in-seconds as ``HH:MM``, suffixed ``(+N d)`` when it falls N days
    after the day of ``start_seconds`` (i.e. an end time past midnight)."""
    if not seconds or seconds / 86400.0 < 40587:
        return ""
    time = Time(seconds / 86400.0, format="mjd")
    label = time.strftime("%H:%M")
    if start_seconds and start_seconds / 86400.0 >= 40587:
        days = int(seconds // 86400.0 - start_seconds // 86400.0)
        if days > 0:
            label += f" (+{days} d)"
    return label


def snr_class(snr: Optional[float]) -> str:
    """CSS class of an antenna chip for a fringe SNR (``snr-none`` when unknown)."""
    if snr is None or (isinstance(snr, float) and math.isnan(snr)):
        return "snr-none"
    return next(cls for bound, cls in SNR_CHIP_CLASSES if snr < bound)


def gain_class(gain: Optional[float]) -> str:
    """CSS class of an amplitude-correction cell.

    The class follows the value as it is displayed (rounded to :data:`GAIN_DECIMALS`), so a cell that
    reads ``1.10`` is never coloured as "more than 10% off".

    Parameters
    ----------
    gain : float or None
        Amplitude factor applied to the visibilities (1.0 = unchanged); None/NaN = no solution.

    Returns
    -------
    str
        ``gain-none`` without a solution, else the first class of :data:`GAIN_CELL_CLASSES` whose bound
        ``|gain - 1|`` does not exceed.
    """
    value = _finite_or_none(gain)
    if value is None:
        return "gain-none"
    deviation = abs(round(value, GAIN_DECIMALS) - 1.0)
    # The tolerance absorbs the binary representation of the bounds (abs(1.1 - 1.0) > 0.1 in floats).
    return next(cls for bound, cls in GAIN_CELL_CLASSES if deviation <= bound + 1e-9)


def human_size(n_bytes: Optional[int]) -> str:
    """Format a byte count as ``KiB``/``MiB``/``GiB`` (empty string when unknown).

    Parameters
    ----------
    n_bytes : int or None
        Size in bytes; None/negative (a directory, or a missing file) gives "".

    Returns
    -------
    str
        e.g. ``"43.3 MiB"``, ``"1.21 GiB"``, or ``""``.
    """
    if n_bytes is None or n_bytes < 0:
        return ""
    for unit, scale in (("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if n_bytes >= scale:
            return f"{n_bytes / scale:.2f} {unit}" if n_bytes / scale < 10 else f"{n_bytes / scale:.1f} {unit}"
    return f"{n_bytes} B"


_MONTH_NAMES = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def format_obs_date(value) -> str:
    """Format an observing date as ``DD Mmm YYYY`` from a date, datetime or string.

    Accepts ``datetime.date``/``.datetime`` objects, ISO strings and other
    formats that :class:`~astropy.time.Time` can parse. Returns an empty string
    for missing/empty input and falls back to the original string when parsing
    fails.
    """
    if not value:
        return ""
    d: Optional[date] = None
    if isinstance(value, date):
        d = value.date() if isinstance(value, datetime) else value
    elif isinstance(value, str):
        value = value.strip()
        if not value:
            return ""
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            d = date.fromisoformat(value)
        else:
            try:
                parsed = Time(value).to_datetime()
                d = parsed.date()
            except Exception:
                return value
    if d is None:
        try:
            d = date.fromisoformat(str(value))
        except Exception:
            return str(value)
    return f"{d.day:02d} {_MONTH_NAMES[d.month]} {d.year}"


def relative_href(target: Path, html_dir: Path) -> str:
    """Relative URL from ``html_dir`` to ``target`` with forward slashes."""
    import os
    return os.path.relpath(target, html_dir).replace("\\", "/")


def find_plots(plot_root: Path, patterns: list[str]) -> list[Path]:
    """Sorted unique files under ``plot_root`` matching any of the glob ``patterns``."""
    found: dict[str, Path] = {}
    for pattern in patterns:
        for path in plot_root.glob(pattern):
            found.setdefault(str(path), path)
    def plot_order(value: str) -> tuple:
        """Natural report order, with fringe parameters phase, delay, rate."""
        name = Path(value).name.lower()
        parameter = next((index for index, tag in enumerate((".phase.", ".delay.", ".rate."))
                          if tag in name), 99)
        return (re.sub(r"\.(phase|delay|rate)\.", ".parameter.", value), parameter, value)

    return [found[k] for k in sorted(found, key=plot_order)]


def human_title(path: Path, project_code: str) -> str:
    """Readable figure title from a plot file name."""
    stem = re.sub(r"\.png$", "", path.name)
    stem = re.sub(rf"^{re.escape(project_code)}[._]?", "", stem) if project_code else stem
    return stem.replace("_", " ").replace(".", " / ").strip() or path.name


def scan_number_from_name(path: Path) -> Optional[int]:
    """Scan number encoded as ``_scan<N>`` in a plot file name (None when absent)."""
    match = re.search(r"_scan(\d+)\.", path.name)
    return int(match.group(1)) if match else None


def antenna_figure_key(path: Path) -> Optional[str]:
    """Antenna of a per-antenna diagnostic figure (:func:`vlbipy.plotting.antenna_scan_filename`), else None."""
    match = re.search(r"_ant([A-Za-z0-9_+-]+)\.(?:autocorr|spectrum)\.png$", path.name)
    return match.group(1) if match else None


def snr_matrix_key(path: Path) -> tuple[str, str]:
    """``(source, polarization)`` of an SNR-matrix file (:func:`vlbipy.plotting.snr_matrix_filename`).

    The source is ``""`` for the single all-source matrix of older runs (``<code>.snr_matrix.<pol>.png``).
    """
    tail = path.name.split(".snr_matrix.", 1)[-1].removesuffix(".png")
    source, _, polarization = tail.rpartition(".")
    return source, polarization


def time_evolution_key(path: Path) -> Optional[tuple[str, int]]:
    """Reference antenna and subband encoded as ``.time_evolution.ref<ANT>.spw<N>.png`` (None when absent)."""
    match = re.search(r"\.time_evolution\.ref([^.]+)\.spw(\d+)\.png$", path.name)
    return (match.group(1), int(match.group(2))) if match else None


# -- data collection ---------------------------------------------------------------------------

def _primary_observation(obs):
    """Return the single :class:`Observation` behind ``obs`` (a ``VLBIObs`` or an ``Observation``)."""
    if not hasattr(obs, "observations"):
        return obs
    primary = obs._primary
    return primary() if callable(primary) else primary


def geodetic_position(position) -> tuple[Optional[float], Optional[float]]:
    """``(latitude, longitude)`` in degrees (WGS84) of an ITRF position in metres; ``(None, None)`` when unknown."""
    try:
        x, y, z = (float(v) for v in position)
    except (TypeError, ValueError):
        return None, None
    if not all(math.isfinite(v) for v in (x, y, z)) or math.hypot(x, y, z) < 1e6:
        return None, None
    from astropy.coordinates import EarthLocation
    import astropy.units as u
    geodetic = EarthLocation.from_geocentric(x, y, z, unit=u.m).to_geodetic()
    return float(geodetic.lat.deg), float(geodetic.lon.deg)


def _source_rows(observation, metadata) -> list[dict]:
    """Source table rows: type, name, field id, coordinates and scan count."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    rows = []
    names = list(metadata.source_names) if metadata else []
    known = {s.name: s for s in observation.sources}
    for name in names + [n for n in known if n not in names]:
        source = known.get(name)
        coords = source.coordinates if source is not None and source.coordinates is not None else None
        if coords is None and metadata and name in metadata.source_coords:
            ra, dec = metadata.source_coords[name]
            coords = SkyCoord(ra * u.deg, dec * u.deg)
        rows.append({"name": name, "type": source.source_type.value if source else "other",
                     "id": metadata.source_ids.get(name, "") if metadata else "",
                     "ra": sexagesimal(coords.ra, unit=u.hourangle, sep=":", precision=4, pad=True) if coords else "",
                     "dec": sexagesimal(coords.dec, unit=u.deg, sep=":", precision=3, alwayssign=True, pad=True)
                     if coords else "",
                     "ra_deg": float(coords.ra.deg) if coords else None,
                     "dec_deg": float(coords.dec.deg) if coords else None,
                     "n_scans": sum(1 for s in metadata.scans if s.source == name) if metadata else 0})
    # The other phase centres of a pointing have a measurement set each, calibrated as their reference.
    by_name = {row["name"]: row for row in rows}
    for name, centre in load_phase_centres(observation.work_dir).items():
        reference = by_name.get(centre["reference"], {})
        coords = SkyCoord(centre["ra_deg"] * u.deg, centre["dec_deg"] * u.deg)
        row = {"name": name, "type": reference.get("type", "target"), "id": "",
               "ra": sexagesimal(coords.ra, unit=u.hourangle, sep=":", precision=4, pad=True),
               "dec": sexagesimal(coords.dec, unit=u.deg, sep=":", precision=3, alwayssign=True, pad=True),
               "ra_deg": centre["ra_deg"], "dec_deg": centre["dec_deg"], "n_scans": reference.get("n_scans", 0)}
        if name in by_name:
            by_name[name].update(row)
        else:
            rows.append(row)
    return rows


def antenna_scan_state(name: str, in_scan: bool, snr: Optional[float], scan_surveyed: bool,
                       refant_names, no_data_antennas) -> str:
    """Classify one (scan, antenna) cell of the scan table.

    Parameters
    ----------
    name : str
        Antenna code.
    in_scan : bool
        Whether the antenna appears in the scan's antenna list.
    snr : float or None
        Finite fringe SNR of this antenna in this scan, None when there is none.
    scan_surveyed : bool
        Whether the fringe-SNR survey covered this scan at all (at least one
        antenna of the scan came back with a finite SNR).
    refant_names : iterable of str
        Reference antenna(s) of the survey; their own solutions are sentinels,
        so they have no SNR of their own.
    no_data_antennas : iterable of str
        Antennas that recorded no usable data at all over the whole observation.

    Returns
    -------
    str
        One of ``"absent"``, ``"snr"``, ``"refant"``, ``"nodata"``,
        ``"nofringe"``, ``"unsurveyed"``.
    """
    if not in_scan:
        return "absent"
    # A finite value outranks "refant": with a comma-separated fallback reference
    # antenna, a secondary refant does have real SNR in the scans it did not reference.
    if snr is not None:
        return "snr"
    if name in refant_names:
        return "refant"
    if name in no_data_antennas:
        return "nodata"
    return "nofringe" if scan_surveyed else "unsurveyed"


def _scan_rows(metadata, source_roles: Optional[dict[str, str]] = None,
               refant_names: Optional[list[str]] = None,
               no_data_antennas: Optional[set[str]] = None) -> list[dict]:
    """Scan table rows with per-antenna fringe SNR and an explicit state per antenna.

    Each row carries a slot for every antenna present in the metadata so the
    rendered scan chips line up vertically even when an antenna is absent from a
    particular scan. ``antenna_snrs`` holds the finite SNR (None when there is
    none) and ``antenna_states`` says *why* there is none - see
    :func:`antenna_scan_state`.

    Parameters
    ----------
    metadata : ObsMetadata or None
        Source of antennas, scans and the fringe-SNR survey.
    source_roles : dict, optional
        ``{source: role}`` used to tag each scan row.
    refant_names : list of str, optional
        Reference antenna(s); defaults to the survey's own ``refant_names``.
    no_data_antennas : set of str, optional
        Antennas with no usable data at all (fully flagged or never observed).

    Returns
    -------
    list of dict
        One JSON-safe row per scan.
    """
    survey = metadata.snr_survey if metadata else None
    per_scan = survey.per_scan_antenna() if survey is not None and hasattr(survey, "per_scan_antenna") else {}
    all_antennas = list(metadata.antennas) if metadata else []
    roles = source_roles or {}
    references = list(refant_names) if refant_names is not None else list(getattr(survey, "refant_names", []) or [])
    dead = set(no_data_antennas or ())
    rows = []
    for scan in (metadata.scans if metadata else []):
        raw = per_scan.get(scan.scan_number, {})
        snrs = {name: _finite_or_none(raw.get(name)) for name in all_antennas}
        # The survey table is reloaded with field="", so scan_numbers covers the whole
        # observation: only a finite SNR proves the fringe fit actually ran on this scan.
        surveyed = any(value is not None for value in snrs.values())
        present = set(scan.antennas)
        states = {name: antenna_scan_state(name, name in present, snrs[name], surveyed, references, dead)
                  for name in all_antennas}
        rows.append({"number": scan.scan_number, "source": scan.source,
                     "role": roles.get(scan.source, "other"),
                     "start_utc": mjd_seconds_to_utc(scan.time_start), "duration_sec": round(scan.duration_sec),
                     "antennas": list(scan.antennas), "surveyed": surveyed,
                     "antenna_snrs": snrs, "antenna_states": states})
    return rows


def _finite_or_none(value) -> Optional[float]:
    """Return ``value`` as float when finite, otherwise None."""
    try:
        return float(value) if value is not None and math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def _download_entry(path: Path, work_dir: Path, label: str, kind: str) -> dict:
    """One per-source data product: label, paths (absolute + relative to ``work_dir``) and size."""
    import os
    is_dir = path.is_dir()
    size = None if is_dir else path.stat().st_size
    return {"kind": kind, "label": label, "path": str(path),
            "relpath": os.path.relpath(path, work_dir).replace("\\", "/"),
            "is_dir": is_dir, "size_bytes": size, "size_human": human_size(size)}


def _source_downloads(work_dir: Path, project_code: str, source_names: list[str]) -> dict[str, list[dict]]:
    """Per-source data products that exist on disk, keyed by source name.

    Looks for ``calibrated_data/<code>_<source>.uvfits``,
    ``calibrated_data/<code>_<source>.ms`` (a directory) and every
    ``images/<code>_<source>.robust*.fits``. Missing files are simply omitted, so
    a source with nothing on disk maps to an empty list.

    Parameters
    ----------
    work_dir : Path
        Project directory holding ``calibrated_data/`` and ``images/``.
    project_code : str
        Project code prefixing every product file name.
    source_names : list of str
        Sources to look for, in the order they should be displayed.

    Returns
    -------
    dict
        ``{source: [entry, ...]}`` with one :func:`_download_entry` per product.
    """
    data_dir, image_dir = Path(work_dir) / "calibrated_data", Path(work_dir) / "images"
    images = sorted(p.name for p in image_dir.iterdir()) if image_dir.is_dir() else []
    out: dict[str, list[dict]] = {}
    for name in source_names:
        entries = []
        uvfits, measurement_set = data_dir / f"{project_code}_{name}.uvfits", data_dir / f"{project_code}_{name}.ms"
        if uvfits.is_file():
            entries.append(_download_entry(uvfits, work_dir, "Calibrated UVFITS", "uvfits"))
        if measurement_set.is_dir():
            entries.append(_download_entry(measurement_set, work_dir, "Calibrated measurement set", "ms"))
        robusts = []
        for file_name in images:
            match = re.fullmatch(rf"{re.escape(project_code)}_{re.escape(name)}\.robust(-?\d+)\.fits", file_name)
            if match:
                robusts.append((int(match.group(1)), match.group(1), file_name))
        for _, robust, file_name in sorted(robusts):
            label = f"CLEAN image FITS (robust {robust})"
            entries.append(_download_entry(image_dir / file_name, work_dir, label, "fits"))
        out[name] = entries
    return out


def _read_json_object(path: Path) -> dict:
    """JSON object stored in ``path``; an empty dict when it is missing, unreadable or not an object."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("dashboard: could not read {} ({})", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def match_ifs_to_subbands(if_freqs_hz: list, channel_freqs: list, n_ifs: int, n_subbands: int) -> list[Optional[int]]:
    """Subband index behind every IF of a self-calibrated split (None where it cannot be told).

    The split measurement set does not have to hold every subband of the observation, so IF ``k`` is not
    necessarily subband ``k``. When the IF frequencies and the channel frequencies of the metadata are both
    known, an IF is the subband whose channel range contains its frequency (the nearest centre when several
    do; a subband is used once). Without frequencies, or when not one IF falls in a subband, the position is
    used - which is only safe when the split kept every subband (``n_ifs == n_subbands``).

    Parameters
    ----------
    if_freqs_hz : list of float
        Frequency (Hz) of every IF as the gain record reports it; may be empty.
    channel_freqs : list of list of float
        Channel frequencies (Hz) per subband from the metadata; may be empty.
    n_ifs : int
        Number of IFs in the gain record.
    n_subbands : int
        Number of subbands of the observation.

    Returns
    -------
    list of int or None
        One entry per IF.
    """
    bands = []
    for index, channels in enumerate(channel_freqs or []):
        values = [float(f) for f in channels]
        if values:
            step = abs(values[1] - values[0]) if len(values) > 1 else 0.0
            bands.append((index, min(values) - 0.5 * step, max(values) + 0.5 * step, sum(values) / len(values)))
    freqs = [_finite_or_none(f) for f in (if_freqs_hz or [])]
    if bands and len(freqs) == n_ifs and all(f is not None for f in freqs):
        matched: list[Optional[int]] = []
        for freq in freqs:
            inside = [(abs(freq - centre), index) for index, low, high, centre in bands
                      if low <= freq <= high and index not in matched]
            matched.append(min(inside)[1] if inside else None)
        if any(subband is not None for subband in matched):
            return matched
    return list(range(n_ifs)) if n_ifs == n_subbands else [None] * n_ifs


def read_gain_record(selfcal_dir: Path, project_code: str, source: str) -> dict:
    """Amplitude corrections of one self-calibrated source as difmapy left them on disk.

    ``<code>.<source>.gains.json`` (``difmap.write_gain_record``) holds the factors that were applied. Runs
    made before that file existed only have the Bayesian report ``<code>.<source>.amp.json``, whose
    ``corrections_per_if`` are the same numbers. The report is read whenever it exists, because only it says
    which station and IF had a solution at all: the gain record stores 1.0 for "no correction" and for
    "no solution" alike.

    Parameters
    ----------
    selfcal_dir : Path
        ``<work_dir>/selfcal``.
    project_code : str
        Project code prefixing the file names.
    source : str
        Source name.

    Returns
    -------
    dict
        Empty when neither file holds per-IF factors. Otherwise ``file`` (name of the file the factors come
        from), ``if_freqs_hz``, ``gain_per_if`` (station -> list over IFs), ``sigma`` and ``p_correction``
        (station -> float or None), ``stations`` (station -> its entry of the report; empty without a
        report), ``findings`` (sentences of the report) and ``applied`` (bool, None when unknown).
    """
    stem = f"{project_code}.{source}"
    gains = _read_json_object(selfcal_dir / f"{stem}.gains.json")
    report = _read_json_object(selfcal_dir / f"{stem}.amp.json")
    from_gains = isinstance(gains.get("gain_per_if"), dict) and bool(gains["gain_per_if"])
    per_if = gains["gain_per_if"] if from_gains else report.get("corrections_per_if")
    if not isinstance(per_if, dict) or not per_if:
        return {}
    listed = report.get("stations") if isinstance(report.get("stations"), list) else []
    stations = {str(s["station"]): s for s in listed if isinstance(s, dict) and s.get("station")}
    uncertainty = {}
    for key in ("sigma", "p_correction"):
        values = gains.get(key) if from_gains and isinstance(gains.get(key), dict) else None
        values = values if values is not None else {name: s.get(key) for name, s in stations.items()}
        uncertainty[key] = {str(name): _finite_or_none(value) for name, value in values.items()}
    if_freqs = (gains.get("if_freqs_hz") if from_gains else None) or report.get("if_freqs_hz") or []
    applied = report.get("applied")
    return {"file": f"{stem}.{'gains' if from_gains else 'amp'}.json",
            "if_freqs_hz": [_finite_or_none(f) for f in if_freqs] if isinstance(if_freqs, list) else [],
            "gain_per_if": {str(name): list(values) for name, values in per_if.items() if isinstance(values, list)},
            "sigma": uncertainty["sigma"], "p_correction": uncertainty["p_correction"], "stations": stations,
            "findings": [str(f) for f in report.get("findings") or []],
            "applied": applied if isinstance(applied, bool) else None}


def _report_has_solution(station: Optional[dict], index: int) -> Optional[bool]:
    """Whether the Bayesian report solved IF ``index`` (0-based) of a station; None when it does not say.

    ``station`` is the station's entry of the report (None when there is no report): ``has_data`` false
    means no solution anywhere, and an IF whose ``per_if`` entry has a null ``correction`` has none.
    """
    if not station:
        return None
    if station.get("has_data") is False:
        return False
    per_if = station.get("per_if") if isinstance(station.get("per_if"), list) else []
    # Entries carry their 1-based IF number; fall back to the list position when they do not.
    by_index = {(int(entry["if"]) - 1 if isinstance(entry.get("if"), int) else position): entry
                for position, entry in enumerate(per_if) if isinstance(entry, dict)}
    if index not in by_index:
        return None
    return _finite_or_none(by_index[index].get("correction")) is not None


def _metadata_has_solution(antenna: Optional[dict], subband: Optional[int]) -> bool:
    """Whether the metadata allow a solution: the antenna observed and, when known, recorded the subband.

    ``antenna`` is its entry of the context ``antennas`` list (None = unknown station, which is not held
    against it); an empty ``subbands`` list means the participation was never determined.
    """
    if antenna is None:
        return True
    if not antenna.get("observed", True):
        return False
    recorded = antenna.get("subbands") or []
    return subband is None or not recorded or subband in recorded


def station_gains(name: str, record: dict, antenna: Optional[dict],
                  subbands: list[Optional[int]]) -> list[Optional[float]]:
    """Applied amplitude factor of one station per IF, None where it has no solution.

    A gain record stores 1.0 both for "no correction needed" and for "no solution", so a solved IF is told
    from an unsolved one with what else is known. The Bayesian report decides when it has the station
    (:func:`_report_has_solution`). Without it, a station the gain record gives no uncertainty for has no
    solution at all, and the metadata decide the rest (:func:`_metadata_has_solution`).

    Parameters
    ----------
    name : str
        Station code.
    record : dict
        Result of :func:`read_gain_record`.
    antenna : dict or None
        The station's entry of the context ``antennas`` list (``observed``, ``subbands``); None when unknown.
    subbands : list of int or None
        Subband index behind every IF (:func:`match_ifs_to_subbands`); its length is the number of IFs.

    Returns
    -------
    list of float or None
        One value per IF.
    """
    raw = record["gain_per_if"].get(name)
    if raw is None:
        return [None] * len(subbands)
    values = [_finite_or_none(value) for value in raw][:len(subbands)]
    values += [None] * (len(subbands) - len(values))
    station = record["stations"].get(name)
    sigma = record["sigma"]
    unsolved_station = station is None and bool(sigma) and sigma.get(name) is None
    gains = []
    for index, value in enumerate(values):
        solved = _report_has_solution(station, index)
        if solved is None:
            solved = not unsolved_station and _metadata_has_solution(antenna, subbands[index])
        gains.append(value if solved else None)
    return gains


def gain_correction_entry(record: dict, source: dict, antennas: list[dict], channel_freqs: list,
                          n_subbands: int) -> dict:
    """Amplitude-correction table of one source: applied factor per antenna and subband.

    Rows are the antennas of the observation in metadata order (then any station only the record knows).
    Columns are the IFs of the self-calibrated split, each labelled with the subband it is. The median of an
    antenna is taken over the subbands it has a solution in.

    Parameters
    ----------
    record : dict
        Result of :func:`read_gain_record` (not empty).
    source : dict
        Source row of the context (``name``, ``type``).
    antennas : list of dict
        Context ``antennas`` list (``name``, ``observed``, ``subbands``).
    channel_freqs : list of list of float
        Channel frequencies (Hz) per subband from the metadata, used to match IFs to subbands.
    n_subbands : int
        Number of subbands of the observation.

    Returns
    -------
    dict
        JSON-safe entry of ``ctx["gain_corrections"]``: ``source``, ``role``, ``file`` (relative to the work
        directory), ``applied`` (bool, None when unknown), ``antennas``, ``subbands`` (subband index per
        column, None when unknown), ``subband_labels``, ``if_freqs_hz``, ``gain_per_if`` and ``gain_median``
        (None = no solution), ``sigma``, ``p_correction``, ``has_data`` and ``naive_gscale`` (per antenna),
        and ``findings`` (sentences of the Bayesian report).
    """
    per_if = record["gain_per_if"]
    n_ifs = max((len(values) for values in per_if.values()), default=0)
    subbands = match_ifs_to_subbands(record["if_freqs_hz"], channel_freqs, n_ifs, n_subbands)
    known = {a["name"]: a for a in antennas}
    names = list(known) + [name for name in per_if if name not in known]
    gains = {name: station_gains(name, record, known.get(name), subbands) for name in names}
    solved = {name: [g for g in gains[name] if g is not None] for name in names}
    stations = record["stations"]
    return {"source": source["name"], "role": source.get("type", "other"), "file": f"selfcal/{record['file']}",
            "applied": record["applied"], "antennas": names, "subbands": subbands,
            "subband_labels": [f"SB {s}" if s is not None else f"IF {i + 1}" for i, s in enumerate(subbands)],
            "if_freqs_hz": (list(record["if_freqs_hz"]) + [None] * n_ifs)[:n_ifs],
            "gain_per_if": gains,
            "gain_median": {name: float(statistics.median(solved[name])) if solved[name] else None for name in names},
            "sigma": {name: record["sigma"].get(name) for name in names},
            "p_correction": {name: record["p_correction"].get(name) for name in names},
            "has_data": {name: bool(solved[name]) for name in names},
            "naive_gscale": {name: _finite_or_none((stations.get(name) or {}).get("naive_gscale")) for name in names},
            "findings": list(record["findings"])}


def _gain_corrections(work_dir: Path, project_code: str, sources: list[dict], antennas: list[dict],
                      channel_freqs: list, n_subbands: int) -> list[dict]:
    """Amplitude corrections of the difmapy self-calibration found under ``<work_dir>/selfcal``.

    Parameters
    ----------
    work_dir : Path
        Project directory.
    project_code : str
        Project code prefixing the self-calibration file names.
    sources : list of dict
        Context source rows; they set the order of the result.
    antennas : list of dict
        Context ``antennas`` list.
    channel_freqs : list of list of float
        Channel frequencies (Hz) per subband from the metadata.
    n_subbands : int
        Number of subbands of the observation.

    Returns
    -------
    list of dict
        One :func:`gain_correction_entry` per source that has a gain record or a Bayesian report; a source
        without either, or whose files cannot be used, is left out.
    """
    selfcal_dir = Path(work_dir) / "selfcal"
    if not selfcal_dir.is_dir():
        return []
    entries = []
    for source in sources:
        try:
            record = read_gain_record(selfcal_dir, project_code, source["name"])
            if record:
                entries.append(gain_correction_entry(record, source, antennas, channel_freqs, n_subbands))
        except Exception as exc:  # noqa: BLE001 - a malformed report must not cost the whole dashboard
            logger.warning("dashboard: amplitude corrections of {} not read ({})", source["name"], exc)
    return entries


#: Self-calibration tables whose amplitude reaches every field they are applied to. The time-dependent curves
#: (``selfampt_``) are normalised to a median of one and stay on their own source; the phase tables carry none.
SELFCAL_AMPLITUDE_PREFIXES = ("selfamp_", "selfcal_")


def _amplitude_table_factors(path) -> dict[str, dict[tuple[int, int], float]]:
    """Visibility amplitude factor ``1/|g|`` of a G Jones table, per antenna and ``(subband, hand)``.

    The median over the table's solution times; flagged or zero gains are left out. Empty when the table
    cannot be read.
    """
    try:
        from .solvers.msio import open_table
        with open_table(path) as main:
            cparam, flag = main.getcol("CPARAM"), main.getcol("FLAG")
            antenna, spw = main.getcol("ANTENNA1"), main.getcol("SPECTRAL_WINDOW_ID")
        with open_table(Path(path) / "ANTENNA") as subtable:
            names = [str(n) for n in subtable.getcol("NAME")]
    except Exception as exc:  # noqa: BLE001 - the total just goes without this factor
        logger.debug("dashboard: could not read {} ({})", path, exc)
        return {}
    values: dict[tuple[str, int, int], list[float]] = {}
    for row in range(len(antenna)):
        for hand in range(cparam.shape[2]):
            gains = np.abs(cparam[row, :, hand])
            good = ~flag[row, :, hand] & (gains > 0)
            if good.any() and 0 <= int(antenna[row]) < len(names):
                values.setdefault((names[int(antenna[row])], int(spw[row]), hand), []).append(
                    float(np.median(gains[good])))
    out: dict[str, dict[tuple[int, int], float]] = {}
    for (name, subband, hand), gains in values.items():
        out.setdefault(name, {})[(subband, hand)] = 1.0 / float(np.median(gains))
    return out


def gain_total_entry(tables: list[dict], entries: list[dict], fields: list[str], antennas: list[dict],
                     channel_freqs: list, hands: list[str], scalar: Optional[dict] = None) -> Optional[dict]:
    """Total amplitude correction the calibration applies to ``fields`` beyond the a-priori calibration.

    The product, per antenna, subband and hand, of the scalar bandpass (``scalar``: :func:`_amplitude_table_factors`
    of it, per hand and subband) and of the amplitude of every self-calibration table of the chain that is applied to
    ``fields[0]`` - the fringe finders' (every field), then the phase-reference source's (itself and the fields it
    calibrates). A self-calibration table with no solution for an antenna and subband contributes nothing there,
    as on apply.

    Parameters
    ----------
    tables : list of dict
        The apply chain (``CalTable.to_dict()``), in order.
    entries : list of dict
        ``ctx["gain_corrections"]`` (:func:`gain_correction_entry`): the factors of each self-calibrated source.
    fields : list of str
        Fields with this same chain; the first decides which tables apply.
    antennas : list of dict
        Context ``antennas`` list (``name``, ``observed``, ``subbands``).
    channel_freqs : list of list of float
        Channel frequencies (Hz) per subband.
    hands : list of str
        Parallel hands in table order (``["R", "L"]``).
    scalar : dict, optional
        Scalar-bandpass factors.

    Returns
    -------
    dict or None
        An entry shaped like :func:`gain_correction_entry` (``role`` "total", a column per subband and hand) plus
        ``factors`` (the tables multiplied, in chain order) and ``fields``; None when nothing applies.
    """
    by_source = {str(e.get("source")): e for e in entries}
    field = fields[0]
    used = []
    for table in tables:
        cal_type = str(table.get("cal_type", ""))
        apply_to = {f for f in str(table.get("apply_to") or "").split(",") if f}
        if apply_to and field not in apply_to:
            continue
        if cal_type == "scalar_bp" and scalar:
            used.append((cal_type, None))
            continue
        prefix = next((p for p in SELFCAL_AMPLITUDE_PREFIXES if cal_type.startswith(p)), None)
        if prefix and cal_type[len(prefix):] in by_source:
            used.append((cal_type, by_source[cal_type[len(prefix):]]))
    if not any(entry is not None for _, entry in used):
        return None
    n_subbands = len(channel_freqs) or max((len(e.get("subbands") or []) for _, e in used if e), default=0)
    hands = list(hands) or ["R", "L"]
    columns = [(subband, hand) for subband in range(n_subbands) for hand in range(len(hands))]
    known = {a["name"]: a for a in antennas}
    names = list(known) + sorted({n for _, e in used if e for n in e.get("antennas") or []} - set(known))
    gains: dict[str, list[Optional[float]]] = {}
    for name in names:
        row = []
        for subband, hand in columns:
            if not _metadata_has_solution(known.get(name), subband):
                row.append(None)
                continue
            factor, solved = 1.0, False
            for cal_type, entry in used:
                if entry is None:
                    value = (scalar.get(name) or {}).get((subband, hand))
                else:
                    position = {sb: i for i, sb in enumerate(entry.get("subbands") or []) if sb is not None}
                    per_if = (entry.get("gain_per_if") or {}).get(name) or []
                    index = position.get(subband)
                    value = per_if[index] if index is not None and index < len(per_if) else None
                value = _finite_or_none(value)
                if value is not None:
                    factor *= value
                    solved = True
            row.append(factor if solved else None)
        gains[name] = row
    solved = {name: [g for g in gains[name] if g is not None] for name in names}
    centres = [float(np.mean(freqs)) if len(freqs) else None for freqs in channel_freqs] or [None] * n_subbands
    return {"source": "Total", "role": "total", "fields": list(fields), "factors": [c for c, _ in used],
            "file": "", "applied": True, "antennas": names, "subbands": [s for s, _ in columns],
            "subband_labels": [f"SB {s} {hands[h]}" for s, h in columns],
            "if_freqs_hz": [centres[s] if s < len(centres) else None for s, _ in columns],
            "gain_per_if": gains,
            "gain_median": {name: float(statistics.median(solved[name])) if solved[name] else None for name in names},
            "findings": []}


def _gain_totals(observation, tables: list[dict], entries: list[dict], antennas: list[dict], channel_freqs: list,
                 polarizations: list[str]) -> list[dict]:
    """:func:`gain_total_entry` for the phase-reference source and the fields it calibrates (one per chain)."""
    if not entries:
        return []
    try:
        plan = observation.phaseref_plan()
        fields = list(dict.fromkeys(list(plan.references) + list(plan.receivers)))
    except Exception:  # noqa: BLE001 - an observation without a plan: its targets
        fields = []
    finders = {s.name for s in observation.sources.fringe_finders}
    fields = [f for f in fields if f not in finders] or [s.name for s in observation.sources.targets]
    products = [{"5": "RR", "8": "LL", "9": "XX", "12": "YY"}.get(str(getattr(p, "name", p)), str(getattr(p, "name", p)))
                for p in polarizations or []]
    hands = [p[0] for p in products if len(p) == 2 and p[0] == p[1]]
    scalar_tables = [t for t in tables if t.get("cal_type") == "scalar_bp" and t.get("path")]
    scalar = _amplitude_table_factors(scalar_tables[-1]["path"]) if scalar_tables else {}
    groups: dict[tuple, list[str]] = {}
    for field in fields:
        # Fields multiplied by the same amplitude tables share one total (the phase-reference source's own time
        # curve or phase table does not count).
        chain = tuple(t["cal_type"] for t in tables if (not t.get("apply_to") or field in str(t["apply_to"]).split(","))
                      and (t["cal_type"] == "scalar_bp" or str(t["cal_type"]).startswith(SELFCAL_AMPLITUDE_PREFIXES)))
        groups.setdefault(chain, []).append(field)
    out = []
    for group in groups.values():
        try:
            entry = gain_total_entry(tables, entries, group, antennas, channel_freqs, hands, scalar)
        except Exception as exc:  # noqa: BLE001 - the per-source tables still render
            logger.warning("dashboard: total amplitude correction of {} not computed ({})", ", ".join(group), exc)
            entry = None
        if entry:
            out.append(entry)
    return out


def _calibration_selection(observation, scans: list[dict]) -> list[dict]:
    """Stages of the instrumental (single-band delay) selection, each with the source of its scan.

    Parameters
    ----------
    observation : Observation
        Its ``cal_stages`` (read back from ``.cal_selection.json``) are the stage plan. A selection saved
        before stages existed is only usable when it holds a single scan: with several scans it does not
        say which antenna was solved on which.
    scans : list of dict
        Context scan rows (``number``, ``source``).

    Returns
    -------
    list of dict
        ``{"scan", "source", "refant", "antennas"}`` per stage, in solving order; empty when undecided.
    """
    source_of = {scan["number"]: scan["source"] for scan in scans}
    stages = list(getattr(observation, "cal_stages", None) or [])
    selection = getattr(observation, "cal_selection", None)
    if not stages and selection and len(selection[1]) == 1:
        stages = [{"scan": selection[1][0], "antennas": list(selection[0]), "refant": ""}]
    selected = []
    for stage in stages:
        number = _finite_or_none(stage.get("scan"))
        if number is None:
            continue
        selected.append({"scan": int(number), "source": source_of.get(int(number), ""),
                         "refant": str(stage.get("refant") or ""),
                         "antennas": [str(name) for name in stage.get("antennas") or []]})
    return selected


def _polarization_snr(survey, metadata) -> dict:
    """Detections per antenna and parallel hand in the fringe-SNR survey.

    A value counts as a detection when it is finite and at least ``FRINGE_DETECTION_SNR``. Only surveyed
    scans (some antenna has a finite SNR) the antenna took part in are counted.

    Parameters
    ----------
    survey : ScanSNRSurvey or None
        The survey of the observation.
    metadata : ObsMetadata or None
        Its scan list says which antennas were in each scan.

    Returns
    -------
    dict
        ``{"hands": [...], "antennas": {name: {"scans": int, "detected": {hand: int},
        "median": {hand: float or None}}}}``; empty lists/dicts without a survey.
    """
    if survey is None or metadata is None or not getattr(survey, "snr", None):
        return {"hands": [], "antennas": {}}
    hands = list(survey.polarizations)
    present = {int(scan.scan_number): set(scan.antennas) for scan in metadata.scans}
    surveyed = [row for row in range(len(survey.scan_numbers))
                if any(_finite_or_none(value) is not None for hand in hands for value in survey.snr[hand][row])]
    antennas = {}
    for column, name in enumerate(survey.antennas):
        own = [row for row in surveyed if name in present.get(int(survey.scan_numbers[row]), ())]
        detected, median = {}, {}
        for hand in hands:
            values = [_finite_or_none(survey.snr[hand][row][column]) for row in own]
            values = [value for value in values if value is not None and value >= FRINGE_DETECTION_SNR]
            detected[hand] = len(values)
            median[hand] = float(statistics.median(values)) if values else None
        antennas[name] = {"scans": len(own), "detected": detected, "median": median}
    return {"hands": hands, "antennas": antennas}


def _step_statuses(observation) -> dict:
    """Recorded pipeline steps as ``{step: {"status": str, "error": str}}`` (``error`` only when one is stored)."""
    state = getattr(observation, "_state", None)
    steps = state.as_dict() if state is not None else {}
    statuses = {}
    for name, entry in steps.items():
        statuses[name] = {"status": str(entry.get("status") or "")}
        if entry.get("error"):
            statuses[name]["error"] = str(entry["error"])
    return statuses


def _source_results(work_dir: Path, project_code: str, sources: list[dict]) -> list[dict]:
    """What the imaging left on disk per source: the source search and the CLEAN image statistics.

    Reads ``images/<code>_<source>.search.json`` (written for every source difmapy imaged) and the
    self-calibration report ``selfcal/<code>.<source>.json`` (calibrators only), whose ``images`` hold the
    peak, rms and SNR (peak / rms, ``dynamic_range``) per robust value. The images themselves are never opened.

    Parameters
    ----------
    work_dir : Path
        Project directory.
    project_code : str
        Project code prefixing the file names.
    sources : list of dict
        Context source rows; they set the order of the result.

    Returns
    -------
    list of dict
        ``{"source", "role", "search", "images"}`` per source that has either: ``search`` is None or a dict
        with ``detected``, ``recentred`` (bool) and ``snr``, ``peak``, ``rms``, ``fov_mas``, ``offset_mas``,
        ``offset_beams`` (float or None); ``images`` is a list of ``{"robust", "peak", "rms",
        "dynamic_range", "model_flux"}`` ordered by robust: from the self-calibration report of a calibrator,
        else from the search record of the final imaging (``images/<code>_<source>.search.json``).
    """
    results = []
    for source in sources:
        name = source["name"]
        found = _read_json_object(Path(work_dir) / "images" / f"{project_code}_{name}.search.json")
        report = _read_json_object(Path(work_dir) / "selfcal" / f"{project_code}.{name}.json")
        search = found.get("search") or report.get("search")
        if isinstance(search, dict) and search:
            numbers = ("snr", "peak", "rms", "fov_mas", "offset_mas", "offset_beams")
            search = {"detected": bool(search.get("detected")), "recentred": bool(search.get("recentred")),
                      **{key: _finite_or_none(search.get(key)) for key in numbers}}
            # The detection is judged here, at SOURCE_DETECTION_SIGMA, whatever threshold the imaging ran with.
            if search["snr"] is not None:
                search["detected"] = search["snr"] >= SOURCE_DETECTION_SIGMA
        else:
            search = None
        # Calibrators are imaged by the self-calibration, the other sources by the final imaging step.
        recorded = next((images for images in (report.get("images"), found.get("images"))
                         if isinstance(images, dict) and images), {})
        measured = [info for info in recorded.values()
                    if isinstance(info, dict) and _finite_or_none(info.get("peak")) is not None]
        images = [{key: _finite_or_none(info.get(key))
                   for key in ("robust", "peak", "rms", "dynamic_range", "model_flux")} for info in measured]
        if search is None and not images:
            continue
        own = found.get("self_calibration") or {}
        before = own.get("phase_referenced") or {}
        results.append({"source": name, "role": source.get("type", "other"), "search": search,
                        "self_calibration": {"snr": _finite_or_none((own.get("snr") or {}).get("snr")),
                                             "solint": str(own.get("solint") or ""),
                                             "dynamic_range": _finite_or_none(before.get("dynamic_range"))} if own else None,
                        "images": sorted(images, key=lambda image: (image["robust"] is None, image["robust"] or 0.0))})
    return results


def _phase_variations(work_dir: Path, project_code: str, sources: list[dict]) -> list[dict]:
    """The antennas whose phase moves within the scans of each self-calibrated source (``phase_stability`` of its
    report): ``{"source", "role", "followed", "stations"}`` per source that has any."""
    found = []
    for source in sources:
        prefix = Path(work_dir) / "selfcal" / f"{project_code}.{source['name']}"
        report = _read_json_object(Path(f"{prefix}.json"))
        if not report:                                             # a target self-calibrated on itself, or measured only
            report = _read_json_object(Path(f"{prefix}.target.json"))
            report = report if report.get("used") else {}
        stability = report.get("phase_stability") or {}
        if stability.get("stations"):
            role = "target" if "reason" in report else source.get("type", "other")
            found.append({"source": source["name"], "role": role,
                          "followed": str(stability.get("followed") or ""), "stations": stability["stations"]})
    return found


def collect(obs, *, flag_statistics: Optional[dict] = None) -> dict:
    """Gather everything the dashboard renders into one JSON-serialisable dict.

    Parameters
    ----------
    obs : VLBIObs or Observation
        Observation whose metadata, sources, calibration chain and flag statistics are read.
    flag_statistics : dict, optional
        Result of ``obs.flag.statistics()``; defaults to the last one stored on the observation.

    Returns
    -------
    dict
        The dashboard context. Besides the observation, antenna, flagging, source, scan, download and
        calibration-table entries it carries ``gain_corrections``: one :func:`gain_correction_entry` per
        source the difmapy self-calibration left amplitude corrections for (empty list when there are none).
        The inputs of the general comments follow - ``calibration_selection``
        (:func:`_calibration_selection`), ``polarization_snr`` (:func:`_polarization_snr`), ``steps``
        (:func:`_step_statuses`), ``source_results`` (:func:`_source_results`) and ``run_warnings``
        (:func:`vlbipy.comments.load_run_warnings`) - and ``comments``, the list
        :func:`vlbipy.comments.build_comments` derives from all of the above.
    """
    observation = _primary_observation(obs)
    metadata = observation.metadata
    if metadata is not None and metadata.snr_survey is None:
        loader = getattr(getattr(observation._backend, "calibrate", None), "read_snr_table", None)
        if loader is not None:
            try:
                metadata.snr_survey = loader(observation.project_code, metadata, observation.refant)
            except Exception:  # noqa: BLE001 - the chips just render "not surveyed"
                logger.debug("dashboard: could not reload the SNR survey table")
    freq = metadata.freq_setup if metadata else None
    stats = flag_statistics if flag_statistics is not None else (observation.flag_statistics or {})
    if not stats and observation._backend.requires_data_files:
        cached = Path(observation.work_dir) / ".flag_statistics.json"
        if cached.is_file():
            try:
                stats = json.loads(cached.read_text())
            except Exception:  # noqa: BLE001 - corrupt cache just means no flag panel
                logger.debug("dashboard: could not read {}", cached)
    antennas = []
    for ant_id, (name, ant) in enumerate((metadata.antennas if metadata else {}).items()):
        ant_stats = (stats.get("antenna", {}).get(name) or {}) if stats else {}
        latitude, longitude = geodetic_position(getattr(ant, "position", None))
        antennas.append({"id": ant_id, "name": name, "observed": bool(ant.observed),
                         "fullname": str(getattr(ant, "fullname", "") or ""),
                         "diameter": _finite_or_none(getattr(ant, "diameter", None)),
                         "lat_deg": latitude, "lon_deg": longitude,
                         "subbands": list(ant.subbands or ()), "n_scans": int(ant.n_scans or 0),
                         "flagged": _finite_or_none(ant_stats.get("flagged")),
                         "observable": _finite_or_none(ant_stats.get("observable")),
                         "flagged_fraction": _finite_or_none(ant_stats.get("fraction"))})
    # New caches carry a direct baseline-weighted count with dead stations removed.
    # Do not reconstruct it from per-antenna totals for old caches: each surviving
    # baseline appears at both endpoints and such a sum is misleading.
    excluding_dead = stats.get("excluding_dead") if stats else None
    if excluding_dead is not None:
        excluding_dead = {"flagged": _finite_or_none(excluding_dead.get("flagged")),
                          "observable": _finite_or_none(excluding_dead.get("observable")),
                          "fraction": _finite_or_none(excluding_dead.get("fraction")),
                          "excluded_antennas": list(excluding_dead.get("excluded_antennas", [])),
                          "available": True}
    else:
        excluding_dead = {"flagged": None, "observable": None, "fraction": None,
                          "excluded_antennas": [], "available": False}
    start, end = metadata.time_range if metadata else (0.0, 0.0)
    sources = _source_rows(observation, metadata)
    source_roles = {s["name"]: s["type"] for s in sources}
    survey = metadata.snr_survey if metadata else None
    refant_names = list(getattr(survey, "refant_names", []) or [])
    no_data_antennas = {a["name"] for a in antennas if not a["observed"]
                        or (a["flagged_fraction"] is not None and a["flagged_fraction"] >= NO_DATA_FLAGGED_FRACTION)}
    context = {
        "project": observation.project_code, "observatory": observation.observatory,
        "backend": observation._backend.kind, "refant": observation.refant,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "observation": {
            "date": format_obs_date(metadata.obs_date) if metadata else "",
            "start_utc": _time_of_day_utc(start), "end_utc": _time_of_day_utc(end, start),
            "duration_hours": round((end - start) / 3600.0, 2) if end > start else 0.0,
            # MJD of the start and end (the campaign pages place the epochs in time with them).
            "mjd_start": start / 86400.0 if end > start else None, "mjd_end": end / 86400.0 if end > start else None,
            "ref_freq_ghz": round(freq.freq_ghz, 4) if freq else None,
            "bandwidth_mhz": round(freq.bandwidth_mhz, 2) if freq else None,
            "n_subbands": freq.n_subbands if freq else 0, "n_channels": freq.n_channels if freq else 0,
            "channel_width_khz": round(freq.channel_width / 1e3, 2) if freq else None,
            "polarizations": [str(getattr(p, "name", p)) for p in (freq.polarizations if freq else [])],
        },
        "antennas": antennas,
        "flagging": {"fraction": _finite_or_none(stats.get("fraction")),
                     "antenna": {a["name"]: {"flagged": a["flagged"], "observable": a["observable"],
                                             "fraction": a["flagged_fraction"]} for a in antennas},
                     "excluding_dead": excluding_dead},
        "sources": sources,
        "scans": _scan_rows(metadata, source_roles, refant_names, no_data_antennas),
        "downloads": _source_downloads(Path(observation.work_dir), observation.project_code,
                                       [s["name"] for s in sources]),
        "gain_corrections": _gain_corrections(Path(observation.work_dir), observation.project_code, sources, antennas,
                                              list(freq.channel_freqs) if freq else [], freq.n_subbands if freq else 0),
        "caltables": [t.to_dict() for t in observation.gaintables],
        "work_dir": str(observation.work_dir),
    }
    context["gain_total"] = _gain_totals(observation, context["caltables"], context["gain_corrections"], antennas,
                                         list(freq.channel_freqs) if freq else [],
                                         context["observation"]["polarizations"])
    # What only the general comments need. Every piece comes from a cache on disk (or from the
    # observation object), never from the measurement set: the report is rebuilt after it is gone.
    context["calibration_selection"] = _calibration_selection(observation, context["scans"])
    context["polarization_snr"] = _polarization_snr(survey, metadata)
    context["steps"] = _step_statuses(observation)
    context["source_results"] = _source_results(Path(observation.work_dir), observation.project_code, sources)
    context["phase_variations"] = _phase_variations(Path(observation.work_dir), observation.project_code, sources)
    context["run_warnings"] = load_run_warnings(Path(observation.work_dir), observation.project_code)
    context["comments"] = build_comments(context)
    return context


# -- rendering ---------------------------------------------------------------------------------

CSS = """
:root{--ground:#f5f8fa;--panel:#fff;--panel2:#eef3f6;--border:#d7e0e6;--ink:#15222c;--muted:#5b6b78;
  --accent:#0c8f96;--accent-ink:#0a6b70;--good:#158a63;--warn:#a5741a;--crit:#c0384a;--mid:#c9a400;--role-ff:#c0303f;--role-pc:#2463c9;--role-tg:#d2690f;
  --role-cs:#7a55c2;--role-pl:#c2468a;--land:#d2dce2;--land-edge:#b3c2cb;--offant:#f2a3ae;
  --shadow:0 1px 2px rgba(20,40,55,.06),0 8px 24px rgba(20,40,55,.06)}
:root[data-theme="dark"]{--ground:#080d12;--panel:#101922;--panel2:#0b141c;--border:#1d2b37;--ink:#d9e6ee;
  --muted:#7f94a3;--accent:#37d3d9;--accent-ink:#8ff0f3;--good:#3ad39a;--warn:#e7b755;--crit:#e5586b;--mid:#e8d64b;--role-ff:#ff6b7a;--role-pc:#6aa5ff;--role-tg:#ffa24a;
  --role-cs:#b9a0ff;--role-pl:#ff8ec4;--land:#1c2a35;--land-edge:#2c3d4a;--offant:#ff9aa8;
  --shadow:0 1px 0 rgba(0,0,0,.4),0 12px 32px rgba(0,0,0,.35)}
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--ink);line-height:1.5;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.mono{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
a{color:var(--accent-ink);text-decoration:none}
.wrap{display:grid;grid-template-columns:230px 1fr;min-height:100vh}
.side{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;border-right:1px solid var(--border);
  background:var(--panel2);padding:22px 16px}
.brand{font-weight:700;font-size:15px}
.brand .code{color:var(--accent)}
.brand small{display:block;color:var(--muted);font-weight:500;font-size:11px;letter-spacing:.14em;
  text-transform:uppercase;margin-top:4px}
.tabs{margin-top:24px;display:flex;flex-direction:column;gap:2px}
.tabs a{display:block;padding:9px 12px;border-radius:8px;color:var(--ink);font-size:14px;font-weight:600}
.tabs a:hover{background:var(--panel)}
.tabs a.active{background:var(--panel);color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.nav{margin-top:18px;display:flex;flex-direction:column;gap:1px;border-top:1px solid var(--border);padding-top:12px}
.nav a{display:block;padding:5px 12px;border-radius:6px;color:var(--muted);font-size:12.5px}
.nav a:hover,.nav a.active{color:var(--accent)}
.main{padding:34px 40px 80px;max-width:1280px}
.eyebrow{font-family:ui-monospace,Menlo,monospace;font-size:11px;letter-spacing:.18em;text-transform:uppercase;
  color:var(--accent);margin:0 0 6px}
h1{font-size:26px;margin:0 0 4px}
h2{font-size:20px;margin:0 0 4px}
h3{font-size:15px;margin:22px 0 4px}
.sub{color:var(--muted);margin:0 0 18px;max-width:80ch}
section{scroll-margin-top:18px;padding:26px 0 8px;border-top:1px solid var(--border)}
section:first-of-type{border-top:0;padding-top:8px}
.skymap{max-width:460px;margin-top:8px;margin-bottom:14px;position:relative;background:var(--panel);
  border:1px solid var(--border);border-radius:12px;overflow:hidden;box-shadow:var(--shadow)}
.skymap svg{display:block;width:100%;height:auto;cursor:grab;touch-action:none}
.skymap svg.dragging{cursor:grabbing}
.skymap figcaption{padding:8px 12px}
.skymap .axis,.skymap .ring{fill:none;stroke:var(--border);stroke-width:1}
.skymap .ringlabel,.skymap .seplabel{fill:var(--muted);font-family:ui-monospace,Menlo,monospace}
.skymap .compass{fill:var(--muted);font-weight:700}
.skymap .pair{stroke:var(--muted);stroke-width:1.2;stroke-dasharray:4 3}
.skymap .srclabel{fill:var(--ink);font-weight:600}
.skymap text{paint-order:stroke;stroke:var(--panel);stroke-width:.25em;stroke-linejoin:round}
.skymap .src{fill:var(--muted);stroke:var(--panel);stroke-width:1.5}
.skymap .srcmark.hl circle{stroke:var(--ink);stroke-width:2.5}
.skymap .srcmark.hl text{fill:var(--accent-ink)}
.skymap .src.fringefinder{fill:var(--role-ff)} .skymap .src.phasecal{fill:var(--role-pc)} .skymap .src.target{fill:var(--role-tg)}
.skymap .src.checksource{fill:var(--role-cs)} .skymap .src.polcal,.skymap .src.ampcal{fill:var(--role-pl)}
.facts{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0 8px}
.fact{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px;min-width:120px;
  box-shadow:var(--shadow)}
.fact .k{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.fact .v{font-size:15px;font-weight:600;margin-top:2px}
.tablewrap{overflow-x:auto;border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);margin-top:8px}
.tablewrap.compact{display:inline-block;max-width:100%;vertical-align:top}
.tablewrap.compact table{width:auto}
.split{display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start}
.split-main{flex:1 1 520px;min-width:0}
.split-side{flex:0 1 400px;min-width:min(100%,280px);max-width:520px;margin-top:8px}
.split-side .skymap{max-width:none;margin:0}
tr.hl td{background:var(--panel2);background:color-mix(in srgb,var(--accent) 14%,transparent)}
.worldmap{margin:0;position:relative;background:var(--panel);border:1px solid var(--border);border-radius:12px;
  overflow:hidden;box-shadow:var(--shadow)}
.worldmap svg{display:block;width:100%;height:auto;aspect-ratio:1/1;background:var(--panel2);cursor:grab;touch-action:none}
.worldmap svg.dragging{cursor:grabbing}
.worldmap .ocean{fill:var(--panel2)}
.worldmap .land{fill:var(--land);stroke:var(--land-edge);stroke-width:.7px}
.worldmap .grat{stroke:var(--border);stroke-width:.6px}
.worldmap .ant circle{stroke:var(--panel);stroke-width:1.3px;vector-effect:non-scaling-stroke}
.worldmap .ant.ok circle{fill:var(--accent)}
.worldmap .ant.off circle{fill:var(--offant)}
.worldmap .ant text{fill:var(--ink);font-weight:600;paint-order:stroke;stroke:var(--panel2);stroke-width:.28em;
  stroke-linejoin:round;font-family:ui-monospace,Menlo,monospace}
.worldmap .ant.off text{fill:var(--muted)}
.worldmap .ant.hl circle{stroke:var(--ink);stroke-width:2.5px}
.worldmap .ant.hl text{fill:var(--accent-ink)}
.worldmap figcaption{padding:8px 12px}
.worldmap figcaption .d{color:var(--muted);font-size:12px}
.mapbar{position:absolute;top:8px;right:8px;display:flex;gap:4px;z-index:1}
.mapbar button{border:1px solid var(--border);background:var(--panel);color:var(--ink);border-radius:6px;padding:3px 10px;
  font-size:12px;cursor:pointer}
.mapbar button.active{background:var(--accent);color:#fff;border-color:var(--accent)}
.legend .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 2px 0 6px;vertical-align:-1px}
.legend .dot.ok{background:var(--accent)} .legend .dot.off{background:var(--offant)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(270px,100%),1fr));gap:12px;margin-top:10px}
.card{border:1px solid var(--border);border-radius:12px;padding:12px 15px 13px;background:var(--panel);
  box-shadow:var(--shadow);display:flex;flex-direction:column;gap:3px;min-width:0}
.card .kicker{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:10.5px;
  letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:700}
.card .kicker .chip{letter-spacing:.04em;margin:0}
.card .big{font-size:34px;font-weight:700;line-height:1.15;font-variant-numeric:tabular-nums;margin-top:2px}
.card .big.word{font-size:22px}
.card .big.orange,.card.warning .big.orange{color:var(--role-tg)}
.card .snrline{font-size:15px;color:var(--muted);margin-top:1px}
.card .snrline b{font-weight:700;font-variant-numeric:tabular-nums}
.card .big .unit{font-size:15px;font-weight:600;color:var(--muted);margin:0 2px}
.card .sub{color:var(--muted);font-size:12.5px}
.card .srctitle{font-size:15px;margin:2px 0}
.card .text{margin:6px 0 0;font-size:12.5px;color:var(--muted);line-height:1.45}
.card .kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:6px 0 0;font-size:12.5px}
.card .kv dt{color:var(--muted)}
.card .kv dd{margin:0;font-weight:600;min-width:0}
.card .muted{color:var(--muted);font-weight:400}
.card.note{background:var(--panel);background:color-mix(in srgb,var(--accent) 6%,var(--panel));
  border-color:var(--border);border-color:color-mix(in srgb,var(--accent) 30%,var(--border))}
.card.note .kicker{color:var(--accent-ink)}
.card.warning{background:var(--panel2);background:color-mix(in srgb,var(--warn) 13%,var(--panel));
  border-color:var(--warn);border-color:color-mix(in srgb,var(--warn) 55%,var(--border));
  color:var(--warn);color:color-mix(in srgb,var(--warn) 50%,var(--ink))}
.card.warning .kicker,.card.warning .big{color:var(--warn)}
.alert{margin:0 0 22px;padding:14px 18px;border:2px solid var(--crit);border-radius:10px;color:var(--ink);
  background:var(--panel2);background:color-mix(in srgb,var(--crit) 16%,var(--panel))}
.alert-title{font-weight:700;font-size:16px;color:var(--crit)}
.alert ul{margin:8px 0 0;padding-left:20px}
.alert li{margin:4px 0}
.card.problem{background:var(--panel2);background:color-mix(in srgb,var(--crit) 12%,var(--panel));
  border-color:var(--crit);border-color:color-mix(in srgb,var(--crit) 55%,var(--border));
  color:var(--crit);color:color-mix(in srgb,var(--crit) 50%,var(--ink))}
.card.problem .kicker,.card.problem .big{color:var(--crit)}
.card.warning .text,.card.problem .text,.card.warning .sub,.card.problem .sub,.card.warning .kv dt,
.card.problem .kv dt{color:inherit;opacity:.85}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:7px 12px;white-space:nowrap;vertical-align:middle}
thead th{background:var(--panel2);color:var(--muted);font-weight:600;font-size:11px;letter-spacing:.08em;
  text-transform:uppercase;border-bottom:1px solid var(--border)}
tbody tr{border-top:1px solid var(--border)}
tbody tr:nth-child(odd){background:var(--panel)}
td.num{font-variant-numeric:tabular-nums;text-align:right}
.chip{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600;margin:1px 2px}
.chip.good{background:var(--panel2);background:color-mix(in srgb,var(--good) 18%,transparent);color:var(--good)}
.chip.warn{background:var(--panel2);background:color-mix(in srgb,var(--warn) 20%,transparent);color:var(--warn)}
.chip.crit{background:var(--panel2);background:color-mix(in srgb,var(--crit) 20%,transparent);color:var(--crit)}
.chip.mut{background:var(--panel2);color:var(--muted)}
.chip.snr-good{background:var(--good);color:#fff}
.chip.snr-mid{background:var(--mid);color:#222}
.chip.snr-low{background:#e07b1a;color:#fff}
.chip.snr-bad{background:var(--crit);color:#fff}
.chip.snr-none{background:var(--panel2);color:var(--muted);border:1px solid var(--border)}
.chip.snr-absent{background:var(--panel2);color:var(--muted);border:1px solid var(--border)}
.chip.snr-ref{background:var(--panel2);background:color-mix(in srgb,var(--accent) 22%,transparent);color:var(--accent-ink);border:1px solid var(--accent)}
.chip.snr-ref .refmark{font-style:normal;font-size:8.5px;font-weight:700;letter-spacing:.04em;margin-left:2px;
  opacity:.9;text-transform:uppercase}
.chip.snr-nodata{background:var(--panel2);color:var(--muted);border:1px dashed var(--crit);text-decoration:line-through}
.chip.snr-nofringe{background:var(--panel2);background:color-mix(in srgb,var(--crit) 16%,transparent);color:var(--crit);border:1px solid var(--border)}
.chip.scan-chip{min-width:34px;height:20px;text-align:center;display:inline-flex;align-items:center;justify-content:center;vertical-align:middle}
.scangrid-wrap{overflow:auto;max-height:78vh;border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);
  margin-top:8px;background:var(--panel)}
.scangrid{table-layout:fixed;width:100%;border-collapse:collapse;font-size:12.5px}
.scangrid th,.scangrid td{padding:2px 8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.scangrid thead th{position:sticky;top:0;z-index:2;background:var(--panel2)}
.scangrid tbody tr{border-top:0}
.scangrid tbody tr:nth-child(odd){background:transparent}
.scangrid col.sg-num{width:56px} .scangrid col.sg-src{width:150px} .scangrid col.sg-start{width:150px}
.scangrid col.sg-dur{width:64px}
.scangrid th.sg-ant{padding:2px 0;text-align:center;font-size:10px;letter-spacing:0;text-transform:none;
  font-family:ui-monospace,Menlo,monospace}
.scangrid th.sg-ant.nodata{color:var(--crit)}
.scangrid td.sg{padding:0;border:1px solid var(--panel)}
.scangrid td.sg>i{display:block;width:100%;aspect-ratio:1/1}
.scangrid tr:hover td{background:var(--panel2)}
.scangrid tr:hover td.sg{background:none}
.sg-good>i,.sgkey.sg-good{background:var(--good)}
.sg-mid>i,.sgkey.sg-mid{background:#e07b1a}
.sg-bad>i,.sgkey.sg-bad{background:var(--crit)}
.sg-ref>i,.sgkey.sg-ref{background:var(--accent);opacity:.55}
.sg-data>i,.sgkey.sg-data{background:var(--border)}
.sg-empty>i{background:transparent}
.sgkey{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 3px 0 8px;vertical-align:-2px}
.role-fringefinder{color:var(--role-ff)} .role-phasecal{color:var(--role-pc)} .role-target{color:var(--role-tg)}
.role-checksource{color:var(--role-cs)} .role-polcal,.role-ampcal{color:var(--role-pl)} .role-other{color:var(--muted)}
.downloads{list-style:none;margin:8px 0 4px;padding:0;display:flex;flex-direction:column;gap:6px}
.downloads li{display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:var(--panel);
  border:1px solid var(--border);border-radius:10px;padding:8px 12px;box-shadow:var(--shadow)}
.downloads a{font-weight:600}
.downloads .dl-path{color:var(--muted);font-size:12px;background:var(--panel2);border-radius:6px;padding:1px 6px}
.legend{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;color:var(--muted);margin:6px 0}
.badge{display:inline-block;padding:1px 8px;border-radius:6px;font-size:11px;font-weight:700;letter-spacing:.04em;
  text-transform:uppercase}
.badge.fringefinder{background:var(--panel2);background:color-mix(in srgb,var(--role-ff) 20%,transparent);color:var(--role-ff)}
.badge.phasecal{background:var(--panel2);background:color-mix(in srgb,var(--role-pc) 20%,transparent);color:var(--role-pc)}
.badge.target{background:var(--panel2);background:color-mix(in srgb,var(--role-tg) 22%,transparent);color:var(--role-tg)}
.badge.checksource{background:var(--panel2);background:color-mix(in srgb,var(--role-cs) 20%,transparent);color:var(--role-cs)}
.badge.polcal,.badge.ampcal{background:var(--panel2);background:color-mix(in srgb,var(--role-pl) 20%,transparent);color:var(--role-pl)}
.badge.other{background:var(--panel2);color:var(--muted)}
.sbbar{display:inline-flex;gap:2px;height:10px;width:120px;vertical-align:middle}
.sbbar i{flex:1;border-radius:2px;background:var(--panel2);border:1px solid var(--border)}
.sbbar i.on{background:var(--accent);border-color:var(--accent)}
.hbar{position:relative;display:inline-block;width:90px;height:9px;border-radius:5px;background:var(--panel2);
  overflow:hidden;vertical-align:middle}
.hbar>i{position:absolute;top:0;left:0;bottom:0;border-radius:5px}
.hbar>i.good{background:var(--good)} .hbar>i.warn{background:var(--warn)} .hbar>i.crit{background:var(--crit)}
.antlist{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(380px,100%),1fr));gap:16px;margin-top:14px}
.grid.wide{grid-template-columns:1fr}
.grid.pair{grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr))}
.card .srcname{font-size:16px;font-weight:700;margin:2px 0}
figure{margin:0;background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden;
  box-shadow:var(--shadow);display:flex;flex-direction:column}
figure button.imgbtn{border:0;padding:0;background:#0a1016;cursor:zoom-in;display:block}
figure img{width:100%;height:auto;display:block}
figcaption{padding:10px 13px}
figcaption .t{font-weight:600;font-size:13px}
figcaption .d{color:var(--muted);font-size:12px;margin-top:3px}
.count{color:var(--muted);font-size:12.5px;font-weight:600;font-family:ui-monospace,Menlo,monospace}
.empty{color:var(--muted);font-style:italic;padding:8px 0}
.subtabs-wrap{margin:12px 0}
.subtabs-wrap .subtabs{margin:0}
.subtabs{display:flex;gap:6px;flex-wrap:wrap;margin:12px 0}
.subtabs button{border:1px solid var(--border);background:var(--panel);color:var(--ink);border-radius:8px;
  padding:6px 12px;font-size:13px;cursor:pointer}
.subtabs button.active{background:var(--accent);border-color:var(--accent);color:#fff}
.subpanel{display:none} .subpanel.active{display:block}
:root{--gain-good:#bfe6cf;--gain-good-ink:#15222c;--gain-warn:#ef9a30;--gain-warn-ink:#15222c;
  --gain-bad:#c0384a;--gain-bad-ink:#fff}
:root[data-theme="dark"]{--gain-good:#17503d;--gain-good-ink:#fff;--gain-warn:#a85f10;--gain-warn-ink:#fff;
  --gain-bad:#ff8090;--gain-bad-ink:#15222c}
.subtabs button.active .badge{background:rgba(255,255,255,.22);color:inherit}
.gainwrap{display:inline-block;max-width:100%;vertical-align:top;scrollbar-color:var(--muted) var(--panel2)}
.gaintable{width:auto}
.gaintable th,.gaintable td{text-align:center;padding:6px 8px;border:0}
.gaintable thead th{border-bottom:1px solid var(--border)}
.gaintable thead th small{display:block;font-size:10px;font-weight:500;letter-spacing:0;text-transform:none}
.gaintable tbody tr,.gaintable tbody tr:nth-child(odd){border-top:0;background:var(--panel)}
.gaintable .gain-ant{text-align:left;position:sticky;left:0;z-index:1}
.gaintable td.gain-ant{background:var(--panel)}
.gaintable td.gain{font-variant-numeric:tabular-nums;min-width:46px}
.gaintable .gain-median{position:sticky;right:0;z-index:1;font-weight:700;box-shadow:inset 2px 0 0 var(--ink)}
.gain-good{background:var(--gain-good);color:var(--gain-good-ink)}
.gain-warn{background:var(--gain-warn);color:var(--gain-warn-ink)}
.gain-bad{background:var(--gain-bad);color:var(--gain-bad-ink);font-weight:700}
.gain-none{background:var(--panel);color:var(--muted)}
.gainkey{display:inline-block;padding:1px 9px;font-size:11.5px;font-weight:600}
.gainkey.gain-none{border:1px solid var(--border)}
.comments{list-style:none;margin:6px 0 12px;padding:0;display:flex;flex-direction:column;gap:4px;max-width:1160px}
.comments li{display:flex;gap:10px;align-items:baseline;background:var(--panel);border:1px solid var(--border);
  border-left:3px solid var(--border);border-radius:8px;padding:6px 11px;font-size:13.5px}
.comments li.cmt-problem{border-left-color:var(--crit)}
.comments li.cmt-warning{border-left-color:var(--warn)}
.comments li .chip{flex:none;min-width:66px;text-align:center;margin:0}
.comments li .when{color:var(--muted);font-size:12px;white-space:nowrap;margin-left:6px}
.cmt-ant{display:grid;grid-template-columns:48px minmax(0,1fr);gap:0 10px;align-items:start;max-width:1160px}
.cmt-ant .cmt-name{font-weight:700;font-size:14px;padding-top:7px}
.cmt-ant .comments{margin:0 0 8px;max-width:none}
.lb{position:fixed;top:0;right:0;bottom:0;left:0;background:rgba(4,8,11,.86);display:none;align-items:center;
  justify-content:center;padding:28px;z-index:50;cursor:zoom-out}
.lb.open{display:flex}
.lb img{max-width:96vw;max-height:92vh;border-radius:8px}
.lb .cap{position:fixed;bottom:16px;left:0;right:0;text-align:center;color:#cfe0ea;font-size:13px}
.themetoggle{margin-top:22px;width:100%;border:1px solid var(--border);background:var(--panel);color:var(--muted);
  border-radius:8px;padding:7px;font-size:12px;cursor:pointer}
@media (max-width:820px){.wrap{grid-template-columns:1fr}
  .side{position:static;height:auto;border-right:0;border-bottom:1px solid var(--border);overflow:visible}
  .tabs,.nav{flex-direction:row;flex-wrap:wrap}
  .tabs a.active{box-shadow:inset 0 -3px 0 var(--accent)}
  .main{padding:24px 18px 60px}}
"""

JS = """
function vlbipyStorageGet(k){try{return localStorage.getItem(k)}catch(e){return null}}
function vlbipyStorageSet(k,v){try{localStorage.setItem(k,v)}catch(e){}}
function vlbipyShowPanel(panel){
  panel.classList.add('active');
  panel.querySelectorAll('img').forEach(function(i){
    i.loading='eager';
    if(!i.complete&&!i.src&&i.dataset.src)i.src=i.dataset.src;});}
const lb=document.getElementById('lb'),lbimg=document.getElementById('lbimg'),lbcap=document.getElementById('lbcap');
document.querySelectorAll('.imgbtn').forEach(b=>b.addEventListener('click',()=>{
  const im=b.querySelector('img');if(!im)return;
  lbimg.src=im.currentSrc||im.src;lbcap.textContent=b.dataset.cap||'';lb.classList.add('open');}));
lb.addEventListener('click',()=>lb.classList.remove('open'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')lb.classList.remove('open');});
const links=[...document.querySelectorAll('.nav a')];
const secs=links.map(a=>document.querySelector(a.getAttribute('href'))).filter(Boolean);
const io=new IntersectionObserver(es=>{es.forEach(en=>{if(en.isIntersecting){
  links.forEach(l=>l.classList.toggle('active',l.getAttribute('href')==='#'+en.target.id));}});},
  {rootMargin:'-45% 0px -45% 0px'});
secs.forEach(s=>io.observe(s));
document.querySelectorAll('.subtabs').forEach(group=>{
  group.addEventListener('click',e=>{
    const btn=e.target.closest('button');if(!btn||!group.contains(btn))return;
    const wrap=group.closest('.subtabs-wrap')||group.parentElement;
    wrap.querySelectorAll(':scope>.subtabs button').forEach(b=>b.classList.toggle('active',b===btn));
    wrap.querySelectorAll(':scope>.subpanel').forEach(p=>{
      const on=p.id===btn.dataset.panel;p.classList.toggle('active',on);
      if(on)vlbipyShowPanel(p);});});});
document.querySelectorAll('.zoommap').forEach(function(fig){
  const svg=fig.querySelector('svg');if(!svg||!svg.dataset.home)return;
  const parse=s=>s.split(' ').map(Number),home=svg.dataset.home;
  const view=name=>parse(svg.getAttribute('data-view-'+name));
  const base=view(home)[2],maxw=+(svg.dataset.maxw||4*base),minw=base/200;let vb=view(home),drag=null;
  const scaled=[...svg.querySelectorAll('[data-font],[data-r]')];
  function show(){svg.setAttribute('viewBox',vb.join(' '));const k=vb[2]/base;
    scaled.forEach(g=>{if(g.dataset.font)g.setAttribute('font-size',g.dataset.font*k);
      if(g.dataset.r)g.querySelectorAll('circle').forEach(c=>c.setAttribute('r',g.dataset.r*k));});}
  function setView(name){vb=view(name);
    fig.querySelectorAll('.mapbar button').forEach(b=>b.classList.toggle('active',b.dataset.view===name));show();}
  fig.querySelectorAll('.mapbar button').forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view)));
  function scale(){const r=svg.getBoundingClientRect();return Math.max(vb[2]/r.width,vb[3]/r.height);}
  svg.addEventListener('wheel',e=>{e.preventDefault();const r=svg.getBoundingClientRect(),k=scale();
    const ux=vb[0]+(vb[2]-r.width*k)/2+(e.clientX-r.left)*k,uy=vb[1]+(vb[3]-r.height*k)/2+(e.clientY-r.top)*k;
    const f=Math.min(4,Math.max(0.25,Math.exp(e.deltaY*0.0015))),w=Math.min(maxw,Math.max(minw,vb[2]*f)),s=w/vb[2];
    vb=[ux-(ux-vb[0])*s,uy-(uy-vb[1])*s,w,vb[3]*s];
    fig.querySelectorAll('.mapbar button').forEach(b=>b.classList.remove('active'));show();},{passive:false});
  svg.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,vb:vb.slice(),k:scale()};
    svg.setPointerCapture(e.pointerId);svg.classList.add('dragging');});
  svg.addEventListener('pointermove',e=>{if(!drag)return;
    vb=[drag.vb[0]-(e.clientX-drag.x)*drag.k,drag.vb[1]-(e.clientY-drag.y)*drag.k,drag.vb[2],drag.vb[3]];show();});
  ['pointerup','pointercancel'].forEach(t=>svg.addEventListener(t,()=>{drag=null;svg.classList.remove('dragging');}));
  ['ant','src'].forEach(function(key){
    const rows=[...document.querySelectorAll('tr[data-'+key+']')],marks=[...fig.querySelectorAll('g[data-'+key+']')];
    if(!marks.length)return;
    function mark(name,on){marks.concat(rows).forEach(el=>{if(el.dataset[key]===name)el.classList.toggle('hl',on);});}
    marks.concat(rows).forEach(el=>{el.addEventListener('mouseenter',()=>mark(el.dataset[key],true));
      el.addEventListener('mouseleave',()=>mark(el.dataset[key],false));});});
  setView(home);});
const stored=vlbipyStorageGet('vlbipy-theme');
if(stored)document.documentElement.setAttribute('data-theme',stored);
else if(matchMedia('(prefers-color-scheme:dark)').matches)document.documentElement.setAttribute('data-theme','dark');
document.getElementById('themetoggle').addEventListener('click',()=>{
  const next=document.documentElement.getAttribute('data-theme')==='dark'?'light':'dark';
  document.documentElement.setAttribute('data-theme',next);vlbipyStorageSet('vlbipy-theme',next);});
"""


def _figure(path: Path, html_dir: Path, title: str, caption: str = "") -> str:
    """One ``<figure>`` with a click-to-zoom image referenced relatively from ``html_dir``."""
    href, cap = relative_href(path, html_dir), escape(f"{title} - {caption}" if caption else title)
    return (f'<figure><button class="imgbtn" data-cap="{cap}"><img loading="lazy" src="{escape(href)}" '
            f'alt="{escape(title)}"></button><figcaption><div class="t">{escape(title)}</div>'
            + (f'<div class="d">{escape(caption)}</div>' if caption else "") + "</figcaption></figure>")


def _plot_grid(paths: list[Path], html_dir: Path, project_code: str, caption: str = "", wide: bool = False) -> str:
    """Grid of figures, or an "empty" notice when there are no plots."""
    if not paths:
        return '<p class="empty">No plots available for this section.</p>'
    figs = "".join(_figure(p, html_dir, human_title(p, project_code), caption) for p in paths)
    return f'<div class="grid{" wide" if wide else ""}">{figs}</div>'


def _section(anchor: str, title: str, body: str, blurb: str = "", count: str = "") -> str:
    """One page section with an anchor for the in-page navigation."""
    badge = f' <span class="count">{escape(count)}</span>' if count else ""
    sub = f'<p class="sub">{escape(blurb)}</p>' if blurb else ""
    return f'<section id="{anchor}"><h2>{escape(title)}{badge}</h2>{sub}{body}</section>'


def _table(headers: list[str], rows: list[str], compact: bool = False) -> str:
    """HTML table from header labels and pre-rendered ``<tr>`` rows; ``compact`` sizes it to its content."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    wrap = "tablewrap compact" if compact else "tablewrap"
    return f'<div class="{wrap}"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _panel_ids(prefix: str, names: list[str]) -> list[str]:
    """Unique HTML ids ``<prefix>-<slug>`` for sub-tab panels; a repeated slug is numbered (``-2``, ``-3``...)."""
    ids, seen = [], {}
    for name in names:
        base = f"{prefix}-{re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-') or 'panel'}"
        seen[base] = seen.get(base, 0) + 1
        ids.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return ids


def _subtabs(tabs: list[tuple[str, str, str]]) -> str:
    """Horizontal sub-tabs inside a page.

    Parameters
    ----------
    tabs : list of (str, str, str)
        ``(panel id, button label as HTML, panel body as HTML)`` in display order; the ids must be unique
        within the page (:func:`_panel_ids`). The first tab starts active.

    Returns
    -------
    str
        The ``.subtabs-wrap`` block ``dashboard.js`` switches. Lazy images never load inside a hidden
        panel, so only the active panel keeps ``loading="lazy"``.
    """
    buttons, panels = [], []
    for index, (panel_id, label, body) in enumerate(tabs):
        pid = escape(panel_id, quote=True)
        if index != 0:
            body = body.replace(' loading="lazy"', "")
        buttons.append(f'<button class="{"active" if index == 0 else ""}" data-panel="{pid}">{label}</button>')
        panels.append(f'<div class="subpanel{" active" if index == 0 else ""}" id="{pid}">{body}</div>')
    return f'<div class="subtabs-wrap"><div class="subtabs">{"".join(buttons)}</div>{"".join(panels)}</div>'


def _page(ctx: dict, page: str, title: str, sections: list[tuple[str, str]], body: str) -> str:
    """Full HTML document for one tab; ``sections`` are (anchor, label) for the side navigation."""
    tabs = "".join(f'<a href="{stem}.html"{" class=\"active\"" if stem == page else ""}>{escape(name)}</a>'
                   for stem, name in PAGES)
    nav_links = "".join(f'<a href="#{a}">{escape(label)}</a>' for a, label in sections)
    nav = f'<nav class="nav">{nav_links}</nav>' if nav_links else ""
    code = escape(ctx["project"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{code} · {escape(title)} · vlbipy</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<div class="wrap">
<aside class="side">
  <div class="brand">vlbipy · <span class="code">{code}</span><small>Calibration dashboard</small></div>
  <nav class="tabs">{tabs}</nav>
  {nav}
  <button class="themetoggle" id="themetoggle">Toggle light / dark</button>
</aside>
<main class="main">
  <p class="eyebrow">{escape(ctx["observatory"])} · {code}</p>
  <h1>{escape(title)}</h1>
  <p class="sub">Generated {escape(ctx["generated_utc"])}. Click any plot to enlarge.</p>
  {_fast_phase_alert(ctx)}{body}
</main>
</div>
<div class="lb" id="lb"><img id="lbimg" alt=""><div class="cap" id="lbcap"></div></div>
<script src="dashboard.js"></script>
</body>
</html>
"""


def _comment_item(comment: dict) -> str:
    """One general comment as a list item: severity chip, sentence and, for a pipeline warning, its first-seen time."""
    severity = comment.get("severity") if comment.get("severity") in COMMENT_CHIP_CLASSES else "note"
    when = f'<span class="when">first seen {escape(str(comment["when"]))} UTC</span>' if comment.get("when") else ""
    return (f'<li class="cmt-{severity}"><span class="chip {COMMENT_CHIP_CLASSES[severity]}">{severity}</span>'
            f'<span>{escape(str(comment.get("text", "")))}{when}</span></li>')


def _comments_section(ctx: dict) -> str:
    """Body of the "Comments" sub-tab of the Diagnostics page.

    Renders the antenna and pipeline part of ``ctx["comments"]`` (:func:`vlbipy.comments.build_comments`) as
    ``summary.md`` lists them: one block per antenna with something to say (closed by the line naming the
    antennas with nothing to report), then the warnings the pipeline raised. The calibration and result
    comments are the boxes of their own sections (:func:`_calibration_section`, :func:`_results_section`). A
    context saved before the comments existed has no such key and gets a notice instead.
    """
    comments = ctx.get("comments")
    if comments is None:
        return ('<p class="empty">This report was collected before the general comments existed; '
                'rebuild it with <code>vlbipy report</code>.</p>')
    groups = group_comments(comments)
    if not any(groups[key] for key in ("antennas", "antenna_notes", "pipeline")):
        return '<p class="empty">Nothing to report.</p>'
    parts = []
    if groups["antennas"] or groups["antenna_notes"]:
        parts.append("<h3>Antennas</h3>")
        for name, antenna_comments in groups["antennas"]:
            items = "".join(_comment_item(comment) for comment in antenna_comments)
            parts.append(f'<div class="cmt-ant"><div class="cmt-name mono">{escape(name)}</div>'
                         f'<ul class="comments">{items}</ul></div>')
        for comment in groups["antenna_notes"]:
            parts.append(f'<p class="sub">{escape(str(comment.get("text", "")))}</p>')
    if groups["pipeline"]:
        items = "".join(_comment_item(comment) for comment in groups["pipeline"])
        parts.append(f'<h3>Warnings raised by the pipeline</h3><ul class="comments">{items}</ul>')
    return "".join(parts)


SKY_MAP_MAX_RINGS = 4
SKY_MAP_RING_STEPS_DEG = (1 / 60, 2 / 60, 5 / 60, 10 / 60, 20 / 60, 30 / 60, 1, 2, 5, 10, 20, 45)
SKY_MAP_ROLE_ORDER = ("target", "phasecal", "fringefinder", "checksource", "ampcal", "polcal", "other")
#: Font size (SVG units of the opening view) of the source labels of the sky map.
SKY_MAP_FONT_PX = 11.5


def _unit_vector(ra_deg: float, dec_deg: float) -> tuple[float, float, float]:
    """Cartesian unit vector of a sky position given in degrees."""
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)


def angular_offset(ra0: float, dec0: float, ra: float, dec: float) -> tuple[float, float]:
    """Great-circle distance and position angle (east of north) of ``(ra, dec)`` seen from ``(ra0, dec0)``.

    All inputs and both outputs are in degrees; the position angle lies in ``[0, 360)``.
    """
    a0, d0, a, d = (math.radians(v) for v in (ra0, dec0, ra, dec))
    dra = a - a0
    north = math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(dra)
    east = math.cos(d) * math.sin(dra)
    rho = math.atan2(math.hypot(east, north), math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(dra))
    return math.degrees(rho), math.degrees(math.atan2(east, north)) % 360.0


def _format_separation(deg: float) -> str:
    """Angular separation as text: arcminutes below one degree, degrees above."""
    if deg < 1:
        return f"{deg * 60:.1f}\u2032"
    return f"{deg:.2f}\u00b0" if deg < 10 else f"{deg:.1f}\u00b0"


def _format_ring(deg: float) -> str:
    """Ring radius of the sky map as a round number: arcminutes below one degree, degrees above."""
    return f"{round(deg * 60, 3):g}\u2032" if deg < 1 else f"{deg:g}\u00b0"


def _sky_map_labels(names: list[str], points: list[tuple[float, float]], flip_x: float) -> list[tuple[float, float, str]]:
    """Place the source labels of the sky map so that they do not overlap.

    Parameters
    ----------
    names : list of str
        Label texts, one per point.
    points : list of (float, float)
        SVG positions of the sources.
    flip_x : float
        Points to the right of this x get their label on their left (``text-anchor="end"``).

    Returns
    -------
    list of (float, float, str)
        ``(x, y, text-anchor)`` per point, in input order. Labels are placed top to bottom and a label that would
        overlap one already placed moves down (then up) in steps of one line; the width is estimated from the
        number of characters.
    """
    placed_boxes, result = [], [None] * len(names)
    for i in sorted(range(len(names)), key=lambda k: points[k][1]):
        x, y = points[i]
        anchor = "end" if x > flip_x else "start"
        lx = x - 9 if anchor == "end" else x + 9
        width = 7.0 * len(names[i])
        x0, x1 = (lx - width, lx) if anchor == "end" else (lx, lx + width)
        ly = y + 4
        for shift in (0, 13, -13, 26, -26, 39, -39, 52):
            top = y + 4 + shift - 11
            if not any(x0 < bx1 and bx0 < x1 and top < by1 and by0 < top + 14 for bx0, bx1, by0, by1 in placed_boxes):
                ly = y + 4 + shift
                break
        placed_boxes.append((x0, x1, ly - 11, ly + 3))
        result[i] = (lx, ly, anchor)
    return result


def _sky_map(sources: list[dict]) -> str:
    """Inline SVG of the source positions relative to each other.

    Parameters
    ----------
    sources : list of dict
        Source rows from :func:`_source_rows`; rows without ``ra_deg``/``dec_deg`` (older ``dashboard.json``
        snapshots, unknown coordinates) are skipped.

    Returns
    -------
    str
        A ``<figure class="skymap">`` with an azimuthal equidistant projection about the mean direction of the
        sources (north up, east left), so the distance from the centre and the direction to every source are
        true. Rings mark angular distance from the centre and every target is joined to its nearest phase
        calibrator with the separation written along the line. Empty when fewer than two sources have
        coordinates.
    """
    placed = [s for s in sources
              if all(isinstance(s.get(k), (int, float)) and math.isfinite(s[k]) for k in ("ra_deg", "dec_deg"))]
    if len(placed) < 2:
        return ""
    vectors = [_unit_vector(s["ra_deg"], s["dec_deg"]) for s in placed]
    mx, my, mz = (sum(v[i] for v in vectors) for i in range(3))
    norm = math.sqrt(mx * mx + my * my + mz * mz)
    if norm < 1e-9:
        ra0, dec0 = placed[0]["ra_deg"], placed[0]["dec_deg"]
    else:
        ra0, dec0 = math.degrees(math.atan2(my, mx)) % 360.0, math.degrees(math.asin(mz / norm))
    offsets = [angular_offset(ra0, dec0, s["ra_deg"], s["dec_deg"]) for s in placed]
    max_rho = max(rho for rho, _ in offsets)
    step = next((st for st in SKY_MAP_RING_STEPS_DEG if math.ceil(max_rho / st) <= SKY_MAP_MAX_RINGS), 90)
    n_rings = max(1, math.ceil(max_rho / step - 1e-9))
    width, height, radius = 440, 360, 140
    cx, cy = width / 2, height / 2
    scale = radius / (n_rings * step)
    points = [(cx - rho * scale * math.sin(math.radians(pa)), cy - rho * scale * math.cos(math.radians(pa)))
              for rho, pa in offsets]

    stroke = 'vector-effect="non-scaling-stroke"'
    parts = [f'<line class="axis" x1="{cx - radius}" y1="{cy}" x2="{cx + radius}" y2="{cy}" {stroke}/>',
             f'<line class="axis" x1="{cx}" y1="{cy - radius}" x2="{cx}" y2="{cy + radius}" {stroke}/>']
    ring_labels = []
    for k in range(1, n_rings + 1):
        r = k * radius / n_rings
        parts.append(f'<circle class="ring" cx="{cx}" cy="{cy}" r="{r:.1f}" {stroke}/>')
        ring_labels.append(f'<text class="ringlabel" x="{cx + r * 0.707 + 3:.1f}" y="{cy - r * 0.707 - 3:.1f}">'
                           f'{escape(_format_ring(k * step))}</text>')
    parts.append(f'<g data-font="10.5" font-size="10.5">{"".join(ring_labels)}</g>')
    parts.append(f'<g data-font="12" font-size="12"><text class="compass" x="{cx}" y="{cy - radius - 8}" '
                 f'text-anchor="middle">N</text><text class="compass" x="{cx - radius - 8}" y="{cy + 4}" '
                 'text-anchor="end">E</text></g>')

    calibrators = [i for i, s in enumerate(placed) if s.get("type") == "phasecal"]
    separations = []
    for i, source in enumerate(placed):
        if source.get("type") != "target" or not calibrators:
            continue
        sep, j = min((angular_offset(source["ra_deg"], source["dec_deg"], placed[j]["ra_deg"], placed[j]["dec_deg"])[0], j)
                     for j in calibrators)
        (x1, y1), (x2, y2) = points[i], points[j]
        parts.append(f'<line class="pair" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {stroke}/>')
        separations.append(f'<text class="seplabel" x="{(x1 + x2) / 2:.1f}" y="{(y1 + y2) / 2:.1f}" dy="-0.4em" '
                           f'text-anchor="middle">{escape(_format_separation(sep))}</text>')
    if separations:
        parts.append(f'<g data-font="10.5" font-size="10.5">{"".join(separations)}</g>')
    names = [str(s.get("name") or "") for s in placed]
    labels = _sky_map_labels(names, points, cx + radius * 0.4)
    markers = []
    for name, source, (x, y), (lx, ly, anchor) in zip(names, placed, points, labels):
        role = escape(str(source.get("type") or "other"), quote=True)
        tip = f'{name} ({source.get("ra", "")}, {source.get("dec", "")})'
        # The label offset is in em, so it keeps its size on screen when the map is zoomed.
        dx, dy = (lx - x) / SKY_MAP_FONT_PX, (ly - y) / SKY_MAP_FONT_PX
        markers.append(f'<g class="srcmark" data-src="{escape(name, quote=True)}"><title>{escape(tip)}</title>'
                       f'<circle class="src {role}" cx="{x:.2f}" cy="{y:.2f}" r="5" {stroke}/>'
                       f'<text class="srclabel" x="{x:.2f}" y="{y:.2f}" dx="{dx:.2f}em" dy="{dy:.2f}em" '
                       f'text-anchor="{anchor}">{escape(name)}</text></g>')
    parts.append(f'<g data-font="{SKY_MAP_FONT_PX:g}" font-size="{SKY_MAP_FONT_PX:g}" data-r="5">'
                 + "".join(markers) + "</g>")
    types = sorted({str(s.get("type") or "other") for s in placed},
                   key=lambda t: (SKY_MAP_ROLE_ORDER.index(t) if t in SKY_MAP_ROLE_ORDER else len(SKY_MAP_ROLE_ORDER), t))
    legend = ('<div class="legend">'
              + "".join(f'<span class="badge {escape(t, quote=True)}">{escape(t)}</span>' for t in types) + "</div>")
    caption = (f"Source positions about their mean direction (RA {ra0 / 15:.2f} h, Dec {dec0:+.1f}\u00b0) in an "
               "azimuthal equidistant projection: distances from the centre and directions are true. North up, east "
               "left; dashed lines join each target to its nearest phase calibrator. Scroll to zoom, drag to pan; "
               "point at a source to find it in the table.")
    home = f"0 0 {width} {height}"
    return (f'<figure class="skymap zoommap"><div class="mapbar"><button type="button" data-view="all">All</button>'
            f'</div><svg viewBox="{home}" data-home="all" data-view-all="{home}" preserveAspectRatio="xMidYMid meet" '
            f'role="img" aria-label="Sky positions of the observed sources">{"".join(parts)}</svg>'
            f'<figcaption>{legend}<div class="d">{escape(caption)}</div></figcaption></figure>')


#: Smallest and largest side (degrees) of the square the antenna map opens on, and the margin around the array
#: as a fraction of its extent.
ANTENNA_MAP_MIN_SPAN_DEG = 24.0
ANTENNA_MAP_MAX_SPAN_DEG = 180.0
ANTENNA_MAP_MARGIN = 0.3
#: Size (pixels) the label placement of the antenna map assumes for the map, and the font size it assumes.
ANTENNA_MAP_PIXELS = 400.0
ANTENNA_MAP_FONT_PX = 11.0


def _world_land_path() -> str:
    """SVG path of the land masses in the map's equirectangular frame (see ``data/world_land.json``)."""
    global _WORLD_LAND
    if _WORLD_LAND is None:
        try:
            _WORLD_LAND = json.loads((Path(__file__).parent / "data" / "world_land.json").read_text())["path"]
        except (OSError, ValueError, KeyError) as exc:
            logger.debug("dashboard: no world outline ({})", exc)
            _WORLD_LAND = ""
    return _WORLD_LAND


_WORLD_LAND: Optional[str] = None


def _unwrapped_longitudes(longitudes: list[float]) -> list[float]:
    """Longitudes shifted by whole turns so that the array is contiguous: the largest gap between antennas
    (around the globe) is where the map is cut, so an array across the date line stays in one piece."""
    order = sorted(longitudes)
    gaps = [(order[(i + 1) % len(order)] - order[i]) % 360.0 for i in range(len(order))]
    start = order[(max(range(len(gaps)), key=gaps.__getitem__) + 1) % len(order)] if len(order) > 1 else order[0]
    return [start + (lon - start) % 360.0 for lon in longitudes]


def antenna_map_status(antenna: dict) -> str:
    """``"ok"`` for an antenna with usable data, ``"off"`` for one without (no data, or everything flagged)."""
    fraction = antenna.get("flagged_fraction")
    if not antenna.get("observed", True) or (fraction is not None and fraction >= NO_DATA_FLAGGED_FRACTION):
        return "off"
    return "ok"


def _antenna_map(antennas: list[dict]) -> str:
    """Interactive SVG world map of the antenna positions (empty when no antenna has a known position).

    An equirectangular map in a square frame that opens on the array; the land is drawn three times, a turn
    apart, so panning never runs off its edge. Antennas with usable data are drawn in the accent colour, the
    others (no data, or everything flagged) in light red. Without JavaScript it is a static map; with it the
    wheel zooms, a drag pans, the buttons switch between the array and the whole world, and pointing at an
    antenna highlights its row of the table (and the other way round).
    """
    placed = [a for a in antennas if isinstance(a.get("lat_deg"), (int, float)) and isinstance(a.get("lon_deg"), (int, float))]
    land = _world_land_path()
    if not placed:
        return ""
    xs = [lon + 180.0 for lon in _unwrapped_longitudes([a["lon_deg"] for a in placed])]
    ys = [90.0 - a["lat_deg"] for a in placed]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    size = min(ANTENNA_MAP_MAX_SPAN_DEG, max(ANTENNA_MAP_MIN_SPAN_DEG, span * (1.0 + 2.0 * ANTENNA_MAP_MARGIN)))
    cx, cy = (max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0
    top = min(max(cy - size / 2.0, 0.0), max(0.0, 180.0 - size))
    array_view = (cx - size / 2.0, top, size, size)
    world_view = (cx - 180.0, 0.0, 360.0, 180.0)
    scale = ANTENNA_MAP_PIXELS / size                                # pixels per degree in the opening view
    pixels = [((x - array_view[0]) * scale, (y - array_view[1]) * scale) for x, y in zip(xs, ys)]
    labels = _sky_map_labels([a["name"] for a in placed], pixels, ANTENNA_MAP_PIXELS * 0.72)
    font, radius = ANTENNA_MAP_FONT_PX / scale, 4.5 / scale

    def view(box) -> str:
        return " ".join(f"{v:.3f}" for v in box)

    parts = ['<rect class="ocean" x="-360" y="0" width="1440" height="180"/>']
    if land:
        parts.append(f'<path id="vlbipy-land" class="land" d="{land}" vector-effect="non-scaling-stroke"/>')
        parts += [f'<use href="#vlbipy-land" x="{offset}"/>' for offset in (-360, 360)]
    for lon in range(-360, 1081, 30):
        parts.append(f'<line class="grat" x1="{lon}" y1="0" x2="{lon}" y2="180" vector-effect="non-scaling-stroke"/>')
    for lat in range(30, 180, 30):
        parts.append(f'<line class="grat" x1="-360" y1="{lat}" x2="1080" y2="{lat}" vector-effect="non-scaling-stroke"/>')
    markers = []
    for antenna, x, y, (px, py), (lx, ly, anchor) in zip(placed, xs, ys, pixels, labels):
        status = antenna_map_status(antenna)
        name = str(antenna["name"])
        where = f'{abs(antenna["lat_deg"]):.2f}°{"N" if antenna["lat_deg"] >= 0 else "S"}, ' \
                f'{abs(antenna["lon_deg"]):.2f}°{"E" if antenna["lon_deg"] >= 0 else "W"}'
        state = "observed" if status == "ok" else ("no data" if not antenna.get("observed", True)
                                                    else "no usable signal")
        full = f' ({antenna["fullname"]})' if antenna.get("fullname") and antenna["fullname"] != name else ""
        tip = f"{name}{full}: {where}; {state}"
        dx, dy = (lx - px) / ANTENNA_MAP_FONT_PX, (ly - py) / ANTENNA_MAP_FONT_PX
        markers.append(f'<g class="ant {status}" data-ant="{escape(name, quote=True)}"><title>{escape(tip)}</title>'
                       f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius:.4f}"/>'
                       f'<text x="{x:.3f}" y="{y:.3f}" dx="{dx:.2f}em" dy="{dy:.2f}em" text-anchor="{anchor}">'
                       f'{escape(name)}</text></g>')
    parts.append(f'<g class="ants" font-size="{font:.4f}" data-font="{font:.4f}" data-r="{radius:.4f}">'
                 + "".join(markers) + "</g>")
    n_off = sum(1 for a in placed if antenna_map_status(a) == "off")
    legend = ('<div class="legend"><span class="dot ok"></span>observed'
              + ('<span class="dot off"></span>no data / no usable signal' if n_off else "") + "</div>")
    buttons = ('<div class="mapbar"><button type="button" data-view="array">Array</button>'
               '<button type="button" data-view="world">World</button></div>')
    return (f'<figure class="worldmap zoommap">{buttons}<svg viewBox="{view(array_view)}" data-home="array" '
            f'data-view-array="{view(array_view)}" data-view-world="{view(world_view)}" data-maxw="720" '
            f'preserveAspectRatio="xMidYMid meet" role="img" '
            f'aria-label="Positions of the antennas on Earth">{"".join(parts)}</svg>'
            f'<figcaption>{legend}<div class="d">Antenna positions (equirectangular). Scroll to zoom, drag to '
            'pan; point at an antenna to find it in the table.</div></figcaption></figure>')


def _side_by_side(main: str, side: str) -> str:
    """A table with a figure in a square column on its right; one above the other when the page is narrow."""
    if not side:
        return main
    return f'<div class="split"><div class="split-main">{main}</div><div class="split-side">{side}</div></div>'


#: Labels of the comment severities on the boxes of the Overview page.
CARD_SEVERITY_LABELS = {"problem": "error", "warning": "warning", "note": ""}


def _card(severity: str, kicker: str, body: str, extra: str = "") -> str:
    """One box of the Calibration / Results sections, coloured by severity (note, warning, problem)."""
    severity = severity if severity in CARD_SEVERITY_LABELS else "note"
    label = CARD_SEVERITY_LABELS[severity]
    chip = f'<span class="chip {COMMENT_CHIP_CLASSES[severity]}">{label}</span>' if label else ""
    return (f'<div class="card {severity}{(" " + extra) if extra else ""}"><div class="kicker">'
            f'<span>{kicker}</span>{chip}</div>{body}</div>')


def _key_values(pairs: list[tuple[str, str]]) -> str:
    """A small two-column list of ``(label, value as HTML)`` rows (empty values left out)."""
    rows = "".join(f"<dt>{escape(k)}</dt><dd>{v}</dd>" for k, v in pairs if v)
    return f'<dl class="kv">{rows}</dl>' if rows else ""


def _source_chip(name: str, role: str) -> str:
    """Source name with its role badge."""
    badge = f'<span class="badge {escape(role or "other", quote=True)}">{escape(role or "other")}</span>'
    return f'<span class="srcchip">{badge} <b>{escape(name)}</b></span>' if name else ""


def _calibration_card(comment: dict, roles: dict) -> str:
    """The box of one calibration comment: big number and key facts when the comment carries them; ``roles``
    (``{source: role}``) gives the sources their badge."""
    data, severity, text = comment.get("data") or {}, comment.get("severity", "note"), str(comment.get("text", ""))
    kind = data.get("kind")
    if kind == "flagging":
        fraction = _finite_or_none(data.get("fraction"))
        without = _finite_or_none(data.get("without"))
        excluded = ", ".join(data.get("excluded") or [])
        body = (f'<div class="big">{100 * fraction:.1f}<span class="unit">%</span></div>'
                '<div class="sub">of the cross-correlation data flagged</div>'
                + _key_values([("Without dead antennas",
                                f"{100 * without:.1f}% <span class=\"muted\">(excluding {escape(excluded)})</span>"
                                if without is not None else "")]))
        return _card(severity, "Flagged data", body)
    if kind == "instrumental_delay":
        stage = int(data.get("stage") or 1)
        kicker = "Instrumental delay" + (f" · stage {stage}" if stage > 1 else "")
        body = (f'<div class="big"><span class="unit">scan</span> {escape(str(data.get("scan", "?")))}</div>'
                f'<div class="sub">{_source_chip(str(data.get("source") or ""), roles.get(data.get("source"), ""))}</div>'
                + _key_values([("Reference antenna", f'<span class="mono">{escape(str(data.get("refant") or "-"))}</span>'),
                               ("Applied to", f'<span class="mono">{escape(str(data.get("antennas") or "-"))}</span>')])
                + f'<p class="text">{escape(text)}</p>')
        return _card(severity, kicker, body)
    if kind == "selfcal":
        source = str(data.get("source") or "")
        sentence = text.removeprefix(f"Amplitude self-calibration of {source}: ")
        sentence = sentence[:1].upper() + sentence[1:]
        return _card(severity, "Amplitude self-calibration",
                     f'<div class="sub">{_source_chip(source, roles.get(source, ""))}</div>'
                     f'<p class="text">{escape(sentence)}</p>')
    if kind == "table":
        snr = _finite_or_none(data.get("snr"))
        body = ((f'<div class="big">{snr:.1f}</div><div class="sub">median solution SNR</div>' if snr is not None else "")
                + f'<p class="text">{escape(text)}</p>')
        return _card(severity, f'Calibration table · {escape(str(data.get("table") or ""))}', body)
    return _card(severity, "Calibration", f'<p class="text">{escape(text)}</p>')


#: Peak brightness of a source box: shown as "-" below this SNR, orange below ``RESULT_SOLID_SNR``.
RESULT_MIN_SNR, RESULT_SOLID_SNR = 3.0, 6.0


def _result_card(comment: dict, roles: dict) -> str:
    """The box of one source: its type as the title, its name, the image SNR and the summary sentence.

    The flux density is in the sentence (peak, rms) and not repeated; the offset from the phase centre, when the
    search map found the source away from it, is a line of its own.
    """
    data, severity, text = comment.get("data") or {}, comment.get("severity", "note"), str(comment.get("text", ""))
    if data.get("kind") != "source":
        return _card(severity, "Result", f'<p class="text">{escape(text)}</p>')
    name, role = str(data.get("source") or ""), str(data.get("role") or roles.get(data.get("source"), "other"))
    snr, peak = _finite_or_none(data.get("snr")), _finite_or_none(data.get("peak"))
    if snr is None and data.get("detected") is False:
        figure = '<div class="big word">not detected</div>'
    elif snr is None and peak is None:
        figure = ""
    else:
        # Peak brightness first, the SNR under it on a smaller scale. Below SNR 3 the brightness is not
        # trusted and shown as "-"; between 3 and 6 it is orange.
        if snr is not None and snr < RESULT_MIN_SNR:
            value = "-"
        elif peak is not None:
            mjy = 1e3 * peak
            value = f"{mjy:.0f}" if abs(mjy) >= 100 else f"{mjy:.3g}"
            value += '<span class="unit">mJy/beam</span>'
        else:
            value = ""
        marginal = " orange" if snr is not None and RESULT_MIN_SNR <= snr < RESULT_SOLID_SNR else ""
        figure = f'<div class="big{marginal}">{value}</div>' if value else ""
        if snr is not None:
            label = escape(str(data.get("snr_label") or "SNR"))
            snr_text = f"{snr:.1f}" if snr < 10 else f"{snr:.0f}"
            figure += f'<div class="snrline"><b>{snr_text}</b> {label}</div>'
    offset = _finite_or_none(data.get("offset_mas"))
    where = (f'<div class="sub">{offset:.1f} mas offset from the phase center</div>'
             if offset and data.get("detected") is not False else "")
    role_class = escape(role if role in ROLE_TITLES else "other", quote=True)
    body = (f'<div class="srcname role-{role_class}">{escape(name)}</div>{figure}{where}'
            f'<p class="text">{escape(text)}</p>')
    return _card(severity, escape(ROLE_TITLES.get(role, ROLE_TITLES["other"])), body, extra="result")


#: Order of the calibration boxes: the instrumental-delay scan(s) and the flagged data first, then the rest.
CALIBRATION_CARD_ORDER = ("instrumental_delay", "flagging")


def _calibration_section(ctx: dict) -> str:
    """Boxes of the calibration comments: the instrumental-delay scan(s) and the flagged data first, then the other
    calibration remarks (self-calibration, poor tables); a notice for an old context."""
    comments = ctx.get("comments")
    if comments is None:
        return ('<p class="empty">This report was collected before the general comments existed; '
                'rebuild it with <code>vlbipy report</code>.</p>')
    general = group_comments(comments)["general"]
    roles = {s["name"]: s.get("type", "other") for s in ctx.get("sources") or []}
    chosen = [c for c in general if (c.get("data") or {}).get("kind") != "source"
              and (c.get("category") == "calibration" or (c.get("data") or {}).get("kind") == "flagging")]

    def rank(comment: dict) -> int:
        kind = (comment.get("data") or {}).get("kind")
        return CALIBRATION_CARD_ORDER.index(kind) if kind in CALIBRATION_CARD_ORDER else len(CALIBRATION_CARD_ORDER)

    cards = [_calibration_card(c, roles) for c in sorted(chosen, key=rank)]
    return f'<div class="cards">{"".join(cards)}</div>' if cards else '<p class="empty">Nothing to report.</p>'


def _results_section(ctx: dict) -> str:
    """One box per source with a result, in the order of the source table."""
    comments = ctx.get("comments") or []
    roles = {s["name"]: s.get("type", "other") for s in ctx.get("sources") or []}
    order = list(roles)
    results = [c for c in group_comments(comments)["general"]
               if c.get("category") == "result" and (c.get("data") or {}).get("kind") != "flagging"]
    results.sort(key=lambda c: order.index((c.get("data") or {}).get("source"))
                 if (c.get("data") or {}).get("source") in order else len(order))
    cards = [_result_card(c, roles) for c in results]
    return (f'<div class="cards results">{"".join(cards)}</div>' if cards
            else '<p class="empty">No source has been imaged yet.</p>')


def _fast_phase_alert(ctx: dict) -> str:
    """The red box at the top of the pages: antennas whose phase moves faster than the calibration follows ("" if none)."""
    found = [c for c in ctx.get("comments") or [] if (c.get("data") or {}).get("kind") == "fast_phase"]
    if not found:
        return ""
    names = list(dict.fromkeys(c["antenna"] for c in found))
    rows = "".join(f'<li><b class="mono">{escape(c["antenna"])}</b>: {escape(c["text"])}</li>' for c in found)
    return (f'<div class="alert" role="alert"><div class="alert-title">&#9888; Strong warning: the phase of '
            f'{escape(join_names(names))} changes within the scans, faster than the calibration follows</div>'
            f'<ul>{rows}</ul></div>')


def render_overview(ctx: dict, html_dir: Path) -> str:
    """Overview tab: observation facts, antennas (with their map), sources (with their sky map) and the scan grid."""
    obs = ctx["observation"]
    facts = [("Observing date", obs["date"]), ("Start (UTC)", obs["start_utc"]), ("End (UTC)", obs["end_utc"]),
             ("Duration", f'{obs["duration_hours"]} h'), ("Reference frequency", f'{obs["ref_freq_ghz"]} GHz'),
             ("Total bandwidth", f'{obs["bandwidth_mhz"]} MHz'), ("Subbands", str(obs["n_subbands"])),
             ("Channels per subband", str(obs["n_channels"])), ("Polarizations", ", ".join(obs["polarizations"]))]
    fact_html = "".join(f'<div class="fact"><div class="k">{escape(k)}</div><div class="v mono">{escape(v)}</div></div>'
                        for k, v in facts if v not in ("", "None GHz", "None MHz"))
    n_sb = max(obs["n_subbands"], 1)
    observed_count = no_data_count = no_signal_count = 0
    ant_rows = []
    for ant in ctx["antennas"]:
        segs = "".join(f'<i class="{"on" if i in ant["subbands"] else ""}" title="subband {i}"></i>' for i in range(n_sb))
        frac = ant["flagged_fraction"]
        if not ant["observed"]:
            no_data_count += 1
            status = '<span class="chip crit">no data</span>'
            health = '<span class="chip crit">no data</span>'
        elif frac is not None and frac >= 1.0:
            no_signal_count += 1
            status = '<span class="chip warn">no signal</span>'
            health = '<span class="chip warn">no signal</span>'
        else:
            observed_count += 1
            status = '<span class="chip good">observed</span>'
            if frac is None:
                health = '<span class="chip mut">not measured</span>'
            else:
                kept = max(0.0, 100 * (1 - frac))
                cls = "crit" if frac >= 0.95 else ("warn" if frac >= 0.7 else "good")
                health = (f'<span class="hbar" title="{kept:.0f}% kept, {100 * frac:.1f}% flagged">'
                          f'<i class="{cls}" style="width:{kept:.0f}%"></i></span> '
                          f'<span class="count">{kept:.0f}% kept</span>')
        ant_rows.append(f'<tr data-ant="{escape(ant["name"], quote=True)}"><td class="num">{ant["id"]}</td>'
                        f'<td class="mono"><b>{escape(ant["name"])}</b></td>'
                        f'<td><span class="sbbar">{segs}</span> <span class="count">{len(ant["subbands"])}/{n_sb}</span></td>'
                        f'<td class="num">{ant["n_scans"]}</td>'
                        f'<td>{status}</td><td>{health}</td></tr>')
    antenna_table = _table(["ID", "Antenna", "Subbands", "Scans", "Status", "Data health"], ant_rows, compact=True)

    frac = ctx["flagging"]["fraction"]
    excluding = ctx["flagging"].get("excluding_dead")
    flagging_parts = []
    if frac is not None:
        flagging_parts.append(f"{frac * 100:.1f}% of recorded cross-correlation visibilities is flagged overall")
    if excluding and excluding.get("fraction") is not None:
        names = ", ".join(excluding.get("excluded_antennas", [])) or "none"
        flagging_parts.append(
            f"{excluding['fraction'] * 100:.1f}% is flagged when antennas with no usable signal are excluded "
            f"(excluded: {names})")
    elif frac is not None and excluding and not excluding.get("available", False):
        flagging_parts.append("the exact baseline-weighted fraction excluding no-signal antennas is unavailable in this older cache")
    flagging_summary = ("; ".join(flagging_parts) + ".") if flagging_parts else "No flagging statistics recorded yet."
    summary = (f"{observed_count} antenna{'s' if observed_count != 1 else ''} observed, "
               f"{no_data_count} with no data, and {no_signal_count} observed but with no usable signal "
               f"(completely flagged). {flagging_summary}")

    src_rows = [f'<tr data-src="{escape(s["name"], quote=True)}"><td><span class="badge {escape(s["type"])}">'
                f'{escape(s["type"])}</span></td>'
                f'<td><b>{escape(s["name"])}</b></td><td class="mono">{escape(str(s["id"]))}</td>'
                f'<td class="mono">{escape(s["ra"])}</td><td class="mono">{escape(s["dec"])}</td>'
                f'<td class="num">{s["n_scans"]}</td></tr>' for s in ctx["sources"]]
    source_table = _table(["Type", "Source", "ID", "RA (J2000)", "Dec (J2000)", "Scans"], src_rows, compact=True)

    body = (_section("observation", "Observation", f'<div class="facts">{fact_html}</div>',
                     "Setup of the observation and the calibration run.")
            + _section("antennas", "Antennas", _side_by_side(antenna_table, _antenna_map(ctx["antennas"])), summary)
            + _section("sources", "Sources", _side_by_side(source_table, _sky_map(ctx["sources"])),
                       count=f'{len(ctx["sources"])}')
            + _section("scans", "Scans", _scan_grid(ctx), count=f'{len(ctx["scans"])}'))
    sections = [("observation", "Observation"), ("antennas", "Antennas"), ("sources", "Sources"), ("scans", "Scans")]
    return _page(ctx, "index", "Overview", sections, body)


def scan_cell(name: str, state: str, snr: Optional[float]) -> tuple[str, str]:
    """CSS class and tooltip of one (scan, antenna) cell of the scan overview grid.

    Parameters
    ----------
    name : str
        Antenna code (tooltip only).
    state : str
        :func:`antenna_scan_state` of the cell.
    snr : float or None
        Fringe SNR when ``state`` is ``"snr"``.

    Returns
    -------
    (str, str)
        A class of :data:`SCAN_CELL_CLASSES` for an SNR (``< 3``, ``3 - 10``, ``>= 10``), else the one
        :data:`SCAN_CELL_STATES` gives the state (empty when the antenna has no data in the scan).
    """
    if state == "snr" and snr is not None:
        return next(cls for bound, cls in SCAN_CELL_CLASSES if snr < bound), f"{name}: SNR {snr:.1f}"
    cls, tip = SCAN_CELL_STATES.get(state, SCAN_CELL_STATES["unsurveyed"])
    return cls, f"{name}: {tip}"


def _scan_grid(ctx: dict) -> str:
    """Scan overview: a row per scan (number, source coloured by its type, start, duration), then one square cell per
    antenna, side by side, coloured by the fringe SNR of that antenna in that scan.

    A cell is empty when the antenna has no data in the scan; an antenna that delivered no data at all has its name
    in red in the header. Old ``dashboard.json`` snapshots without states fall back to value-or-unsurveyed.
    """
    antennas = ctx.get("antennas") or []
    scans = ctx.get("scans") or []
    if not scans:
        return '<p class="empty">No scans recorded.</p>'
    names = [a["name"] for a in antennas]
    dead = {a["name"] for a in antennas if antenna_map_status(a) == "off"}
    head = ['<th>Scan</th><th>Source</th><th>Start (UTC)</th><th>Dur.</th>']
    for name in names:
        tip = f"{name}: no data at all" if name in dead else name
        head.append(f'<th class="sg-ant{" nodata" if name in dead else ""}" title="{escape(tip, quote=True)}">'
                    f'{escape(name)}</th>')
    rows = []
    for scan in scans:
        snrs, states = scan.get("antenna_snrs") or {}, scan.get("antenna_states") or {}
        present = set(scan.get("antennas") or [])
        role = str(scan.get("role") or "other")
        role_class = escape(role if role in ROLE_TITLES else "other", quote=True)
        cells = []
        for name in names:
            snr = _finite_or_none(snrs.get(name))
            state = states.get(name) or ("snr" if snr is not None else ("absent" if name not in present else "unsurveyed"))
            cls, tip = scan_cell(name, state, snr)
            cells.append(f'<td class="sg {cls}" title="{escape(tip, quote=True)}"><i></i></td>')
        rows.append(f'<tr><td class="num">{scan["number"]}</td>'
                    f'<td class="role-{role_class}" title="{escape(role, quote=True)}"><b>{escape(scan["source"])}</b></td>'
                    f'<td class="mono">{escape(scan["start_utc"])}</td><td class="num">{scan["duration_sec"]} s</td>'
                    f'{"".join(cells)}</tr>')
    cols = ('<colgroup><col class="sg-num"><col class="sg-src"><col class="sg-start"><col class="sg-dur">'
            + '<col class="sg-col">' * len(names) + '</colgroup>')
    roles = sorted({str(scan.get("role") or "other") for scan in scans},
                   key=lambda t: (SKY_MAP_ROLE_ORDER.index(t) if t in SKY_MAP_ROLE_ORDER else len(SKY_MAP_ROLE_ORDER), t))
    legend = ('<div class="legend">Fringe SNR: <span class="sgkey sg-bad"></span>&lt; 3 (or no fringe)'
              '<span class="sgkey sg-mid"></span>3 - 10<span class="sgkey sg-good"></span>&gt; 10'
              '<span class="sgkey sg-ref"></span>reference antenna<span class="sgkey sg-data"></span>data, not searched'
              ' · empty = no data · source type: '
              + " · ".join(f'<span class="role-{escape(r if r in ROLE_TITLES else "other", quote=True)}">'
                           f'<b>{escape(ROLE_TITLES.get(r, r))}</b></span>' for r in roles) + '</div>')
    # The antenna columns share what the first four leave; capped so that a small array does not get huge cells.
    width = f"max-width:calc(420px + {len(names)} * 44px)"
    return (legend + f'<div class="scangrid-wrap" style="{width}"><table class="scangrid">{cols}<thead><tr>'
            f'{"".join(head)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _time_evolution_panel(paths: list[Path], html_dir: Path, project_code: str, refants: list[str]) -> str:
    """Time-evolution figures grouped by reference antenna, then ordered by subband.

    Parameters
    ----------
    paths : list of Path
        Files matching :data:`TIME_EVOLUTION_PATTERNS`.
    html_dir : Path
        Directory of the page, for the relative image links.
    project_code : str
        Project code, stripped from the title of a file whose name does not follow the convention.
    refants : list of str
        Reference antenna(s) of the observation; their groups come first, in this order, then the
        other reference antennas alphabetically.

    Returns
    -------
    str
        One heading and figure grid per reference antenna (a trailing "Other" group for names that do
        not parse), or the "empty" notice when there are no files.
    """
    if not paths:
        return '<p class="empty">No plots available for this section.</p>'
    caption = "Raw amplitude and phase vs time per baseline to the reference antenna, coloured by source."
    groups: dict[str, list[tuple[int, Path]]] = {}
    other: list[Path] = []
    for path in paths:
        key = time_evolution_key(path)
        if key is None:
            other.append(path)
        else:
            groups.setdefault(key[0], []).append((key[1], path))
    order = sorted(groups, key=lambda name: (refants.index(name) if name in refants else len(refants), name))
    out = []
    for name in order:
        figures = "".join(_figure(path, html_dir, f"Baselines to {name} · subband {subband}", caption)
                          for subband, path in sorted(groups[name], key=lambda item: (item[0], str(item[1]))))
        out.append(f'<h3>Reference antenna {escape(name)}</h3><div class="grid wide">{figures}</div>')
    if other:
        out.append("<h3>Other</h3>" + _plot_grid(other, html_dir, project_code, caption, wide=True))
    return "".join(out)


def render_diagnostics(ctx: dict, html_dir: Path, plot_root: Path) -> str:
    """Diagnostics tab: the comments, raw auto-correlations, cross-correlations and time evolution, one sub-tab each."""
    code = ctx["project"]
    auto = find_plots(plot_root, AUTOCORR_PATTERNS)
    cross = find_plots(plot_root, CROSSCORR_PATTERNS)
    evolution = find_plots(plot_root, TIME_EVOLUTION_PATTERNS)
    scan_source = {s["number"]: s["source"] for s in ctx["scans"]}

    def per_scan(paths: list[Path], caption: str) -> str:
        groups: dict[int, list[Path]] = {}
        for p in paths:
            groups.setdefault(scan_number_from_name(p) or 0, []).append(p)
        out = []
        for number in sorted(groups):
            label = f"Scan {number} · {scan_source.get(number, '')}".rstrip(" ·") if number else "Unspecified scan"
            out.append(f"<h3>{escape(label)}</h3>" + _plot_grid(groups[number], html_dir, code, caption, wide=True))
        return "".join(out)

    def per_antenna(paths: list[Path], caption: str, prefix: str) -> str:
        """One sub-tab per antenna (array order); the per-scan figures of older runs when there are no others."""
        if not paths:
            return '<p class="empty">No plots available for this section.</p>'
        figures = {antenna_figure_key(p): p for p in paths if antenna_figure_key(p)}
        if not figures:
            return per_scan(paths, caption)
        order = [a["name"] for a in ctx.get("antennas") or []]
        names = sorted(figures, key=lambda name: (name not in order, order.index(name) if name in order else 0, name))
        ids = _panel_ids(prefix, names)
        return _subtabs([(pid, f'<span class="mono">{escape(name)}</span>',
                          f'<div class="grid wide">{_figure(figures[name], html_dir, name, caption)}</div>')
                         for pid, name in zip(ids, names)])

    refants = [name for name in str(ctx.get("refant") or "").split(",") if name]
    tabs = [
        ("diag-comments", "Comments",
         _section("comments", "Comments", _comments_section(ctx),
                  "Issues per antenna and the warnings of the pipeline, derived from the calibration products on "
                  "disk. The same list, with the calibration and the results, opens summary.md.")),
        ("diag-autocorr", "Auto-correlations",
         _section("autocorr", "Auto-correlations",
                  per_antenna(auto, "Amplitude vs frequency on every diagnostic scan (raw data).", "auto"),
                  "Auto-correlation spectra of each antenna, one panel per scan, on the fringe-finder scans (phase "
                  "calibrator when no fringe finder was observed); the panels share the amplitude scale.")),
        ("diag-crosscorr", "Cross-correlations",
         _section("crosscorr", "Cross-correlations to the reference antenna",
                  per_antenna(cross, "Amplitude and phase vs frequency on the baseline to the reference antenna "
                              "of every diagnostic scan (raw data).", "cross"),
                  "Raw cross-correlation spectra of each antenna on its baseline to the reference antenna, one panel "
                  "per scan. The reference antenna has no figure of its own: its baselines are in all the others.")),
        ("diag-time-evolution", "Time evolution",
         _section("time-evolution", "Time evolution", _time_evolution_panel(evolution, html_dir, code, refants),
                  "Raw amplitude and phase versus time over the whole observation for every baseline to a reference "
                  "antenna, coloured by source and vector-averaged over the central channels of one subband. A further "
                  "reference antenna is added when the first one did not observe the whole run or had problems during "
                  "part of it, and a further subband when not every antenna recorded the first one.")),
    ]
    # The sections live in sub-tabs, so there are no in-page anchors for the side navigation.
    return _page(ctx, "diagnostics", "Diagnostics", [], _subtabs(tabs))


def _chain_table(caltables: list[dict]) -> str:
    """Calibration chain table (one row per calibration table applied)."""
    if not caltables:
        return '<p class="empty">No calibration tables recorded yet.</p>'
    rows = []
    for t in caltables:
        snr = t.get("snr") or 0
        chip = ('<span class="chip mut">-</span>' if not snr else
                f'<span class="chip {"good" if snr >= 100 else ("warn" if snr >= 10 else "crit")} mono">{snr:,.0f}</span>')
        rows.append(f'<tr><td class="mono"><b>{escape(str(t.get("cal_type", "")))}</b></td><td>{escape(str(t.get("field", "")))}</td>'
                    f'<td class="mono">{escape(str(t.get("interp", "")))}</td><td>{chip}</td>'
                    f'<td class="mono">{escape(str(t.get("step", "")))}</td><td class="mono">{escape(Path(str(t.get("path", ""))).name)}</td></tr>')
    return _table(["Table", "Field", "Interp", "Median SNR", "Step", "File"], rows)


def _gain_cell(name: str, column: str, gain: Optional[float], extra_class: str = "") -> str:
    """One ``<td>`` of the amplitude-correction table, coloured by :func:`gain_class`.

    Parameters
    ----------
    name : str
        Antenna code (tooltip only).
    column : str
        What the column is, for the tooltip (subband label and frequency, or the median).
    gain : float or None
        Amplitude factor; None renders a neutral dash ("no solution").
    extra_class : str
        Additional css class (``gain-median`` for the summary column).
    """
    value = _finite_or_none(gain)
    classes = f"gain {gain_class(value)}{' ' + extra_class if extra_class else ''}"
    if value is None:
        return f'<td class="{classes}" title="{escape(f"{name} · {column}: no solution")}">&ndash;</td>'
    tip = f"{name} · {column}: x{value:.4f} ({(value - 1.0) * 100:+.1f}%)"
    return f'<td class="{classes}" title="{escape(tip)}">{value:.{GAIN_DECIMALS}f}</td>'


def _frequency_labels(freqs_hz: list) -> list[str]:
    """Column frequencies in MHz with the fewest decimals (0 to 2) that still tell the columns apart.

    ``freqs_hz`` holds one frequency in Hz per column (None when unknown, which gives an empty label).
    """
    values = [_finite_or_none(freq) for freq in freqs_hz]
    known = [value / 1e6 for value in values if value]
    decimals = next((d for d in (0, 1, 2) if len({f"{mhz:.{d}f}" for mhz in known}) == len(known)), 2)
    return [f"{value / 1e6:.{decimals}f} MHz" if value else "" for value in values]


def _gain_table(entry: dict) -> str:
    """Amplitude-correction table of one source: a row per antenna, a column per subband, then the median.

    ``entry`` is one item of ``ctx["gain_corrections"]`` (:func:`gain_correction_entry`). The coloured cells
    touch each other (no borders or row striping, see ``.gaintable`` in the style sheet); the antenna and
    median columns stay in view when a wide table scrolls sideways.
    """
    labels = [str(label) for label in entry.get("subband_labels") or []]
    freqs = (list(entry.get("if_freqs_hz") or []) + [None] * len(labels))[:len(labels)]
    columns, head = [], ['<th class="gain-ant">Antenna</th>']
    for label, freq, short in zip(labels, freqs, _frequency_labels(freqs)):
        freq = _finite_or_none(freq)
        exact = f"{freq / 1e6:.2f}".rstrip("0").rstrip(".") + " MHz" if freq else ""
        columns.append(f"{label} ({exact})" if exact else label)
        head.append(f'<th title="{escape(columns[-1])}">{escape(label)}'
                    f'{f"<small>{escape(short)}</small>" if short else ""}</th>')
    head.append('<th class="gain-median">Median</th>')
    rows = []
    for name in entry.get("antennas") or []:
        values = list((entry.get("gain_per_if") or {}).get(name) or [])[:len(labels)]
        values += [None] * (len(labels) - len(values))
        cells = "".join(_gain_cell(name, column, value) for column, value in zip(columns, values))
        n_solved = sum(1 for value in values if _finite_or_none(value) is not None)
        median = _gain_cell(name, f"median of {n_solved} subband(s)", (entry.get("gain_median") or {}).get(name),
                            "gain-median")
        rows.append(f'<tr><td class="gain-ant mono"><b>{escape(name)}</b></td>{cells}{median}</tr>')
    return (f'<div class="tablewrap gainwrap"><table class="gaintable"><thead><tr>{"".join(head)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _gain_legend() -> str:
    """Colour key of the amplitude-correction table, worded from :data:`GAIN_CELL_CLASSES`."""
    keys, lower = [], 0.0
    for bound, cls in GAIN_CELL_CLASSES:
        if lower == 0.0:
            text = f"within {bound:.0%}"
        elif math.isinf(bound):
            text = f"beyond {lower:.0%}"
        else:
            text = f"{lower:.0%} - {bound:.0%}"
        keys.append(f'<span class="gainkey {cls}">{text}</span>')
        lower = bound
    keys.append('<span class="gainkey gain-none">&ndash; no solution</span>')
    return f'<div class="legend">Correction relative to 1.00: {"".join(keys)}</div>'


def _gain_panel(entry: dict) -> str:
    """Table of one source, a warning when its corrections were not applied, and the file they come from."""
    warning = ('<p><span class="chip warn">computed but not applied to the data</span></p>'
               if entry.get("applied") is False else "")
    note = f'<p class="count">{escape(str(entry["file"]))}</p>' if entry.get("file") else ""
    return warning + _gain_table(entry) + note


def _gain_section(ctx: dict) -> str:
    """Body of the "Amplitude corrections" section: the colour key and one table per self-calibrated source.

    A single source renders as one titled table, several get a sub-tab each. A context without
    ``gain_corrections`` (an older ``dashboard.json``), or with none, renders the "empty" notice.
    """
    totals = [e for e in (ctx.get("gain_total") or []) if isinstance(e, dict) and e.get("antennas")]
    entries = [e for e in (ctx.get("gain_corrections") or []) if isinstance(e, dict) and e.get("antennas")]
    if not entries:
        return '<p class="empty">No amplitude corrections from the self-calibration available.</p>'
    labels, panels, keys = [], [], []
    for entry in totals:
        fields = ", ".join(str(f) for f in entry.get("fields") or [])
        labels.append(f'Total{f" &rarr; {escape(fields)}" if len(totals) > 1 else ""} '
                      f'<span class="badge total">total</span>')
        panels.append(_gain_total_note(entry) + _gain_table(entry))
        keys.append(f"total {fields}")
    for entry in entries:
        source, role = escape(str(entry.get("source", ""))), escape(str(entry.get("role") or "other"))
        labels.append(f'{source} <span class="badge {role}">{role}</span>')
        panels.append(_gain_panel(entry))
        keys.append(str(entry.get("source", "")))
    if len(panels) == 1:
        return _gain_legend() + f"<h3>{labels[0]}</h3>" + panels[0]
    ids = _panel_ids("gains", keys)
    return _gain_legend() + _subtabs(list(zip(ids, labels, panels)))


def _gain_total_note(entry: dict) -> str:
    """What the total multiplies and which fields it applies to."""
    factors = " &times; ".join(f'<span class="mono">{escape(str(f))}</span>' for f in entry.get("factors") or [])
    fields = ", ".join(escape(str(f)) for f in entry.get("fields") or [])
    return (f'<p class="count">Product of every amplitude correction applied to {fields} after the a-priori '
            f'calibration: {factors}. The self-calibration factors are per station and subband, the same for both hands; '
            f'the scalar bandpass sets the hands. Time-dependent curves (selfampt) stay on their own source and '
            f'are not included.</p>')


def _source_tab_label(name: str, role: str) -> str:
    """Sub-tab button of one source: its role badge and its name."""
    badge = f'<span class="badge {escape(role, quote=True)}">{escape(role)}</span> ' if role else ""
    return f"{badge}{escape(name)}"


def _snr_matrix_tabs(ctx: dict, paths: list[Path], html_dir: Path) -> str:
    """The fringe-SNR matrices in one sub-tab per source (sources in the order of the source table)."""
    if not paths:
        return '<p class="empty">No plots available for this section.</p>'
    groups: dict[str, list[tuple[str, Path]]] = {}
    for path in paths:
        source, polarization = snr_matrix_key(path)
        groups.setdefault(source, []).append((polarization, path))
    roles = {s["name"]: s.get("type", "") for s in ctx.get("sources") or []}
    order = list(roles)
    names = sorted(groups, key=lambda name: (name not in order, order.index(name) if name in order else 0, name))
    ids = _panel_ids("snr", [name or "all" for name in names])
    tabs = []
    for panel_id, name in zip(ids, names):
        figures = "".join(_figure(path, html_dir, f"{name or 'All sources'} · {polarization}",
                                  "Fringe SNR per scan of this source (rows) and antenna (columns).")
                          for polarization, path in sorted(groups[name]))
        tabs.append((panel_id, _source_tab_label(name or "All sources", roles.get(name, "")),
                     f'<div class="grid">{figures}</div>'))
    return _subtabs(tabs)


#: Calibration groups whose figures span the whole observation in one wide column: one figure per row.
WIDE_CALIBRATION_GROUPS = {"Multi-band delay (MBD)"}
#: Calibration groups drawn as one sub-tab per fringe parameter (phase/delay/rate) instead of one long grid.
PARAMETER_CALIBRATION_GROUPS = {"Single-band delay (SBD)", "Multi-band delay (MBD)"}


def _parameter_tabs(paths: list[Path], html_dir: Path, project_code: str, wide: bool, prefix: str) -> str:
    """Fringe-table figures (``<code>.<table>.<phase|delay|rate>.png``) in one sub-tab per parameter.

    Parameters
    ----------
    paths : list of Path
        Figures from :func:`find_plots`; a figure whose file name repeats is drawn once.
    html_dir, project_code, wide
        As in :func:`_plot_grid`.
    prefix : str
        Panel-id prefix, unique per section on the page.

    Returns
    -------
    str
        Sub-tabs in phase, delay, rate order (only those with a figure); each shows its tables one after the other,
        the table name being the figure title.
    """
    groups: dict[str, list[Path]] = {}
    for path in paths:
        match = re.search(r"\.(phase|delay|rate)\.png$", path.name)
        groups.setdefault(match.group(1) if match else "other", []).append(path)
    names = [n for n in ("phase", "delay", "rate", "other") if n in groups]
    if not names:
        return '<p class="empty">No plots available for this section.</p>'
    ids = _panel_ids(prefix, names)
    return _subtabs([(pid, escape(name.capitalize()), _plot_grid(groups[name], html_dir, project_code, wide=wide))
                     for pid, name in zip(ids, names)])


def _calibrator_source_tabs(ctx: dict, paths: list[Path], html_dir: Path, project_code: str) -> str:
    """Calibrated spectrum/time-series figures in one sub-tab per source, labelled with its name and role."""
    roles = {s["name"]: s.get("type", "") for s in ctx.get("sources") or []}
    names = sorted(roles, key=len, reverse=True)
    groups: dict[str, list[Path]] = {}
    for path in paths:
        groups.setdefault(plot_source(path, names) or "", []).append(path)
    order = list(roles)
    keys = sorted(groups, key=lambda n: (n not in order, order.index(n) if n in order else 0, n))
    if not keys:
        return '<p class="empty">No plots available for this section.</p>'
    ids = _panel_ids("calsrc", [k or "all" for k in keys])
    return _subtabs([(pid, _source_tab_label(k or "All sources", roles.get(k, "")),
                      _plot_grid(groups[k], html_dir, project_code)) for pid, k in zip(ids, keys)])


def sbd_stage_key(path: Path) -> Optional[tuple[int, int, str]]:
    """``(stage, scan, "before" | "after")`` of an SBD-stage data figure; None for any other file.

    New names say the moment (``sbd_before_...`` in ``plots/raw``, ``sbd_after_...`` in ``plots/calibrated``); the
    ``sbd_stage...`` figures of older runs are "before" in ``plots/raw`` and "after" in ``plots/calibrated``.
    """
    match = re.search(r"\.sbd(?:_(before|after))?_stage(\d+)_scan(\d+)\.timeseries\.png$", path.name)
    if not match:
        return None
    when = match.group(1) or ("after" if path.parent.name == "calibrated" else "before")
    return int(match.group(2)), int(match.group(3)), when


def _sbd_data_pairs(ctx: dict, plot_root: Path, html_dir: Path) -> str:
    """The SBD-stage data as one before/after pair of figures per stage (the legacy names when no new one exists)."""
    paths = find_plots(plot_root, SBD_DATA_PATTERNS["before"] + SBD_DATA_PATTERNS["after"]) \
        or find_plots(plot_root, SBD_DATA_LEGACY_PATTERNS)
    stages: dict[tuple[int, int], dict[str, Path]] = {}
    for path in paths:
        key = sbd_stage_key(path)
        if key is not None:
            stages.setdefault(key[:2], {})[key[2]] = path
    if not stages:
        return '<p class="empty">No plots available for this section.</p>'
    source_of = {scan["number"]: scan["source"] for scan in ctx.get("scans") or []}
    captions = {"before": "Before calibration: raw data", "after": "After calibration: calibrated data"}
    out = []
    for (stage, scan), figures in sorted(stages.items()):
        label = f"Stage {stage} · scan {scan}" + (f" · {source_of[scan]}" if source_of.get(scan) else "")
        pair = "".join(_figure(figures[when], html_dir, captions[when], label) if when in figures
                       else f'<p class="empty">{escape(captions[when])}: not plotted yet.</p>'
                       for when in ("before", "after"))
        out.append(f"<h3>{escape(label)}</h3><div class=\"grid pair\">{pair}</div>")
    return "".join(out)


def render_calibration(ctx: dict, html_dir: Path, plot_root: Path) -> str:
    """Calibration tab: chain table, amplitude corrections, calibration-table plot groups and corner plots."""
    code = ctx["project"]
    sections = [("chain", "Calibration chain"), ("summary", "Instrumental delay and flagging"),
                ("amplitude-corrections", "Amplitude corrections")]
    body = (_section("chain", "Calibration chain", _chain_table(ctx["caltables"]),
                     "Tables solved and applied in order: tsys -> gc -> sbd -> mbd -> bpass, then re-solved.")
            + _section("summary", "Instrumental delay and flagging", _calibration_section(ctx),
                       "The scan(s) the instrumental delay was solved on, how much of the data is flagged, and what "
                       "else the calibration has to say.")
            + _section("amplitude-corrections", "Amplitude corrections", _gain_section(ctx),
                       "Amplitude factor applied to the visibilities of every antenna and subband (1.00 = "
                       "unchanged). Total: the product of every correction that reaches the target fields - the "
                       "scalar bandpass, the fringe finders' self-calibration and the phase-reference source's. "
                       "The other tabs show each self-calibrated source's own factors. The last column is the "
                       "median over the subbands the antenna has a solution in."))
    for title, blurb, patterns in CALIBRATION_GROUPS:
        anchor = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        paths = find_plots(plot_root, patterns)
        sections.append((anchor, title))
        if title == SNR_SURVEY_TITLE:
            content = _snr_matrix_tabs(ctx, paths, html_dir)
        elif title == SBD_DATA_TITLE:
            content = _sbd_data_pairs(ctx, plot_root, html_dir)
        elif title in PARAMETER_CALIBRATION_GROUPS:
            content = _parameter_tabs(paths, html_dir, code, wide=title in WIDE_CALIBRATION_GROUPS, prefix=anchor)
        elif title == CALIBRATOR_PLOTS_TITLE:
            content = _calibrator_source_tabs(ctx, paths, html_dir, code)
        else:
            content = _plot_grid(paths, html_dir, code, wide=len(paths) <= 2 or title in WIDE_CALIBRATION_GROUPS)
        body += _section(anchor, title, content, blurb)
    corner_paths = find_plots(plot_root, ["calibrated/*corner*.png"])
    by_source: dict[str, list[Path]] = {}
    names = sorted((s["name"] for s in ctx["sources"]), key=len, reverse=True)
    for p in corner_paths:
        source = next((n for n in names if f"_{n}." in p.name or f".{n}." in p.name), "all calibrators")
        by_source.setdefault(source, []).append(p)
    if by_source:
        ordered = sorted(by_source.items())
        caption = "Per-baseline time x frequency grid; structure left in a cell is a calibration residual."
        ids = _panel_ids("corner", [source for source, _ in ordered])
        corners = _subtabs([(pid, escape(source), _plot_grid(paths, html_dir, code, caption))
                            for pid, (source, paths) in zip(ids, ordered)])
    else:
        corners = '<p class="empty">No corner plots available.</p>'
    sections.append(("corners", "Calibrator corner plots"))
    body += _section("corners", "Calibrator phases and amplitudes", corners,
                     "Calibrated per-baseline phase and amplitude grids, one sub-tab per source.")
    return _page(ctx, "calibration", "Calibration", sections, body)


def plot_source(path: Path, names: list[str]) -> Optional[str]:
    """Source a plot file belongs to, or None when its name mentions none of ``names``.

    Parameters
    ----------
    path : Path
        Plot file; only its name is inspected.
    names : list of str
        Candidate source names, longest first so ``3C39`` never steals ``3C395``.

    Returns
    -------
    str or None
        Matching source name, None for a file that belongs to no single source.
    """
    return next((n for n in names if f"_{n}." in path.name or f".{n}." in path.name), None)


def _downloads_block(entries: list[dict], html_dir: Path) -> str:
    """Download list for one source's products ("" when nothing exists on disk)."""
    if not entries:
        return ""
    items = []
    for entry in entries:
        href = relative_href(Path(entry["path"]), html_dir)
        tag = ' <span class="chip mut">directory</span>' if entry.get("is_dir") else ""
        size = f' <span class="count">{escape(entry.get("size_human") or "")}</span>' if entry.get("size_human") else ""
        items.append(f'<li><a href="{escape(href)}">{escape(entry["label"])}</a>{tag}{size}'
                     f'<code class="mono dl-path">{escape(entry.get("relpath") or href)}</code></li>')
    return f'<ul class="downloads">{"".join(items)}</ul>'


def _final_source_panel(ctx: dict, html_dir: Path, slug: str, entries: list[dict],
                        groups: list[tuple[str, str, list[Path]]], images: list[Path]) -> str:
    """Body of one source sub-tab: downloads, the FINAL_GROUPS sections that have a plot, then the images.

    A group with nothing for this source is left out rather than shown as an
    empty box: not every final plot exists per source (the total light curve is
    one figure for the whole observation), and five "no plots available" notices
    in every tab would bury the ones that do.
    """
    code = ctx["project"]
    parts = []
    if entries:
        parts.append(_section(f"{slug}-downloads", "Downloads", _downloads_block(entries, html_dir),
                              "Calibrated data and images of this source as written to the project directory."))
    for title, blurb, paths in groups:
        if not paths:
            continue
        anchor = f'{slug}-{re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")}'
        parts.append(_section(anchor, title, _plot_grid(paths, html_dir, code, wide=len(paths) <= 2), blurb))
    if images:
        parts.append(_section(f"{slug}-images", "Images",
                              _plot_grid(images, html_dir, code, "CLEAN images at robust -2 (uniform), 0 and 2 (natural).", wide=True),
                              "CLEAN images with Briggs robust -2 (uniform), 0 and +2 (natural) weighting."))
    return "".join(parts)


def _detected_sources(ctx: dict) -> set[str]:
    """Sources that get fringes: at least one surveyed antenna at >= ``FRINGE_DETECTION_SNR``."""
    detected: set[str] = set()
    for scan in ctx.get("scans") or []:
        if any(v is not None and v >= FRINGE_DETECTION_SNR for v in (scan.get("antenna_snrs") or {}).values()):
            detected.add(scan.get("source") or "")
    detected.discard("")
    return detected


#: Source roles that are calibrators: their plots show even without a fringe detection on them.
_CALIBRATOR_ROLES = {"phasecal", "fringefinder", "calibrator", "phase_calibrator", "fringe_finder"}


def render_final_data(ctx: dict, html_dir: Path, plot_root: Path, image_root: Path) -> str:
    """Final-results tab: one box per imaged source (:func:`_results_section`), then one sub-tab per source with its
    plots, images and downloads.

    Plots are attributed to a source by name (longest source name first); the
    ones naming no source land in a trailing "All sources" sub-tab. A source with
    neither plots nor downloads is skipped.
    """
    names = sorted((s["name"] for s in ctx["sources"]), key=len, reverse=True)
    roles = {s["name"]: s.get("type", "") for s in ctx["sources"]}
    detected = _detected_sources(ctx)
    # A target that does not get fringes draws only noise on a light curve: keep the
    # calibrators' plots and drop its own from the time-series groups.
    gated = {"Light curve per baseline", "Total-amplitude light curve"}
    has_calibrator = any(role in _CALIBRATOR_ROLES for role in roles.values())

    def keep(source: Optional[str], title: str) -> bool:
        if title not in gated:
            return True
        if source is None:      # all-sources panel: it shows the calibrators too
            return bool(detected) or has_calibrator
        return source in detected or roles.get(source, "") in _CALIBRATOR_ROLES

    grouped: list[tuple[str, str, dict[Optional[str], list[Path]]]] = []
    for title, blurb, patterns, fallback in FINAL_GROUPS:
        by_source: dict[Optional[str], list[Path]] = {}
        for path in find_plots(plot_root, patterns) or find_plots(plot_root, fallback):
            source = plot_source(path, names)
            if keep(source, title):
                by_source.setdefault(source, []).append(path)
        grouped.append((title, blurb, by_source))
    images = find_plots(image_root, ["*.images.*.png"]) if image_root.is_dir() else []
    if not images and image_root.is_dir():
        images = find_plots(image_root, ["**/*.png"])
    images_by_source: dict[Optional[str], list[Path]] = {}
    for path in images:
        images_by_source.setdefault(plot_source(path, names), []).append(path)
    downloads = ctx.get("downloads") or {}

    tabs: list[tuple[Optional[str], str]] = []
    for source in ctx["sources"]:
        name = source["name"]
        has_plots = any(by_source.get(name) for _, _, by_source in grouped) or bool(images_by_source.get(name))
        if has_plots or downloads.get(name):
            role = escape(source["type"])
            tabs.append((name, f'{escape(name)} <span class="badge {role}">{role}</span>'))
    if any(by_source.get(None) for _, _, by_source in grouped) or images_by_source.get(None):
        tabs.append((None, "All sources"))
    summary = _section("results", "Results", _results_section(ctx),
                       f"Every imaged source: its peak brightness (mJy/beam) with the SNR of its CLEAN image under it (peak / rms; "
                       f"else the search map's). The brightness is '-' below SNR {RESULT_MIN_SNR:g} and orange below "
                       f"{RESULT_SOLID_SNR:g}. Search map: detected from {SOURCE_DETECTION_SIGMA:g} sigma, a tentative weak "
                       f"detection from {TENTATIVE_DETECTION_SIGMA:g} to {SOURCE_DETECTION_SIGMA:g}.")
    if not tabs:
        body = summary + _section("final", "Per-source products",
                                  '<p class="empty">No final data products available yet.</p>',
                                  "Calibrated visibilities, light curves and images per source.")
        return _page(ctx, "final_data", "Final results", [], body)

    panels = []
    for panel_id, (source, label) in zip(_panel_ids("final", [source or "all-sources" for source, _ in tabs]), tabs):
        groups = [(title, blurb, by_source.get(source) or []) for title, blurb, by_source in grouped]
        panels.append((panel_id, label, _final_source_panel(ctx, html_dir, panel_id, downloads.get(source) or [],
                                                           groups, images_by_source.get(source) or [])))
    return _page(ctx, "final_data", "Final results", [], summary + _subtabs(panels))


def render_pages(ctx: dict, work_dir: Path) -> Path:
    """Write every page plus assets into ``<work_dir>/html`` and return the overview path."""
    html_dir = Path(work_dir) / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    plot_root, image_root = Path(work_dir) / "plots", Path(work_dir) / "images"
    pages = {"index": render_overview(ctx, html_dir), "diagnostics": render_diagnostics(ctx, html_dir, plot_root),
             "calibration": render_calibration(ctx, html_dir, plot_root),
             "final_data": render_final_data(ctx, html_dir, plot_root, image_root)}
    for stem, html in pages.items():
        (html_dir / f"{stem}.html").write_text(html, encoding="utf-8")
    (html_dir / "style.css").write_text(CSS, encoding="utf-8")
    (html_dir / "dashboard.js").write_text(JS, encoding="utf-8")
    (html_dir / "dashboard.json").write_text(json.dumps(ctx, indent=2, default=str), encoding="utf-8")
    logger.info("dashboard: wrote {} page(s) to {}", len(pages), html_dir)
    return html_dir / "index.html"


def refresh_summary(obs, ctx: dict) -> Optional[Path]:
    """Rewrite ``<work_dir>/summary.md`` with the general comments of ``ctx`` as its first section.

    The import step writes the summary before anything is calibrated; this brings it up to date once
    there is something to say, with the very list the Overview page shows.

    Parameters
    ----------
    obs : VLBIObs or Observation
        Observation the context was collected from (its metadata and sources fill the other sections).
    ctx : dict
        Context of :func:`collect`.

    Returns
    -------
    pathlib.Path or None
        The file written; None when there is no metadata to summarise or the write failed (logged, never
        raised: the summary is a report, it must not cost the dashboard).
    """
    observation = _primary_observation(obs)
    metadata = observation.metadata
    if metadata is None:
        return None
    try:
        from .diagnostics import write_summary
        return write_summary(metadata, Path(ctx["work_dir"]) / "summary.md", observation.sources,
                             comments=ctx.get("comments") or [])
    except Exception as exc:  # noqa: BLE001 - reporting only
        logger.warning("dashboard: could not refresh summary.md ({})", exc)
        return None


def build_dashboard(obs, *, flag_statistics: Optional[dict] = None) -> Path:
    """Collect the observation state and render the multi-page dashboard; returns ``html/index.html``.

    Also rewrites ``<work_dir>/summary.md`` (:func:`refresh_summary`) so that its "General Comments" block
    is the list the Overview page was rendered from. This is the one path behind ``Observation.report()``,
    ``vlbipy report`` and :func:`serve_dashboard`.
    """
    ctx = collect(obs, flag_statistics=flag_statistics)
    index = render_pages(ctx, Path(ctx["work_dir"]))
    refresh_summary(obs, ctx)
    return index


def serve_dashboard(obs, *args, **kwargs) -> Path:
    """Build the static dashboard and open it in the default browser."""
    import webbrowser
    index = build_dashboard(obs)
    webbrowser.open(index.as_uri())
    return index
