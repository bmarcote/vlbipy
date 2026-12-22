"""Callable operation namespaces for vlbipy.

Each namespace is bound to a single :class:`~vlbipy.observation.Observation` and
implements the *callable-namespace* pattern: calling the namespace runs its
sensible default, while its methods run explicit variants. For example::

    obs.clean(...)            # default imager ([imaging].imager, difmapy)
    obs.clean.wsclean(...)    # explicit imager
    obs.calibrate()           # full default chain
    obs.calibrate.bandpass()  # one step

Namespaces translate high-level intent into calls on the observation's
:class:`~vlbipy.backends.base.Backend`; they never import a backend library and
never touch the filesystem directly.
"""
from __future__ import annotations

import glob
import json
import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..diagnostics import write_summary
from ..errors import BackendError, EmptySelectionError, StepError
from ..logging_utils import get_logger, headline, warnings
from ..models import CalTable, QualityMetrics
from ..plot_jobs import PlotJob, draw, plot_workers, run_plot_jobs
from ..results import Image, ImageSet, SelfcalResult
from ..sources import Source
from ..tools import natsort_key

logger = get_logger()

#: Flagged-fraction above which a flag step is flagged as an anomaly.
_HIGH_FLAG_FRACTION = 0.3
#: Surveyed scans in which a hand is detected that keep it from being flagged as dead on the scalar bandpass alone.
HAND_DETECTED_SCANS = 2
#: A hand solved in at most this share of the scalar-bandpass solutions of its antenna's other hand is judged on
#: the few it has (:meth:`FlagNamespace._weak_hand_evidence`).
WEAK_HAND_SOLVED_FRACTION = 0.25

TargetLike = Union[str, Source, Image, None]


class Namespace:
    """Base class for operation namespaces bound to one observation.

    Provides discoverability helpers so users can see, interactively, which
    operations a namespace offers (tab-completion lists the public methods, and
    :meth:`operations` / ``repr`` enumerate them explicitly).
    """

    def __init__(self, obs) -> None:
        self._obs = obs

    @property
    def _backend(self):
        return self._obs._backend

    @property
    def _code(self) -> str:
        return self._obs.project_code

    def operations(self) -> list[str]:
        """Return the names of the callable operations this namespace offers."""
        return [name for name in dir(self)
                if not name.startswith("_") and name != "operations"
                and callable(getattr(type(self), name, None))]

    def __repr__(self) -> str:
        return f"<{type(self).__name__} operations: {', '.join(self.operations())}>"

    def _resolve_source_name(self, target: TargetLike) -> str:
        """Resolve a target given as name / Source / Image / None to a source name."""
        if target is None:
            return self._obs.sources.target.name
        if isinstance(target, Image):
            return target.source
        if isinstance(target, Source):
            return target.name
        return str(target)


class ImportDataNamespace(Namespace):
    """Ingest raw data: locate/download, prepare, import to the backend, load metadata."""

    def __call__(self, *, force: bool = False, files=None, **kwargs):
        """Run the default import: find-or-download the raw files, prepare and import them.

        Parameters
        ----------
        force : bool
            Re-run even if already imported (overwrites an existing MS).
        files : str or list, optional
            Explicit FITS-IDI file(s) or a glob pattern; skips find/download.
            Default: ``[import].files``.
        """
        obs = self._obs
        imp_cfg = obs.config.get("import", {})
        files = files or imp_cfg.get("files") or None
        if not obs._state.should_run("import_data", force=force):
            self._warn_ignored_import_options(imp_cfg, files)
            # Skipping the import must not skip *knowing* about the data: a resumed run
            # in a fresh process has no metadata yet, and every later step needs it.
            if obs._metadata is None:
                obs._metadata = obs._load_metadata_cache() or self._load_metadata()
            obs.restrict_sources_to_data()
            return obs.metadata
        scan_gap = imp_cfg.get("scan_gap", 15)
        inputs: list[str] = []
        if self._backend.requires_data_files and self._backend.data.is_imported(self._code) \
                and not self._reimport_wanted(force, files):
            # Product already on disk: the MS is the source from here on, so skip the file
            # search/download entirely. A --scratch run resets it to its as-imported state.
            logger.info("import_data: {} already imported; reading metadata", self._code)
            self._reset_existing_data(imp_cfg)
            self._warn_ignored_import_options({} if self._replace_tsys(imp_cfg) else imp_cfg, files)
        elif self._backend.requires_data_files:
            file_list = self._locate_files(files, imp_cfg)
            options = dict(project_code=self._code, replace_tsys=imp_cfg.get("replace_tsys", False),
                           use_embedded_tsys=imp_cfg.get("use_embedded_tsys", False),
                           obsdate=imp_cfg.get("obsdate") or None, username=imp_cfg.get("username") or None,
                           password=imp_cfg.get("password") or None)
            # The .antab goes into the measurement set where the backend can do that: the raw files stay as they are.
            in_place = self._backend.supports("data", "load_antab")
            file_list = obs._observatory_handler.prepare_for_import(file_list, obs.work_dir, tsys=not in_place,
                                                                    **options)
            if in_place:
                kwargs["antab"] = obs._observatory_handler.antab_to_load(file_list, obs.work_dir, **options)
            # Of several phase centres, the declared target is the one to calibrate with the calibrators; an in-beam
            # source declared as a calibrator stays with it.
            kwargs.setdefault("prefer", [s.name for s in obs.sources.targets])
            kwargs.setdefault("keep", [s.name for s in obs.sources.calibrators])
            kwargs.setdefault("roles", {s.name: s.source_type for s in obs.sources})
            self._backend.data.import_data(self._code, obs.sources.names, scan_gap=scan_gap,
                                           files=file_list, delete=force,
                                           mms=imp_cfg.get("mms", True),
                                           needs_eop=obs._observatory_handler.needs_eop, **kwargs)
            inputs = list(file_list)
        else:
            handler = obs._observatory_handler
            logger.info("import_data: {} {}", handler.name,
                        "auto-download available" if handler.auto_download else "is manual-download only")
            self._backend.data.import_data(self._code, obs.sources.names, scan_gap=scan_gap, **kwargs)
        obs._metadata = self._load_metadata()
        obs.restrict_sources_to_data()
        obs._state.mark_complete("import_data", outputs=[f"{self._code}.ms"], inputs=inputs)
        return obs._metadata

    def _reimport_wanted(self, force: bool, files) -> bool:
        """Whether an existing MS is imported again rather than reused (and reset on --scratch).

        The MS keeps the uncalibrated data and the as-imported flags (``reset_calibration`` returns to
        them), so the raw FITS-IDI files are not needed once it exists and may have been deleted to save
        space. ``--scratch`` (which the CLI also passes as ``force``) therefore resets the MS instead of
        importing again. A forced import (``vlbipy import --force``) re-imports only when the raw files are
        on disk (or given explicitly); it never downloads them again behind the user's back.
        """
        if not force:
            return False
        if self._obs.scratch:
            logger.info("import_data: --scratch with {} already imported: resetting the measurement set to its "
                        "as-imported state instead of importing the raw data again", self._code)
            return False
        obs = self._obs
        if files or obs._observatory_handler.find_data_files(self._code, obs.work_dir):
            return True
        warnings.warn(f"{self._code}: re-import requested but no raw data files are on disk; reusing the existing "
                      "measurement set (delete it, or pass --files, to import from the raw data again)")
        return False

    def _warn_ignored_import_options(self, imp_cfg: dict, files) -> None:
        """Say so when options that only act on a fresh import are given but the data are already in."""
        ignored = [name for name, value in (("--files", files),
                                            ("--replace-tsys", imp_cfg.get("replace_tsys"))) if value]
        if ignored:
            logger.warning("import_data: {} already imported, so {} has no effect; add --force "
                           "(or --from-step import_data) to import the data again",
                           self._code, " and ".join(ignored))

    def _replace_tsys(self, imp_cfg: dict) -> bool:
        """``--replace-tsys`` on data already imported: load the ``.antab`` into them, where the backend can.
        Returns whether the option was dealt with."""
        if not imp_cfg.get("replace_tsys") or not self._backend.supports("data", "load_antab"):
            return False
        handler = self._obs._observatory_handler
        antab = handler.get_antab_file(self._code, self._obs.work_dir)
        if antab:
            self._backend.data.load_antab(self._code, antab, replace=True, fill_bands=handler.fills_tsys_bands)
        else:
            warnings.warn(f"{self._code}: --replace-tsys, but there is no .antab file on disk")
        return True

    def _reset_existing_data(self, imp_cfg: dict) -> None:
        """Clear a previous attempt's flags and corrected data from an existing dataset.

        Flags only ever accumulate, so re-running over a dataset an earlier
        attempt already touched would start from a smaller array than that
        attempt did — and the result would depend on how often the pipeline had
        been run before. Disable with ``[import].reset_existing = false`` when a
        dataset carries hand-made flags that must survive (they are saved as a
        restorable flag version either way).
        """
        if not self._obs.scratch:
            # Resuming: the corrected data and flags are this pipeline's own work in
            # progress, not a previous attempt's leftovers. Clearing them here would
            # silently undo every calibration step already completed.
            logger.info("import_data: resuming, so the existing flags and corrected data "
                        "are kept (use --scratch to start over)")
            return
        if not imp_cfg.get("reset_existing", True):
            logger.info("import_data: keeping the existing flags and corrected data "
                        "([import].reset_existing is false)")
            return
        if not self._backend.supports("data", "reset_calibration"):
            return
        try:
            self._backend.data.reset_calibration(
                self._code, unflag=imp_cfg.get("unflag_existing", True),
                backup_flags=imp_cfg.get("backup_flags", True))
        except Exception as exc:  # noqa: BLE001 - reported as the import's own failure
            # Going on would calibrate on the previous attempt's flags and weights: a --scratch run whose result
            # depends on what ran before is exactly what it exists to prevent, so the project stops here.
            raise BackendError(f"{self._code}: --scratch could not reset the measurement set to its as-imported "
                               f"state ({exc}); it still carries the previous run's flags and weights, so this "
                               "project stops rather than calibrate on them. Run again with --scratch") from exc

    def _load_metadata(self):
        """Read the full observation metadata and enrich it before anything else runs.

        Beyond the backend's own metadata read this fills in source coordinates
        (for sources declared in the config) and per-antenna subband
        participation, so later steps never have to re-query the data. Backends
        that cannot report subband participation are skipped silently.
        """
        obs = self._obs
        metadata = self._backend.data.get_metadata(self._code, obs.sources.names, obs.observatory)
        self._update_source_coordinates(metadata)
        self._update_subband_participation(metadata)
        self._write_summary(metadata)
        self._write_metadata(metadata)
        return metadata

    def _write_metadata(self, metadata) -> None:
        """Persist the metadata to ``<work_dir>/.metadata.json`` so later tools (e.g. the
        dashboard) can rebuild it without re-reading the measurement set."""
        if not metadata or not self._backend.requires_data_files:
            return
        try:
            path = Path(self._obs.work_dir) / ".metadata.json"
            path.write_text(json.dumps(metadata.to_dict()), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - a reporting cache; never abort the import
            warnings.warn(f"{self._code}: could not persist the observation metadata ({exc})")

    def _write_summary(self, metadata) -> None:
        """Write ``<work_dir>/summary.md`` describing what was imported.

        Backends without on-disk products have no work directory to write into,
        and a failure here is a reporting problem, not an import problem, so it
        must never abort a run that otherwise succeeded.
        """
        if not metadata or not self._backend.requires_data_files:
            return
        obs = self._obs
        try:
            write_summary(metadata, Path(obs.work_dir) / "summary.md", obs.sources)
        except Exception as exc:  # noqa: BLE001 - reporting only; the import itself is fine
            warnings.warn(f"{self._code}: could not write the observation summary ({exc})")

    def _update_subband_participation(self, metadata) -> None:
        """Fill Antenna.subbands from the data (heterogeneous arrays record different subsets)."""
        if not metadata or not self._backend.supports("data", "get_subband_participation"):
            return
        try:
            participation = self._backend.data.get_subband_participation(
                self._code, list(metadata.antennas))
        except Exception as exc:  # noqa: BLE001 - inspection detail; never block the import
            warnings.warn(f"{self._code}: could not determine subband participation ({exc})")
            return
        for name, subbands in participation.items():
            if name in metadata.antennas:
                metadata.antennas[name].subbands = subbands
        partial = [f"{n} ({len(s)}/{metadata.freq_setup.n_subbands})"
                   for n, s in participation.items()
                   if s and len(s) < metadata.freq_setup.n_subbands]
        if partial:
            logger.info("heterogeneous array: {} recorded only some subbands", ", ".join(partial))
        self._report_usable_band(metadata)

    def _report_usable_band(self, metadata) -> None:
        """Log the usable band and warn about the subbands and antennas that carry no baseline.

        A subband fewer than two antennas recorded has no cross-correlation, so it cannot be
        fringe-fitted and is excluded from every solve (see
        :attr:`~vlbipy.models.ObsMetadata.usable_subbands`). An antenna whose subbands are all
        of that kind has no baseline at all and cannot be calibrated.
        """
        unusable = metadata.unusable_subbands
        if not unusable:
            return
        per_subband = metadata.antennas_per_subband()
        detail = ", ".join(f"{spw} ({', '.join(per_subband[spw]) or 'no antenna'})" for spw in unusable)
        warnings.anomaly(f"{self._code}: subband(s) {detail} have fewer than two antennas, so they carry no "
                         f"baseline; the usable band is subband(s) {list(metadata.usable_subbands)} of "
                         f"{metadata.freq_setup.n_subbands} and every solve is restricted to it")
        usable = set(metadata.usable_subbands)
        for antenna in metadata.observed_antennas:
            if antenna.subbands and not usable & set(antenna.subbands):
                warnings.anomaly(f"{self._code}: {antenna.name} recorded only subband(s) "
                                 f"{list(antenna.subbands)}, which no other antenna recorded: it has no "
                                 f"baseline and cannot be calibrated")

    def _locate_files(self, files, imp_cfg: dict) -> list[str]:
        """Resolve the raw data files: explicit argument, disk search, or archive download."""
        obs = self._obs
        Path(obs.work_dir).mkdir(parents=True, exist_ok=True)
        if files:
            if isinstance(files, (str, Path)):
                expanded = sorted(glob.glob(str(files)), key=natsort_key)
                if not expanded:
                    raise FileNotFoundError(f"no files match {files!r}")
                return expanded
            return [str(f) for f in files]
        handler = obs._observatory_handler
        found = handler.find_data_files(self._code, obs.work_dir)
        if found:
            logger.info("import_data: found {} raw data file(s) in {}", len(found), Path(found[0]).parent)
            return found
        if not handler.auto_download:
            raise Exception(f"no raw data found in {obs.work_dir} and {handler.name} has no "
                              f"auto-download. {handler.manual_download_instructions()}")
        headline("import_data: no raw data of {} in {}; downloading them from the {}", self._code, obs.work_dir,
                 handler.archive_name or f"{handler.name} archive")
        return handler.download_data(self._code, obs.work_dir,
                                     obsdate=imp_cfg.get("obsdate") or None,
                                     username=imp_cfg.get("username") or None,
                                     password=imp_cfg.get("password") or None)

    def _update_source_coordinates(self, metadata) -> None:
        """Fill in source coordinates from the data for sources declared in the config."""
        if not metadata or not metadata.source_coords:
            return
        from astropy import coordinates as coord
        for source in self._obs.sources:
            radec = metadata.source_coords.get(source.name)
            if radec is not None and source.coordinates is None:
                source.coordinates = coord.SkyCoord(ra=radec[0], dec=radec[1], unit="deg")

    def from_fitsidi(self, files, **kwargs):
        """Import from explicit FITS-IDI file(s) (list, single path, or glob pattern)."""
        logger.info("import_data.from_fitsidi: {}", files)
        return self.__call__(files=files, **kwargs)

    def from_uvfits(self, uvfits, *, force: bool = False, **kwargs):
        """Import from a UVFITS file."""
        obs = self._obs
        if not obs._state.should_run("import_data", force=force):
            return obs.metadata
        logger.info("import_data.from_uvfits: {}", uvfits)
        if self._backend.supports("data", "import_uvfits"):
            self._backend.data.import_uvfits(self._code, str(uvfits), delete=force)
        else:
            self._backend.data.import_data(self._code, obs.sources.names, **kwargs)
        obs._metadata = self._load_metadata()
        obs._state.mark_complete("import_data", outputs=[f"{self._code}.ms"], inputs=[str(uvfits)])
        return obs._metadata

    def from_ms(self, ms, *, force: bool = False, **kwargs):
        """Adopt an already-imported measurement set."""
        obs = self._obs
        if not obs._state.should_run("import_data", force=force):
            return obs.metadata
        logger.info("import_data.from_ms: {}", ms)
        if self._backend.supports("data", "adopt_ms"):
            self._backend.data.adopt_ms(self._code, str(ms))
        else:
            self._backend.data.import_data(self._code, obs.sources.names, **kwargs)
        obs._metadata = self._load_metadata()
        obs._state.mark_complete("import_data", outputs=[str(ms)], inputs=[str(ms)])
        return obs._metadata


def solved_fraction(path: Union[str, Path]) -> Optional[float]:
    """Fraction of the solutions of a calibration table that are not flagged.

    Returns
    -------
    float or None
        0.0 for a table with no rows or every solution flagged; None when the table cannot be read (missing,
        or no FLAG column), so callers can tell "nothing solved" from "unknown".
    """
    from ..solvers.msio import open_table

    try:
        handle = open_table(str(path))
    except Exception as exc:  # noqa: BLE001 - an unreadable table is "unknown", not "empty"
        logger.debug("solved_fraction: cannot open {} ({})", path, exc)
        return None
    try:
        if "FLAG" not in handle.colnames():
            return None
        if handle.nrows() == 0:
            return 0.0
        flags = np.asarray(handle.getcol("FLAG"), dtype=bool)
        return float((~flags).sum()) / float(flags.size) if flags.size else 0.0
    finally:
        handle.close()


def require_solutions(table: CalTable, step: str, project_code: str) -> None:
    """Stop the step when a freshly solved table has no unflagged solution at all.

    Such a table flags every visibility it is applied to, so every later solve that uses it as a prior finds no data
    (RSM06A: a fully flagged bandpass made the sbd2 fringe fit fail with "no solution interval had data"). Failing
    here names the step that actually broke.

    Raises
    ------
    StepError
        When :func:`solved_fraction` is 0.
    """
    fraction = solved_fraction(table.path)
    if fraction is None:
        return
    logger.debug("{}: {} has {:.1%} of its solutions unflagged", step, Path(table.path).name, fraction)
    if fraction == 0.0:
        raise StepError(step, f"{project_code}: every solution in {Path(table.path).name} is flagged, so applying it "
                              "would flag all the data; check the tables applied before it (the log of this step "
                              "says which antennas lacked a solution)")


def _fmt(value) -> str:
    """A number for the log, or ``-``."""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return "-"


def _antennas_with_data(metadata) -> list[str]:
    """The names of the antennas that recorded data. An antenna table lists every station of the schedule: some
    recorded nothing (a sub-array that did not join, a station that failed). When the import could not tell
    (no antenna marked as observed), every listed antenna counts."""
    if metadata is None:
        return []
    observed = [a.name for a in (getattr(metadata, "observed_antennas", None) or [])]
    return observed or list(metadata.antennas or [])


def emerlin_antennas(obs) -> list[str]:
    """The e-MERLIN antennas of the array whose amplitudes the ``emgain`` table set, as named in the data: the
    outstations and Jb, or only the outstations with ``[calibration.emerlin].hold_reference``. Empty without an
    ``emgain`` table in the chain. Self-calibration holds their amplitudes."""
    table = next((t for t in obs.gaintables if t.cal_type == "emgain"), None)
    if table is None:
        return []
    names = list(obs.metadata.antennas) if obs.metadata else []
    outstations = {s.lower() for s in CalibrateNamespace.EMERLIN_OUTSTATIONS}
    chosen = [n for n in names if n.lower() in outstations]
    if not obs.config.get("calibration", {}).get("emerlin", {}).get("hold_reference", False):
        reference = CalibrateNamespace.EMERLIN_REFERENCE.lower()
        chosen += [n for n in names if n.lower().startswith(reference)][:1]
    # Only the antennas the table actually solved are set against the flux calibrator. The record next to the
    # table lists them (``factors``); the others it holds at unit gain (``filled``), at their a-priori amplitudes.
    # Holding those would pin the whole array to one station's a-priori calibration: with no e-MERLIN data on 3C286
    # to solve on, Jb was held - its ANTAB 3x off - and every other station was scaled x0.57.
    record = Path(f"{getattr(table, 'path', '') or ''}.json")
    if getattr(table, "path", "") and record.is_file():
        try:
            solved = {str(name).lower() for name in (json.loads(record.read_text()).get("factors") or {})}
        except (OSError, ValueError):
            solved = None
        if solved is not None:
            held = [n for n in chosen if n.lower() in solved]
            dropped = [n for n in chosen if n.lower() not in solved]
            if dropped:
                logger.warning("e-MERLIN flux scale: {} not solved against the flux calibrator; self-calibration "
                               "does not hold {}", ", ".join(dropped), "them" if len(dropped) > 1 else "it")
            return held
    return chosen


class CalibrateNamespace(Namespace):
    """Calibration: a-priori, single-band delay, bandpass, global fringe fit, apply."""

    def __call__(self, *, force: bool = False) -> list[CalTable]:
        """The pipeline's first calibration pass: a-priori amplitudes, :meth:`instrumental` (delays, fringe fit,
        bandpass, delays again), apply. The pipeline flags in between and solves again on the cleaner data:
        ``obs.run(to_step=...)`` runs it up to any step."""
        self.a_priori(force=force)
        self.instrumental(force=force)
        self.apply(force=force)
        return self._obs.gaintables

    def a_priori(self, *, force: bool = False, smooth: Optional[bool] = None,
                 plot: Optional[bool] = None) -> list[CalTable]:
        """A-priori calibration: gencal Tsys + gain curve (+ ACCOR and EOP for VLBA/LBA).

        For DiFX data (``needs_accor``) the correlator amplitude correction is
        solved first from the autocorrelations (``accor`` + ``smoothcal``,
        ``[calibration.accor]``), which are flagged only afterwards.

        Refuses to run unless the measurement set actually carries Tsys and
        gain-curve data (those come from the ``.antab`` at import time). The
        resulting tables are then de-spiked and, when needed, smoothed, and
        plotted per antenna.

        Parameters
        ----------
        force : bool
            Re-run even if the step already completed.
        smooth : bool, optional
            Clean outliers out of the Tsys table (default ``[calibration].smooth_tsys``).
        plot : bool, optional
            Plot each produced table (default True).
        """
        obs = self._obs
        if not obs._state.should_run("a_priori", force=force):
            return obs.gaintables
        cal_cfg = obs.config.get("calibration", {})
        handler = obs._observatory_handler
        antab = handler.get_antab_file(self._code, obs.work_dir)
        accor_cfg = dict(cal_cfg.get("accor", {}))
        needs_accor = bool(handler.needs_accor and accor_cfg.pop("enabled", True))
        freq_ghz = obs.metadata.freq_setup.freq_ghz if obs.metadata and obs.metadata.freq_setup else 0.0
        # The ionosphere matters below ~8 GHz for every array; the table is only
        # produced by the native solver (CASA's TECOR sign is buggy).
        needs_tec = bool(cal_cfg.get("ionos", True) and freq_ghz and
                         freq_ghz < float(cal_cfg.get("ionos_max_ghz", 8.0)))
        tables = self._backend.calibrate.a_priori(
            self._code, obs.calibrator_field, needs_eop=handler.needs_eop,
            eop_file=cal_cfg.get("eop_file") or None, antab=antab,
            needs_accor=needs_accor, accor=accor_cfg, needs_tec=needs_tec)
        if needs_accor and obs._state.status("flag_autocorr") != "done":
            # flag.apriori left the autocorrelations for accor; it has used them now.
            obs.flag.autocorr(force=force)
        if smooth if smooth is not None else cal_cfg.get("smooth_tsys", True):
            tables = [self._smooth_table(table, cal_cfg) for table in tables]
        tables = self._autocorr_level(tables, cal_cfg)
        for table in tables:
            obs.add_gaintable(table, "a_priori")
        if plot is not False:
            for table in tables:
                obs.plot.caltable(table)
        obs._state.mark_complete("a_priori", outputs=[t.cal_type for t in tables])
        return tables

    def _autocorr_level(self, tables: list[CalTable], cal_cfg: dict) -> list[CalTable]:
        """Add the autocorrelation level table and level the Tsys across subbands (``[calibration.autocorr_level]``).

        Runs after the Tsys repair, on the repaired table. Skipped (with the tables unchanged) when disabled, when
        the backend cannot do it, or when it fails: it is a refinement of the a-priori calibration, not a
        requirement.
        """
        cfg = dict(cal_cfg.get("autocorr_level", {}))
        if not cfg.pop("enabled", True) or not self._backend.supports("calibrate", "autocorr_level"):
            return tables
        tsys = next((t for t in tables if t.cal_type == "tsys"), None)
        try:
            table = self._backend.calibrate.autocorr_level(self._code, self._obs.calibrator_field, tsys=tsys, **cfg)
        except Exception as exc:  # noqa: BLE001 - the a-priori calibration stands without it
            warnings.warn(f"{self._code}: the autocorrelation level correction failed ({exc}); continuing "
                          "without it")
            return tables
        return tables + [table] if table is not None else tables

    def _smooth_table(self, table: CalTable, cal_cfg: dict) -> CalTable:
        """De-spike one a-priori table, leaving it untouched if the backend cannot smooth.

        With the AI mode on and a pre-diagnostic on disk, the Tsys table is repaired instead
        (:meth:`vlbipy.ai.namespace.AINamespace.repair_tsys`): noisy hands follow their partner, spurious
        subband levels are rescaled, an absorbing atmosphere is accounted for, and each series is smoothed
        with the window its raw-data check calls for, across fields unless the source raises the Tsys.
        """
        if table.cal_type == "tsys" and self._obs.ai.repair_tsys(table) is not None:
            return table
        if table.cal_type != "tsys" or not self._backend.supports("calibrate", "smooth"):
            return table
        smooth_cfg = {"threshold": cal_cfg.get("tsys_outlier_sigma", 6.0),
                      "max_passes": cal_cfg.get("tsys_smooth_passes", 3)}
        smooth_cfg.update(cal_cfg.get("tsys_smooth", {}))
        return self._backend.calibrate.smooth(self._code, table, **smooth_cfg)

    def select_calibration_data(self, *, min_snr: Optional[float] = None) -> tuple[list[str], list[int]]:
        """Choose the antennas and scan(s) the instrumental calibration is solved on.

        Antennas must have been detected above ``min_snr`` (partial-band antennas
        included); scans are then picked so that all of those antennas are
        detected, using several linked scans when no single one covers the array.
        The survey behind it only sees the usable band — the subbands at least two
        antennas recorded — and the sources it runs on are the declared roles, or
        every observed source when no role is declared (see
        :meth:`_calibration_source_groups`).

        Returns
        -------
        tuple
            ``(antenna names best-first, scan numbers)``.
        """
        from ..selection import plan_sbd_stages, select_antennas, without_weak_detections

        obs = self._obs
        # The source roles first, also when the selection below is reused: those inferred from the data on the
        # first pass (.source_roles.json) are what make a fringe finder of an undeclared source. A run resumed
        # after this step (--from-step fringefit) otherwise solved the delays on the phase calibrator alone and
        # left the bandpass on the fringe finder without them (RSM06B: 100% flagged).
        self.infer_source_roles()
        # Decide the antenna/scan set once — on the first (cleanest) pass — and reuse it for
        # every later pass. Re-surveying on the progressively flagged data of a second/third
        # pass lets the detectable set shrink (e.g. 8 -> 6 -> 2 antennas on a sparse fringe
        # finder), and applycal (calflagstrict) then flags every antenna the shrunken solution
        # no longer covers — silently deleting good antennas. The calibratable array is a
        # property of the observation, not something a later pass should re-litigate on
        # dirtier data.
        if obs.cal_selection is not None:
            antennas, scans = obs.cal_selection
            # The one thing that reopens it: an antenna whose own stage scan has been flagged away.
            replanned = self._replan_lost_antennas(antennas, scans)
            if replanned is not None:
                return replanned
            logger.info("select_calibration_data: reusing the instrumental selection fixed on the "
                        "first pass — {} antenna(s) {} on scan(s) {} (not re-surveying the now-flagged "
                        "data)", len(antennas), ",".join(antennas), scans)
            return antennas, scans
        cal_cfg = obs.config.get("calibration", {})
        threshold = min_snr if min_snr is not None else cal_cfg.get("detection_snr", 7.0)
        # Survey one source group at a time, in the order the calibration falls back
        # through them. The fringe finder is both the right source to solve on and
        # usually the one with fewest scans, so this avoids fringe-fitting every
        # phase-calibrator scan just to end up not using any of them.
        attempted, best = [], (0.0, "")
        for names in self._calibration_source_groups():
            attempted.extend(names)
            survey = self.scan_snr(field=",".join(names))
            ranked = survey.rank_antennas()
            best = max([best] + [(snr, name) for name, snr in ranked if snr == snr and snr != float("inf")])
            antennas = select_antennas(survey, obs.metadata, min_snr=threshold)
            if not antennas:
                logger.info("select_calibration_data: no antenna qualifies on {}; trying the "
                            "next source group", ",".join(names))
                continue
            # Detected is not the same as on source: do not solve an antenna on a scan where it
            # sits far below its own level in the other scans.
            planning, _ = without_weak_detections(survey, self._weak_in_scans(names, survey), min_snr=threshold)
            stages = plan_sbd_stages(planning, antennas, min_snr=threshold, sources=names, metadata=obs.metadata)
            scans = [stage["scan"] for stage in stages]
            if scans:
                obs.set_cal_selection(antennas, scans, stages)
                logger.info("select_calibration_data: fixed the instrumental selection for the whole "
                            "run — {} antenna(s) {} on scan(s) {}; every pass solves on this set",
                            len(antennas), ",".join(antennas), scans)
                return antennas, scans
        best_snr, best_antenna = best
        detected = f"the best was {best_antenna} at {best_snr:.1f}" if best_antenna else "nothing was detected at all"
        usable = list(obs.metadata.usable_subbands) if obs.metadata else []
        band = f"subband(s) {usable} of {obs.metadata.freq_setup.n_subbands}" if obs.metadata else "unknown"
        raise StepError("select_calibration_data",
                        f"{self._code}: no scan on {', '.join(attempted)} detects an antenna above "
                        f"{threshold:g} sigma ({detected}); the usable band is {band}. Lower "
                        f"calibration.detection_snr or check the flagging; cannot solve the instrumental delay")

    def _weak_in_scans(self, names: list[str], survey) -> dict[int, list[str]]:
        """Scans of the survey in which an antenna is far below its own level in the other scans.

        The survey's fringe SNR cannot tell: an antenna in a sidelobe of a bright
        fringe finder is still detected, at nearly the same SNR (EM163 scan 103: CM
        at 6% of its amplitude, SNR 105/170 against 147/252 and 187/224 in its good
        scans). The raw amplitudes can. They are read per source for the surveyed
        scans (:meth:`read_baseline_timeline` with ``delay_search``, since nothing is
        fringe-fitted yet) and compared between scans of the same baseline
        (:func:`vlbipy.statistics.weak_scans_per_antenna`).
        ``[calibration].weak_scan_level`` (default 0.3; 0 disables) is the fraction of
        its best scan below which an antenna is not solved on a scan.

        Returns
        -------
        dict
            ``{scan: [antennas]}``; empty when the backend cannot read the data this
            way, when it is disabled, or when no source has two surveyed scans.
        """
        from ..statistics import weak_scans_per_antenna

        obs = self._obs
        level = float(obs.config.get("calibration", {}).get("weak_scan_level", 0.3))
        if level <= 0 or not self._backend.supports("data", "read_baseline_timeline"):
            return {}
        weak: dict[int, list[str]] = {}
        for field in names:
            scans = [scan for scan, source in zip(survey.scan_numbers, survey.scan_sources) if source == field]
            if len(scans) < 2:
                continue
            try:
                data = self._backend.data.read_baseline_timeline(self._code, field=field, column="data",
                                                                 delay_search=True, scans=scans, metadata=obs.metadata)
            except BackendError as exc:
                logger.info("scan selection: could not compare the amplitudes of {} between scans ({})", field, exc)
                continue
            found = weak_scans_per_antenna(data["amplitude"], data["scans"], level=level)
            for index, name in enumerate(data["antennas"]):
                for position in found["weak"][index].nonzero()[0]:
                    scan = int(found["scans"][position])
                    weak.setdefault(scan, []).append(name)
                    logger.info("scan selection: {} is at {:.0%} of its own best scan in scan {} of {}; not on "
                                "source there, whatever its fringe SNR", name, found["gains"][index][position],
                                scan, field)
        return weak

    def _replan_lost_antennas(self, antennas: list[str], scans: list[int], *,
                              limit: float = 0.95) -> Optional[tuple[list[str], list[int]]]:
        """Re-plan the instrumental stages when flagging has emptied an antenna's stage scan.

        The selection is fixed on the first pass and deliberately not re-surveyed
        afterwards. That leaves one hole: an antenna whose data in the scan it is
        solved on gets flagged later. EM163: CM was detected in the chosen
        fringe-finder scan, but at 6% of its amplitude (off source for the whole
        scan; the fringe SNR barely shows it), and the off-source flagging rightly
        removed it there. With the plan unchanged it then has no single-band delay
        or bandpass, and applycal flags *all* its data. Such an antenna is given
        another scan (:func:`vlbipy.selection.amend_sbd_stages`); the others keep
        theirs, and the antenna set does not change.

        Parameters
        ----------
        antennas, scans
            The selection in use.
        limit : float
            An antenna counts as lost in a scan when at least this fraction of the
            data it recorded there is flagged.

        Returns
        -------
        tuple or None
            The new ``(antennas, scans)``, also persisted; None when no antenna lost
            its scan (or the backend cannot count flags per scan).
        """
        from ..selection import amend_sbd_stages, plan_sbd_stages, without_weak_detections

        obs = self._obs
        stages = obs.cal_stages
        if not stages or [stage["scan"] for stage in stages] != list(scans):
            return None
        if not self._backend.supports("flag", "summary"):
            return None
        lost: dict[int, list[str]] = {}
        for stage in stages:
            scan = int(stage["scan"])
            try:
                # All flags count here, a-priori ones too: the question is what data the scan has left.
                counts = self._backend.flag.summary(self._code, where=f"SCAN_NUMBER == {scan}",
                                                    exclude_apriori=False).get("antenna", {})
            except BackendError as exc:
                logger.warning("select_calibration_data: could not count the flags of scan {} ({}); keeping the "
                               "selection as it is", scan, exc)
                return None
            for name in dict.fromkeys([*stage["antennas"], stage["refant"]]):
                entry = counts.get(name)
                if entry and entry["observable"] and entry["fraction"] >= limit and name not in lost.get(scan, []):
                    lost.setdefault(scan, []).append(name)
        if not lost:
            return None
        described = "; ".join(f"{', '.join(names)} in scan {scan}" for scan, names in sorted(lost.items()))
        source_of = {scan.scan_number: scan.source for scan in obs.metadata.scans} if obs.metadata else {}
        used = {source_of.get(int(scan)) for scan in scans}
        names = next((group for group in self._calibration_source_groups() if used & set(group)), [])
        if not names:
            warnings.anomaly(f"{self._code}: flagging left no data for {described}, and the sources of the "
                             "instrumental selection are unknown; those antennas will have no instrumental solution")
            return None
        threshold = obs.config.get("calibration", {}).get("detection_snr", 7.0)
        logger.info("select_calibration_data: flagging left no data for {}; looking for another scan on {}",
                    described, ",".join(names))
        survey = self.scan_snr(field=",".join(names), force=True)
        survey, _ = without_weak_detections(survey, self._weak_in_scans(names, survey), min_snr=threshold)
        amended = amend_sbd_stages(stages, survey, lost, min_snr=threshold, sources=names, metadata=obs.metadata)
        if not amended:
            # A stage lost its own reference antenna, so nothing of the chain can be kept.
            amended = plan_sbd_stages(survey, antennas, min_snr=threshold, sources=names, metadata=obs.metadata)
        if not amended:
            warnings.anomaly(f"{self._code}: flagging left no data for {described} and no scan on "
                             f"{', '.join(names)} can replace it; keeping the selection as it is")
            return None
        new_scans = [stage["scan"] for stage in amended]
        unsolved = sorted(set(antennas) - {name for stage in amended for name in stage["antennas"]})
        if unsolved:
            warnings.anomaly(f"{self._code}: {', '.join(unsolved)} lost the scan of the instrumental calibration "
                             "to flagging and no other scan detects them; all their data will be flagged on apply")
        obs.set_cal_selection(antennas, new_scans, amended)
        logger.info("select_calibration_data: instrumental selection re-planned for the antennas that lost "
                    "their scan — {} antenna(s) on scan(s) {}", len(antennas), new_scans)
        return antennas, new_scans

    def reuse_source_roles(self) -> dict:
        """Adopt the roles an earlier run inferred (:data:`~vlbipy.observation.SOURCE_ROLES_FILENAME`) for the
        observed sources without a declared one; no survey. Returns the roles adopted.

        Run at the start of every run: the inference itself sits in the first calibration step, and a run resumed
        after it (``--from-step emerlin_scale``, EM178) otherwise had no fringe finders, so self-calibration
        went straight to the phase calibrator.
        """
        obs = self._obs
        if obs.metadata is None:
            return {}
        missing = [name for name in (obs.metadata.source_names or []) if name and name not in obs.sources]
        if not missing:
            return {}
        stored, stored_phaseref = obs.load_source_roles()
        reusable = {name: role for name, role in stored.items() if name in missing}
        if reusable:
            logger.info("source roles: reusing the roles inferred on an earlier run ({})",
                        ", ".join(f"{n} = {r.value}" for n, r in reusable.items()))
            obs.adopt_source_roles(reusable, stored_phaseref, persist=False)
        elif getattr(obs, "_stale_source_roles", False):
            # Stored by an earlier version of the inference: infer again from the scan pattern (and the SNR survey
            # on record, if any) - no new survey - so a run resumed after the first calibration step still gives
            # every observed source a role (V589A: J1417-5950, a "target" before, is a check source).
            from ..sources import infer_source_roles as infer
            declared = {s.name: s.source_type for s in obs.sources}
            roles, phaseref = infer(obs.metadata, getattr(obs.metadata, "snr_survey", None), declared=declared)
            reusable = {name: role for name, role in roles.items() if name in missing}
            if reusable:
                obs.adopt_source_roles(reusable, phaseref)
            obs._stale_source_roles = False
        return reusable

    def infer_source_roles(self, *, force: bool = False) -> dict:
        """Give the sources in the data a role when the configuration declares none for them.

        Without a role every field selection falls back to "all sources", and the
        instrumental delay is then solved on whichever scan happens to cover the
        most antennas — possibly a weak target, in which case the fringe fit
        returns nothing above its minimum SNR. The roles are reconstructed from
        the data: the scan pattern and sky positions say which sources form a
        phase-referencing cycle, and a fringe SNR survey over *every* source says
        how well the array detects each one
        (:func:`~vlbipy.sources.infer_source_roles`).

        Nothing happens when every observed source already has a declared role;
        a declared role is never overridden. The survey this runs is the one the
        instrumental selection then reuses, so the extra fringe fit is not
        repeated per source group.

        Parameters
        ----------
        force : bool
            Re-infer even for sources that already have a role (the declared ones
            still win; this only re-runs the survey and the inference).

        Returns
        -------
        dict
            ``{source: SourceType}`` actually adopted (empty when nothing was missing).
        """
        from ..sources import infer_source_roles as infer

        obs = self._obs
        if obs.metadata is None:
            return {}
        observed = [name for name in (obs.metadata.source_names or []) if name]
        missing = [name for name in observed if name not in obs.sources]
        if not missing and not force:
            return {}
        # Inferring the roles costs a fringe fit per surveyed scan, so an earlier run's answer
        # is reused: the roles are a property of the observation, not of a pass. --scratch
        # and force discard it.
        if not force:
            stored, stored_phaseref = obs.load_source_roles()
            reusable = {name: role for name, role in stored.items() if name in missing}
            if reusable and not set(missing) - set(reusable):
                logger.info("source roles: reusing the roles inferred on an earlier run ({})",
                            ", ".join(f"{n} = {r.value}" for n, r in reusable.items()))
                obs.adopt_source_roles(reusable, stored_phaseref, persist=False)
                return reusable
        logger.info("source roles: {} of {} observed source(s) have no declared role ({}); inferring "
                    "them from the data", len(missing), len(observed), ", ".join(missing) or "none")
        survey = None
        try:
            survey = self.scan_snr(field=",".join(observed), scans=self._fair_scan_sample(observed),
                                   max_scans=0)
        except Exception as exc:  # noqa: BLE001 - the structural inference works without a survey
            warnings.warn(f"{self._code}: could not survey every source to rank them by SNR ({exc}); "
                          "inferring the source roles from the scan pattern alone")
        declared = {s.name: s.source_type for s in obs.sources}
        roles, phaseref = infer(obs.metadata, survey, declared=declared)
        obs.adopt_source_roles(roles, phaseref)
        return roles

    def _field_for_scans(self, scans: Optional[list]) -> str:
        """Return the field selection matching the scans the instrumental solve runs on.

        The field and the scan selection are combined by the solver, so they have
        to agree: solving ``field=<fringe finder>`` on a scan the selection took
        from the phase calibrator (because the fringe finder detected nothing)
        selects no data at all, and a staged solve may legitimately take its
        stages from different sources. The sources of the chosen scans are
        therefore what the field is built from, falling back to
        :attr:`~vlbipy.observation.Observation.calibrator_field` when no scan is known.

        Parameters
        ----------
        scans : list or None
            Scan numbers the solve is restricted to.

        Returns
        -------
        str
            Comma-separated source names.
        """
        obs = self._obs
        if not scans or obs.metadata is None:
            return obs.calibrator_field
        wanted = {int(scan) for scan in scans}
        names = [s.source for s in obs.metadata.scans if s.scan_number in wanted and s.source]
        return ",".join(dict.fromkeys(names)) or obs.calibrator_field

    def _fair_scan_sample(self, sources: list[str]) -> list[int]:
        """Return scan numbers spread evenly *within every source*, for the role-ranking survey.

        The ordinary survey sampler spreads its budget over the observation as a
        whole, which can drop a fringe finder's two scans entirely — and a source
        with no row in the survey looks undetected, which is exactly the wrong
        conclusion to draw about the brightest source of the run. Each source
        therefore gets its own even sample.

        Parameters
        ----------
        sources : list of str
            Sources to sample (every observed source).

        Returns
        -------
        list of int
            Scan numbers, sorted; empty when the metadata has no scan.
        """
        obs = self._obs
        budget = int(obs.config.get("calibration", {}).get("snr_max_scans", 24) or 24)
        per_source = max(2, budget // max(1, len(sources)))
        sampled: list[int] = []
        for name in sources:
            scans = [s.scan_number for s in obs.metadata.scans if s.source == name]
            if len(scans) <= per_source:
                sampled.extend(scans)
                continue
            step = len(scans) / float(per_source)
            sampled.extend(scans[min(len(scans) - 1, int(index * step))] for index in range(per_source))
        return sorted(dict.fromkeys(sampled))

    def _calibration_source_groups(self) -> list[list[str]]:
        """Source names to survey for the instrumental solve, best group first.

        Normally the declared roles, tried in the order the calibration falls back through them
        (fringe finders, then phase calibrators, then targets). An observation with no role
        declared at all — an external project with no ``[sources]`` configuration, or one whose
        declared names do not match the data and were all dropped by
        :meth:`~vlbipy.observation.Observation.restrict_sources_to_data` — falls back to every
        source the data holds, because the instrumental delay only needs one bright scan.

        Returns
        -------
        list of list of str
        """
        obs = self._obs
        groups = [[s.name for s in group] for group in
                  (obs.sources.fringe_finders, obs.sources.phase_calibrators, obs.sources.targets) if group]
        if groups:
            return groups
        observed = list(obs.metadata.source_names) if obs.metadata else []
        if not observed:
            raise StepError("select_calibration_data",
                            f"{self._code}: no source has a role (fringe_finders / phase_calibrators / "
                            f"targets) and the metadata lists no source either; declare [sources] in the "
                            f"configuration")
        warnings.anomaly(f"{self._code}: no source has a role (fringe_finders / phase_calibrators / targets) "
                         f"in this observation — check that the [sources] names match the data; surveying "
                         f"every observed source instead: {', '.join(observed)}")
        return [observed]

    def initial_calibration(self, *, force: bool = False, scans: Optional[list] = None,
                            antennas: Optional[list] = None, suffix: str = "sbd") -> CalTable:
        """Single-band delay (instrumental) calibration on the selected scan(s)."""
        obs = self._obs
        step = f"initial_calibration_{suffix}" if suffix != "sbd" else "initial_calibration"
        if not obs._state.should_run(step, force=force):
            return obs._table(suffix)
        # Every fringe fit sees the amplitude calibrator's signal only, whichever step the run resumed from.
        self.flag_amplitude_calibrator_noise()
        if scans is None:
            antennas, scans = self.select_calibration_data()
        cal_cfg = obs.config.get("calibration", {})
        # Drop a table this same step produced before: re-running (e.g. a resumed process,
        # or calling instrumental() again) would otherwise pass the *old* table as one of
        # this solve's own on-the-fly priors while it is being overwritten at the same path.
        obs.drop_gaintables({step})
        # The whole [calibration.sbd] section is forwarded: its keys are the backend
        # function's parameters, so any of them can be tuned without a code change.
        settings = {"channel_fraction": cal_cfg.get("snr_channel_fraction", 0.8)}
        settings.update(cal_cfg.get("sbd", {}))
        # The stage plan (one scan per stage, chained through a shared antenna) is what
        # makes the delay a single time-constant solution per antenna; without a plan
        # (explicit scans from the caller) every scan is solved in one stage.
        stages = obs.cal_stages if obs.cal_stages and [st["scan"] for st in obs.cal_stages] == list(scans) else []
        table = self._solve_sbd(antennas, list(scans), stages, suffix, settings, cal_cfg)
        require_solutions(table, step, self._code)
        if suffix == "sbd":
            # The raw data of the scans the instrumental delay was solved on; "after" follows the apply step.
            self.plot_sbd_stages("before", antennas=antennas)
        obs.add_gaintable(table, step)
        obs._state.mark_complete(step, outputs=[suffix])
        return table

    def _solve_sbd(self, antennas: Optional[list], scans: list, stages: list[dict], suffix: str, settings: dict,
                   cal_cfg: dict) -> CalTable:
        """Solve the single-band delay, moving off any stage scan that turns out to hold no usable data.

        The stage scans are chosen from the fringe-SNR survey, but the solve sees the data through the calibration
        chain so far: the flags added since the survey, and any prior whose solutions are flagged on that scan, can
        leave a planned scan with nothing at all (RSM06A, sbd2 on scan 1 of J1512-0905). Such a scan is taken out
        of the survey and the stages are planned again, for as long as there are candidate scans; the new plan is
        persisted, so later passes solve on it too. Only when no scan is left does the step fail.

        Returns
        -------
        CalTable
            The solved table.
        """
        obs = self._obs
        excluded: list[int] = []
        while True:
            try:
                table = self._backend.calibrate.initial_calibration(
                    self._code, self._field_for_scans(scans), ",".join(antennas or []) or obs.refant,
                    scans=scans, stages=stages, gaintable=list(obs.gaintables), metadata=obs.metadata,
                    suffix=suffix, callib=cal_cfg.get("callib", False), **settings)
                if excluded:
                    # Persisted only now: a plan that never solved must not outlive this run.
                    obs.set_cal_selection(list(antennas), list(scans), stages)
                return table
            except EmptySelectionError as exc:
                failed = exc.scan if exc.scan is not None else (int(scans[0]) if len(scans) == 1 else None)
                if failed is None or failed in excluded or not antennas:
                    raise
                excluded.append(int(failed))
                replanned = self._replan_without_scans(list(antennas), list(scans), excluded)
                if replanned is None:
                    raise StepError(f"initial_calibration_{suffix}",
                                    f"{self._code}: no usable data left in scan(s) {excluded} for the {suffix} "
                                    f"solve, and no other scan detects the antennas ({exc})") from exc
                warnings.warn(f"{self._code}: the {suffix} solve found no usable data in scan {failed}; solving on "
                              f"scan(s) {replanned[1]} instead ({exc})")
                antennas, scans, stages = replanned

    def _replan_without_scans(self, antennas: list[str], scans: list[int],
                              excluded: list[int]) -> Optional[tuple[list[str], list[int], list[dict]]]:
        """Plan the single-band-delay stages again without the ``excluded`` scans (not persisted: the caller saves the
        plan once a solve on it succeeds).

        The source group of the scans in use is tried first, then the other groups in the usual fallback order.

        Returns
        -------
        tuple or None
            ``(antennas, scans, stages)`` of the new plan; None when no scan outside ``excluded`` covers any antenna.
        """
        from ..selection import plan_sbd_stages, without_scans, without_weak_detections

        obs = self._obs
        threshold = obs.config.get("calibration", {}).get("detection_snr", 7.0)
        source_of = {scan.scan_number: scan.source for scan in obs.metadata.scans} if obs.metadata else {}
        used = {source_of.get(int(scan)) for scan in scans}
        groups = self._calibration_source_groups()
        for names in [g for g in groups if used & set(g)] + [g for g in groups if not used & set(g)]:
            survey = self.scan_snr(field=",".join(names))
            survey, _ = without_weak_detections(survey, self._weak_in_scans(names, survey), min_snr=threshold)
            stages = plan_sbd_stages(without_scans(survey, excluded), antennas, min_snr=threshold, sources=names,
                                     metadata=obs.metadata)
            if stages:
                new_scans = [stage["scan"] for stage in stages]
                logger.info("select_calibration_data: instrumental selection re-planned without scan(s) {} — "
                            "{} antenna(s) on scan(s) {}", excluded, len(antennas), new_scans)
                return antennas, new_scans, stages
        return None

    def plot_sbd_stages(self, when: str, *, antennas: Optional[list] = None) -> list[str]:
        """Amplitude and phase vs time on the scans the single-band delay was solved on, before or after calibration.

        One figure per stage (``obs.cal_stages``, else every scan of the instrumental selection), on the baselines
        to that stage's reference antenna, named ``<code>.sbd_<when>_stage<N>_scan<S>.timeseries.png``: ``"before"``
        reads the raw data (``plots/raw``), ``"after"`` the calibrated data (``plots/calibrated``). Figures of an
        earlier plan that this one does not redraw are deleted, so the report never mixes two plans.

        Parameters
        ----------
        when : str
            ``"before"`` or ``"after"``.
        antennas : list of str, optional
            Antennas of the selection; the first is the reference of an unstaged selection.

        Returns
        -------
        list of str
            The figures written.
        """
        obs = self._obs
        stages = obs.cal_stages
        if not stages and obs.cal_selection is not None:
            names, scans = obs.cal_selection
            reference = (antennas or names or [obs.refant])[0]
            stages = [{"scan": scan, "refant": reference} for scan in scans]
        if obs.metadata is None or not stages:
            return []
        column, heading = ("data", "before calibration") if when == "before" else ("corrected", "after calibration")
        written: list[str] = []
        for index, stage in enumerate(stages, start=1):
            number = int(stage["scan"])
            scan = next((s for s in obs.metadata.scans if s.scan_number == number), None)
            if scan is None:
                continue
            try:
                written += obs.plot.timeseries(field=scan.source, scans=[number], column=column,
                                               refant=str(stage["refant"]), heading=heading,
                                               label=f"sbd_{when}_stage{index}_scan{number}")
            except Exception as exc:  # noqa: BLE001 - reporting must not prevent calibration
                warnings.warn(f"{self._code}: SBD stage {index} plot ({when} calibration) failed ({exc})")
        keep = {Path(path).name for path in written}
        for directory in {Path(path).parent for path in written}:
            for stale in directory.glob(f"{self._code}.sbd_{when}_stage*.timeseries.png"):
                if stale.name not in keep:
                    stale.unlink(missing_ok=True)
        return written

    def bandpass(self, *, force: bool = False, scans: Optional[list] = None,
                 antennas: Optional[list] = None) -> CalTable:
        """Bandpass calibration on the same scan(s) as the instrumental delay."""
        obs = self._obs
        if not obs._state.should_run("bandpass", force=force):
            return obs._table("bpass")
        if scans is None:
            antennas, scans = self.select_calibration_data()
        obs.drop_gaintables({"bandpass"})
        cal_cfg = obs.config.get("calibration", {})
        bp_cfg = dict(cal_cfg.get("bandpass", {}))
        try:
            table = self._backend.calibrate.bandpass(
                self._code, self._field_for_scans(scans), ",".join(antennas or []) or obs.refant,
                scans=scans, gaintable=list(obs.gaintables), metadata=obs.metadata,
                callib=cal_cfg.get("callib", False), **bp_cfg)
            require_solutions(table, "bandpass", self._code)
        except (BackendError, StepError) as exc:
            # A re-solve on already-flagged data can fail when the fringe finder has
            # too few unflagged antennas left (common with a single, sparse FF on a
            # third pass). The band shape is stable across passes, so fall back to the
            # bandpass the earlier pass solved rather than aborting the whole run.
            fallback = self._existing_table("bpass", interp="nearest,nearest")
            if fallback is None:
                raise
            warnings.warn(f"{self._code}: bandpass re-solve failed ({exc}); keeping the "
                          "previous bandpass table")
            table = fallback
        obs.add_gaintable(table, "bandpass")
        obs._state.mark_complete("bandpass", outputs=["bpass"])
        return table

    def _existing_table(self, cal_type: str, interp: str = "nearest") -> Optional[CalTable]:
        """Return a calibration table already on disk for ``cal_type``, or None.

        Used as the fallback when a re-solve cannot proceed: the backend leaves the
        previous (successfully-solved) table in place, and this rebuilds a CalTable
        pointing at it so it stays in the apply chain. The file name follows the
        backend convention ``<code>.<cal_type>``.
        """
        caldir = getattr(self._backend, "caldir", None)
        if caldir is None:
            return None
        path = caldir() / f"{self._code}.{cal_type}"
        if not path.is_dir():
            return None
        return CalTable(cal_type=cal_type, path=str(path), field=self._obs.calibrator_field,
                        interp=interp)

    def instrumental(self, *, force: bool = False, plot: bool = True) -> list[CalTable]:
        """Full instrumental calibration: SBD, MBD, bandpass, then SBD and MBD again.

        The order matters. The first single-band delay is solved on a band whose
        shape is still uncorrected, and the first multi-band delay inherits that
        bias — but the bandpass itself is best solved on data whose delays have
        already been removed, otherwise the residual delay slopes across each
        subband are absorbed into the band shape. The way out is to go round
        once: rough delays, bandpass with those applied, then re-solve both
        delays through the known bandpass.

        Final chain: ``sbd2`` and ``mbd2`` replace the first-pass ``sbd``/``mbd``,
        with the bandpass between them.

        Returns
        -------
        list of CalTable
            ``[bandpass, refined SBD, refined MBD]`` — what stays in the chain.
        """
        obs = self._obs
        # A resumed run that finds the whole pass done keeps it: re-solving only the refined delays would solve
        # them through a chain that already holds them (and the scalar bandpass after them), which on EB104G lost
        # every TR solution and flagged the antenna on the next apply.
        state = obs._state
        names = ("initial_calibration", "fringefit", "bandpass", "initial_calibration_sbd2", "fringefit_mbd2")
        if not force and all(state.status(name) == "done" for name in names):
            for name in names:
                state.should_run(name)                      # logs "skipping"
            logger.info("instrumental: already done; chain is {}", " -> ".join(t.cal_type for t in obs.gaintables))
            return [obs._table(suffix) for suffix in ("sbd", "mbd", "bpass", "sbd2", "mbd2")]
        antennas, scans = self.select_calibration_data()
        logger.info("instrumental calibration: {} antenna(s) {} on scan(s) {}",
                    len(antennas), ",".join(antennas), scans)
        # Pass 1: rough delays, so the bandpass is solved on delay-corrected data.
        first_sbd = self.initial_calibration(force=force, scans=scans, antennas=antennas)
        first_mbd = self.fringefit(force=force, plot=False)

        # Bandpass, now that both delays are removed.
        bandpass = self.bandpass(force=force, scans=scans, antennas=antennas)

        # Pass 2: re-solve both delays *through* everything already in the chain. These
        # are incremental corrections on top of the first pass, not replacements — the
        # first-pass tables stay, and all of them are applied together.
        refined_sbd = self.initial_calibration(force=True, scans=scans, antennas=antennas,
                                               suffix="sbd2")
        refined_mbd = self.fringefit(force=True, suffix="mbd2", plot=plot)

        self.verify_solutions(refined_sbd, antennas)
        if plot:
            for table in (bandpass, refined_sbd):
                obs.plot.caltable(table)
        logger.info("instrumental: chain is now {}",
                    " -> ".join(t.cal_type for t in obs.gaintables))
        return [first_sbd, first_mbd, bandpass, refined_sbd, refined_mbd]

    def _solve_dispersive(self, cal_cfg: dict) -> bool:
        """Decide whether the fringe fit should also solve the dispersive delay.

        The ionosphere delays low frequencies more than high ones, so below
        ``[calibration].ionos_max_ghz`` (8 GHz by default) the residual delay is
        genuinely dispersive and fitting a single non-dispersive delay leaves a
        frequency-dependent phase behind. Above that the effect is negligible
        and the extra free parameter only costs SNR.

        Set ``[calibration].ionos = false`` (or ``--no-ionos``) to never solve
        for it, whatever the frequency.
        """
        obs = self._obs
        if not cal_cfg.get("ionos", True):
            logger.info("fringefit: dispersive delay disabled ([calibration].ionos is false)")
            return False
        freq_ghz = obs.metadata.freq_setup.freq_ghz if obs.metadata else 0.0
        threshold = float(cal_cfg.get("ionos_max_ghz", 8.0))
        if not freq_ghz:
            return False
        dispersive = freq_ghz < threshold
        logger.info("fringefit: observing at {:.3f} GHz, {} {:.0f} GHz -> {} solve for the "
                    "dispersive (ionospheric) delay", freq_ghz,
                    "below" if dispersive else "above", threshold,
                    "will" if dispersive else "will not")
        return dispersive

    def second_pass(self, *, force: bool = False, plot: bool = True,
                    step: str = "second_pass") -> list[CalTable]:
        """Re-solve the instrumental and fringe calibration on the now-flagged data.

        The first solutions were derived from data that still contained whatever
        the flagging steps later removed — band edges, RFI, outliers, slewing
        data — so those points biased them. Re-solving from the a-priori tables
        (Tsys / gain curve / ACCOR / EOP, which do not depend on the solutions) gives cleaner
        solutions. The data-derived tables are replaced, not stacked.

        Parameters
        ----------
        step : str
            State name recorded for this pass (``"second_pass"``; the pipeline
            uses ``"third_pass"`` for the re-solve after reweighting).
        """
        obs = self._obs
        if not obs._state.should_run(step, force=force):
            return obs.gaintables
        # Everything the a-priori step made stays (Tsys, gain curve, and for DiFX data ACCOR and
        # EOP); the types are named as well for chains recorded before tables carried their step.
        apriori = [t for t in obs.gaintables
                   if t.step == "a_priori" or t.cal_type in ("accor", "tsys", "gc", "eop", "tec")]
        dropped = [t.cal_type for t in obs.gaintables if t not in apriori]
        obs.set_gaintables(apriori)
        logger.info("{}: re-deriving {} from the a-priori tables on the flagged data",
                    step.replace("_", " "), ", ".join(dropped) or "nothing")
        obs._snr_surveys.clear()
        for name in ("scan_snr", "initial_calibration", "bandpass", "fringefit",
                     "initial_calibration_sbd2", "fringefit_mbd2", "scalar_bandpass"):
            obs._state.invalidate_downstream(name, [name])
        self.instrumental(force=True, plot=plot)
        obs._state.mark_complete(step, outputs=[t.cal_type for t in obs.gaintables])
        return obs.gaintables

    def reweight(self, *, force: bool = False, **kwargs) -> dict:
        """Recompute the visibility weights from the noise of the calibrated data (``statwt``).

        Run after the full chain has been applied. The a-priori weights follow the radiometer equation (correlator
        weight x integration x channel width, scaled by the Tsys and gain tables); the measured ones also catch an
        antenna noisier than its Tsys says, and correlated channels (a correlator window), which no a-priori weight
        knows about. ``[calibration.reweight].estimator`` (``"differences"`` by default) says how the noise is
        measured (:mod:`vlbipy.solvers.statwt`). The new weights expose bad data that hid until now (anomalously
        high or low weights), so the pipeline follows this with another outlier flag and a full re-solve of the
        calibration (``second_pass(step="third_pass")``).
        """
        obs = self._obs
        if not obs._state.should_run("reweight", force=force):
            return {}
        if not self._backend.supports("calibrate", "reweight"):
            logger.info("reweight: backend {} does not implement it; skipping", self._backend.kind)
            return {}
        cfg = dict(obs.config.get("calibration", {}).get("reweight", {}))
        cfg.pop("enabled", None)
        # The step's own flag snapshot (pipeline_reweight) holds the flags statwt starts from: a statwt_<n> copy of
        # every flag would be a second one (2 minutes and 2 GB for a 400 GB global epoch).
        cfg.setdefault("flagbackup", False)
        cfg.update(kwargs)
        # statwt reads the corrected column. A backend whose statwt corrects the data as it reads them
        # writes the column in that same pass; otherwise materialize it once first. Either way it is
        # written afterwards, for the outlier pass that follows.
        if not getattr(self._backend.calibrate, "reweight_writes_corrected", False):
            obs.calibrate.write_corrected()
        report = self._backend.calibrate.reweight(self._code, **cfg)
        obs._state.mark_complete("reweight", outputs=[f"mean={report.get('mean')}"])
        return report

    def scalar_bandpass(self, *, force: bool = False, plot: bool = True) -> Optional[CalTable]:
        """Solve one amplitude gain per antenna and subband, levelling the subbands."""
        obs = self._obs
        if not obs._state.should_run("scalar_bandpass", force=force):
            return obs._table("scalar_bp")
        if not self._backend.supports("calibrate", "scalar_bandpass"):
            logger.info("scalar_bandpass: backend {} does not implement it; skipping",
                        self._backend.kind)
            return None
        obs.drop_gaintables({"scalar_bandpass"})
        cal_cfg = obs.config.get("calibration", {})
        cfg = dict(cal_cfg.get("scalar_bandpass", {}))
        # Solve on the phase calibrator: gaincal assumes a point source, so a resolved
        # fringe finder would have its structure absorbed into the antenna gains.
        # Solve on the phase-reference sources (the phase calibrators, or the targets with inverse phase
        # referencing): gaincal assumes a point source, so a resolved fringe finder would have its
        # structure absorbed into the antenna gains.
        _plan_refs = obs.phaseref_plan().references
        compact = [s for s in obs.sources.targets + obs.sources.phase_calibrators + obs.sources.calibrators
                   if s.name in _plan_refs] or obs.sources.phase_calibrators or obs.sources.calibrators
        try:
            table = self._backend.calibrate.scalar_bandpass(
                self._code, ",".join(s.name for s in compact) or obs.calibrator_field,
                obs.refant, gaintable=list(obs.gaintables), metadata=obs.metadata,
                callib=cal_cfg.get("callib", False), **cfg)
            # The solve compares the two hands of every antenna on amplitudes: a much weaker one goes now,
            # before the next pass re-solves and the Stokes I self-calibration averages it in.
            hands = Path(table.path).with_name(f"{self._code}.scalar_bp.hands.json")
            if hands.is_file():
                obs.flag.weak_polarizations_from_gains(json.loads(hands.read_text()))
        except BackendError as exc:
            # Optional subband levelling: a re-solve on heavily-flagged data can fail. Keep
            # the previous pass's table if there is one; otherwise skip it rather than abort
            # the whole run — the calibration is still valid without the levelling.
            fallback = self._existing_table("scalar_bp")
            if fallback is None:
                warnings.warn(f"{self._code}: scalar bandpass could not be solved ({exc}) and "
                              "no earlier table exists; continuing without subband levelling")
                obs._state.mark_complete("scalar_bandpass", outputs=[])
                return None
            warnings.warn(f"{self._code}: scalar bandpass re-solve failed ({exc}); keeping the "
                          "previous scalar bandpass table")
            table = fallback
        obs.add_gaintable(table, "scalar_bandpass")
        if plot:
            obs.plot.caltable(table)
        obs._state.mark_complete("scalar_bandpass", outputs=["scalar_bp"])
        return table

    def calibrator_structure(self) -> dict:
        """How structured every calibrator the fringe fit solves on is, from its self-calibration session.

        Reads the structure model each difmapy session fits at its end (``[selfcal].structure_components``, up to
        three Gaussians by default; its brightest ``[calibration.model_mbd].components`` are kept) and
        measures it on the calibrator's own baselines (:func:`vlbipy.solvers.skymodel.structure_metrics`): the 90th
        percentile of the model phase - what a point-source fringe fit puts into the delays and rates transferred
        to the targets - and the fit improvement over the model the session used. A source is ``structured`` when
        that phase reaches ``[calibration.model_mbd].min_phase_deg``.

        Returns
        -------
        dict
            ``{source: {"components", "phase_p90", "amp_p10", "rchisq", "used_rchisq", "structured", "role"}}``.
        """
        from ..solvers.msio import read_layout, read_runs, read_setup, run_specs, select_runs, table_engine
        from ..solvers.skymodel import shifted, structure_metrics, usable
        obs = self._obs
        cfg = obs.config.get("calibration", {}).get("model_mbd", {})
        min_phase = float(cfg.get("min_phase_deg", 5.0))
        limit = max(1, int(cfg.get("components", 3)))
        freq = (obs.metadata.freq_setup.freq_ghz if obs.metadata and obs.metadata.freq_setup else 0.0) * 1e9
        ms = str(self._backend.ms_path(self._code))
        engine = table_engine()
        layout = read_layout(ms, engine=engine)
        field_names = list(read_setup(ms, engine=engine)["field_names"])
        out: dict = {}
        # "phasecal" is the phase-reference role of the fringe fit: the targets with inverse phase referencing.
        finders = {s.name for s in obs.sources.fringe_finders}
        roles = [(s.name, "fringefinder") for s in obs.sources.fringe_finders] + \
            [(name, "phasecal") for name in obs.phaseref_plan().references if name not in finders]
        for name, role in roles:
            result = obs._selfcal_results.get(name)
            report = result.report if result is not None and getattr(result, "report", None) else {}
            if not report:
                path = Path(obs.work_dir) / "selfcal" / f"{self._code}.{name}.json"
                try:
                    report = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
            structure = report.get("structure_model") or {}
            components = shifted(usable(structure.get("components") or []), report.get("shift_mas"))
            if len(components) > limit:
                # A model fitted with more components than the model pass uses: its brightest ones stand for it.
                components = sorted(components, key=lambda c: -abs(float(c["flux"])))[:limit]
            if not components or name not in field_names:
                continue
            runs = select_runs(layout, fields={field_names.index(name)})
            runs = runs[np.linspace(0, runs.size - 1, min(runs.size, 60)).astype(int)] if runs.size else runs
            uvw = read_runs(run_specs(layout, runs), ["UVW"], engine=engine).get("UVW") if runs.size else None
            metrics = structure_metrics(components, uvw if uvw is not None else np.zeros((0, 3)), freq)
            out[name] = {"role": role, "components": components, **metrics,
                         "rchisq": structure.get("rchisq"), "used_rchisq": structure.get("used_rchisq"),
                         "structured": metrics["phase_p90"] >= min_phase}
            logger.info("model_mbd: {} ({}) {}-component model: model phase p90 {:.1f} deg, amplitude p10 {:.2f} "
                        "of the total, rchisq {} vs {} with the model in use -> {}", name, role, len(components),
                        metrics["phase_p90"], metrics["amp_p10"], _fmt(structure.get("rchisq")),
                        _fmt(structure.get("used_rchisq")), "structured" if out[name]["structured"] else "compact")
        return out

    def model_pass(self, models: dict, *, force: bool = False) -> list[CalTable]:
        """Re-solve the instrumental and fringe calibration with the calibrators' models in MODEL_DATA.

        ``models`` maps a calibrator to its components. They are written into MODEL_DATA (every other field gets
        a unit model), and every solve from the delays on divides by them - the fringe fits and the bandpass as in
        CASA - so the structure phase of a calibrator stays out of the delays, rates and bandpasses transferred to
        the targets. Then the chain after the a-priori tables is re-derived as in the third pass: SBD, MBD,
        bandpass, SBD, MBD, band edges, scalar bandpass, applied (deferred).

        The solves run on the flags from before the AI distribution flagging, which is redone on the new
        calibration afterwards. That flagging judges baselines against the first-pass calibration and the
        single-Gaussian models; re-solving on it removed every baseline of a weak antenna (Tr in EB104G) on the
        delay scan, and the antenna lost all its solutions.
        """
        from ..solvers.flagmanager import delete_version, list_versions, restore_version
        from ..solvers.setjy import write_component_models
        obs = self._obs
        if not obs._state.should_run("model_pass", force=force):
            return obs.gaintables
        ms = self._backend.ms_path(self._code)
        before_ai = "before_ai_flag_distribution"
        redo_ai = before_ai in {name for name, _ in list_versions(ms)}
        if redo_ai:
            restore_version(ms, before_ai)
            delete_version(ms, before_ai)  # saved again when the flagging is redone
            logger.info("model pass: restored the flags from before the AI distribution flagging ({})", before_ai)
        report = write_component_models(ms, models)
        self.second_pass(force=True, step="model_pass")
        obs.flag.edges(force=True, step="flag_edges_final")
        self.scalar_bandpass(force=True)
        if any(t.cal_type == "emgain" for t in obs.gaintables):
            # Solved on the chain just replaced: the e-MERLIN amplitudes are set again on the new one.
            self.emerlin_scale(force=True)
        self.apply(force=True, defer=True)
        if redo_ai:
            obs.ai.flag_distribution(force=True)
        obs._state.mark_complete("model_pass", outputs=[f"{name}: {len(c)} components" for name, c in models.items()]
                                 + [f"rows={report['rows']}"])
        return obs.gaintables

    #: e-MERLIN outstations (antenna names as they appear in the data): their presence triggers the e-MERLIN
    #: flux scale. Jb never triggers it (it observes in plain EVN runs) but is solved with them.
    EMERLIN_OUTSTATIONS = ("Cm", "Da", "De", "Kn", "Pi")
    EMERLIN_REFERENCE = "Jb"

    def emerlin_antennas(self) -> list[str]:
        """The e-MERLIN antennas whose amplitudes the ``emgain`` table set (see :func:`emerlin_antennas`)."""
        return emerlin_antennas(self._obs)

    def emerlin_scale(self, *, force: bool = False, field: Optional[str] = None) -> Optional[CalTable]:
        """Set the e-MERLIN amplitudes against a modelled flux calibrator, then check them against the model.

        When the array contains e-MERLIN outstations (any of ``EMERLIN_OUTSTATIONS``) and Jb, and the flux
        calibrator ``field`` was observed (by default the amplitude calibrator: 3C286 whenever the outstations
        observed it, :meth:`vlbipy.observation.Observation._assign_amplitude_calibrators`), the e-MERLIN
        pipeline's ``setjy`` + ``gaincal`` is run on the baselines
        among them (Jb included): the model image of the band (``[calibration.emerlin]``; the CASA images in
        ``vlbipy/data/emerlin_calibrator_models`` cover L and C band) is scaled to the Perley-Butler 2017 spectrum
        in MODEL_DATA, and one amplitude gain per antenna, subband and hand is solved over all its scans (see the
        backend's ``emerlin_scale``). Jb is solved too, unless ``hold_reference`` keeps it at its a-priori
        amplitude. The ``emgain`` table enters the apply chain and corrects only those antennas; self-calibration
        then holds their amplitudes (:meth:`emerlin_antennas`), so the rest of the array is scaled to them.

        Before solving, the unflagged data of ``field`` on the baselines among them are counted
        (:func:`vlbipy.solvers.fluxcheck.coverage`): with fewer than three antennas left with data there is
        nothing to solve, and the e-MERLIN antennas stay with the rest of the array (a-priori amplitudes, then
        self-calibration with nothing held) instead of being held at a table of unit gains. Antennas without
        data are left out of the solve. ``field`` is solved with the chain as it applies to it
        (:meth:`transfer_chain`): the instrumental calibration and the bandpass, and the delays and rates the
        fringe fit solved on ``field`` itself (as on every calibrator, :meth:`fringefit`) - never another
        source's solutions.

        Once applied, the calibrated amplitudes of ``field`` on those baselines are compared with the model in
        every subband and hand and plotted against it (:meth:`emerlin_check`); the self-calibration repeats the
        check at its end. Re-running the step replaces the previous table.
        """
        obs = self._obs
        present = {n.lower(): n for n in _antennas_with_data(obs.metadata)}
        antennas = [present[n] for n in present if n in {s.lower() for s in self.EMERLIN_OUTSTATIONS}]
        if not antennas:
            return None
        if not obs._state.should_run("emerlin_scale", force=force):
            return None
        cfg = obs.config.get("calibration", {}).get("emerlin", {})
        if not cfg.get("enabled", True):
            return None
        if not self._backend.supports("calibrate", "emerlin_scale"):
            obs._state.mark_complete("emerlin_scale", outputs=[])
            return None
        # Jb is looked up in the whole antenna table: without data of its own, the coverage count below hands the
        # reference role to the outstation with the most data.
        listed = {n.lower(): n for n in (obs.metadata.antennas if obs.metadata else {})}
        jb = next((listed[n] for n in listed if n.startswith(self.EMERLIN_REFERENCE.lower())), "")
        if not jb:
            obs._state.mark_complete("emerlin_scale", outputs=["no e-MERLIN array"])
            return None
        field = field or next((s.name for s in obs.sources.amplitude_calibrators), "")
        if not field:
            obs._state.mark_complete("emerlin_scale", outputs=["no amplitude calibrator observed by e-MERLIN"])
            return None
        observed = set(obs.metadata.source_names or []) if obs.metadata else set()
        if field not in observed:
            obs._state.mark_complete("emerlin_scale", outputs=[f"{field} not observed"])
            return None
        freq_ghz = obs.metadata.freq_setup.freq_ghz if obs.metadata.freq_setup else 0.0
        model = self._emerlin_model(freq_ghz, cfg)
        if not model:
            warnings.warn(f"{self._code}: no 3C286 model image for {freq_ghz:.2f} GHz (models cover L and C "
                          "band); set [calibration.emerlin].model. The e-MERLIN amplitudes keep their a-priori "
                          "values")
            obs._state.mark_complete("emerlin_scale", outputs=["no model"])
            return None
        obs.drop_gaintables({"emerlin_scale"})
        self._flag_without_signal(field, [*antennas, jb])
        selected = self._emerlin_coverage(field, antennas, jb)
        if selected is None:
            obs._state.mark_complete("emerlin_scale", outputs=[f"no {field} data on the e-MERLIN baselines"])
            return None
        antennas, jb = selected
        chain = self.transfer_chain()
        fringe = [t for t in chain if t.cal_type.split("@")[0].startswith("mbd")
                  and field in str(t.gainfield or "").split(",")]
        if self._backend.requires_data_files and not fringe:
            # Without its own delays and rates the phases turn across every subband and within every solution
            # interval: the amplitudes would be solved from a decorrelated average, low by tens of percent.
            warnings.warn(f"{self._code}: the fringe fit has no solutions on {field}, so its delays and rates are "
                          f"not calibrated; the e-MERLIN flux scale is not solved and the e-MERLIN antennas keep "
                          f"their a-priori amplitudes")
            obs._state.mark_complete("emerlin_scale", outputs=[f"no fringe solutions on {field}"])
            return None
        nspw = int(obs.metadata.freq_setup.n_subbands) if obs.metadata.freq_setup else 0
        logger.info("emerlin_scale: {} on the baselines among {} and {} (model {}; delays and rates from {})", field,
                    ", ".join(antennas), jb, Path(model).name, ", ".join(t.cal_type for t in fringe) or "none")
        table = self._backend.calibrate.emerlin_scale(
            self._code, field, antennas, jb, model=model, gaintable=chain,
            callib=obs.config.get("calibration", {}).get("callib", False),
            hold_reference=bool(cfg.get("hold_reference", False)), phase_solint=str(cfg.get("phase_solint", "int")),
            minsnr=float(cfg.get("minsnr", 3.0)), nspw=nspw)
        if table is None:
            obs._state.mark_complete("emerlin_scale", outputs=["failed"])
            return None
        obs.add_gaintable(table, "emerlin_scale")
        self.apply(force=True, defer=True)
        self._emerlin_field, self._emerlin_model_path = field, model
        self.emerlin_check(stage="emerlin_scale")
        obs._state.mark_complete("emerlin_scale", outputs=["emgain"])
        return table

    def flag_amplitude_calibrator_noise(self) -> dict:
        """Flag the stretches of every amplitude calibrator observed by e-MERLIN that carry only noise on the
        baselines among the outstations and Jb (:meth:`_flag_without_signal`), before any fringe fit.

        The fringe fit solves the amplitude calibrator's own delays and rates (:meth:`fringefit`), one per scan:
        left in, minutes of noise on the outstation baselines swamp the fringe search (seen: SNR 250 -> 7, below
        the threshold, so those antennas went unsolved and their data flagged on apply). The pre-calibration
        flagging (:meth:`FlagNamespace.initial`) therefore runs this, and so does every fringe-fit step
        (:meth:`initial_calibration`, :meth:`fringefit`) before it solves: a run resumed after the pre-calibration
        flagging, or one whose flags were restored, would otherwise fit the noise (seen: a delay found in it, 450 ns
        off). It only flags what is still noise, so repeating it costs a read of the calibrator's e-MERLIN baselines.
        :meth:`emerlin_scale` repeats it on the flags of its own time. Returns ``{field: detection report}``."""
        obs = self._obs
        if obs.metadata is None:
            return {}
        present = {n.lower(): n for n in _antennas_with_data(obs.metadata)}
        outstations = [present[n] for n in present if n in {s.lower() for s in self.EMERLIN_OUTSTATIONS}]
        if not outstations:
            return {}
        jb = [present[n] for n in present if n.startswith(self.EMERLIN_REFERENCE.lower())][:1]
        observed = set(obs.metadata.source_names or [])
        return {source.name: self._flag_without_signal(source.name, [*outstations, *jb], label="e-MERLIN")
                for source in obs.sources.amplitude_calibrators if source.name in observed}

    def _flag_without_signal(self, field: str, members: list, *, label: str = "emerlin_scale") -> dict:
        """Flag the stretches of ``field`` on the baselines among ``members`` that carry only noise.

        The e-MERLIN outstations have no slew log, and the off-source flagging transfers only their typical
        arrival time to a calibrator it cannot measure: a scan they reached minutes late (seen: 5.5 of 7.5 min)
        keeps its noise unflagged. A solve over the scan averages that noise into the gains and a fringe fit
        finds its delays in it. Measured on the raw data (:func:`vlbipy.solvers.fluxcheck.no_signal_stretches`): the
        amplitudes per channel and the delay spectrum across them, both blind to the phase this field has not had
        calibrated, so that the noise is found on an antenna's weak baselines too. Returns the detection report
        ({} when it cannot run)."""
        from ..solvers.fluxcheck import coverage, no_signal_stretches
        if not self._backend.requires_data_files:
            return {}
        ms = self._backend.ms_path(self._code)
        try:
            spws = sorted(spw for spw, count in coverage(ms, field, members)["spws"].items() if count > 0)
            if not spws:
                return {}
            found = no_signal_stretches(ms, field, members, spws=spws)
        except Exception as exc:  # noqa: BLE001 - the solve can go on with the data as they are
            logger.warning("{}: could not look for {} stretches without signal ({})", label, field, exc)
            return {}
        if not found["commands"]:
            logger.info("{}: {} has signal wherever it is unflagged on the e-MERLIN baselines ({} "
                        "baseline-subbands judged)", label, field, found["judged"])
            return found
        self._backend.tasks.flagdata(vis=str(ms), mode="list", inpfile=found["commands"], flagbackup=False,
                                     action="apply")
        logger.info("{}: {} carried only noise on some e-MERLIN baselines (off source, unflagged); "
                    "flagged, longest stretch per antenna: {}", label, field,
                    ", ".join(f"{name} {seconds:.0f} s" for name, seconds in
                              sorted(found["antennas"].items(), key=lambda item: -item[1])))
        return found

    def _emerlin_coverage(self, field: str, antennas: list, reference: str) -> Optional[tuple]:
        """``(outstations, reference)`` with unflagged data of ``field`` on the baselines among them, or None
        when fewer than three antennas have any (warned). The reference stays Jb when it has data, else the
        outstation with the most. Counting needs the measurement set; without it everything is kept."""
        from ..solvers.fluxcheck import coverage
        members = [*antennas, reference]
        if not self._backend.requires_data_files:
            return list(antennas), reference
        try:
            cover = coverage(self._backend.ms_path(self._code), field, members)
        except Exception as exc:  # noqa: BLE001 - the solve itself reports what it cannot do
            logger.warning("emerlin_scale: could not count the {} data on the e-MERLIN baselines ({})", field, exc)
            return list(antennas), reference
        cells = {name: int(cover["antennas"].get(name, 0)) for name in members}
        with_data = [name for name in members if cells[name] > 0]
        logger.info("emerlin_scale: unflagged {} visibilities on the e-MERLIN baselines: {} in total; per antenna "
                    "{}; per subband {}", field, cover["total"], ", ".join(f"{n} {c}" for n, c in cells.items()),
                    ", ".join(f"spw{s} {c}" for s, c in sorted(cover["spws"].items())) or "none")
        if len(with_data) < 3:
            warnings.warn(f"{self._code}: {field} has no usable data on the baselines among the e-MERLIN antennas "
                          f"(unflagged visibilities: {', '.join(f'{n} {c}' for n, c in cells.items())}): their "
                          "amplitudes cannot be set against its model. They keep their a-priori amplitudes and are "
                          "self-calibrated like the rest of the array")
            return None
        dropped = [name for name in members if name not in with_data]
        if dropped:
            logger.warning("emerlin_scale: {} without {} data: left out of the solve (a-priori amplitudes, "
                           "self-calibrated like the rest of the array)", ", ".join(dropped), field)
        if reference not in with_data:
            reference = max((n for n in antennas if n in with_data), key=lambda n: cells[n])
        return [n for n in antennas if n in with_data and n != reference], reference

    def emerlin_check(self, *, stage: str = "") -> dict:
        """Compare the calibrated amplitudes of the flux calibrator on the e-MERLIN baselines with its model.

        Per subband and hand, the ratio of calibrated to model amplitude of every e-MERLIN antenna (and baseline)
        is computed (:func:`vlbipy.solvers.fluxcheck.model_check`), logged as a table and written to
        ``<work_dir>/emerlin_check[_<stage>].json``. A ratio beyond ``[calibration.emerlin].check_tolerance``
        (default 5%) of 1 is warned about. Returns the report ({} when there is nothing to check).
        """
        from ..solvers.fluxcheck import model_check, worst
        obs = self._obs
        antennas = self.emerlin_antennas()
        if not antennas or not self._backend.requires_data_files:
            return {}
        cfg = obs.config.get("calibration", {}).get("emerlin", {})
        field = getattr(self, "_emerlin_field", "") or next(
            (t.field for t in obs.gaintables if t.cal_type == "emgain"),
            next((s.name for s in obs.sources.amplitude_calibrators), "3C286"))
        model = getattr(self, "_emerlin_model_path", "") or self._emerlin_model(
            obs.metadata.freq_setup.freq_ghz if obs.metadata and obs.metadata.freq_setup else 0.0, cfg)
        if not model:
            return {}
        outstations = {s.lower() for s in self.EMERLIN_OUTSTATIONS}
        members = sorted(set(antennas) | {n for n in (obs.metadata.antennas if obs.metadata else {})
                                          if n.lower() in outstations or
                                          n.lower().startswith(self.EMERLIN_REFERENCE.lower())})
        try:
            report = model_check(self._backend.ms_path(self._code), field, members, model)
        except Exception as exc:  # noqa: BLE001 - a check that cannot run must not stop the calibration
            warnings.warn(f"{self._code}: the e-MERLIN amplitude check against the {field} model failed ({exc})")
            return {}
        tolerance = float(cfg.get("check_tolerance", 0.05))
        report.update(stage=stage, tolerance=tolerance)
        try:
            from ..solvers.fluxcheck import model_plot
            plot = model_plot(self._backend.ms_path(self._code), field, members, model,
                              Path(obs.work_dir) / "plots" / "emerlin" /
                              f"{self._code}.emerlin{'_' + stage if stage else ''}.{field}.png",
                              title=f"{self._code}: {field} on the e-MERLIN baselines{' after ' + stage if stage else ''}"
                                    " - calibrated data (colour) and model (black)")
            if plot is not None:
                report["plot"] = str(plot)
                logger.info("emerlin_check: {} against its model on the e-MERLIN baselines: {}", field, plot)
        except Exception as exc:  # noqa: BLE001 - the numbers stand without the picture
            logger.warning("emerlin_check: could not plot {} against its model ({})", field, exc)
        name = f"emerlin_check_{stage}.json" if stage else "emerlin_check.json"
        Path(obs.work_dir, name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        spws = sorted(report["spws"], key=int)
        names = sorted({a for per_hand in report["spws"].values() for entry in per_hand.values()
                        for a in entry["antennas"]})
        hands = sorted({h for per_hand in report["spws"].values() for h in per_hand})
        lines = [f"{'':6}" + "".join(f"{'spw' + s + ' ' + h:>12}" for s in spws for h in hands)]
        for antenna in names:
            cells = []
            for s in spws:
                for h in hands:
                    ratio = report["spws"][s].get(h, {}).get("antennas", {}).get(antenna)
                    cells.append(f"{ratio:>12.3f}" if ratio is not None else f"{'-':>12}")
            lines.append(f"{antenna:6}" + "".join(cells))
        lines.append(f"{'median':6}" + "".join(
            f"{report['spws'][s][h]['median']:>12.3f}" if h in report["spws"][s] else f"{'-':>12}"
            for s in spws for h in hands))
        logger.info("emerlin_check{}: {} calibrated / model amplitude on the e-MERLIN baselines ({} rows; 1 = the "
                    "model):\n{}", f" [{stage}]" if stage else "", field, report["rows"], "\n".join(lines))
        antenna, spw, hand, ratio = worst(report)
        off = [f"{a} spw{s} {h} {r:.3f}" for s in spws for h, entry in report["spws"][s].items()
               for a, r in entry["antennas"].items() if abs(r - 1.0) > tolerance]
        if not report["spws"]:
            warnings.warn(f"{self._code}: no calibrated {field} data on the e-MERLIN baselines to check against "
                          "the model")
        elif off:
            warnings.warn(f"{self._code}: e-MERLIN amplitudes on {field} differ from the model by more than "
                          f"{tolerance:.0%}{' after ' + stage if stage else ''}: {', '.join(off)}")
        else:
            logger.info("emerlin_check{}: every e-MERLIN antenna, subband and hand within {:.0%} of the {} model "
                        "(worst {} spw{} {} {:.3f})", f" [{stage}]" if stage else "", tolerance, field, antenna, spw,
                        hand, ratio)
        return report

    def _emerlin_model(self, freq_ghz: float, cfg: dict) -> Optional[str]:
        """Path of the 3C286 model image for this band: ``[calibration.emerlin].model`` / ``model_<band>``, else the
        package's e-MERLIN model in the backend's format - the CASA image (``3C286_<band>.clean.model.tt0``) for
        CASA and dask-ms, the AIPS one (``3C286_<band>.ICL001``) for AIPS."""
        band = "L" if freq_ghz < 3.0 else ("C" if freq_ghz < 8.5 else "")
        candidates = [cfg.get("model"), cfg.get(f"model_{band.lower()}")] if band else [cfg.get("model")]
        candidates = [c for c in candidates if c]
        if band:
            try:
                from importlib.resources import files
                data = files("vlbipy") / "data" / "emerlin_calibrator_models"
                aips = getattr(self._backend, "kind", "") == "aips"
                candidates.append(str(data / (f"3C286_{band}.ICL001" if aips else f"3C286_{band}.clean.model.tt0")))
            except Exception:  # noqa: BLE001 - fall through to "no model"
                pass
        for candidate in candidates:
            if candidate and Path(str(candidate)).exists():
                return str(candidate)
        return None

    def verify_solutions(self, table: CalTable, antennas: list[str]) -> dict[str, set[int]]:
        """Warn about antennas missing solutions in subbands they actually recorded.

        A missing solution is not harmless: at apply time that antenna/subband is
        flagged, silently shrinking the array.
        """
        obs = self._obs
        if not self._backend.supports("calibrate", "solution_coverage"):
            return {}
        coverage = self._backend.calibrate.solution_coverage(self._code, table, obs.metadata)
        # Only the usable band can be solved: a subband with a single antenna has no baseline.
        usable = set(obs.metadata.usable_subbands) if obs.metadata else set()
        # The scalar bandpass of an earlier pass flags an antenna's subband without signal, and applying it flagged
        # the data: no solution there is the intended outcome, not a gap (RM015: MC spw0, GLONASS).
        dropped: dict[str, set[int]] = {}
        earlier = self._existing_table("scalar_bp") if "scalar_bandpass" in obs._state.completed() else None
        if earlier is not None:
            try:
                levelled = self._backend.calibrate.solution_coverage(self._code, earlier, obs.metadata)
            except BackendError as exc:
                logger.debug("verify_solutions: could not read the earlier scalar bandpass: {}", exc)
            else:
                dropped = {name: set(range(max(usable, default=-1) + 1)) - spws for name, spws in levelled.items()}
        for name in antennas:
            recorded = set(obs.metadata.antennas[name].subbands) & usable if obs.metadata else set()
            solved = coverage.get(name, set())
            missing = sorted(recorded - solved)
            intended = [s for s in missing if s in dropped.get(name, set())]
            missing = [s for s in missing if s not in intended]
            if intended:
                logger.info("{}: {} has no {} solution in subband(s) {}, which the scalar bandpass of an earlier "
                            "pass flagged (no signal)", self._code, name, table.cal_type, intended)
            if missing:
                warnings.anomaly(f"{self._code}: {name} has no {table.cal_type} solution in "
                                 f"subband(s) {missing} although it recorded them")
        return coverage

    def fringefit(self, *, force: bool = False, plot: bool = True,
                  suffix: str = "mbd") -> CalTable:
        """Global (multi-band delay) fringe fit on all calibrators.

        Every calibrator gets delays and rates of its own, solved on its own scans: the fringe finders, the
        phase-reference sources, and the amplitude and polarization calibrators. The phase-reference solutions also
        go to the targets and check sources (:mod:`vlbipy.phaseref`); every other calibrator takes only its own.
        """
        obs = self._obs
        step = "fringefit" if suffix == "mbd" else f"fringefit_{suffix}"
        if not obs._state.should_run(step, force=force):
            return obs._table(suffix)
        # The amplitude calibrator's own delays and rates need its noise stretches out (flag_amplitude_calibrator_noise),
        # also when the run resumed after the pre-calibration flagging that does it first.
        self.flag_amplitude_calibrator_noise()
        plan = obs.phaseref_plan()
        finders = [s.name for s in obs.sources.fringe_finders]
        first = plan.references[:1] if plan.strategy == "sequential" else plan.references
        own = [s.name for s in obs.sources.amplitude_calibrators + obs.sources.polarization_calibrators]
        field = ",".join(dict.fromkeys(finders + first + own)) or \
            ",".join(s.name for s in obs.sources.calibrators or obs.sources.targets)
        obs.drop_gaintables({step})
        cal_cfg = obs.config.get("calibration", {})
        mbd_cfg = dict(cal_cfg.get("mbd", {}))
        mbd_cfg.setdefault("dispersive", self._solve_dispersive(cal_cfg))
        table = self._backend.calibrate.fringefit(
            self._code, field, obs.refant, gaintable=list(obs.gaintables),
            metadata=obs.metadata, suffix=suffix,
            callib=cal_cfg.get("callib", False), **mbd_cfg)
        # The fringe solutions are what gets transferred to the target: tie them to the
        # phase-reference sources so applycal maps those solutions onto every field.
        if plan.references:
            table.gainfield = ",".join(plan.references)
            logger.info("fringefit: solutions will be applied from {}", table.gainfield)
        if plot:
            obs.plot.caltable(table)
        require_solutions(table, step, self._code)
        applied = self._smooth_fringe_table(table)
        obs.add_gaintable(applied, step)
        if plot and applied.path != table.path:
            obs.plot.caltable(applied)
        obs._state.mark_complete(step, outputs=[suffix])
        return applied

    def _smooth_fringe_table(self, table: CalTable) -> CalTable:
        """Reject outlier solutions of a fringe table and return the table to apply.

        By default (``mode = "clip"``, like AIPS ``SNSMO`` clipping) only false
        detections are flagged, with thresholds measured from the data; every
        other solution keeps its own delay, rate and phase. The solved table stays
        on disk and is plotted next to the cleaned copy that enters the apply
        chain. Configured by ``[calibration.mbd_smooth]``, whose keys go straight
        to the backend; ``mode = "none"`` or ``window = 0`` applies the solved
        table instead.

        A backend that cannot do this, or a failure part-way, leaves the solved
        table in the chain rather than aborting the run.

        Parameters
        ----------
        table : CalTable
            The freshly solved fringe table.

        Returns
        -------
        CalTable
            The table to apply (the smoothed copy, or ``table`` itself).
        """
        obs = self._obs
        settings = dict(obs.config.get("calibration", {}).get("mbd_smooth", {}))
        if not self._backend.supports("calibrate", "smooth_fringe"):
            return table
        try:
            return self._backend.calibrate.smooth_fringe(self._code, table, metadata=obs.metadata,
                                                         **settings)
        except Exception as exc:  # noqa: BLE001 - the unsmoothed solution is still a valid one
            warnings.warn(f"{self._code}: could not smooth the {table.cal_type} solutions in time "
                          f"({exc}); applying them unsmoothed")
            return table

    def scan_snr(self, *, field: str = "", force: bool = False, warn_dead: bool = True, **kwargs):
        """Measure fringe SNR per scan, antenna and polarization on the calibrators.

        A diagnostic fringe fit over the central channels of every calibrator
        scan (``[calibration].snr_channel_fraction``, default 0.8). The result is
        stored on ``obs.metadata.snr_survey`` for scan and reference-antenna
        selection, and is what ``obs.plot.scan_snr()`` renders.

        Parameters
        ----------
        field : str
            Source selection; defaults to every calibrator (fringe finders and
            phase calibrators), falling back to the targets when none is defined.
        force : bool
            Re-run even if the survey already exists.
        warn_dead : bool
            Warn for every antenna without a usable fringe. The survey of the calibrated data at the end of
            the run passes ``False``: there an antenna whose data the calibration flagged has no fringes
            either, which the flagged-fraction anomaly already reports - and the survey of the raw data, at
            the start, is where an antenna without fringes shows.

        Returns
        -------
        ScanSNRSurvey
        """
        obs = self._obs
        cal_cfg = obs.config.get("calibration", {})
        calibrators = obs.sources.calibrators or obs.sources.targets
        selection = field or ",".join(s.name for s in calibrators)
        cached = obs._snr_surveys.get(selection)
        if cached is not None and not force:
            logger.info("scan_snr: reusing the survey of {}", selection)
            return cached
        wider = self._wider_survey(selection) if not force else None
        if wider is not None:
            return wider
        survey_cfg = {"channel_fraction": cal_cfg.get("snr_channel_fraction", 0.8),
                      "max_scans": cal_cfg.get("snr_max_scans", 24),
                      "callib": cal_cfg.get("callib", False)}
        survey_cfg.update(cal_cfg.get("snr_survey", {}))
        survey_cfg.update(kwargs)
        # A resumed run has the survey table on disk but not in memory: read it back
        # rather than repeat the fringe fit.
        if not force and not field and obs._state.status("scan_snr") == "done":
            survey_cfg.setdefault("reuse", True)
        survey = self._backend.calibrate.scan_snr(
            self._code, selection, refant=obs.refant, metadata=obs.metadata,
            gaintable=list(obs.gaintables), **survey_cfg)
        obs._snr_surveys[selection] = survey
        if obs._metadata is not None:
            obs._metadata.snr_survey = survey
        dead = list(survey.dead_antennas())
        if dead and warn_dead:
            for antenna in dead:
                warnings.warn(f"{self._code}: antenna {antenna} shows no usable fringes on {selection}")
        elif dead:
            logger.info("scan_snr: no fringes from {} in the calibrated data of {} (flagged by the calibration, "
                        "or not detected)", ", ".join(dead), selection)
        obs._state.mark_complete("scan_snr", outputs=["snr"])
        return survey

    def _wider_survey(self, selection: str):
        """Return a cached survey restricted to ``selection``, or None when none covers it.

        Role inference surveys every source; the instrumental selection then asks
        for one group of them. The wider survey already holds those rows, so it is
        sliced rather than solved again — one fringe fit per scan is the dominant
        cost of inspection.

        Parameters
        ----------
        selection : str
            Comma-separated source names being asked for.

        A wider survey only substitutes when it holds *every* scan the requested
        sources have: the role-ranking survey is sampled per source, and a thin
        sample of a phase calibrator's 31 scans is not the basis the instrumental
        selection should be planned on.

        Returns
        -------
        ScanSNRSurvey or None
        """
        obs = self._obs
        wanted = {name for name in selection.split(",") if name}
        if not wanted or obs.metadata is None:
            return None
        expected = {s.scan_number for s in obs.metadata.scans if s.source in wanted}
        if not expected:
            return None
        for cached_selection, survey in obs._snr_surveys.items():
            have = {name for name in cached_selection.split(",") if name}
            if not wanted <= have:
                continue
            restricted = survey.restricted_to(wanted)
            # The survey has a row for every scan of its sources, but a sampled survey only
            # fringe-fitted some of them: the others are all-nan and were never looked at.
            solved = set(restricted.solved_scans())
            if not expected <= solved:
                logger.info("scan_snr: the survey of {} solved only {} of the {} scan(s) on {}; "
                            "solving this group on its own", cached_selection,
                            len(solved & expected), len(expected), selection)
                continue
            logger.info("scan_snr: taking {} from the wider survey of {} ({} scan(s)); not "
                        "fringe-fitting again", selection, cached_selection, len(restricted.scan_numbers))
            obs._snr_surveys[selection] = restricted
            return restricted
        return None

    def apply(self, *, force: bool = False, field: str = "", defer: bool = False) -> None:
        """Apply the accumulated calibration tables to every source (or one ``field``).

        Skipped when done already, unless ``force`` or the chain (``obs.gaintables``) changed since.

        ``defer=True`` lets a backend that can (dask-ms) record the application without writing
        CORRECTED_DATA: the calibration flags are written, and the readers of the corrected data apply the
        tables while they read DATA (see :mod:`vlbipy.solvers.corrected`); :meth:`write_corrected` writes the
        column. Other backends apply as usual.
        """
        state = self._obs._state
        chain = [table.path for table in self._obs.gaintables]
        if not force and state.status("apply") == "done" and state.inputs("apply") != chain:
            logger.info("apply: the calibration chain changed since it was last applied; applying it again")
            force = True
        if not state.should_run("apply", force=force):
            return
        # Empty selection = every observed source field: the targets need the
        # calibration too, and anything left uncorrected would silently be imaged
        # from raw data.  Per-source calls let the field mapping resolve nearest for
        # calibrators and the phase calibrator for targets.
        cal_cfg = self._obs.config.get("calibration", {})
        options = {"defer": True} if defer and getattr(self._backend.calibrate, "defers_apply", False) else {}
        self._backend.calibrate.apply(
            self._code, field, self.transfer_chain(),
            callib=cal_cfg.get("callib", False), **options)
        state.mark_complete("apply", inputs=chain)
        if not field:
            self.plot_sbd_stages("after")

    def apply_without_selfcal(self) -> list[CalTable]:
        """Apply the chain minus every self-calibration table (:func:`is_selfcal_table`) to every field.

        The corrected data then hold the calibration as it was before self-calibration, for the snapshot
        drawn under the final radplots (:meth:`PlotNamespace.preselfcal_data`). Deferred where the backend can
        (dask-ms); the step state is not touched, so the next :meth:`apply` restores the full chain.
        Returns the chain applied.
        """
        tables = [table for table in self._obs.gaintables if not is_selfcal_table(table)]
        chain = self.transfer_chain(tables)
        options = {"defer": True} if getattr(self._backend.calibrate, "defers_apply", False) else {}
        logger.info("calibrate.apply_without_selfcal: {} table(s), leaving out {}", len(tables),
                    ", ".join(t.cal_type for t in self._obs.gaintables if is_selfcal_table(t)) or "none")
        self._backend.calibrate.apply(self._code, "", chain,
                                      callib=self._obs.config.get("calibration", {}).get("callib", False), **options)
        return chain

    def transfer_chain(self, tables: Optional[list] = None) -> list[CalTable]:
        """The apply chain with the phase-reference transfer resolved (:func:`vlbipy.phaseref.transfer_chain`).

        With ``[phase_referencing] rates = "connect"`` (default) every field with fringe solutions of its own
        takes only those, and every receiver (target, check source; the phase calibrators with inverse phase
        referencing) takes a derived table with the phases connected between the references' solutions -
        interpolated between the two nearest to it with the ``interpolate`` strategy. Derived tables are
        rebuilt whenever a table they come from changed. With ``rates = "extrapolate"`` only ``interpolate``
        changes the chain. ``tables`` replaces the registered chain (``obs.gaintables``) as the input.
        """
        from .. import phaseref
        obs = self._obs
        tables = list(obs.gaintables if tables is None else tables)
        if not self._backend.requires_data_files:
            return tables
        return phaseref.transfer_chain(tables, obs.phaseref_plan(), obs.metadata,
                                       Path(obs.work_dir) / "caltables" / "phaseref")

    def write_corrected(self, fields: Optional[list[str]] = None) -> None:
        """Write CORRECTED_DATA where an application was deferred (no-op when it is up to date, or on a
        backend that does not defer); ``fields`` (names) limits it to those fields."""
        ensure = getattr(self._backend.calibrate, "ensure_corrected", None)
        if ensure is not None:
            if fields is None:
                ensure(self._code)
            else:
                ensure(self._code, fields=list(fields))


class FlagNamespace(Namespace):
    """Flagging operations. Auto-flaggers run on calibrators only, never targets."""

    def __call__(self, *, force: bool = False) -> None:
        """Run the pre-calibration flag chain: a-priori flags + autocorr, quack, initial auto-flag."""
        self.apriori(force=force)
        self.quack(force=force)
        self.initial(force=force)

    def _run(self, kind: str, *, field: str = "", force: bool = False, **kwargs) -> float:
        if not self._obs._state.should_run(f"flag_{kind}", force=force):
            return 0.0
        frac = self._backend.flag.run(self._code, kind, field=field, **kwargs)
        if frac >= _HIGH_FLAG_FRACTION:
            warnings.anomaly(f"{self._code}: flag[{kind}] removed {frac:.1%} of data")
        self._obs._state.mark_complete(f"flag_{kind}")
        return frac

    def apriori(self, *, force: bool = False) -> float:
        """Apply the observatory's a-priori flags plus the autocorrelations.

        The a-priori flag table (``.uvflg`` for the EVN/LBA) marks data the
        station or correlator already knows to be bad — off-source slews,
        receiver problems, known RFI. VLBA data carry those flags inside the
        FITS-IDI file (``flags_in_fitsidi``): the import only copies them into the
        FLAG_CMD subtable, unapplied, so they are applied from there
        (``flag_fitsidi``, :mod:`vlbipy.flag_cmd`), every row with its time range.
        """
        handler = self._obs._observatory_handler
        kind = "fitsidi" if handler.flags_in_fitsidi else "from_file"
        reference = self._apriori_reference_start(kind, force=force)
        if handler.flags_in_fitsidi:
            logger.info("flag.apriori: applying the FITS-IDI flags imported into FLAG_CMD")
            flagged = self._run("fitsidi", force=force)
        else:
            flagged = self._apriori_from_file(force=force)
        if reference is not None:
            self._apriori_reference_save(reference)
        if self._accor_pending():
            logger.info("flag.apriori: the autocorrelations are kept for accor; calibrate.a_priori flags them")
            return flagged
        return flagged + self.autocorr(force=force)

    def _apriori_reference_start(self, kind: str, *, force: bool) -> Optional[Path]:
        """Before the a-priori flags are applied: drop the previous a-priori version and keep the flags as they
        are, to tell the a-priori ones apart afterwards (:func:`vlbipy.flag_snapshots.record_apriori`). Returns
        the measurement set, or None when the step will not run or there is nothing on disk."""
        from ..flag_snapshots import APRIORI_START
        from ..solvers import flagmanager
        from ..solvers.flagdata import APRIORI_FLAG_VERSION
        if not self._backend.requires_data_files:
            return None
        if not force and self._obs._state.status(f"flag_{kind}") == "done":
            return None
        try:
            ms = Path(self._backend.ms_path(self._code))
            if not ms.is_dir():
                return None
            existing = {name for name, _ in flagmanager.list_versions(ms)}
            for name in (APRIORI_FLAG_VERSION, APRIORI_START):
                if name in existing:
                    flagmanager.delete_version(ms, name)
            flagmanager.save_version(ms, APRIORI_START, "flags before flag.apriori (temporary)")
            return ms
        except Exception as exc:  # noqa: BLE001 - statistics only; the flagging itself must run
            logger.warning("flag.apriori: could not keep the flags before the a-priori flags ({}); the flag "
                           "statistics will include them", exc)
            return None

    def _apriori_reference_save(self, ms: Path) -> None:
        """Save the a-priori flag version and log how much of the recorded data it holds."""
        from ..flag_snapshots import record_apriori
        from ..solvers.flagdata import count_flags
        if record_apriori(ms) is None:
            return
        try:
            counts = count_flags(ms)
            recorded = int(counts["observable"].sum() + counts["apriori"].sum())
            if recorded:
                logger.info("flag.apriori: {:.1%} of the recorded data flagged a priori (off source, slewing, "
                            "known problems); the flag statistics from here on are over the remaining data",
                            counts["apriori"].sum() / recorded)
        except Exception as exc:  # noqa: BLE001 - a log line only
            logger.debug("flag.apriori: could not count the a-priori flags ({})", exc)

    def _apriori_from_file(self, *, force: bool = False) -> float:
        """Apply the network's a-priori flag file (:meth:`_ensure_flag_file`); warn when there is none.
        Returns the fraction newly flagged."""
        flagfile = self._ensure_flag_file()
        if flagfile:
            logger.info("flag.apriori: applying {}", Path(flagfile).name)
            return self.from_file(str(flagfile), force=force)
        warnings.anomaly(f"{self._code}: no a-priori flag file for {self._obs._observatory_handler.name}; "
                         "off-source and slewing data will stay in the dataset (visible as low amplitudes at "
                         "scan starts)")
        return 0.0

    def _accor_pending(self) -> bool:
        """True when accor still has to run on this observation (it needs the autocorrelations unflagged)."""
        obs = self._obs
        enabled = obs.config.get("calibration", {}).get("accor", {}).get("enabled", True)
        return bool(obs._observatory_handler.needs_accor and enabled
                    and self._backend.requires_data_files and obs._state.status("a_priori") != "done")

    def _ensure_flag_file(self) -> Optional[str]:
        """Return the CASA-format a-priori flag file, fetching and converting it if needed.

        The ``.uvflg`` lives in the archive's pipeline area rather than beside the
        FITS-IDI files, so a project imported from a local copy usually has no
        flag table at all. Fetch it on demand, and convert the AIPS-format table
        to CASA flag commands, rather than silently proceeding without it.
        """
        obs = self._obs
        handler = obs._observatory_handler
        if not self._backend.requires_data_files:
            return None      # no real data on disk to flag, and nothing to fetch against
        existing = handler.get_flag_file(self._code, obs.work_dir)
        if existing and existing.endswith(".flag"):
            return existing
        if not existing:
            imp_cfg = obs.config.get("import", {})
            try:
                handler.fetch_apriori_files(self._code, obs.work_dir,
                                            obsdate=imp_cfg.get("obsdate") or None,
                                            username=imp_cfg.get("username") or None,
                                            password=imp_cfg.get("password") or None)
            except Exception as exc:  # noqa: BLE001 - offline or proprietary: not fatal
                warnings.warn(f"{self._code}: could not fetch the a-priori flag file ({exc})")
            existing = handler.get_flag_file(self._code, obs.work_dir)
        if not existing or not existing.endswith(".uvflg"):
            return existing
        # AIPS .uvflg needs converting to CASA flag commands against the FITS-IDI files.
        idi_files = handler.find_data_files(self._code, obs.work_dir)
        if not idi_files:
            # The files may have been imported from elsewhere (import_data(files=...)
            # pointing outside work_dir) — fall back to what import actually read, rather
            # than silently dropping the a-priori flags just because work_dir is empty.
            idi_files = [f for f in obs._state.inputs("import_data") if Path(f).is_file()]
        if not idi_files:
            warnings.warn(f"{self._code}: {Path(existing).name} found but no FITS-IDI files are "
                          "present to convert it against; a-priori flags not applied")
            return None
        handler.prepare_for_import(idi_files, obs.work_dir, project_code=self._code, tsys=False)
        return handler.get_flag_file(self._code, obs.work_dir)

    def autocorr(self, *, force: bool = False) -> float:
        """Flag autocorrelations."""
        return self._run("autocorr", force=force)

    def tsys_excess(self, *, force: bool = False) -> int:
        """Flag the targets (and check sources) of an antenna while its measured Tsys is far above its quiet level.

        ``[flagging].tsys_excess_factor`` (4; 0 turns it off) times the antenna's median Tsys
        (:func:`vlbipy.flag_cmd.tsys_excess_ranges`, on the raw SYSCAL measurements). The calibrators keep those
        data: their self-calibration measures what the a-priori calibration missed then. ``tsys_excess_fields =
        "all"`` flags every field. Returns the number of time ranges flagged.
        """
        from ..flag_cmd import tsys_excess_commands, tsys_excess_ranges
        obs = self._obs
        step = "flag_tsys_excess"
        if not obs._state.should_run(step, force=force):
            return 0
        cfg = obs.config.get("flagging", {})
        factor = float(cfg.get("tsys_excess_factor", 4.0) or 0.0)
        if factor <= 0 or not self._backend.requires_data_files:
            obs._state.mark_complete(step, outputs=[])
            return 0
        observed = list(obs.metadata.source_names) if obs.metadata else list(obs.sources.names)
        if str(cfg.get("tsys_excess_fields", "targets")).lower() == "all":
            fields = observed
        else:
            fields = [s.name for s in obs.sources.targets + list(getattr(obs.sources, "check_sources", []))
                      if s.name in observed]
        if not fields:
            obs._state.mark_complete(step, outputs=[])
            return 0
        from ..ai.tsys import read_syscal
        ms = self._backend.ms_path(self._code)
        try:
            ranges = tsys_excess_ranges(read_syscal(ms), factor=factor)
        except Exception as exc:  # noqa: BLE001 - no SYSCAL (VLBA, nominal Tsys): nothing to judge
            logger.info("flag.tsys_excess: no measured Tsys to judge ({})", exc)
            obs._state.mark_complete(step, outputs=[])
            return 0
        if ranges:
            commands = tsys_excess_commands(ranges, fields)
            self._backend.tasks.flagdata(vis=str(ms), mode="list", inpfile=commands, flagbackup=False,
                                         action="apply")
            hours = {}
            for name, start, end in ranges:
                hours[name] = hours.get(name, 0.0) + (end - start) / 3600.0
            logger.info("flag.tsys_excess: {} on {} where the Tsys exceeds {:g}x its quiet level ({})",
                        ", ".join(f"{n} {h:.1f} h" for n, h in hours.items()), ", ".join(fields), factor,
                        f"{len(ranges)} range(s)")
        else:
            logger.info("flag.tsys_excess: no antenna's Tsys exceeds {:g}x its quiet level", factor)
        obs._state.mark_complete(step, outputs=[f"{len(ranges)} ranges"])
        return len(ranges)

    def edges(self, *, force: bool = False, edge_channels: Optional[int] = None,
              table: Optional[CalTable] = None, plot: bool = True, step: str = "flag_edges",
              **kwargs) -> dict:
        """Flag the subband edge channels, measuring how many from the bandpass when possible.

        Resolution order: an explicit ``edge_channels=N`` wins; otherwise, when a
        bandpass table exists and the backend can analyse it, the roll-off
        actually present in the data decides (``[flagging].edge_outlier_sigma``,
        ``[flagging].max_edge_fraction``); otherwise the blind
        ``[flagging].edge_channels_fraction`` is used. Every subband gets the
        same trim: they share a signal path, and a ragged per-subband trim would
        leave non-uniform channel coverage.

        Parameters
        ----------
        step : str
            State name this run is recorded under, so the pipeline can measure the
            edges again on the bandpass of a later pass (``flag_edges_final``) and
            still resume correctly. Flags only add up: a second run flags what the
            re-solved bandpass shows and leaves the first trim in place.

        Returns
        -------
        dict
            ``n_edge``, ``n_channels``, ``method`` (``explicit`` / ``measured`` /
            ``fraction``), ``flagged_fraction_of_data`` and, when measured, the
            per-channel profiles.
        """
        obs = self._obs
        if not obs._state.should_run(step, force=force):
            return {}
        cfg = obs.config.get("flagging", {})
        n_channels = int(obs.metadata.freq_setup.n_channels) if obs.metadata else 0
        table = table or obs._table("bpass")
        measurement: dict = {}
        if edge_channels is not None:
            measurement = {"n_edge": int(edge_channels), "n_channels": n_channels, "method": "explicit"}
        elif table is not None and self._backend.supports("flag", "measure_edge_channels"):
            measurement = self._backend.flag.measure_edge_channels(
                self._code, table, threshold=cfg.get("edge_outlier_sigma", 6.0),
                max_edge_fraction=cfg.get("max_edge_fraction", 0.25),
                min_drop=float(cfg.get("edge_min_drop", 0.3)))
            # The backend may report its own verdict (e.g. "narrowband" when the subbands
            # are too narrow to have an edge); only label it "measured" when it did not.
            measurement.setdefault("method", "measured")
        else:
            fraction = float(cfg.get("edge_channels_fraction", 0.1))
            measurement = {"n_edge": int(round(n_channels * fraction)), "n_channels": n_channels,
                           "method": "fraction", "edge_fraction": fraction}
            logger.info("flag.edges: no bandpass to measure the roll-off from; flagging {:.0%} of "
                        "each subband edge", fraction)
        n_edge = int(measurement.get("n_edge", 0))
        per_antenna = measurement.get("per_antenna") or {}
        if n_edge > 0 or any(left or right for left, right in per_antenna.values()):
            measurement["flagged_fraction_of_data"] = self._backend.flag.run(
                self._code, "edges", edge_channels=n_edge, n_channels=measurement.get("n_channels", 0),
                edge_fraction=measurement.get("edge_fraction", 0.0), per_antenna=per_antenna,
                **kwargs)
            if measurement["flagged_fraction_of_data"] >= _HIGH_FLAG_FRACTION:
                warnings.anomaly(f"{self._code}: flag[edges] removed "
                                 f"{measurement['flagged_fraction_of_data']:.1%} of data")
        else:
            measurement["flagged_fraction_of_data"] = 0.0
            logger.info("flag.edges: the subbands are flat to the edges; nothing to flag")
        # The edge trim is one number per antenna; what the bandpass could not solve (or had to
        # boost several-fold) in a particular subband is flagged where it is.
        if table is not None and self._backend.supports("flag", "bandpass_gaps"):
            gaps = self._backend.flag.bandpass_gaps(self._code, table,
                                                    min_gain=float(cfg.get("bandpass_min_gain", 0.5)))
            measurement["bandpass_gaps"] = {k: v for k, v in gaps.items() if k != "commands"}
        if plot and measurement["method"] == "measured":
            obs.plot.bandpass_profile(measurement)
        obs._state.mark_complete(step, outputs=[f"edge={n_edge}", measurement["method"]])
        return measurement

    def quack(self, *, force: bool = False, per_antenna: Optional[dict] = None,
              interval: Optional[float] = None, field: str = "", column: str = "data",
              **kwargs) -> float:
        """Flag the slewing/settling time at the start of every scan, per antenna.

        Runs *before* calibration (SKILL step 7) so the instrumental solutions
        are never fitted on off-source data. Resolution order: ``per_antenna``
        (``{"EF": 4, ...}`` seconds, default ``[flagging.quack_antennas]``),
        then a single ``interval`` for the whole array (default
        ``[flagging].quack_interval``), and only when neither is configured is
        the ramp measured from the ``column`` data per antenna over every field
        (``[flagging].quack_sigma``, ``quack_max_seconds``).
        """
        obs = self._obs
        if not obs._state.should_run("flag_quack", force=force):
            return 0.0
        cfg = obs.config.get("flagging", {})
        per_antenna = per_antenna if per_antenna is not None else dict(cfg.get("quack_antennas", {}) or {})
        interval = float(interval if interval is not None else cfg.get("quack_interval", 0) or 0)
        # Antenna slewing depresses every baseline of that antenna regardless of the
        # source being observed, so the ramp is measured on every field: restricting
        # to the phase calibrator leaves too few scans for the per-scan median to
        # detect an antenna that only slews through part of the schedule (RSM07 WB).
        measure_on = list(obs.sources)
        if per_antenna:
            logger.info("flag.quack: configured per-antenna intervals {}",
                        ", ".join(f"{a} {s:g}s" for a, s in sorted(per_antenna.items())))
        elif interval > 0:
            logger.info("flag.quack: configured interval {:g} s for every antenna", interval)
        elif self._backend.supports("flag", "quack"):
            logger.info("flag.quack: no interval configured; measuring the ramp per antenna "
                        "on the {} column", column)
        else:
            logger.info("flag.quack: no interval configured and backend {} cannot measure it; "
                        "nothing to flag", self._backend.kind)
        flagged = self._backend.flag.quack(
            self._code, per_antenna=per_antenna or None, interval=interval,
            field=field or ",".join(s.name for s in measure_on), column=column,
            sigma=cfg.get("quack_sigma", 2.0), max_seconds=cfg.get("quack_max_seconds", 120.0),
            metadata=obs.metadata, **kwargs)
        if flagged >= _HIGH_FLAG_FRACTION:
            warnings.anomaly(f"{self._code}: flag[quack] removed {flagged:.1%} of data")
        obs._state.mark_complete("flag_quack")
        return flagged

    def tfcrop(self, *, force: bool = False, column: str = "data", field: str = "", **kwargs) -> float:
        """Time-frequency auto-flag on calibrators only, judged per baseline.

        ``column`` selects the data the statistics are computed on: ``"data"``
        before calibration, ``"corrected"`` afterwards. Flags are never extended
        across baselines (``[flagging].tfcrop`` may override cutoffs).
        """
        params = dict(self._obs.config.get("flagging", {}).get("tfcrop", {}))
        params.update(kwargs)
        field = field or ",".join(s.name for s in self._obs.sources.calibrators)
        return self._run("tfcrop", field=field, force=force, datacolumn=column, **params)

    def initial(self, *, force: bool = False) -> float:
        """Initial flagging of the calibrators before any solve (SKILL step 8).

        Only strong outliers are meant to go here — spikes, near-zero
        amplitudes, clearly bad scans. With the smart flagger (:meth:`smart_outliers`, ``[flagging.smart]``,
        dask-ms) this is its ``precal`` pass on the raw data of every calibrator the fringe fit solves on;
        otherwise the per-baseline tfcrop with its default cutoffs. Before either, the stretches of an amplitude
        calibrator observed by e-MERLIN that carry only noise on the outstation baselines are flagged
        (:meth:`CalibrateNamespace.flag_amplitude_calibrator_noise`). Deep flagging waits until the data are
        calibrated (see :meth:`outliers`).
        """
        smart = self.smart_enabled()
        step = self.SMART_STAGES["precal"][0] if smart else "flag_tfcrop"
        # The amplitude calibrator's noise stretches first: the fringe fit solves it on its own, and the outlier
        # statistics should not model the noise either.
        if force or self._obs._state.status(step) != "done":
            self._obs.calibrate.flag_amplitude_calibrator_noise()
        if smart:
            return float(self.smart_outliers(stage="precal", force=force).get("flagged_fraction_of_data", 0.0))
        return self.tfcrop(force=force, column="data")

    def statistics(self) -> dict:
        """Flagging statistics: total and per antenna / subband, over observable data only.

        Excludes autocorrelations, never-recorded visibilities (a station
        absent from a scan, or a subband it did not observe) and, once
        :meth:`apriori` has recorded them, the a-priori flags (off source,
        slewing, known station problems), so a fraction reports what the
        reduction flagged rather than the schedule. The a-priori share is
        reported apart (``apriori_fraction``). The result is kept on
        ``obs.flag_statistics`` and included in :meth:`Observation.report`.
        """
        obs = self._obs
        if not self._backend.supports("flag", "summary"):
            logger.info("flag.statistics: backend {} cannot count flags; skipping", self._backend.kind)
            return {}
        report = self._backend.flag.summary(self._code)
        obs.flag_statistics = report
        if self._backend.requires_data_files:
            try:
                path = Path(obs.work_dir) / ".flag_statistics.json"
                path.write_text(json.dumps(report, default=float), encoding="utf-8")
            except Exception:  # noqa: BLE001 - a reporting cache; statistics already succeeded
                logger.debug("flag.statistics: could not persist {}", path)
        worst = sorted(report.get("antenna", {}).items(), key=lambda kv: -kv[1]["fraction"])
        if report.get("apriori"):
            logger.info("flag.statistics: {:.1%} of the data flagged by the reduction (after the a-priori flags, "
                        "which took {:.1%} of the recorded data); per antenna: {}",
                        report.get("fraction", 0.0), report.get("apriori_fraction", 0.0),
                        ", ".join(f"{a} {v['fraction']:.0%} (+{v.get('apriori_fraction', 0.0):.0%} a priori)"
                                  for a, v in worst))
        else:
            logger.info("flag.statistics: {:.1%} of the recorded data flagged; per antenna: {}",
                        report.get("fraction", 0.0), ", ".join(f"{a} {v['fraction']:.0%}" for a, v in worst))
        heavy = [(antenna, values["fraction"]) for antenna, values in worst
                 if values["observable"] and values["fraction"] >= 0.9]
        # Each antenna is its own item of the summary; on the console one line sums them up (EM178: 14).
        for antenna, fraction in heavy:
            warnings.anomaly(f"{self._code}: antenna {antenna} has {fraction:.0%} of its recorded data flagged",
                             console=len(heavy) == 1)
        if len(heavy) > 1:
            low, high = f"{heavy[-1][1]:.0%}", f"{heavy[0][1]:.0%}"
            warnings.anomaly(f"{self._code}: {len(heavy)} antennas have {low if low == high else f'{low}-{high}'} "
                             f"of their recorded data flagged: {', '.join(a for a, _ in heavy)}", record=False)
        return report

    def aoflagger(self, *, force: bool = False) -> float:
        """Run AOFlagger on calibrators only (targets are protected)."""
        field = ",".join(s.name for s in self._obs.sources.calibrators)
        return self._run("aoflagger", field=field, force=force)

    def outliers(self, *, field: str = "", threshold: Optional[float] = None,
                 dry_run: bool = False, force: bool = False, step: str = "flag_outliers",
                 **kwargs) -> dict:
        """Flag points that break their own baseline's smoothness (amplitude-driven).

        With the smart flagger enabled (:meth:`smart_enabled`) this is its ``phasecal`` pass instead (after the
        off-source measurement on the first pass), recorded under ``flag_smart_phasecal[_<suffix of step>]``.

        Run this after the full calibration is applied: on calibrated data each
        baseline should vary smoothly in time and frequency, so what stands out
        is a defect. Judging every baseline against itself keeps legitimately
        bright short spacings (eMERLIN within the EVN) from being flagged away.

        Parameters
        ----------
        step : str
            State name this run is recorded under, so the pipeline can flag
            outliers more than once (e.g. again after reweighting) and still
            resume correctly.
        """
        obs = self._obs
        if not dry_run and not obs._state.should_run(step, force=force):
            return {}
        cfg = obs.config.get("flagging", {})
        if not cfg.get("flag_outliers", True):
            logger.info("outliers: skipped ([flagging].flag_outliers is false)")
            if not dry_run:
                obs._state.mark_complete(step)
            return {}
        if self.smart_enabled():
            # The smart pass replaces the per-baseline spikes on the phase-reference sources; the off-source
            # measurement still runs first, for the faint fields the smart pass never reads.
            if step == "flag_outliers" and not field and cfg.get("flag_off_source", True):
                self.off_source(dry_run=dry_run)
            smart_step = "flag_smart_phasecal" + step[len("flag_outliers"):]
            report = self.smart_outliers(field or None, stage="phasecal", step=smart_step, dry_run=dry_run,
                                         force=force, **kwargs)
            if not dry_run:
                obs._state.mark_complete(step)
            return report
        # An antenna still slewing at the start of a scan is not a statistical outlier of one baseline
        # but one antenna pulling all of its baselines down. Found once, on the first pass: the typical
        # times given to the faint fields count from each antenna's first unflagged sample, so a second
        # application would move that sample and flag again.
        # The outlier passes read the corrected column per field, through the deferred calibration (DATA corrected
        # as it is read): the chain is re-solved after every one of them, so a written column would be thrown
        # away (7.5 s against 12.8 s with the write on an LBA epoch; 20 min of writing on a 70 GB EVN one).
        if step == "flag_outliers" and not field and cfg.get("flag_off_source", True):
            self.off_source(dry_run=dry_run)
        report = self._backend.flag.outliers(
            self._code, field=field, dry_run=dry_run, metadata=obs.metadata,
            threshold=threshold if threshold is not None else cfg.get("outlier_sigma", 5.0),
            **{"gross_departure": cfg.get("outlier_gross_departure", 0.25),
               "gross_max_fraction": cfg.get("outlier_gross_max_fraction", 0.35), **kwargs})
        share = report.get("flagged_fraction_of_data", 0.0)
        if share >= _HIGH_FLAG_FRACTION:
            warnings.anomaly(f"{self._code}: outlier flagging removed {share:.1%} of the data")
        if not dry_run:
            obs._state.mark_complete(step)
        return report

    def off_source(self, *, dry_run: bool = False, **kwargs) -> dict:
        """Flag antennas while they are not on source, measured on the calibrated data.

        The fringe finders and phase calibrators are measured sample by sample; the
        targets and check sources, too faint for that, get the time each antenna
        typically arrives late (see the backend's ``flag.off_source``). Needs the
        calibration applied, so the pipeline runs it at the start of the first
        outlier pass. A failure is a warning, not a failed run.

        Returns
        -------
        dict
            The backend report (``commands``, ``per_antenna``, ``typical``, ...), empty when skipped.
        """
        obs = self._obs
        if not self._backend.supports("flag", "off_source"):
            return {}
        cfg = obs.config.get("flagging", {})
        with_data = list(obs.metadata.source_names) if obs.metadata else list(obs.sources.names)
        bright = [s.name for s in list(obs.sources.fringe_finders) + list(obs.sources.phase_calibrators)
                  if s.name in with_data]
        bright = list(dict.fromkeys(bright))
        if not bright:
            logger.info("off source: no fringe finder or phase calibrator with data to measure on; skipped")
            return {}
        try:
            return self._backend.flag.off_source(
                self._code, fields=bright, transfer_fields=[n for n in with_data if n not in bright],
                level=float(cfg.get("off_source_level", 0.8)), dry_run=dry_run, metadata=obs.metadata, **kwargs)
        except BackendError as exc:
            warnings.warn(f"{self._code}: off-source flagging failed ({exc}); continuing without it")
            return {}

    #: Smart-outlier passes: stage -> (state step, data column, phases tested). Raw data are tested on the complex
    #: values too: the phase part has its own noise, which takes up their wander (docs/smart_outliers_appendix.md).
    SMART_STAGES = {"precal": ("flag_smart_precal", "data", True),
                    "phasecal": ("flag_smart_phasecal", "corrected", True),
                    "target": ("flag_smart_target", "corrected", False),
                    "manual": ("flag_smart_outliers", "corrected", True)}
    #: ``[flagging.smart]`` keys that are not :class:`difmapy.outliers.OutlierSettings` fields.
    SMART_OPTIONS = {"enabled", "target_phases", "timebin", "channel_blocks", "full_scan_fraction"}

    def _smart_config(self) -> dict:
        return dict(self._obs.config.get("flagging", {}).get("smart", {}) or {})

    def smart_enabled(self) -> bool:
        """Whether the pipeline flags with :meth:`smart_outliers` (``[flagging.smart].enabled`` and a backend that
        has it: dask-ms) instead of tfcrop before the calibration and per-baseline outliers after it."""
        if not (self._smart_config().get("enabled", True) and self._backend.supports("flag", "smart_outliers")):
            return False
        import importlib.util
        if importlib.util.find_spec("difmapy") is None:          # the statistics live in difmapy
            warnings.warn(f"{self._code}: [flagging.smart] is enabled but difmapy is not installed; the pipeline "
                          "flags with tfcrop and the per-baseline outlier pass instead")
            return False
        return True

    def _smart_fields(self, stage: str) -> list[str]:
        """The fields a pass reads: every calibrator the fringe fit solves on (precal: fringe finders, phase
        calibrators, amplitude and polarization calibrators), phase-reference sources (phasecal; the targets
        without phase referencing), targets and check sources (target), every source (manual)."""
        obs = self._obs
        with_data = list(obs.metadata.source_names) if obs.metadata else list(obs.sources.names)
        finders = [s.name for s in obs.sources.fringe_finders]
        calibrators = [s.name for s in obs.sources.phase_calibrators + obs.sources.amplitude_calibrators
                       + obs.sources.polarization_calibrators]
        targets = [s.name for s in obs.sources.targets] + [s.name for s in getattr(obs.sources, "check_sources", [])]
        if stage == "precal":
            names = finders + calibrators
        elif stage == "phasecal":
            names = [n for n in obs.phaseref_plan().references if n not in finders] or targets
        elif stage == "target":
            names = targets
        else:
            names = with_data
        return [n for n in dict.fromkeys(names) if n in with_data]

    def smart_outliers(self, fields=None, *, stage: str = "manual", column: Optional[str] = None,
                       step: Optional[str] = None, dry_run: bool = False, force: bool = False, **overrides) -> dict:
        """Antenna-based outlier flagging (``vlbipy flag smart-outliers``; :mod:`difmapy.outliers`).

        Every field is modelled on its own: per baseline, subband, channel block and hand the complex
        visibilities follow a smooth trend; the departures beyond ``sigma`` are traced to the antenna common to
        most of them, which is flagged over the time/frequency range they span (edges included), and the model
        is fitted again until nothing new turns up. With ``[flagging].phaseref_gaps`` off, an antenna that loses
        (nearly) a whole scan of a phase calibrator is flagged in the target scans next to it too; otherwise
        :meth:`phaseref_gaps` does that at the end of the self-calibration, for every flag of the references.

        Parameters
        ----------
        fields : str or list of str, optional
            Field names (comma-separated); default from the stage (:meth:`_smart_fields`).
        stage : str
            ``precal`` (raw data of the calibrators, before any solve), ``phasecal`` (after the instrumental
            calibration and mbd2, on the phase-reference sources), ``target`` (after self-calibration, on the
            targets and check sources) or ``manual``. Sets the default column, whether the phases are tested
            (always, raw data included, except on the targets unless ``[flagging.smart].target_phases``) and the
            state step.
        column : str, optional
            ``data`` or ``corrected`` (the stage's by default).
        step : str, optional
            State step to record under (the stage's by default).
        dry_run : bool
            Find the flags, apply nothing (no state recorded).
        **overrides
            :class:`difmapy.outliers.OutlierSettings` fields and ``timebin`` / ``channel_blocks`` /
            ``full_scan_fraction``, over ``[flagging.smart]``.

        Returns
        -------
        dict
            The backend report: ``commands``, per-field ``fields`` summaries, ``flagged_fraction_of_data``
            (empty when skipped).
        """
        obs = self._obs
        if stage not in self.SMART_STAGES:
            raise ValueError(f"smart_outliers: stage must be one of {', '.join(self.SMART_STAGES)}, not {stage!r}")
        default_step, default_column, phases = self.SMART_STAGES[stage]
        step = step or default_step
        if not dry_run and not obs._state.should_run(step, force=force):
            return {}
        if not self._backend.supports("flag", "smart_outliers"):
            raise StepError(step, f"backend {self._backend.kind} has no smart outlier flagging (use dask-ms)")
        config = {**self._smart_config(), **overrides}
        if stage == "target":
            phases = bool(config.get("target_phases", False))
        names = [f.strip() for f in fields.split(",")] if isinstance(fields, str) else list(fields or [])
        names = [n for n in names if n] or self._smart_fields(stage)
        if not names:
            logger.info("smart outliers [{}]: no field to flag", stage)
            if not dry_run:
                obs._state.mark_complete(step, outputs=[])
            return {}
        column = column or default_column
        settings = {k: v for k, v in config.items() if k not in self.SMART_OPTIONS}
        settings.setdefault("align_phases", column == "data")
        settings.setdefault("use_phases", phases)
        plan = obs.phaseref_plan()
        # The receiver scans next to a lost reference scan: the phase-reference gap pass at the end of the
        # self-calibration counts every flag, whichever step set it; only without it does this pass extend its own.
        receivers = {} if stage == "target" or self.phaseref_gaps_rule() else \
            {ref: list(plan.receivers) for ref in plan.references}
        logger.info("smart outliers [{}]: {} on {} ({} phases)", stage, column, ", ".join(names),
                    "with" if settings["use_phases"] else "without")
        report = self._backend.flag.smart_outliers(
            self._code, fields=names, column=column, settings=settings, receivers=receivers, dry_run=dry_run,
            timebin=float(config.get("timebin", 15.0)), channel_blocks=int(config.get("channel_blocks", 8)),
            full_scan_fraction=float(config.get("full_scan_fraction", 0.9)))
        self._record_smart(stage, report, dry_run=dry_run)
        if not dry_run:
            obs._state.mark_complete(step, outputs=[f"{len(report.get('commands', []))} commands"])
        return report

    def _record_smart(self, stage: str, report: dict, *, dry_run: bool) -> None:
        """Warn about heavily flagged fields/antennas and keep the report (commands included) on disk."""
        for name, entry in report.get("fields", {}).items():
            if entry.get("fraction", 0.0) >= _HIGH_FLAG_FRACTION:
                warnings.anomaly(f"{self._code}: smart outliers [{stage}] {'would flag' if dry_run else 'flagged'} "
                                 f"{entry['fraction']:.0%} of {name}")
            for antenna, share in entry.get("antennas", {}).items():
                if share >= 0.5:
                    warnings.anomaly(f"{self._code}: smart outliers [{stage}]: {antenna} loses {share:.0%} of its "
                                     f"data on {name}")
        if not self._backend.requires_data_files:
            return
        path = Path(self._obs.work_dir) / "flags" / f"{self._code}.smart_outliers.{stage}{'.dry' if dry_run else ''}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
            logger.info("smart outliers [{}]: report and {} command(s) in {}", stage,
                        len(report.get("commands", [])), path)
        except OSError as exc:  # a record only: the flags are applied already
            logger.warning("smart outliers: could not write {} ({})", path, exc)

    def phaseref_gaps_rule(self) -> str:
        """``[flagging].phaseref_gaps``: "any" (default), "every", or "" when off (false, "off")."""
        value = self._obs.config.get("flagging", {}).get("phaseref_gaps", "any")
        if value is False or str(value).strip().lower() in ("", "off", "false", "none"):
            return ""
        value = "any" if value is True else str(value).strip().lower()
        if value not in ("any", "every"):
            raise StepError("flag_phaseref_gaps", f"[flagging].phaseref_gaps must be 'any', 'every' or false, "
                                                  f"got {value!r}")
        return value

    def phaseref_gaps(self, *, force: bool = False, dry_run: bool = False) -> dict:
        """Flag the receiver scans an antenna has no usable phase-reference scan next to (``flag_phaseref_gaps``).

        A target or check source takes its phases from the reference scans on either side of it; where an antenna
        has no usable data in any reference scan between a receiver scan and the neighbouring receiver scan (or
        the end of the observation), in a hand and subband, the receiver scan is flagged for it there: its
        solutions would come from a whole cycle further away. Read on the calibrated splits of the references, so
        every flag counts (a-priori, outlier passes, AI flags, the calibration's own); see
        :mod:`vlbipy.solvers.phaseref_gaps`. ``[flagging].phaseref_gaps``: "any" (one usable scan of either
        reference on each side is enough; default), "every" (the nearest scan of every reference), false.

        The pipeline runs it once the self-calibration chain is complete and every source is split, before the
        amplitude corrections from the calibrators. The flags go to the parent and to the receivers' splits,
        which are not split again for them.

        Returns
        -------
        dict
            The solver report (``commands``, ``cells``, ``per_antenna``, ``receivers``), empty when skipped.
        """
        from ..phaseref import interpolation_pair
        from ..solvers import phaseref_gaps
        obs = self._obs
        step = "flag_phaseref_gaps"
        rule = self.phaseref_gaps_rule()
        if not rule or not self._backend.requires_data_files or obs.metadata is None or not obs.metadata.scans:
            return {}
        plan = obs.phaseref_plan()
        with_data = set(obs.metadata.source_names)
        references = [name for name in plan.references if name in with_data]
        receivers = [name for name in plan.receivers if name in with_data]
        if not references or not receivers:
            return {}
        if not dry_run and not obs._state.should_run(step, force=force):
            return {}
        coords = dict(getattr(obs.metadata, "source_coords", {}) or {})
        references_of = {}
        for receiver in receivers:
            pool = list(references)
            if plan.strategy == "interpolate" and len(references) >= 2:
                try:
                    first, second, _, _ = interpolation_pair(references, coords, receiver, plan.max_extrapolation)
                    pool = [first, second]
                except ValueError:
                    pass
            references_of[receiver] = pool
        splits = {name: obs.clean.split_ms(name) for name in dict.fromkeys(references + receivers)}
        scans = [{"source": s.source, "time_start": s.time_start, "time_end": s.time_end}
                 for s in obs.metadata.scans]
        report = phaseref_gaps.find(scans, splits, references_of, require=rule)
        t0 = min(s["time_start"] for s in scans)
        if report["commands"] and not dry_run:
            self._backend.tasks.flagdata(vis=str(self._backend.ms_path(self._code)), mode="list",
                                         inpfile=report["commands"], flagbackup=False, action="apply")
            self._flag_splits(report["commands"], {name: splits[name] for name in receivers})
        logger.info("phase-reference gaps [{}]: {} receiver scan x hand x subband cell(s) {} ({} command(s)): {}",
                    rule, sum(report["per_antenna"].values()), "would be flagged" if dry_run else "flagged",
                    len(report["commands"]), phaseref_gaps.summary(report, t0))
        path = Path(obs.work_dir) / "flags" / f"{self._code}.phaseref_gaps{'.dry' if dry_run else ''}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        except OSError as exc:  # a record only: the flags are applied already
            logger.warning("phase-reference gaps: could not write {} ({})", path, exc)
        if not dry_run:
            obs._state.mark_complete(step, outputs=[f"{len(report['commands'])} commands"])
        return report

    def _flag_splits(self, commands: list[str], splits: dict) -> None:
        """Apply flag commands made for the parent (each naming its ``field``) to the splits of those fields,
        so that they carry the flags without being split again."""
        from ..interactive import add_to_flag_snapshot, read_flags
        for name, split in splits.items():
            mine = [c for c in commands if f"field='{name}'" in c]
            if not mine or not Path(split).is_dir():
                continue
            before = read_flags(str(split)) if Path(f"{split}.flags0.npz").is_file() else None
            self._backend.tasks.flagdata(vis=str(split), mode="list", inpfile=mine, flagbackup=False,
                                         action="apply")
            if before is not None:
                try:
                    add_to_flag_snapshot(str(split), before)       # the parent has them already
                except Exception as exc:  # noqa: BLE001 - the snapshot is a convenience, not a product
                    logger.debug("could not update the flag snapshot of {}: {}", split, exc)

    def from_file(self, path: str, *, force: bool = False) -> float:
        """Apply flags from an external flag command file."""
        return self._run("from_file", force=force, flagfile=path)

    def from_split(self, source: TargetLike = None, *, flag_backup: bool = True) -> int:
        """Carry flags edited in a per-source split (e.g. by difmapy) to the parent measurement set.

        Compares ``calibrated_data/<code>_<role>_<source>.ms`` with the FLAG snapshot taken
        when it was split and applies the newly flagged rows as ``flagdata``
        commands (baseline, subband, time range). Returns the number of commands.
        """
        from ..interactive import flag_commands_from_split, run_flag_commands
        obs = self._obs
        src = self._resolve_source_name(source)
        split = obs.product("calibrated_data", src, ".ms")
        if not split.is_dir():
            raise StepError("flag_from_split", f"{self._code}: no split measurement set for {src} at {split}")
        commands = flag_commands_from_split(str(split), field=src)
        if commands:
            run_flag_commands(str(self._backend.ms_path(self._code)), commands, flag_backup=flag_backup)
            from ..interactive import snapshot_flags
            snapshot_flags(str(split))        # the split now matches the parent again
        logger.info("flag.from_split[{}]: {} command(s) applied to the parent measurement set", src, len(commands))
        return len(commands)

    def manual(self, *, force: bool = False, **selection) -> float:
        """Apply a manual flag selection (e.g. antenna/spw/timerange)."""
        return self._run("manual", force=force, **selection)

    def weak_polarizations(self, *, force: bool = False) -> dict[str, str]:
        """Flag the receptor of an antenna that shows no signal while its other one does (before any solve).

        Decided on the fringe-SNR survey of the calibrators (:meth:`ScanSNRSurvey.dead_hands`). Fringe SNRs are
        not compared otherwise: the survey solves one delay over all subbands of uncalibrated data, so a hand
        whose instrumental subband phases differ loses coherence, not amplitude (V589D: MP's RCP came out 5.2
        times below its LCP and was flagged, while subband by subband both hands have the same fringe SNR). A
        receptor that is detected but weak is caught later, on amplitudes, once the scalar bandpass has solved
        both hands of every antenna (:meth:`weak_polarizations_from_gains`). ``[flagging].weak_polarization_ratio
        = 0`` turns both off.

        (db3525f had this; the restore of 89c91e2 brought back the SNR-ratio rule, ScanSNRSurvey.weak_hands.)

        Returns
        -------
        dict
            ``{antenna: flagged hand}``.
        """
        obs = self._obs
        step = "flag_weak_polarization"
        if not obs._state.should_run(step, force=force):
            return {}
        if float(obs.config.get("flagging", {}).get("weak_polarization_ratio", 5.0) or 0.0) <= 0 or \
                not self._backend.supports("calibrate", "scan_snr"):
            obs._state.mark_complete(step, outputs=[])
            return {}
        detection = float(obs.config.get("calibration", {}).get("detection_snr", 7.0))
        dead = obs.calibrate.scan_snr().dead_hands(detection=detection)
        flagged = {}
        for antenna, (hand, weak_snr, strong_snr) in dead.items():
            flagged[antenna] = self._flag_hand(antenna, hand, f"has no fringes (median SNR {weak_snr:.1f} on the "
                                                              f"calibrator scans where the other hand has "
                                                              f"{strong_snr:.0f})")
        if not flagged:
            logger.info("flag[weak_polarization]: both hands of every antenna have fringes")
        obs._state.mark_complete(step, outputs=[f"{a}:{h}" for a, h in flagged.items()])
        return flagged

    def weak_polarizations_from_gains(self, levels: dict) -> dict[str, str]:
        """Flag the receptor of an antenna whose amplitude is much below that of its other one.

        ``levels`` compares the two hands of every antenna in the scalar-bandpass solutions, before they are
        normalised (:meth:`CasaCalibrationOps._hand_levels`): one amplitude per hand, subband and calibrator.
        A hand ``[flagging].weak_polarization_ratio`` (5) times weaker in the median over the solutions both
        have, or solved nowhere while the other is solved in three or more, loses its parallel hand and both
        cross hands.

        Returns
        -------
        dict
            ``{antenna: flagged hand}`` (only the ones flagged now).
        """
        ratio = float(self._obs.config.get("flagging", {}).get("weak_polarization_ratio", 5.0) or 0.0)
        flagged = {}
        if ratio <= 0:
            return flagged
        for antenna, level in (levels or {}).items():
            solved, value = level.get("solved", {}), level.get("ratio")
            if solved.get("LL", 0) == 0 and solved.get("RR", 0) >= 3:
                hand, how = "LL", "has no amplitude solution in any subband while its RCP has"
            elif solved.get("RR", 0) == 0 and solved.get("LL", 0) >= 3:
                hand, how = "RR", "has no amplitude solution in any subband while its LCP has"
            elif value and (value >= ratio or value <= 1.0 / ratio) and \
                    self._weak_hand_evidence(level, "LL" if value >= ratio else "RR"):
                hand = "LL" if value >= ratio else "RR"
                other = "RR" if hand == "LL" else "LL"
                how = f"is {max(value, 1.0 / value):.1f} times weaker than its " \
                      f"{'RCP' if hand == 'LL' else 'LCP'} in amplitude (scalar bandpass)"
                if level.get("pairs", 0) < 3:
                    how += f", solved in only {solved.get(hand, 0)} of the {solved.get(other, 0)} solutions " \
                           f"its {'RCP' if hand == 'LL' else 'LCP'} has"
            else:
                continue
            # The scalar bandpass is solved on the phase calibrators, where a weak station may solve a hand in
            # no subband while the fringe finder shows it plainly (V589C: KE, RCP solved in 2 of 8 subbands, LCP
            # in none; LCP detected at the same coherence as RCP in every fringe-finder scan). A hand the fringe
            # survey detects is weak on these sources, not dead.
            seen = self._hand_detections(antenna, hand)
            if seen >= HAND_DETECTED_SCANS and "no amplitude solution" in how:
                logger.info("flag[weak_polarization]: {} {} {}, but the fringe survey or the instrumental fringe fit "
                            "detects it ({} scans or subband solutions): weak on the phase calibrators, not dead; "
                            "left unflagged", antenna,
                            "LCP" if hand == "LL" else "RCP", how, seen)
                continue
            flagged[antenna] = self._flag_hand(antenna, hand, how)
        return flagged

    @staticmethod
    def _weak_hand_evidence(level: dict, hand: str) -> bool:
        """Whether the solutions back a ``hand`` that the hand ratio puts beyond the threshold: three or more
        (subband, calibrator) pairs, or fewer while the hand solves in at most :data:`WEAK_HAND_SOLVED_FRACTION`
        of the solutions its other hand has (3 or more). A weak hand solves rarely because it is weak, so asking
        it for three pairs left the weakest ones unflagged: V589A's CD LCP, 14 times weaker in the one solution it
        had of the 16 its RCP solved, went into Stokes I and halved the amplitudes on CD baselines."""
        solved = level.get("solved", {})
        if level.get("pairs", 0) >= 3:
            return True
        other = solved.get("RR" if hand == "LL" else "LL", 0)
        return level.get("pairs", 0) >= 1 and other >= 3 and solved.get(hand, 0) <= WEAK_HAND_SOLVED_FRACTION * other

    def _hand_detections(self, antenna: str, hand: str) -> int:
        """Most scans in which one hand of ``antenna`` reaches the detection SNR, over the fringe surveys already made,
        or else the instrumental fringe-fit solutions (:meth:`_instrumental_detections`)."""
        detection = float(self._obs.config.get("calibration", {}).get("detection_snr", 7.0))
        best = 0
        for survey in list(getattr(self._obs, "_snr_surveys", {}).values()):
            if survey is None or antenna not in survey.antennas or hand not in survey.snr:
                continue
            column = survey.antennas.index(antenna)
            best = max(best, sum(1 for row in survey.snr[hand] if row[column] == row[column] and row[column] >= detection))
        return max(best, self._instrumental_detections(antenna, hand, detection))

    def _instrumental_detections(self, antenna: str, hand: str, detection: float) -> int:
        """Solutions (scan x subband) of the instrumental fringe fit (``sbd``, ``sbd2``) in which one hand of
        ``antenna`` reaches ``detection``, the most of either table; 0 when no table can be read.

        The fringe surveys are dropped by every re-solve pass (and are not in memory after a resume), which does not
        survey the flagged data again; the instrumental tables stay in the chain. V589C (2026-12-02): the third pass
        found KE's LCP without a scalar-bandpass solution, no survey left to show it alive, and flagged it - while
        the instrumental fit had it at SNR ~900 in every subband, and the earlier pass level with its RCP."""
        hand_index = {"RR": 0, "LL": 1}.get(hand)
        paths = [t.path for t in self._obs.gaintables if t.cal_type in ("sbd", "sbd2") and t.path]
        if hand_index is None or not paths:
            return 0
        try:
            from ..solvers.apply import load_caltable
        except ImportError:
            return 0
        best = 0
        for path in paths:
            try:
                table = load_caltable(path)
            except Exception as exc:  # noqa: BLE001 - only evidence; a synthetic or unreadable table gives none
                logger.debug("weak-hand check: cannot read {} ({})", path, exc)
                continue
            names = [str(name) for name in table.antenna_names]
            npar = table.snr.shape[-1]
            if antenna not in names or npar < 2:
                continue
            rows = table.antenna1 == names.index(antenna)
            column = hand_index * (npar // 2)              # the first parameter of that hand (phase)
            snr = table.snr[rows][:, :, column]
            good = ~table.flag[rows][:, :, column] & np.isfinite(snr) & (snr >= detection)
            best = max(best, int(good.any(axis=1).sum()))
        return best

    def _flag_hand(self, antenna: str, hand: str, why: str) -> str:
        """Flag one receptor of ``antenna``: its parallel hand and both cross hands, on every baseline."""
        correlations = ",".join([hand, "RL", "LR"])
        self._backend.flag.run(self._code, "manual", antenna=antenna, correlation=correlations)
        done = self._obs.__dict__.setdefault("_flagged_hands", set())
        if (antenna, hand) not in done:
            done.add((antenna, hand))
            warnings.anomaly(f"{self._code}: {antenna} {'LCP' if hand == 'LL' else 'RCP'} {why}; flagged its "
                             f"{correlations} data")
        return hand


class PlotNamespace(Namespace):
    """Diagnostic plotting."""

    #: Maximum number of phase-calibrator scans the per-scan diagnostics fall back to.
    MAX_DIAGNOSTIC_SCANS = 5

    def __call__(self, *, column: str = "corrected", label: str = "") -> list[str]:
        """Produce the standard diagnostic set (see :meth:`diagnostics`)."""
        return self.diagnostics(column=column, label=label)

    def _run_jobs(self, jobs: list[PlotJob], label: str) -> list[str]:
        """Draw a plot set several plots at a time, warning on failures instead of aborting.

        Backend plots run in worker processes, ``call`` jobs here meanwhile
        (:func:`vlbipy.plot_jobs.run_plot_jobs`): at most ``[plotting].workers`` and the CPU count,
        and only as many as fit together in ``[plotting].memory_fraction`` of the free memory.
        Returns the paths written, in job order.
        """
        cfg = self._obs.config.get("plotting", {})
        return run_plot_jobs(self._backend, self._code, jobs, max_workers=plot_workers(cfg.get("workers", "auto"), self._obs.work_dir),
                             memory_fraction=float(cfg.get("memory_fraction", 0.7)), label=label)

    def _draw(self, job: PlotJob):
        """Draw one plot job in this process, now (the single-plot methods: a failure raises)."""
        return draw(self._backend, self._code, job)

    def diagnostics(self, *, column: str = "corrected", label: str = "",
                    force: bool = False) -> list[str]:
        """The standard diagnostic set on one data column (SKILL steps 7 and 15).

        On the raw data (``column="data"``) this shows which antennas actually
        observed, where signal exists and what needs flagging; on the calibrated
        data (``"corrected"``) the same plots must show flat phases near zero
        and stable amplitudes on the calibrators. The set: scan x antenna fringe
        SNR (tplot), per-scan autocorrelation and cross-correlation spectra on
        the fringe finders (raw only), amplitude/phase vs frequency and vs time
        on baselines to the reference antenna, per-baseline corner plots,
        amplitude/phase vs uv distance, the uv coverage (raw only; it does
        not change) and the time evolution of every baseline to the reference
        antenna over the whole observation (raw only, :meth:`time_evolution`).

        Plotting is reporting: a plot that fails is logged as a warning and the
        rest of the set (and the pipeline) carries on. ``[plotting].workers``
        plots are drawn at a time, each in a worker process (see :meth:`_run_jobs`).

        The raw set is recorded as the ``plot_raw`` step: it reads the whole
        dataset and does not change once the a-priori flags are in, so a resumed
        run keeps the plots already on disk (``force=True`` redraws them).

        Returns
        -------
        list of str
            Paths of the PNG files written.
        """
        obs = self._obs
        label = label or ("raw" if column == "data" else "calibrated")
        if column == "data" and label == "raw" and not obs._state.should_run("plot_raw", force=force):
            self._obs.calibrate.scan_snr()     # the survey still drives the calibration selection
            # A project whose raw set was drawn before the time-evolution figures existed gets them now.
            if self._lacks_time_evolution():
                job = PlotJob("time_evolution", call=lambda: self.time_evolution(column=column, label=label))
                self._run_jobs([job], label)
            # Likewise the per-antenna spectra, for a raw set drawn with one figure per scan.
            if self._lacks_antenna_diagnostics():
                self._run_jobs(self._scan_diagnostic_jobs(column=column, label=label), label)
            return sorted(str(p) for p in self._backend.plot.plot_dir("raw").glob("*.png"))
        calibrators = obs.sources.calibrators or obs.sources.targets
        # Raw diagnostics trigger the calibrator-only survey used for calibration
        # selection. Corrected diagnostics only render the comprehensive survey that
        # the orchestrator measured after the final applycal. It goes first: the
        # survey it may measure picks the reference antenna of each per-scan plot.
        written: list[str] = []
        if column == "data" or (obs.metadata and obs.metadata.snr_survey is not None):
            written += self._run_jobs([PlotJob("scan_snr", call=lambda: self.scan_snr())], label)
        jobs: list[PlotJob] = []
        if column == "data" and self._backend.supports("plot", "diagnostic"):
            jobs.append(self._uv_coverage_job("uv_coverage"))
        if self._use_jplotter():
            # Per-field spectra and time series and the whole-track time evolution in one batch of parallel
            # jplotter sessions (seconds per figure instead of minutes). The per-scan spectra are drawn per
            # antenna, which jplotter has no layout for, unless the backend cannot.
            per_antenna = column == "data" and self._backend.supports("plot", "antenna_scan_spectra")
            jobs.append(PlotJob("jplotter", call=lambda: self.jplotter_set(
                column=column, label=label, fields=[s.name for s in calibrators],
                per_scan=column == "data" and not per_antenna,
                time_evolution=column == "data" and self._backend.supports("plot", "time_evolution"))))
            if per_antenna:
                jobs += self._scan_diagnostic_jobs(column=column, label=label)
        else:
            if column == "data":
                jobs += self._scan_diagnostic_jobs(column=column, label=label)
                if self._backend.supports("plot", "time_evolution"):
                    jobs.append(PlotJob("time_evolution", call=lambda: self.time_evolution(column=column,
                                                                                           label=label)))
            jobs += [self._spectrum_job(f"spectrum[{s.name}]", field=s.name, column=column,
                                        label=f"{label}_{s.name}") for s in calibrators]
            jobs += [self._timeseries_job(f"timeseries[{s.name}]", field=s.name, column=column,
                                          label=f"{label}_{s.name}") for s in calibrators]
        jobs += [self._corners_job(f"corners[{s.name}]", field=s.name, column=column, label=f"{label}_{s.name}")
                 for s in calibrators]
        jobs += self._radplot_jobs(column=column, label=label)
        if column == "corrected":
            jobs.append(self._subband_phases_job("subband_phases", column=column, label=label))
        written += self._run_jobs(jobs, label)
        logger.info("plot.diagnostics[{}]: {} plot(s) on the {} column", label, len(written), column)
        if column == "data" and label == "raw":
            obs._state.mark_complete("plot_raw")
        return written

    def final_data(self) -> list[str]:
        """The final-data set on the calibrated column: every source, labelled ``final``.

        uv coverage of all sources in one figure plus a single-panel copy per
        source, amplitude/phase vs uv distance, spectra and per-baseline light
        curves for every source, and the total coherent amplitude light curve.
        The latest model of each imaged source (:func:`~vlbipy.solvers.skymodel.recorded_model`)
        is drawn over its radplot, spectrum and light curves as a grey dashed line,
        averaged exactly like the data (backends whose readers can; a MODEL column
        stands in on the radplot otherwise). Failing plots warn and the set carries on.
        """
        from ..solvers.skymodel import recorded_model
        names = self._all_source_names()
        models = {name: recorded_model(self._obs.work_dir, self._code, name) for name in names}
        logger.info("plot.final_data: model overlay for {}", ", ".join(f"{name} ({len(models[name])} component(s))"
                                                                      for name in names if models[name]) or "no source")
        jobs: list[PlotJob] = []
        if self._backend.supports("plot", "diagnostic"):
            jobs.append(self._uv_coverage_job("uv_coverage"))
        for job in self._radplot_jobs(all_sources=True, column="corrected", label="final", with_model=True):
            job.kwargs["model"] = models.get(job.kwargs["field"]) or None
            reference = preselfcal_data_path(self._obs.work_dir, self._code, job.kwargs["field"])
            job.kwargs["reference"] = str(reference) if reference.is_file() else ""
            jobs.append(job)
        jobs += [self._spectrum_job(f"spectrum[{name}]", field=name, column="corrected", label=f"final_{name}",
                                    model=models[name] or None) for name in names]
        jobs += [self._timeseries_job(f"timeseries[{name}]", field=name, column="corrected", label=f"final_{name}",
                                      model=models[name] or None) for name in names]
        jobs.append(self._lightcurve_job("lightcurve", column="corrected", label="final"))
        written = self._run_jobs(jobs, "final")
        logger.info("plot.final_data: {} plot(s) over {} source(s)", len(written), len(names))
        return written

    def preselfcal_data(self) -> list[str]:
        """Save the radplot data of every source from the corrected column as it is now, meant to be called
        with the chain applied without the self-cal tables (:meth:`CalibrateNamespace.apply_without_selfcal`).

        One ``radplot_data`` job per source, binned like the final radplot (``[export].radplot_time_bin``), to
        :func:`preselfcal_data_path`; :meth:`final_data` draws them in grey under the final data. Earlier files
        are removed first, so a read that fails leaves no overlay from an older calibration.
        Returns the files written.
        """
        obs = self._obs
        names = self._all_source_names()
        for stale in (Path(obs.work_dir) / "selfcal").glob(f"{self._code}.*.preselfcal.radplot.npz"):
            stale.unlink()
        time_bin = obs.config.get("export", {}).get("radplot_time_bin", 10.0)
        jobs = [PlotJob(f"radplot_data[{name}]", method="radplot_data", kwargs=dict(
                    field=name, column="corrected", time_bin=time_bin, metadata=obs.metadata,
                    output=str(preselfcal_data_path(obs.work_dir, self._code, name)))) for name in names]
        written = self._run_jobs(jobs, "preselfcal")
        logger.info("plot.preselfcal_data: {} of {} source(s) saved", len(written), len(names))
        return written

    def _all_source_names(self) -> list[str]:
        """Every source with data: the metadata's source list, else the configured sources."""
        obs = self._obs
        return list(obs.metadata.source_names) if obs.metadata else list(obs.sources.names)

    def _plot(self, kind: str, **kwargs) -> str:
        return self._backend.plot.diagnostic(self._code, kind, **kwargs)

    def tplot(self) -> str:
        """Antenna-participation timeline."""
        return self._plot("tplot")

    def uv_coverage(self) -> str:
        """UV coverage of every source with data, one panel per source in a single figure."""
        return self._draw(self._uv_coverage_job("uv_coverage"))

    def _uv_coverage_job(self, name: str) -> PlotJob:
        """The :meth:`uv_coverage` plot as a job named ``name``."""
        return PlotJob(name, method="diagnostic", kwargs={"kind": "uv_coverage", "metadata": self._obs.metadata})

    def elevation(self) -> str:
        """Source elevation vs time."""
        return self._plot("elevation")

    def amp_vs_time(self) -> str:
        """Amplitude vs time."""
        return self._plot("amp_vs_time")

    def phase_vs_time(self) -> str:
        """Phase vs time."""
        return self._plot("phase_vs_time")

    def autocorr(self, *, field: str = "", scans: Optional[list] = None, column: str = "data",
                 label: str = "", **kwargs) -> str:
        """Autocorrelation amplitude spectra, one panel per antenna, for a field / scan selection."""
        return self._draw(self._autocorr_job("autocorr", field=field, scans=scans, column=column, label=label,
                                             **kwargs))

    def _autocorr_job(self, name: str, *, field: str = "", scans: Optional[list] = None, column: str = "data",
                      label: str = "", **kwargs) -> PlotJob:
        """The :meth:`autocorr` plot as a job named ``name``."""
        obs = self._obs
        return PlotJob(name, method="autocorr", kwargs=dict(field=field or obs.calibrator_field, scans=scans,
                                                            column=column, label=label, metadata=obs.metadata,
                                                            **kwargs))

    def crosscorr(self) -> str:
        """Cross-correlation spectra."""
        return self._plot("crosscorr")

    def scan_snr(self, **kwargs) -> list[str]:
        """Plot the scan x antenna fringe-SNR matrix, one PNG per polarization.

        Uses the survey on ``obs.metadata.snr_survey`` when present, otherwise
        runs ``obs.calibrate.scan_snr()`` first.
        """
        obs = self._obs
        survey = obs.metadata.snr_survey if obs.metadata else None
        if survey is None:
            survey = obs.calibrate.scan_snr()
        return self._backend.plot.scan_snr(self._code, survey, **kwargs)

    def snr_for_scans(self) -> dict[int, dict[str, Optional[float]]]:
        """Return ``{scan_number: {antenna: fringe SNR}}`` from the SNR survey (``None`` where absent).

        The SNR is the median over polarizations; an empty dict when no survey
        has been measured yet.
        """
        survey = self._obs.metadata.snr_survey if self._obs.metadata else None
        return survey.per_scan_antenna() if survey is not None else {}

    def spectrum(self, *, field: str = "", scans: Optional[list] = None, column: str = "corrected",
                 label: str = "", all_pols: bool = False, refant: str = "", **kwargs) -> list[str]:
        """Plot amplitude/phase vs channel of the calibrated data, per baseline to the refant.

        Defaults to the scan the instrumental calibration was solved on, since
        that is where the response should be flattest — but the calibration has
        been applied to every source, so any field or scan can be inspected.
        ``refant`` overrides the observation's reference antenna (a chain is
        reduced to its first member).
        """
        return self._draw(self._spectrum_job("spectrum", field=field, scans=scans, column=column, label=label,
                                             all_pols=all_pols, refant=refant, **kwargs))

    def _spectrum_job(self, name: str, *, field: str = "", scans: Optional[list] = None, column: str = "corrected",
                      label: str = "", all_pols: bool = False, refant: str = "", **kwargs) -> PlotJob:
        """The :meth:`spectrum` plot as a job named ``name``."""
        obs = self._obs
        return PlotJob(name, method="spectrum", kwargs=dict(
            field=field or obs.calibrator_field, scans=scans, refant=(refant or str(obs.refant)).split(",")[0],
            column=column, label=label, all_pols=all_pols, metadata=obs.metadata, **kwargs))

    def _refant_for_scan(self, scan) -> str:
        """Return a reference antenna that is present in ``scan``.

        The observation's refant (first member of a chain that observed the
        scan) when possible, else the highest-ranked antenna of the SNR survey
        present in the scan, else the scan's first antenna.
        """
        obs = self._obs
        present = list(scan.antennas)
        for name in str(obs.refant).split(","):
            if name in present:
                return name
        survey = obs.metadata.snr_survey if obs.metadata else None
        if survey is not None:
            for name, _ in survey.rank_antennas():
                if name in present:
                    return name
        return present[0] if present else str(obs.refant).split(",")[0]

    def _diagnostic_scans(self) -> list:
        """Pick the scans the per-scan diagnostics are made on.

        Every fringe-finder scan when there are fringe finders; otherwise up to
        :attr:`MAX_DIAGNOSTIC_SCANS` phase-calibrator scans spread evenly in
        time, then swapped/extended greedily so every observed antenna appears
        in at least one chosen scan when the schedule allows it.
        """
        obs = self._obs
        scans = sorted(obs.metadata.scans if obs.metadata else [], key=lambda s: s.time_start)
        finders = {s.name for s in obs.sources.fringe_finders}
        if finders:
            return [s for s in scans if s.source in finders]
        cals = {s.name for s in obs.sources.phase_calibrators} or {s.name for s in obs.sources.calibrators}
        candidates = [s for s in scans if s.source in cals] or scans
        cap = self.MAX_DIAGNOSTIC_SCANS
        if len(candidates) <= cap:
            return candidates
        picks = [candidates[round(i * (len(candidates) - 1) / (cap - 1))] for i in range(cap)]
        chosen = list({s.scan_number: s for s in picks}.values())
        observed = {a.name for a in obs.metadata.observed_antennas} if obs.metadata else set()
        missing = observed - {a for s in chosen for a in s.antennas}
        while missing:
            best = max((s for s in candidates if s not in chosen), key=lambda s: len(missing & set(s.antennas)),
                       default=None)
            if best is None or not missing & set(best.antennas):
                break
            if len(chosen) >= cap:
                # Drop the chosen scan whose antennas are all covered by the others.
                redundant = [s for s in chosen if not (set(s.antennas) - {a for o in chosen if o is not s
                                                                            for a in o.antennas})]
                if not redundant:
                    break
                chosen.remove(redundant[0])
            chosen.append(best)
            missing -= set(best.antennas)
        return sorted(chosen, key=lambda s: s.time_start)

    def scan_diagnostics(self, *, column: str = "data", label: str = "raw") -> list[str]:
        """Autocorrelation and cross-correlation spectra of the diagnostic scans, one figure per antenna.

        On each diagnostic scan (see :meth:`_diagnostic_scans`) the autocorrelations
        of every antenna and the cross-correlation spectra to a reference antenna
        present in that scan; each antenna then gets one figure of each kind with a
        panel per scan (:meth:`antenna_diagnostics`), so a change of that station
        from scan to scan stands out. On the raw column the cross-correlations are shown
        in full Stokes: before calibration the cross-hands carry the
        instrumental polarization signature, afterwards they are only noise.
        """
        return self._run_jobs(self._scan_diagnostic_jobs(column=column, label=label), label)

    def _scan_diagnostic_jobs(self, *, column: str, label: str) -> list[PlotJob]:
        """The plots of :meth:`scan_diagnostics`: one job drawing the per-antenna figures when the backend can,
        else the older per-scan figures (autocorrelations, then cross-correlation spectra, per scan)."""
        if self._backend.supports("plot", "antenna_scan_spectra"):
            return [PlotJob("antenna_diagnostics", call=lambda: self.antenna_diagnostics(column=column, label=label))]
        scans = self._diagnostic_scans()
        logger.info("scan_diagnostics: {} scan(s) ({})", len(scans),
                    ", ".join(str(s.scan_number) for s in scans) or "none")
        jobs: list[PlotJob] = []
        for scan in scans:
            tag = f"{label}_scan{scan.scan_number}"
            jobs.append(self._autocorr_job(f"autocorr[{scan.scan_number}]", field=scan.source,
                                           scans=[scan.scan_number], column=column, label=tag))
            jobs.append(self._spectrum_job(f"spectrum[{scan.scan_number}]", field=scan.source,
                                           scans=[scan.scan_number], column=column, all_pols=(column == "data"),
                                           label=tag, refant=self._refant_for_scan(scan)))
        return jobs

    def antenna_diagnostics(self, *, column: str = "data", label: str = "raw") -> list[str]:
        """Per-antenna autocorrelation and cross-correlation figures, one panel per diagnostic scan.

        The scans are read in parallel jobs, each saving its spectra beside the plots (a hidden
        ``.scan_spectra`` folder, removed afterwards); the figures are then drawn from those, one job per
        antenna and kind, as ``<code>.<label>_ant<ANT>.autocorr.png`` and ``....spectrum.png``. The per-scan
        figures of earlier versions are deleted, so the report never mixes the two.

        Returns
        -------
        list of str
            The PNG files written.
        """
        obs = self._obs
        scans = self._diagnostic_scans()
        logger.info("antenna_diagnostics: {} scan(s) ({})", len(scans),
                    ", ".join(str(s.scan_number) for s in scans) or "none")
        folder = self._backend.plot.plot_dir(self._backend.plot.category_for_column(column))
        cache = folder / ".scan_spectra"
        reads: list[PlotJob] = []
        for scan in scans:
            tag = f"{label}_scan{scan.scan_number}"
            reads.append(self._autocorr_job(f"autocorr[{scan.scan_number}]", field=scan.source,
                                            scans=[scan.scan_number], column=column, label=tag,
                                            data_file=str(cache / f"{tag}.autocorr.pkl")))
            reads.append(self._spectrum_job(f"spectrum[{scan.scan_number}]", field=scan.source,
                                            scans=[scan.scan_number], column=column, all_pols=(column == "data"),
                                            label=tag, refant=self._refant_for_scan(scan),
                                            data_file=str(cache / f"{tag}.spectrum.pkl")))
        try:
            saved = self._run_jobs(reads, label)
            antennas = [name for name in (obs.metadata.antennas if obs.metadata else [])
                        if any(name in scan.antennas for scan in scans)]
            jobs = []
            for kind in ("autocorr", "spectrum"):
                files = [path for path in saved if path.endswith(f".{kind}.pkl")]
                jobs += [PlotJob(f"antenna_spectra[{kind},{name}]", method="antenna_scan_spectra",
                                 kwargs=dict(kind=kind, antenna=name, data_files=files, label=label, column=column))
                         for name in antennas if files]
            written = self._run_jobs(jobs, label)
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        for stale in list(folder.glob(f"{self._code}.{label}_scan*.autocorr.png")) + \
                list(folder.glob(f"{self._code}.{label}_scan*.spectrum.png")):
            stale.unlink(missing_ok=True)
        logger.info("antenna_diagnostics: {} figure(s) for {} antenna(s)", len(written), len(antennas))
        return written

    def radplot(self, *, sources: Optional[list] = None, all_sources: bool = False, column: str = "corrected",
                time_bin: Optional[float] = None, label: str = "", with_model: bool = False,
                **kwargs) -> list[str]:
        """Amplitude and phase vs uv distance, one plot per source.

        Defaults to every calibrator: these are the sources whose structure the
        calibration depends on, so a resolved one showing a falling amplitude
        profile is something to know about before trusting its solutions.
        ``all_sources`` plots every source with data instead; ``with_model``
        overlays the MODEL column (calibrated data only, skipped when absent).
        """
        jobs = self._radplot_jobs(sources=sources, all_sources=all_sources, column=column, time_bin=time_bin,
                                  label=label, with_model=with_model, **kwargs)
        written = [self._draw(job) for job in jobs]
        logger.info("radplot: {} plot(s) for {}", len(written), ", ".join(job.kwargs["field"] for job in jobs))
        return written

    def _radplot_jobs(self, *, sources: Optional[list] = None, all_sources: bool = False, column: str = "corrected",
                      time_bin: Optional[float] = None, label: str = "", with_model: bool = False,
                      **kwargs) -> list[PlotJob]:
        """The plots of :meth:`radplot` (same arguments), one job per source, named ``radplot[<source>]``."""
        obs = self._obs
        if all_sources:
            names = self._all_source_names()
        else:
            names = list(sources or [s.name for s in obs.sources.calibrators]
                         or [s.name for s in obs.sources.targets])
        if time_bin is None:
            time_bin = obs.config.get("export", {}).get("radplot_time_bin", 10.0)
        return [PlotJob(f"radplot[{name}]", method="radplot", kwargs=dict(
                    field=name, column=column, label=label, time_bin=time_bin,
                    with_model=with_model and column == "corrected", metadata=obs.metadata, **kwargs))
                for name in names]

    def lightcurve(self, *, column: str = "corrected", label: str = "calibrated",
                   averaging_sec: Optional[list] = None, **kwargs) -> str:
        """Total coherent visibility amplitude vs time for every source, at several averaging scales.

        ``averaging_sec`` defaults to ``[export].lightcurve_averaging`` (``0`` =
        native integrations, positive = seconds within a scan, ``-1`` = per scan).
        """
        return self._draw(self._lightcurve_job("lightcurve", column=column, label=label, averaging_sec=averaging_sec,
                                               **kwargs))

    def _lightcurve_job(self, name: str, *, column: str = "corrected", label: str = "calibrated",
                        averaging_sec: Optional[list] = None, **kwargs) -> PlotJob:
        """The :meth:`lightcurve` plot as a job named ``name``."""
        obs = self._obs
        scales = averaging_sec or obs.config.get("export", {}).get("lightcurve_averaging", [0, 30, 120, -1])
        return PlotJob(name, method="lightcurve", kwargs=dict(fields=self._all_source_names(), column=column,
                                                              label=label, averaging_sec=list(scales),
                                                              metadata=obs.metadata, **kwargs))

    def subband_phases(self, *, column: str = "corrected", label: str = "calibrated", **kwargs) -> str:
        """Residual phase jumps between subbands, per calibrator scan and baseline to the refant.

        The verification of the single-band delay: on calibrated data the phase
        of every subband relative to the first should sit at zero on every scan.
        Goes through every scan on every calibrator (fringe finders and phase
        calibrators).
        """
        return self._draw(self._subband_phases_job("subband_phases", column=column, label=label, **kwargs))

    def _subband_phases_job(self, name: str, *, column: str = "corrected", label: str = "calibrated",
                            **kwargs) -> PlotJob:
        """The :meth:`subband_phases` plot as a job named ``name``."""
        obs = self._obs
        fields = [s.name for s in obs.sources.calibrators] or [s.name for s in obs.sources.targets]
        return PlotJob(name, method="subband_phases", kwargs=dict(
            fields=fields, refant=str(obs.refant).split(",")[0], column=column, label=label,
            metadata=obs.metadata, **kwargs))

    def timeseries(self, *, field: str = "", scans: Optional[list] = None,
                   column: str = "corrected", label: str = "", refant: str = "",
                   **kwargs) -> list[str]:
        """Amplitude and phase vs time per baseline for an optional exact scan selection."""
        return self._draw(self._timeseries_job("timeseries", field=field, scans=scans, column=column, label=label,
                                               refant=refant, **kwargs))

    def _timeseries_job(self, name: str, *, field: str = "", scans: Optional[list] = None, column: str = "corrected",
                        label: str = "", refant: str = "", **kwargs) -> PlotJob:
        """The :meth:`timeseries` plot as a job named ``name``."""
        obs = self._obs
        return PlotJob(name, method="timeseries", kwargs=dict(
            field=field or obs.calibrator_field, scans=scans, refant=(refant or str(obs.refant)).split(",")[0],
            column=column, label=label, metadata=obs.metadata, **kwargs))

    def time_evolution(self, *, column: str = "data", label: str = "raw") -> list[str]:
        """Amplitude and phase vs time over the whole observation, per baseline to a reference antenna.

        One figure per (reference antenna, subband) pair of :func:`~vlbipy.selection.plan_time_evolution`:
        normally a single one, on the observation's reference antenna in a subband every antenna
        recorded, coloured by source and vector-averaged over the central channels of the subband.
        The data of that first figure then tells where the reference antenna has no unflagged data or
        no fringes (:func:`~vlbipy.selection.reference_antenna_gaps`), which the metadata cannot; when
        it does, the plan is made again with that knowledge and further reference antennas are added,
        highest fringe SNR first. A figure that fails warns and the rest carries on.

        Returns
        -------
        list of str
            Paths of the PNG files written, ``<code>.<label>.time_evolution.ref<ANT>.spw<N>.png``.
        """
        obs = self._obs
        if obs.metadata is None:
            return []
        plan, read = self._time_evolution_plan(column)
        roles = {s.name: s.source_type.value for s in obs.sources}
        jobs = [PlotJob(f"time_evolution[{entry['refant']},spw{entry['subband']}]",
                        call=lambda e=entry: self._time_evolution_figure(e, read.get((e["refant"], e["subband"])),
                                                                         column, label, roles))
                for entry in plan]
        written = self._run_jobs(jobs, label)
        logger.info("plot.time_evolution: {} figure(s) of {} planned ({})", len(written), len(plan),
                    "; ".join(f"ref {e['refant']} subband {e['subband']}: {e['reason']}" for e in plan) or "none")
        return written

    def _time_evolution_plan(self, column: str) -> tuple[list[dict], dict]:
        """The time-evolution figures to make (:func:`~vlbipy.selection.plan_time_evolution`) and the data read.

        The data of the first planned figure tells where its reference antenna has no unflagged data or no
        fringes, which the metadata cannot; the plan is then made again with that knowledge.

        Returns
        -------
        (plan, read)
            The plan entries and ``{(refant, subband): series}`` of what was read on the way.
        """
        from ..selection import plan_time_evolution, reference_antenna_gaps
        obs = self._obs
        metadata = obs.metadata
        refant = str(obs.refant).split(",")[0]
        plan = plan_time_evolution(metadata, metadata.snr_survey, refant)
        read: dict[tuple[str, int], dict] = {}
        if plan and self._backend.supports("data", "read_time_evolution"):
            first = (plan[0]["refant"], plan[0]["subband"])
            read[first] = self._backend.data.read_time_evolution(self._code, refant=first[0], subband=first[1],
                                                                 column=column, metadata=metadata)
            gaps = reference_antenna_gaps(read[first], metadata)
            if gaps["no_data"] or gaps["no_fringes"]:
                plan = plan_time_evolution(metadata, metadata.snr_survey, refant,
                                           without_data={first[0]: gaps["no_data"]},
                                           without_fringes={first[0]: gaps["no_fringes"]})
        return plan, read

    def _use_jplotter(self) -> bool:
        """Whether the standard plots are drawn with jiveplot's jplotter (``[plotting].engine``)."""
        from .. import jplot
        engine = str(self._obs.config.get("plotting", {}).get("engine", "auto")).lower()
        if engine == "matplotlib" or not self._backend.supports("data", "is_imported"):
            return False
        if not self._backend.data.is_imported(self._code):
            return False
        if engine == "jplotter" and not jplot.available():
            warnings.warn(f"{self._code}: [plotting].engine is 'jplotter' but jiveplot cannot be imported; "
                          "drawing the standard plots with matplotlib")
        return jplot.available()

    def _common_subband(self) -> int:
        """The subband recorded by the most antennas (the first such)."""
        metadata = self._obs.metadata
        counts: dict[int, int] = {}
        for antenna in metadata.observed_antennas:
            for subband in antenna.subbands or range(metadata.freq_setup.n_subbands):
                counts[int(subband)] = counts.get(int(subband), 0) + 1
        return min(counts, key=lambda s: (-counts[s], s)) if counts else 0

    def jplotter_set(self, *, column: str = "data", label: str = "raw", fields: Optional[list[str]] = None,
                     per_scan: bool = True, time_evolution: bool = True) -> list[str]:
        """The standard per-scan, per-field and whole-track plots, drawn by jplotter in parallel sessions.

        The same figures and file names as :meth:`scan_diagnostics` (autocorrelation and cross-correlation
        spectra of each diagnostic scan), :meth:`spectrum` and :meth:`timeseries` (per field, to the
        reference antenna) and :meth:`time_evolution` (every baseline to each planned reference antenna over
        the whole observation), in jiveplot's ``standardplots`` style. See :mod:`vlbipy.jplot`.

        Returns
        -------
        list of str
            The PNG pages written.
        """
        from .. import jplot
        obs = self._obs
        plot = self._backend.plot
        folder = plot.plot_dir(plot.category_for_column(column))
        stem = lambda tail: str(folder / f"{self._code}.{tail}")       # noqa: E731
        refant = str(obs.refant).split(",")[0]
        figures = []
        if per_scan:
            for scan in self._diagnostic_scans():
                tag = f"{label}_scan{scan.scan_number}"
                figures.append(jplot.auto_spectrum(stem(f"{tag}.autocorr"), scans=[scan.scan_number]))
                figures.append(jplot.cross_spectrum(stem(f"{tag}.spectrum"), refant=self._refant_for_scan(scan),
                                                    scans=[scan.scan_number], all_pols=(column == "data")))
        subband = self._common_subband()
        for name in fields if fields is not None else [s.name for s in (obs.sources.calibrators
                                                                        or obs.sources.targets)]:
            figures.append(jplot.cross_spectrum(stem(f"{label}_{name}.spectrum"), refant=refant, source=name))
            figures.append(jplot.amp_phase_time(stem(f"{label}_{name}.timeseries"), refant=refant, subband=subband,
                                                source=name, by_source=False))
        if time_evolution and obs.metadata is not None:
            plan, _ = self._time_evolution_plan(column)
            for entry in plan:
                figures.append(jplot.amp_phase_time(
                    stem(f"{label}.time_evolution.ref{entry['refant']}.spw{entry['subband']}"),
                    refant=entry["refant"], subband=entry["subband"]))
        if column == "corrected":
            # jplotter reads the column itself: written for the fields it draws (the calibrators', not a
            # target's 40 M rows when those are all it reads; every field for the whole-track figures).
            obs.calibrate.write_corrected(None if time_evolution or per_scan else
                                          list(fields if fields is not None else
                                               [s.name for s in (obs.sources.calibrators or obs.sources.targets)]))
        result = jplot.draw(self._backend.ms_path(self._code), figures,
                            column={"data": "DATA", "corrected": "CORRECTED_DATA"}[column],
                            log_dir=Path(obs.work_dir) / "logs")
        return result["files"]

    def _time_evolution_figure(self, entry: dict, series: Optional[dict], column: str, label: str,
                               roles: dict) -> list[str]:
        """Make one planned time-evolution figure.

        Parameters
        ----------
        entry : dict
            One item of the plan (``refant``, ``subband``, ``reason``, ``covers``).
        series : dict or None
            Its data when already read; otherwise it is read here (backends that can).
        column, label : str
            Data column and file-name label.
        roles : dict
            ``{source: role}`` for the legend.

        Returns
        -------
        list of str
            The PNG path; empty when a reference antenna added to cover some scans turns out to have no
            unflagged data in any of them (its figure would show nothing the first one does not).
        """
        metadata = self._obs.metadata
        if series is None and self._backend.supports("data", "read_time_evolution"):
            series = self._backend.data.read_time_evolution(self._code, refant=entry["refant"],
                                                            subband=entry["subband"], column=column,
                                                            metadata=metadata)
        if series is not None and entry["covers"] and not set(entry["covers"]) & set(series["scans_with_data"]):
            logger.info("plot.time_evolution: {} has no unflagged data in the scans it was added for; no figure",
                        entry["refant"])
            return []
        return [self._backend.plot.time_evolution(self._code, refant=entry["refant"], subband=entry["subband"],
                                                  column=column, label=label, series=series, metadata=metadata,
                                                  source_roles=roles, reason=entry["reason"])]

    def _lacks_antenna_diagnostics(self) -> bool:
        """True when the raw per-antenna spectra can be made (data on disk) and none exists yet."""
        backend = self._backend
        if not backend.supports("plot", "antenna_scan_spectra") or not backend.supports("data", "is_imported"):
            return False
        if not backend.data.is_imported(self._code):
            return False
        return not any(backend.plot.plot_dir("raw").glob(f"{self._code}.raw_ant*.autocorr.png"))

    def _lacks_time_evolution(self) -> bool:
        """True when the raw time-evolution figures can be made (data on disk) and none exists yet."""
        backend = self._backend
        if not backend.supports("plot", "time_evolution") or not backend.supports("data", "is_imported"):
            return False
        if not backend.data.is_imported(self._code):
            return False
        return not any(backend.plot.plot_dir("raw").glob("*.time_evolution.*.png"))

    def corner(self, *, field: str = "", quantity: str = "phase", column: str = "corrected",
               label: str = "", **kwargs) -> str:
        """Per-baseline time x frequency grid for one field, coloured by phase or amplitude.

        Defaults to the phase calibrator: that is the source whose calibrated
        phases should be flat everywhere, so any structure left in a cell is a
        calibration problem rather than the sky.
        """
        return self._draw(self._corners_job("corner", field=field, quantities=(quantity,), column=column,
                                            label=label, **kwargs))[0]

    def corners(self, *, field: str = "", column: str = "corrected", label: str = "", **kwargs) -> list[str]:
        """Both corner plots — phase and amplitude (Stokes I) — for one field, from a single read of its data."""
        return self._draw(self._corners_job("corners", field=field, column=column, label=label, **kwargs))

    def _corners_job(self, name: str, *, field: str = "", quantities=("phase", "amp"), column: str = "corrected",
                     label: str = "", **kwargs) -> PlotJob:
        """The corner plots of ``quantities`` (one read of the data for all of them) as a job named ``name``."""
        obs = self._obs
        if not field:
            group = obs.sources.phase_calibrators or obs.sources.calibrators or obs.sources.targets
            field = ",".join(s.name for s in group)
        return PlotJob(name, method="baseline_corners", kwargs=dict(field=field, quantities=list(quantities),
                                                                    column=column, label=label,
                                                                    metadata=obs.metadata, **kwargs))

    def image_grid(self, images: dict) -> list[str]:
        """Render the FITS images of each source side by side (``{source: {robust: fits}}``)."""
        return self._backend.plot.image_grid(self._code, images)

    def bandpass_profile(self, measurement: dict) -> str:
        """Plot the per-channel band profile behind the edge-channel decision."""
        return self._backend.plot.bandpass_profile(self._code, measurement)

    def caltable(self, table: CalTable) -> list[str]:
        """Plot one calibration table to PNG(s): Tsys/gain-curve/fringe/gain layouts.

        The observation's metadata goes along (cached, so it works without the measurement set): it
        gives the bandpass its frequency axis and the gain curves the elevations each antenna observed at.
        """
        return self._backend.plot.caltable(self._code, table.path, cal_type=table.cal_type,
                                           metadata=self._obs.metadata)

    def caltables(self) -> list[str]:
        """Plot every calibration table produced so far.

        Uses the in-memory ``obs.gaintables`` when populated; in a fresh process
        it falls back to the tables found on disk in <work_dir>/caltables.
        """
        tables = list(self._obs.gaintables)
        if not tables:
            caldir = Path(self._obs.work_dir) / "caltables"
            tables = [CalTable(cal_type=p.suffix.lstrip("."), path=str(p))
                      for p in sorted(caldir.glob("*")) if self._is_caltable(p)]
            if tables:
                logger.info("plot.caltables: found {} caltable(s) on disk", len(tables))
        paths: list[str] = []
        for table in tables:
            paths.extend(self.caltable(table))
        return paths

    @staticmethod
    def _is_caltable(path: Path) -> bool:
        """True for a directory holding a calibration table (its ``table.info`` says ``Type = Calibration``).

        ``caltables/`` also holds things that cannot be plotted as one: the copy of the GAIN_CURVE subtable
        saved before a gain-curve refit (``<code>.gain_curve.original``) and JSON records.
        """
        info = path / "table.info"
        return path.is_dir() and info.is_file() and "Type = Calibration" in info.read_text(errors="replace")


class CleanNamespace(Namespace):
    """Imaging. Callable runs the default imager; methods select a specific one."""

    default_imager = "difmap"

    def __call__(self, target: TargetLike = None, *, robust=None, imager: Optional[str] = None,
                 **kwargs) -> Union[Image, ImageSet]:
        """Image a source with the default imager (or ``imager=``); ``robust`` defaults to the config list."""
        default = self._obs.config.get("imaging", {}).get("imager") or self.default_imager
        if not self._backend.requires_data_files and (imager or default) == "difmap":
            default, imager = "wsclean", None       # in-memory backends have no split MS for difmapy
        return self._image(target, robust, imager or default, **kwargs)

    def _backend_imager(self, requested: str) -> str:
        """Return the imager to use: the backend's own (``Backend.imager``) when it has one, else ``requested``.

        The dask-ms backend images everything with difmapy; asking it for tclean or WSClean is not an error
        (configurations and scripts are shared between backends) but it is logged, so the redirect is visible.
        """
        forced = getattr(self._backend, "imager", None)
        if forced and requested != forced:
            logger.info("{}: the {} backend images with {}; ignoring imager={!r}", self._code, self._backend.kind,
                        forced, requested)
        return forced or requested

    def wsclean(self, target: TargetLike = None, *, robust=None, **kwargs) -> Union[Image, ImageSet]:
        """Image with WSClean (difmapy on a backend that fixes the imager, like dask-ms)."""
        return self._image(target, robust, "wsclean", **kwargs)

    def tclean(self, target: TargetLike = None, *, robust=None, **kwargs) -> Union[Image, ImageSet]:
        """Image with CASA tclean (difmapy on a backend that fixes the imager, like dask-ms)."""
        return self._image(target, robust, "tclean", **kwargs)

    def difmap(self, target: TargetLike = None, *, robust=None, **kwargs) -> Union[Image, ImageSet]:
        """Image with difmapy (CLEAN on the per-source split, no self-calibration)."""
        return self._image(target, robust, "difmap", **kwargs)

    def split_ms(self, source: str, *, force: bool = False, update: bool = False) -> str:
        """Path of the per-source calibrated measurement set, splitting it when missing (or forced).

        ``update`` (with ``force``): when the split exists, bring it up to the current calibration in place
        rather than splitting it again, where the backend can (the tables solved since it was split, see
        :mod:`vlbipy.solvers.split_record`). Only for a split nothing has flagged the parent behind since:
        the parent's flags are not compared.
        """
        obs = self._obs
        path = obs.product("calibrated_data", source, ".ms")
        if force or not path.is_dir():
            path = Path(f"{obs.claim_products('calibrated_data', source)}.ms")
            timebin, chanbin = obs.export.averaging(source)
            updated = None
            if update and path.is_dir():
                updated = self._backend.export.update_split(self._code, source, timebin=timebin, chanbin=chanbin,
                                                            metadata=obs.metadata, outputvis=str(path))
            if updated:
                return updated
            path = Path(self._backend.export.ms(self._code, source, timebin=timebin, chanbin=chanbin,
                                                metadata=obs.metadata, outputvis=str(path)))
            _flag_split_subarrays(obs, source, path)
        return str(path)

    def _image_with_difmap(self, src: str, robust_values: list[float], img_cfg: dict, weighting: str,
                           niter: int, **kwargs) -> list[Image]:
        """Image ``src`` with difmapy at every robust value (see :mod:`vlbipy.backends.difmap`).

        The source is first searched for in a wide dirty map and re-centred only when a
        significant peak lies far from the phase centre (``[imaging].search_fov``,
        ``search_sigma``, ``recentre_min_beams``).
        """
        from ..backends import difmap
        obs = self._obs
        settings = difmap.source_imaging_settings(img_cfg, _self_calibrated_sources(obs), src)
        settings.update({key: kwargs[key] for key in settings if key in kwargs})
        settings["niter"] = int(niter)
        _require_current_selfcal(obs, settings)
        split = self.split_ms(src)
        image_dir = Path(obs.work_dir) / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        start, own = "", {}
        prefix = str(Path(obs.work_dir) / "selfcal" / f"{self._code}.{src}")
        if any(getattr(table, "step", "") == f"targetcal_{src}" for table in getattr(obs, "gaintables", None) or []):
            start, own = difmap.target_model_path(prefix), _target_selfcal(prefix)
        elif str(obs.config.get("selfcal", {}).get("model", "modelfit")).strip().lower() == "closure":
            start = difmap.closure_model_path(prefix)
        stem = obs.claim_products("images", src)
        report = difmap.image_source(split, str(stem), robust_values=robust_values,
                                     average_channels=bool(img_cfg.get("average_channels", True)),
                                     start_model=start, **settings, **_search_settings(img_cfg))
        report["self_calibration"] = own
        _write_search_report(Path(f"{stem}.search.json"), report, settings)
        return [_image_from_difmap(src, info, weighting) for info in report["images"].values()]

    def _image(self, target, robust, imager, *, imsize=None, weighting=None, niter=None,
               **kwargs) -> Union[Image, ImageSet]:
        """Image one source at every requested robust value, then render the PNG grid of the set.

        A single robust returns an :class:`Image`; a list (or the config default
        ``[imaging].robust``) returns an :class:`ImageSet`. The PNG preview is one
        figure per source with a panel per robust; its path is recorded on every
        image as ``paths["png"]``.
        """
        obs = self._obs
        src = self._resolve_source_name(target)
        imager = self._backend_imager(imager)
        img_cfg = obs.config.get("imaging", {})
        weighting = weighting or img_cfg.get("weighting", "briggs")
        niter = img_cfg.get("niter", 0) if niter is None else niter
        if robust is None:
            robust = img_cfg.get("robust", [0.0])
        robust_values = list(robust) if isinstance(robust, (list, tuple)) else [robust]
        kwargs.setdefault("threshold_sigma", img_cfg.get("threshold_sigma", 3.0))
        kwargs.setdefault("produce_fits", img_cfg.get("produce_fits", True))
        kwargs.setdefault("produce_png", img_cfg.get("produce_png", True))
        kwargs.setdefault("metadata", obs.metadata)
        if imager == "difmap":
            images = self._image_with_difmap(src, [float(r) for r in robust_values], img_cfg, weighting, niter,
                                             **kwargs)
        else:
            # The calibrated split when there is one, else the source is imaged from the whole measurement set.
            kwargs.setdefault("imagename", str(obs.claim_products("images", src)))
            kwargs.setdefault("split_ms", str(obs.product("calibrated_data", src, ".ms")))
            images = [self._backend.image.clean(self._code, src, robust=float(r), imager=imager,
                                                imsize=imsize, weighting=weighting, niter=niter, **kwargs)
                      for r in robust_values]
        fits_paths = {img.robust: img.paths["fits"] for img in images if img.paths.get("fits")}
        if kwargs["produce_png"] and fits_paths and self._backend.supports("plot", "image_grid"):
            try:
                png = self._backend.plot.image_grid(self._code, {src: fits_paths})
                for img in images:
                    img.paths["png"] = png[0] if png else img.paths.get("png", "")
            except Exception as exc:  # noqa: BLE001 - a missing preview must not lose the images
                warnings.warn(f"{self._code}: image preview of {src} failed ({exc})")
        obs._state.mark_complete(f"clean_{src}", outputs=[img.paths.get("fits", "") for img in images])
        return images[0] if len(images) == 1 else ImageSet(images)


def _search_settings(img_cfg: dict) -> dict:
    """difmapy keywords from ``[imaging]``: map width, and the search field, significance and re-centring distance."""
    return {"mapsize": int(img_cfg.get("mapsize", 8192)),
            "search_fov_mas": float(img_cfg.get("search_fov", 1000.0)),
            "search_sigma": float(img_cfg.get("search_sigma", 8.0)),
            "recentre_min_beams": float(img_cfg.get("recentre_min_beams", 10.0))}


def _target_selfcal(prefix: str) -> dict:
    """What the image record of a self-calibrated target keeps of its session (``<prefix>.target.json``): the
    signal-to-noise it was decided on, the shortest interval solved and the phase-referenced image, whose model has
    the position of the source."""
    try:
        report = json.loads(Path(f"{prefix}.target.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not report.get("used"):
        return {}
    return {key: report.get(key) for key in ("snr", "solint", "phase_referenced")}


def _write_image_report(path: Path, report: dict, settings: Optional[dict] = None) -> None:
    """Save what imaging a source with difmapy found, as JSON (``images/<code>_<role>_<source>.search.json``).

    The source search (peak, significance, offset) and the shift applied, the statistics of every image
    (the dashboard shows these: they are the latest images, also when a campaign re-imaged the epoch
    after its self-calibration), the model the images are made of, and the imaging ``settings`` (the
    keywords that matter for the method), by which a campaign tells whether images on disk were made
    the way it would make them.
    """
    from ..backends.difmap import method_keywords
    images = {str(robust): {key: value for key, value in info.items() if key != "fits"}
              for robust, info in (report.get("images") or {}).items()}
    model = report.get("model") if isinstance(report.get("model"), dict) else report.get("image_model") or {}
    Path(path).write_text(json.dumps({"search": report.get("search") or {},
                                      "shift_mas": report.get("shift_mas", [0, 0]),
                                      "images": images, "model": model,
                                      "imaging": method_keywords(settings) if settings else {},
                                      **({"self_calibration": report["self_calibration"]}
                                         if report.get("self_calibration") else {})},
                                     indent=2, default=str), encoding="utf-8")


_write_search_report = _write_image_report


def _self_calibrated_sources(obs) -> set:
    """The sources the self-calibration stage solves on (fringe finders, phase-reference sources): the calibrator
    role of :func:`vlbipy.backends.difmap.imaging_settings`."""
    sources = getattr(obs, "sources", None)
    names = {s.name for s in getattr(sources, "fringe_finders", None) or []}
    try:
        names.update(obs.phaseref_plan().references)
    except Exception:  # noqa: BLE001 - no plan yet: the declared phase calibrators
        names.update(s.name for s in getattr(sources, "phase_calibrators", None) or [])
    return names


def _require_current_selfcal(obs, settings: dict, sources=()) -> None:
    """Reject reuse of legacy calibration before any split, apply, or report overwrite.

    Selfcal solutions refine the preceding calibrators and may already be applied
    to cached splits. Replacing just one table is not a safe migration: restart
    from pre-selfcal data instead of silently mixing calibration policies.

    The self-calibration products are the calibrators', so the method checked is theirs
    (``[imaging].calibrator_method`` when set), whatever source ``settings`` image.
    """
    from ..backends.difmap import imaging_settings
    img_cfg = (getattr(obs, "config", None) or {}).get("imaging", {})
    settings = {**settings, "method": imaging_settings({"method": settings.get("method", "modelfit"),
                                                        "calibrator_method": img_cfg.get("calibrator_method")},
                                                       "calibrator")["method"]}
    if settings.get("method") != "modelfit":
        return
    from ..backends.difmap import method_keywords
    from ..errors import StaleCalibrationError
    state = getattr(obs, "_state", None)
    completed = state.completed() if state is not None and hasattr(state, "completed") else []
    steps = {step for step in completed if step.startswith("selfcal_")}
    steps.update(table.step for table in getattr(obs, "gaintables", [])
                 if getattr(table, "step", "").startswith("selfcal_"))
    steps.update(f"selfcal_{source}" for source in sources)
    revision = method_keywords(settings).get("revision")
    joint_sources = {step: step[len("joint_"):] for step in completed if step.startswith("joint_")}
    joint_sources.update({table.step: getattr(table, "field", "") or table.step[len("joint_"):]
                          for table in getattr(obs, "gaintables", [])
                          if getattr(table, "step", "").startswith("joint_")})
    for step, source in sorted(joint_sources.items()):
        path = Path(obs.work_dir) / "selfcal" / f"{obs.project_code}.{source}.joint.json"
        try:
            policy = json.loads(path.read_text(encoding="utf-8")).get("model_policy") or {}
            current = policy.get("method") == "modelfit" and policy.get("revision") == revision
        except (OSError, ValueError, TypeError, AttributeError):
            current = False
        if not current:
            raise StaleCalibrationError(step, f"stale or unverified joint-model provenance in {path}; the current "
                                        "modelfit revision requires rebuilding the joint refinement and dependent "
                                        "applied/split/image products from pre-selfcal data. Restart with --scratch; "
                                        "--force alone cannot safely undo already-applied legacy gains.")
    for step in sorted(steps):
        source = step[len("selfcal_"):]
        path = obs.product("images", source, ".search.json")
        try:
            imaging = json.loads(path.read_text(encoding="utf-8")).get("imaging") or {}
            current = imaging.get("method") == "modelfit" and imaging.get("revision") == revision
        except (OSError, ValueError, TypeError, AttributeError):
            current = False
        if not current:
            raise StaleCalibrationError(step, f"stale or unverified calibrator policy in {path}; the current modelfit "
                            "revision requires rebuilding all selfcal tables and dependent applied/split/image "
                            "products from pre-selfcal data. Restart with --scratch; --force alone cannot "
                            "safely undo already-applied legacy gains.")


def _image_from_difmap(source: str, info: dict, weighting: str = "briggs") -> Image:
    """Build an :class:`Image` from a :func:`vlbipy.backends.difmap.clean_image` report."""
    beam = tuple(info.get("beam") or (0.0, 0.0, 0.0))
    metrics = QualityMetrics(peak=float(info["peak"]), rms=float(info["rms"]),
                             dynamic_range=float(info["dynamic_range"]),
                             integrated_flux=float(info.get("model_flux", 0.0)),
                             beam=(beam + (0.0, 0.0, 0.0))[:3])
    return Image(source=source, robust=float(info["robust"]), weighting=weighting,
                 paths={"fits": info["fits"]}, stats=metrics)


def _flag_split_subarrays(obs, source: str, path) -> int:
    """Flag the baselines between fringe-fit sub-arrays in the split of ``source`` (:mod:`vlbipy.subarrays`).

    A sub-array's solutions are referenced to an antenna of its own, so they calibrate only the baselines
    inside it; on a baseline to another sub-array nothing relates the two phases. Returns the rows flagged.
    """
    from ..subarrays import flag_cross_subarrays, groups_for_field
    group_sets = groups_for_field(getattr(obs, "gaintables", None) or [], source)
    if not group_sets or not Path(path).is_dir():
        return 0
    try:
        flagged = flag_cross_subarrays(path, group_sets, label=source)
        from ..interactive import snapshot_flags
        snapshot_flags(str(path))
        return flagged
    except Exception as exc:  # noqa: BLE001 - reported; the split itself is still usable
        warnings.warn(f"{obs.project_code}: could not flag the baselines between fringe-fit sub-arrays in "
                      f"{Path(path).name} ({exc}); they carry uncalibrated phases")
        return 0


def finders_set(obs) -> set:
    """Names of the fringe finders of ``obs``."""
    return {s.name for s in obs.sources.fringe_finders}


#: Calibration kinds written by self-calibration (``<kind>_<source>``): left out of the pre-selfcal snapshot.
SELFCAL_TABLE_PREFIXES = ("selfcal_", "selfamp_", "selfampt_", "selfphase_", "joint_")


def is_selfcal_table(table: CalTable) -> bool:
    """Whether ``table`` is a self-calibration table (by its kind, :data:`SELFCAL_TABLE_PREFIXES`)."""
    return table.cal_type.startswith(SELFCAL_TABLE_PREFIXES)


def preselfcal_data_path(work_dir, project_code: str, source: str) -> Path:
    """Where the binned uv-distance data of ``source`` before self-calibration are kept (``.npz``)."""
    return Path(work_dir) / "selfcal" / f"{project_code}.{source}.preselfcal.radplot.npz"


class SelfcalNamespace(Namespace):
    """Self-calibration with difmapy: modelfit, phase ladder, Bayesian amplitude gains.

    The calibrators are processed in the standard order: the fringe finder
    first, whose amplitude corrections go to every field; then the phase
    calibrator, whose amplitude *and* phase solutions go to itself, the
    targets and the check sources. Tables are CASA "G Jones" tables written by
    difmapy against the parent measurement set and appended to the apply chain,
    so ``calibrate.apply()`` puts them onto the data like any other table.
    """

    def __call__(self, target: TargetLike = None, **kwargs):
        """Self-calibrate a source (default: the fringe finder), a list of them, or an Image's source."""
        if isinstance(target, (list, tuple)):
            return [self(t, **kwargs) for t in target]
        if not self._backend.requires_data_files:
            # In-memory backends have no split measurement set for difmapy: use their own stand-in.
            image = target if isinstance(target, Image) else None
            src = self._resolve_source_name(target)
            result = self._backend.image.selfcal(self._code, src, image=image, **kwargs)
            self._obs._state.mark_complete(f"selfcal_{src}")
            return result
        return self.calibrator(target, **kwargs)

    def _config(self) -> dict:
        return dict(self._obs.config.get("selfcal", {}))

    def _apply_to(self, source: str) -> str:
        """Fields a calibrator's solutions are applied to.

        A fringe finder's: every field but the fringe finders self-calibrated before it (they are solved in the
        order of ``obs.sources.fringe_finders``). Each of those has its own session, solved on the data as they
        stood then; a later finder's table on top of it would move its image away from its own self-consistent
        calibration by the later finder's corrections (EVN + VLBA: a fringe finder's final image at 190 mJy
        against 128 mJy from its own session, once a resolved finder's table was added). A phase-reference
        source's: itself and the fields it serves, the targets and check sources
        (:meth:`vlbipy.phaseref.PhaseRefPlan.apply_to`), never a fringe finder or another calibrator. Any other
        source's: itself only.
        """
        obs = self._obs
        names = obs.metadata.source_names if obs.metadata else list(obs.sources.names)
        order = [s.name for s in obs.sources.fringe_finders]
        if source in order:
            earlier = set(order[:order.index(source)])
            return ",".join(name for name in names if name not in earlier) if earlier & set(names) else ""
        planned = obs.phaseref_plan().apply_to(source, names)
        return planned if planned is not None else source

    def calibrator(self, target: TargetLike = None, *, force: bool = False, transfer_phases: Optional[bool] = None,
                   **kwargs) -> SelfcalResult:
        """Run the difmapy sequence on one calibrator and register its gain tables.

        Parameters
        ----------
        transfer_phases : bool, optional
            Apply the phase self-cal table to the fields of :meth:`_apply_to`, like the
            amplitudes; False keeps it on this source only. Defaults to False for fringe
            finders, True otherwise.
        """
        from ..backends import difmap
        obs = self._obs
        src = self._resolve_source_name(target) if target is not None else \
            (obs.sources.fringe_finders or obs.sources.phase_calibrators or obs.sources.targets)[0].name
        step = f"selfcal_{src}"
        cfg = self._config()
        img_cfg = obs.config.get("imaging", {})
        settings = difmap.imaging_settings(img_cfg, "calibrator")
        settings.update({key: kwargs.pop(key) for key in settings if key in kwargs})
        should_run = obs._state.should_run(step, force=force)
        _require_current_selfcal(obs, settings, sources=() if should_run else (src,))
        if not should_run:
            return obs._selfcal_results.get(src) or SelfcalResult(src, [], True)
        bayes_models = tuple(cfg.get("bayes_models", ["current", "gauss1", "gauss2", "gauss3"]))
        if settings["method"] == "modelfit":
            bayes_models = tuple(model for model in bayes_models if not str(model).lower().startswith("clean"))
            bayes_models = bayes_models or ("current", "gauss1", "gauss2", "gauss3")
        is_finder = src in {s.name for s in obs.sources.fringe_finders}
        transfer = (not is_finder) if transfer_phases is None else bool(transfer_phases)
        obs.drop_gaintables({step})
        split = obs.clean.split_ms(src)
        out_dir = Path(obs.work_dir) / "selfcal"
        out_dir.mkdir(parents=True, exist_ok=True)
        image_dir = Path(obs.work_dir) / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        solints = cfg.get("solints") or None
        # The e-MERLIN antennas set against the flux calibrator's model keep their amplitudes (phases solve).
        fixed = emerlin_antennas(obs)
        defer_cfg = cfg.get("defer_antennas", {})
        deferred = defer_cfg.get(obs.observatory, defer_cfg.get("default", [])) if isinstance(defer_cfg, dict) \
            else (defer_cfg or [])
        stem = obs.claim_products("images", src)
        logger.info("selfcal[{}]: difmapy on {} ({}; phases {})", src, Path(split).name,
                    "fringe finder" if is_finder else "phase reference", "transferred" if transfer else "kept local")
        report = difmap.calibrate_source(
            split, str(self._backend.ms_path(self._code)), str(out_dir / f"{self._code}.{src}"),
            robust_values=[float(r) for r in img_cfg.get("robust", [-2, 0, 2])],
            solints=list(solints) if solints else None,
            min_improvement=float(cfg.get("min_improvement", 0.002)),
            max_bad_fraction=float(cfg.get("max_bad_fraction", 0.25)),
            bayes_models=bayes_models,
            prior_sigma=float(cfg.get("prior_sigma", 0.1)), workers=cfg.get("workers") or None,
            imagename=str(stem), **settings,
            fixed_antennas=tuple(fixed), deferred_antennas=tuple(deferred),
            fix_stage1=bool(cfg.get("fix_stage1", True)), bayes_per_if=bool(cfg.get("bayes_per_if", True)),
            bayes_if_sigma=float(cfg.get("bayes_if_sigma", 0.1) or 0.0) or None,
            time_amplitude=str(cfg.get("time_amplitude", "scan") or ""),
            time_amplitude_min_improvement=float(cfg.get("time_amplitude_min_improvement", 0.01)),
            self_model=str(kwargs.pop("self_model", cfg.get("model", "modelfit"))),
            model_components=int(kwargs.pop("model_components",
                                            cfg.get("model_components", difmap.DEFAULT_MAX_COMPONENTS)) or 1),
            structure_components=int(cfg.get("structure_components", 3) or 0),
            max_anchor_shift=float(cfg.get("max_anchor_shift", difmap.MAX_ANCHOR_SHIFT) or 0.0),
            # Only where the phases stay on the source: a transferred phase is interpolated between the scans anyway.
            fast_solints=() if transfer else tuple(cfg.get("fast_solints", difmap.FAST_SOLINTS) or ()),
            fast_phase_rms=float(cfg.get("fast_phase_rms", difmap.FAST_PHASE_RMS) or difmap.FAST_PHASE_RMS),
            **{**_search_settings(img_cfg), **kwargs})
        self._warn_fast_phases(src, report.get("phase_stability") or {}, transfer)
        _write_search_report(Path(f"{stem}.search.json"), report, settings)
        apply_to = self._apply_to(src)
        # The time-dependent amplitude curve of a calibrator corrects that calibrator. It goes to the fields it
        # serves only with [selfcal].time_amplitude_transfer: solved per scan against the calibrator's own model,
        # it carries some of that source's structure (EB104G: the check source got worse with it - reduced
        # chi-squared 28.9 -> 34.9, image SNR 204 -> 180 - as T6's curve was x4.6 on the phase calibrator and
        # x2.1 on the check source). A fringe finder's never leaves it.
        time_table = (report.get("time_amplitude") or {}).get("table") or ""
        time_entry = None
        if time_table and Path(time_table).is_dir():
            transfer_time = bool(cfg.get("time_amplitude_transfer", False)) and src not in finders_set(obs)
            time_entry = CalTable(cal_type=f"selfampt_{src}", path=time_table, field=src, gainfield=src,
                                  interp="linear", apply_to=apply_to if transfer_time else src, snr=0.0)
        accumulated = report.get("accumulated_table") or ""
        if transfer and accumulated and Path(accumulated).is_dir():
            # Single table carrying phase + amplitude corrections accumulated by the difmapy session. It is the
            # phase table times the amplitude table, so it serves only when both go to the same fields: when
            # the phases stay local (a fringe finder), the two are registered separately below.
            obs.add_gaintable(CalTable(cal_type=f"selfcal_{src}", path=accumulated, field=src, gainfield=src,
                                       interp="linear", apply_to=apply_to, snr=0.0), step)
            if time_entry is not None:
                obs.add_gaintable(time_entry, step)
            _write_search_report(Path(f"{stem}.search.json"), report, settings)
            images = [_image_from_difmap(src, info) for info in report["images"].values()]
            rounds = [dict(r, mode="phase") for r in report["rounds"]]
            result = SelfcalResult(src, rounds, any(r["accepted"] for r in rounds), images[0] if images else None)
            result.images = images
            result.report = report
            obs._selfcal_results[src] = result
            self._preview(src, images)
            obs._state.mark_complete(step, outputs=[t.path for t in obs.gaintables if t.step == step])
            if not result.converged:
                warnings.warn(f"{self._code}: no phase self-cal step improved the fit on {src}")
            logger.info("selfcal[{}]: {} accepted round(s); chain is now {}", src,
                        sum(r["accepted"] for r in rounds), " -> ".join(t.cal_type for t in obs.gaintables))
            return result
        amp_path = report["amplitude"].get("caltable", "")
        amp_to = apply_to
        misfit = report.get("model_misfit")
        limit = float(cfg.get("transfer_max_misfit", 0.10) or 0.0)
        if is_finder and limit > 0 and misfit is not None and misfit > limit and amp_to != src:
            # Station gains solved against a model this far from the data carry its error (a source the longest
            # baselines resolve): they calibrate the finder's own image, and the phase calibrator's session
            # levels the stations for the fields it serves.
            amp_to = src
            warnings.warn(f"{self._code}: the model of fringe finder {src} misses its calibrated data by "
                          f"{misfit:.0%} of its amplitude (more than [selfcal].transfer_max_misfit = {limit:.0%}): "
                          "its amplitude corrections are applied to it only")
        if amp_path and Path(amp_path).is_dir():
            obs.add_gaintable(CalTable(cal_type=f"selfamp_{src}", path=amp_path, field=src, gainfield=src,
                                       interp="nearest", apply_to=amp_to, snr=0.0), step)
        if time_entry is not None:
            obs.add_gaintable(time_entry, step)
        if report.get("phase_table") and Path(report["phase_table"]).is_dir():
            # Kept local, the phases still calibrate the source they were solved on.
            obs.add_gaintable(CalTable(cal_type=f"selfphase_{src}", path=report["phase_table"], field=src,
                                       gainfield=src, interp="linear", apply_to=apply_to if transfer else src,
                                       snr=0.0), step)
        images = [_image_from_difmap(src, info) for info in report["images"].values()]
        rounds = [dict(r, mode="phase") for r in report["rounds"]]
        result = SelfcalResult(src, rounds, any(r["accepted"] for r in rounds), images[0] if images else None)
        result.images = images
        result.report = report
        obs._selfcal_results[src] = result
        self._preview(src, images)
        obs._state.mark_complete(step, outputs=[t.path for t in obs.gaintables if t.step == step])
        if not result.converged:
            warnings.warn(f"{self._code}: no phase self-cal step improved the fit on {src}")
        logger.info("selfcal[{}]: {} accepted round(s); chain is now {}", src,
                    sum(r["accepted"] for r in rounds), " -> ".join(t.cal_type for t in obs.gaintables))
        return result

    def _warn_fast_phases(self, src: str, stability: dict, transfer: bool, target: bool = False) -> None:
        """Record, as anomalies, the stations whose phase moves within the scans of ``src`` faster than it is solved."""
        from ..comments import fast_phase_text
        for name, found in (stability.get("stations") or {}).items():
            message = (f"{self._code}: antenna {name} "
                       f"{fast_phase_text(src, found, str(stability.get('followed') or ''), transfer, target)}")
            if not any(message in said for said in warnings.summary()):      # the model pass solves the source again
                warnings.anomaly(message)

    def _preview(self, src: str, images: list) -> None:
        """Render the robust grid PNG for the difmapy images (best effort)."""
        if not images or not self._backend.supports("plot", "image_grid"):
            return
        try:
            png = self._backend.plot.image_grid(self._code, {src: {i.robust: i.paths["fits"] for i in images}})
            for image in images:
                image.paths["png"] = png[0] if png else ""
        except Exception as exc:  # noqa: BLE001 - a preview must not fail the calibration
            warnings.warn(f"{self._code}: image preview of {src} failed ({exc})")

    def run_all(self, *, force: bool = False, **overrides) -> dict[str, SelfcalResult]:
        """The pipeline's self-calibration stage.

        1. fringe finder(s), one after the other: difmapy sequence; the amplitude table
           goes to every field, the phases stay local (a fringe finder is too far from
           the target for its phases to transfer);
        2. phase calibrator(s) (the targets with inverse phase referencing), in the order of
           :meth:`~vlbipy.observation.Observation.phaseref_plan`: difmapy sequence on data
           that already carry those amplitudes; amplitude + phase tables -> itself and the
           sources it serves (targets, check sources; the phase calibrators when inverse),
           never the fringe finders;
        3. check source(s) bright enough: their phases, self-calibrated, go to the targets
           (:meth:`_refine_from_check_sources`); their own images stay phase-referenced;
        4. apply the whole chain to every field, flag the targets' outliers (the smart flagger's ``target``
           pass, when enabled), then re-split every source so imaging sees the final calibration.

        Each calibrator is re-calibrated and re-split on its own just before its
        session, so it sees the gains of the ones before it: its table is then a
        refinement on top of theirs rather than a second copy of the same correction.

        ``overrides`` go to every :meth:`calibrator` session (the model pass sets ``model_components``).
        """
        obs = self._obs
        results: dict[str, SelfcalResult] = {}
        if not self._config().get("enabled", True):
            logger.info("selfcal: disabled ([selfcal].enabled = false)")
            return results
        if not self._backend.requires_data_files:
            logger.info("selfcal: backend {} has no on-disk data for difmapy; skipping", self._backend.kind)
            return results
        from ..backends.difmap import imaging_settings
        _require_current_selfcal(obs, imaging_settings(obs.config.get("imaging", {})))
        with_data = set(obs.metadata.source_names) if obs.metadata else set(obs.sources.names)
        finders = [s.name for s in obs.sources.fringe_finders if s.name in with_data]
        # The phase-reference sources in their solve order: the phase calibrators, or the targets with
        # inverse phase referencing (the fringe fit already solved on them and transferred from them).
        references = [name for name in obs.phaseref_plan().references if name in with_data and name not in finders]
        if any(obs._state.should_run(f"selfcal_{name}", force=force) for name in finders + references):
            self._snapshot_preselfcal()
        from ..errors import StaleCalibrationError
        failed: dict[str, Exception] = {}
        # The calibrators split here: at the end they take the tables of the sessions after theirs in place.
        split_here: set[str] = set()
        for name in finders + references:
            # One calibrator that cannot be self-calibrated (RSM06B: a one-scan fringe finder no antenna
            # detected, so every visibility of it is flagged) must not cost the others their session.
            try:
                if obs._state.should_run(f"selfcal_{name}", force=force):
                    # Deferred: only the split reads it, and calibrates while it reads (dask-ms).
                    obs.calibrate.apply(force=True, field=name, defer=True)
                    obs.clean.split_ms(name, force=True)
                    split_here.add(name)
                results[name] = self.calibrator(name, force=force, **overrides)
            except StaleCalibrationError:
                raise
            except Exception as exc:  # noqa: BLE001 - the next calibrator does not depend on this one
                failed[name] = exc
                obs._state.mark_failed(f"selfcal_{name}", str(exc))
        if failed and not results:
            raise next(iter(failed.values()))
        for name, exc in failed.items():
            warnings.warn(f"{self._code}: {name} could not be self-calibrated ({exc}); "
                          "the self-calibration went on without it")
        if results:
            self._refine_from_check_sources(with_data, force=force)
        if results:
            # Deferred where the backend can (dask-ms): the target outliers and the split below, and every plot
            # after them, correct DATA as they read it, which costs the same reads as CORRECTED_DATA would.
            # Writing the column cost an EVN experiment 20 min (35 GB read, 23 GB written) that nothing used;
            # [calibration].write_corrected = true writes it at the end of the run, for work by hand in CASA.
            # The targets' own tables were solved on the calibration before this one: they are solved again at the end.
            obs.drop_gaintables({f"targetcal_{s.name}" for s in obs.sources.targets})
            obs.calibrate.apply(force=True, defer=True)
            # The targets carry their final calibration now: their own outliers go before the split.
            if obs.flag.smart_enabled():
                obs.flag.smart_outliers(stage="target", force=force)
                split_here -= set(obs.flag._smart_fields("target"))
            # Each source is split once: the calibrators split for their sessions take the tables solved
            # after them in place, and every other source is split now. Whatever is solved or flagged from
            # here on is applied to the splits as well, not split again (a pass over the whole parent: about
            # 50 minutes for a 400 GB global epoch on a disk array).
            obs.export.per_source(force=True, update=split_here)
            # Every flag of the references is in their splits now: the receiver scans no usable reference scan
            # reaches are flagged, in the parent and in the receivers' splits.
            obs.flag.phaseref_gaps(force=force)
            if self._amplitude_from_calibrators(with_data, finders, references, force=force):
                obs.calibrate.apply(force=True, defer=True)
                obs.export.per_source(force=True, update=True)
            self._self_calibrate_targets(with_data, finders + references)
            if emerlin_antennas(obs):
                obs.calibrate.emerlin_check(stage="selfcal")
        return results

    def _targets_mode(self):
        """``[selfcal].targets``: "auto", True or False."""
        value = self._config().get("targets", "auto")
        text = str(value).strip().lower()
        if text in ("auto", "true", "on", "yes", "false", "off", "no"):
            return "auto" if text == "auto" else text in ("true", "on", "yes")
        raise ValueError(f"[selfcal].targets must be \"auto\", true or false, not {value!r}")

    def _self_calibrate_targets(self, with_data: set, solved: list) -> dict:
        """Self-calibrate every target bright enough on itself (:meth:`target`), and bring their splits up to date.

        After everything that comes from the calibrators: what is left on a target is what the phase referencing
        got wrong in its direction. ``solved`` sources (the calibrators; the targets with inverse phase referencing) have
        had their session. Check sources stay phase-referenced: they are the check. Returns ``{target: report}``.
        """
        from ..errors import StaleCalibrationError
        from ..solvers.phase_centres import load_record
        obs = self._obs
        mode = self._targets_mode()
        if mode is False:
            return {}
        centres = load_record(obs.work_dir) or {}                     # they follow the target of their pointing
        names = [s.name for s in obs.sources.targets if s.name in with_data and s.name not in solved
                 and s.name not in centres]
        reports: dict = {}
        for name in names:
            try:
                reports[name] = self.target(name, mode=mode, update=False)
            except StaleCalibrationError:
                raise
            except Exception as exc:  # noqa: BLE001 - the target keeps its phase-referenced calibration
                obs._state.mark_failed(f"targetcal_{name}", str(exc))
                warnings.warn(f"{self._code}: could not self-calibrate the target {name} ({exc}); it keeps its "
                              "phase-referenced calibration")
        used = [name for name, report in reports.items() if report.get("used")]
        if used:
            obs.calibrate.apply(force=True, defer=True)
            obs.export.per_source(force=True, sources=used, update=True)
        return reports

    def target(self, target: TargetLike = None, *, mode=True, update: bool = True) -> dict:
        """Self-calibration of a phase-referenced target on itself (:func:`vlbipy.backends.difmap.calibrate_target`):
        phases, then one amplitude per antenna and subband (``[selfcal].target_amplitude``).

        ``mode`` True does it whatever the target's brightness, "auto" only with ``[selfcal].target_min_snr`` (20) on
        its long baselines in one scan; it is kept only when it helps. The table (``selfcal_<target>``) is applied to
        this target only and, with ``update``, to its split. The phase-referenced image, which has its position, is
        kept as ``images/<code>_target_<source>.phaseref.fits``. Returns the report (``used``, ``reason``, ``snr``, ...).
        """
        from ..backends import difmap
        obs = self._obs
        name = self._resolve_source_name(target) if target is not None else obs.sources.targets[0].name
        step, cfg, img_cfg = f"targetcal_{name}", self._config(), obs.config.get("imaging", {})
        # Solved again: from data without its own table.
        again = bool(obs.drop_gaintables({step}))
        if again:
            obs.calibrate.apply(force=True, field=name, defer=True)
        split = obs.clean.split_ms(name, force=again)
        out_dir, image_dir = Path(obs.work_dir) / "selfcal", Path(obs.work_dir) / "images"
        for directory in (out_dir, image_dir):
            directory.mkdir(parents=True, exist_ok=True)
        image = Path(f"{obs.claim_products('images', name)}.phaseref.fits")
        image.unlink(missing_ok=True)
        settings = difmap.imaging_settings(img_cfg)
        report = difmap.calibrate_target(
            split, str(self._backend.ms_path(self._code)), str(out_dir / f"{self._code}.{name}"), mode=mode,
            min_snr=float(cfg.get("target_min_snr", difmap.TARGET_MIN_SNR)), image=str(image),
            fast_solints=tuple(cfg.get("fast_solints", difmap.FAST_SOLINTS) or ()),
            fast_phase_rms=float(cfg.get("fast_phase_rms", difmap.FAST_PHASE_RMS) or difmap.FAST_PHASE_RMS),
            min_improvement=float(cfg.get("min_improvement", 0.002)),
            max_bad_fraction=float(cfg.get("max_bad_fraction", 0.25)),
            amplitude=bool(cfg.get("target_amplitude", True)), prior_sigma=float(cfg.get("prior_sigma", 0.1)),
            if_sigma=float(cfg.get("bayes_if_sigma", 0.1) or 0.0) or None, fixed=tuple(emerlin_antennas(obs)),
            workers=cfg.get("workers") or None,
            **{key: settings[key] for key in ("max_components", "component_sigma", "component_improvement")},
            **_search_settings(img_cfg))
        if report.get("used") and Path(report["table"]).is_dir():
            obs.add_gaintable(CalTable(cal_type=f"selfcal_{name}", path=report["table"], field=name, gainfield=name,
                                       interp="linear", apply_to=name, snr=0.0), step)
            self._warn_fast_phases(name, report.get("phase_stability") or {}, False, target=True)
            if update:
                obs.calibrate.apply(force=True, defer=True)
                obs.export.per_source(force=True, sources=[name], update=True)
        obs._state.mark_complete(step, outputs=[t.path for t in obs.gaintables if t.step == step] or [report["reason"]])
        return report

    def _amplitude_from_calibrators(self, with_data: set, finders: list, references: list, *,
                                    force: bool = False) -> bool:
        """The amplitude corrections the calibrators agree on (:mod:`vlbipy.solvers.ampcal`); True when they changed
        the chain.

        From the calibrated split of every calibrator: the static level of each antenna's subbands (all
        calibrators) and their time behaviour where the phase calibrators agree, as ``ampcal_subband`` applied to
        every field; and the calibrators' per-scan amplitude self-calibration where they agree, as ``ampcal_band``
        applied to the receivers only (the calibrators keep their own). ``[selfcal.amplitude]``: ``enabled``
        (true), ``window`` (1800 s), ``min_band_change`` (0.03), ``min_subband_change`` (0.01), ``static_sigma``
        (2). A failure warns and leaves the chain as it was.
        """
        from ..solvers import ampcal
        obs = self._obs
        cfg = dict(self._config().get("amplitude", {}))
        step = "ampcal"
        if not cfg.get("enabled", True) or not obs._state.should_run(step, force=force):
            return False
        obs.drop_gaintables({step})
        calibrators = {name: obs.clean.split_ms(name) for name in list(dict.fromkeys(finders + references))
                       if name in with_data}
        calibrators = {name: path for name, path in calibrators.items() if Path(path).is_dir()}
        if not calibrators:
            obs._state.mark_complete(step, outputs=[])
            return False
        refs = {name: calibrators[name] for name in references if name in calibrators}
        ampt = {name: t.path for name in refs for t in obs.gaintables
                if t.cal_type == f"selfampt_{name}" and Path(t.path).is_dir()}
        receivers = [name for name in obs.phaseref_plan().receivers if name in with_data]
        try:
            out = ampcal.solve(str(self._backend.ms_path(self._code)), refs, calibrators, ampt,
                               Path(obs.work_dir) / "caltables", self._code,
                               window=float(cfg.get("window", ampcal.WINDOW)),
                               min_band_change=float(cfg.get("min_band_change", ampcal.MIN_BAND_CHANGE)),
                               min_subband_change=float(cfg.get("min_subband_change", ampcal.MIN_SUBBAND_CHANGE)),
                               static_sigma=float(cfg.get("static_sigma", ampcal.STATIC_SIGMA)))
        except Exception as exc:  # noqa: BLE001 - the self-calibrated chain stands without it
            obs._state.mark_failed(step, str(exc))
            warnings.warn(f"{self._code}: amplitude corrections from the calibrators failed ({exc})")
            return False
        report_path = Path(obs.work_dir) / "selfcal" / f"{self._code}.ampcal.json"
        report_path.write_text(json.dumps(out["report"], indent=2, default=str), encoding="utf-8")
        changed = False
        if out["subband"]:
            obs.add_gaintable(CalTable(cal_type="ampcal_subband", path=out["subband"], interp="linear", snr=0.0),
                              step)
            changed = True
        if out["band"] and receivers:
            obs.add_gaintable(CalTable(cal_type="ampcal_band", path=out["band"], interp="linear",
                                       apply_to=",".join(receivers), snr=0.0), step)
            changed = True
        report = out["report"]
        logger.info("selfcal[ampcal]: subband levels corrected for {} antenna(s), subband time behaviour for {}, "
                    "band time behaviour transferred to {} for {} ({})",
                    len(report["static_percent"]), len(report["subband_time_percent"]),
                    ", ".join(receivers) or "no receiver",
                    ", ".join(f"{a} up to {v:.0f}%" for a, v in report["band_percent"].items()) or "no antenna",
                    report_path.name)
        obs._state.mark_complete(step, outputs=[t.path for t in obs.gaintables if t.step == step])
        if changed:
            obs._chain_changed_after_selfcal = True
        return changed


    def _refine_from_check_sources(self, with_data: set, *, force: bool = False) -> dict:
        """Self-calibrate the phases of every check source bright enough and give them to the targets.

        A check source is phase-referenced like the targets, so what its phase self-calibration corrects is what
        the phase referencing left wrong in its direction (:func:`vlbipy.backends.difmap.refine_from_check_source`).
        Its table (``selfphase_<source>``) is applied to the targets only: the check source's own images stay
        phase-referenced, the check of the transfer. ``[selfcal].check_refine`` (true; or the names of the check
        sources allowed to refine, the others stay pure checks), ``check_min_snr`` (20) and ``check_solint``
        ("30min"). Each target takes one check source at most, the one :meth:`_check_assignment` picks: its
        corrections are what the phase referencing left wrong in *its* direction, so one far from the target
        corrects it wrongly, and two applied in turn correct what they both see twice. Returns
        ``{source: report}``; a failure warns and leaves the targets as they were.
        """
        from ..backends import difmap
        from ..errors import StaleCalibrationError
        obs = self._obs
        cfg = self._config()
        checks = [s.name for s in getattr(obs.sources, "check_sources", []) if s.name in with_data]
        targets = [s.name for s in obs.sources.targets if s.name in with_data]
        refine = cfg.get("check_refine", True)
        if not isinstance(refine, bool):
            # A list of names: a calibrator demoted to check source (V589: one phase calibrator against the other)
            # must stay a pure check, its phases kept off the targets, while a third one still refines them.
            allowed = {refine} if isinstance(refine, str) else set(refine)
            left = [name for name in checks if name not in allowed]
            if left:
                logger.info("selfcal: check source(s) {} not in [selfcal].check_refine: phase-referenced check only",
                            ", ".join(left))
            checks = [name for name in checks if name in allowed]
        if not checks or not targets or not refine:
            return {}
        assignment = self._check_assignment(checks, targets)
        left = [name for name in checks if name not in assignment]
        if left:
            logger.info("selfcal: check source(s) {} refine no target (another is nearer, or they are further "
                        "from it than its phase calibrator or [selfcal].check_max_separation): phase-referenced "
                        "check only", ", ".join(left))
        checks = [name for name in checks if name in assignment]
        if not checks:
            return {}
        settings = difmap.imaging_settings(obs.config.get("imaging", {}))
        out_dir = Path(obs.work_dir) / "selfcal"
        out_dir.mkdir(parents=True, exist_ok=True)
        reports = {}
        for name in checks:
            # Not "selfcal_<source>": that step is held to the self-calibration image policy, and a check source's
            # images stay phase-referenced (V589A: the policy guard stopped the epoch at selfcal_J1417-5950).
            step = f"checkcal_{name}"
            if not obs._state.should_run(step, force=force):
                continue
            try:
                obs.drop_gaintables({step})
                obs.calibrate.apply(force=True, field=name, defer=True)
                split = obs.clean.split_ms(name, force=True)
                report = difmap.refine_from_check_source(
                    split, str(self._backend.ms_path(self._code)), str(out_dir / f"{self._code}.{name}"),
                    solint=str(cfg.get("check_solint", "30min")), min_snr=float(cfg.get("check_min_snr", 20.0)),
                    max_components=settings["max_components"], component_sigma=settings["component_sigma"],
                    component_improvement=settings["component_improvement"])
            except StaleCalibrationError:
                raise
            except Exception as exc:  # noqa: BLE001 - the targets keep the phase-referenced calibration
                obs._state.mark_failed(step, str(exc))
                warnings.warn(f"{self._code}: could not self-calibrate the check source {name} ({exc}); the targets "
                              "keep their phase-referenced calibration")
                continue
            reports[name] = report
            if report.get("used") and Path(report["table"]).is_dir():
                obs.add_gaintable(CalTable(cal_type=f"selfphase_{name}", path=report["table"], field=name,
                                           gainfield=name, interp="linear", apply_to=",".join(assignment[name]),
                                           snr=0.0), step)
                logger.info("selfcal[{}]: check source at SNR {:.0f}; its phases ({}) go to {}", name, report["snr"],
                            report["solint"], ", ".join(assignment[name]))
            obs._state.mark_complete(step, outputs=[t.path for t in obs.gaintables if t.step == step])
        return reports

    def _check_assignment(self, checks: list, targets: list) -> dict:
        """``{check source: [targets]}``: the check source whose phases refine each target.

        A target takes the check source nearest to it on the sky, and only one that is closer to it than its phase
        calibrator (the nearest phase-reference source) and within ``[selfcal].check_max_separation`` (1 deg):
        further away, its corrections are not those of the target's direction (a check source 3 deg off, with
        30 deg rms of phase corrections, cost a target 12% of its flux on top of the nearby check source's).
        Without coordinates, the first check source refines every target, the others none.
        """
        from ..phaseref import separation_deg
        obs = self._obs
        coords = dict(getattr(obs.metadata, "source_coords", None) or {}) if obs.metadata else {}
        if not all(name in coords for name in list(checks) + list(targets)):
            return {checks[0]: list(targets)} if checks else {}
        limit = float(self._config().get("check_max_separation", 1.0))
        references = [name for name in obs.phaseref_plan().references if name in coords]
        out: dict = {}
        for target in targets:
            reach = limit
            if references:
                reach = min(reach, min(separation_deg(coords[r], coords[target]) for r in references))
            near = sorted((separation_deg(coords[c], coords[target]), c) for c in checks)
            if near and near[0][0] <= reach:
                out.setdefault(near[0][1], []).append(target)
        return out

    def _snapshot_preselfcal(self) -> list[str]:
        """Save every source's radplot data as calibrated before self-calibration (drawn grey under the final
        radplots): apply the chain without the self-cal tables, then :meth:`PlotNamespace.preselfcal_data`.

        Reporting only: a failure warns and self-calibration goes on. Returns the files written.
        """
        from ..errors import StaleCalibrationError
        obs = self._obs
        if not self._backend.supports("plot", "radplot_data"):
            return []
        try:
            obs.calibrate.apply_without_selfcal()
            return obs.plot.preselfcal_data()
        except StaleCalibrationError:
            raise
        except Exception as exc:  # noqa: BLE001 - a reference overlay must not stop self-calibration
            warnings.warn(f"{self._code}: could not save the data before self-calibration ({exc})")
            return []


class ExportNamespace(Namespace):
    """The calibrated data of every source: a measurement set of its own (the split) and a UVFITS copy of it."""

    def __call__(self, source: TargetLike = None, **kwargs) -> Union[str, dict[str, str]]:
        """UVFITS of the calibrated data of ``source``, or of every source with data (``{source: path}``)."""
        if source is not None:
            return self.uvfits(source, **kwargs)
        obs = self._obs
        products: dict[str, str] = {}
        for name in (obs.metadata.source_names if obs.metadata else obs.sources.names):
            try:
                products[name] = self.uvfits(name, **kwargs)
            except Exception as exc:  # noqa: BLE001 - one source must not lose the others
                warnings.anomaly(f"{self._code}: could not export {name} to UVFITS: {exc}")
        return products

    def uvfits(self, source: TargetLike = None, **kwargs) -> str:
        """UVFITS of the calibrated data of a source (default: the first target), next to its split.

        The split (``calibrated_data/<code>_<role>_<source>.ms``, averaged as ``[export]`` says) is made first when
        there is none; ``per_source(force=True)`` makes them again after a change of the calibration.
        """
        src = self._resolve_source_name(source)
        if self._backend.requires_data_files and "split_ms" not in kwargs:
            self._obs.clean.split_ms(src)
        kwargs.setdefault("split_ms", f"{self._obs.claim_products('calibrated_data', src)}.ms")
        return self._backend.export.uvfits(self._code, src, **kwargs)

    def ms(self, source: TargetLike = None, **kwargs) -> str:
        """Split a source into its own measurement set."""
        src = self._resolve_source_name(source)
        kwargs.setdefault("outputvis", f"{self._obs.claim_products('calibrated_data', src)}.ms")
        path = self._backend.export.ms(self._code, src, **kwargs)
        _flag_split_subarrays(self._obs, src, path)
        return path

    def averaging(self, source: str) -> tuple[str, int]:
        """Time and channel averaging of the split of ``source``: ``(timebin, chanbin)``.

        ``[export].time_average`` applies to every source. Calibrators and check
        sources are averaged to ``channel_average`` (default: one channel per
        subband), targets to ``target_channel_average`` (default 4), and
        ``average_targets = false`` keeps the target(s) at full resolution.
        """
        cfg = self._obs.config.get("export", {})
        timebin = str(cfg.get("time_average", "10s") or "")
        if source not in {s.name for s in self._obs.sources.targets}:
            return timebin, int(cfg.get("channel_average", -1))
        if not cfg.get("average_targets", True):
            return "", 1
        return timebin, int(cfg.get("target_channel_average", 4))

    def phase_centres(self, *, force: bool = False) -> dict[str, str]:
        """Calibrate and split the other phase centres of the target's pointing (:mod:`vlbipy.solvers.phase_centres`).

        Run once the calibration is final: each takes the flags, weights and every table of its reference (the
        source of the same pointing in the main measurement set), and is averaged like it. One that already has
        the current calibration is left as it is unless ``force``. No primary-beam correction is applied yet.

        Returns
        -------
        dict
            ``{source: path of its split}`` of those made now; one that fails is a warning.
        """
        from ..errors import StaleCalibrationError
        from ..solvers import phase_centres
        obs = self._obs
        record = phase_centres.load_record(obs.work_dir) if self._backend.requires_data_files else {}
        if not record or not self._backend.supports("export", "phase_centre"):
            return {}
        products: dict[str, str] = {}
        for name, centre in record.items():
            reference = centre["reference"]
            splits = [obs.product("calibrated_data", n, ".ms") for n in (name, reference)]
            try:
                signature = phase_centres.reference_signature(self._backend.ms_path(self._code), reference, splits[1])
                if not force and centre.get("calibrated_as") == signature and splits[0].is_dir():
                    continue
                timebin, chanbin = self.averaging(reference)
                products[name] = self._backend.export.phase_centre(
                    self._code, name, reference, centre["ms"], tables=obs.calibrate.transfer_chain(), timebin=timebin,
                    chanbin=chanbin, metadata=obs.metadata,
                    outputvis=f"{obs.claim_products('calibrated_data', name)}.ms")
                _flag_split_subarrays(obs, reference, products[name])
                centre["calibrated_as"] = signature
                phase_centres.save_record(obs.work_dir, record)
            except StaleCalibrationError:
                raise
            except Exception as exc:  # noqa: BLE001 - one phase centre must not lose the others
                warnings.anomaly(f"{self._code}: could not calibrate the phase centre {name} as {reference}: {exc}")
        return products

    def calibrators(self, **kwargs) -> dict[str, str]:
        """Split only the calibrators (fringe finders and phase calibrators)."""
        obs = self._obs
        names = [s.name for s in obs.sources.calibrators]
        if not names:
            raise StepError("split", f"{self._code}: no calibrators defined to split")
        return self.per_source(sources=names, **kwargs)

    def per_source(self, *, force: bool = False, sources: Optional[list] = None,
                   uvfits: Optional[bool] = None, update=False, **kwargs) -> dict[str, str]:
        """Split every source with data into its own measurement set.

        The split writes the CORRECTED column into the output DATA column, so
        each file is standalone calibrated data — run this after ``calibrate``.
        Only measurement sets are written unless ``uvfits`` (default
        ``[export].export_uvfits``, false) asks for a UVFITS copy of each as well;
        ``obs.export.uvfits(source)`` writes one on demand.

        ``update`` (True, or the names of the sources it holds for): a source split already is brought up to
        the current calibration in place where the backend can, instead of split again (see
        :meth:`CleanNamespace.split_ms`): one split per source, the tables solved after it applied to it.

        Returns
        -------
        dict
            Mapping source name -> path of the split measurement set (those already there when the step is
            done). Sources that fail to split are reported as warnings and omitted, so one bad field does not
            lose the rest.
        """
        obs = self._obs
        names = obs.metadata.source_names if obs.metadata else obs.sources.names
        if not obs._state.should_run("split", force=force):
            done = {name: obs.product("calibrated_data", name, ".ms") for name in names}
            return {name: str(path) for name, path in done.items() if path.is_dir()}
        if sources:
            names = [n for n in names if n in set(sources)]
        roles = {s.name: s.source_type.value for s in obs.sources}
        logger.info("split: writing {} per-source measurement set(s): {}", len(names),
                    ", ".join(f"{n} ({roles.get(n, 'unknown role')})" for n in names))
        kwargs.setdefault("metadata", obs.metadata)
        products: dict[str, str] = {}
        in_place = set(names) if update is True else set(update or ())
        for name in names:
            timebin, chanbin = self.averaging(name)
            try:
                path = f"{obs.claim_products('calibrated_data', name)}.ms"
                if name in in_place and set(kwargs) <= {"metadata"}:
                    updated = self._backend.export.update_split(self._code, name, timebin=timebin, chanbin=chanbin,
                                                                metadata=kwargs["metadata"], outputvis=path)
                    if updated:
                        products[name] = updated
                        continue
                products[name] = self._backend.export.ms(
                    self._code, name, **{"timebin": timebin, "chanbin": chanbin, "outputvis": path, **kwargs})
                _flag_split_subarrays(obs, name, products[name])
            except Exception as exc:  # noqa: BLE001 - one bad field must not lose the others
                warnings.anomaly(f"{self._code}: could not split {name}: {exc}")
        logger.info("split: wrote {} of {} per-source measurement set(s)", len(products), len(names))
        if uvfits is None:
            export_cfg = obs.config.get("export", {})
            uvfits = bool(export_cfg.get("export_uvfits", export_cfg.get("exportuvfits", False)))
        if uvfits:
            for name, path in list(products.items()):
                try:
                    products[f"{name}.uvfits"] = self._backend.export.uvfits(
                        self._code, name, split_ms=path)
                except Exception as exc:  # noqa: BLE001 - one failed export must not lose the rest
                    warnings.anomaly(f"{self._code}: could not export {name} to UVFITS: {exc}")
        obs._state.mark_complete("split", outputs=list(products))
        return products


__all__ = [
    "Namespace", "ImportDataNamespace", "CalibrateNamespace", "FlagNamespace",
    "PlotNamespace", "CleanNamespace", "SelfcalNamespace", "ExportNamespace", "SelfcalResult",
]
