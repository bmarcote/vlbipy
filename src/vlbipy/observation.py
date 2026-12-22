"""The per-project observation object.

``Observation`` is the internal unit held inside :class:`~vlbipy.vlbiobs.VLBIObs`
(one per project code). It owns that project's backend, observatory handler,
sources, step state, and metadata, and hosts the callable operation namespaces
(``import_data``, ``calibrate``, ``flag``, ``plot``, ``clean``, ``selfcal``,
``export``). Users normally drive it through :class:`VLBIObs`, but it is exposed
via ``vlbiobs["CODE"]`` / ``vlbiobs.observations`` for power users.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Optional

from . import products
from .backends import Backend, get_backend
from .comments import RUN_WARNINGS_FILENAME, forget_run_warnings, merge_run_warnings
from .errors import StepError
from .logging_utils import add_file_log, get_logger, warnings
from .models import CalTable, ObsMetadata
from .namespaces import (CalibrateNamespace, CleanNamespace, ExportNamespace, FlagNamespace,
                         ImportDataNamespace, PlotNamespace, SelfcalNamespace)
from .observatories import get_observatory_handler
from .phaseref import TRANSFER_KEYS, PhaseRefPlan, PhaseRefSettings, median_sampling, receivers_of, resolve_plan
from .sources import SourceSet
from .state import StepState

logger = get_logger()

#: Name of the phase-referencing decision file kept next to the measurement set.
PHASEREF_FILENAME = ".phaseref.json"

#: File holding the calibration chain, so a resumed process can rebuild it.
CALTABLES_FILENAME = ".caltables.json"
CAL_SELECTION_FILENAME = ".cal_selection.json"
#: Source roles inferred from the data, so a resumed run does not survey every source again.
SOURCE_ROLES_FILENAME = ".source_roles.json"
#: Revision of the role inference (:func:`vlbipy.sources.infer_source_roles`); roles stored by another one are
#: inferred again. 2: a revisited source the configuration does not declare is a check source when it names the
#: targets (it used to become a second target). 3: a snapshot source is undetected only when none of the antennas
#: that observed it detects it (the whole array's median SNR made every source of a subarray "other", never
#: fringe-fitted).
SOURCE_ROLES_VERSION = 3
#: Cached observation metadata, so reporting works without reopening the data.
METADATA_FILENAME = ".metadata.json"
#: File listing the project codes of a run (written by ``VLBIObs``, which owns the name as ``PROJECT_FILENAME``).
PROJECT_FILENAME = ".project.json"

#: Pipeline steps in execution order. Resuming from a step invalidates it and
#: everything after it, so this must match the order :meth:`VLBIObs.run` runs them
#: in and use the same names the steps record themselves under.
STEP_ORDER = [
    "import_data", "ai_prediagnostic", "a_priori", "flag_apriori", "flag_from_file", "flag_autocorr",
    "flag_tsys_excess",
    "plot_raw", "flag_quack", "flag_tfcrop", "flag_smart_precal", "flag_weak_polarization",
    "scan_snr", "initial_calibration", "fringefit", "bandpass",
    "initial_calibration_sbd2", "fringefit_mbd2", "flag_edges",
    "apply", "flag_aoflagger", "flag_outliers", "flag_smart_phasecal",
    "second_pass", "scalar_bandpass", "reweight", "flag_outliers_reweighted", "flag_smart_phasecal_reweighted",
    "third_pass", "flag_edges_final", "emerlin_scale", "ai_flag_distribution", "flag_smart_target", "split",
    "model_pass",
]


#: Steps recorded per source after the split (``selfcal_<source>``, ``joint_<source>``, ``clean_<source>``) and the
#: products made from them: not in :data:`STEP_ORDER`, but after every step in it.
PER_SOURCE_STEP_PREFIXES = ("selfcal_", "joint_", "clean_", "checkcal_", "targetcal_")
PER_SOURCE_STEPS = ("epoch_products", "final_plots", "ampcal", "flag_phaseref_gaps")


def _transfer_only_change(stored: dict, key: dict) -> Optional[list]:
    """The transfer settings (:data:`vlbipy.phaseref.TRANSFER_KEYS`) that alone separate a stored phase-referencing
    decision from ``key``; None when the sources or any other setting changed (the plan is decided again)."""
    old = stored.get("key") or {}
    if "plan" not in stored or old.get("references") != key["references"] or old.get("receivers") != key["receivers"]:
        return None
    before, after = dict(old.get("settings") or {}), dict(key["settings"])
    changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
    if not changed or any(name not in TRANSFER_KEYS for name in changed):
        return None
    return changed


class Observation:
    """A single VLBI observation (one project code).

    Parameters
    ----------
    project_code : str
        The project code.
    config : dict
        Fully-merged configuration (see :func:`vlbipy.config.load_config`).
    backend : Backend, optional
        A backend instance; if omitted, one is created from
        ``config['global']['backend']``.
    work_dir : str or pathlib.Path, optional
        Working directory; defaults to ``config['global']['work_dir']`` or
        ``./<project_code>``.
    """

    def __init__(self, project_code: str, config: dict, backend: Optional[Backend] = None,
                 work_dir=None) -> None:
        # The warning collector is shared by the whole process: only what is recorded from here on
        # can be about this observation (see persist_run_warnings).
        self._warnings_seen = len(warnings.summary())
        self.project_code = project_code
        self.config = config
        self.observatory = config.get("global", {}).get("observatory", "EVN")
        cfg_work = config.get("global", {}).get("work_dir", "")
        self.work_dir = str(work_dir or cfg_work or Path.cwd() / project_code)

        self._backend = backend or get_backend(config.get("global", {}).get("backend", "dummy"),
                                               work_dir=self.work_dir)
        self._observatory_handler = get_observatory_handler(self.observatory)
        self.sources = SourceSet.from_config(config.get("sources", {}), config.get("phase_referencing"))
        # State is persisted only for backends with on-disk products: resuming means
        # picking up artifacts a previous process wrote, and the dummy backend has none.
        self._state = StepState(project_code,
                                work_dir=self.work_dir if self._backend.requires_data_files else None)
        self._state.on_start = self._snapshot_flags
        if hasattr(self._backend, "ms_path"):
            self._state.data_path = lambda: self._backend.ms_path(project_code)
        if self._backend.requires_data_files:
            add_file_log(Path(self.work_dir) / "logs", project_code)
        self._metadata: Optional[ObsMetadata] = None
        # The apply chain is persisted: resuming mid-pipeline in a fresh process must
        # solve on top of the tables earlier steps produced, not from scratch.
        self.gaintables: list[CalTable] = self._load_gaintables()
        self._snr_surveys: dict = {}   # per-field fringe SNR surveys (see plot/calibrate.scan_snr)
        self.flag_statistics: dict = {}  # last flag.statistics() result (per antenna / subband)
        self._selfcal_results: dict = {}  # source -> SelfcalResult of the difmapy stage
        # The instrumental antenna/scan selection is decided once, on the cleanest data
        # (the first pass), and reused by every later pass. Re-surveying on progressively
        # flagged data lets the antenna set shrink pass over pass, and applycal
        # (calflagstrict) then flags every antenna a shrunken solution no longer covers —
        # which silently deletes good antennas. Persisted so a resumed run keeps it too.
        self._cal_stages: list[dict] = []
        self._cal_selection: Optional[tuple[list[str], list[int]]] = self._load_cal_selection()
        self._scratch = False
        #: Project code this observation was band-split from (None for a full observation).
        self._band_of: Optional[str] = None

        # Callable operation namespaces.
        self.import_data = ImportDataNamespace(self)
        self.calibrate = CalibrateNamespace(self)
        self.flag = FlagNamespace(self)
        self.plot = PlotNamespace(self)
        self.clean = CleanNamespace(self)
        self.selfcal = SelfcalNamespace(self)
        self.export = ExportNamespace(self)
        from .ai.namespace import AINamespace
        self.ai = AINamespace(self)

    # -- the calibration chain --
    @property
    def _caltables_path(self) -> Optional[Path]:
        """Path of the persisted calibration chain, or ``None`` for in-memory backends."""
        if not self._backend.requires_data_files:
            return None
        return Path(self.work_dir) / CALTABLES_FILENAME

    def _load_gaintables(self) -> list[CalTable]:
        """Read the persisted calibration chain; a missing or corrupt file yields none."""
        path = self._caltables_path
        if path is None or not path.is_file():
            return []
        try:
            tables = [CalTable.from_dict(entry) for entry in json.loads(path.read_text())]
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            logger.warning("[{}] could not read {} ({}); the calibration chain starts empty",
                           self.project_code, path.name, exc)
            return []
        # The chain stores absolute paths; a project directory that was moved (or whose
        # caltables live under the current work dir) still resolves by file name.
        caldir = Path(self.work_dir) / "caltables"
        for table in tables:
            if not Path(table.path).exists():
                local = caldir / Path(table.path).name
                if local.exists():
                    table.path = str(local)
        if tables:
            logger.info("[{}] calibration chain: {}", self.project_code,
                        " -> ".join(t.cal_type for t in tables))
        return tables

    def _save_gaintables(self) -> None:
        """Write the calibration chain (no-op for backends without on-disk products)."""
        path = self._caltables_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([t.to_dict() for t in self.gaintables], indent=2))
        except OSError as exc:
            logger.warning("[{}] could not write {} ({}); a resumed run will re-derive "
                           "the calibration chain", self.project_code, path.name, exc)

    # -- the instrumental antenna/scan selection (decided once, reused every pass) --
    @property
    def _cal_selection_path(self) -> Optional[Path]:
        """Path of the persisted instrumental selection, or ``None`` for in-memory backends."""
        if not self._backend.requires_data_files:
            return None
        return Path(self.work_dir) / CAL_SELECTION_FILENAME

    def _load_cal_selection(self) -> Optional[tuple[list[str], list[int]]]:
        """Read the persisted (antennas, scans) selection; missing or corrupt yields None."""
        path = self._cal_selection_path
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
            self._cal_stages = [dict(s) for s in data.get("stages", [])]
            return list(data["antennas"]), list(data["scans"])
        except (json.JSONDecodeError, OSError, KeyError, TypeError) as exc:
            logger.warning("[{}] could not read {} ({}); the instrumental selection will be "
                           "re-derived", self.project_code, path.name, exc)
            return None

    @property
    def cal_selection(self) -> Optional[tuple[list[str], list[int]]]:
        """The cached instrumental (antennas, scans) selection, or None if not decided yet."""
        return self._cal_selection

    @property
    def cal_stages(self) -> list[dict]:
        """The single-band-delay stage plan (``[{"scan", "antennas", "refant"}, ...]``), empty if undecided."""
        return list(self._cal_stages)

    def set_cal_selection(self, antennas: list[str], scans: list[int], stages: Optional[list[dict]] = None) -> None:
        """Fix the instrumental antenna/scan selection (and SBD stage plan) for the whole run and persist it."""
        self._cal_selection = (list(antennas), list(scans))
        self._cal_stages = [dict(s) for s in stages or []]
        path = self._cal_selection_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"antennas": list(antennas), "scans": list(scans),
                                        "stages": self._cal_stages}, indent=2))
        except OSError as exc:
            logger.warning("[{}] could not write {} ({}); a resumed run will re-derive the "
                           "instrumental selection", self.project_code, path.name, exc)

    def clear_cal_selection(self) -> None:
        """Forget the cached instrumental selection (used by --scratch)."""
        self._cal_selection = None
        self._cal_stages = []
        path = self._cal_selection_path
        if path is not None and path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    # -- the files of one source --
    def source_role(self, source: str):
        """The role of ``source`` (a :class:`~vlbipy.models.SourceType`), None without one; it is in the names of its
        files (:mod:`vlbipy.products`)."""
        return products.source_role(self, source)

    def product(self, directory: str, source: str, suffix: str) -> Path:
        """Path of a product of ``source``: ``obs.product("calibrated_data", "3C345", ".ms")`` is
        ``<work_dir>/calibrated_data/<code>_fringefinder_3C345.ms``, or the file as an older version named it."""
        return products.find(Path(self.work_dir) / directory, self.project_code, source, suffix,
                             self.source_role(source))

    def claim_products(self, directory: str, source: str) -> Path:
        """Where to write the products of ``source`` in ``directory`` (without the suffix), renaming those already
        there under another name (:func:`vlbipy.products.claim`)."""
        return products.claim(Path(self.work_dir) / directory, self.project_code, source, self.source_role(source))

    # -- the warnings of the pipeline, kept for the report --
    def _sibling_project_codes(self) -> list[str]:
        """Other project codes of the same run, from the ``.project.json`` in (or just above) the work directory.

        A multi-project run keeps that file one level up, a single project in its own directory. A missing
        or unreadable file simply yields no sibling.
        """
        codes: set[str] = set()
        for folder in (Path(self.work_dir), Path(self.work_dir).parent):
            try:
                data = json.loads((folder / PROJECT_FILENAME).read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("projects"), list):
                codes.update(str(code) for code in data["projects"])
        return sorted(codes - {self.project_code})

    def persist_run_warnings(self) -> None:
        """Keep the warnings this process recorded for later reports (``<work_dir>/.run_warnings.json``).

        The collector lives in memory, and a resumed run skips the steps that raised a warning, so without
        this file a report made later (``vlbipy report``, or the end of a resumed run) would lose them. Only
        the messages recorded since this object was created are stored, minus those prefixed with another
        project code of the same run (:func:`vlbipy.comments.merge_run_warnings`). Called by
        :meth:`report`; ``--scratch`` deletes the file. Nothing is written for in-memory backends.
        """
        if not self._backend.requires_data_files:
            return
        recorded = warnings.summary()
        start = self._warnings_seen if self._warnings_seen <= len(recorded) else 0
        merge_run_warnings(self.work_dir, recorded[start:], self._sibling_project_codes(), steps=warnings.step_of)

    def _forget_warnings_from(self, from_step: str) -> None:
        """Drop the kept warnings of ``from_step``, the steps after it and the per-source steps: they run again,
        and say again what still holds (:func:`vlbipy.comments.forget_run_warnings`)."""
        if not self._backend.requires_data_files:
            return
        again = set(STEP_ORDER[STEP_ORDER.index(from_step):]) | set(PER_SOURCE_STEPS)
        dropped = forget_run_warnings(self.work_dir, lambda step: step in again
                                      or step.startswith(PER_SOURCE_STEP_PREFIXES))
        if dropped:
            logger.info("[{}] forgot {} warning(s) of the steps run again", self.project_code, len(dropped))

    def clear_run_warnings(self) -> None:
        """Forget the warnings kept from earlier runs (used by ``--scratch``)."""
        if not self._backend.requires_data_files:
            return
        path = Path(self.work_dir) / RUN_WARNINGS_FILENAME
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def add_gaintable(self, table: CalTable, step: str) -> CalTable:
        """Append a table to the apply chain, tagging it with the step that made it."""
        table.step = step
        self.gaintables.append(table)
        self._save_gaintables()
        return table

    def set_gaintables(self, tables: list[CalTable]) -> list[CalTable]:
        """Replace the whole apply chain (used when a pass re-derives its tables)."""
        self.gaintables[:] = list(tables)
        self._save_gaintables()
        return self.gaintables

    def drop_gaintables(self, steps) -> list[str]:
        """Drop the tables produced by the given steps; return the cal types removed."""
        steps = set(steps)
        dropped = [t.cal_type for t in self.gaintables if t.step in steps]
        if dropped:
            self.gaintables[:] = [t for t in self.gaintables if t.step not in steps]
            self._save_gaintables()
        return dropped

    # -- phase referencing --
    @property
    def phaseref_settings(self) -> PhaseRefSettings:
        """The ``[phase_referencing]`` settings (:class:`vlbipy.phaseref.PhaseRefSettings`)."""
        return PhaseRefSettings.from_config(self.config.get("phase_referencing"))

    def phaseref_plan(self, *, refresh: bool = False) -> PhaseRefPlan:
        """Which sources the phases are solved on, in which order, and how they reach the others.

        Decided once (:func:`vlbipy.phaseref.resolve_plan`, with the fringe SNR of the reference sources as
        their brightness when the decision needs it) and kept in :data:`PHASEREF_FILENAME`: the
        self-calibration and every application of a resumed run follow the decision the fringe fit took, as
        long as the settings and the sources are the same. ``refresh`` decides again.
        """
        settings = self.phaseref_settings
        meta = self.metadata
        observed = list(meta.source_names) if meta is not None and meta.source_names else list(self.sources.names)
        finders = {s.name for s in self.sources.fringe_finders}
        role = self.sources.targets if settings.inverse else self.sources.phase_calibrators
        references = [s.name for s in role if s.name in observed and s.name not in finders]
        # Only the targets and the check sources (with inverse phase referencing, the phase calibrators and the
        # check sources) take the references' solutions: never a fringe finder, a flux calibrator or a source
        # without a role (a flux calibrator 76 deg away lost all its data to the phase calibrator's table).
        receivers, others, far = receivers_of(
            observed, {s.name: s.source_type for s in self.sources}, references, inverse=settings.inverse,
            coords=dict(meta.source_coords or {}) if meta is not None else {}, limit=settings.max_separation)
        key = {"settings": settings.to_dict(), "references": sorted(references), "receivers": receivers}
        path = Path(self.work_dir) / PHASEREF_FILENAME if self._backend.requires_data_files else None
        cached = getattr(self, "_phaseref", None)
        if not refresh:
            if cached is not None and cached[0] == key:
                return cached[1]
            if path is not None and path.is_file():
                stored = json.loads(path.read_text())
                if stored.get("key") == key:
                    plan = PhaseRefPlan.from_dict(stored["plan"])
                    self._phaseref = (key, plan)
                    return plan
                kept = _transfer_only_change(stored, key)
                if kept is not None:
                    # The strategy says how the references were solved (the fringe fit, the self-calibration): a
                    # change of how the solutions reach the receivers must not decide it again. V589 (2026-12-02):
                    # the fringe SNR survey known by then made "auto" pick sequential for two epochs whose fringe
                    # fits had solved both references on their own.
                    plan = PhaseRefPlan.from_dict({**stored["plan"], **{k: settings.to_dict()[k]
                                                                        for k in TRANSFER_KEYS}})
                    logger.info("phase referencing: {} kept from {} (only {} changed)", plan.strategy, path.name,
                                ", ".join(kept))
                    self._phaseref = (key, plan)
                    path.write_text(json.dumps({"key": key, "plan": plan.to_dict()}, indent=1))
                    return plan
        needs_brightness = len(references) > 1 and (
            settings.strategy == "auto" or (settings.strategy == "sequential"
                                            and not set(references) <= set(settings.order)))
        sampling = None
        if len(references) > 1 and settings.strategy == "auto" and meta is not None:
            sampling = median_sampling(meta.scans, references, receivers, dict(meta.source_coords or {}))
        plan = resolve_plan(settings, references, receivers,
                            self._reference_brightness(references) if needs_brightness else {},
                            sampling=sampling)
        if far:
            logger.info("phase referencing: {} not phase-referenced (further than {:.0f} deg from {}; "
                        "[phase_referencing].max_separation)", ", ".join(far), settings.max_separation,
                        ", ".join(references))
        others = [name for name in others if name not in finders]
        if others:
            logger.info("phase referencing: {} take(s) none of the references' solutions (neither {} nor check "
                        "source)", ", ".join(others), "phase calibrator" if settings.inverse else "target")
        logger.info("phase referencing: {}{} -> {} ({}){}", "inverse; " if plan.inverse else "",
                    ", ".join(plan.references) or "no reference source", plan.strategy, plan.reason,
                    f"; transferred to {', '.join(plan.receivers)}" if plan.receivers else "")
        self._phaseref = (key, plan)
        if path is not None:
            path.write_text(json.dumps({"key": key, "plan": plan.to_dict()}, indent=1))
        return plan

    def clear_phaseref(self) -> None:
        """Forget the phase-referencing decision; the next :meth:`phaseref_plan` takes it again."""
        self._phaseref = None
        if self._backend.requires_data_files:
            (Path(self.work_dir) / PHASEREF_FILENAME).unlink(missing_ok=True)

    def _reference_brightness(self, references: list[str]) -> dict[str, float]:
        """Array fringe SNR of each reference source (empty when the survey cannot be had)."""
        survey = self.metadata.snr_survey if self.metadata is not None else None
        ranked = {name: snr for name, snr, _ in survey.rank_sources()} if survey is not None else {}
        # The calibrator survey first (a resumed run reads it back from disk), the references alone if it
        # does not cover them.
        for selection in ("", ",".join(references)):
            if set(references) <= set(ranked):
                break
            try:
                survey = self.calibrate.scan_snr(field=selection)
                ranked.update({name: snr for name, snr, _ in survey.rank_sources()})
            except Exception as exc:  # noqa: BLE001 - the plan falls back to its brightness-free choice
                logger.warning("phase referencing: no fringe SNR survey of {} ({}); brightness unknown",
                               selection or "the calibrators", exc)
        return {name: ranked[name] for name in references if name in ranked}

    # -- read-only accessors --
    @property
    def metadata(self) -> Optional[ObsMetadata]:
        """Observation metadata (populated by :meth:`import_data`).

        Falls back to the persisted ``.metadata.json`` when the metadata has not
        been loaded in this process, so reporting works without the measurement set.
        """
        if self._metadata is None:
            self._metadata = self._load_metadata_cache()
        return self._metadata

    @property
    def _source_roles_path(self) -> Optional[Path]:
        """Path of the persisted inferred source roles, or ``None`` for in-memory backends."""
        if not self._backend.requires_data_files:
            return None
        return Path(self.work_dir) / SOURCE_ROLES_FILENAME

    def load_source_roles(self) -> tuple[dict, dict]:
        """Read the roles inferred on an earlier run; ``({}, {})`` when there are none.

        Inferring them needs a fringe SNR survey over every source, so the answer
        is persisted and a resumed run reuses it rather than repeating the most
        expensive part of inspection. Roles are a property of the observation,
        not of a pass.

        Returns
        -------
        (dict, dict)
            ``{source: SourceType}`` and ``{target: [calibrator]}``; unknown role
            names in the file are skipped rather than failing the run.
        """
        from .models import SourceType

        path = self._source_roles_path
        if path is None or not path.is_file():
            return {}, {}
        try:
            data = json.loads(path.read_text())
            if data.get("version") != SOURCE_ROLES_VERSION:
                logger.info("[{}] {} was written by an earlier role inference (version {}, now {}); the source "
                            "roles will be inferred again", self.project_code, path.name, data.get("version"),
                            SOURCE_ROLES_VERSION)
                self._stale_source_roles = True
                return {}, {}
            roles = {}
            for name, value in (data.get("roles") or {}).items():
                try:
                    roles[name] = SourceType(value)
                except ValueError:
                    logger.warning("[{}] {} lists an unknown role {!r} for {}; ignoring it",
                                   self.project_code, path.name, value, name)
            return roles, {t: list(c) for t, c in (data.get("phase_referencing") or {}).items()}
        except (json.JSONDecodeError, OSError, AttributeError) as exc:
            logger.warning("[{}] could not read {} ({}); the source roles will be inferred again",
                           self.project_code, path.name, exc)
            return {}, {}

    def clear_source_roles(self) -> None:
        """Forget the persisted inferred source roles (used by ``--scratch``)."""
        path = self._source_roles_path
        if path is not None and path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def adopt_source_roles(self, roles: dict, phase_referencing: Optional[dict] = None, *,
                           persist: bool = True) -> list[str]:
        """Add the sources whose role was inferred from the data; return the names added.

        Declared roles are authoritative and never touched: a name already in
        :attr:`sources` is skipped even when ``roles`` carries a different role
        for it. Coordinates come from the metadata so the new sources behave like
        declared ones (separations, phase-referencing resolution).

        Parameters
        ----------
        roles : dict
            ``{source name: SourceType}`` from :func:`vlbipy.sources.infer_source_roles`.
        phase_referencing : dict, optional
            ``{target: [calibrator]}`` to merge into the phase-referencing map
            for the targets that do not have one yet.
        persist : bool
            Write the adopted roles to :data:`SOURCE_ROLES_FILENAME` so a resumed
            run reuses them instead of surveying every source again.

        Returns
        -------
        list of str
            Names actually added, in the order they were added.
        """
        from astropy import coordinates as coord
        from astropy import units as u

        from .sources import Source

        coords = (self._metadata.source_coords if self._metadata else {}) or {}
        added = []
        for name, role in roles.items():
            position = (coord.SkyCoord(coords[name][0] * u.deg, coords[name][1] * u.deg)
                        if name in coords else None)
            if self.sources.add(Source(name=name, coordinates=position, source_type=role)):
                added.append(name)
        for target, calibrators in (phase_referencing or {}).items():
            if target not in self.sources.phase_referencing:
                self.sources.phase_referencing[target] = list(calibrators)
        if added:
            logger.info("[{}] adopted inferred source role(s): {}", self.project_code,
                        ", ".join(f"{name} = {roles[name].value}" for name in added))
        path = self._source_roles_path
        if added and persist and path is not None:
            stored = {"version": SOURCE_ROLES_VERSION, "roles": {name: roles[name].value for name in added},
                      "phase_referencing": {t: list(c) for t, c in (phase_referencing or {}).items()}}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(stored, indent=2))
            except OSError as exc:
                logger.warning("[{}] could not write {} ({}); a resumed run will infer the source "
                               "roles again", self.project_code, path.name, exc)
        return added

    def restrict_sources_to_data(self) -> list[str]:
        """Forget declared sources this observation has no data for; return their names.

        Called whenever the metadata is (re)loaded, so every later field
        selection is built from sources that exist in this epoch.
        """
        metadata = self._metadata
        if metadata is None or not metadata.source_names:
            return []
        dropped = self.sources.restrict_to(metadata.source_names)
        if self._backend.requires_data_files:
            from .solvers.phase_centres import simultaneous_sources
            calibrators = {s.name for s in self.sources.calibrators}               # in-beam ones are kept on purpose
            together = [pair for pair in simultaneous_sources(metadata.scans) if not calibrators & set(pair)]
            if together:
                warnings.anomaly(f"{self.project_code}: several phase centres in one measurement set "
                                 f"({', '.join(' and '.join(pair) for pair in together)}), so its calibrators are probably "
                                 "there once per correlator pass: it was imported by an older version. Import it again "
                                 "(vlbipy import --force)")
        if dropped and self._backend.requires_data_files:
            from .solvers.phase_centres import load_record
            centres = load_record(self.work_dir)
            for name in [n for n in dropped if n in centres]:
                logger.info("[{}] {} is another phase centre of the pointing of {}: in {}, calibrated and imaged as {} "
                            "once its calibration is final", self.project_code, name, centres[name]["reference"],
                            centres[name]["ms"], centres[name]["reference"])
            dropped = [n for n in dropped if n not in centres]
        if dropped and not self.sources.names:
            # Every role is now empty, so the calibration has no source to solve on: almost always a
            # naming mismatch between the configuration and the data rather than a missing epoch.
            warnings.anomaly(f"{self.project_code}: none of the declared sources ({', '.join(dropped)}) "
                             f"exists in the data, which holds {', '.join(metadata.source_names)}; "
                             f"fix the [sources] names in the configuration")
        elif dropped:
            logger.info("[{}] declared but not observed in this epoch (ignored here): {}",
                        self.project_code, ", ".join(dropped))
        self._assign_amplitude_calibrators()
        # A declared name that is one or two characters off an observed source without a role is a typo, not a
        # source this epoch skipped: the run would go on with that source's role inferred from the data, or none.
        undeclared = [name for name in metadata.source_names if name not in self.sources.names]
        for name in dropped:
            close = difflib.get_close_matches(name, undeclared, n=1, cutoff=0.8)
            if close:
                warnings.warn(f"{self.project_code}: declared source {name} is not in the data, but {close[0]} is "
                              f"and has no declared role; a typo in the [sources] configuration (or the command "
                              f"line)?", key=("source_typo", self.project_code, name))
        return dropped

    def _assign_amplitude_calibrators(self) -> list[str]:
        """Make the e-MERLIN flux-density calibrator (3C286) the amplitude calibrator whenever e-MERLIN outstations
        observed it (:func:`vlbipy.sources.emerlin_amplitude_calibrators`), over a declared or inferred role; return
        the names. The role keeps it out of the instrumental calibration and of every other source's solutions, and
        gives it delays and rates of its own in the fringe fit before the e-MERLIN flux scale is solved on it."""
        from astropy import coordinates as coord
        from astropy import units as u

        from .models import SourceType
        from .sources import Source, emerlin_amplitude_calibrators

        metadata = self._metadata
        names = emerlin_amplitude_calibrators(metadata, CalibrateNamespace.EMERLIN_OUTSTATIONS)
        coords = (metadata.source_coords if metadata else {}) or {}
        for name in names:
            position = (coord.SkyCoord(coords[name][0] * u.deg, coords[name][1] * u.deg) if name in coords else None)
            replaced = self.sources.set_role(Source(name=name, coordinates=position,
                                                    source_type=SourceType.AMPLITUDE_CALIBRATOR))
            if replaced is not None:
                logger.info("[{}] {} is the e-MERLIN amplitude calibrator (observed by e-MERLIN outstations), not a "
                            "{}", self.project_code, name, replaced.value)
            for target in list(self.sources.phase_referencing):
                if target == name:
                    del self.sources.phase_referencing[target]
                else:
                    self.sources.phase_referencing[target] = [c for c in self.sources.phase_referencing[target]
                                                              if c != name]
        return names

    def _load_metadata_cache(self) -> Optional[ObsMetadata]:
        """Read ``.metadata.json``; ``None`` for in-memory backends or a missing/corrupt file."""
        if not self._backend.requires_data_files:
            return None
        path = Path(self.work_dir) / METADATA_FILENAME
        if not path.is_file():
            return None
        try:
            metadata = ObsMetadata.from_dict(json.loads(path.read_text()))
        except Exception as exc:  # noqa: BLE001 - a cache only; regenerate by re-importing
            logger.warning("[{}] could not read {}: {}", self.project_code, path, exc)
            return None
        logger.debug("[{}] metadata loaded from {}", self.project_code, path)
        return metadata

    @property
    def antennas(self) -> dict:
        """Antenna dict from metadata (empty until data is imported)."""
        return self._metadata.antennas if self._metadata else {}

    @property
    def frequency(self):
        """Frequency setup from metadata (``None`` until imported)."""
        return self._metadata.freq_setup if self._metadata else None

    @property
    def scans(self) -> list:
        """Scan list from metadata (empty until imported)."""
        return self._metadata.scans if self._metadata else []

    @property
    def state(self) -> StepState:
        """The step-state tracker."""
        return self._state

    @property
    def snr_survey(self):
        """The most recent per-scan fringe SNR survey (``None`` until measured)."""
        return self._metadata.snr_survey if self._metadata else None

    @property
    def refant(self) -> str:
        """Reference antenna(s): configured preference, else the most sensitive antenna.

        Once a fringe SNR survey exists the ranking it produced decides, so
        diagnostics reference the same antenna the calibration solved against.
        Falling back to the first antenna in the table (as before any survey)
        picks whichever station happens to be listed first, which is arbitrary.
        """
        from .selection import rank_reference_antennas

        pref = self.config.get("global", {}).get("reference_antenna") or []
        if pref:
            return ",".join(pref)
        survey = self.snr_survey
        if survey is not None:
            # The survey's own reference antenna is the one every solution is tied to;
            # rank_antennas() cannot return it (its solutions are the masked sentinel).
            used = [name for name in survey.refant_names if name in self.antennas]
            if used:
                return used[0]
        if self._metadata and self._metadata.antennas:
            ranked = rank_reference_antennas(self._metadata)
            if ranked:
                return ranked[0]
        return "auto"

    @property
    def calibrator_field(self) -> str:
        """Comma-joined field for calibration: fringe finders, else phase cals, else targets."""
        for group in (self.sources.fringe_finders, self.sources.phase_calibrators, self.sources.targets):
            if group:
                return ",".join(s.name for s in group)
        return ",".join(self.sources.names)

    def _table(self, cal_type: str) -> Optional[CalTable]:
        """Return the most recent calibration table of a given type, if any."""
        for t in reversed(self.gaintables):
            if t.cal_type == cal_type:
                return t
        return None

    def prepare_run(self, *, scratch: bool = False, from_step: str = "", restore_flags: bool = False) -> None:
        """Decide what this run redoes: everything, from a step, or only what is missing.

        Parameters
        ----------
        scratch : bool
            Forget all recorded progress so the whole pipeline runs again. The
            data itself is reset by the import step, which checks this flag (its flags go back to the
            as-imported ones: ``--scratch`` implies ``restore_flags``).
        from_step : str
            Invalidate this step and everything after it, then resume there.
        restore_flags : bool
            Put back the flags the measurement set had when the step the run starts at (``from_step``, else
            the first step not done yet) ran before (:mod:`vlbipy.flag_snapshots`). Without it a re-run
            flags on top of what the previous run's later steps flagged.
        """
        if scratch:
            logger.info("[{}] --scratch: discarding all recorded progress", self.project_code)
            ms = self._ms_for_snapshots()
            if ms is not None:
                from . import flag_snapshots
                dropped = flag_snapshots.forget_all(ms)
                if dropped:
                    logger.info("[{}] dropped {} flag snapshot(s) of the previous run", self.project_code,
                                len(dropped))
            if self._ms_on_disk() is not None:
                self._drop_stale_step_versions(self._ms_on_disk(), 0)
            self._state.reset()
            self.set_gaintables([])
            self._snr_surveys.clear()
            self.clear_cal_selection()
            self.clear_source_roles()
            self.clear_run_warnings()
            self._scratch = True
            return
        if from_step:
            if from_step not in STEP_ORDER:
                hint = ""
                if from_step.startswith(PER_SOURCE_STEP_PREFIXES) or from_step in PER_SOURCE_STEPS:
                    # Every --from-step re-runs all of them; the self-calibrations run after ai_flag_distribution.
                    hint = (f"; {from_step!r} is a per-source step, which any --from-step re-runs with all the "
                            f"others: --from-step flag_smart_target redoes the least, and --from-step "
                            f"ai_flag_distribution --restore-flags also takes the flags back to before the "
                            f"self-calibration")
                raise StepError(from_step, f"unknown step {from_step!r}{hint}; known steps: "
                                f"{', '.join(STEP_ORDER)}")
            logger.info("[{}] resuming from {}", self.project_code, from_step)
            self._state.invalidate_downstream(from_step, STEP_ORDER)
            # The tables those steps produced are about to be re-derived: keeping them
            # in the chain would apply the stale solution alongside its replacement.
            # Redoing the survey or the first instrumental solve means deciding again which
            # antennas and scans it uses; a cached choice would make the new survey pointless.
            if STEP_ORDER.index(from_step) <= STEP_ORDER.index("initial_calibration"):
                self.clear_cal_selection()
            # The per-source steps after the split (self-calibration, joint models, images, the epoch products) are
            # not in STEP_ORDER but derive from every step in it: they are forgotten as well, and their tables leave
            # the chain - a resumed calibration step would otherwise solve on top of the old self-calibration.
            later = [name for name in self._state.completed()
                     if name.startswith(PER_SOURCE_STEP_PREFIXES) or name in PER_SOURCE_STEPS]
            for name in later:
                self._state.invalidate_downstream(name, STEP_ORDER)
            later += [t.step for t in self.gaintables if t.step.startswith(PER_SOURCE_STEP_PREFIXES)]
            stale = self.drop_gaintables(STEP_ORDER[STEP_ORDER.index(from_step):] + later)
            if stale:
                logger.info("[{}] dropped from the calibration chain: {}",
                            self.project_code, ", ".join(stale))
            self._forget_warnings_from(from_step)
        if from_step:
            ms = self._ms_on_disk()
            if ms is not None:
                self._drop_stale_step_versions(ms, STEP_ORDER.index(from_step))
        if restore_flags:
            self.restore_step_flags(from_step or next((name for name in STEP_ORDER
                                                       if self._state.status(name) != "done"), ""))
        elif from_step:
            self._warn_flags_kept(from_step)

    def _ms_for_snapshots(self) -> Optional[Path]:
        """The measurement set whose flags are snapshotted, or None (no on-disk data, snapshots disabled)."""
        if not self.config.get("flagging", {}).get("snapshots", True):
            return None
        return self._ms_on_disk()

    def _ms_on_disk(self) -> Optional[Path]:
        """The measurement set of this observation when it is on disk, else None."""
        if not self._backend.requires_data_files or not hasattr(self._backend, "ms_path"):
            return None
        try:
            ms = Path(self._backend.ms_path(self.project_code))
        except Exception:  # noqa: BLE001 - a backend without a measurement set yet
            return None
        return ms if ms.is_dir() else None

    def _drop_stale_step_versions(self, ms: Path, first: int) -> None:
        """Delete the ``before_<step>`` flag versions of the steps from ``STEP_ORDER[first]`` on.

        A step that undoes its own previous flags when it runs again (the AI distribution flagging, and the
        model pass after it, restore ``before_ai_flag_distribution``) is right on a plain resume, but once an
        earlier step has run again that version holds the *previous run's* flags: restoring it threw away every
        flag of the new run up to that step (RM015, 2026-11-12).
        """
        from .solvers import flagmanager
        stale = {f"before_{name}" for name in STEP_ORDER[first:]}
        for name, _ in flagmanager.list_versions(ms):
            if name in stale:
                flagmanager.delete_version(ms, name)
                logger.info("[{}] dropped flag version {!r}: it holds the previous run's flags", self.project_code,
                            name)

    def _snapshot_flags(self, step: str) -> None:
        """Keep the flags as ``step`` finds them (:attr:`StepState.on_start`): only the steps of
        :data:`STEP_ORDER` after the import, whose flags a ``--from-step`` re-run may want back."""
        if step not in STEP_ORDER or step == "import_data":
            return
        ms = self._ms_for_snapshots()
        if ms is not None:
            from . import flag_snapshots
            flag_snapshots.snapshot(ms, step)

    def restore_step_flags(self, step: str) -> Optional[str]:
        """Put back the flags the measurement set had at the start of ``step``; returns the version restored.

        Later snapshots are forgotten (that part of the run is redone). Raises :class:`StepError` when nothing
        can be restored, rather than re-running on flags that are not what was asked for.
        """
        if not step:
            logger.info("[{}] --restore-flags: every step is done; nothing to restore", self.project_code)
            return None
        if step == "import_data":
            # The import step resets the data itself (as-imported flags) when it re-runs.
            return None
        ms = self._ms_for_snapshots()
        if ms is None:
            logger.info("[{}] --restore-flags: no measurement set on disk; nothing to restore", self.project_code)
            return None
        from . import flag_snapshots
        from .backends.casa import IMPORT_FLAG_VERSION
        version, taken_at = flag_snapshots.version_for(ms, step, STEP_ORDER)
        if version is None:
            raise StepError(step, f"--restore-flags: {ms.name} has no flag snapshot before {step} nor as-imported "
                                  "flags; re-run with --scratch, or without --restore-flags to keep the current flags")
        if version == IMPORT_FLAG_VERSION and STEP_ORDER.index(step) > STEP_ORDER.index("flag_apriori"):
            raise StepError(step, f"--restore-flags: no flag snapshot at or before {step} (the run that made "
                                  "them predates the snapshots); only the as-imported flags exist. Use --from-step "
                                  "flag_apriori --restore-flags, or restore a version by hand (CASA flagmanager)")
        if taken_at != step:
            logger.warning("[{}] --restore-flags: no snapshot at {}; restoring the one of {}, the closest step "
                           "before it", self.project_code, step, taken_at)
        from .solvers import flagmanager
        before = flagmanager.list_versions(ms)
        flagmanager.restore_version(ms, version)
        dropped = flag_snapshots.forget_after(ms, step, STEP_ORDER)
        logger.info("[{}] --restore-flags: flags of {} restored from version {!r} ({} later snapshot(s) "
                    "dropped of {})", self.project_code, step, version, len(dropped), len(before))
        return version

    def _warn_flags_kept(self, from_step: str) -> None:
        """Say that a ``--from-step`` re-run keeps the flags later steps added, when they differ."""
        ms = self._ms_for_snapshots()
        if ms is None or from_step == "import_data":
            return
        from . import flag_snapshots
        version, taken_at = flag_snapshots.version_for(ms, from_step, STEP_ORDER)
        if version and version.startswith(flag_snapshots.PREFIX) and taken_at == from_step:
            logger.warning("[{}] --from-step {} keeps the flags of the previous run's later steps; add "
                           "--restore-flags to start from the flags {} had (version {!r})",
                           self.project_code, from_step, from_step, version)

    @property
    def scratch(self) -> bool:
        """Whether this run was started with ``--scratch``."""
        return getattr(self, "_scratch", False)

    # -- actions --
    def listobs(self, listfile=None) -> dict:
        """Return a scan/field listing of the imported data (backend listobs).

        Parameters
        ----------
        listfile : str, optional
            Also write the listing to this file (backend-dependent default).
        """
        return self._backend.data.listobs(self.project_code, listfile=listfile)

    def summary(self) -> str:
        """Return a human-readable multi-line summary of the observation."""
        lines = [f"Observation {self.project_code} ({self.observatory}, backend={self._backend.kind})"]
        if self._metadata:
            m = self._metadata
            duration_h = (m.time_range[1] - m.time_range[0]) / 3600.0
            if m.obs_date:
                lines.append(f"  observed: {m.obs_date.isoformat()} ({duration_h:.1f} h)")
            ant_marks = [a.name if a.observed else f"[{a.name}]" for a in m.antennas.values()]
            lines.append(f"  antennas ({m.n_antennas}, [] = no data): {', '.join(ant_marks)}")
            lines.append(f"  scans: {m.n_scans}; freq: {m.freq_setup.freq_ghz:.3f} GHz, "
                         f"BW {m.freq_setup.bandwidth_mhz:.0f} MHz "
                         f"({m.freq_setup.n_subbands} x {m.freq_setup.n_channels} ch)")
            if m.source_names:
                lines.append(f"  sources in data: {', '.join(m.source_names)}")
        else:
            lines.append("  (metadata not loaded; run import_data())")
        lines.append(f"  targets: {', '.join(s.name for s in self.sources.targets) or 'none'}")
        lines.append(f"  phase cals: {', '.join(s.name for s in self.sources.phase_calibrators) or 'none'}")
        lines.append(f"  fringe finders: {', '.join(s.name for s in self.sources.fringe_finders) or 'none'}")
        lines.append(f"  refant: {self.refant}")
        return "\n".join(lines)

    def report(self) -> dict:
        """Return a machine-readable report dict (no file is written in dummy mode)."""
        m = self._metadata
        rep = {
            "project": self.project_code,
            "observatory": self.observatory,
            "backend": self._backend.kind,
            "n_antennas": m.n_antennas if m else 0,
            "n_scans": m.n_scans if m else 0,
            "sources": {
                "targets": [s.name for s in self.sources.targets],
                "phase_calibrators": [s.name for s in self.sources.phase_calibrators],
                "fringe_finders": [s.name for s in self.sources.fringe_finders],
                "check_sources": [s.name for s in self.sources.check_sources],
            },
            "gaintables": [t.cal_type for t in self.gaintables],
            "flagging": self.flag_statistics,
            "steps": self._state.as_dict(),
            "warnings": warnings.summary(),
        }
        if self._backend.requires_data_files:
            # Before the dashboard: its general comments (and summary.md) list these warnings.
            self.persist_run_warnings()
            try:
                from .dashboard import build_dashboard
                rep["dashboard"] = str(build_dashboard(self))
            except Exception as exc:  # noqa: BLE001 - the report must never abort the run
                warnings.warn(f"{self.project_code}: dashboard failed: {exc}")
            rep["notebook"] = self.notebook()
        logger.info("report: {} ({} step(s), {} gaintable(s))", self.project_code,
                    len(rep["steps"]), len(rep["gaintables"]))
        return rep

    def notebook(self, path: Optional[str] = None, embed: bool = True) -> str:
        """Write the interactive reduction notebook (``<work_dir>/<code>.ipynb``); "" when unavailable.

        ``embed=True`` stores the plots in the notebook (self-contained); ``False`` links them by relative path.
        """
        if not self._backend.requires_data_files:
            return ""
        try:
            from .notebook import write_notebook
            return str(write_notebook(self, path, embed=embed))
        except Exception as exc:  # noqa: BLE001 - nbformat missing or a render problem must not abort a run
            warnings.warn(f"{self.project_code}: notebook not written ({exc})")
            return ""

    def reset(self) -> None:
        """Clear step state, calibration tables, and loaded metadata."""
        self._state.reset()
        self.set_gaintables([])
        self._metadata = None
        self.flag_statistics = {}
        logger.info("reset observation {}", self.project_code)

    def __repr__(self) -> str:
        return f"Observation({self.project_code!r}, {self.observatory}, backend={self._backend.kind})"
