"""What a pipeline run did and is doing, read from its working directory (for :mod:`vlbipy.tui`).

:class:`RunView` follows the events :mod:`vlbipy.live` writes and the files the pipeline leaves in the working
directory (``.metadata.json``, ``.project.json``, ``.source_roles.json``, ``.flag_statistics.json``,
``.phase_centres.json``, ``.pipeline_state.json``, ``.run_warnings.json``), re-reading each only when it changed.
It knows nothing of the display: :mod:`vlbipy.tui` draws it, and the tests check it without a terminal.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .live import LIVE_FILENAME
from .observation import STEP_ORDER

#: (title, what it does) of every pipeline step, for someone new to VLBI reductions.
STEP_INFO: dict[str, tuple[str, str]] = {
    "import_data": ("Import", "Reads the correlator output (FITS-IDI, from the archive if needed) into a measurement "
                    "set and inspects it."),
    "ai_prediagnostic": ("Pre-diagnosis", "Looks at the raw data of every antenna for problems (no fringes, a dead "
                         "receiver, a drifting gain) before calibrating."),
    "a_priori": ("A-priori amplitudes", "System temperatures and gain curves turn the correlation coefficients into "
                 "flux densities (Jy)."),
    "flag_apriori": ("Observatory flags", "The flags the stations and the correlator logged: antennas off source, "
                     "slewing, recording losses."),
    "flag_from_file": ("Flags from a file", "A flag file given for the project, when there is one."),
    "flag_autocorr": ("Autocorrelations", "Flags the autocorrelations: they are not used for imaging."),
    "flag_tsys_excess": ("High system temperature", "Flags the targets of an antenna while its system temperature is "
                         "far above its usual level."),
    "plot_raw": ("Raw-data plots", "Diagnostic plots of the uncalibrated data: amplitude and phase against time and "
                 "frequency."),
    "flag_quack": ("Scan starts", "Flags the first seconds of every scan, while the antennas settle on the source."),
    "flag_tfcrop": ("Interference (RFI)", "Finds radio interference in time and frequency on the calibrators."),
    "flag_smart_precal": ("Outliers, raw data", "Flags what departs from the rest of its antenna, before calibrating."),
    "flag_weak_polarization": ("Silent receivers", "Flags a polarization of an antenna that shows no signal while the "
                               "other one does."),
    "scan_snr": ("Fringe detections", "The fringe signal-to-noise of every calibrator scan and antenna: it picks the "
                 "scans and the reference antenna."),
    "initial_calibration": ("Instrumental delays", "The delay of every subband, solved on a bright calibrator scan."),
    "fringefit": ("Fringe fit", "Delays, rates and phases against time on all calibrators, across the whole band."),
    "bandpass": ("Bandpass", "The amplitude and phase response across every subband."),
    "initial_calibration_sbd2": ("Instrumental delays, again", "The subband delays solved again with the bandpass "
                                 "applied."),
    "fringefit_mbd2": ("Fringe fit, again", "The fringe fit with the improved instrumental calibration."),
    "flag_edges": ("Subband edges", "Flags the channels at the edges of every subband, where the bandpass drops."),
    "apply": ("Apply calibration", "Applies the calibration tables to every source (CORRECTED_DATA)."),
    "flag_aoflagger": ("AOFlagger", "Interference in the calibrated calibrators, found by AOFlagger."),
    "flag_outliers": ("Outliers, calibrated", "Flags points that break the smoothness of their baseline."),
    "flag_smart_phasecal": ("Outliers, phase calibrators", "Antenna-based outlier flagging of the calibrated phase "
                            "calibrators."),
    "second_pass": ("Calibration, second pass", "The instrumental and fringe calibration solved again on the cleaner "
                    "data."),
    "scalar_bandpass": ("Subband levels", "One amplitude gain per antenna and subband, to level the subbands."),
    "reweight": ("Data weights", "The visibility weights, recomputed from the measured noise."),
    "flag_outliers_reweighted": ("Outliers, new weights", "Outlier flagging again, with the new weights."),
    "flag_smart_phasecal_reweighted": ("Outliers, phase cal., new weights", "Antenna-based outlier flagging again, "
                                       "with the new weights."),
    "third_pass": ("Calibration, third pass", "The last solve of the instrumental and fringe calibration."),
    "flag_edges_final": ("Subband edges, final", "The subband edges again, measured on the final bandpass."),
    "emerlin_scale": ("e-MERLIN flux scale", "The e-MERLIN amplitudes set against a flux calibrator model."),
    "ai_flag_distribution": ("Noise outliers", "Flags what departs from the noise distribution of the calibrated "
                             "data."),
    "flag_smart_target": ("Outliers, targets", "Antenna-based outlier flagging of the calibrated targets."),
    "split": ("Split per source", "Every source's calibrated data in a measurement set of its own, averaged in "
              "frequency (calibrated_data/)."),
    "model_pass": ("Calibration with models", "The calibration solved again with the calibrators' structure instead "
                   "of point sources."),
    "flag_phaseref_gaps": ("Phase-referencing gaps", "Flags target scans with no usable phase-calibrator scan next to "
                           "them."),
    "ampcal": ("Amplitude corrections", "The amplitude corrections the calibrators agree on, given to the targets."),
    "epoch_products": ("Epoch products", "The products of every epoch of a multi-epoch campaign."),
    "final_plots": ("Final plots", "Plots of the final data and images, for the overview page."),
}

#: Steps run once per source: prefix -> (title, what it does).
SOURCE_STEP_INFO: dict[str, tuple[str, str]] = {
    "selfcal_": ("Self-calibration", "Images the calibrator and solves the antenna gains against its model, phases "
                 "first and amplitudes after; its targets get the gains."),
    "checkcal_": ("Check source", "Self-calibrates the check source to refine the phases given to the targets."),
    "targetcal_": ("Target self-calibration", "Self-calibrates, on itself, a target bright enough on its long "
                   "baselines, on itself."),
    "joint_": ("Joint self-calibration", "Self-calibrates the source together with its other epochs."),
    "clean_": ("Imaging", "Model-fits and images the source at every weighting; the FITS images go to images/."),
}

#: The sections of the step cards: title and the steps (or per-source prefixes) in it.
SECTIONS: list[tuple[str, tuple[str, ...]]] = [
    ("Import and first look", ("import_data", "ai_prediagnostic", "plot_raw")),
    ("A-priori calibration and flagging", ("a_priori", "flag_apriori", "flag_from_file", "flag_autocorr",
                                           "flag_tsys_excess", "flag_quack", "flag_tfcrop", "flag_smart_precal",
                                           "flag_weak_polarization")),
    ("Delays, rates and bandpass", ("scan_snr", "initial_calibration", "fringefit", "bandpass",
                                    "initial_calibration_sbd2", "fringefit_mbd2", "flag_edges")),
    ("Apply, flag and calibrate again", ("apply", "flag_aoflagger", "flag_outliers", "flag_smart_phasecal",
                                         "second_pass", "scalar_bandpass", "reweight", "flag_outliers_reweighted",
                                         "flag_smart_phasecal_reweighted", "third_pass", "flag_edges_final",
                                         "emerlin_scale", "ai_flag_distribution", "flag_smart_target")),
    ("Per-source data", ("split", "flag_phaseref_gaps", "model_pass")),
    ("Self-calibration and imaging", ("selfcal_", "checkcal_", "targetcal_", "joint_", "ampcal", "clean_")),
    ("Final products", ("epoch_products", "final_plots")),
]

#: Placeholder cards of the per-source stages, until the run reaches them.
PLACEHOLDERS: dict[str, tuple[str, str]] = {
    "selfcal_": ("Self-calibration", "Every calibrator is imaged and self-calibrated: one card per calibrator will "
                 "appear here."),
    "clean_": ("Imaging", "Every source is imaged: one card per source will appear here."),
}

#: Role names of ``.source_roles.json`` and the configuration, as shown.
ROLE_NAMES = {"fringefinder": "fringe finder", "fringe_finders": "fringe finder", "phasecal": "phase calibrator",
              "phase_calibrators": "phase calibrator", "target": "target", "targets": "target",
              "check": "check source", "check_sources": "check source", "checksource": "check source",
              "polcal": "polarization calibrator", "polarization_calibrators": "polarization calibrator",
              "fluxcal": "flux calibrator"}
ROLE_ORDER = ["fringe finder", "flux calibrator", "polarization calibrator", "phase calibrator", "check source",
              "target"]

#: Observing bands: (upper frequency in GHz, name).
BANDS = [(0.2, "VHF"), (0.5, "P"), (1.0, "UHF"), (2.0, "L"), (4.0, "S"), (8.0, "C"), (12.0, "X"), (18.0, "Ku"),
         (26.5, "K"), (40.0, "Ka"), (50.0, "Q"), (116.0, "W"), (1e9, "mm")]

#: A step is shown as one of these.
PENDING, RUNNING, DONE, EARLIER, FAILED, NOT_NEEDED, NOT_RUN = (
    "pending", "running", "done", "earlier", "failed", "not needed", "not run")

#: Fraction of an antenna's data flagged from which it is shown as without signal (as on the dashboard).
NO_SIGNAL_FRACTION = 0.999

_CASA_EPOCH = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc)


def step_info(step: str) -> tuple[str, str]:
    """``(title, description)`` of a step; a per-source step is titled with its source."""
    if step in STEP_INFO:
        return STEP_INFO[step]
    for prefix, (title, text) in SOURCE_STEP_INFO.items():
        if step.startswith(prefix):
            return f"{title} · {step[len(prefix):]}", text
    return step.replace("_", " ").capitalize(), ""


def section_of(step: str) -> int:
    """Index in :data:`SECTIONS` of a step (the last section for one it does not know)."""
    for index, (_, members) in enumerate(SECTIONS):
        for member in members:
            if step == member or (member.endswith("_") and step.startswith(member)):
                return index
    return len(SECTIONS) - 1


def band_of(freq_hz: float) -> str:
    """The band name of a frequency (``"L"``)."""
    ghz = freq_hz / 1e9
    return next(name for top, name in BANDS if ghz < top)


def format_seconds(seconds: Optional[float]) -> str:
    """``"45 s"``, ``"3 min 12 s"``, ``"2 h 05 min"``."""
    if seconds is None:
        return ""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def format_size(n_bytes: float) -> str:
    """``"1.2 GB"``."""
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n_bytes < 1000 or unit == "TB":
            return f"{n_bytes:.0f} {unit}" if unit == "B" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1000
    return ""


def path_size(path: Path) -> int:
    """Bytes in a file, or in every file under a directory (a measurement set)."""
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


@dataclass
class StepView:
    """One card: a pipeline step and what is known of it."""

    name: str
    status: str = PENDING
    runs: int = 0                                    # times it started in this run (apply runs after every solve)
    started: Optional[float] = None                  # Unix time of its last start
    seconds: Optional[float] = None
    error: str = ""
    activity: str = ""                               # its latest log line
    warnings: list[str] = field(default_factory=list)
    progress: dict[str, dict] = field(default_factory=dict)      # bar id -> description, done, total, unit
    placeholder: bool = False

    @property
    def title(self) -> str:
        return (PLACEHOLDERS[self.name][0] if self.placeholder else step_info(self.name)[0])

    @property
    def description(self) -> str:
        return (PLACEHOLDERS[self.name][1] if self.placeholder else step_info(self.name)[1])

    def signature(self) -> tuple:
        """Changes whenever the card must be drawn again."""
        bars = tuple((k, round(v.get("done") or 0, 1), v.get("total"), v.get("description"))
                     for k, v in self.progress.items())
        return (self.status, self.runs, self.seconds, self.error, self.activity, len(self.warnings), bars,
                int(time.time()) if self.status == RUNNING else 0)


class _JsonFile:
    """A JSON file of the working directory, read again only when it changed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stamp: Optional[tuple] = None
        self.data = None

    def load(self) -> bool:
        """Read it if it changed; True when it did."""
        try:
            stat = self.path.stat()
        except OSError:
            changed, self.stamp, self.data = self.stamp is not None, None, None
            return changed
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self.stamp:
            return False
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return False                         # being written: next time
        self.stamp = stamp
        return True


class ProjectView:
    """One project of a run: its steps, its metadata and its products."""

    def __init__(self, code: str, work_dir: Optional[Path] = None) -> None:
        self.code = code
        self.work_dir = Path(work_dir) if work_dir else None
        self.steps: dict[str, StepView] = {}
        self.pid: Optional[int] = None
        self.started: Optional[float] = None
        self.ended: Optional[float] = None
        self.exit_code: Optional[int] = None
        self.argv: list[str] = []
        self.last_message = ""
        self.n_warnings = 0
        self.live = False                            # events seen for this run
        self._latest = ""                            # the step that started last (for a warning raised between steps)
        self._files: dict[str, _JsonFile] = {}
        self._reset_steps()

    # -- steps --
    def _reset_steps(self) -> None:
        self.steps = {name: StepView(name) for name in STEP_ORDER}
        for prefix in PLACEHOLDERS:
            self.steps[prefix] = StepView(prefix, placeholder=True)
        for name in ("ampcal", "final_plots"):
            self.steps[name] = StepView(name)

    def step(self, name: str) -> StepView:
        if name not in self.steps:
            self.steps[name] = StepView(name)
        return self.steps[name]

    def apply(self, event: dict) -> None:
        """Take one event of :mod:`vlbipy.live`."""
        ev, t = event.get("ev"), float(event.get("t") or time.time())
        name = event.get("step") or ""
        if ev == "run_start":
            self._reset_steps()
            self.live, self.started, self.ended, self.exit_code = True, t, None, None
            self.pid, self.argv = event.get("pid"), list(event.get("argv") or [])
            self.last_message, self.n_warnings, self._latest = "", 0, ""
            if event.get("work_dir") and self.work_dir is None:
                self.work_dir = Path(event["work_dir"])
        elif ev == "step_start" and name:
            step = self.step(name)
            step.status, step.started, step.error = RUNNING, t, ""
            step.runs += 1
            self._latest = name
            step.activity = ""
        elif ev == "step_skip" and name:
            step = self.step(name)
            if step.status == PENDING:
                step.status = EARLIER
        elif ev == "step_done" and name:
            step = self.step(name)
            step.status, step.progress = DONE, {}
            step.seconds = event.get("seconds") if event.get("seconds") is not None else (
                t - step.started if step.started else None)
        elif ev == "step_failed" and name:
            step = self.step(name)
            step.status, step.error, step.progress = FAILED, str(event.get("error") or ""), {}
            step.seconds = event.get("seconds")
        elif ev == "progress" and name in self.steps:
            self.steps[name].progress[event.get("id", "")] = {k: event.get(k) for k in
                                                              ("description", "done", "total", "unit")}
        elif ev == "progress_end" and name in self.steps:
            self.steps[name].progress.pop(event.get("id", ""), None)
        elif ev == "log":
            message, level = str(event.get("message") or ""), event.get("level", "INFO")
            step = self.steps.get(name or self._latest)
            if level in ("WARNING", "ERROR", "CRITICAL"):
                self.n_warnings += 1
                if step is not None and message not in step.warnings:
                    step.warnings.append(message)
            else:
                self.last_message = message
                if step is not None:
                    step.activity = message
        elif ev == "run_end":
            self.ended, self.exit_code = t, event.get("exit_code")
            for step in self.steps.values():
                if step.status == RUNNING:
                    step.status = DONE if self.exit_code == 0 else FAILED

    def settle(self) -> None:
        """Statuses that follow from the files and from the order of the steps."""
        state = self._json(".pipeline_state.json") or {}
        steps = state.get("steps", state) if isinstance(state, dict) else {}
        for name, record in steps.items():
            if not isinstance(record, dict) or name in ("version",):
                continue
            step = self.step(name)
            if record.get("status") == "done" and (step.status in (PENDING, NOT_NEEDED) or
                                                   (step.status == EARLIER and step.seconds is None)):
                # Done before this run, or, looking back at a run without its events, done in it.
                step.status, step.seconds = (EARLIER if self.live else DONE), record.get("seconds")
            elif step.status == PENDING and record.get("status") == "failed" and not self.live:
                step.status, step.error = FAILED, str(record.get("error") or "")
        for message, record in (self._json(".run_warnings.json") or {}).items():
            if isinstance(record, dict) and record.get("step") in self.steps:
                step = self.steps[record["step"]]
                if message not in step.warnings:
                    step.warnings.append(message)
        # A step of STEP_ORDER still pending while a later one has started did not apply to this project.
        reached = [i for i, name in enumerate(STEP_ORDER) if self.steps[name].status not in (PENDING, NOT_NEEDED)]
        furthest = max(reached) if reached else -1
        for i, name in enumerate(STEP_ORDER):
            step = self.steps[name]
            if step.status == PENDING and (i < furthest or self.finished):
                step.status = NOT_NEEDED if (i < furthest or self.exit_code == 0) else NOT_RUN
        for prefix in PLACEHOLDERS:
            real = [n for n in self.steps if n.startswith(prefix) and n != prefix]
            holder = self.steps[prefix]
            holder.status = NOT_NEEDED if real or (self.finished and self.exit_code == 0) else (
                NOT_RUN if self.finished else PENDING)
        for name, step in self.steps.items():
            if step.status == PENDING and not step.placeholder and self.finished:
                step.status = NOT_NEEDED if self.exit_code == 0 else NOT_RUN

    @property
    def finished(self) -> bool:
        """The run ended (or its process is gone)."""
        if self.ended is not None:
            return True
        if self.live and self.pid and not _alive(self.pid):
            return True
        return not self.live and self.work_dir is not None and (self.work_dir / ".pipeline_state.json").exists()

    @property
    def status(self) -> str:
        """``running``, ``finished``, ``failed``, ``stopped`` (process gone without an end) or ``unknown``."""
        if not self.live:
            return "finished" if self.finished else "waiting"
        if self.ended is None:
            return "stopped" if self.pid and not _alive(self.pid) else "running"
        return "finished" if self.exit_code == 0 else ("interrupted" if self.exit_code == 130 else "failed")

    def running_steps(self) -> list[StepView]:
        return [s for s in self.steps.values() if s.status == RUNNING]

    def ordered_steps(self) -> list[tuple[int, StepView]]:
        """Every card with its section, in pipeline order (per-source steps in the order they started)."""
        order = {name: i for i, name in enumerate(STEP_ORDER)}
        cards = [(section_of(name), step) for name, step in self.steps.items()]
        return sorted(cards, key=lambda c: (c[0], order.get(c[1].name, 1000),
                                            0 if c[1].placeholder else 1, c[1].started or 1e18))

    # -- the working directory --
    def _json(self, name: str):
        if self.work_dir is None:
            return None
        handle = self._files.get(name)
        if handle is None:
            handle = self._files[name] = _JsonFile(self.work_dir / name)
        handle.load()
        return handle.data

    def info(self) -> dict:
        """What the info column shows; keys are missing until the run has written what they come from."""
        out: dict = {"code": self.code.upper()}
        project = self._json(".project.json") or {}
        config = project.get("config", {}) if isinstance(project, dict) else {}
        out["network"] = (config.get("global") or {}).get("observatory") or ""
        meta = self._json(".metadata.json")
        if not meta:
            out["sources"] = self._sources(config, {}, {})
            return out
        out["date"] = meta.get("obs_date", "")
        span = meta.get("time_range") or []
        if len(span) == 2:
            start, end = (_CASA_EPOCH + dt.timedelta(seconds=float(s)) for s in span)
            out["time"] = f"{start:%H:%M}–{end:%H:%M} UTC"
            out["hours"] = (float(span[1]) - float(span[0])) / 3600
        freq = meta.get("freq_setup") or {}
        if freq.get("ref_freq"):
            out["band"] = band_of(freq["ref_freq"])
            out["freq_ghz"] = freq["ref_freq"] / 1e9
            out["wavelength_cm"] = 29.9792458 / out["freq_ghz"]
        n_sub = int(freq.get("n_subbands") or 0)
        out["n_subbands"] = n_sub
        if freq.get("total_bandwidth"):
            out["bandwidth_mhz"] = freq["total_bandwidth"] / 1e6
            hands = {c for pol in freq.get("polarizations") or [] for c in str(pol)} or {"R"}
            out["n_pol"] = min(len(hands), 2)
            # Nyquist sampling, 2 bits a sample (every VLBI network records 2-bit data).
            out["bitrate_mbps"] = freq["total_bandwidth"] * 2 * out["n_pol"] * 2 / 1e6
        if freq.get("n_channels"):
            out["n_channels"] = int(freq["n_channels"])
        scans = meta.get("scans") or []
        per_source: dict[str, int] = {}
        for scan in scans:
            per_source[scan.get("source", "")] = per_source.get(scan.get("source", ""), 0) + 1
        roles = self._json(".source_roles.json") or {}
        out["sources"] = self._sources(config, roles.get("roles", {}) if isinstance(roles, dict) else {},
                                       per_source, meta.get("source_names") or [])
        flags = self._json(".flag_statistics.json") or {}
        per_antenna = flags.get("antenna", {}) if isinstance(flags, dict) else {}
        if isinstance(flags, dict) and flags.get("fraction") is not None:
            out["flagged"] = flags["fraction"]
        antennas = []
        for name, ant in (meta.get("antennas") or {}).items():
            fraction = (per_antenna.get(name) or {}).get("fraction")
            observed = bool(ant.get("observed", True)) and bool(ant.get("subbands", [0]))
            status = "ok" if observed else "no data"
            if observed and fraction is not None and fraction >= NO_SIGNAL_FRACTION:
                status = "no signal"
            antennas.append({"name": name, "subbands": list(ant.get("subbands") or []), "status": status,
                             "flagged": fraction, "scans": ant.get("n_scans")})
        out["antennas"] = antennas
        centres = self._json(".phase_centres.json")
        if isinstance(centres, dict) and centres:
            out["phase_centres"] = [{"name": n, "reference": c.get("reference", ""),
                                     "separation_arcsec": c.get("separation_arcsec")}
                                    for n, c in centres.items() if isinstance(c, dict)]
        return out

    @staticmethod
    def _sources(config: dict, roles: dict, scans: dict, names: Optional[list] = None) -> list[dict]:
        role_of = {name: ROLE_NAMES.get(role, role) for name, role in roles.items()}
        for key, members in (config.get("sources") or {}).items():
            for name in members or []:
                role_of.setdefault(name, ROLE_NAMES.get(key, key))
        listed = list(dict.fromkeys(list(names or []) + list(role_of)))
        rows = [{"name": n, "role": role_of.get(n, ""), "scans": scans.get(n)} for n in listed]
        rank = {role: i for i, role in enumerate(ROLE_ORDER)}
        return sorted(rows, key=lambda r: (rank.get(r["role"], len(rank)), r["name"]))

    def products(self) -> list[tuple[str, list[Path], str]]:
        """``(what, paths, note)`` of the files a run leaves for its user, the ones that exist."""
        work = self.work_dir
        if work is None or not work.is_dir():
            return []
        code = self.code.lower()
        out: list[tuple[str, list[Path], str]] = []
        if (work / "html" / "index.html").is_file():
            out.append(("Overview, to open in a browser", [work / "html" / "index.html"], ""))
        for notebook in sorted(work.glob("*.ipynb")):
            out.append(("Notebook, for a manual inspection", [notebook], f"jupyter lab {notebook.name}"))
        sets = sorted(list(work.glob(f"{code}*.mms")) + list(work.glob(f"{code}*.ms")))
        if sets:
            out.append(("Calibrated data, every source" + (" and phase centre" if len(sets) > 1 else ""), sets,
                        format_size(sum(path_size(p) for p in sets))))
        calibrated = work / "calibrated_data"
        for suffix, what in ((".uvfits", "UVFITS"), (".ms", "measurement sets")):
            files = sorted(calibrated.glob("*" + suffix)) if calibrated.is_dir() else []
            if files:
                out.append((f"Calibrated per source, {what}", files, format_size(sum(path_size(p) for p in files))))
        images = sorted((work / "images").glob("*.fits")) if (work / "images").is_dir() else []
        if images:
            out.append(("Images, FITS", images, f"{len(images)} images"))
        if (work / "summary.md").is_file():
            out.append(("Summary of the run", [work / "summary.md"], ""))
        return out


def _alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError, ValueError):
        return True
    return True


class RunView:
    """The projects of a run, kept up to date by :meth:`poll`.

    ``work_dirs``: working directories to follow (their ``.vlbipy_live.jsonl``); ``events``: one more events file,
    with every project of the run (``$VLBIPY_LIVE_FILE`` of ``vlbipy pipeline --tui``).
    """

    def __init__(self, work_dirs: Optional[list] = None, events: Optional[Path] = None) -> None:
        self.projects: dict[str, ProjectView] = {}
        self._sources: list[list] = []                    # [path, offset, inode]
        for work_dir in work_dirs or []:
            work_dir = Path(work_dir)
            code = self._code_of(work_dir)
            self.projects[code] = ProjectView(code, work_dir)
            self._sources.append([work_dir / LIVE_FILENAME, 0, None])
        if events is not None:
            self._sources.append([Path(events), 0, None])

    @staticmethod
    def _code_of(work_dir: Path) -> str:
        try:
            state = json.loads((work_dir / ".metadata.json").read_text())
            return str(state.get("project_code") or work_dir.name)
        except (OSError, ValueError):
            return work_dir.name

    def poll(self) -> bool:
        """Read what is new; True when anything was."""
        new = False
        for source in self._sources:
            path, offset, inode = source
            try:
                stat = path.stat()
            except OSError:
                continue
            if inode is not None and (stat.st_ino != inode or stat.st_size < offset):
                offset = 0                                 # a new run rewrote it
            source[2] = stat.st_ino
            if stat.st_size == offset:
                continue
            with open(path, encoding="utf-8") as handle:
                handle.seek(offset)
                chunk = handle.read()
            complete = chunk.rfind("\n") + 1
            source[1] = offset + len(chunk[:complete].encode("utf-8"))
            for line in chunk[:complete].splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                self._apply(event)
                new = True
        for project in self.projects.values():
            project.settle()
        return new

    def _apply(self, event: dict) -> None:
        code = str(event.get("project") or "")
        if not code:
            for project in self.projects.values():
                project.apply(event)
            return
        project = self.projects.get(code)
        if project is None:
            work_dir = event.get("work_dir")
            project = self.projects[code] = ProjectView(code, Path(work_dir) if work_dir else None)
        project.apply(event)

    @property
    def finished(self) -> bool:
        return bool(self.projects) and all(p.finished for p in self.projects.values())
