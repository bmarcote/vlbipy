"""Phase referencing: which sources the phases are solved on, in which order, and how they reach the others.

The settings live in ``[phase_referencing]``, next to the optional target -> calibrator map (its other keys)::

    [phase_referencing]
    inverse = false          # solve on the target(s), transfer to the phase calibrators
    strategy = "auto"        # "auto" | "sequential" | "interpolate" | "time"
    brightness_ratio = 3.0   # "auto": sequential when the brightest reference is this many times brighter
    order = []               # "sequential": solve order (default: brightest first)
    max_extrapolation = 1.0  # "interpolate": furthest beyond either reference, in units of their separation
    max_gap = 600.0          # "interpolate": furthest a reference is carried in time to meet the other one
    rates = "connect"        # "connect" | "extrapolate": how the fringe rates reach the receivers
    differential_window = 1200.0  # "interpolate" + "connect": smoothing of the phase difference of the references [s]
    max_separation = 10.0    # targets and check sources further than this [deg] from every reference take nothing

The *reference sources* are the ones the phases are solved on and transferred from: the phase calibrators,
or, with ``inverse``, the targets (inverse phase referencing, for a target bright enough to self-calibrate).
Only the calibration roles swap: "target" still names the source of interest in every product and report.
The *receivers* are the sources the phase referencing serves, and only those: the targets and the check sources
(with ``inverse``, the phase calibrators and the check sources) within ``max_separation`` of a reference
(:func:`receivers_of`). No other field ever takes a reference's solutions, whatever the strategy or the rate mode:
a fringe finder, a flux, bandpass or polarisation calibrator, or a source without a role takes its own fringe
solutions if it has any, and nothing from the references otherwise (:func:`transfer_chain`,
:meth:`PhaseRefPlan.apply_to`). Interpolated or connected phases are a model of the atmosphere between the
references' scans in their direction: anywhere else they are wrong phases, and every gap in them flags data.

With several reference sources:

``sequential``
    The brightest is solved first and its solutions go to every field. Each next one is then solved on data
    already corrected by the ones before it, and its solutions - a second-order correction - go to itself,
    the later references and the receivers.
``interpolate``
    Every reference is solved on its own. A receiver takes the solutions of the two references nearest to it
    combined linearly along the line joining them on the sky: with ``x`` the projection of the receiver onto
    that line (0 at the first reference, 1 at the second), phase, delay, rate and dispersive delay are
    ``(1 - x) A + x B`` (the phase difference unwrapped in time), extrapolated when ``x`` is outside [0, 1].
    Amplitudes are interpolated with ``x`` clipped to [0, 1]: they are not direction dependent. Each
    reference's solutions have to be carried in time to the receiver first, so a receiver time either
    reference was not observed within ``max_gap`` of (before and after) takes the time interpolation instead:
    at X band, carrying a reference over 15 min costs more than the geometry gains (V589A).
``time``
    Every receiver takes the solutions of whichever reference was observed closest in time (CASA's linear
    time interpolation across all of them), as vlbipy did before these strategies existed.
``auto``
    ``sequential`` when the brightest reference has at least ``brightness_ratio`` times the fringe SNR of the
    next one; otherwise ``interpolate`` when both references nearest each receiver bracket its scans within
    ``max_gap`` (median over the scans), ``time`` when they do not (a schedule that pairs every target scan
    with one calibrator).

The strategy decides how the references are solved (fringe fit, self-calibration) and how their tables are
applied: ``sequential`` and ``interpolate`` need a re-run from the fringe fit when changed. The receivers
get *derived* tables (:func:`interpolated_table`), built when the chain is applied (:func:`transfer_chain`),
so both backends and CASA's own applycal apply them like any other table.

``rates`` decides what the fringe rates do between the scans of a reference:

``connect`` (default)
    A rate corrects the phase of its own scan: every field with fringe solutions of its own (the references,
    the fringe finders) takes only those. Between the solutions the phase is *connected* - interpolated
    linearly, the rates not extrapolated - and that is what a receiver gets. The rates still decide how many
    turns the phase makes between two solutions (AIPS CLCAL's ``AMBG``): the running median of the reference's
    rates over :data:`AMBIGUITY_WINDOW` predicts the phase change across the gap, and the measured change is
    put on the branch nearest that prediction. Without it the phase took the shorter way round, wrong whenever
    the change exceeds half a turn: in a global experiment at C band with a 6-min cycle the VLBA's clock rates
    of 1.2-2.6 mHz turned 150-330 deg per cycle, 42-89% of the VLBA intervals were connected on the wrong turn,
    and a faint target all but vanished from the VLBA baselines (seven times fainter than on the EVN ones; as
    bright once connected on the rates' turn). The prediction is a median over an hour, so the atmospheric rate of one scan, which
    predicts the next one worse than nothing at X band, does not decide it: at X band, an atmospheric rate
    measured over a 100-s scan predicts the phase 3 to 6 min later worse than no rate at all, even at a fringe
    SNR above 1000 (V589, 2026-12-02: 46-76 deg rms change between two scans of a calibrator without the
    rates, 57-74 deg with them; on a bright fringe finder 3 min apart the rates do help, 32 -> 19 deg). With
    ``interpolate`` the phase difference of the two references is measured at every solution of either
    (the other one connected to it), unwrapped across the whole observation, put on the branch whose median
    is in (-pi, pi] and smoothed over ``differential_window``; each solution of either reference is moved to
    the receiver's direction with it, and the receiver's phase is connected through all of them. Every
    calibrator scan is then a sample of the receiver's phase, so no receiver time needs both references
    nearby, and the difference never changes branch between scans (with the branch picked per receiver scan,
    V589's difference - 230 to 1600 deg over the track - flipped 2 to 13 times per antenna, each flip a
    ~180 deg jump of the target phase at x = 0.5).
``extrapolate``
    CASA's rate-aware interpolation (``CTRateAwareTimeInterp1``) everywhere: each solution's phase is advanced
    by its own rate to the time it is applied at, and a field takes the solutions of every listed reference.
    ``interpolate`` then combines each reference's extrapolated phase, branch picked per receiver scan, and
    falls back to the time interpolation beyond ``max_gap``.

The absolute branch of the difference stays a convention: at ``x`` = 0.5 one turn more or less is a constant
~180 deg on that antenna, which the two references cannot tell (their group delays are 0.06-0.2 ns noisy per
scan at X band on V589, several turns).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .errors import ConfigError
from .logging_utils import get_logger
from .models import CalTable

logger = get_logger()

#: Keys of ``[phase_referencing]`` that are settings, not target names of the target -> calibrator map.
SETTING_KEYS = ("inverse", "strategy", "brightness_ratio", "order", "max_extrapolation", "max_gap", "rates",
                "differential_window", "max_separation")
STRATEGIES = ("auto", "sequential", "interpolate", "time")
RATE_MODES = ("connect", "extrapolate")
#: Settings that only change how the solutions reach the receivers, not how the references are solved: a plan
#: already decided keeps its strategy when only these change (:meth:`vlbipy.observation.Observation.phaseref_plan`).
TRANSFER_KEYS = ("max_extrapolation", "max_gap", "rates", "differential_window", "max_separation")
#: A source further than this [deg] from every reference is not phase-referenced (``max_separation``): its phases
#: would be those of another part of the sky, and a gap in the references' solutions would flag its data (a flux
#: calibrator 76 deg away lost every visibility to a transferred table).
MAX_SEPARATION = 10.0
#: Self-calibration tables registered once per reference source, as ``<kind>_<source>``.
PER_SOURCE_KINDS = ("selfcal", "selfamp", "selfphase", "joint")
#: Spacing of the rows of a derived table inside each scan of its field [s].
DERIVED_CADENCE = 30.0
#: Window [s] of the running median of a reference's fringe rates that sets how many turns its phase makes between
#: two of its solutions (:func:`connect_phases`): long enough to average the atmospheric rate of single scans out,
#: short enough to follow a station's clock rate and the slow geometric terms.
AMBIGUITY_WINDOW = 3600.0
#: The turns between two solutions are taken from the rates only where the rates predict the phase change across
#: the gap to better than this [rad] (the standard error of their median in :data:`AMBIGUITY_WINDOW`, times the
#: gap): a clock rate is known well from a few scans (a VLBA station's: 2.17 +- 0.07 mHz), rates that are atmospheric
#: noise around zero are not (V589, X band), and there the shorter way round stays.
AMBIGUITY_TOLERANCE = np.pi / 2
TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class PhaseRefSettings:
    """The settings of ``[phase_referencing]`` (see the module docstring)."""

    inverse: bool = False
    strategy: str = "auto"
    brightness_ratio: float = 3.0
    order: tuple = ()
    max_extrapolation: float = 1.0
    max_gap: float = 600.0
    rates: str = "connect"
    differential_window: float = 1200.0
    max_separation: float = MAX_SEPARATION

    @classmethod
    def from_config(cls, section: Optional[dict]) -> "PhaseRefSettings":
        """Read and check the settings of a ``[phase_referencing]`` section (other keys are ignored)."""
        section = dict(section or {})
        strategy = str(section.get("strategy", "auto")).strip().lower()
        if strategy not in STRATEGIES:
            raise ConfigError(f"[phase_referencing] strategy = {section.get('strategy')!r}; use one of "
                              f"{', '.join(STRATEGIES)}")
        ratio = float(section.get("brightness_ratio", 3.0))
        if ratio < 1.0:
            raise ConfigError(f"[phase_referencing] brightness_ratio must be >= 1, got {ratio}")
        extrapolation = float(section.get("max_extrapolation", 1.0))
        if extrapolation < 0:
            raise ConfigError(f"[phase_referencing] max_extrapolation must be >= 0, got {extrapolation}")
        max_gap = float(section.get("max_gap", 600.0))
        if max_gap <= 0:
            raise ConfigError(f"[phase_referencing] max_gap must be positive (seconds), got {max_gap}")
        order = section.get("order") or ()
        order = (order,) if isinstance(order, str) else tuple(str(name) for name in order)
        inverse = section.get("inverse", False)
        if not isinstance(inverse, bool):
            raise ConfigError(f"[phase_referencing] inverse must be true or false, got {inverse!r}")
        rates = str(section.get("rates", "connect")).strip().lower()
        if rates not in RATE_MODES:
            raise ConfigError(f"[phase_referencing] rates = {section.get('rates')!r}; use one of "
                              f"{', '.join(RATE_MODES)}")
        window = float(section.get("differential_window", 1200.0))
        if window < 0:
            raise ConfigError(f"[phase_referencing] differential_window must be >= 0 (seconds), got {window}")
        separation = float(section.get("max_separation", MAX_SEPARATION))
        if separation <= 0:
            raise ConfigError(f"[phase_referencing] max_separation must be positive (degrees), got {separation}")
        return cls(inverse=inverse, strategy=strategy, brightness_ratio=ratio, order=order,
                   max_extrapolation=extrapolation, max_gap=max_gap, rates=rates, differential_window=window,
                   max_separation=separation)

    def to_dict(self) -> dict:
        return {"inverse": self.inverse, "strategy": self.strategy, "brightness_ratio": self.brightness_ratio,
                "order": list(self.order), "max_extrapolation": self.max_extrapolation, "max_gap": self.max_gap,
                "rates": self.rates, "differential_window": self.differential_window,
                "max_separation": self.max_separation}


def target_map(section: Optional[dict]) -> dict:
    """The target -> calibrator(s) entries of a ``[phase_referencing]`` section (the settings left out)."""
    return {key: value for key, value in (section or {}).items() if key not in SETTING_KEYS}


@dataclass
class PhaseRefPlan:
    """How the phases of one observation are solved and transferred.

    Attributes
    ----------
    strategy : str
        ``"single"`` (one reference source: nothing to choose), ``"sequential"``, ``"interpolate"`` or
        ``"time"``.
    references : list of str
        The sources the phases are solved on, in solve order (brightest first unless ``order`` says otherwise).
    receivers : list of str
        The fields that receive the references' solutions: targets and check sources (:func:`receivers_of`).
    inverse : bool
        Whether the references are the targets.
    brightness : dict
        Fringe SNR of each reference that the decision used (empty when unknown).
    reason : str
        Why this strategy, for the log and the report.
    max_extrapolation, max_gap, rates, differential_window, max_separation
        As in the settings.
    """

    strategy: str
    references: list = field(default_factory=list)
    receivers: list = field(default_factory=list)
    inverse: bool = False
    brightness: dict = field(default_factory=dict)
    reason: str = ""
    max_extrapolation: float = 1.0
    max_gap: float = 600.0
    rates: str = "connect"
    differential_window: float = 1200.0
    max_separation: float = MAX_SEPARATION

    def to_dict(self) -> dict:
        return {"strategy": self.strategy, "references": list(self.references), "receivers": list(self.receivers),
                "inverse": self.inverse, "brightness": dict(self.brightness), "reason": self.reason,
                "max_extrapolation": self.max_extrapolation, "max_gap": self.max_gap, "rates": self.rates,
                "differential_window": self.differential_window, "max_separation": self.max_separation}

    @classmethod
    def from_dict(cls, data: dict) -> "PhaseRefPlan":
        return cls(strategy=data["strategy"], references=list(data.get("references", [])),
                   receivers=list(data.get("receivers", [])), inverse=bool(data.get("inverse", False)),
                   brightness=dict(data.get("brightness", {})), reason=str(data.get("reason", "")),
                   max_extrapolation=float(data.get("max_extrapolation", 1.0)),
                   max_gap=float(data.get("max_gap", 600.0)), rates=str(data.get("rates", "connect")),
                   differential_window=float(data.get("differential_window", 1200.0)),
                   max_separation=float(data.get("max_separation", MAX_SEPARATION)))

    def apply_to(self, source: str, others: Iterable[str]) -> Optional[str]:
        """The fields the self-calibration tables of reference ``source`` go to; None when it is no reference.

        Itself and the receivers, never another field (a fringe finder, a flux calibrator: see the module
        docstring); with ``sequential`` and ``time`` also the references after it. ``interpolate``:
        :func:`transfer_chain` replaces the receivers' copies by the interpolated ones.

        ``time`` self-calibrates its references in turn too, each on data already corrected by the ones before
        it, so a later reference's tables are a correction to the earlier ones' - interpolated from its own scans,
        they only add noise to an earlier reference, which its own self-calibration had already fit. V589A
        (2026-12-02): J1346-6024's tables, applied back to J1355-6326, raised its rms from 0.97 to 2.2 mJy/beam.
        """
        if source not in self.references:
            return None
        later = self.references[self.references.index(source) + 1:] if self.strategy in ("sequential", "time") \
            else []
        wanted = {source, *later, *self.receivers}
        return ",".join(name for name in others if name in wanted)


def resolve_plan(settings: PhaseRefSettings, references: list, receivers: list,
                 brightness: Optional[dict] = None, sampling: Optional[float] = None) -> PhaseRefPlan:
    """Decide the strategy and the solve order of ``references`` (see the module docstring).

    ``brightness`` maps a source to its fringe SNR (any quantity proportional to its flux density will do);
    sources it does not have are of unknown brightness. ``sampling`` is how closely the references bracket
    the receivers (:func:`median_sampling`, seconds; None = unknown).
    """
    brightness = {name: float(value) for name, value in (brightness or {}).items() if name in references}
    known = all(brightness.get(name, 0.0) > 0 for name in references)
    ranked = sorted(references, key=lambda name: -brightness[name]) if known else list(references)
    listed = [name for name in settings.order if name in references]
    order = listed + [name for name in ranked if name not in listed]
    common = dict(references=order, receivers=list(receivers), inverse=settings.inverse,
                  brightness=brightness, max_extrapolation=settings.max_extrapolation,
                  max_gap=settings.max_gap, rates=settings.rates, differential_window=settings.differential_window,
                  max_separation=settings.max_separation)
    if len(order) <= 1:
        return PhaseRefPlan("single", reason="one reference source", **common)
    if settings.strategy != "auto":
        reason = f"strategy '{settings.strategy}' requested"
        if settings.strategy == "sequential" and not listed and not known:
            reason += "; brightness unknown, solving in the configured order"
        return PhaseRefPlan(settings.strategy, reason=reason, **common)
    if known:
        ratio = brightness[ranked[0]] / brightness[ranked[1]]
        if ratio >= settings.brightness_ratio:
            return PhaseRefPlan("sequential", reason=f"{ranked[0]} is {ratio:.1f}x brighter than {ranked[1]} "
                                                     f"(>= {settings.brightness_ratio:g})", **common)
        reason = f"{ranked[0]} is only {ratio:.1f}x brighter than {ranked[1]} (< {settings.brightness_ratio:g})"
    else:
        reason = "brightness of the references unknown"
    # Connected, a receiver takes every reference solution moved to its direction, so it needs no scan of both
    # references around each of its own: the sampling only matters when the rates extrapolate the phases.
    if settings.rates == "extrapolate" and sampling is not None and sampling > settings.max_gap:
        return PhaseRefPlan("time", reason=f"{reason}; but the references bracket the receiver scans only "
                                           f"within {sampling / 60:.0f} min (median; max_gap "
                                           f"{settings.max_gap / 60:.0f} min), too sparse to interpolate", **common)
    return PhaseRefPlan("interpolate", reason=reason, **common)


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------
def _tangent(ra_deg, dec_deg, ra0_deg, dec0_deg) -> np.ndarray:
    """Gnomonic (tangent-plane) offsets [rad] of a direction from the centre (ra0, dec0)."""
    ra, dec, ra0, dec0 = np.radians([ra_deg, dec_deg, ra0_deg, dec0_deg])
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cos_c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c
    return np.array([x, y])


def receivers_of(observed, roles: dict, references, *, inverse: bool = False, coords: Optional[dict] = None,
                 limit: float = MAX_SEPARATION) -> tuple[list, list, list]:
    """Which of ``observed`` take the references' solutions: ``(receivers, others, far)``.

    The receivers are the sources the phase referencing serves - the targets and the check sources; with
    ``inverse`` (the targets are the references) the phase calibrators and the check sources - that are not
    references themselves and lie within ``limit`` [deg] of one (:func:`distant_sources`). ``roles`` maps a
    source to its role (a :class:`~vlbipy.models.SourceType` or its value). ``others`` are the observed sources
    with any other role, or none, that are not references: fringe finders, flux, bandpass and polarisation
    calibrators, undeclared sources. ``far`` are the served ones further than ``limit``. Neither ever takes a
    reference's solutions.
    """
    from .models import SourceType
    served = {SourceType.PHASE_CALIBRATOR if inverse else SourceType.TARGET, SourceType.CHECK_SOURCE}
    refs = set(references)
    role = {name: SourceType(value) if not isinstance(value, SourceType) else value
            for name, value in (roles or {}).items()}
    wanted = [name for name in observed if name not in refs and role.get(name) in served]
    others = [name for name in observed if name not in refs and name not in wanted]
    far = distant_sources(wanted, references, dict(coords or {}), limit)
    return [name for name in wanted if name not in far], others, far


def distant_sources(names, references, coords: dict, limit: float = MAX_SEPARATION) -> list:
    """The ``names`` further than ``limit`` [deg] from every one of ``references`` (none without coordinates)."""
    known = [coords[r] for r in references if r in coords]
    if not known:
        return []
    return [name for name in names if name in coords and name not in references
            and min(separation_deg(coords[name], ref) for ref in known) > limit]


def separation_deg(a, b) -> float:
    """Angular distance [deg] between two (ra, dec) [deg]."""
    ra1, dec1, ra2, dec2 = np.radians([a[0], a[1], b[0], b[1]])
    cos = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def projection(a, b, receiver) -> tuple[float, float]:
    """Position of ``receiver`` along the line from ``a`` to ``b`` (all (ra, dec) [deg]).

    Returns ``(x, offset)``: ``x`` is 0 at ``a`` and 1 at ``b`` (the projection on the tangent plane centred
    on the receiver, where the 1-D phase model is evaluated) and ``offset`` the distance [deg] of the
    receiver from that line.
    """
    pa = _tangent(a[0], a[1], receiver[0], receiver[1])
    pb = _tangent(b[0], b[1], receiver[0], receiver[1])
    line = pb - pa
    length2 = float(line @ line)
    if length2 == 0:
        raise ValueError("the two reference sources are at the same position")
    x = float(-pa @ line) / length2
    offset = float(abs(line[0] * -pa[1] - line[1] * -pa[0]) / np.sqrt(length2))
    return x, float(np.degrees(offset))


def interpolation_pair(references: list, coords: dict, receiver: str,
                       max_extrapolation: float = 1.0) -> tuple[str, str, float, float]:
    """The two references nearest ``receiver`` on the sky and its weight ``x`` between them.

    ``x`` is clipped to ``[-max_extrapolation, 1 + max_extrapolation]``. Returns ``(a, b, x, offset_deg)``.
    """
    usable = [name for name in references if name in coords]
    if len(usable) < 2 or receiver not in coords:
        raise ValueError(f"interpolating to {receiver} needs the positions of it and of two references")
    a, b = sorted(usable, key=lambda name: separation_deg(coords[name], coords[receiver]))[:2]
    x, offset = projection(coords[a], coords[b], coords[receiver])
    clipped = float(np.clip(x, -max_extrapolation, 1.0 + max_extrapolation))
    if clipped != x:
        logger.warning("phaseref: {} projects at x = {:.2f} between {} and {}; extrapolation limited to {:.2f}",
                       receiver, x, a, b, clipped)
    return a, b, clipped, offset


# ----------------------------------------------------------------------------------------------------------------
# Derived tables
# ----------------------------------------------------------------------------------------------------------------
def receiver_times(scans, source: str, cadence: float = DERIVED_CADENCE) -> np.ndarray:
    """Times [MJD s] for the rows of a derived table: every ``cadence`` seconds through each scan of ``source``
    (its start and end included)."""
    times = []
    for scan in scans:
        if scan.source != source:
            continue
        start, end = float(scan.time_start), float(max(scan.time_end, scan.time_start))
        steps = max(1, int(np.ceil((end - start) / cadence)))
        times.append(np.linspace(start, end, steps + 1))
    return np.unique(np.concatenate(times)) if times else np.zeros(0)


def bracket_gaps(solution_times, times) -> np.ndarray:
    """How far in time each of ``times`` is from the solutions around it: the larger of the distances to the
    last solution before and the first one after [s]; infinite where there is none on one side."""
    solution_times = np.unique(np.asarray(solution_times, dtype=np.float64))
    times = np.asarray(times, dtype=np.float64)
    if not solution_times.size:
        return np.full(times.shape, np.inf)
    after = np.searchsorted(solution_times, times, side="left")
    before = np.searchsorted(solution_times, times, side="right") - 1
    to_before = np.where(before >= 0, times - solution_times[np.maximum(before, 0)], np.inf)
    to_after = np.where(after < solution_times.size,
                        solution_times[np.minimum(after, solution_times.size - 1)] - times, np.inf)
    return np.maximum(to_before, to_after)


def median_sampling(scans, references: list, receivers: list, coords: dict) -> Optional[float]:
    """How closely the references bracket the receivers in time: over every receiver scan, the larger
    :func:`bracket_gaps` of the two references nearest the receiver on the sky (at the scan centres); the
    median over all those scans [s], or None when there is nothing to measure."""
    def centres(name):
        return np.array([(s.time_start + s.time_end) / 2 for s in scans if s.source == name], dtype=np.float64)

    gaps = []
    for receiver in receivers:
        try:
            a, b, _, _ = interpolation_pair(references, coords, receiver, np.inf)
        except ValueError:
            continue
        own = centres(receiver)
        if own.size:
            gaps.append(np.maximum(bracket_gaps(centres(a), own), bracket_gaps(centres(b), own)))
    return float(np.median(np.concatenate(gaps))) if gaps else None


def _unwrap_in_time(delta, flags, group, times, max_gap: float = 3 * DERIVED_CADENCE):
    """The phase difference ``delta`` [rad] between two references, made continuous where it can be.

    Inside a stretch of points no more than ``max_gap`` apart (a scan of the receiver, sampled every
    :data:`DERIVED_CADENCE` seconds) it is unwrapped, so the interpolated phase has no jump within the scan.
    Between stretches it is not: two references a few degrees apart differ by a hundred degrees and more from
    one scan to the next at X band (V589), and unwrapping across those gaps adds spurious turns. Each stretch
    is put on the branch whose median lies in (-pi, pi], the smallest phase gradient between the references.
    """
    out = np.array(delta, dtype=np.float64)
    order = np.lexsort((times, group))
    breaks = (np.diff(group[order]) != 0) | (np.diff(times[order]) > max_gap)
    for rows in np.split(order, np.flatnonzero(breaks) + 1):
        good = rows[~flags[rows]]
        if good.size:
            unwrapped = np.unwrap(np.angle(np.exp(1j * out[good])))
            out[good] = unwrapped - TWO_PI * np.round(np.median(unwrapped) / TWO_PI)
    return out


def _fringe_rates(table, antenna, times, spw_t, field_id):
    """Rate [s/s] of both hands at points, interpolated linearly in time as the other fringe parameters are."""
    from .solvers.apply import FRINGE_NPARAM_PER_POL, _brackets, _lookup
    look = _lookup(table, field_id)
    rates = np.zeros((times.size, 2))
    if not look["rows"].size:
        return rates
    i0, i1, w, _ = _brackets(look, antenna, spw_t, times, "linear")
    row0, row1 = look["rows"][i0], look["rows"][i1]
    for hand in range(2):
        column = FRINGE_NPARAM_PER_POL * hand + 2
        r0 = np.real(table.param[row0, 0, column]).astype(np.float64)
        r1 = np.real(table.param[row1, 0, column]).astype(np.float64)
        rates[:, hand] = (1.0 - w) * r0 + w * r1
    return rates


def _evaluate(table, field_ids, antenna, times, spw):
    """Parameters of ``table`` (rows of the fields ``field_ids``, interpolated linearly in time across them) at
    points given in its own spws: (npoint, 2) arrays."""
    from .solvers.apply import _fringe_grid, _table_gains
    identity = np.arange(table.spw_chan_freq.shape[0])       # the points are in table spws already
    if table.kind == "Fringe Jones":
        phase, delay, disp, flag, _ = _fringe_grid(table, antenna, times, spw, identity, field_id=list(field_ids),
                                                   interp="linear")
        rate = _fringe_rates(table, antenna, times, spw, list(field_ids))
        return {"phase": phase, "delay": delay, "rate": rate, "disp": disp, "flag": flag}
    values, flag, _ = _table_gains(table, antenna, times, spw, identity, table.spw_chan_freq,
                                   field_id=list(field_ids), interp="linear")
    return {"gain": values, "flag": flag}


def _combine(first: dict, second: dict, x: float, kind: str, group, times) -> dict:
    """``(1 - x) first + x second`` per point and hand; a point only one of them has takes that one."""
    both = ~first["flag"] & ~second["flag"]
    only_second = first["flag"] & ~second["flag"]
    flag = first["flag"] & second["flag"]
    out = {"flag": flag}
    if kind == "Fringe Jones":
        delta = np.zeros_like(first["phase"])
        for hand in range(2):
            raw = second["phase"][:, hand] - first["phase"][:, hand]
            delta[:, hand] = _unwrap_in_time(raw, ~both[:, hand], group, times)
        out["phase"] = np.where(both, first["phase"] + x * delta, np.where(only_second, second["phase"],
                                                                           first["phase"]))
        for name in ("delay", "rate", "disp"):
            out[name] = np.where(both, (1.0 - x) * first[name] + x * second[name],
                                 np.where(only_second, second[name], first[name]))
        return out
    weight = float(np.clip(x, 0.0, 1.0))
    ga, gb = first["gain"], second["gain"]
    delta = np.zeros(ga.shape)
    for hand in range(2):
        raw = np.angle(gb[:, hand] * np.conj(ga[:, hand]))
        delta[:, hand] = _unwrap_in_time(raw, ~both[:, hand], group, times)
    with np.errstate(divide="ignore", invalid="ignore"):
        amplitude = np.exp((1.0 - weight) * np.log(np.abs(ga)) + weight * np.log(np.abs(gb)))
    blended = amplitude * np.exp(1j * (np.angle(ga) + x * delta))
    out["gain"] = np.where(both, blended, np.where(only_second, gb, ga))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Connected transfer (rates = "connect")
# ----------------------------------------------------------------------------------------------------------------
def connect_phases(solution_times, phases, times, rates=None, rate_errors=None) -> tuple:
    """Phases [rad] at ``times`` connected between solutions, without extrapolating any rate.

    Without ``rates``, between two solutions the phase is the argument of their unit phasors weighted linearly
    in time (the shorter way round). With ``rates`` [rad/s, one per solution: the phase's rate of change, see
    :func:`ambiguity_rates`] the change between two consecutive solutions is put on the branch nearest
    ``(rate_0 + rate_1) / 2 * (t_1 - t_0)`` and the phase interpolated linearly along it: the shorter way round
    is wrong whenever the phase turns more than half a turn between them. With ``rate_errors`` [rad/s] that
    happens only where the prediction is good to :data:`AMBIGUITY_TOLERANCE`; elsewhere the shorter way stays. Before the first solution and after
    the last it is the nearest one. Returns ``(phase, gap)``, ``gap`` [s] the larger of the distances to the
    solutions used (:func:`bracket_gaps` inside, the distance to the end solution outside); both are NaN/inf
    without solutions.
    """
    solution_times = np.asarray(solution_times, dtype=np.float64)
    phases = np.asarray(phases, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if not solution_times.size:
        return np.full(times.shape, np.nan), np.full(times.shape, np.inf)
    order = np.argsort(solution_times, kind="stable")
    solution_times, phases = solution_times[order], phases[order]
    last = solution_times.size - 1
    i1 = np.clip(np.searchsorted(solution_times, times, side="left"), 0, last)
    i0 = np.clip(np.searchsorted(solution_times, times, side="right") - 1, 0, last)
    span = solution_times[i1] - solution_times[i0]
    weight = np.where(span > 0, np.clip((times - solution_times[i0]) / np.where(span > 0, span, 1.0), 0, 1), 0.0)
    gap = np.maximum(np.abs(times - solution_times[i0]), np.abs(solution_times[i1] - times))
    if rates is None or solution_times.size < 2:
        phase = np.angle((1.0 - weight) * np.exp(1j * phases[i0]) + weight * np.exp(1j * phases[i1]))
        return phase, gap
    rates = np.asarray(rates, dtype=np.float64)[order]
    rates = np.where(np.isfinite(rates), rates, 0.0)
    step = np.angle(np.exp(1j * np.diff(phases)))
    predicted = 0.5 * (rates[:-1] + rates[1:]) * np.diff(solution_times)
    turns = np.round((predicted - step) / TWO_PI)
    if rate_errors is not None:
        errors = np.asarray(rate_errors, dtype=np.float64)[order]
        errors = np.where(np.isfinite(errors), errors, np.inf)
        uncertain = 0.5 * (errors[:-1] + errors[1:]) * np.diff(solution_times) >= AMBIGUITY_TOLERANCE
        turns = np.where(uncertain, 0.0, turns)
    step += TWO_PI * turns
    continuous = phases[0] + np.concatenate([[0.0], np.cumsum(step)])
    phase = (1.0 - weight) * continuous[i0] + weight * continuous[i1]
    return np.angle(np.exp(1j * phase)), gap


def ambiguity_rates(times, rates, window: float = AMBIGUITY_WINDOW) -> tuple:
    """``(median, error)`` of ``rates`` within +-``window``/2 of each time: what decides the turns between
    solutions (:func:`connect_phases`), and how well: the standard error of the median (1.2533 times the scaled
    median absolute deviation over the square root of the number of rates; the median itself for a lone rate,
    which nothing confirms). NaN rates are left out; a time with none near it gets 0 and inf."""
    times = np.asarray(times, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    median, scatter = np.zeros_like(rates), np.full(rates.shape, np.inf)
    if rates.size == 0:
        return median, scatter
    order = np.argsort(times, kind="stable")
    t, r = times[order], rates[order]
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right")
    m, e = np.zeros(r.size), np.full(r.size, np.inf)
    for index, (a, b) in enumerate(zip(lo, hi)):
        near = r[a:b][np.isfinite(r[a:b])]
        if near.size:
            m[index] = np.median(near)
            e[index] = 1.2533 * 1.4826 * np.median(np.abs(near - m[index])) / np.sqrt(near.size) \
                if near.size > 1 else abs(m[index])
    median[order], scatter[order] = m, e
    return median, scatter


def unwrap_robust(times, phases, nback: int = 3) -> np.ndarray:
    """A slowly varying phase [rad] made continuous in time, robust to isolated noisy points.

    Each point (in time order) goes to the branch nearest the median of the ``nback`` unwrapped points before
    it, where ``numpy.unwrap`` would follow every point, an outlier included, and shift the rest by a turn.
    """
    times = np.asarray(times, dtype=np.float64)
    order = np.argsort(times, kind="stable")
    out = np.asarray(phases, dtype=np.float64)[order].copy()
    for index in range(1, out.size):
        reference = np.median(out[max(0, index - nback):index])
        out[index] += TWO_PI * np.round((reference - out[index]) / TWO_PI)
    result = np.empty_like(out)
    result[order] = out
    return result


def running_mean(times, values, window: float) -> np.ndarray:
    """Mean of ``values`` within +-``window``/2 of each time (``window`` <= 0: unchanged)."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if window <= 0 or values.size < 2:
        return values.copy()
    order = np.argsort(times, kind="stable")
    t, v = times[order], values[order]
    cumulative = np.concatenate([[0.0], np.cumsum(v)])
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right")
    out = np.empty_like(v)
    out[order] = (cumulative[hi] - cumulative[lo]) / (hi - lo)
    return out


def reference_solutions(table, field_ids, antenna: int, spw: int, hand: int, f_ref: Optional[float] = None) -> tuple:
    """``(time, phase, rate, rate_error)`` of the unflagged fringe solutions of ``field_ids`` for one antenna, spw
    and hand, in time order (the rows of several fields pooled). ``rate`` [rad/s] is the running median of the
    fringe rates at ``f_ref`` [Hz] and ``rate_error`` their scatter (:func:`ambiguity_rates`), which decide the
    turns between solutions; None without ``f_ref``."""
    column = 4 * hand
    rows = np.flatnonzero((table.antenna1 == antenna) & (table.spw_id == spw)
                          & np.isin(table.field_id, list(field_ids)) & ~table.flag[:, 0, column])
    rows = rows[np.argsort(table.time[rows], kind="stable")]
    times = table.time[rows].astype(np.float64)
    phases = np.real(table.param[rows, 0, column]).astype(np.float64)
    if f_ref is None:
        return times, phases, None, None
    rate = np.real(table.param[rows, 0, column + 2]).astype(np.float64)
    rate = np.where(table.flag[rows, 0, column + 2], np.nan, rate)
    median, scatter = ambiguity_rates(times, rate)
    return times, phases, TWO_PI * float(f_ref) * median, TWO_PI * float(f_ref) * scatter


def _connect(reference: tuple, times) -> tuple:
    """:func:`connect_phases` through the solutions ``(time, phase[, rate, rate_error])`` of one reference."""
    rates = reference[2] if len(reference) > 2 else None
    errors = reference[3] if len(reference) > 3 else None
    return connect_phases(reference[0], reference[1], times, rates, errors)


def differential_phase(first: tuple, second: tuple, max_gap: Optional[float], window: float) -> Optional[tuple]:
    """The phase difference ``second - first`` of two references, continuous in time.

    It is measured at every solution of either, the other one connected to that time when it has solutions
    within ``max_gap`` on both sides (:func:`connect_phases`); unwrapped across the whole observation
    (:func:`unwrap_robust`), put on the branch whose median lies in (-pi, pi] and smoothed over ``window``
    seconds (:func:`running_mean`). Returns ``(times, difference)`` sorted in time, or None with fewer than two
    samples.
    """
    ta, pa, tb, pb = first[0], first[1], second[0], second[1]
    if ta.size == 0 or tb.size == 0:
        return None
    limit = np.inf if max_gap is None else float(max_gap)
    pa_at_b, gap_b = _connect(first, tb)
    pb_at_a, gap_a = _connect(second, ta)
    times = np.concatenate([ta, tb])
    raw = np.concatenate([pb_at_a - pa, pb - pa_at_b])
    keep = np.concatenate([gap_a, gap_b]) <= limit
    if keep.sum() < 2:
        return None
    times, raw = times[keep], raw[keep]
    order = np.argsort(times, kind="stable")
    times, raw = times[order], np.angle(np.exp(1j * raw[order]))
    unwrapped = unwrap_robust(times, raw)
    unwrapped -= TWO_PI * np.round(np.median(unwrapped) / TWO_PI)
    return times, running_mean(times, unwrapped, window)


def connected_receiver_phase(first: tuple, second: Optional[tuple], x: float, times, max_gap: Optional[float],
                             window: float) -> np.ndarray:
    """A receiver's phase [rad] at ``times`` from the solutions ``(time, phase)`` of one or two references.

    With one, the phase is connected through its solutions. With two, each solution of either is moved to the
    receiver's direction with the smoothed difference ``d`` (:func:`differential_phase`): ``a + x d`` for the
    first, ``b - (1 - x) d`` for the second; the phase is connected through all of them. A reference without
    solutions leaves the other; without both the difference, each keeps its own solutions (x clipped). NaN
    where there is nothing.
    """
    times = np.asarray(times, dtype=np.float64)
    if second is None or second[0].size == 0:
        return _connect(first, times)[0]
    if first[0].size == 0:
        return _connect(second, times)[0]
    delta = differential_phase(first, second, max_gap, window)
    if delta is None:
        nearer = first if x <= 0.5 else second
        return _connect(nearer, times)[0]
    dt, dd = delta
    moved_t = np.concatenate([first[0], second[0]])
    moved_p = np.concatenate([first[1] + x * np.interp(first[0], dt, dd),
                              second[1] - (1.0 - x) * np.interp(second[0], dt, dd)])
    rates = errors = None
    if len(first) > 3 and len(second) > 3 and first[2] is not None and second[2] is not None:
        # Both references' rates, in time order: the difference between them is a slow term next to a clock rate.
        rates = np.concatenate([first[2], second[2]])
        errors = np.concatenate([first[3], second[3]])
    return connect_phases(moved_t, moved_p, times, rates, errors)[0]


def connection_rates(phase, times, group, f_ref, max_gap: float = 3 * DERIVED_CADENCE) -> np.ndarray:
    """The rate [s/s] of a derived table's rows: the slope of the connected phase between them, so that applying
    the rows with CASA's rate-aware interpolation reproduces the connected phase. Zero for a lone row."""
    rates = np.zeros(np.shape(phase))
    order = np.lexsort((times, group))
    breaks = (np.diff(group[order]) != 0) | (np.diff(times[order]) > max_gap)
    for rows in np.split(order, np.flatnonzero(breaks) + 1):
        if rows.size < 2 or not np.all(np.isfinite(phase[rows])):
            continue
        slope = np.gradient(np.unwrap(phase[rows]), times[rows])
        rates[rows] = slope / (TWO_PI * f_ref[rows])
    return rates


def _connected_fringe(ta, tb, ids_a, ids_b, x: Optional[float], antenna, spw, t, out: dict, max_gap, window) -> dict:
    """Replace the phases and rates of ``out`` (from :func:`_combine` or :func:`_evaluate`) by the connected ones.

    ``tb``/``ids_b`` None: one reference (the fields ``ids_a`` pooled). The delay and dispersive terms stay the
    linear time interpolation of ``out``; a point keeps its flag.
    """
    phase = np.array(out["phase"], dtype=np.float64)
    group = antenna * (int(spw.max(initial=0)) + 1) + spw
    f_ref = ta.spw_chan_freq[spw, ta.spw_chan_freq.shape[1] // 2].astype(np.float64)
    for key in np.unique(group):
        points = np.flatnonzero(group == key)
        ant, sp = int(antenna[points[0]]), int(spw[points[0]])
        freq = float(ta.spw_chan_freq[sp, ta.spw_chan_freq.shape[1] // 2])
        for hand in range(2):
            first = reference_solutions(ta, ids_a, ant, sp, hand, f_ref=freq)
            second = None if tb is None else reference_solutions(tb, ids_b, ant, sp, hand, f_ref=freq)
            value = connected_receiver_phase(first, second, 0.0 if x is None else x, t[points], max_gap, window)
            usable = np.isfinite(value)
            phase[points[usable], hand] = value[usable]
    rates = np.zeros_like(phase)
    for hand in range(2):
        rates[:, hand] = connection_rates(phase[:, hand], t, group, f_ref)
    out = dict(out)
    out["phase"], out["rate"] = phase, rates
    return out


def interpolated_table(first: tuple, second: Optional[tuple], x: float, receiver: str, times: np.ndarray,
                       out_path, max_gap: Optional[float] = None, rates: str = "connect",
                       window: float = PhaseRefSettings.differential_window) -> dict:
    """Write the table ``receiver`` takes between two references (or from one), and return a summary of it.

    Parameters
    ----------
    first, second : tuple
        ``(table path, field name)`` of the solutions of each reference (the same table for a fringe fit
        solved on both, two tables for two self-calibrations). ``second`` None: the receiver takes ``first``
        alone, whose field name may list several fields (comma-separated) pooled in time - a fringe table only.
    x : float
        Weight of ``second`` (0 = only ``first``; outside [0, 1] extrapolates the phases).
    receiver : str
        Field the rows are written for (looked up in the FIELD subtable of ``first``).
    times : array
        Row times [MJD s] (:func:`receiver_times`).
    out_path : path
        The table to write; it is a copy of ``first`` (keywords, subtables, column layout) with new rows.
    max_gap : float, optional
        ``rates="connect"``, fringe tables: the furthest a reference is connected in time to meet a solution of
        the other (:func:`differential_phase`). Otherwise: a time either reference has no solution within this
        many seconds of, before and after (:func:`bracket_gaps`), takes the time interpolation instead: of
        both references' solutions together when they are one table (what the ``time`` strategy applies), of
        the reference observed closer in time otherwise.
    rates : {"connect", "extrapolate"}
        How the fringe phases reach the receiver (module docstring); gain tables are combined alike either way.
    window : float
        ``rates="connect"``: smoothing of the phase difference of the references [s].

    Returns
    -------
    dict
        ``rows``, ``flagged`` (fraction of rows neither reference could give), ``one_sided`` (fraction only
        one could), ``time_interpolated`` (fraction beyond ``max_gap``), ``rates`` and ``kind``.
    """
    import casatools
    from .solvers.apply import load_caltable
    if rates not in RATE_MODES:
        raise ValueError(f"rates must be one of {RATE_MODES}, got {rates!r}")
    single = second is None
    tables = {}
    for path, _ in ((first,) if single else (first, second)):
        if path not in tables:
            tables[path] = load_caltable(path)
    ta = tables[first[0]]
    tb_ = ta if single else tables[second[0]]
    if ta.kind != tb_.kind:
        raise ValueError(f"cannot interpolate a {ta.kind} table with a {tb_.kind} one")
    if ta.kind not in ("Fringe Jones", "G Jones", "T Jones") or ta.nchan_t != 1:
        raise ValueError(f"{ta.path}: only Fringe Jones and channel-less G/T Jones tables can be interpolated")
    if single and ta.kind != "Fringe Jones":
        raise ValueError(f"{ta.path}: a table from one reference is derived for fringe tables only")
    if list(ta.antenna_names) != list(tb_.antenna_names):
        raise ValueError("the two tables have different antennas")
    names_a, names_b = [str(n) for n in ta.field_names], [str(n) for n in tb_.field_names]
    wanted_a = [name.strip() for name in str(first[1]).split(",") if name.strip()]
    wanted_b = [] if single else [str(second[1])]
    if any(name not in names_a for name in wanted_a) or any(name not in names_b for name in wanted_b) \
            or receiver not in names_a:
        raise ValueError(f"field {first[1]!r}, {None if single else second[1]!r} or {receiver!r} missing from "
                         "the tables' FIELD")
    ids_a = [names_a.index(name) for name in wanted_a]
    ids_b = [names_b.index(name) for name in wanted_b]
    id_out = names_a.index(receiver)
    rows_a = np.isin(ta.field_id, ids_a)
    rows_b = np.isin(tb_.field_id, ids_b)
    antennas = np.union1d(ta.antenna1[rows_a], tb_.antenna1[rows_b])
    spws = np.union1d(ta.spw_id[rows_a], tb_.spw_id[rows_b])
    antennas, spws = antennas[antennas >= 0], spws[spws >= 0]
    times = np.asarray(times, dtype=np.float64)
    grid_a, grid_s, grid_t = np.meshgrid(antennas, spws, times, indexing="ij")
    antenna, spw, t = grid_a.ravel(), grid_s.ravel(), grid_t.ravel()
    group = antenna * (int(spws.max(initial=0)) + 1) + spw
    va = _evaluate(ta, ids_a, antenna, t, spw)
    vb = va if single else _evaluate(tb_, ids_b, antenna, t, spw)
    out = {key: np.array(value) for key, value in va.items()} if single else _combine(va, vb, x, ta.kind, group, t)
    connected = ta.kind == "Fringe Jones" and rates == "connect"
    if connected:
        out = _connected_fringe(ta, None if single else tb_, ids_a, None if single else ids_b,
                                None if single else x, antenna, spw, t, out, max_gap, window)
    sparse = np.zeros(t.shape, dtype=bool)
    if max_gap is not None and not connected and not single:
        gap_a, gap_b = bracket_gaps(ta.time[rows_a], t), bracket_gaps(tb_.time[rows_b], t)
        sparse = (gap_a > max_gap) | (gap_b > max_gap)
        if sparse.any():
            if first[0] == second[0]:
                fallback = _evaluate(ta, ids_a + ids_b, antenna[sparse], t[sparse], spw[sparse])
            else:
                closer = (gap_b < gap_a)[sparse][:, None]
                fallback = {key: np.where(closer, vb[key][sparse], va[key][sparse]) for key in va}
            for key in out:
                out[key][sparse] = fallback[key]
    nrow = t.size
    flag = out["flag"]
    if ta.kind == "Fringe Jones":
        param = np.zeros((nrow, 1, 8))
        for hand in range(2):
            base = 4 * hand
            param[:, 0, base] = np.angle(np.exp(1j * out["phase"][:, hand]))
            param[:, 0, base + 1] = out["delay"][:, hand]
            param[:, 0, base + 2] = out["rate"][:, hand]
            param[:, 0, base + 3] = out["disp"][:, hand]
        flags = np.repeat(flag, 4, axis=1)[:, None, :]
        column = "FPARAM"
    else:
        param = out["gain"][:, None, :]
        flags = flag[:, None, :]
        column = "CPARAM"
    out_path = Path(out_path)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(first[0]).absolute()
    handle = casatools.table()
    handle.open(str(source))
    try:
        # The main table without its rows; ``norows`` empties the subtables too, so they are copied whole.
        handle.copy(str(out_path.absolute()), deep=True, valuecopy=True, norows=True).close()
        subtables = [name for name, value in handle.getkeywords().items()
                     if isinstance(value, str) and value.startswith("Table:")]
    finally:
        handle.close()
    for name in subtables:
        shutil.rmtree(out_path / name, ignore_errors=True)
        handle.open(str(source / name))
        try:
            handle.copy(str((out_path / name).absolute()), deep=True, valuecopy=True).close()
        finally:
            handle.close()
    handle = casatools.table()
    handle.open(str(out_path), nomodify=False)
    try:
        handle.addrows(nrow)
        handle.putcol("TIME", t)
        handle.putcol("INTERVAL", np.zeros(nrow))
        handle.putcol("FIELD_ID", np.full(nrow, id_out, dtype=np.int32))
        handle.putcol("SPECTRAL_WINDOW_ID", spw.astype(np.int32))
        handle.putcol("ANTENNA1", antenna.astype(np.int32))
        handle.putcol("ANTENNA2", np.full(nrow, -1, dtype=np.int32))
        handle.putcol("SCAN_NUMBER", np.zeros(nrow, dtype=np.int32))
        handle.putcol("OBSERVATION_ID", np.zeros(nrow, dtype=np.int32))
        # casatools takes Fortran order: (npar, nchan, nrow).
        dtype = np.float32 if column == "FPARAM" else np.complex64
        handle.putcol(column, param.astype(dtype).transpose(2, 1, 0))
        handle.putcol("PARAMERR", np.zeros(param.shape, dtype=np.float32).transpose(2, 1, 0))
        handle.putcol("SNR", np.where(flags, 0.0, 1.0).astype(np.float32).transpose(2, 1, 0))
        handle.putcol("FLAG", flags.transpose(2, 1, 0))
    finally:
        handle.close()
    one_sided = float(np.mean((va["flag"] ^ vb["flag"]))) if nrow and not single else 0.0
    summary = {"rows": int(nrow), "kind": ta.kind, "flagged": float(np.mean(flag)) if nrow else 0.0,
               "one_sided": one_sided, "time_interpolated": float(np.mean(sparse)) if nrow else 0.0,
               "rates": rates if ta.kind == "Fringe Jones" else ""}
    if single:
        logger.info("phaseref: {} -> {} ({} rows, phases of {} {}; {:.0%} without solutions)", Path(first[0]).name,
                    receiver, nrow, first[1], "connected" if connected else "rate-extrapolated", summary["flagged"])
    else:
        logger.info("phaseref: {} -> {} ({} rows, x = {:.3f} between {} and {}, {}; {:.0%} beyond max_gap, so "
                    "time interpolated; {:.0%} from one reference only, {:.0%} from none)",
                    Path(first[0]).name if first[0] == second[0]
                    else f"{Path(first[0]).name} + {Path(second[0]).name}",
                    receiver, nrow, x, first[1], second[1],
                    "connected" if connected else ("rate-extrapolated" if ta.kind == "Fringe Jones" else "gains"),
                    summary["time_interpolated"], summary["one_sided"], summary["flagged"])
    return summary


# ----------------------------------------------------------------------------------------------------------------
# The apply chain
# ----------------------------------------------------------------------------------------------------------------
def _signature(paths, extra) -> str:
    """Digest of the inputs of a derived table: the files of its source tables and its parameters."""
    from .solvers.corrected import table_signature
    payload = [table_signature(path) for path in paths] + [extra]
    return hashlib.md5(json.dumps(payload, default=str).encode()).hexdigest()


def _derive_cached(sources: tuple, x: Optional[float], receiver: str, times: np.ndarray, out_path: Path,
                   max_gap: Optional[float] = None, rates: str = "connect",
                   window: float = PhaseRefSettings.differential_window) -> bool:
    """Build a derived table unless the one on disk was made from exactly these inputs; True when usable.

    ``sources`` holds one ``(path, fields)`` (a receiver taking one reference, or several pooled) or two
    (interpolated between them with weight ``x``).
    """
    stamp = out_path.with_name(out_path.name + ".json")
    signature = _signature(sorted({path for path, _ in sources}),
                           [sources, None if x is None else round(x, 9), receiver, times.size, float(times[0]),
                            float(times[-1]), max_gap, rates, window, ("ambiguity", AMBIGUITY_WINDOW)])
    if out_path.is_dir() and stamp.is_file() and json.loads(stamp.read_text()).get("signature") == signature:
        return True
    second = sources[1] if len(sources) > 1 else None
    try:
        summary = interpolated_table(sources[0], second, 0.0 if x is None else x, receiver, times, out_path,
                                     max_gap=max_gap, rates=rates, window=window)
    except Exception as exc:  # noqa: BLE001 - the receiver keeps the tables it had
        logger.warning("phaseref: could not derive {} for {} ({}); it keeps the solutions as solved",
                       ", ".join(f"{Path(p).name}[{f}]" for p, f in sources), receiver, exc)
        return False
    stamp.write_text(json.dumps({"signature": signature, "x": x, "sources": sources, "rates": rates,
                                 "summary": summary}, indent=1))
    return True


def _without(apply_to: str, every: list, dropped) -> str:
    """``apply_to`` (empty = every field) with ``dropped`` (a name or a collection of names) removed."""
    dropped = {dropped} if isinstance(dropped, str) else set(dropped)
    names = [name for name in (apply_to.split(",") if apply_to else every) if name]
    return ",".join(name for name in names if name not in dropped)


#: Per-reference tables registered as ``<kind>_<source>``, solved on that source alone: :data:`PER_SOURCE_KINDS` and
#: the time-dependent amplitude curve.
REFERENCE_TABLE_KINDS = PER_SOURCE_KINDS + ("selfampt",)


def _reference_of(table: CalTable, refs: set) -> str:
    """The reference ``table`` was self-calibrated on (``<kind>_<reference>``, solved on it alone), or ""."""
    for kind in REFERENCE_TABLE_KINDS:
        source = table.cal_type[len(kind) + 1:] if table.cal_type.startswith(f"{kind}_") else ""
        if source in refs and table.gainfield == source:
            return source
    return ""


def _applies_to(table: CalTable, name: str) -> bool:
    return not table.apply_to or name in table.apply_to.split(",")


def _solved_fields(path: str) -> tuple:
    """``(kind, names of the fields with solutions)`` of a calibration table."""
    from .solvers.apply import load_caltable
    table = load_caltable(path)
    names = [str(name) for name in table.field_names]
    used = {int(f) for f in np.unique(table.field_id) if 0 <= int(f) < len(names)}
    return table.kind, [names[f] for f in sorted(used)]


def _transfer_tables(chain: list, refs: set) -> list:
    """The fringe tables of ``chain`` that carry the phase reference: solved on references only (``gainfield``)."""
    found = []
    for table in chain:
        solved = {name.strip() for name in table.gainfield.split(",") if name.strip()}
        if not solved or not solved <= refs:
            continue
        try:
            kind, fields = _solved_fields(table.path)
        except Exception as exc:  # noqa: BLE001 - a table that cannot be read stays as it is
            logger.warning("phaseref: cannot read {} ({}); it is applied as solved", table.path, exc)
            continue
        if kind == "Fringe Jones":
            found.append((table, solved, fields))
    return found


def transfer_chain(tables: list, plan: PhaseRefPlan, metadata, out_dir) -> list:
    """The apply chain with the phase-reference transfer resolved: what every field takes from the references.

    Whatever the strategy and the rate mode, a table solved on the references (a fringe fit) reaches three kinds
    of field, and no other:

    * a field with fringe solutions of its own in it takes only those: an entry ``<cal_type>@<field>`` applied
      to it alone;
    * a reference without solutions of its own (a later one of ``sequential``) takes the table as solved;
    * a receiver (:func:`receivers_of`: a target or check source within ``max_separation`` of a reference) takes
      the references' solutions. With ``rates = "connect"`` (default, see the module docstring) a derived table
      (:func:`interpolated_table`) with the phases connected: ``interpolate`` between the two references nearest
      to it on the sky, any other strategy from the references the table was solved on, pooled in time. With
      ``rates = "extrapolate"`` the table as solved (CASA's rate-aware interpolation), derived for
      ``interpolate`` only. A receiver whose derived table could not be made takes the table as solved.

    Every other field takes nothing from it: a fringe finder or a calibrator without solutions of its own, a
    flux or polarisation calibrator, a source without a role, a receiver too far from the references. The
    references' phases are those of their part of the sky, and every gap in them flags the data they reach.

    A reference's self-calibration tables (``selfcal_<source>``, ``selfamp_<source>``, ``selfphase_<source>``,
    ``selfampt_<source>``, ``joint_<source>``) reach no field beyond :meth:`PhaseRefPlan.apply_to`'s (itself, the
    later references, the receivers), whatever was registered. ``interpolate`` pairs them (but the time curves) by
    kind into a derived table per receiver, whatever ``rates`` says.
    """
    connect = getattr(plan, "rates", "connect") == "connect"
    if metadata is None or not plan.references:
        return list(tables)
    interpolate = plan.strategy == "interpolate" and len(plan.references) >= 2
    coords = dict(getattr(metadata, "source_coords", {}) or {})
    every = list(getattr(metadata, "source_names", []) or [])
    refs = set(plan.references)
    out_dir = Path(out_dir)
    window = float(getattr(plan, "differential_window", PhaseRefSettings.differential_window))
    rates = "connect" if connect else "extrapolate"
    chain = []
    for table in tables:
        table = replace(table)
        source = _reference_of(table, refs)
        if source:
            # A reference's self-calibration goes to itself and the fields it serves, whatever an older run
            # registered (:meth:`PhaseRefPlan.apply_to`).
            allowed = set((plan.apply_to(source, every) or source).split(","))
            table.apply_to = ",".join(n for n in (table.apply_to.split(",") if table.apply_to else every)
                                      if n in allowed)
            if not table.apply_to:
                continue                                            # an empty apply_to would mean every field
        chain.append(table)
    added: list = []
    per_kind: dict = {}
    for table in chain:
        for kind in PER_SOURCE_KINDS:
            source = table.cal_type[len(kind) + 1:] if table.cal_type.startswith(f"{kind}_") else ""
            if source in refs and table.gainfield == source:
                per_kind.setdefault(kind, {})[source] = table
    transfer = _transfer_tables(chain, refs)
    limit = float(getattr(plan, "max_separation", MAX_SEPARATION))
    far = set(distant_sources([n for n in plan.receivers if n not in refs], plan.references, coords, limit))
    receivers = [name for name in plan.receivers if name not in refs and name not in far]
    outsiders = {name for name in every if name not in refs and name not in receivers}
    own: dict = {}
    for table, _, fields in transfer:
        mine = [name for name in fields if name in every and _applies_to(table, name)]
        for name in mine:
            added.append(CalTable(cal_type=f"{table.cal_type}@{name}", path=table.path, field=name, gainfield=name,
                                  interp=table.interp, spwmap=list(table.spwmap), step=table.step,
                                  calwt=table.calwt, apply_to=name))
        own[id(table)] = set(mine)
    if own:
        logger.info("phaseref: fields with fringe solutions of their own take only those ({})",
                    "; ".join(f"{t.cal_type}: {', '.join(sorted(own[id(t)]))}" for t, _, _ in transfer
                              if own.get(id(t))))
    replaced: dict = {id(table): set(names) for table, names in ((t, own.get(id(t), set())) for t, _, _ in transfer)}
    for table, _, _ in transfer:
        left = {name for name in outsiders if name not in replaced[id(table)] and _applies_to(table, name)}
        if left:
            logger.info("phaseref: {} take(s) nothing from {} (only the targets and check sources within {:.0f} "
                        "deg of {} do)", ", ".join(sorted(left)), table.cal_type, limit, ", ".join(plan.references))
            replaced[id(table)] |= left
    if not connect and not interpolate:
        receivers = []                                              # they take the tables as solved
    for receiver in receivers:
        if receiver not in every:
            continue
        times = receiver_times(metadata.scans, receiver)
        if not times.size:
            continue
        if interpolate:
            try:
                a, b, x, offset = interpolation_pair(plan.references, coords, receiver, plan.max_extrapolation)
            except ValueError as exc:
                logger.warning("phaseref: {}", exc)
                continue
            logger.info("phaseref: {} at x = {:.3f} between {} and {} ({:.2f} deg off their line)", receiver, x,
                        a, b, offset)
            for table in chain:
                solved = {name.strip() for name in table.gainfield.split(",") if name.strip()}
                if not ({a, b} <= solved and solved <= refs) or not _applies_to(table, receiver):
                    continue
                if receiver in replaced.get(id(table), set()):
                    continue                                        # it has solutions of its own
                path = out_dir / f"{Path(table.path).name}.{receiver}"
                if _derive_cached(((table.path, a), (table.path, b)), x, receiver, times, path, plan.max_gap,
                                  rates, window):
                    replaced.setdefault(id(table), set()).add(receiver)
                    added.append(CalTable(cal_type=f"{table.cal_type}>{receiver}", path=str(path), field=f"{a},{b}",
                                          gainfield=receiver, interp=table.interp, spwmap=list(table.spwmap),
                                          step=table.step, calwt=table.calwt, apply_to=receiver))
            for kind, by_source in per_kind.items():
                if a not in by_source or b not in by_source:
                    continue
                ta, tb_ = by_source[a], by_source[b]
                path = out_dir / f"{kind}.{a}+{b}.{receiver}"
                if _derive_cached(((ta.path, a), (tb_.path, b)), x, receiver, times, path, plan.max_gap, rates,
                                  window):
                    for table in (ta, tb_):
                        table.apply_to = _without(table.apply_to, every, receiver)
                    added.append(CalTable(cal_type=f"{kind}>{receiver}", path=str(path), field=f"{a},{b}",
                                          gainfield=receiver, interp="linear", step=ta.step, calwt=ta.calwt,
                                          apply_to=receiver))
            continue
        for table, solved, fields in transfer:
            if not _applies_to(table, receiver) or receiver in replaced.get(id(table), set()):
                continue
            pooled = [name for name in plan.references if name in solved and name in fields]
            if not pooled:
                continue
            path = out_dir / f"{Path(table.path).name}.{receiver}"
            if _derive_cached(((table.path, ",".join(pooled)),), None, receiver, times, path, plan.max_gap, rates,
                              window):
                replaced.setdefault(id(table), set()).add(receiver)
                added.append(CalTable(cal_type=f"{table.cal_type}>{receiver}", path=str(path),
                                      field=",".join(pooled), gainfield=receiver, interp=table.interp,
                                      spwmap=list(table.spwmap), step=table.step, calwt=table.calwt,
                                      apply_to=receiver))
    kept = []
    for table in chain:
        gone = replaced.get(id(table), set())
        if gone:
            remaining = _without(table.apply_to, every, gone)
            if not remaining:
                continue                                            # every field it reached takes another table
            table.apply_to = remaining
        kept.append(table)
    return kept + added
