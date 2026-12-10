"""Core domain data models for vlbipy.

These are plain, serializable dataclasses and enums with no backend or CASA
dependencies. They describe an observation's antennas, frequency setup, and
scans, plus the products of calibration/imaging (calibration tables, image
quality metrics). Every other module is written against these types.
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
from dataclasses import dataclass, field as dcfield
from enum import Enum, IntEnum
from typing import Optional

import numpy as np

#: Speed of light in m/s (avoids a scipy/astropy import in this dependency-free module).
_C_M_S = 299792458.0


def _median(values, default: float = float("nan")) -> float:
    """Return the median of ``values``, or ``default`` when there is nothing to take it of.

    Parameters
    ----------
    values : iterable of float
        Values to reduce; must already be finite (``nan`` is not filtered here).
    default : float
        Returned for an empty input.
    """
    ordered = sorted(values)
    if not ordered:
        return default
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


class Stokes(IntEnum):
    """Stokes / correlation types following the casacore (MS) convention."""

    Undefined = 0
    I = 1  # noqa: E741
    Q = 2
    U = 3
    V = 4
    RR = 5
    RL = 6
    LR = 7
    LL = 8
    XX = 9
    XY = 10
    YX = 11
    YY = 12


class Observatory(Enum):
    """Supported VLBI networks."""

    EVN = "EVN"
    VLBA = "VLBA"
    LBA = "LBA"


class BackendKind(Enum):
    """Available data-reduction backends."""

    DUMMY = "dummy"
    CASA = "casa"
    AIPS = "aips"


class Mode(Enum):
    """Observing / processing mode."""

    CONTINUUM = "continuum"
    SPECTRAL_LINE = "spectral-line"
    PULSAR_BINNING = "pulsar-binning"
    MULTI_PHASE_CENTER = "multi-phase-center"


class SourceType(Enum):
    """Role of a source in the observation."""

    TARGET = "target"
    PHASE_CALIBRATOR = "phasecal"
    FRINGE_FINDER = "fringefinder"
    CHECK_SOURCE = "checksource"
    POLARIZATION_CALIBRATOR = "polcal"
    AMPLITUDE_CALIBRATOR = "ampcal"     # flux-density scale (3C286 for e-MERLIN): its own fringe solutions only
    OTHER = "other"


@dataclass
class Antenna:
    """A single antenna / station in the array.

    Parameters
    ----------
    name : str
        Short antenna code (e.g. ``"EF"``).
    fullname : str
        Full station name.
    diameter : float
        Dish diameter in metres.
    position : tuple of float
        ITRF geocentric position ``(x, y, z)`` in metres.
    observed : bool
        Whether the antenna produced data.
    subbands : tuple of int
        Indices of the subbands the antenna observed (empty = not determined).
    mount : str
        Mount type as recorded in the data (``"ALT-AZ"``, ``"EQUATORIAL"``, ``"X-Y"``, ...).
    n_scans : int
        Number of scans the antenna took part in.
    """

    name: str
    fullname: str = ""
    diameter: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    observed: bool = False
    subbands: tuple[int, ...] = ()
    mount: str = ""
    n_scans: int = 0

    def to_dict(self) -> dict:
        """Serialise to plain JSON types."""
        return {"name": self.name, "fullname": self.fullname, "diameter": self.diameter,
                "position": list(self.position), "observed": self.observed,
                "subbands": list(self.subbands), "mount": self.mount, "n_scans": self.n_scans}

    @classmethod
    def from_dict(cls, data: dict) -> "Antenna":
        """Rebuild from :meth:`to_dict` output."""
        return cls(name=data["name"], fullname=data.get("fullname", ""), diameter=data.get("diameter", 0.0),
                   position=tuple(data.get("position", (0.0, 0.0, 0.0))), observed=data.get("observed", False),
                   subbands=tuple(data.get("subbands", ())), mount=data.get("mount", ""),
                   n_scans=data.get("n_scans", 0))

    def __str__(self) -> str:
        return self.name


@dataclass
class FreqSetup:
    """Frequency setup of the observation.

    Parameters
    ----------
    ref_freq : float
        Reference frequency in Hz.
    total_bandwidth : float
        Total bandwidth in Hz.
    n_subbands : int
        Number of spectral windows / IFs.
    n_channels : int
        Channels per subband.
    channel_width : float
        Channel width in Hz.
    polarizations : list of Stokes
        Correlation products present, in the order the data stores them
        (typically RR, RL, LR, LL — the parallel hands are not the first two).
    channel_freqs : list of list of float
        Sky frequency in Hz of every channel, per subband. Spectral plots use
        this so their x axis is physical frequency rather than a channel index,
        which matters because subbands are not necessarily contiguous or ordered.
    """

    ref_freq: float = 0.0
    total_bandwidth: float = 0.0
    n_subbands: int = 0
    n_channels: int = 0
    channel_width: float = 0.0
    polarizations: list[Stokes] = dcfield(default_factory=list)
    channel_freqs: list[list[float]] = dcfield(default_factory=list)

    @property
    def freq_ghz(self) -> float:
        """Reference frequency in GHz."""
        return self.ref_freq / 1e9

    @property
    def bandwidth_mhz(self) -> float:
        """Total bandwidth in MHz."""
        return self.total_bandwidth / 1e6

    def frequencies_ghz(self, subband: Optional[int] = None) -> list[float]:
        """Return channel frequencies in GHz for one subband, or all of them in order.

        Falls back to a linear ramp built from ``ref_freq`` and ``channel_width``
        when the real frequencies were not recorded, so plots still have a
        sensible axis rather than failing.
        """
        if self.channel_freqs:
            if subband is None:
                return [f / 1e9 for spw in self.channel_freqs for f in spw]
            if subband < len(self.channel_freqs):
                return [f / 1e9 for f in self.channel_freqs[subband]]
        n_chan = max(1, self.n_channels)
        span = self.channel_width * n_chan
        start = self.ref_freq - self.total_bandwidth / 2.0
        subbands = range(self.n_subbands) if subband is None else [subband]
        return [(start + s * span + c * self.channel_width) / 1e9
                for s in subbands for c in range(n_chan)]

    @property
    def bands(self) -> list[list[int]]:
        """Subband index groups forming separate frequency bands (e.g. S/X).

        Subbands are sorted by sky frequency and a new band starts where the gap
        between consecutive subband ranges exceeds ten times the median subband
        width (a typical S/X gap is ~5 GHz, while same-band gaps are at most a
        few subband widths). One group for single-band data, empty without
        recorded frequencies.
        """
        if not self.channel_freqs:
            return []
        spans = sorted(((min(freqs), max(freqs), i) for i, freqs in enumerate(self.channel_freqs)))
        width = float(np.median([hi - lo for lo, hi, _ in spans])) if len(spans) > 1 else 0.0
        groups, current, prev_hi = [], [spans[0][2]], spans[0][1]
        for lo, hi, index in spans[1:]:
            if lo - prev_hi > max(10.0 * width, 0.02 * lo):
                groups.append(current)
                current = []
            current.append(index)
            prev_hi = max(prev_hi, hi)
        groups.append(current)
        return groups

    def band_label(self, subbands: list[int]) -> str:
        """Standard letter of the band covering ``subbands`` (P/L/S/C/X/Ku/K/Ka/Q/W), by centre frequency."""
        freqs = [f for i in subbands for f in self.channel_freqs[i]]
        ghz = (min(freqs) + max(freqs)) / 2e9 if freqs else self.freq_ghz
        for label, lo, hi in (("P", 0.3, 1.0), ("L", 1.0, 2.0), ("S", 2.0, 4.0), ("C", 4.0, 8.0),
                              ("X", 8.0, 12.0), ("Ku", 12.0, 18.0), ("K", 18.0, 27.0), ("Ka", 27.0, 40.0),
                              ("Q", 40.0, 50.0), ("W", 50.0, 100.0)):
            if lo <= ghz < hi:
                return label
        return f"{ghz:.2f}g"

    def to_dict(self) -> dict:
        """Serialise to plain JSON types."""
        return {"ref_freq": self.ref_freq, "total_bandwidth": self.total_bandwidth,
                "n_subbands": self.n_subbands, "n_channels": self.n_channels,
                "channel_width": self.channel_width, "channel_freqs": self.channel_freqs,
                "polarizations": [int(p) for p in self.polarizations]}

    @classmethod
    def from_dict(cls, data: dict) -> "FreqSetup":
        """Rebuild from :meth:`to_dict` output."""
        return cls(ref_freq=data.get("ref_freq", 0.0), total_bandwidth=data.get("total_bandwidth", 0.0),
                   n_subbands=data.get("n_subbands", 0), n_channels=data.get("n_channels", 0),
                   channel_width=data.get("channel_width", 0.0), channel_freqs=data.get("channel_freqs", []),
                   polarizations=[Stokes(p) for p in data.get("polarizations", [])])


@dataclass
class Scan:
    """A single scan.

    Parameters
    ----------
    scan_number : int
        Scan identifier.
    source : str
        Name of the observed source.
    time_start, time_end : float
        Start / end time in MJD seconds.
    antennas : list of str
        Antenna codes present in the scan.
    integration_time : float
        Correlator integration (dump) time in seconds.
    subbands : tuple of int
        Indices of the subbands recorded in this scan.
    """

    scan_number: int
    source: str = ""
    time_start: float = 0.0
    time_end: float = 0.0
    antennas: list[str] = dcfield(default_factory=list)
    integration_time: float = 0.0
    subbands: tuple[int, ...] = ()

    @property
    def duration_sec(self) -> float:
        """Scan duration in seconds."""
        return self.time_end - self.time_start

    def to_dict(self) -> dict:
        """Serialise to plain JSON types."""
        return {"scan_number": self.scan_number, "source": self.source, "time_start": self.time_start,
                "time_end": self.time_end, "antennas": list(self.antennas),
                "integration_time": self.integration_time, "subbands": list(self.subbands)}

    @classmethod
    def from_dict(cls, data: dict) -> "Scan":
        """Rebuild from :meth:`to_dict` output."""
        return cls(scan_number=data["scan_number"], source=data.get("source", ""),
                   time_start=data.get("time_start", 0.0), time_end=data.get("time_end", 0.0),
                   antennas=list(data.get("antennas", [])),
                   integration_time=data.get("integration_time", 0.0),
                   subbands=tuple(data.get("subbands", ())))


@dataclass
class QualityMetrics:
    """Image quality metrics.

    Parameters
    ----------
    peak : float
        Peak brightness in Jy/beam.
    rms : float
        Off-source noise in Jy/beam.
    dynamic_range : float
        Peak / rms.
    integrated_flux : float
        Integrated flux density in Jy.
    beam : tuple of float
        Synthesised beam ``(bmaj_mas, bmin_mas, bpa_deg)``.
    """

    peak: float = 0.0
    rms: float = 0.0
    dynamic_range: float = 0.0
    integrated_flux: float = 0.0
    beam: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __str__(self) -> str:
        return (f"peak={self.peak:.4g} Jy/beam, rms={self.rms:.4g} Jy/beam, DR={self.dynamic_range:.4g}, "
                f"S_int={self.integrated_flux:.4g} Jy, beam={self.beam[0]:.3g}x{self.beam[1]:.3g} mas "
                f"@ {self.beam[2]:.1f} deg")


@dataclass
class CalTable:
    """A calibration product produced by a backend.

    Parameters
    ----------
    cal_type : str
        Kind of calibration (e.g. ``"tsys"``, ``"sbd"``, ``"bpass"``, ``"mbd"``).
    path : str
        Path to the table (synthetic under the dummy backend).
    field : str
        Field(s) the table was solved on (provenance only).
    gainfield : str
        Field selection to use when *applying* the table. Empty means "no field
        selection", which is what field-independent tables (Tsys, gain curve,
        EOP) require — selecting a field on them matches zero rows and applycal
        fails. Set this only to transfer one field's solutions to another, as
        phase referencing does.
    interp : str
        Interpolation mode for apply.
    spwmap : list of int
        Spectral-window mapping (empty = identity).
    snr : float
        Representative solution SNR.
    step : str
        Pipeline step that produced the table. Recorded so a resumed run can
        rebuild the apply chain and drop the tables belonging to steps it is
        about to redo.
    calwt : bool
        Calibrate the visibility weights along with the data. True is CASA's own
        default and what an amplitude calibration requires: after Tsys and the
        gain curve the weights should track each antenna's real sensitivity,
        which matters on a heterogeneous VLBI array. False leaves the weights as
        imported.
    apply_to : str
        Comma-separated fields the table is applied *to* (cal-library ``field=``
        selector). Empty = every field. Self-calibration tables use this: the
        phase calibrator's solutions go to the targets and check sources only.
    """

    cal_type: str
    path: str = ""
    field: str = ""
    gainfield: str = ""
    interp: str = "linear"
    spwmap: list[int] = dcfield(default_factory=list)
    snr: float = 0.0
    step: str = ""
    calwt: bool = True
    apply_to: str = ""

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of every field."""
        return {"cal_type": self.cal_type, "path": self.path, "field": self.field,
                "gainfield": self.gainfield, "interp": self.interp,
                "spwmap": list(self.spwmap), "snr": self.snr, "step": self.step,
                "calwt": self.calwt, "apply_to": self.apply_to}

    @classmethod
    def from_dict(cls, data: dict) -> "CalTable":
        """Rebuild a table from :meth:`to_dict` output, ignoring unknown keys."""
        known = {"cal_type", "path", "field", "gainfield", "interp", "spwmap", "snr",
                 "step", "calwt", "apply_to"}
        return cls(**{k: v for k, v in data.items() if k in known})

    def __str__(self) -> str:
        return f"CalTable({self.cal_type}, field={self.field!r}, snr={self.snr:.1f})"


@dataclass
class ScanSNRSurvey:
    """Per-scan, per-antenna, per-polarization fringe signal-to-noise on the calibrators.

    Produced by a backend's ``calibrate.scan_snr()`` (a short fringe fit over the
    central channels of every calibrator scan) and consumed by the diagnostics
    plots and by scan / reference-antenna selection. All values are plain floats
    so the survey stays JSON-serializable; ``nan`` marks an antenna that was
    absent from a scan or whose solution failed.

    Parameters
    ----------
    project_code : str
        Project the survey belongs to.
    scan_numbers : list of int
        Scan identifiers, one per row of each SNR matrix.
    scan_sources : list of str
        Source observed in each scan (parallel to ``scan_numbers``).
    antennas : list of str
        Antenna codes, one per column of each SNR matrix.
    snr : dict
        Mapping polarization label (e.g. ``"RR"``) -> matrix of shape
        ``(n_scans, n_antennas)`` as nested lists.
    channel_fraction : float
        Fraction of central channels used in the fringe fit.
    refant : str
        Reference antenna used (its own solutions are masked out as ``nan``).
    """

    project_code: str = ""
    scan_numbers: list[int] = dcfield(default_factory=list)
    scan_sources: list[str] = dcfield(default_factory=list)
    antennas: list[str] = dcfield(default_factory=list)
    snr: dict[str, list[list[float]]] = dcfield(default_factory=dict)
    channel_fraction: float = 0.8
    refant: str = ""

    @property
    def polarizations(self) -> list[str]:
        """Polarization labels present in the survey."""
        return list(self.snr)

    def matrix(self, polarization: str) -> list[list[float]]:
        """Return the ``(n_scans, n_antennas)`` SNR matrix for one polarization."""
        if polarization not in self.snr:
            raise KeyError(f"no SNR matrix for polarization {polarization!r} "
                           f"(have: {', '.join(self.polarizations) or 'none'})")
        return self.snr[polarization]

    def values_for(self, *, antenna: Optional[str] = None, scan_number: Optional[int] = None,
                   polarization: Optional[str] = None) -> list[float]:
        """Return the finite SNR values matching an antenna / scan / polarization selection."""
        pols = [polarization] if polarization else self.polarizations
        rows = ([self.scan_numbers.index(scan_number)] if scan_number is not None
                else range(len(self.scan_numbers)))
        cols = ([self.antennas.index(antenna)] if antenna else range(len(self.antennas)))
        out = [self.snr[p][r][c] for p in pols for r in rows for c in cols]
        return [v for v in out if v == v]  # drop nan

    def solved_scans(self) -> list[int]:
        """Return the scans with at least one solution: a sampled survey leaves the others all-``nan``."""
        return [scan for row, scan in enumerate(self.scan_numbers)
                if any(value == value for pol in self.polarizations for value in self.snr[pol][row])]

    def median_snr(self, *, antenna: Optional[str] = None, scan_number: Optional[int] = None,
                   polarization: Optional[str] = None) -> float:
        """Return the median finite SNR over a selection (``nan`` if nothing matched)."""
        return _median(self.values_for(antenna=antenna, scan_number=scan_number,
                                       polarization=polarization))

    def rank_scans(self) -> list[tuple[int, float]]:
        """Return ``(scan_number, median_snr)`` pairs, best scan first.

        The median is taken over all antennas and polarizations of the scan, so
        a scan is ranked highly only when the *array as a whole* detected fringes.
        """
        ranked = [(scan, self.median_snr(scan_number=scan)) for scan in self.scan_numbers]
        return sorted([r for r in ranked if r[1] == r[1]], key=lambda r: r[1], reverse=True)

    def rank_antennas(self) -> list[tuple[str, float]]:
        """Return ``(antenna, median_snr)`` pairs, most sensitive antenna first.

        The SNR of an antenna is that of its better polarization: a station with
        one dead receiver channel is as good as its working one, and must not be
        ranked (or rejected) on the median of a signal and a non-detection.
        """
        ranked = []
        for ant in self.antennas:
            per_hand = [self.median_snr(antenna=ant, polarization=pol) for pol in self.polarizations]
            per_hand = [value for value in per_hand if value == value]
            ranked.append((ant, max(per_hand) if per_hand else float("nan")))
        return sorted([r for r in ranked if r[1] == r[1]], key=lambda r: r[1], reverse=True)

    def rank_sources(self) -> list[tuple[str, float, int]]:
        """Return ``(source, array SNR, antennas detected)`` per surveyed source, best first.

        The array SNR of a source is the median, over every surveyed antenna
        except the reference one(s), of that antenna's *best* fringe SNR on the
        source — counting an antenna the source never detected as zero. A source
        only a few baselines see therefore ranks below one the whole array sees,
        however bright those baselines are: the instrumental delay has to be
        solved for the array, not for its best pair.

        This is what decides which source the instrumental calibration is solved
        on, and which source is the brightest calibrator when the configuration
        declares no roles. "Detected" is not the same as "solvable": the
        instrumental fringe fit needs real signal-to-noise, so a weak source
        where every antenna sits just above the detection threshold must not win
        over a bright one that is a hundred times stronger.

        Returns
        -------
        list of tuple
            ``[(source, array_snr, n_detected), ...]`` ordered by decreasing
            array SNR (then by antennas detected). Empty when nothing was surveyed.
        """
        reference = set(self.refant_names)
        columns = [index for index, name in enumerate(self.antennas) if name not in reference]
        ranked = []
        for source in dict.fromkeys(self.scan_sources):
            rows = [row for row, name in enumerate(self.scan_sources) if name == source]
            best = []
            for column in columns:
                values = [self.snr[pol][row][column] for pol in self.polarizations for row in rows]
                values = [value for value in values if value == value]
                best.append(max(values) if values else 0.0)
            detected = sum(1 for value in best if value > 0.0)
            ranked.append((source, _median(best, default=0.0), detected))
        return sorted(ranked, key=lambda entry: (entry[1], entry[2]), reverse=True)

    def source_of_scan(self) -> dict[int, str]:
        """Return ``{scan_number: source}`` for the surveyed scans."""
        return {int(scan): source for scan, source in zip(self.scan_numbers, self.scan_sources)}

    def restricted_to(self, sources) -> "ScanSNRSurvey":
        """Return a copy holding only the scans on ``sources``.

        A survey over every source already contains the rows a survey of one
        group would produce, so the per-group selection can be made from it
        without repeating the fringe fit — which is the expensive part of
        inspection. The antennas, polarizations and reference antenna are
        unchanged, so the copy ranks and plans exactly like a survey solved on
        that group alone.

        Parameters
        ----------
        sources : iterable of str
            Source names to keep.

        Returns
        -------
        ScanSNRSurvey
            A new survey with the matching rows (empty when none match).
        """
        from dataclasses import replace

        wanted = set(sources)
        rows = [row for row, source in enumerate(self.scan_sources) if source in wanted]
        return replace(self, scan_numbers=[self.scan_numbers[r] for r in rows],
                       scan_sources=[self.scan_sources[r] for r in rows],
                       snr={pol: [matrix[r] for r in rows] for pol, matrix in self.snr.items()})

    @property
    def refant_names(self) -> list[str]:
        """Reference antenna(s) used, as a list (the solve may fall back between scans)."""
        return [name for name in str(self.refant).split(",") if name]

    def per_scan_antenna(self) -> dict[int, dict[str, Optional[float]]]:
        """Return ``{scan_number: {antenna: median SNR over polarizations}}`` (``None`` when absent)."""
        result: dict[int, dict[str, Optional[float]]] = {}
        for row, scan in enumerate(self.scan_numbers):
            per_antenna: dict[str, Optional[float]] = {}
            for col, antenna in enumerate(self.antennas):
                values = [v for v in (self.snr[p][row][col] for p in self.polarizations) if v == v]
                per_antenna[antenna] = _median(values) if values else None
            result[int(scan)] = per_antenna
        return result

    def weak_hands(self, ratio: float = 5.0, *, detection: float = 7.0,
                   min_scans: int = 3) -> dict[str, tuple[str, float]]:
        """Antennas whose one parallel hand is much weaker than the other.

        Both hands of an antenna see the same noise, so the ratio of their
        fringe SNR in a scan is the ratio of their amplitudes. Over the scans
        where the stronger hand is detected (SNR >= ``detection``), the median
        of that ratio decides: a hand ``ratio`` times weaker or more is weak.
        A scan where the weaker hand has no solution counts as an infinite
        ratio, so a dead hand is caught whatever the SNR of the good one.

        Parameters
        ----------
        ratio : float
            Amplitude ratio from which the weaker hand is weak.
        detection : float
            SNR from which the stronger hand counts as detected in a scan.
        min_scans : int
            Fewest scans with the stronger hand detected for a decision.

        Returns
        -------
        dict
            ``{antenna: (weak hand, median ratio)}``, e.g. ``{"CD": ("LL", 11.0)}``.
        """
        hands = [hand for hand in ("RR", "LL") if hand in self.snr]
        if len(hands) < 2:
            return {}
        weak: dict[str, tuple[str, float]] = {}
        for column, name in enumerate(self.antennas):
            for strong, other in ((hands[0], hands[1]), (hands[1], hands[0])):
                ratios = []
                for row in range(len(self.scan_numbers)):
                    good, bad = self.snr[strong][row][column], self.snr[other][row][column]
                    if not (good == good and good >= detection):
                        continue
                    ratios.append(good / bad if bad == bad and bad > 0 else math.inf)
                if len(ratios) >= min_scans:
                    middle = _median(ratios)
                    if middle >= ratio:
                        weak[name] = (other, middle)
                        break
        return weak

    def dead_hands(self, *, detection: float = 7.0, min_scans: int = 3) -> dict[str, tuple[str, float, float]]:
        """Antennas with one parallel hand that never rises above the noise while the other is detected.

        Over the scans where one hand of an antenna is detected (fringe SNR >= ``detection``), the median
        SNR the other hand has there stays below ``detection`` (the fringe search only found noise peaks), or
        the other hand has no solution in any of them and the antenna is not a reference one (a missing value
        can also be the reference antenna's own solution, so it never counts as zero). Fringe SNRs are not
        compared otherwise - they are not proportional to the amplitude - so a hand that is detected but
        weak is left to the amplitude comparison of the scalar bandpass.

        Returns
        -------
        dict
            ``{antenna: (dead hand, its median SNR, the median SNR of the other)}``.
        """
        hands = [hand for hand in ("RR", "LL") if hand in self.snr]
        if len(hands) < 2:
            return {}
        reference = set(self.refant_names)
        dead: dict[str, tuple[str, float, float]] = {}
        for column, name in enumerate(self.antennas):
            for strong, other in ((hands[0], hands[1]), (hands[1], hands[0])):
                pairs = []
                for row in range(len(self.scan_numbers)):
                    good, bad = self.snr[strong][row][column], self.snr[other][row][column]
                    if good == good and good >= detection:
                        pairs.append((good, bad))
                if len(pairs) < min_scans:
                    continue
                finite = [bad for _, bad in pairs if bad == bad]
                if len(finite) >= min_scans:
                    weak_snr = _median(finite)
                elif not finite and name not in reference:
                    weak_snr = 0.0
                else:
                    continue
                if weak_snr < detection:
                    dead[name] = (other, weak_snr, _median([good for good, _ in pairs]))
                    break
        return dead

    def dead_antennas(self, threshold: float = 3.0) -> list[str]:
        """Return antennas whose median SNR is below ``threshold`` (or entirely absent).

        The reference antenna is never included: its own solutions are a sentinel
        rather than a measurement, so it has no SNR of its own and would always
        look dead — while being, by definition, the best-detected antenna.
        """
        reference = set(self.refant_names)
        dead = []
        for ant in self.antennas:
            if ant in reference:
                continue
            median = self.median_snr(antenna=ant)
            if median != median or median < threshold:
                dead.append(ant)
        return dead

    def __str__(self) -> str:
        return (f"ScanSNRSurvey({self.project_code}: {len(self.scan_numbers)} scans x "
                f"{len(self.antennas)} antennas x {len(self.polarizations)} pols)")


@dataclass
class ObsMetadata:
    """Aggregate metadata for a single observation (one project code).

    Parameters
    ----------
    project_code : str
        Project code.
    obs_date : datetime.date, optional
        Observing date.
    time_range : tuple of float
        ``(start_mjd_sec, end_mjd_sec)``.
    antennas : dict
        Mapping antenna code -> :class:`Antenna`.
    scans : list of Scan
        All scans.
    freq_setup : FreqSetup
        Frequency setup.
    source_names : list of str
        Names of sources present in the data.
    source_coords : dict
        Mapping source name -> ``(ra_deg, dec_deg)`` as read from the data.
    source_ids : dict
        Mapping source name -> FIELD_ID in the data (empty when the backend
        cannot report it).
    snr_survey : ScanSNRSurvey, optional
        Per-scan fringe SNR survey, once ``calibrate.scan_snr()`` has run.
    """

    project_code: str = ""
    obs_date: Optional[dt.date] = None
    time_range: tuple[float, float] = (0.0, 0.0)
    antennas: dict[str, Antenna] = dcfield(default_factory=dict)
    scans: list[Scan] = dcfield(default_factory=list)
    freq_setup: FreqSetup = dcfield(default_factory=FreqSetup)
    source_names: list[str] = dcfield(default_factory=list)
    source_coords: dict[str, tuple[float, float]] = dcfield(default_factory=dict)
    source_ids: dict[str, int] = dcfield(default_factory=dict)
    snr_survey: Optional[ScanSNRSurvey] = None

    @property
    def n_antennas(self) -> int:
        """Number of antennas."""
        return len(self.antennas)

    @property
    def n_scans(self) -> int:
        """Number of scans."""
        return len(self.scans)

    @property
    def observed_antennas(self) -> list[Antenna]:
        """Antennas that actually produced data, in table order."""
        return [a for a in self.antennas.values() if a.observed]

    @property
    def duration_hours(self) -> float:
        """Total span of the observation in hours."""
        return (self.time_range[1] - self.time_range[0]) / 3600.0

    def baseline_lengths(self) -> dict[tuple[str, str], float]:
        """Return the projected-free geometric length in metres of every antenna pair.

        Only antennas with a non-zero ITRF position and actual data are included,
        so the result reflects the array as observed rather than as scheduled.
        """
        usable = [a for a in self.antennas.values() if a.observed and any(a.position)]
        lengths: dict[tuple[str, str], float] = {}
        for first, second in itertools.combinations(usable, 2):
            offset = [p - q for p, q in zip(first.position, second.position)]
            lengths[(first.name, second.name)] = math.sqrt(sum(v * v for v in offset))
        return lengths

    @property
    def max_baseline(self) -> float:
        """Longest baseline in metres (0.0 if positions are unknown)."""
        lengths = self.baseline_lengths()
        return max(lengths.values()) if lengths else 0.0

    @property
    def min_baseline(self) -> float:
        """Shortest baseline in metres (0.0 if positions are unknown)."""
        lengths = self.baseline_lengths()
        return min(lengths.values()) if lengths else 0.0

    @property
    def resolution_mas(self) -> float:
        """Approximate synthesised-beam FWHM in mas: lambda / max_baseline.

        Returns 0.0 when the longest baseline or the reference frequency is unknown.
        """
        if not self.max_baseline or not self.freq_setup.ref_freq:
            return 0.0
        wavelength = _C_M_S / self.freq_setup.ref_freq
        return math.degrees(wavelength / self.max_baseline) * 3.6e6

    @property
    def largest_angular_scale_mas(self) -> float:
        """Approximate largest recoverable angular scale in mas: lambda / min_baseline."""
        if not self.min_baseline or not self.freq_setup.ref_freq:
            return 0.0
        wavelength = _C_M_S / self.freq_setup.ref_freq
        return math.degrees(wavelength / self.min_baseline) * 3.6e6

    def scans_for_source(self, source: str) -> list[Scan]:
        """Return all scans on a given source."""
        return [s for s in self.scans if s.source == source]

    def time_on_source(self, source: str) -> float:
        """Return the total on-source time in seconds for a given source."""
        return sum(s.duration_sec for s in self.scans_for_source(source))

    def antenna_scan_matrix(self) -> dict[str, list[bool]]:
        """Return ``{antenna: [participated_in_scan_0, ...]}`` over all scans."""
        return {name: [name in scan.antennas for scan in self.scans] for name in self.antennas}

    def antennas_per_subband(self) -> dict[int, list[str]]:
        """Return ``{subband index: [antennas that recorded it]}`` over the antennas with data.

        An antenna whose participation was never determined (empty :attr:`Antenna.subbands`)
        counts as having recorded every subband, so a backend that cannot report participation
        leaves the whole band usable.
        """
        per_subband: dict[int, list[str]] = {spw: [] for spw in range(self.freq_setup.n_subbands)}
        for antenna in self.observed_antennas:
            for spw in antenna.subbands or tuple(per_subband):
                if spw in per_subband:
                    per_subband[spw].append(antenna.name)
        return per_subband

    @property
    def usable_subbands(self) -> tuple[int, ...]:
        """Subbands at least two antennas recorded, i.e. the ones that carry a baseline.

        A subband a single antenna recorded has no cross-correlation at all: fringe-fitting it
        cannot produce a solution, and pooling it into a multi-band solve only widens the band
        the delay is referenced to. Heterogeneous arrays where one station records a single edge
        subband therefore have a usable band narrower than the recorded one. Empty when the
        number of subbands is unknown.
        """
        return tuple(spw for spw, names in self.antennas_per_subband().items() if len(names) >= 2)

    def min_baselines_per_antenna(self, default: int = 4) -> int:
        """``minblperant`` a gain or bandpass solve can afford in every usable subband.

        CASA's default of 4 baselines per antenna cannot be met in a subband fewer than five
        antennas recorded, and a single ``minblperant`` applies to every subband of the solve: on a
        heterogeneous array the default silently leaves those subbands without a solution, and
        applying the table then flags them for everyone. Returns ``default`` on a homogeneous array.
        """
        counts = [len(names) for spw, names in self.antennas_per_subband().items() if spw in self.usable_subbands]
        return max(1, min([int(default)] + [count - 1 for count in counts]))

    @property
    def unusable_subbands(self) -> tuple[int, ...]:
        """Subbands fewer than two antennas recorded (no baseline); empty for a homogeneous array."""
        usable = set(self.usable_subbands)
        return tuple(spw for spw in range(self.freq_setup.n_subbands) if spw not in usable)

    def to_dict(self) -> dict:
        """Serialise to plain JSON types (the SNR survey reloads from its caltable instead)."""
        return {"project_code": self.project_code,
                "obs_date": self.obs_date.isoformat() if self.obs_date else None,
                "time_range": list(self.time_range),
                "antennas": {name: a.to_dict() for name, a in self.antennas.items()},
                "scans": [s.to_dict() for s in self.scans],
                "freq_setup": self.freq_setup.to_dict(), "source_names": list(self.source_names),
                "source_coords": {k: list(v) for k, v in self.source_coords.items()},
                "source_ids": dict(self.source_ids)}

    @classmethod
    def from_dict(cls, data: dict) -> "ObsMetadata":
        """Rebuild from :meth:`to_dict` output."""
        obs_date = data.get("obs_date")
        return cls(project_code=data.get("project_code", ""),
                   obs_date=dt.date.fromisoformat(obs_date) if obs_date else None,
                   time_range=tuple(data.get("time_range", (0.0, 0.0))),
                   antennas={n: Antenna.from_dict(a) for n, a in data.get("antennas", {}).items()},
                   scans=[Scan.from_dict(s) for s in data.get("scans", [])],
                   freq_setup=FreqSetup.from_dict(data.get("freq_setup", {})),
                   source_names=list(data.get("source_names", [])),
                   source_coords={k: tuple(v) for k, v in data.get("source_coords", {}).items()},
                   source_ids={k: int(v) for k, v in data.get("source_ids", {}).items()})
