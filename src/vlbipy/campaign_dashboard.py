"""HTML pages of a multi-epoch campaign: the epochs of every source side by side.

Written to ``<campaign directory>/combined/html`` (next to ``<name>.campaign.json``) by
:meth:`vlbipy.VLBIObs.report` when a run has two or more epochs, and by ``vlbipy report`` with several
projects. Everything is read from what the epochs left on disk (their ``html/dashboard.json``, images,
``*.search.json`` and plots), so the pages can be rebuilt after the measurement sets are gone.

Four pages:

* **Images** - one sub-tab per source (targets first, then check sources and calibrators): a row per epoch
  (and one for the combined data) and a column per robust value. Every panel of a source covers the same
  piece of sky, in mas from the position the source was correlated at, so a source that moves from epoch to
  epoch moves across the rows.
* **Calibration** - the same layout with the final calibrated-data plots of each epoch: amplitude against
  uv distance, amplitude and phase against time and against frequency.
* **Light curves** - flux density of the targets, check sources and phase calibrators against time.
* **Astrometry** - the position of each target, phase calibrator and check source per epoch, with the
  uncertainty its image allows (beam / 2 SNR along each axis), and a linear fit (proper motion) from three
  epochs on.

The epochs share one colour scale, sequential in time (:data:`EPOCH_CMAP`), on every page.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Optional

import numpy as np

from .comments import is_tentative
from .dashboard import CSS, JS, relative_href
from .logging_utils import get_logger

logger = get_logger()

#: Pages of the campaign site: (file stem, tab label).
CAMPAIGN_PAGES: list[tuple[str, str]] = [("index", "Images"), ("calibration", "Calibration"),
                                         ("lightcurves", "Light curves"), ("astrometry", "Astrometry")]
#: Sequential colour map of the epochs (dark = first, bright = last), the same on every page.
EPOCH_CMAP = "viridis"
#: Part of the colour map used, so that neither end is too pale or too dark to read on the pages.
EPOCH_CMAP_RANGE = (0.0, 0.88)
#: Fractional amplitude-calibration uncertainty added in quadrature to the statistical flux error.
FLUX_SYSTEMATIC = 0.10
#: Upper limit, in image rms, of a source the search did not detect.
UPPER_LIMIT_SIGMA = 5.0
#: Half-size of the image panels: at least this many beams (the largest beam of the source's images).
PANEL_MIN_BEAMS = 6.0
#: ... and the spread of the positions plus this many beams.
PANEL_MARGIN_BEAMS = 4.0
#: Resolution of the image panels and of the light-curve and astrometry figures (set here: a matplotlib style
#: with a high ``savefig.dpi`` made every panel a megabyte).
PANEL_DPI, FIGURE_DPI = 130, 150
#: Order of the roles on the pages.
ROLE_ORDER = ("target", "checksource", "phasecal", "fringefinder", "ampcal", "polcal", "other")
ROLE_TITLES = {"target": "Target", "checksource": "Check source", "phasecal": "Phase calibrator",
               "fringefinder": "Fringe finder", "ampcal": "Amplitude calibrator",
               "polcal": "Polarization calibrator", "other": "Other"}
#: Final calibrated-data plots of an epoch, per source (first match wins): (column title, patterns).
CALIBRATION_PLOTS: list[tuple[str, list[str]]] = [
    ("Amplitude vs uv distance", ["{code}.final.radplot.{src}.png", "{code}.calibrated.radplot.{src}.png"]),
    ("Amplitude and phase vs time", ["{code}.final_{src}.timeseries.png", "{code}.calibrated_{src}.timeseries.png"]),
    ("Amplitude and phase vs frequency", ["{code}.final_{src}.spectrum.png", "{code}.calibrated_{src}.spectrum.png"]),
]

EXTRA_CSS = """
.epochs{display:flex;flex-direction:column;gap:2px;margin-top:18px;border-top:1px solid var(--border);padding-top:12px}
.epochs a{display:flex;align-items:center;gap:8px;padding:4px 12px;border-radius:6px;color:var(--ink);font-size:12.5px}
.epochs a:hover{background:var(--panel)}
.swatch{display:inline-block;width:11px;height:11px;border-radius:3px;flex:none}
.erow{display:grid;grid-template-columns:150px repeat(var(--ncol),minmax(0,1fr));gap:10px;align-items:start;
  margin:10px 0}
.erow .elabel{padding-top:6px;font-size:13px}
.erow .elabel b{display:flex;align-items:center;gap:7px;font-size:14px}
.erow .elabel .d{color:var(--muted);font-size:12px;margin-top:2px}
.erow .elabel .d a{font-size:12px}
.erow.head{margin:4px 0 -4px}
.erow.head div{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600}
.erow figure figcaption{padding:6px 10px}
.erow .missing{border:1px dashed var(--border);border-radius:12px;color:var(--muted);font-size:12.5px;
  padding:16px;text-align:center;font-style:italic}
td.ecell{display:flex;align-items:center;gap:7px}
.lcfig{max-width:860px;margin:10px 0 12px}
@media (max-width:820px){.erow{grid-template-columns:1fr}.erow.head{display:none}}
"""


# -- what the epochs left on disk ------------------------------------------------------------------

@dataclass
class Epoch:
    """One epoch of the campaign, as its products on disk describe it."""
    code: str
    work_dir: Path
    mjd: Optional[float] = None
    date: str = ""
    sources: dict = field(default_factory=dict)     # name -> {"role", "ra_deg", "dec_deg"}

    @property
    def year(self) -> Optional[float]:
        """Decimal year of the middle of the observation."""
        if self.mjd is None:
            return None
        from astropy.time import Time
        return float(Time(self.mjd, format="mjd").decimalyear)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _mjd_from_summary(work_dir: Path) -> Optional[float]:
    """Middle of the ``Time range: MJD a - b`` line of ``summary.md`` (dashboards written before the MJD was kept)."""
    try:
        text = (work_dir / "summary.md").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"Time range:\s*MJD\s*([\d.]+)\s*-\s*([\d.]+)", text)
    return (float(match.group(1)) + float(match.group(2))) / 2.0 if match else None


def load_epoch(code: str, work_dir) -> Epoch:
    """The description of one epoch from its ``html/dashboard.json`` (and ``summary.md`` for older ones)."""
    work_dir = Path(work_dir)
    ctx = _read_json(work_dir / "html" / "dashboard.json")
    observation = ctx.get("observation") or {}
    start, end = observation.get("mjd_start"), observation.get("mjd_end")
    mjd = (float(start) + float(end)) / 2.0 if start is not None and end is not None else _mjd_from_summary(work_dir)
    sources = {}
    for row in ctx.get("sources") or []:
        sources[str(row.get("name"))] = {"role": str(row.get("type") or "other"), "ra_deg": row.get("ra_deg"),
                                         "dec_deg": row.get("dec_deg")}
    for entry in ctx.get("source_results") or []:          # the role the reduction used wins
        name = str(entry.get("source") or "")
        if name:
            sources.setdefault(name, {"role": "other", "ra_deg": None, "dec_deg": None})
            sources[name]["role"] = str(entry.get("role") or sources[name]["role"])
    return Epoch(code=code, work_dir=work_dir, mjd=mjd, date=str(observation.get("date") or ""), sources=sources)


def _image_paths(image_dir: Path, prefix: str) -> dict[float, Path]:
    """``{robust: path}`` of the images ``<prefix>.robust<r>.fits`` in ``image_dir``."""
    found = {}
    for path in Path(image_dir).glob(f"{prefix}.robust*.fits"):
        match = re.fullmatch(re.escape(prefix) + r"\.robust([-+]?\d+(?:\.\d+)?)\.fits", path.name)
        if match:
            found[float(match.group(1))] = path
    return dict(sorted(found.items()))


@dataclass
class SourceEpoch:
    """What one epoch (or the combined data) says about one source."""
    label: str                       # epoch code, or "combined"
    images: dict[float, Path]
    search: dict
    href: str = ""                   # its epoch dashboard

    def _robust0(self) -> dict:
        images = self.search.get("images") or {}
        return images.get("0.0") or next(iter(images.values()), {}) if images else {}

    @property
    def detected(self) -> bool:
        search = self.search.get("search") or {}
        return bool(search.get("detected", True)) and bool(self.model.get("components"))

    @property
    def model(self) -> dict:
        return self._robust0().get("model") or {}

    def brightest(self) -> Optional[int]:
        """Index of the brightest model component (None without a model)."""
        components = self.model.get("components") or []
        fluxes = [float(c.get("flux", 0.0) or 0.0) for c in components]
        return int(np.argmax(fluxes)) if fluxes else None

    def flux(self) -> tuple[Optional[float], Optional[float]]:
        """Total flux density of the model (Jy) and its statistical error (Jy; NaN when not known)."""
        info = self._robust0()
        total = info.get("model_flux")
        if total is None or not self.detected:
            return None, None
        errors = [float(e.get("flux", float("nan"))) for e in self.model.get("errors") or []]
        finite = [e for e in errors if math.isfinite(e)]
        return float(total), (math.sqrt(sum(e * e for e in finite)) if finite else float("nan"))

    def rms(self) -> Optional[float]:
        """The lowest image rms (Jy/beam) of the source's images."""
        values = [float(info.get("rms")) for info in (self.search.get("images") or {}).values()
                  if info.get("rms") and float(info.get("rms")) > 0]
        return min(values) if values else None

    def position(self) -> Optional[dict]:
        """Position of the brightest component: ``ra_deg``, ``dec_deg`` and the formal errors (mas).

        Of a target self-calibrated on itself, that in its phase-referenced image: self-calibration ties the phases
        to its model, not to the phase calibrator."""
        own = ((self.search.get("self_calibration") or {}).get("phase_referenced") or {}).get("model") or {}
        model = own if own.get("positions") else self.model
        fluxes = [float(c.get("flux", 0.0) or 0.0) for c in model.get("components") or []]
        index = int(np.argmax(fluxes)) if fluxes else None
        positions = model.get("positions") or []
        if index is None or index >= len(positions) or not self.detected:
            return None
        return positions[index]


# -- images -----------------------------------------------------------------------------------------

def _epoch_colours(epochs: list[Epoch]) -> dict[str, str]:
    """``{code: hex colour}``: the epochs on :data:`EPOCH_CMAP`, placed by their time (by order when unknown)."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    cmap = colormaps[EPOCH_CMAP]
    years = [e.year for e in epochs]
    if all(y is not None for y in years) and len(epochs) > 1 and max(years) > min(years):
        fractions = [(y - min(years)) / (max(years) - min(years)) for y in years]
    else:
        fractions = [i / max(1, len(epochs) - 1) for i in range(len(epochs))]
    low, high = EPOCH_CMAP_RANGE
    return {e.code: to_hex(cmap(low + f * (high - low))) for e, f in zip(epochs, fractions)}


def _beam_mas(header) -> Optional[tuple[float, float, float]]:
    """Restoring beam (major, minor FWHM in mas, position angle in degrees east of north) of a FITS header."""
    if not header.get("BMAJ") or not header.get("BMIN"):
        return None
    return float(header["BMAJ"]) * 3.6e6, float(header["BMIN"]) * 3.6e6, float(header.get("BPA", 0.0))


def beam_projection(beam: tuple[float, float, float]) -> tuple[float, float]:
    """Extent (FWHM, mas) of a beam ellipse along east and north."""
    major, minor, pa = beam
    phi = math.radians(pa)
    return (math.sqrt((major * math.sin(phi)) ** 2 + (minor * math.cos(phi)) ** 2),
            math.sqrt((major * math.cos(phi)) ** 2 + (minor * math.sin(phi)) ** 2))


def _offsets(ra_deg: float, dec_deg: float, ra0: float, dec0: float) -> tuple[float, float]:
    """East and north offsets (mas) of a position from ``(ra0, dec0)`` (degrees)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    east, north = SkyCoord(ra0 * u.deg, dec0 * u.deg).spherical_offsets_to(SkyCoord(ra_deg * u.deg, dec_deg * u.deg))
    return float(east.to(u.mas).value), float(north.to(u.mas).value)


def read_cutout(path: Path, ra0: float, dec0: float, centre: tuple[float, float], half: float) -> Optional[dict]:
    """The piece of a FITS image within ``half`` mas of ``centre`` (east, north mas from ``(ra0, dec0)``).

    Returns
    -------
    dict or None
        ``data`` (2-D, rows north), ``extent`` (east left to right, north bottom to top, mas, for ``imshow``),
        ``beam`` (:func:`_beam_mas`), ``east``/``north`` (offset of every column / row), ``noise`` (robust rms of
        the whole image, Jy/beam). None when the box is outside the image or the file cannot be read.
    """
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    import astropy.units as u
    try:
        with fits.open(path, memmap=True) as hdul:
            header = hdul[0].header
            data = hdul[0].data
            while data is not None and data.ndim > 2:
                data = data[0]
            if data is None:
                return None
            wcs = WCS(header).celestial
            xr, yr = (float(v) for v in wcs.world_to_pixel(SkyCoord(ra0 * u.deg, dec0 * u.deg)))
            dx, dy = float(header["CDELT1"]) * 3.6e6, float(header["CDELT2"]) * 3.6e6
            xc, yc = xr + centre[0] / dx, yr + centre[1] / dy
            nx, ny = abs(half / dx), abs(half / dy)
            x0, x1 = max(0, int(math.floor(xc - nx))), min(data.shape[1], int(math.ceil(xc + nx)) + 1)
            y0, y1 = max(0, int(math.floor(yc - ny))), min(data.shape[0], int(math.ceil(yc + ny)) + 1)
            if x1 - x0 < 2 or y1 - y0 < 2:
                return None
            cut = np.array(data[y0:y1, x0:x1], dtype=float)
            step = max(1, min(data.shape) // 512)
            sample = np.asarray(data[::step, ::step], dtype=float)
            sample = sample[np.isfinite(sample)]
            noise = float(1.4826 * np.median(np.abs(sample - np.median(sample)))) if sample.size else float("nan")
            beam = _beam_mas(header)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.debug("campaign pages: could not read {} ({})", path, exc)
        return None
    east = (np.arange(x0, x1) - xr) * dx
    north = (np.arange(y0, y1) - yr) * dy
    extent = ((x0 - 0.5 - xr) * dx, (x1 - 0.5 - xr) * dx, (y0 - 0.5 - yr) * dy, (y1 - 0.5 - yr) * dy)
    return {"data": cut, "extent": extent, "beam": beam, "east": east, "north": north, "noise": noise}


def source_snr(cutout: dict, rms: Optional[float], at: tuple[float, float]) -> Optional[float]:
    """SNR of the brightest pixel within one beam of ``at`` (east, north mas) in a cutout."""
    if cutout is None or cutout.get("beam") is None:
        return None
    noise = rms if rms and rms > 0 else cutout.get("noise")
    if not noise or not math.isfinite(noise):
        return None
    radius = cutout["beam"][0]
    ee, nn = np.meshgrid(cutout["east"], cutout["north"])
    near = (ee - at[0]) ** 2 + (nn - at[1]) ** 2 <= radius ** 2
    if not near.any():
        return None
    return float(np.nanmax(cutout["data"][near])) / noise


def render_panel(cutout: Optional[dict], out_png: Path, *, title: str, rms: Optional[float], colour: str,
                 box: tuple[float, float, float]) -> bool:
    """Draw one image panel (colour, contours at 3 sigma x 2^n, beam) to ``out_png``; False when there is nothing.

    ``box``: (east, north, half-size) in mas, the same for every panel of a source.
    """
    if cutout is None:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from astropy.visualization import AsinhStretch, ImageNormalize
    data = cutout["data"]
    noise = rms if rms and rms > 0 else cutout["noise"]
    peak = float(np.nanmax(data)) if np.isfinite(data).any() else 0.0
    top = max(peak, 6.0 * noise) if noise and math.isfinite(noise) else peak
    fig, ax = plt.subplots(figsize=(3.4, 3.4), dpi=110)
    norm = ImageNormalize(vmin=-2.0 * noise if noise else None, vmax=top, stretch=AsinhStretch(0.1))
    ax.imshow(data, origin="lower", extent=cutout["extent"], cmap="inferno", norm=norm, interpolation="nearest")
    if noise and math.isfinite(noise) and peak > 3.0 * noise:
        levels = [3.0 * noise * 2 ** k for k in range(0, 30) if 3.0 * noise * 2 ** k < peak]
        ax.contour(cutout["east"], cutout["north"], data, levels=levels, colors="white", linewidths=0.5, alpha=0.8)
        ax.contour(cutout["east"], cutout["north"], data, levels=[-3.0 * noise], colors="white", linewidths=0.5,
                   linestyles="dashed", alpha=0.6)
    east, north, half = box
    ax.set_xlim(east + half, east - half)
    ax.set_ylim(north - half, north + half)
    if cutout.get("beam"):
        major, minor, pa = cutout["beam"]
        corner = (east + half - 0.12 * half - major / 2, north - half + 0.12 * half + major / 2)
        ax.add_patch(Ellipse(corner, width=minor, height=major, angle=-pa, facecolor="none", edgecolor="white",
                             hatch="////", linewidth=0.8))
    ax.plot(0, 0, marker="+", color="#7fdcff", markersize=9, mew=1.0)        # the correlated position
    ax.set_xlabel("East (mas)", fontsize=8)
    ax.set_ylabel("North (mas)", fontsize=8)
    ax.tick_params(labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor(colour)
        spine.set_linewidth(2.5)
    stats = (f"peak {peak * 1e3:.3g} mJy/b, rms {noise * 1e6:.3g} \u00b5Jy/b" if noise and math.isfinite(noise)
             else f"peak {peak * 1e3:.3g} mJy/b")
    ax.set_title(f"{title}\n{stats}", fontsize=7.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=PANEL_DPI)
    plt.close(fig)
    return True


def panel_box(rows: list[SourceEpoch], ra0: float, dec0: float, beams: list[float]) -> tuple[float, float, float]:
    """(east, north, half-size) in mas shared by the panels of one source: around its positions in every epoch."""
    points = []
    sizes = []
    for row in rows:
        position = row.position()
        if position is not None:
            points.append(_offsets(position["ra_deg"], position["dec_deg"], ra0, dec0))
            index = row.brightest()
            components = row.model.get("components") or []
            if index is not None and index < len(components):
                sizes.append(abs(float(components[index].get("major", 0.0) or 0.0)))
    beam = max(beams) if beams else 5.0
    if not points:
        return 0.0, 0.0, PANEL_MIN_BEAMS * beam
    east = float(np.median([p[0] for p in points]))
    north = float(np.median([p[1] for p in points]))
    spread = max(max(abs(p[0] - east), abs(p[1] - north)) for p in points)
    half = max(PANEL_MIN_BEAMS * beam, spread + PANEL_MARGIN_BEAMS * beam, 3.0 * max(sizes, default=0.0))
    return east, north, half


# -- fits -------------------------------------------------------------------------------------------

def fit_motion(years: list[float], values: list[float], errors: list[float]) -> Optional[dict]:
    """Weighted straight line ``value = a + mu (t - t0)`` (mas, mas/yr); None with fewer than three points.

    The errors are scaled up by the square root of the reduced chi-squared when it exceeds one (the scatter
    then measures them better than the images do). Returns ``mu``, ``mu_err``, ``t0``, ``a``, ``rms`` (of the
    residuals), ``rchisq``.
    """
    t, v, e = (np.asarray(x, dtype=float) for x in (years, values, errors))
    good = np.isfinite(t) & np.isfinite(v) & np.isfinite(e) & (e > 0)
    if good.sum() < 3 or np.ptp(t[good]) <= 0:
        return None
    t, v, e = t[good], v[good], e[good]
    w = 1.0 / e ** 2
    t0 = float(np.sum(w * t) / np.sum(w))
    design = np.vstack([np.ones_like(t), t - t0]).T
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    a, mu = cov @ (design.T @ (w * v))
    residual = v - (a + mu * (t - t0))
    rchisq = float(np.sum(w * residual ** 2) / (len(t) - 2)) if len(t) > 2 else float("nan")
    scale = math.sqrt(rchisq) if math.isfinite(rchisq) and rchisq > 1 else 1.0
    return {"mu": float(mu), "mu_err": float(math.sqrt(cov[1, 1]) * scale), "a": float(a), "t0": t0,
            "rms": float(np.sqrt(np.mean(residual ** 2))), "rchisq": rchisq}


# -- the pages --------------------------------------------------------------------------------------

@dataclass
class CampaignData:
    """Everything the pages show."""
    name: str
    root: Path                       # the campaign directory (combined/)
    epochs: list[Epoch]
    colours: dict[str, str]
    sources: list[tuple[str, str]]   # (name, role) in display order
    rows: dict[str, list[SourceEpoch]]   # per source: one per epoch that has it, then "combined" if made
    reference: dict[str, tuple[float, float]]   # per source: the correlated position (deg)


def collect_campaign(name: str, root, epochs: list[Epoch]) -> CampaignData:
    """Read every epoch's and the combined products of a campaign."""
    root = Path(root)
    html_dir = root / "html"
    epochs = sorted(epochs, key=lambda e: (e.mjd is None, e.mjd or 0.0, e.code))
    roles: dict[str, str] = {}
    reference: dict[str, tuple[float, float]] = {}
    for epoch in epochs:
        for source, info in epoch.sources.items():
            if info.get("role") and roles.get(source, "other") == "other":
                roles[source] = info["role"]
            if source not in reference and info.get("ra_deg") is not None and info.get("dec_deg") is not None:
                reference[source] = (float(info["ra_deg"]), float(info["dec_deg"]))
    rows: dict[str, list[SourceEpoch]] = {}
    for source in roles:
        for epoch in epochs:
            image_dir = epoch.work_dir / "images"
            prefix = f"{epoch.code}_{source}"
            images = _image_paths(image_dir, prefix)
            search = _read_json(image_dir / f"{prefix}.search.json")
            if images or search:
                rows.setdefault(source, []).append(SourceEpoch(
                    epoch.code, images, search, href=relative_href(epoch.work_dir / "html" / "index.html", html_dir)))
        images = _image_paths(root / "images", f"{name}_{source}")
        if images:
            rows.setdefault(source, []).append(SourceEpoch("combined", images,
                                                           _read_json(root / "images" / f"{name}_{source}.search.json")))
    order = {role: i for i, role in enumerate(ROLE_ORDER)}
    sources = sorted(((s, roles[s]) for s in rows), key=lambda item: (order.get(item[1], len(order)), item[0]))
    return CampaignData(name=name, root=root, epochs=epochs, colours=_epoch_colours(epochs), sources=sources,
                        rows=rows, reference=reference)


def _campaign_page(data: CampaignData, page: str, title: str, blurb: str, body: str) -> str:
    tabs = "".join(f'<a href="{stem}.html"{" class=\"active\"" if stem == page else ""}>{escape(label)}</a>'
                   for stem, label in CAMPAIGN_PAGES)
    epochs = "".join(
        f'<a href="{escape(relative_href(e.work_dir / "html" / "index.html", data.root / "html"))}">'
        f'<span class="swatch" style="background:{data.colours[e.code]}"></span>'
        f'<span class="mono">{escape(e.code)}</span><span class="muted">{escape(e.date)}</span></a>'
        for e in data.epochs)
    name = escape(data.name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} · {escape(title)} · vlbipy</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<div class="wrap">
<aside class="side">
  <div class="brand">vlbipy · <span class="code">{name}</span><small>Campaign · {len(data.epochs)} epochs</small></div>
  <nav class="tabs">{tabs}</nav>
  <nav class="epochs">{epochs}</nav>
  <button class="themetoggle" id="themetoggle">Toggle light / dark</button>
</aside>
<main class="main">
  <p class="eyebrow">Multi-epoch campaign · {name}</p>
  <h1>{escape(title)}</h1>
  <p class="sub">{blurb}</p>
  {body}
</main>
</div>
<div class="lb" id="lb"><img id="lbimg" alt=""><div class="cap" id="lbcap"></div></div>
<script src="dashboard.js"></script>
</body>
</html>
"""


def _subtabs(tabs: list[tuple[str, str, str]]) -> str:
    """Sub-tabs as the epoch dashboards have them (:func:`vlbipy.dashboard._subtabs`)."""
    from .dashboard import _subtabs as subtabs
    return subtabs(tabs)


def _tab_label(name: str, role: str) -> str:
    return f'<span class="badge {escape(role, quote=True)}">{escape(role)}</span> {escape(name)}'


def _panel_id(prefix: str, name: str) -> str:
    return f"{prefix}-{re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-') or 'source'}"


def _figure(path: Path, html_dir: Path, title: str, lazy: bool = True) -> str:
    href = escape(relative_href(path, html_dir))
    loading = ' loading="lazy"' if lazy else ""
    return (f'<figure><button class="imgbtn" data-cap="{escape(title, quote=True)}"><img{loading} '
            f'src="{href}" alt="{escape(title, quote=True)}"></button></figure>')


def _row_label(data: CampaignData, row: SourceEpoch) -> str:
    if row.label == "combined":
        return ('<div class="elabel"><b><span class="swatch" style="background:var(--ink)"></span>All epochs</b>'
                '<div class="d">combined data</div></div>')
    epoch = next(e for e in data.epochs if e.code == row.label)
    link = f' · <a href="{escape(row.href)}">dashboard</a>' if row.href else ""
    return (f'<div class="elabel"><b><span class="swatch" style="background:{data.colours[epoch.code]}"></span>'
            f'<span class="mono">{escape(epoch.code)}</span></b><div class="d">{escape(epoch.date)}{link}</div></div>')


def _grid(columns: list[str], rows: list[str]) -> str:
    head = "".join(f"<div>{escape(c)}</div>" for c in columns)
    style = f' style="--ncol:{len(columns)}"'
    return (f'<div class="erow head"{style}><div></div>{head}</div>'
            + "".join(f'<div class="erow"{style}>{row}</div>' for row in rows))


def render_images(data: CampaignData) -> str:
    """Images page: per source, a row per epoch (and the combined data) and a column per robust value."""
    html_dir = data.root / "html"
    tabs = []
    for source, role in data.sources:
        rows = data.rows[source]
        ra0, dec0 = data.reference.get(source, (None, None))
        robusts = sorted({r for row in rows for r in row.images})
        if ra0 is None or not robusts:
            continue
        beams = []
        for row in rows:
            for path in row.images.values():
                try:
                    from astropy.io import fits
                    beam = _beam_mas(fits.getheader(path))
                except (OSError, ValueError):
                    beam = None
                if beam:
                    beams.append(beam[0])
        box = panel_box(rows, ra0, dec0, beams)
        html_rows = []
        for row in rows:
            colour = data.colours.get(row.label, "#15222c")
            cells = []
            for robust in robusts:
                path = row.images.get(robust)
                info = ((row.search.get("images") or {}).get(f"{robust:.1f}") or
                        (row.search.get("images") or {}).get(str(robust)) or {})
                out = html_dir / "img" / source / f"{row.label}.robust{robust:g}.png"
                cutout = read_cutout(path, ra0, dec0, box[:2], box[2] * 1.05) if path else None
                title = f"{source} · {row.label} · robust {robust:g}"
                if path and render_panel(cutout, out, title=title, rms=info.get("rms"), colour=colour, box=box):
                    cells.append(_figure(out, html_dir, title))
                else:
                    cells.append('<div class="missing">no image</div>')
            html_rows.append(_row_label(data, row) + "".join(cells))
        body = _grid([f"robust {r:g}" for r in robusts], html_rows)
        tabs.append((_panel_id("img", source), _tab_label(source, role), body))
    if not tabs:
        return '<p class="empty">No images yet.</p>'
    return _subtabs(tabs)


def render_calibration(data: CampaignData) -> str:
    """Calibration page: per source, the final calibrated-data plots of every epoch, one epoch per row."""
    html_dir = data.root / "html"
    tabs = []
    for source, role in data.sources:
        html_rows = []
        for row in data.rows[source]:
            if row.label == "combined":
                continue
            epoch = next(e for e in data.epochs if e.code == row.label)
            plot_dir = epoch.work_dir / "plots" / "calibrated"
            cells = []
            for title, patterns in CALIBRATION_PLOTS:
                path = next((plot_dir / p.format(code=epoch.code, src=source) for p in patterns
                             if (plot_dir / p.format(code=epoch.code, src=source)).is_file()), None)
                cells.append(_figure(path, html_dir, f"{source} · {epoch.code} · {title}") if path
                             else '<div class="missing">no plot</div>')
            html_rows.append(_row_label(data, row) + "".join(cells))
        if html_rows:
            tabs.append((_panel_id("cal", source), _tab_label(source, role),
                         _grid([title for title, _ in CALIBRATION_PLOTS], html_rows)))
    return _subtabs(tabs) if tabs else '<p class="empty">No calibrated-data plots yet.</p>'


def _date_axis(ax) -> None:
    ax.set_xlabel("Epoch (year)", fontsize=9)
    ax.ticklabel_format(axis="x", useOffset=False)


def _epoch_colourbar(fig, ax, data: CampaignData) -> None:
    """Colour bar of the epochs (time on :data:`EPOCH_CMAP`)."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    years = [e.year for e in data.epochs if e.year is not None]
    if len(years) < 2:
        return
    low, high = EPOCH_CMAP_RANGE
    cmap = ListedColormap(colormaps[EPOCH_CMAP](np.linspace(low, high, 256)))
    bar = fig.colorbar(ScalarMappable(norm=Normalize(min(years), max(years)), cmap=cmap), ax=ax, pad=0.02)
    bar.set_label("Epoch (year)", fontsize=8)
    bar.ax.tick_params(labelsize=7)


def lightcurve_points(data: CampaignData, source: str) -> list[dict]:
    """Per epoch: ``code``, ``year``, ``flux`` (Jy), ``error`` (Jy, statistical and :data:`FLUX_SYSTEMATIC` in
    quadrature), ``stat`` (Jy) or ``limit`` (Jy, for an epoch the source was not detected in; ``tentative`` is then the
    SNR of its peak in the search map when that is a tentative weak detection)."""
    points = []
    for row in data.rows.get(source, []):
        if row.label == "combined":
            continue
        epoch = next(e for e in data.epochs if e.code == row.label)
        flux, stat = row.flux()
        rms = row.rms()
        entry = {"code": epoch.code, "year": epoch.year, "date": epoch.date, "rms": rms}
        if flux is not None:
            stat_err = stat if stat is not None and math.isfinite(stat) else (rms or 0.0)
            entry.update(flux=flux, stat=stat_err, error=math.hypot(stat_err, FLUX_SYSTEMATIC * flux))
        elif rms:
            entry["limit"] = UPPER_LIMIT_SIGMA * rms
            search = row.search.get("search") or {}
            if is_tentative(search):
                entry["tentative"] = float(search["snr"])
        points.append(entry)
    return points


def render_lightcurves(data: CampaignData) -> str:
    """Light curves page: flux density against time of the targets, check sources and phase calibrators."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    html_dir = data.root / "html"
    blocks = []
    for source, role in data.sources:
        if role not in ("target", "checksource", "phasecal"):
            continue
        points = lightcurve_points(data, source)
        if not any("flux" in p or "limit" in p for p in points):
            continue
        scale, unit = (1e3, "mJy") if max((p.get("flux") or p.get("limit") or 0.0) for p in points) < 0.1 else (1.0, "Jy")
        fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=110)
        years = [p["year"] for p in points if p.get("year") is not None]
        for p in points:
            if p.get("year") is None:
                continue
            colour = data.colours[p["code"]]
            if "flux" in p:
                ax.errorbar(p["year"], p["flux"] * scale, yerr=p["error"] * scale, fmt="o", color=colour,
                            ecolor=colour, capsize=3, markersize=7, markeredgecolor="black", markeredgewidth=0.5)
            else:
                ax.errorbar(p["year"], p["limit"] * scale, yerr=0.25 * p["limit"] * scale, uplims=True, fmt="v",
                            color=colour, markersize=7, markeredgecolor="black", markeredgewidth=0.5)
        if len(years) > 1:
            pad = 0.06 * (max(years) - min(years))
            ax.set_xlim(min(years) - pad, max(years) + pad)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"Flux density ({unit})", fontsize=9)
        _date_axis(ax)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        ax.set_title(f"{source} ({ROLE_TITLES.get(role, role)})", fontsize=10)
        _epoch_colourbar(fig, ax, data)
        fig.tight_layout()
        out = html_dir / "img" / "lightcurves" / f"{source}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=FIGURE_DPI)
        plt.close(fig)
        table_rows = []
        for p in points:
            if "flux" in p:
                value = f'{p["flux"] * scale:.4g} ± {p["error"] * scale:.2g} <span class="muted">(stat. {p["stat"] * scale:.2g})</span>'
            elif "limit" in p:
                found = (f'tentative weak detection at {p["tentative"]:.1f}σ' if "tentative" in p else "not detected")
                value = f'&lt; {p["limit"] * scale:.3g} <span class="muted">({UPPER_LIMIT_SIGMA:g}σ, {found})</span>'
            else:
                value = "-"
            table_rows.append(f'<tr><td class="ecell"><span class="swatch" style="background:{data.colours[p["code"]]}">'
                              f'</span><span class="mono">{escape(p["code"])}</span></td><td>{escape(p["date"])}</td>'
                              f'<td class="num">{p["year"]:.3f}</td><td class="num">{value}</td></tr>'
                              if p.get("year") is not None else "")
        table = ('<div class="tablewrap compact"><table><thead><tr><th>Epoch</th><th>Date</th><th>Year</th>'
                 f'<th>Flux density ({unit})</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table></div>')
        blocks.append(f'<section id="lc-{escape(_panel_id("s", source))}"><h2>{_tab_label(source, role)}</h2>'
                      f'<div class="lcfig">{_figure(out, html_dir, source + " light curve", lazy=False)}</div>'
                      f'{table}</section>')
    if not blocks:
        return '<p class="empty">No flux densities yet.</p>'
    return "".join(blocks)


def astrometry_points(data: CampaignData, source: str) -> list[dict]:
    """Per epoch where the source was detected: ``code``, ``year``, ``east``/``north`` (mas from the correlated
    position), ``east_err``/``north_err`` (beam / 2 SNR along each axis, from the image with the highest SNR at
    the source), ``snr``, ``robust`` of that image, ``formal`` (the model fit's errors, mas), ``ra``/``dec``.
    The combined data, when imaged, come last with ``code`` "combined"."""
    ra0, dec0 = data.reference.get(source, (None, None))
    if ra0 is None:
        return []
    points = []
    for row in data.rows.get(source, []):
        position = row.position()
        if position is None:
            continue
        east, north = _offsets(position["ra_deg"], position["dec_deg"], ra0, dec0)
        best = None
        for robust, path in row.images.items():
            info = ((row.search.get("images") or {}).get(f"{robust:.1f}") or {})
            cutout = read_cutout(path, ra0, dec0, (east, north), 3.0 * _beam_or(path, 5.0))
            snr = source_snr(cutout, info.get("rms"), (east, north))
            if snr is not None and cutout.get("beam") and (best is None or snr > best[0]):
                best = (snr, robust, cutout["beam"])
        if best is None:
            continue
        snr, robust, beam = best
        width_e, width_n = beam_projection(beam)
        epoch = next((e for e in data.epochs if e.code == row.label), None)
        points.append({"code": row.label, "year": epoch.year if epoch else None, "date": epoch.date if epoch else "",
                       "east": east, "north": north, "snr": snr, "robust": robust,
                       "east_err": width_e / (2.0 * snr), "north_err": width_n / (2.0 * snr),
                       "formal": (position.get("ra_err_mas"), position.get("dec_err_mas")),
                       "ra": position.get("ra", ""), "dec": position.get("dec", "")})
    return points


def _beam_or(path: Path, default: float) -> float:
    try:
        from astropy.io import fits
        beam = _beam_mas(fits.getheader(path))
    except (OSError, ValueError):
        beam = None
    return beam[0] if beam else default


def render_astrometry(data: CampaignData) -> str:
    """Astrometry page: per source, the positions of every epoch side by side, coloured by time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    html_dir = data.root / "html"
    chosen = [(s, r) for s, r in data.sources if r in ("target", "phasecal", "checksource")]
    panels = []
    for source, role in chosen:
        points = astrometry_points(data, source)
        epochs = [p for p in points if p["code"] != "combined"]
        if not epochs:
            continue
        combined = next((p for p in points if p["code"] == "combined"), None)
        fits = {axis: fit_motion([p["year"] for p in epochs], [p[axis] for p in epochs],
                                 [p[f"{axis}_err"] for p in epochs]) for axis in ("east", "north")}
        fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=110)
        for p in epochs:
            colour = data.colours[p["code"]]
            ax.errorbar(p["east"], p["north"], xerr=p["east_err"], yerr=p["north_err"], fmt="o", color=colour,
                        ecolor=colour, capsize=2, markersize=8, markeredgecolor="black", markeredgewidth=0.5, zorder=3)
        if combined is not None:
            ax.errorbar(combined["east"], combined["north"], xerr=combined["east_err"], yerr=combined["north_err"],
                        fmt="x", color="black", markersize=8, capsize=2, zorder=4, label="all epochs combined")
            ax.legend(fontsize=7, loc="best")
        if fits["east"] and fits["north"] and role != "phasecal":
            years = np.linspace(min(p["year"] for p in epochs), max(p["year"] for p in epochs), 50)
            track_e = fits["east"]["a"] + fits["east"]["mu"] * (years - fits["east"]["t0"])
            track_n = fits["north"]["a"] + fits["north"]["mu"] * (years - fits["north"]["t0"])
            ax.plot(track_e, track_n, color="grey", linewidth=1.0, linestyle="--", zorder=2)
        # Every point with its error bars inside a square box (the same scale east and north).
        lo_e, hi_e = min(p["east"] - p["east_err"] for p in points), max(p["east"] + p["east_err"] for p in points)
        lo_n, hi_n = min(p["north"] - p["north_err"] for p in points), max(p["north"] + p["north_err"] for p in points)
        cx, cy = (lo_e + hi_e) / 2, (lo_n + hi_n) / 2
        half = 0.58 * max(hi_e - lo_e, hi_n - lo_n, 0.05)
        ax.set_xlim(cx + half, cx - half)          # east to the left
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_xlabel("East offset (mas)", fontsize=9)
        ax.set_ylabel("North offset (mas)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        ax.set_title(f"{source} ({ROLE_TITLES.get(role, role)})", fontsize=10)
        _epoch_colourbar(fig, ax, data)
        fig.tight_layout()
        out = html_dir / "img" / "astrometry" / f"{source}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=FIGURE_DPI)
        plt.close(fig)
        rows = []
        for p in points:
            swatch = (f'<span class="swatch" style="background:{data.colours[p["code"]]}"></span>' if p["code"] in data.colours
                      else '<span class="swatch" style="background:var(--ink)"></span>')
            formal = ", ".join(f"{v:.2g}" for v in p["formal"] if v is not None and math.isfinite(v)) or "-"
            rows.append(f'<tr><td class="ecell">{swatch}<span class="mono">{escape(p["code"])}</span></td>'
                        f'<td class="mono">{escape(str(p["ra"]))}</td><td class="mono">{escape(str(p["dec"]))}</td>'
                        f'<td class="num">{p["east"]:+.2f} ± {p["east_err"]:.2f}</td>'
                        f'<td class="num">{p["north"]:+.2f} ± {p["north_err"]:.2f}</td>'
                        f'<td class="num">{p["snr"]:.0f} <span class="muted">(robust {p["robust"]:g})</span></td>'
                        f'<td class="num muted">{formal}</td></tr>')
        table = ('<div class="tablewrap"><table><thead><tr><th>Epoch</th><th>RA</th><th>Dec</th><th>East (mas)</th>'
                 '<th>North (mas)</th><th>Image SNR</th><th>Fit errors (mas)</th></tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table></div>')
        if fits["east"] and fits["north"]:
            e, n = fits["east"], fits["north"]
            total = math.hypot(e["mu"], n["mu"])
            motion = (f'<p class="sub">Linear fit over {len(epochs)} epochs: μ<sub>E</sub> = {e["mu"]:+.2f} ± '
                      f'{e["mu_err"]:.2f} mas/yr, μ<sub>N</sub> = {n["mu"]:+.2f} ± {n["mu_err"]:.2f} mas/yr '
                      f'(|μ| = {total:.2f} mas/yr); residuals {e["rms"]:.2f} mas east, {n["rms"]:.2f} mas north.</p>')
        else:
            motion = '<p class="sub">Fewer than three epochs: no motion fitted.</p>'
        panels.append((source, role, out, motion, table))
    if not panels:
        return '<p class="empty">No positions yet.</p>'
    figures = "".join(f'<div>{_figure(out, html_dir, source + " astrometry", lazy=False)}</div>'
                      for source, _, out, _, _ in panels)
    details = "".join(f'<section id="{escape(_panel_id("ast", source))}"><h2>{_tab_label(source, role)}</h2>{motion}'
                      f'{table}</section>' for source, role, _, motion, table in panels)
    return f'<div class="grid">{figures}</div>{details}'


def build_campaign_dashboard(name: str, root, epochs: list[Epoch]) -> Optional[Path]:
    """Write the campaign pages into ``<root>/html``; return the path of ``index.html`` (None with < 2 epochs)."""
    if len(epochs) < 2:
        return None
    data = collect_campaign(name, root, epochs)
    html_dir = data.root / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    position = ("Offsets are in mas from the position each source was correlated at (the cross in every panel); "
                "east is to the left.")
    pages = {
        "index": ("Images", "Every epoch of a source in one column per Briggs robust value (-2 uniform, +2 natural), "
                  "each row on the same piece of sky. " + position + " Contours at ±3σ × 2<sup>n</sup>; the border "
                  "colour gives the epoch.", render_images(data)),
        "calibration": ("Calibration", "The final calibrated data of every epoch: amplitude against uv distance, and "
                        "amplitude and phase against time and against frequency.", render_calibration(data)),
        "lightcurves": ("Light curves", "Total flux density of the model of each source per epoch. Error bars: the "
                        f"statistical error of the fit and {FLUX_SYSTEMATIC:.0%} of the flux density (amplitude "
                        f"calibration) in quadrature; a triangle is a {UPPER_LIMIT_SIGMA:g}σ upper limit. Sources can "
                        "vary between epochs: only a change shared by every source of one epoch points at its "
                        "calibration.", render_lightcurves(data)),
        "astrometry": ("Astrometry", "Position of the brightest model component per epoch. " + position + " Error "
                       "bars: the beam extent along each axis over twice the SNR of the source in its image (the "
                       "robust value with the highest SNR); the formal errors of the fit are in the tables. The "
                       "phase calibrators are the reference of the phase referencing, so they sit at their correlated "
                       "positions by construction; a check source measures the systematics.",
                       render_astrometry(data)),
    }
    for stem, (title, blurb, body) in pages.items():
        (html_dir / f"{stem}.html").write_text(_campaign_page(data, stem, title, blurb, body), encoding="utf-8")
    (html_dir / "style.css").write_text(CSS + EXTRA_CSS, encoding="utf-8")
    (html_dir / "dashboard.js").write_text(JS, encoding="utf-8")
    logger.info("campaign {}: wrote {} page(s) to {}", name, len(pages), html_dir)
    return html_dir / "index.html"


def build_for_observations(observations: list) -> Optional[Path]:
    """The campaign pages of a run's epochs (:class:`vlbipy.observation.Observation` objects)."""
    observations = [o for o in observations if o._backend.requires_data_files]
    if len(observations) < 2:
        return None
    from .campaign import campaign_dir, campaign_name
    epochs = [load_epoch(o.project_code, o.work_dir) for o in observations]
    return build_campaign_dashboard(campaign_name([o.project_code for o in observations]),
                                    campaign_dir(observations), epochs)
