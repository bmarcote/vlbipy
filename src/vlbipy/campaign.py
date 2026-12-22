"""Multi-epoch combination: a joint calibrator model, per-epoch refinement, combined images.

Every epoch of a campaign is calibrated, self-calibrated and imaged on its own
first. What one epoch cannot give is a good model of the phase calibrator: its
uv coverage is that of a single track, with whatever antennas happened to work
that day. :func:`combine_epochs` uses all of them together:

1. the calibrated data of each phase calibrator are concatenated across the
   epochs (each brought to a common flux level, since calibrators vary) and
   modelled jointly with difmapy (:func:`vlbipy.backends.difmap.joint_model`);
2. each epoch of that calibrator is self-calibrated again against the joint
   model, scaled back to the epoch's own flux density; the resulting gains go
   into that epoch's calibration chain as one more table (``joint_<source>``),
   applied to the same fields as the calibrator's own self-calibration. The
   phase ladder first, then the station amplitudes with ``gscale(bayes=True)``
   against the same fixed model: a calibrator that one track models poorly
   gives amplitude corrections that absorb its structure, and the joint model
   puts every epoch on the same one. An offset within the a-priori accuracy
   (``[selfcal].prior_sigma``) is corrected only as far as it is measured better
   than that, and how much each station depends on the model
   is the uncertainty the epoch's own amplitude step measured (the joint model
   is not rebuilt without each station); ``[selfcal].joint_amplitude = false``
   keeps the epochs' own amplitudes;
3. every epoch is re-split and re-imaged with the refined calibration, and its
   plots of the calibrated data are redrawn;
4. the epochs of every source are concatenated and imaged together, which for
   the target is the deep image of the campaign.

Products go to ``<campaign directory>/combined`` (``data/``, ``selfcal/``,
``images/`` and ``<name>.campaign.json``, the record of all of the above with
the image statistics of every epoch before and after).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from . import products
from .logging_utils import get_logger, warnings
from .models import CalTable

logger = get_logger()


def campaign_name(codes: list[str]) -> str:
    """Name of a campaign: what its project codes have in common (``V589A..D`` -> ``V589``)."""
    prefix = os.path.commonprefix([str(code) for code in codes]).rstrip("_-. ")
    return prefix if len(prefix) >= 2 else "+".join(codes)


def campaign_dir(observations: list) -> Path:
    """Directory of the combined products: ``combined/`` next to the per-epoch working directories."""
    return Path(observations[0].work_dir).resolve().parent / "combined"


def fits_statistics(path: str) -> dict:
    """Peak and noise of a FITS image: ``peak``, ``rms`` (MAD-based, so the source does not count) and their ratio."""
    from astropy.io import fits
    with fits.open(str(path)) as hdul:
        data = np.squeeze(np.asarray(hdul[0].data, dtype=float))
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return {"peak": float("nan"), "rms": float("nan"), "dynamic_range": 0.0}
    rms = 1.4826 * float(np.median(np.abs(finite - np.median(finite))))
    peak = float(finite.max())
    return {"peak": peak, "rms": rms, "dynamic_range": peak / rms if rms > 0 else 0.0}


def epoch_image_statistics(obs) -> dict:
    """``{source: {robust: statistics}}`` of the images an epoch has on disk."""
    stats: dict = {}
    for name in (obs.metadata.source_names if obs.metadata else obs.sources.names):
        images = products.images(Path(obs.work_dir) / "images", obs.project_code, name, obs.source_role(name))
        for robust, path in images.items():
            try:
                stats.setdefault(name, {})[f"{robust:g}"] = fits_statistics(str(path))
            except Exception as exc:  # noqa: BLE001 - statistics are a report, not a product
                logger.debug("could not measure {}: {}", path, exc)
    return stats


def _epoch_flux(obs, source: str) -> Optional[float]:
    """Flux density of ``source`` in this epoch, from the fitted model of its own self-calibration."""
    path = Path(obs.work_dir) / "selfcal" / f"{obs.project_code}.{source}.json"
    try:
        images = json.loads(path.read_text()).get("images", {})
    except (OSError, json.JSONDecodeError):
        return None
    fluxes = [float(info["model_flux"]) for info in images.values() if float(info.get("model_flux", 0.0)) > 0]
    return float(np.median(fluxes)) if fluxes else None


#: A station whose a-priori SEFD (median Tsys / DPFU) in one epoch is this factor away from its median over the
#: epochs has a sensitivity record to check (:func:`sefd_outliers`).
APRIORI_SEFD_FACTOR = 3.0


def sefd_outliers(sefds: dict[str, dict[str, float]], *, factor: float = APRIORI_SEFD_FACTOR) -> dict[str, dict]:
    """Stations whose a-priori SEFD changes between epochs by more than ``factor``.

    A station's sensitivity does not change ten-fold between epochs of a campaign; its a-priori record does when a
    DPFU is typed wrong. V589 (LBA): AT DPFU 0.1 in V589D against 1.0 in V589B/C with the same Tsys (SEFD 640
    against 65 Jy), PA DPFU 4.186 / 1 / 0.1 / 0.1 (SEFD 4 / 15 / 162 / 170 Jy; the raw data give ~40 Jy in every
    epoch, i.e. 0.4186 with the decimal point slipped in V589A).

    Parameters
    ----------
    sefds : dict
        ``{station: {epoch: a-priori SEFD in Jy}}``.

    Returns
    -------
    dict
        ``{station: {"sefd": {epoch: Jy}, "off": {epoch: ratio to the median of the station}}}`` for the stations
        with an epoch more than ``factor`` from their median (with two epochs: when they differ by more than it).
    """
    found = {}
    for station, per_epoch in sefds.items():
        values = {code: float(v) for code, v in per_epoch.items() if v and np.isfinite(v) and v > 0}
        if len(values) < 2:
            continue
        median = float(np.median(list(values.values())))
        off = {code: v / median for code, v in values.items() if v / median > factor or v / median < 1.0 / factor}
        if len(values) == 2 and max(values.values()) / min(values.values()) > factor:
            off = {code: v / median for code, v in values.items()}
        if off:
            found[station] = {"sefd": values, "off": off}
    return found


def apriori_sefds(obs) -> dict[str, float]:
    """``{station: median Tsys / median DPFU}`` of one epoch, from its Tsys table and gain-curve DPFU record (CASA)."""
    from .backends.casa import read_gain_curve_dpfu
    tables = {table.cal_type: table.path for table in obs.gaintables}
    if "tsys" not in tables or "gc" not in tables:
        return {}
    dpfu = read_gain_curve_dpfu(tables["gc"])
    try:
        from .solvers.msio import open_table
        with open_table(tables["tsys"]) as tb:
            values, antennas, flags = tb.getcol("FPARAM"), tb.getcol("ANTENNA1"), tb.getcol("FLAG")
        with open_table(Path(tables["tsys"]) / "ANTENNA") as tb:
            names = list(tb.getcol("NAME"))
    except Exception:  # noqa: BLE001 - no table, or not readable: nothing to compare
        return {}
    out = {}
    for index, name in enumerate(names):
        good = values[antennas == index][~flags[antennas == index]]
        good = good[np.isfinite(good) & (good > 0)]
        sens = [v for per_spw in dpfu.get(name, {}).values() for v in per_spw if v and v > 0]
        if good.size and sens:
            out[name] = float(np.median(good) / np.median(sens))
    return out


def check_apriori_sefd(observations: list) -> dict:
    """Warn about stations whose a-priori SEFD jumps between epochs (:func:`sefd_outliers`); return the record."""
    sefds: dict[str, dict[str, float]] = {}
    for obs in observations:
        for station, value in apriori_sefds(obs).items():
            sefds.setdefault(station, {})[obs.project_code] = value
    found = sefd_outliers(sefds)
    for station, info in found.items():
        warnings.warn(f"{station}: a-priori SEFD (Tsys/DPFU) {', '.join(f'{c} {v:.3g} Jy' for c, v in info['sefd'].items())}"
                      f" - off by {', '.join(f'{c} x{r:.2g}' for c, r in info['off'].items())} against its median over "
                      f"the epochs; a station's sensitivity does not change like that: check its DPFU in the ANTAB "
                      f"(a decimal or x10 slip is typical) before trusting the flux scale")
    return {"sefd_jy": sefds, "outliers": found}


# ----------------------------------------------------------------------------------------------------------------
# Variability between epochs, from the visibilities (no model)
# ----------------------------------------------------------------------------------------------------------------
#: Largest change of a source between epochs, once the changes common to every source are taken out, that is not
#: reported as variability (max / min of its epoch factors).
VARIABILITY_TOLERANCE = 1.3
#: An epoch whose sources all change by more than this factor, together, has its own calibration off.
COMMON_FACTOR_TOLERANCE = 1.15
#: Largest change of the short- against the long-baseline amplitudes of a source in one epoch (relative to the
#: other epochs) that is not reported: beyond it the structure changed - or, in every source of that epoch, the
#: amplitude calibration of its short (or long) baselines.
STRUCTURE_TOLERANCE = 1.25
#: Speed of light [m/s].
_SPEED_OF_LIGHT = 299792458.0
_PARALLEL_HANDS = (5, 8, 9, 12)            # RR, LL, XX, YY


def baseline_amplitudes(ms_path, *, scan_gap: float = 60.0) -> dict:
    """Stokes I amplitude of every baseline of a calibrated single-source measurement set.

    The parallel hands of each row are averaged over its channels with their weights, the rows of a scan of a
    baseline as vectors (the phases of a calibrated calibrator are flat over a scan), and the amplitudes of the
    scans of a baseline give its median. No model is involved.

    Returns
    -------
    dict
        ``{"A1-A2": (median amplitude [Jy], median uv distance [Mlambda], number of scans)}``, the antenna names
        sorted.
    """
    from .casacore_format.table import Table

    with Table(ms_path) as table:
        first = table.parts[0] if table.parts else table

        def sub(name):
            return Table(first.subtable(name))

        with sub("ANTENNA") as handle:
            names = [str(n) for n in handle.getcol("NAME")]
        with sub("DATA_DESCRIPTION") as handle:
            spw_of = np.asarray(handle.getcol("SPECTRAL_WINDOW_ID"))
            pol_of = np.asarray(handle.getcol("POLARIZATION_ID"))
        with sub("SPECTRAL_WINDOW") as handle:
            freq = np.array([np.mean(np.asarray(f, dtype=np.float64)) for f in handle.getcol("CHAN_FREQ")])
        with sub("POLARIZATION") as handle:
            corr = [np.asarray(c).reshape(-1) for c in handle.getcol("CORR_TYPE")]
        ant1, ant2 = np.asarray(table.getcol("ANTENNA1")), np.asarray(table.getcol("ANTENNA2"))
        time = np.asarray(table.getcol("TIME"), dtype=np.float64)
        uvw = np.asarray(table.getcol("UVW"), dtype=np.float64)
        ddid = np.asarray(table.getcol("DATA_DESC_ID"))
        data = np.asarray(table.getcol("DATA"))
        flag = np.asarray(table.getcol("FLAG"), dtype=bool)
        weight = np.asarray(table.getcol("WEIGHT"), dtype=np.float64)
        if "FLAG_ROW" in table.colnames():
            flag |= np.asarray(table.getcol("FLAG_ROW"), dtype=bool)[:, None, None]
    hands = np.zeros((ddid.size, data.shape[-1]), dtype=bool)
    for dd in np.unique(ddid):
        types = corr[int(pol_of[dd])]
        hands[ddid == dd, :types.size] = np.isin(types, _PARALLEL_HANDS)
    w = np.where(flag | ~hands[:, None, :], 0.0, np.broadcast_to(weight[:, None, :], data.shape))
    w = np.where(np.isfinite(data), w, 0.0)
    row_w = w.sum(axis=(1, 2))
    row_v = (np.where(w > 0, data, 0).astype(np.complex128) * w).sum(axis=(1, 2))
    uvd = np.hypot(uvw[:, 0], uvw[:, 1]) * freq[spw_of[ddid]] / _SPEED_OF_LIGHT / 1e6
    times = np.unique(time)
    scan_of_time = np.concatenate([[0], np.cumsum(np.diff(times) > scan_gap)])
    scan = scan_of_time[np.searchsorted(times, time)]
    out = {}
    good = row_w > 0
    for a, b in set(zip(ant1[good].tolist(), ant2[good].tolist())):
        rows = good & (ant1 == a) & (ant2 == b)
        amps, dist = [], []
        for number in np.unique(scan[rows]):
            k = rows & (scan == number)
            amps.append(abs(row_v[k].sum()) / row_w[k].sum())
            dist.append(np.median(uvd[k]))
        key = "-".join(sorted((names[a], names[b])))
        out[key] = (float(np.median(amps)), float(np.median(dist)), len(amps))
    return out


def epoch_factors(per_epoch: dict) -> Optional[dict]:
    """How a source changed between epochs, from :func:`baseline_amplitudes` of each: a robust fit of
    ``log a(epoch, baseline) = log f(epoch) + log S(baseline)`` over the baselines seen in two epochs or more.

    ``f`` is the epoch's flux density relative to the others (geometric mean 1), whatever the structure ``S``
    the baselines see; the residuals tell whether the structure changed: ``trend`` is, per epoch, the
    short-baseline residual over the long-baseline one (split at the median uv distance of the source), 1 when the
    epoch has the shape of the others.

    Returns
    -------
    dict or None
        ``factors``, ``trend``, ``scatter`` (x/ of the residuals) per epoch, ``baselines`` (number used) and
        ``split_mlambda``; None without two epochs sharing a baseline.
    """
    epochs = [code for code, amps in per_epoch.items() if amps]
    rows = [(code, base, float(np.log(amp)), uv) for code in epochs for base, (amp, uv, _) in per_epoch[code].items()
            if amp > 0]
    shared = sorted({base for _, base, _, _ in rows if sum(base in per_epoch[c] for c in epochs) >= 2})
    rows = [row for row in rows if row[1] in shared]
    used = sorted({row[0] for row in rows})
    if len(used) < 2 or not shared:
        return None
    ne, nb = len(used), len(shared)
    design = np.zeros((len(rows) + 1, ne + nb))
    values = np.zeros(len(rows) + 1)
    for index, (code, base, value, _) in enumerate(rows):
        design[index, used.index(code)] = 1.0
        design[index, ne + shared.index(base)] = 1.0
        values[index] = value
    design[-1, :ne] = 1.0                                       # geometric mean of the epoch factors: 1
    weight = np.ones(values.size)
    for _ in range(10):                                         # Cauchy-like reweighting: robust to odd baselines
        solution, *_ = np.linalg.lstsq(design * weight[:, None], values * weight, rcond=None)
        residual = values - design @ solution
        sigma = 1.4826 * float(np.median(np.abs(residual[:-1]))) + 1e-3
        weight[:-1] = 1.0 / np.sqrt(1.0 + (residual[:-1] / (2.0 * sigma)) ** 2)
    uv = np.array([row[3] for row in rows])
    split = float(np.median(uv))
    factors, trend, scatter = {}, {}, {}
    for position, code in enumerate(used):
        mine = np.array([row[0] == code for row in rows])
        factors[code] = float(np.exp(solution[position]))
        scatter[code] = float(np.exp(np.std(residual[:-1][mine])))
        short, long_ = residual[:-1][mine & (uv < split)], residual[:-1][mine & (uv >= split)]
        trend[code] = float(np.exp(np.median(short) - np.median(long_))) if short.size >= 2 and long_.size >= 2 \
            else float("nan")
    return {"factors": factors, "trend": trend, "scatter": scatter, "baselines": nb, "split_mlambda": split}


def variability_findings(per_source: dict, *, tolerance: float = VARIABILITY_TOLERANCE,
                         common_tolerance: float = COMMON_FACTOR_TOLERANCE,
                         structure_tolerance: float = STRUCTURE_TOLERANCE) -> dict:
    """Tell apart sources that changed between epochs from epochs whose calibration changed.

    Calibrators vary (flux density, structure), and a joint model of one assumes they did not, beyond a scale.
    Independent sources do not vary together: what all of them show in one epoch is that epoch's calibration.
    From the :func:`epoch_factors` of every source:

    * the *common factor* of an epoch is the median over the sources of their factors (needs two sources); an
      epoch beyond ``common_tolerance`` has its flux scale off (V589D: x1.27 in two phase calibrators and the
      fringe finder - with a-priori DPFUs that disagree between epochs);
    * a source whose factors, once divided by the common ones, span more than ``tolerance`` varied (V589: the
      fringe finder 1057-797 x2.8; J1346-6024 x1.4, its epoch B +23 %);
    * a source whose short/long-baseline ``trend`` in an epoch is beyond ``structure_tolerance`` changed shape -
      unless two sources or more show it in the same epoch, the same way: then it is that epoch's amplitude
      calibration of its short or long baselines (V589D: x1.35-1.72 in all three calibrators; the multi-component
      models had taken it as extended flux).

    Returns
    -------
    dict
        ``common`` {epoch: factor}, ``variable`` {source: {epoch: own factor}}, ``structure`` {source: {epoch:
        trend}}, ``calibration`` {epoch: {"flux_scale": factor, "short_long": {source: trend}}} and ``messages``.
    """
    usable = {source: info for source, info in per_source.items() if info}
    epochs = sorted({code for info in usable.values() for code in info["factors"]})
    common = {}
    for code in epochs:
        values = [np.log(info["factors"][code]) for info in usable.values() if code in info["factors"]]
        if len(values) >= 2:
            common[code] = float(np.median(values))
    if common:
        offset = float(np.mean(list(common.values())))
        common = {code: float(np.exp(value - offset)) for code, value in common.items()}
    findings = {"common": common, "variable": {}, "structure": {}, "calibration": {}, "messages": []}
    for code, factor in common.items():
        if max(factor, 1.0 / factor) > common_tolerance:
            findings["calibration"].setdefault(code, {})["flux_scale"] = factor
            findings["messages"].append(
                f"{code}: every source is x{factor:.2f} against the other epochs (" + ", ".join(
                    f"{s} x{info['factors'][code]:.2f}" for s, info in usable.items() if code in info["factors"])
                + "): a change common to independent sources is this epoch's flux scale (a-priori DPFU/Tsys), not "
                  "variability; the joint models take it out, the targets' flux densities carry it")
    for source, info in usable.items():
        own = {code: value / common.get(code, 1.0) for code, value in info["factors"].items()}
        if len(own) >= 2 and max(own.values()) / min(own.values()) > tolerance:
            findings["variable"][source] = own
            findings["messages"].append(
                f"{source} varies between epochs beyond their common calibration factors (" + ", ".join(
                    f"{code} x{value:.2f}" for code, value in own.items()) + "): its joint model is the same "
                "structure at every epoch, scaled to each - a time-variable source may not be one model")
    for code in epochs:
        shapes = {source: info["trend"][code] for source, info in usable.items()
                  if code in info["trend"] and np.isfinite(info["trend"][code])}
        off = {source: t for source, t in shapes.items() if max(t, 1.0 / t) > structure_tolerance}
        brighter = {s: t for s, t in off.items() if t > 1}
        fainter = {s: t for s, t in off.items() if t < 1}
        for same in (brighter, fainter):
            if len(same) >= 2:
                findings["calibration"].setdefault(code, {})["short_long"] = same
                findings["messages"].append(
                    f"{code}: the short baselines are " + ("brighter" if same is brighter else "fainter")
                    + " against the long ones than in the other epochs in " + ", ".join(
                        f"{s} (x{t:.2f})" for s, t in same.items()) + ": the same change in independent sources "
                    "is this epoch's amplitude calibration of its short or long baselines, not structure (a "
                    "multi-component model takes it as extended flux)")
            elif len(same) == 1:
                source, value = next(iter(same.items()))
                findings["structure"].setdefault(source, {})[code] = value
                findings["messages"].append(
                    f"{source} in {code}: short against long baselines x{value:.2f} relative to its other epochs, "
                    "alone among the sources: its structure changed; the joint model does not describe this epoch")
    return findings


def check_variability(observations: list, sources: list[str]) -> dict:
    """Measure every ``source`` observed in two epochs or more (:func:`epoch_factors` from the visibilities of its
    split) and warn about what changed between epochs (:func:`variability_findings`); return the record."""
    per_source = {}
    for source in sources:
        having = [obs for obs in observations if _has_source(obs, source)]
        if len(having) < 2:
            continue
        amplitudes = {}
        for obs in having:
            try:
                amplitudes[obs.project_code] = baseline_amplitudes(obs.clean.split_ms(source))
            except Exception as exc:  # noqa: BLE001 - one unreadable split leaves the others
                logger.warning("campaign: cannot read the amplitudes of {} in {} ({})", source, obs.project_code, exc)
        per_source[source] = epoch_factors(amplitudes)
    findings = variability_findings(per_source)
    for source, info in per_source.items():
        if info:
            logger.info("campaign: {} between epochs (visibilities, {} baselines): {}; short/long {}", source,
                        info["baselines"], ", ".join(f"{c} x{v:.2f}" for c, v in info["factors"].items()),
                        ", ".join(f"{c} x{v:.2f}" for c, v in info["trend"].items()))
    for message in findings["messages"]:
        warnings.warn(f"campaign: {message}")
    return {"sources": per_source, **{k: v for k, v in findings.items() if k != "messages"},
            "messages": findings["messages"]}


def _own_model_sigma(obs, source: str) -> dict:
    """Station -> per-IF log-gain uncertainty that the epoch's own amplitude step found for ``source``.

    That step rebuilt its models without each station in turn, so it measured how much each station's gain
    depends on the source model (large for one whose baselines no other station constrains). Against the fixed
    joint model nothing measures it, so :func:`refine_calibrator` carries it over. Empty when there is no report.
    """
    path = Path(obs.work_dir) / "selfcal" / f"{obs.project_code}.{source}.amp.json"
    try:
        report = json.loads(path.read_text())
        sigma, names = report["log_gain"]["sigma"], report["antennas"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if sigma and isinstance(sigma[0], list):
        return {name: [row[a] for row in sigma] for a, name in enumerate(names)}
    return dict(zip(names, sigma))


def _epochs_changed_since(observations: list, report_path: Path) -> list[str]:
    """Project codes whose calibration chain was written after the campaign report.

    The combination itself is the last thing to touch an epoch's chain (it adds
    the ``joint_<source>`` tables) before it writes the report, so a chain newer
    than the report means the epoch was calibrated again since: its combined
    products describe data that no longer exist.
    """
    written = report_path.stat().st_mtime
    changed = []
    for obs in observations:
        chain = obs._caltables_path
        if chain is not None and chain.is_file() and chain.stat().st_mtime > written:
            changed.append(obs.project_code)
    return changed


def joint_model_settings(config: dict) -> dict:
    """Deep calibrator fitting limits, independent of the target's single-component starting policy."""
    from .backends.difmap import imaging_settings
    settings = imaging_settings(config.get("imaging", {}), "calibrator")
    cfg = config.get("selfcal", {})
    settings.update(max_components=int(cfg.get("joint_max_components", 10)),
                    model_rounds=int(cfg.get("joint_model_rounds", 3)))
    return settings


def _campaign_settings(config: dict) -> dict:
    """Scientific settings used to decide whether combined models and images can be reused."""
    from .backends.difmap import imaging_settings, method_keywords
    from .namespaces import _search_settings
    img_cfg, cfg = config.get("imaging", {}), config.get("selfcal", {})
    # The calibrators' own method only when it is set apart: a campaign made before it keeps its policy.
    calibrators = {"calibrators": method_keywords(imaging_settings(img_cfg, "calibrator"))} \
        if img_cfg.get("calibrator_method") else {}
    return {"imaging": {**method_keywords(imaging_settings(img_cfg)), **_search_settings(img_cfg), **calibrators,
                        "robust": [float(value) for value in img_cfg.get("robust", [-2, 0, 2])],
                        "average_channels": bool(img_cfg.get("average_channels", True))},
            "joint": {**method_keywords(joint_model_settings(config)), "solints": cfg.get("solints") or [],
                      "min_improvement": float(cfg.get("min_improvement", 0.002)),
                      "max_bad_fraction": float(cfg.get("max_bad_fraction", 0.25)),
                      "joint_amplitude": bool(cfg.get("joint_amplitude", False)),
                      "prior_sigma": float(cfg.get("prior_sigma", 0.1)),
                      "outlier_sigma": float(cfg.get("outlier_sigma", 1.0))},
            "phase_referencing": config.get("phase_referencing", {})}


def stale_reason(observations: list, report_path: Path, report: dict, settings: Optional[dict] = None) -> str:
    """Why an existing campaign report cannot be reused ("" when it can).

    Rebuild when calibration or scientific settings changed, a combination failed,
    or its calibrated data, fitted models or images are no longer present.
    """
    if "epochs" in report and set(report["epochs"]) != {obs.project_code for obs in observations}:
        return "the campaign epochs changed"
    outdated = _epochs_changed_since(observations, report_path)
    if outdated:
        return f"the calibration of {', '.join(outdated)} changed after the last combination"
    if report.get("failed"):
        return f"the last combination was incomplete ({'; '.join(report['failed'])})"
    if settings is not None and report.get("settings") != settings:
        return "the combined-model or imaging settings changed"
    if not report.get("combined"):
        return "no combined images were recorded"
    for source, record in report.get("calibrators", {}).items():
        if record.get("skipped"):
            continue                                            # no joint model on purpose (a variable source)
        if not record.get("model") or not Path(record["model"]).is_file():
            return f"the joint model of {source} is missing"
        for code, table in record.get("tables", {}).items():
            if not Path(table).is_dir():
                return f"the joint table of {source} in {code} is missing"
    for source, record in report["combined"].items():
        if not record.get("ms") or not Path(record["ms"]).is_dir():
            return f"the combined calibrated data of {source} are missing"
        if not record.get("images") or any(not info.get("fits") or not Path(info["fits"]).is_file()
                                            for info in record["images"].values()):
            return f"the combined images of {source} are missing"
    return ""


def _has_source(obs, source: str) -> bool:
    """An epoch participates only when it observed the source, not merely when the campaign declared it."""
    return source in (obs.metadata.source_names if obs.metadata is not None else obs.sources.names)


def _campaign_role(observations: list, source: str):
    """The role of ``source`` in the campaign, for the names of its files: that of the first epoch that gives it one."""
    return next((role for obs in observations if (role := obs.source_role(source))), None)


def _joint_step(source: str) -> str:
    """Pipeline step owning a calibrator's per-epoch joint-model corrections."""
    return f"joint_{source}"


def _reimage_reason(obs, steps: set[str], img_cfg: dict) -> str:
    """Why the images an epoch has on disk cannot be its images before the combination ("" when they can).

    They can when none of them was made after ``steps`` (the ``joint_<source>`` tables just dropped from its
    chain) completed, and all were made with the imaging ``settings`` in force (as their image reports,
    ``images/<code>_<role>_<source>.search.json``, record). A combination interrupted after it refined the epochs
    leaves its tables in the chains but its images untouched: those are then the "before" images already,
    and only the calibrated data are redone.
    """
    from .backends.difmap import method_keywords, source_imaging_settings
    from .namespaces import _self_calibrated_sources
    state = obs._state.as_dict()
    joint = [entry["timestamp"] for step in steps if (entry := state.get(step, {})).get("status") == "done"
             and entry.get("timestamp")]
    calibrators = _self_calibrated_sources(obs)
    for name in (obs.metadata.source_names if obs.metadata else obs.sources.names):
        wanted = json.loads(json.dumps(method_keywords(source_imaging_settings(img_cfg, calibrators, name))))
        entry = state.get(f"clean_{name}", {})
        if entry.get("status") != "done":
            continue
        if joint and str(entry.get("timestamp", "")) > min(joint):
            return f"the images of {name} were made with the joint calibration"
        try:
            recorded = json.loads(obs.product("images", name, ".search.json").read_text()).get("imaging")
        except (OSError, ValueError, AttributeError):
            recorded = None
        if recorded != wanted:
            return f"the images of {name} were made with other imaging settings"
    return ""


def refine_calibrator(observations: list, source: str, root: Path, name: str, config: dict,
                      factors: Optional[dict] = None) -> dict:
    """Model ``source`` from all the epochs that observed it and refine each epoch against that model.

    The epochs are brought to one flux level before they are concatenated, and the joint model is scaled back to
    each epoch's level for its refinement. ``factors`` ({epoch: factor}, :func:`epoch_factors`) are those levels,
    measured on the visibilities; without them, the total flux density of each epoch's own model is used - which
    a multi-component model makes unreliable: broad components that only the shortest baselines constrain held
    0-1.7 Jy of V589's J1346-6024 from epoch to epoch (totals 1.3-4.8 Jy, x3.6, against x1.4 in the
    visibilities), and the joint model was built from epochs mis-scaled by up to x2.

    Returns the per-source record of the campaign report; ``tables`` maps the
    project codes that gained a ``joint_<source>`` table to its path.
    """
    from .backends import difmap

    cfg = dict(config.get("selfcal", {}))
    img_cfg = config.get("imaging", {})
    robust_values = [float(r) for r in img_cfg.get("robust", [-2, 0, 2])]
    solints = list(cfg.get("solints") or []) or None
    limits = {"min_improvement": float(cfg.get("min_improvement", 0.002)),
              "max_bad_fraction": float(cfg.get("max_bad_fraction", 0.25))}
    backend = observations[0]._backend
    codes = [obs.project_code for obs in observations]
    splits = [obs.clean.split_ms(source) for obs in observations]
    fluxes = [_epoch_flux(obs, source) for obs in observations]
    known = [flux for flux in fluxes if flux]
    reference = float(np.median(known)) if known else 1.0
    fluxes = [flux or reference for flux in fluxes]
    measured = bool(factors) and all(factors.get(code, 0) > 0 for code in codes)
    levels = [float(factors[code]) for code in codes] if measured else [flux / reference for flux in fluxes]
    scales = [1.0 / level for level in levels]
    logger.info("joint model of {}: epochs {} at x{} ({}; own models {} Jy)", source, ", ".join(codes),
                ", x".join(f"{level:.2f}" for level in levels),
                "from the visibilities" if measured else "from the total flux of each epoch's own model",
                ", ".join(f"{flux:.3f}" for flux in fluxes))
    data = products.claim(root / "data", name, source, _campaign_role(observations, source))
    combined = backend.export.merge(codes, [source], inputs=splits, scales=scales, outputvis=f"{data}.joint.ms")
    (root / "selfcal").mkdir(parents=True, exist_ok=True)
    model = difmap.joint_model(combined, str(root / "selfcal" / f"{name}.{source}.joint"),
                               robust_values=robust_values, solints=solints,
                               mapsize=int(img_cfg.get("mapsize") or 8192), **limits, **joint_model_settings(config))
    model_flux = float(model["model_flux"])
    if not np.isfinite(model_flux) or model_flux <= 0:
        raise ValueError(f"joint model of {source} has invalid total flux {model_flux}")
    record = {"epochs": codes, "flux_jy": dict(zip(codes, fluxes)), "reference_flux_jy": reference,
              "epoch_levels": dict(zip(codes, levels)), "levels_from": "visibilities" if measured else "model flux",
              "model": model["model"], "model_flux_jy": model["model_flux"], "joint_rounds": model["rounds"],
              "joint_images": {str(robust): info for robust, info in model["images"].items()},
              "joint_model": model.get("image_model", {}),
              "refinement": {}, "tables": {}, "failed_epochs": []}
    step = _joint_step(source)
    for obs, split, level in zip(observations, splits, levels):
        code = obs.project_code
        try:
            out_dir = Path(obs.work_dir) / "selfcal"
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = out_dir / f"{code}.{source}.joint"
            # The joint model carries the structure; the flux density is this epoch's own: the concatenated data
            # were divided by the epoch's level.
            epoch_model = difmap.scale_model_file(model["model"], f"{prefix}.mod", level)
            report = difmap.refine_against_model(split, str(obs._backend.ms_path(code)), str(prefix), epoch_model,
                                                 solints=solints, amplitude=bool(cfg.get("joint_amplitude", False)),
                                                 prior_sigma=float(cfg.get("prior_sigma", 0.1)),
                                                 outlier_sigma=float(cfg.get("outlier_sigma", 1.0)),
                                                 model_sigma=_own_model_sigma(obs, source),
                                                 workers=cfg.get("workers") or None, **limits)
            if report["caltable"] and Path(report["caltable"]).is_dir():
                table = CalTable(cal_type=f"joint_{source}", path=report["caltable"], field=source,
                                 gainfield=source, interp="linear", apply_to=obs.selfcal._apply_to(source), snr=0.0)
                try:
                    obs.add_gaintable(table, step)
                finally:
                    if any(registered is table for registered in obs.gaintables):
                        record["tables"][code] = report["caltable"]
            accepted = [r["solint"] for r in report["rounds"] if r["accepted"]]
            record["refinement"][code] = {"accepted_phase_solints": accepted, "amplitude": report["amplitude"],
                                          "amplitude_report": report["amplitude_files"].get("json", ""),
                                          "chisq_before": report["chisq_before"], "chisq_after": report["chisq_after"]}
            amplitudes = ", ".join(f"{name} x{value:.2f}" for name, value in report["amplitude"].items())
            logger.info("[{}] {} against the joint model: phase steps accepted {}; amplitudes {}; chisq {:.4g} -> {:.4g}",
                        code, source, ", ".join(accepted) or "none", amplitudes or "kept",
                        report["chisq_before"], report["chisq_after"])
            obs._state.mark_complete(step, outputs=[report["caltable"]] if report["caltable"] else [])
        except Exception as exc:  # noqa: BLE001 - one epoch failing must not lose the others
            warnings.warn(f"{code}: refinement of {source} against the joint model failed ({exc})")
            obs._state.mark_failed(step, str(exc))
            record["failed_epochs"].append(code)
    return record


def image_combined(by_source: dict[str, list], root: Path, name: str, config: dict) -> dict:
    """Concatenate the epochs of every source and image each concatenation; return the image reports.

    ``by_source`` maps a source to the observations that have it. The concatenations are made one after
    the other, then imaged side by side (:func:`vlbipy.backends.difmap.run_image_jobs`).

    Returns
    -------
    dict
        Source -> its record (``epochs``, ``ms``, ``png``, ``shift_mas``, ``search``, ``model``, ``images``),
        or the exception that stopped it.
    """
    from .backends import difmap
    from .namespaces import _search_settings, _write_image_report
    from .plotting import plot_image_grid

    from .namespaces import _self_calibrated_sources
    img_cfg = config.get("imaging", {})
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    jobs: dict = {}
    settings: dict = {}
    for source, observations in by_source.items():
        codes = [obs.project_code for obs in observations]
        try:
            splits = [obs.clean.split_ms(source) for obs in observations]
            role = _campaign_role(observations, source)
            data = products.claim(root / "data", name, source, role)
            combined = observations[0]._backend.export.merge(codes, [source], inputs=splits, outputvis=f"{data}.ms")
        except Exception as exc:  # noqa: BLE001 - one source failing must not lose the rest
            results[source] = exc
            continue
        results[source] = {"epochs": codes, "ms": combined}
        settings[source] = difmap.source_imaging_settings(img_cfg, _self_calibrated_sources(observations[0]), source)
        jobs[source] = {"split_ms": combined, "imagename": str(products.claim(image_dir, name, source, role)),
                        "robust_values": [float(r) for r in img_cfg.get("robust", [-2, 0, 2])],
                        "average_channels": bool(img_cfg.get("average_channels", True)),
                        **settings[source], **_search_settings(img_cfg)}
    for source, report in zip(jobs, difmap.run_image_jobs(list(jobs.values()))):
        if isinstance(report, Exception):
            results[source] = report
            continue
        _write_image_report(Path(f"{jobs[source]['imagename']}.search.json"), report, settings[source])
        try:
            png = plot_image_grid({source: {robust: info["fits"] for robust, info in report["images"].items()}},
                                  image_dir, name)
        except Exception as exc:  # noqa: BLE001 - a preview must not lose the images
            warnings.warn(f"{name}: image preview of {source} failed ({exc})")
            png = []
        results[source].update(png=png[0] if png else "", shift_mas=report.get("shift_mas", [0.0, 0.0]),
                               search=report.get("search"), model=report.get("image_model") or report.get("model", {}),
                               images={str(robust): info for robust, info in report["images"].items()})
    return results


def combine_epochs(vlbi, *, force: bool = False) -> dict:
    """Run the multi-epoch stage of a campaign (see the module docstring); return its report.

    Parameters
    ----------
    vlbi : VLBIObs
        A campaign whose epochs have all been calibrated, self-calibrated and split.
    force : bool
        Redo the stage even when ``<name>.campaign.json`` already exists.
    """
    observations = list(vlbi.observations)
    config = vlbi.config
    policy = _campaign_settings(config)
    policy["reference_plans"] = {obs.project_code: list(obs.phaseref_plan().references) for obs in observations}
    codes = [obs.project_code for obs in observations]
    name = campaign_name(codes)
    root = campaign_dir(observations)
    report_path = root / f"{name}.campaign.json"
    if report_path.is_file() and not force:
        try:
            previous = json.loads(report_path.read_text())
        except (OSError, ValueError):
            previous = {}
        previous = previous if isinstance(previous, dict) else {}
        reason = stale_reason(observations, report_path, previous, settings=policy)
        if not reason:
            logger.info("campaign {}: already combined ({}); use force=True to redo", name, report_path)
            return previous
        logger.info("campaign {}: {}; combining again", name, reason)
    root.mkdir(parents=True, exist_ok=True)
    logger.info("campaign {}: combining {} epochs ({}) -> {}", name, len(codes), ", ".join(codes), root)
    # Whatever fails is recorded: a report with failures is a record of an attempt, and the
    # next run combines again instead of taking the stage for done.
    report: dict = {"name": name, "epochs": codes, "settings": policy,
                    "calibrators": {}, "combined": {}, "failed": []}

    # A previous combination left its tables in the chains: the joint model must be built from the
    # per-epoch calibration alone, so they come out first (and the splits are redone without them).
    stale: set[str] = set()
    # The phase-reference sources in each epoch's solve order (the targets with inverse phase referencing).
    calibrators: list[str] = []
    for obs in observations:
        for source in obs.phaseref_plan().references:
            if source not in calibrators:
                calibrators.append(source)
    joint_steps = {_joint_step(source) for source in calibrators}
    joint_steps.update(table.step for obs in observations for table in obs.gaintables
                       if table.step.startswith("joint_"))
    for obs in observations:
        dropped = obs.drop_gaintables(joint_steps)
        if dropped:
            stale.add(obs.project_code)
            # A table taken out cannot be applied away: these splits are made again (deferred: the split
            # calibrates as it reads).
            obs.calibrate.apply(force=True, defer=True)
            obs.export.per_source(force=True, uvfits=False)
        # The "before" of the comparison below must not contain a previous combination, and must be
        # imaged the way the "after" will be; images that already are stay.
        reason = _reimage_reason(obs, joint_steps if dropped else set(), config.get("imaging", {}))
        if reason:
            logger.info("campaign {}: imaging {} again before the combination: {}", name, obs.project_code, reason)
            vlbi._image_all(obs, force=True, reimage=True)
    report["images_before"] = {obs.project_code: epoch_image_statistics(obs) for obs in observations}
    report["apriori_sefd"] = check_apriori_sefd(observations)
    # Every calibrator-like source (phase references, fringe finders, check sources), the more independent
    # sources the better the split between what one source did and what an epoch's calibration did.
    compared = list(calibrators)
    for obs in observations:
        for source in [s.name for s in obs.sources.fringe_finders] + \
                [s.name for s in getattr(obs.sources, "check_sources", [])]:
            if source not in compared:
                compared.append(source)
    report["variability"] = check_variability(observations, compared)

    changed: set[str] = set()
    skip_variable = bool(config.get("selfcal", {}).get("joint_skip_variable", True))
    variable = report["variability"].get("variable", {}) if skip_variable else {}
    reshaped = report["variability"].get("structure", {}) if skip_variable else {}
    for source in calibrators:
        having = [obs for obs in observations if _has_source(obs, source)]
        if source in variable:
            # One structure scaled to each epoch does not describe a source that changed: refined against it, V589's
            # J1346-6024 fitted worse in every epoch (reduced chi-squared x1.3-2.3). Until there are time-variable
            # models each epoch keeps its own self-calibration ([selfcal].joint_skip_variable = false refines anyway).
            logger.warning("campaign {}: {} varies between epochs ({}); no joint model: each epoch keeps its own "
                           "self-calibration", name, source,
                           ", ".join(f"{code} x{value:.2f}" for code, value in variable[source].items()))
            report["calibrators"][source] = {"skipped": "variable", "own_factors": variable[source]}
            continue
        if reshaped.get(source):
            kept = [obs for obs in having if obs.project_code not in reshaped[source]]
            logger.warning("campaign {}: {} changed shape in {} alone; that epoch is left out of its joint model and "
                           "keeps its own self-calibration", name, source, ", ".join(reshaped[source]))
            having = kept
        if len(having) < 2:
            logger.info("campaign {}: {} was observed in one epoch only ({}); no joint model", name, source,
                        ", ".join(obs.project_code for obs in having) or "none")
            continue
        # A calibrator refined earlier in this loop was applied to this one as well: its
        # split has to carry that before it is modelled, as in the single-epoch sequence.
        for obs in having:
            if obs.project_code in changed:
                obs.calibrate.apply(force=True, field=source, defer=True)
                obs.clean.split_ms(source, force=True, update=True)
        try:
            measured = (report["variability"]["sources"].get(source) or {}).get("factors")
            record = refine_calibrator(having, source, root, name, config, factors=measured)
        except Exception as exc:  # noqa: BLE001 - one calibrator failing must not lose the rest
            warnings.warn(f"campaign {name}: joint model of {source} failed ({exc})")
            report["failed"].append(f"joint model of {source}")
            continue
        report["calibrators"][source] = record
        report["failed"] += [f"refinement of {source} in {code}" for code in record["failed_epochs"]]
        changed |= set(record["tables"])

    for obs in observations:
        if obs.project_code not in changed | stale:
            continue
        # The joint tables are gains per subband: the splits take them in place.
        obs.calibrate.apply(force=True, defer=True)
        obs.export.per_source(force=True, update=True)
        vlbi._image_all(obs, force=True, reimage=True)
        # The epoch's plots of its calibrated data (and so its pages) show the final calibration.
        vlbi._calibrated_diagnostics(obs)
        vlbi._final_plots(obs)
    report["images_after"] = {obs.project_code: epoch_image_statistics(obs) for obs in observations}

    sources: list[str] = []
    for obs in observations:
        ordered = [s.name for s in obs.sources.targets] + [s.name for s in obs.sources]
        for source in ordered:
            if source not in sources and (obs.metadata is None or source in obs.metadata.source_names):
                sources.append(source)
    by_source = {source: [obs for obs in observations if _has_source(obs, source)] for source in sources}
    for source, result in image_combined(by_source, root, name, config).items():
        if isinstance(result, Exception):
            warnings.warn(f"campaign {name}: combined image of {source} failed ({result})")
            report["failed"].append(f"combined image of {source}")
        else:
            report["combined"][source] = result

    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _log_summary(report)
    logger.info("campaign {}: report written to {}", name, report_path)
    return report


def _log_summary(report: dict) -> None:
    """Log, per source, the image of every epoch before and after the joint refinement and the combined one."""
    for source, combined in report.get("combined", {}).items():
        for robust, info in sorted(combined.get("images", {}).items(), key=lambda item: float(item[0])):
            parts = []
            for code in report["epochs"]:
                before = report["images_before"].get(code, {}).get(source, {})
                after = report["images_after"].get(code, {}).get(source, {})
                tag = f"{float(robust):g}"
                if tag in after:
                    was = f"{before[tag]['dynamic_range']:.0f} -> " if tag in before else ""
                    parts.append(f"{code} {was}{after[tag]['dynamic_range']:.0f}")
            logger.info("campaign {}: {} robust {:+g}: combined peak {:.4g} Jy/beam, rms {:.3g}, DR {:.0f} "
                        "(per-epoch DR: {})", report["name"], source, float(robust), info["peak"], info["rms"],
                        info["dynamic_range"], "; ".join(parts) or "n/a")
