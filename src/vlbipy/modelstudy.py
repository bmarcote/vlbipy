"""Which calibrator model is reliable? Candidate models judged by model division, in and out of sample.

``python -m vlbipy.modelstudy SPLIT.ms [SPLIT.ms ...] --out DIR`` builds, for each calibrated single-source split,
the models the pipeline can make with difmapy, plus one refined by division:

* ``point``: a delta at the phase centre (flux: the median amplitude of the shortest tenth of the baselines);
* ``gauss1``: one circular Gaussian, phase self-calibrated down the pipeline's ladder (its starting model);
* ``gaussN``: up to :data:`MAX_COMPONENTS` Gaussians (``fit_image_model``, the pipeline's structured model);
* ``clean``: hybrid mapping (windowed CLEAN + phase self-cal cycles, ``clean_selfcal``);
* ``<model>+div``: ``gaussN`` and ``clean`` convolved with the residual Gaussian that division leaves
  (:func:`vlbipy.modeldiv.residual_size`, gain-free), repeated until it is below a tenth of the resolution: a model
  error of size is the one error division measures directly, and a convolution corrects it (``M <- M x R`` with
  ``R`` the fitted Gaussian).

Every model is then judged on the data it was built from (closure phases and amplitudes of ``V/M``, residual
size, point-likeness after a point-source self-cal of ``V/M``) and, as the benchmark of reliability, out of sample:
built on the even scans and judged on the odd ones, and the other way round (2-fold cross-validation of the
gain-free closure statistics). A model that is right fits data it has not seen; one that only absorbed noise or
calibration errors does not. The question the study answers is whether the in-sample division metrics rank the
models the way the held-out data do - better than the self-cal residual (``point.excess``, which by the identity
of :mod:`vlbipy.modeldiv` is the self-cal chi-squared against ``M``) does.

Writes ``<out>/<split stem>.modelstudy.json`` and a summary table on stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .modeldiv import MAS, Visibilities, evaluate, closure_amplitude_stats, closure_phase_stats, divide, \
    noise_scale, residual_size, resolution_mas

#: Most Gaussians of the ``gaussN`` model (the pipeline's ``[selfcal].model_components`` default).
MAX_COMPONENTS = 5
#: Division refinement stops once the residual Gaussian is below this fraction of the resolution.
REFINE_STOP = 0.1
REFINE_MAX_ITER = 6


def _difmap():
    from .backends import difmap
    return difmap


def load(split_ms: str):
    """The split in difmapy as the pipeline loads it (IF-averaged, robust 0, default map)."""
    return _difmap().load(str(split_ms), average_channels=True)


def components(obs) -> list[dict]:
    """The model of a session as plain dicts (difmapy's own)."""
    return [dict(c) for c in obs.model]


def set_model(obs, model: list[dict]) -> None:
    """Replace the model of ``obs`` by ``model`` (difmapy component dicts)."""
    obs.clrmod()
    rows = [(c.get("type", "delta"), float(c["flux"]), float(c.get("x", 0.0)), float(c.get("y", 0.0)),
             float(c.get("major", 0.0)), float(c.get("ratio", 1.0)), float(c.get("phi", 0.0)),
             float(c.get("freq0", 0.0)), float(c.get("spcind", 0.0))) for c in model]
    core = obs._core
    if hasattr(core, "set_model"):
        try:
            core.set_model(rows)
            return
        except Exception:  # noqa: BLE001 - another binding: add them one by one
            obs.clrmod()
    for kind, flux, x, y, major, ratio, phi, *_ in rows:
        obs.addcmp(flux, x, y, type=kind, major=major, ratio=ratio, phi=phi)


def flag_scans(obs, keep: set[int]) -> int:
    """Flag every row of ``obs`` outside the scans ``keep`` (difmapy's scan numbering); returns how many."""
    data = Visibilities.from_difmapy(obs)
    rows = np.flatnonzero(~np.isin(data.scan, sorted(keep)))
    if rows.size:
        obs._core.edit_rows(rows.astype(np.int64), True)
    return int(rows.size)


# ---------------------------------------------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------------------------------------------
def _point_model(obs) -> list[dict]:
    data = Visibilities.from_difmapy(obs)
    q = np.hypot(data.u, data.v)
    ok = data.weight > 0
    short = ok & (q <= np.quantile(q[ok], 0.1))
    flux = float(np.median(np.abs(data.vis[short]))) if short.any() else 1.0
    return [{"type": "delta", "flux": flux, "x": 0.0, "y": 0.0}]


def build_candidates(split_ms: str, *, keep_scans: Optional[set[int]] = None, clean: bool = True,
                     log=print) -> dict[str, list[dict]]:
    """The candidate models of a split (see the module docstring), built on ``keep_scans`` only when given."""
    dm = _difmap()
    out: dict[str, list[dict]] = {}
    obs = load(split_ms)
    if keep_scans is not None:
        flag_scans(obs, keep_scans)
    out["point"] = _point_model(obs)
    ladder = dm.selfcal_ladder(dm.scan_lengths(obs))
    dm.fit_starting_model(obs)
    obs, _ = dm.phase_selfcal(obs, ladder)
    out["gauss1"] = components(obs)
    try:
        structured, _ = dm.fit_image_model(obs.copy(), max_components=MAX_COMPONENTS)
        structured, _ = dm.phase_selfcal(structured, ladder)
        out["gaussN"] = components(structured)
    except Exception as exc:  # noqa: BLE001 - keep the others
        log(f"  gaussN failed: {exc}")
    if clean:
        try:
            hybrid, _, info = dm.clean_selfcal(obs.copy(), ladder)
            out["clean"] = components(hybrid)
        except Exception as exc:  # noqa: BLE001
            log(f"  clean failed: {exc}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Division refinement: convolve the model with the residual Gaussian
# ---------------------------------------------------------------------------------------------------------------
def _covariance(component: dict) -> np.ndarray:
    """Image-plane covariance [mas^2] of a difmap component (x east, y north; phi = PA of the major axis, N->E)."""
    if component.get("type", "delta") != "gauss" or not float(component.get("major", 0.0)) > 0:
        return np.zeros((2, 2))
    to_sigma = 1.0 / math.sqrt(8.0 * math.log(2.0))
    s_major = float(component["major"]) * to_sigma
    s_minor = s_major * float(component.get("ratio", 1.0))
    phi = math.radians(float(component.get("phi", 0.0)))
    axis = np.array([math.sin(phi), math.cos(phi)])            # major axis direction (east, north)
    perp = np.array([math.cos(phi), -math.sin(phi)])
    return s_major ** 2 * np.outer(axis, axis) + s_minor ** 2 * np.outer(perp, perp)


def _component_from_covariance(component: dict, cov: np.ndarray) -> dict:
    """``component`` with the Gaussian of covariance ``cov`` (a delta when it collapses)."""
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    values = np.clip(values, 0.0, None)
    if values[1] <= 1e-12:
        return {**component, "type": "delta", "major": 0.0, "ratio": 1.0, "phi": 0.0}
    major_axis = vectors[:, 1]
    fwhm = math.sqrt(8.0 * math.log(2.0))
    phi = math.degrees(math.atan2(major_axis[0], major_axis[1]))
    phi = (phi + 90.0) % 180.0 - 90.0
    return {**component, "type": "gauss", "major": fwhm * math.sqrt(values[1]),
            "ratio": math.sqrt(values[0] / values[1]), "phi": phi}


def convolve_model(model: list[dict], quad: np.ndarray) -> list[dict]:
    """``model`` convolved with the Gaussian whose visibility is ``exp(-q^T quad q)`` (``quad`` in wavelength^2;
    negative directions deconvolve, down to deltas). Its image covariance is ``quad / (2 pi^2)`` [rad^2]."""
    delta = np.asarray(quad, dtype=float) / (2.0 * math.pi ** 2) * MAS ** 2
    return [_component_from_covariance(c, _covariance(c) + delta) for c in model]


def refine_by_division(split_ms: str, model: list[dict], *, keep_scans: Optional[set[int]] = None,
                       log=print) -> tuple[list[dict], list[dict]]:
    """Convolve ``model`` with the residual Gaussian of ``V/M`` until it is below :data:`REFINE_STOP` of the
    resolution (or :data:`REFINE_MAX_ITER` times). Returns the refined model and the history of residual sizes."""
    obs = load(split_ms)
    if keep_scans is not None:
        flag_scans(obs, keep_scans)
    data = Visibilities.from_difmapy(obs)
    res = resolution_mas(data)
    history = []
    current = [dict(c) for c in model]
    for _ in range(REFINE_MAX_ITER):
        set_model(obs, current)
        mvis = Visibilities.from_difmapy(obs, model=True).vis
        size = residual_size(divide(data, mvis))
        history.append({k: v for k, v in size.items() if k != "quad"})
        if not np.isfinite(size.get("theta2_mas2", np.nan)) or \
                max(abs(a) for a in size["axes_mas"]) < REFINE_STOP * res:
            break
        current = convolve_model(current, size["quad"])
    return current, history


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------
def model_visibilities(obs, model: list[dict]) -> np.ndarray:
    set_model(obs, model)
    return Visibilities.from_difmapy(obs, model=True).vis


def score_in_sample(split_ms: str, models: dict[str, list[dict]]) -> dict:
    obs = load(split_ms)
    data = Visibilities.from_difmapy(obs)
    noise = noise_scale(data)
    out = {}
    for name, model in models.items():
        report = evaluate(data, model_visibilities(obs, model), noise=noise)
        report["size"] = residual_size(divide(data, model_visibilities(obs, model)))
        report["ncomponents"] = len(model)
        report["model_flux"] = float(sum(c["flux"] for c in model))
        out[name] = report
    return out


def score_held_out(split_ms: str, models: dict[str, list[dict]], scans: set[int], noise: float) -> dict:
    obs = load(split_ms)
    data = Visibilities.from_difmapy(obs)
    rows = np.isin(data.scan, sorted(scans))
    held = data.select(rows)
    held = Visibilities(**{**held.__dict__, "weight": held.weight / noise ** 2})
    out = {}
    for name, model in models.items():
        mvis = model_visibilities(obs, model)[rows]
        ratio = divide(held, mvis)
        out[name] = {"closure_phase": {k: v for k, v in closure_phase_stats(ratio).items() if k != "triangles"},
                     "closure_amplitude": closure_amplitude_stats(ratio),
                     "size": residual_size(ratio)}
    return out


def study(split_ms: str, *, clean: bool = True, cross_validate: bool = True, log=print) -> dict:
    t0 = time.time()
    split_ms = str(split_ms)
    log(f"== {Path(split_ms).name}")
    obs = load(split_ms)
    base = Visibilities.from_difmapy(obs)
    scans = sorted(set(int(s) for s in np.unique(base.scan[(base.weight > 0).any(axis=1)])))
    noise = noise_scale(base)
    report = {"split": split_ms, "source": getattr(obs, "source", ""), "antennas": base.antennas,
              "nscans": len(scans), "resolution_mas": resolution_mas(base), "noise_scale": noise}
    models = build_candidates(split_ms, clean=clean, log=log)
    for name in [n for n in ("gaussN", "clean") if n in models]:
        refined, history = refine_by_division(split_ms, models[name], log=log)
        models[f"{name}+div"] = refined
        report.setdefault("refinement", {})[name] = history
    report["models"] = models
    report["in_sample"] = score_in_sample(split_ms, models)
    log(f"   in-sample done ({time.time() - t0:.0f} s)")
    if cross_validate and len(scans) >= 4:
        folds = [set(scans[0::2]), set(scans[1::2])]
        report["cross_validation"] = []
        for train, test in ((folds[0], folds[1]), (folds[1], folds[0])):
            trained = build_candidates(split_ms, keep_scans=train, clean=clean, log=log)
            for name in [n for n in ("gaussN", "clean") if n in trained]:
                trained[f"{name}+div"], _ = refine_by_division(split_ms, trained[name], keep_scans=train, log=log)
            report["cross_validation"].append({"train": sorted(train), "test": sorted(test),
                                               "scores": score_held_out(split_ms, trained, test, noise)})
        log(f"   cross-validation done ({time.time() - t0:.0f} s)")
    report["seconds"] = time.time() - t0
    return report


def summary_rows(report: dict) -> list[dict]:
    """One row per model: the in-sample metrics and the cross-validated closure chi-squared."""
    rows = []
    for name, ins in report.get("in_sample", {}).items():
        row = {"model": name, "ncomp": ins["ncomponents"], "flux": ins["model_flux"],
               "cp_chi2r": ins["closure_phase"]["chi2_reduced"], "cp_rms_deg": ins["closure_phase"]["rms_deg"],
               "ca_chi2r": ins["closure_amplitude"]["chi2_reduced"], "ca_rms": ins["closure_amplitude"]["rms"],
               "size_mas": ins["size"]["theta_mas"], "selfcal_excess": ins["point"]["excess"],
               "coherence": ins["point"]["coherence"], "offpeak": ins["point"]["max_offpeak"]}
        cv = report.get("cross_validation") or []
        if cv:
            cp = [f["scores"][name]["closure_phase"] for f in cv if name in f["scores"]]
            ca = [f["scores"][name]["closure_amplitude"] for f in cv if name in f["scores"]]
            if len(cp) == len(cv):
                row["cv_cp_chi2r"] = sum(c["chi2"] for c in cp) / max(sum(c["n"] for c in cp), 1)
                row["cv_ca_chi2r"] = sum(c["chi2"] for c in ca) / max(sum(c["n"] for c in ca), 1)
        rows.append(row)
    return rows


def format_rows(rows: list[dict]) -> str:
    keys = ["model", "ncomp", "flux", "cp_chi2r", "cv_cp_chi2r", "ca_chi2r", "cv_ca_chi2r", "cp_rms_deg", "ca_rms",
            "size_mas", "selfcal_excess", "coherence", "offpeak"]
    lines = ["  ".join(f"{k:>12}" for k in keys)]
    for row in rows:
        cells = []
        for k in keys:
            value = row.get(k, "")
            cells.append(f"{value:>12.4g}" if isinstance(value, (int, float)) and not isinstance(value, bool)
                         else f"{str(value):>12}")
        lines.append("  ".join(cells))
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("splits", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--no-cv", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        try:
            report = study(split, clean=not args.no_clean, cross_validate=not args.no_cv)
        except Exception as exc:  # noqa: BLE001 - go on with the next split
            print(f"   FAILED: {exc!r}")
            continue
        path = out / f"{Path(split).stem}.modelstudy.json"
        path.write_text(json.dumps(report, indent=1, default=float))
        print(format_rows(summary_rows(report)), flush=True)


if __name__ == "__main__":
    main()
