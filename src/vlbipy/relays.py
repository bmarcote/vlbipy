"""Relayed fringe solutions: an antenna solved through a nearby antenna when the reference does not see it.

A calibrator resolved on the longest baselines (scatter-broadened at 18 cm near the Galactic plane, or plainly
extended) gives no fringe on the baselines from a distant reference antenna to some station, while a sensitive
station near it still detects the source strongly. ES123A, J1832-2039 at 18 cm: HH (Hartebeesthoek) is not
detected against EF on any scan, MeerKAT (ME, ~815 km from HH) is - and HH-ME, short and with MeerKAT's
sensitivity, carries the fringe.

The relay fringe fit solves the missing antenna ``X`` against that nearby antenna ``R`` (the *relay*) on the
baselines among them only, and adds ``R``'s own solution against the main reference (same interval and subband)
to every one of ``X``'s:

    theta_X - theta_ref = (theta_X - theta_R) + (theta_R - theta_ref)

The Fringe Jones phase model ``phi0 + 2 pi tau (f - f_ref) + 2 pi r f_ref (t - t_sol) + K k_disp(f)`` is linear in
its four parameters with the same basis functions in both solves (same channels, same reference frequency), so
phase, delay, rate and dispersive delay add term by term - the solve of ``X`` against the *calibrated* relay, done
algebraically, with nothing applied to the data in between. Where the two solves place an interval at different
times (the relay solve reads one baseline, whose first and last integrations may differ from the whole array's),
the relayed phase is moved to the main solution's time with its own rate first.

Unlike a sub-array (:mod:`vlbipy.subarrays`) the antenna ends up on the main reference: its baselines to every
other antenna stay calibrated (and are not flagged), so a target that is more compact than the calibrator still
gets them.

The fringe fit records the relays in its table directory (:data:`RELAY_FILE`), next to the sub-arrays.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

#: The relays of a fringe table, ``{solution field: {antenna: relay antenna}}``, inside the table directory.
RELAY_FILE = "vlbipy.relays.json"


def write_relays(table_path, relays: dict[str, dict[str, str]]) -> None:
    """Record the relayed antennas of a fringe table (removes the record when there are none)."""
    path = Path(table_path) / RELAY_FILE
    relays = {str(field): {str(a): str(r) for a, r in found.items()} for field, found in relays.items() if found}
    if not relays:
        path.unlink(missing_ok=True)
        return
    if Path(table_path).is_dir():
        path.write_text(json.dumps(relays, indent=1, sort_keys=True))


def read_relays(table_path) -> dict[str, dict[str, str]]:
    """The relays recorded in a fringe table (``{}`` when there are none or the file is unreadable)."""
    try:
        data = json.loads((Path(table_path) / RELAY_FILE).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(field): {str(a): str(r) for a, r in found.items()} for field, found in data.items()
            if isinstance(found, dict)}


def describe(relays: Optional[dict[str, dict[str, str]]]) -> str:
    """``J1832-2039: HH via ME`` style summary of recorded relays."""
    return "; ".join(f"{field}: " + ", ".join(f"{a} via {r}" for a, r in sorted(found.items()))
                     for field, found in sorted((relays or {}).items()))


def distance_km(positions: dict[str, Iterable[float]], a: str, b: str) -> float:
    """Distance between two stations [km]; ``inf`` when either position is unknown (missing or all zeros)."""
    pa, pb = positions.get(a), positions.get(b)
    if pa is None or pb is None:
        return float("inf")
    pa, pb = np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
    if not (np.any(pa != 0.0) and np.any(pb != 0.0)):
        return float("inf")
    return float(np.linalg.norm(pa - pb) / 1e3)


def relay_candidates(antenna: str, scans: set[int], positions: dict[str, Iterable[float]],
                     solved: dict[str, set[int]], excluded: set[str], *, max_km: float, keep_fraction: float,
                     limit: int) -> list[tuple[float, str]]:
    """Antennas that may relay ``antenna``'s fringe: nearest first, ``(distance_km, name)``.

    A candidate is solved against the main reference on at least ``keep_fraction`` of the ``scans`` the antenna
    observed (a relay is only as good as its own solutions), lies within ``max_km`` and is not ``excluded`` (the
    other unsolved antennas). At most ``limit`` are returned.
    """
    wanted = set(scans)
    found = []
    for name, own in solved.items():
        if name == antenna or name in excluded:
            continue
        distance = distance_km(positions, antenna, name)
        if not distance <= max_km:
            continue
        if wanted and len(set(own) & wanted) < keep_fraction * len(wanted):
            continue
        found.append((distance, name))
    return sorted(found)[:max(int(limit), 0)]


def _nearest_rows(times: np.ndarray, rows: np.ndarray, time: float, intervals: np.ndarray) -> Optional[int]:
    """Index (into ``rows``) of the row nearest in time to ``time`` within half its solution interval (any time for
    a whole-scan interval, 0 or inf); None when there is none."""
    if not rows.size:
        return None
    k = int(np.argmin(np.abs(times[rows] - time)))
    interval = float(intervals[rows[k]])
    if np.isfinite(interval) and interval > 0 and abs(float(times[rows[k]]) - time) > 0.5 * interval + 1.0:
        return None
    return int(rows[k])


def compose(main: dict, relay: dict, antenna_id: int, relay_id: int, scans: set[int],
            f_ref_hz: dict[int, float], *, replace_ratio: float = 0.0) -> tuple[dict, int, int]:
    """Put the relayed solutions of ``antenna_id`` on the main reference; returns the updated ``main`` columns.

    ``main`` and ``relay`` are the columns of two Fringe Jones tables (numpy arrays, casatools layout):
    ``ANTENNA1, ANTENNA2, SCAN_NUMBER, FIELD_ID, SPECTRAL_WINDOW_ID, TIME, INTERVAL`` per row and ``FPARAM,
    PARAMERR, SNR, FLAG`` of shape ``(npol * npar, 1, nrow)``. ``relay`` was solved with ``relay_id`` as the
    reference antenna. For every unflagged relay row of the antenna on ``scans``, the main table's row of
    ``relay_id`` in the same scan, field and subband (nearest in time) is added to it parameter by parameter, and
    the result fills the cells of the antenna's main row that are still flagged. A cell solved directly is kept,
    unless ``replace_ratio`` > 0 and the relay fringe's SNR is at least ``replace_ratio`` times the direct one: a
    marginal direct solution on a calibrator the long baselines resolve is a noise peak (ES123A model pass: HH's
    "solutions" from EF at SNR 5-20 with delays of -27 ns, against SNR ~10,000 and 0.0 ns steps through ME), and
    it would decorrelate the very baseline the relay detects. The relayed phase is first moved to the main row's
    time with its own rate (``f_ref_hz`` per subband). ``ANTENNA2`` becomes the main row's reference, ``SNR``
    stays the relay fringe's.

    Returns
    -------
    (dict, int, int)
        The new ``FPARAM, PARAMERR, SNR, FLAG, ANTENNA2`` columns of ``main``, the number of rows whose flagged
        cells were filled and the number of rows whose weaker direct cells were replaced.
    """
    npol = 2 if main["FPARAM"].shape[0] in (6, 8) else 1
    npar = main["FPARAM"].shape[0] // npol
    out = {key: np.array(main[key], copy=True) for key in ("FPARAM", "PARAMERR", "SNR", "FLAG", "ANTENNA2")}
    out["FLAG"] = out["FLAG"].astype(bool)
    group = {}
    for index, key in enumerate(zip(main["SCAN_NUMBER"], main["FIELD_ID"], main["SPECTRAL_WINDOW_ID"],
                                    main["ANTENNA1"])):
        group.setdefault(tuple(int(v) for v in key), []).append(index)
    group = {key: np.asarray(rows) for key, rows in group.items()}
    relay_flag = np.asarray(relay["FLAG"], dtype=bool)
    filled = replaced = 0
    wanted = {int(s) for s in scans}
    for row in np.flatnonzero(np.asarray(relay["ANTENNA1"]) == antenna_id):
        scan, field, spw = (int(relay[key][row]) for key in ("SCAN_NUMBER", "FIELD_ID", "SPECTRAL_WINDOW_ID"))
        if scan not in wanted or relay_flag[..., row].all():
            continue
        time = float(relay["TIME"][row])
        ref_row = _nearest_rows(main["TIME"], group.get((scan, field, spw, relay_id), np.zeros(0, int)), time,
                                main["INTERVAL"])
        if ref_row is None:
            continue
        target = _nearest_rows(main["TIME"], group.get((scan, field, spw, antenna_id), np.zeros(0, int)),
                               float(main["TIME"][ref_row]), main["INTERVAL"])
        if target is None:
            continue
        params = np.array(relay["FPARAM"][..., row], dtype=np.float64)
        shift = float(main["TIME"][target]) - time
        if shift and spw in f_ref_hz:
            for pol in range(npol):
                if npar > 2:
                    params[pol * npar] += 2 * np.pi * f_ref_hz[spw] * shift * params[pol * npar + 2]
        params += np.asarray(main["FPARAM"][..., ref_row], dtype=np.float64)
        params[0::npar] = (params[0::npar] + np.pi) % (2 * np.pi) - np.pi
        flag = relay_flag[..., row] | np.asarray(main["FLAG"][..., ref_row], dtype=bool)
        empty = out["FLAG"][..., target] & ~flag
        weaker = np.zeros_like(empty)
        if replace_ratio > 0:
            direct_snr = np.asarray(out["SNR"][..., target], dtype=np.float64)
            relay_snr = np.asarray(relay["SNR"][..., row], dtype=np.float64)
            weaker = ~out["FLAG"][..., target] & ~flag & (relay_snr >= replace_ratio * direct_snr)
        fill = empty | weaker
        if not fill.any():
            continue
        error = np.hypot(np.asarray(relay["PARAMERR"][..., row], dtype=np.float64),
                         np.asarray(main["PARAMERR"][..., ref_row], dtype=np.float64))
        out["FPARAM"][..., target][fill] = params[fill]
        out["PARAMERR"][..., target][fill] = error[fill]
        out["SNR"][..., target][fill] = np.asarray(relay["SNR"][..., row])[fill]
        out["FLAG"][..., target][fill] = False
        out["ANTENNA2"][target] = main["ANTENNA2"][ref_row]
        if weaker.any():
            replaced += 1
        else:
            filled += 1
    return out, filled, replaced
