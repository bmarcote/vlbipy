"""Names of the files that hold the data or the images of one source: ``<code>_<role>_<source>.<what>``.

``rsm07_target_3C395.uvfits``, ``rsm07_pcal_J1848+3219.robust0.fits``: the role of the source (:data:`ROLE_TAGS`) is in
the name of its calibrated data (``calibrated_data/``), its images (``images/``), the products of a campaign
(``combined/``) and the measurement set of another phase centre. A source without a role keeps ``<code>_<source>``,
the name that every source had before.

A product on disk may have another name than the one it would get now: written by an older version, or before its
source was given another role. Readers therefore ask :func:`find` for it, and whatever writes a product asks
:func:`claim` where, which renames the ones already there: the new product replaces the old one instead of being
written beside it.
"""
from __future__ import annotations

import re
from glob import escape
from pathlib import Path
from typing import Optional

from .logging_utils import get_logger
from .models import SourceType

logger = get_logger()

#: What the file names call each role.
ROLE_TAGS = {
    SourceType.TARGET: "target",
    SourceType.PHASE_CALIBRATOR: "pcal",
    SourceType.FRINGE_FINDER: "fringefinder",
    SourceType.CHECK_SOURCE: "check",
    SourceType.AMPLITUDE_CALIBRATOR: "ampcal",
    SourceType.POLARIZATION_CALIBRATOR: "polcal",
}
#: What follows the name of a source in its products (a source name may have a dot too: ``J1234.5``).
_SUFFIX = re.compile(r"\.(?:(?:ms|uvfits|joint\.ms|search\.json|phaseref\.fits)(?:\.|$)|robust[-+]?\d)")


def role_tag(role) -> str:
    """What file names call ``role`` (a :class:`~vlbipy.models.SourceType` or its value); "" without a role."""
    try:
        return ROLE_TAGS.get(SourceType(role), "")
    except ValueError:
        return ""


def product_name(code: str, source: str, role=None) -> str:
    """``<code>_<role>_<source>``, how the names of the products of ``source`` start."""
    return "_".join(part for part in (code, role_tag(role), source) if part)


def _names(code: str, source: str, role=None) -> list[str]:
    """Every name the products of ``source`` may have, the one of ``role`` first."""
    names = [product_name(code, source, role)] if role_tag(role) else []
    names += [product_name(code, source, other) for other in ROLE_TAGS]
    # Without a role, "target_A" would be called as the target "A" is.
    if not source.startswith(tuple(f"{tag}_" for tag in ROLE_TAGS.values())):
        names.append(product_name(code, source))
    return list(dict.fromkeys(names))


def find(directory, code: str, source: str, suffix: str, role=None) -> Path:
    """The product ``<directory>/<code>_<role>_<source><suffix>``, under the name it has on disk; the name it would
    get now when there is none."""
    directory = Path(directory)
    return next((path for name in _names(code, source, role) if (path := directory / f"{name}{suffix}").exists()),
                directory / f"{product_name(code, source, role)}{suffix}")


def images(directory, code: str, source: str, role=None) -> dict[float, Path]:
    """``{robust: path}`` of the FITS images of ``source`` in ``directory``."""
    for name in _names(code, source, role):
        found = {}
        for path in Path(directory).glob(f"{escape(name)}.robust*.fits"):
            match = re.fullmatch(re.escape(name) + r"\.robust([-+]?\d+(?:\.\d+)?)\.fits", path.name)
            if match:
                found[float(match.group(1))] = path
        if found:
            return dict(sorted(found.items()))
    return {}


def claim(directory, code: str, source: str, role=None) -> Path:
    """Where to write the products of ``source``: ``<directory>/<code>_<role>_<source>``, to be followed by the suffix.

    Those already in ``directory`` under another name are renamed to it, unless one with that name exists. When the
    role is not known (a later command that was not told), the products keep the name they have.
    """
    directory = Path(directory)
    wanted = product_name(code, source, role)
    if not directory.is_dir():
        return directory / wanted
    entries = [path.name for path in directory.iterdir()]
    present = {name: [entry[len(name):] for entry in entries
                      if entry.startswith(name) and _SUFFIX.match(entry[len(name):])]
               for name in _names(code, source, role)}
    if not role_tag(role):
        return directory / next((name for name, suffixes in present.items() if suffixes), wanted)
    for name, suffixes in present.items():
        moved = [suffix for suffix in suffixes if name != wanted and f"{wanted}{suffix}" not in entries]
        for suffix in moved:
            (directory / f"{name}{suffix}").rename(directory / f"{wanted}{suffix}")
            entries.append(f"{wanted}{suffix}")
        if moved:
            logger.info("{}: {} renamed to {} ({})", directory.name, name, wanted, ", ".join(sorted(moved)))
    return directory / wanted


def source_role(obs, source: str) -> Optional[SourceType]:
    """The role of ``source`` in the observation ``obs``, None when it has none.

    Another phase centre of a pointing, which the observation drops from its sources (it has a measurement set of its
    own), has the role the configuration gives it, else that of the source it is calibrated as: a target.
    """
    from .solvers.phase_centres import load_record
    from .sources import SourceSet
    roles = {s.name: s.source_type for s in obs.sources}
    if source in roles:
        return roles[source]
    centre = load_record(obs.work_dir).get(source)
    if centre is None:
        return None
    declared = {s.name: s.source_type for s in SourceSet.from_config(obs.config.get("sources", {}))}
    return declared.get(source) or roles.get(centre["reference"]) or SourceType.TARGET


__all__ = ["ROLE_TAGS", "claim", "find", "images", "product_name", "role_tag", "source_role"]
