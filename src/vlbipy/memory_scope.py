"""Run the command line under a memory limit of its own, where systemd can give one (Linux with a user manager).

vlbipy's memory scheduler keeps its jobs within the memory it sees, but the kernel acts first when a limit is
reached: above a cgroup's ``memory.max`` it kills a process — which one is not ours to choose (GG087A,
2026-12-05: the pipeline itself, under a 36 GiB user slice). Started as a ``systemd-run --user --scope`` with

* ``MemoryHigh`` = the memory it may use less :func:`~vlbipy.resources.memory_reserve`: above it the kernel
  reclaims and slows vlbipy down instead of killing anything, and the scheduler holds new work back;
* ``MemoryMax`` = that memory less half the reserve: should everything else fail, the kernel's choice is made
  within vlbipy's processes, never the user's terminal, editor or desktop; workers are its first choice
  (their ``oom_score_adj`` is raised), and the run goes on without the process it killed (``OOMPolicy=continue``),

the rest of the machine keeps its reserve whatever vlbipy does. The limits are worked out on the machine the
run starts on (:func:`scope_limits`): its physical memory, capped by any limit already above the user (a user
slice, a container, a batch job). Inside the scope the scheduler keeps half the reserve free (the scope itself
keeps the rest), unless ``$VLBIPY_MEMORY_RESERVE`` says otherwise.

Nothing changes where systemd is not there (macOS, containers, minimal Linux): the run starts as it is. Set
``VLBIPY_SYSTEMD_SCOPE=0`` to never start one.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Optional

from .logging_utils import get_logger, headline
from .resources import MEMORY_RESERVE_ENV, memory_limit, parse_size

logger = get_logger()

#: Environment variable turning the scope off (``0``).
SCOPE_ENV = "VLBIPY_SYSTEMD_SCOPE"
#: Set in the scope, so the run started there does not start another one.
INSIDE_ENV = "VLBIPY_IN_MEMORY_SCOPE"
#: The scope is not worth it below this much memory (the limits would leave vlbipy too little).
MIN_MEMORY = 4 << 30


def scope_enabled() -> bool:
    return os.environ.get(SCOPE_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def scope_limits(limit: Optional[int] = None) -> Optional[dict]:
    """``MemoryHigh``, ``MemoryMax`` and the reserve kept inside the scope, in bytes, for this machine (``limit``:
    the memory vlbipy may ever use, default :func:`~vlbipy.resources.memory_limit`); None when it is unknown or
    too small for a scope to help."""
    cap = memory_limit() if limit is None else limit
    if not cap or cap < MIN_MEMORY:
        return None
    configured = os.environ.get(MEMORY_RESERVE_ENV, "").strip()
    reserve = parse_size(configured) if configured else max(2 << 30, int(0.10 * cap))
    high, highest = cap - reserve, cap - reserve // 2
    if high < MIN_MEMORY // 2:
        return None
    return {"high": int(high), "max": int(highest), "inner_reserve": int(reserve // 2)}


#: An out-of-memory kill inside the scope ends that process only: systemd's default (``OOMPolicy=stop``) ended
#: the whole run when the kernel killed one process in it (GG087A+GG087B+GG088, 2026-12-07). Workers offer
#: themselves to the kernel first (:func:`vlbipy.solvers.workers._serve`), and a lost job is the scheduler's
#: to handle. A systemd without the property (< 243) is not used.
_SCOPE_PROPERTIES = ("-p", "OOMPolicy=continue")


def _systemd_run() -> Optional[str]:
    """``systemd-run`` when this is Linux with a user manager that takes memory limits, else None."""
    if not sys.platform.startswith("linux"):
        return None
    tool = shutil.which("systemd-run")
    if tool is None:
        return None
    try:
        probe = subprocess.run([tool, "--user", "--scope", "--quiet", *_SCOPE_PROPERTIES, "-p", "MemoryMax=infinity",
                                "--", "true"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return tool if probe.returncode == 0 else None


def scope_command(argv: list[str]) -> Optional[tuple[list[str], dict, dict]]:
    """The command, environment and limits (:func:`scope_limits`) that run ``vlbipy <argv>`` again in a memory-limited systemd scope, or None
    when it should run as it is (already in one, turned off, no systemd, limits unknown)."""
    if os.environ.get(INSIDE_ENV) or not scope_enabled():
        return None
    limits = scope_limits()
    if limits is None:
        return None
    tool = _systemd_run()
    if tool is None:
        return None
    environment = dict(os.environ)
    environment[INSIDE_ENV] = "1"
    environment.setdefault(MEMORY_RESERVE_ENV, str(limits["inner_reserve"]))
    command = [tool, "--user", "--scope", "--quiet", "--collect", *_SCOPE_PROPERTIES,
               "-p", f"MemoryHigh={limits['high']}", "-p", f"MemoryMax={limits['max']}",
               "--", sys.executable, "-m", "vlbipy.cli", *argv]
    return command, environment, limits


def run_in_scope(argv: list[str]) -> None:
    """Replace this process with ``vlbipy <argv>`` in a memory-limited scope (same PID, terminal and output);
    returns only when that is not possible or wanted, and the run then goes on here."""
    found = scope_command(argv)
    if found is None:
        return
    command, environment, limits = found
    headline("running under a memory limit of its own (systemd scope): slowed above {:.1f} GB, stopped at "
                "{:.1f} GB; set {}=0 to run without it", limits["high"] / 2**30, limits["max"] / 2**30, SCOPE_ENV)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execve(command[0], command, environment)
    except OSError as exc:
        logger.warning("could not start the memory-limited scope ({}); running without it", exc)
