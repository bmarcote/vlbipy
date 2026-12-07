"""The memory the vlbipy processes running on this machine have promised to their jobs.

Each :class:`~vlbipy.solvers.workers.MemoryScheduler` admits a job only when the available memory covers it and
what the jobs already running are still expected to grow. The available memory already counts what the other
programs hold; it does not count what *their* jobs are about to take. Two vlbipy runs side by side each saw
the same free memory and let their jobs grow into it, and one was killed by the kernel (GG087A + GG087B,
2026-12-05). So every vlbipy process publishes here what its running jobs are still expected to grow, and
reads what the others published.

The record is one small JSON file per process, ``<pid>.json``, in a directory of the user's own
(``$XDG_RUNTIME_DIR/vlbipy-memory``, else ``<temp dir>/vlbipy-memory-<uid>``). A process removes its file when
it ends (Ctrl-C and SIGTERM/SIGHUP included), and the directory once it is empty: no trace is left. A process
killed outright (SIGKILL, the kernel) cannot clean up: the next one to read the record removes the files of
processes that no longer exist, then the directory when nothing is left in it.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from .logging_utils import get_logger

logger = get_logger()

#: Environment variable that turns the shared record off (``0``): each process then plans on its own.
LEDGER_ENV = "VLBIPY_MEMORY_LEDGER"
#: Seconds after which an entry nobody refreshed is ignored (its process hung, or its clock is off).
STALE_AFTER = 120.0

_LOCK = threading.Lock()
_STATE: dict = {"path": None, "last": None, "atexit": False, "signals": False}


def ledger_enabled() -> bool:
    """True unless ``$VLBIPY_MEMORY_LEDGER`` turns the shared record off."""
    return os.environ.get(LEDGER_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def ledger_dir() -> Path:
    """The directory of the record: private to the user (mode 0700)."""
    runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    if runtime and Path(runtime).is_dir() and os.access(runtime, os.W_OK):
        return Path(runtime) / "vlbipy-memory"
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"vlbipy-memory-{uid}"


def _start_time(pid: int) -> Optional[float]:
    """When process ``pid`` started (to tell it from a later process given the same pid), or None."""
    try:
        import psutil  # noqa: WPS433 - optional
        return float(psutil.Process(pid).create_time())
    except Exception:  # noqa: BLE001 - psutil missing or the process gone
        return None


def _alive(pid: int, started: Optional[float]) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                                        # someone else's process: not ours to judge
    except OSError:
        return False
    if started is None:
        return True
    now = _start_time(pid)
    return now is None or abs(now - started) < 2.0


def publish(reserved: int, *, growth: int = 0, paused: int = 0) -> None:
    """Record that this process's jobs are still expected to grow by ``reserved`` bytes (``growth`` they have
    grown so far, ``paused`` of them paused). Rewritten only when the figures change; 0 everywhere with nothing
    running removes the entry."""
    if not ledger_enabled():
        return
    figures = (int(reserved), int(growth), int(paused))
    with _LOCK:
        if figures == _STATE["last"] and time.time() - _STATE.get("written", 0.0) < STALE_AFTER / 4:
            return
        if not any(figures):
            _remove_own()
            _STATE["last"] = figures
            return
        directory = ledger_dir()
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            path = directory / f"{os.getpid()}.json"
            temporary = directory / f".{os.getpid()}.json.tmp"
            temporary.write_text(json.dumps({"pid": os.getpid(), "started": _start_time(os.getpid()),
                                             "reserved": figures[0], "growth": figures[1], "paused": figures[2],
                                             "updated": time.time()}))
            os.replace(temporary, path)
        except OSError as exc:
            logger.debug("memory ledger: cannot write ({})", exc)
            return
        _STATE["path"], _STATE["last"], _STATE["written"] = path, figures, time.time()
    install_cleanup()


def others() -> list[dict]:
    """The entries of the other vlbipy processes still running (and fresh); removes those of dead ones, and the
    directory when that leaves it empty."""
    if not ledger_enabled():
        return []
    directory = ledger_dir()
    if not directory.is_dir():
        return []
    entries = []
    own = os.getpid()
    for path in directory.glob("*.json"):
        try:
            entry = json.loads(path.read_text())
            pid = int(entry["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue                                       # being replaced right now: read next time
        if pid == own:
            continue
        if not _alive(pid, entry.get("started")):
            _unlink(path)
            continue
        if time.time() - float(entry.get("updated", 0.0)) > STALE_AFTER:
            continue
        entries.append(entry)
    _remove_dir_if_empty(directory)
    return entries


def others_reserved() -> int:
    """Bytes the other vlbipy processes' running jobs are still expected to grow."""
    return sum(max(0, int(entry.get("reserved", 0))) for entry in others())


def others_growth() -> int:
    """The largest growth a job of another vlbipy process is publishing (0 when none)."""
    return max([max(0, int(entry.get("growth", 0))) for entry in others()], default=0)


def close() -> None:
    """Remove this process's entry, and the directory when it is the last one (registered with ``atexit``)."""
    with _LOCK:
        _remove_own()
        _STATE["last"] = None


def _remove_own() -> None:
    path = _STATE.get("path")
    if path is not None:
        _unlink(path)
        _STATE["path"] = None
        _remove_dir_if_empty(path.parent)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _remove_dir_if_empty(directory: Path) -> None:
    try:
        for leftover in directory.glob(".*.json.tmp"):
            pid = leftover.name[1:].split(".", 1)[0]
            if pid.isdigit() and not _alive(int(pid), None):
                _unlink(leftover)
        directory.rmdir()                                  # only succeeds when empty
    except OSError:
        pass


def install_cleanup() -> None:
    """Remove this process's entry at exit and on the signals that end a run. Called by the command line at
    start-up (signal handlers can only be set from the main thread) and again at the first entry written."""
    if not _STATE["atexit"]:
        _STATE["atexit"] = True
        atexit.register(close)
    if _STATE["signals"] or threading.current_thread() is not threading.main_thread():
        return
    _STATE["signals"] = True
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            previous = signal.getsignal(number)
        except (ValueError, OSError):
            continue

        def handler(signum, frame, previous=previous):
            close()
            if callable(previous):
                previous(signum, frame)
            elif previous != signal.SIG_IGN:
                signal.signal(signum, signal.SIG_DFL)          # end as the signal would have ended it
                os.kill(os.getpid(), signum)

        try:
            signal.signal(number, handler)
        except (ValueError, OSError):
            pass


def _reset_for_tests() -> None:
    """Forget this process's entry state (tests)."""
    with _LOCK:
        _STATE.update({"path": None, "last": None})

