"""What a running pipeline is doing, as events a terminal display can follow (:mod:`vlbipy.tui`).

The command line starts a run with :func:`start_run`: from then on every project of the run appends JSON lines to
``<work_dir>/.vlbipy_live.jsonl`` (and, with ``$VLBIPY_LIVE_FILE`` set, to that file too, which is how
``vlbipy pipeline --tui`` follows a run it started). The file is rewritten at the start of every run, so it always
describes the last one. ``vlbipy monitor <work_dir>`` reads it, for a run in progress or one that has finished.

Every line is one event with ``t`` (Unix time), ``ev`` and ``project``:

- ``run_start``: ``work_dir``, ``pid``, ``argv``;
- ``step_start`` (``step``, ``forced``), ``step_skip`` (``step``: done in an earlier run), ``step_done``
  (``step``, ``seconds``), ``step_failed`` (``step``, ``error``);
- ``progress``: ``id``, ``step``, ``description``, ``done``, ``total``, ``unit``; ``progress_end``: ``id``;
- ``log``: ``step``, ``level``, ``message`` (every warning and error; at most one other line a second per step;
  not the headline that starts a step);
- ``run_end``: ``ok``, ``exit_code``.

Nothing is written outside :func:`start_run` (a notebook or a script calls it to be followed too), nor by the solver
worker processes. Writing never raises: a full disk must not stop a reduction.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

#: The events file of a run, in the project's working directory.
LIVE_FILENAME = ".vlbipy_live.jsonl"
#: Environment variable naming one more file that receives the events of every project of the run.
LIVE_FILE_ENV = "VLBIPY_LIVE_FILE"
#: Seconds between two informational log lines kept for one step (warnings and errors are all kept).
INFO_INTERVAL = 1.0
#: Seconds between two progress events of one bar (its first and last are always written).
PROGRESS_INTERVAL = 0.5
#: Past this size the file takes no more informational log lines (the run log has them all).
MAX_INFO_BYTES = 20_000_000

_LOCK = threading.Lock()
_local = threading.local()


class _Writer:
    """Append events to a file, one JSON object per line."""

    def __init__(self, path: Path, truncate: bool) -> None:
        self.path = Path(path)
        self.size = 0
        self.broken = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if truncate:
                self.path.write_text("")
            else:
                self.size = self.path.stat().st_size if self.path.exists() else 0
        except OSError:
            self.broken = True

    def write(self, event: dict) -> None:
        if self.broken:
            return
        line = json.dumps(event, default=str) + "\n"
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line)
            self.size += len(line)
        except OSError:
            self.broken = True


class _Run:
    """The projects of the run being followed: their writers, and the throttles of the log and progress lines."""

    def __init__(self) -> None:
        self.projects: dict[str, _Writer] = {}             # project code -> its work directory's file
        self.extra: Optional[_Writer] = None               # $VLBIPY_LIVE_FILE
        self.last_info: dict[tuple, float] = {}
        self.sink_id: Optional[int] = None

    def emit(self, project: str, event: dict) -> None:
        event = {"t": round(time.time(), 3), "project": project, **event}
        with _LOCK:
            targets = [self.projects[project]] if project in self.projects else list(self.projects.values())
            for writer in targets + ([self.extra] if self.extra else []):
                writer.write(event)


_RUN: Optional[_Run] = None


def enabled() -> bool:
    """True while a run is being followed in this process."""
    return _RUN is not None


def start_run(projects: Iterable[tuple[str, object]], argv: Optional[list] = None) -> None:
    """Follow the run of ``projects`` (``(code, work_dir)`` pairs): their event files start afresh.

    Does nothing in a solver worker process, or when no project has a working directory.
    """
    global _RUN
    if "VLBIPY_WORKER_AUTHKEY" in os.environ:
        return
    run = _Run()
    for code, work_dir in projects:
        if work_dir:
            run.projects[str(code)] = _Writer(Path(work_dir) / LIVE_FILENAME, truncate=True)
    extra = os.environ.get(LIVE_FILE_ENV, "").strip()
    if extra:
        run.extra = _Writer(Path(extra), truncate=False)    # the display that set it may have written to it already
    if not run.projects and run.extra is None:
        return
    stop_run(None)
    _RUN = run
    for code, writer in run.projects.items():
        run.emit(code, {"ev": "run_start", "work_dir": str(writer.path.parent), "pid": os.getpid(),
                        "argv": list(argv or [])})
    _install_log_sink(run)


def stop_run(exit_code: Optional[int]) -> None:
    """End the run being followed: every project gets a ``run_end`` (``exit_code`` None: nothing is written)."""
    global _RUN
    run, _RUN = _RUN, None
    if run is None:
        return
    if run.sink_id is not None:
        from loguru import logger
        try:
            logger.remove(run.sink_id)
        except ValueError:
            pass
    if exit_code is not None:
        for code in run.projects:
            run.emit(code, {"ev": "run_end", "ok": exit_code == 0, "exit_code": exit_code})


def emit(project: str, ev: str, **fields) -> None:
    """Write event ``ev`` for ``project`` ("" or unknown: every project of the run)."""
    run = _RUN
    if run is not None:
        run.emit(project, {"ev": ev, **fields})


# -- the step a thread is running, for the progress bars and log lines it makes --

def set_step(project: str, step: str) -> None:
    """``step`` of ``project`` runs in this thread (:class:`vlbipy.state.StepState` calls it)."""
    _local.context = (project, step)


def clear_step(step: str) -> None:
    """``step`` ended in this thread."""
    if getattr(_local, "context", ("", ""))[1] == step:
        _local.context = ("", "")


def current_step() -> tuple[str, str]:
    """``(project, step)`` running in this thread, ``("", "")`` outside a step."""
    return getattr(_local, "context", ("", ""))


# -- progress --

class ProgressEvents:
    """The progress of one bar as events, at most one every :data:`PROGRESS_INTERVAL` seconds."""

    _ids = 0

    def __init__(self, description: str, total: Optional[float], unit: str = "") -> None:
        ProgressEvents._ids += 1
        self.id = f"{os.getpid()}-{ProgressEvents._ids}"
        self.project, self.step = current_step()
        self.description, self.total, self.unit = description, total, unit
        self.done = 0.0
        self._last = 0.0
        self._lock = threading.Lock()
        self._send(force=True)

    def _send(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < PROGRESS_INTERVAL:
            return
        self._last = now
        emit(self.project, "progress", id=self.id, step=self.step, description=self.description,
             done=self.done, total=self.total, unit=self.unit)

    def advance(self, n: float = 1) -> None:
        with self._lock:
            self.done += n
            self._send(force=self.total is not None and self.done >= self.total)

    def update(self, *, total: Optional[float] = None, description: Optional[str] = None) -> None:
        with self._lock:
            if total is not None:
                self.total = total
            if description is not None:
                self.description = description
            self._send(force=True)

    def end(self) -> None:
        emit(self.project, "progress_end", id=self.id, step=self.step)


def progress(description: str, total: Optional[float], unit: str = "") -> Optional[ProgressEvents]:
    """A :class:`ProgressEvents` for a new bar, or None when no run is followed."""
    return ProgressEvents(description, total, unit) if _RUN is not None else None


# -- log lines --

def _install_log_sink(run: _Run) -> None:
    from loguru import logger

    def sink(message) -> None:
        record = message.record
        level = record["level"].name
        project, step = current_step()
        if not step:
            from .logging_utils import warnings as run_warnings
            step = run_warnings.step
        text = str(record["message"]).strip()
        if not text:
            return
        if record["extra"].get("headline") and record["level"].no < 30:
            return                                                      # the step's start, already an event
        if record["level"].no < 30:                                    # below WARNING: a sample only
            key = (project, step)
            now = time.monotonic()
            if now - run.last_info.get(key, 0.0) < INFO_INTERVAL:
                return
            if any(w.size > MAX_INFO_BYTES for w in run.projects.values()):
                return
            run.last_info[key] = now
        run.emit(project, {"ev": "log", "step": step, "level": level, "message": text[:2000]})

    try:
        run.sink_id = logger.add(sink, level="INFO", format="{message}", enqueue=False, catch=True)
    except Exception:  # noqa: BLE001 - the display is a convenience; the run goes on without it
        run.sink_id = None
