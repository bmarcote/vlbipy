"""A small persistent pool of worker processes for the measurement-set solvers.

python-casacore holds the GIL while it reads or writes a column, so threads give
no speed-up on the part that dominates every calibration task: the table I/O.
Processes do (the whole 3 GB DATA column of an 8-part Multi-MS is read in under a
second by 16 of them, against 6.5 s single-threaded), so each solver cuts its work
into jobs that *read, reduce and return a small result* inside a worker.

The pool is started on first use and kept for the life of the interpreter: a
pipeline run calls the solvers dozens of times and must not pay the start-up
(importing numpy/scipy/casacore) each time.

Workers are plain ``python -m vlbipy.solvers.workers`` subprocesses that connect
back over a local socket. ``multiprocessing``'s own spawn/forkserver start
methods are deliberately not used: they re-import the caller's ``__main__`` in
every child, which re-runs an unguarded user script, and ``fork`` would duplicate
a process that already has CASA loaded.

A job is ``(function path, kwargs)`` with the function given as
``"package.module:name"``; arguments and results travel pickled, so they must be
small (selections, solutions) — never visibility cubes. The one large kind of
argument, a calibration table loaded in memory (a Tsys table is 57 MB pickled),
is marked ``_worker_shared``: it is sent to each worker once, keyed by a digest
of its content, and every other job refers to the worker's cached copy (see
:func:`_share`). Without that, a fringe fit of 700 scans moved 40 GB through
the sockets.

Inside a job, array work that is cut into independent blocks runs in threads
(:func:`thread_map`): numpy releases the GIL in its array loops, so those scale
with the cores even though the table I/O does not. Every job gets its share of
the cores (all of them when fewer jobs than cores run), so a few long jobs, as
one per Multi-MS part, still use the whole machine.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import importlib
import os
import queue
import subprocess
import sys
from pathlib import Path
import threading
import time
import traceback
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from multiprocessing.connection import Client, Listener
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from ..resources import (available_memory, memory_limit, memory_pressure, memory_reserve, parse_size,
                         process_rss, usable_cpus)

logger = get_logger()

#: Environment variable overriding the number of worker processes.
WORKERS_ENV = "VLBIPY_WORKERS"
#: Memory planned per worker process when sizing the pool. Measured on LBA data (32 channels, 4
#: correlations): 0.13 GB idle, 0.45 GB for a split job, up to 0.9 GB with the calibration tables it keeps.
WORKER_MEMORY = 1 << 30
#: Environment variable overriding :data:`WORKER_MEMORY` (e.g. ``2G`` for data with many more channels).
WORKER_MEMORY_ENV = "VLBIPY_WORKER_MEMORY"
#: Share of the available memory the pool is sized to fill; the rest is for the main process (CASA, the
#: concatenated results of a task, plots) and whatever else runs on the machine.
POOL_MEMORY_FRACTION = 0.75
#: Seconds to wait for the worker processes to start and connect back.
START_TIMEOUT = 120.0
#: Shared objects (calibration tables) a worker keeps; the least recently used one is dropped beyond that.
WORKER_CACHE_SIZE = 32
#: Environment variable overriding the number of threads a job uses for its array work (:func:`thread_map`).
THREADS_ENV = "VLBIPY_THREADS"

_POOL: Optional["WorkerPool"] = None
_POOL_LOCK = threading.Lock()
#: Threads the job running in this worker process may use (set by the pool with every job).
_JOB_THREADS: Optional[int] = None
#: True inside a pool worker: jobs it starts run in it rather than in a pool of its own. The pool already
#: occupies every core, and a nested pool per worker multiplied the processes (13 -> 77 during a raw plot
#: set, each initialising CASA) and starved them all — reads of 0.2 s took 80 s.
_IN_WORKER = False
_EXECUTOR: Optional[tuple] = None                # (executor, number of threads)
_EXECUTOR_LOCK = threading.Lock()
_IN_THREAD = threading.local()


_CPUS: Optional[int] = None


def _cpus() -> int:
    """CPUs this process may use (:func:`vlbipy.resources.usable_cpus`, read once per process)."""
    global _CPUS
    if _CPUS is None:
        _CPUS = usable_cpus()
    return _CPUS


def worker_memory() -> int:
    """Bytes planned per worker process: ``$VLBIPY_WORKER_MEMORY`` or :data:`WORKER_MEMORY`."""
    configured = os.environ.get(WORKER_MEMORY_ENV, "").strip()
    return max(1, parse_size(configured)) if configured else WORKER_MEMORY


def guard_enabled() -> bool:
    """True unless ``$VLBIPY_MEMORY_GUARD`` turns the :class:`MemoryGuard` off."""
    return os.environ.get(GUARD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def default_workers() -> int:
    """Number of worker processes to use: ``$VLBIPY_WORKERS``, else as many as the machine can run.

    That is every CPU this process may use (its affinity and any cgroup CPU quota), and no more than fit in
    :data:`POOL_MEMORY_FRACTION` of the memory at :func:`worker_memory` each — the memory budget, not a hard
    cap, keeps a large machine from overspawning. With the memory guard on (the default) that memory is
    :func:`~vlbipy.resources.memory_limit`, what the machine or a container / batch-job / ``systemd-run``
    limit could ever give: the guard starts each job only once the memory then available covers it, so jobs run
    in parallel whenever memory allows, also memory other programs free after the pool started (V589 on a
    laptop, 2026-12-02: 5.8 GB free at start-up made a pool of 4 workers on 10 CPUs for the whole run). An
    idle worker holds ~0.13 GB, and the one freed last is reused first, so workers the memory never lets run
    together stay small. Without the guard, the memory available at start-up sizes the pool.
    """
    configured = os.environ.get(WORKERS_ENV, "").strip()
    if configured:
        return max(1, int(configured))
    by_cpu = _cpus()
    memory = memory_limit() if guard_enabled() else available_memory()
    if memory is None:
        return max(1, by_cpu)
    return max(1, min(by_cpu, int(memory * POOL_MEMORY_FRACTION // worker_memory())))


def job_threads() -> int:
    """Threads the array work of the running job may use (:func:`thread_map`).

    ``$VLBIPY_THREADS`` when set; in a worker process, its share of the cores for the jobs running alongside
    it (set by the pool); otherwise (the main process) every usable core.
    """
    configured = os.environ.get(THREADS_ENV, "").strip()
    if configured:
        return max(1, int(configured))
    if _JOB_THREADS is not None:
        return _JOB_THREADS
    return max(1, _cpus())


def in_thread_map() -> bool:
    """True inside one of the threads of :func:`thread_map` (which then share the cores among them)."""
    return bool(getattr(_IN_THREAD, "active", False))


def thread_map(function, items) -> list:
    """``[function(item) for item in items]``, in up to :func:`job_threads` threads.

    For blocks of numpy work that do not depend on each other (numpy releases the GIL in its array loops,
    so they run on several cores at once). Each thread takes every n-th item; the results come back in
    order and an exception in any of them is raised here. A call from inside one of these threads runs
    its items one after the other.
    """
    items = list(items)
    threads = min(job_threads(), len(items))
    if threads <= 1 or in_thread_map():
        return [function(item) for item in items]

    def share(first: int) -> list:
        _IN_THREAD.active = True
        try:
            return [function(item) for item in items[first::threads]]
        finally:
            _IN_THREAD.active = False

    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None or _EXECUTOR[1] < threads:
            size = max(threads, os.cpu_count() or 1)
            _EXECUTOR = (ThreadPoolExecutor(max_workers=size, thread_name_prefix="vlbipy-array"), size)
        executor = _EXECUTOR[0]
    shares = [future.result() for future in [executor.submit(share, first) for first in range(threads)]]
    return [shares[index % threads][index // threads] for index in range(len(items))]


def resolve(function_path: str):
    """Import and return the callable named by ``"package.module:name"``."""
    module_name, _, name = function_path.partition(":")
    if not name:
        raise ValueError(f"worker function must be 'module:name', got {function_path!r}")
    return getattr(importlib.import_module(module_name), name)


class WorkerError(RuntimeError):
    """A job raised inside a worker process; the message carries the remote traceback."""


class WorkerNotImplementedError(WorkerError, NotImplementedError):
    """A job raised ``NotImplementedError`` inside a worker process: still a :class:`WorkerError`, and caught by
    ``except NotImplementedError`` too, so a fast path that does not cover a request falls back (e.g. to CASA)
    whether its jobs ran in the pool or in this process. ``remote_traceback`` holds the worker's traceback."""

    def __init__(self, message: str, remote_traceback: str = "") -> None:
        super().__init__(message)
        self.remote_traceback = remote_traceback


class WorkerStoppedError(WorkerError):
    """The memory guard stopped the job's worker: the job did not fail, the machine ran short of memory while
    it ran. :func:`run_jobs` and :func:`submit_jobs` run such a job again once memory allows."""


class SharedRef:
    """Placeholder for a shared object in a job: the worker substitutes its cached copy."""

    __slots__ = ("digest",)

    def __init__(self, digest: str) -> None:
        self.digest = digest

    def __reduce__(self):
        return (SharedRef, (self.digest,))


def _digest(value) -> str:
    """Content digest of a shared object (its arrays and plain attributes)."""
    hasher = hashlib.blake2b(digest_size=20)
    hasher.update(type(value).__qualname__.encode())
    for name, item in sorted(vars(value).items()):
        if name.startswith("_"):
            continue      # caches built on the object (row indices) are not content
        hasher.update(name.encode())
        if isinstance(item, np.ndarray):
            hasher.update(str((item.dtype, item.shape)).encode())
            hasher.update(np.ascontiguousarray(item).view(np.uint8).reshape(-1) if item.dtype != object
                          else repr(item.tolist()).encode())
        else:
            hasher.update(repr(item).encode())
    return hasher.hexdigest()


def _share(value, digests: dict, held: set, outgoing: dict, depth: int = 0):
    """Replace every ``_worker_shared`` object in ``value`` (dicts, lists, tuples) by a :class:`SharedRef`.

    ``digests`` caches the digest per object id for one map call, ``held`` holds the digests the target worker
    already has, and objects it lacks are put in ``outgoing`` to travel with the job.
    """
    if getattr(type(value), "_worker_shared", False):
        key = id(value)
        if key not in digests:
            digests[key] = _digest(value)
        digest = digests[key]
        if digest not in held:
            outgoing[digest] = value
        return SharedRef(digest)
    if depth > 6:
        return value
    if isinstance(value, dict):
        return {k: _share(v, digests, held, outgoing, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_share(v, digests, held, outgoing, depth + 1) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_share(v, digests, held, outgoing, depth + 1) for v in value)
    return value


def _unshare(value, cache: "OrderedDict", depth: int = 0):
    """Inverse of :func:`_share` inside a worker: substitute the cached objects."""
    if isinstance(value, SharedRef):
        cache.move_to_end(value.digest)
        return cache[value.digest]
    if depth > 6:
        return value
    if isinstance(value, dict):
        return {k: _unshare(v, cache, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_unshare(v, cache, depth + 1) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_unshare(v, cache, depth + 1) for v in value)
    return value


#: Seconds between two looks of the memory guard at the machine and the workers.
GUARD_INTERVAL = 0.5
#: A job function not measured yet is planned at this many times :func:`worker_memory`; once one of its jobs has
#: run, at :data:`GUARD_MARGIN` times the most it was seen to take.
GUARD_UNKNOWN_FACTOR = 2.0
GUARD_MARGIN = 1.25
#: How many recent measurements of each job/step function are kept (in memory and in ``.vlbipy_memory.json``),
#: and the quantile of them a new one is planned at. The largest ever seen made one 6 GB fringe-fit scan plan
#: every later scan at 7.2 GB, and the campaign's fringe fits ran one job at a time with 11 GB free; a job above
#: its plan is what the pause and stop of the guard are for.
SAMPLES_KEPT = 32
ESTIMATE_QUANTILE = 0.9
#: Environment variable turning the memory guard off (``0``).
GUARD_ENV = "VLBIPY_MEMORY_GUARD"
#: Times jobs the memory guard stopped are run again (in a fresh pool, once memory allows) before their step
#: fails: in V589C (2026-11-13) a split stopped while it had grown by nothing cost a phase calibrator its
#: self-calibration, and the target its interpolation between two phase calibrators.
GUARD_RETRIES = 1
#: Longest wait, in seconds, for the memory to come back before such a retry (it is tried anyway afterwards).
GUARD_RETRY_WAIT = 600.0
#: A stopped job that had grown by less than this did not cause the shortage (said so in the message).
GUARD_SMALL_GROWTH = 256 << 20
#: Seconds a job that grew by little is spared while a job of another vlbipy process grew by more (that process
#: stops its own first, :class:`MemoryScheduler`).
GUARD_DEFER = 5.0
#: An idle worker holding more than this is restarted when memory is short (:meth:`MemoryScheduler._recycle_idle`),
#: at most once every :data:`RECYCLE_INTERVAL` seconds.
RECYCLE_MIN_RSS = 512 << 20
#: Seconds after which a paused job is resumed even if memory is still short (not in danger): a paused job may hold
#: a lock (a table, a file) the running ones wait for, and nothing would then move.
GUARD_PAUSE_MAX = 60.0
#: A job waiting for memory this long (seconds) has its worker restarted if it holds memory from earlier jobs
#: (:meth:`WorkerPool._shed`): a restart costs about a second, so brief waits are left alone.
GUARD_SHED_AFTER = 10.0
#: Memory stall (PSI ``full avg10``, percent; :func:`vlbipy.resources.memory_pressure`) above which no new job
#: starts, and above which, held for :data:`GUARD_PRESSURE_FOR` seconds, the guard stops the job that grew most
#: (it runs again once memory allows), as when memory runs out.
GUARD_PRESSURE_ADMIT = 20.0
GUARD_PRESSURE_STOP = 50.0
GUARD_PRESSURE_FOR = 20.0
RECYCLE_INTERVAL = 2.0


def _estimate_key(function: str, step: str = "") -> str:
    """What the memory of ``function`` jobs started by pipeline ``step`` is learnt under (``function@step``)."""
    return f"{function}@{step}" if step else function


def _current_step() -> str:
    """The pipeline step running in this thread ("" outside one)."""
    from ..logging_utils import warnings
    try:
        return warnings.step
    except Exception:  # noqa: BLE001 - only an estimate depends on it
        return ""


def _quantile(values) -> float:
    """:data:`ESTIMATE_QUANTILE` of ``values`` (linear interpolation)."""
    ordered = sorted(values)
    position = ESTIMATE_QUANTILE * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _add_sample(store: dict, function: str, value: float) -> float:
    """Keep ``value`` among the last :data:`SAMPLES_KEPT` of ``function`` in ``store``; return the new estimate."""
    values = store.setdefault(function, [])
    values.append(float(value))
    del values[:-SAMPLES_KEPT]
    return _quantile(values)


def _hard_available() -> Optional[int]:
    """Available memory below the hard limits (:func:`vlbipy.resources.available_memory` with ``hard``)."""
    try:
        return available_memory(hard=True)
    except TypeError:                         # replaced by a stand-in that takes no argument (tests)
        return available_memory()


def _wait_for_memory(timeout: Optional[float] = None) -> None:
    """Wait (at most ``timeout`` s, default :data:`GUARD_RETRY_WAIT`) until the memory a job needs is back:
    the reserve kept for the machine plus one worker's worth, below the hard limits."""
    deadline = time.monotonic() + (GUARD_RETRY_WAIT if timeout is None else timeout)
    needed = memory_reserve() + worker_memory()
    while True:
        free = _hard_available()
        if free is None or free >= needed or time.monotonic() >= deadline:
            return
        time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))


class MemoryScheduler:
    """Keeps all the memory-hungry work of this process — worker jobs and pipeline steps — within the memory the
    machine has, whatever machine it is; one per process (:func:`get_scheduler`), shared by every project of a
    campaign and every pool.

    What a job or a step really takes depends on the data (channels, correlations, rows per part): the flag_quack
    ramps of an EVN experiment took 1.9 GB per worker against the 1 GB planned, 18 workers outgrew a 31 GB
    machine and the system's out-of-memory killer took the user's whole terminal session with them. So, on every
    platform:

    * every job's and step's growth over its process's resident memory before it started is followed while it
      runs, and the most each kind took is learnt — per GB of the project's measurement set for the steps, which
      scale with the data — and kept in each project's ``.vlbipy_memory.json`` for the next run
      (:meth:`load`, :meth:`save`). A job never measured is planned at :data:`GUARD_UNKNOWN_FACTOR` times
      :func:`worker_memory`, a step at :func:`worker_memory`;
    * a job or step starts only when the available memory (:func:`vlbipy.resources.available_memory`: the
      system's, or the room under a container / batch-job / ``systemd-run`` limit) covers it, what the running
      ones are still expected to grow, what the jobs of the *other* vlbipy processes on the machine are still
      expected to grow (:mod:`vlbipy.memory_ledger`), and :func:`vlbipy.resources.memory_reserve` for the rest
      of the machine — but one job and one step always run, so the work never stalls;
    * below the reserve, the worker job growing fastest is paused (SIGSTOP; its memory stays where it is but
      stops growing) while the others finish and free theirs, and resumed (SIGCONT) once its remaining growth
      fits again — at least one job always keeps running;
    * should the available memory still fall below half the reserve (a job far larger than anything learnt),
      the job that grew most is stopped instead of the operating system picking a victim — possibly the
      terminal — for us. When it grew by little and a job of another vlbipy process grew by more, that process
      is given :data:`GUARD_DEFER` seconds to stop its own first. The stopped job raises
      :class:`WorkerStoppedError`, and it alone runs again (:data:`GUARD_RETRIES`) once memory allows, in a
      fresh worker; long jobs pick up where they stopped (the import's parts, :func:`vlbipy.solvers.idi_import.
      write_part_job`).
    """

    def __init__(self) -> None:
        self.reserve = memory_reserve()
        self.default = int(GUARD_UNKNOWN_FACTOR * worker_memory())
        self.learnt: dict[str, int] = {}             # planned bytes per function (ESTIMATE_QUANTILE of samples)
        self.per_gb: dict[str, float] = {}           # ... per GB of measurement set, for steps
        self.samples: dict[str, list] = {}           # recent growths per function, newest last
        self.per_gb_samples: dict[str, list] = {}
        self.running: dict = {}
        self.stopped: dict = {}
        self.paused: list = []
        self._cond = threading.Condition()
        self._closed = False
        self._waiting_logged = 0.0
        self._short_since: Optional[float] = None
        self._stalled_since: Optional[float] = None
        self._pools: "weakref.WeakSet" = weakref.WeakSet()
        self._recycled = 0.0
        self._thread = threading.Thread(target=self._watch, name="vlbipy-memory-scheduler", daemon=True)
        self._thread.start()

    # -- planning --
    def expected(self, function: str, size_gb: Optional[float] = None, kind: str = "job", step: str = "") -> int:
        """Bytes a job of ``function`` (a step, with ``kind="step"``, of a ``size_gb`` GB measurement set) is
        planned to take: per GB of data when that was learnt and the size is known (a larger epoch takes more),
        else the most it was seen to take, with :data:`GUARD_MARGIN`.

        A worker job started by pipeline ``step`` is planned from the jobs of that step: one function serves
        steps of very different sizes (a GG087A fringe-fit scan job took 1.2 GB in the MBD fits and 4-5 GB in
        ``scan_snr``, and 16 of them planned at 1.2 GB swapped the machine). Never seen in that step, it is
        planned at no less than :attr:`default`."""
        if size_gb and function in self.per_gb:
            return int(GUARD_MARGIN * self.per_gb[function] * size_gb)
        keyed = _estimate_key(function, step)
        if keyed in self.learnt:
            return int(GUARD_MARGIN * self.learnt[keyed])
        if function in self.learnt:
            planned = int(GUARD_MARGIN * self.learnt[function])
            return max(planned, self.default) if keyed != function and kind == "job" else planned
        return self.default if kind == "job" else worker_memory()

    def _remaining(self, job: dict) -> int:
        return max(0, job["expected"] - job["growth"])

    def _still_to_grow(self, exclude=None) -> int:
        return sum(self._remaining(job) for key, job in self.running.items() if key != exclude)

    @staticmethod
    def _others() -> int:
        from ..memory_ledger import others_reserved
        try:
            return others_reserved()
        except Exception:  # noqa: BLE001 - the record is advisory
            return 0

    def add_pool(self, pool: "WorkerPool") -> None:
        """Let the scheduler restart the idle workers of ``pool`` when memory is short (:meth:`_recycle_idle`)."""
        self._pools.add(pool)

    def _recycle_idle(self) -> None:
        """Restart the idle worker holding most memory, when it holds more than a fresh one would by a margin.

        An idle worker keeps the heap its jobs freed and the calibration tables it was sent: 15 idle workers of a
        GG087A run held 23 GB of a 36 GB limit while the next jobs waited for memory, or were stopped. A fresh
        worker starts at ~0.13 GB. At most one restart every :data:`RECYCLE_INTERVAL` seconds."""
        now = time.monotonic()
        if now - self._recycled < RECYCLE_INTERVAL:
            return
        self._recycled = now
        for pool in list(self._pools):
            try:
                if pool.recycle_idle(RECYCLE_MIN_RSS):
                    return
            except Exception as exc:  # noqa: BLE001 - a recycle is an optimisation
                logger.debug("memory scheduler: could not restart an idle worker ({!r})", exc)

    # -- jobs and steps --
    def admit(self, key, function: str, *, pid: Optional[int] = None, kind: str = "job",
              size_gb: Optional[float] = None, stop=None, label: str = "", on_wait=None, step: str = "") -> None:
        """Wait until a job of ``function`` (``kind`` "job": a worker process ``pid`` that ``stop()`` kills; "step":
        a pipeline step of this process) fits in memory, then account it under ``key``.

        ``pid`` may be a callable, read once the job is admitted. ``on_wait()``, when given, is called (without the
        scheduler's lock) each time the job has to wait: a pool uses it to restart the worker the job will run in
        when that worker holds memory from earlier jobs, which an idle-worker recycle cannot reach. ``step``:
        the pipeline step that started a worker job, whose jobs it is planned from (:meth:`expected`)."""
        waiting_since = time.monotonic()
        with self._cond:
            expected = self.expected(function, size_gb, kind, step)
            while not self._closed and any(job["kind"] == kind for job in self.running.values()):
                # Planned anew each time: a running job of the same kind may have outgrown the estimate meanwhile.
                expected = self.expected(function, size_gb, kind, step)
                free = available_memory()
                if free is None:
                    break
                if free - self.reserve >= expected + self._still_to_grow() + self._others() and \
                        (memory_pressure() or 0.0) < GUARD_PRESSURE_ADMIT:
                    break
                # Memory short: idle workers give back what they hold before anything waits for long.
                self._cond.release()
                try:
                    # After a short wait only: what the worker holds (its cache of calibration tables, ~1.7 GB
                    # in a GG087A fringe fit against 0.12 GB fresh) counts against every waiting job, 15 of
                    # them held 17 GB while one job ran.
                    if on_wait is not None and time.monotonic() - waiting_since >= GUARD_SHED_AFTER:
                        try:
                            on_wait()
                        except Exception as exc:  # noqa: BLE001 - freeing memory is an optimisation
                            logger.debug("memory scheduler: could not free memory for a waiting job ({!r})", exc)
                    self._recycle_idle()
                finally:
                    self._cond.acquire()
                now = time.monotonic()
                if now - self._waiting_logged > 60:
                    self._waiting_logged = now
                    logger.info("memory scheduler: {} job(s)/step(s) running ({} paused), {:.1f} GB available "
                                "(keeping {:.1f} GB free); the next {} ({:.1f} GB expected) waits",
                                len(self.running), len(self.paused), free / 2**30, self.reserve / 2**30,
                                label or _job_desc(function), expected / 2**30)
                self._cond.wait(GUARD_INTERVAL)
            pid = os.getpid() if pid is None else (pid() if callable(pid) else pid)
            baseline = process_rss(pid)
            self.running[key] = {"function": function, "pid": pid, "kind": kind, "size_gb": size_gb,
                                 "stop": stop, "expected": expected, "baseline": baseline or 0,
                                 "measured": baseline is not None, "growth": 0, "rate": 0, "together": 1,
                                 "step": step}
            if kind == "step":
                # Steps share one process: its growth is theirs together, so each learns its share.
                steps = [job for job in self.running.values() if job["kind"] == "step"]
                for job in steps:
                    job["together"] = max(job["together"], len(steps))
        self._publish()

    def release(self, key, peak: Optional[int] = None) -> None:
        """``key`` finished: learn what it took (``peak``, the growth the worker measured itself, else the largest
        the samples saw) and let waiting jobs re-check."""
        with self._cond:
            job = self.running.pop(key, None)
            if key in self.paused:
                self.paused.remove(key)
            if job is not None:
                self._update(job)
                growth = max(job["growth"], int(peak)) if peak is not None else (job["growth"] if job["measured"]
                                                                                  else None)
                if growth is not None:
                    self._learn(job, growth)
            self._cond.notify_all()
        self._publish()

    def _learn(self, job: dict, growth: int) -> None:
        function = job["function"]
        growth = growth / job.get("together", 1)
        self.learnt[function] = int(_add_sample(self.samples, function, growth))
        keyed = _estimate_key(function, job.get("step", ""))
        if keyed != function:
            self.learnt[keyed] = int(_add_sample(self.samples, keyed, growth))
        if job.get("size_gb"):
            self.per_gb[function] = _add_sample(self.per_gb_samples, function, growth / job["size_gb"])

    @staticmethod
    def _update(job: dict) -> None:
        if not job["measured"]:
            return
        rss = process_rss(job["pid"])
        if rss is not None:
            job["growth"] = max(job["growth"], rss - job["baseline"])

    # -- learnt figures, kept with each project --
    def save(self, path) -> None:
        """Write what was learnt to ``path`` (a project's ``.vlbipy_memory.json``): the recent measurements, which
        already hold what :meth:`load` read from it, and the estimates made of them."""
        import json
        path = Path(path)
        with self._cond:
            figures = {"bytes": dict(self.learnt), "per_gb": dict(self.per_gb),
                       "samples": {f: list(v) for f, v in self.samples.items()},
                       "per_gb_samples": {f: list(v) for f, v in self.per_gb_samples.items()}}
        try:
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps({"version": 2, **figures}, indent=1, sort_keys=True))
            os.replace(temporary, path)
        except (OSError, ValueError) as exc:
            logger.debug("memory scheduler: cannot keep what was learnt in {} ({})", path, exc)

    def load(self, path) -> None:
        """Start from what an earlier run learnt (``path``, a project's ``.vlbipy_memory.json``)."""
        import json
        try:
            figures = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return
        with self._cond:
            for samples, estimates, name, cast in ((self.samples, self.learnt, "bytes", int),
                                                   (self.per_gb_samples, self.per_gb, "per_gb", float)):
                kept = figures.get("samples" if name == "bytes" else "per_gb_samples") or {}
                # Version 1 files kept only the largest growth: it counts as one measurement.
                for function, value in (figures.get(name) or {}).items():
                    kept.setdefault(function, [value])
                for function, values in kept.items():
                    values = [float(v) for v in values][-SAMPLES_KEPT:]
                    # The projects of a campaign share their figures: the longest record is the most informed.
                    if values and len(values) > len(samples.get(function, ())):
                        samples[function] = values
                        estimates[function] = cast(_quantile(values))

    # -- the watch --
    def _watch(self) -> None:
        while not self._closed:
            time.sleep(GUARD_INTERVAL)
            try:
                self._check()
            except Exception as exc:  # noqa: BLE001 - the scheduler must outlive any one bad reading
                logger.debug("memory scheduler: {!r}", exc)

    def _publish(self) -> None:
        from ..memory_ledger import publish
        with self._cond:
            reserved = self._still_to_grow()
            growth = max([job["growth"] for job in self.running.values() if job["kind"] == "job"], default=0)
            paused = len(self.paused)
        try:
            publish(reserved, growth=growth, paused=paused)
        except Exception as exc:  # noqa: BLE001 - the record is advisory
            logger.debug("memory ledger: {!r}", exc)

    def _check(self) -> None:
        """One look at the running jobs and the machine (:meth:`_watch`)."""
        victim = None
        with self._cond:
            if not self.running:
                self._short_since = None
                return
            for job in self.running.values():
                before = job["growth"]
                self._update(job)
                job["rate"] = job["growth"] - before
                # A job outgrowing its plan is planned anew, so what it may still take keeps others waiting.
                if job["measured"] and job["growth"] > job["expected"]:
                    job["expected"] = int(GUARD_MARGIN * job["growth"])
                # ... and so is every job of its kind not started yet, before its own estimate is learnt.
                if job["measured"] and job["kind"] == "job" and job.get("together", 1) == 1:
                    keyed = _estimate_key(job["function"], job.get("step", ""))
                    if job["growth"] > self.learnt.get(keyed, 0):
                        self.learnt[keyed] = job["growth"]
            soft, free = available_memory(), _hard_available()
            if free is None:
                return
            self._resume_what_fits(soft if soft is not None else free)
            short = (soft if soft is not None else free) < self.reserve
            if short and free >= self.reserve / 2:
                self._pause_fastest()
            if free >= self.reserve / 2:
                self._short_since = None
            else:
                victim = self._victim(free)
            pressure = memory_pressure()
            if pressure is None or pressure < GUARD_PRESSURE_STOP:
                self._stalled_since = None
            elif self._stalled_since is None:
                self._stalled_since = time.monotonic()
            elif victim is None and time.monotonic() - self._stalled_since >= GUARD_PRESSURE_FOR:
                victim = self._victim(free, pressure=pressure)
                self._stalled_since = time.monotonic()      # the next stop only if the stall goes on as long again
        if short or self.paused:
            self._recycle_idle()
        self._publish()
        if victim is not None:
            function, reason = victim
            logger.error("memory guard: stopped a {} job: {}", _job_desc(function), reason)

    def _workers(self, paused: Optional[bool] = None) -> list:
        return [key for key, job in self.running.items() if job["kind"] == "job" and job["stop"] is not None
                and (paused is None or (key in self.paused) == paused)]

    def _pause_fastest(self) -> None:
        """Below the reserve: pause the job growing fastest, while another job keeps running."""
        active = self._workers(paused=False)
        growing = [key for key in active if self.running[key]["rate"] > 0]
        if len(active) < 2 or not growing:
            return
        key = max(growing, key=lambda k: self.running[k]["rate"])
        if _signal_tree(self.running[key]["pid"], pause=True):
            self.paused.append(key)
            job = self.running[key]
            job["paused_at"] = time.monotonic()
            logger.info("memory scheduler: paused a {} job ({:.1f} GB grown, {:.1f} GB more expected) while "
                        "others finish", _job_desc(job["function"]), job["growth"] / 2**30,
                        self._remaining(job) / 2**30)

    def _resume_what_fits(self, free: int) -> None:
        """Resume the job paused first once its remaining growth fits (or nothing else is running)."""
        if not self.paused:
            return
        key = self.paused[0]
        job = self.running.get(key)
        if job is None:
            self.paused.pop(0)
            return
        nothing_else = not self._workers(paused=False)
        # Not while the work stalls on memory: a job resumed then only swaps (and is stopped by the stall guard).
        overdue = time.monotonic() - job.get("paused_at", 0.0) > GUARD_PAUSE_MAX and free >= self.reserve / 2 \
            and (memory_pressure() or 0.0) < GUARD_PRESSURE_ADMIT
        if nothing_else or overdue or free - self.reserve >= self._remaining(job) + self._still_to_grow(exclude=key) \
                + self._others():
            if _signal_tree(job["pid"], pause=False) or nothing_else:
                self.paused.pop(0)
                logger.info("memory scheduler: resumed the paused {} job", _job_desc(job["function"]))
                self._cond.notify_all()

    def _victim(self, free: int, pressure: Optional[float] = None):
        """Below half the reserve, or stalled on memory (``pressure``, percent): stop the job that grew most (paused
        ones included); returns (function, reason)."""
        candidates = [key for key in self._workers() if key not in self.stopped]
        if not candidates:
            return None
        key = max(candidates, key=lambda k: self.running[k]["growth"])
        job = self.running[key]
        now = time.monotonic()
        if self._short_since is None:
            self._short_since = now
        if job["growth"] < GUARD_SMALL_GROWTH and now - self._short_since < GUARD_DEFER:
            from ..memory_ledger import others_growth
            try:
                if others_growth() > job["growth"]:
                    return None                    # another vlbipy's job grew more: let it stop its own first
            except Exception:  # noqa: BLE001 - advisory
                pass
        elsewhere = (" (the memory went to another process: the pipeline itself, another job's children or "
                     "another program)" if job["growth"] < GUARD_SMALL_GROWTH else "")
        situation = (f"{free / 2**30:.1f} GB of memory left (less than half of the {self.reserve / 2**30:.1f} GB "
                     f"kept free for the machine)" if pressure is None else
                     f"the work stalled on memory {pressure:.0f}% of the time for {GUARD_PRESSURE_FOR:.0f} s "
                     f"(swapping at the memory limit)")
        reason = (f"stopped by the vlbipy memory guard: {situation} while this job had grown "
                  f"by {job['growth'] / 2**30:.1f} GB{elsewhere}; it runs again once memory allows, else "
                  f"resume the run (the step re-runs) or set {WORKERS_ENV} lower")
        self.stopped[key] = reason
        if key in self.paused:
            self.paused.remove(key)
        self._stop(key)
        return job["function"], reason

    def _stop(self, key) -> None:
        stop = self.running.get(key, {}).get("stop")
        if stop is not None:
            stop()

    def take_stopped(self, key) -> Optional[str]:
        """Why ``key`` was stopped (forgotten once asked), or None when it was not."""
        with self._cond:
            return self.stopped.pop(key, None)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


#: The memory guard was the scheduler's first form; the name stays for code and tests that use it.
MemoryGuard = MemoryScheduler

_SCHEDULER: Optional[MemoryScheduler] = None
_SCHEDULER_LOCK = threading.Lock()


def get_scheduler() -> Optional[MemoryScheduler]:
    """The process's :class:`MemoryScheduler`, started at first use; None when ``$VLBIPY_MEMORY_GUARD`` is 0."""
    global _SCHEDULER
    if not guard_enabled():
        return None
    with _SCHEDULER_LOCK:
        if _SCHEDULER is None or _SCHEDULER._closed:
            _SCHEDULER = MemoryScheduler()
        return _SCHEDULER


def close_scheduler() -> None:
    """Stop the scheduler and remove this process's entry in the shared record (registered with ``atexit``)."""
    global _SCHEDULER
    with _SCHEDULER_LOCK:
        if _SCHEDULER is not None:
            _SCHEDULER.close()
            _SCHEDULER = None
    from ..memory_ledger import close
    close()


def _signal_tree(pid: int, *, pause: bool) -> bool:
    """Pause (SIGSTOP) or resume (SIGCONT) process ``pid`` and its children; True when it was signalled."""
    import signal
    number = signal.SIGSTOP if pause else signal.SIGCONT
    pids = [pid]
    try:
        import psutil  # noqa: WPS433 - optional: without it the worker alone is paused
        pids += [child.pid for child in psutil.Process(pid).children(recursive=True)]
    except Exception:  # noqa: BLE001
        pass
    done = False
    for each in pids:
        try:
            os.kill(each, number)
            done = True
        except OSError:
            pass
    return done


class WorkerPool:
    """``size`` worker subprocesses, each serving one job at a time over its own connection."""

    def __init__(self, size: int) -> None:
        """Start ``size`` workers and wait until every one has connected back."""
        self.size = int(size)
        authkey = os.urandom(32)
        # A backlog for every worker: multiprocessing's default is 1, and on macOS a Unix socket whose
        # backlog is full refuses a connection (ECONNREFUSED) instead of queueing it, so workers starting
        # together while another one is still in its handshake would exit, and accept() wait for them
        # until START_TIMEOUT.
        listener = Listener(authkey=authkey, backlog=max(1, self.size))
        environment = dict(os.environ)
        # One job per core: numerical libraries inside a worker must not start their own thread teams.
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VLBIPY_FFT_WORKERS"):
            environment[name] = "1"
        environment["VLBIPY_WORKER_AUTHKEY"] = authkey.hex()
        # A command-line run keeps library warnings off the terminal: the workers send theirs to its run log.
        from ..logging_utils import WARNINGS_LOG_ENV, capturing_python_warnings, logging_setup
        environment.pop(WARNINGS_LOG_ENV, None)
        if capturing_python_warnings():
            environment[WARNINGS_LOG_ENV] = os.pathsep.join(logging_setup()["files"])
        self._command = [sys.executable, "-m", "vlbipy.solvers.workers", str(listener.address)]
        self._environment = environment
        self._processes = [subprocess.Popen(self._command, env=environment, stdin=subprocess.DEVNULL)
                           for _ in range(self.size)]
        # A worker that cannot start (broken environment) would leave accept() waiting for ever.
        raw_socket = getattr(getattr(listener, "_listener", None), "_socket", None)
        if raw_socket is not None:
            raw_socket.settimeout(START_TIMEOUT)
        try:
            # Workers connect in whatever order they start: each says its pid, so that connection i is the one of
            # process i (stopping worker i must cut its own job, not another's).
            accepted = {}
            for _ in range(self.size):
                connection = listener.accept()
                accepted[connection.recv()] = connection
            self._connections = [accepted[process.pid] for process in self._processes]
        except (OSError, KeyError, EOFError) as exc:
            for process in self._processes:
                process.kill()
            listener.close()
            raise RuntimeError(f"the solver worker processes did not start within {START_TIMEOUT:.0f} s "
                               f"({sys.executable} -m vlbipy.solvers.workers): {exc!r}") from exc
        # Kept open: a worker the memory scheduler stopped (or that died) is replaced, the other jobs go on.
        self._listener = listener
        self._respawn_lock = threading.Lock()
        # A queue, so a caller with more jobs in flight than workers waits for one to come free; last in,
        # first out, so the worker freed last (its libraries already loaded) is the one reused.
        self._idle: queue.LifoQueue = queue.LifoQueue()
        for index in reversed(range(self.size)):
            self._idle.put(index)
        # Digests of the shared objects each worker holds (mirrors the worker's LRU cache).
        self._held: list[OrderedDict] = [OrderedDict() for _ in range(self.size)]
        self._threads = ThreadPoolExecutor(max_workers=self.size)
        self.closed = False
        self.guard = get_scheduler()
        if self.guard is not None:
            self.guard.add_pool(self)

    @property
    def busy(self) -> bool:
        """True while any worker is running a job (the pool must not be closed under it)."""
        return self._idle.qsize() < self.size

    def threads_for(self, together: int) -> int:
        """Threads each of ``together`` jobs running at once may use for its array work (its share of the cores)."""
        return max(1, _cpus() // max(1, min(int(together), self.size)))

    def _run(self, job: tuple, digests: Optional[dict] = None, threads: int = 1, step: str = "") -> object:
        """Send one job to an idle worker and return its result (raises :class:`WorkerError` on failure).

        ``digests`` caches shared-object digests by object id for one call (:meth:`run` or :meth:`map`): two
        maps running at once (two threads of the main process) must not share it. ``threads`` is the job's share
        of the cores (:func:`job_threads` in the worker), passed by each call rather than kept on the pool.
        """
        for attempt in range(GUARD_RETRIES + 1):
            try:
                return self._run_once(job, digests, threads, step)
            except WorkerStoppedError as exc:
                if attempt == GUARD_RETRIES or self.closed:
                    raise
                # Only this job runs again, in a fresh worker: the others were never touched. Jobs write fresh
                # outputs or are idempotent (flags, columns rewritten whole), and long ones resume.
                logger.warning("memory guard: a {} job was stopped; running it again once memory allows ({})",
                               _job_desc(job[0]), str(exc).splitlines()[0][:200])
                _wait_for_memory()
        raise AssertionError("unreachable")

    def _run_once(self, job: tuple, digests: Optional[dict], threads: int, step: str = "") -> object:
        """One attempt of :meth:`_run`."""
        index = self._idle.get()
        if self.closed:
            self._idle.put(index)
            raise RuntimeError("the worker pool is closed")
        key = ("job", id(self), index)
        if self.guard is not None:
            try:
                self.guard.admit(key, job[0], pid=lambda: self._processes[index].pid,
                                 stop=functools.partial(self._stop_worker, index),
                                 on_wait=functools.partial(self._shed, index), step=step)
            except BaseException:
                self._idle.put(index)
                raise
        peak = None
        try:
            connection = self._connections[index]
            function_path, kwargs = job
            held, outgoing = self._held[index], {}
            kwargs = _share(kwargs, {} if digests is None else digests, held, outgoing)
            for digest in outgoing:
                held[digest] = True
            for digest in kwargs_digests(kwargs):
                held.move_to_end(digest)
            while len(held) > WORKER_CACHE_SIZE:
                held.popitem(last=False)
            _send_message(connection, (function_path, kwargs, outgoing, threads))
            ok, payload, not_implemented, *measured = _recv_message(connection)
            peak = measured[0] if measured else None
        except (EOFError, OSError) as exc:
            # The worker died (stopped by the scheduler, out of memory, a crash in a C library): a fresh one
            # takes its place, and the job's failure is reported.
            stopped = self.guard.take_stopped(key) if self.guard is not None else None
            if not stopped and _killed_by_kernel(self._processes[index]):
                # The kernel's out-of-memory killer (workers are its first choice, _volunteer_for_oom_kill): the
                # job runs again once memory allows, like one the scheduler stopped.
                stopped = "killed by the kernel (SIGKILL; out of memory?)"
            try:
                self._respawn(index)
            except Exception as again:  # noqa: BLE001 - without its worker the pool cannot go on
                logger.warning("worker pool: worker {} could not be restarted ({}); closing the pool", index, again)
                self.closed = True
            if stopped:
                raise WorkerStoppedError(f"worker process running {job[0]} {stopped}") from exc
            raise WorkerError(f"worker process running {job[0]} died: {exc!r}") from exc
        finally:
            if self.guard is not None:
                self.guard.release(key, peak)
                self.guard.take_stopped(key)
            self._idle.put(index)
        if not ok and not_implemented is not None:
            raise WorkerNotImplementedError(not_implemented, payload)
        if not ok:
            raise WorkerError(f"worker job {job[0]} failed:\n{payload}")
        return payload

    def _stop_worker(self, index: int) -> None:
        """Kill worker ``index`` and whatever it started (a CASA or difmap child would otherwise live on, keeping
        the worker's socket open, so the job waiting on it would never learn that it died)."""
        process = self._processes[index]
        try:
            import psutil  # noqa: WPS433 - optional
            for child in psutil.Process(process.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except Exception:  # noqa: BLE001 - psutil missing, or the worker already gone
            pass
        try:
            process.kill()
        except OSError:
            pass
        if index < len(self._connections):
            import socket
            try:
                duplicate = os.dup(self._connections[index].fileno())
                with socket.socket(fileno=duplicate) as peer:
                    peer.shutdown(socket.SHUT_RDWR)          # wakes the job thread blocked in recv()
            except OSError:
                pass

    def _shed(self, index: int) -> None:
        """Restart worker ``index``, taken for a job that waits for memory, if it holds more than
        :data:`RECYCLE_MIN_RSS` from earlier jobs. Workers taken by waiting jobs are not idle, so without this
        14 of them held 22 GB of a GG087A+GG087B+GG088 fringe fit while one job ran and was stopped."""
        if not self.closed and (process_rss(self._processes[index].pid) or 0) > RECYCLE_MIN_RSS:
            logger.debug("worker pool: restarting worker {} before its job, which waits for memory", index)
            self._respawn(index)

    def recycle_idle(self, min_rss: int) -> bool:
        """Restart the idle worker holding most memory, if it holds more than ``min_rss``; True when one was."""
        if self.closed:
            return False
        taken = []
        try:
            while True:
                try:
                    taken.append(self._idle.get_nowait())
                except queue.Empty:
                    break
            sizes = {index: process_rss(self._processes[index].pid) or 0 for index in taken}
            if not sizes:
                return False
            index = max(sizes, key=sizes.get)
            if sizes[index] <= min_rss:
                return False
            logger.debug("worker pool: restarting idle worker {} ({:.1f} GB held)", index, sizes[index] / 2**30)
            self._respawn(index)
            return True
        finally:
            for index in reversed(taken):
                self._idle.put(index)

    def _respawn(self, index: int) -> None:
        """Replace worker ``index`` (dead or stopped) with a fresh process."""
        with self._respawn_lock:
            old = self._processes[index]
            try:
                old.kill()
            except OSError:
                pass
            try:
                old.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                self._connections[index].close()
            except OSError:
                pass
            process = subprocess.Popen(self._command, env=self._environment, stdin=subprocess.DEVNULL)
            connection = self._listener.accept()
            pid = connection.recv()
            if pid != process.pid:
                connection.close()
                process.kill()
                raise RuntimeError(f"a worker that was not started for slot {index} connected (pid {pid})")
            self._processes[index], self._connections[index] = process, connection
            self._held[index] = OrderedDict()

    def run(self, function_path: str, kwargs: dict, step: Optional[str] = None) -> object:
        """Run ``function(**kwargs)`` in an idle worker (waiting for one) and return its result. ``step``: the
        pipeline step it is for (default: the one running in this thread)."""
        return self._run((function_path, kwargs), digests={}, threads=self.threads_for(self.size),
                         step=_current_step() if step is None else step)

    def map(self, function_path: str, jobs: list[dict], on_done=None, workers: Optional[int] = None) -> list:
        """Run ``function(**kwargs)`` for every kwargs dict of ``jobs``, at most ``workers`` (default: the pool
        size) at a time; results come back in job order.

        ``on_done``, when given, is called once per finished job (in completion order), which is what
        drives the progress bars of :func:`run_jobs`. When a job fails, the jobs not started yet are cancelled
        and the running ones are waited for (they may be writing the same measurement set) before its
        exception is raised.
        """
        if self.closed:
            raise RuntimeError("the worker pool is closed")
        together = max(1, min(int(workers or self.size), self.size, len(jobs)))
        # The cores are shared among the jobs that run at the same time (see :func:`thread_map`). Object ids are
        # only stable while the caller holds the jobs: each map has its own digest cache.
        threads, digests = self.threads_for(together), {}
        executor = self._threads if together >= self.size else ThreadPoolExecutor(max_workers=together)
        futures: list[Future] = []
        try:
            step = _current_step()             # of this thread: the executor's threads run no step
            futures = [executor.submit(self._run, (function_path, kwargs), digests, threads, step)
                       for kwargs in jobs]
            results = [None] * len(futures)
            positions = {future: index for index, future in enumerate(futures)}
            for future in as_completed(positions):
                results[positions[future]] = future.result()
                if on_done is not None:
                    on_done()
            return results
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            raise
        finally:
            if executor is not self._threads:
                executor.shutdown(wait=False)

    def close(self) -> None:
        """Stop the workers (closing a connection ends that worker's loop)."""
        if self._threads is None:
            return
        self.closed = True
        self._threads.shutdown(wait=True)
        self._threads = None
        try:
            self._listener.close()
        except OSError:
            pass
        for connection in self._connections:
            connection.close()
        for process in self._processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def get_pool(workers: Optional[int] = None) -> WorkerPool:
    """Return the shared pool, starting it (or restarting it with another size) when needed.

    A pool running jobs is never restarted for another size: that would cut off the jobs of another thread (the
    plot workers of :mod:`vlbipy.plot_jobs`). The caller gets the running pool, and :meth:`WorkerPool.map` then
    runs at most the ``workers`` it asked for at a time.
    """
    global _POOL
    size = int(workers) if workers else default_workers()
    with _POOL_LOCK:
        if _POOL is None or _POOL.closed or (workers and _POOL.size != size and not _POOL.busy):
            if _POOL is not None:
                _POOL.close()
            _POOL = WorkerPool(size)
        return _POOL


def close_pool() -> None:
    """Stop the shared pool, if one is running (registered with ``atexit``)."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.close()
            _POOL = None


atexit.register(close_scheduler)            # runs after close_pool (atexit is last in, first out)
atexit.register(close_pool)


def _job_desc(function_path: str) -> str:
    """A progress-bar label out of a worker function path (``...:write_part_job`` -> ``write part``)."""
    return function_path.rpartition(":")[2].removesuffix("_job").replace("_", " ")


def run_jobs(function_path: str, jobs: list[dict], workers: Optional[int] = None, desc: str = "") -> list:
    """Run ``jobs`` and return their results in order: in this process for one job or ``workers=1``, else
    in the pool. A progress bar (``desc``, else a label made from the function name) tracks the jobs on
    the shared display (:mod:`vlbipy.progress`)."""
    if not jobs:
        return []
    from ..progress import track_jobs
    size = int(workers) if workers else default_workers()
    if size <= 1 or len(jobs) == 1 or _IN_WORKER:
        function = resolve(function_path)
        with track_jobs(desc or _job_desc(function_path), len(jobs)) as advance:
            results = []
            for kwargs in jobs:
                results.append(function(**kwargs))
                advance()
            return results
    with track_jobs(desc or _job_desc(function_path), len(jobs)) as advance:
        # A job the memory scheduler stops runs again on its own (:meth:`WorkerPool._run`); the others go on.
        return get_pool(workers).map(function_path, jobs, on_done=advance, workers=size)


def submit_jobs(function_path: str, jobs: list[dict], workers: int) -> list[Future]:
    """Start ``jobs`` in the shared pool, at most ``workers`` at a time, and return one future per job, in order.

    Returns at once, so the caller can do other work meanwhile. Each future gives the job's result or raises
    :class:`WorkerError` (the job raised, or its worker died); a failed job does not stop the others. Raises
    ``RuntimeError`` when the pool cannot be started.
    """
    if not jobs:
        return []
    if _IN_WORKER:
        return [_run_here(function_path, kwargs) for kwargs in jobs]
    pool = get_pool()
    executor = ThreadPoolExecutor(max_workers=max(1, min(int(workers), pool.size)))
    step = _current_step()
    futures = [executor.submit(_run_retrying, pool, function_path, kwargs, step) for kwargs in jobs]
    executor.shutdown(wait=False)       # the submitted jobs still run; the threads end with the last one
    return futures


def _run_retrying(pool: "WorkerPool", function_path: str, kwargs: dict, step: str = "") -> object:
    """``pool.run`` (a job the memory scheduler stops runs again there); in a fresh shared pool when this one
    was closed meanwhile."""
    try:
        return pool.run(function_path, kwargs, step)
    except RuntimeError as exc:
        if not pool.closed or isinstance(exc, WorkerError):
            raise
        return get_pool().run(function_path, kwargs, step)


def _run_here(function_path: str, kwargs: dict) -> Future:
    """Run one job in this process and return its outcome as a finished future (see :data:`_IN_WORKER`)."""
    future: Future = Future()
    try:
        future.set_result(resolve(function_path)(**kwargs))
    except NotImplementedError as exc:
        future.set_exception(WorkerNotImplementedError(str(exc), traceback.format_exc()))
    except Exception:  # noqa: BLE001 - reported through the future, as a pool job would be
        future.set_exception(WorkerError(f"worker job {function_path} failed:\n{traceback.format_exc()}"))
    return future


def kwargs_digests(value, depth: int = 0) -> list[str]:
    """Digests of the :class:`SharedRef` placeholders in a job (to refresh their place in the LRU order)."""
    if isinstance(value, SharedRef):
        return [value.digest]
    if depth > 6:
        return []
    if isinstance(value, dict):
        return [d for v in value.values() for d in kwargs_digests(v, depth + 1)]
    if isinstance(value, (list, tuple)):
        return [d for v in value for d in kwargs_digests(v, depth + 1)]
    return []


def _send_message(connection, message) -> None:
    """Send ``message`` with its arrays out of band (pickle protocol 5): they are written from their own memory.

    ``Connection.send`` pickles the whole message into one buffer first: every job that carried the calibration
    tables to a fresh worker copied them in this process, and with the pool's threads sending at once a GG087A,
    GG087B and GG088 campaign process held 13 GB of such copies (and the epochs then ran out of memory).
    """
    import io
    import pickle
    from multiprocessing.reduction import ForkingPickler
    stream, buffers = io.BytesIO(), []
    ForkingPickler(stream, 5, True, buffers.append).dump(message)   # positional: its __init__ takes *args
    views = [buffer.raw() for buffer in buffers]
    connection.send_bytes(pickle.dumps((stream.getvalue(), [view.nbytes for view in views]), protocol=5))
    for view in views:
        connection.send_bytes(view)


def _recv_message(connection):
    """Receive what :func:`_send_message` sent, each array straight into its own (writable) memory."""
    import pickle
    header, sizes = pickle.loads(connection.recv_bytes())
    buffers = []
    for size in sizes:
        buffer = bytearray(size)
        connection.recv_bytes_into(buffer)
        buffers.append(buffer)
    return pickle.loads(header, buffers=buffers)


def _connect(address: str, authkey: bytes, attempts: int = 50, pause: float = 0.1):
    """Connect back to the pool, retrying a refused connection (a momentarily full listen backlog)."""
    for attempt in range(attempts):
        try:
            return Client(address, authkey=authkey)
        except ConnectionRefusedError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause)


_MALLOC_TRIM = None


def release_freed_memory() -> None:
    """Give the memory a finished job or step freed back to the system (glibc ``malloc_trim``; no-op elsewhere).

    glibc keeps freed heap for reuse, so an idle worker went on holding about twice what it needs: 12 idle
    workers of an RM015 run held 12 GB, and the memory guard (rightly) let the next jobs run one at a time. The
    pipeline process too: with every project thread idle, the campaign process of GG087A/GG087B/GG088 held 15 GB
    after an AI step peaked at 32 GB (freed heap of the threads' arenas), and the epochs then ran out of memory.
    """
    global _MALLOC_TRIM
    if _MALLOC_TRIM is None:
        _MALLOC_TRIM = False
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                _MALLOC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
            except (OSError, AttributeError):
                pass
    if _MALLOC_TRIM:
        import gc
        gc.collect()
        _MALLOC_TRIM(0)


class _PeakMeter:
    """How much more resident memory than at its start a job reached at its peak, measured by the worker itself.

    The pool's guard samples the workers twice a second, which misses the peak of a short job (an 8 s split
    job of RM015 peaks at 2.5 GB; the samples saw 1.6 GB, so the guard let 12 run at once and the machine ran
    out). Linux resets the high-water mark (``/proc/self/clear_refs``) at the start of each job and reads
    ``VmHWM`` at the end; elsewhere the lifetime peak (``ru_maxrss``) tells it whenever the job set a new one.
    """

    def __init__(self) -> None:
        self.reset = False
        try:
            Path("/proc/self/clear_refs").write_text("5")
            self.reset = True
        except OSError:
            pass
        self.start = self._status("VmRSS")
        self.lifetime = self._maxrss()

    @staticmethod
    def _status(key: str) -> Optional[int]:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return None

    @staticmethod
    def _maxrss() -> Optional[int]:
        try:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except (ImportError, OSError):
            return None
        return int(value) if sys.platform == "darwin" else int(value) * 1024     # bytes on macOS, KiB on Linux

    def growth(self) -> Optional[int]:
        """Peak growth in bytes over the job, or None when it cannot be told."""
        if self.reset and self.start is not None:
            peak = self._status("VmHWM")
            return None if peak is None else max(0, peak - self.start)
        after = self._maxrss()
        if after is None or self.lifetime is None or after <= self.lifetime:
            return None                       # no new lifetime peak: the job's own is unknown (and lower)
        from ..resources import process_rss
        before = self.start if self.start is not None else process_rss(os.getpid())
        return None if before is None else max(0, after - before)


def _killed_by_kernel(process) -> bool:
    """``process`` (a worker whose connection closed) ended with SIGKILL, which vlbipy only sends through the
    scheduler (whose stops are known): the kernel's out-of-memory killer, most likely."""
    try:
        code = process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        return False
    return code == -9


#: A worker's ``oom_score_adj`` (Linux): should the kernel have to kill a vlbipy process for memory, a worker
#: (whose job the scheduler can run again) rather than the pipeline, which holds the whole run.
WORKER_OOM_SCORE_ADJ = 500


def _volunteer_for_oom_kill() -> None:
    try:
        with open("/proc/self/oom_score_adj", "w") as handle:
            handle.write(str(WORKER_OOM_SCORE_ADJ))
    except OSError:
        pass                                         # not Linux, or not allowed: the kernel chooses as it will


def _serve(address: str) -> None:
    """Worker main loop: receive ``(function path, kwargs, shared objects, threads)``, reply ``(True, result, None)``
    or ``(False, traceback, message)``, ``message`` being the text of a ``NotImplementedError`` (None for any
    other failure, see :class:`WorkerNotImplementedError`); shared objects are kept for later jobs (:func:`_share`)."""
    global _JOB_THREADS, _IN_WORKER
    _IN_WORKER = True
    from ..logging_utils import WARNINGS_LOG_ENV, capture_python_warnings
    if WARNINGS_LOG_ENV in os.environ:
        capture_python_warnings([path for path in os.environ[WARNINGS_LOG_ENV].split(os.pathsep) if path])
    connection = _connect(address, bytes.fromhex(os.environ["VLBIPY_WORKER_AUTHKEY"]))
    connection.send(os.getpid())                     # the pool pairs this connection with this process
    _volunteer_for_oom_kill()
    cache: OrderedDict = OrderedDict()
    while True:
        try:
            function_path, kwargs, shared, _JOB_THREADS = _recv_message(connection)
        except (EOFError, OSError):
            return
        meter = _PeakMeter()
        try:
            cache.update(shared)
            kwargs = _unshare(kwargs, cache)
            while len(cache) > WORKER_CACHE_SIZE:
                cache.popitem(last=False)
            reply = (True, resolve(function_path)(**kwargs), None)
        except NotImplementedError as exc:
            reply = (False, traceback.format_exc(), str(exc))
        except BaseException:  # noqa: BLE001 - every failure must travel back to the caller
            reply = (False, traceback.format_exc(), None)
        _send_message(connection, reply + (meter.growth(),))
        reply = kwargs = None
        release_freed_memory()


if __name__ == "__main__":
    # Serve from the imported module, not from __main__: the jobs unpickle vlbipy.solvers.workers.SharedRef,
    # which must be the class the loop checks against.
    from vlbipy.solvers.workers import _serve as serve
    serve(sys.argv[1])
