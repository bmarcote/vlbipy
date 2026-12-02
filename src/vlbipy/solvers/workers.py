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
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from multiprocessing.connection import Client, Listener
from typing import Optional

import numpy as np

from ..logging_utils import get_logger
from ..resources import available_memory, memory_limit, memory_reserve, parse_size, process_rss, usable_cpus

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


class MemoryGuard:
    """Keeps the jobs of a :class:`WorkerPool` within the memory the machine has, whatever machine it is.

    The pool is sized at start-up from a planned memory per worker, but what a job really takes depends on the
    data (channels, correlations, rows per part): the flag_quack ramps of an EVN experiment took 1.9 GB per
    worker against the 1 GB planned, 18 workers outgrew a 31 GB machine and the system's out-of-memory killer
    took the user's whole terminal session with them. So, on every platform:

    * every job's growth over its worker's resident memory before it started is followed while it runs, and the
      most each job function took is learnt (an unknown one is assumed to take :data:`GUARD_UNKNOWN_FACTOR`
      times :func:`worker_memory`);
    * a job starts only when the available memory (:func:`vlbipy.resources.available_memory`: the system's,
      or the room under a container / batch-job / systemd limit) covers it, what the running jobs are still
      expected to grow, and :func:`vlbipy.resources.memory_reserve` for the rest of the machine — but one job
      always runs, so the work never stalls;
    * should the available memory still fall below half the reserve (a job far larger than anything learnt),
      the worker that grew most is stopped instead of the operating system picking a victim — possibly the
      terminal — for us. Its job raises :class:`WorkerStoppedError`, and :func:`run_jobs` / :func:`submit_jobs`
      run it again (:data:`GUARD_RETRIES`) once memory allows: the shortage is often passing, and need not be
      the job's doing (a split stopped while it had grown by nothing, V589C 2026-11-13).
    """

    def __init__(self, processes: list, connections: Optional[list] = None) -> None:
        self._processes = processes
        self._connections = connections or []
        self.reserve = memory_reserve()
        self.default = int(GUARD_UNKNOWN_FACTOR * worker_memory())
        self.learnt: dict[str, int] = {}
        self.running: dict[int, dict] = {}
        self.stopped: dict[int, str] = {}
        self._cond = threading.Condition()
        self._closed = False
        self._waiting_logged = 0.0
        self._thread = threading.Thread(target=self._watch, name="vlbipy-memory-guard", daemon=True)
        self._thread.start()

    def expected(self, function: str) -> int:
        """Bytes a job of ``function`` is planned to take."""
        learnt = self.learnt.get(function)
        return self.default if learnt is None else int(GUARD_MARGIN * learnt)

    def _still_to_grow(self) -> int:
        return sum(max(0, self.expected(job["function"]) - job["growth"]) for job in self.running.values())

    def admit(self, index: int, function: str) -> None:
        """Wait until a job of ``function`` fits in memory, then account it to worker ``index``."""
        pid = self._processes[index].pid
        with self._cond:
            while self.running and not self._closed:
                free = available_memory()
                if free is None or free - self.reserve >= self.expected(function) + self._still_to_grow():
                    break
                now = time.monotonic()
                if now - self._waiting_logged > 60:
                    self._waiting_logged = now
                    logger.info("memory guard: {} job(s) running, {:.1f} GB available (keeping {:.1f} GB free); "
                                "the next {} job ({:.1f} GB expected) waits", len(self.running), free / 2**30,
                                self.reserve / 2**30, _job_desc(function), self.expected(function) / 2**30)
                self._cond.wait(GUARD_INTERVAL)
            baseline = process_rss(pid)
            self.running[index] = {"function": function, "pid": pid, "baseline": baseline or 0,
                                   "measured": baseline is not None, "growth": 0}

    def release(self, index: int, peak: Optional[int] = None) -> None:
        """Worker ``index`` finished its job: learn what it took (``peak``, the growth the worker measured itself,
        else the largest the samples saw) and let waiting jobs re-check."""
        with self._cond:
            job = self.running.pop(index, None)
            if job is not None:
                self._update(job)
                growth = max(job["growth"], int(peak)) if peak is not None else (job["growth"] if job["measured"]
                                                                                  else None)
                if growth is not None:
                    function = job["function"]
                    self.learnt[function] = max(self.learnt.get(function, 0), growth)
            self._cond.notify_all()

    @staticmethod
    def _update(job: dict) -> None:
        if not job["measured"]:
            return
        rss = process_rss(job["pid"])
        if rss is not None:
            job["growth"] = max(job["growth"], rss - job["baseline"])

    def _watch(self) -> None:
        while not self._closed:
            time.sleep(GUARD_INTERVAL)
            try:
                self._check()
            except Exception as exc:  # noqa: BLE001 - the guard must outlive any one bad reading
                logger.debug("memory guard: {!r}", exc)

    def _check(self) -> None:
        """One look at the running jobs and the machine (:meth:`_watch`)."""
        with self._cond:
            if not self.running:
                return
            for job in self.running.values():
                self._update(job)
                # A job outgrowing the plan raises it at once for the jobs still to start.
                if job["measured"] and job["growth"] > self.learnt.get(job["function"], 0):
                    self.learnt[job["function"]] = job["growth"]
            # Against the hard limits only: above a soft one (cgroup memory.high) the kernel reclaims and throttles
            # the jobs, which slows them but endangers nothing; there new jobs wait (admit), running ones go on.
            free = _hard_available()
            if free is None or free >= self.reserve / 2:
                return
            index, job = max(self.running.items(), key=lambda item: item[1]["growth"])
            if index in self.stopped:
                return
            elsewhere = (" (the memory went to another process: the pipeline itself, another job's children or "
                         "another program)" if job["growth"] < GUARD_SMALL_GROWTH else "")
            reason = (f"stopped by the vlbipy memory guard: {free / 2**30:.1f} GB of memory left (less than half "
                      f"of the {self.reserve / 2**30:.1f} GB kept free for the machine) while this job had grown "
                      f"by {job['growth'] / 2**30:.1f} GB{elsewhere}; it runs again once memory allows, else "
                      f"resume the run (the step re-runs) or set {WORKERS_ENV} lower")
            self.stopped[index] = reason
            self._stop(index)
        logger.error("memory guard: stopped worker {} ({}): {}", index, _job_desc(job["function"]), reason)

    def _stop(self, index: int) -> None:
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

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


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
        command = [sys.executable, "-m", "vlbipy.solvers.workers", str(listener.address)]
        self._processes = [subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL)
                           for _ in range(self.size)]
        # A worker that cannot start (broken environment) would leave accept() waiting for ever.
        raw_socket = getattr(getattr(listener, "_listener", None), "_socket", None)
        if raw_socket is not None:
            raw_socket.settimeout(START_TIMEOUT)
        try:
            self._connections = [listener.accept() for _ in range(self.size)]
        except OSError as exc:
            for process in self._processes:
                process.kill()
            raise RuntimeError(f"the solver worker processes did not start within {START_TIMEOUT:.0f} s "
                               f"({sys.executable} -m vlbipy.solvers.workers): {exc!r}") from exc
        finally:
            listener.close()
        # A queue, so a caller with more jobs in flight than workers waits for one to come free; last in,
        # first out, so the worker freed last (its libraries already loaded) is the one reused.
        self._idle: queue.LifoQueue = queue.LifoQueue()
        for index in reversed(range(self.size)):
            self._idle.put(index)
        # Digests of the shared objects each worker holds (mirrors the worker's LRU cache).
        self._held: list[OrderedDict] = [OrderedDict() for _ in range(self.size)]
        self._threads = ThreadPoolExecutor(max_workers=self.size)
        self.closed = False
        self.guard = MemoryGuard(self._processes, self._connections) if guard_enabled() else None

    @property
    def busy(self) -> bool:
        """True while any worker is running a job (the pool must not be closed under it)."""
        return self._idle.qsize() < self.size

    def threads_for(self, together: int) -> int:
        """Threads each of ``together`` jobs running at once may use for its array work (its share of the cores)."""
        return max(1, _cpus() // max(1, min(int(together), self.size)))

    def _run(self, job: tuple, digests: Optional[dict] = None, threads: int = 1) -> object:
        """Send one job to an idle worker and return its result (raises :class:`WorkerError` on failure).

        ``digests`` caches shared-object digests by object id for one call (:meth:`run` or :meth:`map`): two
        maps running at once (two threads of the main process) must not share it. ``threads`` is the job's share
        of the cores (:func:`job_threads` in the worker), passed by each call rather than kept on the pool.
        """
        index = self._idle.get()
        if self.closed and self.guard is not None and self.guard.stopped:
            # A worker of this pool was stopped: no new job goes to a pool that may hold dead workers.
            self._idle.put(index)
            raise WorkerStoppedError(f"worker job {job[0]} not started: "
                                     f"{next(iter(self.guard.stopped.values()))}")
        if self.guard is not None:
            try:
                self.guard.admit(index, job[0])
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
            connection.send((function_path, kwargs, outgoing, threads))
            ok, payload, not_implemented, *measured = connection.recv()
            peak = measured[0] if measured else None
        except (EOFError, OSError) as exc:
            # The worker died (out of memory, a crash in a C library): the pool cannot be trusted any more.
            self.closed = True
            stopped = self.guard.stopped.get(index) if self.guard is not None else None
            if stopped:
                raise WorkerStoppedError(f"worker process running {job[0]} {stopped}") from exc
            raise WorkerError(f"worker process running {job[0]} died: {exc!r}") from exc
        finally:
            if self.guard is not None:
                self.guard.release(index, peak)
            self._idle.put(index)
        if not ok and not_implemented is not None:
            raise WorkerNotImplementedError(not_implemented, payload)
        if not ok:
            raise WorkerError(f"worker job {job[0]} failed:\n{payload}")
        return payload

    def run(self, function_path: str, kwargs: dict) -> object:
        """Run ``function(**kwargs)`` in an idle worker (waiting for one) and return its result."""
        return self._run((function_path, kwargs), digests={}, threads=self.threads_for(self.size))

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
            futures = [executor.submit(self._run, (function_path, kwargs), digests, threads) for kwargs in jobs]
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
        if self.guard is not None:
            self.guard.close()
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
        for attempt in range(GUARD_RETRIES + 1):
            try:
                # The progress bar counts the first attempt only: a retry would count jobs twice.
                return get_pool(workers).map(function_path, jobs, on_done=advance if attempt == 0 else None,
                                             workers=size)
            except WorkerStoppedError as exc:
                if attempt == GUARD_RETRIES:
                    raise
                # The jobs of one call are a step's parts, written to fresh outputs or idempotent (flags, columns
                # rewritten whole): all of them run again, in a new pool (the stopped one is closed).
                logger.warning("memory guard: a {} job was stopped; running the {} job(s) again once memory allows "
                               "({})", _job_desc(function_path), len(jobs), str(exc).splitlines()[0][:200])
                _wait_for_memory()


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
    futures = [executor.submit(_run_retrying, pool, function_path, kwargs) for kwargs in jobs]
    executor.shutdown(wait=False)       # the submitted jobs still run; the threads end with the last one
    return futures


def _run_retrying(pool: "WorkerPool", function_path: str, kwargs: dict) -> object:
    """``pool.run``, run again (in the shared pool, restarted) up to :data:`GUARD_RETRIES` times when the memory
    guard stops it."""
    for attempt in range(GUARD_RETRIES + 1):
        try:
            return pool.run(function_path, kwargs)
        except WorkerStoppedError as exc:
            if attempt == GUARD_RETRIES:
                raise
            logger.warning("memory guard: a {} job was stopped; running it again once memory allows ({})",
                           _job_desc(function_path), str(exc).splitlines()[0][:200])
            _wait_for_memory()
            pool = get_pool()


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


def _release_freed_memory() -> None:
    """Give the memory a finished job freed back to the system (glibc ``malloc_trim``; no-op elsewhere).

    glibc keeps freed heap for reuse, so an idle worker went on holding about twice what it needs: 12 idle
    workers of an RM015 run held 12 GB, and the memory guard (rightly) let the next jobs run one at a time.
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
    cache: OrderedDict = OrderedDict()
    while True:
        try:
            function_path, kwargs, shared, _JOB_THREADS = connection.recv()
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
        connection.send(reply + (meter.growth(),))
        reply = kwargs = None
        _release_freed_memory()


if __name__ == "__main__":
    # Serve from the imported module, not from __main__: the jobs unpickle vlbipy.solvers.workers.SharedRef,
    # which must be the class the loop checks against.
    from vlbipy.solvers.workers import _serve as serve
    serve(sys.argv[1])
