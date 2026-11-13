"""The solver worker pool (:mod:`vlbipy.solvers.workers`): error types across the process boundary, stopping
the other jobs when one fails, and the CPU count used for the per-job thread share."""
from __future__ import annotations

import time

import numpy as np
import pytest

from vlbipy.solvers import workers

#: A pool job that raises NotImplementedError (a row before the first scan bound).
NOT_IMPLEMENTED_JOB = {"rows": {"TIME": np.array([0.0])}, "bounds": np.array([10.0]), "interval": 1.0}


@pytest.fixture
def pool_of_two():
    """A shared pool of two workers, stopped afterwards."""
    yield workers.get_pool(2)
    workers.close_pool()


def test_not_implemented_in_a_pool_job_stays_a_not_implemented_error(pool_of_two):
    with pytest.raises(NotImplementedError, match="before the first scan bound") as caught:
        workers.run_jobs("vlbipy.solvers.accor:chunk_keys", [NOT_IMPLEMENTED_JOB] * 2, workers=2)
    assert isinstance(caught.value, workers.WorkerError)
    assert "Traceback" in caught.value.remote_traceback
    with pytest.raises(workers.WorkerError) as other:                    # any other failure is not
        workers.run_jobs("json:loads", [{"s": "{"}, {"s": "[1]"}], workers=2)
    assert not isinstance(other.value, NotImplementedError)


def test_not_implemented_in_an_in_process_future_is_typed_too():
    future = workers._run_here("vlbipy.solvers.accor:chunk_keys", NOT_IMPLEMENTED_JOB)
    with pytest.raises(workers.WorkerNotImplementedError):
        future.result()


def test_a_failed_job_cancels_the_pending_ones_and_waits_for_the_running_ones(pool_of_two, tmp_path):
    jobs = [{"args": ["false"], "check": True}]
    jobs += [{"args": ["sh", "-c", f"sleep 0.3; touch {tmp_path / str(k)}"]} for k in range(1, 8)]
    with pytest.raises(workers.WorkerError, match="CalledProcessError"):
        workers.run_jobs("subprocess:run", jobs, workers=2)
    assert pool_of_two._idle.qsize() == pool_of_two.size                # no job is still running
    written = sorted(p.name for p in tmp_path.iterdir())
    time.sleep(1.0)
    assert sorted(p.name for p in tmp_path.iterdir()) == written        # and none starts afterwards
    assert len(written) < 7


def test_job_threads_use_the_usable_cpu_count(monkeypatch):
    monkeypatch.delenv(workers.THREADS_ENV, raising=False)
    monkeypatch.setattr(workers, "_JOB_THREADS", None)
    monkeypatch.setattr(workers, "_CPUS", 3)
    assert workers.job_threads() == 3


def test_memory_guard_holds_jobs_back_when_they_would_not_fit(monkeypatch):
    """With room for one job only, the second waits for the first: the two sleeps run one after the other."""
    monkeypatch.setattr(workers, "available_memory", lambda: 3 << 30)
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "1G")
    monkeypatch.setenv(workers.WORKER_MEMORY_ENV, "1G")              # unknown job: 2 GB expected
    try:
        pool = workers.get_pool(2)
        started = time.perf_counter()
        workers.run_jobs("subprocess:run", [{"args": ["sleep", "0.6"]}] * 2, workers=2)
        assert time.perf_counter() - started > 1.1
        assert "subprocess:run" in pool.guard.learnt                      # what a sleep takes is now known
    finally:
        workers.close_pool()


def test_memory_guard_stops_a_job_when_the_machine_runs_out(monkeypatch):
    monkeypatch.setattr(workers, "available_memory", lambda: 0)
    monkeypatch.setattr(workers, "GUARD_RETRY_WAIT", 0.5)
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "1G")
    try:
        with pytest.raises(workers.WorkerStoppedError, match="memory guard.*another process"):
            workers.run_jobs("subprocess:run", [{"args": ["sleep", "30"]}] * 2, workers=2)
    finally:
        workers.close_pool()


def _short_of_memory_until_a_stop(monkeypatch) -> list:
    """No memory left until the guard stops a worker, then plenty; returns the list of stops it made."""
    stops: list = []
    monkeypatch.setattr(workers, "available_memory", lambda: 64 << 30 if stops else 0)
    stop = workers.MemoryGuard._stop

    def counting_stop(self, index):
        stop(self, index)
        stops.append(index)
    monkeypatch.setattr(workers.MemoryGuard, "_stop", counting_stop)
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "1G")
    return stops


def test_jobs_the_memory_guard_stopped_run_again_once_memory_is_back(monkeypatch, tmp_path):
    """A passing shortage costs a retry, not the step (V589C: a split stopped, a phase calibrator lost)."""
    stops = _short_of_memory_until_a_stop(monkeypatch)
    try:
        jobs = [{"args": ["sh", "-c", f"sleep 1; touch {tmp_path / str(k)}"], "check": True} for k in range(2)]
        results = workers.run_jobs("subprocess:run", jobs, workers=2)
        assert stops
        assert [r.returncode for r in results] == [0, 0]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["0", "1"]
    finally:
        workers.close_pool()


def test_submitted_jobs_the_memory_guard_stopped_run_again(monkeypatch):
    stops = _short_of_memory_until_a_stop(monkeypatch)
    try:
        futures = workers.submit_jobs("subprocess:run", [{"args": ["sleep", "1"], "check": True}], workers=2)
        assert futures[0].result(timeout=60).returncode == 0
        assert stops
    finally:
        workers.close_pool()


def test_a_failed_job_is_not_run_again(pool_of_two, tmp_path):
    """Only the guard's stops are retried: a job that fails on its own fails once."""
    marker = tmp_path / "runs"
    with pytest.raises(workers.WorkerError) as caught:
        workers.run_jobs("subprocess:run", [{"args": ["sh", "-c", f"echo x >> {marker}; false"], "check": True}] * 2,
                         workers=2)
    assert not isinstance(caught.value, workers.WorkerStoppedError)
    assert len(marker.read_text().split()) <= 2


def test_workers_report_the_peak_of_each_job(monkeypatch):
    """The guard learns a job's peak from the worker itself, not from samples that miss a short peak."""
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "0")
    try:
        pool = workers.get_pool(2)
        workers.run_jobs("numpy:ones", [{"shape": (16, 1 << 20)}] * 2, workers=2)     # 128 MB each
        assert pool.guard.learnt["numpy:ones"] >= 100 << 20
    finally:
        workers.close_pool()


def test_a_busy_pool_is_not_restarted_for_another_size():
    # Restored from 5049252 (lost in 922b145): a resize closed the pool under the plot jobs of another thread.
    try:
        pool = workers.get_pool(1)
        future = workers.submit_jobs("subprocess:run", [{"args": ["sleep", "2"]}], workers=1)[0]
        deadline = time.monotonic() + 30
        while not pool.busy and time.monotonic() < deadline:
            time.sleep(0.05)
        assert workers.get_pool(2) is pool                               # not closed under the running job
        assert future.result(timeout=60).returncode == 0
        assert workers.get_pool(2) is not pool and pool.closed            # idle again: resized
    finally:
        workers.close_pool()


def test_map_runs_at_most_the_workers_asked_for():
    pool = workers.WorkerPool(2)
    try:
        # One at a time, the last-freed (LIFO) worker takes every job.
        assert len(set(pool.map("os:getpid", [{}] * 6, workers=1))) == 1
        assert pool.map("builtins:dict", [{"index": i} for i in range(5)]) == [{"index": i} for i in range(5)]
    finally:
        pool.close()
