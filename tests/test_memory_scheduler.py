"""The memory scheduler (:class:`vlbipy.solvers.workers.MemoryScheduler`), the record the vlbipy processes of a
machine share (:mod:`vlbipy.memory_ledger`), the steps it admits (:class:`vlbipy.state.StepState`) and the
memory-limited systemd scope of the command line (:mod:`vlbipy.memory_scope`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from vlbipy import memory_ledger, memory_scope
from vlbipy.solvers import workers
from vlbipy.state import MEMORY_FILENAME, StepState

GB = 1 << 30


@pytest.fixture(autouse=True)
def private_ledger(tmp_path, monkeypatch):
    """Every test has a record of its own (never the one of a real run on this machine)."""
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    memory_ledger._reset_for_tests()
    yield runtime
    workers.close_pool()
    workers.close_scheduler()


# -- the shared record --------------------------------------------------------------------------------------------
def test_the_record_is_shared_and_leaves_no_trace(private_ledger):
    directory = memory_ledger.ledger_dir()
    assert directory.parent == private_ledger
    memory_ledger.publish(3 * GB, growth=GB)
    assert (directory / f"{os.getpid()}.json").is_file()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (directory / f"{other.pid}.json").write_text(json.dumps({"pid": other.pid, "started": None,
                                                                  "reserved": 2 * GB, "growth": 5 * GB,
                                                                  "updated": time.time()}))
        assert memory_ledger.others_reserved() == 2 * GB                 # not this process's own entry
        assert memory_ledger.others_growth() == 5 * GB
    finally:
        other.kill()
        other.wait()
    assert memory_ledger.others_reserved() == 0                          # a dead process's entry is removed
    assert not (directory / f"{other.pid}.json").exists()
    memory_ledger.close()
    assert not directory.exists()                                        # the last one out removes the directory


def test_nothing_running_publishes_nothing(private_ledger):
    memory_ledger.publish(GB)
    memory_ledger.publish(0)
    assert not memory_ledger.ledger_dir().exists()


def test_a_process_ended_by_a_signal_removes_its_entry(private_ledger):
    script = ("import os, signal, time\n"
              "from vlbipy import memory_ledger\n"
              "memory_ledger.install_cleanup()\n"
              "memory_ledger.publish(1 << 30)\n"
              "print('ready', flush=True)\n"
              "time.sleep(60)\n")
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                             env=dict(os.environ))
    assert child.stdout.readline().strip() == "ready"
    assert (memory_ledger.ledger_dir() / f"{child.pid}.json").is_file()
    child.terminate()
    child.wait(timeout=30)
    assert not memory_ledger.ledger_dir().exists()


def test_the_record_can_be_turned_off(private_ledger, monkeypatch):
    monkeypatch.setenv(memory_ledger.LEDGER_ENV, "0")
    memory_ledger.publish(GB)
    assert not memory_ledger.ledger_dir().exists()


# -- pausing, resuming, admitting ---------------------------------------------------------------------------------
class _Machine:
    """A machine whose free memory and process sizes the test sets."""

    def __init__(self, monkeypatch, free):
        self.free, self.rss, self.signals = free, {}, []
        monkeypatch.setattr(workers, "available_memory", lambda hard=False: self.free)
        monkeypatch.setattr(workers, "process_rss", lambda pid: self.rss.get(pid, 0))
        monkeypatch.setattr(workers, "_signal_tree", lambda pid, pause: self.signals.append((pid, pause)) or True)
        self.pressure = 0.0
        monkeypatch.setattr(workers, "memory_pressure", lambda: self.pressure)
        monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "4G")


def _scheduler_with_two_jobs(machine) -> workers.MemoryScheduler:
    scheduler = workers.MemoryScheduler()
    scheduler.close()                                                    # the test drives _check itself
    for key, pid in (("a", 101), ("b", 102)):
        scheduler.admit(key, f"pkg:{key}_job", pid=pid, stop=lambda: None)
    return scheduler


def test_the_job_growing_fastest_is_paused_then_resumed(monkeypatch):
    machine = _Machine(monkeypatch, free=20 * GB)
    scheduler = _scheduler_with_two_jobs(machine)
    machine.rss.update({101: GB // 2, 102: 3 * GB})                     # b grows six times faster
    machine.free = 3 * GB                                                # below the 4 GB reserve, above half of it
    scheduler._check()
    assert scheduler.paused == ["b"] and machine.signals == [(102, True)]
    scheduler._check()
    assert scheduler.paused == ["b"]                                     # still short: it stays paused
    machine.free = 20 * GB
    scheduler._check()
    assert scheduler.paused == [] and machine.signals[-1] == (102, False)


def test_the_last_running_job_is_never_paused(monkeypatch):
    machine = _Machine(monkeypatch, free=20 * GB)
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.admit("a", "pkg:a_job", pid=101, stop=lambda: None)
    machine.rss[101] = 3 * GB
    machine.free = 3 * GB
    scheduler._check()
    assert scheduler.paused == [] and machine.signals == []


def test_a_paused_job_resumes_when_nothing_else_runs(monkeypatch):
    machine = _Machine(monkeypatch, free=20 * GB)
    scheduler = _scheduler_with_two_jobs(machine)
    machine.rss.update({101: GB // 2, 102: 3 * GB})
    machine.free = 3 * GB
    scheduler._check()
    scheduler.release("a")                                               # the other job finished
    scheduler._check()                                                   # memory still short, but b is alone
    assert scheduler.paused == []


def test_below_half_the_reserve_the_largest_job_is_stopped(monkeypatch):
    machine = _Machine(monkeypatch, free=20 * GB)
    stopped = []
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    for key, pid in (("a", 101), ("b", 102)):
        scheduler.admit(key, "pkg:job", pid=pid, stop=lambda key=key: stopped.append(key))
    machine.rss.update({101: GB, 102: 5 * GB})
    machine.free = GB
    scheduler._check()
    assert stopped == ["b"] and "b" in scheduler.stopped


def test_a_long_stall_on_memory_stops_the_largest_job(monkeypatch):
    """Swapping at the limit keeps ~1 GB free, above the stop line: the stall itself must stop a job."""
    machine = _Machine(monkeypatch, free=20 * GB)
    stopped = []
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    for key, pid in (("a", 101), ("b", 102)):
        scheduler.admit(key, "pkg:job", pid=pid, stop=lambda key=key: stopped.append(key))
    machine.rss.update({101: GB, 102: 3 * GB})
    machine.free, machine.pressure = 3 * GB, 75.0                       # above half the 4 GB reserve
    clock = [1000.0]
    monkeypatch.setattr(workers.time, "monotonic", lambda: clock[0])
    scheduler._check()
    assert stopped == []                                                 # a short stall is let be
    clock[0] += workers.GUARD_PRESSURE_FOR
    scheduler._check()
    assert stopped == ["b"] and "stalled on memory" in scheduler.stopped["b"]
    scheduler._check()
    assert stopped == ["b"]                                              # the next one only after as long again


def test_no_job_starts_while_the_work_stalls_on_memory(monkeypatch):
    machine = _Machine(monkeypatch, free=64 * GB)
    machine.pressure = 60.0
    scheduler = workers.MemoryScheduler()                               # open: a closed one admits everything
    scheduler.admit("a", "pkg:job", pid=101, stop=lambda: None)         # the first job always starts
    import threading
    admitted = threading.Event()
    thread = threading.Thread(target=lambda: (scheduler.admit("b", "pkg:job", pid=102, stop=lambda: None),
                                              admitted.set()), daemon=True)
    thread.start()
    assert not admitted.wait(1.5)
    machine.pressure = 0.0
    try:
        assert admitted.wait(5)
    finally:
        scheduler.close()


def test_another_vlbipy_stops_its_own_job_first(monkeypatch):
    """A job that grew by little is spared for a while when another vlbipy process's job grew by more."""
    machine = _Machine(monkeypatch, free=20 * GB)
    monkeypatch.setattr(memory_ledger, "others_growth", lambda: 6 * GB)
    stopped = []
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.admit("a", "pkg:job", pid=101, stop=lambda: stopped.append("a"))
    machine.free = GB
    scheduler._check()
    assert stopped == []
    monkeypatch.setattr(workers, "GUARD_DEFER", 0.0)
    scheduler._check()
    assert stopped == ["a"]


def test_the_other_processes_reservations_hold_new_jobs_back(monkeypatch):
    machine = _Machine(monkeypatch, free=10 * GB)
    monkeypatch.setattr(workers.MemoryScheduler, "_others", staticmethod(lambda: 5 * GB))
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.admit("a", "pkg:job", pid=101, stop=lambda: None)           # one always runs
    scheduler.learnt["pkg:job"] = GB
    scheduler._closed = False

    def admit_second():
        scheduler.admit("b", "pkg:job", pid=102, stop=lambda: None)
    import threading
    thread = threading.Thread(target=admit_second, daemon=True)
    thread.start()
    thread.join(1.0)
    assert thread.is_alive()                                             # 10 - 4 < 1.25 + 1.25 + 5: it waits
    monkeypatch.setattr(workers.MemoryScheduler, "_others", staticmethod(lambda: 0))
    thread.join(5.0)
    assert not thread.is_alive()
    scheduler.close()


def test_one_large_job_does_not_set_the_plan_for_ever(tmp_path):
    """Plans follow a high quantile of recent jobs: a rare outlier fades, and it survives a save and load."""
    scheduler = workers.MemoryScheduler.__new__(workers.MemoryScheduler)
    scheduler.learnt, scheduler.per_gb, scheduler.samples, scheduler.per_gb_samples = {}, {}, {}, {}
    import threading
    scheduler._cond = threading.Condition()
    job = {"function": "pkg:scan", "together": 1, "size_gb": None}
    scheduler._learn(job, 6 * GB)
    assert scheduler.expected("pkg:scan") >= 6 * GB
    for _ in range(20):
        scheduler._learn(job, 2 * GB)
    assert scheduler.expected("pkg:scan") < 3 * GB
    scheduler.save(tmp_path / MEMORY_FILENAME)
    fresh = workers.MemoryScheduler.__new__(workers.MemoryScheduler)
    fresh.learnt, fresh.per_gb, fresh.samples, fresh.per_gb_samples = {}, {}, {}, {}
    fresh._cond = threading.Condition()
    fresh.load(tmp_path / MEMORY_FILENAME)
    assert fresh.learnt == scheduler.learnt and len(fresh.samples["pkg:scan"]) == 21


def test_a_version_1_file_counts_as_one_measurement(tmp_path):
    path = tmp_path / MEMORY_FILENAME
    path.write_text(json.dumps({"version": 1, "bytes": {"pkg:scan": 6 * GB}, "per_gb": {"step:a": 0.5}}))
    import threading
    scheduler = workers.MemoryScheduler.__new__(workers.MemoryScheduler)
    scheduler.learnt, scheduler.per_gb, scheduler.samples, scheduler.per_gb_samples = {}, {}, {}, {}
    scheduler._cond = threading.Condition()
    scheduler.load(path)
    assert scheduler.samples["pkg:scan"] == [6 * GB] and scheduler.per_gb["step:a"] == 0.5


# -- the pool ------------------------------------------------------------------------------------------------------
def test_only_the_stopped_job_runs_again(monkeypatch, tmp_path):
    """A stop costs one job's work, not the step's: the other jobs of the call run once."""
    stops = []
    monkeypatch.setattr(workers, "available_memory", lambda hard=False: 64 * GB if stops else 0)
    stop = workers.MemoryScheduler._stop

    def counting_stop(self, key):
        stop(self, key)
        stops.append(key)
    monkeypatch.setattr(workers.MemoryScheduler, "_stop", counting_stop)
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "1G")
    log = tmp_path / "runs"
    jobs = [{"args": ["sh", "-c", f"echo {k} >> {log}; sleep 1"], "check": True} for k in range(4)]
    workers.run_jobs("subprocess:run", jobs, workers=2)
    runs = log.read_text().split()
    assert len(stops) == 1
    # Four jobs, the stopped one perhaps twice (when it had started before the stop); before, all four ran again.
    assert sorted(set(runs)) == ["0", "1", "2", "3"] and len(runs) <= 5
    pool = workers.get_pool(2)
    assert not pool.closed and all(process.poll() is None for process in pool._processes)


def test_an_idle_worker_holding_memory_is_restarted(monkeypatch):
    pool = workers.get_pool(2)
    workers.run_jobs("subprocess:run", [{"args": ["true"]}] * 2, workers=2)
    before = [process.pid for process in pool._processes]
    assert pool.recycle_idle(0)
    after = [process.pid for process in pool._processes]
    assert sum(b != a for b, a in zip(before, after)) == 1
    assert [r.returncode for r in workers.run_jobs("subprocess:run", [{"args": ["true"]}] * 2, workers=2)] == [0, 0]
    assert not pool.recycle_idle(64 * GB)                                # nothing that large


def test_a_worker_whose_job_waits_for_memory_is_restarted(monkeypatch):
    """The worker a waiting job has taken is not idle, yet it may hold what earlier jobs left: it is restarted."""
    pool = workers.get_pool(2)
    workers.run_jobs("subprocess:run", [{"args": ["true"]}] * 2, workers=2)
    before = {process.pid for process in pool._processes}
    shed, restarted = workers.WorkerPool._shed, []

    def counting_shed(self, index):
        old = self._processes[index].pid
        shed(self, index)
        restarted.append(self._processes[index].pid != old)
    monkeypatch.setattr(workers.WorkerPool, "_shed", counting_shed)
    monkeypatch.setattr(workers, "RECYCLE_MIN_RSS", 0)
    monkeypatch.setattr(workers, "GUARD_SHED_AFTER", 0.0)
    monkeypatch.setattr(workers, "available_memory", lambda hard=False: 64 * GB if restarted else 0)
    monkeypatch.setenv("VLBIPY_MEMORY_RESERVE", "1G")
    results = workers.run_jobs("subprocess:run", [{"args": ["sleep", "1"]}] * 2, workers=2)
    assert [r.returncode for r in results] == [0, 0]
    assert restarted and restarted[0]
    assert {process.pid for process in pool._processes} != before


def test_a_job_whose_worker_the_kernel_killed_runs_again(tmp_path):
    """An out-of-memory kill of a worker (SIGKILL from outside the scheduler) costs a retry, not the step."""
    marker = tmp_path / "killed"
    job = {"args": ["sh", "-c", f"[ -e {marker} ] || {{ touch {marker}; kill -9 $PPID; sleep 5; }}"], "check": True}
    results = workers.run_jobs("subprocess:run", [job, {"args": ["true"]}], workers=2)
    assert marker.exists() and [r.returncode for r in results] == [0, 0]


def test_workers_offer_themselves_to_the_oom_killer():
    if not os.path.exists("/proc/self/oom_score_adj"):
        pytest.skip("Linux only")
    pool = workers.get_pool(1)
    workers.run_jobs("subprocess:run", [{"args": ["true"]}], workers=1)
    with open(f"/proc/{pool._processes[0].pid}/oom_score_adj") as handle:
        assert int(handle.read()) == workers.WORKER_OOM_SCORE_ADJ


# -- steps -----------------------------------------------------------------------------------------------------------
def test_steps_are_admitted_and_what_they_took_is_kept(tmp_path, monkeypatch):
    (tmp_path / "X.ms").mkdir()
    (tmp_path / "X.ms" / "table.f0").write_bytes(b"\0" * 2_000_000)
    state = StepState("X", work_dir=tmp_path)
    state.data_path = tmp_path / "X.ms"
    scheduler = workers.get_scheduler()
    assert state.should_run("flag_quack")
    key = ("step", __import__("threading").get_ident())
    assert scheduler.running[key]["function"] == "step:flag_quack"
    assert scheduler.running[key]["size_gb"] == pytest.approx(0.002)
    state.mark_complete("flag_quack")
    assert key not in scheduler.running
    kept = json.loads((tmp_path / MEMORY_FILENAME).read_text())
    assert "step:flag_quack" in kept["bytes"] and "step:flag_quack" in kept["per_gb"]
    workers.close_scheduler()
    fresh = workers.get_scheduler()
    StepState("X", work_dir=tmp_path)                                    # a later run starts from it
    assert "step:flag_quack" in fresh.learnt


def test_concurrent_steps_learn_their_share():
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.admit("s1", "step:a", kind="step")
    scheduler.admit("s2", "step:b", kind="step")                        # a step always runs: not held back
    scheduler.running["s1"]["growth"] = 4 * GB
    scheduler.release("s1")
    assert scheduler.learnt["step:a"] == 2 * GB                          # two steps grew the process together


def test_steps_scale_with_the_data():
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.per_gb["step:plot"], scheduler.learnt["step:plot"] = 0.01 * GB, GB
    assert scheduler.expected("step:plot", 300.0, "step") == int(workers.GUARD_MARGIN * 3 * GB)
    assert scheduler.expected("step:plot", None, "step") == int(workers.GUARD_MARGIN * GB)
    assert scheduler.expected("step:new", 300.0, "step") == workers.worker_memory()


# -- the systemd scope -----------------------------------------------------------------------------------------------
def test_scope_limits_follow_the_machine(monkeypatch):
    monkeypatch.delenv("VLBIPY_MEMORY_RESERVE", raising=False)
    limits = memory_scope.scope_limits(40 * GB)
    assert limits == {"high": 36 * GB, "max": 38 * GB, "inner_reserve": 2 * GB}
    small = memory_scope.scope_limits(8 * GB)                           # 10 % is below the 2 GiB floor
    assert small["high"] == 6 * GB and small["max"] == 7 * GB
    assert memory_scope.scope_limits(2 * GB) is None


def test_no_scope_where_it_cannot_or_should_not_be(monkeypatch):
    monkeypatch.setattr(memory_scope, "_systemd_run", lambda: "/usr/bin/systemd-run")
    monkeypatch.setattr(memory_scope, "memory_limit", lambda: 40 * GB)
    found = memory_scope.scope_command(["--project", "X"])
    assert found is not None
    command, environment, _ = found
    assert command[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert "OOMPolicy=continue" in command                               # one OOM kill must not end the run
    assert command[-3:] == ["vlbipy.cli", "--project", "X"]
    assert environment[memory_scope.INSIDE_ENV] == "1"
    monkeypatch.setenv(memory_scope.INSIDE_ENV, "1")
    assert memory_scope.scope_command(["--project", "X"]) is None       # already in one
    monkeypatch.delenv(memory_scope.INSIDE_ENV)
    monkeypatch.setenv(memory_scope.SCOPE_ENV, "0")
    assert memory_scope.scope_command(["--project", "X"]) is None       # turned off
    monkeypatch.delenv(memory_scope.SCOPE_ENV)
    monkeypatch.setattr(memory_scope, "_systemd_run", lambda: None)
    assert memory_scope.scope_command(["--project", "X"]) is None       # macOS, or no systemd


def test_no_systemd_on_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert memory_scope._systemd_run() is None


def test_main_called_from_code_never_starts_a_scope(monkeypatch):
    from vlbipy import cli
    monkeypatch.setattr(memory_scope, "run_in_scope", lambda argv: pytest.fail("scope started"))
    monkeypatch.setattr(cli, "_build_obs", lambda args: (_ for _ in ()).throw(RuntimeError("stop here")))
    with pytest.raises(RuntimeError, match="stop here"):                # got as far as building the project
        cli.main(["--project", "X", "--backend", "dummy"])


def test_a_job_paused_too_long_is_resumed(monkeypatch):
    """A paused job may hold a lock the running ones wait for: after a while it goes on, unless memory is in danger."""
    machine = _Machine(monkeypatch, free=20 * GB)
    scheduler = _scheduler_with_two_jobs(machine)
    machine.rss.update({101: GB // 2, 102: 3 * GB})
    machine.free = 3 * GB
    scheduler._check()
    assert scheduler.paused == ["b"]
    monkeypatch.setattr(workers, "GUARD_PAUSE_MAX", 0.0)
    machine.rss[101] = GB // 2                                           # a no longer grows either
    scheduler._check()
    assert "b" not in scheduler.paused or scheduler.running["b"]["paused_at"] > 0
    assert (102, False) in machine.signals


def test_a_paused_job_is_not_resumed_while_the_work_stalls_on_memory(monkeypatch):
    machine = _Machine(monkeypatch, free=20 * GB)
    scheduler = _scheduler_with_two_jobs(machine)
    machine.rss.update({101: GB // 2, 102: 3 * GB})
    machine.free = 3 * GB
    scheduler._check()
    assert scheduler.paused == ["b"]
    monkeypatch.setattr(workers, "GUARD_PAUSE_MAX", 0.0)
    machine.pressure = 60.0                                              # swapping: it would only swap more
    scheduler._check()
    assert scheduler.paused == ["b"]
    machine.pressure = 0.0
    scheduler._check()
    assert scheduler.paused == []


def test_worker_jobs_are_planned_from_the_jobs_of_their_step():
    """One function, two steps of very different sizes: the small one must not set the plan of the large one."""
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    function = "pkg:solve_job"
    for step, growth in (("fringefit", GB), ("fringefit", GB), ("scan_snr", 4 * GB)):
        scheduler.running["k"] = {"function": function, "step": step, "together": 1}
        scheduler._learn(scheduler.running.pop("k"), growth)
    assert scheduler.expected(function, step="fringefit") == int(workers.GUARD_MARGIN * GB)
    assert scheduler.expected(function, step="scan_snr") == int(workers.GUARD_MARGIN * 4 * GB)
    # A step never seen yet is planned at no less than a job never measured.
    assert scheduler.expected(function, step="other") >= scheduler.default


def test_a_job_outgrowing_the_plan_raises_it_for_the_jobs_still_to_start(monkeypatch):
    machine = _Machine(monkeypatch, free=64 * GB)
    scheduler = workers.MemoryScheduler()
    scheduler.close()
    scheduler.learnt["pkg:job@scan_snr"] = GB
    scheduler.admit("a", "pkg:job", pid=101, stop=lambda: None, step="scan_snr")
    assert scheduler.running["a"]["expected"] == int(workers.GUARD_MARGIN * GB)
    machine.rss[101] = 5 * GB
    scheduler._check()
    assert scheduler.expected("pkg:job", step="scan_snr") == int(workers.GUARD_MARGIN * 5 * GB)


def test_a_pool_job_is_planned_under_the_step_that_started_it(monkeypatch):
    from vlbipy.logging_utils import warnings as run_warnings
    seen = []
    real = workers.MemoryScheduler.admit

    def admit(self, key, function, **kwargs):
        seen.append(kwargs.get("step"))
        return real(self, key, function, **kwargs)

    monkeypatch.setattr(workers.MemoryScheduler, "admit", admit)
    run_warnings.step = "scan_snr"
    try:
        workers.run_jobs("os.path:basename", [{"p": "/a/b"}, {"p": "/c/d"}], workers=2)
    finally:
        run_warnings.step = ""
    assert seen and set(seen) == {"scan_snr"}
