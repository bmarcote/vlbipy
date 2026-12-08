"""What vlbipy may use of the machine: CPUs and memory, under cgroup limits (containers, batch jobs)."""
from pathlib import Path

import pytest

from vlbipy import resources
from vlbipy.plot_jobs import plot_workers
from vlbipy.solvers import workers

GB = 1 << 30


def _write(root: Path, files: dict) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def fake_host(tmp_path, monkeypatch):
    """A /proc and /sys/fs/cgroup of our own; returns ``(proc, cgroup)`` roots to fill."""
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    proc.mkdir()
    cgroup.mkdir()
    monkeypatch.setattr(resources, "_PROC_ROOT", proc)
    monkeypatch.setattr(resources, "_CGROUP_ROOT", cgroup)
    monkeypatch.setattr(workers, "_CPUS", None)
    monkeypatch.delenv(workers.WORKERS_ENV, raising=False)
    monkeypatch.delenv(workers.WORKER_MEMORY_ENV, raising=False)
    return proc, cgroup


def test_parse_size():
    assert resources.parse_size("512M") == 512 << 20
    assert resources.parse_size("1.5G") == int(1.5 * GB)
    assert resources.parse_size("2GiB") == 2 * GB and resources.parse_size("4096") == 4096
    with pytest.raises(ValueError):
        resources.parse_size("lots")


def test_cgroup_v2_memory_limit_of_a_parent_applies(fake_host):
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "0::/user.slice/job.service\n",
                  "meminfo": "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n"})       # 24 GB free
    _write(cgroup, {
        # the unit itself has no limit; its parent slice allows 8 GB, 5 GB used of which 1 GB droppable cache
        "user.slice/job.service/memory.max": "max\n", "user.slice/job.service/memory.high": "max\n",
        "user.slice/job.service/memory.current": "1073741824\n", "user.slice/job.service/memory.stat": "",
        "user.slice/memory.max": f"{8 * GB}\n", "user.slice/memory.high": "max\n",
        "user.slice/memory.current": f"{5 * GB}\n", "user.slice/memory.stat": f"anon 1\ninactive_file {GB}\n"})
    assert resources.cgroup_memory_room() == 4 * GB                      # 8 - (5 - 1)
    assert resources.available_memory() == 4 * GB                        # tighter than the 24 GB of the system


def test_cgroup_full_of_recently_read_data_is_not_out_of_memory(fake_host):
    # GG087A, 2026-12-04: a 36 GiB user slice at its limit, holding 10 GB of programs and 26 GB of FITS-IDI
    # cache that was read twice (active): the kernel drops the clean cache, so only the dirty part is not room.
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "0::/user.slice/s.scope\n", "meminfo": "MemAvailable: 36700160 kB\n"})
    _write(cgroup, {"user.slice/s.scope/memory.max": "max\n", "user.slice/s.scope/memory.high": "max\n",
                    "user.slice/s.scope/memory.current": "1\n", "user.slice/s.scope/memory.stat": "",
                    "user.slice/memory.max": f"{36 * GB}\n", "user.slice/memory.high": "max\n",
                    "user.slice/memory.current": f"{36 * GB}\n",
                    "user.slice/memory.stat": (f"anon {10 * GB}\nfile {26 * GB}\nactive_file {23 * GB}\n"
                                               f"inactive_file {3 * GB}\nfile_dirty {GB}\nfile_writeback {GB}\n")})
    assert resources.cgroup_memory_room(hard=True) == 24 * GB            # 36 - (36 - (23 + 3 - 1 - 1))


def test_cgroup_v1_dirty_cache_is_not_room(fake_host):
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "5:memory:/job\n", "meminfo": "MemAvailable: 104857600 kB\n"})
    _write(cgroup, {"memory/job/memory.limit_in_bytes": f"{16 * GB}\n",
                    "memory/job/memory.usage_in_bytes": f"{16 * GB}\n",
                    "memory/job/memory.stat": (f"total_active_file {4 * GB}\ntotal_inactive_file {2 * GB}\n"
                                               f"total_dirty {GB}\ntotal_writeback 0\n"),
                    "memory/memory.limit_in_bytes": "9223372036854771712\n", "memory/memory.usage_in_bytes": "1\n"})
    assert resources.cgroup_memory_room() == 5 * GB                      # 16 - (16 - (4 + 2 - 1))


def test_cgroup_v2_memory_high_counts_as_the_limit(fake_host):
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "0::/a.service\n", "meminfo": "MemAvailable: 25165824 kB\n"})
    _write(cgroup, {"a.service/memory.max": f"{10 * GB}\n", "a.service/memory.high": f"{6 * GB}\n",
                    "a.service/memory.current": f"{2 * GB}\n", "a.service/memory.stat": "inactive_file 0\n"})
    assert resources.available_memory() == 4 * GB
    assert resources.available_memory(hard=True) == 8 * GB              # above memory.high only throttling


def test_container_sees_only_its_own_cgroup_root(fake_host):
    # Inside Docker the path in /proc/self/cgroup names the host hierarchy, which is not mounted: the limit
    # is on the root of what is.
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "0::/docker/abc123\n", "meminfo": "MemAvailable: 62914560 kB\n"})
    _write(cgroup, {"memory.max": f"{4 * GB}\n", "memory.current": f"{GB}\n", "memory.stat": "",
                    "cpu.max": "250000 100000\n"})
    assert resources.available_memory() == 3 * GB
    assert resources.cgroup_cpu_limit() == 2.5
    assert resources.usable_cpus() <= 2


def test_cgroup_v1_limits(fake_host):
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "5:memory:/slurm/job1\n4:cpu,cpuacct:/slurm/job1\n",
                  "meminfo": "MemAvailable: 104857600 kB\n"})
    _write(cgroup, {"memory/slurm/job1/memory.limit_in_bytes": f"{16 * GB}\n",
                    "memory/slurm/job1/memory.usage_in_bytes": f"{6 * GB}\n",
                    "memory/slurm/job1/memory.stat": f"total_inactive_file {2 * GB}\n",
                    "memory/slurm/memory.limit_in_bytes": "9223372036854771712\n",            # unlimited
                    "memory/slurm/memory.usage_in_bytes": "1\n", "memory/memory.limit_in_bytes": "9223372036854771712\n",
                    "memory/memory.usage_in_bytes": "1\n",
                    "cpu,cpuacct/slurm/job1/cpu.cfs_quota_us": "400000\n",
                    "cpu,cpuacct/slurm/job1/cpu.cfs_period_us": "100000\n",
                    "cpu,cpuacct/slurm/cpu.cfs_quota_us": "-1\n", "cpu,cpuacct/slurm/cpu.cfs_period_us": "100000\n"})
    assert resources.available_memory() == 12 * GB                      # 16 - (6 - 2)
    assert resources.cgroup_cpu_limit() == 4.0


def test_no_cgroups_and_no_proc_falls_back_quietly(fake_host, monkeypatch):
    monkeypatch.setattr(resources, "_system_available_memory", lambda: None)
    assert resources.cgroup_memory_room() is None and resources.cgroup_cpu_limit() is None
    assert resources.available_memory() is None
    assert resources.usable_cpus() >= 1


def test_macos_vm_stat_available_memory():
    output = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
              "Pages free:                               10000.\n"
              "Pages active:                            200000.\n"
              "Pages inactive:                          190000.\n"
              "Pages speculative:                         5000.\n"
              "Pages wired down:                         80000.\n")
    assert resources._vm_stat_available(output) == (10000 + 190000) * 16384
    assert resources._vm_stat_available("nothing useful") is None


def test_pool_size_follows_cpus_and_memory(fake_host, monkeypatch):
    """Without the memory guard, the memory available at start-up sizes the pool."""
    monkeypatch.setenv(workers.GUARD_ENV, "0")
    monkeypatch.setattr(workers, "_CPUS", 20)
    monkeypatch.setattr(workers, "available_memory", lambda: 64 * GB)
    assert workers.default_workers() == 20                              # a workstation: CPU-bound, capped
    monkeypatch.setattr(workers, "available_memory", lambda: 23 * GB)
    assert workers.default_workers() == 17
    monkeypatch.setattr(workers, "available_memory", lambda: 6 * GB)
    assert workers.default_workers() == 4                                # 6 GB x 0.75 at 1 GB each
    monkeypatch.setattr(workers, "available_memory", lambda: GB // 2)
    assert workers.default_workers() == 1                                # never fewer than one
    monkeypatch.setattr(workers, "available_memory", lambda: None)
    assert workers.default_workers() == 20                              # memory unknown: by CPUs
    monkeypatch.setattr(workers, "_CPUS", 8)
    monkeypatch.setattr(workers, "available_memory", lambda: 64 * GB)
    assert workers.default_workers() == 8                                # a laptop with plenty of memory


def test_guarded_pool_size_follows_the_memory_limit_not_what_is_free_at_start_up(fake_host, monkeypatch):
    """With the guard on, a pool started while other programs held memory still grows into it once they free it:
    the guard, not the pool size, keeps the jobs within the memory available when each one starts."""
    monkeypatch.delenv(workers.GUARD_ENV, raising=False)
    monkeypatch.setattr(workers, "_CPUS", 10)
    monkeypatch.setattr(workers, "available_memory", lambda: 6 * GB)    # a laptop busy with other programs
    monkeypatch.setattr(workers, "memory_limit", lambda: 32 * GB)
    assert workers.default_workers() == 10                               # was 4 (6 x 0.75 at 1 GB each)
    monkeypatch.setattr(workers, "memory_limit", lambda: 4 * GB)         # a small container
    assert workers.default_workers() == 3
    monkeypatch.setattr(workers, "memory_limit", lambda: None)
    assert workers.default_workers() == 10                               # memory unknown: by CPUs


def test_memory_limit_is_the_physical_memory_capped_by_a_cgroup(fake_host, monkeypatch):
    proc, cgroup = fake_host
    monkeypatch.setattr(resources, "total_memory", lambda: 32 * GB)
    _write(proc, {"self/cgroup": "0::/user.slice/job.service\n"})
    assert resources.memory_limit() == 32 * GB                           # no cgroup limit
    _write(cgroup, {"user.slice/job.service/memory.max": "max\n", "user.slice/job.service/memory.high": "max\n",
                    "user.slice/memory.max": f"{12 * GB}\n", "user.slice/memory.high": f"{10 * GB}\n"})
    assert resources.cgroup_memory_limit() == 10 * GB and resources.memory_limit() == 10 * GB


def test_pool_size_overrides(fake_host, monkeypatch):
    monkeypatch.setenv(workers.GUARD_ENV, "0")
    monkeypatch.setattr(workers, "_CPUS", 20)
    monkeypatch.setattr(workers, "available_memory", lambda: 12 * GB)
    monkeypatch.setenv(workers.WORKER_MEMORY_ENV, "3G")
    assert workers.default_workers() == 3                                # 12 x 0.75 / 3
    monkeypatch.setenv(workers.WORKERS_ENV, "5")
    assert workers.default_workers() == 5                                # an explicit count wins


def test_plot_workers_setting(monkeypatch):
    import vlbipy.plot_jobs as plot_jobs
    monkeypatch.setattr(resources, "usable_cpus", lambda: 12)
    monkeypatch.setattr(resources, "storage_kind", lambda path: "nvme")
    assert plot_workers("auto") == 6 and plot_workers(0) == 6 and plot_workers(None) == 6   # half of the CPUs
    assert plot_workers(3) == 3 and plot_workers("4") == 4
    monkeypatch.setattr(resources, "usable_cpus", lambda: 64)
    assert plot_workers("auto") == resources.IO_WORKERS_NVME                                # capped by the disk
    monkeypatch.setattr(resources, "storage_kind", lambda path: "hdd")
    assert plot_workers("auto") == resources.IO_WORKERS_HDD
    monkeypatch.setattr(resources, "usable_cpus", lambda: 1)
    assert plot_workers("auto") == 1


def test_storage_kind(tmp_path, monkeypatch):
    import os
    device = os.stat(tmp_path).st_dev
    sys_root = tmp_path / "sys"
    disk = sys_root / "devices" / "nvme0n1"
    part = disk / "nvme0n1p2"
    (disk / "queue").mkdir(parents=True)
    part.mkdir()
    (sys_root / "dev" / "block").mkdir(parents=True)
    (sys_root / "dev" / "block" / f"{os.major(device)}:{os.minor(device)}").symlink_to(part)
    monkeypatch.setattr(resources, "_SYS_ROOT", sys_root)
    (disk / "queue" / "rotational").write_text("0\n")
    assert resources.storage_kind(tmp_path) == "nvme"
    (disk / "queue" / "rotational").write_text("1\n")
    assert resources.storage_kind(tmp_path) == "hdd" and resources.io_workers(tmp_path) == 2
    monkeypatch.setattr(resources, "_SYS_ROOT", tmp_path / "missing")
    assert resources.storage_kind(tmp_path) == "unknown"


def test_memory_pressure_is_the_worst_stall_of_the_cgroups_above(fake_host):
    proc, cgroup = fake_host
    _write(proc, {"self/cgroup": "0::/user.slice/run.scope\n"})
    _write(cgroup, {"user.slice/run.scope/memory.pressure": "some avg10=80.00 avg60=1 avg300=1 total=5\n"
                                                             "full avg10=74.78 avg60=73.30 avg300=45.41 total=3\n",
                    "user.slice/memory.pressure": "some avg10=2.00 avg60=0 avg300=0 total=1\n"
                                                  "full avg10=1.50 avg60=0 avg300=0 total=1\n"})
    assert resources.memory_pressure() == pytest.approx(74.78)


def test_memory_pressure_is_unknown_without_psi(fake_host):
    proc, _ = fake_host
    _write(proc, {"self/cgroup": "0::/user.slice\n"})
    assert resources.memory_pressure() is None
