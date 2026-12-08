"""What this process may use of the machine it runs on: CPUs and memory.

vlbipy runs on laptops (macOS, Linux), workstations and cluster nodes, often inside a limit set by
something else: a Docker container, a Slurm job, a ``systemd-run -p MemoryMax=`` unit. Those limits are
cgroups (Linux), and a process that only looks at the machine sees all of its cores and memory, starts
too many workers and is killed by the out-of-memory killer of its cgroup. So both figures here are the
smallest of what the machine has and what every cgroup above this process allows.

- :func:`usable_cpus`: the CPUs of the affinity mask, capped by a cgroup CPU quota.
- :func:`available_memory`: memory new work can take without swapping: the system's (Linux
  ``MemAvailable``; macOS ``psutil`` when installed, else ``vm_stat``) and, under a cgroup, the room left
  below its limit (page cache it could drop counts as room).
- :func:`memory_limit`: memory this process could ever use: the physical memory, capped by a cgroup limit.

Nothing here raises: an unreadable file or an unknown platform gives the machine-wide figure, or None
for memory when even that is unknown (callers then plan by CPUs alone).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .logging_utils import get_logger

logger = get_logger()

#: Roots of the files read here (tests point them at a fake tree).
_PROC_ROOT = Path("/proc")
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_SYS_ROOT = Path("/sys")

#: A cgroup v1 memory limit at or above this means "no limit" (the kernel reports ~2**63 rounded to pages).
_V1_UNLIMITED = 1 << 60

_SIZE_SUFFIXES = {"": 1, "B": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def parse_size(text: str) -> int:
    """Bytes in ``text``: a number with an optional K/M/G/T suffix (binary units), e.g. ``"1.5G"``."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([KMGT]?)i?B?\s*", str(text), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"not a memory size: {text!r} (expected e.g. 512M, 1.5G)")
    return int(float(match.group(1)) * _SIZE_SUFFIXES[match.group(2).upper()])


def _read(path: Path) -> Optional[str]:
    """Contents of ``path`` stripped, or None when it cannot be read."""
    try:
        return path.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _int(text: Optional[str]) -> Optional[int]:
    """``text`` as an int; None for missing text, "max" or anything else that is not a number."""
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _stat_value(path: Path, key: str) -> int:
    """Value of ``key`` in a cgroup ``memory.stat`` file (0 when absent)."""
    for line in (_read(path) or "").splitlines():
        name, _, value = line.partition(" ")
        if name == key:
            return _int(value) or 0
    return 0


# -- cgroups (Linux) --

def _cgroup_dirs(controller: str) -> list[Path]:
    """The cgroup directories of this process for ``controller``, its own first, then each parent up to the
    root of what is mounted (where a container's limit is). Empty outside Linux or without cgroups."""
    text = _read(_PROC_ROOT / "self" / "cgroup")
    if not text:
        return []
    for line in text.splitlines():
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if hierarchy == "0" and controllers == "":                       # cgroup v2 (unified)
            base = _CGROUP_ROOT
        elif controller in controllers.split(","):                       # cgroup v1
            base = next((_CGROUP_ROOT / name for name in (controllers, controller)
                         if (_CGROUP_ROOT / name).is_dir()), None)
            if base is None:
                continue
        else:
            continue
        dirs = []
        relative = Path(path.lstrip("/"))
        # In a container the path names the host's hierarchy, which is not mounted: start from what is.
        while relative != Path(".") and not (base / relative).is_dir():
            relative = relative.parent
        while True:
            dirs.append(base / relative)
            if relative == Path("."):
                return dirs
            relative = relative.parent
    return []


def _cgroup_reclaimable(stat: Path, prefix: str) -> int:
    """Bytes of a cgroup's page cache the kernel drops at its limit: the clean file pages, active and inactive
    (``prefix`` "total_" for cgroup v1). At the limit the kernel deactivates and reclaims active file pages too,
    so counting ``inactive_file`` alone took a cgroup full of recently read data for one out of memory (GG087A,
    2026-12-04: a 36 GiB user slice holding 25 GB of active FITS-IDI cache looked 2.3 GB from its limit and the
    memory guard stopped every import job). Dirty pages and those under writeback wait for the disk: not counted."""
    dirty = ("file_dirty", "file_writeback") if not prefix else (prefix + "dirty", prefix + "writeback")
    cache = sum(_stat_value(stat, prefix + key) for key in ("active_file", "inactive_file"))
    return max(0, cache - sum(_stat_value(stat, key) for key in dirty))


def cgroup_memory_room(hard: bool = False) -> Optional[int]:
    """Bytes this process's cgroups still let it take before their memory limit, or None when no cgroup
    above it has one. Clean page cache counts as room (:func:`_cgroup_reclaimable`).

    The limit is the lower of ``memory.max`` and ``memory.high`` (v2), or with ``hard`` ``memory.max`` alone:
    above ``memory.high`` the kernel only reclaims and throttles, so it is where new work should stop, not a
    reason to kill running work."""
    room = None
    for directory in _cgroup_dirs("memory"):
        if (directory / "memory.max").exists():                         # v2
            names = ("memory.max",) if hard else ("memory.max", "memory.high")
            limits = [_int(_read(directory / name)) for name in names]
            used = _int(_read(directory / "memory.current"))
            reclaimable = _cgroup_reclaimable(directory / "memory.stat", "")
        else:                                                            # v1
            limits = [_int(_read(directory / "memory.limit_in_bytes"))]
            limits = [value for value in limits if value is not None and value < _V1_UNLIMITED]
            used = _int(_read(directory / "memory.usage_in_bytes"))
            reclaimable = _cgroup_reclaimable(directory / "memory.stat", "total_")
        limits = [value for value in limits if value is not None]
        if not limits or used is None:
            continue
        here = max(0, min(limits) - max(0, used - reclaimable))
        room = here if room is None else min(room, here)
    return room


def memory_pressure() -> Optional[float]:
    """Percentage of the last 10 s in which all tasks of this process's cgroup (or of one above it) were stalled
    waiting for memory: Linux PSI ``full avg10``, the highest of them. None without PSI (macOS, old kernels).

    Near a cgroup's limit the kernel keeps some memory free by swapping, so free memory alone does not show that
    the work has stopped: a GG087B fringe fit sat at 0.9-1.2 GB free, never below the guard's stop line, while
    its scope was stalled three quarters of the time."""
    worst = None
    for directory in _cgroup_dirs("memory"):
        text = _read(directory / "memory.pressure")
        for line in (text or "").splitlines():
            if line.startswith("full "):
                for field in line.split()[1:]:
                    name, _, value = field.partition("=")
                    if name == "avg10":
                        try:
                            worst = max(worst or 0.0, float(value))
                        except ValueError:
                            pass
    return worst


def cgroup_cpu_limit() -> Optional[float]:
    """CPUs' worth of time this process's cgroups allow (quota / period, the tightest of them), or None."""
    limit = None
    for directory in _cgroup_dirs("cpu"):
        quota = period = None
        text = _read(directory / "cpu.max")
        if text is not None:                                             # v2: "<quota|max> <period>"
            parts = text.split()
            if len(parts) == 2:
                quota, period = _int(parts[0]), _int(parts[1])
        else:                                                            # v1
            quota = _int(_read(directory / "cpu.cfs_quota_us"))
            period = _int(_read(directory / "cpu.cfs_period_us"))
            if quota is not None and quota < 0:
                quota = None
        if quota and period:
            limit = quota / period if limit is None else min(limit, quota / period)
    return limit


# -- the machine --

def _system_available_memory() -> Optional[int]:
    """Bytes the operating system can give new work without swapping, or None when unknown."""
    text = _read(_PROC_ROOT / "meminfo")
    if text:                                                             # Linux
        for line in text.splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    try:                                                                 # macOS, and Linux without /proc
        import psutil  # noqa: WPS433 - optional, the most accurate where it is installed
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - not installed or not supported here
        pass
    if sys.platform == "darwin":
        return _vm_stat_available()
    return None


def _vm_stat_available(output: Optional[str] = None) -> Optional[int]:
    """macOS: free plus inactive pages of ``vm_stat`` (what psutil reports as available), in bytes."""
    if output is None:
        try:
            output = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("vm_stat failed: {}", exc)
            return None
    page = re.search(r"page size of (\d+) bytes", output)
    pages = dict(re.findall(r"^Pages ([a-z ]+):\s+(\d+)\.", output, flags=re.MULTILINE))
    if not page or "free" not in pages:
        return None
    return (int(pages["free"]) + int(pages.get("inactive", 0))) * int(page.group(1))


def total_memory() -> Optional[int]:
    """Physical memory of the machine in bytes, or None when unknown."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    if sys.platform == "darwin":
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                      timeout=10, check=True).stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def cgroup_memory_limit() -> Optional[int]:
    """The tightest memory limit of this process's cgroups in bytes (v2 ``memory.max`` / ``memory.high``, v1
    ``memory.limit_in_bytes``), or None when no cgroup above it has one."""
    limit = None
    for directory in _cgroup_dirs("memory"):
        if (directory / "memory.max").exists():                         # v2
            values = [_int(_read(directory / name)) for name in ("memory.max", "memory.high")]
        else:                                                            # v1
            values = [_int(_read(directory / "memory.limit_in_bytes"))]
            values = [value for value in values if value is not None and value < _V1_UNLIMITED]
        for value in values:
            if value is not None:
                limit = value if limit is None else min(limit, value)
    return limit


def memory_limit() -> Optional[int]:
    """Bytes this process could ever use: the physical memory, capped by any cgroup limit above it (a container,
    a batch job, a ``systemd-run -p MemoryMax=`` unit), or None when unknown. What other programs hold now does
    not count: that is :func:`available_memory`, at the moment it is asked."""
    figures = [value for value in (total_memory(), cgroup_memory_limit()) if value is not None]
    return min(figures) if figures else None


def available_memory(hard: bool = False) -> Optional[int]:
    """Bytes of memory new work can take without swapping or reaching a cgroup limit, or None when unknown.

    The smaller of the system's available memory and the room left under this process's cgroups (below their
    hard limit only, with ``hard``: see :func:`cgroup_memory_room`).
    """
    figures = [value for value in (_system_available_memory(), cgroup_memory_room(hard=hard)) if value is not None]
    return min(figures) if figures else None


#: Environment variable overriding :func:`memory_reserve` (e.g. ``4G`` on a desktop that also runs a browser).
MEMORY_RESERVE_ENV = "VLBIPY_MEMORY_RESERVE"


def memory_reserve() -> int:
    """Bytes of available memory vlbipy always leaves to the rest of the machine: ``$VLBIPY_MEMORY_RESERVE``,
    else 10 % of the physical memory and at least 2 GiB (the desktop, the terminal, the file cache the
    data are read through). Below it new worker jobs wait; below half of it a running one is stopped.

    "Available" (Linux ``MemAvailable``) counts file cache as free, but while the data are read from a busy
    disk much of it is refaulted as fast as it is dropped, and with little swap the kernel's out-of-memory
    killer fires while ~1 GB still looks available (RM015, 2026-11-12): hence the margin."""
    configured = os.environ.get(MEMORY_RESERVE_ENV, "").strip()
    if configured:
        return max(0, parse_size(configured))
    total = total_memory() or 0
    return max(2 << 30, int(0.10 * total))


def process_rss(pid: int) -> Optional[int]:
    """Resident memory of process ``pid`` in bytes (psutil, else Linux ``/proc``, else ``ps``), or None."""
    try:
        import psutil  # noqa: WPS433 - optional
        return int(psutil.Process(pid).memory_info().rss)
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - the process is gone
        return None
    text = _read(_PROC_ROOT / str(pid) / "statm")
    if text:
        try:
            return int(text.split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (IndexError, ValueError, OSError):
            return None
    try:
        output = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True,
                                timeout=5, check=True).stdout
        return int(output.strip()) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def usable_cpus() -> int:
    """CPUs this process may keep busy: its affinity mask (all CPUs where the platform has none), capped by a
    cgroup CPU quota (a container or job given 4 CPUs of a 64-core node gets 4)."""
    if hasattr(os, "process_cpu_count"):                                 # Python 3.13+
        cpus = os.process_cpu_count() or 1
    else:
        try:
            cpus = len(os.sched_getaffinity(0))
        except AttributeError:                                           # macOS: no affinity masks
            cpus = os.cpu_count() or 1
    quota = cgroup_cpu_limit()
    if quota is not None:
        cpus = min(cpus, max(1, math.floor(quota)))
    return max(1, cpus)


#: Plots (or other jobs) reading the same disk at once that it sustains before they only wait for each other.
IO_WORKERS_HDD, IO_WORKERS_SSD, IO_WORKERS_NVME, IO_WORKERS_UNKNOWN = 2, 6, 8, 4


def storage_kind(path) -> str:
    """``"hdd"``, ``"ssd"``, ``"nvme"`` or ``"unknown"`` for the disk holding ``path`` (Linux ``/sys/block``;
    network and virtual file systems, and other platforms, are unknown)."""
    try:
        device = os.stat(path).st_dev
    except OSError:
        return "unknown"
    node = _SYS_ROOT / "dev" / "block" / f"{os.major(device)}:{os.minor(device)}"
    try:
        node = node.resolve(strict=True)
    except OSError:
        return "unknown"
    for candidate in (node, node.parent):                                # a partition keeps it in its parent
        flag = _int(_read(candidate / "queue" / "rotational"))
        if flag is not None:
            if flag:
                return "hdd"
            return "nvme" if candidate.name.startswith("nvme") else "ssd"
    return "unknown"


def io_workers(path) -> int:
    """Parallel readers the disk holding ``path`` handles without throttling: few on a spinning disk (seeks),
    more on an SSD, most on NVMe, a middle value when the kind is unknown."""
    return {"hdd": IO_WORKERS_HDD, "ssd": IO_WORKERS_SSD, "nvme": IO_WORKERS_NVME}.get(storage_kind(path),
                                                                                         IO_WORKERS_UNKNOWN)


def default_parallel_jobs(path=".") -> int:
    """A sensible number of parallel jobs for a host: half of the usable CPUs (the other half is for the main
    process, CASA threads and the rest of the machine), and no more than the disk holding ``path`` sustains."""
    return max(1, min(max(1, usable_cpus() // 2), io_workers(path)))


def describe() -> str:
    """One line on what this process may use, for the logs."""
    available, total = available_memory(), total_memory()
    room = cgroup_memory_room()
    gb = (lambda size: "?" if size is None else f"{size / 2**30:.1f} GB")
    parts = [f"{usable_cpus()} usable CPU(s) of {os.cpu_count()}",
             f"{gb(available)} memory available of {gb(total)}"]
    if room is not None:
        parts.append(f"cgroup room {gb(room)}")
    return ", ".join(parts)
