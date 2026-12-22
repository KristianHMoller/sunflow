"""Cores and memory this process may use, and how many SolarSTEPS workers fit.

SolarSTEPS' noise setup holds one full-size Fourier filter per window of the noise window
size, so a worker's memory grows with (domain area) / (window area). Small windows on a
big domain need far more memory than the CPU count suggests; see `worker_memory_gb`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

# Job environment variables that state the number of cores, strongest first. NCPUS is set
# by PBS Pro for the job; SCREENING_CPUS lets the user override everything.
_CPU_VARIABLES = ("SCREENING_CPUS", "NCPUS", "PBS_NCPUS", "SLURM_CPUS_PER_TASK")


def _positive_int(value: str | None) -> int | None:
    if value and value.strip().isdigit() and int(value) > 0:
        return int(value)
    return None


def available_cpus() -> int:
    """Cores allotted to this job.

    The first of SCREENING_CPUS, NCPUS (PBS Pro), PBS_NCPUS, SLURM_CPUS_PER_TASK that is
    set, else the CPU affinity mask. os.cpu_count() reports every core of the node, which
    on a shared HPC node is far more than the job was given.
    """
    for name in _CPU_VARIABLES:
        value = _positive_int(os.environ.get(name))
        if value:
            return value
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _cgroup_limit_gb(cgroup_root: Path, proc: Path) -> float | None:
    """The tightest memory limit of this process's cgroup and its parents (v2 or v1)."""
    own = _read(proc / "self" / "cgroup") or ""
    limits: list[float] = []
    for line in own.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, relative = parts
        if controllers == "":  # cgroup v2
            candidates = [("memory.max", cgroup_root)]
        elif "memory" in controllers.split(","):  # cgroup v1
            candidates = [("memory.limit_in_bytes", cgroup_root / "memory")]
        else:
            continue
        directory = Path(relative.lstrip("/"))
        for name, base in candidates:
            for level in [directory, *directory.parents]:
                text = _read(base / level / name)
                if text and text != "max" and text.isdigit():
                    value = int(text) / 1e9
                    if value < 1e6:  # v1 reports a huge number for "no limit"
                        limits.append(value)
    return min(limits) if limits else None


def available_memory_gb(
    cgroup_root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc")
) -> float | None:
    """Memory this job may use, in GB.

    The first of: SCREENING_MEMORY_GB, the cgroup limit of the job (what PBS and SLURM
    enforce), SLURM_MEM_PER_NODE, then the memory available on the machine. None if
    nothing can be determined.
    """
    explicit = os.environ.get("SCREENING_MEMORY_GB")
    if explicit:
        try:
            return float(explicit)
        except ValueError:
            pass
    limit = _cgroup_limit_gb(cgroup_root, proc)
    if limit is not None:
        return limit
    slurm = _positive_int(os.environ.get("SLURM_MEM_PER_NODE"))
    if slurm:
        return slurm / 1e3  # megabytes
    meminfo = _read(proc / "meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6  # kilobytes
    return None


def worker_memory_gb(ny: int, nx: int, window_px: int, members: int, steps: int) -> float:
    """Peak memory of one SolarSTEPS worker, deliberately a little high.

    The windowed noise filter is `ceil(ny/w) * ceil(nx/w)` arrays of `ny * nx` float64
    values. The rest is a constant, a part that grows with the number of pixels (maps,
    cascade levels) and the ensemble. Calibrated on measured peaks (10 members, 12 lead
    times): 180 x 428 pixels at windows of 101/51/25/13/9/5 px used
    0.45/0.47/0.54/0.72/1.02/2.46 GB, 248 x 498 pixels used
    0.60/0.61/0.78/1.34/2.12/5.85 GB,
    and 552 x 1070 pixels at 25 px used 6.4 GB. The estimate is always above these, by
    5 to 45 %, and closest where the memory is largest.
    """
    pixels = ny * nx
    windows = math.ceil(ny / window_px) * math.ceil(nx / window_px)
    filters = 1.1 * windows * pixels * 8 / 1e9
    return filters + 0.25 + 2e-6 * pixels + 24e-9 * members * steps * pixels


def plan_workers(
    cpus: int, memory_gb: float | None, per_worker_gb: float, headroom: float = 0.85
) -> int:
    """Number of workers: all cores, unless the memory fits fewer (at least one)."""
    if memory_gb is None:
        return max(1, cpus)
    by_memory = math.floor(memory_gb * headroom / per_worker_gb)
    return max(1, min(cpus, by_memory))
