"""Conservative preflight estimates; swap is never counted as usable RAM."""

import os
from pathlib import Path

from ..models.ease import EASE

GIB = 1024**3


def available_memory():
    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(values["MemAvailable"].split()[0]) * 1024
    # A container/service limit can be lower than host MemAvailable.
    relative = Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    directory = Path("/sys/fs/cgroup") / relative
    for parent in [directory, *directory.parents]:
        if not parent.is_relative_to("/sys/fs/cgroup"):
            break
        limit, current = parent / "memory.max", parent / "memory.current"
        if limit.exists() and current.exists() and limit.read_text().strip() != "max":
            available = min(available, max(0, int(limit.read_text()) - int(current.read_text())))
    return available


def memory_plan(shape, nnz, rank=16):
    users, items = shape
    dual = EASE.use_dual(shape)
    # The dual form stores the user Gram matrix and an item × user factor.
    entries = 4 * users**2 + 2 * items * users if dual else 4 * items**2
    # In-place Cholesky inversion reuses the Gram buffer. Reserve room for
    # a dense sparse product (data + indices), coefficients and LAPACK workspace.
    return {
        "shape": list(shape),
        "nnz": int(nnz),
        "ease_one_float64_gib": items * items * 8 / GIB,
        "ease_solver": "dual" if dual else "primal",
        "ease_peak_estimate_gib": (entries * 8 + GIB) / GIB,
        "research_peak_estimate_gib": (2 * GIB + nnz * (rank + 1) * 8 * 4) / GIB,
        "ranking_batch_512_float32_gib": 512 * items * 4 / GIB,
        "available_gib": available_memory() / GIB,
        "threads": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "estimates_are_not_measured_peaks": True,
    }


def check_ease(plan):
    budget = plan["available_gib"] * 0.75
    if plan["ease_peak_estimate_gib"] > budget:
        raise MemoryError(
            f"EASE preflight: estimated {plan['ease_peak_estimate_gib']:.2f} GiB "
            f"exceeds safe budget {budget:.2f} GiB (75% of available RAM). "
            "Omit EASE or use a machine with more available RAM; swap is excluded."
        )
