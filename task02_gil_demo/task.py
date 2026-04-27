"""Task 02 — GIL demo: when threading helps and when it doesn't.

CONCEPT
-------
Python's Global Interpreter Lock (GIL) means only ONE thread executes Python
bytecode at a time. So `threading` does not speed up pure-Python CPU-bound
work. But threads DO help when they spend time outside the GIL:
  - I/O syscalls (the OS releases the GIL while the thread blocks)
  - C extensions that release the GIL during heavy computation
    (NumPy, PyTorch, Pillow, scipy, etc.)

This task makes you feel the difference. You'll run the same CPU-bound work
under three configs and measure wall-clock time:
  A) Pure-Python loop on N threads      → no speedup (GIL-bound)
  B) NumPy ops on N threads             → real speedup (GIL released in C)
  C) Pure-Python loop on N processes    → real speedup (each proc has own GIL)

WHAT YOU SHOULD OBSERVE
-----------------------
With N=4 cores:
  - Pure-Python sequential: ~T seconds
  - Pure-Python @ 4 threads:  ~T seconds  (GIL serializes them)
  - NumPy @ 4 threads:        ~T/3.x seconds (real parallelism)
  - Pure-Python @ 4 processes: ~T/3.x seconds (real parallelism)

The exact ratio depends on your CPU, but the SHAPE of the result is universal:
threading + pure Python = serial; threading + NumPy = parallel; mp = parallel.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np

N_WORKERS = 4
WORK_PER_WORKER = 5_000_000  # tuned so a single worker takes ~1s of pure Python


def pure_python_work(n: int) -> int:
    """Compute sum of squares 0..n-1 in pure Python — GIL-bound."""
    total = 0
    for k in range(n):
        total += k * k
    return total


def numpy_work(n: int) -> int:
    """Same computation but via NumPy — releases the GIL during np.sum."""
    arr = np.arange(n, dtype=np.int64)
    return int((arr * arr).sum())


def time_block(label: str, fn) -> float:
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    print(f"  {label:30s} {dt:6.3f} s")
    return dt


def main() -> None:
    print(f"N_WORKERS={N_WORKERS}, WORK_PER_WORKER={WORK_PER_WORKER:,}")
    print(f"CPU count: {os.cpu_count()}\n")

    # --- baseline: sequential pure Python ---
    print("Baseline (sequential):")
    seq_py = time_block(
        "pure_python x N (sequential)",
        lambda: [pure_python_work(WORK_PER_WORKER) for _ in range(N_WORKERS)],
    )
    seq_np = time_block(
        "numpy x N (sequential)",
        lambda: [numpy_work(WORK_PER_WORKER) for _ in range(N_WORKERS)],
    )

    # --- TODO 1: pure Python on a ThreadPoolExecutor of N_WORKERS threads ---
    # Hint: ThreadPoolExecutor(max_workers=...).map(...)
    # Expected: roughly the SAME time as sequential — GIL serializes the threads.
    print("\nThreaded (ThreadPoolExecutor):")
    raise NotImplementedError(
        "TODO 1: time pure_python_work over N_WORKERS threads. "
        "Compare against the sequential baseline."
    )

    # --- TODO 2: NumPy on a ThreadPoolExecutor of N_WORKERS threads ---
    # Expected: clear speedup over sequential — NumPy releases the GIL during
    # heavy ops, so threads run truly in parallel.

    # --- TODO 3: pure Python on a ProcessPoolExecutor of N_WORKERS processes ---
    # Expected: clear speedup over sequential — each process has its own GIL.
    # First-call overhead may be ~100ms (process startup), so use enough work.

    # --- Print a summary table ---
    # speedup = seq_py / your_threaded_py_time, etc.


if __name__ == "__main__":
    main()
