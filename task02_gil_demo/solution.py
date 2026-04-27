"""Reference solution for task 02 — GIL demo."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np

N_WORKERS = 4
WORK_PER_WORKER = 5_000_000


def pure_python_work(n: int) -> int:
    total = 0
    for k in range(n):
        total += k * k
    return total


def numpy_work(n: int) -> int:
    arr = np.arange(n, dtype=np.int64)
    return int((arr * arr).sum())


def time_block(label: str, fn) -> float:
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    print(f"  {label:35s} {dt:6.3f} s")
    return dt


def main() -> None:
    print(f"N_WORKERS={N_WORKERS}, WORK_PER_WORKER={WORK_PER_WORKER:,}")
    print(f"CPU count: {os.cpu_count()}\n")

    print("Sequential baseline:")
    seq_py = time_block(
        "pure_python x N (sequential)",
        lambda: [pure_python_work(WORK_PER_WORKER) for _ in range(N_WORKERS)],
    )
    seq_np = time_block(
        "numpy x N (sequential)",
        lambda: [numpy_work(WORK_PER_WORKER) for _ in range(N_WORKERS)],
    )

    print("\nThreadPoolExecutor (threads share GIL):")
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        thr_py = time_block(
            "pure_python x N (threads)",
            lambda: list(ex.map(pure_python_work, [WORK_PER_WORKER] * N_WORKERS)),
        )
        thr_np = time_block(
            "numpy x N (threads)",
            lambda: list(ex.map(numpy_work, [WORK_PER_WORKER] * N_WORKERS)),
        )

    print("\nProcessPoolExecutor (each process has own GIL):")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        proc_py = time_block(
            "pure_python x N (processes)",
            lambda: list(ex.map(pure_python_work, [WORK_PER_WORKER] * N_WORKERS)),
        )

    print("\nSpeedup vs sequential (higher = better):")
    print(f"  pure_python threads : {seq_py / thr_py:.2f}x  (expect ~1x — GIL)")
    print(f"  numpy threads       : {seq_np / thr_np:.2f}x  (expect >1x — NumPy releases GIL)")
    print(f"  pure_python procs   : {seq_py / proc_py:.2f}x  (expect ~N — true parallelism)")


if __name__ == "__main__":
    main()
