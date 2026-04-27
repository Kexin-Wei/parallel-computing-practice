"""Reference solution for task 03 — mp.Pool.map."""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

N_ITEMS = 200
ARR_SIZE = 1_000_000


def work_item(seed: int) -> float:
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(ARR_SIZE)
    return float((arr * arr).sum())


def time_pool(n_workers: int, chunksize: int, seeds: list[int]) -> tuple[float, list[float]]:
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(n_workers) as pool:
        results = pool.map(work_item, seeds, chunksize=chunksize)
    return time.perf_counter() - t0, results


def main() -> None:
    seeds = list(range(N_ITEMS))
    print(f"N_ITEMS={N_ITEMS}, ARR_SIZE={ARR_SIZE:,}, cpus={mp.cpu_count()}\n")

    # Sequential baseline
    t0 = time.perf_counter()
    seq_results = [work_item(s) for s in seeds]
    seq_time = time.perf_counter() - t0
    print(f"sequential:                          {seq_time:6.2f} s\n")

    # Default chunksize=1
    t_default, results_default = time_pool(4, chunksize=1, seeds=seeds)
    print(f"pool 4 workers, chunksize=1:         {t_default:6.2f} s  ({seq_time/t_default:.2f}x)")
    assert all(abs(a - b) < 1e-6 for a, b in zip(seq_results, results_default))

    # Tuned chunksize
    chunk = max(1, N_ITEMS // 4)
    t_chunked, _ = time_pool(4, chunksize=chunk, seeds=seeds)
    print(f"pool 4 workers, chunksize={chunk}:        {t_chunked:6.2f} s  ({seq_time/t_chunked:.2f}x)")

    # Scaling sweep
    print("\nScaling sweep (chunksize=N/workers):")
    print(f"  {'workers':>8s}  {'time':>6s}  {'speedup':>8s}")
    for n in [1, 2, 4, 8, 16]:
        chunk = max(1, N_ITEMS // n)
        t, _ = time_pool(n, chunksize=chunk, seeds=seeds)
        print(f"  {n:>8d}  {t:6.2f}  {seq_time/t:>7.2f}x")


if __name__ == "__main__":
    main()
