"""Task 03 — mp.Pool.map: embarrassingly parallel work, and the cost of pickling.

CONCEPT
-------
`multiprocessing.Pool` is the workhorse for "I have N independent computations,
spread them across cores." The API is `pool.map(func, iterable)` — exactly
like `builtins.map` but the iterable is consumed in parallel.

The hidden cost: every call into a worker has to pickle the arguments,
send them over a pipe, run the function, pickle the result, send it back.
For light work, this overhead dominates and you can be SLOWER than serial.
The `chunksize=` parameter batches multiple iterations per round-trip,
amortizing the IPC.

WHAT YOU SHOULD OBSERVE
-----------------------
1. Sequential baseline.
2. Pool.map at chunksize=1 (the default for short iterables) — slow because
   pickling per-item dominates.
3. Pool.map at chunksize=N/workers — much faster, near-ideal speedup.
4. Plot or print: speedup vs number of workers. Should plateau around your
   physical core count.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np


N_ITEMS = 200  # number of independent jobs
ARR_SIZE = 1_000_000  # size of each array (sum of squares)


def work_item(seed: int) -> float:
    """One unit of work: build an array from `seed`, return sum of squares."""
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(ARR_SIZE)
    return float((arr * arr).sum())


def main() -> None:
    seeds = list(range(N_ITEMS))
    print(f"N_ITEMS={N_ITEMS}, ARR_SIZE={ARR_SIZE:,}, cpus={mp.cpu_count()}\n")

    # --- baseline: sequential ---
    t0 = time.perf_counter()
    seq_results = [work_item(s) for s in seeds]
    seq_time = time.perf_counter() - t0
    print(f"sequential:                    {seq_time:6.2f} s")

    # --- TODO 1: Pool.map with default chunksize ---
    # Use mp.get_context("spawn").Pool — same safety reasoning as task 01.
    # Time it. Compare against sequential. Speedup should be NEAR linear if
    # work_item is heavy enough; if work were trivial, you'd see slowdown
    # from pickling overhead.
    raise NotImplementedError("TODO 1: pool.map with default chunksize, time it")

    # --- TODO 2: Pool.map with chunksize=N_ITEMS // n_workers ---
    # Should be marginally faster since each worker grabs more items per
    # round-trip. The improvement is tiny here (work_item is heavy), but on
    # short jobs it can be 10x.

    # --- TODO 3: try n_workers in [1, 2, 4, 8, 16] and print speedup table ---
    # Observe where it plateaus — that's your effective core count.

    # Sanity-check: results should match sequential
    # assert all(abs(a - b) < 1e-6 for a, b in zip(seq_results, parallel_results))


if __name__ == "__main__":
    main()
