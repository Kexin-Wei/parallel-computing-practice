"""Task 04 — ThreadPoolExecutor for I/O-bound parallelism.

CONCEPT
-------
The GIL is released during I/O syscalls. So when threads are mostly *waiting*
(network, disk, sleep), they don't fight for the GIL — they wait in parallel.
This is the canonical use case for `concurrent.futures.ThreadPoolExecutor`.

We simulate I/O with `time.sleep(1)` (which actually releases the GIL —
blocking syscalls always do) and demonstrate that 10 threads sleep in ~1
second, not 10. Then there's an optional TODO to swap in real HTTP requests.

WHAT YOU SHOULD OBSERVE
-----------------------
- Sequential: ~10 s (10 sleeps × 1 s).
- ThreadPoolExecutor with N workers: ~ceil(10/N) s.
- ProcessPoolExecutor would also work but pays process-startup cost (~100 ms
  each) for no gain — threads are the right tool here.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

N_ITEMS = 10
SLEEP_SECONDS = 1.0


def fake_io(item_id: int) -> int:
    """Simulate a slow I/O call. `time.sleep` releases the GIL."""
    time.sleep(SLEEP_SECONDS)
    return item_id * item_id


def main() -> None:
    items = list(range(N_ITEMS))
    print(f"N_ITEMS={N_ITEMS}, SLEEP_SECONDS={SLEEP_SECONDS}\n")

    # Sequential baseline
    t0 = time.perf_counter()
    seq = [fake_io(x) for x in items]
    seq_t = time.perf_counter() - t0
    print(f"sequential:              {seq_t:5.2f} s")

    # --- TODO 1: ThreadPoolExecutor with max_workers=N_ITEMS ---
    # Hint:
    #   with ThreadPoolExecutor(max_workers=N_ITEMS) as ex:
    #       results = list(ex.map(fake_io, items))
    # Expected: ~SLEEP_SECONDS, regardless of N_ITEMS (one big parallel sleep).
    raise NotImplementedError("TODO 1: parallel via ThreadPoolExecutor, time it")

    # --- TODO 2: sweep max_workers in [1, 2, 5, 10] ---
    # Plot/print: time vs workers. Should be ceil(N_ITEMS / workers) * SLEEP_SECONDS.

    # --- TODO 3 (optional): replace fake_io with real HTTP ---
    # import requests
    # def real_io(url): return requests.get(url, timeout=10).status_code
    # urls = ["https://httpbin.org/delay/1"] * N_ITEMS
    # Same lesson, real I/O.


if __name__ == "__main__":
    main()
