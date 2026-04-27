"""Task 05 — Producer–consumer with mp.Queue.

CONCEPT
-------
Many ML pipelines look like: "generate data faster than you can process it"
or "process data faster than you can generate it." The classic decoupling is
a queue: producers `put()` items, consumers `get()` them. The queue's
`maxsize` provides BACKPRESSURE — when full, producers block on `put()`,
preventing unbounded memory growth.

This is exactly what `DataLoader(num_workers=N)` does internally — workers
produce batches into a queue, the main loop consumes them. Building it by
hand teaches you what to look at when DataLoader misbehaves.

WHAT YOU SHOULD OBSERVE
-----------------------
- Producer rate vs consumer rate determines who waits.
- A small `maxsize` keeps RAM bounded but creates contention.
- The "sentinel" pattern (None on the queue) cleanly tells consumers to
  exit — without it, consumers would block forever on `get()`.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Optional

import numpy as np


N_ITEMS = 50
ITEM_SIZE = 1024 * 1024  # ~8 MB float64 array per item
N_CONSUMERS = 3
QUEUE_MAXSIZE = 4  # backpressure: producer blocks when this full


def producer(q: "mp.Queue", n_items: int) -> None:
    """Generate `n_items` arrays and put them on the queue.

    Sends N_CONSUMERS sentinels (None) at the end so each consumer can exit.
    """
    print(f"[producer pid={os.getpid()}] starting", flush=True)
    for i in range(n_items):
        arr = np.random.standard_normal(ITEM_SIZE)
        q.put((i, arr))
        print(f"[producer] put item {i} (qsize≈{q.qsize()})", flush=True)
    # Sentinel per consumer so each one wakes up and exits cleanly
    for _ in range(N_CONSUMERS):
        q.put(None)
    print(f"[producer pid={os.getpid()}] done", flush=True)


def consumer(q: "mp.Queue", consumer_id: int) -> None:
    """Pull items off the queue and 'process' them until None is received.

    TODO 1: implement the consumer loop.

    Requirements:
      - Loop calling q.get(); break when item is None
      - For each item (idx, arr): "process" by computing arr.mean(), arr.std()
      - Print [consumer C{consumer_id}] processed idx={idx} mean={...:.3f}
      - Sleep 0.1s per item to simulate CPU work
    """
    raise NotImplementedError("TODO 1: implement consumer loop with sentinel handling")


def main() -> None:
    ctx = mp.get_context("spawn")
    q: "mp.Queue" = ctx.Queue(maxsize=QUEUE_MAXSIZE)

    print(f"N_ITEMS={N_ITEMS}, N_CONSUMERS={N_CONSUMERS}, QUEUE_MAXSIZE={QUEUE_MAXSIZE}")

    t0 = time.perf_counter()

    # Spawn producer + N consumers
    prod = ctx.Process(target=producer, args=(q, N_ITEMS))
    consumers = [
        ctx.Process(target=consumer, args=(q, i)) for i in range(N_CONSUMERS)
    ]

    prod.start()
    for c in consumers:
        c.start()

    prod.join()
    for c in consumers:
        c.join()

    print(f"\ntotal time: {time.perf_counter() - t0:.2f} s")

    # --- TODO 2: try QUEUE_MAXSIZE in [1, 4, 16, 1024] ---
    # Observe how producer/consumer prints interleave. Small maxsize:
    # producer often blocks. Large maxsize: producer runs ahead, RAM grows.

    # --- TODO 3: kill ONE consumer mid-run (drop N_CONSUMERS sentinel sends to N-1) ---
    # The remaining consumer count won't match the sentinels — one consumer
    # gets stuck on q.get() forever. This is a classic deadlock; the fix is
    # to send EXACTLY N_CONSUMERS sentinels (or use a Queue with a "done" flag).


if __name__ == "__main__":
    main()
