"""Reference solution for task 05 — producer/consumer with mp.Queue."""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np


N_ITEMS = 50
ITEM_SIZE = 1024 * 1024
N_CONSUMERS = 3
QUEUE_MAXSIZE = 4


def producer(q: "mp.Queue", n_items: int) -> None:
    print(f"[producer pid={os.getpid()}] starting", flush=True)
    for i in range(n_items):
        arr = np.random.standard_normal(ITEM_SIZE)
        q.put((i, arr))
    for _ in range(N_CONSUMERS):
        q.put(None)
    print(f"[producer pid={os.getpid()}] done", flush=True)


def consumer(q: "mp.Queue", consumer_id: int) -> None:
    print(f"[consumer C{consumer_id} pid={os.getpid()}] starting", flush=True)
    n_processed = 0
    while True:
        item = q.get()
        if item is None:
            break  # sentinel — done
        idx, arr = item
        time.sleep(0.1)  # simulate CPU work
        m, s = float(arr.mean()), float(arr.std())
        n_processed += 1
        print(
            f"[consumer C{consumer_id}] idx={idx:3d} mean={m:+.3f} std={s:.3f}",
            flush=True,
        )
    print(f"[consumer C{consumer_id}] done after {n_processed} items", flush=True)


def main() -> None:
    ctx = mp.get_context("spawn")
    q: "mp.Queue" = ctx.Queue(maxsize=QUEUE_MAXSIZE)

    print(f"N_ITEMS={N_ITEMS}, N_CONSUMERS={N_CONSUMERS}, QUEUE_MAXSIZE={QUEUE_MAXSIZE}")
    t0 = time.perf_counter()

    prod = ctx.Process(target=producer, args=(q, N_ITEMS))
    consumers = [ctx.Process(target=consumer, args=(q, i)) for i in range(N_CONSUMERS)]

    prod.start()
    for c in consumers:
        c.start()

    prod.join()
    for c in consumers:
        c.join()

    print(f"\ntotal time: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
