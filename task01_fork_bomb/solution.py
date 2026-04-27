"""Reference solution for task 01 — fork bomb."""
from __future__ import annotations

import multiprocessing as mp
import os
import time

print(f"[top-level] pid={os.getpid()} __name__={__name__}")


def worker_target(label: str) -> None:
    print(f"[worker {label} pid={os.getpid()}] __name__={__name__}", flush=True)
    time.sleep(1)
    print(f"[worker {label} pid={os.getpid()}] done", flush=True)


def safe_run() -> None:
    print(f"[parent pid={os.getpid()}] spawning 3 workers via mp.Process(spawn)")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker_target, args=(f"W{i}",)) for i in range(3)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print(f"[parent pid={os.getpid()}] all workers joined, exitcodes={[p.exitcode for p in procs]}")


if __name__ == "__main__":
    safe_run()
