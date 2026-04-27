"""Reference solution for task 06 — race condition + lock."""
from __future__ import annotations

import multiprocessing as mp
import time

N_PROCESSES = 8
INCREMENTS_PER_PROCESS = 100_000


def increment_no_lock(counter: "mp.Value") -> None:
    for _ in range(INCREMENTS_PER_PROCESS):
        counter.value += 1


def increment_with_lock(counter: "mp.Value", lock: "mp.Lock") -> None:
    for _ in range(INCREMENTS_PER_PROCESS):
        with lock:
            counter.value += 1


def run(target_fn, label: str, with_lock: bool) -> None:
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    lock = ctx.Lock() if with_lock else None
    expected = N_PROCESSES * INCREMENTS_PER_PROCESS

    args = (counter, lock) if with_lock else (counter,)
    procs = [ctx.Process(target=target_fn, args=args) for _ in range(N_PROCESSES)]

    t0 = time.perf_counter()
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    dt = time.perf_counter() - t0

    got = counter.value
    lost = expected - got
    pct = 100 * lost / expected
    print(
        f"{label:>20s}  expected={expected:,}  got={got:,}  "
        f"lost={lost:,} ({pct:5.2f}%)  time={dt:.2f}s"
    )


def main() -> None:
    print(f"N_PROCESSES={N_PROCESSES}, INCREMENTS_PER_PROCESS={INCREMENTS_PER_PROCESS:,}\n")
    run(increment_no_lock, "no_lock (UNSAFE)", with_lock=False)
    run(increment_with_lock, "with_lock", with_lock=True)


if __name__ == "__main__":
    main()
