"""Task 06 — Race conditions and mp.Lock.

CONCEPT
-------
`x += 1` looks atomic. It isn't. Under the hood:
  1. Read x from memory
  2. Add 1
  3. Write back

If two processes do steps 1–3 simultaneously, both read the same value, both
write the same +1 result → one increment is LOST. Run this on a shared counter
incremented N×M times by N processes, expected M*N — but you'll see less.

The fix: a Lock that serializes the read-modify-write triplet. Acquire before,
release after.

WHAT YOU SHOULD OBSERVE
-----------------------
- Without lock: final counter < expected, missing increments grow with
  contention (more processes, fewer iterations per increment).
- With lock: final counter == expected, exactly. But slower — the lock
  serializes the critical section.
- Trade-off: locks defeat parallelism in the locked region. Keep critical
  sections SHORT.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

N_PROCESSES = 8
INCREMENTS_PER_PROCESS = 100_000


def increment_no_lock(counter: "mp.Value") -> None:
    """Each call increments counter INCREMENTS_PER_PROCESS times — UNSAFE."""
    for _ in range(INCREMENTS_PER_PROCESS):
        # `counter.value += 1` is NOT atomic — it's read, add, write.
        # Two processes can read the same value before either writes back.
        counter.value += 1


def increment_with_lock(counter: "mp.Value", lock: "mp.Lock") -> None:
    """TODO 1: implement the locked version.

    Wrap each `counter.value += 1` in `with lock:` so the read-modify-write
    triplet is atomic from another process's point of view.

    Bonus question: would `lock` outside the loop (one acquire for the whole
    INCREMENTS_PER_PROCESS) be correct? Yes — but then you've serialized
    the whole loop, defeating the parallelism. The PURPOSE of locking only
    the critical section is to keep the lock-held time short.
    """
    raise NotImplementedError("TODO 1: implement increment_with_lock using `with lock:`")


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
    pct_lost = 100 * lost / expected
    print(
        f"{label:>20s}  expected={expected:,}  got={got:,}  "
        f"lost={lost:,} ({pct_lost:5.2f}%)  time={dt:.2f}s"
    )


def main() -> None:
    print(f"N_PROCESSES={N_PROCESSES}, INCREMENTS_PER_PROCESS={INCREMENTS_PER_PROCESS:,}\n")
    run(increment_no_lock, "no_lock (UNSAFE)", with_lock=False)
    run(increment_with_lock, "with_lock", with_lock=True)


if __name__ == "__main__":
    main()
