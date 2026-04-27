"""Task 08 — asyncio.gather: cooperative concurrency for I/O.

CONCEPT
-------
asyncio is **not parallelism** — it's cooperative concurrency in a single
thread. Coroutines (`async def`) explicitly hand back control with `await`.
The event loop schedules them. While one coroutine is awaiting I/O, the
loop runs another.

Compared to threading:
- + Lower per-task overhead. 10,000 concurrent connections is easy with
    asyncio, hard with threads.
- + No race conditions on Python state — only one coroutine runs at a time.
    (You still need locks for state shared with another loop or thread.)
- − Single-threaded; CPU-bound work blocks everything.
- − Library code must be async-aware. `requests.get` blocks the loop;
    you must use `aiohttp`/`httpx` etc.

For ML researchers: asyncio is huge for ingestion pipelines that fan out
to APIs (LLM calls, dataset downloads, web scraping). Less useful for
training itself.

WHAT YOU SHOULD OBSERVE
-----------------------
- Sequential: ~N × delay seconds.
- `asyncio.gather`: ~delay seconds (all in flight at once).
- Semaphore-bounded: limits in-flight concurrency to avoid hammering the
  server / OS file-descriptor limits.
"""
from __future__ import annotations

import asyncio
import time

N_TASKS = 20
DELAY = 1.0


async def fake_io(task_id: int, delay: float = DELAY) -> int:
    """Coroutine: sleeps `delay` seconds, returns task_id^2.

    `asyncio.sleep` yields control back to the loop while waiting.
    Compare to `time.sleep` which would block the entire loop.
    """
    await asyncio.sleep(delay)
    return task_id * task_id


# --- TODO 1: sequential async (no concurrency) ---
async def run_sequential() -> list[int]:
    """`await` each task one after the other.

    Expected: ~N_TASKS * DELAY seconds. Even though we're using async,
    sequential `await` doesn't get any concurrency.
    """
    raise NotImplementedError("TODO 1: await each fake_io call sequentially")


# --- TODO 2: concurrent with asyncio.gather ---
async def run_gather() -> list[int]:
    """Launch all N_TASKS coroutines concurrently with `asyncio.gather`.

    Expected: ~DELAY seconds — they all sleep in parallel.

    Hint:
        coros = [fake_io(i) for i in range(N_TASKS)]
        return await asyncio.gather(*coros)
    """
    raise NotImplementedError("TODO 2: gather all coroutines concurrently")


# --- TODO 3: bounded concurrency with Semaphore ---
async def run_bounded(max_concurrent: int) -> list[int]:
    """Like gather but with at most `max_concurrent` in flight at once.

    Why this matters: in production, you can't fire 10,000 HTTP requests
    at once — the server will rate-limit you, your kernel will run out
    of fds. A Semaphore caps the in-flight count.

    Hint:
        sem = asyncio.Semaphore(max_concurrent)
        async def bounded(i):
            async with sem:
                return await fake_io(i)
        return await asyncio.gather(*(bounded(i) for i in range(N_TASKS)))
    """
    raise NotImplementedError("TODO 3: implement Semaphore-bounded gather")


def main() -> None:
    print(f"N_TASKS={N_TASKS}, DELAY={DELAY}\n")

    t0 = time.perf_counter()
    asyncio.run(run_sequential())
    print(f"sequential async :       {time.perf_counter() - t0:5.2f}s   (expect ~{N_TASKS*DELAY:.0f})")

    t0 = time.perf_counter()
    asyncio.run(run_gather())
    print(f"asyncio.gather   :       {time.perf_counter() - t0:5.2f}s   (expect ~{DELAY:.0f})")

    t0 = time.perf_counter()
    asyncio.run(run_bounded(max_concurrent=5))
    print(f"bounded(5)       :       {time.perf_counter() - t0:5.2f}s   (expect ~{N_TASKS//5 * DELAY:.0f})")


if __name__ == "__main__":
    main()
