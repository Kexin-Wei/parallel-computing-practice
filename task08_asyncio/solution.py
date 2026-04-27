"""Reference solution for task 08 — asyncio."""
from __future__ import annotations

import asyncio
import time

N_TASKS = 20
DELAY = 1.0


async def fake_io(task_id: int, delay: float = DELAY) -> int:
    await asyncio.sleep(delay)
    return task_id * task_id


async def run_sequential() -> list[int]:
    results = []
    for i in range(N_TASKS):
        results.append(await fake_io(i))
    return results


async def run_gather() -> list[int]:
    coros = [fake_io(i) for i in range(N_TASKS)]
    return await asyncio.gather(*coros)


async def run_bounded(max_concurrent: int) -> list[int]:
    sem = asyncio.Semaphore(max_concurrent)

    async def bounded(i: int) -> int:
        async with sem:
            return await fake_io(i)

    return await asyncio.gather(*(bounded(i) for i in range(N_TASKS)))


def main() -> None:
    print(f"N_TASKS={N_TASKS}, DELAY={DELAY}\n")

    t0 = time.perf_counter()
    asyncio.run(run_sequential())
    print(f"sequential async :       {time.perf_counter() - t0:5.2f}s")

    t0 = time.perf_counter()
    asyncio.run(run_gather())
    print(f"asyncio.gather   :       {time.perf_counter() - t0:5.2f}s")

    t0 = time.perf_counter()
    asyncio.run(run_bounded(max_concurrent=5))
    print(f"bounded(5)       :       {time.perf_counter() - t0:5.2f}s")


if __name__ == "__main__":
    main()
