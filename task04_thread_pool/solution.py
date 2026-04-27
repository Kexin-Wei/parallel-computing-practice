"""Reference solution for task 04 — ThreadPoolExecutor."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

N_ITEMS = 10
SLEEP_SECONDS = 1.0


def fake_io(item_id: int) -> int:
    time.sleep(SLEEP_SECONDS)
    return item_id * item_id


def main() -> None:
    items = list(range(N_ITEMS))
    print(f"N_ITEMS={N_ITEMS}, SLEEP_SECONDS={SLEEP_SECONDS}\n")

    t0 = time.perf_counter()
    seq = [fake_io(x) for x in items]
    seq_t = time.perf_counter() - t0
    print(f"sequential:                    {seq_t:5.2f} s\n")

    print("Sweep max_workers (expect ~ceil(N/workers) * SLEEP):")
    print(f"  {'workers':>8s}  {'time':>5s}  {'expected':>9s}")
    for n in [1, 2, 5, 10]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(fake_io, items))
        t = time.perf_counter() - t0
        expected = (-(-N_ITEMS // n)) * SLEEP_SECONDS  # ceil
        print(f"  {n:>8d}  {t:5.2f}  {expected:>8.1f}s")
        assert results == seq


if __name__ == "__main__":
    main()
