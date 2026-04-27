"""Reference solution for task 07 — DataLoader workers."""
from __future__ import annotations

import time

import torch
from torch.utils.data import Dataset, DataLoader


class SlowDataset(Dataset):
    def __init__(self, n_items: int = 200, sleep: float = 0.02) -> None:
        self.n_items = n_items
        self.sleep = sleep

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int) -> torch.Tensor:
        time.sleep(self.sleep)
        return torch.randn(3, 64, 64)


def fake_gpu_step(batch: torch.Tensor) -> None:
    time.sleep(0.005)


def time_dataloader(num_workers: int, batch_size: int = 16, n_items: int = 200) -> float:
    ds = SlowDataset(n_items=n_items, sleep=0.02)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )
    t0 = time.perf_counter()
    for batch in loader:
        fake_gpu_step(batch)
    return time.perf_counter() - t0


def main() -> None:
    print("Comparing wall-clock time vs num_workers\n")
    base = None
    print(f"  {'workers':>8s}  {'time':>6s}  {'speedup':>8s}")
    for n in [0, 1, 2, 4, 8]:
        t = time_dataloader(num_workers=n)
        if base is None:
            base = t
        print(f"  {n:>8d}  {t:6.2f}  {base/t:>7.2f}x")


if __name__ == "__main__":
    main()
