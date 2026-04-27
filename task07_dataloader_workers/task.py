"""Task 07 — DataLoader workers: the most underused ML perf knob.

CONCEPT
-------
`torch.utils.data.DataLoader(num_workers=N)` spawns N worker processes that
prefetch batches in parallel. Default is `num_workers=0` (synchronous, in
the main process) — fine for tiny datasets, terrible for anything where the
Dataset's `__getitem__` does real work (image decoding, augmentation, disk
read).

You'll measure the GPU-idle time as a function of `num_workers`. The lesson:
on a fast GPU with slow data prep, num_workers=0 means your $30k of GPU is
idle 80% of the time.

WHAT YOU SHOULD OBSERVE
-----------------------
- num_workers=0: dataloader_time + gpu_time, sequential per batch.
- num_workers=2: dataloader runs in parallel; total ≈ max(dataloader, gpu).
- num_workers=8: same as 2 if the GPU is the bottleneck; faster if data
  prep dominates.
- Diminishing returns past ~physical cores (or past num_workers >
  prefetch_factor × n_consumed).
"""
from __future__ import annotations

import time

import torch
from torch.utils.data import Dataset, DataLoader


class SlowDataset(Dataset):
    """Synthetic dataset that sleeps to simulate slow disk read / decode."""

    def __init__(self, n_items: int = 200, sleep: float = 0.02) -> None:
        self.n_items = n_items
        self.sleep = sleep

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int) -> torch.Tensor:
        time.sleep(self.sleep)  # simulate I/O — releases the GIL
        return torch.randn(3, 64, 64)


def fake_gpu_step(batch: torch.Tensor) -> None:
    """Simulate a GPU step: ~5ms of work."""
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
    print("Comparing wall-clock time vs num_workers")
    print("(simulating slow data prep with time.sleep)\n")

    # --- TODO 1: sweep num_workers in [0, 1, 2, 4, 8] and time each ---
    # Print: workers, time, speedup vs num_workers=0
    # Expected shape: 0 is slowest, 1 marginal improvement, 2-4 big jump,
    # plateau past your CPU cores.
    raise NotImplementedError("TODO 1: sweep num_workers, time each, print speedup")

    # --- TODO 2: try persistent_workers=True vs False ---
    # When persistent_workers=False (default), workers are torn down at end
    # of each epoch and respawned for the next. Bad for short epochs.
    # Persistent workers stay alive across epochs.

    # --- TODO 3: try pin_memory=True ---
    # Tells DataLoader to put tensors in pinned (page-locked) memory, which
    # speeds up CPU→GPU transfer. Only matters when you actually have a GPU
    # and call `.cuda(non_blocking=True)`.


if __name__ == "__main__":
    main()
