"""Task 09 — torch.distributed.all_reduce: DDP from first principles.

CONCEPT
-------
DistributedDataParallel (DDP) is "the same model on N GPUs, each fed a
DIFFERENT shard of the batch, with gradients summed across GPUs after the
backward pass." That sum is implemented by `dist.all_reduce`, an operation
provided by the NCCL/Gloo backends.

This task strips DDP down to the primitive: spawn N processes, each
initializes a `torch.distributed` process group, computes a local tensor,
calls `all_reduce` to sum across processes, prints the result. No model,
no DataLoader, just the core sync primitive.

REQUIREMENTS
------------
- 2+ GPUs (or run with `backend="gloo"` on CPU — slower but works on CPU-only
  machines).
- Run with `python task.py` — the script itself spawns the processes.

WHAT YOU SHOULD OBSERVE
-----------------------
Each rank starts with a tensor `[1, 2, 3] * (rank + 1)`:
  - rank 0: [1, 2, 3]
  - rank 1: [2, 4, 6]
After `all_reduce(SUM)`:
  - rank 0: [3, 6, 9]
  - rank 1: [3, 6, 9]
Same on every rank — that's the point.

This is exactly what DDP does to gradients: each rank computes its local
gradient on its batch shard, all_reduce sums across ranks, divide by world_size,
and the optimizer steps with the synced gradient.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as tmp


WORLD_SIZE = 2  # number of processes/ranks


def setup(rank: int, world_size: int, backend: str = "gloo") -> None:
    """Init the distributed process group. Each process calls this once."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)


def cleanup() -> None:
    dist.destroy_process_group()


def run_worker(rank: int, world_size: int) -> None:
    """Each rank: setup → local tensor → all_reduce → print → cleanup.

    TODO 1: implement this function.

    Steps:
      1. setup(rank, world_size, backend="gloo")     # use gloo for CPU compat
      2. tensor = torch.tensor([1.0, 2.0, 3.0]) * (rank + 1)
      3. print local tensor with rank prefix
      4. dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
      5. print summed tensor with rank prefix — should match across ranks
      6. cleanup()
    """
    raise NotImplementedError("TODO 1: implement run_worker — see docstring")


def main() -> None:
    if not torch.distributed.is_available():
        print("torch.distributed not available, skipping")
        sys.exit(0)

    print(f"Spawning {WORLD_SIZE} processes for all_reduce demo")
    # `torch.multiprocessing.spawn` is just `mp.spawn` with friendlier error
    # forwarding. Each child process gets `rank` as its first arg.
    tmp.spawn(run_worker, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
