"""Reference solution for task 09 — distributed all_reduce."""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as tmp


WORLD_SIZE = 2


def setup(rank: int, world_size: int, backend: str = "gloo") -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)


def cleanup() -> None:
    dist.destroy_process_group()


def run_worker(rank: int, world_size: int) -> None:
    setup(rank, world_size, backend="gloo")

    tensor = torch.tensor([1.0, 2.0, 3.0]) * (rank + 1)
    print(f"[rank {rank}] before all_reduce: {tensor.tolist()}")

    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f"[rank {rank}] after all_reduce (SUM): {tensor.tolist()}")

    # Demonstrate a few other ops
    t2 = torch.tensor([float(rank + 1)])
    dist.all_reduce(t2, op=dist.ReduceOp.MAX)
    print(f"[rank {rank}] all_reduce MAX of {[1.0, 2.0]} → {t2.item()}")

    cleanup()


def main() -> None:
    if not torch.distributed.is_available():
        print("torch.distributed not available, skipping")
        sys.exit(0)

    print(f"Spawning {WORLD_SIZE} processes for all_reduce demo")
    tmp.spawn(run_worker, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
