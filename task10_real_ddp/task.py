"""Task 10 — Real DDP: train a tiny model on multiple GPUs with DDP.

CONCEPT
-------
Build on task 09: now wrap an actual model in `DistributedDataParallel`,
shard the data with `DistributedSampler`, and run training. This is the
shape of every multi-GPU PyTorch training script in production.

Recipe:
  1. `init_process_group` (per rank)
  2. Build dataset + `DistributedSampler` so each rank sees a disjoint
     shard of the batches.
  3. Build model, move to `cuda:rank`, wrap in `DDP(model, device_ids=[rank])`.
  4. Train as normal — DDP intercepts `backward()` and runs all_reduce on
     each gradient tensor automatically.
  5. Only rank 0 saves checkpoints / logs.

LAUNCH
------
Recommended way:
    torchrun --standalone --nproc_per_node=2 task.py

`torchrun` sets RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT for you and
launches the processes. It's the modern replacement for `python -m
torch.distributed.launch`.

Alternative (no torchrun): use `tmp.spawn` like task 09 — see solution.py.

REQUIREMENTS
------------
- 2 GPUs (or set `--nproc_per_node=1` to verify the code on 1 GPU).
- If no GPU: change `device = torch.device("cpu")` and `backend="gloo"` in
  `setup()`.

WHAT YOU SHOULD OBSERVE
-----------------------
- Each rank trains on its shard of the data.
- Loss decreases across epochs (the model is tiny — fits MNIST-ish input).
- Only rank 0 prints the per-epoch loss and saves the checkpoint.
- Wall-clock time should be roughly half the single-GPU time (with 2 GPUs).
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


# --- A tiny synthetic classification dataset ---


class ToyDataset(Dataset):
    def __init__(self, n: int = 4096, dim: int = 128, classes: int = 10) -> None:
        torch.manual_seed(0)
        self.x = torch.randn(n, dim)
        self.y = torch.randint(0, classes, (n,))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class ToyMLP(nn.Module):
    def __init__(self, dim: int = 128, hidden: int = 256, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --- DDP setup boilerplate ---


def setup_from_env() -> tuple[int, int]:
    """torchrun sets RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT in env.

    Just init_process_group and read rank/world_size back out.
    """
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def cleanup() -> None:
    dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


# --- Training loop ---


def train(rank: int, world_size: int) -> None:
    """TODO 1: implement the DDP training loop.

    Required steps (see solution.py if stuck):
      1. Choose device:
            device = torch.device(f"cuda:{rank}") if cuda else torch.device("cpu")
            torch.cuda.set_device(rank)  # if cuda
      2. Build ToyDataset + DistributedSampler(num_replicas=world_size, rank=rank)
      3. Build DataLoader with sampler= (NOT shuffle=True; sampler handles that)
      4. Build ToyMLP, move to device, wrap in DDP:
            model = DDP(model.to(device), device_ids=[rank] if cuda else None)
      5. Adam optimizer
      6. For each of N_EPOCHS:
         a. sampler.set_epoch(epoch)   ← important! reshuffles per epoch
         b. for x, y in loader:
                forward → loss → backward → step → zero_grad
         c. on rank 0: print epoch, loss
      7. on rank 0: torch.save(model.module.state_dict(), "ckpt.pt")
         (model.module — DDP wraps the real module under .module)
    """
    raise NotImplementedError("TODO 1: implement DDP training loop — see docstring + solution")


def main() -> None:
    rank, world_size = setup_from_env()
    try:
        train(rank, world_size)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
