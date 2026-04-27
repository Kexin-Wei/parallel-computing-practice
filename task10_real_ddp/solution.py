"""Reference solution for task 10 — real DDP.

Launch with:
    torchrun --standalone --nproc_per_node=2 solution.py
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


N_EPOCHS = 5
BATCH_SIZE = 64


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


def setup_from_env() -> tuple[int, int]:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size()


def cleanup() -> None:
    dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


def train(rank: int, world_size: int) -> None:
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{rank}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(rank)

    if is_main(rank):
        print(f"world_size={world_size}, device={device}, backend={dist.get_backend()}")

    ds = ToyDataset()
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)

    model = ToyMLP().to(device)
    model = DDP(model, device_ids=[rank] if use_cuda else None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(N_EPOCHS):
        sampler.set_epoch(epoch)  # reshuffle deterministically per epoch
        running_loss = 0.0
        n_batches = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()  # DDP triggers all_reduce on grads here
            opt.step()
            running_loss += loss.item()
            n_batches += 1

        if is_main(rank):
            print(f"epoch {epoch}: loss={running_loss / n_batches:.4f}")

    if is_main(rank):
        # `model.module` is the underlying ToyMLP — DDP wraps it.
        torch.save(model.module.state_dict(), "toy_ckpt.pt")
        print("saved toy_ckpt.pt")


def main() -> None:
    rank, world_size = setup_from_env()
    try:
        train(rank, world_size)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
