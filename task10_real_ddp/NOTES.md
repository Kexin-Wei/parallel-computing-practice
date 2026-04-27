# Task 10 — Real DDP

## Launch

```bash
torchrun --standalone --nproc_per_node=2 task.py
```

`torchrun --nproc_per_node=2` spawns 2 processes on this node, sets RANK,
WORLD_SIZE, MASTER_ADDR, MASTER_PORT for each. `--standalone` means
single-node (no rendezvous server).

For multi-node, you'd add `--nnodes`, `--node_rank`, `--rdzv_endpoint`.

## What you should observe

```
world_size=2, device=cuda:0, backend=nccl
epoch 0: loss=2.3015
epoch 1: loss=2.2738
epoch 2: loss=2.2401
...
saved toy_ckpt.pt
```

Only rank 0 prints. The loss decreases (slowly — the data is random,
nothing to learn well).

## How DDP actually syncs gradients

`DDP(model)` registers a hook on every parameter. When `loss.backward()`
fires:
1. Each rank computes its local gradient on its batch shard.
2. The DDP hook triggers `all_reduce(grad, op=AVG)` for each gradient
   tensor as soon as it's ready (overlap with backward computation).
3. By the time backward finishes, every rank has the averaged gradient.
4. `optimizer.step()` applies the same update on every rank → models
   stay identical across ranks.

Step 2 is asynchronous and buckets gradients to amortize NCCL launch cost.
Tune via `bucket_cap_mb` (default 25 MB). Bigger buckets = less overhead
but later sync.

## Why DistributedSampler

Without it, every rank would see EVERY batch — same data, redundant work.
DistributedSampler shards: rank 0 gets indices [0, 2, 4, …], rank 1 gets
[1, 3, 5, …]. Each rank's epoch is `total_samples / world_size` long.

`sampler.set_epoch(epoch)` is critical — it reseeds the shuffle so each
epoch sees a different shuffle. Without it, all epochs use the same shuffle
seed and you never see your data in different orders.

## Save / load checkpoints

Save **only on rank 0** to avoid N processes writing to the same file.
Save `model.module.state_dict()`, NOT `model.state_dict()` — DDP wraps the
real model under `.module`, so the wrapped state_dict has extra "module."
prefixes that confuse single-GPU loaders.

```python
if rank == 0:
    torch.save(model.module.state_dict(), "ckpt.pt")
dist.barrier()  # all ranks wait for rank 0 to finish writing
```

## Common pitfalls

1. **Forgetting `set_epoch`.** Same shuffle every epoch. Subtle bug —
   training works but worse than expected.
2. **`shuffle=True` and `sampler=` together.** DataLoader rejects this.
   With DDP, use only sampler.
3. **`device_ids=` mismatch.** On rank 1 you must use `device_ids=[1]`,
   not `[0]`. Otherwise both ranks pile on GPU 0.
4. **`save` on every rank.** N processes overwrite the same file → corrupt
   checkpoint. Always gate saves with `if rank == 0`.
5. **Forgetting `barrier()` after rank-0 save.** Other ranks may proceed
   to the next epoch before rank 0's save completes. Usually harmless
   but can race with shutdown.
6. **`BatchNorm` syncing.** Plain `BatchNorm` computes stats per rank's
   shard, leading to inconsistent stats. Use
   `nn.SyncBatchNorm.convert_sync_batchnorm(model)` before wrapping in DDP.
7. **`find_unused_parameters=True` slowdown.** Only use if your model has
   conditional branches that skip params; it adds an all_reduce step.

## Things to try

- Run with `--nproc_per_node=1` and compare wall-clock vs `=2`. Should
  be ~2× faster on 2 GPUs (data-parallel ideal).
- Add `nn.SyncBatchNorm.convert_sync_batchnorm(model)` and put a BN layer
  in the MLP. Compare stats with/without conversion.
- Replace ToyDataset with a real one (CIFAR-10 via torchvision). Same
  DDP code; only the data changes.

## Beyond DDP

- **FSDP** (Fully Sharded Data Parallel): shards parameters across ranks
  too. For models that don't fit in one GPU's memory.
- **Tensor Parallel** (Megatron-style): splits one matmul across GPUs.
  For very large models.
- **Pipeline Parallel**: splits the model depth-wise. Each rank holds one
  layer block.

DDP is the simplest and most common; the others compose with it.
