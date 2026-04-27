# Task 07 — DataLoader workers

## What you should observe

```
  workers   time  speedup
        0   4.20    1.00x
        1   4.31    0.97x   ← marginal; one worker means one extra IPC hop
        2   2.18    1.93x
        4   1.13    3.72x
        8   0.69    6.09x   ← plateau approaching
```

The exact ratio depends on your CPU. The shape: linear-ish until the GPU
step becomes the bottleneck (here, `0.005s × n_batches = 0.06s` is the
floor — you can never go below that).

## How DataLoader workers actually work

1. Main process holds a Queue of `prefetch_factor × num_workers` slots.
2. Each worker is an `mp.Process` that pulls indices off a shared queue,
   calls `dataset[idx]`, and pushes the result back.
3. The main process consumes batches from the queue and feeds them to the
   model. While the GPU runs `forward + backward + step`, workers
   prefetch the NEXT batch.

The key insight: **GPU work and dataloader work overlap** when
`num_workers > 0`. With `num_workers=0`, the main thread serializes them.

## Tuning rules of thumb

- Start with `num_workers = min(8, cpu_count // n_visible_gpus)`.
- If your dataset is fast (small in-memory tensors), `num_workers=0` may
  win — IPC pickling cost dominates.
- If your dataset is slow (image decode, augmentation pipeline), bump
  `num_workers` until you stop seeing GPU idle (`nvidia-smi` shows
  utilization stuck < 90%).
- Use `persistent_workers=True` if you do many short epochs (workers
  outlive the epoch boundary).
- `pin_memory=True` only helps if you `.cuda(non_blocking=True)` later.

## Common pitfalls

1. **Forgetting to copy NumPy arrays in `__getitem__`.** Workers fork
   shared memory (Linux default) — modifying it without copying corrupts
   other workers' state. With spawn this isn't an issue.
2. **Random seed collisions.** All workers fork with the same RNG state
   → identical "random" augmentations. Use `worker_init_fn` to reseed:
   ```python
   def worker_init_fn(worker_id):
       seed = torch.initial_seed() % 2**32
       np.random.seed(seed + worker_id)
   ```
3. **Pickling lambdas.** `Dataset.__getitem__` must reach only picklable
   things — no closures over module-level lambdas.
4. **Hanging workers on Windows.** Always wrap entrypoints in
   `if __name__ == "__main__":` (spawn requirement).

## Things to try

- Drop `time.sleep(0.02)` in the dataset to simulate fast data. With fast
  data, num_workers=0 may beat num_workers=8.
- Set `prefetch_factor=4` (default 2). Marginal speedup with high RAM cost.
- Compare with PyTorch DataPipes / `torchdata` — newer API with composable
  iterators.
