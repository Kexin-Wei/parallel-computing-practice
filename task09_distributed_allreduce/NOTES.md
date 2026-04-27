# Task 09 — torch.distributed all_reduce

## What you should observe

```
[rank 0] before all_reduce: [1.0, 2.0, 3.0]
[rank 1] before all_reduce: [2.0, 4.0, 6.0]
[rank 0] after all_reduce (SUM): [3.0, 6.0, 9.0]
[rank 1] after all_reduce (SUM): [3.0, 6.0, 9.0]
```

Both ranks end with the same summed tensor. That's collective communication.

## Backends

- **gloo**: CPU-friendly, works without GPUs. Slow but portable. Good for
  testing on a laptop.
- **nccl**: NVIDIA's collective comms. GPU-only. The right choice for
  production multi-GPU training; saturates NVLink/PCIe.
- **mpi**: legacy HPC; rarely used directly with PyTorch.

For real DDP, use `nccl` if you have GPUs.

## Collective ops worth knowing

| Op | What it does |
|---|---|
| `all_reduce(t, SUM)` | every rank ends with `sum(t_i for all i)` |
| `all_reduce(t, AVG)` | sum then divide by world_size — DDP gradient sync |
| `broadcast(t, src=0)` | rank 0's tensor copied to all ranks |
| `all_gather(out, t)` | concatenate all ranks' `t` into `out` |
| `reduce_scatter(...)` | sum then split across ranks (used in FSDP) |
| `barrier()` | all ranks wait until everyone arrives |

DDP uses `all_reduce(AVG)` on each gradient tensor after `backward()`.
That's the entire sync mechanism.

## What `init_process_group` does

It opens a TCP socket on `MASTER_ADDR:MASTER_PORT` and does a handshake —
each rank announces itself, learns the others' addresses, and sets up the
backend's communication primitives (NCCL ring, Gloo TCP rings, etc.).

`MASTER_ADDR` and `MASTER_PORT` are inherited from environment variables.
On a single machine: `127.0.0.1:29500` is fine. On multi-node, all nodes
must agree on the master, and that port must be open.

## Common pitfalls

1. **Address already in use.** Two `init_process_group` calls in the same
   minute on the same port → `Address already in use`. Pick a different
   port or wait for TIME_WAIT to expire (~60s).
2. **Mismatched world_size.** Rank 0 says `world_size=4`, rank 1 says 8 →
   hang in init.
3. **Forgetting `cleanup`.** Without `dist.destroy_process_group`, the
   process leaks the connection and the next run fails to bind.
4. **CUDA tensors with `gloo`.** `gloo` doesn't support CUDA tensors as
   well as NCCL. With NCCL, send only CUDA tensors. Mixing fails.

## Things to try

- Run on 4 ranks. The sum becomes `1*[1,2,3] + 2*[1,2,3] + 3*[1,2,3] +
  4*[1,2,3] = 10*[1,2,3] = [10, 20, 30]`.
- Replace `SUM` with `MAX`. Each rank should see `2*[1,2,3] = [2,4,6]`
  (the largest tensor).
- Use `dist.broadcast(tensor, src=0)` and watch rank 0's value propagate.
