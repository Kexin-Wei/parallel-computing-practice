# Task 02 — GIL demo

## What you should observe

Sample output on a 4-core CPU with `N_WORKERS=4`:

```
Sequential baseline:
  pure_python x N (sequential)        4.123 s
  numpy x N (sequential)              0.412 s

ThreadPoolExecutor:
  pure_python x N (threads)           4.187 s   ← ~SAME (GIL bottleneck)
  numpy x N (threads)                 0.134 s   ← ~3x speedup (NumPy releases GIL)

ProcessPoolExecutor:
  pure_python x N (processes)         1.087 s   ← ~3.8x speedup (true parallel)

Speedup vs sequential:
  pure_python threads : 0.98x  (expect ~1x — GIL)
  numpy threads       : 3.07x
  pure_python procs   : 3.79x
```

## Why threads can be FASTER than processes for some workloads

You'd think processes always win since they sidestep the GIL. They don't,
because:
1. **IPC cost.** Process pools must pickle args / return values across the
   process boundary. Big arrays = expensive serialization.
2. **Process startup cost.** ~100–500 ms just to fork+import on a fresh worker.
3. **Memory.** Each process has a full Python interpreter copy.

Threads share memory and skip pickling. So for I/O-heavy or NumPy-heavy
workloads, threads often beat processes despite the GIL.

## When to reach for which

- **Threads** for: I/O-bound, NumPy/PyTorch CPU ops, anything that calls into
  C code that explicitly releases the GIL.
- **Processes** for: pure-Python CPU-bound, isolation requirements (one
  process crash shouldn't take down the others).
- **Async (task 08)** for: very-high-concurrency I/O (10k+ simultaneous
  connections) where thread startup cost matters.

## Things to try

- Bump `WORK_PER_WORKER` 10x. Does the speedup ratio change? (No — it's
  determined by GIL contention, not work size.)
- Try `pure_python_work` with `np.sum(np.arange(n)**2)` swapped in. Does
  threading suddenly help? (Yes — because the loop is now NumPy-internal.)
- Replace `ProcessPoolExecutor` with `multiprocessing.Pool`. Same result,
  different API.
