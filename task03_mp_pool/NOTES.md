# Task 03 — mp.Pool.map

## What you should observe

```
sequential:                          12.34 s

pool 4 workers, chunksize=1:          3.45 s  (3.58x)
pool 4 workers, chunksize=50:         3.21 s  (3.84x)

Scaling sweep:
  workers   time  speedup
       1   12.40    0.99x
       2    6.31    1.96x
       4    3.21    3.84x
       8    2.78    4.43x
      16    2.91    4.24x   ← plateau, then slight regression
```

## The chunksize knob

For **heavy work** (this task), chunksize barely matters — pickling cost is
small relative to the work. For **light work** (e.g. `lambda x: x*2`),
chunksize=1 can be 100× slower than chunksize=1000 because each item costs
one pickle + one IPC round-trip.

Rule of thumb: `chunksize = max(1, len(items) // (4 * n_workers))`. The 4
factor gives the scheduler some slack for load balancing.

## Why the plateau and regression

- **Plateau at ~physical cores.** Beyond that, two workers fight for one
  core via the OS scheduler — no real parallelism gained.
- **Regression beyond cores.** Context-switching and L1/L2 cache thrash
  can make 16 workers slower than 8 on an 8-core machine.
- **NUMA effects** on big servers — if workers cross NUMA boundaries,
  RAM access slows. Use `numactl` to pin workers in production.

## Common pitfalls

1. **Forgetting `with mp.Pool(...) as pool:`.** Without `with`, you must call
   `pool.close()` and `pool.join()`. Otherwise the pool processes hang around.
2. **Pickling errors.** `work_item` must be a top-level function. Methods
   bound to objects, lambdas, and nested functions don't pickle (under
   spawn).
3. **Mutating module-level state in workers.** Doesn't propagate back to
   parent — every worker has its own memory. Use `Pool.imap` + return
   values, or `mp.Manager` for shared state.

## Things to try

- Lower `ARR_SIZE` to 1000 (very light work). Now run with default chunksize:
  pool may be SLOWER than sequential. Bump chunksize to 50: faster again.
- Replace `Pool` with `ProcessPoolExecutor` from `concurrent.futures`. Same
  performance, slightly cleaner API (`submit`, `as_completed`).
- Try `pool.imap_unordered` instead of `pool.map`. Returns results as soon
  as they're ready, not in submission order — useful when item runtime varies.
