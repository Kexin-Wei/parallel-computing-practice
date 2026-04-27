# Task 06 — Race condition + Lock

## What you should observe

```
N_PROCESSES=8, INCREMENTS_PER_PROCESS=100,000

   no_lock (UNSAFE)  expected=800,000  got=143,217  lost=656,783 (82.10%)  time=0.31s
          with_lock  expected=800,000  got=800,000  lost=0       ( 0.00%)  time=4.57s
```

The exact "lost" number is non-deterministic — it depends on scheduling.
But it WILL be substantial. Locks add 14× slowdown here because the entire
work is the critical section.

## Why `x += 1` isn't atomic

Bytecode for `counter.value += 1`:
```
LOAD_ATTR   value     ← read
LOAD_CONST  1
BINARY_ADD            ← compute
STORE_ATTR  value     ← write
```

Between LOAD_ATTR and STORE_ATTR, the OS can schedule another process which
reads the same old value. Both then write `old + 1`. One increment vanishes.

## Lock granularity

The `with lock:` is around the *critical section* — the code that touches
shared state. There are three coarseness levels:

1. **Per-iteration lock** (this task): correct, slow. Each iteration
   acquires/releases.
2. **Per-batch lock**: each process locks once, runs many iterations,
   releases. Faster but other processes wait for the whole batch.
3. **Lock-free atomic** (`multiprocessing.Value('i')` with hardware atomic
   add): in C++ you'd use `std::atomic`. In Python `mp.Value` does NOT
   provide atomic add — you must use a Lock.

For ML: gradient sync in DDP is essentially "atomic add across processes,
in C/CUDA, with NCCL" — task 09 unfolds this.

## Common pitfalls

1. **Forgotten release.** Without `with`, you must call `lock.release()`
   manually. If an exception fires inside the critical section, the lock
   stays held → deadlock. ALWAYS use `with lock:`.
2. **Deadlocks from lock ordering.** Two locks A and B; one process acquires
   A then B, another acquires B then A — they wait forever for each other.
   Convention: always acquire locks in the same order globally.
3. **Reentrancy.** A regular `Lock` deadlocks if the same process tries to
   acquire it twice. Use `RLock` (reentrant) if your code might recurse.
4. **`mp.Value` confusion.** `mp.Value('i', 0)` allocates ONE shared int
   in shared memory. The `'i'` is a struct format code (signed int). For
   floats use `'d'` (double).

## Things to try

- Drop `INCREMENTS_PER_PROCESS` to 100. Run no-lock version. The lost-fraction
  may be near zero — the OS happens to schedule serially when the work is
  tiny. The bug is still there; it just hides until you scale up. (This is
  why race conditions are notorious — they appear under load.)
- Use `RLock` instead of `Lock`. Same semantics here, but the `RLock` allows
  the same process to acquire multiple times.
- Try `Manager().Value` (lives in a manager server process) vs `mp.Value`
  (raw shared memory). Manager Values are pickled per access; orders of
  magnitude slower.
