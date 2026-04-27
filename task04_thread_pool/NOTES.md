# Task 04 — ThreadPoolExecutor

## What you should observe

```
sequential:                    10.01 s

Sweep max_workers:
  workers   time  expected
        1  10.01     10.0s
        2   5.01      5.0s
        5   2.01      2.0s
       10   1.00      1.0s
```

Linear scaling because all the time is spent inside `time.sleep`, which
releases the GIL — threads sleep in parallel, no GIL contention.

## Why this works (and task 02's pure-Python loop didn't)

`time.sleep(1.0)` doesn't execute Python bytecode for that second — it makes
a `nanosleep` syscall, the kernel parks the thread, and the GIL is released
during the wait. Same story for:
- `socket.recv` / `requests.get` / `urlopen`
- `open(...).read()` on disk-bound files
- `subprocess.Popen.wait`
- NumPy heavy ops (release GIL during the C computation)

Anything that lets the OS take over execution releases the GIL.

## Tuning

For real network I/O:
- **Up to ~50 threads**: usually fine, lightweight per-thread overhead.
- **50–500 threads**: works but you start hitting OS limits (open file
  descriptors, ephemeral ports).
- **>1000 concurrent**: switch to `asyncio` (task 08) — single thread,
  cooperative scheduling, far lower per-task overhead.

Don't naïvely set `max_workers=10000`. The bottleneck is usually the
remote server, not your client.

## When to prefer ProcessPoolExecutor

If `fake_io` did real CPU work after the I/O (e.g. parse JSON, compute hash),
processes might win — the post-I/O CPU work would otherwise be serialized
by the GIL. Profile both and measure.
