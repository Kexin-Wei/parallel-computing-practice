# Task 08 — asyncio

## What you should observe

```
sequential async :       20.05s
asyncio.gather   :        1.01s
bounded(5)       :        4.02s
```

`gather` blasts all 20 in parallel; `bounded(5)` does 4 rounds of 5 each.

## Mental model

asyncio is a **single-threaded scheduler** for coroutines. The event loop:
1. Runs a coroutine until it hits `await`.
2. Pauses it, registers a callback for whatever it's waiting on (a timer,
   a socket-readable event, etc.).
3. Runs another coroutine.
4. When the awaited event fires, resumes the first coroutine.

Crucially: there is **no preemption**. A coroutine that doesn't `await`
holds the loop until it returns. This is why `time.sleep` (synchronous)
inside `async def` is a bug — it blocks the loop and serializes everything.

## When to use asyncio vs threading vs multiprocessing

| Workload | Best tool |
|---|---|
| 5–50 concurrent HTTP calls | threading (simpler, fewer changes) |
| 1000+ concurrent connections | asyncio (cheap per-task) |
| Pure-Python CPU work | multiprocessing |
| NumPy/PyTorch CPU work | threading or multiprocessing |
| Mixed I/O + heavy CPU | asyncio + `loop.run_in_executor` |

## The "async coloring" problem

In Python, async and sync code don't compose cleanly: a sync function can't
call an async one without `asyncio.run` (which can't be called from inside
another loop). And calling sync I/O from an async function silently blocks
the loop. Symptom: your "async pipeline" is mysteriously slow because one
function uses `requests.get` instead of `aiohttp.get`.

Rule: in async code, EVERY blocking call must be either:
- An async-aware library (aiohttp, asyncpg, anyio, …)
- Wrapped in `loop.run_in_executor(None, blocking_fn, *args)` to run on a
  thread pool

## Common pitfalls

1. **Forgetting `await`.** `fake_io(5)` returns a coroutine object; you
   must `await` it. A common bug: you forget, the coroutine warning
   fires, the result is `<coroutine object>`. Asyncio prints:
   `RuntimeWarning: coroutine '...' was never awaited`.
2. **`time.sleep` in async code.** Blocks the loop. Use `asyncio.sleep`.
3. **Mixing event loops.** `asyncio.run` creates a new loop each call;
   you can't have two simultaneously. In Jupyter, use `await coro()`
   directly (the kernel runs an outer loop).
4. **Unhandled exceptions in `gather`.** By default, `gather` cancels
   the others if one fails. Pass `return_exceptions=True` to get a list
   with exceptions in place of return values.

## Things to try

- Replace `asyncio.sleep` with `time.sleep` in `fake_io`. Now `gather`
  takes ~20s. Lesson: blocking calls in async code defeat the whole point.
- Install `aiohttp` and replace `fake_io` with real HTTP calls to
  `https://httpbin.org/delay/1`. Same shape, real I/O.
- Time `sequential` vs `gather` for `N_TASKS=1000`. asyncio handles 1000
  concurrent fine; threading would struggle.
