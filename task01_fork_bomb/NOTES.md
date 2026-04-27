# Task 01 — Fork bomb

## What you should observe

Run `python task.py` and watch the top-level print:

```
[top-level] pid=12345 __name__=__main__       ← parent
[top-level] pid=12346 __name__=__main__       ← unsafe child (re-runs __main__!)
[top-level] pid=12347 __name__=__main__       ← unsafe grandchild — same!
...
```

That's the bug: every level says `__name__=__main__`. So if you had unguarded
recursion logic in `__main__`, every level would run it.

After implementing `safe_run`:

```
[top-level] pid=12345 __name__=__main__       ← parent
[top-level] pid=12348 __name__=__mp_main__    ← spawned child!
[worker W0 pid=12348] __name__=__mp_main__
```

The spawned child's `__name__` is `__mp_main__`, NOT `__main__`. So when the
child re-imports the module, the `if __name__ == "__main__":` guard is False
and the parent code does not re-execute. Recursion is impossible.

## Common pitfalls

1. **Forgetting `mp.get_context("spawn")`.** On Linux, the default context is
   `fork`. Fork inherits CUDA state, which CUDA forbids. Always be explicit.
2. **Passing unpicklable target.** `mp.Process` with spawn requires the target
   function to be picklable — a top-level function. Lambdas and nested
   functions break this.
3. **Forgetting to join.** If you don't call `p.join()`, the parent may exit
   before children, leaving zombies.
4. **Printing without flush.** Buffered output may be lost if a child crashes.
   Use `print(..., flush=True)` or set `sys.stdout = open(..., buffering=1)`.

## Why this is a real bug, not academic

This task reproduces a fix from `data-gen/Diffusion-TS/scripts/train.py`. The
original code used `subprocess.Popen([sys.executable, __file__, "--worker-gpu", N])`
and dispatched in `__main__` based on a CLI flag. The flag check was
*forgotten*. Result: each child re-ran `run_parallel()`, spawning 3 more
children per generation. The exponential blow-up filled RAM in seconds and
the kernel rebooted the machine. `mp.Process(spawn)` makes that bug
impossible by language semantics.

## Things to try

- Bump `MAX_DEPTH` to 4 or 5 (with the watcher running). Watch the process
  count climb. At depth 5: 1 + 2 + 4 + 8 + 16 + 32 = 63 processes. Imagine
  unbounded.
- Try `mp.get_context("fork")` instead of `"spawn"` and check if recursion
  would re-occur. (Hint: with fork, `__name__` is preserved as `__main__`
  in the child, so the parent's `__main__` block runs in the child too. Same
  fork-bomb risk as `subprocess.Popen([__file__])`.)
