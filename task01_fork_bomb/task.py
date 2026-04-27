"""Task 01 — Fork bomb (safely): why mp.Process(spawn) > subprocess.Popen([__file__])

CONCEPT
-------
A common pattern for cross-GPU parallel training is "spawn one subprocess per
GPU." If you implement that as `subprocess.Popen([sys.executable, __file__, ...])`
WITHOUT a way for the child to know it is a child, the child re-runs `__main__`
and spawns its own children — recursion → fork bomb → OOM-killer eats the box.

This task makes you feel the bug, then fix it structurally.

WHAT YOU SHOULD OBSERVE
-----------------------
1. Run the unsafe demo (with depth cap). You'll see "level 0 spawning 2 children",
   "level 1 spawning 2 children", etc. — the recursion is real but capped here
   by a MAX_DEPTH guard. In production code there is no such cap.

2. Implement the safe version (TODO 1) using `mp.get_context("spawn").Process`.
   Run it. Observe that the worker function runs ONCE, no recursion.

3. Inspect why: print `__name__` from a top-level statement in this file. The
   parent sees `__main__`; the spawned child sees `__mp_main__`. The
   `if __name__ == "__main__":` guard naturally blocks the child from running
   parent code. Recursion is impossible by language semantics.

SAFETY
------
Always run `python utils/watcher.py --pattern task01_fork_bomb --threshold 30`
in another terminal before running this. The unsafe demo's depth cap should
prevent runaway, but accidents happen — the watcher is your seatbelt.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import time

# Print __name__ at top-level so we can SEE that the spawned child runs as
# `__mp_main__`, not `__main__`. This is the whole safety property.
print(f"[top-level] pid={os.getpid()} __name__={__name__}")


# ----------------------- DANGEROUS pattern (capped) -----------------------

MAX_DEPTH = 3  # without this, the recursion is unbounded


def unsafe_run(level: int) -> None:
    """Mimics the bug from the original Diffusion-TS train.py.

    Each level spawns 2 children via `subprocess.Popen([__file__, --depth N])`.
    The children re-execute __main__ and spawn 2 more — exponential blow-up.
    The `--depth` flag here is a manual handbrake; in the real bug, the
    children had no such signal so the recursion was unbounded.
    """
    print(f"[unsafe level={level} pid={os.getpid()}] starting", flush=True)
    if level >= MAX_DEPTH:
        print(f"[unsafe level={level}] MAX_DEPTH reached, stopping recursion")
        return
    children = []
    for i in range(2):
        p = subprocess.Popen(
            [sys.executable, __file__, "--unsafe-depth", str(level + 1)]
        )
        children.append(p)
    for p in children:
        p.wait()


# ----------------------- SAFE pattern (mp.Process spawn) ------------------


def worker_target(label: str) -> None:
    """The work each child should actually do.

    Note: this function is `print + sleep`, not recursion. Run by the safe
    version, this fires exactly once per child. Run via the unsafe pattern,
    well… don't.
    """
    print(f"[worker {label} pid={os.getpid()}] doing work, __name__={__name__}", flush=True)
    time.sleep(1)
    print(f"[worker {label} pid={os.getpid()}] done", flush=True)


def safe_run() -> None:
    """TODO 1: spawn 3 worker processes using mp.Process with the spawn context.

    Requirements:
      - Use `mp.get_context("spawn")`, NOT the default context
      - Pass `worker_target` as the target with a unique label arg
      - Start all children, then join them all
      - Print parent PID before spawning so you can compare against worker PIDs

    Hint: see Diffusion-TS/scripts/train.py:run_parallel for the same pattern.
    """
    raise NotImplementedError("TODO 1: implement safe_run with mp.Process(spawn)")


# ----------------------- entry point --------------------------------------


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--unsafe-depth":
        unsafe_run(int(sys.argv[2]))
        sys.exit(0)

    print("\n=== Step A: unsafe pattern (capped at MAX_DEPTH) ===")
    unsafe_run(level=0)

    print("\n=== Step B: safe pattern (mp.Process spawn) ===")
    safe_run()
