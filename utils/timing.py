"""Tiny timing context manager — prints wall-clock duration of a block.

Usage:
    from utils.timing import timed
    with timed("training step"):
        do_work()
    # → "[timed] training step: 1.234 s"
"""
import time
from contextlib import contextmanager


@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        print(f"[timed] {label}: {dt:.3f} s")
