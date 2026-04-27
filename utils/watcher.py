#!/usr/bin/env python3
"""Process-count kill-switch watcher.

Run in a SEPARATE terminal before launching any task that spawns processes.
Polls `pgrep -f <pattern>` once per second; if the count exceeds the threshold,
sends SIGKILL to all matching processes (excluding self) and exits.

This is your safety net for fork-bomb-class bugs. The intended cap is
generous (~50) because legitimate workloads rarely exceed ~10 processes;
once you cross 50, something is recursively spawning.

Usage:
    python utils/watcher.py --pattern python --threshold 50
    python utils/watcher.py --pattern 'task01_fork_bomb/task.py' --threshold 20
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def matching_pids(pattern: str) -> list[int]:
    """Return PIDs whose full command line matches `pattern`, excluding self."""
    out = subprocess.run(
        ["pgrep", "-f", pattern], capture_output=True, text=True
    )
    self_pid = os.getpid()
    return [
        int(line)
        for line in out.stdout.split()
        if line and int(line) != self_pid
    ]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", default="python", help="pgrep -f pattern")
    p.add_argument("--threshold", type=int, default=50)
    p.add_argument("--interval", type=float, default=1.0)
    args = p.parse_args()

    print(
        f"[watcher] watching pattern={args.pattern!r}, "
        f"threshold={args.threshold}, interval={args.interval}s"
    )
    print("[watcher] Ctrl+C to stop. Will SIGKILL all matches if count exceeds threshold.")

    try:
        while True:
            pids = matching_pids(args.pattern)
            n = len(pids)
            print(f"[watcher] procs: {n}")
            if n > args.threshold:
                print(
                    f"[watcher] !!! threshold {args.threshold} exceeded, "
                    f"killing {n} processes: {pids[:10]}{'...' if n > 10 else ''}"
                )
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                print("[watcher] kill complete, exiting.")
                return 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[watcher] stopped by user.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
