# parallel-practice

A self-paced curriculum for learning parallel/concurrent computing in Python,
with an ML-research bias. Each task is a small standalone exercise: read the
docstring at the top of `task.py`, fill in the TODOs, run it, observe the
behavior, then compare against `solution.py`.

## Why this exists

Most parallel-computing bugs in ML pipelines fall into a small number of
categories — fork-bomb recursion, GIL-bound "parallel" code that's actually
serial, race conditions on shared state, deadlocked queues, mistuned DataLoader
workers, and incorrect gradient sync. You'll meet each one here, in isolation,
where the failure mode is visible and survivable. Far better than discovering
them at 3 a.m. on a multi-GPU job.

## The curriculum

| # | Folder | Concept |
|---|---|---|
| 1 | `task01_fork_bomb` | Why `mp.Process(spawn)` is safe and `subprocess.Popen([__file__])` isn't |
| 2 | `task02_gil_demo` | Threads on pure Python (GIL-bound) vs threads on NumPy ops (GIL-released) |
| 3 | `task03_mp_pool` | `mp.Pool.map` for embarrassingly parallel work; pickling cost |
| 4 | `task04_thread_pool` | `concurrent.futures.ThreadPoolExecutor` for I/O-bound parallelism |
| 5 | `task05_producer_consumer` | `mp.Queue` with backpressure; producer/consumer rate matching |
| 6 | `task06_race_lock` | Race conditions on shared state; `mp.Lock` and atomicity |
| 7 | `task07_dataloader_workers` | `DataLoader(num_workers=N)` and the GPU-idle perf knob |
| 8 | `task08_asyncio` | `asyncio.gather` for concurrent I/O — cooperative, not parallel |
| 9 | `task09_distributed_allreduce` | `torch.distributed.all_reduce` from first principles |
| 10 | `task10_real_ddp` | Production multi-GPU training with `DistributedDataParallel` |

Tasks 1–8 are CPU-only and run on any machine. Tasks 7, 9, 10 need PyTorch;
9 and 10 need ≥2 GPUs.

## Setup

```bash
cd ~/Repos/parallel-practice
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # numpy, requests, torch, torchvision
```

Python 3.10+ recommended (uses `int | None` syntax and modern `concurrent.futures`).

## How to use each task

1. `cd taskNN_<name>`
2. Read the docstring at the top of `task.py` — explains the concept and the
   observation you should make.
3. Run the starter — it has TODOs but should at least execute (print "TODO:
   implement X").
4. Implement the TODOs.
5. Run again, **observe the output and time it** — every task prints something
   you should think about.
6. Open `solution.py` only after you have your own attempt. Compare.

For tasks that spawn many processes (1, 3, 5, 6), **always run the watcher
in a second terminal first**:

```bash
python utils/watcher.py --pattern python --threshold 50
```

The watcher kills runaway processes if your count exceeds the threshold —
your safety net for fork-bomb-class bugs. (Threshold 50 is generous; the
intended max is ~20 across all tasks.)

## Decision tree: which package should I reach for?

| Workload | Tool | Why |
|---|---|---|
| Pure-Python CPU-bound | `multiprocessing` | GIL forbids real threading speedup |
| NumPy/PyTorch CPU-bound | `threading` *or* `multiprocessing` | NumPy releases GIL during heavy ops |
| Network/disk I/O | `threading` or `asyncio` | Threads wait in parallel; asyncio is single-thread cooperative |
| Single-machine multi-GPU | `torch.distributed` (DDP) | NCCL all_reduce |
| Multi-node training | `torch.distributed` + `torchrun` / SLURM | Same DDP, larger world |
| Big-data preprocessing | `Dask` or `Ray` | Out-of-memory + cluster scheduling |

## The GIL in one paragraph

CPython's interpreter holds a single global lock (the GIL); only one thread
executes Python bytecode at a time. So `threading` does **not** speed up pure
Python CPU-bound code. It *does* help when threads spend time in:
(a) I/O syscalls (the OS releases the GIL while the thread blocks),
(b) C extensions that explicitly release the GIL (NumPy, PyTorch tensor ops,
Pillow image decoding). For pure-Python CPU work, use `multiprocessing` —
each process has its own GIL. Python 3.13 has an experimental no-GIL build
(PEP 703) that may change this story over the next few releases.

## fork vs spawn vs forkserver

`multiprocessing` has three start methods:

- **fork** (Linux default until 3.14): `os.fork()` — child inherits all parent
  state including memory and open file descriptors. Fast, but **CUDA forbids
  forking after CUDA init** (the inherited context is broken). Also dangerous
  with multithreading: the child only inherits one thread, locks held by other
  threads are now permanently held.
- **spawn** (Windows/macOS default, Linux from 3.14): launches a fresh Python
  interpreter and re-imports the module. Slower (~100–500 ms startup) but
  safe with CUDA, multithreading, and `if __name__ == "__main__"` guards.
- **forkserver**: a hybrid — fork from a clean server process. Rarely needed.

**For ML code, always use `spawn`.** Set it explicitly with
`mp.set_start_method("spawn")` or use `mp.get_context("spawn")` per-call.

## Safety: the kill-switch pattern

Every task that spawns processes can in principle bug-out into a fork bomb.
The kill-switch pattern is:

1. Open a watcher in a separate terminal (kills processes above a threshold).
2. Set a process budget in the task itself — e.g. `MAX_WORKERS = 4`.
3. Use `mp.get_context("spawn")` so children don't re-execute `__main__`.
4. Log child PIDs from the parent so you can `kill -9` them manually if
   things go wrong before the watcher fires.

`utils/watcher.py` implements (1). Tasks demonstrate (2)–(4).

## Further reading

- [Python `multiprocessing` programming guidelines](https://docs.python.org/3/library/multiprocessing.html#programming-guidelines)
- [PEP 703 — Making the GIL optional](https://peps.python.org/pep-0703/)
- [PyTorch DDP tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [Real Python — Speed Up Your Python with Concurrency](https://realpython.com/python-concurrency/)
