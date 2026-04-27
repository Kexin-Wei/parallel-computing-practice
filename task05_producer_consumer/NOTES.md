# Task 05 — Producer / consumer

## What you should observe

With 50 items, 3 consumers, queue maxsize=4:
- Producer runs ahead until queue fills, then blocks on `put()`.
- Consumers process ~roughly evenly (slight imbalance from scheduling).
- Total time ≈ `max(producer_time, n_items × consumer_time / n_consumers)`.

## The sentinel pattern

```python
# Producer:
for item in items:
    q.put(item)
for _ in range(n_consumers):
    q.put(None)        # one sentinel per consumer

# Consumer:
while True:
    item = q.get()
    if item is None:
        break
    process(item)
```

Why one sentinel **per consumer**, not one total: each consumer pulls exactly
one item per `get()`. If you put a single None, only one consumer sees it;
the others hang forever on `q.get()`. This is a classic deadlock.

## Backpressure

`Queue(maxsize=N)` is the most important knob. Trade-off:

- **Small maxsize (1–4)**: producer blocks often. Steady RAM. Good when
  items are large (e.g. 8 MB arrays here).
- **Large maxsize (1000+)**: producer never blocks unless consumers
  fall WAY behind. RAM can balloon. Good when items are small.
- **maxsize=0** (unbounded): no backpressure. RAM grows without limit if
  producer outpaces consumers. Avoid in production.

PyTorch's `DataLoader` uses `prefetch_factor * num_workers` as its effective
maxsize. The default `prefetch_factor=2` means 2 batches ready per worker.

## Common pitfalls

1. **Wrong sentinel count.** As above — N consumers need N sentinels.
2. **Putting unpicklable objects.** Queues serialize via pickle (under spawn).
   PyTorch CUDA tensors don't pickle nicely — use `torch.multiprocessing`
   instead, which has shared-memory tensor handling.
3. **Forgetting `flush=True` on `print` from children.** Output may be lost
   if the consumer crashes — you'll see no error, no logs, just a hang.
4. **Slow consumer with no backpressure.** Producer pre-generates 100 GB
   of arrays into a Queue while consumer chugs along. OOM follows. Always
   set a `maxsize`.

## Things to try

- Set `QUEUE_MAXSIZE = 1` and watch the producer block on every `put`.
- Set `QUEUE_MAXSIZE = 1024` and watch the producer race ahead — the items
  pile up in queue memory. (Drop ITEM_SIZE first or your RAM evaporates.)
- Add `time.sleep(0.05)` inside the producer loop. Now consumers might
  starve — the bottleneck flips.
- Replace `mp.Queue` with `mp.JoinableQueue` and use `q.task_done()` /
  `q.join()` for explicit completion tracking — no sentinels needed.
