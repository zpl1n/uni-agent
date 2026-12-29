"""Bounded, work-conserving dispatch for one burst of Qwen4 requests."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from time import perf_counter


def dispatch(prompt_lengths, send, *, mode, threshold, regular_count, concurrency, fast_concurrency):
    """Call send(index, event, epoch) once per request, returning events in input order.

    All requests arrive at t=0. Only prompt lengths are visible to the predictor.
    Baseline preserves FIFO. Rules give one long prompt to each free Fast slot,
    bypass its backlog for shorter regular work, then spill to idle regular slots.
    """
    if mode not in ("baseline", "rules"):
        raise ValueError("Expected baseline or rules mode")
    if any(type(n) is not int or n < 1 for n in (threshold, regular_count, concurrency, fast_concurrency)):
        raise ValueError("Expected positive integer dispatch limits")
    if fast_concurrency > concurrency:
        raise ValueError("Fast concurrency exceeds total concurrency")
    regular, long = deque(), deque()
    for i, length in enumerate(prompt_lengths):
        (long if mode == "rules" and length >= threshold else regular).append(i)

    loads = [0] * regular_count
    cursor = fast_load = 0
    running = {}
    events = [None] * len(prompt_lengths)
    epoch = perf_counter()

    def execute(index, event):
        event["start_s"] = perf_counter() - epoch
        try:
            send(index, event, epoch)
        except Exception as error:
            # A failed HTTP request may already have generated tokens. Never replay it.
            event.update(error=str(error) or type(error).__name__, finish_reason="error", output_ids=[])
        finally:
            event["end_s"] = perf_counter() - epoch

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while running or regular or long:
            while len(running) < concurrency and (regular or long):
                if long and fast_load < fast_concurrency:
                    index, lane, slot, decision = long.popleft(), "fast", 0, "long_prompt"
                    fast_load += 1
                else:
                    decision = "baseline" if mode == "baseline" else ("short_prompt" if regular else "spillover")
                    index, lane = (regular or long).popleft(), "regular"
                    slot = min(range(regular_count), key=lambda n: (loads[n], (n - cursor) % regular_count))
                    loads[slot] += 1
                    cursor = (slot + 1) % regular_count
                event = dict(lane=lane, slot=slot, decision=decision, queued_s=0.0)
                events[index] = event
                running[pool.submit(execute, index, event)] = (lane, slot)
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
                lane, slot = running.pop(future)
                if lane == "fast":
                    fast_load -= 1
                else:
                    loads[slot] -= 1
    return events
