"""Measure matched, synthetic PD waves without opening any evaluation traces."""

import json
import math
import threading
from pathlib import Path

if __package__:
    from .tool_pd_service import MAX_CONCURRENCY
    from .tool_pd_workload import filler
else:
    from tool_pd_service import MAX_CONCURRENCY
    from tool_pd_workload import filler


class _ProbeEvent(threading.Event):
    """Timestamp the worker notifications rather than the driver's next poll."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.prefilled = None
        self.finished = None

    def set(self):
        self.prefilled = self.clock()
        super().set()

    def complete(self, _future):
        self.finished = self.clock()


def _wave(service, n, budget, width, sample, version, timeout, *, rolling=False):
    # Pair the same synthetic prompts across placements. Build them outside the
    # timed window, with a separate seed domain from evaluation and warmup.
    tag = f"pd-calibration-v1-{n}-{budget}-{width}-{sample}"
    if rolling:
        tag += "-rolling"
    count = 2 * width if rolling else width
    prompts = [filler(n, f"{tag}-{i}") for i in range(count)]
    events = [_ProbeEvent(service.clock) for _ in prompts]
    active = {}
    prefills = service.prefills
    start = service.clock()
    cursor = 0
    while cursor < count or active:
        # Complete either side's out-of-order responses before filling free
        # slots. A completed Prefill alone must never release an admission.
        for i, job in list(active.items()):
            event = events[i]
            if event.finished is None:
                continue
            result = job.result()
            if not event.is_set() or not start <= event.prefilled <= event.finished <= start + timeout:
                raise RuntimeError(f"Invalid Prefill or completion timestamp for {tag}")
            if result["version"] != version or len(result["output_ids"]) != budget:
                raise ValueError(f"PD calibration version or completion length mismatch for {tag}")
            del active[i]
        if cursor == count and not active:
            break
        remaining = start + timeout - service.clock()
        if remaining <= 0:
            raise TimeoutError(f"PD calibration timed out during {tag}")
        while cursor < count and len(active) < width:
            event = events[cursor]
            job = service.submit(f"{tag}-{prefills}-{cursor}", prompts[cursor], budget, event)
            job.add_done_callback(event.complete)
            active[cursor] = job
            cursor += 1
        if all(events[i].finished is None for i in active):
            service.sleep(min(0.005, remaining))

    p_times = [event.prefilled - start for event in events]
    wall = max(event.finished for event in events) - start
    if not math.isfinite(wall) or wall <= 0 or service.prefills != prefills:
        raise RuntimeError(f"Invalid PD calibration window for {tag}")
    row = dict(
        prefills=prefills,
        sample=sample,
        prompt_tokens=n,
        budget=budget,
        batch=count,
        wall_s=wall,
        prefill_done_s=p_times,
        first_p_s=min(p_times),
        last_p_s=max(p_times),
        p_span_s=max(p_times),
        d_span_s=wall - min(p_times),
    )
    if rolling:
        row["concurrency"] = width
    return row


def calibrate(service, *, shapes, widths, samples, version, timeout, output, rolling=False) -> dict:
    """Measure each layout once, excluding the first switch in each direction.

    Negative samples in probes.jsonl and in the returned probes are warmups.
    Prefill includes the HTTP and KV handoff. The P and D windows overlap.
    Rolling probes issue twice the peak concurrency in FIFO order, refilling
    each slot as soon as the previous paired request finishes.
    A failed wave propagates its error without switching an occupied service.
    """
    shapes = [tuple(shape) for shape in shapes]
    widths = tuple(widths)
    if type(rolling) is not bool:
        raise ValueError("Expected a boolean rolling flag")
    if not shapes or any(len(s) != 2 or any(type(x) is not int or x < 1 for x in s) for s in shapes):
        raise ValueError("Expected positive (prompt_tokens, budget) pairs")
    if not widths or any(type(w) is not int or not 1 <= w <= MAX_CONCURRENCY for w in widths):
        raise ValueError(f"Expected calibration widths in 1..{MAX_CONCURRENCY}")
    if len(set(shapes)) != len(shapes) or len(set(widths)) != len(widths):
        raise ValueError("Duplicate calibration shape or width")
    if type(samples) is not int or samples < 1 or not 0 < timeout < math.inf:
        raise ValueError("Expected positive samples and a finite positive timeout")
    if not isinstance(version, str) or version.strip() in ("", "default", "None"):
        raise ValueError("A fixed weight version is required")
    if service.prefills != 1:
        raise ValueError("Calibration must start at 1P2D")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    probes, switches = [], []

    def switch(target, *, cold=False):
        old = service.prefills
        start = service.clock()
        service.switch(target)
        elapsed = service.clock() - start
        if service.prefills != target or old == target or not 0 < elapsed <= timeout:
            raise RuntimeError("Invalid PD calibration switch or elapsed time")
        if not cold:
            switches.append(dict(old=old, new=target, elapsed_s=elapsed))

    with (output / "probes.jsonl").open("x", encoding="utf-8") as stream:
        switch(2, cold=True)
        switch(1, cold=True)
        for prefills in (1, 2):
            if prefills == 2:
                switch(2)
            for sample in range(-1, samples):
                for n, budget in shapes:
                    waves = [(max(widths), False)] if sample < 0 else [(w, False) for w in widths]
                    if rolling and sample >= 0:
                        waves.append((max(widths), True))
                    for width, refill in waves:
                        row = _wave(service, n, budget, width, sample, version, timeout, rolling=refill)
                        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                        probes.append(row)
        switch(1)
        switch(2)
        switch(1)
    return {"probes": probes, "switches": switches}
