"""Causal TP placement and bounded FIFO pairing for a drained eight-device PD service."""

import math
from statistics import median

if __package__:
    from . import tool_pd_cost as cost
    from . import tool_pd_policy as policy
else:
    import tool_pd_cost as cost
    import tool_pd_policy as policy


class PairedCost:
    """Use the same one/two-prefill decisions as tool_pd_cost, with one D per P."""

    concurrency = 2

    def __init__(self, probes):
        times = {}
        for row in probes:
            tp, wall = row["tp"], row["wall_s"]
            if tp not in (2, 4) or not math.isfinite(wall) or wall <= 0:
                raise ValueError("Invalid device timing")
            count = 4 // tp
            width = row["width"]
            if width not in range(count + 1):
                raise ValueError("Invalid PD width")
            key = (count, width, row["length"], row["budget"])
            times.setdefault(key, []).append(wall)
        self.times = {key: median(values) for key, values in times.items()}
        self.cost = {(3 - p, p): self.times[p, 0, 0, 0] for p in (1, 2)}
        self.shapes = sorted({(n, m) for _, w, n, m in times if w})
        if not self.shapes or any(
            n < 1 or m < 2 or (p, w, n, m) not in times for n, m in self.shapes for p, w in ((1, 1), (2, 1), (2, 2))
        ):
            raise ValueError("Incomplete paired calibration")

    def latency(self, p, batch):
        def nearest(n, m):
            return min(self.shapes, key=lambda s: abs(math.log(n / s[0])) + abs(math.log(m / s[1])))

        return max(self.times[(p, len(batch)) + nearest(n, m)] for _, n, m in batch)

    def finish(self, p, work, start=0.0, *, pair=True):
        # Both engines commit a wave before another can start. A second
        # arrival during service cannot join a wave already in flight.
        i = 0
        while i < len(work):
            start = max(start, work[i][0])
            # Evaluate a bounded hold *before* choosing the layout. Otherwise
            # a near-simultaneous peer counts as a second whole TP2 wave.
            if pair and p == 2 and i + 1 < len(work):
                gap = work[i + 1][0] - start
                if 0 < gap <= 0.5 * self.latency(p, [work[i]]):
                    start += gap
            width = 2 if p == 2 and i + 1 < len(work) and work[i + 1][0] <= start else 1
            start += self.latency(p, work[i : i + width])
            i += width
        return start


def plan(model, arm, *, tp, now, last_change, queue, pending, history, cfg, waited=False):
    """Use completed observations only. Evaluate the queue-only counterfactual at this same instant."""
    if arm in ("fixed2", "fixed4"):
        if arm != f"fixed{tp}":
            raise ValueError("Unexpected fixed placement")
        return dict(target_tp=tp, wait_s=0.0, forecast_switch=False)
    args = dict(
        prefills=4 // tp, now=now, last_change=last_change, queue=queue, pending=pending, history=history, drain_s=0.0
    )

    def choose(name):
        row = cost.decide(model, name, cfg, **args)
        # A pending tool can release another wave. The one terminal restore
        # must not be credited again at every intermediate TP2 boundary.
        credit = row["keep_reserve_s"] if pending else 0.0
        row["net_s"] -= credit
        row["scenario_gains_s"] = [x - credit for x in row["scenario_gains_s"]]
        row["keep_reserve_s"] -= credit
        if row["net_s"] <= cfg.margin_s:
            row["target"] = row["prefills"]
        return row

    base = choose("backlog")
    if arm == "fixed2_pair":
        if tp != 2:
            raise ValueError("Fixed paired control requires TP2")
        decision = dict(choose("predict"), target=2)
    else:
        decision = base if arm == "backlog" else choose(arm)
    target = 4 // decision["target"]
    wait = 0.0
    # Wait at most half one service interval, once per FIFO head, and
    # wake on the first tool completion. Never read an outstanding timer.
    if arm in ("predict", "fixed2_pair") and not waited and target == tp == 2 and len(queue) == 1 and pending:
        head = [(0.0, *queue[0])]
        cap = 0.5 * model.finish(2, head)
        scenarios = cost._arrivals(pending, history, now, cfg)
        near = [arr[0][0] for arr in scenarios if arr and arr[0][0] <= cap]
        if len(near) > len(scenarios) / 2:
            # The peer wakes this timer. Do not take a small-sample empirical
            # quantile as a hard cutoff on an unobserved return.
            deadline = cap
            gains = []
            for arr in scenarios:
                work = head + arr
                wake = min(deadline, arr[0][0]) if arr else deadline
                gains.append(model.finish(2, work, pair=False) - model.finish(2, work, wake, pair=False))
            if sum(gains) / len(gains) > cfg.margin_s:
                wait = deadline
    return dict(
        **decision, target_tp=target, wait_s=wait, forecast_switch=arm == "predict" and target != 4 // base["target"]
    )


def config(budget):
    return policy.Config(next_decode_tokens=budget, horizon_s=1.5, dwell_s=0.5, margin_s=0.03)
