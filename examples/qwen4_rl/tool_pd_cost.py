"""Empirical end-to-end costs for a drained, three-replica PD deployment."""

import math
from collections import defaultdict
from statistics import median


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


class ServiceModel:
    """Median batch wall times, indexed by placement, prompt, budget and concurrency.

    The observations include P/D overlap and KV transfer. In particular, D
    batching does not give two independent copies of the one-device rate.
    """

    def __init__(self, calibration, concurrency):
        samples = defaultdict(list)
        switches = defaultdict(list)
        for row in calibration["probes"]:
            if row["sample"] < 0:
                continue
            slot = row["prefills"]
            n, m, width = (row[k] for k in ("prompt_tokens", "budget", "batch"))
            if slot not in (1, 2) or any(type(v) is not int or v <= 0 for v in (n, m, width)):
                raise ValueError("Invalid PD probe shape")
            if width > concurrency or "concurrency" in row:
                if width != 2 * concurrency or row.get("concurrency") != concurrency:
                    raise ValueError("Mismatched rolling PD concurrency")
            if not _positive(row["wall_s"]) or not 0 < row["p_span_s"] <= row["wall_s"]:
                raise ValueError("Invalid PD probe interval")
            samples[slot, n, m, width].append(row["wall_s"])
        for row in calibration["switches"]:
            edge = row["old"], row["new"]
            if edge not in ((1, 2), (2, 1)) or not _positive(row["elapsed_s"]):
                raise ValueError("Invalid direction or switch interval")
            switches[edge].append(row["elapsed_s"])
        if len(switches) != 2:
            raise ValueError("Both PD switch directions must be measured")
        self.cost = {edge: median(values) for edge, values in switches.items()}
        self.concurrency = concurrency
        self.shapes = sorted({(n, m) for _, n, m, _ in samples})
        self.widths = sorted({w for _, _, _, w in samples})
        if not self.shapes or not self.widths or self.widths[0] != 1 or concurrency not in self.widths:
            raise ValueError("Measure singleton and full concurrency on both placements")
        self.times = {key: median(values) for key, values in samples.items()}
        if len(self.times) != 2 * len(self.shapes) * len(self.widths):
            raise ValueError("Unpaired PD calibration grid")

    def latency(self, slot, n, m, width):
        # Prefer the two nearest measured shapes in log space. Never
        # extrapolate a surplus for additional replicas at an unseen width.
        def distance(shape):
            return math.hypot(math.log(shape[0] / n), math.log(shape[1] / m))

        shapes = sorted(self.shapes, key=distance)[:2]
        lo = max(w for w in self.widths if w <= width)
        hi = min(w for w in self.widths if w >= width)

        def at(shape):
            a = self.times[slot, shape[0], shape[1], lo]
            b = self.times[slot, shape[0], shape[1], hi]
            return a if hi == lo else a + (b - a) * (width - lo) / (hi - lo)

        if len(shapes) == 1 or distance(shapes[0]) == 0:
            return at(shapes[0])
        left, right = shapes
        p = distance(left) / (distance(left) + distance(right))
        return at(left) * (1 - p) + at(right) * p

    def finish(self, slot, work, available=0.0):
        """FIFO waves of (arrival offset, prompt length, output budget).

        For a staggered wave the last completion is constrained both by the
        entire cohort and by each suffix released later. A lone late return
        must pay its own service time, not the full burst cost a second time.
        """
        end = available
        # A measured rolling cohort can be wider than the admission limit.
        # The endpoint is the last completion with slots refilled, not the
        # sum of two waves separated by an artificial drain.
        cohort = self.widths[-1]
        for i in range(0, len(work), cohort):
            wave = work[i : i + cohort]
            start = end
            for j, (at, _, _) in enumerate(wave):
                if j and at == wave[j - 1][0]:
                    continue
                suffix = wave[j:]
                n = sum(item[1] for item in suffix) / len(suffix)
                m = max(item[2] for item in suffix)
                end = max(end, max(at, start) + self.latency(slot, n, m, len(suffix)))
        return end

    def summary(self):
        return {
            "concurrency": self.concurrency,
            "one_to_two_s": self.cost[1, 2],
            "two_to_one_s": self.cost[2, 1],
            "points": [
                dict(prefills=p, prompt_tokens=n, budget=m, batch=w, wall_s=t)
                for (p, n, m, w), t in sorted(self.times.items())
            ],
        }


def _arrivals(pending, history, now, cfg):
    # Preserve correlations between duration and response size. Only
    # completed observations that survived to the current age are eligible.
    scenarios = [[], [], []]
    for call in pending:
        age = now - call.start_s
        if age < 0:
            raise ValueError("Future tool start")
        samples = sorted((t - age, added) for t, added in history.samples.get(call.tool, ()) if t >= age)
        if len(samples) < cfg.min_samples:
            continue
        for k, scenario in enumerate(scenarios):
            eta, added = samples[(2 * k + 1) * len(samples) // 6]
            if eta <= cfg.horizon_s:
                scenario.append((eta, call.prefix_tokens + added, cfg.next_decode_tokens))
    return [sorted(s, key=lambda x: x[0]) for s in scenarios]


def decide(model, arm, cfg, *, prefills, now, last_change, queue, drain_s, pending, history):
    if arm not in ("predict", "backlog") or prefills not in (1, 2):
        raise ValueError("Invalid arm or layout")
    arrivals = _arrivals(pending, history, now, cfg) if arm == "predict" else [[]]
    other = 3 - prefills
    forward = model.cost[prefills, other]
    # Both alternatives must end in the initial placement. If we already
    # have 2P, keeping it defers the same return that moving would pay now.
    keep_reserve = model.cost[2, 1] if prefills == 2 else 0.0
    reserve = model.cost[2, 1] if other == 2 else 0.0
    ready = [(0.0, n, m) for n, m in queue]
    gains = []
    for future in arrivals:
        work = ready + future
        keep = model.finish(prefills, work)
        move = model.finish(other, work, drain_s + forward)
        gains.append(keep + keep_reserve - move - reserve)
    net = sum(gains) / len(gains)
    head = ready[: model.concurrency]
    penalty = model.finish(other, head) - model.finish(prefills, head)
    dwell_ok = last_change is None or now - last_change >= cfg.dwell_s
    target = other if dwell_ok and net > cfg.margin_s and penalty <= cfg.margin_s else prefills
    future = [item for scenario in arrivals for item in scenario]
    first = min((item[0] for item in future), default=0.0)
    return dict(
        prefills=prefills,
        target=target,
        net_s=net,
        scenario_gains_s=gains,
        forward_s=forward,
        return_reserve_s=reserve,
        keep_reserve_s=keep_reserve,
        hidden_switch_s=min(forward, first) if not ready and not drain_s else 0.0,
        forecast_returns=len(future) / len(arrivals),
        forecast_p_tokens=sum(x[1] for x in future) / len(arrivals),
        mean_return_s=sum(x[0] for x in future) / len(future) if future else None,
        arrival_spread_s=max((x[0] for x in future), default=0.0) - first,
        p_tokens=sum(t[0] for t in queue),
        d_tokens=sum(t[1] - 1 for t in queue),
        drain_estimate_s=drain_s,
        dwell_ok=dwell_ok,
        head_penalty_s=penalty,
    )
