"""Causal decisions for one movable TP2 replica between two dedicated P/D replicas."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Per-replica service rates. The CLI requires explicit estimates for live runs.
    prefill_tps: float = 512.0
    decode_tps: float = 16.0
    switch_cost_s: float = 0.6
    horizon_s: float = 8.0
    dwell_s: float = 1.0
    margin_s: float = 0.15
    next_decode_tokens: int = 8
    min_samples: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if min(self.prefill_tps, self.decode_tps, self.horizon_s) <= 0:
            raise ValueError("Rates and forecast horizon must be positive")
        if (
            any(type(v) is not int or v < 1 for v in (self.min_samples, self.next_decode_tokens))
            or self.min_samples > 128
        ):
            raise ValueError("Expected positive integral budgets and at most 128 history samples")


@dataclass(frozen=True)
class Pending:
    """Observable at tool dispatch. No actual finish time or next prompt length."""

    tool: str
    start_s: float
    prefix_tokens: int


class History:
    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=128))

    def observe(self, tool, duration_s, added_tokens):
        if (
            not isinstance(tool, str)
            or not tool
            or type(duration_s) not in (float, int)
            or not math.isfinite(duration_s)
            or duration_s < 0
            or type(added_tokens) is not int
            or added_tokens < 0
        ):
            raise ValueError("Invalid completed tool observation")
        self.samples[tool].append((duration_s, added_tokens))

    def forecast(self, pending, now, cfg):
        """Empirical time to return conditioned on survival to the current age.

        Each completed sample is one possible future. Include only outcomes
        within the horizon and keep the probability mass of later outcomes in
        the denominator. Preserve correlation between latency and result size.
        """
        count = tokens = wait = 0.0
        for call in pending:
            age = now - call.start_s
            if age < 0:
                raise ValueError("Future tool start")
            survivors = [(s - age, n) for s, n in self.samples.get(call.tool, ()) if s >= age]
            if len(survivors) < cfg.min_samples:
                continue
            for remaining, added in survivors:
                if remaining <= cfg.horizon_s:
                    prob = 1 / len(survivors)
                    count += prob
                    tokens += (call.prefix_tokens + added) * prob
                    wait += remaining * prob
        return count, tokens, (wait / count if count else None)


def decide(arm, cfg, *, prefills, now, last_change, p_tokens, d_tokens, drain_s, pending, history, head=(0, 0)):
    """Compare the two layouts using only unstarted work and observable tool starts.

    Work already in service cannot be redistributed. Its remaining time is
    charged as a drain estimate and the decision is checked again after drain.
    """
    if arm not in ("predict", "backlog") or prefills not in (1, 2):
        raise ValueError("Expected a dynamic arm and a 1P2D or 2P1D layout")
    if min(p_tokens, d_tokens, drain_s) < 0:
        raise ValueError("Negative queue or drain")
    returns, predicted_p, eta = (0.0, 0.0, None)
    if arm == "predict":
        returns, predicted_p, eta = history.forecast(pending, now, cfg)
    p = (p_tokens + predicted_p) / cfg.prefill_tps
    d = (d_tokens + returns * (cfg.next_decode_tokens - 1)) / cfg.decode_tps

    def work_s(n):
        return max(p / n, d / (3 - n))

    other = 3 - prefills
    # Only an otherwise idle system can hide switching behind tool execution.
    hidden = min(cfg.switch_cost_s, eta or 0) if not (p_tokens or d_tokens or drain_s) else 0.0
    net = work_s(prefills) - work_s(other) - cfg.switch_cost_s - drain_s + hidden
    allowed = last_change is None or now - last_change >= cfg.dwell_s
    # Protect the FIFO head: later or predicted work cannot overtake the
    # next dispatch wave. Apply the same guard to the queue-only policy.
    hp, hd = head[0] / cfg.prefill_tps, head[1] / cfg.decode_tps
    head_penalty = max(hp / other, hd / prefills) - max(hp / prefills, hd / other)
    target = other if allowed and net > cfg.margin_s and head_penalty <= cfg.margin_s else prefills
    return dict(
        prefills=prefills,
        target=target,
        p_tokens=p_tokens,
        d_tokens=d_tokens,
        forecast_returns=returns,
        forecast_p_tokens=predicted_p,
        mean_return_s=eta,
        drain_estimate_s=drain_s,
        hidden_switch_s=hidden,
        net_s=net,
        head_penalty_s=head_penalty,
        dwell_ok=allowed,
    )
