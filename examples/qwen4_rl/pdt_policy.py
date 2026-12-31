"""Causal placement decisions for the four TP2 slots of one synchronous PDT replica.

The route owner serializes these calls and commits the returned target only
after checking the version and epoch again. No hardware or model dependencies.
"""

import math
import time
from collections import defaultdict, deque
from dataclasses import replace

from .tool_pd_cost import ServiceModel, decide
from .tool_pd_policy import Config, History, Pending

ARMS = ("scripted", "fixed1", "fixed2", "backlog", "predict")

# Initial estimates for the rate model, not results of a four-slot calibration.
_DEFAULTS = dict(prefill_tps=4096.0, decode_tps=32.0, switch_cost_s=0.05, margin_s=0.03, dwell_s=0.3)


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected nonnegative finite seconds")
    return value


def _count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer of at least {minimum}")
    return value


def _key(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty identifier")
    return value


class _RateModel(ServiceModel):
    """Use the same FIFO waves and directional costs as a measured profile."""

    def __init__(self, cfg, concurrency):
        self.cfg = cfg
        self.concurrency = concurrency
        self.widths = (concurrency,)
        self.cost = {(1, 2): cfg.switch_cost_s, (2, 1): cfg.switch_cost_s}

    def latency(self, slot, n, m, width):
        # A single request cannot use both P replicas or multiple D replicas.
        # The first token is generated on P. Remaining decode work uses 4-P.
        p = n * max(1, width / slot) / self.cfg.prefill_tps
        d = (m - 1) * max(1, width / (4 - slot)) / self.cfg.decode_tps
        return max(p, d)


class PDTPolicy:
    """Bookkeep request lifecycles by weight version and predict tool returns.

    All times use the route owner's monotonic clock. A tool's request_id
    identifies a call. Its trajectory_id joins it to the next model request.
    Historical tool samples and per-turn completion lengths persist across versions.
    """

    def __init__(self, arm, *, config=None, calibration=None, concurrency=8, forward_s=None, reverse_s=None):
        if arm not in ARMS:
            raise ValueError(f"Expected a PDT policy in {ARMS}")
        self.arm = arm
        self.cfg = config if isinstance(config, Config) else Config(**{**_DEFAULTS, **(config or {})})
        _count(concurrency, 1)
        if calibration is None:
            self.model = _RateModel(self.cfg, concurrency)
            if config is None or (isinstance(config, dict) and "switch_cost_s" not in config):
                self.model.cost[2, 1] = 0.04
        else:
            if calibration.get("slots") != 4 or calibration.get("tp", 2) != 2:
                raise ValueError("PDT calibration requires four TP2 slots")
            self.model = ServiceModel(calibration, concurrency)
        if forward_s is not None:
            self.model.cost[1, 2] = _seconds(forward_s)
        if reverse_s is not None:
            self.model.cost[2, 1] = _seconds(reverse_s)
        self.history = History()
        self._lengths = defaultdict(lambda: deque(maxlen=128))
        self.version = None
        self._decision_id = 0
        self._reset()

    def _reset(self):
        self._seen = {}
        self._ready = {}
        self._active = {}
        self._trajectories = set()
        self._pending = {}
        self._by_trajectory = {}
        self._completed = {}
        self._finished = self._ended = self._cancelled = 0

    def begin(self, version):
        """Called after every slot has acknowledged the published weights."""
        _count(version)
        if self.version == version:
            return
        if self.version is not None and version != self.version + 1:
            raise ValueError("Expected the next PDT weight version")
        if self._ready or self._active or self._pending:
            raise ValueError("Cannot change PDT version with outstanding work")
        self._reset()
        self.version = version

    def _check_version(self, version):
        if _count(version) != self.version:
            raise ValueError("Mismatched PDT weight version")

    def event(self, event):
        """Return False on exact delivery retries. Conflicting events fail closed."""
        self._check_version(event.get("version"))
        kind = event.get("kind")
        request = _key(event.get("request_id"))
        key = kind, request
        # Avoid retaining prompt text, outputs or arbitrary transport metadata.
        fields = (
            "trajectory_id", "turn_id", "prompt_tokens", "budget", "completion_tokens",
            "tool", "prefix_tokens", "added_tokens",
        )
        payload = tuple(event.get(field) for field in fields)
        if key in self._seen:
            if self._seen[key] != payload:
                raise ValueError("Conflicting duplicate PDT event")
            return False
        now = _seconds(event.get("now", time.monotonic()))
        if kind == "ready":
            trajectory = _key(event.get("trajectory_id", request))
            prompt = _count(event.get("prompt_tokens"), 1)
            budget = _count(event.get("budget"), 1)
            turn = _count(event["turn_id"]) if "turn_id" in event else None
            if trajectory in self._by_trajectory:
                raise ValueError("Model request arrived before tool completion")
            previous = self._completed.pop(trajectory, None)
            if previous is not None:
                call, duration = previous
                if prompt >= call.prefix_tokens:
                    self.history.observe(call.tool, duration, prompt - call.prefix_tokens)
            self._trajectories.add(trajectory)
            self._ready[request] = prompt, budget, turn
        elif kind == "start":
            if request not in self._ready:
                raise ValueError("PDT request was not ready")
            self._active[request] = self._ready.pop(request)
        elif kind == "finish":
            if request not in self._active:
                raise ValueError("PDT request was not active")
            _, budget, turn = self._active[request]
            if event.get("turn_id", turn) != turn:
                raise ValueError("Mismatched PDT completion turn")
            if "completion_tokens" in event:
                actual = _count(event["completion_tokens"], 1)
                if actual > budget:
                    raise ValueError("PDT response exceeded the requested budget")
                if turn is not None:
                    self._lengths[turn].append(actual)
            del self._active[request]
            self._finished += 1
        elif kind == "tool_start":
            trajectory = _key(event.get("trajectory_id"))
            if trajectory in self._by_trajectory:
                raise ValueError("Concurrent tool calls for one trajectory are unsupported")
            call = Pending(_key(event.get("tool")), now, _count(event.get("prefix_tokens")))
            # Multiple serial tools in the same turn cause one model return.
            # A subsequent tool invalidates an unmeasured intermediate size.
            self._completed.pop(trajectory, None)
            self._pending[request] = trajectory, call
            self._by_trajectory[trajectory] = request
        elif kind in ("tool_end", "tool_cancel"):
            if request not in self._pending:
                raise ValueError("Unknown pending PDT tool")
            trajectory, call = self._pending[request]
            if event.get("trajectory_id", trajectory) != trajectory or now < call.start_s:
                raise ValueError("Invalid PDT tool completion")
            if kind == "tool_cancel":
                self._cancelled += 1
            else:
                duration = now - call.start_s
                added = event.get("added_tokens")
                if added is None:
                    self._completed[trajectory] = call, duration
                else:
                    self.history.observe(call.tool, duration, _count(added))
                self._ended += 1
            del self._pending[request]
            del self._by_trajectory[trajectory]
        else:
            raise ValueError("Unknown PDT event")
        self._seen[key] = payload
        return True

    def snapshot(self):
        return dict(
            version=self.version,
            ready=len(self._ready),
            active=len(self._active),
            issued=self._finished + len(self._active),
            finished=self._finished,
            pending=len(self._pending),
            tools_started=len(self._pending) + self._ended + self._cancelled,
            tools_ended=self._ended,
            tools_cancelled=self._cancelled,
            observations=sum(map(len, self.history.samples.values())),
            trajectories=len(self._trajectories),
        )

    def _estimate(self, turn, budget):
        samples = self._lengths.get(turn, ())
        if len(samples) < self.cfg.min_samples:
            return budget
        return min(budget, math.ceil(sum(samples) / len(samples)))

    def decide(self, *, version, epoch, prefills, now=None, last_change=None, drain_s=0.0, phase=0, queue=None):
        """Read-only placement advice. The caller owns drain, commit and restoration."""
        self._check_version(version)
        _count(epoch)
        _count(phase)
        if _count(prefills) not in (1, 2):
            raise ValueError("Expected 1P3D or 2P2D")
        now = time.monotonic() if now is None else _seconds(now)
        if last_change is not None and _seconds(last_change) > now:
            raise ValueError("Future PDT layout change")
        # A request's cap is not its generated length. Use only completed
        # examples of the same turn, identically in the two dynamic arms.
        if queue is None:
            ready = [(n, self._estimate(turn, m)) for n, m, turn in self._ready.values()]
        else:
            ready = [(_count(n, 1), _count(m, 1)) for n, m in queue]
        # The two-turn workload enters the tool after turn 0.
        cfg = replace(self.cfg, next_decode_tokens=self._estimate(1, self.cfg.next_decode_tokens))
        inputs = dict(
            prefills=prefills,
            now=now,
            last_change=last_change,
            queue=ready,
            drain_s=_seconds(drain_s),
            pending=[call for _, call in self._pending.values()],
            history=self.history,
        )
        # ServiceModel indexes two *candidate placements* by P count. Its
        # alternative 3 - prefills flips 1 <-> 2, independent of D capacity.
        baseline = decide(self.model, "backlog", cfg, **inputs)
        row = decide(self.model, "predict", cfg, **inputs) if self.arm == "predict" else baseline.copy()
        if self.arm in ("fixed1", "fixed2", "scripted"):
            row["target"] = 2 if self.arm == "fixed2" or (self.arm == "scripted" and phase == 1) else 1
            reason = self.arm
        elif not row["dwell_ok"]:
            reason = "dwell"
        elif row["net_s"] <= self.cfg.margin_s:
            reason = "margin"
        elif row["head_penalty_s"] > self.cfg.margin_s:
            reason = "head"
        else:
            reason = "forecast" if row["target"] != baseline["target"] else "backlog"
        self._decision_id += 1
        return dict(
            **row,
            arm=self.arm,
            reason=reason,
            decision_id=self._decision_id,
            version=version,
            epoch=epoch,
            next_decode_tokens=cfg.next_decode_tokens,
            backlog_target=baseline["target"],
            forecast_changed=self.arm == "predict" and row["target"] != baseline["target"],
        )
