"""Closed-loop FIFO ingress for resident TP4 and strided TP2 PD engines."""

import hashlib
import heapq
import json
import random
import time
from collections import deque

if __package__:
    from . import tool_pd_policy as policy
    from . import tp_online_policy as placement
else:
    import tool_pd_policy as policy
    import tp_online_policy as placement


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def workload(seed, groups):
    """One serial episode then paired admissions. Sample delays before, and separately from, dispatch."""
    rng = random.Random(seed)
    return [
        {f"g{i}s{j}": [rng.uniform(0.65, 0.95) for _ in range(2)] for j in range(1 if i == 0 else 2)}
        for i in range(groups)
    ]


class Tools:
    """Replay adapter. Only dispatch and actual completions are visible to the policy."""

    def __init__(self):
        self.pending = {}
        self.timers = []

    def submit(self, uid, ids, start, duration):
        self.pending[uid] = policy.Pending("lookup", start, len(ids))
        heapq.heappush(self.timers, (start + duration, uid))

    def poll(self, now, history, added):
        while self.timers and self.timers[0][0] <= now:
            end, uid = heapq.heappop(self.timers)
            call = self.pending.pop(uid)
            history.observe(call.tool, end - call.start_s, added)
            yield uid

    def wait(self, clock, timeout=None):
        delay = self.timers[0][0] - clock.perf_counter()
        if timeout is not None:
            delay = min(delay, timeout)
        if delay > 0:
            clock.sleep(delay)


def run(arm, repeat, trace, ids, budget, model, dispatch, *, clock=time, peer_ids=None):
    """The caller places fixed arms before entry. Dynamic arms start and end in TP4."""
    cfg = placement.config(budget)
    history = policy.History()
    events = []
    trajectories = []
    tp = 2 if arm in ("fixed2", "fixed2_pair") else 4
    last_change = None
    start = clock.perf_counter()
    for group in trace:
        tools = Tools()
        # A distinct input for the other session also exercises lane routing.
        second = peer_ids if peer_ids is not None else list(ids) + [198]
        contexts = {uid: list(second if j else ids) for j, uid in enumerate(group)}
        turns = dict.fromkeys(group, 0)
        ready = deque(group)
        waited = False
        while ready or tools.pending:
            now = clock.perf_counter()
            for uid in tools.poll(now, history, len(ids)):
                contexts[uid].extend(ids)
                ready.append(uid)
            decision = placement.plan(
                model,
                arm,
                tp=tp,
                now=now,
                last_change=last_change,
                queue=[(len(contexts[u]), budget) for u in ready],
                pending=list(tools.pending.values()),
                history=history,
                cfg=cfg,
                waited=waited,
            )
            if decision["target_tp"] != tp:
                tp = decision["target_tp"]
                event = dispatch(tp, [], "switch")
                last_change = clock.perf_counter()
                event.update(intervention=decision["forecast_switch"], decision=decision)
                events.append(event)
                continue
            if not ready:
                tools.wait(clock)
                continue
            if decision["wait_s"]:
                before = clock.perf_counter()
                tools.wait(clock, decision["wait_s"])
                waited = dict(wait_s=clock.perf_counter() - before, forecast=decision)
                continue
            batch = [ready.popleft() for _ in range(min(len(ready), 4 // tp))]
            wave = [dict(rid=f"{u}.{turns[u]}", ids=list(contexts[u]), budget=budget) for u in batch]
            event = dispatch(tp, wave, "serve")
            completed = clock.perf_counter()
            event.update(
                intervention=bool(waited and len(batch) > 1) or decision["forecast_switch"],
                pairing=waited,
                decision=decision,
            )
            events.append(event)
            waited = False
            for uid, tokens in zip(batch, event["tokens"], strict=True):
                contexts[uid].extend(tokens)
                turn = turns[uid]
                turns[uid] += 1
                if turn < len(group[uid]):
                    tools.submit(uid, contexts[uid], completed, group[uid][turn])
                else:
                    trajectories.append(dict(uid=uid, turns=turns[uid]))
    if arm in ("predict", "backlog") and tp != 4:
        events.append(dispatch(4, [], "restore"))
    return dict(arm=arm, round=repeat, wall_s=clock.perf_counter() - start, events=events, trajectories=trajectories)
