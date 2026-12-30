"""Check the eight-device driver with a deterministic clock, without fabricating deployment results."""

import pytest

from examples.qwen4_rl import tp_online_bench as bench
from examples.qwen4_rl import tp_online_policy as policy
from examples.qwen4_rl import tp_online_queue as queue

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


class Device:
    def __init__(self):
        self.seconds = 0.0
        self.tp = 4

    def perf_counter(self):
        return self.seconds

    def sleep(self, s):
        self.seconds += s

    def dispatch(self, tp, wave, kind):
        assert (self.tp == tp) == bool(wave)
        self.tp = tp
        duration = (0.5 if tp == 4 else 0.52) if wave else (0.17 if tp == 2 else 0.04)
        self.sleep(duration)
        return dict(
            tp=tp,
            kind=kind,
            wall_s=duration,
            rids=[x["rid"] for x in wave],
            inputs=[queue.fingerprint(x["ids"]) for x in wave],
            tokens=[[len(x["ids"])] * x["budget"] for x in wave],
            intervention=False,
        )


def test_complete_balanced_replay():
    device = Device()
    model = policy.PairedCost(bench.calibrate(device.dispatch, [32], 4))
    runs = []
    for i in range(4):
        trace = queue.workload(42 + i, 4)
        for arm in bench.order(i):
            device.tp = 2 if arm == "fixed2" else 4
            runs.append(queue.run(arm, i, trace, [32], 4, model, device.dispatch, clock=device))
    report = bench.report.summarize(runs, 4)
    assert report["consistent"]
    for group in report["arms"].values():
        assert group["trajectories"] == 28
    assert report["arms"]["predict"]["both_layout_rounds"] == 4
    assert report["arms"]["predict"]["interventions"] > 0
    assert all(len(set(col)) == 4 for col in zip(*(bench.order(i) for i in range(4)), strict=True))


def test_horizon_never_reads_future_timers():
    device = Device()
    model = policy.PairedCost(bench.calibrate(device.dispatch, [32], 4))
    history = queue.policy.History()
    args = dict(
        tp=2,
        now=1.0,
        last_change=None,
        queue=[(6, 4)],
        pending=[queue.policy.Pending("lookup", 0.3, 5)],
        history=history,
        cfg=policy.config(4),
    )
    assert policy.plan(model, "predict", **args)["wait_s"] == 0
    for elapsed in (0.76, 0.79, 0.83):
        history.observe("lookup", elapsed, 1)
    assert 0 < policy.plan(model, "predict", **args)["wait_s"] <= 0.26
    assert policy.plan(model, "predict", **args, waited=True)["wait_s"] == 0
    assert policy.plan(model, "backlog", **args)["wait_s"] == 0
    assert policy.plan(model, "fixed2", **args)["wait_s"] == 0


def test_charges_two_way_cost_and_cross_batch_retention():
    device = Device()
    model = policy.PairedCost(bench.calibrate(device.dispatch, [32], 4))
    args = dict(
        tp=4,
        now=1.0,
        last_change=None,
        queue=[(1, 4)] * 2,
        pending=[],
        history=queue.policy.History(),
        cfg=policy.config(4),
    )
    assert policy.plan(model, "backlog", **args)["target_tp"] == 2
    model.cost[2, 1] = 0.4
    assert policy.plan(model, "backlog", **args)["target_tp"] == 4
    args.update(tp=2, queue=[])
    assert policy.plan(model, "backlog", **args)["target_tp"] == 2


def test_template_crosscheck_and_matched_control():
    device = Device()
    audit = bench.crosscheck(device.dispatch, [32], [31, 31])
    assert audit["same_tp_stable"] and all(audit["cross_tp_equal"].values())
    model = policy.PairedCost(bench.calibrate(device.dispatch, [32], 4))
    device.tp = 2
    control = queue.run(
        "fixed2_pair", 0, queue.workload(42, 4), [32], 4, model, device.dispatch, clock=device, peer_ids=[31, 31]
    )
    assert all(e["kind"] == "serve" and e["tp"] == 2 for e in control["events"])
    assert any(e["pairing"] for e in control["events"])
    first = next(e for e in control["events"] if len(e["rids"]) == 2)
    assert first["inputs"] == list(map(queue.fingerprint, [[32], [31, 31]]))


def test_midrun_reserve_does_not_reward_early_restore():
    device = Device()
    model = policy.PairedCost(bench.calibrate(device.dispatch, [32], 4))
    history = queue.policy.History()
    for duration in (0.85, 0.88, 0.90):
        history.observe("lookup", duration, 1)
    d = policy.plan(
        model,
        "predict",
        tp=2,
        now=1.0,
        last_change=None,
        queue=[(1, 4)],
        pending=[queue.policy.Pending("lookup", 0.8, 5)],
        history=history,
        cfg=policy.config(4),
    )
    assert d["keep_reserve_s"] == 0.0 and d["target_tp"] == 2
