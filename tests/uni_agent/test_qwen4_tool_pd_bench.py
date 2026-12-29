"""Replay, causal prediction and drain accounting on the actual benchmark driver."""

import json
import threading
from collections import Counter

import pytest

from examples.qwen4_rl import tool_pd_bench as bench
from examples.qwen4_rl import tool_pd_policy as policy
from examples.qwen4_rl import tool_pd_workload as workload

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _decision(arm="predict", **overrides):
    history = policy.History()
    for delay in (1, 4, 5):
        history.observe("t", delay, 4096)
    params = dict(
        cfg=policy.Config(),
        prefills=1,
        now=3,
        last_change=None,
        p_tokens=0,
        d_tokens=0,
        drain_s=0,
        pending=[policy.Pending("t", 1, 128)],
        history=history,
    )
    params.update(overrides)
    return policy.decide(arm, **params)


def test_conditional_latency_no_oracle_and_fifo_guard():
    direct = _decision()
    assert direct["target"] == 2 and direct["mean_return_s"] == 2.5
    assert direct["forecast_p_tokens"] == 4224
    assert _decision("backlog")["forecast_p_tokens"] == 0
    assert _decision(history=policy.History())["target"] == 1
    assert _decision(last_change=2.5)["target"] == 1
    assert _decision(drain_s=50)["target"] == 1
    assert _decision(head=(32, 64), p_tokens=32, d_tokens=64)["target"] == 1
    assert _decision(cfg=policy.Config(horizon_s=2.1))["forecast_returns"] == 0.5
    with pytest.raises(ValueError, match="Future"):
        _decision(now=0)
    for arm in ("backlog", "predict"):
        assert _decision(arm, prefills=2, d_tokens=128, pending=[])["target"] == 1


def test_simulator_does_not_block_short_prefill_behind_long_prefill():
    b = bench.Simulator(policy.Config(prefill_tps=100, decode_tps=10), "0", 0)
    b.switch(2)
    first = b.submit("slow", [5] * 1000, 5, threading.Event())
    second = b.submit("quick", [6] * 10, 2, threading.Event())
    with pytest.raises(RuntimeError, match="busy"):
        b.switch(1)
    b.sleep(20)
    b.sleep(20)
    assert b.clock() == pytest.approx(0.2)
    assert second.done() and not first.done()


def _replay(arm, rows, calibration=()):
    cfg = policy.Config()
    b = bench.Simulator(cfg, "7", cfg.switch_cost_s)
    return bench.run_arm(b, rows, arm, 0, cfg, version="7", calibration=calibration, concurrency=4, poll_s=0.02)


def test_identical_decisions_until_first_completion():
    prior = [("search", 3, 1024), ("search", 4, 1024)]
    rows = workload.build(groups=2, scenario="burst", burst_delay_s=4)
    a = _replay("predict", rows, prior)
    for row in rows:
        row["turns"][0].update(result_tokens=8, delay_s=12)
    b = _replay("predict", rows, prior)

    def early(run):
        return [x for x in run["decisions"] if x["at_s"] < 5]

    assert early(a) and early(a) == early(b)
    assert any(d["decision"]["target"] != d["decision"]["backlog_target"] for d in early(a))
    assert a["changes"][0]["at_s"] < 5
    assert b["workload_sha256"] != a["workload_sha256"]


def test_prediction_and_backlog_share_guards_and_charge_return_trip():
    rows = workload.build(groups=4, scenario="burst")
    for arm in ("predict", "backlog"):
        r = _replay(arm, rows)
        assert r["changes"][-1]["new"] == 1 and r["changes"][-1]["reason"] == "restore"
        assert r["wall_s"] >= max(t["finished_s"] for t in r["trajectories"]) + 0.59
        assert r["switch_s"] == pytest.approx(0.6 * r["switches"])
        assert all(len(t["turns"]) == 3 for t in r["trajectories"])
    control = workload.build(groups=3, scenario="no-tools")
    assert _replay("backlog", control)["wall_s"] == _replay("predict", control)["wall_s"]


def _trace(path, **changes):
    path.mkdir()
    first = dict(prompt_tokens=10, completion_tokens=4, tool="c0de", delay_s=2.0, tool_status="ok", status="completed")
    first.update(changes)
    last = dict(prompt_tokens=42, completion_tokens=2, tool=None, delay_s=0.5, tool_status=None, status="finished")
    (path / "ep.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(last), encoding="utf-8")


def test_trace_growth_terminal_cost_and_disjoint_history(tmp_path):
    trace, other = tmp_path / "traces", tmp_path / "prior"
    _trace(trace)
    _trace(other)
    with pytest.raises(ValueError, match="overlap"):
        workload.calibration(other, trace)
    assert workload.calibration(other) == [("c0de", 2.0, 28)]
    with pytest.raises(ValueError, match="context"):
        workload.build(trace_dir=trace, context_length=43)
    rows = workload.build(trace_dir=trace, context_length=44)
    r = _replay("predict", rows)
    assert len(r["trajectories"]) == 2 and r["wall_s"] >= 2.5
    for row in r["trajectories"]:
        assert row["turns"][1]["prompt_tokens"] == 42
        assert row["finished_s"] == pytest.approx(row["turns"][1]["generated_s"] + 0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(status="timeout_limit"),
        dict(tool_status="error"),
        dict(completion_tokens=0),
        dict(delay_s=-1),
        dict(prompt_tokens=64),
    ],
)
def test_rejects_unusable_traces(tmp_path, kwargs):
    _trace(tmp_path / "raw", **kwargs)
    with pytest.raises(ValueError):
        workload.build(trace_dir=tmp_path / "raw")


def test_four_arm_schedule_and_no_live_claim(tmp_path):
    out = tmp_path / "out"
    opts = ["--groups", "2", "--repeats", "4", "--output", str(out), "--scenario", "no-tools"]
    result = bench.main(opts)
    assert not result["success"] and result["status"] == "simulation"
    assert result["forecast_changed_repeats"] == 0
    assert set(result["comparisons"]) == {"vs_fixed", "vs_backlog"}
    orders = json.loads((out / "plan.json").read_text())["order"]
    assert all(len(set(col)) == 4 for col in zip(*orders, strict=True))
    edges = Counter((a, b) for order in orders for a, b in zip(order, order[1:], strict=False))
    assert len(edges) == 12 and set(edges.values()) == {1}
    assert len((out / "runs.jsonl").read_text().splitlines()) == 16
    with pytest.raises(SystemExit):
        bench.main([*opts, "--require-gain"])
    with pytest.raises(SystemExit):
        bench.main([*opts, "--backend", "live"])
    with pytest.raises(FileExistsError):
        bench.main(opts)
