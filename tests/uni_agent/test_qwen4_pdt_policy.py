"""Versioned four-slot policy with no model, tools, or backend process."""

import json

import pytest

from examples.qwen4_rl.pdt_policy import PDTPolicy

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def policy(arm="predict", **kwargs):
    instance = PDTPolicy(arm, **kwargs)
    instance.begin(0)
    return instance


def event(instance, kind, request, now=0, **fields):
    return instance.event(dict(kind=kind, version=instance.version, request_id=request, now=now, **fields))


def tool(instance, request, now=0, trajectory=None):
    return event(
        instance, "tool_start", request, now, trajectory_id=trajectory or request, prefix_tokens=128, tool="read"
    )


def choose(instance, **overrides):
    args = dict(version=instance.version, epoch=7, prefills=1, now=4)
    return instance.decide(**{**args, **overrides})


def test_request_lifecycle_and_version_fence():
    p = policy()
    ready = dict(prompt_tokens=128, budget=8, trajectory_id="t")
    assert event(p, "ready", "a", **ready)
    assert not event(p, "ready", "a", now=1, **ready)
    with pytest.raises(ValueError, match="Conflicting"):
        event(p, "ready", "a", prompt_tokens=64, budget=8)
    assert choose(p)["p_tokens"] == 128
    with pytest.raises(ValueError, match="outstanding"):
        p.begin(1)
    with pytest.raises(ValueError, match="active"):
        event(p, "finish", "a")
    event(p, "start", "a")
    p.begin(0)
    assert p.snapshot()["active"] == 1 and choose(p)["p_tokens"] == 0
    with pytest.raises(ValueError, match="outstanding"):
        p.begin(1)
    event(p, "finish", "a")
    assert not event(p, "finish", "a")
    assert not event(p, "ready", "a", **ready)
    event(p, "ready", "b", **ready)
    event(p, "start", "b")
    event(p, "finish", "b")
    counters = p.snapshot()
    assert counters["trajectories"] == 1 and counters["issued"] == counters["finished"] == 2
    p.begin(1)
    assert p.snapshot()["issued"] == p.snapshot()["trajectories"] == 0
    with pytest.raises(ValueError, match="version"):
        p.event(dict(kind="start", request_id="a", version=0))
    with pytest.raises(ValueError, match="version"):
        choose(p, version=2)
    with pytest.raises(ValueError, match="next"):
        p.begin(3)


def test_tool_history_visibility_and_serial_calls():
    p = policy()
    tool(p, "a", trajectory="t")
    with pytest.raises(ValueError, match="outstanding"):
        p.begin(1)
    with pytest.raises(ValueError, match="before"):
        event(p, "ready", "b", trajectory_id="t", prompt_tokens=256, budget=4)
    with pytest.raises(ValueError, match="Concurrent"):
        tool(p, "b", trajectory="t")
    assert event(p, "tool_end", "a", now=1)
    assert not event(p, "tool_end", "a", now=2)
    tool(p, "b", now=2, trajectory="t")
    assert p.snapshot()["pending"] == 1
    event(p, "tool_end", "b", now=3)
    assert p.snapshot()["observations"] == p.snapshot()["pending"] == 0
    event(p, "ready", "c", trajectory_id="t", prompt_tokens=256, budget=4)
    assert list(p.history.samples["read"]) == [(1, 128)]
    assert choose(p)["forecast_returns"] == 0 and choose(p)["p_tokens"] == 256
    tool(p, "d")
    event(p, "tool_cancel", "d", now=2)
    assert p.snapshot()["tools_cancelled"] == 1 and p.snapshot()["observations"] == 1
    with pytest.raises(ValueError, match="Unknown"):
        event(p, "tool_end", "d", now=3)


def test_causal_forecast_changes_a_decision_before_requests_arrive():
    p = policy()
    for key in ["x", "y"]:
        tool(p, key)
        event(p, "tool_end", key, now=2, added_tokens=1408)
    p.begin(1)
    assert p.snapshot()["observations"] == 2
    for i in range(4):
        tool(p, str(i), now=3)
    action = choose(p)
    json.dumps(action, allow_nan=False)
    assert action["target"] == 2 and action["backlog_target"] == 1 and action["forecast_changed"]
    assert action["version"] == 1 and action["epoch"] == 7 and action["reason"] == "forecast"
    assert action["p_tokens"] == 0 and action["forecast_p_tokens"] == 4 * 1536
    assert action["mean_return_s"] == 1
    assert choose(p, now=6)["forecast_returns"] == 0
    assert choose(p, last_change=3.99)["reason"] == "dwell"
    assert choose(p, drain_s=6)["target"] == 1
    for i in range(4):
        event(p, "tool_end", str(i), now=5, added_tokens=1408)
        event(p, "ready", f"m{i}", now=5, trajectory_id=str(i), prompt_tokens=1536, budget=8)
    actual = choose(p, now=5)
    assert actual["forecast_returns"] == 0 and actual["p_tokens"] == 4 * 1536
    assert actual["target"] == actual["backlog_target"] == 2 and not actual["forecast_changed"]


def test_directional_cost_and_four_slot_capacity():
    p = policy("backlog", config={"prefill_tps": 100, "decode_tps": 10}, forward_s=0.2, reverse_s=0.3)
    # One P can process a single request as quickly as two replicas.
    assert choose(p, queue=[(500, 2)])["target"] == 1
    forward = choose(p, queue=[(100, 2)] * 4)
    assert forward["target"] == 2 and forward["net_s"] == pytest.approx(4 - 2 - 0.2 - 0.3)
    reverse = choose(p, queue=[(10, 11)] * 6, prefills=2)
    assert reverse["target"] == 1 and reverse["forward_s"] == 0.3
    # Both alternatives pay one return, Decode has three slots vs two.
    assert reverse["net_s"] == pytest.approx(6 / 2 - 6 / 3)
    assert choose(p, queue=[], prefills=2)["target"] == 2


def test_measured_four_slot_profile_and_missing_history():
    probes = [
        dict(prefills=p, batch=w, prompt_tokens=100, budget=8, sample=0, p_span_s=0.2, wall_s=max(1, w / p))
        for p in (1, 2)
        for w in (1, 4)
    ]
    switches = [dict(old=1, new=2, elapsed_s=0.1), dict(old=2, new=1, elapsed_s=0.2)]
    profile = dict(probes=probes, switches=switches)
    with pytest.raises(ValueError, match="four TP2"):
        policy(calibration=profile, concurrency=4)
    p = policy(calibration=dict(profile, slots=4), concurrency=4)
    tool(p, "cold", now=3)
    row = choose(p, queue=[(100, 8)] * 4)
    assert row["target"] == row["backlog_target"] == 2
    assert row["net_s"] == pytest.approx(1.7) and not row["forecast_changed"]


@pytest.mark.parametrize("arm", ["predict", "backlog"])
def test_only_past_completions_of_the_same_turn_reduce_estimates(arm):
    p = policy(arm)
    for i, count in enumerate((2, 3)):
        request = f"done{i}"
        event(p, "ready", request, turn_id=1, prompt_tokens=128, budget=8)
        event(p, "start", request)
        with pytest.raises(ValueError, match="budget"):
            event(p, "finish", request, turn_id=1, completion_tokens=9)
        assert choose(p)["next_decode_tokens"] == 8
        event(p, "finish", request, turn_id=1, completion_tokens=count)
        assert not event(p, "finish", request, turn_id=1, completion_tokens=count)
    p.begin(1)
    event(p, "ready", "short", turn_id=1, prompt_tokens=128, budget=2)
    event(p, "ready", "long", turn_id=1, prompt_tokens=128, budget=8)
    event(p, "ready", "initial", turn_id=0, prompt_tokens=128, budget=16)
    row = choose(p)
    assert row["next_decode_tokens"] == 3
    # Trace counts Decode work after the first token, which is served by P.
    assert row["d_tokens"] == 1 + 2 + 15


@pytest.mark.parametrize("arm,targets", [("fixed1", [1, 1, 1]), ("fixed2", [2, 2, 2]), ("scripted", [1, 2, 1])])
def test_control_arms(arm, targets):
    p = policy(arm)
    assert [choose(p, phase=i)["target"] for i in range(3)] == targets
