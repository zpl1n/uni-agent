"""Measured PD service, directional overhead and retained batch placement."""

import json

import pytest

from examples.qwen4_rl import tool_pd_bench as bench
from examples.qwen4_rl import tool_pd_cost as cost
from examples.qwen4_rl import tool_pd_policy as policy

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def profile():
    probes = [
        dict(prefills=p, prompt_tokens=100, budget=8, batch=w, sample=0, wall_s=max(1, w / p), p_span_s=0.4)
        for p in (1, 2)
        for w in (1, 2, 4)
    ]
    return dict(probes=probes, switches=[dict(old=1, new=2, elapsed_s=0.2), dict(old=2, new=1, elapsed_s=0.3)])


def choice(arm="predict", **kw):
    history = policy.History()
    for _ in range(2):
        history.observe("lookup", 5, 60)
    args = dict(
        prefills=1,
        now=4,
        last_change=None,
        queue=[],
        drain_s=0,
        pending=[policy.Pending("lookup", 0, 40)] * 4,
        history=history,
    )
    args.update(kw)
    return cost.decide(cost.ServiceModel(profile(), 4), arm, policy.Config(), **args)


def test_paired_grid_and_median():
    data = profile()
    data["probes"].append(dict(data["probes"][0], sample=-1, wall_s=999))
    model = cost.ServiceModel(data, 4)
    assert model.latency(1, 100, 8, 1) == 1
    assert model.latency(2, 100, 8, 3) == 1.5
    data["probes"].pop(1)
    with pytest.raises(ValueError, match="Unpaired"):
        cost.ServiceModel(data, 4)
    data["switches"].pop()
    with pytest.raises(ValueError, match="directions"):
        cost.ServiceModel(data, 4)


def test_directional_costs_charge_one_round_trip_and_hide_forward_only():
    actual = choice()
    assert actual["target"] == 2 and actual["hidden_switch_s"] == 0.2
    assert actual["net_s"] == pytest.approx(1.7)
    assert choice("backlog")["target"] == 1
    assert choice(queue=[(100, 8)] * 4, pending=[])["net_s"] == pytest.approx(1.5)
    reverse = choice(prefills=2)
    assert reverse["forward_s"] == 0.3 and reverse["return_reserve_s"] == 0
    assert reverse["keep_reserve_s"] == 0.3
    assert choice(prefills=2, pending=[])["net_s"] == pytest.approx(0.0)
    hidden = choice(prefills=2, pending=[policy.Pending("lookup", 0, 40)])
    assert hidden["net_s"] == pytest.approx(0.3)
    assert hidden["target"] == 1
    assert choice(drain_s=5)["target"] == 1
    assert choice(last_change=3.5)["target"] == 1


def test_staggered_returns_and_cold_history():
    spaced = choice(pending=[policy.Pending("lookup", k, 40) for k in range(4)])
    assert spaced["arrival_spread_s"] == 3
    assert spaced["target"] == 1
    assert choice(history=policy.History())["forecast_returns"] == 0
    with pytest.raises(ValueError, match="Future"):
        choice(now=-1)


def test_paired_replay_retains_layout_between_batches(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile()), encoding="utf-8")
    dest = tmp_path / "r"
    result = bench.main(
        [
            "--output",
            str(dest),
            "--pd-profile",
            str(path),
            "--groups",
            "4",
            "--scenario",
            "burst",
            "--groups-per-batch",
            "2",
            "--repeats",
            "4",
        ]
    )
    assert not result["success"]
    rows = [json.loads(line) for line in (dest / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 16
    for run in rows:
        assert len(run["batches"]) == 2
        if run["arm"] in ("predict", "backlog"):
            assert [x["reason"] for x in run["changes"]] == ["pressure", "restore"]
            assert run["batches"][0]["end_prefills"] == run["batches"][1]["first_prefills"] == 2
            assert run["changes"][1]["batch_index"] == 1


def test_continuous_refill_replaces_two_drained_waves():
    data = profile()
    work = [(0, 100, 8)] * 8
    assert cost.ServiceModel(data, 4).finish(1, work) == 8
    for p, span in [(1, 6.5), (2, 3.5)]:
        data["probes"].append(
            dict(prefills=p, prompt_tokens=100, budget=8, sample=0, batch=8, concurrency=4, wall_s=span, p_span_s=2)
        )
    model = cost.ServiceModel(data, 4)
    assert model.concurrency == 4
    assert model.finish(1, work) == 6.5
    assert model.finish(2, work) == 3.5
    assert model.finish(1, work[:6]) == 5.25
    assert model.finish(1, [*work[:4], *[(5, 100, 8)] * 4]) == 9
    data["probes"][-1]["concurrency"] = 8
    with pytest.raises(ValueError, match="rolling"):
        cost.ServiceModel(data, 4)


def test_rolling_requires_live_calibration(tmp_path):
    with pytest.raises(SystemExit):
        bench.main(["--output", str(tmp_path / "run"), "--calibrate-rolling"])
