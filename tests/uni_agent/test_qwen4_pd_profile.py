"""Controller and TP scheduler clocks for in-place PD role changes."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from examples.qwen4_rl import pd_service
from examples.qwen4_rl.pd_profile import summarize, summarize_training

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _switch(directory, index=1, finish=90, work=40):
    base = index * 200
    old, new = ("decode", "prefill") if index % 2 else ("prefill", "decode")
    roles = dict(old_role=old, new_role=new)
    controller = dict(
        epoch=index,
        **roles,
        start_ns=base,
        prepare_end_ns=base + 10,
        commit_end_ns=base + finish,
        end_ns=base + finish + 10,
    )

    def write(name, rank, prepare, start, end, register=0):
        functions = {"handle_pd_role_switch": dict(self_ns=end - start - register, total_ns=end - start, calls=1)}
        if register:
            functions["engine.batch_register"] = dict(self_ns=register, total_ns=register, calls=2)
        item = dict(
            rank=rank,
            pid=20 + rank,
            **roles,
            prepare=prepare,
            success=True,
            start_ns=base + start,
            end_ns=base + end,
            functions=functions,
            counters={"register_bytes": register * 10},
        )
        (directory / f"{index}-{name}.json").write_text(json.dumps(item))

    write("ready0", 0, True, 1, 5)
    write("ready1", 1, True, 3, 7)
    write("extra", 1, True, 12, 14)
    # Rank zero runs longer, but rank one finishes last.
    write("worker0", 0, False, 11, finish - 8, 55)
    write("worker1", 1, False, 25, finish - 5, work)
    return controller


def test_critical_rank_and_inclusive_times(tmp_path):
    report = summarize(tmp_path, [_switch(tmp_path)], 2)
    row = report["epochs"][0]
    assert row["critical_rank"] == 1
    assert len(row["prepares"]) == 3
    assert [r["pid"] for r in row["ranks"]] == [20, 21]
    assert row["prepare_s"] == row["health_s"] == 10e-9
    assert row["commit_outer_s"] == 20e-9
    assert row["commit_s"] == 80e-9
    assert row["functions"]["handle_pd_role_switch"]["total_s"] == 60e-9
    assert row["functions"]["handle_pd_role_switch"]["self_pct"] == 20
    assert row["functions"]["engine.batch_register"]["self_pct"] == 40
    assert row["counters"]["register_bytes"] == 400
    total = row["prepare_s"] + row["commit_outer_s"] + row["health_s"]
    total += sum(f["self_s"] for f in row["functions"].values())
    assert total == pytest.approx(row["wall_s"], abs=1e-16)


@pytest.mark.parametrize("training", [False, True])
def test_rank_can_finish_after_controller_reply(tmp_path, training):
    row = _switch(tmp_path)
    row["commit_end_ns"] = row["start_ns"] + 83
    if training:
        row.update(version=0, end_ns=row["commit_end_ns"])
    result = summarize(tmp_path, [row], 2)["epochs"][0]
    assert result["critical_rank"] == 1
    assert result["rank_tail_s"] == 2e-9
    assert result["controller_wall_s"] == (83e-9 if training else 100e-9)
    assert result["health_s"] == (0 if training else 15e-9)
    assert result["health_wall_s"] == (0 if training else 17e-9)
    assert result["wall_s"] == (85e-9 if training else 100e-9)
    accounted = result["prepare_s"] + result["commit_outer_s"] + result["health_s"]
    accounted += sum(f["self_s"] for f in result["functions"].values())
    assert accounted == pytest.approx(result["wall_s"], abs=1e-16)


def test_no_rank_or_unready_rank_at_reply(tmp_path):
    row = _switch(tmp_path)
    row["commit_end_ns"] = row["start_ns"] + 70
    with pytest.raises(ValueError, match="every rank"):
        summarize(tmp_path, [row], 2)
    row["commit_end_ns"] = row["end_ns"] = row["start_ns"] + 83
    with pytest.raises(ValueError, match="Readiness"):
        summarize(tmp_path, [row], 2)


def test_multiple_directions_and_time_weighted_shares(tmp_path):
    epochs = [_switch(tmp_path), _switch(tmp_path, 2), _switch(tmp_path, 3, finish=150, work=0)]
    directions = summarize(tmp_path, epochs, 2)["directions"]
    assert directions["prefill->decode"]["samples"] == 1
    summary = directions["decode->prefill"]
    assert summary["samples"] == 2
    assert summary["wall_s"] == 130e-9
    stats = summary["functions"]["engine.batch_register"]
    assert stats["calls"] == 1
    assert stats["self_pct"] == pytest.approx(100 * 40 / 260)
    assert summary["counters"]["register_bytes"] == 200


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "partial",
        "duplicate",
        "wrong_direction",
        "outside",
        "failed",
        "pid_change",
        "missing_time",
        "invalid_counter",
        "rank",
        "overlap",
    ],
)
def test_reject_bad_profiles(tmp_path, case):
    epochs = [_switch(tmp_path), _switch(tmp_path, 2)]
    path = tmp_path / "2-worker0.json"
    item = json.loads(path.read_text())
    if case == "missing":
        path.unlink()
    elif case == "partial":
        (tmp_path / "2-ready1.json").unlink()
    elif case == "duplicate":
        (tmp_path / "other.json").write_text(json.dumps(item))
    elif case == "overlap":
        epochs[1]["start_ns"] = epochs[0]["end_ns"] - 1
    else:
        if case == "wrong_direction":
            item.update(old_role="decode", new_role="prefill")
        elif case == "outside":
            item["start_ns"] += 100
            item["end_ns"] += 100
        elif case == "failed":
            item["success"] = False
        elif case == "pid_change":
            item["pid"] = 42
        elif case == "missing_time":
            item["functions"]["handle_pd_role_switch"]["self_ns"] -= 1
        elif case == "invalid_counter":
            item["counters"]["register_bytes"] = -1
        elif case == "rank":
            item["rank"] = 2
        path.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        summarize(tmp_path, epochs, 2)


def _cycle_trace(directory, index, *, reuse=False):
    row = _reused_switch(directory, index) if reuse else _switch(directory, index)
    version, phase = divmod(index - 1, 2)
    return (
        f"\x1b[36m(Actor pid=123)\x1b[0m UA_QWEN4_TRACE event=pdt_switch version={version} phase={phase + 1} "
        f"slot=3 old={row['old_role']} new={row['new_role']} drain_ns={index} switch_ns=90 "
        f"start_ns={row['start_ns']} prepare_end_ns={row['prepare_end_ns']}\x1b[0m"
    )


def test_training_cycle_reorders_ray_logs_and_excludes_drain(tmp_path):
    log = tmp_path / "train.log"
    lines = [_cycle_trace(tmp_path, i) for i in (4, 2, 1, 3)]
    log.write_text("\nUA_QWEN4_TRACE event=pdt_release version=0 slot=3\n".join(lines))
    report = summarize_training(tmp_path, log, 2)
    rows = report["epochs"]
    assert [(r["version"], r["phase"], r["drain_ns"]) for r in rows] == [(0, 1, 1), (0, 2, 2), (1, 1, 3), (1, 2, 4)]
    assert all(r["wall_s"] == 90e-9 and r["health_s"] == 0 and r["prepare_s"] == 10e-9 for r in rows)
    assert report["directions"]["prefill->decode"]["samples"] == 2
    assert report["directions"]["decode->prefill"]["functions"]["engine.batch_register"]["self_pct"] == pytest.approx(
        100 * 40 / 90
    )


def _closed(version, changes, epoch, arm="predict"):
    return (
        f"UA_QWEN4_TRACE event=pdt_closed version={version} arm={arm} requests=64 "
        f"trajectories=32 tools=32 switches={changes} epoch={epoch}"
    )


def test_online_policy_zero_switches_requires_a_receipt_and_no_commits(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(_closed(0, 0, 0, "fixed1"))
    directory = tmp_path / "ranks"
    report = summarize_training(directory, log, 1, policy="fixed1", expect_reuse=True)
    assert report["epochs"] == [] and report["directions"] == {}
    assert report["reuse"]["issues"] == [] and report["reuse"]["rank_commits"] == 0
    directory.mkdir()
    _switch(directory)
    with pytest.raises(ValueError, match="Unexpected rank"):
        summarize_training(directory, log, 1, policy="fixed1", expect_reuse=True)


def test_zero_switches_still_checks_unchanged_rank_preflight(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(_closed(0, 0, 0))
    directory = tmp_path / "ranks"
    directory.mkdir()
    _switch(tmp_path)
    record = json.loads((tmp_path / "1-ready0.json").read_text())
    record.update(new_role=record["old_role"], counters={"register_bytes": 4096})
    (directory / "unchanged.json").write_text(json.dumps(record))
    report = summarize_training(directory, log, 1, policy="predict", expect_reuse=True)
    assert "preflight changed registrations" in report["reuse"]["issues"][0]


def test_online_policy_multiple_roundtrips_and_unchanged_versions(tmp_path):
    log = tmp_path / "train.log"
    lines = [_closed(2, 2, 6), _closed(0, 4, 4), _closed(1, 0, 4)]
    for i in (5, 4, 6, 3, 2, 1):
        line = _cycle_trace(tmp_path, i, reuse=True)
        if i in (3, 4):
            line = line.replace(f"version=1 phase={i - 2}", f"version=0 phase={i}")
        lines.append(line)
    log.write_text("\n".join(lines))
    report = summarize_training(tmp_path, log, 3, policy="predict", expect_reuse=True)
    assert [row["epoch"] for row in report["epochs"]] == [1, 2, 3, 4, 5, 6]
    assert [row["version"] for row in report["epochs"]] == [0, 0, 0, 0, 2, 2]
    assert report["directions"]["decode->prefill"]["samples"] == 3
    assert report["reuse"]["hits"] == 12 and not report["reuse"]["issues"]


@pytest.mark.parametrize(
    "change",
    ["epoch=4", "switches=3", "switches=0", "requests=32", "trajectories=31", "tools=0", "arm=fixed2", "version=1"],
)
def test_online_policy_rejects_inconsistent_closure(tmp_path, change):
    log = tmp_path / "train.log"
    closure = _closed(0, 2, 2)
    key = change.split("=")[0] + "="
    closure = " ".join(change if word.startswith(key) else word for word in closure.split())
    log.write_text("\n".join([_cycle_trace(tmp_path, 1), _cycle_trace(tmp_path, 2), closure]))
    with pytest.raises(ValueError):
        summarize_training(tmp_path, log, 1, policy="predict")


def test_online_policy_requires_unique_receipt_per_version(tmp_path):
    log = tmp_path / "train.log"
    switches = [_cycle_trace(tmp_path, 1), _cycle_trace(tmp_path, 2)]
    closure = _closed(0, 2, 2, "fixed2")
    for receipts in [[], [closure, closure]]:
        log.write_text("\n".join(switches + receipts))
        with pytest.raises(ValueError, match="pdt_closed"):
            summarize_training(tmp_path, log, 1, policy="fixed2")
    log.write_text("\n".join(switches + [closure]))
    assert len(summarize_training(tmp_path, log, 1, policy="fixed2")["epochs"]) == 2
    with pytest.raises(ValueError, match="pdt_closed"):
        summarize_training(tmp_path, log, 1)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("event=pdt_switch", "event=other"),
        ("version=0", "version=1"),
        ("phase=2", "phase=1"),
        ("slot=3", "slot=1"),
        ("old=prefill", "old=decode"),
        ("drain_ns=2", "drain_ns=-1"),
        ("prepare_end_ns=410", ""),
        ("switch_ns=90", "switch_ns=10"),
        ("start_ns=400", "start_ns=invalid"),
    ],
)
def test_training_cycle_rejects_bad_traces(tmp_path, original, replacement):
    log = tmp_path / "train.log"
    log.write_text(_cycle_trace(tmp_path, 1) + "\n" + _cycle_trace(tmp_path, 2).replace(original, replacement))
    with pytest.raises(ValueError):
        summarize_training(tmp_path, log, 1)


def _reused_switch(directory, index=1):
    controller = _switch(directory, index)
    for rank in (0, 1):
        path = directory / f"{index}-worker{rank}.json"
        record = json.loads(path.read_text())
        functions = record["functions"]
        functions["handle_pd_role_switch"]["self_ns"] += functions.pop("engine.batch_register")["self_ns"]
        record["counters"] = dict(
            engine_reused=1, registration_reused=1, reuse_regions=113, reuse_bytes=1000 + rank, register_bytes=0
        )
        path.write_text(json.dumps(record))
    return controller


def test_reuse_counts_both_ranks_and_includes_zero_call_timings(tmp_path):
    epochs = [_reused_switch(tmp_path, i) for i in range(1, 7)]
    report = summarize(tmp_path, epochs, 2, expect_reuse=True)
    assert report["reuse"] == dict(
        rank_commits=12,
        hits=12,
        fallbacks=0,
        fallback_reasons={},
        reuse_regions=12 * 113,
        reuse_bytes=6 * 2001,
        batch_register_calls=0,
        batch_deregister_calls=0,
        issues=[],
    )
    for row in [*report["epochs"], *report["directions"].values()]:
        for name in ("engine.batch_register", "engine.batch_deregister"):
            assert row["functions"][name] == dict(self_s=0, total_s=0, calls=0, self_pct=0)
    assert "reuse" not in summarize(tmp_path, epochs, 2)


def test_training_reuse_counts_only_role_changes_across_weight_versions(tmp_path):
    log = tmp_path / "train.log"
    lines = [_cycle_trace(tmp_path, i, reuse=True) for i in (4, 1, 2, 3)]
    log.write_text("\nUA_QWEN4_TRACE event=pdt_release version=0 slot=3\n".join(lines))
    # A version check can be outside a switch window and belong to another PID.
    unchanged = json.loads((tmp_path / "1-ready0.json").read_text())
    unchanged.update(pid=31, old_role="decode", new_role="decode", start_ns=1, end_ns=5)
    (tmp_path / "noop.json").write_text(json.dumps(unchanged))
    report = summarize_training(tmp_path, log, 2, expect_reuse=True)
    assert report["unchanged_prepares"] == [unchanged]
    assert report["reuse"] == dict(
        rank_commits=8,
        hits=8,
        fallbacks=0,
        fallback_reasons={},
        reuse_regions=8 * 113,
        reuse_bytes=4 * 2001,
        batch_register_calls=0,
        batch_deregister_calls=0,
        issues=[],
    )
    assert all(len(epoch["prepares"]) == 3 for epoch in report["epochs"])
    assert "reuse" not in summarize_training(tmp_path, log, 2)


def test_training_reuse_keeps_noncritical_rank_fallback_evidence(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("\n".join(_cycle_trace(tmp_path, i, reuse=True) for i in (1, 2)))
    path = tmp_path / "2-worker0.json"
    worker = json.loads(path.read_text())
    worker["counters"] = dict(registration_reused=0, reuse_fallback_owners=1)
    for name in ("engine.batch_deregister", "engine.batch_register"):
        worker["functions"][name] = dict(calls=1, total_ns=0, self_ns=0)
    path.write_text(json.dumps(worker))
    report = summarize_training(tmp_path, log, 1, expect_reuse=True)
    assert report["epochs"][1]["critical_rank"] == 1
    evidence = report["reuse"]
    assert evidence["hits"] == 3 and evidence["rank_commits"] == 4
    assert evidence["fallbacks"] == 1 and evidence["fallback_reasons"] == {"owners": 1}
    assert evidence["batch_register_calls"] == evidence["batch_deregister_calls"] == 1
    assert "epoch 2 rank 0" in evidence["issues"][0]


def test_unchanged_training_preflight_cannot_hide_registration_or_replace_switch_evidence(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("\n".join(_cycle_trace(tmp_path, i, reuse=True) for i in (1, 2)))
    ready = tmp_path / "1-ready0.json"
    record = json.loads(ready.read_text())
    record.update(old_role="prefill", new_role="prefill")
    record["functions"]["engine.batch_register"] = dict(calls=1, total_ns=0, self_ns=0)
    (tmp_path / "noop.json").write_text(json.dumps(record))
    evidence = summarize_training(tmp_path, log, 1, expect_reuse=True)["reuse"]
    assert evidence["hits"] == 4 and evidence["batch_register_calls"] == 1
    assert "preflight changed registrations" in evidence["issues"][0]
    ready.unlink()
    with pytest.raises(ValueError, match="Incomplete TP coverage"):
        summarize_training(tmp_path, log, 1, expect_reuse=True)


@pytest.mark.parametrize(
    "case",
    [
        "engine.batch_register",
        "engine.batch_deregister",
        "register_bytes",
        "reuse_bytes",
        "engine_reused",
        "preflight",
        "missing",
        "reuse_fallback_layout",
        "join_timeouts",
    ],
)
def test_reuse_cannot_hide_missing_or_contradictory_rank_evidence(tmp_path, case):
    epoch = _reused_switch(tmp_path)
    path = tmp_path / ("1-ready0.json" if case == "preflight" else "1-worker0.json")
    record = json.loads(path.read_text())
    if case.startswith("engine."):
        record["functions"][case] = dict(calls=1, total_ns=0, self_ns=0)
    elif case == "missing":
        record["counters"].pop("registration_reused")
    elif case == "preflight":
        record["counters"]["deregister_regions"] = 1
    else:
        record["counters"][case] = int(case in ("register_bytes", "reuse_fallback_layout", "join_timeouts"))
    path.write_text(json.dumps(record))
    report = summarize(tmp_path, [epoch], 2, expect_reuse=True)
    assert report["epochs"][0]["critical_rank"] == 1
    assert "epoch 1 rank 0" in report["reuse"]["issues"][0]


def test_reuse_opt_in_targets_only_the_profiled_flex_service(monkeypatch, capsys):
    argv = ["--model", "m", "--input-ids", "i", "--rpc-host", "192.0.2.10", "--switch-mode", "rebalance"]
    monkeypatch.setenv(pd_service.REUSE_ENV, "1")
    with pytest.raises(SystemExit):
        pd_service.main(argv)
    pd_service.main([*argv, "--profile-switch"])
    services = json.loads(capsys.readouterr().out)["services"]
    for role, service in services.items():
        assert service["env"].get(pd_service.REUSE_ENV) == ("1" if role == "flex" else None)


def test_reuse_fallback_saves_evidence_before_rejecting_run(tmp_path, monkeypatch):
    def switch(children, services, changes, directory, epoch, timeout, *, timings):
        profiles = directory / "switch-profiles"
        timings.append(_reused_switch(profiles, epoch))
        if epoch == 2:
            path = profiles / "2-worker0.json"
            record = json.loads(path.read_text())
            record["counters"] = dict(registration_reused=0, reuse_fallback_layout=1)
            path.write_text(json.dumps(record))
        return 0

    monkeypatch.setenv(pd_service.REUSE_ENV, "1")
    monkeypatch.setattr(pd_service, "inputs", lambda args: ([1], {}))
    monkeypatch.setattr(pd_service, "reference_outputs", lambda *args: {})
    monkeypatch.setattr(pd_service, "running", lambda *args: nullcontext({}))
    monkeypatch.setattr(pd_service, "verify_topology", lambda *args: None)
    monkeypatch.setattr(pd_service, "switch_roles", switch)
    args = SimpleNamespace(
        log_dir=tmp_path,
        sglang_root=tmp_path,
        model=tmp_path,
        rpc_host="192.0.2.10",
        base_port=30000,
        bootstrap_port=8998,
        context_length=4096,
        reference_only=False,
        profile_switch=True,
        switch_mode="rebalance",
        switch_cycles=1,
        timeout=1,
        startup_timeout=1,
    )
    with pytest.raises(ValueError, match="Mooncake reuse verification failed"):
        pd_service.run(args)
    report = json.loads(next(tmp_path.glob("*/switch-profile.json")).read_text())
    assert report["reuse"]["hits"] == 3
    assert report["reuse"]["fallbacks"] == 1
    assert report["reuse"]["fallback_reasons"] == {"layout": 1}
