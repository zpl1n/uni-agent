"""Controller and TP scheduler clocks for in-place PD role changes."""

import json

import pytest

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


def _cycle_trace(directory, index):
    row = _switch(directory, index)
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
