"""CPU acceptance tests for same-policy PD routing and single-use actor batches."""

import sys
from pathlib import Path

import pytest

from examples.qwen4_rl import launch
from examples.qwen4_rl.container.verify import SMOKE_BATCH, verify

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def events(mode, step=1):
    version = step - 1
    yield "generate_sequences summary: " + " ".join(f"{k}={v}" for k, v in SMOKE_BATCH.items())
    for phase in ("eval", "train"):
        yield f"UA_QWEN4_TRACE event=r3 phase={phase} rows=100 layers=40 topk=8"
    for slot in range(4):
        role = "prefill" if slot == 0 else "decode"
        for v in ([0, 1] if step == 1 else [step]):
            yield (
                f"UA_QWEN4_TRACE event=ipc role={role} replica=0 version={v} "
                f"buckets=2 leader_bytes=100 slot={slot}"
            )
            yield f"UA_QWEN4_TRACE event=pdt_resume version={v} slot={slot} role={role} elapsed_ns=200"
        yield f"UA_QWEN4_TRACE event=pdt_release version={version} slot={slot} role={role} elapsed_ns=100"
    previous = "decode"
    for phase, count in enumerate([8, 16, 8]):
        moving = mode == "cycle" and phase == 1
        new = "prefill" if moving else "decode"
        if phase:
            yield (
                f"UA_QWEN4_TRACE event=pdt_switch version={version} phase={phase} slot=3 "
                f"old={previous} new={new} drain_ns=100000000 switch_ns=200000000"
            )
        previous = new
        pairs = [(0, 1), (0, 2), (3, 1), (3, 2)] if moving else [(0, 1), (0, 2), (0, 3)]
        for i in range(count):
            p, d = pairs[i % len(pairs)]
            yield f"UA_QWEN4_TRACE event=pd_pair step={version} prefill_slot={p} decode_slot={d} phase={phase}"
    ids = [f"{i + 32 * version:032x}" for i in range(32)]
    for stage in ("planned", "written", "sampled", "dispatch", "trained"):
        ids.reverse()
        yield f"UA_QWEN4_TRACE event=pdt_keys step={step} stage={stage} ids={','.join(ids)}"
    for direction in ("to_train", "to_rollout"):
        yield f"UA_QWEN4_TRACE event=pdt_handoff step={step} direction={direction} elapsed_ns=500000000"
    fields = {
        "training/global_step": step,
        "rollout/moe/routed_experts_found": 1,
        "rollout/moe/routed_expert_assignments": 320,
        "actor/grad_norm": 0.3,
        "actor/loss": 0.15,
        "timing_s/update_actor": 2,
        "timing_s/update_weights": 0.5,
        "timing_s/step": 10 if step == 1 else 6,
        "timing_s/gen": 3,
        "response_length/mean": 5,
        "perf/total_num_tokens": 600,
    }
    for stat in ("trajectory_spans", "trajectory_staleness", "trajectory_staleness_worst"):
        for bound in ("min", "max"):
            fields[f"training/off_policy/{stat}/{bound}"] = int(stat == "trajectory_spans")
    yield f"step:{step} - " + " - ".join(f"{k}:{v}" for k, v in fields.items())


def report(tmp_path: Path, lines, mode="cycle", steps=1):
    path = tmp_path / "console.log"
    path.write_text("\n".join(lines), encoding="utf-8")
    return verify(path, "pd-train-" + mode, steps)


def policy_events(arm, *, step=1):
    for line in events("cycle", step):
        if "event=pd_pair " not in line and "event=pdt_switch " not in line:
            yield line
    v = step - 1
    moved = arm in ("fixed2", "predict")
    for i in range(64 + int(moved)):
        current = 2 if i and moved else 1
        target = 1 if i == 64 or not moved else 2
        forecast = arm == "predict" and i == 0
        reason = "train_restore" if i == 64 else "forecast" if forecast else arm
        yield (
            f"UA_QWEN4_TRACE event=pdt_decision version={v} phase={current - 1} decision_id={i + 1} "
            f"arm={arm} current={current} target={target} backlog_target={1 if forecast else target} "
            f"forecast_returns={float(forecast)} net_s=0.01 reason={reason}"
        )
        if current != target:
            old, new = ("decode", "prefill") if current == 1 else ("prefill", "decode")
            yield (
                f"UA_QWEN4_TRACE event=pdt_switch version={v} phase={current} slot=3 old={old} new={new} "
                "drain_ns=0 switch_ns=40000000"
            )
        if i < 64:
            p, d = (3 if i % 4 >= 2 else 0, 1 + i % 2) if moved else (0, 1 + i % 3)
            yield f"UA_QWEN4_TRACE event=pd_pair step={v} prefill_slot={p} decode_slot={d} phase={target - 1}"
    count = 2 * int(moved)
    yield (
        f"UA_QWEN4_TRACE event=pdt_closed version={v} arm={arm} requests=64 trajectories=32 tools=32 "
        f"switches={count} epoch={step * count}"
    )


@pytest.mark.parametrize("arm", ["fixed1", "fixed2", "backlog", "predict"])
def test_tool_policy_routes_and_training_audit(tmp_path, arm):
    log = tmp_path / "console.log"
    lines = list(policy_events(arm)) + list(policy_events(arm, step=2))
    log.write_text("\n".join(reversed(lines)), encoding="utf8")
    result = verify(log, "pd-train-cycle", 2, policy=arm)
    assert not result["issues"]
    assert result["pdt"]["policy"] == arm
    for row in result["pdt"]["rounds"]:
        assert row["forecast_switches"] == int(arm == "predict")
        assert row["membership"]["stages"]["trained"]["unique"] == 32
        assert row["closed"]["requests"] == 64
        assert len(row["transitions"]) == (2 if arm in ("fixed2", "predict") else 0)


@pytest.mark.parametrize("old,new", [
    ("tools=32", "tools=31"),
    ("requests=64", "requests=63"),
    ("epoch=2", "epoch=1"),
    ("decision_id=13 ", "decision_id=12 "),
    ("decode_slot=1 ", "decode_slot=3 "),
    ("arm=predict", "arm=backlog"),
    ("current=2 target=2", "current=1 target=2"),
    ("event=pdt_closed", "event=missing"),
])
def test_tool_policy_never_accepts_incomplete_control_evidence(tmp_path, old, new):
    log = tmp_path / "console.log"
    data = "\n".join(policy_events("predict"))
    assert old in data
    log.write_text(data.replace(old, new, 1), encoding="utf8")
    assert verify(log, "pd-train-cycle", 1, policy="predict")["issues"]


def test_trained_round_trip_requires_final_version_and_both_actors(tmp_path):
    import json

    log = tmp_path / "console.log"
    lines = list(events("cycle"))
    exports = [f"UA_QWEN4_TRACE event=pdt_snapshot version=1 slot={i} elapsed_ns=500000000" for i in range(2)]
    output = tmp_path / "reshard.json"
    stages = [
        ("tp4_source", 4, 0, ["trained/tp2_a", "trained/tp2_b"]),
        ("tp2_a", 2, 0, ["tp4_source"]),
        ("tp2_b", 2, 2, ["tp4_source"]),
        ("tp4_restored", 4, 0, ["tp2_a", "tp2_b"]),
    ]
    rows = [
        dict(stage=name, tp=tp, base_gpu_id=base, sources=sources, greedy_ids=[tp] * 4)
        for name, tp, base, sources in stages
    ]
    evidence = dict(success=True, version="1", trained_step=1, stages=rows)

    def check(extra):
        log.write_text("\n".join(lines + extra), encoding="utf-8")
        return verify(log, "pd-train-cycle", 1, reshard=True)

    assert check(exports)["issues"]
    output.write_text(json.dumps(evidence))
    assert not check(exports)["issues"]
    assert check(exports[:1])["issues"]
    assert check(exports + exports)["issues"]
    for key, value in (("version", "0"), ("trained_step", 2), ("success", False), ("stages", rows[:-1])):
        output.write_text(json.dumps({**evidence, key: value}))
        assert check(exports)["issues"]
    rows[-1]["greedy_ids"][1] += 1
    output.write_text(json.dumps(evidence))
    assert check(exports)["issues"]


def test_snapshot_launch_requires_explicit_cycle_step(tmp_path, monkeypatch, capsys):
    args = ["launch.py", "--pd", "--pd-switch", "cycle", "--smoke-dir", "demo", "--pdt-snapshot-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        launch.main()
    monkeypatch.setattr(sys, "argv", [*args, "--steps", "1"])
    launch.main()
    preview = capsys.readouterr().out
    assert "custom.qwen4_pdt_snapshot_step=1" in preview
    assert "custom.qwen4_pdt_snapshot_dir=" in preview


@pytest.mark.parametrize("mode", ["cycle", "static"])
def test_accepted_round(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.setenv("UA_QWEN4_PDT_REUSE_MOONCAKE", "1")
    monkeypatch.setenv("UA_QWEN4_ROLLOUT_HCCL_DEFAULT", "1")
    monkeypatch.setenv("SGLANG_NPU_TP_DIAGNOSTICS", "1")
    monkeypatch.setenv("SGLANG_NPU_IPC_SYNC", "1")
    monkeypatch.setenv("UA_QWEN4_PREWARM_TP", "1")
    monkeypatch.setenv("SGLANG_PD_SWITCH_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("ROLLOUT_GPU_MEM_UTIL", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["launch.py", "--pd", "--pd-switch", mode, "--smoke-dir", "demo", "--steps", "1"]
    )
    launch.main()
    preview = capsys.readouterr().out
    for option in ["GEN_TP=2", "ROLLOUT_GPU_MEM_UTIL=0.70", "PDTFramework", "PDTAdapter", "qwen4_pdt_mode=" + mode]:
        assert option in preview
    assert ("runtime_env.env_vars.SGLANG_PD_SWITCH_PROFILE_DIR=" in preview) == (mode == "cycle")
    assert ("custom.qwen4_pdt_reuse_mooncake=True" in preview) == (mode == "cycle")
    assert "env_vars.SGLANG_PD_MOONCAKE_REUSE=" not in preview
    assert ("custom.qwen4_rollout_hccl_default=True" in preview) == (mode == "cycle")
    assert ("engine_kwargs.sglang.pre_warm_nccl=True" in preview) == (mode == "cycle")
    for key in ("SGLANG_NPU_TP_DIAGNOSTICS", "SGLANG_NPU_IPC_SYNC"):
        assert (f"runtime_env.env_vars.{key}=${{oc.env:{key}}}" in preview) == (mode == "cycle")
    s = report(tmp_path, list(reversed(list(events(mode)))), mode)
    assert not s["issues"]
    assert s["pdt"]["all_steps"]["trajectories_per_s"] == 3.2
    assert s["pdt"]["all_steps"]["tokens_per_s"] == 60
    assert s["pdt"]["rounds"][0]["switch_s"] == 0.4
    assert s["pdt"]["rounds"][0]["membership"]["stages"]["dispatch"]["duplicates"] == 0
    assert "after_first_step" not in s["pdt"]


def test_replaced_trajectory_with_same_row_count(tmp_path):
    rows = [s.replace(f"{0:032x}", f"{1:032x}") if "stage=dispatch" in s else s for s in events("cycle")]
    s = report(tmp_path, rows)
    counts = s["pdt"]["rounds"][0]["membership"]["stages"]["dispatch"]
    assert counts["rows"] == 32 and counts["lost"] == counts["duplicates"] == 1
    assert s["issues"] and "all_steps" not in s["pdt"]


@pytest.mark.parametrize("marker", ["pdt_release", "pdt_resume version=1", "stage=trained", "pdt_handoff", "pdt_switch"])
def test_missing_or_duplicate_evidence(tmp_path, marker):
    rows = list(events("cycle"))
    event = next(s for s in rows if marker in s)
    assert report(tmp_path, rows + [event])["issues"]
    rows.remove(event)
    assert report(tmp_path, rows)["issues"]


def test_multiple_rounds_and_reuse(tmp_path):
    rows = [*events("cycle"), *events("cycle", 2)]
    s = report(tmp_path, rows, steps=2)
    assert not s["issues"]
    assert s["pdt"]["all_steps"]["trajectories_per_s"] == 4
    assert s["pdt"]["after_first_step"]["mean_step_s"] == 6
    reused = [s.replace(f"{32:032x}", f"{0:032x}") for s in rows]
    assert report(tmp_path, reused, steps=2)["issues"]
    assert report(tmp_path, events("static"))["issues"]
