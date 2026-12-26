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


@pytest.mark.parametrize("mode", ["cycle", "static"])
def test_accepted_round(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.delenv("ROLLOUT_GPU_MEM_UTIL", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["launch.py", "--pd", "--pd-switch", mode, "--smoke-dir", "demo", "--steps", "1"]
    )
    launch.main()
    preview = capsys.readouterr().out
    for option in ["GEN_TP=2", "ROLLOUT_GPU_MEM_UTIL=0.70", "PDTFramework", "PDTAdapter", "qwen4_pdt_mode=" + mode]:
        assert option in preview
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
