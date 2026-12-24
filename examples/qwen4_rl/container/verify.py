"""Validate synchronous Qwen4 updates from the actual verl console log."""

import math
import re
from collections import Counter

TRACE = re.compile(r"UA_QWEN4_TRACE event=(ipc|r3) (.*)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SMOKE_BATCH = {
    "num_input_prompts": 16,
    "num_success_sessions": 32,
    "num_failed_sessions": 0,
    "num_success_outputs": 32,
    "num_unfinished_episodes": 0,
    "num_failed_uids": 0,
}


def _metrics(line):
    fields = {}
    for item in line.strip().split(" - "):
        key, _, value = item.partition(":")
        if value.startswith("np.") and "(" in value:
            value = value.split("(", 1)[1].rstrip(")")
        try:
            fields[key.strip()] = float(value)
        except ValueError:
            continue
    return fields


def verify(log, stage, expected_steps=2):
    """Require evidence of rollout routing and weight publication. Never infer success from exit status alone."""
    if expected_steps < 1:
        raise ValueError("expected_steps must be positive")
    expected_ids = range(1, expected_steps + 1)
    steps = {}
    published = set()
    phases = Counter()
    batches = []
    issues = []
    with log.open(encoding="utf-8", errors="replace") as source:
        for raw in source:
            line = ANSI.sub("", raw)
            if "generate_sequences summary:" in line:
                summary = line.split("generate_sequences summary:", 1)[1].partition("failure_reasons=")[0]
                batch = {k: int(v) for k, v in re.findall(r"\b(num_\w+)=(\d+)(?=\s|$)", summary)}
                batches.append(batch)
                for key, expected in SMOKE_BATCH.items():
                    if batch.get(key) != expected:
                        issues.append(f"Rollout batch {len(batches)} expected {key}={expected}, saw {batch.get(key)}")
            if "training/global_step:" in line:
                fields = _metrics(line)
                step = fields.get("training/global_step")
                if step in expected_ids:
                    if step in steps:
                        issues.append(f"Duplicate training step {int(step)}")
                    steps[int(step)] = fields
                else:
                    issues.append(f"Unexpected training step {step}")
            if trace := TRACE.search(line):
                detail = dict(re.findall(r"(\w+)=(\w+)", trace.group(2)))
                try:
                    if trace.group(1) == "r3":
                        if detail.get("layers") == "40" and detail.get("topk") == "8" and int(detail["rows"]) > 0:
                            phases[detail["phase"]] += 1
                    elif int(detail["buckets"]) > 0 and int(detail["leader_bytes"]) > 0:
                        published.add((detail["role"], int(detail["replica"]), int(detail["version"])))
                except (KeyError, ValueError):
                    issues.append(f"Incomplete {trace.group(1)} trace")
    if len(batches) != expected_steps:
        issues.append(f"Expected {expected_steps} rollout summaries, saw {len(batches)}")
    kept = {}
    for step in expected_ids:
        if step not in steps:
            issues.append(f"Missing step {step}")
            continue
        fields = steps[step]
        expected = {"rollout/moe/routed_experts_found": 1}
        for stat, target in [("trajectory_spans", 1), ("trajectory_staleness", 0), ("trajectory_staleness_worst", 0)]:
            for bound in ("min", "max"):
                expected[f"training/off_policy/{stat}/{bound}"] = target
        positive = ["timing_s/update_actor", "timing_s/update_weights", "rollout/moe/routed_expert_assignments"]
        finite = ["actor/grad_norm", "actor/loss" if "actor/loss" in fields else "actor/pg_loss"]
        finite.extend(key for key in ("critic/rewards/mean", "timing_s/step", "timing_s/gen") if key in fields)
        kept[step] = {}
        for key in [*expected, *positive, *finite]:
            value = fields.get(key, math.nan)
            if (
                not math.isfinite(value)
                or (key in expected and value != expected[key])
                or (key in positive and value <= 0)
            ):
                issues.append(f"Step {step} invalid or absent {key}={value}")
            else:
                kept[step][key] = value
    if not any(s.get("actor/grad_norm", 0) > 0 for s in kept.values()):
        issues.append("No nonzero actor gradient observed")
    for phase in ("train", "eval"):
        if phases[phase] != expected_steps:
            issues.append(f"Expected {expected_steps} R3 {phase} input traces, saw {phases[phase]}")
    replicas = {"sglang": [("combined", 0), ("combined", 1)], "pd-train": [("prefill", 0), ("decode", 0)]}
    for role, replica in replicas.get(stage, []):
        for version in range(expected_steps + 1):
            if (role, replica, version) not in published:
                issues.append(f"No successful publication for {role} replica {replica} v{version}")
    return {
        "expected_steps": expected_steps,
        "zero_gradient_steps": [i for i, s in kept.items() if s.get("actor/grad_norm") == 0],
        "steps": kept,
        "rollout_batches": batches,
        "r3_input_phases": dict(phases),
        "ipc": sorted(published),
        "issues": issues,
    }
