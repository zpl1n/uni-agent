"""Validate synchronous Qwen4 updates from the actual verl console log."""

import json
import math
import re
from collections import Counter

if __package__:
    from .pdt_report import PDT_STAGES, RoundReport
else:
    from pdt_report import PDT_STAGES, RoundReport

TRACE = re.compile(r"UA_QWEN4_TRACE event=(ipc|r3|pd_pair) (.*)")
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


def _verify_reshard(path, step, exports, issues):
    expected = [
        ("tp4_source", 4, 0, ["trained/tp2_a", "trained/tp2_b"]),
        ("tp2_a", 2, 0, ["tp4_source"]),
        ("tp2_b", 2, 2, ["tp4_source"]),
        ("tp4_restored", 4, 0, ["tp2_a", "tp2_b"]),
    ]
    if sorted(exports) != [(step, 0), (step, 1)] or any(t <= 0 for t in exports.values()):
        issues.append("Missing PDT training snapshots or incorrect export versions")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["success"] is not True or report["version"] != str(step) or report["trained_step"] != step:
            raise ValueError("Expected the final published training version")
        stages = report["stages"]
        if [(s["stage"], s["tp"], s["base_gpu_id"], s["sources"]) for s in stages] != expected:
            raise ValueError("Incomplete trained TP round trip")
        tokens = {}
        for row in stages:
            ids = row["greedy_ids"]
            if len(ids) != 4 or any(type(i) is not int or i < 0 for i in ids) or tokens.setdefault(row["tp"], ids) != ids:
                raise ValueError("Invalid or divergent same-TP greedy results")
        return {**report, "snapshot_s_by_slot": {slot: ns / 1e9 for (_, slot), ns in exports.items()}}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        issues.append(f"Invalid trained TP evidence: {exc}")
        return {"success": False}


def verify(log, stage, expected_steps=2, *, weight_ipc="device", reshard=False, policy=None):
    if policy is not None and stage != "pd-train-cycle":
        raise ValueError("PDT policy requires pd-train-cycle")
    """Require evidence of rollout routing and weight publication. Never infer success from exit status alone."""
    if expected_steps < 1:
        raise ValueError("expected_steps must be positive")
    expected_ids = range(1, expected_steps + 1)
    steps = {}
    published = set()
    phases = Counter()
    pairs = Counter()
    slots = set()
    transports = set()
    batches = []
    issues = []
    exports = {}
    pdt = RoundReport(stage, expected_steps, issues, policy=policy) if stage in PDT_STAGES else None
    with log.open(encoding="utf-8", errors="replace") as source:
        for raw in source:
            line = ANSI.sub("", raw)
            if pdt and "UA_QWEN4_TRACE event=pdt_snapshot " in line:
                match = re.search(r"event=pdt_snapshot version=(\d+) slot=(\d+) elapsed_ns=(\d+)\b", line)
                if not reshard or not match:
                    issues.append("Unexpected or malformed PDT snapshot")
                else:
                    version, slot, duration = map(int, match.groups())
                    if (version, slot) in exports:
                        issues.append("Duplicate PDT snapshot export")
                    exports[version, slot] = duration
            elif pdt and "UA_QWEN4_TRACE event=" in line:
                pdt.observe(line)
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
                    if trace.group(1) == "pd_pair":
                        pairs[int(detail["step"]), int(detail["prefill_slot"]), int(detail["decode_slot"])] += 1
                    elif trace.group(1) == "r3":
                        if detail.get("layers") == "40" and detail.get("topk") == "8" and int(detail["rows"]) > 0:
                            phases[detail["phase"]] += 1
                    elif int(detail["buckets"]) > 0 and int(detail["leader_bytes"]) > 0:
                        published.add((detail["role"], int(detail["replica"]), int(detail["version"])))
                        transports.add(detail.get("transport", "device"))
                        if stage.startswith("pd-train-"):
                            slots.add((int(detail["slot"]), int(detail["version"])))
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
        if pdt:
            positive.extend(["timing_s/step", "timing_s/gen", "perf/total_num_tokens", "response_length/mean"])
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
    if pdt or stage in {"pd-train-swap", "pd-train-rebalance"}:
        if transports != {weight_ipc}:
            issues.append(f"Expected weight IPC {weight_ipc}, saw {sorted(transports)}")
        size = 2 if stage == "pd-train-swap" else 4
        expected_slots = {(slot, version) for slot in range(size) for version in range(expected_steps + 1)}
        if slots != expected_slots:
            issues.append(f"Missing or unexpected IPC slot versions: {sorted(expected_slots ^ slots)}")
        if (not pdt and expected_steps < 2) or {key[0] for key in pairs} != set(range(expected_steps)):
            issues.append("Missing or unexpected PD routing versions")
        # PDT has multiple layouts per version, checked by RoundReport.
        for version in range(expected_steps if not pdt else 0):
            prefill = {0}
            if version % 2:
                prefill = {1} if size == 2 else {0, 3}
            expected_pairs = {(p, d) for p in prefill for d in set(range(size)) - prefill}
            actual = {(p, d): n for (v, p, d), n in pairs.items() if v == version}
            if set(actual) != expected_pairs or sum(actual.values()) != SMOKE_BATCH["num_success_outputs"]:
                issues.append(f"Unexpected PD routes at v{version}: {actual}")
        replicas[stage] = replicas["pd-train"]
    for role, replica in replicas.get(stage, []):
        for version in range(expected_steps + 1):
            if (role, replica, version) not in published:
                issues.append(f"No successful publication for {role} replica {replica} v{version}")
    evidence = {}
    if reshard:
        if stage != "pd-train-cycle":
            issues.append("Training snapshots require a PDT cycle")
        evidence["reshard"] = _verify_reshard(log.parent / "reshard.json", expected_steps, exports, issues)
    return {
        **evidence,
        **({"pdt": pdt.finish(kept)} if pdt else {}),
        "expected_steps": expected_steps,
        "zero_gradient_steps": [i for i, s in kept.items() if s.get("actor/grad_norm") == 0],
        "steps": kept,
        "rollout_batches": batches,
        "r3_input_phases": dict(phases),
        "ipc": sorted(published),
        "ipc_slots": sorted(slots),
        "weight_ipc": sorted(transports),
        "pd_pairs": sorted((*key, count) for key, count in pairs.items()),
        "issues": issues,
    }
