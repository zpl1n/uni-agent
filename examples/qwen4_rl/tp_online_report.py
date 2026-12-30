"""Compare complete trajectories per wall second on eight devices.

Switch counts exclude terminal restores, directional counts include them. Gains
are fractions. Paired wins are a guard against outliers, not a significance test.
The optional fixed TP2 control isolates the benefit of waiting for a peer.
"""

import math
import re

FIXED = ("fixed4", "fixed2")
ARMS = (*FIXED, "backlog", "predict")
PAIRED = "fixed2_pair"


def _check(row):
    if (
        not isinstance(row, dict)
        or row.get("error")
        or any(row.get(k, True) is not True for k in ("success", "completed", "finished", "valid"))
    ):
        raise ValueError("Invalid or failed record")


def _seconds(row):
    value = row.get("wall_s")
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected positive, finite elapsed seconds")
    return value


def _plan(run):
    rows = run.get("trajectories")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing trajectories")
    plan = {}
    for row in rows:
        _check(row)
        uid, turns = row.get("uid"), row.get("turns")
        if not isinstance(uid, str) or not uid.strip() or uid in plan or type(turns) is not int or turns < 1:
            raise ValueError("Invalid or duplicate trajectory")
        plan[uid] = turns
    return plan


def _serve(event, plan, cursor, evidence):
    # All lanes in a wave start together. Consecutive turns of one session
    # cannot run in parallel, even if they appear in ascending order.
    seen = set()
    for rid, digest, tokens in zip(event["rids"], event["inputs"], event["tokens"], strict=True):
        if not isinstance(rid, str):
            raise ValueError("Invalid request ID")
        uid = rid.rpartition(".")[0]
        if uid in seen or uid not in plan or cursor[uid] >= plan[uid] or rid != f"{uid}.{cursor[uid]}":
            raise ValueError(f"Unexpected, repeated or out-of-order turn {rid}")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid input digest for {rid}")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"Invalid output tokens for {rid}")
        evidence[rid] = digest, tokens, event["tp"]
        seen.add(uid)
        cursor[uid] += 1


def _replay(run, plan, evidence):
    arm, wall, events = run["arm"], _seconds(run), run.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("Missing event stream")
    initial = tp = 2 if arm in ("fixed2", PAIRED) else 4
    cursor = dict.fromkeys(plan, 0)
    switches, restores, services, waits = [], [], [], []
    interventions = forecast_layout_changes = paired_after_wait = 0
    served = set()
    directions = {2: 0, 4: 0}
    for i, event in enumerate(events):
        _check(event)
        elapsed = _seconds(event)
        target, kind, changed = event.get("tp"), event.get("kind"), event.get("intervention")
        if type(target) is not int or target not in (2, 4):
            raise ValueError("Invalid TP")
        if type(changed) is not bool or (changed and (arm not in ("predict", PAIRED) or kind == "restore")):
            raise ValueError("Invalid forecast intervention")
        interventions += changed
        if not all(isinstance(event.get(k), list) for k in ("rids", "inputs", "tokens")):
            raise ValueError("Missing event payload")
        pairing = event.get("pairing", False)
        if pairing is not False:
            if arm not in ("predict", PAIRED) or kind != "serve" or not isinstance(pairing, dict):
                raise ValueError("Invalid pairing event")
            wait = pairing.get("wait_s")
            if type(wait) not in (int, float) or not math.isfinite(wait) or wait < 0:
                raise ValueError("Invalid pairing wait")
            waits.append(wait)
            paired_after_wait += len(event["rids"]) == 2
        if kind == "serve":
            if target != tp or not 1 <= len(event["rids"]) <= 4 // tp:
                raise ValueError("Wrong layout or lane count")
            _serve(event, plan, cursor, evidence)
            services.append(elapsed)
            served.add(tp)
        elif kind in ("switch", "restore"):
            if arm in (*FIXED, PAIRED) or target == tp or event["rids"] or event["inputs"] or event["tokens"]:
                raise ValueError("Invalid layout change")
            if kind == "restore" and (i != len(events) - 1 or target != initial):
                raise ValueError("Invalid terminal restore")
            (switches if kind == "switch" else restores).append(elapsed)
            forecast_layout_changes += kind == "switch" and changed
            tp = target
            directions[tp] += 1
        else:
            raise ValueError("Unknown event kind")
    if tp != initial or cursor != plan:
        raise ValueError("Incomplete trajectories or missing layout restoration")
    if math.fsum(services + switches + restores + waits) > wall + 1e-8:
        raise ValueError("Run wall clock does not cover service, waits, switches and restoration")
    return dict(
        wall_s=wall,
        switches=len(switches),
        switch_s=math.fsum(switches),
        restores=len(restores),
        restore_s=math.fsum(restores),
        service_s=math.fsum(services),
        tp4_to_tp2=directions[2],
        tp2_to_tp4=directions[4],
        interventions=interventions,
        forecast_layout_changes=forecast_layout_changes,
        waits=len(waits),
        wait_s=math.fsum(waits),
        paired_after_wait=paired_after_wait,
        intervention_rounds=int(interventions > 0),
        both_layout_rounds=int(len(served) == 2),
    )


def _differences(reference, evidence, arm, index):
    """Keep diagnostic timings on token divergence, including changed follow-up prompts."""
    divergent = set()
    for rid, (digest, tokens, tp) in evidence.items():
        uid = rid.rpartition(".")[0]
        prompt, expected, _ = reference[rid]
        if prompt != digest and uid not in divergent:
            raise ValueError(f"Unexplained input mismatch for {rid}")
        if tokens != expected:
            divergent.add(uid)
        if digest != prompt or tokens != expected:
            yield dict(
                arm=arm,
                round=index,
                tp=tp,
                rid=rid,
                reference_arm="fixed4",
                reference_round=0,
                input_changed=digest != prompt,
                output_changed=tokens != expected,
                expected_tokens=expected,
                actual_tokens=tokens,
            )


def _aggregate(rows, n):
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    total.update(
        trajectories=n * len(rows),
        trajectories_per_s=n * len(rows) / total["wall_s"],
        wall_s_by_round=[r["wall_s"] for r in rows],
        trajectories_per_s_by_round=[n / r["wall_s"] for r in rows],
    )
    return total


def _compare(ref, pred, eligible):
    # Both arms have the same validated trajectory count in every round.
    pairs = [(b - p) / p for b, p in zip(ref["wall_s_by_round"], pred["wall_s_by_round"], strict=True)]
    gain = (ref["wall_s"] - pred["wall_s"]) / pred["wall_s"]
    wins = sum(g > 0 for g in pairs)
    ties = pairs.count(0)
    return dict(
        gain=gain,
        paired_gains=pairs,
        wins=wins,
        ties=ties,
        losses=len(pairs) - wins - ties,
        meets_target=eligible and gain > 0 and wins > len(pairs) / 2,
    )


def summarize(runs, rounds, *, paired_control=False):
    """Require exactly one run per arm per round and identical per-turn evidence."""
    if type(paired_control) is not bool:
        raise ValueError("Expected a boolean paired control flag")
    names = (*ARMS, PAIRED) if paired_control else ARMS
    if type(rounds) is not int or rounds < 1 or not isinstance(runs, list) or len(runs) != len(names) * rounds:
        raise ValueError(f"Expected {len(names)} runs for each requested round")
    rows = {arm: {} for arm in names}
    plan, evidence = None, {}
    for run in runs:
        _check(run)
        arm, index = run.get("arm"), run.get("round")
        if arm not in names or type(index) is not int or not 0 <= index < rounds or index in rows[arm]:
            raise ValueError("Invalid or duplicate arm and round")
        current = _plan(run)
        if plan is None:
            plan = current
        elif current != plan:
            raise ValueError("Mismatched trajectory sets or turn counts")
        evidence[arm, index] = {}
        rows[arm][index] = _replay(run, plan, evidence[arm, index])

    mismatches = [
        diff
        for (arm, index), observed in evidence.items()
        for diff in _differences(evidence["fixed4", 0], observed, arm, index)
    ]
    arms = {arm: _aggregate([by_id[i] for i in range(rounds)], len(plan)) for arm, by_id in rows.items()}
    pred = arms["predict"]
    comparisons = {f"vs_{name}": _compare(arms[name], pred, not mismatches) for name in ARMS if name != "predict"}
    enough = rounds >= len(ARMS) and rounds % len(ARMS) == 0
    active = pred["intervention_rounds"] > rounds / 2 and pred["both_layout_rounds"] > 0
    if mismatches:
        status = "inconsistent"
    elif not enough:
        status = "insufficient_samples"
    elif active and all(c["meets_target"] for c in comparisons.values()):
        status = "success"
    else:
        status = "target_not_met"
    result = dict(
        rounds=rounds,
        sufficient_samples=enough,
        best_fixed=min(FIXED, key=lambda name: arms[name]["wall_s"]),
        arms=arms,
        comparisons=comparisons,
        consistent=not mismatches,
        mismatches=mismatches,
        success=status == "success",
        status=status,
    )
    # A faster paired control must not change the original four-arm verdict.
    if paired_control:
        control = _compare(arms[PAIRED], pred, enough and not mismatches)
        comparisons[f"vs_{PAIRED}"] = control
        result["beats_paired_fixed"] = control["meets_target"]
    return result
