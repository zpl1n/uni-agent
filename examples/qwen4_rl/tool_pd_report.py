"""Check four paired schedules before comparing completed tool trajectories per second.

The denominator is the full wall time, including tools, draining and role switches.
Gain is a fraction (0.1 means 10%). A live benefit needs three or more paired
repeats, a positive aggregate gain at least min_gain and a majority of wins
against both baselines. This is an acceptance criterion, not a significance test.
"""

import math
import re
from statistics import median

if __package__:
    from .longtail_workload import digest
else:
    from longtail_workload import digest

FIXED = ("fixed_1p2d", "fixed_2p1d")
ARMS = (*FIXED, "backlog", "predict")
MIN_REPEATS = 3
LOGPROB_ATOL = 1e-4


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_row(row, label):
    if (
        not isinstance(row, dict)
        or row.get("error")
        or any(row.get(key, True) is not True for key in ("success", "finished", "completed", "valid"))
    ):
        raise ValueError(f"Missing, failed or unfinished {label}")


def _requests(workload):
    if not isinstance(workload, list) or not workload:
        raise ValueError("A nonempty workload is required")
    requests, groups = {}, {}
    for row in workload:
        _check_row(row, "workload row")
        rid, uid, sid = (row.get(key) for key in ("request_id", "uid", "session_id"))
        if not _text(rid) or rid in requests or not _text(uid) or type(sid) is not int or sid not in (0, 1):
            raise ValueError("Invalid or duplicate request ID, UID or session")
        ids, turns = row.get("input_ids"), row.get("turns")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError(f"Invalid prompt for {rid}")
        sessions = groups.setdefault(uid, {})
        if sid in sessions:
            raise ValueError(f"Repeated session for {uid}")
        sessions[sid] = ids
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"Missing turn plan for {rid}")
        for turn in turns:
            _check_row(turn, "planned turn")
            budget, delay, result = (turn.get(k) for k in ("budget", "delay_s", "result_tokens"))
            if (
                type(budget) is not int
                or budget < 1
                or "tool" not in turn
                or (turn["tool"] is not None and not _text(turn["tool"]))
                or not _number(delay)
                or delay < 0
                or type(result) is not int
                or result < 0
            ):
                raise ValueError(f"Invalid turn plan for {rid}")
        requests[rid] = row
    for uid, sessions in groups.items():
        if len(sessions) != 2 or sessions[0] != sessions[1]:
            raise ValueError(f"Expected two sessions with a shared prompt for {uid}")
    return requests


def _check_turn(turn, key, budget, version, evidence):
    _check_row(turn, f"turn {key}")
    hashes = turn.get("output_sha256"), turn.get("routes_sha256")
    if turn.get("version") != version or not all(
        isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes
    ):
        raise ValueError(f"Invalid version or token/R3 digest for {key}")
    probs = turn.get("logprobs")
    if not isinstance(probs, list) or len(probs) != budget or not all(map(_number, probs)):
        raise ValueError(f"Missing, truncated or nonfinite logprobs for {key}")
    if key not in evidence:
        evidence[key] = hashes, probs.copy(), probs.copy()
        return 0.0
    expected, low, high = evidence[key]
    if hashes != expected:
        raise ValueError(f"Token or R3 mismatch for {key}")
    # Compare extremes, so two values on opposite sides of the first observation
    # cannot each pass while disagreeing with one another by twice the tolerance.
    delta = 0.0
    for i, value in enumerate(probs):
        low[i] = min(low[i], value)
        high[i] = max(high[i], value)
        delta = max(delta, high[i] - low[i])
    if delta > LOGPROB_ATOL and not math.isclose(delta, LOGPROB_ATOL, rel_tol=0, abs_tol=1e-15):
        raise ValueError(f"Logprob mismatch for {key}: {delta:g}")
    return delta


def _check_trajectories(run, requests, evidence):
    trajectories = run.get("trajectories")
    if not isinstance(trajectories, list) or len(trajectories) != len(requests):
        raise ValueError("Wrong trajectory count")
    pending = set(requests)
    delta = 0.0
    for row in trajectories:
        _check_row(row, "trajectory")
        rid = row.get("request_id")
        if not _text(rid) or rid not in pending:
            raise ValueError("Duplicate or unknown trajectory")
        pending.remove(rid)
        req = requests[rid]
        if (
            row.get("uid") != req["uid"]
            or type(row.get("session_id")) is not int
            or row["session_id"] != req["session_id"]
            or row.get("version") != run["version"]
        ):
            raise ValueError(f"Wrong UID, session or version for {rid}")
        turns = row.get("turns")
        if not isinstance(turns, list) or len(turns) != len(req["turns"]):
            raise ValueError(f"Wrong turn count for {rid}")
        for i, turn in enumerate(turns):
            diff = _check_turn(turn, (rid, i), req["turns"][i]["budget"], row["version"], evidence)
            delta = max(delta, diff)
    return delta


def _check_timing(run, tool_floor_s):
    wall, drain, switch, count = (run.get(k) for k in ("wall_s", "drain_s", "switch_s", "switches"))
    if (
        not all(map(_number, (wall, drain, switch)))
        or wall <= 0
        or wall + 1e-8 < tool_floor_s
        or drain < 0
        or switch < 0
        or drain + switch > wall + 1e-9
        or type(count) is not int
        or count < 0
        or (run["arm"] in FIXED and count)
        or (not count and switch > 0)
    ):
        raise ValueError(f"Invalid timings or switch count for {run['arm']}")


def _aggregate(rows, n):
    wall = math.fsum(row["wall_s"] for row in rows)
    total = len(rows) * n
    return dict(
        complete_groups=total // 2,
        trajectories=total,
        wall_s=wall,
        drain_s=math.fsum(row["drain_s"] for row in rows),
        switch_s=math.fsum(row["switch_s"] for row in rows),
        switches=sum(row["switches"] for row in rows),
        trajectories_per_s=total / wall,
        wall_s_by_repeat=[row["wall_s"] for row in rows],
        trajectories_per_s_by_repeat=[n / row["wall_s"] for row in rows],
    )


def _compare(arms, baseline, min_gain):
    ref, pred = arms[baseline], arms["predict"]
    # Equal valid counts per arm and repeat, hence speedup = reference time / prediction time.
    gain = (ref["wall_s"] - pred["wall_s"]) / pred["wall_s"]
    paired = [
        (before - after) / after
        for before, after in zip(ref["wall_s_by_repeat"], pred["wall_s_by_repeat"], strict=True)
    ]
    wins = sum(value > 0 for value in paired)
    ties = paired.count(0)
    return dict(
        baseline=baseline,
        gain=gain,
        paired_gains=paired,
        median_paired_gain=median(paired),
        wins=wins,
        ties=ties,
        losses=len(paired) - wins - ties,
        meets_target=gain > 0 and gain >= min_gain and wins > len(paired) / 2,
    )


def summarize(workload: list[dict], runs: list[dict], *, min_gain: float = 0.0) -> dict:
    """Reject any invalid run. A valid experiment may show no throughput benefit."""
    if not _number(min_gain) or min_gain < 0:
        raise ValueError("Expected a finite nonnegative gain threshold")
    requests = _requests(workload)
    if not isinstance(runs, list) or not runs:
        raise ValueError("No runs to compare")
    # Tools from different sessions may overlap. Within each session every
    # delay, including a terminal submit, lies on its serial execution path.
    tool_floor_s = max(math.fsum(turn["delay_s"] for turn in row["turns"]) for row in workload)
    sha = digest(workload)
    batches = {arm: {} for arm in ARMS}
    evidence = {}
    max_diff = 0.0
    backend = version = None
    for run in runs:
        _check_row(run, "run")
        arm, repeat = run.get("arm"), run.get("repeat")
        if arm not in ARMS or type(repeat) is not int or repeat < 0 or repeat in batches[arm]:
            raise ValueError("Unknown arm or invalid/duplicate repeat")
        if version is None:
            version, backend = run.get("version"), run.get("backend")
            if not _text(version) or version in ("default", "None") or backend not in ("sim", "live"):
                raise ValueError("Expected an explicit policy version and sim or live backend")
        if run.get("workload_sha256") != sha or run.get("version") != version or run.get("backend") != backend:
            raise ValueError("Mixed workloads, policy versions or backends")
        _check_timing(run, tool_floor_s)
        max_diff = max(max_diff, _check_trajectories(run, requests, evidence))
        batches[arm][repeat] = run

    repeats = len(batches["predict"])
    if not repeats or any(set(batch) != set(range(repeats)) for batch in batches.values()):
        raise ValueError("Each repeat must contain all four arms with contiguous IDs from zero")
    arms = {arm: _aggregate([batch[i] for i in range(repeats)], len(requests)) for arm, batch in batches.items()}
    best = min(FIXED, key=lambda name: arms[name]["wall_s"])
    comparisons = {
        "vs_fixed": _compare(arms, best, min_gain),
        "vs_backlog": _compare(arms, "backlog", min_gain),
    }
    enough = repeats >= MIN_REPEATS
    meets_target = all(pair["meets_target"] for pair in comparisons.values())
    if backend == "sim":
        status = "simulation"
    elif not enough:
        status = "insufficient_samples"
    elif not meets_target:
        status = "target_not_met"
    else:
        status = "success"
    return dict(
        backend=backend,
        workload_sha256=sha,
        version=version,
        repeats=repeats,
        min_gain=min_gain,
        min_repeats=MIN_REPEATS,
        sufficient_samples=enough,
        tool_floor_s=tool_floor_s,
        best_fixed=best,
        arms=arms,
        comparisons=comparisons,
        max_abs_logprob_diff=max_diff,
        status=status,
        success=status == "success",
    )
