"""Replay fixed long-tail bursts on two already-running TP2 engines."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

if __package__:
    from . import fast_lane_bench, fast_lane_client, longtail_report, longtail_workload
else:
    import fast_lane_bench
    import fast_lane_client
    import longtail_report
    import longtail_workload

ARMS = ("baseline", "fast1", "fast2", "fast3")
SUITES = ("compact", "default", "all")
CONCURRENCY = 4
THRESHOLD = 256


def build_matrix(suite="compact", repeats=1, seed=42):
    """Use exact group counts and hold each case's inputs fixed across all replays."""
    if suite not in SUITES or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a known suite and positive integer repeats")
    workloads = {}
    if suite in ("compact", "all"):
        for long_groups in (2, 3):
            for limit in (64, 128):
                workloads[f"long{long_groups}-tokens{limit}"] = longtail_workload.build_workload(
                    groups=8, seed=seed, budgets=(8, 24, limit), mix=(7 - long_groups, 1, long_groups)
                )
    if suite in ("default", "all"):
        workloads["default"] = longtail_workload.build_workload(seed=seed)

    schedule = []
    for repeat in range(repeats):
        # Rotate the first arm across cases, and mirror every second replay.
        for i, case in enumerate(workloads):
            shift = (i + repeat // 2) % len(ARMS)
            arms = ARMS[shift:] + ARMS[:shift]
            for arm in reversed(arms) if repeat % 2 else arms:
                ordinal = len(schedule) + 1
                schedule.append(
                    dict(
                        ordinal=ordinal,
                        case=case,
                        repeat=repeat + 1,
                        arm=arm,
                        stem=f"{ordinal:03d}-{case}-r{repeat + 1}-{arm}",
                    )
                )
    return workloads, schedule


def _workload_info(rows):
    counts = Counter(row["bucket"] for row in rows)
    return {
        "workload_sha256": longtail_workload.digest(rows),
        "groups": len(rows) // 2,
        "groups_by_bucket": {k: n // 2 for k, n in counts.items()},
        "budgets": {row["bucket"]: row["max_new_tokens"] for row in rows},
        "output_tokens": sum(row["max_new_tokens"] for row in rows),
    }


def _timeline(rows):
    """Client HTTP calls in flight, not device batch sizes. Tokens arrive on response completion."""
    events = defaultdict(Counter)
    for row in rows:
        stage = row["stages"]["generate"]
        start, end = stage["start_s"], stage["end_s"]
        if not row["queued_s"] <= start < end <= row["end_s"]:
            raise ValueError("Invalid HTTP stage timing")
        lane = row["lane"] + "_inflight"
        events[row["queued_s"]]["waiting"] += 1
        events[start]["waiting"] -= 1
        events[start][lane] += 1
        events[end][lane] -= 1
        events[end]["completed"] += 1
        events[end]["returned_output_tokens"] += len(row["output_ids"])
    state = Counter(waiting=0, regular_inflight=0, fast_inflight=0, completed=0, returned_output_tokens=0)
    curve = []
    for at, delta in sorted(events.items()):
        # Collapse tied events before reading peaks (half-open request intervals).
        state.update(delta)
        curve.append(dict(at_s=at, **state))
    return curve


def _measure(workload, item, directory, regular_url, fast_url, policy_version, timeout):
    limit = ARMS.index(item["arm"])
    rows = fast_lane_client.benchmark(
        workload,
        regular_urls=[regular_url] if limit else [regular_url, fast_url],
        fast_url=fast_url if limit else None,
        mode="rules" if limit else "baseline",
        concurrency=CONCURRENCY,
        fast_concurrency=limit or 1,  # ignored by the FIFO baseline
        threshold=THRESHOLD,
        policy_version=policy_version,
        ignore_eos=True,
        timeout=timeout,
    )
    stem = item["stem"]
    fast_lane_bench.write_rows(directory / f"{stem}.jsonl", rows)
    report = longtail_report.summarize(workload, rows)
    curve = _timeline(rows) if report["valid"] else []
    peak = max((r["regular_inflight"] + r["fast_inflight"] for r in curve), default=None)
    fast_peak = max((r["fast_inflight"] for r in curve), default=None)
    counts = Counter(row["lane"] for row in rows)
    slots = {r["slot"] for r in rows if r["lane"] == "regular"}
    valid = (
        report["valid"]
        and report["policy_version"] == policy_version
        and report["concurrency"] == CONCURRENCY
        and report["ignore_eos"] is True
        and peak <= CONCURRENCY
        and fast_peak <= limit
        and slots == ({0} if limit else {0, 1})
        and set(counts) == ({"regular", "fast"} if limit else {"regular"})
        and all(r["lane"] != "fast" or r["bucket"] == "long" for r in report["per_request"].values())
    )
    run = dict(
        **item,
        valid=valid,
        fast_limit=limit,
        lane_counts={lane: counts[lane] for lane in ("regular", "fast")},
        spillover=sum(r.get("decision") == "spillover" for r in rows),
        peak_inflight=peak,
        peak_fast_inflight=fast_peak,
        **{
            k: report[k]
            for k in (
                "complete_groups",
                "wall_s",
                "output_tokens",
                "output_tokens_per_s",
                "total_tokens_per_s",
                "tail_wait_s",
            )
        },
    )
    _write_json(directory / f"{stem}.json", dict(run=run, timeline=curve, report=report))
    return run, report


def _summary(plan, runs, reports):
    """Pair by case and repeat even if the baseline ran last. Never pool unlike workloads."""
    comparisons = []
    grouped = defaultdict(list)
    for run in runs:
        key = run["case"], run["repeat"]
        if not run["valid"] or run["arm"] == "baseline" or (*key, "baseline") not in reports:
            continue
        ref = reports[key[0], key[1], "baseline"]
        pair = longtail_report.compare(ref, reports[key[0], key[1], run["arm"]])
        comparisons.append(dict(case=key[0], repeat=key[1], arm=run["arm"], **pair))
        if pair["comparable"]:
            grouped[key[0], run["arm"]].append((pair, run, ref))

    aggregates = []
    for (case, arm), pairs in sorted(grouped.items()):
        aggregates.append(
            dict(
                case=case,
                arm=arm,
                paired_repeats=len(pairs),
                median_wall_speedup=median(p["wall_speedup"] for p, _, _ in pairs),
                median_output_throughput_ratio=median(p["output_throughput_ratio"] for p, _, _ in pairs),
                median_output_tokens_per_s=median(r["output_tokens_per_s"] for _, r, _ in pairs),
                median_baseline_output_tokens_per_s=median(b["output_tokens_per_s"] for _, _, b in pairs),
                median_tail_wait_s=median(r["tail_wait_s"] for _, r, _ in pairs),
                peak_fast_inflight=max(r["peak_fast_inflight"] for _, r, _ in pairs),
                compared_requests=sum(p["compared_requests"] for p, _, _ in pairs),
                different_output_requests=sum(len(p["different_output_ids"]) for p, _, _ in pairs),
            )
        )
    complete = len(runs) == len(plan["schedule"])
    valid = complete and all(r["valid"] for r in runs) and all(p["comparable"] for p in comparisons)
    return dict(
        **plan,
        runs=runs,
        comparisons=comparisons,
        aggregates=aggregates,
        complete=complete,
        valid=valid,
        same_outputs=all(p["same_outputs"] for p in comparisons) if valid else None,
    )


def _write_json(path, value):
    # A reader observing progress will see either the previous or the next full report.
    pending = path.with_suffix(".tmp")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    pending.replace(path)


def run_matrix(
    output_dir, *, regular_url, fast_url, suite="compact", repeats=1, seed=42, policy_version="0", timeout=300.0
):
    """Run against the same two engines throughout. Each matrix uses a fresh output directory."""
    workloads, schedule = build_matrix(suite, repeats, seed)
    regular_url, fast_url = map(fast_lane_client._base, (regular_url, fast_url))
    if regular_url == fast_url:
        raise ValueError("Expected two distinct TP2 engines")
    if type(timeout) not in (int, float) or not 0 < timeout < math.inf:
        raise ValueError("Expected a positive finite timeout")
    if type(policy_version) not in (int, str) or not str(policy_version).strip():
        raise ValueError("Expected a non-empty policy version")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Expected an empty matrix output directory: {directory}")
    plan = dict(
        suite=suite,
        repeats=repeats,
        seed=seed,
        policy_version=policy_version,
        concurrency=CONCURRENCY,
        threshold=THRESHOLD,
        ignore_eos=True,
        schedule=schedule,
        workloads={case: _workload_info(rows) for case, rows in workloads.items()},
    )
    for case, rows in workloads.items():
        fast_lane_bench.write_rows(directory / f"workload-{case}.jsonl", rows)
    _write_json(directory / "plan.json", plan)
    runs, reports = [], {}
    for item in schedule:
        print(f"Starting {item['stem']} ({item['ordinal']}/{len(schedule)})", flush=True)
        run, report = _measure(workloads[item["case"]], item, directory, regular_url, fast_url, policy_version, timeout)
        runs.append(run)
        if run["valid"]:
            reports[item["case"], item["repeat"], item["arm"]] = report
        result = _summary(plan, runs, reports)
        _write_json(directory / "summary.json", result)
        print(json.dumps(run, allow_nan=False), flush=True)
        if not run["valid"]:
            raise RuntimeError(f"Invalid matrix run {item['stem']}. See the per-request JSONL.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular-url", required=True)
    parser.add_argument("--fast-url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="compact")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy-version", default="0")
    parser.add_argument("--timeout", type=float, default=300)
    result = run_matrix(**vars(parser.parse_args(argv)))
    print(json.dumps({k: result[k] for k in ("valid", "same_outputs", "aggregates")}), flush=True)


if __name__ == "__main__":
    main()
