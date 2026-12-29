"""Audit long-tail /generate JSONL results and compare runs on one workload.

All timestamps use seconds from the same monotonic origin. queued_s is arrival
(defaults to zero), start_s is dispatch, and end_s is completion. Optional
first_token_s is a timestamp, not a duration. No TTFT is inferred from HTTP
completion. Lane and bucket throughputs use the entire run's wall time.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

if __package__:
    from .longtail_workload import digest, load_workload, read_jsonl, validate_workload
else:
    from longtail_workload import digest, load_workload, read_jsonl, validate_workload


def _stats(values):
    values = sorted(values)
    if not values:
        return None

    def percentile(p):
        index = (len(values) - 1) * p / 100
        left = int(index)
        return values[left] + (index - left) * (values[math.ceil(index)] - values[left])

    return {
        "mean": fmean(values),
        "max": values[-1],
        **{f"p{p}": percentile(p) for p in (50, 90, 95, 99)},
    }


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _timing(row):
    queued, start, end = row.get("queued_s", 0), row.get("start_s"), row.get("end_s")
    if not all(map(_number, (queued, start, end))) or not 0 <= queued <= start < end:
        raise ValueError(f"Invalid timestamps for {row['request_id']}")
    first = row.get("first_token_s")
    if first is not None and (not _number(first) or not start <= first <= end):
        raise ValueError(f"Invalid first token timestamp for {row['request_id']}")
    return queued, start, end


def _record(req, row):
    queued, start, end = _timing(row)
    lane = row.get("lane")
    if not isinstance(lane, str) or not lane.strip():
        raise ValueError(f"Missing lane for {req['request_id']}")
    for name in ("uid", "session_id", "max_new_tokens"):
        if name in row and (type(row[name]) is not type(req[name]) or row[name] != req[name]):
            return None
    ids, reason = row.get("output_ids"), row.get("finish_reason")
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        return None
    if reason not in (None, "length", "stop") or len(ids) > req["max_new_tokens"]:
        return None
    if row.get("ignore_eos") and reason != "length":
        return None
    if reason == "length" and len(ids) != req["max_new_tokens"]:
        return None
    probs = row.get("output_logprobs")
    if probs is not None and (not isinstance(probs, list) or len(probs) != len(ids) or not all(map(_number, probs))):
        return None
    first = row.get("first_token_s")
    return {
        "uid": req["uid"],
        "lane": lane,
        "bucket": req["bucket"],
        "prompt_tokens": len(req["input_ids"]),
        "output_tokens": len(ids),
        "output_sha256": digest(ids),
        "logprob_sha256": digest([float(p) or 0.0 for p in probs]) if probs is not None else None,
        "queue_s": start - queued,
        "service_s": end - start,
        "latency_s": end - queued,
        "ttft_s": None if first is None else first - start,
        "end_s": end,
        "output_tokens_per_s": len(ids) / (end - start),
    }


def _rates(rows, wall):
    prompt = sum(r["prompt_tokens"] for r in rows)
    output = sum(r["output_tokens"] for r in rows)
    return {
        "requests": len(rows),
        "prompt_tokens": prompt,
        "output_tokens": output,
        "total_tokens": prompt + output,
        "output_tokens_per_s": output / wall if wall else None,
        "total_tokens_per_s": (prompt + output) / wall if wall else None,
    }


def _metrics(rows, wall):
    result = _rates(rows, wall)
    for key in ("queue_s", "service_s", "latency_s", "ttft_s"):
        result[key] = _stats(r[key] for r in rows if r[key] is not None)
    result["request_output_tokens_per_s"] = _stats(r["output_tokens_per_s"] for r in rows)
    result["output_length"] = _stats(r["output_tokens"] for r in rows)
    return result


def _breakdown(rows, field, wall):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {name: _metrics(group, wall) for name, group in sorted(groups.items())}


def summarize(workload, results):
    """Count only unique successful requests. Effective rates require both siblings.

    Repeated IDs are ambiguous even when outputs match. Exclude all their attempts
    from token counts but retain their time in the measurement window. Tail wait
    is the time after p90 completion until the last successful response. Group
    wait is the time the earlier session waited for its sibling.
    """
    validate_workload(workload)
    expected = {r["request_id"]: r for r in workload}
    attempts = defaultdict(list)
    begin = end = None
    for row in results:
        if not isinstance(row, dict) or not isinstance(row.get("request_id"), str) or not row["request_id"]:
            raise ValueError("Expected a result object with request_id")
        attempts[row["request_id"]].append(row)
        if row.get("error") and row.get("end_s") is None:
            continue
        queued, _, finished = _timing(row)
        begin = queued if begin is None else min(begin, queued)
        end = finished if end is None else max(end, finished)
    wall = end - begin if end is not None else None
    missing = sorted(expected.keys() - attempts.keys())
    unexpected = sorted(attempts.keys() - expected.keys())
    duplicates = sorted(k for k, records in attempts.items() if len(records) > 1)
    failed = []
    versions = set()
    settings = set()
    valid = {}
    completed = defaultdict(list)
    for rid, req in expected.items():
        matches = attempts.get(rid, ())
        if len(matches) != 1:
            continue
        row = matches[0]
        item = None if row.get("error") else _record(req, row)
        if item is None:
            failed.append(rid)
            continue
        version = row.get("policy_version")
        if version is not None and not (type(version) is int or isinstance(version, str) and version.strip()):
            raise ValueError(f"Invalid policy version for {rid}")
        versions.add(version)
        concurrency, ignore_eos = row.get("concurrency"), row.get("ignore_eos")
        if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
            raise ValueError(f"Invalid concurrency for {rid}")
        if ignore_eos is not None and type(ignore_eos) is not bool:
            raise ValueError(f"Invalid ignore_eos for {rid}")
        settings.add((concurrency, ignore_eos))
        valid[rid] = item
        completed[req["uid"]].append(item)

    rows = list(valid.values())
    complete = {uid for uid, pair in completed.items() if len(pair) == 2}
    incomplete = sorted({r["uid"] for r in workload} - complete)
    waits = [abs(completed[uid][1]["end_s"] - completed[uid][0]["end_s"]) for uid in complete]
    completion = _stats(row["end_s"] - begin for row in rows)
    concurrency, ignore_eos = next(iter(settings)) if len(settings) == 1 else (None, None)
    return {
        "valid": not (
            missing or unexpected or duplicates or failed or incomplete or len(versions) > 1 or len(settings) > 1
        ),
        "workload_sha256": digest(workload),
        "policy_version": next(iter(versions)) if len(versions) == 1 else None,
        "mixed_versions": len(versions) > 1,
        "concurrency": concurrency,
        "ignore_eos": ignore_eos,
        "mixed_settings": len(settings) > 1,
        "expected_requests": len(workload),
        "attempts": sum(map(len, attempts.values())),
        "missing_ids": missing,
        "unexpected_ids": unexpected,
        "duplicate_ids": duplicates,
        "failed_ids": sorted(failed),
        "complete_groups": len(complete),
        "incomplete_uids": incomplete,
        "wall_s": wall,
        "completion_s": completion,
        "tail_wait_s": completion["max"] - completion["p90"] if completion else None,
        "group_wait_s": _stats(waits),
        **_metrics(rows, wall),
        "effective": _rates([r for r in rows if r["uid"] in complete], wall),
        "by_lane": _breakdown(rows, "lane", wall),
        "by_bucket": _breakdown(rows, "bucket", wall),
        "per_request": valid,
    }


def compare(baseline, candidate):
    """Compare valid paired experiments. Report output identity separately from speed."""
    left, right = baseline["per_request"], candidate["per_request"]
    issues = ("missing_ids", "duplicate_ids", "failed_ids", "unexpected_ids")
    common = left.keys() & right.keys()
    mismatches = sorted(k for k in common if left[k]["output_sha256"] != right[k]["output_sha256"])
    # A logprob belongs to a token and its prefix. Only compare whole traces
    # for identical outputs, and report missing data as unverified.
    scored = {
        k
        for k in common.difference(mismatches)
        if left[k].get("logprob_sha256") is not None and right[k].get("logprob_sha256") is not None
    }
    probability_mismatches = sorted(k for k in scored if left[k]["logprob_sha256"] != right[k]["logprob_sha256"])
    same_workload = baseline["workload_sha256"] == candidate["workload_sha256"]
    same_version = baseline["policy_version"] == candidate["policy_version"]
    same_settings = all(baseline.get(k) == candidate.get(k) for k in ("concurrency", "ignore_eos"))
    comparable = baseline["valid"] and candidate["valid"] and same_workload and same_version and same_settings
    return {
        "comparable": comparable,
        "same_workload": same_workload,
        "same_policy_version": same_version,
        "same_settings": same_settings,
        "compared_requests": len(common),
        "different_output_ids": mismatches,
        "same_outputs": not mismatches if comparable else None,
        "logprob_compared_requests": len(scored),
        "different_logprob_ids": probability_mismatches,
        "same_logprobs": not probability_mismatches if comparable and scored and scored == common else None,
        "unpaired_ids": sorted(left.keys() ^ right.keys()),
        "baseline_issues": {k: baseline[k] for k in issues if baseline[k]},
        "candidate_issues": {k: candidate[k] for k in issues if candidate[k]},
        "wall_speedup": baseline["wall_s"] / candidate["wall_s"] if comparable else None,
        "output_throughput_ratio": (
            candidate["output_tokens_per_s"] / baseline["output_tokens_per_s"] if comparable else None
        ),
        "total_throughput_ratio": (
            candidate["total_tokens_per_s"] / baseline["total_tokens_per_s"] if comparable else None
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="Optional baseline results JSONL for the same workload")
    parser.add_argument("--output", type=Path, help="New JSON report, defaults to stdout")
    args = parser.parse_args(argv)
    requests = load_workload(args.workload)
    report = summarize(requests, read_jsonl(args.results))
    if args.baseline:
        baseline = summarize(requests, read_jsonl(args.baseline))
        report["comparison"] = compare(baseline, report)
    text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            print(text, file=stream)
    else:
        print(text)
    if not report["valid"] or args.baseline and not report["comparison"]["comparable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
