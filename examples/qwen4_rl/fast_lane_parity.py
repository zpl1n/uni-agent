"""Compare a fixed Qwen4 prompt alone, in native batches and in concurrent HTTP calls.

The services must already be running the same checkpoint. A matching version
label alone does not verify model weights. All row and token offsets are zero-based.
"""

import argparse
import hashlib
import json
import math
import secrets
import struct
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

if __package__:
    from . import fast_lane_client, longtail_workload, probe_pd
else:
    import fast_lane_client
    import longtail_workload
    import probe_pd


def _prompts(workload, request_id):
    longtail_workload.validate_workload(workload)
    if request_id is None:
        main = max(workload, key=lambda row: len(row["input_ids"]))
    else:
        main = next((row for row in workload if row["request_id"] == request_id), None)
        if main is None:
            raise ValueError("Unknown primary request ID")
    length = len(main["input_ids"])
    peers = [row for row in workload if row["request_id"] != main["request_id"]]
    same = [row for row in peers if len(row["input_ids"]) == length]
    mixed = max(peers, key=lambda row: abs(len(row["input_ids"]) - length))
    if not same or len(mixed["input_ids"]) == length:
        raise ValueError("Expected another prompt of the same length and one of a different length")
    # Prefer a distinct prompt over another session of the same UID.
    peer = next((row for row in same if row["input_ids"] != main["input_ids"]), same[0])
    return main, peer, mixed


def _request(endpoint, payload, clock, timeout, deadline, timing, barrier=None):
    if barrier:
        barrier.wait(timeout=timeout)
    start = time.perf_counter()
    remaining = deadline - start
    if remaining <= 0:
        raise TimeoutError("Probe time budget exhausted")
    timing["http_start_s"] = start - clock
    try:
        return probe_pd.generate(endpoint, payload, min(timeout, remaining))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP status {exc.code}") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"HTTP request failed ({type(exc).__name__})") from exc
    finally:
        timing["http_end_s"] = time.perf_counter() - clock


def _send(endpoint, inputs, tokens, transport, clock, timeout, deadline, timings, prefixes=None):
    rids = [secrets.token_hex(12) for _ in inputs]
    payloads = [dict(probe_pd.payload_for(ids, tokens), rid=rid) for ids, rid in zip(inputs, rids, strict=True)]
    if prefixes is not None:
        for body, prefix in zip(payloads, prefixes, strict=True):
            body["sampling_params"]["custom_params"] = {"qwen4_replay_prefix": prefix.copy()}
    if transport == "parallel":
        gate = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(_request, endpoint, body, clock, timeout, deadline, timing, gate)
                for body, timing in zip(payloads, timings, strict=True)
            ]
            replies = [future.result() for future in futures]
    else:
        body = payloads[0]
        if transport == "batch":
            body = dict(body, input_ids=inputs, rid=rids)
            if prefixes is not None:
                body["sampling_params"] = [item["sampling_params"] for item in payloads]
        reply = _request(endpoint, body, clock, timeout, deadline, timings[0])
        replies = reply if transport == "batch" else [reply]
    if not isinstance(replies, list) or len(replies) != len(inputs):
        raise ValueError("Unexpected /generate response count")
    indexed = {item["meta_info"]["id"]: item for item in replies}
    if set(indexed) != set(rids):
        raise ValueError("Missing, repeated or unexpected response ID")
    return [indexed[rid] for rid in rids]


def _capture(output, length, tokens, row_bytes):
    meta = output["meta_info"]
    ids, probs = probe_pd.sampled(output, tokens, "parity")
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Invalid generated token ID")
    if meta.get("prompt_tokens", length) != length or meta.get("completion_tokens", tokens) != tokens:
        raise ValueError("Unexpected prompt or completion length")
    route_rows = length + tokens - 1
    raw = probe_pd.routes(output, route_rows, row_bytes, "parity")
    record = {
        "rid": meta["id"],
        "prompt_tokens": length,
        "output_ids": ids,
        "output_logprobs": probs,
        "route_rows": route_rows,
        "routes_sha256": hashlib.sha256(raw).hexdigest(),
        "weight_version": str(meta["weight_version"]) if meta.get("weight_version") is not None else None,
    }
    for key in (
        "forward_entry_time",
        "prefill_finished_time",
        "queue_time",
        "e2e_latency",
        "cached_tokens",
        "num_retractions",
    ):
        value = meta.get(key)
        if type(value) in (float, int) and math.isfinite(value):
            record[key] = value
    return record, raw


def _evidence(records, timings):
    # SGLang Scheduler._finish_prefill_batch stamps its can_run_list once
    # via set_time_batch(..., "set_forward_entry_time"). This is evidence
    # about first prefill admission only. Later decode batches may differ.
    stamps = [r.get("forward_entry_time") for r in records]
    same = None
    if (
        len(stamps) >= 2
        and all(stamp is not None and stamp > 0 for stamp in stamps)
        and not any(r.get("num_retractions") for r in records)
    ):
        same = len(set(stamps)) == 1
    overlap = None
    if len(timings) == 2:
        overlap = max(0, min(t["http_end_s"] for t in timings) - max(t["http_start_s"] for t in timings))
    return {
        "same_prefill_batch": same,
        "forward_entry_times": stamps,
        "http_overlap_s": overlap,
        "same_decode_batch": None,
    }


def _diff(reference, current, row_bytes, top_k):
    a, raw_a = reference
    b, raw_b = current
    prompt = a["prompt_tokens"]
    pairs = list(zip(a["output_ids"], b["output_ids"], strict=True))
    prefix = next((i for i, (x, y) in enumerate(pairs) if x != y), len(pairs))
    deltas = [abs(x - y) for x, y in zip(a["output_logprobs"][:prefix], b["output_logprobs"][:prefix], strict=True)]
    # The final sampled token does not feed another forward. Row prompt+i
    # consumes output token i, so a differing token's own input route belongs
    # to the diverged suffix, even though its prediction used a common prefix.
    shared_end = min(prompt + prefix, a["route_rows"])
    different = [
        i
        for i in range(a["route_rows"])
        if raw_a[i * row_bytes : (i + 1) * row_bytes] != raw_b[i * row_bytes : (i + 1) * row_bytes]
    ]
    first = different[0] if different else None
    changed_sets = 0
    reordered = 0
    first_set_change = None
    experts = struct.Struct(f"<{top_k}i")
    for row in different:
        if row >= shared_end:
            break
        start = row * row_bytes
        for layer, offset in enumerate(range(start, start + row_bytes, experts.size)):
            before = experts.unpack_from(raw_a, offset)
            after = experts.unpack_from(raw_b, offset)
            if before == after:
                continue
            if sorted(before) == sorted(after):
                reordered += 1
            else:
                changed_sets += 1
                if first_set_change is None:
                    first_set_change = dict(row=row, layer=layer)
    detail = None
    if first is not None:
        start = first * row_bytes
        offset = next(i for i in range(start, start + row_bytes, 4) if raw_a[i : i + 4] != raw_b[i : i + 4])
        layer, slot = divmod((offset - start) // 4, top_k)
        detail = {
            "region": "prompt" if first < prompt else "shared_output" if first < shared_end else "diverged_output",
            "layer": layer,
            "slot": slot,
            "reference_expert": struct.unpack_from("<i", raw_a, offset)[0],
            "actual_expert": struct.unpack_from("<i", raw_b, offset)[0],
        }
    return {
        "first_token_mismatch": prefix == 0,
        "first_token_diff_index": prefix if prefix < len(pairs) else None,
        "first_token_diff_ids": list(pairs[prefix]) if prefix < len(pairs) else None,
        "shared_output_tokens": prefix,
        "first_logprob_diff_index": next((i for i, delta in enumerate(deltas) if delta), None),
        "first_logprob_violation_index": next((i for i, delta in enumerate(deltas) if delta > 1e-5), None),
        "max_shared_prefix_logprob_diff": max(deltas, default=None),
        "first_route_row": first,
        "first_shared_expert_set_change": first_set_change,
        "shared_input_changed_expert_sets": changed_sets,
        "shared_input_reordered_expert_sets": reordered,
        "first_route_detail": detail,
        "prompt_route_mismatch_rows": sum(i < prompt for i in different),
        "shared_output_route_mismatch_rows": sum(prompt <= i < shared_end for i in different),
        "diverged_output_route_mismatch_rows": sum(i >= shared_end for i in different),
        "consistent": prefix == len(pairs) and not different and max(deltas, default=0) <= 1e-5,
    }


def _local_probe(servers, prompts, tokens, repeats, modes, row_bytes, top_k, timeout, max_seconds, batch_sweep):
    """Compare against singleton anchors generated independently on each endpoint."""
    clock = time.perf_counter()
    cases, summary, errors = [], [], []
    instances = {}
    if batch_sweep:
        plan = [
            ("same", "batch", ["primary", "same"]),
            ("mixed", "batch", ["mixed", "primary"]),
            ("three", "batch", ["primary", "mixed", "same"]),
            ("four", "batch", ["primary", "same", "mixed", "fourth"]),
        ]
    else:
        plan = [("single", "single", ["primary"])]
        for mode in modes:
            for kind in ("same", "mixed"):
                plan.append((kind, mode, ["primary", kind]))
                if mode == "batch":
                    plan.append((kind, mode, [kind, "primary"]))
    expected = sum(len(order) for _, _, order in plan) if batch_sweep else len(plan)

    def execute(name, shape, mode, order, repeat, prefixes=None):
        label = f"{name}/{shape}/{mode}/{repeat}"
        if order[0] != "primary" and len(order) == 2:
            label += "/reversed"
        timings = [{} for _ in range(2 if mode == "parallel" else 1)]
        case = dict(case=label, instance=name, shape=shape, transport=mode, repeat=repeat, order=order, http=timings)
        cases.append(case)
        inputs = [prompts[k]["input_ids"] for k in order]
        try:
            replies = _send(servers[name], inputs, tokens, mode, clock, timeout, clock + max_seconds, timings, prefixes)
            captures = [
                _capture(reply, len(ids), tokens, row_bytes) for reply, ids in zip(replies, inputs, strict=True)
            ]
            records = [r for r, _ in captures]
            case["responses"] = records
            case["batch_evidence"] = _evidence(records, timings)
            if prefixes is not None:
                for record, prefix in zip(records, prefixes, strict=True):
                    if record["output_ids"][: len(prefix)] != prefix:
                        raise ValueError("Server did not honor the requested prefix")
            return case, captures
        except Exception as exc:
            case["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(label)
            return case, None

    def measure(name):
        anchors, prefixes = {}, {}
        for kind in prompts:
            case, response = execute(name, f"anchor_{kind}", "single", [kind], 0)
            if response is None:
                return
            anchors[kind] = (case["case"], response[0])
            prefixes[kind] = response[0][0]["output_ids"][:-1]
        if not batch_sweep:
            # A disabled or ignored replay option can look correct on an unchanged greedy prefix.
            different = [2 if token == 1 else 1 for token in prefixes["primary"]]
            _, preflight = execute(name, "preflight", "single", ["primary"], 0, [different])
            if preflight is None:
                return
        for repeat in range(repeats):
            for shape, mode, order in plan:
                forced = None if batch_sweep else [prefixes[k] for k in order]
                case, responses = execute(name, shape, mode, order, repeat, forced)
                if responses is None:
                    continue
                for position, kind in enumerate(order):
                    if not batch_sweep and kind != "primary":
                        continue
                    ref, anchor = anchors[kind]
                    current = responses[position]
                    check = dict(
                        case=case["case"],
                        instance=name,
                        reference=ref,
                        control="local_single",
                        primary_position=order.index("primary"),
                        same_prefill_batch=case["batch_evidence"]["same_prefill_batch"],
                        **_diff(anchor, current, row_bytes, top_k),
                    )
                    if batch_sweep:
                        check.update(
                            batch_size=len(order),
                            position=position,
                            prompt=kind,
                            request_id=prompts[kind]["request_id"],
                            rid=current[0]["rid"],
                        )
                    else:
                        # The last prediction is free, so only the forced tokens
                        # are guaranteed to have matching logprob targets.
                        deltas = [
                            abs(a - b)
                            for a, b in zip(
                                anchor[0]["output_logprobs"][:-1], current[0]["output_logprobs"][:-1], strict=True
                            )
                        ]
                        check.update(
                            forced_logprob_deltas=deltas,
                            max_forced_logprob_diff=max(deltas),
                            free_token_equal=anchor[0]["output_ids"][-1] == current[0]["output_ids"][-1],
                        )
                    summary.append(check)

    for name in servers:
        measure(name)
        versions = {r["weight_version"] for c in cases if c["instance"] == name for r in c.get("responses", [])}
        checks = [s for s in summary if s["instance"] == name]
        complete = len(versions) == 1 and len(checks) == repeats * expected
        instances[name] = dict(
            weight_versions=sorted(versions, key=str),
            completed=complete,
            consistent=complete and all(s["consistent"] for s in checks),
        )
    return dict(
        fixed_prefix=not batch_sweep,
        tokens=tokens,
        repeats=repeats,
        forced_tokens=0 if batch_sweep else tokens - 1,
        instances=instances,
        elapsed_s=time.perf_counter() - clock,
        completed=all(s["completed"] for s in instances.values()),
        consistent=all(s["consistent"] for s in instances.values()),
        cases=cases,
        errors=errors,
        summary=summary,
    )


def run(
    endpoints,
    workload,
    text_config,
    *,
    tokens=16,
    repeats=2,
    timeout=120,
    transport="batch",
    request_id=None,
    max_seconds=240,
    fixed_prefix=False,
    batch_sweep=False,
):
    """Compare the primary prompt, or every row for an unforced native batch sweep."""
    if batch_sweep and (fixed_prefix or transport != "batch"):
        raise ValueError("A batch sweep requires native batching without fixed prefixes")
    local = fixed_prefix or batch_sweep
    if not isinstance(endpoints, dict):
        endpoints = {f"instance_{i}": url for i, url in enumerate(endpoints)}
    servers = {name: fast_lane_client._base(url) for name, url in endpoints.items()}
    if not servers or (not local and len(servers) < 2) or len(set(servers.values())) != len(servers):
        raise ValueError("Use distinct endpoints, at least two for cross-instance comparisons")
    if type(tokens) is not int or tokens < 1 or type(repeats) is not int or repeats < (1 if local else 2):
        raise ValueError("Use positive token and repeat counts, at least two repeats for cross-instance comparisons")
    if fixed_prefix and not 2 <= tokens <= 257:
        raise ValueError("Fixed-prefix probes require 2..257 output tokens")
    if transport not in ("batch", "parallel", "both") or not all(0 < t < math.inf for t in (timeout, max_seconds)):
        raise ValueError("Invalid transport or timeout")
    main, same, mixed = _prompts(workload, request_id)
    top_k = text_config["num_experts_per_tok"]
    if any(type(size) is not int or size <= 0 for size in (top_k, text_config["num_hidden_layers"])):
        raise ValueError("Expected positive expert and layer counts")
    row_bytes = 4 * text_config["num_hidden_layers"] * top_k
    modes = ("batch", "parallel") if transport == "both" else (transport,)
    if local:
        prompts = {"primary": main, "same": same, "mixed": mixed}
        if batch_sweep:
            used = {p["request_id"] for p in prompts.values()}
            others = [p for p in workload if p["request_id"] not in used]
            # Prefer a new length, then distinct token content over a sibling session.
            lengths = {len(p["input_ids"]) for p in prompts.values()}
            inputs = [p["input_ids"] for p in prompts.values()]
            prompts["fourth"] = max(
                others, key=lambda p: (len(p["input_ids"]) not in lengths, p["input_ids"] not in inputs)
            )
        result = _local_probe(
            servers, prompts, tokens, repeats, modes, row_bytes, top_k, timeout, max_seconds, batch_sweep
        )
        if batch_sweep:
            result["batch_sweep"] = True
        result["prompts"] = {
            k: dict(
                request_id=r["request_id"], length=len(r["input_ids"]), sha256=longtail_workload.digest(r["input_ids"])
            )
            for k, r in prompts.items()
        }
        return result
    plan = [("single", "single", None)]
    for mode in modes:
        plan.extend((("same", mode, same), ("mixed", mode, mixed)))
    started = time.perf_counter()
    deadline = started + max_seconds
    cases, errors, summary = [], [], []
    references = {}
    versions = set()
    for repeat in range(repeats):
        for shape, mode, peer in plan:
            inputs = [main["input_ids"]] + ([peer["input_ids"]] if peer else [])
            counterpart = None
            for name, endpoint in servers.items():
                label = f"{name}/{shape}/{mode}/{repeat}"
                timings = [{} for _ in range(2 if mode == "parallel" else 1)]
                case = dict(case=label, instance=name, shape=shape, transport=mode, repeat=repeat, http=timings)
                cases.append(case)
                try:
                    replies = _send(endpoint, inputs, tokens, mode, started, timeout, deadline, timings)
                    captures = [
                        _capture(reply, len(ids), tokens, row_bytes) for reply, ids in zip(replies, inputs, strict=True)
                    ]
                    records = [item[0] for item in captures]
                    case["responses"] = records
                    case["batch_evidence"] = _evidence(records, timings)
                    versions.update(record["weight_version"] for record in records)
                except Exception as exc:
                    # Retain other cases when an older server rejects native batching.
                    case["error"] = f"{type(exc).__name__}: {exc}"
                    errors.append(label)
                    continue
                primary = captures[0]
                if shape == "single":
                    references.setdefault(name, (label, primary, None))
                for control, ref in (("local_single", references.get(name)), ("other_instance", counterpart)):
                    if ref is None or ref[0] == label:
                        continue
                    summary.append(
                        dict(
                            case=label,
                            reference=ref[0],
                            control=control,
                            same_prefill_batch=case["batch_evidence"]["same_prefill_batch"],
                            reference_same_prefill_batch=ref[2],
                            **_diff(ref[1], primary, row_bytes, top_k),
                        )
                    )
                if counterpart is None:
                    counterpart = label, primary, case["batch_evidence"]["same_prefill_batch"]
    completed = not errors and len(versions) == 1
    return {
        "completed": completed,
        "consistent": completed and all(check["consistent"] for check in summary),
        "tokens": tokens,
        "repeats": repeats,
        "elapsed_s": time.perf_counter() - started,
        "weight_versions": sorted(versions, key=str),
        "weight_version_reported": bool(versions) and None not in versions,
        "prompts": {
            kind: dict(
                request_id=row["request_id"],
                length=len(row["input_ids"]),
                sha256=longtail_workload.digest(row["input_ids"]),
            )
            for kind, row in (("primary", main), ("same", same), ("mixed", mixed))
        },
        "summary": summary,
        "cases": cases,
        "errors": errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", dest="endpoints", action="append", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Qwen4 checkpoint config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--request-id")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-seconds", type=float, default=240)
    parser.add_argument("--transport", choices=("batch", "parallel", "both"), default="batch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--batch-sweep", action="store_true", help="Check every greedy row in native batches of 2, 3 and 4"
    )
    mode.add_argument(
        "--fixed-prefix", action="store_true", help="Force n-1 tokens per row, compare locally on each endpoint"
    )
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    if output.exists():
        parser.error("Output already exists")
    config = json.loads(args.pop("config").read_text(encoding="utf-8"))
    args["workload"] = longtail_workload.load_workload(args["workload"])
    result = run(text_config=config["text_config"], **args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    print(json.dumps({k: result[k] for k in ("completed", "consistent", "elapsed_s", "errors")}))
    if not result["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
