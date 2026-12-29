"""Run one fixed burst against SGLang /generate, with optional paired PD and one standalone Fast engine."""

import argparse
import json
import math
import secrets
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

if __package__:
    from . import fast_lane, longtail_report, longtail_workload, probe_pd
else:
    import fast_lane
    import longtail_report
    import longtail_workload
    import probe_pd


def _base(url):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise ValueError("Expected a server URL or /generate endpoint")
    return url.rstrip("/").removesuffix("/generate")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _request(endpoint, payload, timeout, epoch, stage):
    stage["start_s"] = perf_counter() - epoch
    try:
        output = probe_pd.generate(endpoint, payload, timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP status {exc.code}") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"HTTP request failed ({type(exc).__name__})") from exc
    finally:
        stage["end_s"] = perf_counter() - epoch

    meta = output["meta_info"]
    if meta.get("id") != payload["rid"]:
        raise ValueError("Response request ID mismatch")
    if (meta.get("finish_reason") or {}).get("type") == "abort":
        raise ValueError("Server aborted request")
    for key in ("queue_time", "e2e_latency"):
        if _number(meta.get(key)):
            stage[f"server_{key}_s"] = meta[key]
    if meta.get("weight_version") is not None:
        stage["weight_version"] = str(meta["weight_version"])
    return output


def _sampled(output, budget, ignore_eos, prefill):
    meta = output["meta_info"]
    reason = meta["finish_reason"]["type"]
    pairs = meta["output_token_logprobs"]
    if not isinstance(pairs, list) or not 0 < len(pairs) <= budget:
        raise ValueError("Missing or over-budget token logprobs")
    if reason not in ("length", "stop") or (ignore_eos and reason != "length"):
        raise ValueError("Unexpected finish reason")
    if reason == "length" and len(pairs) != budget:
        raise ValueError("Truncated length-limited response")
    ids, probs = [pair[1] for pair in pairs], [pair[0] for pair in pairs]
    if any(type(i) is not int or i < 0 for i in ids) or not all(map(_number, probs)):
        raise ValueError("Invalid token IDs or logprobs")
    if output.get("output_ids", ids) != ids or meta.get("completion_tokens", len(ids)) != len(ids):
        raise ValueError("Inconsistent generated tokens")
    if prefill is not None:
        handoff = prefill["meta_info"].get("output_token_logprobs")
        if handoff and (handoff[0][1] != ids[0] or not math.isclose(handoff[0][0], probs[0], abs_tol=1e-5)):
            raise ValueError("PD handoff mismatch")
    return dict(output_ids=ids, output_logprobs=probs, finish_reason=reason)


def benchmark(
    workload,
    *,
    regular_urls,
    prefill_url=None,
    fast_url=None,
    bootstrap_host=None,
    bootstrap_port=None,
    mode="baseline",
    concurrency=2,
    fast_concurrency=1,
    threshold=256,
    policy_version="0",
    ignore_eos=False,
    timeout=300.0,
):
    """Return one timed event per input row. Check summarize(...)['valid'] before comparing runs."""
    longtail_workload.validate_workload(workload)
    if not _number(timeout) or timeout <= 0:
        raise ValueError("Expected a positive timeout")
    if type(policy_version) not in (int, str) or not str(policy_version).strip():
        raise ValueError("Expected a non-empty policy version")
    if isinstance(regular_urls, str):
        regular_urls = [regular_urls]
    regular = [_base(url) for url in regular_urls]
    fast = _base(fast_url) if fast_url else None
    prefill = _base(prefill_url) if prefill_url else None
    if not regular or len(set(regular)) != len(regular) or prefill in regular:
        raise ValueError("Provide distinct regular and prefill endpoints")
    if mode == "rules" and (not fast or fast in regular or fast == prefill):
        raise ValueError("Rules require a separate Fast engine")
    if prefill:
        if not bootstrap_host or type(bootstrap_port) is not int or not 0 < bootstrap_port < 65536:
            raise ValueError("PD requires a bootstrap host and port")
    elif bootstrap_host is not None or bootstrap_port is not None:
        raise ValueError("Bootstrap requires a prefill endpoint")

    # A new wire ID and room on every run, including repeated baseline/candidate replays.
    first_room = 1 + secrets.randbelow((1 << 63) - len(workload))

    def send(index, event, epoch):
        row = workload[index]
        room = first_room + index
        rid = f"fl-{room:x}"
        event.update(
            request_id=row["request_id"],
            uid=row["uid"],
            session_id=row["session_id"],
            policy_version=policy_version,
            mode=mode,
            threshold=threshold,
            ignore_eos=ignore_eos,
            concurrency=concurrency,
            fast_concurrency=fast_concurrency,
            regular_count=len(regular),
            max_new_tokens=row["max_new_tokens"],
            rid=rid,
            stages={},
        )
        stages = event["stages"]
        budget = row["max_new_tokens"]
        payload = dict(
            rid=rid,
            input_ids=row["input_ids"],
            sampling_params=dict(temperature=0, max_new_tokens=budget, ignore_eos=ignore_eos),
            return_logprob=True,
            stream=False,
        )
        handoff = None
        if event["lane"] == "fast" or not prefill:
            endpoint = fast if event["lane"] == "fast" else regular[event["slot"]]
            stages["generate"] = {}
            output = _request(endpoint, payload, timeout, epoch, stages["generate"])
        else:
            event["bootstrap_room"] = room
            payload.update(bootstrap_room=room, bootstrap_host=bootstrap_host, bootstrap_port=bootstrap_port)
            # P and D are overlapping HTTP calls for one logical request. A separate pool
            # prevents a saturated regular pool from starving its own prefill calls.
            stages.update(prefill={}, decode={})
            future = prefill_pool.submit(_request, prefill, payload, timeout, epoch, stages["prefill"])
            try:
                output = _request(regular[event["slot"]], payload, timeout, epoch, stages["decode"])
            finally:
                handoff = future.result()
        versions = {s.get("weight_version") for s in stages.values()}
        if len(versions) != 1 or versions.pop() not in (None, "default", str(policy_version)):
            raise ValueError("Unexpected or inconsistent server weight versions")
        event.update(_sampled(output, budget, ignore_eos, handoff))

    with ThreadPoolExecutor(max_workers=concurrency) as prefill_pool:
        return fast_lane.dispatch(
            [len(row["input_ids"]) for row in workload],
            send,
            mode=mode,
            threshold=threshold,
            regular_count=len(regular),
            concurrency=concurrency,
            fast_concurrency=fast_concurrency,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New result JSONL")
    parser.add_argument("--mode", default="baseline", choices=("baseline", "rules"))
    parser.add_argument(
        "--regular-url", dest="regular_urls", action="append", required=True, help="Repeat for more D workers"
    )
    parser.add_argument("--prefill-url")
    parser.add_argument("--fast-url")
    parser.add_argument("--bootstrap-host")
    parser.add_argument("--bootstrap-port", type=int)
    parser.add_argument("--concurrency", type=int, default=2, help="Global logical request limit across both lanes")
    parser.add_argument("--fast-concurrency", type=int, default=1)
    parser.add_argument("--threshold", type=int, default=256, help="Prompt tokens needed for Fast eligibility")
    parser.add_argument("--policy-version", default="0")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--ignore-eos", action="store_true", help="Force the requested number of output tokens")
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path.exists():
        parser.error("Output already exists")
    workload = longtail_workload.load_workload(args.pop("workload"))
    path.parent.mkdir(parents=True, exist_ok=True)
    results = benchmark(workload, **args)
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in results:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    summary = longtail_report.summarize(workload, results)
    print(json.dumps({key: summary[key] for key in ("valid", "wall_s", "by_lane", "failed_ids")}, allow_nan=False))
    if not summary["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
