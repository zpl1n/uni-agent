"""Four-device study with two existing TP2 SGLang endpoints and fixed weights."""

import argparse
import json
import secrets
from pathlib import Path

if __package__:
    from . import fast_lane_handoff, fast_lane_matrix, fast_lane_parity, longtail_workload, probe_pd
else:
    import fast_lane_handoff
    import fast_lane_matrix
    import fast_lane_parity
    import longtail_workload
    import probe_pd


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(value, allow_nan=False, indent=2), file=stream)


def verify_replay(endpoints, prompt, timeout, policy_version):
    """A greedy rerun could pass the handoff comparison even if replay were ignored."""
    checks = {}
    for lane, url in endpoints.items():

        def sample(prefix=None, endpoint=url):
            payload = probe_pd.payload_for(prompt, 4)
            payload["rid"] = secrets.token_hex(16)
            if prefix is not None:
                payload["sampling_params"]["custom_params"] = {"qwen4_replay_prefix": prefix}
            response = probe_pd.generate(endpoint, payload, timeout)
            meta = response["meta_info"]
            if meta.get("id") != payload["rid"] or str(meta.get("weight_version")) != policy_version:
                raise ValueError("Replay preflight request or policy version mismatch")
            return probe_pd.sampled(response, 4, "preflight")[0]

        greedy = sample()
        # Force different IDs at two consecutive positions, then send an
        # unconstrained request to check that the constraint did not leak.
        forced = [2 if token == 1 else 1 for token in greedy[:2]]
        replayed = sample(forced)
        fresh = sample()
        checks[lane] = dict(greedy=greedy, forced=forced, replayed=replayed, fresh=fresh)
        if replayed[:2] != forced or fresh != greedy:
            raise ValueError(f"{lane} failed forced-prefix or isolation check")
    return checks


def handoffs(
    directory,
    endpoints,
    workload,
    text_config,
    tokens=16,
    timeout=300,
    recovery="prefill",
    policy_version=None,
    state_dir=None,
):
    """Compare split and uninterrupted execution separately from engine placement."""
    if tokens < 3:
        raise ValueError("At least three tokens are needed to test both boundaries")
    ledger = fast_lane_handoff.HandoffLedger()
    prompts = {}
    for row in workload:
        prompts.setdefault(len(row["input_ids"]), row)
    if not prompts:
        raise ValueError("Expected a non-empty workload")
    if recovery == "decode_replay":
        if not policy_version or policy_version.strip() in ("", "default", "None"):
            raise ValueError("Replay requires an explicit policy version")
        checks = verify_replay(endpoints, prompts[min(prompts)]["input_ids"], timeout, policy_version)
        save(directory / "preflight.json", checks)
    results, comparisons = [], []
    with (directory / "handoffs.jsonl").open("x", encoding="utf-8") as stream:
        for length, row in sorted(prompts.items()):
            for split in sorted({1, tokens // 2, tokens - 1}):
                for src, dst in (("regular", "fast"), ("fast", "regular")):
                    pair = []
                    for lane in (dst,) if recovery == "state_transfer" else (src, dst):
                        direction = f"{src}_to_{lane}"
                        rid = f"{row['request_id']}-{split}-{direction}"
                        report = fast_lane_handoff.run_handoff(
                            endpoints["regular"],
                            endpoints["fast"],
                            row["input_ids"],
                            text_config,
                            tokens=tokens,
                            split=split,
                            direction=direction,
                            request_id=rid,
                            timeout=timeout,
                            max_logprob_diff=1e-4,
                            ledger=ledger,
                            recovery=recovery,
                            state_dir=state_dir,
                            policy_version=policy_version,
                        )
                        print(json.dumps(report, allow_nan=False), file=stream, flush=True)
                        results.append(report)
                        pair.append(report)
                    if recovery == "state_transfer":
                        remote = pair[0]
                        comparisons.append(
                            dict(
                                source=src,
                                prompt_tokens=length,
                                split=split,
                                cross_pass=remote["success"],
                                transfer_bytes=remote.get("transfer_bytes"),
                                error=remote["error"],
                            )
                        )
                        print("handoff", comparisons[-1], flush=True)
                        if not remote["success"] and remote["tokens_equal"] is None:
                            raise RuntimeError(f"State transfer failed at {remote['failure_stage']}: {remote['error']}")
                        continue
                    local, remote = pair

                    def equal(key, reports=pair):
                        a, b = (r.get(key) for r in reports)
                        return a == b if a is not None and b is not None else None

                    comparisons.append(
                        dict(
                            source=src,
                            prompt_tokens=length,
                            split=split,
                            local_pass=local["success"],
                            cross_pass=remote["success"],
                            same_split_output=equal("output_sha256"),
                            same_split_routes=equal("routes_sha256"),
                            local_route_diff=local.get("first_route_diff"),
                            cross_route_diff=remote.get("first_route_diff"),
                        )
                    )
                    print("handoff", comparisons[-1], flush=True)

    def stats(subset):
        return {
            "cases": len(subset),
            "compared": sum(r["tokens_equal"] is not None for r in subset),
            "exact_ids": sum(r["tokens_equal"] is True for r in subset),
            "exact_routes": sum(r["routes_equal"] is True for r in subset),
            "logprob_pass": sum(r.get("logprobs_within_tolerance") is True for r in subset),
            "pass": sum(r["success"] for r in subset),
            "committed": sum(r["committed"] for r in subset),
            "version_verified": sum(r["version_verified"] for r in subset),
        }

    summary = {
        "tokens": tokens,
        "recovery": recovery,
        "policy_version": policy_version,
        "control": stats([r for r in results if r["control"]]),
        "cross": stats([r for r in results if not r["control"]]),
        "comparisons": comparisons,
    }
    save(directory / "handoffs.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular-url", required=True)
    parser.add_argument("--fast-url", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "parity", "handoffs", "matrix"), default="all")
    parser.add_argument("--suite", choices=fast_lane_matrix.SUITES, default="all")
    parser.add_argument("--repeats", type=int, default=1, help="Measured repetitions of each matrix arm")
    parser.add_argument("--tokens", type=int, default=16, help="Generation budget for parity and migration checks")
    parser.add_argument("--recovery", choices=("prefill", "decode_replay", "state_transfer"), default="prefill")
    parser.add_argument("--state-dir", type=Path, help="Private shared receipt directory for state transfer")
    parser.add_argument("--policy-version", "--handoff-version", help="Weight version for handoffs and matrix runs")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    if args.repeats < 1 or not 3 <= args.tokens <= 256 or args.timeout <= 0:
        parser.error("Expected positive repetitions and timeout and a diagnostic token budget from 3 to 256")
    if args.regular_url.rstrip("/") == args.fast_url.rstrip("/"):
        parser.error("Use two different endpoints")
    if args.policy_version is not None and args.policy_version.strip() in ("", "default", "None"):
        parser.error("Expected an explicit policy version")
    if args.phase in ("all", "handoffs") and args.recovery == "decode_replay" and not args.policy_version:
        parser.error("Use --policy-version for replay")
    if args.recovery == "state_transfer" and (not args.policy_version or args.state_dir is None):
        parser.error("State transfer requires --policy-version and --state-dir")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen4_moe":
        parser.error("Expected a Qwen4 MoE config")
    endpoints = {"regular": args.regular_url, "fast": args.fast_url}
    workload = longtail_workload.build_workload()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    outcome = {}
    if args.phase in ("all", "parity"):
        report = fast_lane_parity.run(
            endpoints,
            workload,
            config["text_config"],
            repeats=2,
            tokens=args.tokens,
            transport="both",
            timeout=args.timeout,
        )
        save(directory / "parity.json", report)
        outcome["parity"] = {k: report[k] for k in ("completed", "consistent", "elapsed_s", "errors")}
        print("parity", outcome["parity"], flush=True)
    if args.phase in ("all", "handoffs"):
        report = handoffs(
            directory,
            endpoints,
            workload,
            config["text_config"],
            args.tokens,
            args.timeout,
            args.recovery,
            args.policy_version,
            **({"state_dir": args.state_dir} if args.state_dir is not None else {}),
        )
        outcome["handoffs"] = {k: report[k] for k in ("control", "cross")}
        print("handoffs", outcome["handoffs"], flush=True)
    if args.phase in ("all", "matrix"):
        report = fast_lane_matrix.run_matrix(
            directory / "matrix",
            regular_url=args.regular_url,
            fast_url=args.fast_url,
            suite=args.suite,
            repeats=args.repeats,
            policy_version=args.policy_version or "0",
            timeout=args.timeout,
        )
        outcome["matrix"] = {"valid": report["valid"], "runs": len(report["runs"])}
    save(directory / "outcome.json", outcome)
    print("study", outcome, flush=True)
    # A negative parity finding is an observation. Incomplete comparisons and
    # invalid timing runs are execution failures even when another phase passed.
    if not outcome.get("parity", {}).get("completed", True) or not outcome.get("matrix", {}).get("valid", True):
        raise SystemExit(1)
    if args.recovery == "state_transfer" and "handoffs" in outcome:
        cross = outcome["handoffs"]["cross"]
        if not cross["cases"] or cross["committed"] != cross["cases"]:
            raise SystemExit(1)
    if any(item["cases"] != item["compared"] for item in outcome.get("handoffs", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
