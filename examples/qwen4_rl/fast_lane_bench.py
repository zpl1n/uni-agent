"""Run an isolated, fixed-version Qwen4 A/B test. No trainer or weight updates."""

import argparse
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import fast_lane_client, fast_lane_study, longtail_report, longtail_workload, pd_service
else:
    import fast_lane_client
    import fast_lane_study
    import longtail_report
    import longtail_workload
    import pd_service


def routing(services, mode, host):
    fast = services["fast"]["url"]
    if "prefill" in services:
        return dict(
            prefill_url=services["prefill"]["url"],
            regular_urls=[services[key]["url"] for key in ("decode", "decode2")],
            bootstrap_host=host,
            bootstrap_port=services["prefill"]["bootstrap"],
            fast_url=fast if mode == "rules" else None,
        )
    # Both arms have two active mixed engines. Only the candidate reserves
    # its second engine for long prompts and limits its concurrency.
    regular = [services["regular"]["url"]]
    if mode == "baseline":
        return dict(regular_urls=[*regular, fast])
    return dict(regular_urls=regular, fast_url=fast)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def verify_isolated(args, services, workload, text_config):
    """Compare one unbatched request per input length, before changing concurrency."""
    probe = pd_service.probe_pd
    seen = set()
    checks = []
    for row in workload:
        ids = row["input_ids"]
        if len(ids) in seen:
            continue
        seen.add(len(ids))
        tokens = min(row["max_new_tokens"], 16)
        payload = probe.payload_for(ids, tokens)
        fast = probe.generate(services["fast"]["url"], payload, args.timeout)
        expected, expected_lp = probe.sampled(fast, tokens, "fast")
        for slot in ("regular", "decode", "decode2"):
            if slot not in services:
                continue
            if slot == "regular":
                regular = probe.generate(services[slot]["url"], payload, args.timeout)
                actual, actual_lp = probe.sampled(regular, tokens, slot)
                if expected != actual:
                    raise ValueError("Isolated Fast and regular token IDs differ")
                size = 4 * text_config["num_hidden_layers"] * text_config["num_experts_per_tok"]
                n = len(ids) + tokens - 1
                same = probe.routes(fast, n, size, "fast") == probe.routes(regular, n, size, slot)
                diff = max(abs(x - y) for x, y in zip(expected_lp, actual_lp, strict=True))
                result = dict(prompt_tokens=len(ids), generated_tokens=tokens, routes_equal=same, max_logprob_diff=diff)
            else:
                pair = SimpleNamespace(
                    prefill=services["prefill"]["url"],
                    decode=services[slot]["url"],
                    bootstrap_host=args.rpc_host,
                    bootstrap_port=services["prefill"]["bootstrap"],
                    timeout=args.timeout,
                    tokens=tokens,
                )
                result = probe.probe(pair, ids, text_config, reference_output=fast)
            checks.append(dict(slot=slot, request_id=row["request_id"], **result))
            if not result["routes_equal"] or result["max_logprob_diff"] > 1e-4:
                raise ValueError(f"Isolated Fast and {slot} mismatch: {result}")
    return checks


def measure(args, services, workload, label, mode):
    rows = fast_lane_client.benchmark(
        workload,
        **routing(services, mode, args.rpc_host),
        mode=mode,
        concurrency=args.concurrency,
        fast_concurrency=args.fast_concurrency,
        threshold=args.threshold,
        ignore_eos=True,
        timeout=args.timeout,
    )
    write_rows(args.output / f"{label}.jsonl", rows)
    report = longtail_report.summarize(workload, rows)
    (args.output / f"{label}.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(
        label,
        {k: report[k] for k in ("valid", "wall_s", "tail_wait_s", "complete_groups", "output_tokens_per_s")},
        flush=True,
    )
    if not report["valid"]:
        raise RuntimeError(f"Incomplete {label} run. Inspect {label}.jsonl for per-request errors")
    if mode == "rules" and set(report["by_lane"]) != {"regular", "fast"}:
        raise RuntimeError("The rule must exercise both lanes")
    return report


def run(args):
    dual = args.layout == "dual"
    expected = "0,1,2,3" if dual else pd_service.DEVICES
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != expected:
        raise ValueError(f"Expected dedicated devices {expected} in this container")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen4_moe" or not (args.model / "model.safetensors.index.json").is_file():
        raise ValueError("An indexed Qwen4 MoE checkpoint is required")
    if not (args.sglang_root / "python/sglang/launch_server.py").is_file():
        raise ValueError("Missing SGLang checkout")
    workload = longtail_workload.load_workload(args.workload) if args.workload else longtail_workload.build_workload()
    vocab = config["text_config"]["vocab_size"]
    for row in workload:
        if max(row["input_ids"]) >= vocab or len(row["input_ids"]) + row["max_new_tokens"] > args.context_length:
            raise ValueError(f"Invalid vocabulary or context length for {row['request_id']}")
    if len({len(row["input_ids"]) >= args.threshold for row in workload}) != 2:
        raise ValueError("Workload must contain prompts on both sides of the routing threshold")
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "requests.jsonl", workload)
    transfer = getattr(args, "state_transfer", False)
    if transfer:
        args.state_dir = args.output / "handoff"
        args.state_dir.mkdir(mode=0o700)
    if not dual or transfer:
        args.rpc_host = args.rpc_host or socket.gethostbyname(socket.gethostname())
        tent = pd_service.tent_config(args.rpc_host)
        (args.output / "tent.json").write_text(json.dumps(tent), encoding="utf-8")
    services = pd_service.plan(args, args.output, fast_lane_layout=args.layout)
    if transfer:
        for service in services.values():
            service["cmd"].extend(["--sampling-defaults", "openai", "--weight-version", args.policy_version])
            service["env"]["SGLANG_QWEN4_TRANSFER_CHECKSUM"] = "1"
    info = {
        "layout": args.layout,
        "stable_decode": dual and not getattr(args, "native_batching", False),
        "tp": 2,
        "concurrency": args.concurrency,
        "fast_concurrency": args.fast_concurrency,
        "threshold": args.threshold,
        "visible_devices": len(expected.split(",")),
        "baseline_engines": ["regular", "fast"] if dual else ["prefill", "decode", "decode2"],
        "candidate_engines": list(services),
        "pairs": [],
    }
    print("Launching", list(services), flush=True)
    with pd_service.running(services, services.keys(), args.output, args.startup_timeout) as children:
        if args.verify_isolated:
            info["isolated"] = verify_isolated(args, services, workload, config["text_config"])
            (args.output / "isolated.json").write_text(json.dumps(info["isolated"], indent=2), encoding="utf-8")
            print("Isolated token, logprob and R3 checks passed", flush=True)
        # Exercise both lanes before timing, including PD bootstrap. Use the real
        # prompts with tiny budgets so no warmup samples enter the comparison.
        warm = [dict(row, max_new_tokens=4) for row in workload]
        measure(args, services, warm, "warmup", "rules")
        if transfer:
            report = fast_lane_study.handoffs(
                args.output,
                {key: service["url"] for key, service in services.items()},
                workload,
                config["text_config"],
                timeout=args.timeout,
                recovery="state_transfer",
                policy_version=args.policy_version,
                state_dir=args.state_dir,
            )
            stats = report["cross"]
            if not stats["cases"] or stats["committed"] != stats["cases"]:
                raise RuntimeError("State handoff failed parity or receipt validation")
            print("State handoffs", stats, flush=True)
            return
        for i in range(args.pairs):
            pair = {}
            order = ("baseline", "rules") if i % 2 == 0 else ("rules", "baseline")
            for mode in order:
                pd_service.check_alive(children)
                pair[mode] = measure(args, services, workload, f"{i}-{mode}", mode)
            comparison = longtail_report.compare(pair["baseline"], pair["rules"])
            if not comparison["comparable"]:
                raise RuntimeError("Mismatched workload or policy versions")
            info["pairs"].append({"order": order, **comparison})
            print("Paired comparison", comparison, flush=True)
            (args.output / "comparison.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, choices=["dual", "pd-fast"])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--sglang-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--threshold", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--fast-concurrency", type=int, default=1)
    parser.add_argument("--verify-isolated", action="store_true", help="Check token, logprob and R3 parity at batch 1")
    parser.add_argument(
        "--native-batching",
        action="store_true",
        help="Use the original dual-engine batching and GBSA schedules as a control",
    )
    parser.add_argument("--pairs", type=int, default=2, help="Alternate baseline-first and rules-first pairs")
    parser.add_argument("--state-transfer", action="store_true", help="Run TP2 state handoffs instead of paired timing")
    parser.add_argument("--policy-version", help="Immutable checkpoint label for both state transfer engines")
    parser.add_argument("--mf-protocol", choices=["device_urma", "device_sdma"], default="device_urma")
    parser.add_argument("--rpc-host")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=300)
    parser.set_defaults(
        reference_only=False,
        switch_mode=None,
        base_port=30000,
        bootstrap_port=8998,
        context_length=4096,
        mem_fraction_static=0.70,
    )
    args = parser.parse_args(argv)
    if args.state_transfer and (
        args.layout != "dual"
        or args.native_batching
        or args.workload
        or not args.policy_version
        or args.policy_version.strip() in ("", "None", "default")
    ):
        parser.error("State transfer requires strict dual batching, the built-in workload and --policy-version")
    if args.native_batching and args.layout != "dual":
        parser.error("--native-batching only applies to --layout dual")
    if not 1 <= args.fast_concurrency < args.concurrency:
        parser.error("Fast concurrency must be positive and leave capacity for the regular lane")
    if min(args.pairs, args.timeout, args.startup_timeout, args.threshold) <= 0 or not 2 <= args.concurrency <= 4:
        parser.error("Positive budgets and 2 to 4 concurrent requests required")
    for key in ("model", "sglang_root", "output"):
        setattr(args, key, getattr(args, key).resolve())
    run(args)


if __name__ == "__main__":
    main()
