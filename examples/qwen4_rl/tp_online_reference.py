"""Replay online Qwen4 prompts against three independently loaded checkpoint engines."""

import argparse
import json
import math
import multiprocessing
import os
import sys
from pathlib import Path

if __package__:
    from . import pd_service, probe_pd, tp_online_queue, tp_online_report, tp_reshard_smoke
else:
    import pd_service
    import probe_pd
    import tp_online_queue
    import tp_online_report
    import tp_reshard_smoke

# Physical first device, tensor parallel width. The TP2 copies see opposite input orders.
LAYOUT = {"tp4": (0, 4), "tp2_a": (4, 2), "tp2_b": (6, 2)}


def prompts(ids, peer, runs, summary):
    """Include actual continuations even where earlier greedy tokens diverged."""
    verdict = tp_online_report.summarize(runs, summary["rounds"], paired_control=summary["paired_control"])
    if verdict["status"] != summary["status"] or summary["budget"] != 4:
        raise ValueError("Expected a four-token replay and its matching verdict")
    cases = {}

    def add(name, prompt):
        probe_pd.payload_for(prompt, 4)
        key = tp_online_queue.fingerprint(prompt)
        cases.setdefault(key, dict(name=name, ids=list(prompt), observations=[]))
        return cases[key]

    for name, prompt in (("first", ids), ("peer", peer), ("newline", ids + [198])):
        case = add(name, prompt)
        for tp in (4, 2):
            case["observations"].append((tp, summary["prompt_audit"][f"tp{tp}"][name], "diagnose"))
    if len(cases) != 3:
        raise ValueError("Need three distinct probe prompts")
    for row in runs:
        history = {}
        for event in row["events"]:
            for rid, digest, tokens in zip(event["rids"], event["inputs"], event["tokens"], strict=True):
                uid, _, turn = rid.rpartition(".")
                prompt = history.get(uid, peer if uid.endswith("s1") else ids)
                if digest != tp_online_queue.fingerprint(prompt) or len(tokens) != 4:
                    raise ValueError("Replay input mismatch")
                case = add(f"turn-{turn}-{len(cases)}", prompt)
                case["observations"].append((event["tp"], tokens, "serve"))
                history[uid] = prompt + tokens + ids
    return cases


def configure(args, name):
    base, tp = LAYOUT[name]
    env, argv = tp_reshard_smoke.reference_args(args, args.output, tp, base)
    os.environ.update(env, SGLANG_NPU_QSA_BATCH_INVARIANT="1")
    sys.path.insert(0, env["PYTHONPATH"])
    for flag, value in (("--port", 30000 + 100 * base), ("--context-length", 2048), ("--max-running-requests", 2)):
        argv[argv.index(flag) + 1] = str(value)
    argv.extend(
        [
            "--max-total-tokens",
            "4096",
            "--chunked-prefill-size",
            "1024",
            "--disable-overlap-schedule",
            "--watchdog-timeout",
            "1800",
            "--nccl-port",
            str(31000 + 100 * base),
        ]
    )
    return argv


def native(args, name, cases):
    argv = configure(args, name)
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    order = list(cases)
    if name == "tp2_b":
        order = order[1:] + order[:1]
    results = {}
    with Engine(server_args=prepare_server_args(argv)) as engine:
        for key in order:
            payload = probe_pd.payload_for(cases[key]["ids"], 4)
            output = engine.generate(**payload, top_logprobs_num=3)
            tokens, logprobs = probe_pd.sampled(output, 4, name)
            top = output["meta_info"].get("output_top_logprobs") or []
            scores = [
                [[int(t[1]), float(t[0])] for t in step if t[0] is not None and math.isfinite(t[0])] for step in top
            ]
            results[key] = dict(tokens=tokens, logprobs=logprobs, top=scores)
            print("Checkpoint", name, cases[key]["name"], tokens, flush=True)
    (args.output / f"{name}.json").write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


def compare(cases, outputs):
    if set(outputs) != set(LAYOUT) or any(set(out) != set(cases) for out in outputs.values()):
        raise ValueError("Incomplete reference results")
    rows = []
    totals = {2: 0, 4: 0}
    mismatches = {2: 0, 4: 0}
    for key, case in cases.items():
        native_tokens = {name: out[key]["tokens"] for name, out in outputs.items()}
        if any(len(ts) != 4 or any(type(t) is not int or t < 0 for t in ts) for ts in native_tokens.values()):
            raise ValueError("Invalid reference tokens")
        if native_tokens["tp2_a"] != native_tokens["tp2_b"]:
            raise ValueError("Native TP2 replicas disagree")
        observed = {2: [], 4: []}
        for tp, tokens, kind in case["observations"]:
            if tokens not in observed[tp]:
                observed[tp].append(tokens)
            if kind == "serve":
                totals[tp] += 1
                mismatches[tp] += int(tokens != native_tokens["tp4" if tp == 4 else "tp2_a"])
        rows.append(
            dict(
                name=case["name"],
                digest=key,
                length=len(case["ids"]),
                observed=observed,
                native=native_tokens,
                cross_tp_equal=native_tokens["tp4"] == native_tokens["tp2_a"],
            )
        )
    return dict(
        cases=rows,
        requests=totals,
        same_tp_mismatches=mismatches,
        native_divergences=sum(not r["cross_tp_equal"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model-path", "sglang-root", "input-ids", "peer-input-ids", "online-dir", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != pd_service.DEVICES:
        parser.error("Need eight dedicated Ascend devices")

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    runs = [json.loads(line) for line in (args.online_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = prompts(read(args.input_ids), read(args.peer_input_ids), runs, read(args.online_dir / "summary.json"))
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=native, args=(args, name, cases)) for name in LAYOUT]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    if any(w.exitcode for w in workers):
        raise RuntimeError("Native checkpoint probe failed")
    result = compare(cases, {name: read(args.output / f"{name}.json") for name in LAYOUT})
    (args.output / "reference.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Same-TP mismatches", result["same_tp_mismatches"], flush=True)


if __name__ == "__main__":
    main()
