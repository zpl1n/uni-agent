"""Check in-place Qwen4 TP4 ↔ dual TP2 on a single isolated SGLang Engine."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

if __package__:
    from . import probe_pd
    from . import tp_reshard_smoke as smoke
else:
    import probe_pd
    import tp_reshard_smoke as smoke

RPC = "qwen4_inplace_reshard"


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite seconds")
    return value


def _rows(row, phase):
    values = row[phase]
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"Expected four {phase} results")
    for item in values:
        if item["error"] is not None:
            raise ValueError(f"Rank failed during {phase}")
        _seconds(item["seconds"])
    return [item["result"] for item in values]


def _tokens(tokens):
    if (
        not isinstance(tokens, list)
        or len(tokens) != smoke.TOKENS
        or any(type(token) is not int or token < 0 for token in tokens)
    ):
        raise ValueError("Incomplete greedy generation")
    return tokens


def _check_participants(rows, pids, *, strided=False):
    if len(set(pids)) != 4 or any(type(pid) is not int or pid < 1 for pid in pids):
        raise ValueError("Expected four scheduler processes")
    for rank, row in enumerate(rows):
        replica, local = (rank % 2, rank // 2) if strided else divmod(rank, 2)
        if row != dict(pid=pids[rank], rank=rank, replica=replica, local_rank=local):
            raise ValueError("Scheduler PID or subgroup membership changed")


def verify(report, rounds):
    """Check every rank instead of trusting the RPC return code."""
    if rounds < 1 or len(report["rounds"]) != rounds:
        raise ValueError("Incomplete round trips")
    pids = report["scheduler_pids"]
    _seconds(report["prepare_s"])
    _check_participants(_rows(report, "prepare"), pids)
    baseline = _tokens(report["tp4_baseline"])
    tp2 = None
    counts = set()
    for index, row in enumerate(report["rounds"], 1):
        if row["round"] != index:
            raise ValueError("A scheduler transaction was skipped or repeated")
        _check_participants(_rows(row, "participants"), pids)
        tokens = _rows(row, "tp2_generate")
        if tp2 is None:
            tp2 = _tokens(tokens[0])
        if any(_tokens(t) != tp2 for t in tokens):
            raise ValueError("TP2 replicas or successive generations disagree")
        if _tokens(row["tp4_restored"]) != baseline:
            raise ValueError("Restored TP4 greedy output changed")
        for name, src, dst in (("tp4_to_tp2", 4, 2), ("tp2_to_tp4", 2, 4)):
            for rank, status in enumerate(_rows(row, name)):
                if (
                    status["source_tp"] != src
                    or status["target_tp"] != dst
                    or status["target_rank"] != rank % dst
                    or status["verify"] is not True
                    or status["verify_reference"] is not (dst == 4)
                    or type(status["param_count"]) is not int
                    or status["param_count"] <= 0
                    or type(status["bytes_written"]) is not int
                    or status["bytes_written"] <= 0
                ):
                    raise ValueError(f"Missing weight evidence for {name}, rank {rank}")
                counts.add(status["param_count"])
        if len(counts) != 1:
            raise ValueError("Parameter counts disagree")
        _seconds(row["tp4_generate_s"])
        elapsed = _seconds(row["rpc_s"])
        minimum = sum(max(item["seconds"] for item in row[key]) for key in ("tp4_to_tp2", "tp2_generate", "tp2_to_tp4"))
        if elapsed + 0.001 < minimum:
            raise ValueError("Transaction timer does not cover all phases")


def _workers(engine):
    workers = engine._scheduler_init_result.scheduler_procs
    if len(workers) != 4 or any(not p.is_alive() for p in workers):
        raise RuntimeError("Expected the original four schedulers to remain alive")
    return [p.pid for p in workers]


def measure(engine, ids, rounds):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Expected at least one round trip")
    pids = _workers(engine)
    baseline = smoke.greedy(engine, ids)
    start = time.perf_counter()
    setup = engine.collective_rpc(RPC, action="prepare")
    report = dict(
        scheduler_pids=pids,
        tp4_baseline=baseline,
        prepare=setup["prepare"],
        prepare_s=time.perf_counter() - start,
        rounds=[],
    )
    _check_participants(_rows(report, "prepare"), pids)
    print(f"Prepared one engine with scheduler PIDs {pids}", flush=True)
    payload = json.dumps(ids)
    for index in range(1, rounds + 1):
        start = time.perf_counter()
        row = engine.collective_rpc(RPC, action="roundtrip", input_ids=payload)
        row["rpc_s"] = time.perf_counter() - start
        start = time.perf_counter()
        row["tp4_restored"] = smoke.greedy(engine, ids)
        row["tp4_generate_s"] = time.perf_counter() - start
        if _workers(engine) != pids:
            raise RuntimeError("Scheduler PIDs changed")
        report["rounds"].append(row)
        verify(report, index)
        times = {key: max(r["seconds"] for r in row[key]) for key in ("tp4_to_tp2", "tp2_generate", "tp2_to_tp4")}
        print(f"Round {index} rpc_s={row['rpc_s']:.6f} slowest_rank_s={times}", flush=True)
    return report


def run(args):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("Run in an isolated container with physical devices 0..3")
    if args.report.exists():
        raise FileExistsError(args.report)
    if args.rounds < 1:
        raise ValueError("Supply at least one round")
    args.report.parent.mkdir(exist_ok=True, parents=True)
    ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    probe_pd.payload_for(ids, smoke.TOKENS)
    if len(ids) > 1024:
        raise ValueError("Use at most 1024 prompt tokens")
    args.sglang_root = args.sglang_root.resolve()
    if not (args.sglang_root / "python/sglang/srt/weight_sync/qwen4_inplace.py").is_file():
        raise ValueError("Missing SGLang in-place TP support")
    env, argv = smoke.reference_args(args, args.report.parent, 4, 0)
    os.environ.update(env, SGLANG_QWEN4_INPLACE_TP="1")
    sys.path.insert(0, env["PYTHONPATH"])
    for key, value in (("--context-length", "2048"), ("--max-running-requests", "2")):
        argv[argv.index(key) + 1] = value
    argv.extend(
        [
            "--max-total-tokens",
            "4096",
            "--chunked-prefill-size",
            "1024",
            "--disable-overlap-schedule",
            "--watchdog-timeout",
            "1800",
        ]
    )
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    with Engine(server_args=prepare_server_args(argv)) as engine:
        report = measure(engine, ids, args.rounds)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump({"success": True, **report}, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
