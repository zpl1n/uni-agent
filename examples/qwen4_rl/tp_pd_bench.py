"""Measure paired TP4 P/D ↔ two TP2 P/D pairs on the same eight NPU workers."""

import argparse
import json
import multiprocessing
import os
import socket
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import pd_service, probe_pd, tp_inplace, tp_pd_report, tp_reshard_smoke
else:
    import pd_service
    import probe_pd
    import tp_inplace
    import tp_pd_report
    import tp_reshard_smoke

SIDES = ("regular", "fast")


def _worker(pipe, side, args, root, ids):
    i = SIDES.index(side)
    env, argv = tp_reshard_smoke.reference_args(args, root, 4, 4 * i)
    graph = getattr(args, "graph", False)
    if graph:
        # Direct RPC serves exactly one request per Decode replica. Do not
        # capture larger graphs or change the scheduler between timing arms.
        argv.remove("--disable-decode-cuda-graph")
        argv.extend(["--cuda-graph-max-bs-decode", "1", "--prefill-max-requests", "1"])
    options = argparse.Namespace(
        model=args.model_path,
        sglang_root=args.sglang_root,
        reference_only=False,
        switch_mode=None,
        base_port=30000,
        bootstrap_port=8998,
        context_length=2048,
        rpc_host=args.rpc_host,
        mf_protocol="device_sdma",
    )
    env.update(pd_service.plan(options, root)["prefill"]["env"])
    env.update(
        SGLANG_QWEN4_INPLACE_TP="1",
        SGLANG_QWEN4_PD_ROOT=str(root),
        SGLANG_QWEN4_PD_GRAPH="1" if graph else "0",
        SGLANG_QWEN4_PD_SIDE=side,
        SGLANG_QWEN4_PD_VERSION="0",
        SGLANG_QWEN4_PD_STRIDED="1" if args.strided else "0",
        SGLANG_NPU_QSA_BATCH_INVARIANT="1",
    )
    for k in ("SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE", "SGLANG_QWEN4_HANDOFF_DIR", "SGLANG_QWEN4_HANDOFF_SLOT"):
        os.environ.pop(k, None)
    os.environ.update(env)
    sys.path.insert(0, env["PYTHONPATH"])
    for k, v in (("--port", 30000 + 100 * i), ("--context-length", 2048), ("--max-running-requests", 2)):
        argv[argv.index(k) + 1] = str(v)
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
            str(31000 + 100 * i),
            "--weight-version",
            "0",
        ]
    )

    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    with pipe, Engine(server_args=prepare_server_args(argv)) as engine:
        pids = tp_inplace._workers(engine)
        baseline = tp_reshard_smoke.greedy(engine, ids)
        prepared = engine.collective_rpc(tp_inplace.RPC, action="prepare")
        tp_inplace._check_participants(tp_inplace._rows(prepared, "prepare"), pids, strided=args.strided)
        pipe.send(dict(pids=pids, baseline=baseline))
        while (step := pipe.recv()) is not None:
            try:
                if "requests" in step:
                    report = engine.collective_rpc(
                        tp_inplace.RPC,
                        action="pd_online",
                        sequence=step["sequence"],
                        target_tp=step["target_tp"],
                        requests=json.dumps(step["requests"]),
                    )
                else:
                    report = engine.collective_rpc(tp_inplace.RPC, action="pd", input_ids=json.dumps(ids), **step)
                if tp_inplace._workers(engine) != pids:
                    raise RuntimeError("Scheduler changed during PD transition")
                pipe.send(report)
            except Exception:
                (root / "failed").touch()
                raise


@contextmanager
def _session(side, args, root, ids):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_worker, args=(child, side, args, root, ids))
    with parent, child:
        proc.start()
        child.close()
        try:
            yield parent
        finally:
            try:
                parent.send(None)
            except (EOFError, ConnectionError):
                pass
            proc.join()
    if proc.exitcode:
        raise RuntimeError(f"{side} exited with {proc.exitcode}")


def _read(pipe, side):
    if not pipe.poll(1800):
        raise TimeoutError(f"{side} failed to return its PD result")
    try:
        return pipe.recv()
    except (EOFError, ConnectionError) as exc:
        raise RuntimeError(f"{side} worker disconnected") from exc


def measure(pipes, rounds, stream, *, strided=False):
    ready = {k: _read(v, k) for k, v in pipes.items()}
    baseline = ready["regular"]["baseline"]
    if baseline != ready["fast"]["baseline"] or len(baseline) != 4:
        raise RuntimeError("TP4 baseline tokens disagree")
    print("Both engines prepared", baseline, flush=True)
    records = []
    stages = ["baseline", "verify", "verify", "warmup", "warmup"] + ["timed"] * (2 * rounds) + ["verify", "verify"]
    for seq, kind in enumerate(stages):
        tp = 2 if seq % 2 else 4
        step = dict(sequence=seq, kind=kind)
        # Wall clock covers the controller, both concurrent device groups,
        # layout commit, state transfer, and all four returned tokens.
        start = time.perf_counter()
        for pipe in pipes.values():
            pipe.send(step)
        engines = {side: _read(pipe, side) for side, pipe in pipes.items()}
        wall = time.perf_counter() - start
        row = dict(**step, tp=tp, wall_s=wall, engines=engines)
        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        for side, report in engines.items():
            tp_inplace._check_participants(
                tp_inplace._rows(report, "participants"), ready[side]["pids"], strided=strided
            )
            if report["sequence"] != seq or report["tp"] != tp:
                raise RuntimeError("Stale PD response")
            for item in tp_inplace._rows(report, "pd"):
                expected = baseline if item["role"] == "decode" else baseline[:1]
                if item["tokens"] != expected:
                    raise RuntimeError(f"PD token mismatch at step {seq} on {side}: {item['tokens']} != {expected}")
            for stats in tp_inplace._rows(report, "transfer") if seq else []:
                if stats["verify"] != (kind == "verify") or stats["verify_reference"] != (kind == "verify" and tp == 4):
                    raise RuntimeError("Mismatched verification mode")
        records.append(row)
        weights = [item for r in engines.values() for item in r["transfer"]]
        slow = max((item["seconds"] for item in weights), default=0)
        calls = max((item["result"]["gather_calls"] for item in weights), default=0)
        print(f"Step {seq} {kind} TP{tp} wall={wall:.5f} weights={slow:.5f} gathers={calls}", flush=True)
    return tp_pd_report.summarize(records, rounds, baseline, strided=strided)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--rpc-host", default=socket.gethostbyname(socket.gethostname()))
    parser.add_argument(
        "--strided", action="store_true", help="Use interleaved TP2 replicas and a two-slot exchange pipeline"
    )
    args = parser.parse_args()
    if args.rounds < 1 or os.getenv("ASCEND_RT_VISIBLE_DEVICES") != pd_service.DEVICES:
        parser.error("Need positive rounds and eight dedicated Ascend devices")
    ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    probe_pd.payload_for(ids, 4)
    if not 1 <= len(ids) <= 1024:
        parser.error("Expected 1..1024 prompt tokens")
    args.sglang_root = args.sglang_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="qwen4-pd-") as name, ExitStack() as stack:
        root = Path(name).resolve()
        (root / "tent.json").write_text(json.dumps(pd_service.tent_config(args.rpc_host)))
        pipes = {k: stack.enter_context(_session(k, args, root, ids)) for k in SIDES}
        with (args.output / "steps.jsonl").open("x", encoding="utf-8") as stream:
            summary = measure(pipes, args.rounds, stream, strided=args.strided)
    summary.update(
        strided=args.strided, scope="exclusive_engine_pd", prompt_tokens=len(ids), output_tokens=4, version="0"
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        print(json.dumps(summary, indent=2, allow_nan=False), file=out)
    print("Paired TP4/TP2 PD validation passed", flush=True)


if __name__ == "__main__":
    main()
