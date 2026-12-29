"""Time TP4 <-> two TP2 engines kept alive on the same four Ascend devices."""

import json
import multiprocessing
import os
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import tp_reshard_smoke as smoke
    from .resident_report import verify_resident
else:
    import tp_reshard_smoke as smoke
    from resident_report import verify_resident


LAYOUTS = {"tp2_a": (2, 0), "tp2_b": (2, 2), "tp4": (4, 0)}
REPLICAS = ("tp2_a", "tp2_b")


def engine_args(slot, args, directory):
    tp, base = LAYOUTS[slot]
    env, argv = smoke.reference_args(args, directory, tp, base)
    index = list(LAYOUTS).index(slot)
    # Each device holds both layouts. Bound KV capacity directly instead of
    # allowing the first engine to allocate a fraction of all free memory.
    for key, value in (
        ("--port", 30000 + 100 * index),
        ("--context-length", 4096),
        ("--max-running-requests", 2),
        ("--mem-fraction-static", 0.95),
    ):
        argv[argv.index(key) + 1] = str(value)
    argv.extend(
        [
            "--max-total-tokens",
            "8192",
            "--chunked-prefill-size",
            "1024",
            "--nccl-port",
            str(31000 + 100 * index),
            "--sleep-on-idle",
        ]
    )
    return env, argv


def identity(engine):
    workers = engine._scheduler_init_result.scheduler_procs
    if not workers or not all(p.is_alive() for p in workers):
        raise RuntimeError("A resident scheduler exited")
    return {"pid": os.getpid(), "scheduler_pids": [p.pid for p in workers]}


def execute(engine, slot, command, version, ids):
    result = {"slot": slot, "action": command["action"]}
    start = time.perf_counter()
    engine.collective_rpc("qwen4_tp_snapshot", version=version, **command)
    result["rpc_s"] = time.perf_counter() - start
    if command["action"] == "restore":
        start = time.perf_counter()
        result["greedy_ids"] = smoke.greedy(engine, ids)
        result["generate_s"] = time.perf_counter() - start
    return {**result, **identity(engine)}


def worker(pipe, slot, args, directory, version, ids):
    start = time.perf_counter()
    env, argv = engine_args(slot, args, directory)
    os.environ.update(env)
    sys.path.insert(0, env["PYTHONPATH"])
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    tp, base = LAYOUTS[slot]
    with pipe, Engine(server_args=prepare_server_args(argv)) as engine:
        baseline = smoke.greedy(engine, ids)
        pipe.send(
            dict(
                tp=tp,
                base_gpu_id=base,
                baseline_ids=baseline,
                startup_s=time.perf_counter() - start,
                **identity(engine),
            )
        )
        while (command := pipe.recv()) is not None:
            pipe.send(execute(engine, slot, command, version, ids))


@contextmanager
def session(slot, args, directory, version, ids):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, slot, args, directory, version, ids))
    print(f"Starting resident {slot}", flush=True)
    with parent, child:
        process.start()
        child.close()
        try:
            yield parent
        finally:
            try:
                parent.send(None)
            except (EOFError, ConnectionError):
                pass
            process.join()
    if process.exitcode:
        raise RuntimeError(f"{slot} exited with status {process.exitcode}")


def observe(pipe, label):
    try:
        value = pipe.recv()
    except (EOFError, ConnectionError) as exc:
        raise RuntimeError(f"{label}: resident worker disconnected") from exc
    print(f"resident {label} {json.dumps(value)}", flush=True)
    return value


def exchange(pipes, commands):
    # Fan out both TP2 commands before waiting for either reply.
    for slot, command in commands.items():
        pipes[slot].send(command)
    return [observe(pipes[slot], slot) for slot in commands]


def run_round(pipes, directory, trained, first):
    source = directory / "tp4_source"
    for path in (source, directory / "tp2_a", directory / "tp2_b"):
        path.mkdir(mode=0o700)
    start = time.perf_counter()
    ops = exchange(pipes, {"tp4": dict(action="export", path=str(source))})
    restores = {}
    for slot in REPLICAS:
        params = smoke.restore_args(slot, directory, trained)
        if trained is not None:
            params["require_changed"] = first
        restores[slot] = dict(action="restore", **params)
    ops.extend(exchange(pipes, restores))
    forward = time.perf_counter() - start

    start = time.perf_counter()
    ops.extend(exchange(pipes, {s: dict(action="export", path=str(directory / s)) for s in REPLICAS}))
    # The original TP4 already holds the current version. Verify against its
    # immutable export, and check readback even when source and target agree.
    params = smoke.restore_args("tp4_restored", directory, trained)
    params.update(reference_path=str(source), require_changed=False)
    ops.extend(exchange(pipes, {"tp4": dict(action="restore", **params)}))
    reverse = time.perf_counter() - start
    return {"forward_s": forward, "reverse_s": reverse, "operations": ops}


def run_resident(args, version, ids):
    if len(ids) + smoke.TOKENS > 4096:
        raise ValueError("Resident prompt exceeds the 4096-token context")
    report = {"version": version, "trained_step": args.trained_step, "sessions": {}, "rounds": []}
    with tempfile.TemporaryDirectory(dir=args.scratch_dir, prefix="tp-resident-") as root, ExitStack() as stack:
        directory = Path(root).resolve()
        pipes = {}
        for slot in LAYOUTS:
            pipe = stack.enter_context(session(slot, args, directory, version, ids))
            pipes[slot] = pipe
            report["sessions"][slot] = observe(pipe, f"{slot} ready")
        if args.trained_dir is not None:
            params = smoke.restore_args("tp4_source", directory, args.trained_dir)
            report["bootstrap"] = exchange(pipes, {"tp4": dict(action="restore", **params)})[0]
        for idx in range(args.resident_rounds):
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                row = run_round(pipes, Path(tmp), args.trained_dir, idx == 0)
                report["rounds"].append(row)
                verify_resident(report)
                if "bootstrap" in report and row["operations"][-1]["greedy_ids"] != report["bootstrap"]["greedy_ids"]:
                    raise RuntimeError("Restored TP4 output differs from the trained source")
                print(
                    f"resident round={idx + 1} forward_s={row['forward_s']:.6f} reverse_s={row['reverse_s']:.6f}",
                    flush=True,
                )
    with args.report.open("x", encoding="utf-8") as out:
        json.dump({**report, "success": True}, out, indent=2)
