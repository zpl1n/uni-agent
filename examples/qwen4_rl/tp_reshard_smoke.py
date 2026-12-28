"""Check live Qwen4 TP4 -> two TP2 replicas -> TP4 in an isolated Ascend container."""

import argparse
import json
import multiprocessing
import os
import secrets
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import pd_service, probe_pd
else:
    import pd_service
    import probe_pd


# Each destination starts with its own independently loaded checkpoint.
# The RPC checks the imported tensors against that reference and reads them back.
STAGES = {
    # stage: (tp, base_gpu_id, source snapshots, export)
    "tp4_source": (4, 0, (), True),
    "tp2_a": (2, 0, ("tp4_source",), True),
    "tp2_b": (2, 2, ("tp4_source",), True),
    "tp4_restored": (4, 0, ("tp2_a", "tp2_b"), False),
}
TOKENS = 4


def reference_args(args, directory, tp, base):
    # Reuse the exact Qwen4 reference loader and NPU settings without starting HTTP.
    options = argparse.Namespace(
        model=args.model_path,
        sglang_root=args.sglang_root,
        reference_only=True,
        switch_mode="rebalance" if tp == 2 else None,
        base_port=30000,
        context_length=8192,
        mem_fraction_static=0.70 if tp == 2 else 0.50,
    )
    reference = pd_service.plan(options, directory)["reference"]
    cmd = reference["cmd"]
    argv = cmd[cmd.index("--model-path") :]
    argv[argv.index("--base-gpu-id") + 1] = str(base)
    return reference["env"], argv


def greedy(engine, ids):
    output = engine.generate(**probe_pd.payload_for(list(ids), TOKENS))
    tokens, _ = probe_pd.sampled(output, TOKENS, "TP reshard")
    return tokens


def worker(stage, args, directory, version, ids):
    tp, base, sources, export = STAGES[stage]
    env, argv = reference_args(args, directory, tp, base)
    os.environ.update(env)
    sys.path.insert(0, env["PYTHONPATH"])
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    with Engine(server_args=prepare_server_args(argv)) as engine:
        before = greedy(engine, ids)
        if sources:
            engine.collective_rpc(
                "qwen4_tp_snapshot",
                action="restore",
                path=str(directory / sources[0]),
                replica_path=str(directory / sources[1]) if len(sources) == 2 else None,
                version=version,
                verify_reference=True,
            )
            if greedy(engine, ids) != before:
                raise RuntimeError(f"{stage}: greedy tokens changed after resharding")
        if export:
            destination = directory / stage
            destination.mkdir(mode=0o700)
            engine.collective_rpc(
                "qwen4_tp_snapshot",
                action="export",
                path=str(destination),
                version=version,
                verify_reference=False,
            )
    # A missing marker also catches a worker that exited early with status 0.
    result = {"stage": stage, "tp": tp, "base_gpu_id": base, "sources": sources, "greedy_ids": before}
    (directory / f"{stage}.json").write_text(json.dumps(result), encoding="utf-8")


def check_stages(stages):
    """Compare like-for-like. TP2 and TP4 can have different reduction order."""
    if [s["stage"] for s in stages] != list(STAGES):
        raise ValueError("Incomplete TP4 -> two TP2 -> TP4 sequence")
    reference = {}
    for stage in stages:
        tokens = stage["greedy_ids"]
        if len(tokens) != TOKENS or reference.setdefault(stage["tp"], tokens) != tokens:
            raise ValueError(f"{stage['stage']}: inconsistent greedy tokens for the same TP")


def run(args):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != pd_service.DEVICES:
        raise ValueError(f"Use the dedicated container with ASCEND_RT_VISIBLE_DEVICES={pd_service.DEVICES}")
    if not (args.sglang_root / "python/sglang/srt/entrypoints/engine.py").is_file():
        raise ValueError("Missing SGLang checkout. Pass --sglang-root.")
    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or {}
    if config.get("model_type") != "qwen4_moe" or any(
        c.get("quantization_config") or c.get("compression_config") for c in (config, text)
    ):
        raise ValueError("Expected an unquantized Qwen4 MoE checkpoint")
    ids = json.loads(args.input_ids.read_text(encoding="utf-8")) if args.input_ids else list(range(100, 132))
    probe_pd.payload_for(ids, TOKENS)
    if max(ids) >= text["vocab_size"] or len(ids) + TOKENS > 8192:
        raise ValueError("Prompt exceeds vocabulary or context length")
    if args.report.exists():
        raise FileExistsError(args.report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    version = secrets.token_hex(16)
    stages = []
    # Engine.shutdown tears down all descendants of its caller. Isolate ownership
    # and runtime globals in a fresh interpreter for each sequential engine.
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(dir=args.scratch_dir, prefix="tp-reshard-") as tmp:
        directory = Path(tmp).resolve()
        for stage in STAGES:
            print(f"Starting {stage}", flush=True)
            process = ctx.Process(target=worker, args=(stage, args, directory, version, ids))
            process.start()
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"{stage} worker exited with status {process.exitcode}")
            stages.append(json.loads((directory / f"{stage}.json").read_text(encoding="utf-8")))
    check_stages(stages)
    with args.report.open("x", encoding="utf-8") as report:
        json.dump({"success": True, "version": version, "stages": stages}, report, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--scratch-dir", required=True, type=Path, help="Existing private writable snapshot storage")
    parser.add_argument("--report", required=True, type=Path, help="New JSON file, created only after all checks pass")
    parser.add_argument("--sglang-root", type=Path, default=Path(__file__).resolve().parent / "../../../sglang")
    parser.add_argument("--input-ids", type=Path, help="Optional preflight prompt JSON instead of synthetic token IDs")
    args = parser.parse_args()
    args.sglang_root = args.sglang_root.resolve()
    run(args)


if __name__ == "__main__":
    main()
