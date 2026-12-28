"""Check a synthetic BF16 update over native Ascend IPC and live TP2/TP4 rebuilding.

Each of two independent TP2 engines receives the same changed HF projection.
This exercises the rollout weight path without an optimizer or an RL step.
"""

import argparse
import json
import multiprocessing
import os
import secrets
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import tp_reshard_smoke as smoke
else:
    import tp_reshard_smoke as smoke


REPLICAS = ("tp2_a", "tp2_b")


def changed_projection(model):
    """Change one entry in each TP4 column partition of a real row-parallel layer."""
    import torch
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    key = next(
        (k for k in sorted(index) if k.startswith("model.") and k.endswith(".linear_attn.out_proj.weight")), None
    )
    if key is None:
        raise ValueError("Missing Qwen4 GDN output projection")
    with safe_open(model / index[key], framework="pt", device="cpu") as reader:
        weight = reader.get_tensor(key).clone().contiguous()
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or not weight.numel() or weight.shape[1] % 4:
        raise ValueError("Expected a BF16 projection divisible across four ranks")
    cells = weight[0, :: weight.shape[1] // 4]
    original = cells.clone()
    cells.add_(1 / 64)
    if not torch.isfinite(cells).all() or not (cells != original).all():
        raise ValueError("Synthetic update must change a finite value on every TP4 rank")
    return key, weight


def check_projection(path, key, weight, tp, version):
    """Compare directly to the changed HF matrix, independent of SGLang's reshard code."""
    import torch
    from safetensors import safe_open

    name = key.replace("model.language_model.", "model.")
    for rank, expected in enumerate(weight.chunk(tp, dim=1)):
        with safe_open(path / f"rank-{rank}" / "weights.safetensors", framework="pt", device="cpu") as reader:
            if reader.metadata() != {
                "format": "sglang-qwen4-bf16-v1",
                "tp": str(tp),
                "rank": str(rank),
                "version": version,
            }:
                raise ValueError(f"Wrong IPC snapshot metadata at {path.name} rank {rank}")
            actual = reader.get_tensor(name)
            if actual.dtype != weight.dtype or not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                raise ValueError(f"IPC projection mismatch at {path.name} rank {rank}")


def ipc_payload(weight, base):
    import torch
    from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor
    from sglang.srt.utils import MultiprocessingSerializer
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

    monkey_patch_torch_reductions()
    live, handles = [], []
    # The HF loader selects its own shard. Each rank needs its own full tensor handle.
    for device in (base, base + 1):
        with torch.npu.device(device):
            live.append(weight.to(f"npu:{device}"))
            torch.npu.synchronize()
            handles.append(MultiprocessingSerializer.serialize(live[-1]))
    return live, LocalSerializedTensor(values=handles)


def update(engine, key, weight, base):
    def check(result):
        success, message = result
        if not success:
            raise RuntimeError(message)

    live, payload = ipc_payload(weight, base)
    check(engine.begin_weight_update())
    try:
        check(engine.update_weights_from_tensor([(key, payload)], load_format=None, flush_cache=False))
    finally:
        check(engine.end_weight_update())
    if not engine.flush_cache().success:
        raise RuntimeError("Cache flush failed after synthetic IPC")
    del live  # Keep each producer allocation alive through the synchronous acknowledgements.


def source_worker(stage, args, directory, version, ids):
    tp, base, _, _ = smoke.STAGES[stage]
    env, argv = smoke.reference_args(args, directory, tp, base)
    os.environ.update(env)
    sys.path.insert(0, env["PYTHONPATH"])
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    key, weight = changed_projection(args.model_path)
    with Engine(server_args=prepare_server_args(argv)) as engine:
        update(engine, key, weight, base)
        destination = directory / stage
        destination.mkdir(mode=0o700)
        engine.collective_rpc("qwen4_tp_snapshot", action="export", path=str(destination), version=version)
        tokens = smoke.greedy(engine, ids)
    result = {"stage": stage, "tp": tp, "base_gpu_id": base, "greedy_ids": tokens}
    (directory / f"{stage}.json").write_text(json.dumps(result), encoding="utf-8")


def launch(target, stage, args, directory, version, ids):
    print(f"Starting {target.__name__} {stage}", flush=True)
    process = multiprocessing.get_context("spawn").Process(target=target, args=(stage, args, directory, version, ids))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{stage} worker exited with status {process.exitcode}")
    return json.loads((directory / f"{stage}.json").read_text(encoding="utf-8"))


def run(args):
    if not os.getenv("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("Declare ASCEND_RT_VISIBLE_DEVICES in the dedicated container")
    smoke.visible_devices()
    if args.report.exists():
        raise FileExistsError(args.report)
    if not (args.sglang_root / "python/sglang/srt/entrypoints/engine.py").is_file():
        raise ValueError("Missing SGLang checkout")
    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen4_moe" or any(
        c.get("quantization_config") or c.get("compression_config") for c in (config, config.get("text_config") or {})
    ):
        raise ValueError("Expected an unquantized Qwen4 MoE checkpoint")
    key, weight = changed_projection(args.model_path)
    version = "synthetic-ipc-" + secrets.token_hex(16)
    ids = list(range(100, 132))
    with tempfile.TemporaryDirectory(dir=args.scratch_dir, prefix="tp-ipc-") as tmp:
        directory = Path(tmp).resolve()
        sources = directory / "synthetic_ipc"
        sources.mkdir(mode=0o700)
        originals = []
        for stage in REPLICAS:
            originals.append(launch(source_worker, stage, args, sources, version, ids))
            check_projection(sources / stage, key, weight, 2, version)
        # The existing non-base worker takes two reference directories. Never
        # pass a training step or publish its training-specific source labels.
        rebuild = argparse.Namespace(**vars(args), trained_dir=sources)
        stages = []
        for stage, (tp, _, _, export) in smoke.STAGES.items():
            stages.append(launch(smoke.worker, stage, rebuild, directory, version, ids))
            if export:
                check_projection(directory / stage, key, weight, tp, version)
        smoke.check_stages(stages)
        if any(source["greedy_ids"] != stages[1]["greedy_ids"] for source in originals):
            raise ValueError("TP2 greedy tokens changed after synthetic IPC round trip")
        stages[0]["sources"] = [f"synthetic_ipc/{stage}" for stage in REPLICAS]
    report = {
        "success": True,
        "mode": "synthetic_ipc",
        "version": version,
        "trained_step": None,
        "parameter": key,
        "changed_values": 4,
        "ipc_sources": originals,
        "stages": stages,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    # Publish atomically without replacing an existing result, even on a race.
    with tempfile.TemporaryDirectory(dir=args.report.parent) as tmp:
        pending = Path(tmp) / "report.json"
        pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.link(pending, args.report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "sglang-root", "scratch-dir", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.sglang_root = args.sglang_root.resolve()
    run(args)


if __name__ == "__main__":
    main()
