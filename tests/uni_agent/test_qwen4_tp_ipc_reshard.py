"""CPU checks for the synthetic Qwen4 IPC to TP4 round trip."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from examples.qwen4_rl import tp_ipc_reshard as ipc

KEY = "model.language_model.layers.0.linear_attn.out_proj.weight"
RUNTIME = "model.layers.0.linear_attn.out_proj.weight"


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    engine = tmp_path / "python/sglang/srt/entrypoints/engine.py"
    engine.parent.mkdir(parents=True)
    engine.touch()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {KEY: "model.safetensors"}}))
    save_file({KEY: torch.zeros((3, 8), dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    return SimpleNamespace(
        model_path=tmp_path, sglang_root=tmp_path, scratch_dir=tmp_path, report=tmp_path / "out.json"
    )


def snapshot(path, tp, version, weight):
    for rank, shard in enumerate(weight.chunk(tp, dim=1)):
        dest = path / f"rank-{rank}"
        dest.mkdir(parents=True)
        metadata = {"format": "sglang-qwen4-bf16-v1", "tp": str(tp), "rank": str(rank), "version": version}
        save_file({RUNTIME: shard.contiguous()}, dest / "weights.safetensors", metadata=metadata)


def test_expected_projection_is_independent_and_bit_exact(args):
    key, weight = ipc.changed_projection(args.model_path)
    assert key == KEY
    assert weight.nonzero().tolist() == [[0, 0], [0, 2], [0, 4], [0, 6]]
    assert torch.equal(weight, ipc.changed_projection(args.model_path)[1])
    path = args.scratch_dir / "snapshot"
    snapshot(path, 4, "v", weight)
    ipc.check_projection(path, key, weight, 4, "v")
    with pytest.raises(ValueError, match="metadata"):
        ipc.check_projection(path, key, weight, 4, "wrong")
    weight[-1, -1] = -0.0
    with pytest.raises(ValueError, match="projection mismatch.*rank 3"):
        ipc.check_projection(path, key, weight, 4, "v")


@pytest.mark.parametrize(
    "bad", [torch.zeros(2, 4), torch.zeros(2, 6, dtype=torch.bfloat16), torch.full((2, 4), 128, dtype=torch.bfloat16)]
)
def test_rejects_unusable_projection(args, bad):
    save_file({KEY: bad}, args.model_path / "model.safetensors")
    with pytest.raises(ValueError):
        ipc.changed_projection(args.model_path)


def test_native_rank_order(monkeypatch):
    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, "sglang.srt." + name, SimpleNamespace(**attrs))

    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=nullcontext, synchronize=lambda: None), raising=False)
    module("model_executor.model_runner_components.weight_updater", LocalSerializedTensor=SimpleNamespace)
    module("utils", MultiprocessingSerializer=SimpleNamespace(serialize=str.encode))
    module("utils.patch_torch", monkey_patch_torch_reductions=lambda: None)
    live, payload = ipc.ipc_payload(SimpleNamespace(to=str), 2)
    assert live == ["npu:2", "npu:3"]
    assert payload.values == [b"npu:2", b"npu:3"]


@pytest.mark.parametrize("failure", [None, "update", "flush", "greedy", "publish"])
def test_synthetic_acceptance(args, monkeypatch, failure):
    events = []
    key, weight = ipc.changed_projection(args.model_path)

    class Engine:
        def __init__(self, server_args):
            self.base = int(server_args[server_args.index("--base-gpu-id") + 1])
            assert ipc.os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def begin_weight_update(self):
            events.append(("begin", self.base))
            return True, ""

        def update_weights_from_tensor(self, named, *, load_format, flush_cache):
            assert named == [(key, self.base)] and load_format is None and not flush_cache
            return failure != "update", "update failed"

        def end_weight_update(self):
            events.append(("end", self.base))
            return True, ""

        def flush_cache(self):
            return SimpleNamespace(success=failure != "flush")

        def collective_rpc(self, method, *, action, path, version):
            assert method == "qwen4_tp_snapshot" and action == "export"
            assert version.startswith("synthetic-ipc-")
            snapshot(Path(path), 2, version, weight)

    def local_launch(target, stage, options, directory, version, ids):
        if target is ipc.source_worker:
            target(stage, options, directory, version, ids)
            return json.loads((directory / f"{stage}.json").read_text())
        assert target is ipc.smoke.worker
        assert options.trained_dir == directory / "synthetic_ipc"
        tp, base, sources, export = ipc.smoke.STAGES[stage]
        if export:
            snapshot(directory / stage, tp, version, weight)
        return {"stage": stage, "tp": tp, "base_gpu_id": base, "sources": sources, "greedy_ids": [tp] * 4}

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(ipc.os, "environ", dict(ipc.os.environ))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.engine", SimpleNamespace(Engine=Engine))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins", SimpleNamespace(load_plugins=lambda: None))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", SimpleNamespace(prepare_server_args=list))
    monkeypatch.setattr(ipc, "ipc_payload", lambda weight, base: ([], base))
    monkeypatch.setattr(ipc.smoke, "greedy", lambda *_: [3 if failure == "greedy" else 2] * 4)
    monkeypatch.setattr(ipc, "launch", local_launch)
    if failure == "publish":

        def race(pending, destination):
            assert json.loads(pending.read_text())["success"]
            destination.write_text("other")
            raise FileExistsError(destination)

        monkeypatch.setattr(ipc.os, "link", race)
    if failure:
        with pytest.raises((RuntimeError, ValueError, FileExistsError)):
            ipc.run(args)
        assert args.report.read_text() == "other" if failure == "publish" else not args.report.exists()
    else:
        ipc.run(args)
        report = json.loads(args.report.read_text())
        assert report["success"] and report["mode"] == "synthetic_ipc" and report["trained_step"] is None
        assert report["stages"][0]["sources"] == ["synthetic_ipc/tp2_a", "synthetic_ipc/tp2_b"]
        assert [s["base_gpu_id"] for s in report["ipc_sources"]] == [0, 2]
        with pytest.raises(FileExistsError):
            ipc.run(args)
    assert events == [("begin", 0), ("end", 0)] + ([] if failure in ("update", "flush") else [("begin", 2), ("end", 2)])
    assert not list(args.scratch_dir.glob("tp-ipc-*"))
