"""Validate the independent checkpoint reference and engine acceptance criteria."""

import sys
from types import SimpleNamespace

import pytest
import torch

from examples.qwen4_rl import tp_reshard_smoke as smoke
from examples.qwen4_rl import verify_tp_reshard as verify


def test_independent_qkv_reference():
    q = torch.arange(16)
    k = torch.arange(20, 24)
    v = torch.arange(30, 34)
    layout = verify.logical_parts("model.layers.3.qkv_proj.weight", [q, k, v], {"num_key_value_heads": 2})
    assert verify.reference(*layout, 4, 2).tolist() == [8, 9, 10, 11, 22, 23, 32, 33]
    assert verify.reference(*layout, 4, 3).tolist() == [12, 13, 14, 15, 22, 23, 32, 33]
    assert verify.reference(*layout, 2, 1).tolist() == [*range(8, 16), 22, 23, 32, 33]


def test_exact_inventory_and_projection_order():
    prefix = "model.language_model.layers.0.linear_attn."
    names = [prefix + f"in_proj_{part}.weight" for part in ("a", "b", "z", "qkv")]
    groups = verify.groups(names, False, {})
    assert dict(groups) == {
        "model.layers.0.linear_attn.in_proj_ba.weight": [names[1], names[0]],
        "model.layers.0.linear_attn.in_proj_qkvz.weight": [names[3], names[2]],
    }
    with pytest.raises((KeyError, ValueError)):
        verify.groups(names[:-1], False, {})


def test_rebuild_layouts_and_greedy_acceptance(tmp_path):
    args = SimpleNamespace(model_path=tmp_path, sglang_root=tmp_path)
    stages = []
    for name, (tp, base, _, _) in smoke.STAGES.items():
        env, argv = smoke.reference_args(args, tmp_path, tp, base)
        assert env["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] == "on"
        assert int(argv[argv.index("--tp-size") + 1]) == tp
        assert int(argv[argv.index("--base-gpu-id") + 1]) == base
        stages.append({"stage": name, "tp": tp, "greedy_ids": [tp] * smoke.TOKENS})
    smoke.check_stages(stages)
    with pytest.raises(ValueError, match="Incomplete"):
        smoke.check_stages(stages[:-1])
    for index in (2, 3):
        changed = list(stages)
        changed[index] = dict(stages[index], greedy_ids=[42] * smoke.TOKENS)
        with pytest.raises(ValueError, match="inconsistent"):
            smoke.check_stages(changed)


def test_four_card_reshard_never_expands_device_mask(monkeypatch, tmp_path):
    args = SimpleNamespace(model_path=tmp_path, sglang_root=tmp_path)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    for tp, base, _, _ in smoke.STAGES.values():
        env, _ = smoke.reference_args(args, tmp_path, tp, base)
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    for bad in ("0,1,2", "0,2,1,3", "4,5,6,7"):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", bad)
        with pytest.raises(ValueError, match="rank order"):
            smoke.reference_args(args, tmp_path, 2, 0)


def test_engine_rpc_uses_only_wire_scalars(monkeypatch, tmp_path):
    calls = []

    class Engine:
        def __init__(self, server_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def collective_rpc(self, method, **kwargs):
            assert method == "qwen4_tp_snapshot"
            assert all(type(v) in (str, bool, int, float, type(None)) for v in kwargs.values())
            assert kwargs["version"] == "step-3"
            if kwargs["action"] == "restore" and not kwargs.get("require_changed"):
                assert kwargs["verify_reference"] is True
            calls.append(kwargs)

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(smoke.os, "environ", {})
    monkeypatch.setattr(smoke, "greedy", lambda *args: list(range(smoke.TOKENS)))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.engine", SimpleNamespace(Engine=Engine))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins", SimpleNamespace(load_plugins=lambda: None))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", SimpleNamespace(prepare_server_args=list))
    args = SimpleNamespace(model_path=tmp_path, sglang_root=tmp_path)
    for stage in smoke.STAGES:
        smoke.worker(stage, args, tmp_path, "step-3", [3])
    assert [c["action"] for c in calls] == ["export", "restore", "export", "restore", "export", "restore"]
    assert calls[0]["path"] == calls[1]["path"] == calls[3]["path"]
    assert (calls[2]["path"], calls[4]["path"]) == (calls[5]["path"], calls[5]["replica_path"])
    args.trained_dir = tmp_path / "trained"
    work = tmp_path / "rebuild"
    work.mkdir()
    calls.clear()
    for stage in smoke.STAGES:
        smoke.worker(stage, args, work, "step-3", [3])
    imports = [c for c in calls if c["action"] == "restore"]
    assert len(imports) == 4 and all(c["require_changed"] for c in imports)
    first, a, b, last = imports
    assert not first["verify_reference"]
    assert first["path"] == a["reference_path"] == str(args.trained_dir / "tp2_a")
    assert first["replica_path"] == b["reference_path"] == str(args.trained_dir / "tp2_b")
    assert last["reference_path"] == a["path"] == b["path"] == str(work / "tp4_source")
    assert all(c["verify_reference"] for c in (a, b, last))
    assert last["path"] == str(work / "tp2_a") and last["replica_path"] == str(work / "tp2_b")
