"""Exercise the host-side job guard and verify safetensors without accelerator hardware."""

import ast
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.qwen4_rl.container import a5, job, preflight
from examples.qwen4_rl.container.verify import verify

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _idle():
    return "\n".join(f"| {i} | Ascend950DT | OK | 380.2 |\n| No running processes found in NPU {i} |" for i in range(8))


def test_rejects_partial_or_unhealthy_allocations():
    a5.check_idle(_idle())
    for report in [
        "",
        _idle().replace("No running processes found in NPU 7", "123 VLLMWorker_TP"),
        _idle().replace("OK", "Warning", 1),
        _idle().replace("950DT", "910B"),
    ]:
        with pytest.raises(ValueError):
            a5.check_idle(report)


@pytest.mark.parametrize("stage", ["check-sglang", "check-vllm", "check-kernel"])
def test_no_devices_or_network_for_preflight(stage):
    args = SimpleNamespace(stage=stage, image="example-image", workspace="/wk", model="/weights", steps=2)
    cmd = a5.docker_command(args, Path("/wk/results/1"))
    assert "--device" not in cmd and "--privileged" not in cmd
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "/wk:/ua:ro" in cmd and "/weights:/model:ro" in cmd
    if stage == "check-kernel":
        assert "example-image" in cmd


@pytest.mark.parametrize("stage", ["sglang", "pd-service", "pd-train"])
def test_sglang_jobs_use_selected_image_and_devices(monkeypatch, stage):
    monkeypatch.setattr(a5, "devices", lambda: ["--device", "/dev/davinci0"])
    args = SimpleNamespace(stage=stage, image="example-image", workspace="/wk", model="/weights", steps=50 if stage == "pd-train" else 2)
    cmd = a5.docker_command(args, Path("/wk/results/1"))
    assert cmd[-2:] == [stage, str(args.steps)]
    assert "example-image" in cmd
    assert "--device" in cmd and "--privileged" not in cmd


@pytest.mark.parametrize("count, available", [(0, False), (4, True), (8, False), (8, True)])
def test_preflight_device_visibility(count, available):
    npu = Mock()
    npu.device_count.return_value = count
    npu.is_available.return_value = available
    npu.get_device_name.side_effect = lambda i: f"NPU {i}"
    if available and count == 8:
        assert preflight.check_devices(npu) == [f"NPU {i}" for i in range(8)]
    else:
        with pytest.raises(SystemExit) as error:
            preflight.check_devices(npu)
        assert error.value.code == 75
        npu.get_device_name.assert_not_called()


@pytest.mark.parametrize("codes,live", [([75, 0], True), ([75, 75, 75], True), ([1], True), ([75], False)])
def test_only_retry_live_device_preflight(codes, live, monkeypatch):
    attempt = Mock(side_effect=[subprocess.CalledProcessError(c, "preflight") if c else None for c in codes])
    sleep = Mock()
    monkeypatch.setattr(job, "run", attempt)
    monkeypatch.setattr(job.time, "sleep", sleep)
    options = ["--devices"] if live else []
    if codes[-1]:
        with pytest.raises(subprocess.CalledProcessError):
            job.run_preflight("sglang", options)
    else:
        job.run_preflight("sglang", options)
    assert attempt.call_count == len(codes)
    assert sleep.call_count == len(codes) - 1


@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_sglang_gdn_chunk_state_matches_recurrent_state(state_dtype):
    """Exercise the real SGLang allocation without importing its NPU runtime."""
    root = Path(os.environ.get("SGLANG_ROOT", Path(__file__).resolve().parents[3] / "sglang"))
    source = root / "python/sglang/srt/hardware_backend/npu/attention/ascend_gdn_backend.py"
    if not source.is_file() and "SGLANG_ROOT" not in os.environ:
        pytest.skip("Requires the SGLang checkout")
    import torch

    tree = ast.parse(source.read_text(encoding="utf-8"))
    (method,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "chunk_gdn"]
    kernel = Mock(return_value=(None, None))
    scope = {
        "torch": torch,
        "l2norm_fwd": lambda x: x,
        "prepare_chunk_indices": Mock(return_value=range(3)),
        "chunk_gated_delta_rule": kernel,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    q, k, v = [torch.empty(130, heads, dim, dtype=torch.bfloat16) for heads, dim in [(2, 8), (2, 8), (4, 16)]]
    beta = torch.empty(130, 4, dtype=torch.bfloat16)
    state = torch.empty(2, 4, 16, 8, dtype=getattr(torch, state_dtype))
    backend = SimpleNamespace(actual_seq_lengths=torch.tensor([64, 66], dtype=torch.int32))
    _, _, h = scope["chunk_gdn"](backend, q, k, v, beta.float(), beta, state, torch.tensor([0, 64, 130]))
    kernel.assert_called_once()
    assert all(t.dtype == torch.bfloat16 for t in kernel.call_args.args[:3])
    assert kernel.call_args.kwargs["initial_state"] is state
    assert kernel.call_args.kwargs["chunk_state"] is h
    assert h.dtype == state.dtype and h.device == state.device
    assert h.shape == (3, 4, 16, 8)


def test_reject_incomplete_kernel_bundle(tmp_path):
    names = [
        "sgl_cann_recipes_infer",
        "sgl_ops_transformer",
        "sgl_ops_transformer_experimental",
        "sgl_ops_transformer_dsv4",
    ]
    manifest = {
        "arch_version": "3510",
        "selection_kind": "all",
        "operators": ["sample"],
        "third_party": [{"name": name, "vendor_directory": name} for name in names],
    }
    path = tmp_path / "_build_manifest.json"
    path.write_text(json.dumps(manifest))
    for name in names:
        library = tmp_path / "_cann/vendors" / name / "op_api/lib/libcust_opapi.so"
        library.parent.mkdir(parents=True)
        library.touch()
    assert preflight.check_manifest(tmp_path)["arch"] == "3510"
    library.unlink()
    with pytest.raises(RuntimeError, match="Missing CANN vendor"):
        preflight.check_manifest(tmp_path)
    manifest["third_party"].pop()
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="Incomplete"):
        preflight.check_manifest(tmp_path)


def test_check_ple_headers(tmp_path):
    import torch
    from safetensors.torch import save_file

    weights = {f"layer.ngram_embedding.shard_{i}.weight": torch.zeros((1, 2), dtype=torch.bfloat16) for i in range(128)}
    save_file(weights, tmp_path / "model.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "model.safetensors")}
    manifest = tmp_path / "model.safetensors.index.json"
    manifest.write_text(json.dumps(index))
    assert preflight.check_checkpoint(tmp_path)["ple_matrices"] == 128
    index["weight_map"]["missing"] = "model.safetensors"
    manifest.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Missing 1 tensors"):
        preflight.check_checkpoint(tmp_path)


def test_long_job_sizes_data_and_launcher_together(tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(job, "run", run)
    monkeypatch.setattr(job, "OUT", tmp_path)
    monkeypatch.setattr(job.os, "environ", {})
    job.main("sglang", 50)
    data, launch = [call.args for call in run.call_args_list[-2:]]
    assert data[data.index("--train-rows") + 1] == 800
    assert launch[launch.index("--steps") + 1] == "50"


@pytest.mark.parametrize("count", [2, 50])
def test_step_verification_rejects_stale_weights_and_missing_decode(tmp_path, count):
    log = tmp_path / "console.log"
    evidence = count * [
        f"UA_QWEN4_TRACE event=r3 rank=0 phase={phase} rows=90 layers=40 topk=8 pad=0" for phase in ("eval", "train")
    ]
    evidence.extend(
        f"UA_QWEN4_TRACE event=ipc role={role} replica=0 version={v} buckets=4 leader_bytes=200"
        for role in ("prefill", "decode")
        for v in range(count + 1)
    )
    for step in range(1, count + 1):
        evidence.append(
            "generate_sequences summary: num_input_prompts=16 num_success_sessions=32 num_failed_sessions=0 "
            "num_success_outputs=32 num_unfinished_episodes=0 num_failed_uids=0 failure_reasons=[]"
        )
        fields = {
            "training/global_step": step,
            "rollout/moe/routed_experts_found": 1,
            "rollout/moe/routed_expert_assignments": 320,
            "actor/grad_norm": 0.3 if step != count else 0.0,
            "critic/rewards/mean": 0.5,
            "actor/loss": 0.15,
            "timing_s/update_actor": 8,
            "timing_s/update_weights": 0.9,
        }
        for stat in ("trajectory_spans", "trajectory_staleness", "trajectory_staleness_worst"):
            for key in ("min", "max"):
                fields[f"training/off_policy/{stat}/{key}"] = f"np.float64({int(stat == 'trajectory_spans')}.0)"
        evidence.append(f"step:{step} - " + " - ".join(f"{k}:{v}" for k, v in fields.items()))
    log.write_text("\n".join(evidence))

    def check():
        return verify(log, "pd-train", count)

    result = check()
    assert not result["issues"]
    assert result["zero_gradient_steps"] == [count]
    assert result["steps"][count]["critic/rewards/mean"] == 0.5
    assert len(result["ipc"]) == 2 * (count + 1)
    if count == 50:
        assert verify(log, "pd-train")["issues"]
        log.write_text(
            "\n".join(evidence).replace("role=decode replica=0 version=50 ", "role=decode replica=0 version=49 ")
        )
        assert any("decode replica 0 v50" in item for item in check()["issues"])
        log.write_text("\n".join(evidence[:-1]))
        assert "Missing step 50" in check()["issues"]
    log.write_text("\n".join(evidence).replace("num_failed_sessions=0", "num_failed_sessions=1", 1))
    assert any("num_failed_sessions" in item for item in check()["issues"])
    log.write_text("\n".join(evidence).replace("generate_sequences summary:", "", 1))
    assert any("rollout summaries" in item for item in check()["issues"])
    log.write_text("\n".join(evidence))
    log.write_text(
        log.read_text()
        .replace("role=decode", "role=prefill")
        .replace("staleness/max:np.float64(0.0)", "staleness/max:1")
    )
    issues = check()["issues"]
    assert any("decode" in s for s in issues)
    assert any("staleness" in s for s in issues)
    log.write_text("\n".join(evidence[1:]) + "\nUA_QWEN4_TRACE event=ipc role=decode")
    issues = check()["issues"]
    assert any("R3 eval" in s for s in issues)
    assert "Incomplete ipc trace" in issues
