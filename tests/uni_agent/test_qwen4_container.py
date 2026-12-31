"""Exercise the host-side job guard and verify safetensors without accelerator hardware."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.qwen4_rl.container import a5, job, preflight
from examples.qwen4_rl.container.verify import verify

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_decode_graph_only_on_tp2_cycle(monkeypatch, tmp_path):
    monkeypatch.setattr(a5, "devices", lambda: [])
    args = SimpleNamespace(stage="pd-train-cycle", workspace="/wk", model="/weights", steps=2)
    assert "UA_QWEN4_COMPARE_DECODE=1" not in a5.docker_command(args, tmp_path)
    args.compare_decode = True
    cmd = a5.docker_command(args, tmp_path)
    assert "SGLANG_NPU_QSA_BATCH_INVARIANT=1" in cmd and "UA_QWEN4_COMPARE_DECODE=1" in cmd
    args.compare_decode = False
    flag = "UA_QWEN4_PD_DECODE_GRAPH=1"
    assert flag not in a5.docker_command(args, tmp_path)
    args.decode_graph = True
    assert flag in a5.docker_command(args, tmp_path)
    args.stage = "pd-train-swap"
    with pytest.raises(ValueError, match="--decode-graph"):
        a5.docker_command(args, tmp_path)


def test_mooncake_reuse_requires_tp2_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(a5, "devices", lambda: ["--device", "/dev/davinci0"])
    args = SimpleNamespace(
        stage="pd-rebalance", workspace="/wk", model="/weights", steps=2, profile_switch=True, image="example:latest"
    )
    flag = "SGLANG_PD_MOONCAKE_REUSE=1"
    assert flag not in a5.docker_command(args, tmp_path)
    args.reuse_mooncake = True
    cmd = a5.docker_command(args, tmp_path)
    assert flag in cmd and "UA_QWEN4_PROFILE_SWITCH=1" in cmd
    args.stage = "pd-train-cycle"
    args.reshard = True
    cmd = a5.docker_command(args, tmp_path)
    assert "UA_QWEN4_PDT_REUSE_MOONCAKE=1" in cmd and flag not in cmd
    assert "SGLANG_PD_SWITCH_PROFILE_DIR=/results/switch-profiles" in cmd
    assert "UA_QWEN4_PDT_RESHARD=1" in cmd
    for args.stage, args.profile_switch in [("pd-rebalance", False), ("pd-train-cycle", False), ("pd-train-static", True)]:
        with pytest.raises(ValueError, match="--reuse-mooncake"):
            a5.docker_command(args, tmp_path)


def test_switch_profile_is_explicit_and_stage_specific(monkeypatch, tmp_path):
    monkeypatch.setattr(a5, "devices", lambda: ["--device", "/dev/davinci0"])
    args = SimpleNamespace(stage="pd-rebalance", workspace="/wk", model="/weights", steps=2, image="example:latest")
    flag = "UA_QWEN4_PROFILE_SWITCH=1"
    assert flag not in a5.docker_command(args, tmp_path)
    args.profile_switch = True
    assert flag in a5.docker_command(args, tmp_path)
    args.stage = "pd-train-cycle"
    args.reshard = True
    cmd = a5.docker_command(args, tmp_path)
    assert "SGLANG_PD_SWITCH_PROFILE_DIR=/results/switch-profiles" in cmd
    assert "UA_QWEN4_PDT_RESHARD=1" in cmd and flag not in cmd
    assert "UA_QWEN4_PREWARM_TP=1" not in cmd
    assert "SGLANG_NPU_IPC_SYNC=1" not in cmd and "SGLANG_NPU_TP_DIAGNOSTICS=1" not in cmd
    args.diagnose_tp = True
    cmd = a5.docker_command(args, tmp_path)
    assert "SGLANG_NPU_TP_DIAGNOSTICS=1" in cmd and "SGLANG_NPU_IPC_SYNC=1" not in cmd
    args.diagnose_tp = False
    args.sync_ipc = True
    cmd = a5.docker_command(args, tmp_path)
    assert "SGLANG_NPU_IPC_SYNC=1" in cmd and "SGLANG_NPU_TP_DIAGNOSTICS=1" not in cmd
    args.sync_ipc = False
    assert "UA_QWEN4_ROLLOUT_HCCL_DEFAULT=1" not in cmd
    args.rollout_hccl_default = True
    cmd = a5.docker_command(args, tmp_path)
    assert "UA_QWEN4_ROLLOUT_HCCL_DEFAULT=1" in cmd
    assert not any(arg.startswith("HCCL_OP_EXPANSION_MODE=") for arg in cmd)
    args.rollout_hccl_default = False
    args.prewarm_tp = True
    assert "UA_QWEN4_PREWARM_TP=1" in a5.docker_command(args, tmp_path)
    args.prewarm_tp = False
    args.reshard = False
    args.stage = "pd-swap"
    with pytest.raises(ValueError, match="requires pd-rebalance"):
        a5.docker_command(args, tmp_path)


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
    if count == 2:
        for stage, size in (("pd-train-swap", 2), ("pd-train-rebalance", 4)):
            dynamic = [line for line in evidence if "event=ipc" not in line]
            for slot in range(size):
                role = "prefill" if slot == 0 else "decode"
                for version in range(3):
                    dynamic.append(
                        f"UA_QWEN4_TRACE event=ipc role={role} replica=0 version={version} buckets=1 "
                        f"leader_bytes=200 slot={slot}"
                    )
            for step in range(count):
                ps = [0] if not step else ([1] if size == 2 else [0, 3])
                ds = [i for i in range(size) if i not in ps]
                for i in range(32):
                    dynamic.append(
                        f"UA_QWEN4_TRACE event=pd_pair step={step} prefill_slot={ps[(i // len(ds)) % len(ps)]} "
                        f"decode_slot={ds[i % len(ds)]}"
                    )
            log.write_text("\n".join(dynamic))
            assert not verify(log, stage)["issues"]
            assert verify(log, stage, weight_ipc="host")["issues"]
            host = "\n".join(dynamic).replace("event=ipc ", "event=ipc transport=host ")
            log.write_text(host)
            assert not verify(log, stage, weight_ipc="host")["issues"]
            assert verify(log, stage)["issues"]
            log.write_text(host.replace(" transport=host", "", 1))
            assert verify(log, stage, weight_ipc="host")["issues"]
            log.write_text("\n".join(dynamic[:-1]))
            assert verify(log, stage)["issues"]
            log.write_text("\n".join(dynamic).replace("prefill_slot=1", "prefill_slot=0")
                           .replace("prefill_slot=3", "prefill_slot=0"))
            assert verify(log, stage)["issues"]
        log.write_text("\n".join(evidence))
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
