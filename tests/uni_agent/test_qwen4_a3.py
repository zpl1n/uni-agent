"""Offline coverage of the A3 host guard, chip mapping and PD command."""

import json
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from examples.qwen4_rl.container import a3, watch

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def report(busy=None):
    lines = []
    for card in range(8):
        for chip in (0, 1):
            lines.extend([
                f"| {card}    Ascend910   | OK   | 180 | 0 / 0 |",
                f"| {chip}    {card * 2 + chip}   | 0000:AE:00.0 | 0 | 0 / 0 | 2800 / 65536 |",
            ])
    lines.append("| NPU   Chip | Process id | Process name | Process memory(MB) |")
    for card in range(8):
        if busy is not None and card == busy:
            lines.append(f"| {card}    1   |  423   | worker | 111 |")
        else:
            lines.append(f"| No running processes found in NPU {card} |")
    return "\n".join(lines)


def test_both_groups_are_monitored():
    assert watch.a3_processes(report()) == set()
    for i in (0, 7):
        assert watch.a3_processes(report(i)) == {423}
    with pytest.raises(ValueError):
        watch.processes(report())


@pytest.mark.parametrize("data", [
    report().replace("OK", "Warning", 1),
    report().replace("1    15", "1    14", 1),
    report().replace("Ascend910", "unknown", 1),
    report().rsplit("\n", 1)[0],
    report(5) + "\n| No running processes found in NPU 5 |",
    report(1).replace("423", "bad pid"),
    "",
])
def test_bad_status_blocks_launch(data):
    with pytest.raises(ValueError):
        watch.a3_processes(data)


@pytest.mark.parametrize("first", [0, 8])
def test_physical_group_and_logical_visibility(monkeypatch, first, tmp_path):
    class Device(PurePosixPath):
        def is_char_device(self):
            return True

        def exists(self):
            return False

        def stat(self):
            return SimpleNamespace(st_gid=1000)

    monkeypatch.setattr(a3, "Path", Device)
    args = SimpleNamespace(first_device=first, workspace=tmp_path, model=tmp_path / "model", wheels=None,
                           kernel_source=tmp_path / "kernel", image="test-image", stage="pd-rebalance")
    cmd = a3.docker_command(args, tmp_path / "test-job")
    devices = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--device"]
    assert devices[:8] == [f"/dev/davinci{i}" for i in range(first, first + 8)]
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in cmd
    assert "--privileged" not in cmd and "--rm" in cmd
    assert "SGLANG_MAMBA_SSM_DTYPE=bfloat16" in cmd
    assert "SGLANG_NPU_QSA_EAGER_FIA=1" in cmd
    assert f"{args.model}:/model:ro" in cmd
    assert f"{args.kernel_source}/python/sgl_kernel_npu:/kernel:ro" in cmd
    assert cmd[-2:] == ["--inside", args.stage]


def test_unaligned_group_is_rejected():
    with pytest.raises(ValueError, match="aligned"):
        a3.device_options(4)


@pytest.mark.parametrize("arch,selection", [("3510", "all"), ("2201", "subset"), ("2201", "all")])
def test_kernel_source_overlay_leaves_native_install_intact(tmp_path, arch, selection):
    native, source, target = (tmp_path / name for name in ("native", "src", "target"))
    (source / "operators/norm").mkdir(parents=True)
    (source / "operators/norm/qsa_rmsnorm_mrope.py").touch()
    (native / "lib").mkdir(parents=True)
    (native / "lib/libsgl_kernel_npu.so").touch()
    (native / "_build_manifest.json").write_text(json.dumps({"arch_version": arch, "selection_kind": selection}))
    if arch != "2201" or selection != "all":
        with pytest.raises(RuntimeError, match="2201"):
            a3.prepare_kernel(source, native, target)
        assert not target.exists()
    else:
        try:
            a3.prepare_kernel(source, native, target)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Windows requires permission to create symbolic links")
            raise
        assert (target / "lib").resolve() == native / "lib"
        assert (target / "operators/norm/qsa_rmsnorm_mrope.py").is_file()
        assert not (native / "operators").exists()


@pytest.mark.parametrize("stage,fraction", [("pd-train-rebalance", "0.93"), ("pd-train-swap", "0.72")])
def test_training_uses_read_only_sources_and_shared_entrypoint(tmp_path, monkeypatch, stage, fraction):
    from examples.qwen4_rl.container import job

    monkeypatch.setattr(a3, "device_options", lambda first: [])
    args = SimpleNamespace(first_device=8, workspace=tmp_path, model=tmp_path / "model", wheels=tmp_path / "wheels",
                           kernel_source=None, image="test-image", stage=stage, steps=3, weight_ipc="device")
    cmd = a3.docker_command(args, tmp_path / "test-job")
    for repo in ("uni-agent", "sglang", "verl-qwen4", "FSDPTurbo"):
        assert f"{tmp_path / repo}:/ua/{repo}:ro" in cmd
    assert f"{args.wheels}:/wheels:ro" in cmd
    assert cmd[-3:] == ["--inside", stage, "3"]
    assert "UA_QWEN4_WEIGHT_IPC=device" in cmd
    args.weight_ipc = "host"
    assert "UA_QWEN4_WEIGHT_IPC=host" in a3.docker_command(args, tmp_path / "host-job")
    assert "--privileged" not in cmd
    calls = []
    monkeypatch.setattr(a3.os, "environ", {})
    monkeypatch.setattr(job, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(job, "OUT", tmp_path)
    monkeypatch.setattr(job.socket, "gethostbyname", lambda _: "192.0.2.1")
    a3.train(stage, 3)
    assert a3.os.environ["MF_PROTOCOL"] == "device_sdma"
    assert a3.os.environ["SGLANG_NPU_KEEP_KV_RESIDENT"] == "1"
    assert a3.os.environ["ROLLOUT_GPU_MEM_UTIL"] == fraction
    assert a3.os.environ["RAY_DEDUP_LOGS"] == "0"
    assert calls[1][-3:] == ("--kernel", "--kernel-arch", "2201")
    assert calls[-2][-1] == 48
    assert calls[-1][-3:] == ("--pd", "--pd-switch", stage.removeprefix("pd-train-"))
    assert calls[-1][calls[-1].index("--steps") + 1] == "3"


def test_operator_architectures_have_distinct_vendor_sets(tmp_path):
    from examples.qwen4_rl.container import preflight

    vendors = ["sgl_ops_transformer", "sgl_ops_transformer_experimental", "sgl_ops_transformer_dsv4"]
    manifest = {
        "arch_version": "2201",
        "selection_kind": "all",
        "third_party": [{"name": name, "vendor_directory": name} for name in vendors],
        "operators": ["op"],
    }
    path = tmp_path / "_build_manifest.json"
    path.write_text(json.dumps(manifest))
    for name in vendors:
        lib = tmp_path / "_cann/vendors" / name / "op_api/lib/libcust_opapi.so"
        lib.parent.mkdir(parents=True)
        lib.touch()
    assert preflight.check_manifest(tmp_path, "2201")["arch"] == "2201"
    with pytest.raises(RuntimeError, match="Incomplete"):
        preflight.check_manifest(tmp_path)
    manifest["third_party"].pop()
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="Incomplete"):
        preflight.check_manifest(tmp_path, "2201")


def test_a3_training_checks_ascendc_and_triton_before_ray(monkeypatch):
    from unittest.mock import Mock

    from examples.qwen4_rl.container import preflight

    operators = Mock()
    loader = Mock(return_value=operators)
    monkeypatch.setattr(preflight, "importlib", SimpleNamespace(import_module=loader))
    report = preflight.check_a3_training_ops()
    assert "causal_conv1d_bwd" in report["fla_npu.ops.ascendc"]
    assert "l2norm_bwd" in report["mindspeed_ops.api.triton.l2norm"]
    operators.load.assert_called_once_with()
    operators.chunk_gated_delta_rule_fwd = None
    with pytest.raises(RuntimeError, match="chunk_gated_delta_rule_fwd"):
        preflight.check_a3_training_ops()
    loader.side_effect = ImportError("missing package")
    with pytest.raises(RuntimeError, match="FLA NPU"):
        preflight.check_a3_training_ops()


def test_training_requires_evidence_even_on_success(tmp_path):
    (tmp_path / "console.log").touch()
    assert a3.finish(tmp_path, "pd-train-rebalance", 3, 0, False) == 1
    assert json.loads((tmp_path / "verification.json").read_text())["issues"]
    assert (tmp_path / "exit-code").read_text().strip() == "1"


def test_training_yields_without_claiming_a_result(tmp_path):
    assert a3.finish(tmp_path, "pd-train-swap", 3, 137, True) == 75
    assert (tmp_path / "yielded").read_text().strip() == "137"
    assert not (tmp_path / "exit-code").exists()
    assert not (tmp_path / "verification.json").exists()
