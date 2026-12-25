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
