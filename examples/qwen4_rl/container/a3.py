"""Run Qwen4 PD checks and synchronous RL on either eight-chip group of an idle A3 host."""

import argparse
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
from functools import partial
from pathlib import Path

if __package__:
    from . import watch
    from .verify import verify
else:
    import watch
    from verify import verify

VISIBLE = ",".join(map(str, range(8)))
EXAMPLE = Path("/ua/uni-agent/examples/qwen4_rl")
TRAIN_STAGES = ("pd-train-swap", "pd-train-rebalance")
SERVICE_STAGES = ("check", "pd-swap", "pd-rebalance")
STAGES = (*SERVICE_STAGES, *TRAIN_STAGES)
TRAIN_REPOS = ("uni-agent", "sglang", "verl-qwen4", "FSDPTurbo")


def device_options(first):
    if first not in (0, 8):
        raise ValueError("Expected an aligned eight-chip A3 group")
    # The driver renumbers the eight mapped chips to 0..7 inside the container.
    paths = [Path(f"/dev/davinci{i}") for i in range(first, first + 8)]
    paths.extend(Path("/dev") / name for name in ("davinci_manager", "devmm_svm", "hisi_hdc"))
    if not all(path.is_char_device() for path in paths):
        raise RuntimeError("Missing A3 device nodes")
    groups = sorted({path.stat().st_gid for path in paths} - {0})
    opts = [arg for group in groups for arg in ("--group-add", str(group))]
    opts.extend(arg for path in paths for arg in ("--device", str(path)))
    for path in ("/etc/hccn.conf", "/usr/local/sbin/npu-smi", "/usr/local/dcmi"):
        if Path(path).exists():
            opts.extend(("-v", f"{path}:{path}:ro"))
    return opts


def docker_command(args, result):
    cmd = [
        "docker", "run", "--rm", "--name", f"ua-q4-a3-{result.name}",
        "--cap-drop", "ALL", "--cap-add", "IPC_LOCK", "--security-opt", "no-new-privileges",
        "--network", "bridge", "--shm-size", "128g", "--ulimit", "memlock=-1:-1",
        "--ulimit", "nofile=1048576:1048576", "-e", f"ASCEND_RT_VISIBLE_DEVICES={VISIBLE}",
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OMP_NUM_THREADS=1", "-e", "HF_HUB_OFFLINE=1",
        # Arch22 CGDR only supports BF16 recurrent state. The full checkpoint
        # requests FP32, which is supported on Arch35.
        "-e", "SGLANG_MAMBA_SSM_DTYPE=bfloat16",
        "-e", "SGLANG_NPU_QSA_EAGER_FIA=1",
        "-v", "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
        "-v", "/etc/ascend_install.info:/etc/ascend_install.info:ro",
        "-v", f"{args.model}:/model:ro", "-v", f"{result}:/results",
        *device_options(args.first_device),
    ]
    if args.stage in TRAIN_STAGES:
        cmd.extend(("-e", f"UA_QWEN4_WEIGHT_IPC={args.weight_ipc}"))
        for repo in TRAIN_REPOS:
            cmd.extend(("-v", f"{args.workspace / repo}:/ua/{repo}:ro"))
    else:
        cmd.extend((
            "-v", f"{args.workspace}/uni-agent/examples/qwen4_rl:{EXAMPLE}:ro",
            "-v", f"{args.workspace}/sglang/python:/ua/sglang/python:ro",
        ))
    if args.wheels:
        cmd.extend(("-v", f"{args.wheels}:/wheels:ro"))
    if args.kernel_source:
        cmd.extend(("-v", f"{args.kernel_source}/python/sgl_kernel_npu:/kernel:ro"))
    cmd.extend((args.image, "python3", "-u", str(EXAMPLE / "container/a3.py"), "--inside", args.stage))
    if args.stage in TRAIN_STAGES:
        cmd.append(str(args.steps))
    return cmd


def prepare_kernel(source, native, target):
    """Combine the pinned Python/Triton operators with the image's A3 native libraries."""
    manifest = json.loads((native / "_build_manifest.json").read_text())
    if str(manifest["arch_version"]) != "2201" or manifest["selection_kind"] != "all":
        raise RuntimeError("Expected a complete 2201 operator build for A3")
    if not (native / "lib/libsgl_kernel_npu.so").is_file():
        raise RuntimeError("Missing A3 native operator library")
    if not (source / "operators/norm/qsa_rmsnorm_mrope.py").is_file():
        raise RuntimeError("Expected sgl-kernel-npu with Qwen4 QSA operators")
    shutil.copytree(source, target)
    for name in ("_cann", "_third_party", "lib", "_build_manifest.json", "config.ini"):
        if (native / name).exists():
            (target / name).symlink_to(native / name)


def enable_kernel_source():
    # The temporary user site is inherited by model servers even when they replace PYTHONPATH.
    source = Path("/kernel/sgl_kernel_npu")
    if not source.is_dir():
        return
    spec = importlib.util.find_spec("sgl_kernel_npu")
    if spec is None or not spec.origin:
        raise RuntimeError("The A3 image must provide sgl_kernel_npu")
    native = Path(spec.origin).parent
    root = tempfile.mkdtemp(prefix="ua-q4-kernel-")
    site = Path(sysconfig.get_path("purelib", scheme="posix_user", vars={"userbase": root}))
    prepare_kernel(source, native, site / "sgl_kernel_npu")
    os.environ["PYTHONUSERBASE"] = root
    subprocess.run(
        [sys.executable, "-c", "from sgl_kernel_npu.operators.norm import can_use_qsa_rmsnorm_mrope"],
        check=True,
    )


def configure_memfabric():
    # Mooncake dlopens the MemFabric library by soname in each TP process.
    mf = importlib.util.find_spec("memfabric_hybrid")
    if mf is None or not mf.origin:
        raise RuntimeError("memfabric_hybrid is required for A3 PD")
    lib = Path(mf.origin).parent / "lib"
    if not (lib / "libmf_smem.so").is_file():
        raise RuntimeError("memfabric_hybrid has no libmf_smem.so")
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), os.getenv("LD_LIBRARY_PATH")]))


def train(stage, steps):
    if __package__:
        from .job import main as run_job
    else:
        from job import main as run_job

    paths = ("/ua/uni-agent", "/ua/verl-qwen4", "/ua/sglang/python", "/ua/FSDPTurbo", os.getenv("PYTHONPATH"))
    os.environ.update(
        PYTHONPATH=os.pathsep.join(filter(None, paths)),
        RAY_USAGE_STATS_ENABLED="0",
        RAY_DEDUP_LOGS="0",
        VERL_USE_EXTERNAL_PLUGINS="none",
        VERL_LOGGING_LEVEL="INFO",
        MAX_JOBS="2",
        MF_PROTOCOL="device_sdma",
        SGLANG_NPU_KEEP_KV_RESIDENT="1",
        SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="on",
        ROLLOUT_GPU_MEM_UTIL="0.93" if stage == "pd-train-rebalance" else "0.72",
    )
    run_job(stage, steps, kernel_arch="2201")


def inside(stage, steps=None):
    # Install only operator-selected, offline wheels in the disposable container.
    wheels = sorted(Path("/wheels").glob("*.whl"))
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", *wheels], check=True)
    enable_kernel_source()
    if stage != "check":
        configure_memfabric()
    if stage in TRAIN_STAGES:
        # The shared job checks devices, source revisions, kernels and checkpoint headers.
        return train(stage, steps)

    import torch
    import torch_npu  # noqa: F401

    count = torch.npu.device_count()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != VISIBLE or count != 8:
        raise RuntimeError(
            f"Expected eight visible A3 chips, found {count}. Check driver access and container ownership."
        )
    devices = [torch.npu.get_device_name(i) for i in range(8)]
    print("Devices", devices, flush=True)
    if not all("910" in name for name in devices):
        raise RuntimeError("Unexpected hardware")
    from preflight import check_checkpoint
    from transformers import AutoTokenizer

    model = Path("/model")
    print("Checkpoint", check_checkpoint(model), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    question = "What is the remainder when 1234 is divided by 3? Reply with just the digit."
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True, reasoning_effort="off"
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    print("Prompt tokens", len(ids), flush=True)
    prompt = Path("/results/prompt.json")
    prompt.write_text(json.dumps(ids))
    if stage == "check":
        return
    host = socket.gethostbyname(socket.gethostname())
    os.execv(sys.executable, [
        sys.executable, "-u", str(EXAMPLE / "pd_service.py"), "--run",
        "--sglang-root", "/ua/sglang", "--model", str(model), "--input-ids", str(prompt),
        "--rpc-host", host, "--mf-protocol", "device_sdma",
        "--log-dir", "/results/pd", "--tokens", "1", "16",
        "--switch-mode", stage.removeprefix("pd-"), "--max-logprob-diff", "0.0001",
        # TP2 weights occupy about 53 GiB per chip. Leave space for KV on 64 GiB A3.
        *(["--mem-fraction-static", "0.93"] if stage == "pd-rebalance" else []),
    ])


def finish(result, stage, steps, status, yielded, *, weight_ipc="device"):
    if yielded:
        (result / "yielded").write_text(f"{status}\n")
        return 75
    if stage in TRAIN_STAGES:
        report = verify(result / "console.log", stage, steps, weight_ipc=weight_ipc)
        if status:
            report["issues"].append(f"Container exited with code {status}")
        (result / "verification.json").write_text(json.dumps(report, indent=2))
        if report["issues"]:
            print("\n".join(report["issues"]), file=sys.stderr)
            status = status or 1
    (result / "exit-code").write_text(f"{status}\n")
    return status


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--kernel-source", type=Path, help="optional pinned sgl-kernel-npu checkout")
    parser.add_argument("--first-device", type=int, choices=(0, 8), default=0)
    parser.add_argument("--steps", type=int, help="training only, default 3 for a round trip")
    parser.add_argument("--weight-ipc", choices=("device", "host"), default="device",
                        help="training only, transfer weights over native NPU IPC or local CPU shared memory")
    parser.add_argument("--window-minutes", type=int, default=60)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.window_minutes <= 0 or args.image.startswith("-"):
        parser.error("Expected a positive allocation window and a valid image")
    args.workspace, args.model = args.workspace.resolve(strict=True), args.model.resolve(strict=True)
    if args.wheels:
        args.wheels = args.wheels.resolve(strict=True)
    if args.kernel_source:
        args.kernel_source = args.kernel_source.resolve(strict=True)
        if not (args.kernel_source / "python/sgl_kernel_npu/sgl_kernel_npu").is_dir():
            parser.error("Missing sgl-kernel-npu Python source")
    for path in (args.workspace / "sglang/python/sglang/launch_server.py", args.model / "model.safetensors.index.json"):
        if not path.is_file():
            parser.error(f"Missing {path}")
    if args.stage in TRAIN_STAGES:
        if args.steps is None:
            args.steps = 3
        if args.steps < 2:
            parser.error("Switching requires at least two training steps")
        for repo in TRAIN_REPOS:
            if not (args.workspace / repo).is_dir():
                parser.error(f"Missing training checkout {repo}")
    elif args.steps is not None or args.weight_ipc != "device":
        parser.error("--steps and host weight IPC are only valid for training")
    parent = args.workspace / "artifacts"
    if not args.run:
        print(json.dumps(docker_command(args, parent / f"{args.stage}-preview"), indent=2))
        return
    parent.mkdir(exist_ok=True)
    deadline = time.time() + args.window_minutes * 60
    read = partial(watch.sample, watch.a3_processes)
    with (parent / ".a3-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch.wait_idle(deadline, read=read)
        result = Path(tempfile.mkdtemp(prefix=f"{args.stage}-", dir=parent))
        print(result, flush=True)
        cmd = docker_command(args, result)
        (result / "command.json").write_text(json.dumps(cmd, indent=2))
        with (result / "console.log").open("x") as log:
            status, yielded = watch.run_guarded(cmd, log, deadline, read=read)
        raise SystemExit(finish(result, args.stage, args.steps, status, yielded, weight_ipc=args.weight_ipc))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--inside" and sys.argv[2] in TRAIN_STAGES:
        inside(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--inside" and sys.argv[2] in SERVICE_STAGES:
        inside(sys.argv[2])
    else:
        main()
