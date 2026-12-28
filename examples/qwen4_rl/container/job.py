"""Container entry point for preflight, synchronous Uni-Agent training and standalone PD checks."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/ua/uni-agent")
EXAMPLE = ROOT / "examples/qwen4_rl"
OUT = Path("/results")


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def run_preflight(backend, options):
    # Device visibility may lag an idle process table. Query from a fresh process
    # on each attempt because the runtime caches device discovery.
    for attempt in range(3):
        try:
            run(EXAMPLE / "container/preflight.py", "--backend", backend, "--output", OUT, *options)
            return
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 75 or "--devices" not in options or attempt == 2:
                raise
            print("Waiting for NPU visibility before retrying preflight", flush=True)
            time.sleep(10)


def main(stage, steps=2, *, kernel_arch="3510"):
    if steps < 1:
        raise ValueError("Expected a positive number of training steps")
    training = {"pd-train", "pd-train-swap", "pd-train-rebalance", "pd-train-cycle", "pd-train-static"}
    if stage not in {
        "check-vllm", "check-sglang", "check-kernel", "vllm", "sglang", "pd-service", "pd-swap", "pd-rebalance", *training
    }:
        raise ValueError(stage)
    backend = "vllm" if stage.endswith("vllm") else "sglang"
    live = not stage.startswith("check-")
    os.environ.update(
        UA_RUN_DIR=str(OUT),
        LOG_DIR=str(OUT / "logs"),
        UNI_AGENT_LOG_DIR=str(OUT / "agent"),
        CHECKPOINT_DIR=str(OUT / "ckpt"),
        UA_HYDRA_DIR=str(OUT / "hydra"),
        RAY_TMPDIR="/tmp",
    )
    run(EXAMPLE / "launch.py", "--check-sources", "--backend", backend, *(["--no-status"] if live else []))
    options = ["--devices"] if live else []
    if stage == "check-kernel" or (live and backend == "sglang"):
        options.extend(("--kernel", "--kernel-arch", kernel_arch))
    run_preflight(backend, options)
    if stage == "check-kernel":
        return
    if stage.startswith("pd-") or stage == "check-sglang":
        if __package__:
            from ..pd_service import tent_config
        else:
            sys.path.insert(0, str(EXAMPLE))
            from pd_service import tent_config

        # The CPU-only network namespace has no routable interface. Use TEST-NET-1 for the preview.
        host = socket.gethostbyname(socket.gethostname()) if live else "192.0.2.10"
        tent = OUT / "tent.json"
        tent.write_text(json.dumps(tent_config(host), indent=2))
        os.environ.update(SGLANG_HOST_IP=host, MC_TENT_CONF=str(tent), ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
        if stage not in training:
            run(
                EXAMPLE / "pd_service.py",
                "--run" if live else "--dry-run",
                "--sglang-root",
                "/ua/sglang",
                "--model",
                "/model",
                "--input-ids",
                OUT / "prompt.json",
                "--rpc-host",
                host,
                "--log-dir",
                OUT / "pd",
                "--tokens",
                "1",
                "16",
                *(["--profile-switch", "--switch-cycles", "3"]
                  if stage == "pd-rebalance" and os.getenv("UA_QWEN4_PROFILE_SWITCH") == "1" else []),
                *(["--switch-mode", stage[3:], "--max-logprob-diff", "0.0001"]
                  if stage in {"pd-swap", "pd-rebalance"} else []),
            )
            if live:
                return
    run(EXAMPLE / "smoke_data.py", "--output-dir", OUT / "smoke", "--train-rows", 16 * steps)
    args = [
        EXAMPLE / "launch.py",
        "--run" if live else "--render-config",
        "--no-status",
        "--backend",
        backend,
        "--model",
        "/model",
        "--smoke-dir",
        OUT / "smoke",
        "--steps",
        str(steps),
    ]
    if stage in training:
        args.append("--pd")
        if stage != "pd-train":
            args.extend(("--pd-switch", stage.removeprefix("pd-train-")))
    if stage == "pd-train-cycle" and os.environ.get("UA_QWEN4_PDT_RESHARD") == "1":
        # The training job must release the devices before rebuilding the engines.
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="pdt-trained-") as source:
            run(*args, "--pdt-snapshot-dir", source)
            run(
                EXAMPLE / "tp_reshard_smoke.py",
                "--trained-dir", source,
                "--trained-step", steps,
                "--model-path", "/model",
                "--sglang-root", "/ua/sglang",
                "--scratch-dir", "/dev/shm",
                "--input-ids", OUT / "prompt.json",
                "--report", OUT / "reshard.json",
            )
        return
    run(*args)
    if stage == "check-sglang":
        os.environ["LOG_DIR"] = str(OUT / "pd-config")
        run(*args, "--pd")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
