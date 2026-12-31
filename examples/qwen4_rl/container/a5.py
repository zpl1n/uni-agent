"""Run an isolated Qwen4 job on the eight-device 950DT host."""

import argparse
import json
import re
import shlex
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

if __package__:
    from . import watch
    from .verify import verify
else:
    import watch
    from verify import verify

TRAIN_STAGES = {
    "sglang", "vllm", "pd-train", "pd-train-swap", "pd-train-rebalance", "pd-train-cycle", "pd-train-static",
}
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
TAG = "uni-agent-qwen4"


def check_idle(report):
    """Fail closed if this is another SoC, an unknown report shape or any card has workers."""
    idle = set(re.findall(r"No running processes found in NPU\s+(\d+)\b", report))
    healthy = set(re.findall(r"\|\s+(\d+)\s+\|\s+Ascend950DT\s+\|\s+OK\s+\|", report))
    expected = set(map(str, range(8)))
    if idle != expected or healthy != expected:
        raise ValueError(f"Expected eight idle 950DTs, healthy={sorted(healthy)}, idle={sorted(idle)}")


def devices():
    paths = [Path(f"/dev/davinci{i}") for i in range(8)]
    paths += [Path("/dev/davinci_manager"), Path("/dev/hisi_hdc")]
    for path in paths:
        if not path.is_char_device():
            raise ValueError(f"Missing device {path}")
    for extra in ["devmm_svm", "ubagg", "ubmempfd", "obmm", "ummu/tid", "ubcore/ubcore", "uburma/*"]:
        paths.extend(sorted(p for p in Path("/dev").glob(extra) if p.is_char_device()))
    # With all capabilities dropped, uid 0 still needs the host device group.
    groups = sorted({path.stat().st_gid for path in paths} - {0})
    return [item for group in groups for item in ("--group-add", str(group))] + [
        item for path in paths for item in ("--device", str(path))
    ]


def docker_command(args, result):
    live = not args.stage.startswith("check-")
    decode_graph = getattr(args, "decode_graph", False)
    policy = getattr(args, "pdt_policy", None)
    if policy and (args.stage != "pd-train-cycle" or policy not in {"fixed1", "fixed2", "backlog", "predict"}):
        raise ValueError("--pdt-policy requires a supported policy and pd-train-cycle")
    compare = getattr(args, "compare_decode", False)
    if compare and args.stage != "pd-train-cycle":
        raise ValueError("--compare-decode requires pd-train-cycle")
    if decode_graph and args.stage != "pd-train-cycle":
        raise ValueError("--decode-graph requires pd-train-cycle")
    reshard = getattr(args, "reshard", False)
    diagnose_tp = getattr(args, "diagnose_tp", False)
    sync_ipc = getattr(args, "sync_ipc", False)
    rollout_hccl_default = getattr(args, "rollout_hccl_default", False)
    if (diagnose_tp or sync_ipc or rollout_hccl_default) and args.stage != "pd-train-cycle":
        raise ValueError("--diagnose-tp, --sync-ipc and --rollout-hccl-default require pd-train-cycle")
    prewarm_tp = getattr(args, "prewarm_tp", False)
    if prewarm_tp and args.stage != "pd-train-cycle":
        raise ValueError("--prewarm-tp requires pd-train-cycle")
    profile_switch = getattr(args, "profile_switch", False)
    reuse = getattr(args, "reuse_mooncake", False)
    if reuse and (not profile_switch or args.stage not in {"pd-rebalance", "pd-train-cycle"}):
        raise ValueError("--reuse-mooncake requires --profile-switch and pd-rebalance or pd-train-cycle")
    if profile_switch and args.stage not in {"pd-rebalance", "pd-train-cycle"}:
        raise ValueError("--profile-switch requires pd-rebalance or pd-train-cycle")
    if reshard and args.stage != "pd-train-cycle":
        raise ValueError("--reshard requires pd-train-cycle")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        f"{TAG}-{result.name}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--shm-size",
        "640g" if reshard else ("128g" if live else "4g"),
        "--ulimit",
        "nofile=1048576:1048576",
        "--network",
        "bridge" if live else "none",
        "-v",
        f"{args.workspace}:/ua:ro",
        "-v",
        f"{args.model}:/model:ro",
        "-v",
        f"{result}:/results",
        "-v",
        "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
        "-v",
        "/etc/ascend_install.info:/etc/ascend_install.info:ro",
    ]
    if policy:
        cmd.extend(["-e", f"UA_QWEN4_PDT_POLICY={policy}"])
    if compare:
        cmd.extend(["-e", "UA_QWEN4_COMPARE_DECODE=1", "-e", "SGLANG_NPU_QSA_BATCH_INVARIANT=1"])
    if decode_graph:
        cmd.extend(["-e", "UA_QWEN4_PD_DECODE_GRAPH=1"])
    if rollout_hccl_default:
        cmd.extend(["-e", "UA_QWEN4_ROLLOUT_HCCL_DEFAULT=1"])
    if reuse:
        # The RL launcher sets the SGLang flag only on the moving Ray actor.
        key = "UA_QWEN4_PDT_REUSE_MOONCAKE" if args.stage == "pd-train-cycle" else "SGLANG_PD_MOONCAKE_REUSE"
        cmd.extend(["-e", f"{key}=1"])
    if diagnose_tp:
        cmd.extend(["-e", "SGLANG_NPU_TP_DIAGNOSTICS=1", "-e", "ASCEND_PROCESS_LOG_PATH=/results/plog"])
    if sync_ipc:
        cmd.extend(["-e", "SGLANG_NPU_IPC_SYNC=1"])
    if prewarm_tp:
        cmd.extend(["-e", "UA_QWEN4_PREWARM_TP=1"])
    if profile_switch:
        if args.stage == "pd-train-cycle":
            cmd.extend(["-e", "SGLANG_PD_SWITCH_PROFILE_DIR=/results/switch-profiles"])
        else:
            cmd.extend(["-e", "UA_QWEN4_PROFILE_SWITCH=1"])
    if reshard:
        cmd.extend(["-e", "UA_QWEN4_PDT_RESHARD=1"])
    if args.stage in {"pd-swap", "pd-rebalance"} and getattr(args, "reference_dir", None):
        cmd += ["-v", f"{args.reference_dir}:/pd-reference", "-e", "UA_PD_REFERENCE_DIR=/pd-reference"]
    if live:
        cmd += [
            "--cap-add",
            "IPC_LOCK",
            "--ulimit",
            "memlock=-1:-1",
            "-e",
            "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7",
            "-e",
            "VERL_LOGGING_LEVEL=INFO",
            "-e",
            "RAY_DEDUP_LOGS=0",
        ]
        for path in ["/etc/hccn.conf", "/usr/local/sbin/npu-smi", "/usr/local/dcmi"]:
            if Path(path).exists():
                cmd.extend(["-v", f"{path}:{path}:ro"])
        cmd += devices()
    else:
        cmd += ["--cpus", "4", "--memory", "20g"]
    cmd.extend([args.image, "-c", 'exec python3 examples/qwen4_rl/container/job.py "$@"', "--", args.stage])
    cmd.append(str(args.steps))
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "check-vllm", "check-sglang", "check-kernel", "vllm", "sglang", "pd-service",
            "pd-swap", "pd-rebalance", "pd-train", "pd-train-swap", "pd-train-rebalance",
            "pd-train-cycle", "pd-train-static",
        ),
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--steps", type=int, default=2, help="synchronous GRPO updates for training stages")
    parser.add_argument(
        "--compare-decode", action="store_true", help="Match seed, Prefill limit and QSA mode across Eager/Graph runs"
    )
    parser.add_argument("--decode-graph", action="store_true", help="Capture Decode graphs on all TP2 cycle slots")
    parser.add_argument("--pdt-policy", choices=("fixed1", "fixed2", "backlog", "predict"),
                        help="Enable the two-turn tool workload and select an eight-card TP2 placement policy")
    parser.add_argument("--diagnose-tp", action="store_true", help="Check BF16 TP sums at each rollout handoff")
    parser.add_argument(
        "--rollout-hccl-default", action="store_true", help="Use the runtime HCCL expansion default only in PD servers"
    )
    parser.add_argument("--sync-ipc", action="store_true", help="Keep IPC storage alive through NPU copy completion")
    parser.add_argument("--prewarm-tp", action="store_true", help="Run a TP collective at rollout startup")
    parser.add_argument(
        "--reuse-mooncake", action="store_true", help="Require local registration reuse on each profiled TP2 switch"
    )
    parser.add_argument("--profile-switch", action="store_true", help="Profile three TP2 PD round trips or each in-step PDT change")
    parser.add_argument("--reshard", action="store_true", help="Verify the final PDT update across TP4 and two TP2 engines")
    parser.add_argument("--watch-until", type=datetime.fromisoformat, help="run when idle until this ISO time")
    parser.add_argument(
        "--run", action="store_true", help="execute in an allocated time slot, otherwise print the command"
    )
    parser.add_argument("--image", required=True, help="trusted image with a Bash entrypoint and backend dependencies")
    args = parser.parse_args()
    if args.compare_decode and args.stage != "pd-train-cycle":
        parser.error("--compare-decode requires pd-train-cycle")
    if args.decode_graph and args.stage != "pd-train-cycle":
        parser.error("--decode-graph requires pd-train-cycle")
    if (args.diagnose_tp or args.sync_ipc or args.rollout_hccl_default) and args.stage != "pd-train-cycle":
        parser.error("--diagnose-tp, --sync-ipc and --rollout-hccl-default require pd-train-cycle")
    if args.prewarm_tp and args.stage != "pd-train-cycle":
        parser.error("--prewarm-tp requires pd-train-cycle")
    if args.reuse_mooncake and (args.stage not in {"pd-rebalance", "pd-train-cycle"} or not args.profile_switch):
        parser.error("--reuse-mooncake requires --profile-switch and pd-rebalance or pd-train-cycle")
    if args.profile_switch and args.stage not in {"pd-rebalance", "pd-train-cycle"}:
        parser.error("--profile-switch requires pd-rebalance or pd-train-cycle")
    if args.reshard and args.stage != "pd-train-cycle":
        parser.error("--reshard requires pd-train-cycle")
    if args.stage in {"pd-train-swap", "pd-train-rebalance"} and args.steps < 2:
        parser.error("Switching requires at least two training steps")
    if args.steps < 1 or (args.steps != 2 and args.stage not in TRAIN_STAGES):
        parser.error("--steps must be positive and applies only to training stages")
    args.workspace, args.model = args.workspace.resolve(), args.model.resolve()
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error(f"No indexed model at {args.model}")
    live = not args.stage.startswith("check-")
    if args.watch_until:
        if not args.run or not live or args.watch_until.tzinfo is None:
            parser.error("--watch-until needs --run, a live stage and an explicit time zone")
        return watch_stage(args)
    if args.run and live:
        check_idle(subprocess.check_output(["npu-smi", "info"], text=True))
    run_once(args)


def watch_stage(args):
    import fcntl

    deadline = args.watch_until.timestamp()
    parent = args.workspace / "artifacts"
    parent.mkdir(exist_ok=True)
    with (parent / ".a5-watch.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="ua-ref-") as cache:
        # Only retry attempts within this watcher can share a reference.
        args.reference_dir = cache
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            watch.wait_idle(deadline)
            if run_once(args, deadline):
                return
            if time.time() >= deadline:
                raise SystemExit("Allocation window ended")
            time.sleep(10)


def training_profile(result, steps, *, expect_reuse=False, policy=None):
    if __package__:
        from ..pd_profile import summarize_training
    else:
        import sys

        sys.path.insert(0, str(HERE.parent))
        try:
            from pd_profile import summarize_training
        finally:
            sys.path.pop(0)

    report = summarize_training(
        result / "switch-profiles", result / "console.log", steps, expect_reuse=expect_reuse, policy=policy
    )
    (result / "switch-profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_once(args, deadline=None):
    live = not args.stage.startswith("check-")
    parent = args.workspace / "artifacts"
    prefix = args.stage + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-"
    if not args.run:
        print(shlex.join(docker_command(args, parent / (prefix + "preview"))))
        return
    parent.mkdir(exist_ok=True)
    result = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    cmd = docker_command(args, result)
    print(result, flush=True)
    (result / "command.json").write_text(json.dumps(cmd, indent=2))
    started = time.monotonic()
    with (result / "console.log").open("w") as log:
        if deadline is None:
            job = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        else:
            status, yielded = watch.run_guarded(cmd, log, deadline)
            if yielded:
                (result / "yielded").write_text(f"{status}\n")
                # A guard can observe disappearing PIDs during teardown. Only accept
                # a clean return with the final trainer marker AND full per-ID evidence.
                if args.stage not in {"pd-train-cycle", "pd-train-static"} or status != 0:
                    return False
                log.flush()
                with (result / "console.log").open(encoding="utf-8", errors="replace") as source:
                    if not any("Final validation metrics:" in line for line in source):
                        return False
            job = subprocess.CompletedProcess(cmd, status)
    elapsed = time.monotonic() - started
    (result / "job-exit-code").write_text(str(job.returncode) + "\n")
    issues = []
    if live and args.stage in TRAIN_STAGES:
        policy = getattr(args, "pdt_policy", None)
        summary = verify(result / "console.log", args.stage, args.steps, reshard=getattr(args, "reshard", False),
                         **({"policy": policy} if policy else {}))
        issues = summary["issues"]
        if "pdt" in summary:
            summary["container_wall_s"] = elapsed
            summary["guard_yielded"] = (result / "yielded").is_file()
        if getattr(args, "profile_switch", False):
            try:
                reuse = getattr(args, "reuse_mooncake", False)
                report = training_profile(result, args.steps, expect_reuse=reuse, **({"policy": policy} if policy else {}))
                summary["switch_profile"] = report["directions"]
                if reuse:
                    summary["mooncake_reuse"] = report["reuse"]
                    issues.extend(f"Mooncake reuse: {issue}" for issue in report["reuse"]["issues"])
            except (OSError, ValueError, TypeError, KeyError) as exc:
                issues.append(f"Incomplete training switch profile: {exc}")
        if job.returncode:
            issues.append(f"Container exited with code {job.returncode}")
        (result / "verification.json").write_text(json.dumps(summary, indent=2))
    (result / "exit-code").write_text(str(job.returncode or int(bool(issues))) + "\n")
    job.check_returncode()
    if issues:
        raise SystemExit("\n".join(issues))
    return True


if __name__ == "__main__":
    main()
