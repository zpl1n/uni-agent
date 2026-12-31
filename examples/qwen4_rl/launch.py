"""Compose the Uni-Agent Qwen4 GRPO job using pinned sibling checkouts."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECIPE = "examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
DEFAULT_TASK = ROOT / "examples/quickstart/training/task_config_react.yaml"
# Leave trainer visibility to verl's NPU platform. The two SGLang servers
# require the full physical device list for the transfer engine.
PD_DEVICES = "0,1,2,3,4,5,6,7"
PD_ENV = {
    "MC_USE_TENT": "1",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
    "MF_PROTOCOL": "device_urma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "SGLANG_MOONCAKE_TRANSFER_ENGINE": "te",
    "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "0",
    "SGLANG_MOONCAKE_SEND_AUX_TCP": "0",
}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _source_url(url):
    for prefix in ("git@github.com:", "ssh://git@github.com/"):
        if url.startswith(prefix):
            url = "https://github.com/" + url.removeprefix(prefix)
    return url.removesuffix(".git")


def check_sources(workspace, *, report_status=True, backend="sglang"):
    """Verify committed revisions without fetching, patching or changing checkouts."""
    lock = json.loads((HERE / "sources.lock.json").read_text(encoding="utf-8"))
    required = {"verl-qwen4", "sglang"} if backend == "sglang" else {"verl-qwen4"}
    missing = required.difference(lock)
    if missing:
        raise ValueError(f"Missing source pins: {', '.join(sorted(missing))}")
    errors = []
    for name, spec in lock.items():
        if backend == "vllm" and name.split("/")[0] in {"sglang", "sgl-kernel-npu"}:
            continue
        repo = ROOT if name == "uni-agent" else workspace / name
        if name.startswith("uni-agent/"):
            repo = ROOT / name.removeprefix("uni-agent/")
        try:
            if Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != repo.resolve():
                errors.append(f"{name} is not initialized")
                continue
            head = git(repo, "rev-parse", "HEAD")
            if name == "uni-agent":
                git(repo, "merge-base", "--is-ancestor", spec["revision"], head)
            elif head != spec["revision"]:
                errors.append(f"{name} expected {spec['revision']}, got {head}")
            # A checkout may keep the upstream as origin and the fork as a second remote.
            remotes = git(repo, "config", "--local", "--get-regexp", r"^remote\..+\.url$")
            urls = {_source_url(line.partition(" ")[2]) for line in remotes.splitlines()}
            if _source_url(spec["url"]) not in urls:
                errors.append(f"{name} expected a remote for {spec['url']}")
            state = ""
            if report_status:
                state = "modified" if git(repo, "status", "--porcelain", "--ignore-submodules=all") else "clean"
            print(f"{name:40} {head[:12]} {state}")
        except subprocess.CalledProcessError as exc:
            errors.append(f"{name} failed {exc.cmd[3]} check in {repo}")
    if errors:
        raise ValueError("\n".join(errors))


def windowed_sampler_options(window_groups, steps):
    """Opt-in, fixed-size single-turn smoke run, independent of synchronous PDT."""
    if not 16 <= window_groups <= 32:
        raise ValueError("Window must contain 16 to 32 groups for a 16-group batch and one-step lag")
    if not steps or steps < 2:
        raise ValueError("Windowed sampling requires at least two explicit steps")
    return [
        "trainer.v1.trainer_mode=colocate_async",
        f"trainer.v1.colocate_async.watermark_batches={window_groups / 16}",
        "trainer.v1.sampler.max_off_policy_strategy=wait",
        "trainer.v1.sampler.max_off_policy_threshold=2",
        "++trainer.v1.sampler.custom_sampler.path=pkg://verl.trainer.ppo.v1.windowed_fifo",
        "++trainer.v1.sampler.custom_sampler.name=WindowedFIFO",
        f"++trainer.v1.sampler.sampler_kwargs.window_groups={window_groups}",
        f"++trainer.v1.sampler.sampler_kwargs.total_groups={16 * steps}",
        "++trainer.v1.sampler.sampler_kwargs.wait_timeout_s=600",
    ]


def overrides(backend, task, pd=False, *, smoke=False, pd_switch=None, window_groups=None, steps=None):
    policy = os.getenv("UA_QWEN4_PDT_POLICY")
    if policy and (
        policy not in ("fixed1", "fixed2", "backlog", "predict")
        or not (backend == "sglang" and pd and smoke and pd_switch == "cycle")
    ):
        raise ValueError("PDT policy requires fixed1/fixed2/backlog/predict on the SGLang PD cycle smoke recipe")
    decode_graph = os.getenv("UA_QWEN4_PD_DECODE_GRAPH") == "1"
    if decode_graph and not (backend == "sglang" and pd and smoke and pd_switch == "cycle"):
        raise ValueError("UA_QWEN4_PD_DECODE_GRAPH requires the SGLang PD cycle smoke recipe")
    rollout = "actor_rollout_ref.rollout"
    framework = f"++{rollout}.custom.agent_framework"
    pdt = pd_switch in ("cycle", "static")
    runner = f"{framework}.agent_runners.task"
    adapter = "examples.qwen4_rl.pdt.PDTAdapter" if pdt else "uni_agent.framework.entry.AgentFrameworkRolloutAdapter"
    runner_module = "examples.qwen4_rl.smoke" if smoke else "uni_agent.framework.task_runner"
    if policy:
        runner_module = "examples.qwen4_rl.pdt_tool_task"
    sampling_keys = "temperature,top_p,top_k" + (",max_tokens,pdt_request" if policy else "")
    if window_groups is not None and (not smoke or pd or pd_switch or backend != "sglang"):
        raise ValueError("--window-groups requires the non-PD SGLang --smoke-dir recipe")
    mode = ["trainer.v1.trainer_mode=sync"]
    if window_groups is not None:
        mode = windowed_sampler_options(window_groups, steps)
    args = [
        *mode,
        "transfer_queue.enable=True",
        # The recipe appends the HF modules cache before Hydra resolves this.
        "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${oc.env:PYTHONPATH}",
        "data.return_raw_chat=True",
        "data.trust_remote_code=True",
        "algorithm.rollout_correction.bypass_mode=False",
        f"{rollout}.multi_turn.enable=True",
        f"++{rollout}.multi_turn.format=qwen4",
        f"++{rollout}.agent.agent_loop_manager_class={adapter}",
        f"{framework}.gateway_count=1",
        f"{framework}.allowed_request_sampling_param_keys=[{sampling_keys}]",
        f"{runner}.runner_fqn={runner_module}.run_task",
        f"{runner}.dispatch_mode=ray_task",
        f"{runner}.max_concurrent_sessions=8",
        f"{runner}.runner_kwargs.task_config_path={json.dumps(str(task), ensure_ascii=False)}",
        f"{runner}.runner_kwargs.model_name=Qwen4-35B-A3B",
        "reward.reward_manager.name=dapo",
        "reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner",
        "reward.custom_reward_function.name=score_from_runner_result",
    ]
    if smoke:
        args += [
            "++data.apply_chat_template_kwargs.reasoning_effort=off",
            "data.filter_overlong_prompts=False",
            "trainer.resume_mode=disable",
            f"{rollout}.moe_load_balance_metrics_interval=1",
            "++ray_kwargs.ray_init.runtime_env.env_vars.UA_QWEN4_TRACE=${oc.env:UA_QWEN4_TRACE}",
        ]
    if backend == "sglang":
        args += [
            f"{rollout}.name=sglang",
            # Ascend 950 cannot copy IPC weights into slices of an NZ gate/up tensor.
            "++ray_kwargs.ray_init.runtime_env.env_vars.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=on",
            # Frozen PLE weights are absent from the actor's incremental updates.
            f"{rollout}.load_format=auto",
            f"++{rollout}.engine_kwargs.sglang.enable_fp32_lm_head=True",
            f"++{rollout}.engine_kwargs.sglang.qsa_indexer_dtype=bfloat16",
            f"++{rollout}.engine_kwargs.sglang.disable_radix_cache=True",
        ]
    if pd:
        if backend != "sglang":
            raise ValueError("The Qwen4 PD path targets SGLang only")
        args += [
            f"++{rollout}.custom.qwen4_npu_pd=True",
            f"{rollout}.disaggregation.enabled=True",
            f"{rollout}.disaggregation.prefill_replicas=1",
            f"{rollout}.disaggregation.decode_replicas={3 if pdt or pd_switch == 'rebalance' else 1}",
            f"{rollout}.disaggregation.transfer_backend=mooncake",
        ]
        if pdt:
            args += [
                f"++{rollout}.custom.qwen4_pdt_mode={pd_switch}",
                f"{framework}.framework_class_fqn=examples.qwen4_rl.pdt.PDTFramework",
                f"{rollout}.free_cache_engine=True",
                "actor_rollout_ref.actor.ppo_epochs=1",
            ]
        if pd_switch == "cycle":
            if policy:
                args += [
                    f"++{rollout}.custom.qwen4_pdt_policy={policy}",
                    f"{framework}.trajectory_postprocessor_fqn={runner_module}.verify_trajectory",
                ]
            if os.getenv("UA_QWEN4_COMPARE_DECODE") == "1":
                args += [
                    f"++{rollout}.engine_kwargs.sglang.random_seed=42",
                    f"++{rollout}.engine_kwargs.sglang.prefill_max_requests=1",
                    "++ray_kwargs.ray_init.runtime_env.env_vars.SGLANG_NPU_QSA_BATCH_INVARIANT="
                    "${oc.env:SGLANG_NPU_QSA_BATCH_INVARIANT}",
                ]
            if decode_graph:
                args.append(f"++{rollout}.custom.qwen4_pd_decode_graph=True")
            if os.getenv("UA_QWEN4_PDT_REUSE_MOONCAKE") == "1":
                args.append(f"++{rollout}.custom.qwen4_pdt_reuse_mooncake=True")
            if os.getenv("UA_QWEN4_ROLLOUT_HCCL_DEFAULT") == "1":
                args.append(f"++{rollout}.custom.qwen4_rollout_hccl_default=True")
            for key in ("SGLANG_NPU_TP_DIAGNOSTICS", "SGLANG_NPU_IPC_SYNC"):
                if os.getenv(key) == "1":
                    # Ray requires string values. A bare 1 is an integer in Hydra.
                    args.append(f"++ray_kwargs.ray_init.runtime_env.env_vars.{key}=${{oc.env:{key}}}")
        if pd_switch == "cycle" and os.getenv("UA_QWEN4_PREWARM_TP") == "1":
            args.append(f"++{rollout}.engine_kwargs.sglang.pre_warm_nccl=True")
        if pd_switch == "cycle" and os.environ.get("SGLANG_PD_SWITCH_PROFILE_DIR"):
            args.append(
                "++ray_kwargs.ray_init.runtime_env.env_vars.SGLANG_PD_SWITCH_PROFILE_DIR="
                "${oc.env:SGLANG_PD_SWITCH_PROFILE_DIR}"
            )
        if pd_switch:
            args += [
                f"++{rollout}.custom.qwen4_pd_switch_interval=1",
                f"{rollout}.enforce_eager={not decode_graph}",
                # With radix caching disabled, SGLang sizes recurrent state from
                # max_num_seqs. Match the eight concurrent smoke runner sessions.
                f"{rollout}.max_num_seqs=8",
            ]
            if os.getenv("SGLANG_NPU_KEEP_KV_RESIDENT") == "1":
                # Eight concurrent smoke requests use at most 8 * (256 + 64)
                # tokens. Leave page padding and room for FSDP all-gathers.
                args.append(f"++{rollout}.engine_kwargs.sglang.max_total_tokens=4096")
                if pd_switch == "rebalance":
                    args.append(f"{rollout}.checkpoint_engine.update_weights_bucket_megabytes=256")
                if os.getenv("UA_QWEN4_WEIGHT_IPC") == "host":
                    args.append(f"++{rollout}.custom.qwen4_host_ipc=True")
                elif pd_switch == "rebalance":
                    args.append(f"++{rollout}.custom.qwen4_flattened_ipc=True")
        for key in [*PD_ENV, "MC_TENT_CONF", "SGLANG_HOST_IP"]:
            args.append(f"++ray_kwargs.ray_init.runtime_env.env_vars.{key}=${{oc.env:{key}}}")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-status", action="store_true", help="skip informational Git worktree scans")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-sources", action="store_true", help="verify the source lock without running training")
    mode.add_argument("--run", action="store_true", help="execute the recipe using a reviewed checkpoint")
    mode.add_argument("--render-config", action="store_true", help="ask Hydra to print the job without training")
    mode.add_argument("--dry-run", action="store_true", help="print the job without loading the checkpoint (default)")
    parser.add_argument("--workspace", type=Path, default=ROOT.parent, help="parent of the sibling checkouts")
    parser.add_argument("--backend", choices=("sglang", "vllm"), default="sglang")
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--smoke-dir", type=Path, help="use task.yaml and both Parquet splits from smoke_data.py")
    parser.add_argument("--steps", type=int, help="number of updates (default 2)")
    parser.add_argument("--window-groups", type=int, help="enable bounded, complete-group async sampling on smoke data")
    parser.add_argument("--pdt-snapshot-dir", type=Path, help="Export two TP2 replicas after the final PDT update")
    parser.add_argument("--model", type=Path, help="trusted Qwen4-35B-A3B checkpoint directory")
    parser.add_argument("--train", type=Path, help="agent training parquet")
    parser.add_argument("--val", type=Path, help="agent validation parquet")
    parser.add_argument("--pd", action="store_true", help="experimental 1P4 + 1D4 on eight dedicated Ascend devices")
    parser.add_argument(
        "--pd-switch", choices=("swap", "rebalance", "cycle", "static"),
        help="swap/rebalance across versions, or cycle/static within one TP2 training round",
    )
    args = parser.parse_args()
    if args.pd_switch and (not args.pd or args.backend != "sglang" or not args.smoke_dir):
        parser.error("--pd-switch requires --pd, --backend sglang and a synchronous --smoke-dir")
    if args.pd_switch in ("swap", "rebalance") and args.steps == 1:
        parser.error("--pd-switch requires at least two steps")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.pdt_snapshot_dir and (args.pd_switch != "cycle" or not args.steps):
        parser.error("--pdt-snapshot-dir requires --pd-switch cycle and explicit --steps")
    workspace = args.workspace.resolve()
    if args.smoke_dir:
        if args.train or args.val or args.task_config:
            parser.error("--smoke-dir supplies all of --task-config, --train and --val")
        args.task_config = args.smoke_dir / "task.yaml"
        args.train = args.smoke_dir / "train.parquet"
        args.val = args.smoke_dir / "val.parquet"
    task = (args.task_config or DEFAULT_TASK).resolve()
    execute = args.run or args.render_config
    if args.pd and args.run:
        if not Path(os.environ.get("MC_TENT_CONF", "")).is_file() or not os.getenv("SGLANG_HOST_IP"):
            parser.error("NPU PD needs MC_TENT_CONF and SGLANG_HOST_IP for the local MemFabric interface")
        if os.getenv("ASCEND_RT_VISIBLE_DEVICES", PD_DEVICES) != PD_DEVICES:
            parser.error("NPU PD needs physical devices 0..7 in rank order")
    try:
        if args.check_sources or execute:
            check_sources(workspace, report_status=not args.no_status, backend=args.backend)
        if args.check_sources:
            return
        extra = overrides(
            args.backend,
            task,
            args.pd,
            smoke=bool(args.smoke_dir),
            pd_switch=args.pd_switch,
            window_groups=args.window_groups,
            steps=args.steps,
        )
        if args.pdt_snapshot_dir:
            destination = args.pdt_snapshot_dir.resolve()
            if args.run and (not destination.is_dir() or any(destination.iterdir())):
                parser.error("PDT snapshots require an empty directory")
            extra.extend(
                [
                    f"++actor_rollout_ref.rollout.custom.qwen4_pdt_snapshot_dir={json.dumps(str(destination))}",
                    f"++actor_rollout_ref.rollout.custom.qwen4_pdt_snapshot_step={args.steps}",
                ]
            )
    except ValueError as exc:
        parser.error(str(exc))
    verl = workspace / "verl-qwen4"
    paths = [verl, ROOT, workspace / "FSDPTurbo"]
    if args.backend == "sglang":
        paths.append(workspace / "sglang/python")
    paths = [str(path) for path in paths]
    if os.getenv("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {
        "PYTHONPATH": os.pathsep.join(paths),
        "EXPERIMENT_NAME": os.getenv("EXPERIMENT_NAME", f"uni-agent-qwen4-{args.backend}" + ("-pd" if args.pd else "")),
        "TOTAL_TRAINING_STEPS": str(args.steps or os.getenv("TOTAL_TRAINING_STEPS", "2")),
        "VAL_BEFORE_TRAIN": os.getenv("VAL_BEFORE_TRAIN", "False"),
        "TRUST_REMOTE_CODE": "True",
        "GEN_PP": "1",
    }
    if args.smoke_dir:
        env.update(
            UA_QWEN4_TRACE="1",
            MAX_PROMPT_LENGTH="256",
            MAX_RESPONSE_LENGTH="768" if os.getenv("UA_QWEN4_PDT_POLICY") else "64",
            ROLLOUT_N="2",
            TRAIN_BATCH_SIZE="16",
            PPO_MINI_BATCH_SIZE="16",
            SAVE_FREQ="-1",
            TEST_FREQ="-1",
            TOTAL_TRAINING_STEPS=str(args.steps or 2),
        )
    if args.pd:
        env.update({key: os.getenv(key, value) for key, value in PD_ENV.items()})
        if os.getenv("MC_TENT_CONF"):
            env["MC_TENT_CONF"] = str(Path(os.environ["MC_TENT_CONF"]).resolve())
        tp = "2" if args.pd_switch in ("rebalance", "cycle", "static") else "4"
        if tp == "2":
            env["ROLLOUT_GPU_MEM_UTIL"] = os.getenv("ROLLOUT_GPU_MEM_UTIL", "0.70")
        env.update(NNODES="1", NDEVICES_PER_NODE="8", GEN_TP=tp, ASCEND_RT_VISIBLE_DEVICES=PD_DEVICES)
    for key, value in [("HF_MODEL_PATH", args.model), ("train_path", args.train), ("test_path", args.val)]:
        if value is None and execute:
            parser.error("Provide --model with --train and --val or --smoke-dir")
        if value is not None:
            env[key] = str(value.resolve())
    # vLLM-Ascend creates runtime/report in the process working directory.
    # The container mounts the source checkout read-only.
    run_dir = Path(os.environ.get("UA_RUN_DIR", verl)).resolve()
    cmd = ["bash", str(verl / RECIPE), *extra]
    if os.getenv("UA_HYDRA_DIR"):
        cmd.append("hydra.run.dir=" + json.dumps(os.environ["UA_HYDRA_DIR"]))
    if args.render_config:
        cmd.extend(["--cfg", "job"])
    if not execute:
        print(f"cd {shlex.quote(str(run_dir))}")
        print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]))
        return
    for file in [
        task,
        verl / RECIPE,
        args.train,
        args.val,
        args.model / "config.json",
        args.model / "model.safetensors.index.json",
    ]:
        if not file.is_file():
            parser.error(f"Missing file {file}")
    if json.loads((args.model / "config.json").read_text(encoding="utf-8")).get("model_type") != "qwen4_moe":
        parser.error("Expected a qwen4_moe checkpoint")
    if args.window_groups is not None:
        import pyarrow.parquet as pq

        # The default dataloader cycles at EOF, assigning fresh UIDs to reused rows.
        required = 16 * args.steps
        if pq.read_metadata(args.train).num_rows < required:
            parser.error(f"Windowed sampling needs at least {required} training rows. Use --train-rows {required}.")
    child_env = {**os.environ, **env}
    if args.pd:
        child_env.pop("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", None)
    subprocess.run(cmd, cwd=run_dir, env=child_env, check=True)


if __name__ == "__main__":
    main()
