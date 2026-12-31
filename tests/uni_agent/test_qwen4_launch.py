"""CPU checks for the Ascend entry point, without starting Ray or loading a checkpoint."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from examples.qwen4_rl import launch

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.parametrize("graph", ["0", "1"])
def test_decode_comparison_has_matching_controls(monkeypatch, graph):
    monkeypatch.setenv("UA_QWEN4_PD_DECODE_GRAPH", graph)
    monkeypatch.setenv("UA_QWEN4_COMPARE_DECODE", "1")
    args = launch.overrides("sglang", "test", pd=True, smoke=True, pd_switch="cycle")
    assert "++actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed=42" in args
    assert "++actor_rollout_ref.rollout.engine_kwargs.sglang.prefill_max_requests=1" in args
    assert any("env_vars.SGLANG_NPU_QSA_BATCH_INVARIANT=" in arg for arg in args)
    assert f"actor_rollout_ref.rollout.enforce_eager={graph == '0'}" in args


def test_cycle_decode_graph_opt_in(monkeypatch):
    key = "UA_QWEN4_PD_DECODE_GRAPH"
    monkeypatch.delenv(key, raising=False)
    args = launch.overrides("sglang", "test", pd=True, smoke=True, pd_switch="cycle")
    assert "actor_rollout_ref.rollout.enforce_eager=True" in args
    assert not any("qwen4_pd_decode_graph" in arg for arg in args)
    monkeypatch.setenv(key, "1")
    args = launch.overrides("sglang", "test", pd=True, smoke=True, pd_switch="cycle")
    assert "actor_rollout_ref.rollout.enforce_eager=False" in args
    assert "++actor_rollout_ref.rollout.custom.qwen4_pd_decode_graph=True" in args
    with pytest.raises(ValueError, match="PD cycle"):
        launch.overrides("sglang", "test", pd=True, smoke=True, pd_switch="swap")


def test_preview_does_not_run_training(monkeypatch, capsys):
    call = Mock()
    monkeypatch.setattr(subprocess, "run", call)
    monkeypatch.setattr(sys, "argv", ["launch.py", "--pd"])
    launch.main()
    preview = capsys.readouterr().out
    assert "disaggregation.transfer_backend=mooncake" in preview
    assert "GEN_TP=4" in preview
    assert "multi_turn.format=qwen4" in preview
    call.assert_not_called()


def test_smoke_preview_and_pd_opt_in(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["launch.py", "--pd", "--smoke-dir", "demo"])
    launch.main()
    preview = capsys.readouterr().out
    assert "custom.qwen4_npu_pd=True" in preview
    assert "examples.qwen4_rl.smoke.run_task" in preview
    assert "TOTAL_TRAINING_STEPS=2" in preview
    assert "MC_TENT_CONF" in preview
    assert "data.apply_chat_template_kwargs.reasoning_effort=off" in preview
    assert "train.parquet" in preview and "val.parquet" in preview


@pytest.mark.parametrize("mode,tp,decoders", [("swap", 4, 1), ("rebalance", 2, 3)])
def test_switchable_smoke_layout(monkeypatch, capsys, mode, tp, decoders):
    args = ["launch.py", "--pd", "--smoke-dir", "demo", "--pd-switch", mode]
    monkeypatch.setattr(sys, "argv", args)
    launch.main()
    preview = capsys.readouterr().out
    assert f"GEN_TP={tp}" in preview
    assert f"disaggregation.decode_replicas={decoders}" in preview
    assert "qwen4_pd_switch_interval=1" in preview
    assert "enforce_eager=True" in preview
    assert "actor_rollout_ref.rollout.max_num_seqs=8" in preview
    monkeypatch.setattr(sys, "argv", [*args, "--steps", "1"])
    with pytest.raises(SystemExit):
        launch.main()


@pytest.mark.parametrize("mode", ["swap", "rebalance"])
def test_resident_kv_bounds_smoke_sync_memory(monkeypatch, capsys, mode):
    monkeypatch.setattr(sys, "argv", ["launch.py", "--pd", "--smoke-dir", "demo", "--pd-switch", mode])
    monkeypatch.delenv("SGLANG_NPU_KEEP_KV_RESIDENT", raising=False)
    monkeypatch.delenv("UA_QWEN4_WEIGHT_IPC", raising=False)
    launch.main()
    preview = capsys.readouterr().out
    assert "max_total_tokens=" not in preview and "update_weights_bucket_megabytes=" not in preview
    assert "qwen4_flattened_ipc" not in preview
    monkeypatch.setenv("SGLANG_NPU_KEEP_KV_RESIDENT", "1")
    launch.main()
    preview = capsys.readouterr().out
    assert "engine_kwargs.sglang.max_total_tokens=4096" in preview
    assert ("checkpoint_engine.update_weights_bucket_megabytes=256" in preview) == (mode == "rebalance")
    assert ("custom.qwen4_flattened_ipc=True" in preview) == (mode == "rebalance")
    assert "qwen4_host_ipc" not in preview
    monkeypatch.setenv("UA_QWEN4_WEIGHT_IPC", "host")
    launch.main()
    preview = capsys.readouterr().out
    assert "custom.qwen4_host_ipc=True" in preview and "qwen4_flattened_ipc" not in preview
    assert ("checkpoint_engine.update_weights_bucket_megabytes=256" in preview) == (mode == "rebalance")


def test_smoke_steps_override_and_validation(monkeypatch, capsys):
    argv = ["launch.py", "--smoke-dir", "demo", "--pd", "--steps"]
    monkeypatch.setattr(sys, "argv", [*argv, "50"])
    launch.main()
    assert "TOTAL_TRAINING_STEPS=50" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*argv, "0"])
    with pytest.raises(SystemExit):
        launch.main()


def test_smoke_dir_does_not_hide_other_data(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["launch.py", "--smoke-dir", "other", "--train", "data.parquet"])
    with pytest.raises(SystemExit, match="2"):
        launch.main()


@pytest.mark.parametrize("options", [["--pd", "--run"], ["--pd", "--backend", "vllm"]])
def test_pd_rejects_unsupported_modes(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["launch.py", *options])
    with pytest.raises(SystemExit, match="2"):
        launch.main()


def test_run_uses_side_checkout_and_explicit_inputs(tmp_path, monkeypatch):
    for filename in ["verl-qwen4/" + launch.RECIPE, "train", "test", "model.safetensors.index.json", "config.json"]:
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"model_type":"qwen4_moe"}')
    call = Mock()
    monkeypatch.setattr(subprocess, "run", call)
    monkeypatch.setattr(launch, "check_sources", Mock())
    argv = ["launch.py", "--run", "--workspace", str(tmp_path), "--model", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--train", str(tmp_path / "train"), "--val", str(tmp_path / "test")])
    launch.main()
    assert call.call_args.kwargs["cwd"] == tmp_path / "verl-qwen4"
    env = call.call_args.kwargs["env"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "verl-qwen4")
    assert env["train_path"] == str(tmp_path / "train")
    assert "actor_rollout_ref.rollout.load_format=auto" in call.call_args.args[0]
    output = tmp_path / "results"
    output.mkdir()
    monkeypatch.setenv("UA_RUN_DIR", str(output))
    launch.main()
    assert call.call_args.kwargs["cwd"] == output
    assert call.call_args.args[0][1] == str(tmp_path / "verl-qwen4" / launch.RECIPE)
    no_set = "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"
    monkeypatch.setenv(no_set, "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", launch.PD_DEVICES)
    monkeypatch.setenv("MC_TENT_CONF", str(tmp_path / "config.json"))
    monkeypatch.setenv("SGLANG_HOST_IP", "192.0.2.10")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--pd"])
    launch.main()
    child = call.call_args.kwargs["env"]
    assert child["ASCEND_RT_VISIBLE_DEVICES"] == launch.PD_DEVICES
    assert no_set not in child and os.environ[no_set] == "1"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_only_check_repositories_for_selected_backend(tmp_path, monkeypatch, backend):
    lock = {
        "verl-qwen4": {"url": "https://github.com/example/verl.git", "revision": "a" * 40},
        "sglang": {"url": "https://github.com/example/sglang.git", "revision": "b" * 40},
    }
    (tmp_path / "sources.lock.json").write_text(json.dumps(lock))
    monkeypatch.setattr(launch, "HERE", tmp_path)
    checked = []

    def git(repo, *args):
        if args == ("rev-parse", "--show-toplevel"):
            return str(repo)
        if args == ("rev-parse", "HEAD"):
            checked.append(repo.name)
            return lock[repo.name]["revision"]
        assert args[0] == "config"
        fork = lock[repo.name]["url"].replace("https://github.com/", "git@github.com:")
        return f"remote.origin.url https://github.com/upstream/repo.git\nremote.fork.url {fork}"

    monkeypatch.setattr(launch, "git", git)
    launch.check_sources(tmp_path, backend=backend, report_status=False)
    assert checked == (["verl-qwen4", "sglang"] if backend == "sglang" else ["verl-qwen4"])


def test_sglang_requires_a_pinned_checkout(tmp_path, monkeypatch):
    (tmp_path / "sources.lock.json").write_text('{"verl-qwen4": {}}')
    monkeypatch.setattr(launch, "HERE", tmp_path)
    with pytest.raises(ValueError, match="Missing source pins: sglang"):
        launch.check_sources(tmp_path)


@pytest.mark.parametrize("report_status", [True, False])
@pytest.mark.parametrize("mismatch", ["revision", "url"])
def test_source_check_rejects_wrong_checkout(tmp_path, monkeypatch, report_status, mismatch):
    spec = {"url": "https://example.org/repo.git", "revision": "a" * 40}
    (tmp_path / "sources.lock.json").write_text(json.dumps({"verl-qwen4": spec}))
    monkeypatch.setattr(launch, "HERE", tmp_path)
    head = "b" * 40 if mismatch == "revision" else spec["revision"]
    url = "https://example.org/other" if mismatch == "url" else spec["url"]
    replies = [str(tmp_path / "verl-qwen4"), head, f"remote.origin.url {url}", ""]
    monkeypatch.setattr(launch, "git", Mock(side_effect=replies))
    with pytest.raises(ValueError, match="verl-qwen4 expected"):
        launch.check_sources(tmp_path, backend="vllm", report_status=report_status)
    assert any(c.args[1] == "status" for c in launch.git.call_args_list) == report_status


@pytest.mark.parametrize("backend,pd", [("sglang", False), ("vllm", False), ("sglang", True)])
@pytest.mark.parametrize("smoke", [False, True])
def test_compose_real_recipe(tmp_path, backend, pd, smoke, monkeypatch):
    """Intercept the recipe's Python invocations, then compose every override with Hydra."""
    checkout = Path(os.getenv("VERL_QWEN4_ROOT", launch.ROOT.parent / "verl-qwen4"))
    bash = shutil.which("bash")
    if not (checkout / launch.RECIPE).is_file() or not bash:
        pytest.skip("Requires Bash and the locked verl-qwen4 checkout")
    from hydra import compose, initialize_config_dir

    for file in ["config.json", "model.safetensors.index.json", "train", "test"]:
        (tmp_path / file).touch()
    recipe = (checkout / launch.RECIPE).read_text(encoding="utf-8")
    # Avoid any Python or NPU execution. The recipe calls python3 once to
    # locate the HF cache, then a second time with all main_ppo arguments.
    script = r"""
ulimit() { echo unlimited; }
python3() {
    if [[ $1 == -c ]]; then echo .; return; fi
    [[ $1 == -m && $2 == verl.trainer.main_ppo ]] || return 1
    shift 2
    printf '%s\0' "$@" > args
}
export HF_MODEL_PATH=. train_path=train test_path=test
"""
    task = tmp_path / "task config.yaml"
    subprocess.run(
        [bash, "-s", "--", *launch.overrides(backend, task, pd, smoke=smoke)],
        input=(script + recipe).encode(),
        cwd=tmp_path,
        check=True,
    )
    args = (tmp_path / "args").read_bytes().decode().rstrip("\0").split("\0")
    with initialize_config_dir(version_base=None, config_dir=str((checkout / "verl/trainer/config").resolve())):
        cfg = compose(config_name="ppo_trainer", overrides=args)
    rr = cfg.actor_rollout_ref
    assert rr.actor.strategy == "fsdp_turbo"
    assert rr.actor.fsdp_config.turbo_config.distributed.vp_plan.freeze
    assert rr.actor.fsdp_config.router_replay.mode == "R3"
    assert rr.rollout.enable_rollout_routing_replay and rr.rollout.calculate_log_probs
    assert rr.rollout.name == backend
    expected_format_flag = "on" if backend == "sglang" else None
    assert (
        cfg.ray_kwargs.ray_init.runtime_env.env_vars.get("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT") == expected_format_flag
    )
    assert rr.rollout.load_format == ("auto" if backend == "sglang" else "dummy")
    assert rr.rollout.disaggregation.enabled == pd
    if pd:
        worker_env = cfg.ray_kwargs.ray_init.runtime_env.env_vars
        assert "ASCEND_RT_VISIBLE_DEVICES" not in worker_env
        assert "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES" not in worker_env
    assert rr.rollout.custom.get("qwen4_npu_pd", False) == pd
    if smoke:
        assert cfg.data.apply_chat_template_kwargs.reasoning_effort == "off"
        assert not cfg.data.filter_overlong_prompts
    assert rr.rollout.multi_turn.format == "qwen4"
    assert rr.rollout.agent.agent_loop_manager_class.endswith(".AgentFrameworkRolloutAdapter")
    runner = rr.rollout.custom.agent_framework.agent_runners.task
    assert runner.runner_kwargs.task_config_path == str(task)

    if smoke and os.getenv("UA_TEST_RAY_INIT") == "1":
        # Run in the CPU container with the pinned verl checkout and Ray installed.
        from verl.trainer import main_ppo

        class ReachedRayInit(Exception):
            pass

        env = {"PYTHONPATH": "/ua/verl-qwen4:/ua/uni-agent:/some/hf/cache", "UA_QWEN4_TRACE": "1"}
        if pd:
            env.update(launch.PD_ENV, MC_TENT_CONF="/results/tent.json", SGLANG_HOST_IP="192.0.2.10")
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        init = Mock(side_effect=ReachedRayInit)
        monkeypatch.setattr(main_ppo.ray, "is_initialized", lambda: False)
        monkeypatch.setattr(main_ppo.ray, "init", init)
        with pytest.raises(ReachedRayInit):
            main_ppo.run_ppo(cfg, task_runner_class=None)
        actual = init.call_args.kwargs["runtime_env"]["env_vars"]
        assert {k: actual[k] for k in env} == env
        assert actual["TRANSFER_QUEUE_ENABLE"] == "1"
