"""Exercise the real PDT framework hooks with in-memory Ray and TransferQueue endpoints."""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from examples.qwen4_rl import launch

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]

PROMPTS = [f"group-{i}" for i in range(16)]
KEYS = [f"{uid}_{session}_0" for uid in PROMPTS for session in range(2)]
STATS = dict(num_success_outputs=32, num_failed_sessions=0, num_unfinished_episodes=0)


class _Adapter:
    @staticmethod
    def _build_gateway_manager(*, config, llm_client):
        return SimpleNamespace()


class _Gateway:
    @staticmethod
    def _runner_tools_kwargs(sample_fields, *, session_index, global_steps):
        return dict(sample_fields.get("tools_kwargs") or {})

    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions):
        for uid in prompts:
            sample = dict(uid=uid, tools_kwargs={"task": {"name": "qwen4_remainder"}})
            for session in range(num_sessions):
                runner = self._runner_tools_kwargs(sample, session_index=session, global_steps=global_steps)
                self.runners.append(runner)
                # The same sample feeds the reward worker and the training queue.
                assert "pdt" not in sample["tools_kwargs"]
                await self._write_session_trajectories_to_tq(uid=uid, session_index=session, sample_fields=sample)
        return self.stats

    async def _write_session_trajectories_to_tq(self, *, uid, session_index, sample_fields):
        assert "pdt" not in sample_fields["tools_kwargs"]
        key = f"{uid}_{session_index}_0"
        await self.ack(key)
        return [self.replacements.get(key, key)]


@pytest.fixture
def bridge(monkeypatch):
    traces = []

    def trace_keys(stage, step, keys):
        traces.append((stage, step, list(keys)))

    def get(prompts, field):
        assert field == "uid"
        return prompts

    modules = {
        "uni_agent._verl_compat": SimpleNamespace(tensordict_utils=SimpleNamespace(get=get)),
        "uni_agent.framework.entry": SimpleNamespace(AgentFrameworkRolloutAdapter=_Adapter),
        "uni_agent.framework.framework": SimpleNamespace(GatewayAgentFramework=_Gateway),
        "verl.trainer.ppo.v1.pdt_audit": SimpleNamespace(trace_keys=trace_keys),
    }
    path = Path(__file__).resolve().parents[2] / "examples/qwen4_rl/pdt.py"
    spec = importlib.util.spec_from_file_location("_pdt_under_test", path)
    module = importlib.util.module_from_spec(spec)
    # Keep imports local to the fixture, even on hosts with a real Ray installation.
    with monkeypatch.context() as patch:
        for name, stub in modules.items():
            patch.setitem(sys.modules, name, stub)
        spec.loader.exec_module(module)

    def create(arm="predict"):
        receipt = dict(version=1, arm=arm, requests=64, trajectories=32, tools=32)
        event = AsyncMock(return_value=receipt)
        ingress = SimpleNamespace(pdt_event=SimpleNamespace(remote=event))
        lookup = AsyncMock(return_value={"only-ingress": ingress})
        registry = SimpleNamespace(get_server_registry=SimpleNamespace(remote=lookup))
        client = SimpleNamespace(_load_balancer=registry) if arm else SimpleNamespace()
        rollout = SimpleNamespace(custom={"qwen4_pdt_policy": arm} if arm else {})
        config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout))
        manager = module.PDTAdapter._build_gateway_manager(config=config, llm_client=client)
        worker = module.PDTFramework()
        worker.gateway_manager = manager
        worker.stats, worker.runners, worker.replacements, worker.ack = dict(STATS), [], {}, AsyncMock()
        return SimpleNamespace(
            worker=worker, ingress=ingress, lookup=lookup, event=event, traces=traces, receipt=receipt
        )

    return create


async def _run(case, *, prompts=PROMPTS, step=2):
    return await case.worker._run_batch_rollouts(prompts, global_steps=step, partition_id="train", num_sessions=2)


@pytest.mark.parametrize("arm", ["predict", "backlog", "fixed1", "fixed2"])
async def test_runner_identity_and_batch_close_after_queue_ack(bridge, arm, monkeypatch):
    monkeypatch.setenv("UA_QWEN4_PDT_POLICY", arm)
    args = launch.overrides("sglang", "task.yaml", pd=True, smoke=True, pd_switch="cycle")
    prefix = "++actor_rollout_ref.rollout.custom"
    framework = f"{prefix}.agent_framework"
    module = "examples.qwen4_rl.pdt_tool_task"
    assert f"{prefix}.qwen4_pdt_policy={arm}" in args
    assert f"{framework}.agent_runners.task.runner_fqn={module}.run_task" in args
    assert f"{framework}.trajectory_postprocessor_fqn={module}.verify_trajectory" in args
    option = f"{framework}.allowed_request_sampling_param_keys="
    allowed = [item.removeprefix(option) for item in args if item.startswith(option)]
    assert allowed == ["[temperature,top_p,top_k,max_tokens,pdt_request]"]
    case = bridge(arm)

    async def close(event):
        assert [call.args[0] for call in case.worker.ack.await_args_list] == KEYS
        assert case.traces == [("planned", 2, KEYS), ("written", 2, KEYS)]
        assert event == dict(kind="batch_close", version=1, trajectory_ids=KEYS)
        return case.receipt

    case.event.side_effect = close
    assert await _run(case) == STATS
    case.lookup.assert_awaited_once_with()
    case.event.assert_awaited_once()
    for runner, key in zip(case.worker.runners, KEYS, strict=True):
        assert runner["task"] == {"name": "qwen4_remainder"}
        assert runner["pdt"] == dict(trajectory_id=key, version=1, ingress=case.ingress)
    assert case.worker._pdt_ingress is case.worker._written is None


async def test_scripted_cycle_never_requires_registry_or_tool_events(bridge, monkeypatch):
    monkeypatch.delenv("UA_QWEN4_PDT_POLICY", raising=False)
    args = launch.overrides("sglang", "task.yaml", pd=True, smoke=True, pd_switch="cycle")
    assert not any("pdt_request" in arg or "pdt_tool_task" in arg or "qwen4_pdt_policy" in arg for arg in args)
    assert any(arg.endswith(".runner_fqn=examples.qwen4_rl.smoke.run_task") for arg in args)
    case = bridge(None)
    assert await _run(case) == STATS
    case.lookup.assert_not_called()
    case.event.assert_not_called()
    assert all("pdt" not in runner for runner in case.worker.runners)


@pytest.mark.parametrize("registry", [{}, {"first": object(), "second": object()}])
async def test_ambiguous_or_missing_ingress_rejected_before_dispatch(bridge, registry):
    case = bridge()
    case.lookup.return_value = registry
    with pytest.raises(RuntimeError, match="one routing ingress"):
        await _run(case)
    case.worker.ack.assert_not_called()
    case.event.assert_not_called()
    assert case.worker._pdt_ingress is case.worker._written is None


async def test_next_batch_reacquires_ingress_and_advances_version(bridge):
    case = bridge()
    case.receipt["version"] = 0
    assert await _run(case, step=1) == STATS
    renewed = SimpleNamespace(pdt_event=SimpleNamespace(remote=AsyncMock(return_value=dict(case.receipt, version=1))))
    case.lookup.return_value = {"next-ingress": renewed}
    next_prompts = [f"next-{uid}" for uid in PROMPTS]
    assert await _run(case, prompts=next_prompts, step=2) == STATS
    assert case.lookup.await_count == 2
    assert case.event.await_args.args[0] == dict(kind="batch_close", version=0, trajectory_ids=KEYS)
    renewed.pdt_event.remote.assert_awaited_once_with(
        dict(kind="batch_close", version=1, trajectory_ids=[f"next-{key}" for key in KEYS])
    )
    for index, runner in enumerate(case.worker.runners):
        assert runner["pdt"]["version"] == index // 32
        assert runner["pdt"]["ingress"] is (case.ingress if index < 32 else renewed)


async def test_duplicate_prompt_id_never_opens_a_batch(bridge):
    case = bridge()
    with pytest.raises(ValueError, match="unique prompt UIDs"):
        await _run(case, prompts=[*PROMPTS[:-1], PROMPTS[0]])
    case.lookup.assert_not_called()
    case.event.assert_not_called()
    assert case.traces == []


@pytest.mark.parametrize("issue", ["duplicates", "failed", "unfinished", "missing", "queue_error"])
async def test_invalid_or_unacknowledged_trajectory_does_not_close_batch(bridge, issue):
    case = bridge()
    if issue == "duplicates":
        case.worker.replacements[KEYS[-1]] = KEYS[0]
    elif issue == "queue_error":
        case.worker.ack.side_effect = RuntimeError("queue error")
    else:
        updates = {
            "failed": {"num_failed_sessions": 1},
            "unfinished": {"num_unfinished_episodes": 1},
            "missing": {"num_success_outputs": 31},
        }
        case.worker.stats.update(updates[issue])
    with pytest.raises(RuntimeError, match="Incomplete or repeated|queue error"):
        await _run(case)
    case.event.assert_not_called()
    assert case.worker._pdt_ingress is case.worker._written is None


@pytest.mark.parametrize(
    "corrupt", [dict(version=0), dict(arm="backlog"), dict(tools=31), dict(requests=63), dict(trajectories=31)]
)
async def test_close_receipt_must_match_exact_version_arm_and_counts(bridge, corrupt):
    case = bridge()
    case.receipt.update(corrupt)
    with pytest.raises(RuntimeError, match="batch close"):
        await _run(case)
    case.event.assert_awaited_once()
    assert case.worker._pdt_ingress is case.worker._written is None


async def test_concurrent_batches_blocked_until_close_and_failure_is_propagated(bridge):
    case = bridge()
    started, release = asyncio.Event(), asyncio.Event()

    async def close(event):
        started.set()
        await release.wait()
        raise RuntimeError("ingress disconnected")

    case.event.side_effect = close
    batch = asyncio.create_task(_run(case))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="Concurrent"):
            await _run(case, step=3)
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="ingress disconnected"):
        await batch
    case.lookup.assert_awaited_once()
    assert case.worker._pdt_ingress is case.worker._written is None
