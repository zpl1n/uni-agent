"""Causal event ordering, real Gateway continuation and pre-training trajectory checks."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from examples.qwen4_rl import pdt_tool_task as task
from examples.qwen4_rl.smoke_data import _sample

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _inputs(log):
    async def emit(event):
        log.append(event)

    sample = _sample(0)  # 1234 % 3 = 1
    ingress = SimpleNamespace(pdt_event=SimpleNamespace(remote=emit))
    kwargs = sample["extra_info"]["tools_kwargs"]
    kwargs["pdt"] = dict(ingress=ingress, version=0, trajectory_id="uid_1_0")
    return sample["prompt"], kwargs


def _reply(text, prompt, stop="stop"):
    return text, [], dict(prompt_tokens=prompt, completion_tokens=2, finish_reason=stop)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,stop,score", [(" 1\n", "stop", 1), ("1 or 2", "stop", 0), ("1", "length", 0)])
async def test_real_two_turn_contract(monkeypatch, answer, stop, score):
    log = []
    prompt, kwargs = _inputs(log)
    replies = iter([_reply(" 2 ", 22), _reply(answer, 420, stop)])

    async def query(messages, *, sampling_params):
        log.append((messages, sampling_params))
        return next(replies)

    async def delay(seconds):
        log.append(seconds)

    monkeypatch.setattr(task, "asyncio", SimpleNamespace(sleep=delay))
    result = await task._episode(SimpleNamespace(query=query), prompt, kwargs)
    first, start, seconds, end, second = log
    identity = dict(trajectory_id="uid_1_0", version=0)
    assert first == (prompt, dict(pdt_request=dict(identity, turn_id=0, last_turn=False), max_tokens=64))
    assert len(prompt) == 1
    # Nothing from the lookup can be sent before it has finished.
    assert start == dict(identity, request_id="uid_1_0:lookup", kind="tool_start", tool="multiples", prefix_tokens=24)
    assert seconds == pytest.approx(0.9)
    assert end == dict(identity, request_id="uid_1_0:lookup", kind="tool_end")
    messages, params = second
    assert params == dict(pdt_request=dict(identity, turn_id=1, last_turn=True), max_tokens=192)
    assert messages[:-1] == [*prompt, {"role": "assistant", "content": " 2 "}]
    assert "1233, 1236" in messages[-1]["content"]
    assert result["finished"] == (stop == "stop")
    assert result["reward"] == result["accuracy"] == score
    assert result["extra_info"]["context_tokens"] == 396


@pytest.mark.asyncio
async def test_no_invisible_retry_on_aborted_or_capacity_exhausted_requests():
    exhausted = ("", [], dict(finish_reason="length", prompt_tokens=22, completion_tokens=0))
    for reply in [_reply("1", 22, "error"), exhausted]:
        log = []
        query = AsyncMock(return_value=reply)
        with pytest.raises(RuntimeError):
            await task._episode(SimpleNamespace(query=query), *_inputs(log))
        query.assert_awaited_once()
        assert log == []


@pytest.mark.asyncio
async def test_cancelled_tool_closes_pending_call(monkeypatch):
    log = []
    monkeypatch.setattr(task, "_multiples", AsyncMock(side_effect=asyncio.CancelledError))
    query = AsyncMock(return_value=_reply("2", 22))
    with pytest.raises(asyncio.CancelledError):
        await task._episode(SimpleNamespace(query=query), *_inputs(log))
    query.assert_awaited_once()
    assert [event["kind"] for event in log] == ["tool_start", "tool_cancel"]
    assert log[0]["request_id"] == log[1]["request_id"]


@pytest.mark.asyncio
async def test_full_16_by_2_batch_continues_one_trajectory_across_tool_wait(monkeypatch):
    from examples.qwen4_rl.pdt_policy import PDTPolicy

    policy = PDTPolicy("predict")
    policy.begin(0)

    async def emit(event):
        assert policy.event(event)

    async def query(messages, *, sampling_params):
        req = sampling_params["pdt_request"]
        trajectory, turn = req["trajectory_id"], req["turn_id"]
        key = dict(version=req["version"], trajectory_id=trajectory, turn_id=turn, request_id=f"{trajectory}:{turn}")
        length = 32 if turn == 0 else 320
        await emit(dict(key, kind="ready", prompt_tokens=length, budget=sampling_params["max_tokens"]))
        await emit(dict(key, kind="start"))
        await asyncio.sleep(0)
        await emit(dict(key, kind="finish", completion_tokens=2))
        return _reply("1", length)

    async def delay(seconds):
        await asyncio.sleep(0)

    monkeypatch.setattr(task, "asyncio", SimpleNamespace(sleep=delay))
    model = SimpleNamespace(query=query)
    ingress = SimpleNamespace(pdt_event=SimpleNamespace(remote=emit))
    sessions = []
    for index in range(16):
        row = _sample(index)
        for session in range(2):
            pdt = dict(ingress=ingress, version=0, trajectory_id=f"{index}_{session}_0")
            kwargs = dict(row["extra_info"]["tools_kwargs"], pdt=pdt)
            sessions.append(task._episode(model, row["prompt"], kwargs))
    results = await asyncio.gather(*sessions)
    assert len(results) == 32 and all(r["finished"] for r in results)
    state = policy.snapshot()
    assert state["ready"] == state["active"] == state["pending"] == state["tools_cancelled"] == 0
    assert state["issued"] == state["finished"] == 64
    assert state["trajectories"] == state["tools_started"] == state["tools_ended"] == state["observations"] == 32


@pytest.mark.parametrize(
    "invalid",
    [
        dict(response_mask=[1, 1, 1, 0, 1, 1]),
        dict(response_logprobs=[-1, -2, -3, 0, -4, -5]),
        dict(response_logprobs=[-1, -2, 0, 0, float("nan"), -5]),
        dict(routed_experts=SimpleNamespace(shape=(6, 40, 8))),
        dict(extra_fields={"min_global_steps": 0, "max_global_steps": 1}),
        dict(extra_fields={}),
    ],
)
def test_reject_broken_continuation_before_queue_insert(invalid):
    row = SimpleNamespace(
        prompt_ids=[1, 2],
        response_ids=[3, 4, 5, 6, 7, 8],
        response_mask=[1, 1, 0, 0, 1, 1],
        response_logprobs=[-1, -2, 0, 0, -4, -5],
        routed_experts=SimpleNamespace(shape=(7, 40, 8)),
        extra_fields={"min_global_steps": 1, "max_global_steps": 1},
    )
    result = SimpleNamespace(
        extra_info=dict(policy_version=1, prompt_tokens=2, first_tokens=2, context_tokens=2, final_tokens=2)
    )
    assert task.verify_trajectory((row,), task_result=result) == [row]
    with pytest.raises(RuntimeError):
        task.verify_trajectory((row, row), task_result=result)
    vars(row).update(invalid)
    with pytest.raises(RuntimeError):
        task.verify_trajectory((row,), task_result=result)


@pytest.mark.asyncio
async def test_gateway_masks_context_and_preserves_first_turn_routes(monkeypatch):
    """Exercise the actual wire protocol on hosts with the Gateway dependencies."""
    pytest.importorskip("ray")
    import numpy as np

    from tests.uni_agent.gateway.test_message_codec_qwen4 import _Tokenizer
    from uni_agent.agents.react.model import OpenAICompatibleChatModel
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor
    from verl.workers.rollout.replica import TokenOutput

    log = []
    prompt, kwargs = _inputs(log)
    prefixes = []

    async def generate(*, prompt_ids, sampling_params, **_):
        turn = len(prefixes)
        assert sampling_params["pdt_request"]["turn_id"] == turn
        assert sampling_params["max_tokens"] == [64, 192][turn]
        prefixes.append(prompt_ids)
        return TokenOutput(
            token_ids=[ord("2" if turn == 0 else "1"), 4],
            log_probs=[-0.5 - turn] * 2,
            routed_experts=np.full((len(prompt_ids) + 1, 40, 8), 1 + turn, dtype=np.int32),
            stop_reason="completed",
            extra_fields={"min_global_steps": 0, "max_global_steps": 0},
        )

    cfg = GatewayActorConfig(
        tokenizer=_Tokenizer(),
        hf_model_type="qwen4_moe",
        apply_chat_template_kwargs={"reasoning_effort": "off"},
        allowed_request_sampling_param_keys={"pdt_request"},
        prompt_length=256,
        response_length=768,
    )
    monkeypatch.setenv("UNI_AGENT_GATEWAY_BIND_ADDRESS", "127.0.0.1")
    gateway = _GatewayActor(cfg, SimpleNamespace(generate=generate))
    gateway._server_base_url = "http://test"
    session = await gateway.create_session("pdt", sampling_params={"logprobs": True})

    async def post(model, body):
        assert model.max_retries == 0
        response = await gateway._handle_openai_chat_completions(session_id=session.session_id, payload=body)
        return json.loads(response.body)

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", post)
    monkeypatch.setattr(task, "_multiples", AsyncMock(return_value="Try again."))
    result = await task.run_task(session=session, raw_prompt=prompt, tools_kwargs=kwargs, model_name="Qwen4")
    assert result.finished and result.reward == 1
    (row,) = task.verify_trajectory(await gateway.finalize_session(session.session_id), task_result=result)
    assert prefixes[1] == row.prompt_ids + row.response_ids[:-2]
    assert row.response_logprobs == [-0.5] * 2 + [0.0] * result.extra_info["context_tokens"] + [-1.5] * 2
    boundary = len(prefixes[0]) + 1
    assert np.all(row.routed_experts[:boundary] == 1)
    assert np.all(row.routed_experts[boundary:] == 2)
