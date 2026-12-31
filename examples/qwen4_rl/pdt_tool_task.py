"""Two real Gateway generations with a runner-controlled, reproducible tool between them.

Reuse the remainder smoke dataset. The local tool takes the first answer as a
proposed remainder and looks up nearby multiples. Its delay is synthetic. Both
turns share a session so Gateway owns tokenization, loss masks, logprobs and R3.
"""

import asyncio
import math

from .smoke_data import TASK_NAME


async def _multiples(dividend, divisor, proposal):
    """Vary the lookup cost and result size by input, independently of the scheduling arm."""
    bucket = dividend % 4
    await asyncio.sleep(0.5 + 0.2 * bucket)
    # Never evaluate generated code or copy an untrusted answer into the observation.
    guess = proposal.strip()
    candidate = int(guess) if len(guess) == 1 and guess in "0123456789" else 0
    center = (dividend - candidate) // divisor
    radius = 24 + 4 * bucket
    table = ", ".join(str(i * divisor) for i in range(center - radius, center + radius + 1))
    return (
        f"The lookup tool returned nearby multiples of {divisor} in ascending order:\n{table}\n"
        f"Check your answer. What is the remainder of {dividend} divided by {divisor}? Reply with just the digit."
    )


async def _generate(model, messages, identity, turn_id):
    # The rollout budget includes the observation and both model turns. Reserve
    # 512 of the 768 positions for context, and let the model finish its answer.
    limit = 64 if turn_id == 0 else 192
    request = dict(identity, turn_id=turn_id, last_turn=turn_id == 1)
    answer, calls, info = await model.query(messages, sampling_params={"pdt_request": request, "max_tokens": limit})
    if calls or info.get("finish_reason") not in ("stop", "length"):
        raise RuntimeError("Unexpected PDT tool generation outcome")
    prompt, completion = info["prompt_tokens"], info["completion_tokens"]
    if type(prompt) is not int or prompt < 1 or type(completion) is not int or not 1 <= completion <= limit:
        raise RuntimeError("Invalid PDT tool generation usage")
    assistant = {"role": "assistant", "content": answer}
    # Preserve the Gateway's exact assistant message for continuation matching.
    if reasoning := info.get("reasoning_content"):
        assistant["reasoning_content"] = reasoning
    return assistant, info


async def _episode(model, raw_prompt, tools_kwargs):
    task = tools_kwargs["task"]
    if task["name"] != TASK_NAME:
        raise ValueError("Expected the Qwen4 remainder smoke dataset")
    metadata = task["metadata"]
    dividend, divisor = int(metadata["dividend"]), int(metadata["divisor"])
    pdt = tools_kwargs["pdt"]
    version, trajectory = pdt["version"], pdt["trajectory_id"]
    if type(version) is not int or version < 0 or not isinstance(trajectory, str) or not trajectory:
        raise ValueError("Missing PDT trajectory identity or policy version")
    identity = dict(trajectory_id=trajectory, version=version)
    emit = pdt["ingress"].pdt_event.remote
    messages = list(raw_prompt)
    first, usage = await _generate(model, messages, identity, 0)
    prefix = usage["prompt_tokens"] + usage["completion_tokens"]
    event = dict(identity, request_id=f"{trajectory}:lookup")
    # Start contains only observed prefix length and tool identity. The scheduler
    # learns the actual observation length from the next tokenized request.
    await emit(dict(event, kind="tool_start", tool="multiples", prefix_tokens=prefix))
    try:
        observation = await _multiples(dividend, divisor, first["content"])
    except BaseException:
        await emit(dict(event, kind="tool_cancel"))
        raise
    await emit(dict(event, kind="tool_end"))
    # A runner-driven lookup has no model-generated tool_call_id. Supply the
    # observation as user context, preserving all sampled first-turn tokens.
    messages = [*messages, first, {"role": "user", "content": observation}]
    final, result = await _generate(model, messages, identity, 1)
    if result["prompt_tokens"] <= prefix:
        raise RuntimeError("PDT continuation omitted its observation")
    finished = result["finish_reason"] == "stop"
    if not finished:
        print(
            f"UA_QWEN4_TRACE event=tool_truncated version={version} "
            f"prompt_tokens={result['prompt_tokens']} completion_tokens={result['completion_tokens']}",
            flush=True,
        )
    score = float(finished and final["content"].strip() == str(dividend % divisor))
    return dict(
        reward=score,
        accuracy=score,
        finished=finished,
        extra_info=dict(
            policy_version=version,
            prompt_tokens=usage["prompt_tokens"],
            first_tokens=usage["completion_tokens"],
            context_tokens=result["prompt_tokens"] - prefix,
            final_tokens=result["completion_tokens"],
        ),
    )


async def run_task(*, session, raw_prompt, tools_kwargs, model_name=None, api_key="EMPTY", **_):
    """Use the standard Gateway session without retrying an ambiguous generation."""
    from uni_agent.agents.react.model import OpenAICompatibleChatModel
    from uni_agent.tasks import TaskResult

    async with OpenAICompatibleChatModel(
        base_url=session.base_url, model_name=model_name, api_key=api_key, max_retries=0
    ) as model:
        return TaskResult(**await _episode(model, raw_prompt, tools_kwargs))


def verify_trajectory(trajectories, *, task_result):
    """Check the actual merged token stream before reward scoring or queue insertion."""
    if len(trajectories) != 1:
        raise RuntimeError("PDT requires exactly one trajectory for both model calls")
    (row,) = trajectories
    info = task_result.extra_info
    first, context, final = info["first_tokens"], info["context_tokens"], info["final_tokens"]
    mask = [1] * first + [0] * context + [1] * final
    if len(row.prompt_ids) != info["prompt_tokens"] or len(row.response_ids) != len(mask) or row.response_mask != mask:
        raise RuntimeError("PDT tool trajectory does not match the two model calls and observation")
    probs = row.response_logprobs
    if probs is None or len(probs) != len(mask) or not all(math.isfinite(p) for p in probs):
        raise RuntimeError("Missing or invalid PDT token logprobs")
    if any(probs[first : first + context]):
        raise RuntimeError("PDT observation must carry zero logprobs")
    expected_rows = len(row.prompt_ids) + len(mask) - 1
    if row.routed_experts is None or tuple(row.routed_experts.shape) != (expected_rows, 40, 8):
        raise RuntimeError("Missing or misaligned Qwen4 R3 routes")
    for key in ("min_global_steps", "max_global_steps"):
        if row.extra_fields.get(key) != info["policy_version"]:
            raise RuntimeError("PDT trajectory has missing or inconsistent weight versions")
    return [row]
