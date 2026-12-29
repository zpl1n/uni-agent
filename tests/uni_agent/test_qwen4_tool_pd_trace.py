"""ReAct timing with fake model HTTP responses and in-process tool results."""

import asyncio
import json
import os
import re
from contextlib import asynccontextmanager

import pytest

from uni_agent.agents.base import ModelConfig
from uni_agent.agents.react import ReActAgent, ReActConfig, tool_pd_trace
from uni_agent.agents.react.agent import OpenAICompatibleChatModel
from uni_agent.tools import Toolbox, ToolResult

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]
ENV = "UA_TOOL_PD_TRACE_DIR"


def _reply(*tools, prompt=10, completion=3, finish="stop"):
    calls = [
        {"id": f"secret-id-{i}", "function": {"name": name, "arguments": "secret-argument"}}
        for i, name in enumerate(tools)
    ]
    message = {"content": "secret-message", "reasoning_content": "secret-reasoning", "tool_calls": calls}
    data = {"choices": [{"message": message, "finish_reason": finish}]}
    if prompt is not None:
        data["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion}
    return data


def _install(monkeypatch, replies, *, results=()):
    responses = iter(replies)
    outcomes = iter(results)

    async def complete(self, body):
        await asyncio.sleep(0)
        reply = next(responses)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    class FakeTools:
        def names(self):
            return ["shell"]

        def schemas(self):
            return []

        @asynccontextmanager
        async def entered(self, **kwargs):
            yield self

        async def call(self, name, args, *, timeout=None):
            await asyncio.sleep(0)
            if isinstance(args, dict):  # run's setup cd
                return ToolResult.from_text("ok")
            result = next(outcomes, "ok")
            if isinstance(result, BaseException):
                raise result
            return ToolResult.from_text("secret-result", status=result)

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", complete)
    monkeypatch.setattr(Toolbox, "from_specs", lambda specs, *, sandbox: FakeTools())


def _run(**kwargs):
    cfg = ReActConfig(model=ModelConfig(base_url="http://secret-endpoint"), tools=[], **kwargs)
    return ReActAgent(cfg).run(
        sandbox=None, messages=[{"role": "user", "content": "secret-query"}], workdir="/secret-directory"
    )


def _read(path):
    raw = path.read_text(encoding="utf-8")
    assert "secret" not in raw
    assert re.fullmatch(r"[0-9a-f]{32}\.jsonl", path.name)
    if os.name == "posix":
        assert not path.stat().st_mode & 0o077
    return [json.loads(line) for line in raw.splitlines()]


async def test_serial_delay_and_adjacent_usage(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path))
    clock = iter([0, 250_000_000, 1_000_000_000, 1_500_000_000])
    monkeypatch.setattr(tool_pd_trace, "monotonic_ns", lambda: next(clock))
    _install(monkeypatch, [_reply("secret-a", "secret-b"), _reply(prompt=24, completion=2)])
    result = await _run()
    assert result.finished and result.info["num_tool_calls"] == 2
    (path,) = tmp_path.glob("*.jsonl")
    first, last = _read(path)
    assert re.fullmatch("[0-9a-f]{16}", first.pop("tool"))
    assert first == dict(prompt_tokens=10, completion_tokens=3, delay_s=0.75, status="completed", tool_status="ok")
    assert last == dict(
        prompt_tokens=24, completion_tokens=2, tool=None, delay_s=0, status="finished", tool_status=None
    )


async def test_concurrent_runs_and_stable_sequence(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path))
    _install(monkeypatch, [_reply("secret-a", "submit"), _reply("secret-a", "submit"), _reply("submit", "secret-a")])
    results = await asyncio.gather(_run(), _run(), _run())
    assert all(result.finished for result in results)
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 3
    rows = [_read(path) for path in files]
    assert all(len(row) == 1 and row[0]["status"] == "finished" and row[0]["tool_status"] == "ok" for row in rows)
    assert len({row[0]["tool"] for row in rows}) == 2


@pytest.mark.parametrize(
    ("reply", "results", "status", "tool_status"),
    [
        (_reply("secret-a", "secret-b"), ["timeout"], "timeout_limit", "timeout"),
        (_reply("secret-a", "secret-b"), ["error", "ok"], "max_steps", "error"),
        (_reply("secret-a"), ["format_error"], "max_steps", "format_error"),
        (_reply("secret-a"), [ValueError("secret-error")], "exception", "exception"),
        (_reply("secret-a", finish="length", completion=0), [], "token_limit", None),
        (RuntimeError("secret-failure"), [], "exception", None),
    ],
)
async def test_terminal_status(monkeypatch, tmp_path, reply, results, status, tool_status):
    monkeypatch.setenv(ENV, str(tmp_path))
    _install(monkeypatch, [reply], results=results)
    result = await _run(max_steps=1, timeout_budget=0)
    assert not result.finished
    (row,) = _read(next(tmp_path.glob("*.jsonl")))
    assert (row["status"], row["tool_status"]) == (status, tool_status)
    assert (row["tool"] is None) == (tool_status is None)
    if isinstance(reply, BaseException):
        assert row["prompt_tokens"] is row["completion_tokens"] is None
    if status == "token_limit":
        assert row["completion_tokens"] == 0
    if status == "timeout_limit":
        assert result.info["num_tool_calls"] == 1


async def test_missing_usage_and_cancelled_tool(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path))
    _install(monkeypatch, [_reply("secret-a", prompt=None)], results=[asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await _run()
    (row,) = _read(next(tmp_path.glob("*.jsonl")))
    assert row["status"] == row["tool_status"] == "cancelled"
    assert row["prompt_tokens"] is row["completion_tokens"] is None
    assert tool_pd_trace.current_turn.get() is None


async def test_disabled_or_unwritable_trace_does_not_change_result(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    _install(monkeypatch, [_reply("submit"), _reply("submit")])
    baseline = await _run()
    assert baseline.finished and not list(tmp_path.iterdir())
    invalid = tmp_path / "file"
    invalid.touch()
    monkeypatch.setenv(ENV, str(invalid))
    actual = await _run()
    assert actual == baseline
