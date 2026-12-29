"""Opt-in, per-episode ReAct timing for PD calibration.

Read adjacent lines in the same file to pair a tool turn with its next
prompt. Only completed, successful tool turns with known usage are suitable.
No request, transcript, observation, exception or tool argument is persisted.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from time import monotonic_ns

logger = logging.getLogger(__name__)
_TOOL_STATUSES = ("ok", "format_error", "error", "timeout", "exception", "cancelled")
_TURN_STATUSES = {"completed", "finished", "max_steps", "token_limit", "timeout_limit", "exception", "cancelled"}


class _Turn:
    def __init__(self):
        self.prompt_tokens = None
        self.completion_tokens = None
        self.names: list[str] = []
        self.started: int | None = None
        self.elapsed_ns = 0
        self.tool_status: str | None = None
        self.status = "exception"

    def usage(self, prompt: int, completion: int) -> None:
        # The OpenAI adapter substitutes zeros for missing usage. An empty
        # completion with a real prompt is valid at the context limit.
        if type(prompt) is int and prompt > 0:
            self.prompt_tokens = prompt
            if type(completion) is int and completion >= 0:
                self.completion_tokens = completion

    def start_tool(self, name: str) -> None:
        self.names.append(name if isinstance(name, str) else "")
        self.started = monotonic_ns()

    def end_tool(self, status: str) -> None:
        if self.started is None:
            return
        self.elapsed_ns += monotonic_ns() - self.started
        self.started = None
        # Keep the most severe result if a later call succeeds.
        if status not in _TOOL_STATUSES:
            status = "error"
        if self.tool_status is None or _TOOL_STATUSES.index(status) > _TOOL_STATUSES.index(self.tool_status):
            self.tool_status = status

    def record(self) -> dict:
        tool = None
        if self.names:
            sequence = json.dumps(self.names, separators=(",", ":")).encode()
            tool = hashlib.sha256(sequence).hexdigest()[:16]
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tool": tool,
            "delay_s": self.elapsed_ns / 1e9,
            "tool_status": self.tool_status,
            "status": self.status if self.status in _TURN_STATUSES else "exception",
        }


current_turn: ContextVar[_Turn | None] = ContextVar("react_tool_pd_turn", default=None)


class ToolPDTrace:
    """A private JSONL file per run. Trace I/O must never break a rollout."""

    def __init__(self):
        self._stream = None
        directory = os.getenv("UA_TOOL_PD_TRACE_DIR")
        if not directory:
            return
        try:
            root = Path(directory)
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._stream = open(
                root / f"{uuid.uuid4().hex}.jsonl",
                "x",
                encoding="utf-8",
                opener=lambda path, flags: os.open(path, flags, 0o600),
            )
        except (OSError, ValueError):
            logger.warning("Could not open ReAct tool trace. Tracing disabled for this run.")

    @contextmanager
    def turn(self):
        if self._stream is None:
            yield None
            return
        turn = _Turn()
        token = current_turn.set(turn)
        try:
            yield turn
        except asyncio.CancelledError:
            turn.status = "cancelled"
            raise
        finally:
            current_turn.reset(token)
            if turn.started is not None:
                turn.end_tool(turn.status)
            try:
                self._stream.write(json.dumps(turn.record(), allow_nan=False) + "\n")
                self._stream.flush()
            except (OSError, ValueError):
                # A missing middle row would pair unrelated turns.
                self.close()
                logger.warning("Could not write ReAct tool trace. Tracing disabled for this run.")

    def close(self) -> None:
        if self._stream is not None:
            with suppress(OSError):
                self._stream.close()
            self._stream = None
