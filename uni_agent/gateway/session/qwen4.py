"""Gateway support for the original Qwen4 Python chat protocol (text and tools)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from uni_agent.gateway.session.types import UnsupportedMediaError
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder, MergeResult


class Qwen4ContinuousTokenBuilder(ContinuousTokenBuilder):
    """Keep Qwen4's data/control token boundaries intact throughout a rollout.

    The reference tokenizer has no Jinja chat_template. Even with an attached
    processor the text path must use apply_chat_template(tokenize=True) directly.
    See https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md
    """

    def __init__(self, tokenizer: Any, *, chat_template_kwargs: dict[str, Any]):
        super().__init__(tokenizer, chat_template_kwargs=chat_template_kwargs)
        if not callable(getattr(tokenizer, "tokenize_segment", None)):
            raise ValueError("qwen4_moe requires the original Qwen4 tokenizer with tokenize_segment")

        self.generation_prompt = self.render_delta_token_id([], [], add_generation_prompt=True)
        header = tokenizer.tokenize_segment("<|im_start|>assistant\n", allow_special=True)
        self._think_prefix = self.generation_prompt[len(header) :]
        (think,) = tokenizer.tokenize_segment("<think>", allow_special=True)
        (self._think_end,) = tokenizer.tokenize_segment("</think>", allow_special=True)
        if self.generation_prompt not in ([*header, think], [*header, think, self._think_end]):
            raise ValueError("Unexpected Qwen4 generation prompt")
        (self._im_end,) = tokenizer.tokenize_segment("<|im_end|>", allow_special=True)
        self.turn_separator = tokenizer.tokenize_segment("\n", allow_special=True)

    def _render_tokens(self, messages, *, add_generation_prompt, tools=None) -> list[int]:
        if any(
            isinstance(part, dict)
            and part.get("type") in {"image", "image_url", "video", "video_url", "audio", "audio_url"}
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        ):
            raise UnsupportedMediaError("Qwen4 Gateway currently supports text and tools only")
        return normalize_token_ids(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                **self.chat_template_kwargs,
            )
        )

    def tokenize_context_incremental_messages(self, previous_messages, updated_messages, *, tools=None) -> list[int]:
        self._assert_append_only(previous_messages, updated_messages)
        appended = updated_messages[len(previous_messages) :]
        if not appended:
            return []
        if appended[-1].get("role") == "assistant":
            raise ValueError("Continuous Token context incremental messages cannot end with assistant")

        # The encoder sorts parallel results by the previous assistant's call
        # IDs. Give it that ordering without replaying generated argument text
        # or reasoning. Tool schemas belong only in the initial system turn.
        anchor = []
        if any(message.get("role") == "tool" for message in appended):
            last = next((m for m in reversed(previous_messages) if m["role"] == "assistant"), {})
            if calls := last.get("tool_calls"):
                order = [{"id": call.get("id"), "name": call.get("function", call).get("name", "")} for call in calls]
                anchor = [{"role": "assistant", "tool_calls": order}]
        return self.render_delta_token_id(anchor, appended, add_generation_prompt=True)

    def _merge_context_token_ids(self, runtime_token_ids, appended_token_ids, **kwargs) -> MergeResult:
        # Backends can include or omit the stop token. Insert only missing
        # delimiters as context so sampled IDs and their logprobs remain intact.
        boundary = [self._im_end, *self.turn_separator]
        inserted = []
        if appended_token_ids and runtime_token_ids and runtime_token_ids[-len(boundary) :] != boundary:
            inserted = self.turn_separator if runtime_token_ids[-1] == self._im_end else boundary
        return MergeResult(
            token_ids=runtime_token_ids + inserted + appended_token_ids,
            appended_token_count=len(appended_token_ids),
            inserted_token_ids=list(inserted),
        )

    def parse_response(self, response_ids: list[int], *, parse_tools: bool, truncated: bool) -> dict[str, Any]:
        # The official parser expects the prefilled think tokens, without the
        # assistant role header. Load the exact encoder bundled with this tokenizer.
        body = self._think_prefix + response_ids
        if parse_tools:
            package = type(self.tokenizer).__module__.rpartition(".")[0]
            encoder = import_module(".encoding_qwen4", package)
            try:
                return encoder.parse_assistant_response_ids(body, self.tokenizer)
            except ValueError as exc:
                if not truncated:
                    raise RuntimeError("Qwen4 token-ID response parsing failed") from exc

        # With tools disabled or an incomplete generation, return visible text
        # without dispatching partial calls. Only actual control IDs delimit it.
        if self._im_end in body:
            body = body[: body.index(self._im_end)]
        end = body.index(self._think_end) if self._think_end in body else len(body)
        return {
            "reasoning_content": self.tokenizer.decode(body[1:end]),
            "content": self.tokenizer.decode(body[end + 1 :]),
            "tool_calls": [],
        }
