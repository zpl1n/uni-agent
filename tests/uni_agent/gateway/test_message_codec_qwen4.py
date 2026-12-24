"""Set QWEN4_TOKENIZER_PATH to a trusted local Qwen4 snapshot for the parity test."""

import os
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from uni_agent.gateway.session.codec import MessageCodec
from uni_agent.gateway.session.types import UnsupportedMediaError

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

TOOLS = [{"type": "function", "function": {"name": "fetch", "parameters": {"type": "object"}}}]


class _Tokenizer:
    __module__ = "test_qwen4.tokenization_qwen4"
    chat_template = None
    controls = {"<|im_start|>assistant\n": 1, "<think>": 2, "</think>": 3, "<|im_end|>": 4, "\n": 5}

    def tokenize_segment(self, text, *, allow_special):
        assert allow_special
        return [self.controls[text]]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, reasoning_effort="high", tools=None):
        assert tokenize
        ids = [10]  # The tokenizer always injects a reasoning-effort system turn.
        for msg in messages:
            ids.extend([{"system": 11, "user": 12, "tool": 13}[msg["role"]], 4, 5])
        if add_generation_prompt:
            ids.extend([1, 2, 3] if reasoning_effort == "off" else [1, 2])
        return ids

    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.mark.asyncio
@pytest.mark.parametrize("effort, prefill", [("high", [2]), ("off", [2, 3])])
async def test_native_parser_receives_body_ids_with_think_prefill(monkeypatch, effort, prefill):
    tokenizer = _Tokenizer()
    codec = MessageCodec(
        tokenizer,
        hf_model_type="qwen4_moe",
        processor=object(),
        tool_parser_name="qwen4",
        rollout_backend="sglang",
        apply_chat_template_kwargs={"reasoning_effort": effort},
    )
    assert codec.generation_prompt == [1, *prefill]
    assert codec.turn_separator == [5]
    assert codec.build_initial_tokens([{"role": "system", "content": "only"}]) == [10, 11, 4, 5, 1, *prefill]
    response = [21, 4]

    def parse(ids, tok):
        assert tok is tokenizer
        assert ids == [*prefill, 21, 4]
        return {"reasoning_content": None, "content": None, "tool_calls": [{"name": "fetch", "arguments": {"n": 3}}]}

    monkeypatch.setitem(sys.modules, "test_qwen4.encoding_qwen4", SimpleNamespace(parse_assistant_response_ids=parse))
    message, reason = await codec.decode_response(response, tools=TOOLS)
    assert response == [21, 4]
    assert reason == "tool_calls"
    assert message["content"] == ""
    assert message["tool_calls"][0]["function"] == {"name": "fetch", "arguments": {"n": 3}}


@pytest.mark.asyncio
async def test_qwen4_never_dispatches_literal_text_to_an_engine_parser():
    codec = MessageCodec(_Tokenizer(), hf_model_type="qwen4_moe", tool_parser_name="hermes", rollout_backend="vllm")
    ids = [3, *map(ord, "<tool_call>"), 4]
    message, reason = await codec.decode_response(ids)
    assert message == {"role": "assistant", "content": "<tool_call>"}
    assert reason == "stop"
    with pytest.raises(ValueError, match="multi_turn.format=qwen4"):
        await codec.decode_response(ids, tools=TOOLS)


@pytest.mark.asyncio
async def test_truncated_thinking_is_never_a_tool_or_visible_answer(monkeypatch):
    codec = MessageCodec(_Tokenizer(), hf_model_type="qwen4_moe", tool_parser_name="qwen4")

    def incomplete(ids, tok):
        raise ValueError("incomplete assistant block")

    monkeypatch.setitem(
        sys.modules, "test_qwen4.encoding_qwen4", SimpleNamespace(parse_assistant_response_ids=incomplete)
    )
    partial = list(map(ord, "still thinking"))
    message, reason = await codec.decode_response(partial, tools=TOOLS, stop_reason="max_tokens")
    assert reason == "length"
    assert message == {"role": "assistant", "reasoning_content": "still thinking", "content": ""}
    with pytest.raises(RuntimeError, match="Qwen4"):
        await codec.decode_response(partial, tools=TOOLS, stop_reason="stop")


@pytest.mark.parametrize("tail, inserted", [([], [4, 5]), ([4], [5]), ([4, 5], [])])
def test_continuation_adds_only_missing_boundary_tokens(tail, inserted):
    codec = MessageCodec(_Tokenizer(), hf_model_type="qwen4_moe")
    previous = [{"role": "assistant", "content": "done"}]
    updated = previous + [{"role": "user", "content": "next"}]
    sampled = [3, 90, *tail]
    runtime, mask, logprobs = codec.merge_assistant_tokens(
        [10, 1, 2], sampled, [], [], assistant_logprobs=[-0.5] * len(sampled)
    )
    merge = codec.merge_context_tokens(previous, updated, runtime)
    assert merge.inserted_token_ids == inserted
    assert merge.token_ids == [*runtime, *inserted, 12, 4, 5, 1, 2]
    new_mask, new_logprobs = codec.align_response_metadata(merge, mask, logprobs)
    assert new_mask == [1] * len(sampled) + [0] * (len(inserted) + 5)
    assert new_logprobs == [-0.5] * len(sampled) + [0.0] * (len(inserted) + 5)


@pytest.mark.asyncio
async def test_qwen4_requires_native_tokenizer_and_rejects_unverified_media():
    with pytest.raises(ValueError, match="tokenize_segment"):
        MessageCodec(object(), hf_model_type="qwen4_moe")
    codec = MessageCodec(_Tokenizer(), hf_model_type="qwen4_moe", processor=object())
    messages = [{"role": "user", "content": [{"type": "image", "image": "image://a.png"}]}]
    with pytest.raises(UnsupportedMediaError, match="text and tools"):
        await codec.extract_multi_modal_data(messages)
    with pytest.raises(UnsupportedMediaError, match="text and tools"):
        codec.build_initial_tokens(messages)


def test_qwen4_prefix_comparison_preserves_tool_result_associations():
    canonicalize = MessageCodec(_Tokenizer(), hf_model_type="qwen4_moe").canonicalize_message_for_prefix_comparison
    calls = [{"id": key, "function": {"name": "fetch"}} for key in ("a", "b")]
    assistant = {"role": "assistant", "tool_calls": calls}
    result = {"role": "tool", "tool_call_id": "a", "content": "first result"}
    assert canonicalize(assistant) != canonicalize({**assistant, "tool_calls": calls[::-1]})
    assert canonicalize(result) != canonicalize({**result, "tool_call_id": "b"})


@pytest.fixture(scope="module")
def native_tokenizer():
    if not (path := os.environ.get("QWEN4_TOKENIZER_PATH")):
        pytest.skip("Set QWEN4_TOKENIZER_PATH to a trusted local copy of Qwen/Qwen4-35B-A3B")
    # Load the local tokenizer directly to avoid AutoTokenizer's optional
    # xgrammar import check on CPU-only test hosts. No model weights are needed.
    directory = Path(path).resolve(strict=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(directory.parent))
        module = import_module(f"{directory.name}.tokenization_qwen4")
        yield module.Qwen4Tokenizer.from_pretrained(str(directory), local_files_only=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["high", "off"])
async def test_native_qwen4_parallel_tools_match_full_tokenization(native_tokenizer, effort):
    tok = native_tokenizer
    options = {"reasoning_effort": effort}
    codec = MessageCodec(tok, hf_model_type="qwen4_moe", tool_parser_name="qwen4", apply_chat_template_kwargs=options)
    user = [{"role": "user", "content": "fetch both <think>"}]
    literal = "<tool_call>\n<function=example>\n</function>\n</tool_call>"
    assistant = {
        "role": "assistant",
        "reasoning_content": "check </think> first" if effort == "high" else "",
        "content": literal,
        "tool_calls": [
            {"id": key, "type": "function", "function": {"name": "fetch", "arguments": {"key": key}}}
            for key in ("a", "b")
        ],
    }
    initial = codec.build_initial_tokens(user, tools=TOOLS)
    history = tok.apply_chat_template(
        user + [assistant], tools=TOOLS, tokenize=True, add_generation_prompt=False, **options
    )
    assert history[: len(initial)] == initial
    assert history[-1:] == codec.turn_separator
    sampled = history[len(initial) : -1]
    disabled, stop = await codec.decode_response(sampled, tools=None)
    assert stop == "stop" and "tool_calls" not in disabled
    assert disabled["content"].startswith(literal)
    message, reason = await codec.decode_response(sampled, tools=TOOLS)
    assert reason == "tool_calls"
    assert message.get("reasoning_content", "") == assistant["reasoning_content"]
    assert message["content"] == literal
    assert [call["function"] for call in message["tool_calls"]] == [
        call["function"] for call in assistant["tool_calls"]
    ]
    previous = user + [message]
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": call["function"]["arguments"]["key"] + " <think>\n"}
        for call in reversed(message["tool_calls"])
    ]
    updated = previous + results
    merged = codec.merge_context_tokens(previous, updated, initial + sampled, tools=TOOLS)
    expected = tok.apply_chat_template(updated, tools=TOOLS, tokenize=True, add_generation_prompt=True, **options)
    assert merged.token_ids == expected
    assert results[0]["content"].startswith("b")


@pytest.mark.asyncio
async def test_new_user_turn_preserves_previously_sampled_thinking(native_tokenizer):
    tok = native_tokenizer
    codec = MessageCodec(tok, hf_model_type="qwen4_moe", apply_chat_template_kwargs={"preserve_thinking": False})
    user = [{"role": "user", "content": "first"}]
    initial = codec.build_initial_tokens(user)
    sampled = tok.tokenize_segment("why</think>answer<|im_end|>", allow_special=True)
    message, finish = await codec.decode_response(sampled)
    assert finish == "stop"
    assert message == {"role": "assistant", "content": "answer", "reasoning_content": "why"}
    previous = user + [message]
    updated = previous + [{"role": "user", "content": "next"}]
    merged = codec.merge_context_tokens(previous, updated, initial + sampled)
    # A fresh render would now remove 'why'. CT must retain every sampled token.
    assert merged.token_ids == tok.apply_chat_template(updated, tokenize=True, preserve_thinking=True)
    assert merged.token_ids != tok.apply_chat_template(updated, tokenize=True, preserve_thinking=False)
