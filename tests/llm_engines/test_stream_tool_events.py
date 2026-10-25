# Copyright 2025-2026 NXP
#
# NXP Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

# Focused tests for the two fixes behind multi-tool-call streaming:
#   * the async token scanner ``aiter_stream_tool_events`` and the shared
#     ``build_tool_call`` helper (tool-call parsing fix, commit f8c0f99);
#   * the token-by-token streaming path in ``Llm.get_response_stream`` which
#     must stamp every delta with a constant choice index (0) while giving each
#     streamed tool call its own ascending ``index`` (streaming fix, 735d83a).
#
# The suite has no pytest-asyncio dependency, so the async paths are driven with
# ``asyncio.run`` over a small helper generator.

import asyncio
import json

import pytest

from src.eiq_aaf_connector.llm_engines.ToolParsers import (
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    NativeToolParser,
    aiter_stream_tool_events,
    build_tool_call,
    new_tool_call_id,
)


async def _aiter(tokens):
    """Turn a plain list of tokens into an async iterator of tokens."""
    for token in tokens:
        yield token


class TestBuildToolCall:
    """Directly exercise the shared single-call builder."""

    def test_dict_arguments_are_serialized(self):
        call = build_tool_call('{"name": "f", "arguments": {"x": 1}}', index=0)
        assert call.function.name == "f"
        assert json.loads(call.function.arguments) == {"x": 1}
        assert call.index == 0
        assert call.type == "function"
        assert call.id and call.id.startswith("call_")

    def test_pre_serialized_string_arguments_pass_through(self):
        # A model may hand back arguments already serialized as a string; it
        # must be preserved verbatim (not re-wrapped) so the client can parse it.
        call = build_tool_call('{"name": "f", "arguments": "raw-args"}', index=2)
        assert call.function.arguments == "raw-args"
        assert call.index == 2

    def test_missing_arguments_default_to_empty_object(self):
        call = build_tool_call('{"name": "f"}', index=0)
        assert json.loads(call.function.arguments) == {}

    def test_index_is_carried_through(self):
        call = build_tool_call('{"name": "f", "arguments": {}}', index=7)
        assert call.index == 7

    def test_invalid_json_raises(self):
        with pytest.raises((ValueError, KeyError, TypeError)):
            build_tool_call("this is not json", index=0)

    def test_missing_name_raises(self):
        with pytest.raises((KeyError, ValueError, TypeError)):
            build_tool_call('{"arguments": {}}', index=0)


class TestNewToolCallId:
    def test_prefix_and_uniqueness(self):
        a = new_tool_call_id()
        b = new_tool_call_id()
        assert a.startswith("call_")
        assert b.startswith("call_")
        assert a != b


class TestAiterStreamToolEvents:
    """Async counterpart of the pure scanner used by the live streaming path.

    Rules must match ``iter_stream_tool_events`` exactly, so these mirror the
    synchronous cases while feeding an async token generator.
    """

    START = "<tool_call>"
    END = "</tool_call>"

    def _run(self, tokens):
        async def collect():
            return [
                event
                async for event in aiter_stream_tool_events(
                    _aiter(tokens), self.START, self.END
                )
            ]

        return asyncio.run(collect())

    def test_plain_text_only(self):
        events = self._run(["Hello ", "world", "!"])
        assert all(kind == STREAM_TEXT for kind, _ in events)
        assert "".join(text for _, text in events) == "Hello world!"

    def test_single_tool_call(self):
        tokens = ['<tool_call>{"name": "a", "arguments": {}}', "</tool_call>"]
        events = self._run(tokens)
        assert events == [(STREAM_TOOL_CALL, '{"name": "a", "arguments": {}}')]

    def test_single_tool_call_split_char_by_char(self):
        text = '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        events = self._run(list(text))
        assert events == [(STREAM_TOOL_CALL, '{"name": "a", "arguments": {}}')]

    def test_two_tool_calls_both_survive(self):
        tokens = [
            '<tool_call>{"name": "first"}</tool_call>',
            "\n",
            '<tool_call>{"name": "second"}</tool_call>',
        ]
        events = self._run(tokens)
        payloads = [p for k, p in events if k == STREAM_TOOL_CALL]
        assert payloads == ['{"name": "first"}', '{"name": "second"}']

    def test_end_tag_glued_to_trailing_text(self):
        tokens = ['<tool_call>{"name": "a"}', "</tool_call>\n"]
        events = self._run(tokens)
        payloads = [p for k, p in events if k == STREAM_TOOL_CALL]
        text = "".join(p for k, p in events if k == STREAM_TEXT)
        assert payloads == ['{"name": "a"}']
        assert text == "\n"

    def test_unterminated_call_surfaces_as_text(self):
        tokens = ['<tool_call>{"name": "a"} and nothing closes']
        events = self._run(tokens)
        assert all(kind == STREAM_TEXT for kind, _ in events)
        joined = "".join(text for _, text in events)
        assert joined == '<tool_call>{"name": "a"} and nothing closes'


# The streaming assertions below import Llm, which pulls in the heavy inference
# stack (optimum-ara / torch / transformers). Skip cleanly if unavailable so the
# lightweight parser tests above still run in any environment.
_llm_module = pytest.importorskip(
    "src.eiq_aaf_connector.llm_engines.Llm",
    reason="Llm inference stack (optimum-ara/torch) not installed",
)
Llm = _llm_module.Llm


class _FakeLlm(Llm):
    """Minimal concrete Llm that skips model loading.

    Only the attributes/methods touched by ``get_response_stream`` are provided,
    so the streaming logic can be exercised without a real model or tokenizer.
    """

    def __init__(self, tokens):
        # Intentionally bypass the heavy base __init__ (no model/tokenizer).
        self._name = "fake-model"
        self.tool_parser = NativeToolParser()
        self._tokens = tokens

    def load_model(self):
        pass

    def chat_template_size(self) -> int:
        return 0

    def prepare_input(self, request):
        return ({}, None)

    async def response_generator(self, inputs, generation_config, tools_schema=None, timing=None):
        for token in self._tokens:
            yield token

    def _ara_generation_config_with_overrides(self, llm_params):
        return None

    def get_performance(self, *args, **kwargs):
        return None


def _collect_stream(tokens):
    llm = _FakeLlm(tokens)

    async def collect():
        return [
            chunk async for chunk in llm.get_response_stream(request=None, llm_params=None)
        ]

    raw_chunks = asyncio.run(collect())
    parsed = []
    for chunk in raw_chunks:
        assert chunk.startswith("data: ")
        parsed.append(json.loads(chunk[len("data: "):].strip()))
    return parsed


class TestStreamingChoiceIndexInvariant:
    """The token-streaming fix: constant choice index, per-call tool indices."""

    def test_two_calls_same_tool_keep_distinct_tool_indices(self):
        # Two calls to the SAME tool (the multi-file delegation case). Both must
        # survive with ascending per-call indices and distinct ids, while the
        # choice index stays 0 on every emitted delta.
        tokens = [
            '<tool_call>{"name": "describe", "arguments": {"file": "a.mp4"}}</tool_call>',
            '<tool_call>{"name": "describe", "arguments": {"file": "b.mp4"}}</tool_call>',
        ]
        chunks = _collect_stream(tokens)

        for chunk in chunks:
            for choice in chunk["choices"]:
                assert choice["index"] == 0

        tool_calls = []
        for chunk in chunks:
            for choice in chunk["choices"]:
                delta = choice.get("delta") or {}
                tool_calls.extend(delta.get("tool_calls") or [])

        assert [tc["index"] for tc in tool_calls] == [0, 1]
        assert tool_calls[0]["id"] != tool_calls[1]["id"]
        assert [tc["function"]["name"] for tc in tool_calls] == ["describe", "describe"]
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    def test_plain_text_stream_uses_choice_index_zero_and_stop(self):
        chunks = _collect_stream(["Hello ", "there", "!"])

        for chunk in chunks:
            for choice in chunk["choices"]:
                assert choice["index"] == 0

        text = "".join(
            (choice.get("delta") or {}).get("content") or ""
            for chunk in chunks
            for choice in chunk["choices"]
        )
        assert "Hello there!" in text
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
