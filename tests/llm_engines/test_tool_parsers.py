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

import json
import logging

import pytest

from src.eiq_aaf_connector.llm_engines.ToolParsers import (
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    NativeToolParser,
    NonNativeParser,
    ToolParser,
    ToolParserFactory,
    iter_stream_tool_events,
)

from src.eiq_aaf_connector.models.models import (
    ChatMessage,
    ChatRequest,
)
from tests.common.test_setup import TEST_TOOL


# Mock classes for testing
class MockChatRequest(ChatRequest):
    def __init__(self, messages=None, tools=None):
        super().__init__(
            model="test_model",
            messages=messages or [ChatMessage(role="user", content="Test message")],
            tools=tools or [],
        )


class TestNonNativeParser:
    def setup_method(self):
        self.parser = NonNativeParser()

    def test_parse_request_with_tools(self):
        """Test parsing request with tools adds system prompt"""
        mock_message = ChatMessage(role="system", content="Original content")

        request = MockChatRequest(messages=[mock_message], tools=[TEST_TOOL])

        result = self.parser.parse_request(request)

        assert isinstance(result.messages[0].content, str)
        assert NonNativeParser.SYS_PROMPT_ADDON in result.messages[0].content
        assert "Original content" in result.messages[0].content
        assert result.tools == []

    def test_parse_request_without_tools(self):
        """Test parsing request without tools doesn't modify content"""
        mock_message = ChatMessage(role="user", content="Original content")

        request = MockChatRequest(messages=[mock_message], tools=[])
        original_content = mock_message.content

        result = self.parser.parse_request(request)

        assert mock_message.content == original_content
        assert result == request

    def test_parse_response_valid_json(self):
        """Test parsing valid JSON tool call response"""
        response = '{"name": "test_function", "arguments": {"param": "value"}}'

        result = self.parser.parse_response(response)

        assert result.role == "assistant"
        assert result.content == ""
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        call = result.tool_calls[0]
        assert call.function.name == "test_function"
        assert json.loads(call.function.arguments) == {"param": "value"}
        # The call is stamped with an OpenAI-style id, a type and an index.
        assert call.id and call.id.startswith("call_")
        assert call.type == "function"
        assert call.index == 0

    def test_parse_response_invalid_json(self, caplog):
        """Test parsing invalid JSON falls back to chat response"""
        response = "This is not JSON"

        caplog.set_level(logging.DEBUG)

        result = self.parser.parse_response(response)

        assert result.role == "assistant"
        assert result.content == response
        assert result.tool_calls is None
        assert "Didn't find tool call. Falling back to chat response" in caplog.text

    def test_parse_response_json_with_backslashes(self):
        """Test parsing JSON with backslashes"""
        response = '{\\"name\\": \\"test_function\\", \\"arguments\\": {\\"param\\": \\"value\\"}}'

        result = self.parser.parse_response(response)

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        call = result.tool_calls[0]
        assert call.function.name == "test_function"
        assert json.loads(call.function.arguments) == {"param": "value"}


class TestNativeToolParser:
    def setup_method(self):
        self.parser = NativeToolParser()

    def test_parse_request_unchanged(self):
        """Test that native parser doesn't modify request"""
        request = MockChatRequest()
        result = self.parser.parse_request(request)
        assert result == request

    def test_parse_response_with_tool_tags(self):
        """Test parsing response with a single tool call tag"""
        response = 'Some text <tool_call>{"name": "test", "arguments": {}}</tool_call> more text'

        result = self.parser.parse_response(response)

        assert result.content == ""
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "test"
        assert result.tool_calls[0].index == 0

    def test_parse_response_without_tool_tags(self):
        """Test parsing response without tool call tags falls back to text"""
        response = "Regular response without tool calls"

        result = self.parser.parse_response(response)

        assert result.content == response
        assert result.tool_calls is None

    def test_parse_response_multiline_tool_call(self):
        """Test parsing multiline tool call"""
        response = """Text before
        <tool_call>
        {
            "name": "test_function",
            "arguments": {
                "param1": "value1",
                "param2": "value2"
            }
        }
        </tool_call>
        Text after"""

        result = self.parser.parse_response(response)

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        call = result.tool_calls[0]
        assert call.function.name == "test_function"
        assert json.loads(call.function.arguments) == {
            "param1": "value1",
            "param2": "value2",
        }

    def test_tool_tags_configuration(self):
        """Test that tool tags are properly configured"""
        assert self.parser.tool_start_tag == "<tool_call>"
        assert self.parser.tool_end_tag == "</tool_call>"

    def test_parse_response_multiple_tool_calls(self):
        """Multiple tool call tags must ALL be parsed (regression: was first-only).

        The model can request several tools in one message. Every
        <tool_call>...</tool_call> block must become its own tool call, each with
        a distinct id and an ascending index so streaming clients can reassemble
        them.
        """
        response = (
            '<tool_call>{"name": "first", "arguments": {"a": 1}}</tool_call>'
            " some text "
            '<tool_call>{"name": "second", "arguments": {"b": 2}}</tool_call>'
        )

        result = self.parser.parse_response(response)

        assert result.content == ""
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 2

        first, second = result.tool_calls
        assert first.function.name == "first"
        assert json.loads(first.function.arguments) == {"a": 1}
        assert first.index == 0
        assert second.function.name == "second"
        assert json.loads(second.function.arguments) == {"b": 2}
        assert second.index == 1

        # Ids are present and distinct so clients can address each call.
        assert first.id and second.id
        assert first.id != second.id

    def test_parse_response_multiple_same_tool(self):
        """Two calls to the SAME tool must both survive as distinct calls."""
        response = (
            '<tool_call>{"name": "todo_get_items", "arguments": {"list": "A"}}</tool_call>'
            '<tool_call>{"name": "todo_get_items", "arguments": {"list": "A"}}</tool_call>'
        )

        result = self.parser.parse_response(response)

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 2
        assert [c.index for c in result.tool_calls] == [0, 1]
        assert result.tool_calls[0].id != result.tool_calls[1].id

    def test_parse_response_multiple_calls_one_malformed(self):
        """A malformed block is skipped; the valid ones still parse."""
        response = (
            '<tool_call>{"name": "good", "arguments": {}}</tool_call>'
            '<tool_call>{not valid json}</tool_call>'
            '<tool_call>{"name": "also_good", "arguments": {}}</tool_call>'
        )

        result = self.parser.parse_response(response)

        assert result.tool_calls is not None
        assert [c.function.name for c in result.tool_calls] == ["good", "also_good"]
        # Indices are contiguous over the calls that actually parsed.
        assert [c.index for c in result.tool_calls] == [0, 1]

    def test_parse_response_no_closing_tag(self):
        """A start tag without a closing tag is not a tool call."""
        response = 'Text <tool_call>{"name": "test"} no closing tag'

        result = self.parser.parse_response(response)

        assert result.content == response
        assert result.tool_calls is None


class TestToolParserFactory:
    def setup_method(self):
        self.factory = ToolParserFactory()

    def test_create_non_native_parser(self):
        """Test creating non-native parser"""
        parser = self.factory.create("non-native")
        assert isinstance(parser, NonNativeParser)

    def test_create_native_parser(self):
        """Test creating native parser"""
        parser = self.factory.create("native")
        assert isinstance(parser, NativeToolParser)

    def test_create_invalid_type(self):
        """Test creating parser with invalid type returns None"""
        parser = self.factory.create("invalid")
        assert parser is None

    def test_create_empty_string(self):
        """Test creating parser with empty string returns None"""
        parser = self.factory.create("")
        assert parser is None

    def test_create_none_type(self):
        """Test creating parser with None type returns None"""
        parser = self.factory.create(None)  # type: ignore
        assert parser is None


class TestToolParserAbstractBase:
    def test_tool_parser_is_abstract(self):
        """Test that ToolParser cannot be instantiated directly"""
        with pytest.raises(TypeError):
            ToolParser()  # type: ignore

    def test_parse_request_is_abstract(self):
        """Test that parse_request is abstract method"""
        assert hasattr(ToolParser, "parse_request")
        assert getattr(ToolParser.parse_request, "__isabstractmethod__", False)

    def test_base_parse_response_valid_json(self):
        """Test base class parse_response with valid JSON produces one tool call"""
        parser = NonNativeParser()

        response = '{"name": "test_func", "arguments": {"key": "value"}}'

        result = ToolParser.parse_response(parser, response)

        assert result.content == ""
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        call = result.tool_calls[0]
        assert call.function.name == "test_func"
        assert json.loads(call.function.arguments) == {"key": "value"}
        assert call.index == 0

    def test_base_parse_response_invalid_json(self, caplog):
        """Test base class parse_response with invalid JSON"""
        parser = NonNativeParser()

        response = "Invalid JSON response"

        caplog.set_level(logging.DEBUG)

        result = ToolParser.parse_response(parser, response)

        assert result.role == "assistant"
        assert result.content == response
        assert result.tool_calls is None


class TestBuildToolCalls:
    """Directly exercise the shared multi-call builder on the base parser."""

    def setup_method(self):
        self.parser = NonNativeParser()

    def test_build_multiple(self):
        payloads = [
            '{"name": "a", "arguments": {"x": 1}}',
            '{"name": "b", "arguments": {"y": 2}}',
        ]
        result = self.parser.build_tool_calls(payloads, fallback_text="fallback")
        assert result.content == ""
        assert [c.function.name for c in result.tool_calls] == ["a", "b"]
        assert [c.index for c in result.tool_calls] == [0, 1]

    def test_build_all_malformed_falls_back(self):
        payloads = ["not json", "{also bad}"]
        result = self.parser.build_tool_calls(payloads, fallback_text="fallback")
        assert result.content == "fallback"
        assert result.tool_calls is None


class TestEdgeCases:
    def test_non_native_parser_sys_prompt_content(self):
        """Test that system prompt addon contains expected instructions"""
        addon = NonNativeParser.SYS_PROMPT_ADDON

        assert "expert in composing functions" in addon
        assert "function calls in your response" in addon
        assert '{"name": "function_name"' in addon
        assert "tool:" in addon
        assert "status" in addon

    def test_parse_response_empty_string(self):
        """Test parsing empty string response falls back to empty chat content"""
        parser = NonNativeParser()

        result = parser.parse_response("")

        assert result.role == "assistant"
        assert result.content == ""
        assert result.tool_calls is None

    def test_parse_response_malformed_json(self):
        """Test parsing malformed JSON falls back to chat response"""
        parser = NonNativeParser()

        response = '{"name": "test", "arguments": {'

        result = parser.parse_response(response)

        assert result.role == "assistant"
        assert result.content == response
        assert result.tool_calls is None


class TestIterStreamToolEvents:
    """The pure streaming scanner behind the connector's token-by-token path.

    These tests feed token sequences (as a real streamer would, split at
    arbitrary boundaries) and assert the interleaved text / tool-call events.
    """

    START = "<tool_call>"
    END = "</tool_call>"

    def _run(self, tokens):
        return list(iter_stream_tool_events(tokens, self.START, self.END))

    def test_plain_text_only(self):
        events = self._run(["Hello ", "world", "!"])
        assert all(kind == STREAM_TEXT for kind, _ in events)
        assert "".join(text for _, text in events) == "Hello world!"

    def test_single_tool_call(self):
        tokens = ['<tool_call>{"name": "a", "arguments": {}}', "</tool_call>"]
        events = self._run(tokens)
        assert events == [(STREAM_TOOL_CALL, '{"name": "a", "arguments": {}}')]

    def test_single_tool_call_split_across_tokens(self):
        # Every character as its own token: exercises partial-tag buffering.
        text = '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        events = self._run(list(text))
        assert events == [(STREAM_TOOL_CALL, '{"name": "a", "arguments": {}}')]

    def test_two_tool_calls(self):
        """The old state machine dropped the second call; this must keep both."""
        tokens = [
            '<tool_call>{"name": "first"}</tool_call>',
            "\n",
            '<tool_call>{"name": "second"}</tool_call>',
        ]
        events = self._run(tokens)
        tool_payloads = [p for k, p in events if k == STREAM_TOOL_CALL]
        assert tool_payloads == ['{"name": "first"}', '{"name": "second"}']

    def test_end_tag_glued_to_newline(self):
        """A token gluing the end tag to trailing text must still be detected.

        This is the exact failure that leaked raw <tool_call> XML into the
        answer before the fix (endswith('</tool_call>') was False).
        """
        tokens = ['<tool_call>{"name": "a"}', "</tool_call>\n"]
        events = self._run(tokens)
        tool_payloads = [p for k, p in events if k == STREAM_TOOL_CALL]
        text = "".join(p for k, p in events if k == STREAM_TEXT)
        assert tool_payloads == ['{"name": "a"}']
        assert text == "\n"

    def test_text_then_tool_then_text(self):
        tokens = [
            "Sure, let me check. ",
            '<tool_call>{"name": "a"}</tool_call>',
            " Done.",
        ]
        events = self._run(tokens)
        assert events[0] == (STREAM_TEXT, "Sure, let me check. ")
        assert (STREAM_TOOL_CALL, '{"name": "a"}') in events
        assert events[-1] == (STREAM_TEXT, " Done.")

    def test_unterminated_tool_call_surfaces_as_text(self):
        """A start tag with no end tag must not vanish; it is emitted as text."""
        tokens = ['<tool_call>{"name": "a"} and then nothing closes']
        events = self._run(tokens)
        assert all(kind == STREAM_TEXT for kind, _ in events)
        joined = "".join(text for _, text in events)
        assert joined == '<tool_call>{"name": "a"} and then nothing closes'

