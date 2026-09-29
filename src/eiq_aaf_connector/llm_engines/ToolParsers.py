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
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Iterable, Iterator, override

from fastapi import HTTPException

from ..config.LoggerConfig import get_logger
from ..models.models import (
    ChatMessage,
    ChatMessageFunction,
    ChatMessageToolCall,
    ChatRequest,
)

logger = get_logger(__name__)

# Event kinds yielded by ``iter_stream_tool_events`` while scanning a streamed
# token sequence. A TEXT event carries a piece of ordinary answer content; a
# TOOL_CALL event carries the raw JSON payload found between the tool-call tags.
STREAM_TEXT = "text"
STREAM_TOOL_CALL = "tool_call"


@dataclass(frozen=True, slots=True)
class TagPair:
    """The start / end tags that delimit a tool call in the token stream.

    Fixed for the lifetime of a scan (model-dependent, e.g. ``<tool_call>`` /
    ``</tool_call>``), so it is passed as one value rather than two loose args.
    """

    start: str
    end: str


@dataclass(frozen=True, slots=True)
class ScanState:
    """Scanner state carried across tokens.

    ``buffer`` is the accumulated, not-yet-emitted text (a tag may be split
    across tokens); ``in_tool`` records whether we are currently between a
    start and end tag. Frozen: each pass produces a fresh state rather than
    mutating the previous one.
    """

    buffer: str = ""
    in_tool: bool = False


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Result of one ``_scan_buffer`` pass over the streaming buffer.

    ``events`` holds the ``(kind, text)`` tuples produced during the pass;
    ``state`` is the updated scanner state to feed into the next call.
    """

    events: list[tuple[str, str]]
    state: ScanState


def new_tool_call_id() -> str:
    """Return a fresh OpenAI-style tool-call id (e.g. ``call_ab12...``)."""
    return f"call_{uuid.uuid4().hex}"


def _partial_tag_suffix_len(buffer: str, tag: str) -> int:
    """Length of the longest suffix of ``buffer`` that is a prefix of ``tag``.

    Used while streaming so we never flush text that might turn out to be the
    beginning of a tool-call tag split across tokens. For example, with
    tag ``<tool_call>`` and buffer ``"hi <tool"``, this returns 5 so ``"<tool"``
    is held back until the next token confirms or denies a real tag.

    Any suffix of ``buffer`` that is a prefix of ``tag`` must begin with
    ``tag[0]``, and can be at most ``len(tag) - 1`` chars long (a full tag is
    matched by the caller's ``find`` instead). So we only look for ``tag[0]``
    within that trailing window and test each candidate, rather than probing
    every possible length. For the common pure-text token this collapses to a
    single ``str.find`` that returns -1 (``tag[0]`` is ``<``, rare in prose),
    which is much cheaper than the previous length-by-length scan.
    """
    if not tag:
        return 0
    # Earliest position a partial tag could start: only the last len(tag)-1
    # characters can hold a proper (non-full) prefix of the tag.
    start = max(0, len(buffer) - (len(tag) - 1))
    i = buffer.find(tag[0], start)
    while i != -1:
        # The leftmost candidate yields the longest suffix, so return on the
        # first full prefix match.
        if tag.startswith(buffer[i:]):
            return len(buffer) - i
        i = buffer.find(tag[0], i + 1)
    return 0


def _scan_buffer(state: ScanState, tags: TagPair) -> ScanResult:
    """Advance the tool-event scanner over ``state.buffer`` by one pass.

    Pure function: given the current scanner ``state`` (the accumulated buffer
    and whether we are currently inside a tool call) and the ``tags`` that
    delimit a call, it consumes as much of the buffer as it can and returns a
    ``ScanResult`` bundling the ``(kind, text)`` events produced during this
    pass with the updated ``ScanState`` to feed into the next token. No yielding
    and no side effects, so both the sync and async drivers can share it and it
    can be unit tested directly.
    """
    # Unpack the frozen state into locals; the loop mutates these and a fresh
    # ScanState is constructed for the result.
    buffer = state.buffer
    in_tool = state.in_tool
    events: list[tuple[str, str]] = []
    progressed = True
    while progressed:
        progressed = False
        if not in_tool:
            idx = buffer.find(tags.start)
            if idx != -1:
                before = buffer[:idx]
                if before:
                    events.append((STREAM_TEXT, before))
                buffer = buffer[idx + len(tags.start):]
                in_tool = True
                progressed = True
            else:
                # Flush everything that cannot be the start of a tag; hold
                # back only a possible partial tag at the buffer's tail.
                hold = _partial_tag_suffix_len(buffer, tags.start)
                if hold < len(buffer):
                    events.append((STREAM_TEXT, buffer[: len(buffer) - hold]))
                    buffer = buffer[len(buffer) - hold:]
        else:
            idx = buffer.find(tags.end)
            if idx != -1:
                events.append((STREAM_TOOL_CALL, buffer[:idx]))
                buffer = buffer[idx + len(tags.end):]
                in_tool = False
                progressed = True
            # else: keep buffering until the end tag arrives.
    return ScanResult(events=events, state=ScanState(buffer=buffer, in_tool=in_tool))


def _flush_buffer(state: ScanState, tags: TagPair) -> list[tuple[str, str]]:
    """Emit any residual buffer once the token stream is exhausted.

    Pure function mirroring the trailing flush of the scanner: unterminated
    trailing content (a start tag with no matching end tag) is emitted as text,
    including the start tag, so nothing is silently dropped.
    """
    if state.buffer:
        # Re-attach the start tag for an unterminated call so a truncated tool
        # call surfaces as visible text rather than vanishing.
        text = (tags.start + state.buffer) if state.in_tool else state.buffer
        return [(STREAM_TEXT, text)]
    return []


def iter_stream_tool_events(
    tokens: Iterable[str], start_tag: str, end_tag: str
) -> Iterator[tuple[str, str]]:
    """Scan a stream of decoded tokens into text and tool-call events.

    Yields ``(STREAM_TEXT, text)`` for content outside tool-call tags and
    ``(STREAM_TOOL_CALL, payload)`` for the raw JSON between each
    ``start_tag`` ... ``end_tag`` pair. This is a pure function over a token
    iterator (no model dependency) so the streaming tool-call logic can be unit
    tested directly.

    It is robust to the two ways the old state machine failed:
      * multiple tool calls in one message - every start/end pair is emitted,
        not just the first (the scanner returns to text mode after each end);
      * tags glued to surrounding text within a single token (e.g. a token
        ``"</tool_call>\\n"``) - detection scans the accumulated buffer for the
        tag anywhere, rather than requiring the buffer to start/end with it.

    Unterminated trailing content (a start tag with no matching end tag) is
    emitted as text, including the start tag, so nothing is silently dropped.

    The actual scanning lives in the pure ``_scan_buffer`` / ``_flush_buffer``
    helpers; this function is only the synchronous driver loop.
    """
    tags = TagPair(start=start_tag, end=end_tag)
    state = ScanState()

    for token in tokens:
        result = _scan_buffer(ScanState(state.buffer + token, state.in_tool), tags)
        yield from result.events
        state = result.state

    yield from _flush_buffer(state, tags)


async def aiter_stream_tool_events(
    tokens: AsyncIterable[str], start_tag: str, end_tag: str
) -> AsyncIterator[tuple[str, str]]:
    """Async counterpart of ``iter_stream_tool_events``.

    The model streamer is an async token generator, so this consumes it with
    ``async for`` and yields the same interleaved text / tool-call events using
    the identical scanning rules. It shares the pure ``_scan_buffer`` /
    ``_flush_buffer`` helpers with the synchronous version so both stay in
    lock-step; only the driver loop differs.
    """
    tags = TagPair(start=start_tag, end=end_tag)
    state = ScanState()

    async for token in tokens:
        result = _scan_buffer(ScanState(state.buffer + token, state.in_tool), tags)
        # NOTE: `yield from` is not permitted inside an async generator, so the
        # events are re-yielded one by one here (unlike the sync driver).
        for event in result.events:
            yield event
        state = result.state

    for event in _flush_buffer(state, tags):
        yield event


def build_tool_call(payload_json: str, index: int) -> ChatMessageToolCall:
    """Build one OpenAI-shaped tool call from a single JSON object string.

    ``payload_json`` is the JSON for a single call, i.e.
    ``{"name": ..., "arguments": {...}}``. The returned call carries a distinct
    ``id`` and its ordinal ``index`` so that streaming clients (which reassemble
    multiple tool calls by ``index``) and non-streaming clients alike can tell
    the calls apart. Raises ``ValueError``/``KeyError``/``TypeError`` when the
    string is not a valid tool-call object, so callers can fall back to treating
    the text as a plain chat response.
    """
    model_tool_call = json.loads(payload_json.replace("\\", ""))
    raw_args = model_tool_call.get("arguments", {})
    # Arguments may be a pre-serialized JSON string (model-dependent)
    if isinstance(raw_args, str):
        arguments_str = raw_args
    else:
        arguments_str = json.dumps(raw_args)
    return ChatMessageToolCall(
        id=new_tool_call_id(),
        index=index,
        function=ChatMessageFunction(
            name=model_tool_call["name"],
            arguments=arguments_str,
        ),
    )


class ToolParser(ABC):
    @abstractmethod
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        pass

    def parse_response(self, response: str) -> ChatMessage:
        """Parse a single tool-call JSON object (or fall back to chat text).

        The base parser handles the one-call case (the non-native format emits a
        bare JSON object). Parsers that can carry several calls in one message
        (see NativeToolParser) collect the individual JSON objects themselves
        and call ``build_tool_calls``.
        """
        try:
            tool_call = build_tool_call(response, index=0)
            parsed_response = ChatMessage(role="assistant", content="", tool_calls=[tool_call])
        except (ValueError, KeyError, TypeError) as e:
            logger.debug("Didn't find tool call. Falling back to chat response")
            logger.debug(e)
            parsed_response = ChatMessage(role="assistant", content=response)

        logger.debug("Response after tool parser: " + response)

        return parsed_response

    def build_tool_calls(self, payloads: list[str], fallback_text: str) -> ChatMessage:
        """Build a ChatMessage carrying one tool call per JSON object string.

        Every entry in ``payloads`` is parsed into its own tool call with a
        distinct id and ordinal index. If none parse, ``fallback_text`` is
        returned as a plain chat response so a malformed block is never lost.
        """
        tool_calls = []
        for payload in payloads:
            try:
                tool_calls.append(build_tool_call(payload, index=len(tool_calls)))
            except (ValueError, KeyError, TypeError) as e:
                logger.debug("Skipping malformed tool call payload")
                logger.debug(e)

        if not tool_calls:
            logger.debug("No valid tool calls parsed. Falling back to chat response")
            return ChatMessage(role="assistant", content=fallback_text)

        return ChatMessage(role="assistant", content="", tool_calls=tool_calls)


class NonNativeParser(ToolParser):
    SYS_PROMPT_ADDON = """\nYou are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.
You should only return the function calls in your response, if you decide to respond with a function call.

If you decide to invoke any of the function(s), you MUST put it in the format of {"name": "function_name", "arguments": {"argument1_name": "argument1_value", "argument2_name":"argument2_value"...}}
You SHOULD NOT include any other text in the response.

If you decide a tool call is not needed for the task, respond to the user query in plain language.

At each turn, you should try your best to complete the tasks requested by the user within the current turn.
You will receive the result of a tool call via your message from the user in the current turn, in the following format:

In case of an error, you will see something like:
tool: {"status": "error", "error_message": "ERROR_MESSAGE"}

In case of success, you will see something like:
tool: {"status": "success", "result": "FUNCTION_OUTPUT"}

Analyze the tool result and present it to the user in a user friendly way, in order to help solve their task.
Here is a list of functions in JSON format that you can invoke.
"""

    @override
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        if request.tools:
            if not request.messages[0].content:
                request.messages[0].content = ""

            if request.messages[0].role != "system":
                system_message = ChatMessage(role="system", content="")
                request.messages.insert(0, system_message)
                request.messages[0].content = ""

            if not isinstance(request.messages[0].content, str):
                raise HTTPException(
                    status_code=400,
                    detail="System message content must be a string, not a list of ContentPart objects",
                )

            request.messages[0].content += (
                self.SYS_PROMPT_ADDON + f"\n{request.model_dump(include={'tools'})}\n"
            )
            request.tools = []

        return request


class NativeToolParser(ToolParser):
    # NOTE: These tags depend on the model. Qwen uses these, but other models
    #      might need different tags.
    tool_start_tag = "<tool_call>"
    tool_end_tag = "</tool_call>"

    @override
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        return request

    @override
    def parse_response(self, response: str) -> ChatMessage:
        # A single message may contain several <tool_call>...</tool_call> blocks
        # (the model requesting multiple tool calls at once). Collect every block
        # so all of them are executed, not just the first.
        matches = re.findall(
            rf"{self.tool_start_tag}(.*?){self.tool_end_tag}", response, re.DOTALL
        )

        if matches:
            return self.build_tool_calls(matches, fallback_text=response)
        else:
            logger.debug("Didn't find tool call tags. Falling back to chat response")
            return ChatMessage(role="assistant", content=response)


class ToolParserFactory:
    __typesMapping: dict[str, type[ToolParser]] = {
        "non-native": NonNativeParser,
        "native": NativeToolParser,
    }

    def create(self, type: str) -> ToolParser | None:
        try:
            creator = self.__typesMapping[type]
            return creator()
        except KeyError:
            return None
        except Exception as e:
            logger.error(f"Error instantiating ToolParser for model with error {e}.")
            return None
