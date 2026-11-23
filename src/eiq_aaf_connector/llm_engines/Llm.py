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

import asyncio
import copy
import json
import os
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Protocol


from fastapi import HTTPException, status
from optimum.ara import AraGenerationConfig, AraModelForCausalLM
from torch import Tensor as TorchTensor
from transformers.generation.streamers import AsyncTextIteratorStreamer
from transformers.models.auto.tokenization_auto import AutoTokenizer

from ..config.LoggerConfig import get_logger
from ..models.benchmark import BenchmarkedStream, LlmBenchmark
from ..models.llm_params import LLMParams
from ..models.models import (
    ChatMessage,
    ChatMessageFunction,
    ChatMessageToolCall,
    ChatRequest,
    ChatResponse,
    Choice,
    ChunkChoice,
    ChunkDelta,
    CompletionsChunk,
    MetricsHistoryResponse,
    MetricsResponse,
    ServerConfig,
    Usage,
)

from .guided_generation import ToolsLogitsProcessor
from .ToolParsers import (
    STREAM_TOOL_CALL,
    NativeToolParser,
    ToolParserFactory,
    aiter_stream_tool_events,
    new_tool_call_id,
)

logger = get_logger(__name__)

class ShapedTensor(Protocol):
    @property
    def shape(self) -> Sequence[int]: ...

class Llm(ABC):
    def __init__(self,
        *,
        model_name: str,
        model_description: str,
        max_prompt_size: int,
        server_config: ServerConfig,
        model_llm_params: dict[str, int | float] | None = None,
        tool_calling: str = "no",
        llm_path: str = "",
        model_type: str = "",
        ara_endpoint: int | None = None,
    ):
        """Initializes LLM interface object.

        Args:
            model_name: Name of the model.
            model_description: Description of the model.
            max_prompt_size: Max length of prompt in tokens.
            tool_calling: Whether to be able to call tools.
            llm_path: Path to language model. The tokenizer is expected to be
                located in this same directory (model root path).

        """

        if llm_path == "":
            llm_path = server_config.model_config_path.format(model_name)

        self.use_tools_gg = server_config.use_tool_guided_generation
        self.model_path = llm_path

        if os.path.isdir(llm_path):
            self.tokenizer = AutoTokenizer.from_pretrained(
                os.path.realpath(llm_path), local_files_only=True
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(llm_path)

        self._name = model_name
        self._description = model_description
        self.set_tool_parser(tool_calling)
        self.max_prompt_size = max_prompt_size
        self._ready = False
        self.model: AraModelForCausalLM | None = None
        self._model_generation_config = AraGenerationConfig.from_pretrained(self.model_path)
        self.custom_logits_processor = None

        self.model_type = model_type
        self.supports_semantic_cache = False
        self.ara_endpoint = ara_endpoint
        self.model_llm_params: LLMParams = server_config.llm_params.with_overrides(model_llm_params)

        # Rolling history of per-inference performance snapshots, newest last.
        # Populated by get_performance() so GET /metrics can expose more than
        # just the last completed inference (mirrors the orchestrator's own
        # MetricsCollector history, maxlen=100).
        self._metrics_history: deque[MetricsResponse] = deque(maxlen=100)

        #For QwenVL image or video temp files tracking
        self.temp_files = []

        # Track active generation threads
        self._active_generations = []
        self._cancel_event = threading.Event()
        logger.info(f"Initialized {self.__class__.__name__} for model: {self._name}")

    def cancel_all_generations(self):
        """Cancel all active generation requests.

        This performs two coordinated actions:
        - Calls self.model.stop() on the ARA backend.
        - Sets the connector-side _cancel_event so the token-yield loop stops
           forwarding tokens to the client.

        """
        active_count = len(self._active_generations)
        logger.info(f"Cancelling {active_count} active generation(s)")

        if active_count == 0:
            logger.debug("No active generations to cancel")
            return 0

        # Signal the connector-side yield loop to stop forwarding tokens.
        self._cancel_event.set()

        # Signal the ARA backend to break out of its generation loop.
        if self.model is not None and hasattr(self.model, "stop"):
            try:
                logger.info("Calling model.stop() to abort ARA generation")
                self.model.stop()
            except Exception as e:
                logger.warning(f"model.stop() raised an exception: {e}")

        # Wait for threads to finish (with timeout)
        for thread in self._active_generations:
            if thread.is_alive():
                logger.debug(f"Waiting for thread {thread.name} to finish")
                thread.join(timeout=2.0)
                if thread.is_alive():
                    logger.warning(f"Thread {thread.name} did not finish within timeout")

        # Clear tracking
        self._active_generations.clear()
        self._cancel_event.clear()
        return active_count

    def set_tool_parser(self, tool_calling: str):

        tool_parser_factory = ToolParserFactory()
        self.tool_parser = tool_parser_factory.create(tool_calling)
        return self.tool_parser

    @abstractmethod
    def load_model(self):
        pass

    def unload_model(self) -> bool:
        """
        Unload the HuggingFace model and free resources.

        Returns:
            bool: True if model was successfully unloaded, False otherwise
        """
        try:
            if self.model:
                del self.model
            if self._model_generation_config:
                del self._model_generation_config
            if self.custom_logits_processor:
                del self.custom_logits_processor
            self._ready = False
            logger.info(f"Model {self.name} unloaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to unload model {self.name}: {e}")
            return False

    def _ara_generation_config_with_overrides(
        self, llm_params: LLMParams
    ) -> AraGenerationConfig:
        ara_generation_config = copy.deepcopy(self._model_generation_config)

        if "temperature" in llm_params.model_fields_set:
            ara_generation_config.temperature = llm_params.temperature
            ara_generation_config.do_sample = llm_params.do_sample

        if "top_k" in llm_params.model_fields_set:
            ara_generation_config.top_k = llm_params.top_k

        if "top_p" in llm_params.model_fields_set:
            ara_generation_config.top_p = llm_params.top_p

        if "repeat_penalty" in llm_params.model_fields_set:
            ara_generation_config.repetition_penalty = llm_params.repeat_penalty

        if "ngram_penalty" in llm_params.model_fields_set:
            ara_generation_config.no_repeat_ngram_size = llm_params.ngram_penalty

        if "max_completion_tokens" in llm_params.model_fields_set:
            ara_generation_config.max_length = llm_params.max_completion_tokens

        return ara_generation_config

    def _create_tool_logits_processor(self, tools_schema: str | None = None):
        """Create a custom logits processor for tool calling if needed."""
        if not isinstance(self.tool_parser, NativeToolParser) or not tools_schema:
            return None

        if self.tool_parser and tools_schema and self.use_tools_gg:
            return ToolsLogitsProcessor(
                self.tool_parser.tool_start_tag, self.tokenizer, tools_schema
            )
        return None

    def warm_guided_generation(self, tools_schema: str | None = None) -> None:
        """Pre-build the guided-generation caches so a real request skips them.

        Without tools_schema only the tokenizer vocabulary is built (setup
        independent, done at model load). With tools_schema the index for that
        tool set is built too (setup dependent, done on an X-Warmup request).
        """
        if not self.use_tools_gg or not isinstance(self.tool_parser, NativeToolParser):
            return
        if tools_schema:
            self._create_tool_logits_processor(tools_schema)
        else:
            ToolsLogitsProcessor._get_or_create_vocabulary(self.tokenizer)

    def pre_parse_request(self, request: ChatRequest) -> ChatRequest:
        """
        Pre-process the chat request, handling tool parsing if available.

        Args:
            request (ChatRequest): The incoming chat request to process

        Returns:
            ChatRequest: The processed chat request with tools handled
        """
        if self.tool_parser:
            request = self.tool_parser.parse_request(request)
        else:
            request.tools = []
        return request

    def post_parse_request(self, response: str) -> ChatMessage:
        """
        Post-process the response string into a ChatMessage object.

        Args:
            response (str): The raw response string from the model

        Returns:
            ChatMessage: The parsed response as a chat message
        """
        if self.tool_parser:
            parsed_response = self.tool_parser.parse_response(response)
        else:
            parsed_response = ChatMessage(role="assistant", content=response)
        return parsed_response

    @abstractmethod
    def chat_template_size(self) -> int: ...

    @abstractmethod
    def prepare_input(self, request: ChatRequest) -> tuple:
        pass

    async def response_generator(
        self,
        inputs: dict,
        generation_config: AraGenerationConfig,
        tools_schema: str | None = None,
        timing: dict | None = None,
    ) -> AsyncGenerator[str]:
        """
        Asynchronously generate streaming response tokens from the model.

        Args:
            inputs (dict): The tokenized inputs for the model
            generation_config (AraGenerationConfig): Generation configuration
            tools_schema (str): JSON schema for tool calling validation

        Yields:
            str: Decoded token strings as they are generated
        """
        # Create custom logits processor if tools are involved
        logger.debug("generation_config: %s", generation_config)
        # Built in a worker thread: the first build of the guided-generation
        # vocabulary/index takes seconds and must not block the event loop
        # (other requests, /metrics, warm-up calls).
        custom_processor = (
            await asyncio.to_thread(self._create_tool_logits_processor, tools_schema)
            if tools_schema else None
        )

        streamer = AsyncTextIteratorStreamer(
            self.tokenizer, skip_special_tokens=True, skip_prompt=True, timeout=120.0
        )

        # Generate with streaming
        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "generation_config": generation_config,
        }


        if custom_processor:
            generation_kwargs["custom_logits_processor"] = custom_processor

        if not self.model:
            logger.warning(f"Model {self.name} is not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not ready",
            )
        # Store exception from thread
        thread_exception = None

        def generate_with_exception_handling():
            nonlocal thread_exception

            if not self.model:
                logger.warning(f"Model {self.name} is not loaded")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not ready",
                )

            try:
                # Check for cancellation before generation
                if self._cancel_event.is_set():
                    logger.info("Generation cancelled before start")
                    return

                self.model.generate(**generation_kwargs)

            except Exception as e:
                thread_exception = e
                logger.error(f"Exception in generation thread: {e}")

        thread = threading.Thread(target=generate_with_exception_handling)

        # Add thread to active list before starting
        self._active_generations.append(thread)
        logger.debug(f"Active generations: {len(self._active_generations)}")

        if timing is not None:
            timing["gen_start"] = time.time()
        thread.start()

        # Yield tokens as they become available
        try:
            while True:
                # Check for cancellation
                if self._cancel_event.is_set():
                    logger.info("Generation cancelled by request")
                    break

                # Check if thread had an exception before waiting for next token
                if thread_exception is not None:
                    break

                # Check if thread died unexpectedly
                if not thread.is_alive() and thread_exception is None:
                    # Thread finished, get remaining tokens and break
                    async for remaining_token in streamer:
                        if self._cancel_event.is_set():
                            break
                        logger.debug(remaining_token)
                        yield remaining_token
                    break

                try:
                    text_token  = await anext(streamer)
                    logger.debug(text_token)
                    yield text_token 
                except StopAsyncIteration:
                    # Normal end of generation
                    break
                except TimeoutError:
                    logger.debug("Timeout waiting for token")
                    # Timeout waiting for token, loop back to check thread status
                    continue
        # Stop inference if client closes the connection
        except asyncio.CancelledError:
            logger.debug(f"Cancel inference on model {self.name}")
            # Return from generator if the generation hasn't started.
            self._cancel_event.set()
            if self.model is not None and hasattr(self.model, "stop"):
                try:
                    logger.info("Calling model.stop() to close generation")
                    self.model.stop()
                except Exception as e:
                    logger.warning(f"model.stop() raised an exception: {e}")
        except GeneratorExit:
            # Response generator closed
            logger.info("Response generator closed, stopping generation")
            self._cancel_event.set()
            raise
        finally:
            logger.debug("wait 5 seconds for thread complete")
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.debug("The thread is still alive.")

            # Cleanup: Always remove thread from tracking
            if thread in self._active_generations:
                self._active_generations.remove(thread)
                logger.debug(f"Active generations: {len(self._active_generations)}")

            # Must clear the cancel event, otherwise subsequent generations may be prematurely cancelled.
            self._cancel_event.clear()

            # Final check for exception after thread completes
            if thread_exception is not None:
                raise thread_exception

    async def get_full_response(
        self,
        request: ChatRequest,
        llm_params: LLMParams,
        do_benchmark: bool = False,
        request_id: str | None = None,
        received_at: float | None = None,
    ) -> ChatResponse:
        """
        Generate a complete response for the given chat request.

        Args:
            request (ChatRequest): The chat request containing messages and tools
            llm_params (LLMParams): The LLM parameters for generation
            do_benchmark (bool): Whether to run benchmarking

        Returns:
            ChatResponse: The parsed response from the model
        """
        if not self.model:
            logger.warning(f"Model {self.name} is not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not ready",
            )

        inputs, tools_schema = self.prepare_input(request)

        logger.debug(f"Request parameters: {llm_params}")

        generation_config = self._ara_generation_config_with_overrides(
            llm_params=llm_params
        )

        timing: dict = {}
        token_generator = self.response_generator(
            inputs=inputs,
            generation_config=generation_config,
            tools_schema=tools_schema,
            timing=timing,
        )

        if do_benchmark:
            benchmarked_stream = BenchmarkedStream(token_generator)
            response = "".join([token async for token in benchmarked_stream])

            benchmark = benchmarked_stream.benchmark
            assert isinstance(benchmark, LlmBenchmark)
            benchmark.chat_template_size = self.chat_template_size()
            logger.info(f"Benchmark: {benchmark.model_dump(mode='json')}")
        else:
            response = "".join([token async for token in token_generator])

        if isinstance(self.model._num_input_tokens, TorchTensor):
            num_input_tokens = int(self.model._num_input_tokens.numel())  # total elements
        else:
            num_input_tokens = int(self.model._num_input_tokens.size)

        num_output_tokens = int(self.model._generated_tokens_count)

        # Record this completed inference's performance snapshot into the
        # rolling history (see get_performance docstring). This must happen
        # here -- right after generation finishes, while self.model's raw
        # counters still reflect THIS inference -- rather than lazily on the
        # next /metrics/ call, since nothing else in the request path called
        # get_performance() before this fix, leaving the history permanently
        # empty.
        self.get_performance(
            request_id=request_id, received_at=received_at, gen_start=timing.get("gen_start")
        )

        return ChatResponse(
            id=str(f"chatcmpl-{uuid.uuid4()}"),
            choices=[Choice(index=0, message=self.post_parse_request(response))],
            created=int(time.time()),
            model=self.name,
            usage=Usage(
                prompt_tokens=num_input_tokens,
                completion_tokens=num_output_tokens,
                total_tokens=num_input_tokens + num_output_tokens,
            ),
        )

    async def get_response_stream(self, request: ChatRequest, llm_params: LLMParams, request_id: str | None = None, received_at: float | None = None) -> AsyncGenerator[str, Any]:
        """
        Generate a streaming response for the given chat request.

        Args:
            request (ChatRequest): The chat request containing messages and tools

        Yields:
            str: Generated response chunks in SSE format
        """

        def serialize_chunk(chunk: CompletionsChunk):
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        # OpenAI streaming uses a constant choice index (0 when n == 1). Every
        # delta for that single choice must repeat index 0 so the client keys
        # all deltas to the same choice and reassembles the message correctly.
        # Multiple tool calls in one message are disambiguated by the per-call
        # ``index`` inside ``delta.tool_calls``, not by the choice index.
        CHOICE_INDEX = 0

        def text_chunk(text: str) -> str:
            """Serialise one delta carrying a piece of answer content."""
            response_chunk = CompletionsChunk(
                id=stream_id,
                object="chat.completion.chunk",
                created=time.time(),
                model=self.name,
                choices=[
                    ChunkChoice(
                        index=CHOICE_INDEX,
                        delta=ChunkDelta(content=text),
                        finish_reason=None,
                    )
                ],
            )
            return serialize_chunk(response_chunk)

        def tool_call_chunk(payload: str, tool_index: int) -> str:
            """Serialise one delta carrying a single tool call.

            The tool call is stamped with a distinct id and its ordinal
            ``tool_index`` so an OpenAI-compatible client reassembles multiple
            calls in one message correctly (clients key streamed tool calls on
            ``index``). A payload that is not valid JSON degrades to a text
            delta so nothing is lost.
            """
            try:
                model_tool_call = json.loads(payload)
                tool_call = ChatMessageToolCall(
                    id=new_tool_call_id(),
                    index=tool_index,
                    function=ChatMessageFunction(
                        name=model_tool_call["name"],
                        arguments=json.dumps(model_tool_call.get("arguments", {})),
                    ),
                )
                delta = ChunkDelta(tool_calls=[tool_call])
            except Exception:
                logger.warning("Model produced invalidly formed tool call")
                delta = ChunkDelta(content=payload)

            response_chunk = CompletionsChunk(
                id=stream_id,
                object="chat.completion.chunk",
                created=time.time(),
                model=self.name,
                choices=[ChunkChoice(index=CHOICE_INDEX, delta=delta, finish_reason=None)],
            )
            return serialize_chunk(response_chunk)

        # For non-native tool parsers we cannot know if the model will be calling a tool until the end, so we need to stream the entire response in one chunk.

        if self.tool_parser and not isinstance(self.tool_parser, NativeToolParser):
            logger.warning("""Per-token streaming is not supported for Non-Native Tool parsers. Full response will be streamed in a single chunk.
                              To get full streaming functionality, either disable tool calling for this model or use one which supports Native Tool Parsing.
                           """)
            response = await self.get_full_response(
                request, llm_params, request_id=request_id, received_at=received_at
            )
            response = response.choices[0].message

            if response.content == "":
                finish_reason = "tool_calls"
            else:
                finish_reason = "stop"

            stream_id = f"chatcmpl-{uuid.uuid4()}"
            msg_index = 0
            response_chunk = CompletionsChunk(
                id=stream_id,
                object="chat.completion.chunk",
                created=time.time(),
                model=self.name,
                choices=[
                    ChunkChoice(
                        index=msg_index,
                        delta=ChunkDelta(
                            role=response.role,
                            content=str(response.content),
                            tool_calls=response.tool_calls,
                        ),
                        finish_reason=finish_reason,
                    )
                ],
            )
            yield serialize_chunk(response_chunk)
            return

        # Stream the response token by token. Prepare prompt and send start chunk
        (token_ids, tools_schema) = self.prepare_input(request)
        stream_id = f"chatcmpl-{uuid.uuid4()}"
        response_chunk = CompletionsChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=time.time(),
            model=self.name,
            choices=[
                ChunkChoice(
                    index=CHOICE_INDEX,
                    delta=ChunkDelta(role="assistant", content=""),
                    finish_reason=None,
                )
            ],
        )

        yield serialize_chunk(response_chunk)

        timing: dict = {}
        response_generator = self.response_generator(
            inputs=token_ids,
            generation_config=self._ara_generation_config_with_overrides(
                llm_params=llm_params
            ),
            tools_schema=tools_schema,
            timing=timing,
        )

        # Number of tool calls streamed so far. Each call carries its own
        # ``index`` (0, 1, 2, ...) so an OpenAI-compatible client can reassemble
        # several tool calls emitted in a single message.
        tool_calls_emitted = 0

        if self.tool_parser:
            # Scan the token stream into interleaved text / tool-call events.
            # Unlike the previous state machine this detects EVERY tool call
            # (not just the first) and is robust to tags glued to surrounding
            # text inside a single token (e.g. "</tool_call>\n").
            async for kind, payload in aiter_stream_tool_events(
                response_generator,
                self.tool_parser.tool_start_tag,
                self.tool_parser.tool_end_tag,
            ):
                if kind == STREAM_TOOL_CALL:
                    yield tool_call_chunk(payload, tool_calls_emitted)
                    tool_calls_emitted += 1
                elif payload:
                    yield text_chunk(payload)
        else:
            # No tools case. Simply stream tokens as text.
            async for response_token in response_generator:
                if response_token:
                    yield text_chunk(response_token)

        # Send final response chunk to indicate generation is complete. If any
        # tool call was streamed, the terminal reason is "tool_calls".
        finish_reason = "tool_calls" if tool_calls_emitted else "stop"

        # Record this completed inference's performance snapshot (see
        # get_full_response for why this call is required here too: the
        # streaming path never goes through get_full_response). Done before
        # the final chunk so a client reading /metrics/ right after the
        # stream ends always finds this inference's entry.
        self.get_performance(
            request_id=request_id, received_at=received_at, gen_start=timing.get("gen_start")
        )

        response_chunk = CompletionsChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=time.time(),
            model=self.name,
            choices=[ChunkChoice(index=CHOICE_INDEX, delta=ChunkDelta(), finish_reason=finish_reason)],
        )
        yield serialize_chunk(response_chunk)

    def get_performance(
        self,
        request_id: str | None = None,
        received_at: float | None = None,
        gen_start: float | None = None,
    ) -> MetricsResponse:
        """
        Get performance statistics for the most recently completed inference,
        and append the snapshot to the rolling history (see _metrics_history).

        Returns:
            MetricsResponse: Performance statistics for the last inference.
        """

        if not self.model:
            logger.warning(f"Model {self.name} is not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not ready",
            )

        # Calculate number of input tokens
        if isinstance(self.model._num_input_tokens, TorchTensor):
            num_tokens = self.model._num_input_tokens.numel()  # total elements
        else:
            num_tokens = self.model._num_input_tokens.size  # numpy array

        # Calculate token rate
        token_rate = 0
        if self.model._token_generation_time > 0 and self.model._generated_tokens_count > 0:
            token_rate = (
                self.model._generated_tokens_count - 1
            ) / self.model._token_generation_time

        # Vision inference time and prefill time only exist on VL models;
        # default to 0 for text-only models.
        vision_inference_time = getattr(self.model, "_vision_inference_time", 0)
        prefill_time = getattr(self.model, "_prefill_time", 0)

        prefill_rate = 0.0
        if prefill_time > 0:
            prefill_rate = num_tokens / prefill_time

        temperature = self.model.core.get_device_temperature()

        now = time.time()
        snapshot = MetricsResponse(
            ttft=self.model._ttft,
            generation_time=self.model._token_generation_time,
            tps=token_rate,
            input_tokens=num_tokens,
            output_tokens=self.model._generated_tokens_count,
            timestamp=now,
            request_id=request_id,
            total_time=(now - received_at) if received_at is not None else None,
            prep_time=(
                (gen_start - received_at)
                if received_at is not None and gen_start is not None
                else None
            ),
            vision_inference_time=vision_inference_time,
            prefill_time=prefill_time,
            prefill_rate=prefill_rate,
            temperature=temperature,
        )
        self._metrics_history.append(snapshot)
        return snapshot

    def get_performance_history(self) -> MetricsHistoryResponse:
        """
        Get the last completed inference plus the rolling history of previous
        inferences (newest first, excluding the one in "last"), analogous to
        the orchestrator's GET /metrics {last_request, history} shape.

        Calling this does NOT itself read fresh stats off self.model (that
        only happens on get_performance(), called once per inference by the
        request handler) -- it only reports what has already been recorded.

        Returns:
            MetricsHistoryResponse: last snapshot and history list.
        """
        last = self._metrics_history[-1] if self._metrics_history else None
        history = list(reversed(self._metrics_history))[1:]
        return MetricsHistoryResponse(last=last, history=history)


    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description
