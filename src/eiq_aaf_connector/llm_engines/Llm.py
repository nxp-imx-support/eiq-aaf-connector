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

import copy
import json
import os
import threading
import time
import uuid
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Generator, Optional

from fastapi import HTTPException, status
from optimum.ara import AraGenerationConfig, AraModelForCausalLM
from torch import Tensor as TorchTensor
from transformers.generation.streamers import TextIteratorStreamer
from transformers.models.auto.tokenization_auto import AutoTokenizer

from ..config.LoggerConfig import get_logger
from ..models.llm_params import (
    LLMParams,
    LLMParamsRequest,
)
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
    ServerConfig,
    Usage,
)
from .guided_generation import ToolsLogitsProcessor
from .ToolParsers import NativeToolParser, ToolParserFactory

logger = get_logger(__name__)


class Llm(ABC):


    def __init__(self,
        *,
        model_name: str,
        model_description: str,
        max_prompt_size: int,
        server_config: ServerConfig,
        llm_params: LLMParams,
        tool_calling: str = "no",
        llm_path: str = "",
        tokenizer_path: str = "",
        model_type: str = ""
    ):
        """Initializes LLM interface object.

        Args:
            model_name: Name of the model.
            model_description: Description of the model.
            max_prompt_size: Max length of prompt in tokens.
            llm_params: LLM parameters to be used as default.
            tool_calling: Whether to be able to call tools.
            llm_path: Path to language model.
            tokenizer_path: Path to tokenizer model.

        """

        if llm_path == "":
            llm_path = server_config.model_config_path.format(model_name)
        if tokenizer_path == "":
            tokenizer_path = server_config.model_tokenizer_path.format(model_name)

        self.use_tools_gg = server_config.use_tool_guided_generation
        self.model_path = llm_path

        self.tokenizer = AutoTokenizer.from_pretrained(os.path.realpath(tokenizer_path))
        self._name = model_name
        self._description = model_description
        self.set_tool_parser(tool_calling)
        self.max_prompt_size = max_prompt_size
        self._llm_params: LLMParams = llm_params
        self._ready = False
        self.model: Optional[AraModelForCausalLM] = None
        self._model_generation_config = AraGenerationConfig.from_pretrained(self.model_path)
        self.custom_logits_processor = None
        self.model_type = model_type
        self.supports_semantic_cache = False

        #For QwenVL image or video temp files tracking
        self.temp_files = []

    @property
    def llm_params(self) -> LLMParams:
        return self._llm_params

    def set_tool_parser(self, tool_calling: str):
        tool_parser_factory = ToolParserFactory()
        self.tool_parser = tool_parser_factory.create(tool_calling)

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

    def _update_generation_config(self):
        """Update generation config based on current llmParams."""
        if self._model_generation_config:
            self._model_generation_config.temperature = self._llm_params.temperature
            self._model_generation_config.top_k = self._llm_params.top_k
            self._model_generation_config.top_p = self._llm_params.top_p
            self._model_generation_config.do_sample = self._llm_params.do_sample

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

        return ara_generation_config

    def _create_tool_logits_processor(self, tools_schema: Optional[str] = None):
        """Create a custom logits processor for tool calling if needed."""
        if not isinstance(self.tool_parser, NativeToolParser) or not tools_schema:
            return None

        if self.tool_parser and tools_schema and self.use_tools_gg:
            return ToolsLogitsProcessor(
                self.tool_parser.tool_start_tag, self.tokenizer, tools_schema
            )
        return None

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
    def prepare_input(self, request: ChatRequest) -> tuple:
        pass

    def response_generator(
        self,
        inputs: dict,
        generation_config: AraGenerationConfig,
        tools_schema: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """
        Generate streaming response tokens from the model given inputs.

        Args:
            inputs (dict): The tokenized inputs for the model
            tools_schema (str): JSON schema for tool calling validation

        Yields:
            str: Decoded token strings as they are generated
        """
        # Create custom logits processor if tools are involved
        logger.debug("generation_config: %s", generation_config)
        custom_processor = (
            self._create_tool_logits_processor(tools_schema) if tools_schema else None
        )

        streamer = TextIteratorStreamer(self.tokenizer, skip_special_tokens=True, timeout=120.0)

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
                self.model.generate(**generation_kwargs)
            except Exception as e:
                thread_exception = e
                logger.error(f"Exception in generation thread: {e}")

        thread = threading.Thread(target=generate_with_exception_handling)
        thread.start()

        # Yield tokens as they become available
        try:
            while True:
                # Check if thread had an exception before waiting for next token
                if thread_exception is not None:
                    break

                # Check if thread died unexpectedly
                if not thread.is_alive() and thread_exception is None:
                    # Thread finished, get remaining tokens and break
                    for remaining_token in streamer:
                        logger.debug(remaining_token)
                        yield remaining_token
                    break

                try:
                    text_token = next(streamer)
                    logger.debug(text_token)
                    yield text_token
                except StopIteration:
                    # Normal end of generation
                    break
                except TimeoutError:
                    # Timeout waiting for token, loop back to check thread status
                    continue

        finally:
            thread.join(timeout=5.0)
            # Final check for exception after thread completes
            if thread_exception is not None:
                raise thread_exception

    def get_full_response(self, request: ChatRequest) -> ChatResponse:
        """
        Generate a complete response for the given chat request.

        Args:
            request (ChatRequest): The chat request containing messages and tools

        Returns:
            ChatMessage: The parsed response message from the model
        """
        if not self.model:
            logger.warning(f"Model {self.name} is not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not ready",
            )

        inputs, tools_schema = self.prepare_input(request)

        logger.debug(f"Request parameters: {request.llm_params}")
        logger.debug(f"Default parameters overriden by request parameters: {self._llm_params.with_overrides_model(overrides_model=request.llm_params)}")

        # Generate full response
        response = "".join(
            self.response_generator(
                inputs=inputs,
                generation_config=self._ara_generation_config_with_overrides(
                    llm_params=self._llm_params.with_overrides_model(
                        overrides_model=request.llm_params,
                    ).with_postprocessing_mode(
                        mode=request.post_processing_strategy
                    )
                ),
                tools_schema=tools_schema,
            )
        )
        if isinstance(self.model._num_input_tokens, TorchTensor):
            num_input_tokens = int(self.model._num_input_tokens.numel())  # total elements
        else:
            num_input_tokens = int(self.model._num_input_tokens.size)

        num_output_tokens = int(self.model._generated_tokens_count)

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

    def get_response_stream(self, request: ChatRequest) -> Generator[str, Any, None]:
        """
        Generate a streaming response for the given chat request.

        Args:
            request (ChatRequest): The chat request containing messages and tools

        Yields:
            str: Generated response chunks in SSE format
        """

        def serialize_chunk(chunk: CompletionsChunk):
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        def flush_chunk(current_response, msg_index, tool_call=False):
            if not tool_call:
                delta = ChunkDelta(content=current_response)
            else:
                try:
                    model_tool_call = json.loads(current_response)
                    tool_call = ChatMessageToolCall(
                        function=ChatMessageFunction(
                            name=model_tool_call["name"],  # Now safe to use direct access
                            arguments=json.dumps(model_tool_call.get("arguments", {})),
                        )
                    )
                    delta = ChunkDelta(tool_calls=[tool_call])
                except:
                    logger.warning("Model produced invalidly formed tool call")
                    delta = ChunkDelta(content=current_response)

            response_chunk = CompletionsChunk(
                id=stream_id,
                object="chat.completion.chunk",
                created=time.time(),
                model=self.name,
                choices=[ChunkChoice(index=msg_index, delta=delta, finish_reason=None)],
            )
            return serialize_chunk(response_chunk)

        class GenerationState(Enum):
            TEXT = 1
            TOOL_CALL = 2
            COMPLETED_TOOL_CALL = 3

        # For non-native tool parsers we cannot know if the model will be calling a tool until the end, so we need to stream the entire response in one chunk.
        if self.tool_parser and not isinstance(self.tool_parser, NativeToolParser):
            logger.warning("""Per-token streaming is not supported for Non-Native Tool parsers. Full response will be streamed in a single chunk.
                              To get full streaming functionality, either disable tool calling for this model or use one which supports Native Tool Parsing.
                           """)
            response = self.get_full_response(request)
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
        msg_index = 0
        response_chunk = CompletionsChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=time.time(),
            model=self.name,
            choices=[
                ChunkChoice(
                    index=msg_index,
                    delta=ChunkDelta(role="assistant", content=""),
                    finish_reason=None,
                )
            ],
        )

        msg_index = msg_index + 1

        yield serialize_chunk(response_chunk)

        response_generator = self.response_generator(
            inputs=token_ids,
            generation_config=self._ara_generation_config_with_overrides(
                llm_params=self._llm_params.with_overrides_model(
                    overrides_model=request.llm_params,
                ).with_postprocessing_mode(
                    mode=request.post_processing_strategy
                )
            ),
            tools_schema=tools_schema,
        )

        state = GenerationState.TEXT
        current_response = ""

        for response_token in response_generator:
            current_response += response_token

            if self.tool_parser:
                # We need to consider tools
                if state == GenerationState.TEXT:
                    # Check if tool call is detected
                    if current_response.startswith(self.tool_parser.tool_start_tag):
                        # Detected start of tool call
                        state = GenerationState.TOOL_CALL
                        # Tool call tag should not be added to the response
                        current_response = current_response.removeprefix(
                            self.tool_parser.tool_start_tag
                        )
                    elif current_response not in self.tool_parser.tool_start_tag:
                        # Current response cannot be start of a tool call, so stream response as text
                        yield flush_chunk(current_response, msg_index)
                        msg_index += 1
                        current_response = ""

                if state == GenerationState.TOOL_CALL:
                    if current_response.endswith(self.tool_parser.tool_end_tag):
                        # Detected end of tool call. We should stream the full tool_call and ignore rest of the output.
                        current_response = current_response.removesuffix(
                            self.tool_parser.tool_end_tag
                        )
                        state = GenerationState.COMPLETED_TOOL_CALL
                        yield flush_chunk(current_response, msg_index, tool_call=True)
                        msg_index += 1
                        current_response = ""
                        # Tool call tag should not be added to the response
                        current_response = ""
            else:
                # No tools case. Simply stream tokens
                yield flush_chunk(current_response, msg_index)
                msg_index += 1
                current_response = ""

        # Send final response chunk to indicate generation is complete
        finish_reason = "tool_calls" if state == GenerationState.COMPLETED_TOOL_CALL else "stop"
        response_chunk = CompletionsChunk(
            id=stream_id,
            object="chat.completion.chunk",
            created=time.time(),
            model=self.name,
            choices=[ChunkChoice(index=msg_index, delta=ChunkDelta(), finish_reason=finish_reason)],
        )
        yield serialize_chunk(response_chunk)

    def get_performance(self) -> dict:
        """
        Get performance statistics as a dictionary

        Returns:
            dict: Dictionary containing performance statistics
        """
        # Calculate number of input tokens
        if isinstance(self.model._num_input_tokens, TorchTensor):
            num_tokens = self.model._num_input_tokens.numel()  # total elements
        else:
            num_tokens = self.model._num_input_tokens.size  # numpy array

        # Calculate token rate
        token_rate = 0
        if self.model._token_generation_time > 0:
            token_rate = (
                self.model._generated_tokens_count - 1
            ) / self.model._token_generation_time

        # Build statistics dictionary
        stats = {
            "llm_first_infer_duration": self.model._ttft,
            "llm_token_generation_time": self.model._token_generation_time,
            "llm_average_token_per_second": token_rate,
            "input_token_num": num_tokens,
            "generated_token_num": self.model._generated_tokens_count
        }

        return stats

    def update_params(self, request: LLMParamsRequest) -> int:
        if request.post_processing_strategy:
            self._llm_params = self._llm_params.with_postprocessing_mode(
                mode=request.post_processing_strategy
            )
        elif request.params:
            try:
                self._llm_params = self._llm_params.with_overrides_model(
                    overrides_model=LLMParams(**request.params)
                )
            except Exception as e:
                logger.error(e)
                raise ValueError("Invalid LLMParamsRequest: Invalid params provided")
        else:
            raise ValueError(
                "Invalid LLMParamsRequest: No post-processing strategy or params provided"
            )

        self._update_generation_config()

        return 0

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description
