# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import uuid
import time
import json
from enum import Enum

from ..kinara_wrapper import kinara_llm
from .Llm import Llm
from typing import override, Generator
from ..models.models import *
from .ToolParsers import NativeToolParser

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)

class TextLlm(Llm):
    
    @override
    def load_model(self) -> None:
        """Load the text LLM model and set up tokenizer and parameters."""
        self.llm.api_set_tokenizer(None)

        self.llm.api_loadmodel()
        
        self.llmParams = self.get_default_params("sampling")
        self.llm.set_params(self.llmParams.model_dump())
        self._ready = True

    @override
    def unload_model(self) -> bool:
        """
        Unload the text LLM model and free resources.
        
        Returns:
            bool: True if model was successfully unloaded, False otherwise
        """
        return self.llm.api_unloadmodel()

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
            parsed_response = ChatMessage(role = "assistant", content = response)
        return parsed_response
    
    def response_generator(self, token_ids: list[int]):
        """
        Generate streaming response tokens from the model given input token IDs.
        
        Args:
            token_ids (list[int]): The input token IDs to generate from
            
        Yields:
            str: Decoded token strings as they are generated
        """
        logger.debug("Prompt len: %d", len(token_ids))
        self.llm.api_generate_stream(token_ids)
        response = ""
        first_token = True
        # Get generated tokens one by one
        while True:
            status = self.llm.api_generate_status()
            if status == kinara_llm.GenerateStatus.Generating:
                token = self.llm.api_get_generated_token_ids()
                if token:
                    # logger.debug(token, end=" ", flush=True)
                    logger.debug("Decoded Token: " + self.tokenizer.decode(token))
                    response = self.tokenizer.decode(token)
                    stats = self.llm.get_performance_statistics()
                    if first_token is True:
                        first_token = False

                    yield response
                time.sleep(0.01)  # Small delay to avoid busy waiting
            elif status == kinara_llm.GenerateStatus.Stopped:
                logger.info("\nGeneration completed")
                break
            elif status == kinara_llm.GenerateStatus.Error:
                logger.error("\nError during generation")
                break
            elif status == kinara_llm.GenerateStatus.Abort:
                logger.warning("\nGeneration aborted")
                break
    
    def prepare_input(self, request: ChatRequest) -> list[int]:
        """
        Prepare prompt and truncate messages to fit within model's context limit.

        Args:
            request (ChatRequest): The chat request to prepare

        Returns:
            list[int]: Truncated token IDs ready for generation
        """
        request = self.pre_parse_request(request)

        token_ids = self.tokenizer.encode_chat(messages = request.messages,
                                               tools = request.tools)
        truncated = False
        while len(token_ids) > self.max_prompt_size:
            truncated = False
            if request.messages:
                # Preserve system message if it exists
                if request.messages[0].role == "system":
                    # There is an argument to remove an entire round (user + assistant)
                    # so as to not confuse the model. But this would throw it off if
                    # the next user message is a follow-up question.
                    if len(request.messages) > 2:
                        request.messages.pop(1)
                        truncated = True
                elif len(request.messages) > 1:
                    request.messages.pop(0)
                    truncated = True

                token_ids = self.tokenizer.encode_chat(messages=request.messages,
                                                       tools=request.tools)
            if not truncated:
                raise ValueError("Prompt cannot fit in context window")
        
        if truncated:
            logger.warning("Prompt truncated to fit context window")
        
        return token_ids

    @override
    def get_full_response(self, request: ChatRequest) -> ChatMessage:
        """
        Generate a complete response for the given chat request.
        
        Args:
            request (ChatRequest): The chat request containing messages and tools
            
        Returns:
            ChatMessage: The parsed response message from the model
        """
        token_ids = self.prepare_input(request)

        response = "".join(self.response_generator(token_ids))

        return self.post_parse_request(response)
    
    @override
    def get_response_stream(self, request: ChatRequest) -> Generator[str, Any, None]:
        """
        Generate a streaming response for the given chat request.

        Args:
            request (ChatRequest): The chat request containing messages and tools

        Yields:
            str: Generated response tokens
        """
        
        # Convenience function to standardize chunk serialization in this method
        def serialize_chunk(chunk: CompletionsChunk):
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
        
        # Convenience function to handle streaming response generation
        def flush_chunk(current_response, msg_index, tool_call=False):
            if not tool_call:
                delta = ChunkDelta(content=current_response)
            else:
                try:
                    delta = ChunkDelta(tool_calls=[{"function" : json.loads(current_response)}])
                except:
                    logger.warning("Model produced invalidly formed tool call")
                    delta = ChunkDelta(content=current_response)
            
            response_chunk = CompletionsChunk(
                id=stream_id,
                object="chat.completion.chunk",
                created=time.time(),
                model=self.name,
                choices=[
                    ChunkChoice(
                        index=msg_index,
                        delta=delta,
                        finish_reason=None
                    )
                ]
            )

            return serialize_chunk(response_chunk)
        
        # Define state machine of token-by-token stream generation.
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
                        delta=ChunkDelta(role=response.role, content=response.content, tool_calls=response.tool_calls),
                        finish_reason=finish_reason
                    )
                ]
            )
            yield serialize_chunk(response_chunk)
            return
        
        # Stream the response token by token. Prepare prompt and send start chunk
        token_ids = self.prepare_input(request)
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
                    finish_reason=None
                )
            ]
        )

        msg_index = msg_index + 1
        
        yield serialize_chunk(response_chunk)

        response_generator = self.response_generator(token_ids)
        
        state = GenerationState.TEXT
        current_response = ""

        for response_token in response_generator:
            current_response += response_token

            if self.tool_parser:
                # We need to consider tools
                if state == GenerationState.TEXT:
                    # Check if tool call is detected
                    if current_response == self.tool_parser.tool_start_tag:
                        # Detected start of tool call
                        state = GenerationState.TOOL_CALL
                        # Tool call tag should not be added to the response
                        current_response = ""
                    elif current_response not in self.tool_parser.tool_start_tag:
                        # Current response cannot be start of a tool call, so stream response as text
                        yield flush_chunk(current_response, msg_index)
                        msg_index += 1
                        current_response = ""
                
                if state == GenerationState.TOOL_CALL:
                    if current_response.endswith(self.tool_parser.tool_end_tag):
                        # Detected end of tool call. We should stream the full tool_call and ignore rest of the output.
                        current_response = current_response.removesuffix(self.tool_parser.tool_end_tag)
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
            choices=[
                ChunkChoice(
                    index=msg_index,
                    delta=ChunkDelta(),
                    finish_reason=finish_reason
                )
            ]
        )
        yield serialize_chunk(response_chunk)

    @override
    def get_default_params(self, post_processing_approach: str) -> LLMParams:
        """
        Get default parameters for the LLM based on the specified post-processing approach.
        
        Args:
            post_processing_approach (str): The generation approach ("sampling" or "greedy")
            
        Returns:
            dict[str, int | float | str]: Dictionary containing generation parameters including
                temperature, top_k, top_p, and other model configuration settings
        """

        # Default to Greedy
        temperature = 0
        top_k = 0
        top_p = 0.0

        if post_processing_approach == "sampling":
            temperature = 0.2
            top_k = 40
            top_p = 0.9
        elif post_processing_approach == "greedy":
            temperature = 0
            top_k = 0
            top_p = 0.0
        
        params = LLMParams(temperature=temperature,
                           top_k=top_k,
                           top_p=top_p)

        return params

    @override
    def update_params(self, request: LLMParamsRequest) -> int:
        if request.post_processing_strategy:
            self.llmParams = self.get_default_params(request.post_processing_strategy)
        elif request.params:
            try:
                self.llmParams.update(**request.params)
            except:
                raise ValueError("Invalid LLMParamsRequest: Invalid params provided")
        else:
            raise ValueError("Invalid LLMParamsRequest: No post-processing strategy or params provided")

        return self.llm.set_params(self.llmParams.model_dump())

    @override
    def get_performance(self) -> dict:
        model_performance_stats = self.llm.get_performance_statistics()

        stats_names = [
            "llm_load_duration", 
            "llm_first_infer_duration", 
            "llm_prompt_evaluation_duration",
            "llm_generate_next_token_duration", 
            "llm_token_generation_time", 
            "llm_average_token_per_second",
            "input_token_num", 
            "generated_token_num"
        ]

        stats_dict = {name: getattr(model_performance_stats, name) for name in stats_names}

        return stats_dict
