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
from .Llm import Llm
from typing import override, Generator, Any
from ..models.models import *
from ..models.function_schema_models import *
from ..config.ConfigManager import config_manager
from ..config.LoggerConfig import get_logger
from .ToolParsers import NativeToolParser

from ..optimum.ara import AraQwen2_5_VLForConditionalGeneration, AraGenerationConfig, QwenVLProcessor
from transformers.generation.streamers import TextIteratorStreamer
from transformers.models.auto.tokenization_auto import AutoTokenizer
from fastapi import HTTPException, status

from .guided_generation import ToolsLogitsProcessor

import json
import os
import time
import threading
import tempfile
import cv2
import base64

from enum import Enum

logger = get_logger(__name__)

class QwenVL(Llm):
    def __init__(self,
                 model_name: str,
                 model_description: str,
                 max_prompt_size: int,
                 tool_calling: str = "no",
                 llm_path: str = "",
                 tokenizer_path: str = ""):

        server_config = config_manager.get_server_config()
        if llm_path == "":
            llm_path = server_config.hf_model_config_path.format(model_name)
        if tokenizer_path == "":
            tokenizer_path = server_config.model_tokenizer_path.format(model_name)

        self.model_path = llm_path
        
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.realpath(tokenizer_path))
        self._name = model_name
        self._description = model_description
        self.set_tool_parser(tool_calling)
        self.max_prompt_size = max_prompt_size
        self.llmParams: LLMParams = self.get_default_params("sampling")
        self._ready = False
        self.model = None
        self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
        self.custom_logits_processor = None

    @override
    def set_tool_parser(self, tool_calling: str):
        parser = super().set_tool_parser(tool_calling)
        if parser is not None:
            logger.warning(f"Tool calling is not supported for model {self._name}. Set 'tool_calling' to 'no' to supress this warning.")

        self.tool_parser = None

    @override
    def load_model(self) -> None:
        """Load the HuggingFace model and set up generation config."""
        try:
            self.model = AraQwen2_5_VLForConditionalGeneration.from_pretrained(self.model_path)
            self.processor = QwenVLProcessor()

            self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
            self._ready = True
            logger.info(f"Model {self._name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self._name}: {e}")
            raise

    @override
    def unload_model(self) -> bool:
        """
        Unload the HuggingFace model and free resources.
        
        Returns:
            bool: True if model was successfully unloaded, False otherwise
        """
        try:
            if self.model:
                del self.model
            if self.generation_config:
                del self.generation_config
            if self.custom_logits_processor:
                del self.custom_logits_processor
            self._ready = False
            logger.info(f"Model {self._name} unloaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to unload model {self._name}: {e}")
            return False

    def _update_generation_config(self):
        """Update generation config based on current llmParams."""
        if self.generation_config:
            self.generation_config.temperature = self.llmParams.temperature
            self.generation_config.top_k = self.llmParams.top_k
            self.generation_config.top_p = self.llmParams.top_p
            self.generation_config.do_sample = self.llmParams.temperature > 0

    def _create_tool_logits_processor(self, tools_schema: str = None):
        """Create a custom logits processor for tool calling if needed."""
        if not self.tool_parser or not tools_schema:
            return None
        
        if self.tool_parser and tools_schema:
            return ToolsLogitsProcessor(
                self.tool_parser.tool_start_tag,
                self.tokenizer,
                tools_schema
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
    
    def preprocess_video(self, input_path: str) -> str:
        """Convert any video to 8 seconds, 2 FPS, 336x336"""
        cap = cv2.VideoCapture(input_path)
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            preprocessed_video_path = tmp_file.name
        
        # Get 16 frames evenly spaced
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = [int(i * total_frames / 16) for i in range(16)]
        
        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (336, 336))
                frames.append(frame)
        
        cap.release()
        
        # Write new video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(preprocessed_video_path, fourcc, 2.0, (336, 336))
        for frame in frames:
            out.write(frame)
        out.release()

        return preprocessed_video_path

    def prepare_input(self, request: ChatRequest) -> tuple:
        """
        Prepare prompt and truncate messages to fit within model's context limit.

        Args:
            request (ChatRequest): The chat request to prepare

        Returns:
            tuple: (inputs dict, tools_schema str or None) ready for generation
        """

        request = self.pre_parse_request(request)
        
        # Convert tools to OpenAI format if present
        tools_json = None
        tools_schema = None
        if request.tools:
            tools_json = json.loads(request.tools) if isinstance(request.tools, str) else request.tools
            function_collection = FunctionSchemaCollection.from_openai_format(tools_json)
            tools_schema = function_collection.to_json_schema()
        
        conversation = []
        latest_video = None
        for message in request.messages:
            if message.role == "user" and isinstance(message.content, list):
                for part in message.content:
                    if isinstance(part, VideoContentPart):
                        latest_video = part.video_url.url
                    elif isinstance(part, ImageContentPart):
                        pass
                    elif isinstance(part, TextContentPart):
                        pass

        if not latest_video:
            logger.error("No video content found in user message")
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Video content is required for QwenVL model")
        
        for msg in request.messages[:]:
            if isinstance(msg.content, str):
                conversation.append({
                    "role": msg.role,
                    "content": [
                        {"type": "text", "text": msg.content}
                    ]
                })
            elif isinstance(msg.content, list):
                content_list = []
                for part in msg.content:
                    if isinstance(part, TextContentPart):
                        content_list.append({"type": "text", "text": part.text})
                    elif isinstance(part, ImageContentPart):
                        content_list.append({"type": "image", "image": part.image_url.url})
                conversation.append({
                    "role": msg.role,
                    "content": content_list
                })

        # Check if it's a data URI or a file path
        if latest_video.startswith('data:'):
            # Handle data URI
            if ',' not in latest_video:
                logger.error(f"Invalid data URI format: {latest_video}")
                raise ValueError("Invalid data URI format for video content")

            base64_data = latest_video.split(',')[1]
            mime_part = latest_video.split(',')[0]
            mime_type = mime_part.split(':')[1].split(';')[0]
                        
            file_extension = mime_type.split('/')[-1]
            
            with tempfile.NamedTemporaryFile(suffix=f".{file_extension}", delete=False) as tmp_file:
                video_file_path = tmp_file.name
                video_binary_data = base64.b64decode(base64_data)
                tmp_file.write(video_binary_data)
            
            latest_video = video_file_path
        
        if not os.path.exists(latest_video):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Requested video does not exist.")

        latest_video = self.preprocess_video(latest_video)
        conversation[-1]["content"].append({
                            "type": "video",
                            "video": latest_video,
                            "fps": self.processor.fps,
                            "resized_height": self.processor.resized_height,
                            "resized_width": self.processor.resized_width,
                        })

        print(conversation)

        processed_inputs = self.processor(conversation=conversation, video_path="", prompt="")
        
        return processed_inputs, tools_schema

    def response_generator(self, inputs: dict, tools_schema: str = None) -> Generator[str, None, None]:
        """
        Generate streaming response tokens from the model given inputs.
        
        Args:
            inputs (dict): The tokenized inputs for the model
            tools_schema (str): JSON schema for tool calling validation
            
        Yields:
            str: Decoded token strings as they are generated
        """
        # Create custom logits processor if tools are involved
        logger.debug("generation_config: %s", self.generation_config)
        custom_processor = self._create_tool_logits_processor(tools_schema) if tools_schema else None
        
        streamer = TextIteratorStreamer(self.tokenizer, skip_special_tokens=True)

        # Generate with streaming
        print(inputs)
        generation_kwargs = {
            **inputs,
            'streamer': streamer, # streamer
            'generation_config': self.generation_config
        }
        
        if custom_processor:
            generation_kwargs['custom_logits_processor'] = custom_processor

        thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for text_token in streamer:
            logger.debug(text_token)
            yield text_token
        
        thread.join()

    @override
    def get_full_response(self, request: ChatRequest) -> ChatMessage:
        """
        Generate a complete response for the given chat request.
        
        Args:
            request (ChatRequest): The chat request containing messages and tools
            
        Returns:
            ChatMessage: The parsed response message from the model
        """
        inputs, tools_schema = self.prepare_input(request)
        
        # Generate full response
        response = "".join(self.response_generator(inputs, tools_schema))
        
        return self.post_parse_request(response)

    @override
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
                    delta = ChunkDelta(tool_calls=[{"function": json.loads(current_response)}])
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
                    finish_reason=None
                )
            ]
        )

        msg_index = msg_index + 1
        
        yield serialize_chunk(response_chunk)

        response_generator = self.response_generator(token_ids, tools_schema)
        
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
                        current_response = current_response.removeprefix(self.tool_parser.tool_start_tag)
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

    #TODO
    @override
    def get_performance(self) -> dict:
        logger.warning("Performance metrics not implemented for Optimum-Ara (HF) LLM engine")
        return {}
    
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
            except Exception as e:
                logger.error(e)
                raise ValueError("Invalid LLMParamsRequest: Invalid params provided")
        else:
            raise ValueError("Invalid LLMParamsRequest: No post-processing strategy or params provided")
        
        self._update_generation_config()

        return 0
