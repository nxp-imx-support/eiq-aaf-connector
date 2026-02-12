# Copyright 2025-2026 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import base64
import json
import os
import tempfile
from typing import override

import cv2
from fastapi import HTTPException, status

from optimum.ara import (
    AraGenerationConfig,
    AraQwen2_5_VLForConditionalGeneration,
    QwenVLProcessor,
)

from ..config.LoggerConfig import get_logger
from ..models.function_schema_models import FunctionSchemaCollection
from ..models.models import (
    ChatRequest,
    TextContentPart,
    ImageContentPart,
    VideoContentPart,
)
from .Llm import Llm

logger = get_logger(__name__)


class QwenVL(Llm):
    @override
    def set_tool_parser(self, tool_calling: str):
        parser = super().set_tool_parser(tool_calling)
        if parser is not None:
            logger.warning(
                f"Tool calling is not supported for model {self._name}. Set 'tool_calling' to 'no' to supress this warning."
            )

        self.tool_parser = None

    @override
    def load_model(self) -> None:
        """Load the HuggingFace model and set up generation config."""
        try:
            self.model = AraQwen2_5_VLForConditionalGeneration.from_pretrained(self.model_path)
            if self.model_path:
                self.processor = QwenVLProcessor(model_id=f"{self.model_path}/tokenizer")
            else:
                logger.warning("No model_path provided, defaulting to whichever vision model the class inits itself with")
                self.processor = QwenVLProcessor()

            self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
            self._ready = True
            logger.info(f"Model {self._name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self._name}: {e}")
            raise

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
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        out = cv2.VideoWriter(preprocessed_video_path, fourcc, 2.0, (336, 336))
        for frame in frames:
            out.write(frame)
        out.release()

        return preprocessed_video_path

    @override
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
            tools_json = (
                json.loads(request.tools) if isinstance(request.tools, str) else request.tools
            )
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
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video content is required for QwenVL model",
            )

        for msg in request.messages[:]:
            if isinstance(msg.content, str):
                conversation.append(
                    {
                        "role": msg.role,
                        "content": [{"type": "text", "text": msg.content}],
                    }
                )
            elif isinstance(msg.content, list):
                content_list = []
                for part in msg.content:
                    if isinstance(part, TextContentPart):
                        content_list.append({"type": "text", "text": part.text})
                    elif isinstance(part, ImageContentPart):
                        content_list.append({"type": "image", "image": part.image_url.url})
                conversation.append({"role": msg.role, "content": content_list})

        # Check if it's a data URI or a file path
        if latest_video.startswith("data:"):
            # Handle data URI
            if "," not in latest_video:
                logger.error(f"Invalid data URI format: {latest_video}")
                raise ValueError("Invalid data URI format for video content")

            base64_data = latest_video.split(",")[1]
            mime_part = latest_video.split(",")[0]
            mime_type = mime_part.split(":")[1].split(";")[0]

            file_extension = mime_type.split("/")[-1]

            with tempfile.NamedTemporaryFile(suffix=f".{file_extension}", delete=False) as tmp_file:
                video_file_path = tmp_file.name
                video_binary_data = base64.b64decode(base64_data)
                tmp_file.write(video_binary_data)

            latest_video = video_file_path

        if not os.path.exists(latest_video):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested video does not exist.",
            )

        latest_video = self.preprocess_video(latest_video)
        conversation[-1]["content"].append(
            {
                "type": "video",
                "video": latest_video,
                "fps": self.processor.fps,
                "resized_height": self.processor.resized_height,
                "resized_width": self.processor.resized_width,
            }
        )

        print(conversation)

        processed_inputs = self.processor(
            conversation=conversation, video_path=latest_video, prompt=""
        )

        return processed_inputs, tools_schema
