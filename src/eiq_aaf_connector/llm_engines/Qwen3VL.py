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
import os
from typing import override

from fastapi import HTTPException, status
from optimum.ara import (
    AraGenerationConfig,
    AraQwen3ImageForConditionalGeneration,
    AraQwen3MultiModalForConditionalGeneration,
    AraQwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)
from transformers import AutoProcessor

from ..config.LoggerConfig import get_logger
from ..models.function_schema_models import FunctionSchemaCollection
from ..models.models import (
    ChatRequest,
    ImageContentPart,
    TextContentPart,
    VideoContentPart,
)
from .QwenVL import QwenVL

logger = get_logger(__name__)


class Qwen3VL(QwenVL):
    """Engine for Qwen3-VL DVMs.

    Qwen3-VL vision front-end:
      - the vision encoder consumes a quantized input plus a vision position
        table and its scale (no separate input scale file),
      - the visual patch size is 16 (not 28), so media must be resized to
        384x384 instead of 336x336,
      - the vision encoder emits deepstack features (ds0/ds1/ds2) in addition
        to the token embeddings.
    """

    # Qwen3-VL vision encoder geometry: 12 merged patches * merge_size 2 * patch_size 16
    RESIZED_DIM = 384

    @override
    def load_model(self) -> None:
        """Load the Qwen3-VL DVM and set up the processor and generation config."""
        try:
            if self.model_type == "qwen3_vl_video":
                self.model = AraQwen3VLForConditionalGeneration.from_pretrained(
                    self.model_path, device_map=self.ara_endpoint
                )
            elif self.model_type == "qwen3_vl_image":
                self.model = AraQwen3ImageForConditionalGeneration.from_pretrained(
                    self.model_path, device_map=self.ara_endpoint
                )
            elif self.model_type == "qwen3_vl_multimodal":
                self.model = AraQwen3MultiModalForConditionalGeneration.from_pretrained(
                    self.model_path, device_map=self.ara_endpoint
                )
            else:
                raise ValueError(f"Unsupported Qwen3-VL model type: {self.model_type}")

            # Qwen3-VL uses the stock transformers Qwen3VLProcessor, shipped in the
            # tokenizer directory of the model. The Qwen2.5 QwenVLProcessor is not
            # compatible (different patch size and no deepstack handling).
            self.processor = AutoProcessor.from_pretrained(f"{self.model_path}/tokenizer")
            self.ImageProcessor = self.processor
            self.VisionProcessor = None

            self.generation_config = AraGenerationConfig.from_pretrained(self.model_path)
            self._ready = True
            logger.info(f"Model {self._name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model {self._name}: {e}")
            raise HTTPException(
                detail="Error loading requested model",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            ) from e

    @override
    def preprocess_image(self, input_path: str) -> str:
        """Resize the image to the dimensions expected by the Qwen3-VL vision encoder."""
        try:
            logger.info(f"Processing image: {input_path}")
            preprocessed_image_path = Qwen3VLProcessor.resize_image(
                input_path, target_width=self.RESIZED_DIM, target_height=self.RESIZED_DIM
            )
            self.temp_files.append(preprocessed_image_path)
            return preprocessed_image_path
        except Exception as e:
            logger.error(f"Failed to preprocess image: {e}")
            raise HTTPException(
                detail="Image content is required for Qwen3-VL Image model",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            ) from e

    @override
    def preprocess_video(self, input_path: str) -> str:
        """Resize the video to the dimensions expected by the Qwen3-VL vision encoder."""
        return Qwen3VLProcessor.resize_video(
            input_path, target_width=self.RESIZED_DIM, target_height=self.RESIZED_DIM
        )

    @override
    def prepare_input(self, request: ChatRequest) -> tuple:
        """Build the model inputs for a chat request.

        Returns:
            tuple: (inputs dict, tools_schema str or None) ready for generation
        """
        request = self.pre_parse_request(request)

        tools_schema = None
        if request.tools:
            tools_json = (
                json.loads(request.tools) if isinstance(request.tools, str) else request.tools
            )
            function_collection = FunctionSchemaCollection.from_openai_format(tools_json)
            tools_schema = function_collection.to_json_schema()

        latest_video = None
        last_image_url = None

        for message in request.messages:
            if message.role == "user" and isinstance(message.content, list):
                for part in message.content:
                    if isinstance(part, VideoContentPart):
                        latest_video = part.video_url.url
                    elif isinstance(part, ImageContentPart):
                        last_image_url = part.image_url.url

        # A Qwen3-VL DVM is tied to one modality, so reject mismatched media early.
        if self.model_type == "qwen3_vl_video" and last_image_url:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video Model only supports Video input."
            )

        if self.model_type == "qwen3_vl_image" and latest_video:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Image Model only supports Image input."
            )
        
        if self.model_type == "qwen3_vl_multimodal" and latest_video and last_image_url:
            logger.error("Both image and video content found in user message")
            raise HTTPException( 
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Multimodal Model supports either Image or Video input, not both."
            )

        if self.model_type != "qwen3_vl_multimodal" and not latest_video and not last_image_url:
            logger.error("No video or image content found in user message")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video or image content is required for Qwen3-VL model"
            )

        conversation = []
        for msg in request.messages:
            if isinstance(msg.content, str):
                conversation.append(
                    {
                        "role": msg.role,
                        "content": [{"type": "text", "text": msg.content}],
                    }
                )
            elif isinstance(msg.content, list):
                content_list = [
                    {"type": "text", "text": part.text}
                    for part in msg.content
                    if isinstance(part, TextContentPart)
                ]
                conversation.append({"role": msg.role, "content": content_list})

        if latest_video:
            if latest_video.startswith("data:"):
                latest_video = self.decode_data_uri(latest_video, "video")

            if not os.path.exists(latest_video):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Requested video does not exist.",
                )

            latest_video = self.preprocess_video(latest_video)
            self.temp_files.append(latest_video)
            logger.info(f"Latest video for inference: {latest_video}")
            conversation[-1]["content"].append(
                {
                    "type": "video",
                    "video": latest_video,
                    "fps": 2,
                }
            )
        elif last_image_url:
            if last_image_url.startswith("data:"):
                image_path = self.decode_data_uri(last_image_url, "image")
            else:
                image_path = last_image_url

            if not os.path.exists(image_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Requested image does not exist: {image_path}"
                )

            conversation[-1]["content"].append(
                {
                    "type": "image",
                    "image": self.preprocess_image(image_path),
                }
            )

        processed_inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        self._cleanup_temp_files()

        return processed_inputs, tools_schema
